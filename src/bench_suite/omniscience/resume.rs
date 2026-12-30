use std::collections::HashSet;
use std::path::Path;

use anyhow::{Context, Result};

use super::OmniscienceBenchRecord;

/// Load previously completed AA-Omniscience records from `--resume-jsonl`.
///
/// Skips rows with non-empty `error` so transient failures retry on resume,
/// and deduplicates strictly by canonical `task_id` for idempotent resume.
pub fn load_resumed_omniscience_records(
    path: &Path,
) -> Result<(Vec<OmniscienceBenchRecord>, HashSet<String>)> {
    if !path.is_file() {
        return Ok((Vec::new(), HashSet::new()));
    }
    let body = std::fs::read_to_string(path)
        .with_context(|| format!("reading resume JSONL {}", path.display()))?;
    let mut records = Vec::new();
    let mut seen = HashSet::new();
    for line in body.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(mut rec) = serde_json::from_str::<OmniscienceBenchRecord>(trimmed) else {
            continue;
        };
        // Match the ID actually written. A dataset may assign a custom task ID
        // to a question, so inventing a prefix here can select another task.
        let cid = if rec.task_id.trim().is_empty() && rec.id.trim().is_empty() {
            rec.question_id.trim().to_owned()
        } else {
            rec.canonical_id()
        };
        if cid.is_empty() || rec.error.is_some() {
            continue;
        }
        if rec.id.is_empty() {
            rec.id = cid.clone();
        }
        if rec.task_id.is_empty() {
            rec.task_id = cid.clone();
        }
        if seen.insert(cid) {
            records.push(rec);
        }
    }
    Ok((records, seen))
}
