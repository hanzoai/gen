use std::path::{Component, Path};

use anyhow::{ensure, Context, Result};

use super::{sha256_file, CodingBenchRecord, RunLimits, RunProvenance};

/// Load already-completed benchmark records for resumable execution.
pub fn load_existing_records(path: &Path) -> Result<Vec<CodingBenchRecord>> {
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let body = std::fs::read_to_string(path)
        .with_context(|| format!("reading resume JSONL {}", path.display()))?;
    let mut rows = Vec::new();
    for (idx, line) in body.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: CodingBenchRecord = serde_json::from_str(trimmed).map_err(|_| {
            anyhow::anyhow!("invalid coding benchmark resume row at line {}", idx + 1)
        })?;
        rows.push(rec);
    }
    Ok(rows)
}

/// Do not transfer a prior run's score to a different model, executable or budget.
pub(super) fn verify(
    rows: &[CodingBenchRecord],
    provenance: &RunProvenance,
    limits: &RunLimits,
    results_dir: &Path,
    dry_run: bool,
) -> Result<()> {
    for row in rows {
        ensure!(
            row.dry_run == dry_run
                && row.model == provenance.model
                && row.tool_commit == provenance.tool_commit
                && row.exe_sha256 == provenance.exe_sha256,
            "coding resume requires the same mode, model and executable"
        );
        if dry_run {
            continue;
        }
        ensure!(
            row.gen_timeout_secs == limits.gen_timeout_secs
                && row.gen_hard_limit_secs == limits.gen_hard_limit_secs
                && row.grade_tle_ms == limits.grade_tle_ms
                && row.grade_budget_secs == limits.grade_budget_secs,
            "coding resume requires the same generation and grading budgets"
        );
        if row.candidate_sha256.is_empty() && row.candidate_file.is_empty() && !row.passed {
            continue;
        }
        verify_source(results_dir, &row.candidate_file, &row.candidate_sha256)?;
    }
    Ok(())
}

/// The referenced source must remain available relative to the new journal.
fn verify_source(dir: &Path, relative: &str, digest: &str) -> Result<()> {
    let mut parts = Path::new(relative).components();
    let (Some(Component::Normal(folder)), Some(Component::Normal(file)), None) =
        (parts.next(), parts.next(), parts.next())
    else {
        anyhow::bail!("invalid coding resume sidecar path");
    };
    ensure!(
        digest.len() == 64
            && digest.bytes().all(|b| b.is_ascii_hexdigit())
            && folder.to_string_lossy().ends_with(".candidates")
            && file == std::ffi::OsStr::new(&format!("{digest}.py")),
        "coding resume sidecar does not match its digest"
    );
    let parent = dir.join(folder);
    let path = parent.join(file);
    ensure!(
        parent.symlink_metadata().is_ok_and(|m| m.is_dir())
            && path.symlink_metadata().is_ok_and(|m| m.is_file())
            && sha256_file(&path)? == digest,
        "keep verified candidate files beside the resumed coding journal"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coding_sources_remain_replayable_after_resume() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let bytes = include_bytes!("resume.rs");
        let hash = crate::bench_suite::sha256_hex(bytes);
        let sub = dir.path().join("prior.candidates");
        std::fs::create_dir(&sub)?;
        let relative = format!("prior.candidates/{hash}.py");
        let dest = dir.path().join(&relative);
        assert!(verify_source(dir.path(), &relative, &hash).is_err());
        std::fs::write(&dest, bytes)?;
        verify_source(dir.path(), &relative, &hash)?;
        assert!(verify_source(dir.path(), &format!("../{relative}"), &hash).is_err());
        std::fs::write(&dest, &bytes[1..])?;
        assert!(verify_source(dir.path(), &relative, &hash).is_err());
        Ok(())
    }
}
