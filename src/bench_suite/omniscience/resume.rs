use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::{ensure, Context, Result};

use super::{
    normalize_kai_threshold, resolve_chat_completions_url, sha256_hex, OmniscienceBenchArgs,
    OmniscienceBenchRecord, OmniscienceItem, OmniscienceVerdict,
};

// Bind the bytes consumed by the dataset loader and the declared inference and
// grading controls. A resumed selection may change limits, paths and concurrency.
pub(super) fn request_sha256(args: &OmniscienceBenchArgs, dataset_sha256: &str) -> String {
    let request = serde_json::json!([
        "hanzo-gen.bench.omniscience.request.v1",
        dataset_sha256,
        resolve_chat_completions_url(&args.base_url),
        args.model,
        args.effort,
        args.max_tokens,
        args.temperature.to_bits(),
        args.top_p.to_bits(),
        args.passes.max(1),
        args.raw_mode,
        normalize_kai_threshold(args.kai_threshold).to_bits(),
        args.kai_min_agree.to_bits(),
        args.dual_pass,
        args.require_critic,
        args.timeout_secs.max(10),
        args.max_retries,
        args.dry_run
    ]);
    sha256_hex(request.to_string().as_bytes())
}

pub(super) fn verify<'a>(
    items: &'a [OmniscienceItem],
    rows: &[OmniscienceBenchRecord],
    args: &OmniscienceBenchArgs,
    arm: &str,
    request: &str,
) -> Result<HashMap<&'a str, usize>> {
    let mut order = HashMap::new();
    for (i, item) in items.iter().enumerate() {
        ensure!(
            order.insert(item.task_id.as_str(), i).is_none(),
            "duplicate Omniscience task"
        );
    }
    if !rows.is_empty() {
        for (i, item) in items.iter().enumerate() {
            ensure!(
                order
                    .insert(item.question_id.as_str(), i)
                    .is_none_or(|prior| prior == i),
                "ambiguous Omniscience question"
            );
        }
    }
    for row in rows {
        ensure!(
            row.dry_run == args.dry_run && row.arm == arm,
            "Omniscience resume arm or run mode disagrees with selection"
        );
        let index = order
            .get(row.canonical_id().as_str())
            .context("unselected Omniscience resume task")?;
        let item = &items[*index];
        ensure!(
            row.question_id.trim() == item.question_id
                && row.domain == item.domain
                && row.subtopic == item.subtopic
                && row.gold_answer == item.gold_answer,
            "Omniscience resume question disagrees with selection"
        );
        let verdict = OmniscienceVerdict::parse_str(&row.verdict)
            .context("missing or unknown Omniscience resume verdict")?;
        ensure!(
            verdict.agrees(
                row.passed,
                Some(row.score),
                Some(row.abstained),
                row.dry_run
            ),
            "Omniscience resume outcome disagrees with its verdict"
        );
        if row.dry_run {
            ensure!(
                row.api_calls == 0
                    && row.prompt_tokens == 0
                    && row.completion_tokens == 0
                    && row.reasoning_tokens == 0
                    && row.total_tokens == 0,
                "Omniscience dry resume contains measured usage"
            );
        }
        match &row.declared_request_sha256 {
            Some(recorded) => ensure!(
                recorded == request,
                "Omniscience resume dataset, model or evaluation settings changed"
            ),
            None => ensure!(
                args.dry_run,
                "live Omniscience resume requires recorded request settings"
            ),
        }
    }
    Ok(order)
}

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

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        args: OmniscienceBenchArgs,
    }

    #[test]
    fn resume_checks_the_declared_model_dataset_and_kai_policy() -> Result<()> {
        let file = tempfile::NamedTempFile::new()?;
        let mut args = Cli::try_parse_from([
            "omniscience",
            "--dataset",
            file!(),
            "--out-jsonl",
            "omni.jsonl",
            "--model",
            "zen7",
            "--base-url",
            "http://127.0.0.1:36900",
            "--api-key",
            "",
        ])?
        .args;
        let dataset = sha256_hex(include_bytes!("resume.rs"));
        let arm = "kai_calibrated_abstention";
        let record = OmniscienceBenchRecord {
            id: module_path!().into(),
            task_id: module_path!().into(),
            question_id: line!().to_string(),
            arm: arm.into(),
            verdict: OmniscienceVerdict::NotAttempted.as_str().into(),
            abstained: true,
            declared_request_sha256: Some(request_sha256(&args, &dataset)),
            ..Default::default()
        };
        let items = [OmniscienceItem {
            task_id: record.task_id.clone(),
            question_id: record.question_id.clone(),
            domain: String::new(),
            subtopic: String::new(),
            question: String::new(),
            gold_answer: String::new(),
        }];
        std::fs::write(file.path(), serde_json::to_vec(&record)?)?;
        let (mut rows, ids) = load_resumed_omniscience_records(file.path())?;
        assert!(ids.contains(&record.task_id));
        let check = |rows: &[OmniscienceBenchRecord], args: &OmniscienceBenchArgs, source: &str| {
            verify(&items, rows, args, arm, &request_sha256(args, source)).map(|_| ())
        };
        args.limit = 2;
        args.base_url.push_str("/v1");
        args.kai_threshold = 65.0;
        check(&rows, &args, &dataset)?;
        for wrong in ["", "UNRECOGNIZED", "CORRECT", "INCORRECT", "PARTIAL_ANSWER"] {
            let mut bad = rows.clone();
            bad[0].verdict = wrong.into();
            assert!(check(&bad, &args, &dataset).is_err());
        }
        let mut wrong_answer = rows.clone();
        wrong_answer[0].gold_answer.push('x');
        assert!(check(&wrong_answer, &args, &dataset).is_err());
        assert!(check(&rows, &args, &sha256_hex(&std::fs::read(file.path())?)).is_err());
        let mut changed = args.clone();
        changed.model.push_str("-other");
        assert!(check(&rows, &changed, &dataset).is_err());
        changed = args.clone();
        changed.kai_threshold = 0.5;
        assert!(check(&rows, &changed, &dataset).is_err());
        changed = args.clone();
        changed.require_critic = true;
        assert!(check(&rows, &changed, &dataset).is_err());
        changed = args.clone();
        changed.max_tokens += 1;
        assert!(check(&rows, &changed, &dataset).is_err());
        rows[0].declared_request_sha256 = None;
        assert!(check(&rows, &args, &dataset).is_err());
        rows[0].dry_run = true;
        args.dry_run = true;
        check(&rows, &args, &dataset)?;
        rows[0].api_calls = 1;
        assert!(check(&rows, &args, &dataset).is_err());
        rows[0].api_calls = 0;
        rows[0].arm = "raw_closed_book".into();
        assert!(check(&rows, &args, &dataset).is_err());
        Ok(())
    }
}
