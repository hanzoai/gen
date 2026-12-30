use super::{resolve_chat_completions_url, sha256_hex, IfBenchArgs, IfBenchRecord};
use anyhow::{anyhow, ensure, Context, Result};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
};

pub fn load_resumed_ifbench_records(path: &Path) -> Result<(Vec<IfBenchRecord>, HashSet<String>)> {
    if !path.exists() {
        return Ok((Vec::new(), HashSet::new()));
    }
    let body = std::fs::read_to_string(path)
        .with_context(|| format!("reading resume JSONL {}", path.display()))?;
    let mut by_id: HashMap<String, IfBenchRecord> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    for (idx, line) in body.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let rec: IfBenchRecord = serde_json::from_str(t)
            .map_err(|_| anyhow!("invalid IFBench resume row at line {}", idx + 1))?;
        let cid = rec.canonical_id();
        if !cid.is_empty() {
            if !by_id.contains_key(&cid) {
                order.push(cid.clone());
            }
            by_id.insert(cid, rec);
        }
    }
    let mut records = Vec::with_capacity(order.len());
    let mut done_ids = HashSet::with_capacity(order.len());
    for cid in order {
        if let Some(r) = by_id.remove(&cid) {
            done_ids.insert(cid);
            records.push(r);
        }
    }
    Ok((records, done_ids))
}

pub(super) fn arm(rounds: usize) -> String {
    if rounds == 0 {
        "raw".to_string()
    } else {
        format!("blind_repair_r{rounds}")
    }
}

// A raw run and an explicit zero repair budget execute the same arm.
// Selection, concurrency and journal location may change on continuation.
pub(super) fn request_sha256(args: &IfBenchArgs, dataset_sha256: &str) -> String {
    let request = serde_json::json!([
        "hanzo-gen.bench.ifbench.request.v1",
        dataset_sha256,
        resolve_chat_completions_url(&args.base_url),
        args.model,
        args.effort,
        args.max_tokens,
        args.temperature.to_bits(),
        args.top_p.to_bits(),
        args.seed,
        args.passes.max(1),
        args.effective_repair_rounds(),
        args.timeout_secs.max(10),
        args.max_retries,
        args.dry_run,
    ]);
    sha256_hex(request.to_string().as_bytes())
}

pub(super) fn verify(
    row: &IfBenchRecord,
    args: &IfBenchArgs,
    expected_arm: &str,
    request: &str,
    instructions: &[String],
) -> Result<()> {
    ensure!(
        row.dry_run == args.dry_run && row.arm == expected_arm,
        "IFBench resume arm or run mode disagrees with selection"
    );
    ensure!(
        row.repair_rounds <= args.effective_repair_rounds()
            && (!row.dry_run || row.repair_rounds == 0),
        "IFBench resume exceeds the repair budget"
    );
    match row.declared_request_sha256.as_deref() {
        Some(binding) => ensure!(
            binding == request,
            "IFBench resume dataset, model or request settings changed"
        ),
        None => ensure!(
            args.dry_run,
            "unbound IFBench results cannot be resumed live. Start a fresh journal"
        ),
    }
    ensure!(
        row.instruction_id_list == instructions
            || (row.declared_request_sha256.is_none() && row.instruction_id_list.is_empty()),
        "IFBench resume constraints disagree with the selected task"
    );
    ensure!(
        row.passed == row.strict_follow_all
            && row.score == if row.loose_follow_all { 1.0 } else { 0.0 },
        "IFBench resume score disagrees with its strict or loose verdict"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        args: IfBenchArgs,
    }

    #[test]
    fn ifbench_resume_binds_declared_request_and_budget() -> Result<()> {
        let mut args = Cli::try_parse_from([
            "ifbench",
            "--dataset",
            file!(),
            "--out-jsonl",
            "ifbench.jsonl",
            "--base-url",
            "http://127.0.0.1:36900",
            "--api-key",
            "",
            "--model",
            "zen7",
            "--blind-repair-rounds",
            "2",
        ])?
        .args;
        let dataset = sha256_hex(include_bytes!("resume.rs"));
        let digest = |args: &IfBenchArgs| request_sha256(args, &dataset);
        let record = IfBenchRecord {
            id: module_path!().into(),
            arm: arm(args.effective_repair_rounds()),
            declared_request_sha256: Some(digest(&args)),
            ..Default::default()
        };
        let journal = tempfile::NamedTempFile::new()?;
        std::fs::write(journal.path(), serde_json::to_vec(&record)?)?;
        let (mut rows, _) = load_resumed_ifbench_records(journal.path())?;
        let mut row = rows.pop().unwrap();
        let check = |row: &IfBenchRecord, args: &IfBenchArgs| {
            verify(
                row,
                args,
                &arm(args.effective_repair_rounds()),
                &digest(args),
                &[],
            )
        };
        args.base_url.push_str("/v1");
        args.limit = 1;
        check(&row, &args)?;
        assert_ne!(digest(&args), request_sha256(&args, &sha256_hex(&[])));
        let mut changed = args.clone();
        changed.model.push_str("-other");
        assert!(check(&row, &changed).is_err());
        changed = args.clone();
        changed.seed += 1;
        assert!(check(&row, &changed).is_err());
        changed = args.clone();
        changed.max_tokens += 1;
        assert!(check(&row, &changed).is_err());
        changed = args.clone();
        changed.raw_mode = true;
        assert!(check(&row, &changed).is_err());
        let raw = digest(&changed);
        changed.raw_mode = false;
        changed.blind_repair_rounds = 0;
        assert_eq!(digest(&changed), raw);
        row.repair_rounds = args.effective_repair_rounds() + 1;
        assert!(check(&row, &args).is_err());
        row.repair_rounds = 0;
        row.declared_request_sha256 = None;
        assert!(check(&row, &args).is_err());
        args.dry_run = true;
        assert!(check(&row, &args).is_err());
        row.dry_run = true;
        check(&row, &args)?;
        args.blind_repair_rounds += 1;
        assert!(check(&row, &args).is_err());
        Ok(())
    }
}
