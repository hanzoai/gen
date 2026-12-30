use super::{sha256_hex, TbBenchArgs, TbBenchRecord, TbTaskMeta, MIN_DISK_MB};
use anyhow::{bail, ensure, Context, Result};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
};

/// Terminal-Bench maps results by basename. Reject ambiguous selections before
/// reserving any journals, including a repeated pair of identical task IDs.
pub(super) fn unique_ids<'a>(selected: impl IntoIterator<Item = &'a str>) -> Result<()> {
    let mut seen = HashSet::new();
    for id in selected {
        let key = id.trim();
        ensure!(
            !key.is_empty() && seen.insert(key),
            "blank or duplicate Terminal-Bench task ID"
        );
    }
    Ok(())
}

pub(super) fn load_resumed_records(
    path: &Path,
    dry_run: bool,
) -> Result<HashMap<String, TbBenchRecord>> {
    let mut map = HashMap::new();
    if !path.is_file() {
        return Ok(map);
    }
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading resume JSONL {}", path.display()))?;
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: TbBenchRecord = serde_json::from_str(trimmed).map_err(|_| {
            anyhow::anyhow!("invalid Terminal-Bench resume row at line {}", idx + 1)
        })?;
        if rec.dry_run != dry_run {
            bail!(
                "Terminal-Bench resume run mode mismatch at line {}",
                idx + 1
            );
        }
        if rec.error.is_none() {
            let cid = rec.canonical_id();
            if !cid.is_empty() {
                map.insert(cid, rec);
            }
        }
    }
    Ok(map)
}

// The task digest covers the instruction and Dockerfile. Bind resource and
// timeout declarations from task.toml separately, alongside the model request.
pub(super) fn request_sha256(
    args: &TbBenchArgs,
    chat_url: &str,
    checkpoint: &str,
    task_sha256: &str,
    meta: &TbTaskMeta,
) -> String {
    let request = serde_json::json!([
        "hanzo-gen.bench.tb.request.v1",
        args.suite.as_str(),
        task_sha256,
        chat_url,
        args.model,
        args.effort,
        args.max_tokens,
        args.temperature.to_bits(),
        args.top_p.to_bits(),
        args.max_turns,
        args.tool_mode.as_str(),
        args.max_output_chars,
        args.timeout_secs.max(30),
        args.task_timeout_secs,
        args.cmd_timeout_secs,
        args.verifier_timeout_secs,
        args.build_timeout_secs,
        meta.build_timeout_sec,
        meta.agent_timeout_sec,
        meta.verifier_timeout_sec,
        args.cpus.max(meta.cpus),
        args.memory_mb.max(meta.memory_mb),
        args.disk_mb.max(meta.storage_mb).max(MIN_DISK_MB),
        args.allow_net,
        checkpoint,
        args.dry_run,
    ]);
    sha256_hex(request.to_string().as_bytes())
}

pub(super) fn verify(
    row: &TbBenchRecord,
    args: &TbBenchArgs,
    chat_url: &str,
    task_sha256: &str,
    meta: &TbTaskMeta,
) -> Result<()> {
    ensure!(
        row.suite == args.suite.as_str() && row.task_sha256 == task_sha256,
        "Terminal-Bench resume suite or task digest disagrees with selection"
    );
    ensure!(
        row.dry_run == args.dry_run && row.max_turns == args.max_turns,
        "Terminal-Bench resume mode or turn budget changed"
    );
    match row.declared_request_sha256.as_deref() {
        Some(binding) => ensure!(
            binding == request_sha256(args, chat_url, &row.checkpoint, task_sha256, meta),
            "Terminal-Bench resume model, resources or request settings changed"
        ),
        None => ensure!(
            args.dry_run,
            "unbound Terminal-Bench results cannot be resumed live. Start a fresh journal"
        ),
    }
    Ok(())
}

// Live checkpoint selection can change between runs (including automatic
// fallback). No checkpoint is recorded as an empty label in the task row.
pub(super) fn verify_checkpoint<'a>(
    rows: impl IntoIterator<Item = &'a TbBenchRecord>,
    selected: Option<&str>,
) -> Result<()> {
    ensure!(
        rows.into_iter()
            .all(|r| r.checkpoint == selected.unwrap_or_default()),
        "Terminal-Bench resume VM checkpoint changed"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench_suite::tb::{
        resolve_chat_completions_url, select_hanzo_vm_checkpoint, DEFAULT_BUILD_TIMEOUT_SECS,
        DEFAULT_CHECKPOINT,
    };
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        args: TbBenchArgs,
    }

    #[test]
    fn selected_ids_must_be_unique_before_the_journal_is_created() -> Result<()> {
        unique_ids([module_path!(), file!()])?;
        assert!(unique_ids([file!(), file!()]).is_err());
        assert!(unique_ids([module_path!(), concat!(" ", module_path!())]).is_err());
        assert!(unique_ids([" "]).is_err());
        Ok(())
    }

    #[test]
    fn tb_resume_binds_request_task_and_vm_budget() -> Result<()> {
        let mut args = Cli::try_parse_from([
            "tb",
            "--suite",
            "tb-science",
            "--checkpoint",
            "auto",
            "--base-url",
            "http://127.0.0.1:36900",
            "--api-key",
            "",
            "--model",
            "zen7",
        ])?
        .args;
        let url = resolve_chat_completions_url(&args.base_url);
        let task = sha256_hex(include_bytes!("resume.rs"));
        let mut meta = TbTaskMeta {
            canonical_name: String::new(),
            domain: String::new(),
            subdiscipline: String::new(),
            cpus: args.cpus,
            memory_mb: args.memory_mb,
            storage_mb: args.disk_mb,
            gpus: 0,
            build_timeout_sec: DEFAULT_BUILD_TIMEOUT_SECS,
            verifier_timeout_sec: 300,
            agent_timeout_sec: 3600,
            env_network_mode: String::new(),
            verifier_network_mode: String::new(),
            artifacts: Vec::new(),
        };
        let checkpoint = select_hanzo_vm_checkpoint(&[DEFAULT_CHECKPOINT.into()], &args.checkpoint);
        let label = checkpoint.as_deref().unwrap();
        let record = TbBenchRecord {
            id: module_path!().into(),
            suite: args.suite.as_str().to_owned(),
            max_turns: args.max_turns,
            checkpoint: label.into(),
            task_sha256: task.clone(),
            declared_request_sha256: Some(request_sha256(&args, &url, label, &task, &meta)),
            ..Default::default()
        };
        let journal = tempfile::NamedTempFile::new()?;
        std::fs::write(journal.path(), serde_json::to_vec(&record)?)?;
        let mut row = load_resumed_records(journal.path(), args.dry_run)?
            .remove(module_path!())
            .unwrap();
        args.limit = Some(1);
        verify(&row, &args, &url, &task, &meta)?;
        verify_checkpoint([&row], checkpoint.as_deref())?;
        assert!(verify_checkpoint([&row], None).is_err());
        assert!(verify_checkpoint([&row], Some("tbench-base")).is_err());
        let mut changed = args.clone();
        changed.model.push_str("-other");
        assert!(verify(&row, &changed, &url, &task, &meta).is_err());
        changed = args.clone();
        changed.max_tokens += 1;
        assert!(verify(&row, &changed, &url, &task, &meta).is_err());
        meta.verifier_timeout_sec += 1;
        assert!(verify(&row, &args, &url, &task, &meta).is_err());
        row.declared_request_sha256 = None;
        assert!(verify(&row, &args, &url, &task, &meta).is_err());
        row.dry_run = true;
        args.dry_run = true;
        row.checkpoint = args.checkpoint.clone();
        verify(&row, &args, &url, &task, &meta)?;
        verify_checkpoint([&row], Some(&args.checkpoint))?;
        args.max_turns += 1;
        assert!(verify(&row, &args, &url, &task, &meta).is_err());
        Ok(())
    }
}
