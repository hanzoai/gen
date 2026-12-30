use super::{resolve_chat_completions_url, sha256_hex, QaBenchArgs, QaBenchRecord};
use anyhow::{ensure, Context, Result};
use std::{collections::HashSet, path::Path};

/// Load previously completed QA records from `--resume-jsonl` (skipping error rows so they retry).
pub fn load_resumed_qa_records(path: &Path) -> Result<(Vec<QaBenchRecord>, HashSet<String>)> {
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
        let Ok(rec) = serde_json::from_str::<QaBenchRecord>(trimmed) else {
            continue;
        };
        let cid = rec.canonical_id();
        if cid.is_empty() || rec.error.is_some() {
            continue;
        }
        if seen.insert(cid) {
            records.push(rec);
        }
    }
    Ok((records, seen))
}

// Hash only the declared request and measured dataset bytes. Output paths,
// selection and parallelism may change when continuing the same evaluation.
pub(super) fn request_sha256(args: &QaBenchArgs, dataset_sha256: &str, max_tokens: u32) -> String {
    let request = serde_json::json!([
        "hanzo-gen.bench.qa.request.v1",
        args.suite.as_str(),
        dataset_sha256,
        resolve_chat_completions_url(&args.base_url),
        args.model,
        args.effort,
        max_tokens,
        args.temperature.to_bits(),
        args.top_p.to_bits(),
        args.seed,
        args.passes.max(1),
        args.majority_k.max(1),
        args.shuffle_choices,
        args.text_only,
        args.verify_code,
        args.timeout_secs.max(10),
        args.max_retries,
        args.dry_run,
    ]);
    sha256_hex(request.to_string().as_bytes())
}

pub(super) fn verify(rows: &[QaBenchRecord], args: &QaBenchArgs, request: &str) -> Result<()> {
    for row in rows {
        ensure!(
            row.suite == args.suite.as_str() && row.dry_run == args.dry_run,
            "resumed questions belong to a different or undeclared suite or run mode"
        );
        ensure!(
            row.majority_k == args.majority_k.max(1),
            "QA resume majority vote budget changed"
        );
        match row.declared_request_sha256.as_deref() {
            Some(binding) => ensure!(
                binding == request,
                "QA resume dataset, model or request settings changed"
            ),
            None => ensure!(
                args.dry_run,
                "unbound QA results cannot be resumed live. Start a fresh journal"
            ),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        args: QaBenchArgs,
    }

    #[test]
    fn qa_resume_binds_declared_request_and_dataset() -> Result<()> {
        let mut args = Cli::try_parse_from([
            "qa",
            "--suite",
            "aime",
            "--dataset",
            file!(),
            "--out-jsonl",
            "qa.jsonl",
            "--base-url",
            "http://127.0.0.1:36900",
            "--api-key",
            "",
            "--model",
            "zen7",
            "--majority-k",
            "3",
        ])?
        .args;
        let dataset = sha256_hex(include_bytes!("resume.rs"));
        let tokens = args.suite.default_max_tokens_for_effort(&args.effort);
        let digest = |args: &QaBenchArgs| request_sha256(args, &dataset, tokens);
        let record = QaBenchRecord {
            id: module_path!().into(),
            suite: args.suite.as_str().to_owned(),
            majority_k: args.majority_k,
            declared_request_sha256: Some(digest(&args)),
            ..Default::default()
        };
        let check = |row: &QaBenchRecord, args: &QaBenchArgs| {
            verify(std::slice::from_ref(row), args, &digest(args))
        };
        let serialized = serde_json::to_vec(&record)?;
        let journal = tempfile::NamedTempFile::new()?;
        std::fs::write(journal.path(), &serialized)?;
        let (mut rows, _) = load_resumed_qa_records(journal.path())?;
        let mut row = rows.pop().unwrap();
        args.base_url.push_str("/v1");
        args.limit = 2;
        check(&row, &args)?;
        assert_ne!(
            digest(&args),
            request_sha256(&args, &sha256_hex(&serialized), tokens)
        );
        assert_ne!(digest(&args), request_sha256(&args, &dataset, tokens + 1));
        let mut changed = args.clone();
        changed.model.push_str("-other");
        assert!(check(&row, &changed).is_err());
        changed = args.clone();
        changed.passes += 1;
        assert!(check(&row, &changed).is_err());
        row.majority_k += 1;
        assert!(check(&row, &args).is_err());
        row.majority_k = args.majority_k;
        row.declared_request_sha256 = None;
        assert!(check(&row, &args).is_err());
        args.dry_run = true;
        assert!(check(&row, &args).is_err());
        row.dry_run = true;
        check(&row, &args)?;
        args.majority_k += 1;
        assert!(check(&row, &args).is_err());
        Ok(())
    }
}
