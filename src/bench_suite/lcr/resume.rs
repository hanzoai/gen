use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::{ensure, Context, Result};

use super::{corpus::Corpus, sha256_hex, LcrBenchArgs, LcrBenchRecord, LcrQuestion};
use crate::bench_suite::qa::resolve_chat_completions_url;
use crate::doc_solve::effective_doc_solve_max_tokens;

/// Load already-completed JSONL records, deduplicating by canonical task ID.
pub fn load_existing_lcr_records(path: &Path) -> Result<(Vec<LcrBenchRecord>, HashSet<String>)> {
    if !path.is_file() {
        return Ok((Vec::new(), HashSet::new()));
    }
    let body = std::fs::read_to_string(path).context("reading AA-LCR resume JSONL")?;
    let mut records = Vec::new();
    let mut seen = HashSet::new();
    for (idx, line) in body.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut rec: LcrBenchRecord = serde_json::from_str(trimmed)
            .map_err(|_| anyhow::anyhow!("invalid AA-LCR resume row at line {}", idx + 1))?;
        let cid = rec.canonical_task_id();
        if rec.task_id.is_empty() {
            rec.task_id = cid.clone();
        }
        if rec.id.is_empty() {
            rec.id = cid.clone();
        }
        if seen.insert(cid) {
            records.push(rec);
        }
    }
    Ok((records, seen))
}

// Mirror doc_solve's effective controls. CSV bytes cover the document references.
// DocSolveReport does not expose the indexed text digests or a served checkpoint.
pub(super) fn request_sha256(args: &LcrBenchArgs, csv_sha256: &str) -> String {
    let request = serde_json::json!([
        "hanzo-gen.bench.lcr.request.v1",
        csv_sha256,
        resolve_chat_completions_url(&args.base_url),
        args.model,
        args.effort.as_str(),
        effective_doc_solve_max_tokens(args.max_tokens, false),
        args.timeout_secs.max(5),
        args.context_chars.max(16_000),
        args.top_k.max(1),
        args.max_search_rounds,
        args.dry_run,
    ]);
    sha256_hex(request.to_string().as_bytes())
}

pub(super) fn bind_documents(request: &str, documents: &str) -> String {
    let v2 = serde_json::json!(["hanzo-gen.bench.lcr.request.v2", request, documents]);
    sha256_hex(v2.to_string().as_bytes())
}

pub(super) fn verify(
    rows: &[LcrBenchRecord],
    selected: &[LcrQuestion],
    dry_run: bool,
    request: &str,
    corpus: &Corpus<'_>,
) -> Result<()> {
    if rows.is_empty() {
        return Ok(());
    }
    let by_question: HashMap<_, _> = selected
        .iter()
        .map(|q| (q.question_id.as_str(), q))
        .collect();
    ensure!(
        by_question.len() == selected.len(),
        "ambiguous AA-LCR question selection"
    );
    for row in rows {
        ensure!(row.dry_run == dry_run, "AA-LCR resume mode changed");
        let q = by_question
            .get(row.question_id.as_str())
            .context("unselected AA-LCR question")?;
        let binding = row.declared_request_sha256.as_deref();
        match row.document_set_sha256.as_deref() {
            Some(digest) => ensure!(
                digest == corpus.get(q)?.digest
                    && binding == Some(bind_documents(request, digest).as_str()),
                "AA-LCR source files, CSV, model or request settings changed"
            ),
            None => ensure!(
                dry_run && binding.is_none_or(|v| v == request),
                "AA-LCR live resume requires matching source evidence. Start a fresh journal"
            ),
        }
        ensure!(
            (row.task_id == q.task_id || row.task_id == q.question_id)
                && row.document_category == q.document_category
                && row.document_set_id == q.document_set_id
                && row.dataset_input_tokens == q.dataset_input_tokens
                && row.question == q.question
                && row.gold_answer == q.gold_answer,
            "AA-LCR resume row disagrees with the selected CSV question"
        );
        if dry_run {
            ensure!(
                row.score_kind == "dry_run"
                    && !row.passed
                    && row.api_calls == 0
                    && matches!(
                        (row.verdict.as_str(), row.abstained),
                        ("RETRIEVED_OFFLINE", false) | ("NOT_ATTEMPTED", true)
                    )
                    && row.llm_ms == 0
                    && row.total_tokens == 0
                    && row.prompt_tokens == 0
                    && row.completion_tokens == 0
                    && row.reasoning_tokens == 0,
                "AA-LCR dry resume requires an offline indexing record"
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench_suite::lcr::read_lcr_dataset;
    use crate::doc_solve::DocSolveEffort;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        args: LcrBenchArgs,
    }

    fn args() -> Result<LcrBenchArgs> {
        Ok(Cli::try_parse_from([
            "lcr",
            "--data-dir",
            ".",
            "--out-jsonl",
            "lcr.jsonl",
            "--base-url",
            "http://127.0.0.1:36900",
            "--api-key",
            "",
            "--model",
            "default",
        ])?
        .args)
    }

    #[test]
    fn binds_csv_bytes_and_solve_controls_without_output_or_selection() -> Result<()> {
        let mut args = args()?;
        let csv = tempfile::NamedTempFile::new()?;
        let header = "document_category,document_set_id,question_id,question,answer\n";
        std::fs::write(csv.path(), header)?;
        let (_, digest) = read_lcr_dataset(csv.path())?;
        assert_eq!(digest, sha256_hex(header.as_bytes()));
        let expected = request_sha256(&args, &digest);
        args.base_url.push_str("/v1");
        args.data_dir = "another".into();
        args.limit = 1;
        args.out_jsonl = "next.jsonl".into();
        assert_eq!(request_sha256(&args, &digest), expected);
        std::fs::write(csv.path(), header.trim_end())?;
        assert_ne!(
            request_sha256(&args, &read_lcr_dataset(csv.path())?.1),
            expected
        );
        let changes: &[fn(&mut LcrBenchArgs)] = &[
            |a| a.model.push_str("-other"),
            |a| a.base_url.push_str("/other"),
            |a| a.effort = DocSolveEffort::High,
            |a| a.max_tokens += 1,
            |a| a.timeout_secs += 1,
            |a| a.context_chars += 1,
            |a| a.top_k += 1,
            |a| a.max_search_rounds += 1,
            |a| a.dry_run = true,
        ];
        for change in changes {
            let mut other = args.clone();
            change(&mut other);
            assert_ne!(request_sha256(&other, &digest), expected);
        }
        Ok(())
    }

    #[test]
    fn document_set_tracks_only_docsolve_inputs_and_ignores_relocation() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut args = args()?;
        args.data_dir = dir.path().to_path_buf();
        args.out_jsonl = dir.path().join("journals/next.jsonl");
        let selected = [question(), question()];
        let root = dir.path().join("metadata/01");
        let nested = root.join("nested");
        std::fs::create_dir_all(&nested)?;
        let source = nested.join("source.TXT");
        std::fs::write(&source, include_bytes!("resume.rs"))?;
        let measured = Corpus::prepare(&args, &selected)?;
        assert_eq!(measured.files().count(), 1);
        assert_eq!(measured.get(&selected[0])?.root, root);
        let digest = &measured.get(&selected[0])?.digest;
        std::fs::write(root.join(".hidden.json"), b"")?;
        std::fs::write(root.join("extra.jsonl"), b"")?;
        std::fs::create_dir(root.join("__MACOSX"))?;
        std::fs::write(root.join("__MACOSX/ignored.txt"), b"")?;
        measured.check()?;
        let mut invalid = args.clone();
        invalid.summary_json = Some(nested.join("new/summary.json"));
        assert!(Corpus::prepare(&invalid, &selected).is_err());
        assert!(!nested.join("new").exists());
        std::fs::rename(&source, root.join("source.TXT"))?;
        assert!(measured.check().is_err());
        let remeasure = |args: &LcrBenchArgs| -> Result<String> {
            Ok(Corpus::prepare(args, &selected)?
                .get(&selected[0])?
                .digest
                .clone())
        };
        assert_ne!(&remeasure(&args)?, digest);
        std::fs::rename(root.join("source.TXT"), &source)?;
        let relocated = dir.path().join("extracted/lcr/metadata");
        std::fs::create_dir_all(&relocated)?;
        std::fs::rename(root, relocated.join("01"))?;
        assert_eq!(&remeasure(&args)?, digest);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn directory_links_cannot_create_a_cycle_or_extend_the_set() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut args = args()?;
        args.data_dir = dir.path().to_path_buf();
        let root = dir.path().join("metadata/01");
        std::fs::create_dir_all(&root)?;
        let document = root.join("data.txt");
        std::fs::write(&document, include_bytes!("resume.rs"))?;
        let alias = dir.path().join("alias.jsonl");
        std::fs::hard_link(&document, &alias)?;
        args.resume_jsonl = Some(alias);
        assert!(Corpus::prepare(&args, &[question()]).is_err());
        args.resume_jsonl = None;
        let alias_dir = dir.path().join("alias");
        std::os::unix::fs::symlink(&root, &alias_dir)?;
        args.out_jsonl = alias_dir.join("new/arm.jsonl");
        assert!(Corpus::prepare(&args, &[question()]).is_err());
        assert!(!root.join("new").exists());
        args.out_jsonl = dir.path().join("outside.jsonl");
        Corpus::prepare(&args, &[question()])?;
        let mut linked = args.clone();
        linked.data_dir = dir.path().join("data-link");
        std::os::unix::fs::symlink(&args.data_dir, &linked.data_dir)?;
        assert!(Corpus::prepare(&linked, &[question()]).is_err());
        std::os::unix::fs::symlink(&root, root.join("cycle"))?;
        assert!(Corpus::prepare(&args, &[question()]).is_err());
        Ok(())
    }

    fn question() -> LcrQuestion {
        LcrQuestion {
            task_id: "aa_lcr_1".into(),
            question_id: "1".into(),
            document_category: "metadata".into(),
            document_set_id: "01".into(),
            question: String::new(),
            gold_answer: String::new(),
            data_source_filenames: Vec::new(),
            dataset_input_tokens: 0,
        }
    }

    #[test]
    fn only_matching_offline_plans_can_resume_without_a_binding() -> Result<()> {
        let selected = [question()];
        let plan = LcrBenchRecord {
            task_id: selected[0].task_id.clone(),
            question_id: selected[0].question_id.clone(),
            document_category: selected[0].document_category.clone(),
            document_set_id: selected[0].document_set_id.clone(),
            score_kind: "dry_run".into(),
            verdict: "RETRIEVED_OFFLINE".into(),
            dry_run: true,
            ..Default::default()
        };
        let bytes = serde_json::to_vec(&plan)?;
        assert!(!serde_json::from_slice::<serde_json::Value>(&bytes)?
            .as_object()
            .unwrap()
            .contains_key("declared_request_sha256"));
        let file = tempfile::NamedTempFile::new()?;
        std::fs::write(file.path(), &bytes)?;
        let (mut rows, _) = load_existing_lcr_records(file.path())?;
        let mut args = args()?;
        args.dry_run = true;
        let request = request_sha256(&args, &sha256_hex(include_bytes!("resume.rs")));
        let corpus = Corpus::default();
        let offline = |rows: &[LcrBenchRecord]| verify(rows, &selected, true, &request, &corpus);
        offline(&rows)?;
        rows[0].abstained = true;
        rows[0].verdict = "NOT_ATTEMPTED".into();
        offline(&rows)?;
        rows[0].document_set_id.push('2');
        assert!(offline(&rows).is_err());
        rows[0].document_set_id.pop();
        rows[0].api_calls = 1;
        assert!(offline(&rows).is_err());
        rows[0].api_calls = 0;
        rows[0].declared_request_sha256 = Some(request.clone());
        offline(&rows)?;
        let dir = tempfile::tempdir()?;
        let set = dir.path().join("metadata/01");
        std::fs::create_dir_all(&set)?;
        let source = set.join("document.txt");
        std::fs::write(&source, b"first")?;
        args.data_dir = dir.path().to_path_buf();
        let original = Corpus::prepare(&args, &selected)?;
        let digest = &original.get(&selected[0])?.digest;
        rows[0].document_set_sha256 = Some(digest.clone());
        assert!(verify(&rows, &selected, true, &request, &original).is_err());
        rows[0].declared_request_sha256 = Some(bind_documents(&request, digest));
        verify(&rows, &selected, true, &request, &original)?;
        std::fs::write(&source, b"other")?;
        let changed_set = Corpus::prepare(&args, &selected)?;
        assert!(verify(&rows, &selected, true, &request, &changed_set).is_err());
        rows[0].document_set_sha256 = None;
        rows[0].declared_request_sha256 = Some(request.clone());
        args.top_k += 1;
        let changed = request_sha256(&args, &sha256_hex(include_bytes!("resume.rs")));
        assert!(verify(&rows, &selected, true, &changed, &corpus).is_err());
        assert!(verify(&rows, &selected, false, &request, &corpus).is_err());
        rows[0].declared_request_sha256 = None;
        rows[0].dry_run = false;
        assert!(verify(&rows, &selected, false, &request, &corpus).is_err());
        Ok(())
    }
}
