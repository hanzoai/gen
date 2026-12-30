use std::collections::{HashMap, HashSet};
use std::path::{Component, Path, PathBuf};

use anyhow::{ensure, Context, Result};

use super::{
    sha256_file, sha256_hex, CodeBenchArgs, CodingBenchRecord, RunLimits, RunProvenance, Verdict,
};
use crate::bench_suite::qa::resolve_chat_completions_url;

impl CodingBenchRecord {
    /// Every recorded case must have run and passed. A comparison can check
    /// internal consistency, while a live bench also knows the dataset count.
    pub(crate) fn complete_pass(&self, expected: usize) -> bool {
        self.passed
            && !self.dry_run
            && self.outcome == "graded"
            && !self.partial
            && expected > 0
            && self.private_loaded == expected
            && self.private_total == expected
            && self.private_graded == expected
            && self.private_passed == expected
            && self.private_verdicts.len() == expected
            && self
                .private_verdicts
                .iter()
                .all(|v| v.verdict == Verdict::Pass)
    }
}

impl RunLimits {
    pub(super) fn for_request(args: &CodeBenchArgs) -> Result<Self> {
        ensure!(
            args.dry_run || args.max_private_tests.is_none(),
            "--max-private-tests requires --dry-run. Live grading requires the full test set"
        );
        Ok(Self {
            python_bin: args.python_bin.clone(),
            gen_timeout_secs: args.timeout_secs,
            gen_hard_limit_secs: args.gen_hard_limit_secs,
            grade_tle_ms: args.grade_tle_ms.unwrap_or(args.tle_ms),
            grade_budget_secs: args.grade_budget_secs,
        })
    }

    pub(super) fn require_full_grading(cap: Option<usize>, loaded: usize) -> Result<()> {
        ensure!(
            cap.is_none_or(|limit| limit >= loaded),
            "private test cap would truncate grading. Supply the full test set"
        );
        Ok(())
    }
}

// The selection and journal paths can change on resume. The solver's own
// branch concurrency, grading and cost settings apply to each retained row.
pub(super) fn request_sha256(args: &CodeBenchArgs, dataset_sha256: &str) -> String {
    let request = serde_json::json!([
        "hanzo-gen.bench.code.request.v1",
        dataset_sha256,
        resolve_chat_completions_url(&args.base_url),
        args.model,
        args.effort.as_str(),
        args.parallel,
        args.max_concurrency,
        args.max_rounds.max(1),
        args.oracle,
        args.adaptive_escalate,
        args.escalate_effort.as_str(),
        args.escalate_timeout_secs,
        args.timeout_secs,
        args.gen_hard_limit_secs,
        args.tle_ms,
        args.grade_tle_ms.unwrap_or(args.tle_ms),
        args.grade_budget_secs,
        args.max_private_tests,
        args.python_bin,
        args.input_cost_per_mtok.to_bits(),
        args.output_cost_per_mtok.to_bits(),
        args.dry_run,
    ]);
    sha256_hex(request.to_string().as_bytes())
}

pub(super) fn output_dirs(output: &Path) -> (PathBuf, PathBuf) {
    let dir = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut name = output.file_name().unwrap_or_default().to_os_string();
    name.push(".candidates");
    (dir.to_path_buf(), dir.join(name))
}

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

pub(super) fn existing(path: Option<&Path>) -> Result<(Vec<CodingBenchRecord>, HashSet<String>)> {
    let rows = path
        .map(load_existing_records)
        .transpose()?
        .unwrap_or_default();
    let ids: HashSet<_> = rows.iter().map(|row| row.id.clone()).collect();
    ensure!(rows.len() == ids.len(), "duplicate coding resume task");
    Ok((rows, ids))
}

/// Check every prior row before copying or appending to either journal.
pub(super) fn verify<'a>(
    rows: &[CodingBenchRecord],
    provenance: &RunProvenance,
    limits: &RunLimits,
    results_dir: &Path,
    dry_run: bool,
    request: &str,
    selected: impl Iterator<Item = (&'a str, usize)>,
) -> Result<()> {
    let mut totals = HashMap::new();
    if rows.iter().any(|row| row.passed) {
        for (id, loaded) in selected {
            ensure!(
                totals.insert(id, loaded).is_none(),
                "ambiguous coding resume task"
            );
        }
    }
    for row in rows {
        ensure!(
            row.dry_run == dry_run
                && row.model == provenance.model
                && row.tool_commit == provenance.tool_commit
                && row.exe_sha256 == provenance.exe_sha256,
            "coding resume requires the same mode, model and executable"
        );
        match row.declared_request_sha256.as_deref() {
            Some(binding) => ensure!(
                binding == request,
                "coding resume dataset or request settings changed"
            ),
            None => ensure!(
                dry_run,
                "unbound coding results cannot be resumed live. Start a fresh journal"
            ),
        }
        if row.passed {
            let &expected = totals
                .get(row.id.as_str())
                .context("unselected coding pass")?;
            ensure!(
                row.complete_pass(expected),
                "coding resume pass requires a passing verdict for every selected private test"
            );
        }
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
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        args: CodeBenchArgs,
    }

    fn parse(extra: &[&str]) -> Result<CodeBenchArgs, clap::Error> {
        Cli::try_parse_from(
            [
                "code",
                "--dataset",
                file!(),
                "--out-jsonl",
                "results.jsonl",
                "--base-url",
                "http://127.0.0.1:36900",
                "--model",
                "zen7",
                "--api-key",
                "",
            ]
            .into_iter()
            .chain(extra.iter().copied()),
        )
        .map(|cli| cli.args)
    }

    #[test]
    fn coding_private_cap_is_dry_only_and_cannot_truncate_blind_grading() -> Result<()> {
        let err = parse(&["--max-private-tests", "1"]).unwrap_err();
        assert_eq!(err.kind(), clap::error::ErrorKind::MissingRequiredArgument);
        assert!(err.to_string().contains("--dry-run"));
        let mut args = parse(&["--max-private-tests", "1", "--dry-run"])?;
        assert_eq!(args.max_private_tests, Some(1));
        RunLimits::for_request(&args)?;
        args.dry_run = false;
        assert!(RunLimits::for_request(&args).is_err());
        assert!(RunLimits::require_full_grading(Some(0), 2).is_err());
        assert!(RunLimits::require_full_grading(Some(1), 2).is_err());
        RunLimits::require_full_grading(Some(2), 2)?;
        RunLimits::require_full_grading(Some(25), 2)?;
        RunLimits::require_full_grading(None, 2)?;
        Ok(())
    }

    #[test]
    fn coding_resume_checks_request_before_skipping_even_a_failed_row() -> Result<()> {
        let mut args = parse(&[])?;
        let data = sha256_hex(include_bytes!("resume.rs"));
        let other = sha256_hex(include_bytes!("../lcb.rs"));
        let binding = request_sha256(&args, &data);
        assert_eq!(binding.len(), 64);
        assert!(binding.bytes().all(|b| b.is_ascii_hexdigit()));
        let provenance = RunProvenance::current(&args.model)?;
        let limits = RunLimits::for_request(&args)?;
        let mut row = CodingBenchRecord {
            id: module_path!().into(),
            outcome: "gen_error".into(),
            model: provenance.model.clone(),
            tool_commit: provenance.tool_commit.clone(),
            exe_sha256: provenance.exe_sha256.clone(),
            gen_timeout_secs: limits.gen_timeout_secs,
            gen_hard_limit_secs: limits.gen_hard_limit_secs,
            grade_tle_ms: limits.grade_tle_ms,
            grade_budget_secs: limits.grade_budget_secs,
            ..Default::default()
        };
        let dir = tempfile::tempdir()?;
        let journal = dir.path().join("prior.jsonl");
        let check = |row: &CodingBenchRecord, args: &CodeBenchArgs, dataset: &str| {
            verify(
                std::slice::from_ref(row),
                &provenance,
                &limits,
                dir.path(),
                args.dry_run,
                &request_sha256(args, dataset),
                std::iter::once((row.id.as_str(), 0)),
            )
        };
        let legacy = serde_json::to_value(&row)?;
        assert!(legacy.get("declared_request_sha256").is_none());
        assert!(check(&serde_json::from_value(legacy)?, &args, &data).is_err());
        row.declared_request_sha256 = Some(binding);
        let bytes = serde_json::to_vec(&row)?;
        std::fs::write(&journal, &bytes)?;
        let (mut records, ids) = existing(Some(&journal))?;
        let mut row = records.pop().unwrap();
        assert!(ids.contains(&row.id));
        args.out_jsonl = dir.path().join("next.jsonl");
        args.summary_json = Some(dir.path().join("summary.json"));
        args.base_url.push_str("/v1");
        args.grade_tle_ms = Some(args.tle_ms);
        args.limit = Some(1);
        args.sample_seed += 1;
        let (root, sidecars) = output_dirs(&args.out_jsonl);
        assert_eq!(root, dir.path());
        assert_eq!(sidecars, root.join("next.jsonl.candidates"));
        check(&row, &args, &data)?;
        assert!(check(&row, &args, &other).is_err());
        let changes: &[fn(&mut CodeBenchArgs)] = &[
            |a| a.base_url.push_str("/other"),
            |a| a.model.push_str("-other"),
            |a| a.parallel += 1,
            |a| a.max_concurrency += 1,
            |a| a.max_rounds += 1,
            |a| a.oracle = !a.oracle,
            |a| a.adaptive_escalate = !a.adaptive_escalate,
            |a| a.effort = a.escalate_effort,
            |a| a.escalate_effort = a.effort,
            |a| a.escalate_timeout_secs += 1,
            |a| a.timeout_secs += 1,
            |a| a.gen_hard_limit_secs += 1,
            |a| a.tle_ms += 1,
            |a| a.grade_tle_ms = Some(a.tle_ms + 1),
            |a| a.grade_budget_secs += 1,
            |a| a.max_private_tests = Some(1),
            |a| a.python_bin.push('x'),
            |a| a.input_cost_per_mtok += 1.0,
            |a| a.output_cost_per_mtok += 1.0,
        ];
        for (idx, change) in changes.iter().enumerate() {
            let mut changed = args.clone();
            change(&mut changed);
            assert!(check(&row, &changed, &data).is_err(), "setting {idx}");
        }
        row.grade_tle_ms += 1;
        assert!(check(&row, &args, &data).is_err());
        row.grade_tle_ms = limits.grade_tle_ms;
        args.dry_run = true;
        assert!(check(&row, &args, &data).is_err());
        row.dry_run = true;
        assert!(check(&row, &args, &data).is_err());
        row.declared_request_sha256 = None;
        check(&row, &args, &data)?;
        row.declared_request_sha256 = Some(request_sha256(&args, &data));
        let row = serde_json::from_slice(&serde_json::to_vec(&row)?)?;
        check(&row, &args, &data)?;
        assert!(check(&row, &args, &other).is_err());
        assert!(check(
            &CodingBenchRecord {
                passed: true,
                ..row
            },
            &args,
            &data
        )
        .is_err());
        assert_eq!(std::fs::read(&journal)?, bytes);
        Ok(())
    }

    #[test]
    fn coding_resume_matches_every_private_verdict_to_the_selected_count() -> Result<()> {
        use super::super::CaseVerdict;
        let args = parse(&[])?;
        let limits = RunLimits::for_request(&args)?;
        let prov = RunProvenance::current(&args.model)?;
        let request = request_sha256(&args, &sha256_hex(include_bytes!("../lcb.rs")));
        let dir = tempfile::tempdir()?;
        let source = include_bytes!("resume.rs");
        let hash = sha256_hex(source);
        let relative = format!("prior.candidates/{hash}.py");
        std::fs::create_dir(dir.path().join("prior.candidates"))?;
        std::fs::write(dir.path().join(&relative), source)?;
        // In-memory consistency checks only. No solver, grade or journal is produced.
        let row = CodingBenchRecord {
            id: module_path!().into(),
            model: prov.model.clone(),
            tool_commit: prov.tool_commit.clone(),
            exe_sha256: prov.exe_sha256.clone(),
            gen_timeout_secs: limits.gen_timeout_secs,
            gen_hard_limit_secs: limits.gen_hard_limit_secs,
            grade_tle_ms: limits.grade_tle_ms,
            grade_budget_secs: limits.grade_budget_secs,
            declared_request_sha256: Some(request.clone()),
            candidate_file: relative,
            candidate_sha256: hash,
            passed: true,
            outcome: "graded".into(),
            private_total: 2,
            private_loaded: 2,
            private_graded: 2,
            private_passed: 2,
            private_verdicts: vec![
                CaseVerdict {
                    verdict: Verdict::Pass,
                    ms: 0
                };
                2
            ],
            ..Default::default()
        };
        let check = |record: &CodingBenchRecord, counts: &[usize]| {
            verify(
                std::slice::from_ref(record),
                &prov,
                &limits,
                dir.path(),
                false,
                &request,
                counts.iter().map(|&count| (row.id.as_str(), count)),
            )
        };
        check(&row, &[2])?;
        assert!(check(&row, &[]).is_err());
        assert!(check(&row, &[2, 2]).is_err());
        assert!(check(&row, &[3]).is_err());
        let mutations: &[fn(&mut CodingBenchRecord)] = &[
            |r| r.outcome = "gen_error".into(),
            |r| r.partial = true,
            |r| r.private_total -= 1,
            |r| r.private_loaded -= 1,
            |r| r.private_passed -= 1,
            |r| r.private_graded -= 1,
            |r| r.private_verdicts.truncate(1),
        ];
        for (idx, mutate) in mutations.iter().enumerate() {
            let mut changed = row.clone();
            mutate(&mut changed);
            assert!(check(&changed, &[2]).is_err(), "mutation {idx}");
        }
        for verdict in [
            Verdict::NotRun,
            Verdict::WrongAnswer,
            Verdict::Timeout,
            Verdict::RuntimeError,
            Verdict::SyntaxError,
        ] {
            let mut changed = row.clone();
            changed.private_verdicts[1].verdict = verdict;
            assert!(check(&changed, &[2]).is_err(), "{verdict:?}");
        }
        let empty = CodingBenchRecord {
            private_total: 0,
            private_loaded: 0,
            private_graded: 0,
            private_passed: 0,
            private_verdicts: vec![],
            ..row.clone()
        };
        assert!(check(&empty, &[0]).is_err());
        Ok(())
    }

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
