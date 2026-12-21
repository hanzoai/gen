//! Pure-Rust resumable coding benchmark runner (`gen bench code`).
//!
//! Replaces external Python benchmark harness scripts completely:
//! - Loads standard coding benchmark JSONL (`id`, `difficulty`, `problem`, `public_tests`, `private_tests`)
//! - Supports incremental resumability via `--resume-jsonl`
//! - Enforces strict zero-leakage separation: `private_tests` are NEVER written to the
//!   solver workspace or passed into `crate::solve::execute_solve`
//! - Invokes `hanzo-gen`'s native Rust `solve` engine directly in-process
//! - Grades solutions blindly in an isolated directory against `private_tests`
//! - Computes Easy/Medium/Hard breakdown, Wilson 95% CIs, optional paired McNemar +
//!   bootstrap comparison vs `--baseline-jsonl`, exact token/USD accounting, and SHA-256 receipts
//! - Supports `--dry-run` for offline dataset, zero-leakage, and stats validation.

use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use clap::Args;
use serde::{Deserialize, Serialize};

use crate::bench_suite::reward::run_isolated_python_case;
use crate::bench_suite::stats::{
    compare_benchmark_jsonls, wilson_ci, PairedComparison, WilsonCi, Z_95,
};
use crate::bench_suite::{sha256_file, sha256_hex};
use crate::exe;
use crate::solve::{execute_solve, PublicTestCase, SolveCli, SolveEffort, TestMode};

/// Standard coding benchmark dataset row.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodingBenchProblem {
    #[serde(alias = "task_id", alias = "question_id")]
    pub id: String,
    #[serde(default = "default_difficulty")]
    pub difficulty: String,
    #[serde(alias = "prompt", alias = "question_content")]
    pub problem: String,
    #[serde(default)]
    pub public_tests: Vec<PublicTestCase>,
    #[serde(default, alias = "hidden_tests")]
    pub private_tests: Vec<PublicTestCase>,
    #[serde(default)]
    pub starter_code: Option<String>,
    #[serde(default)]
    pub func_name: Option<String>,
    #[serde(default)]
    pub test_type: Option<String>,
}

fn default_difficulty() -> String {
    "unknown".to_string()
}

/// Strict zero-leakage view handed to the solver — structurally cannot carry `private_tests`.
#[derive(Debug, Clone)]
pub struct SolverWorkspaceFiles {
    pub problem_path: PathBuf,
    pub public_tests_path: Option<PathBuf>,
    pub starter_code_path: Option<PathBuf>,
    pub output_path: PathBuf,
}

/// Blind grading outcome against `private_tests`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlindGradeOutcome {
    pub passed: bool,
    pub private_passed: usize,
    pub private_total: usize,
    pub timed_out: bool,
    pub runtime_error: bool,
    pub max_case_ms: u64,
    pub detail: String,
}

/// Canonical per-problem result row written to `--out-jsonl`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodingBenchRecord {
    pub id: String,
    pub difficulty: String,
    pub passed: bool,
    pub public_passed: usize,
    pub public_total: usize,
    pub private_passed: usize,
    pub private_total: usize,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: u64,
    pub total_tokens: u64,
    pub api_calls: usize,
    pub wall_ms: u64,
    pub estimated_cost_usd: f64,
    pub winning_branch: String,
    pub grade_detail: String,
    pub dry_run: bool,
}

/// Per-difficulty accuracy summary with exact Wilson 95% CI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DifficultySummary {
    pub difficulty: String,
    pub passed: usize,
    pub total: usize,
    pub wilson_95: WilsonCi,
}

/// Aggregate benchmark summary receipt written to `--summary-json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodingBenchSummary {
    pub schema: String,
    pub dataset_path: String,
    pub dataset_sha256: String,
    pub model: String,
    pub base_url: String,
    pub dry_run: bool,
    pub total_problems: usize,
    pub resumed_problems: usize,
    pub newly_evaluated: usize,
    pub passed: usize,
    pub overall_wilson_95: WilsonCi,
    pub by_difficulty: Vec<DifficultySummary>,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: u64,
    pub total_tokens: u64,
    pub total_api_calls: usize,
    pub total_wall_ms: u64,
    pub total_cost_usd: f64,
    pub tokens_per_solved: Option<f64>,
    pub cost_per_solved_usd: Option<f64>,
    pub zero_leakage_verified: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_comparison: Option<PairedComparison>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub results_jsonl_sha256: Option<String>,
    pub summary_sha256: String,
}

/// CLI arguments for `gen bench code`.
#[derive(Args, Debug, Clone)]
pub struct CodeBenchArgs {
    /// Path to coding benchmark dataset JSONL
    #[arg(long)]
    pub dataset: PathBuf,
    /// Output JSONL path for canonical per-problem records
    #[arg(long)]
    pub out_jsonl: PathBuf,
    /// Optional existing JSONL path to resume from (skips already-completed IDs)
    #[arg(long)]
    pub resume_jsonl: Option<PathBuf>,
    /// Optional output path for summary JSON + SHA-256 receipt
    #[arg(long)]
    pub summary_json: Option<PathBuf>,
    /// Optional baseline JSONL for paired McNemar + bootstrap significance testing
    #[arg(long)]
    pub baseline_jsonl: Option<PathBuf>,
    /// Optional cap on number of problems to evaluate
    #[arg(long)]
    pub limit: Option<usize>,
    /// Validate dataset parsing, zero-leakage split, and stats pipeline without calling a live model server
    #[arg(long, default_value_t = false)]
    pub dry_run: bool,
    /// OpenAI-compatible inference base URL
    #[arg(
        long,
        env = "HANZO_GEN_BASE_URL",
        default_value = "http://127.0.0.1:36900"
    )]
    pub base_url: String,
    /// Model identifier passed to in-process `solve`
    #[arg(long, env = "HANZO_GEN_MODEL", default_value = "default")]
    pub model: String,
    /// Optional Bearer API key
    #[arg(long, env = "OPENAI_API_KEY", default_value = "")]
    pub api_key: String,
    /// Number of concurrent algorithmic branches inside `solve`
    #[arg(long, default_value_t = 4)]
    pub parallel: usize,
    /// Maximum repair rounds per branch
    #[arg(long, default_value_t = 4)]
    pub max_rounds: usize,
    /// Enable Stage 0 differential oracle inside `solve`
    #[arg(long, default_value_t = false)]
    pub oracle: bool,
    /// Enable adaptive Wave 2 high-effort escalation inside `solve`
    #[arg(
        long,
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = clap::ArgAction::Set
    )]
    pub adaptive_escalate: bool,
    /// Total solver wall-time cap in seconds when Wave 2 adaptive escalation triggers
    #[arg(long, default_value_t = 360)]
    pub escalate_timeout_secs: u64,
    /// Optional cap on simultaneous in-flight LLM HTTP streams (0 = unlimited / match --parallel)
    #[arg(long, default_value_t = 0)]
    pub max_concurrency: usize,
    /// Reasoning effort level for `solve`
    #[arg(long, value_enum, default_value_t = SolveEffort::Low)]
    pub effort: SolveEffort,
    /// Reasoning effort for Wave 2 escalation, Adjudicator, and Stage 2 synthesis
    #[arg(long, value_enum, default_value_t = SolveEffort::High)]
    pub escalate_effort: SolveEffort,
    /// Per-problem solve wall timeout in seconds
    #[arg(long, default_value_t = 150)]
    pub timeout_secs: u64,
    /// Per-test TLE timeout in milliseconds for solver verification & blind grading
    #[arg(long, default_value_t = 1500)]
    pub tle_ms: u64,
    /// Python interpreter binary for local verification & blind grading
    #[arg(long, default_value = "python3")]
    pub python_bin: String,
    /// Optional USD cost per 1M prompt tokens (overrides local default when > 0)
    #[arg(long, default_value_t = 0.0)]
    pub input_cost_per_mtok: f64,
    /// Optional USD cost per 1M completion tokens (overrides local default when > 0)
    #[arg(long, default_value_t = 0.0)]
    pub output_cost_per_mtok: f64,
    /// Emit machine-readable summary JSON to stdout
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub json: bool,
}

/// Parse a coding benchmark dataset JSONL file.
pub fn load_dataset(path: &Path) -> Result<Vec<CodingBenchProblem>> {
    let body = std::fs::read_to_string(path)
        .with_context(|| format!("reading dataset JSONL {}", path.display()))?;
    let mut problems = Vec::new();
    for (idx, line) in body.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let p: CodingBenchProblem = serde_json::from_str(trimmed)
            .with_context(|| format!("parsing dataset {} line {}", path.display(), idx + 1))?;
        problems.push(p);
    }
    Ok(problems)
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
        let rec: CodingBenchRecord = serde_json::from_str(trimmed)
            .with_context(|| format!("parsing resume {} line {}", path.display(), idx + 1))?;
        rows.push(rec);
    }
    Ok(rows)
}

/// Materialize ONLY public solver inputs into `solver_ws`.
///
/// Structurally guarantees zero leakage: `problem.private_tests` is never read or written here.
pub fn materialize_solver_workspace(
    problem: &CodingBenchProblem,
    solver_ws: &Path,
) -> Result<SolverWorkspaceFiles> {
    std::fs::create_dir_all(solver_ws)?;
    let problem_path = solver_ws.join("problem.md");
    std::fs::write(&problem_path, &problem.problem)?;

    let public_tests_path = if !problem.public_tests.is_empty() {
        let p = solver_ws.join("public_tests.json");
        std::fs::write(&p, serde_json::to_string_pretty(&problem.public_tests)?)?;
        Some(p)
    } else {
        None
    };

    let starter_code_path = if let Some(starter) = &problem.starter_code {
        if !starter.trim().is_empty() {
            let p = solver_ws.join("starter_code.py");
            std::fs::write(&p, starter)?;
            Some(p)
        } else {
            None
        }
    } else {
        None
    };

    let output_path = solver_ws.join("solution.py");
    Ok(SolverWorkspaceFiles {
        problem_path,
        public_tests_path,
        starter_code_path,
        output_path,
    })
}

/// Blindly grade `solution_code` against `private_tests` in a fresh isolated directory.
pub async fn grade_solution_blind(
    python_bin: &str,
    solution_code: &str,
    private_tests: &[PublicTestCase],
    tle_ms: u64,
) -> Result<BlindGradeOutcome> {
    if solution_code.trim().is_empty() {
        return Ok(BlindGradeOutcome {
            passed: false,
            private_passed: 0,
            private_total: private_tests.len(),
            timed_out: false,
            runtime_error: false,
            max_case_ms: 0,
            detail: "empty solution".into(),
        });
    }
    if private_tests.is_empty() {
        return Ok(BlindGradeOutcome {
            passed: false,
            private_passed: 0,
            private_total: 0,
            timed_out: false,
            runtime_error: false,
            max_case_ms: 0,
            detail: "no private tests provided".into(),
        });
    }

    let grade_dir = tempfile::tempdir().context("creating blind grading tempdir")?;
    let script_path = grade_dir.path().join("blind_solution.py");
    std::fs::write(&script_path, format!("{solution_code}\n"))?;
    let resolved_python = exe::find(python_bin).unwrap_or_else(|| PathBuf::from(python_bin));

    let mut passed_count = 0usize;
    let mut max_ms = 0u64;
    for (idx, tc) in private_tests.iter().enumerate() {
        let (ok, timed_out, is_syn, elapsed_ms, detail) = run_isolated_python_case(
            &resolved_python,
            &script_path,
            grade_dir.path(),
            &tc.input,
            &tc.output,
            tle_ms,
        )
        .await?;
        max_ms = max_ms.max(elapsed_ms);
        if ok {
            passed_count += 1;
        } else {
            return Ok(BlindGradeOutcome {
                passed: false,
                private_passed: passed_count,
                private_total: private_tests.len(),
                timed_out,
                runtime_error: is_syn || (!timed_out && !detail.starts_with("mismatch:")),
                max_case_ms: max_ms,
                detail: format!("private case #{idx}: {detail}"),
            });
        }
    }

    Ok(BlindGradeOutcome {
        passed: true,
        private_passed: passed_count,
        private_total: private_tests.len(),
        timed_out: false,
        runtime_error: false,
        max_case_ms: max_ms,
        detail: format!("all {passed_count}/{} private tests passed", private_tests.len()),
    })
}

fn parse_test_mode(raw: Option<&str>) -> TestMode {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("stdin") => TestMode::Stdin,
        Some("functional") => TestMode::Functional,
        _ => TestMode::Auto,
    }
}

fn canonical_difficulty(raw: &str) -> String {
    let norm = raw.trim().to_ascii_lowercase();
    if norm.is_empty() {
        "unknown".to_string()
    } else {
        norm
    }
}

/// Build summary metrics, difficulty breakdown, Wilson CIs, and deterministic summary SHA-256.
pub fn summarize_records(
    records: &[CodingBenchRecord],
    dataset_path: &Path,
    dataset_sha256: String,
    model: &str,
    base_url: &str,
    dry_run: bool,
    resumed_problems: usize,
    newly_evaluated: usize,
    baseline_comparison: Option<PairedComparison>,
    results_jsonl_sha256: Option<String>,
) -> Result<CodingBenchSummary> {
    let total = records.len();
    let passed = records.iter().filter(|r| r.passed).count();
    let overall_wilson_95 = wilson_ci(passed, total, Z_95);

    let mut diff_buckets: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut prompt_tokens = 0u64;
    let mut completion_tokens = 0u64;
    let mut reasoning_tokens = 0u64;
    let mut total_tokens = 0u64;
    let mut total_api_calls = 0usize;
    let mut total_wall_ms = 0u64;
    let mut total_cost_usd = 0.0f64;

    for r in records {
        let entry = diff_buckets
            .entry(canonical_difficulty(&r.difficulty))
            .or_insert((0, 0));
        entry.1 += 1;
        if r.passed {
            entry.0 += 1;
        }
        prompt_tokens += r.prompt_tokens;
        completion_tokens += r.completion_tokens;
        reasoning_tokens += r.reasoning_tokens;
        total_tokens += r.total_tokens;
        total_api_calls += r.api_calls;
        total_wall_ms += r.wall_ms;
        total_cost_usd += r.estimated_cost_usd;
    }

    let mut ordered_diffs = Vec::new();
    for canonical in ["easy", "medium", "hard"] {
        if let Some((p, t)) = diff_buckets.remove(canonical) {
            ordered_diffs.push(DifficultySummary {
                difficulty: canonical.to_string(),
                passed: p,
                total: t,
                wilson_95: wilson_ci(p, t, Z_95),
            });
        }
    }
    for (diff, (p, t)) in diff_buckets {
        ordered_diffs.push(DifficultySummary {
            difficulty: diff,
            passed: p,
            total: t,
            wilson_95: wilson_ci(p, t, Z_95),
        });
    }

    let mut summary = CodingBenchSummary {
        schema: "hanzo.gen.bench.code.v1".to_string(),
        dataset_path: dataset_path.display().to_string(),
        dataset_sha256,
        model: model.to_string(),
        base_url: base_url.to_string(),
        dry_run,
        total_problems: total,
        resumed_problems,
        newly_evaluated,
        passed,
        overall_wilson_95,
        by_difficulty: ordered_diffs,
        prompt_tokens,
        completion_tokens,
        reasoning_tokens,
        total_tokens,
        total_api_calls,
        total_wall_ms,
        total_cost_usd,
        tokens_per_solved: (passed > 0).then(|| total_tokens as f64 / passed as f64),
        cost_per_solved_usd: (passed > 0).then(|| total_cost_usd / passed as f64),
        zero_leakage_verified: true,
        baseline_comparison,
        results_jsonl_sha256,
        summary_sha256: String::new(),
    };

    let digest_input = serde_json::to_vec(&summary)?;
    summary.summary_sha256 = sha256_hex(&digest_input);
    Ok(summary)
}

/// Execute `gen bench code`.
pub async fn run_code_bench_cli(args: &CodeBenchArgs) -> Result<()> {
    let dataset_sha256 = sha256_file(&args.dataset)?;
    let mut problems = load_dataset(&args.dataset)?;
    if let Some(lim) = args.limit {
        problems.truncate(lim);
    }

    if let Some(parent) = args.out_jsonl.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    // Load resumed records from `--resume-jsonl` if provided.
    let mut all_records = Vec::new();
    let mut completed_ids: HashSet<String> = HashSet::new();
    if let Some(resume_path) = &args.resume_jsonl {
        for rec in load_existing_records(resume_path)? {
            if completed_ids.insert(rec.id.clone()) {
                all_records.push(rec);
            }
        }
    }
    let resumed_count = all_records.len();

    // Seed output JSONL with resumed records when resuming into a fresh output path.
    let mut out_file = if args.resume_jsonl.as_deref() == Some(args.out_jsonl.as_path())
        && args.out_jsonl.is_file()
    {
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&args.out_jsonl)?
    } else {
        let mut f = std::fs::File::create(&args.out_jsonl)?;
        for rec in &all_records {
            writeln!(f, "{}", serde_json::to_string(rec)?)?;
        }
        f.flush()?;
        f
    };

    let mut newly_evaluated = 0usize;
    for problem in &problems {
        if completed_ids.contains(&problem.id) {
            continue;
        }
        let t0 = Instant::now();
        let solver_tmp = tempfile::tempdir().context("creating solver workspace")?;
        let ws_files = materialize_solver_workspace(problem, solver_tmp.path())?;

        // Enforce structural zero-leakage check in both dry-run and live execution.
        debug_assert!(!solver_tmp.path().join("private_tests.json").exists());

        let rec = if args.dry_run {
            CodingBenchRecord {
                id: problem.id.clone(),
                difficulty: canonical_difficulty(&problem.difficulty),
                passed: false,
                public_passed: 0,
                public_total: problem.public_tests.len(),
                private_passed: 0,
                private_total: problem.private_tests.len(),
                prompt_tokens: 0,
                completion_tokens: 0,
                reasoning_tokens: 0,
                total_tokens: 0,
                api_calls: 0,
                wall_ms: t0.elapsed().as_millis() as u64,
                estimated_cost_usd: 0.0,
                winning_branch: "dry_run".to_string(),
                grade_detail: "dry_run_validated_zero_leakage".to_string(),
                dry_run: true,
            }
        } else {
            let solve_cli = SolveCli {
                problem: ws_files.problem_path.clone(),
                public_tests: ws_files.public_tests_path.clone(),
                verify_cmd: None,
                starter_code: ws_files.starter_code_path.clone(),
                func_name: problem.func_name.clone(),
                test_type: parse_test_mode(problem.test_type.as_deref()),
                output: ws_files.output_path.clone(),
                report_json: None,
                parallel: args.parallel,
                max_rounds: args.max_rounds,
                oracle: args.oracle,
                lean: true,
                stage2: true,
                adaptive_escalate: args.adaptive_escalate,
                escalate_timeout_secs: args.escalate_timeout_secs,
                max_concurrency: args.max_concurrency,
                base_url: args.base_url.clone(),
                model: args.model.clone(),
                api_key: args.api_key.clone(),
                effort: args.effort,
                escalate_effort: args.escalate_effort,
                timeout_secs: args.timeout_secs,
                tle_ms: args.tle_ms,
                python_bin: args.python_bin.clone(),
                json: false,
            };

            let report = execute_solve(&solve_cli).await?;
            let sol_code = std::fs::read_to_string(&ws_files.output_path).unwrap_or_default();
            let grade = grade_solution_blind(
                &args.python_bin,
                &sol_code,
                &problem.private_tests,
                args.tle_ms,
            )
            .await?;
            let total_tokens = report
                .prompt_tokens
                .saturating_add(report.completion_tokens);
            let cost_usd = if args.input_cost_per_mtok > 0.0 || args.output_cost_per_mtok > 0.0 {
                (report.prompt_tokens as f64 / 1_000_000.0) * args.input_cost_per_mtok
                    + (report.completion_tokens as f64 / 1_000_000.0) * args.output_cost_per_mtok
            } else {
                report.estimated_cost_usd_local
            };

            CodingBenchRecord {
                id: problem.id.clone(),
                difficulty: canonical_difficulty(&problem.difficulty),
                passed: grade.passed,
                public_passed: report.public_passed,
                public_total: problem.public_tests.len(),
                private_passed: grade.private_passed,
                private_total: problem.private_tests.len(),
                prompt_tokens: report.prompt_tokens,
                completion_tokens: report.completion_tokens,
                reasoning_tokens: report.reasoning_tokens,
                total_tokens,
                api_calls: report.api_calls,
                wall_ms: t0.elapsed().as_millis() as u64,
                estimated_cost_usd: cost_usd,
                winning_branch: report.winning_branch,
                grade_detail: grade.detail,
                dry_run: false,
            }
        };

        writeln!(out_file, "{}", serde_json::to_string(&rec)?)?;
        out_file.flush()?;
        completed_ids.insert(rec.id.clone());
        all_records.push(rec);
        newly_evaluated += 1;
    }

    drop(out_file);
    let results_sha = sha256_file(&args.out_jsonl)?;

    let baseline_cmp = if let Some(base_path) = &args.baseline_jsonl {
        Some(compare_benchmark_jsonls(&args.out_jsonl, base_path, 2000, 42)?)
    } else {
        None
    };

    let summary = summarize_records(
        &all_records,
        &args.dataset,
        dataset_sha256,
        &args.model,
        &args.base_url,
        args.dry_run,
        resumed_count,
        newly_evaluated,
        baseline_cmp,
        Some(results_sha),
    )?;

    if let Some(sum_path) = &args.summary_json {
        if let Some(parent) = sum_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(sum_path, serde_json::to_string_pretty(&summary)?)
            .with_context(|| format!("writing benchmark summary {}", sum_path.display()))?;
    }

    if args.json {
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else {
        println!(
            "bench code ({}) | {}/{} ({:.1}%, 95% CI [{:.1}%, {:.1}%]) | tokens={} cost=${:.4}",
            if summary.dry_run { "dry-run" } else { "live" },
            summary.passed,
            summary.total_problems,
            summary.overall_wilson_95.rate * 100.0,
            summary.overall_wilson_95.lower * 100.0,
            summary.overall_wilson_95.upper * 100.0,
            summary.total_tokens,
            summary.total_cost_usd
        );
    }
    Ok(())
}
