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
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::Args;
use rand::seq::SliceRandom;
use rand::SeedableRng;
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
    /// Source platform (for example `leetcode`, `atcoder`, `codeforces`).
    #[serde(default)]
    pub platform: Option<String>,
    /// Contest date as given by the dataset.
    #[serde(default)]
    pub contest_date: Option<String>,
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

/// Verdict of one private test case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Pass,
    WrongAnswer,
    RuntimeError,
    SyntaxError,
    Timeout,
    /// Not executed because the grading budget ran out.
    NotRun,
}

/// One private test case result: verdict and elapsed milliseconds.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaseVerdict {
    pub verdict: Verdict,
    pub ms: u64,
}

/// Blind grading outcome against `private_tests`.
///
/// Every private test is executed unless the grading budget runs out. A problem passes only
/// when all `private_total` tests ran and passed; `partial` marks a run that did not grade all.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlindGradeOutcome {
    pub passed: bool,
    pub private_passed: usize,
    pub private_total: usize,
    /// Tests actually executed (`graded K of N`).
    pub private_graded: usize,
    pub partial: bool,
    pub verdicts: Vec<CaseVerdict>,
    pub timed_out: bool,
    pub runtime_error: bool,
    pub max_case_ms: u64,
    pub detail: String,
}

/// Canonical per-problem result row written to `--out-jsonl`.
///
/// A row pins what ran (tool commit and executable hash, model, problem) and what was graded
/// (candidate hash with the code in a sidecar file, every per-test verdict), so a third party
/// can re-grade it.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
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
    /// `graded`, `gen_error`, `gen_timeout`, `ungradable_functional`, `no_private_tests`, `dry_run`.
    #[serde(default)]
    pub outcome: String,
    /// Fewer private tests were graded than exist (or none could be): never a pass.
    #[serde(default)]
    pub partial: bool,
    #[serde(default)]
    pub private_graded: usize,
    #[serde(default)]
    pub private_verdicts: Vec<CaseVerdict>,
    /// SHA-256 of the exact source that was graded (empty when no code was produced).
    #[serde(default)]
    pub candidate_sha256: String,
    /// Sidecar file holding that source, relative to the results JSONL's directory.
    #[serde(default)]
    pub candidate_file: String,
    #[serde(default)]
    pub gen_ms: u64,
    #[serde(default)]
    pub grade_ms: u64,
    /// Generation limits and grading limits, recorded separately.
    #[serde(default)]
    pub gen_timeout_secs: u64,
    #[serde(default)]
    pub gen_hard_limit_secs: u64,
    #[serde(default)]
    pub grade_tle_ms: u64,
    #[serde(default)]
    pub grade_budget_secs: u64,
    #[serde(default)]
    pub model: String,
    /// Model identifiers the endpoint reported in its responses.
    #[serde(default)]
    pub served_models: Vec<String>,
    #[serde(default)]
    pub platform: Option<String>,
    #[serde(default)]
    pub contest_date: Option<String>,
    #[serde(default)]
    pub tool_commit: String,
    #[serde(default)]
    pub exe_sha256: String,
}

/// What the generation phase produced for one problem.
#[derive(Debug, Clone, Default)]
pub struct GenOutcome {
    /// `ok`, `gen_error`, or `gen_timeout`.
    pub status: String,
    pub error: String,
    pub code: String,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: u64,
    pub api_calls: usize,
    pub public_passed: usize,
    pub estimated_cost_usd: f64,
    pub winning_branch: String,
    pub served_models: Vec<String>,
    pub gen_ms: u64,
}

/// Limits applied to generation and grading, which do not share an allowance.
#[derive(Debug, Clone)]
pub struct RunLimits {
    pub python_bin: String,
    pub gen_timeout_secs: u64,
    pub gen_hard_limit_secs: u64,
    pub grade_tle_ms: u64,
    pub grade_budget_secs: u64,
}

/// What produced the rows: the tool build and the model it was pointed at.
#[derive(Debug, Clone)]
pub struct RunProvenance {
    pub tool_commit: String,
    pub exe_sha256: String,
    pub model: String,
}

impl RunProvenance {
    pub fn current(model: &str) -> Result<Self> {
        let exe = std::env::current_exe().context("locating the running executable")?;
        Ok(Self {
            tool_commit: env!("HANZO_GEN_GIT_COMMIT").to_string(),
            exe_sha256: sha256_file(&exe)?,
            model: model.to_string(),
        })
    }
}

/// Per-difficulty accuracy summary with exact Wilson 95% CI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DifficultySummary {
    pub difficulty: String,
    pub passed: usize,
    pub total: usize,
    pub wilson_95: WilsonCi,
}

/// Population and picks for one platform x difficulty stratum.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StratumCount {
    pub platform: String,
    pub difficulty: String,
    pub population: usize,
    pub selected: usize,
}

/// How the problems were chosen, with everything needed to reproduce the choice.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Selection {
    /// `full`, `stratified_sample`, or `first_n` (file order).
    pub mode: String,
    pub seed: Option<u64>,
    pub requested: Option<usize>,
    pub population: usize,
    pub strata: Vec<StratumCount>,
    pub selected_ids: Vec<String>,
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
    /// True only when every workspace handed to the solver was scanned and held no private test.
    pub zero_leakage_verified: bool,
    /// Rows graded on fewer private tests than exist (counted as not passed).
    pub partial_problems: usize,
    /// Non-dry-run rows with no stored candidate (for example resumed legacy rows).
    pub unreplayable_rows: usize,
    pub tool_commit: String,
    pub exe_sha256: String,
    pub selection: Selection,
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
    /// Evaluate only the first N problems in file order (recorded as `first_n`; prefer `--sample`)
    #[arg(long, conflicts_with = "sample")]
    pub limit: Option<usize>,
    /// Evaluate a seeded sample of N problems, stratified across platform and difficulty
    /// with every stratum represented. Omit both flags to run the full set.
    #[arg(long)]
    pub sample: Option<usize>,
    /// Seed for `--sample`
    #[arg(long, default_value_t = 42)]
    pub sample_seed: u64,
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
    /// Per-problem solve wall timeout in seconds (generation only)
    #[arg(long, default_value_t = 150)]
    pub timeout_secs: u64,
    /// Hard cap in seconds on one whole generation call, including escalation waves;
    /// a problem that hits it is recorded as `gen_timeout` and never graded as a pass
    #[arg(long, default_value_t = 600)]
    pub gen_hard_limit_secs: u64,
    /// Per-test TLE timeout in milliseconds for solver verification & blind grading
    #[arg(long, default_value_t = 1500)]
    pub tle_ms: u64,
    /// Total wall budget in seconds for grading one problem's private tests (separate from
    /// generation); tests left unrun when it ends make the row partial, never a pass
    #[arg(long, default_value_t = 600)]
    pub grade_budget_secs: u64,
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

/// Exact source text the grader executes and the sidecar stores.
pub fn graded_source(solution_code: &str) -> String {
    if solution_code.ends_with('\n') {
        solution_code.to_string()
    } else {
        format!("{solution_code}\n")
    }
}

fn no_grade(total: usize, detail: &str) -> BlindGradeOutcome {
    BlindGradeOutcome {
        passed: false,
        private_passed: 0,
        private_total: total,
        private_graded: 0,
        partial: total > 0,
        verdicts: Vec::new(),
        timed_out: false,
        runtime_error: false,
        max_case_ms: 0,
        detail: detail.into(),
    }
}

/// Blindly grade `solution_code` against EVERY private test in a fresh isolated directory.
///
/// A timeout, a non-zero exit, or a test that did not run is never a pass. `budget` bounds the
/// whole grading phase; tests it leaves unrun are `NotRun` and make the outcome `partial`.
pub async fn grade_solution_blind(
    python_bin: &str,
    solution_code: &str,
    private_tests: &[PublicTestCase],
    tle_ms: u64,
    budget: Duration,
) -> Result<BlindGradeOutcome> {
    if solution_code.trim().is_empty() {
        return Ok(no_grade(private_tests.len(), "empty solution"));
    }
    if private_tests.is_empty() {
        return Ok(no_grade(0, "no private tests provided"));
    }

    let grade_dir = tempfile::tempdir().context("creating blind grading tempdir")?;
    let script_path = grade_dir.path().join("blind_solution.py");
    std::fs::write(&script_path, graded_source(solution_code))?;
    let resolved_python = exe::find(python_bin).unwrap_or_else(|| PathBuf::from(python_bin));

    let started = Instant::now();
    let mut verdicts = Vec::with_capacity(private_tests.len());
    let mut passed_count = 0usize;
    let mut max_ms = 0u64;
    let mut timed_out_any = false;
    let mut runtime_error_any = false;
    let mut first_fail: Option<String> = None;
    for (idx, tc) in private_tests.iter().enumerate() {
        if started.elapsed() >= budget {
            verdicts.push(CaseVerdict {
                verdict: Verdict::NotRun,
                ms: 0,
            });
            continue;
        }
        let verdict = match run_isolated_python_case(
            &resolved_python,
            &script_path,
            grade_dir.path(),
            &tc.input,
            &tc.output,
            tle_ms,
        )
        .await
        {
            Ok((true, _, _, ms, _)) => CaseVerdict {
                verdict: Verdict::Pass,
                ms,
            },
            Ok((false, true, _, ms, detail)) => {
                first_fail.get_or_insert(format!("private case #{idx}: {detail}"));
                CaseVerdict {
                    verdict: Verdict::Timeout,
                    ms,
                }
            }
            Ok((false, false, true, ms, detail)) => {
                first_fail.get_or_insert(format!("private case #{idx}: {detail}"));
                CaseVerdict {
                    verdict: Verdict::SyntaxError,
                    ms,
                }
            }
            Ok((false, false, false, ms, detail)) => {
                first_fail.get_or_insert(format!("private case #{idx}: {detail}"));
                CaseVerdict {
                    verdict: if detail.starts_with("mismatch:") {
                        Verdict::WrongAnswer
                    } else {
                        Verdict::RuntimeError
                    },
                    ms,
                }
            }
            Err(e) => {
                first_fail.get_or_insert(format!("private case #{idx}: harness error: {e}"));
                CaseVerdict {
                    verdict: Verdict::RuntimeError,
                    ms: 0,
                }
            }
        };
        max_ms = max_ms.max(verdict.ms);
        match verdict.verdict {
            Verdict::Pass => passed_count += 1,
            Verdict::Timeout => timed_out_any = true,
            Verdict::SyntaxError | Verdict::RuntimeError => runtime_error_any = true,
            Verdict::WrongAnswer | Verdict::NotRun => {}
        }
        verdicts.push(verdict);
    }

    let total = private_tests.len();
    let graded = verdicts
        .iter()
        .filter(|v| v.verdict != Verdict::NotRun)
        .count();
    let partial = graded < total;
    let passed = !partial && passed_count == total;
    let detail = if passed {
        format!("all {passed_count}/{total} private tests passed")
    } else if partial {
        format!(
            "graded {graded} of {total} private tests, {passed_count} passed; grading budget ended: not a pass"
        )
    } else {
        format!(
            "{passed_count}/{total} private tests passed; {}",
            first_fail.unwrap_or_default()
        )
    };
    Ok(BlindGradeOutcome {
        passed,
        private_passed: passed_count,
        private_total: total,
        private_graded: graded,
        partial,
        verdicts,
        timed_out: timed_out_any,
        runtime_error: runtime_error_any,
        max_case_ms: max_ms,
        detail,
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

/// Everything `summarize_records` needs besides the rows.
pub struct SummaryInputs<'a> {
    pub dataset_path: &'a Path,
    pub dataset_sha256: String,
    pub base_url: &'a str,
    pub dry_run: bool,
    pub resumed_problems: usize,
    pub newly_evaluated: usize,
    pub baseline_comparison: Option<PairedComparison>,
    pub results_jsonl_sha256: Option<String>,
    pub provenance: &'a RunProvenance,
    pub selection: Selection,
    pub zero_leakage_verified: bool,
}

/// Build summary metrics, difficulty breakdown, Wilson CIs, and deterministic summary SHA-256.
pub fn summarize_records(
    records: &[CodingBenchRecord],
    inputs: SummaryInputs<'_>,
) -> Result<CodingBenchSummary> {
    let SummaryInputs {
        dataset_path,
        dataset_sha256,
        base_url,
        dry_run,
        resumed_problems,
        newly_evaluated,
        baseline_comparison,
        results_jsonl_sha256,
        provenance,
        selection,
        zero_leakage_verified,
    } = inputs;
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
        model: provenance.model.clone(),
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
        zero_leakage_verified,
        partial_problems: records.iter().filter(|r| r.partial).count(),
        unreplayable_rows: records
            .iter()
            .filter(|r| !r.dry_run && r.candidate_sha256.is_empty() && r.outcome != "gen_error" && r.outcome != "gen_timeout")
            .count(),
        tool_commit: provenance.tool_commit.clone(),
        exe_sha256: provenance.exe_sha256.clone(),
        selection,
        baseline_comparison,
        results_jsonl_sha256,
        summary_sha256: String::new(),
    };

    let digest_input = serde_json::to_vec(&summary)?;
    summary.summary_sha256 = sha256_hex(&digest_input);
    Ok(summary)
}

/// Stratum key: platform (or `unknown`) and canonical difficulty.
fn stratum_key(p: &CodingBenchProblem) -> (String, String) {
    let platform = p
        .platform
        .as_deref()
        .map(|x| x.trim().to_ascii_lowercase())
        .filter(|x| !x.is_empty())
        .unwrap_or_else(|| "unknown".to_string());
    (platform, canonical_difficulty(&p.difficulty))
}

/// Choose which problems run and record how.
///
/// - no flag: the full set;
/// - `--sample N`: seeded, stratified by platform x difficulty, every stratum represented
///   (errors when N is below the number of strata), remaining slots by highest averages;
/// - `--limit N`: first N in file order, recorded as such.
pub fn select_problems(
    all: Vec<CodingBenchProblem>,
    limit: Option<usize>,
    sample: Option<usize>,
    seed: u64,
) -> Result<(Vec<CodingBenchProblem>, Selection)> {
    let population = all.len();
    let mut strata_pop: BTreeMap<(String, String), Vec<usize>> = BTreeMap::new();
    for (i, p) in all.iter().enumerate() {
        strata_pop.entry(stratum_key(p)).or_default().push(i);
    }
    let count_rows = |chosen: &HashSet<usize>| -> Vec<StratumCount> {
        strata_pop
            .iter()
            .map(|((platform, difficulty), idxs)| StratumCount {
                platform: platform.clone(),
                difficulty: difficulty.clone(),
                population: idxs.len(),
                selected: idxs.iter().filter(|i| chosen.contains(i)).count(),
            })
            .collect()
    };

    let (mode, requested, chosen): (&str, Option<usize>, HashSet<usize>) = match (sample, limit) {
        (Some(n), _) if n < population => {
            let k = strata_pop.len();
            anyhow::ensure!(
                n >= k,
                "--sample {n} is smaller than the {k} platform x difficulty strata; every stratum must be represented"
            );
            let keys: Vec<&(String, String)> = strata_pop.keys().collect();
            let mut quota: Vec<usize> = vec![1; k];
            for _ in 0..(n - k) {
                // Highest averages: next slot goes to the stratum with the largest pop/(q+1).
                let mut best: Option<usize> = None;
                for i in 0..k {
                    let pop = strata_pop[keys[i]].len();
                    if quota[i] >= pop {
                        continue;
                    }
                    let better = match best {
                        None => true,
                        Some(b) => {
                            let pb = strata_pop[keys[b]].len();
                            // pop_i/(q_i+1) > pop_b/(q_b+1), cross-multiplied; ties keep the earlier key.
                            pop * (quota[b] + 1) > pb * (quota[i] + 1)
                        }
                    };
                    if better {
                        best = Some(i);
                    }
                }
                match best {
                    Some(i) => quota[i] += 1,
                    None => break,
                }
            }
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
            let mut chosen = HashSet::new();
            for (i, key) in keys.iter().enumerate() {
                let mut idxs = strata_pop[*key].clone();
                idxs.sort_by(|a, b| all[*a].id.cmp(&all[*b].id));
                idxs.shuffle(&mut rng);
                chosen.extend(idxs.into_iter().take(quota[i]));
            }
            ("stratified_sample", Some(n), chosen)
        }
        (Some(n), _) => ("full", Some(n), (0..population).collect()),
        (None, Some(n)) => (
            "first_n",
            Some(n),
            (0..population.min(n)).collect(),
        ),
        (None, None) => ("full", None, (0..population).collect()),
    };

    let strata = count_rows(&chosen);
    let picked: Vec<CodingBenchProblem> = all
        .into_iter()
        .enumerate()
        .filter(|(i, _)| chosen.contains(i))
        .map(|(_, p)| p)
        .collect();
    let selection = Selection {
        mode: mode.to_string(),
        seed: (mode == "stratified_sample").then_some(seed),
        requested,
        population,
        strata,
        selected_ids: picked.iter().map(|p| p.id.clone()).collect(),
    };
    Ok((picked, selection))
}

fn is_functional(problem: &CodingBenchProblem) -> bool {
    problem.func_name.is_some()
        || matches!(parse_test_mode(problem.test_type.as_deref()), TestMode::Functional)
        || problem
            .public_tests
            .iter()
            .chain(problem.private_tests.iter())
            .any(|t| t.testtype.as_deref() == Some("functional"))
}

/// Fail closed if any file in the solver workspace carries a private test the solver was not
/// also given as a public test. Returns the offending file names.
pub fn workspace_leaks(problem: &CodingBenchProblem, solver_ws: &Path) -> Result<Vec<String>> {
    let mut leaks = Vec::new();
    for entry in std::fs::read_dir(solver_ws)? {
        let path = entry?.path();
        if !path.is_file() {
            continue;
        }
        let body = String::from_utf8_lossy(&std::fs::read(&path)?).into_owned();
        for t in &problem.private_tests {
            let given_publicly = problem
                .public_tests
                .iter()
                .any(|q| q.input == t.input && q.output == t.output);
            let (i, o) = (t.input.trim(), t.output.trim());
            if given_publicly || i.len() + o.len() < 12 {
                continue;
            }
            if body.contains(i) && body.contains(o) {
                leaks.push(path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default());
                break;
            }
        }
    }
    Ok(leaks)
}

/// Grade a generated candidate and build the result row, storing the graded source in
/// `candidate_dir` under its SHA-256 so the row can be re-graded.
pub async fn finish_record(
    problem: &CodingBenchProblem,
    gen: &GenOutcome,
    limits: &RunLimits,
    prov: &RunProvenance,
    candidate_dir: &Path,
    results_dir: &Path,
) -> Result<CodingBenchRecord> {
    let t_grade = Instant::now();
    let source = graded_source(&gen.code);
    let has_code = !gen.code.trim().is_empty();
    let candidate_sha256 = if has_code { sha256_hex(source.as_bytes()) } else { String::new() };
    let mut candidate_file = String::new();
    if has_code {
        std::fs::create_dir_all(candidate_dir)?;
        let file = candidate_dir.join(format!("{candidate_sha256}.py"));
        std::fs::write(&file, &source)
            .with_context(|| format!("writing candidate {}", file.display()))?;
        candidate_file = file
            .strip_prefix(results_dir)
            .unwrap_or(&file)
            .to_string_lossy()
            .replace('\\', "/");
    }

    let (outcome, grade) = if gen.status == "gen_timeout" || gen.status == "gen_error" {
        let g = no_grade(problem.private_tests.len(), &gen.error);
        (gen.status.clone(), g)
    } else if is_functional(problem) {
        let g = no_grade(
            problem.private_tests.len(),
            "functional problems are not graded by the stdin grader",
        );
        ("ungradable_functional".to_string(), g)
    } else if problem.private_tests.is_empty() {
        ("no_private_tests".to_string(), no_grade(0, "no private tests provided"))
    } else {
        let g = grade_solution_blind(
            &limits.python_bin,
            &gen.code,
            &problem.private_tests,
            limits.grade_tle_ms,
            Duration::from_secs(limits.grade_budget_secs),
        )
        .await?;
        ("graded".to_string(), g)
    };
    let grade_ms = t_grade.elapsed().as_millis() as u64;

    Ok(CodingBenchRecord {
        id: problem.id.clone(),
        difficulty: canonical_difficulty(&problem.difficulty),
        passed: grade.passed,
        public_passed: gen.public_passed,
        public_total: problem.public_tests.len(),
        private_passed: grade.private_passed,
        private_total: problem.private_tests.len(),
        prompt_tokens: gen.prompt_tokens,
        completion_tokens: gen.completion_tokens,
        reasoning_tokens: gen.reasoning_tokens,
        total_tokens: gen.prompt_tokens.saturating_add(gen.completion_tokens),
        api_calls: gen.api_calls,
        wall_ms: gen.gen_ms.saturating_add(grade_ms),
        estimated_cost_usd: gen.estimated_cost_usd,
        winning_branch: gen.winning_branch.clone(),
        grade_detail: grade.detail,
        dry_run: false,
        outcome,
        partial: grade.partial,
        private_graded: grade.private_graded,
        private_verdicts: grade.verdicts,
        candidate_sha256,
        candidate_file,
        gen_ms: gen.gen_ms,
        grade_ms,
        gen_timeout_secs: limits.gen_timeout_secs,
        gen_hard_limit_secs: limits.gen_hard_limit_secs,
        grade_tle_ms: limits.grade_tle_ms,
        grade_budget_secs: limits.grade_budget_secs,
        model: prov.model.clone(),
        served_models: gen.served_models.clone(),
        platform: problem.platform.clone(),
        contest_date: problem.contest_date.clone(),
        tool_commit: prov.tool_commit.clone(),
        exe_sha256: prov.exe_sha256.clone(),
    })
}

/// Run `solve` on one problem under a hard generation limit.
async fn generate(args: &CodeBenchArgs, ws_files: &SolverWorkspaceFiles, problem: &CodingBenchProblem) -> GenOutcome {
    let t0 = Instant::now();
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
        escalate_effort: args.escalate_effort,
        base_url: args.base_url.clone(),
        model: args.model.clone(),
        api_key: args.api_key.clone(),
        effort: args.effort,
        timeout_secs: args.timeout_secs,
        tle_ms: args.tle_ms,
        python_bin: args.python_bin.clone(),
        json: false,
    };
    let limit = Duration::from_secs(args.gen_hard_limit_secs.max(1));
    match tokio::time::timeout(limit, execute_solve(&solve_cli)).await {
        Err(_) => GenOutcome {
            status: "gen_timeout".into(),
            error: format!("generation exceeded the {}s hard limit", limit.as_secs()),
            gen_ms: t0.elapsed().as_millis() as u64,
            ..Default::default()
        },
        Ok(Err(e)) => GenOutcome {
            status: "gen_error".into(),
            error: format!("solve failed: {e:#}"),
            gen_ms: t0.elapsed().as_millis() as u64,
            ..Default::default()
        },
        Ok(Ok(report)) => {
            let cost = if args.input_cost_per_mtok > 0.0 || args.output_cost_per_mtok > 0.0 {
                (report.prompt_tokens as f64 / 1_000_000.0) * args.input_cost_per_mtok
                    + (report.completion_tokens as f64 / 1_000_000.0) * args.output_cost_per_mtok
            } else {
                report.estimated_cost_usd_local
            };
            GenOutcome {
                status: "ok".into(),
                error: String::new(),
                code: std::fs::read_to_string(&ws_files.output_path).unwrap_or_default(),
                prompt_tokens: report.prompt_tokens,
                completion_tokens: report.completion_tokens,
                reasoning_tokens: report.reasoning_tokens,
                api_calls: report.api_calls,
                public_passed: report.public_passed,
                estimated_cost_usd: cost,
                winning_branch: report.winning_branch,
                served_models: report.served_models,
                gen_ms: t0.elapsed().as_millis() as u64,
            }
        }
    }
}

/// Execute `gen bench code`.
pub async fn run_code_bench_cli(args: &CodeBenchArgs) -> Result<()> {
    let dataset_sha256 = sha256_file(&args.dataset)?;
    let (problems, selection) = select_problems(
        load_dataset(&args.dataset)?,
        args.limit,
        args.sample,
        args.sample_seed,
    )?;
    let prov = RunProvenance::current(&args.model)?;
    let limits = RunLimits {
        python_bin: args.python_bin.clone(),
        gen_timeout_secs: args.timeout_secs,
        gen_hard_limit_secs: args.gen_hard_limit_secs,
        grade_tle_ms: args.tle_ms,
        grade_budget_secs: args.grade_budget_secs,
    };

    if let Some(parent) = args.out_jsonl.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let results_dir = args
        .out_jsonl
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let candidate_dir = {
        let mut name = args
            .out_jsonl
            .file_name()
            .map(|n| n.to_os_string())
            .unwrap_or_default();
        name.push(".candidates");
        results_dir.join(name)
    };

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

        // Structural zero-leakage check in release and debug, dry-run and live.
        let leaks = workspace_leaks(problem, solver_tmp.path())?;
        anyhow::ensure!(
            leaks.is_empty(),
            "problem {}: private tests found in solver workspace files {leaks:?}",
            problem.id
        );

        let rec = if args.dry_run {
            CodingBenchRecord {
                id: problem.id.clone(),
                difficulty: canonical_difficulty(&problem.difficulty),
                public_total: problem.public_tests.len(),
                private_total: problem.private_tests.len(),
                wall_ms: t0.elapsed().as_millis() as u64,
                winning_branch: "dry_run".to_string(),
                grade_detail: "dry_run_validated_zero_leakage".to_string(),
                dry_run: true,
                outcome: "dry_run".into(),
                model: prov.model.clone(),
                platform: problem.platform.clone(),
                contest_date: problem.contest_date.clone(),
                tool_commit: prov.tool_commit.clone(),
                exe_sha256: prov.exe_sha256.clone(),
                ..Default::default()
            }
        } else {
            let gen = generate(args, &ws_files, problem).await;
            finish_record(problem, &gen, &limits, &prov, &candidate_dir, &results_dir).await?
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
        SummaryInputs {
            dataset_path: &args.dataset,
            dataset_sha256,
            base_url: &args.base_url,
            dry_run: args.dry_run,
            resumed_problems: resumed_count,
            newly_evaluated,
            baseline_comparison: baseline_cmp,
            results_jsonl_sha256: Some(results_sha),
            provenance: &prov,
            selection,
            zero_leakage_verified: true,
        },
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
