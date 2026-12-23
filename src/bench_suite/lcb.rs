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
// Stdio imported inside functions as needed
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
    /// `graded`, `gen_error`, `gen_timeout`, `ungradable_functional` (functional problem with no
    /// `func_name`), `no_private_tests`, `dry_run`.
    #[serde(default)]
    pub outcome: String,
    /// Fewer private tests were graded than exist (or none could be): never a pass.
    #[serde(default)]
    pub partial: bool,
    #[serde(default)]
    pub private_graded: usize,
    /// Private tests present in the dataset row (compare with `private_graded`).
    #[serde(default)]
    pub private_loaded: usize,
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
    #[serde(default)]
    pub oracle_valid: bool,
    #[serde(default)]
    pub oracle_pairs: usize,
    #[serde(default)]
    pub oracle_dual_checked: bool,
    #[serde(default)]
    pub oracle_dual_verified: bool,
    #[serde(default)]
    pub oracle_dual_replaced: bool,
    #[serde(default)]
    pub oracle_dual_disagreements: usize,
    #[serde(default)]
    pub medium_diff_checked: bool,
    #[serde(default)]
    pub medium_diff_agreed: bool,
    #[serde(default)]
    pub medium_diff_disagreements: usize,
    #[serde(default)]
    pub max_valid: bool,
    #[serde(default)]
    pub early_cancelled: bool,
    #[serde(default)]
    pub consensus_won: bool,
    #[serde(default)]
    pub wave2_escalated: bool,
    #[serde(default)]
    pub adjudicator_ran: bool,
    #[serde(default)]
    pub adjudicator_resolved: bool,
    #[serde(default)]
    pub stage2_ran: bool,
    #[serde(default)]
    pub stage2_improved: bool,
    #[serde(default)]
    pub winning_round: usize,
    #[serde(default)]
    pub max_wall_ms: u64,
    #[serde(default)]
    pub verified_all: bool,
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
    pub oracle_valid: bool,
    pub oracle_pairs: usize,
    pub oracle_dual_checked: bool,
    pub oracle_dual_verified: bool,
    pub oracle_dual_replaced: bool,
    pub oracle_dual_disagreements: usize,
    pub medium_diff_checked: bool,
    pub medium_diff_agreed: bool,
    pub medium_diff_disagreements: usize,
    pub max_valid: bool,
    pub early_cancelled: bool,
    pub consensus_won: bool,
    pub wave2_escalated: bool,
    pub adjudicator_ran: bool,
    pub adjudicator_resolved: bool,
    pub stage2_ran: bool,
    pub stage2_improved: bool,
    pub winning_round: usize,
    pub max_wall_ms: u64,
    pub verified_all: bool,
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
    /// Private tests present in the dataset rows, and how many were actually executed.
    pub private_tests_loaded: usize,
    pub private_tests_graded: usize,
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
    /// Optional deterministic stratified selection: first N problems per difficulty (`easy`, `medium`, `hard`) sorted by question_id
    #[arg(long)]
    pub per_diff: Option<usize>,
    /// Optional comma-separated list of task IDs or question IDs to evaluate
    #[arg(long)]
    pub task_ids: Option<String>,
    /// Optional cap on number of private tests graded per problem (e.g. 25 for LiveCodeBench v6)
    #[arg(long)]
    pub max_private_tests: Option<usize>,
    /// Optional per-test timeout in ms for blind grading (defaults to --tle-ms)
    #[arg(long)]
    pub grade_tle_ms: Option<u64>,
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

/// Parse a coding benchmark dataset JSONL file (supports both standard `CodingBenchProblem`
/// JSONL and raw LiveCodeBench `test6.jsonl` with base64+zlib+pickle `private_test_cases`).
pub fn load_dataset(path: &Path) -> Result<Vec<CodingBenchProblem>> {
    let body = std::fs::read_to_string(path)
        .with_context(|| format!("reading dataset JSONL {}", path.display()))?;
    let mut problems = Vec::new();
    for (idx, line) in body.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: serde_json::Value = serde_json::from_str(trimmed)
            .with_context(|| format!("parsing dataset {} line {}", path.display(), idx + 1))?;
        // Official LiveCodeBench rows are read as they are; no conversion step in between.
        let p: CodingBenchProblem = if crate::bench_suite::official::is_official_row(&row) {
            crate::bench_suite::official::problem_from_official_row(&row)
                .with_context(|| format!("dataset {} line {}", path.display(), idx + 1))?
        } else {
            serde_json::from_value(row)
                .with_context(|| format!("parsing dataset {} line {}", path.display(), idx + 1))?
        };
        problems.push(p);
    }
    Ok(problems)
}

/// Deterministically select the first `per_diff` problems per difficulty (`easy`, `medium`, `hard`)
/// sorted ascending by `question_id` (matching LiveCodeBench v6 stratified-36 exactly).
pub fn stratify_by_difficulty(
    problems: Vec<CodingBenchProblem>,
    per_diff: usize,
) -> Vec<CodingBenchProblem> {
    let mut buckets: BTreeMap<String, Vec<CodingBenchProblem>> = BTreeMap::new();
    for p in problems {
        let d = canonical_difficulty(&p.difficulty);
        buckets.entry(d).or_default().push(p);
    }
    let mut out = Vec::new();
    for diff in ["easy", "medium", "hard"] {
        if let Some(mut rows) = buckets.remove(diff) {
            rows.sort_by(|a, b| {
                let qa = a.id.strip_prefix("lcbv6_").unwrap_or(&a.id);
                let qb = b.id.strip_prefix("lcbv6_").unwrap_or(&b.id);
                qa.cmp(qb)
            });
            rows.truncate(per_diff);
            out.extend(rows);
        }
    }
    out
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

/// Decode a LiveCodeBench `private_test_cases` payload (plain JSON or base64+zlib+pickled str)
/// using the strict single-string pickle decoder in [`crate::bench_suite::official`].
pub fn decode_lcb_private_tests(raw: &str) -> Result<Vec<PublicTestCase>> {
    crate::bench_suite::official::decode_private_tests(raw)
}

/// Grade both public and private tests in either stdin or functional mode using the strict
/// isolated official grader. Returns `(public_passed, private_grade_outcome)`.
#[allow(clippy::too_many_arguments)]
pub async fn grade_solution_blind_with_mode(
    python_bin: &str,
    solution_code: &str,
    public_tests: &[PublicTestCase],
    private_tests: &[PublicTestCase],
    mode: TestMode,
    func_name: Option<&str>,
    per_test_tle_ms: u64,
    max_private_tests: Option<usize>,
) -> Result<(usize, BlindGradeOutcome)> {
    let grade_mode = match mode {
        TestMode::Functional => match func_name.map(str::trim).filter(|n| !n.is_empty()) {
            Some(n) => GradeMode::Functional {
                func_name: n.to_string(),
            },
            None => {
                return Ok((
                    0,
                    no_grade(private_tests.len(), "functional problem has no func_name"),
                ));
            }
        },
        TestMode::Stdin => GradeMode::Stdin,
        TestMode::Auto => match func_name.map(str::trim).filter(|n| !n.is_empty()) {
            Some(n) => GradeMode::Functional {
                func_name: n.to_string(),
            },
            None => GradeMode::Stdin,
        },
    };
    let budget = Duration::from_secs(120);
    let pub_passed = if public_tests.is_empty() {
        0
    } else {
        grade_blind(python_bin, &grade_mode, solution_code, public_tests, per_test_tle_ms, budget)
            .await?
            .private_passed
    };
    let priv_slice = match max_private_tests {
        Some(cap) => &private_tests[..private_tests.len().min(cap)],
        None => private_tests,
    };
    let priv_grade =
        grade_blind(python_bin, &grade_mode, solution_code, priv_slice, per_test_tle_ms, budget)
            .await?;
    Ok((pub_passed, priv_grade))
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

/// How a candidate is executed against one test.
#[derive(Debug, Clone)]
pub enum GradeMode {
    /// Whole program: test input on stdin, expected stdout compared after whitespace
    /// normalisation.
    Stdin,
    /// `class Solution` method `func_name` called with the JSON-decoded argument lines.
    Functional { func_name: String },
}

/// Header the public LiveCodeBench checker prepends to call-based candidates
/// (`lcb_runner/evaluation/testing_util.py`, `import_string`). Here it is inserted after any
/// module docstring and `__future__` imports instead of before them.
const FUNCTIONAL_GRADER_PREAMBLE: &str = "from string import *\nfrom re import *\nfrom datetime import *\nfrom collections import *\nfrom heapq import *\nfrom bisect import *\nfrom copy import *\nfrom math import *\nfrom random import *\nfrom statistics import *\nfrom itertools import *\nfrom functools import *\nfrom operator import *\nfrom io import *\nfrom sys import *\nfrom json import *\nfrom builtins import *\nfrom typing import *\nimport string\nimport re\nimport datetime\nimport collections\nimport heapq\nimport bisect\nimport copy\nimport math\nimport random\nimport statistics\nimport itertools\nimport functools\nimport operator\nimport io\nimport sys\nimport json\nsys.setrecursionlimit(50000)\n";

/// Runs ONE call-based test in its own interpreter and prints one JSON result line.
///
/// Semantics follow the public LiveCodeBench `grade_call_based`: the target is `Solution()` when
/// the source contains `class Solution`, else the module; each input line is one `json.loads`
/// argument; the expected output is `json.loads`; a returned tuple becomes a list (top level
/// only) and the result must satisfy Python `==` with the decoded expected value (no float
/// tolerance, nested tuples stay tuples). A candidate's own prints go to the null device so they
/// cannot forge the result line.
const FUNCTIONAL_CASE_PY: &str = r#"import json, os, sys, types

def main():
    src_path, fn_name = sys.argv[1], sys.argv[2]
    case = json.loads(sys.stdin.read())
    real = sys.stdout
    sys.stdout = open(os.devnull, "w")

    def out(verdict, detail=""):
        real.write(json.dumps({"verdict": verdict, "detail": detail[:300]}) + "\n")
        real.flush()

    try:
        code = open(src_path, encoding="utf-8").read()
        mod = types.ModuleType("tmp_sol")
        exec(compile(code, "solution.py", "exec"), mod.__dict__)
        target = mod.Solution() if "class Solution" in code else mod
        method = getattr(target, fn_name, None)
        # Module-level fallback: a name that only exists through the preamble's star imports
        # (for example `operator.add`) is not the candidate's function.
        if method is None or (target is mod and getattr(method, "__module__", None) != "tmp_sol"):
            return out("missing", "no method " + fn_name)
        lines = case["input"].split("\n")
        while lines and lines[-1] == "":
            lines.pop()
        args = [json.loads(l) for l in lines]
        expected = json.loads(case["output"])
    except SyntaxError as e:
        return out("syntax_error", repr(e))
    except BaseException as e:
        return out("runtime_error", repr(e))

    try:
        pred = method(*args)
        if isinstance(pred, tuple):
            pred = list(pred)
        ok = bool(pred == expected)
    except BaseException as e:
        return out("runtime_error", repr(e))
    if ok:
        return out("pass")
    return out("wrong_answer", "expected %r got %r" % (expected, pred))

main()
"#;

/// Run one call-based test. Returns the same tuple as `run_isolated_python_case`:
/// (passed, timed_out, is_syntax_error, elapsed_ms, detail), where a wrong answer's detail starts
/// with `mismatch:`.
async fn run_functional_case(
    resolved_python: &Path,
    solution_path: &Path,
    harness_path: &Path,
    cwd: &Path,
    func_name: &str,
    tc: &PublicTestCase,
    tle_ms: u64,
) -> Result<(bool, bool, bool, u64, String)> {
    use std::process::Stdio;
    use tokio::io::AsyncWriteExt;
    let t0 = Instant::now();
    let mut cmd = exe::tokio_command(resolved_python);
    cmd.arg("-I")
        .arg(harness_path)
        .arg(solution_path)
        .arg(func_name)
        .current_dir(cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let mut child = cmd
        .spawn()
        .with_context(|| format!("spawning `{}`", resolved_python.display()))?;
    if let Some(mut stdin) = child.stdin.take() {
        let payload = serde_json::json!({"input": tc.input, "output": tc.output}).to_string();
        let _ = stdin.write_all(payload.as_bytes()).await;
        let _ = stdin.shutdown().await;
    }
    let limit = Duration::from_millis(tle_ms.max(1));
    match tokio::time::timeout(limit, child.wait_with_output()).await {
        Err(_) => Ok((
            false,
            true,
            false,
            t0.elapsed().as_millis() as u64,
            format!("timed out after {tle_ms}ms"),
        )),
        Ok(Err(e)) => Err(e.into()),
        Ok(Ok(out)) => {
            let ms = t0.elapsed().as_millis() as u64;
            let stdout = String::from_utf8_lossy(&out.stdout);
            let parsed = stdout
                .lines()
                .rev()
                .find(|l| !l.trim().is_empty())
                .and_then(|l| serde_json::from_str::<serde_json::Value>(l).ok());
            let (verdict, detail) = match &parsed {
                Some(v) if out.status.success() => (
                    v["verdict"].as_str().unwrap_or("runtime_error").to_string(),
                    v["detail"].as_str().unwrap_or("").to_string(),
                ),
                _ => (
                    "runtime_error".to_string(),
                    format!(
                        "exit {:?}: {}",
                        out.status.code(),
                        String::from_utf8_lossy(&out.stderr).trim().chars().take(300).collect::<String>()
                    ),
                ),
            };
            Ok(match verdict.as_str() {
                "pass" => (true, false, false, ms, String::new()),
                "wrong_answer" => (false, false, false, ms, format!("mismatch: {detail}")),
                "syntax_error" => (false, false, true, ms, detail),
                other => (false, false, false, ms, format!("{other}: {detail}")),
            })
        }
    }
}

/// Blindly grade a whole-program (stdin) `solution_code`; see [`grade_blind`].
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
    grade_blind(python_bin, &GradeMode::Stdin, solution_code, private_tests, tle_ms, budget).await
}

/// Blindly grade `solution_code` against EVERY private test in a fresh isolated directory.
///
/// A timeout, a non-zero exit, or a test that did not run is never a pass. `budget` bounds the
/// whole grading phase; tests it leaves unrun are `NotRun` and make the outcome `partial`.
pub async fn grade_blind(
    python_bin: &str,
    mode: &GradeMode,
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
    let harness_path = grade_dir.path().join("functional_case.py");
    match mode {
        GradeMode::Stdin => std::fs::write(&script_path, graded_source(solution_code))?,
        GradeMode::Functional { .. } => {
            std::fs::write(
                &script_path,
                crate::solve::with_python_preamble(
                    FUNCTIONAL_GRADER_PREAMBLE,
                    &graded_source(solution_code),
                ),
            )?;
            std::fs::write(&harness_path, FUNCTIONAL_CASE_PY)?;
        }
    }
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
        let ran = match mode {
            GradeMode::Stdin => {
                run_isolated_python_case(
                    &resolved_python,
                    &script_path,
                    grade_dir.path(),
                    &tc.input,
                    &tc.output,
                    tle_ms,
                )
                .await
            }
            GradeMode::Functional { func_name } => {
                run_functional_case(
                    &resolved_python,
                    &script_path,
                    &harness_path,
                    grade_dir.path(),
                    func_name,
                    tc,
                    tle_ms,
                )
                .await
            }
        };
        let verdict = match ran {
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

/// Build the per-problem `SolveCli` configuration for `gen bench code` (v2.5).
///
/// When `args.adaptive_escalate` is enabled and `difficulty == "hard"`, skips the doomed Wave-1
/// `--effort low` burn and starts directly at `args.escalate_effort` with the full
/// `args.escalate_timeout_secs` budget. Keeps fast Wave-1 `--effort low` strictly for `easy` and
/// `medium` (and any non-hard difficulty).
pub fn build_solve_cli_for_problem(
    args: &CodeBenchArgs,
    problem: &CodingBenchProblem,
    ws_files: &SolverWorkspaceFiles,
    test_mode: TestMode,
) -> SolveCli {
    let is_hard_direct =
        args.adaptive_escalate && canonical_difficulty(&problem.difficulty) == "hard";
    let (effort, timeout_secs, escalate_timeout_secs, adaptive_escalate) = if is_hard_direct {
        let full_budget = args.escalate_timeout_secs.max(args.timeout_secs);
        (args.escalate_effort, full_budget, full_budget, false)
    } else {
        (
            args.effort,
            args.timeout_secs,
            args.escalate_timeout_secs,
            args.adaptive_escalate,
        )
    };
    SolveCli {
        problem: ws_files.problem_path.clone(),
        public_tests: ws_files.public_tests_path.clone(),
        verify_cmd: None,
        starter_code: ws_files.starter_code_path.clone(),
        func_name: problem.func_name.clone(),
        test_type: test_mode,
        output: ws_files.output_path.clone(),
        report_json: None,
        parallel: args.parallel,
        max_rounds: args.max_rounds,
        oracle: args.oracle,
        lean: true,
        stage2: true,
        adaptive_escalate,
        escalate_timeout_secs,
        max_concurrency: args.max_concurrency,
        base_url: args.base_url.clone(),
        model: args.model.clone(),
        api_key: args.api_key.clone(),
        effort,
        escalate_effort: args.escalate_effort,
        timeout_secs,
        tle_ms: args.tle_ms,
        python_bin: args.python_bin.clone(),
        json: false,
    }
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
        private_tests_loaded: records.iter().map(|r| r.private_loaded.max(r.private_total)).sum(),
        private_tests_graded: records.iter().map(|r| r.private_graded).sum(),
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
                .any(|q| q.input.trim() == t.input.trim() && q.output.trim() == t.output.trim());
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
    } else if problem.private_tests.is_empty() {
        ("no_private_tests".to_string(), no_grade(0, "no private tests provided"))
    } else {
        let mode = if is_functional(problem) {
            problem
                .func_name
                .as_deref()
                .map(str::trim)
                .filter(|n| !n.is_empty())
                .map(|n| GradeMode::Functional { func_name: n.to_string() })
        } else {
            Some(GradeMode::Stdin)
        };
        match mode {
            Some(mode) => {
                let g = grade_blind(
                    &limits.python_bin,
                    &mode,
                    &gen.code,
                    &problem.private_tests,
                    limits.grade_tle_ms,
                    Duration::from_secs(limits.grade_budget_secs),
                )
                .await?;
                ("graded".to_string(), g)
            }
            None => (
                "ungradable_functional".to_string(),
                no_grade(
                    problem.private_tests.len(),
                    "functional problem has no func_name, so the method cannot be called",
                ),
            ),
        }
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
        private_loaded: problem.private_tests.len(),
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
        oracle_valid: gen.oracle_valid,
        oracle_pairs: gen.oracle_pairs,
        oracle_dual_checked: gen.oracle_dual_checked,
        oracle_dual_verified: gen.oracle_dual_verified,
        oracle_dual_replaced: gen.oracle_dual_replaced,
        oracle_dual_disagreements: gen.oracle_dual_disagreements,
        medium_diff_checked: gen.medium_diff_checked,
        medium_diff_agreed: gen.medium_diff_agreed,
        medium_diff_disagreements: gen.medium_diff_disagreements,
        max_valid: gen.max_valid,
        early_cancelled: gen.early_cancelled,
        consensus_won: gen.consensus_won,
        wave2_escalated: gen.wave2_escalated,
        adjudicator_ran: gen.adjudicator_ran,
        adjudicator_resolved: gen.adjudicator_resolved,
        stage2_ran: gen.stage2_ran,
        stage2_improved: gen.stage2_improved,
        winning_round: gen.winning_round,
        max_wall_ms: gen.max_wall_ms,
        verified_all: gen.verified_all,
    })
}

/// Run `solve` on one problem under a hard generation limit.
async fn generate(args: &CodeBenchArgs, ws_files: &SolverWorkspaceFiles, problem: &CodingBenchProblem) -> GenOutcome {
    let t0 = Instant::now();
    let solve_cli = build_solve_cli_for_problem(
        args,
        problem,
        ws_files,
        parse_test_mode(problem.test_type.as_deref()),
    );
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
                oracle_valid: report.oracle_valid,
                oracle_pairs: report.stage0_report.n_oracle_pairs,
                oracle_dual_checked: report.stage0_report.oracle_dual_checked,
                oracle_dual_verified: report.stage0_report.oracle_dual_verified,
                oracle_dual_replaced: report.stage0_report.oracle_dual_replaced,
                oracle_dual_disagreements: report.stage0_report.oracle_dual_disagreements,
                medium_diff_checked: report.medium_diff_checked,
                medium_diff_agreed: report.medium_diff_agreed,
                medium_diff_disagreements: report.medium_diff_disagreements,
                max_valid: report.stage0_report.max_valid,
                early_cancelled: report.early_cancelled,
                consensus_won: report.consensus_won,
                wave2_escalated: report.wave2_escalated,
                adjudicator_ran: report.adjudicator_ran,
                adjudicator_resolved: report.adjudicator_resolved,
                stage2_ran: report.stage2_report.ran,
                stage2_improved: report.stage2_report.improved,
                winning_round: report.winning_round,
                max_wall_ms: report.max_wall_ms,
                verified_all: report.verified_all,
            }
        }
    }
}

/// Execute `gen bench code`.
pub async fn run_code_bench_cli(args: &CodeBenchArgs) -> Result<()> {
    let dataset_sha256 = sha256_file(&args.dataset)?;
    let mut loaded = load_dataset(&args.dataset)?;
    if let Some(per_diff) = args.per_diff {
        loaded = stratify_by_difficulty(loaded, per_diff);
    }
    if let Some(raw_ids) = &args.task_ids {
        let wanted: HashSet<String> = raw_ids
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect();
        if !wanted.is_empty() {
            loaded.retain(|p| {
                let raw_qid = p.id.strip_prefix("lcbv6_").unwrap_or(&p.id);
                wanted.contains(&p.id) || wanted.contains(raw_qid)
            });
        }
    }
    let (problems, selection) = select_problems(
        loaded,
        args.limit,
        args.sample,
        args.sample_seed,
    )?;
    let prov = RunProvenance::current(&args.model)?;
    let limits = RunLimits {
        python_bin: args.python_bin.clone(),
        gen_timeout_secs: args.timeout_secs,
        gen_hard_limit_secs: args.gen_hard_limit_secs,
        grade_tle_ms: args.grade_tle_ms.unwrap_or(args.tle_ms),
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
            let priv_cap = args
                .max_private_tests
                .map(|c| problem.private_tests.len().min(c))
                .unwrap_or(problem.private_tests.len());
            CodingBenchRecord {
                id: problem.id.clone(),
                difficulty: canonical_difficulty(&problem.difficulty),
                public_total: problem.public_tests.len(),
                private_total: priv_cap,
                private_loaded: problem.private_tests.len(),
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
        all_records.push(rec.clone());
        newly_evaluated += 1;

        if !args.dry_run {
            let done = all_records.len();
            let ok = all_records.iter().filter(|r| r.passed).count();
            let e_ok = all_records
                .iter()
                .filter(|r| r.difficulty == "easy" && r.passed)
                .count();
            let m_ok = all_records
                .iter()
                .filter(|r| r.difficulty == "medium" && r.passed)
                .count();
            let h_ok = all_records
                .iter()
                .filter(|r| r.difficulty == "hard" && r.passed)
                .count();
            eprintln!(
                "  [gen bench code {:2}/{:2}] {:12} ({:6}) pass={} pub={}/{} priv={:2}/{:2} or={}({:3}) mx={} ec={} w2={} adj={}/{} s2={}/{} win={}:R{} tok={}/{} wall={:.1}s | running={}/{} ({:.1}%, E={} M={} H={}) | {}",
                done,
                problems.len(),
                rec.id,
                rec.difficulty,
                u8::from(rec.passed),
                rec.public_passed,
                rec.public_total,
                rec.private_passed,
                rec.private_total,
                u8::from(rec.oracle_valid),
                rec.oracle_pairs,
                u8::from(rec.max_valid),
                u8::from(rec.early_cancelled),
                u8::from(rec.wave2_escalated),
                u8::from(rec.adjudicator_ran),
                u8::from(rec.adjudicator_resolved),
                u8::from(rec.stage2_ran),
                u8::from(rec.stage2_improved),
                rec.winning_branch,
                rec.winning_round,
                rec.prompt_tokens,
                rec.completion_tokens,
                rec.wall_ms as f64 / 1000.0,
                ok,
                done,
                100.0 * ok as f64 / done.max(1) as f64,
                e_ok,
                m_ok,
                h_ok,
                if rec.passed { "OK" } else { rec.grade_detail.as_str() }
            );
        }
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
