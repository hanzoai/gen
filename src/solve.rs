//! Native Rust `hanzo-gen solve` — Lean Parallel Hypothesis-Branching Solver.
//!
//! Architecture:
//! - **Lean `<2K`-token prompts** (`--lean`, enabled by default): zero multi-kilobyte
//!   IDE/tool schema overhead so `K` parallel branches fit concurrently inside local KV
//!   pools while sharing an identical problem prefix for radix prefix-cache hits.
//! - **Stage 0 (`--oracle`)**: optional fast brute-force oracle + small/edge/max-bound
//!   stress generator, strictly auto-validated against 100% of `--public-tests` locally
//!   before enabling differential stress checking.
//! - **Stage 1 (`--parallel K`, default 4)**: concurrent `tokio::task::JoinSet` workers
//!   exploring distinct algorithmic priors (DP/Recurrence, Greedy/Sort/Heap,
//!   Binary-Search/Two-Pointers/Prefix, Graph/Tree/DS/Number-Theory/Constructive), each
//!   running up to `--max-rounds` compact counterexample-driven local repair rounds.
//! - **Pure Rust Local Execution Verifier**: `tokio::process::Command` stdin/stdout
//!   runner with per-test timeout & whitespace-normalized stdout comparison, optional
//!   general `--verify-cmd`, and optional LeetCode-style functional harness.
//! - **Instant Early-Cancel**: the millisecond any branch passes 100% public + 100%
//!   differential oracle (when valid) + `<= --tle-ms` max-constraint TLE (or 2 branches
//!   reach fuzz consensus when oracle is invalid), all sibling HTTP SSE streams are
//!   aborted via `tokio::select!` and dropped immediately.
//! - **100% Honest Telemetry**: sums prompt, completion, and reasoning tokens, API calls,
//!   and wall time across Stage 0 + ALL parallel branches (including aborted streams) +
//!   optional Stage 2 synthesis.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use clap::{Parser, ValueEnum};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::AsyncWriteExt;
use tokio::sync::Notify;
use tokio::task::JoinSet;

use crate::embedded::minimal::transport::build_http_client;
use crate::exe;

// ---------------------------------------------------------------------------
// CLI Surface
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SolveEffort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    #[value(name = "xhigh")]
    XHigh,
}

impl SolveEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TestMode {
    Auto,
    Stdin,
    Functional,
}

#[derive(Parser, Debug, Clone)]
#[command(
    name = "solve",
    about = "Lean native Rust K-way parallel solver with shared differential oracle, local verification, instant early-cancel, and counterexample repair"
)]
pub struct SolveCli {
    /// Path to problem prompt markdown/text file
    #[arg(long)]
    pub problem: PathBuf,

    /// Optional JSON file containing public test cases (`[{input, output, testtype?}]`)
    #[arg(long)]
    pub public_tests: Option<PathBuf>,

    /// Optional custom executable verification command (`SOLUTION_PATH` env var points to candidate)
    #[arg(long)]
    pub verify_cmd: Option<String>,

    /// Optional starter code file to include in the prompt (e.g. `class Solution:` stub)
    #[arg(long)]
    pub starter_code: Option<PathBuf>,

    /// Optional function/method name for functional (non-stdin) test harnesses
    #[arg(long)]
    pub func_name: Option<String>,

    /// Test execution mode (`auto` infers `functional` from `--func-name` or test JSON)
    #[arg(long, value_enum, default_value_t = TestMode::Auto)]
    pub test_type: TestMode,

    /// Path to write the winning extracted solution code
    #[arg(long)]
    pub output: PathBuf,

    /// Optional path to write structured JSON telemetry receipt
    #[arg(long)]
    pub report_json: Option<PathBuf>,

    /// Number of concurrent algorithmic hypothesis branches
    #[arg(long, default_value_t = 4)]
    pub parallel: usize,

    /// Maximum counterexample-driven repair rounds per branch
    #[arg(long, default_value_t = 4)]
    pub max_rounds: usize,

    /// Enable Stage 0 brute-force oracle + small/edge/max-bound stress generator
    #[arg(long, default_value_t = false)]
    pub oracle: bool,

    /// Compact <2K-token prompt mode with zero IDE/tool bloat (default: true)
    #[arg(
        long,
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = clap::ArgAction::Set
    )]
    pub lean: bool,

    /// Enable optional Stage 2 synthesis pass if no branch reaches full verification
    #[arg(
        long,
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = clap::ArgAction::Set
    )]
    pub stage2: bool,

    /// Enable adaptive Wave 2 high-effort escalation if Wave 1 has no oracle/cross-verified winner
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

    /// OpenAI-compatible inference base URL
    #[arg(
        long,
        env = "HANZO_GEN_BASE_URL",
        default_value = "http://127.0.0.1:36900"
    )]
    pub base_url: String,

    /// Model identifier for `/v1/chat/completions`
    #[arg(long, env = "HANZO_GEN_MODEL", default_value = "default")]
    pub model: String,

    /// Optional Bearer API key (omitted if empty)
    #[arg(long, env = "OPENAI_API_KEY", default_value = "")]
    pub api_key: String,

    /// Default reasoning effort for Stage 1 round 1
    #[arg(long, value_enum, default_value_t = SolveEffort::Low)]
    pub effort: SolveEffort,

    /// Reasoning effort for Wave 2 escalation, Adjudicator, and Stage 2 synthesis (default: high)
    #[arg(long, value_enum, default_value_t = SolveEffort::High)]
    pub escalate_effort: SolveEffort,

    /// Total Stage 1 parallel solve wall budget in seconds
    #[arg(long, default_value_t = 150)]
    pub timeout_secs: u64,

    /// Max-constraint TLE threshold in milliseconds
    #[arg(long, default_value_t = 1500)]
    pub tle_ms: u64,

    /// Python interpreter binary for local verification
    #[arg(long, default_value = "python3")]
    pub python_bin: String,

    /// Print the final JSON report to stdout
    #[arg(long, default_value_t = false)]
    pub json: bool,
}

// ---------------------------------------------------------------------------
// Data Structures & Telemetry Schema
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PublicTestCase {
    pub input: String,
    pub output: String,
    #[serde(default)]
    pub testtype: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BranchStrategy {
    pub id: String,
    pub label: String,
    pub temp_r1: f64,
    pub think_r1: u32,
    pub directive: String,
}

/// Model identifiers the endpoint reported in completion payloads during the current solve.
/// One solve runs at a time per process (the bench loop is sequential); `execute_solve`
/// clears it on entry and snapshots it into `SolveReport::served_models`.
static SERVED_MODELS: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn record_served_model(ev: &Value) {
    let Some(m) = ev.get("model").and_then(Value::as_str) else {
        return;
    };
    if m.is_empty() {
        return;
    }
    if let Ok(mut g) = SERVED_MODELS.lock() {
        if !g.iter().any(|x| x == m) {
            g.push(m.to_string());
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatCallOutcome {
    pub content: String,
    pub reasoning: String,
    pub finish_reason: String,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: u64,
    pub wall_ms: u64,
    pub cancelled: bool,
    pub api_called: bool,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OracleStageReport {
    pub enabled: bool,
    pub oracle_valid: bool,
    pub max_valid: bool,
    pub pub_all: bool,
    pub pub_ok: usize,
    pub pub_total: usize,
    pub unique_output: bool,
    pub n_boundary_cases: usize,
    pub n_small_inputs: usize,
    #[serde(default)]
    pub n_medium_cases: usize,
    pub n_oracle_pairs: usize,
    pub n_max_cases: usize,
    pub attempts: usize,
    pub gen_attempts: usize,
    pub oracle_attempts: usize,
    pub oracle_repaired: bool,
    #[serde(default)]
    pub oracle_dual_checked: bool,
    #[serde(default)]
    pub oracle_dual_verified: bool,
    #[serde(default)]
    pub oracle_dual_replaced: bool,
    #[serde(default)]
    pub oracle_dual_disagreements: usize,
    pub api_calls: usize,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: u64,
    pub wall_ms: u64,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VerificationOutcome {
    pub public_passed: usize,
    pub public_total: usize,
    pub public_all: bool,
    pub oracle_valid: bool,
    pub oracle_passed: usize,
    pub oracle_total: usize,
    pub oracle_all: bool,
    pub fuzz_crashes: usize,
    #[serde(default)]
    pub fuzz_count: usize,
    pub fuzz_sig: Option<String>,
    #[serde(skip_serializing, default)]
    pub fuzz_outputs: Vec<(String, String)>,
    /// Smallest failing differential oracle counterexample `(input_repr, got_repr, expected_repr)`
    /// (excluding crashes/timeouts), used to detect unanimous multi-branch oracle veto.
    #[serde(skip_serializing, default)]
    pub oracle_first_mismatch: Option<(String, String, String)>,
    pub max_valid: bool,
    pub tle_passed: bool,
    pub max_wall_ms: u64,
    pub runtime_ms: u64,
    pub verify_cmd_passed: bool,
    pub verified_all: bool,
    pub feedback: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DisagreementCase {
    pub case_idx: usize,
    pub input_repr: String,
    pub output_a: String,
    pub output_b: String,
    pub input_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CrossBranchVerdict {
    /// >= 2 distinct passing branches agree 100% on all boundary + random inputs with 0 disagreements.
    UnanimousConsensus {
        winner_idx: usize,
        agreeing_count: usize,
    },
    /// >= 2 passing branches disagree on at least one boundary/small input.
    Disagreement {
        branch_a_idx: usize,
        branch_b_idx: usize,
        minimal: DisagreementCase,
        extra: Vec<DisagreementCase>,
    },
    /// Fewer than 2 branches passed (or no fuzz outputs available to cross-check).
    InsufficientBranches { passing_count: usize },
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AdjudicatorReport {
    pub ran: bool,
    pub resolved: bool,
    pub improved: bool,
    pub branch_a: String,
    pub branch_b: String,
    pub minimal_input_bytes: usize,
    pub minimal_input_preview: String,
    pub branch_a_output: String,
    pub branch_b_output: String,
    #[serde(default)]
    pub picked_side: String,
    pub api_calls: usize,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: u64,
    pub wall_ms: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Wave2Report {
    pub escalated: bool,
    pub trigger_reason: String,
    pub improved: bool,
    pub verified_all: bool,
    pub early_cancelled: bool,
    pub consensus_won: bool,
    pub api_calls: usize,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: u64,
    pub wall_ms: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BranchReport {
    pub branch_idx: usize,
    pub branch_id: String,
    pub label: String,
    pub rounds_done: usize,
    pub repair_improved: bool,
    pub cancelled: bool,
    pub wall_ms: u64,
    pub api_calls: usize,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: u64,
    pub public_passed: usize,
    pub public_total: usize,
    pub public_all: bool,
    pub oracle_passed: usize,
    pub oracle_total: usize,
    pub oracle_all: bool,
    pub tle_passed: bool,
    pub max_wall_ms: u64,
    pub verified_all: bool,
    #[serde(default)]
    pub saw_oracle_mismatch: bool,
    pub last_feedback: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Stage2Report {
    pub ran: bool,
    pub improved: bool,
    pub api_calls: usize,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: u64,
    pub wall_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolveReport {
    pub schema: String,
    pub harness_label: String,
    pub model: String,
    /// Model identifiers the endpoint itself reported (empty when it reported none).
    #[serde(default)]
    pub served_models: Vec<String>,
    pub base_url: String,
    pub test_type: String,
    pub lean: bool,
    pub adaptive_escalate: bool,
    pub parallel: usize,
    pub max_rounds: usize,
    pub tle_ms: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: u64,
    pub api_calls: usize,
    pub wall_ms: u64,
    pub oracle_valid: bool,
    #[serde(default)]
    pub oracle_dual_verified: bool,
    #[serde(default)]
    pub oracle_dual_replaced: bool,
    #[serde(default)]
    pub medium_diff_checked: bool,
    #[serde(default)]
    pub medium_diff_cases: usize,
    #[serde(default)]
    pub medium_diff_agreed: bool,
    #[serde(default)]
    pub medium_diff_disagreements: usize,
    pub early_cancelled: bool,
    pub consensus_won: bool,
    pub wave2_escalated: bool,
    pub adjudicator_ran: bool,
    pub adjudicator_resolved: bool,
    pub winning_branch: String,
    pub winning_round: usize,
    pub public_passed: usize,
    pub public_total: usize,
    pub public_all: bool,
    pub oracle_passed: usize,
    pub oracle_total: usize,
    pub oracle_all: bool,
    pub tle_passed: bool,
    pub max_wall_ms: u64,
    pub verified_all: bool,
    pub repair_rounds_total: usize,
    pub repair_improved: bool,
    pub estimated_cost_usd_local: f64,
    pub stage0_report: OracleStageReport,
    pub wave2_report: Wave2Report,
    pub adjudicator_report: AdjudicatorReport,
    pub stage2_report: Stage2Report,
    pub branch_reports: Vec<BranchReport>,
    pub output_path: String,
    pub code_len: usize,
}

#[derive(Debug, Clone, Default)]
struct WinnerState {
    branch_idx: Option<usize>,
    early_cancelled: bool,
    consensus_won: bool,
    winning_round: usize,
    verified_sigs: HashMap<usize, String>,
    /// Oracle-verified candidates collected so far in this wave:
    /// `(branch_idx, round, runtime_ms, code)` for Medium-N cross-branch consensus gating.
    verified_candidates: Vec<(usize, usize, u64, String)>,
    medium_diff_checked: bool,
    medium_diff_cases: usize,
    medium_diff_agreed: bool,
    medium_diff_disagreed: bool,
    medium_diff_branch_count: usize,
}

struct SharedCancel {
    cancelled: AtomicBool,
    notify: Notify,
    winner: Mutex<WinnerState>,
}

impl SharedCancel {
    fn new() -> Self {
        Self {
            cancelled: AtomicBool::new(false),
            notify: Notify::new(),
            winner: Mutex::new(WinnerState::default()),
        }
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    fn trigger_cancel(&self) {
        if !self.cancelled.swap(true, Ordering::AcqRel) {
            self.notify.notify_waiters();
        }
    }
}

#[derive(Debug, Clone)]
struct BranchInternalResult {
    report: BranchReport,
    best_code: String,
    best_eval: VerificationOutcome,
    /// First public-passing code from this branch that disagreed with `brute_a` on `oracle_pairs`,
    /// preserved so if `brute_a` is later proven poisoned and replaced by `brute_b`, the branch's
    /// un-poisoned pre-repair solution can be re-verified immediately.
    first_oracle_mismatch_code: Option<String>,
}

// ---------------------------------------------------------------------------
// Strategy Directives & Prompts
// ---------------------------------------------------------------------------

const SOLVER_SYSTEM_PROMPT_LEAN: &str = "You are an expert competitive programmer solving algorithmic problems in Python 3. Design an asymptotically optimal algorithm for the stated constraints (O(N) or O(N log N) when N >= 10^5), handle all edge cases and modulo arithmetic cleanly, and output a SINGLE complete ```python ... ``` block.";

const SOLVER_SYSTEM_PROMPT_STANDARD: &str = "You are a senior algorithms engineer writing clean, fast, self-contained Python 3 solutions. Carefully analyze constraints, prove correctness on edge cases (empty/min/max/duplicates/ties/modulo), verify worst-case time and space complexity, and output a SINGLE complete ```python ... ``` code block with no trailing commentary.";

const ORACLE_SYSTEM_PROMPT: &str = "You are an expert competitive programming brute-force oracle engineer. Output ONLY ONE concise (<75 lines) ```python ... ``` module.";

const ORACLE_B_SYSTEM_PROMPT: &str = "You are an independent competitive programming specification verifier writing a completely literal, paradigm-diverse brute-force oracle `brute_b`. Output ONLY ONE concise (<80 lines) ```python ... ``` module.";

const GEN_CASES_SYSTEM_PROMPT: &str = "You are an expert competitive programming stress, edge-case & adversarial max-constraint test-case generator. Output ONLY ONE concise (<110 lines) ```python ... ``` module.";

pub fn default_branch_strategies(k: usize) -> Vec<BranchStrategy> {
    let base = [
        BranchStrategy {
            id: "branch_a".into(),
            label: "DP / State Compression / Math Recurrence".into(),
            temp_r1: 0.10,
            think_r1: 400,
            directive: "Strategy A (DP / State Compression / Math Recurrence): Model via Dynamic Programming (linear, interval, bitmask, digit, tree, or SOS DP), memoization, or a closed-form / combinatorial recurrence. Verify base cases, impossible sentinels, modulo reductions, and optimize transitions (prefix sums / monotonic queue / Fenwick) if needed.".into(),
        },
        BranchStrategy {
            id: "branch_b".into(),
            label: "Greedy / Sorting / Heap / Exchange Argument".into(),
            temp_r1: 0.20,
            think_r1: 280,
            directive: "Strategy B (Greedy / Sorting / Heap / Exchange Argument): Model via Greedy choice, Sorting with custom key, Priority Queue (heapq), Sweep Line, or an Exchange Argument / Structural Invariant. Verify tie-breaking, duplicate values, and boundary cases.".into(),
        },
        BranchStrategy {
            id: "branch_c".into(),
            label: "Binary Search / Two Pointers / Sliding Window / Prefix".into(),
            temp_r1: 0.20,
            think_r1: 350,
            directive: "Strategy C (Binary Search / Two Pointers / Sliding Window / Prefix): Model via Binary Search on the Answer (parametric search), Two Pointers, Sliding Window, Monotonic Stack/Deque, or Prefix-Sum / Difference-Array / Hash-Map indexing. Verify monotonicity, exact inclusive/exclusive bounds, and O(N log M) feasibility.".into(),
        },
        BranchStrategy {
            id: "branch_d".into(),
            label: "Graph / Tree / Segment Tree / Fenwick / Number Theory / Constructive".into(),
            temp_r1: 0.30,
            think_r1: 480,
            directive: "Strategy D (Graph / Tree / Segment Tree / Fenwick / Number Theory / Constructive): Model via Graph/Tree algorithms (BFS/DFS/0-1 BFS/Dijkstra/Topo/Euler tour), Union-Find (DSU), Segment Tree / Fenwick (BIT), Coordinate Compression, Number Theory / Bitwise decomposition, or Direct Constructive analysis.".into(),
        },
    ];

    let count = k.max(1);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let mut s = base[i % base.len()].clone();
        if i >= base.len() {
            s.id = format!("branch_{}", i + 1);
            s.temp_r1 = (s.temp_r1 + 0.1 * ((i / base.len()) as f64)).min(0.8);
        }
        out.push(s);
    }
    out
}

pub fn wave2_hard_branch_strategies(k: usize) -> Vec<BranchStrategy> {
    let base = [
        BranchStrategy {
            id: "branch_e".into(),
            label: "Combinatorics / Number Theory / Math Invariant / Proof-by-Small-N".into(),
            temp_r1: 0.15,
            think_r1: 5200,
            directive: "Strategy E (Combinatorics / Number Theory / Mathematical Invariant / Proof-by-Small-N): Derive the exact mathematical invariant, parity/modular structure, inclusion-exclusion, generating/counting recurrence, or algebraic simplification. Hand-verify your derivation on N=1, 2, 3, 4 degenerate & small cases before coding.".into(),
        },
        BranchStrategy {
            id: "branch_f".into(),
            label: "Advanced DP: Bitmask / Digit / Tree / Convex-Hull / Knuth".into(),
            temp_r1: 0.20,
            think_r1: 5200,
            directive: "Strategy F (Advanced DP: Bitmask / Digit / Tree / Convex-Hull / Knuth): Formulate the exact DP state space and transitions (bitmask DP, digit DP, tree/rerooting DP, interval DP, divide-and-conquer / convex-hull trick / prefix-max / monotonic deque optimization). Double-check base cases, impossible sentinels, modulo arithmetic, and iteration order.".into(),
        },
        BranchStrategy {
            id: "branch_g".into(),
            label: "Advanced DS & Graphs: Segment Tree / Fenwick / Binary Lifting / SCC / Min-Cost Flow".into(),
            temp_r1: 0.20,
            think_r1: 5200,
            directive: "Strategy G (Advanced DS & Graphs: Segment Tree / Fenwick / Binary Lifting / SCC / Min-Cost Flow): Model with an exact advanced data structure or graph formulation — iterative Segment Tree / Lazy Propagation, Fenwick Tree (BIT), Binary Lifting / LCA, Euler Tour, Tarjan SCC / Bridges, Dijkstra / 0-1 BFS, Bipartite Matching, or Min-Cost Flow. Ensure clean O((N+Q) log N) Python speed.".into(),
        },
        BranchStrategy {
            id: "branch_h".into(),
            label: "Constructive / Casework / Interactive-Simulation / Exact Complexity Optimization".into(),
            temp_r1: 0.25,
            think_r1: 5200,
            directive: "Strategy H (Constructive / Casework / Interactive-Simulation / Exact Complexity Optimization): Perform exhaustive structural casework, constructive proof, exact offline/online event simulation, or bottleneck elimination (replacing quadratic loops with heaps, coordinate compression, sorted windows, or amortized invariants). Verify every degenerate boundary case (N=1, ties, duplicates, impossible/zero-op).".into(),
        },
    ];

    let count = k.max(1);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let mut s = base[i % base.len()].clone();
        if i >= base.len() {
            s.id = format!("branch_w2_{}", i + 1);
            s.temp_r1 = (s.temp_r1 + 0.1 * ((i / base.len()) as f64)).min(0.8);
        }
        out.push(s);
    }
    out
}

/// Compare two branches' deterministic `(input_repr, output_repr)` sequences and return
/// all distinguishing inputs sorted by `(input_bytes, case_idx)` so index 0 is the
/// minimal distinguishing input `x*` by byte length.
pub fn find_disagreements_sorted(
    outputs_a: &[(String, String)],
    outputs_b: &[(String, String)],
) -> Vec<DisagreementCase> {
    let n = outputs_a.len().min(outputs_b.len());
    let mut diffs = Vec::new();
    for i in 0..n {
        let (ref inp_a, ref out_a) = outputs_a[i];
        let (_, ref out_b) = outputs_b[i];
        if out_a != out_b {
            diffs.push(DisagreementCase {
                case_idx: i,
                input_repr: inp_a.clone(),
                output_a: out_a.clone(),
                output_b: out_b.clone(),
                input_bytes: inp_a.len(),
            });
        }
    }
    diffs.sort_by_key(|d| (d.input_bytes, d.case_idx));
    diffs
}

/// Find the single smallest distinguishing input `x*` by serialized byte length between two branches.
pub fn find_minimal_disagreement(
    outputs_a: &[(String, String)],
    outputs_b: &[(String, String)],
) -> Option<DisagreementCase> {
    find_disagreements_sorted(outputs_a, outputs_b)
        .into_iter()
        .next()
}

/// Select up to 2 diverse additional disagreements beyond `diffs[0]` (`minimal`),
/// prioritizing at least one non-trivial larger structural case rather than only tiny `N=1` clones.
pub fn select_diverse_extra_disagreements(diffs: &[DisagreementCase]) -> Vec<DisagreementCase> {
    if diffs.len() <= 1 {
        return Vec::new();
    }
    if diffs.len() <= 3 {
        return diffs[1..].to_vec();
    }
    let min_bytes = diffs[0].input_bytes;
    let structural_threshold = min_bytes.saturating_mul(3) / 2 + 8;
    let first_structural_idx = diffs
        .iter()
        .enumerate()
        .skip(1)
        .find(|(_, d)| d.input_bytes >= structural_threshold)
        .map(|(i, _)| i)
        .unwrap_or(diffs.len() / 2);

    let mut chosen_indices = vec![first_structural_idx];
    let second_candidate = if first_structural_idx + 1 < diffs.len() {
        let hi = (diffs.len() * 3) / 4;
        if hi != first_structural_idx && hi > 0 {
            hi
        } else {
            diffs.len() - 1
        }
    } else {
        1
    };
    if second_candidate != first_structural_idx && second_candidate > 0 {
        chosen_indices.push(second_candidate);
    }
    chosen_indices.sort_unstable();
    chosen_indices.dedup();
    chosen_indices
        .into_iter()
        .take(2)
        .map(|i| diffs[i].clone())
        .collect()
}

/// Detect a potentially poisoned/buggy Stage 0 oracle when ZERO branches pass the oracle
/// yet multiple independent public-passing branches unanimously produce the exact same
/// output `got != exp` on the exact same smallest counterexample `x*`.
/// Returns `Some((input_repr, consensus_got, oracle_exp, agreeing_branch_count))`.
pub fn detect_suspect_oracle_consensus(
    branches: &[(&VerificationOutcome, &str)],
) -> Option<(String, String, String, usize)> {
    // Never flag the oracle if at least one branch passed 100% of oracle checks!
    if branches
        .iter()
        .any(|(ev, code)| ev.public_all && ev.oracle_valid && ev.oracle_all && !code.trim().is_empty())
    {
        return None;
    }

    let pub_passing_count = branches
        .iter()
        .filter(|(ev, code)| ev.public_all && ev.oracle_valid && !code.trim().is_empty())
        .count();
    if pub_passing_count < 2 {
        return None;
    }
    let min_required = if pub_passing_count >= 3 { 3 } else { 2 };

    let mut counts: HashMap<(&str, &str, &str), usize> = HashMap::new();
    for (ev, code) in branches {
        if !ev.public_all || !ev.oracle_valid || ev.oracle_all || code.trim().is_empty() {
            continue;
        }
        if let Some((ref inp, ref got, ref exp)) = ev.oracle_first_mismatch {
            if !inp.trim().is_empty() && !got.trim().is_empty() && got != exp {
                *counts.entry((inp.as_str(), got.as_str(), exp.as_str())).or_insert(0) += 1;
            }
        }
    }

    counts
        .into_iter()
        .filter(|(_, c)| *c >= min_required)
        .max_by_key(|((inp, _, _), c)| (*c, std::cmp::Reverse(inp.len())))
        .map(|((inp, got, exp), c)| (inp.to_string(), got.to_string(), exp.to_string(), c))
}

/// Analyze cross-branch differential voting across all candidates that passed
/// 100% public tests + max-constraint TLE + 0 fuzz crashes + verify-cmd.
pub fn analyze_cross_branch_votes(
    candidates: &[(usize, &VerificationOutcome, &str)],
) -> CrossBranchVerdict {
    let passing: Vec<(usize, &VerificationOutcome, &str)> = candidates
        .iter()
        .copied()
        .filter(|(_, ev, code)| {
            ev.public_all
                && ev.tle_passed
                && ev.verify_cmd_passed
                && ev.fuzz_crashes == 0
                && !code.trim().is_empty()
                && ev.fuzz_sig.is_some()
                && !ev.fuzz_outputs.is_empty()
        })
        .collect();

    if passing.len() < 2 {
        return CrossBranchVerdict::InsufficientBranches {
            passing_count: passing.len(),
        };
    }

    let mut groups: HashMap<&str, Vec<(usize, &VerificationOutcome, &str)>> = HashMap::new();
    for item in &passing {
        if let Some(sig) = item.1.fuzz_sig.as_deref() {
            groups.entry(sig).or_default().push(*item);
        }
    }

    let mut ranked_groups: Vec<Vec<(usize, &VerificationOutcome, &str)>> =
        groups.into_values().collect();
    for g in &mut ranked_groups {
        g.sort_by_key(|(idx, ev, _)| (ev.runtime_ms, *idx));
    }
    ranked_groups.sort_by(|a, b| {
        b.len()
            .cmp(&a.len())
            .then_with(|| a[0].1.runtime_ms.cmp(&b[0].1.runtime_ms))
            .then_with(|| a[0].0.cmp(&b[0].0))
    });

    if ranked_groups.len() == 1 {
        let g = &ranked_groups[0];
        return CrossBranchVerdict::UnanimousConsensus {
            winner_idx: g[0].0,
            agreeing_count: g.len(),
        };
    }

    let rep_a = ranked_groups[0][0];
    let rep_b = ranked_groups[1][0];
    let diffs = find_disagreements_sorted(&rep_a.1.fuzz_outputs, &rep_b.1.fuzz_outputs);
    if let Some(minimal) = diffs.first().cloned() {
        let extra = select_diverse_extra_disagreements(&diffs);
        return CrossBranchVerdict::Disagreement {
            branch_a_idx: rep_a.0,
            branch_b_idx: rep_b.0,
            minimal,
            extra,
        };
    }

    CrossBranchVerdict::UnanimousConsensus {
        winner_idx: rep_a.0,
        agreeing_count: passing.len(),
    }
}

/// Pure decision function for whether Wave 2 high-effort escalation should trigger.
pub fn should_escalate_to_wave2(
    adaptive_escalate: bool,
    oracle_requested: bool,
    oracle_valid: bool,
    k_branches: usize,
    chosen_ev: &VerificationOutcome,
    consensus_won: bool,
    adjudicator_resolved: bool,
) -> (bool, &'static str) {
    if !adaptive_escalate {
        return (false, "adaptive_escalate_disabled");
    }
    if oracle_valid {
        if chosen_ev.verified_all {
            (false, "wave1_oracle_verified")
        } else {
            (true, "wave1_failed_oracle_or_tle")
        }
    } else if oracle_requested && k_branches > 1 {
        if consensus_won {
            (false, "wave1_cross_branch_consensus")
        } else if adjudicator_resolved {
            (false, "wave1_adjudicator_resolved")
        } else if !chosen_ev.public_all {
            (true, "wave1_failed_public_tests")
        } else if !chosen_ev.tle_passed {
            (true, "wave1_failed_max_tle")
        } else {
            (true, "wave1_unverified_single_or_no_consensus")
        }
    } else if chosen_ev.verified_all {
        (false, "wave1_verified")
    } else {
        (true, "wave1_not_verified")
    }
}

/// Pure decision function for whether Dual Independent Oracle Cross-Check (v2.4/v2.5) should fire
/// after a wave. Guarantees ZERO extra LLM calls on:
/// - Clean Easy problems where Wave 1 achieves unanimous fast consensus without disagreement; AND
/// - Hard problems where 0 branches even pass public tests yet (never burn 2 high-effort oracle
///   verification calls while no candidate passes public samples!).
pub fn should_trigger_dual_oracle_crosscheck(
    oracle_valid: bool,
    chosen_ev: &VerificationOutcome,
    wave2_would_escalate: bool,
    any_public_passing_oracle_disagreement: bool,
) -> (bool, &'static str) {
    if !oracle_valid {
        return (false, "oracle_not_valid");
    }
    if !chosen_ev.public_all && !any_public_passing_oracle_disagreement {
        return (false, "no_branch_passed_public_tests");
    }
    if wave2_would_escalate {
        return (true, "wave2_escalation_contentious");
    }
    if !chosen_ev.verified_all {
        return (true, "wave1_not_verified");
    }
    if any_public_passing_oracle_disagreement {
        return (true, "branch_disagreed_with_brute_a");
    }
    (false, "wave1_unanimous_fast_consensus")
}

// ---------------------------------------------------------------------------
// Text, Code Extraction & Normalization Helpers
// ---------------------------------------------------------------------------

/// Strip `<think>...</think>` reasoning blocks (including unclosed trailing `<think>`).
pub fn strip_think_tags(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("<think>") {
        out.push_str(&rest[..start]);
        let after = &rest[start + "<think>".len()..];
        if let Some(end) = after.find("</think>") {
            rest = &after[end + "</think>".len()..];
        } else {
            return out;
        }
    }
    out.push_str(rest);
    out
}

/// Header imports the functional verifier makes available to a candidate.
const FUNCTIONAL_PREAMBLE: &str = "from typing import *\nfrom collections import *\nfrom itertools import *\nfrom functools import *\nfrom heapq import *\nfrom bisect import *\nimport math, sys, re, json\nsys.setrecursionlimit(200000)\n\n";

/// File the functional verifier executes: the candidate with `FUNCTIONAL_PREAMBLE` inserted.
const FUNCTIONAL_PREPARED_FILE: &str = "_gen_solution_prepared.py";

/// Byte offset just past a leading module docstring and any `from __future__ import ...`
/// statements (with the comments and blank lines between them), or 0 when there are none.
fn python_prologue_end(code: &str) -> usize {
    fn blank_or_comment(rest: &str) -> bool {
        let r = rest.trim();
        r.is_empty() || r.starts_with('#')
    }
    let lines: Vec<&str> = code.split_inclusive('\n').collect();
    let mut offsets = Vec::with_capacity(lines.len() + 1);
    let mut acc = 0usize;
    for l in &lines {
        offsets.push(acc);
        acc += l.len();
    }
    offsets.push(acc);

    let mut end = 0usize;
    let mut i = 0usize;
    let mut docstring_possible = true;
    while i < lines.len() {
        let line = lines[i];
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            i += 1;
            continue;
        }
        // Statements must start in column 0 to be part of the prologue.
        if line.starts_with(char::is_whitespace) {
            break;
        }
        if docstring_possible {
            docstring_possible = false;
            let body = t.trim_start_matches(['r', 'R', 'u', 'U']);
            let triple = ["\"\"\"", "'''"].into_iter().find(|q| body.starts_with(q));
            if let Some(q) = triple {
                let mut j = i;
                let mut tail = body[q.len()..].to_string();
                loop {
                    if let Some(pos) = tail.find(q) {
                        if blank_or_comment(&tail[pos + q.len()..]) {
                            end = offsets[j + 1];
                            i = j + 1;
                            break;
                        }
                        return end;
                    }
                    j += 1;
                    if j >= lines.len() {
                        return end;
                    }
                    tail = lines[j].to_string();
                }
                continue;
            }
            if let Some(q) = ['"', '\''].into_iter().find(|q| body.starts_with(*q)) {
                let inner = &body[1..];
                if let Some(pos) = inner.find(q) {
                    if blank_or_comment(&inner[pos + 1..]) {
                        end = offsets[i + 1];
                        i += 1;
                        continue;
                    }
                }
                return end;
            }
        }
        if t.starts_with("from __future__ import") {
            let mut j = i;
            let mut depth: i32 = 0;
            loop {
                let code_part = lines[j].split('#').next().unwrap_or("");
                depth += code_part.matches('(').count() as i32;
                depth -= code_part.matches(')').count() as i32;
                let continued = code_part.trim_end().ends_with('\\');
                if depth <= 0 && !continued {
                    break;
                }
                j += 1;
                if j >= lines.len() {
                    return end;
                }
            }
            end = offsets[j + 1];
            i = j + 1;
            continue;
        }
        break;
    }
    end
}

/// Insert `preamble` into `code` after any module docstring and `__future__` imports, so a
/// candidate that begins with `from __future__ import ...` stays valid Python.
pub fn with_python_preamble(preamble: &str, code: &str) -> String {
    let (head, tail) = code.split_at(python_prologue_end(code));
    let mut out = String::with_capacity(preamble.len() + code.len() + 2);
    out.push_str(head);
    if !head.is_empty() && !head.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(preamble);
    out.push_str(tail);
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out
}

/// True when a fence info string names Python (or names nothing).
fn fence_is_python(info: &str) -> bool {
    let first = info
        .split(|c: char| c.is_whitespace() || c == ',' || c == ';')
        .next()
        .unwrap_or("")
        .trim_matches(|c: char| c == '{' || c == '}' || c == '.')
        .trim_start_matches("language-")
        .split(':')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    if first.is_empty() {
        return true;
    }
    let rest = first
        .strip_prefix("python")
        .or_else(|| first.strip_prefix("py"));
    matches!(rest, Some(r) if r.chars().all(|c| c.is_ascii_digit() || c == '.'))
}

/// Extract the primary Python code block from an LLM response, plus whether the
/// code fence was left unclosed (a strong signal of mid-code truncation).
///
/// The one extraction routine for every arm. Python-tagged blocks win over untagged ones,
/// then the longest wins; blocks tagged with another language are skipped whole; the result
/// never contains a fence line.
pub fn extract_code_block_with_meta(text: &str) -> (String, bool) {
    let clean = strip_think_tags(text);
    // (code, unclosed, tagged)
    let mut blocks: Vec<(String, bool, bool)> = Vec::new();
    let mut saw_fence = false;
    let mut in_fence = false;
    let mut python = false;
    let mut tagged = false;
    let mut cur = String::new();

    for line in clean.lines() {
        let trimmed = line.trim();
        if !in_fence {
            if let Some(after) = trimmed.strip_prefix("```") {
                saw_fence = true;
                let info = after.trim_start_matches('`').trim();
                if info.contains("```") {
                    continue; // one-line fence pair, not a block
                }
                in_fence = true;
                python = fence_is_python(info);
                tagged = !info.is_empty();
                cur.clear();
            }
        } else if trimmed.starts_with("```") {
            let candidate = cur.trim().to_string();
            if python && !candidate.is_empty() {
                blocks.push((candidate, false, tagged));
            }
            cur.clear();
            in_fence = false;
        } else if python {
            cur.push_str(line);
            cur.push('\n');
        }
    }
    // Recover unclosed code fence if truncated near end of stream.
    if in_fence && python {
        let candidate = cur.trim().to_string();
        if !candidate.is_empty() {
            blocks.push((candidate, true, tagged));
        }
    }

    if let Some((best, unclosed, _)) = blocks
        .into_iter()
        .max_by_key(|(b, _, tagged)| (*tagged, b.len()))
    {
        return (best, unclosed);
    }
    if saw_fence {
        // Fences exist but hold no Python: there is no program to extract.
        return (String::new(), false);
    }

    let trimmed = clean.trim();
    if trimmed.contains("def ")
        || trimmed.contains("import ")
        || trimmed.contains("class Solution")
        || trimmed.contains("print(")
    {
        return (trimmed.to_string(), false);
    }
    (String::new(), false)
}

/// Extract the primary Python code block from an LLM response.
pub fn extract_code_block(text: &str) -> String {
    extract_code_block_with_meta(text).0
}

/// Whitespace-normalized stdout comparison helper matching competitive programming judges.
pub fn normalize_stdout(raw: &str) -> String {
    let owned = raw.replace("\r\n", "\n");
    let mut collected: Vec<&str> = owned.trim().lines().map(|l| l.trim_end()).collect();
    while matches!(collected.last(), Some(s) if s.is_empty()) {
        collected.pop();
    }
    collected.join("\n")
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    s.chars().take(max_chars).collect()
}

fn tail_chars(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        return s.to_string();
    }
    s.chars().skip(count - max_chars).collect()
}

fn resolve_chat_url(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.ends_with("/v1/chat/completions") {
        trimmed.to_string()
    } else if trimmed.ends_with("/v1") {
        format!("{trimmed}/chat/completions")
    } else {
        format!("{trimmed}/v1/chat/completions")
    }
}

/// Deterministic candidate ranking tuple with strict public-test dominance (v2.5):
/// `(verified_strict, pub_all_strict, public_passed, public_bps, oracle_bps, tle_passed_strict, verify_cmd_passed, consensus_votes, has_code, neg_runtime_ms)`
///
/// Guarantees that a candidate passing MORE public tests ALWAYS beats one passing fewer public
/// tests — partial oracle scores, TLE flags, consensus votes, or spurious `verified_all` flags
/// can NEVER override `public_passed < public_total`.
pub fn candidate_rank_key(
    ev: &VerificationOutcome,
    code: &str,
    consensus_votes: usize,
) -> (u8, u8, u32, u32, u32, u8, u8, usize, u8, i64) {
    let has_code = u8::from(!code.trim().is_empty());
    let pub_all_strict = u8::from(
        has_code == 1
            && ev.public_all
            && (ev.public_total == 0 || ev.public_passed >= ev.public_total),
    );
    let pub_passed = if has_code == 1 {
        ev.public_passed.min(u32::MAX as usize) as u32
    } else {
        0
    };
    let pub_bps = if has_code == 0 {
        0
    } else if ev.public_total > 0 {
        ((ev.public_passed as u64 * 10_000) / ev.public_total as u64) as u32
    } else if ev.public_all {
        10_000
    } else {
        0
    };
    let verified_strict = u8::from(pub_all_strict == 1 && ev.verified_all);
    let oracle_bps = if pub_all_strict == 0 {
        0
    } else if ev.oracle_valid {
        if ev.oracle_total > 0 {
            ((ev.oracle_passed as u64 * 10_000) / ev.oracle_total as u64) as u32
        } else {
            0
        }
    } else if ev.fuzz_crashes == 0 {
        10_000
    } else {
        0
    };
    let tle_strict = u8::from(pub_all_strict == 1 && ev.tle_passed);
    let verify_cmd_strict = u8::from(pub_all_strict == 1 && ev.verify_cmd_passed);
    let votes_strict = if pub_all_strict == 1 {
        consensus_votes
    } else {
        0
    };
    let neg_rt = -(ev.runtime_ms.min(i64::MAX as u64) as i64);
    (
        verified_strict,
        pub_all_strict,
        pub_passed,
        pub_bps,
        oracle_bps,
        tle_strict,
        verify_cmd_strict,
        votes_strict,
        has_code,
        neg_rt,
    )
}

// ---------------------------------------------------------------------------
// Async SSE Chat Completions Client with Sub-ms Early-Cancel & Honest Usage
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ChatRequestOpts<'a> {
    url: &'a str,
    api_key: &'a str,
    model: &'a str,
    messages: Vec<Value>,
    temperature: f64,
    max_tokens: u32,
    reasoning_effort: &'a str,
    max_thinking_tokens: Option<u32>,
    timeout: Duration,
}

async fn stream_chat_completion(
    client: &reqwest::Client,
    opts: ChatRequestOpts<'_>,
    cancel: Option<&Arc<SharedCancel>>,
    semaphore: Option<&Arc<tokio::sync::Semaphore>>,
) -> ChatCallOutcome {
    if let Some(c) = cancel {
        if c.is_cancelled() {
            return ChatCallOutcome {
                finish_reason: "cancelled_before_start".into(),
                cancelled: true,
                api_called: false,
                ..Default::default()
            };
        }
    }

    let t0 = Instant::now();
    // Compute absolute deadline BEFORE semaphore acquisition so queued branches
    // NEVER overrun the wave wall-clock budget!
    let deadline = tokio::time::Instant::now() + opts.timeout;

    let _permit = if let Some(sem) = semaphore {
        if let Some(c) = cancel {
            tokio::select! {
                biased;
                _ = c.notify.notified() => {
                    return ChatCallOutcome {
                        finish_reason: "cancelled_before_start".into(),
                        cancelled: true,
                        api_called: false,
                        ..Default::default()
                    };
                }
                _ = tokio::time::sleep_until(deadline) => {
                    return ChatCallOutcome {
                        finish_reason: "timeout".into(),
                        wall_ms: t0.elapsed().as_millis() as u64,
                        api_called: false,
                        error: Some(format!("semaphore_wait_timeout({}s)", opts.timeout.as_secs())),
                        ..Default::default()
                    };
                }
                p = sem.acquire() => p.ok(),
            }
        } else {
            match tokio::time::timeout_at(deadline, sem.acquire()).await {
                Ok(p) => p.ok(),
                Err(_) => {
                    return ChatCallOutcome {
                        finish_reason: "timeout".into(),
                        wall_ms: t0.elapsed().as_millis() as u64,
                        api_called: false,
                        error: Some(format!("semaphore_wait_timeout({}s)", opts.timeout.as_secs())),
                        ..Default::default()
                    };
                }
            }
        }
    } else {
        None
    };

    if let Some(c) = cancel {
        if c.is_cancelled() {
            return ChatCallOutcome {
                finish_reason: "cancelled_before_start".into(),
                cancelled: true,
                api_called: false,
                ..Default::default()
            };
        }
    }
    if tokio::time::Instant::now() + Duration::from_secs(12) >= deadline {
        return ChatCallOutcome {
            finish_reason: "timeout".into(),
            wall_ms: t0.elapsed().as_millis() as u64,
            api_called: false,
            error: Some("insufficient_time_after_semaphore".into()),
            ..Default::default()
        };
    }

    let prompt_chars: usize = opts
        .messages
        .iter()
        .filter_map(|m| m.get("content").and_then(Value::as_str))
        .map(str::len)
        .sum();
    let est_prompt_tokens = ((prompt_chars / 4) as u64 + 24).max(1);

    let mut body = json!({
        "model": opts.model,
        "messages": opts.messages,
        "temperature": opts.temperature,
        "max_tokens": opts.max_tokens,
        "reasoning_effort": opts.reasoning_effort,
        "stream": true,
        "stream_options": { "include_usage": true },
    });
    if let Some(mt) = opts.max_thinking_tokens {
        body["max_thinking_tokens"] = json!(mt);
    }

    let mut req = client
        .post(opts.url)
        .header("Accept", "text/event-stream")
        .header("Content-Type", "application/json")
        .json(&body);
    if !opts.api_key.trim().is_empty() {
        req = req.bearer_auth(opts.api_key.trim());
    }

    let send_res = if let Some(c) = cancel {
        tokio::select! {
            biased;
            _ = c.notify.notified() => {
                return ChatCallOutcome {
                    finish_reason: "cancelled".into(),
                    prompt_tokens: est_prompt_tokens,
                    wall_ms: t0.elapsed().as_millis() as u64,
                    cancelled: true,
                    api_called: true,
                    ..Default::default()
                };
            }
            _ = tokio::time::sleep_until(deadline) => {
                return ChatCallOutcome {
                    finish_reason: "timeout".into(),
                    prompt_tokens: est_prompt_tokens,
                    wall_ms: t0.elapsed().as_millis() as u64,
                    api_called: true,
                    error: Some(format!("request_timeout({}s)", opts.timeout.as_secs())),
                    ..Default::default()
                };
            }
            resp = req.send() => resp,
        }
    } else {
        match tokio::time::timeout_at(deadline, req.send()).await {
            Ok(r) => r,
            Err(_) => {
                return ChatCallOutcome {
                    finish_reason: "timeout".into(),
                    prompt_tokens: est_prompt_tokens,
                    wall_ms: t0.elapsed().as_millis() as u64,
                    api_called: true,
                    error: Some(format!("request_timeout({}s)", opts.timeout.as_secs())),
                    ..Default::default()
                };
            }
        }
    };

    let mut resp = match send_res {
        Ok(r) => r,
        Err(e) => {
            return ChatCallOutcome {
                finish_reason: "error".into(),
                prompt_tokens: est_prompt_tokens,
                wall_ms: t0.elapsed().as_millis() as u64,
                api_called: true,
                error: Some(truncate_chars(&e.to_string(), 240)),
                ..Default::default()
            };
        }
    };

    let status = resp.status();
    if !status.is_success() {
        let err_body = resp.text().await.unwrap_or_default();
        return ChatCallOutcome {
            finish_reason: "error".into(),
            prompt_tokens: est_prompt_tokens,
            wall_ms: t0.elapsed().as_millis() as u64,
            api_called: true,
            error: Some(format!(
                "HTTP {}: {}",
                status.as_u16(),
                truncate_chars(&err_body, 220)
            )),
            ..Default::default()
        };
    }

    let is_json = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.to_ascii_lowercase().contains("application/json"));

    if is_json {
        let text = resp.text().await.unwrap_or_default();
        return parse_non_streaming_completion(&text, est_prompt_tokens, t0.elapsed());
    }

    let mut content = String::new();
    let mut reasoning = String::new();
    let mut finish_reason = String::from("unknown");
    let mut pt: u64 = 0;
    let mut ct: u64 = 0;
    let mut rt: u64 = 0;
    let mut content_chunks: u64 = 0;
    let mut reasoning_chunks: u64 = 0;
    let mut cancelled_flag = false;
    let mut err_msg: Option<String> = None;
    let mut buf = String::new();
    let mut saw_done = false;

    loop {
        if let Some(c) = cancel {
            if c.is_cancelled() {
                cancelled_flag = true;
                finish_reason = "cancelled".into();
                break;
            }
        }
        let next_chunk = if let Some(c) = cancel {
            tokio::select! {
                biased;
                _ = c.notify.notified() => {
                    cancelled_flag = true;
                    finish_reason = "cancelled".into();
                    break;
                }
                _ = tokio::time::sleep_until(deadline) => {
                    finish_reason = "timeout".into();
                    err_msg = Some(format!("stream_timeout({}s)", opts.timeout.as_secs()));
                    break;
                }
                chunk = resp.chunk() => chunk,
            }
        } else {
            match tokio::time::timeout_at(deadline, resp.chunk()).await {
                Ok(c) => c,
                Err(_) => {
                    finish_reason = "timeout".into();
                    err_msg = Some(format!("stream_timeout({}s)", opts.timeout.as_secs()));
                    break;
                }
            }
        };

        let bytes = match next_chunk {
            Ok(Some(b)) => b,
            Ok(None) => break,
            Err(e) => {
                if cancel.is_some_and(|c| c.is_cancelled()) {
                    cancelled_flag = true;
                    finish_reason = "cancelled".into();
                } else {
                    finish_reason = "error".into();
                    err_msg = Some(truncate_chars(&e.to_string(), 240));
                }
                break;
            }
        };

        buf.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(nl) = buf.find('\n') {
            let line = buf[..nl].trim_end_matches('\r').trim().to_string();
            buf.drain(..=nl);
            if process_sse_line(
                &line,
                &mut content,
                &mut reasoning,
                &mut finish_reason,
                &mut pt,
                &mut ct,
                &mut rt,
                &mut content_chunks,
                &mut reasoning_chunks,
            ) {
                saw_done = true;
                break;
            }
        }
        if saw_done {
            break;
        }
    }

    // Flush any remaining trailing line without newline.
    if !buf.trim().is_empty() && !saw_done {
        let trailing = buf.trim().to_string();
        let _ = process_sse_line(
            &trailing,
            &mut content,
            &mut reasoning,
            &mut finish_reason,
            &mut pt,
            &mut ct,
            &mut rt,
            &mut content_chunks,
            &mut reasoning_chunks,
        );
    }

    // Honest conservative fallback when stream aborts before server sends final usage chunk.
    if pt == 0 {
        pt = est_prompt_tokens;
    }
    if ct == 0 && (content_chunks > 0 || reasoning_chunks > 0) {
        ct = content_chunks + reasoning_chunks;
    }
    if rt == 0 && reasoning_chunks > 0 {
        rt = reasoning_chunks;
    }

    ChatCallOutcome {
        content,
        reasoning,
        finish_reason,
        prompt_tokens: pt,
        completion_tokens: ct,
        reasoning_tokens: rt,
        wall_ms: t0.elapsed().as_millis() as u64,
        cancelled: cancelled_flag,
        api_called: true,
        error: err_msg,
    }
}

#[allow(clippy::too_many_arguments)]
fn process_sse_line(
    line: &str,
    content: &mut String,
    reasoning: &mut String,
    finish_reason: &mut String,
    pt: &mut u64,
    ct: &mut u64,
    rt: &mut u64,
    content_chunks: &mut u64,
    reasoning_chunks: &mut u64,
) -> bool {
    let Some(payload) = line.strip_prefix("data:") else {
        return false;
    };
    let data = payload.trim();
    if data.is_empty() {
        return false;
    }
    if data == "[DONE]" {
        return true;
    }
    let Ok(ev) = serde_json::from_str::<Value>(data) else {
        return false;
    };
    record_served_model(&ev);
    if let Some(u) = ev.get("usage").and_then(Value::as_object) {
        if let Some(v) = u.get("prompt_tokens").and_then(Value::as_u64) {
            if v > 0 {
                *pt = v;
            }
        }
        if let Some(v) = u.get("completion_tokens").and_then(Value::as_u64) {
            if v > 0 {
                *ct = v;
            }
        }
        let r_tok = u
            .get("completion_tokens_details")
            .and_then(|d| d.get("reasoning_tokens"))
            .and_then(Value::as_u64)
            .or_else(|| u.get("reasoning_tokens").and_then(Value::as_u64))
            .unwrap_or(0);
        if r_tok > 0 {
            *rt = r_tok;
        }
    }
    if let Some(ch0) = ev
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
    {
        if let Some(fr) = ch0.get("finish_reason").and_then(Value::as_str) {
            if !fr.is_empty() {
                *finish_reason = fr.to_string();
            }
        }
        if let Some(delta) = ch0.get("delta").and_then(Value::as_object) {
            if let Some(c) = delta.get("content").and_then(Value::as_str) {
                if !c.is_empty() {
                    content.push_str(c);
                    *content_chunks += 1;
                }
            }
            if let Some(rc) = delta
                .get("reasoning_content")
                .or_else(|| delta.get("reasoning"))
                .and_then(Value::as_str)
            {
                if !rc.is_empty() {
                    reasoning.push_str(rc);
                    *reasoning_chunks += 1;
                }
            }
        }
    }
    false
}

fn parse_non_streaming_completion(
    body: &str,
    est_prompt_tokens: u64,
    elapsed: Duration,
) -> ChatCallOutcome {
    let Ok(val) = serde_json::from_str::<Value>(body) else {
        return ChatCallOutcome {
            finish_reason: "error".into(),
            prompt_tokens: est_prompt_tokens,
            wall_ms: elapsed.as_millis() as u64,
            api_called: true,
            error: Some("invalid JSON response".into()),
            ..Default::default()
        };
    };
    record_served_model(&val);
    let mut pt = val
        .pointer("/usage/prompt_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if pt == 0 {
        pt = est_prompt_tokens;
    }
    let ct = val
        .pointer("/usage/completion_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let rt = val
        .pointer("/usage/completion_tokens_details/reasoning_tokens")
        .and_then(Value::as_u64)
        .or_else(|| {
            val.pointer("/usage/reasoning_tokens")
                .and_then(Value::as_u64)
        })
        .unwrap_or(0);
    let content = val
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let reasoning = val
        .pointer("/choices/0/message/reasoning_content")
        .or_else(|| val.pointer("/choices/0/message/reasoning"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let finish_reason = val
        .pointer("/choices/0/finish_reason")
        .and_then(Value::as_str)
        .unwrap_or("stop")
        .to_string();
    ChatCallOutcome {
        content,
        reasoning,
        finish_reason,
        prompt_tokens: pt,
        completion_tokens: ct,
        reasoning_tokens: rt,
        wall_ms: elapsed.as_millis() as u64,
        cancelled: false,
        api_called: true,
        error: None,
    }
}

// ---------------------------------------------------------------------------
// Native Rust Local Subprocess Verifier (Stdin/Stdout, Verify-Cmd, Functional)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct StdinRunOutput {
    pub exit_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub elapsed_ms: u64,
    pub timed_out: bool,
}

/// Pure Rust async subprocess runner feeding `stdin_data` to `python_bin <script>`
/// with hard timeout and `kill_on_drop(true)`.
pub async fn run_python_stdin_case(
    python_bin: &str,
    script_path: &Path,
    cwd: &Path,
    stdin_data: &str,
    timeout: Duration,
) -> Result<StdinRunOutput> {
    let t0 = Instant::now();
    let resolved_bin = exe::find(python_bin).unwrap_or_else(|| PathBuf::from(python_bin));
    let mut cmd = exe::tokio_command(&resolved_bin);
    cmd.arg(script_path)
        .current_dir(cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let mut child = cmd
        .spawn()
        .with_context(|| format!("spawning `{python_bin}` for stdin test"))?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(stdin_data.as_bytes()).await;
        let _ = stdin.shutdown().await;
    }

    match tokio::time::timeout(timeout, child.wait_with_output()).await {
        Ok(Ok(out)) => Ok(StdinRunOutput {
            exit_code: out.status.code(),
            stdout: String::from_utf8_lossy(&out.stdout).to_string(),
            stderr: String::from_utf8_lossy(&out.stderr).to_string(),
            elapsed_ms: t0.elapsed().as_millis() as u64,
            timed_out: false,
        }),
        Ok(Err(e)) => Err(e.into()),
        Err(_) => {
            // `child` is dropped with `kill_on_drop(true)`, terminating the process immediately.
            Ok(StdinRunOutput {
                exit_code: None,
                stdout: String::new(),
                stderr: format!("Timed out after {} ms", timeout.as_millis()),
                elapsed_ms: t0.elapsed().as_millis() as u64,
                timed_out: true,
            })
        }
    }
}

/// Pure Rust custom `--verify-cmd` runner (`sh -c <cmd>` with `SOLUTION_PATH` set).
pub async fn run_verify_cmd(
    verify_cmd: &str,
    solution_path: &Path,
    cwd: &Path,
    timeout: Duration,
) -> Result<(bool, String, u64)> {
    let t0 = Instant::now();
    let sh_bin = exe::find("sh").unwrap_or_else(|| PathBuf::from("/bin/sh"));
    let mut cmd = exe::tokio_command(&sh_bin);
    cmd.arg("-c")
        .arg(verify_cmd)
        .current_dir(cwd)
        .env("SOLUTION_PATH", solution_path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let child = cmd
        .spawn()
        .with_context(|| format!("spawning verify-cmd `{verify_cmd}`"))?;

    match tokio::time::timeout(timeout, child.wait_with_output()).await {
        Ok(Ok(out)) => {
            let ms = t0.elapsed().as_millis() as u64;
            if out.status.success() {
                Ok((true, String::new(), ms))
            } else {
                let stderr = String::from_utf8_lossy(&out.stderr);
                let stdout = String::from_utf8_lossy(&out.stdout);
                let detail = if !stderr.trim().is_empty() {
                    tail_chars(stderr.trim(), 420)
                } else {
                    tail_chars(stdout.trim(), 420)
                };
                Ok((
                    false,
                    format!(
                        "verify-cmd exited with code {:?}: {detail}",
                        out.status.code()
                    ),
                    ms,
                ))
            }
        }
        Ok(Err(e)) => Err(e.into()),
        Err(_) => Ok((
            false,
            format!("verify-cmd timed out after {} ms", timeout.as_millis()),
            t0.elapsed().as_millis() as u64,
        )),
    }
}

/// Pure Rust verifier for stdin/stdout problems (+ optional precomputed Stage 0 JSON oracle/max cases + `--verify-cmd`).
pub async fn verify_stdin_candidate(
    python_bin: &str,
    ws: &Path,
    code: &str,
    public_tests: &[PublicTestCase],
    oracle_valid: bool,
    tle_ms: u64,
    verify_cmd: Option<&str>,
) -> VerificationOutcome {
    let mut out = VerificationOutcome {
        public_total: public_tests.len(),
        public_all: public_tests.is_empty(),
        oracle_valid,
        oracle_all: !oracle_valid,
        tle_passed: true,
        verify_cmd_passed: verify_cmd.is_none(),
        runtime_ms: 99_999,
        ..Default::default()
    };

    if code.trim().is_empty() {
        out.public_all = false;
        out.tle_passed = false;
        out.verify_cmd_passed = false;
        out.feedback =
            "Empty code block emitted; output a complete ```python ... ``` solution.".into();
        return out;
    }

    let syn = crate::syntax_gate::check_code(
        crate::syntax_gate::SyntaxLang::Python,
        code,
        Some(python_bin),
    )
    .await;
    if !syn.ok {
        out.public_all = false;
        out.oracle_all = false;
        out.tle_passed = false;
        out.verify_cmd_passed = false;
        out.feedback = syn.format_diagnostic();
        return out;
    }

    let sol_path = ws.join("solution.py");
    if let Err(e) = std::fs::write(&sol_path, format!("{code}\n")) {
        out.feedback = format!("failed writing solution.py: {e}");
        return out;
    }

    let t_total = Instant::now();
    let per_test_timeout = Duration::from_millis((tle_ms + 1500).max(2500));

    // 1. Public tests (pure Rust subprocess execution + whitespace-normalized stdout diff)
    let mut pub_fails: Vec<String> = Vec::new();
    for (idx, tc) in public_tests.iter().enumerate() {
        match run_python_stdin_case(python_bin, &sol_path, ws, &tc.input, per_test_timeout).await {
            Ok(run) if run.timed_out => {
                pub_fails.push(format!(
                    "Public test {idx} TIMEOUT (> {} ms) on input={:?}",
                    per_test_timeout.as_millis(),
                    truncate_chars(&tc.input, 120)
                ));
            }
            Ok(run) if run.exit_code != Some(0) => {
                pub_fails.push(format!(
                    "Public test {idx} RUNTIME ERROR (rc={:?}): {}",
                    run.exit_code,
                    tail_chars(run.stderr.trim(), 280)
                ));
            }
            Ok(run) => {
                let got = normalize_stdout(&run.stdout);
                let exp = normalize_stdout(&tc.output);
                if got == exp {
                    out.public_passed += 1;
                } else {
                    pub_fails.push(format!(
                        "Public test {idx} WRONG ANSWER:\n  input={:?}\n  expected={:?}\n  got={:?}",
                        truncate_chars(&tc.input, 140),
                        truncate_chars(&exp, 140),
                        truncate_chars(&got, 140)
                    ));
                }
            }
            Err(e) => {
                pub_fails.push(format!("Public test {idx} SPAWN ERROR: {e}"));
            }
        }
    }

    let pub_ms = t_total.elapsed().as_millis() as u64;
    out.public_all = public_tests.is_empty() || out.public_passed == out.public_total;
    if !out.public_all {
        out.feedback = format!(
            "Passed {}/{} public tests.\n{}",
            out.public_passed,
            out.public_total,
            pub_fails.into_iter().take(2).collect::<Vec<_>>().join("\n")
        );
        out.runtime_ms = pub_ms;
        return out;
    }

    // 2. Optional custom `--verify-cmd`
    if let Some(cmd_str) = verify_cmd {
        let cmd_timeout = Duration::from_millis((tle_ms * 4).max(8000));
        match run_verify_cmd(cmd_str, &sol_path, ws, cmd_timeout).await {
            Ok((true, _, _)) => {
                out.verify_cmd_passed = true;
            }
            Ok((false, msg, ms)) => {
                out.verify_cmd_passed = false;
                out.feedback = format!("Public tests passed, but --verify-cmd failed:\n{msg}");
                out.runtime_ms = ms;
                return out;
            }
            Err(e) => {
                out.verify_cmd_passed = false;
                out.feedback = format!("--verify-cmd spawn error: {e}");
                out.runtime_ms = t_total.elapsed().as_millis() as u64;
                return out;
            }
        }
    }

    // 3. Differential oracle (when valid and precomputed `oracle_cases.json` exists)
    //    OR 200-case deterministic boundary + small random fuzzing (when no ground-truth oracle).
    let oracle_json_path = ws.join("oracle_cases.json");
    let small_json_path = ws.join("small_inputs.json");
    if oracle_valid && oracle_json_path.is_file() {
        if let Ok(raw) = std::fs::read_to_string(&oracle_json_path) {
            if let Ok(pairs) = serde_json::from_str::<Vec<(String, String)>>(&raw) {
                let capped: Vec<(String, String)> = pairs.into_iter().take(350).collect();
                out.oracle_total = capped.len();
                let mut mismatches: Vec<(usize, String, Option<(String, String, String)>)> =
                    Vec::new();
                let t_or = Instant::now();
                let small_timeout = Duration::from_millis(1200);
                for (idx, (inp, exp)) in capped.iter().enumerate() {
                    if t_or.elapsed() > Duration::from_secs(12) {
                        mismatches.push((
                            999_999,
                            format!(
                                "ORACLE TIMEOUT after {idx}/{} small cases",
                                out.oracle_total
                            ),
                            None,
                        ));
                        break;
                    }
                    match run_python_stdin_case(python_bin, &sol_path, ws, inp, small_timeout).await
                    {
                        Ok(run) if !run.timed_out && run.exit_code == Some(0) => {
                            let got = normalize_stdout(&run.stdout);
                            let exp_n = normalize_stdout(exp);
                            if got == exp_n {
                                out.oracle_passed += 1;
                            } else {
                                mismatches.push((
                                    inp.len(),
                                    format!(
                                        "Counterexample {idx}: input={:?} expected={:?} got={:?}",
                                        truncate_chars(inp, 140),
                                        truncate_chars(&exp_n, 120),
                                        truncate_chars(&got, 120)
                                    ),
                                    Some((
                                        truncate_chars(inp, 360),
                                        truncate_chars(&got, 200),
                                        truncate_chars(&exp_n, 200),
                                    )),
                                ));
                            }
                        }
                        Ok(run) => {
                            mismatches.push((
                                inp.len(),
                                format!(
                                    "Oracle crash/timeout {idx}: input={:?} err={}",
                                    truncate_chars(inp, 140),
                                    tail_chars(run.stderr.trim(), 180)
                                ),
                                None,
                            ));
                        }
                        Err(e) => {
                            mismatches.push((
                                inp.len(),
                                format!("Oracle spawn error {idx}: {e}"),
                                None,
                            ));
                        }
                    }
                }
                out.oracle_all = out.oracle_total > 0 && out.oracle_passed == out.oracle_total;
                if !out.oracle_all {
                    mismatches.sort_by_key(|(sz, _, _)| *sz);
                    out.oracle_first_mismatch = mismatches
                        .iter()
                        .find_map(|(_, _, triple)| triple.clone());
                    let top: Vec<String> =
                        mismatches.into_iter().take(3).map(|(_, s, _)| s).collect();
                    out.feedback = format!(
                        "Public tests ALL PASSED ({}/{}), but differential oracle (boundary + small random) passed only {}/{}.\nSmallest failing counterexamples:\n- {}",
                        out.public_passed,
                        out.public_total,
                        out.oracle_passed,
                        out.oracle_total,
                        top.join("\n- ")
                    );
                    out.runtime_ms = t_total.elapsed().as_millis() as u64;
                    return out;
                }
            }
        }
    } else if small_json_path.is_file() {
        if let Ok(raw) = std::fs::read_to_string(&small_json_path) {
            if let Ok(smalls) = serde_json::from_str::<Vec<String>>(&raw) {
                use sha2::{Digest, Sha256};
                let mut hasher = Sha256::new();
                let mut count = 0usize;
                let mut fuzz_outputs: Vec<(String, String)> = Vec::new();
                let t_fz = Instant::now();
                for (idx, inp) in smalls.iter().take(350).enumerate() {
                    if t_fz.elapsed() > Duration::from_secs(15) {
                        break;
                    }
                    match run_python_stdin_case(
                        python_bin,
                        &sol_path,
                        ws,
                        inp,
                        Duration::from_millis(1200),
                    )
                    .await
                    {
                        Ok(run) if !run.timed_out && run.exit_code == Some(0) => {
                            let norm = normalize_stdout(&run.stdout);
                            hasher.update(norm.as_bytes());
                            hasher.update(b"\x1f");
                            fuzz_outputs.push((
                                truncate_chars(inp, 360),
                                truncate_chars(&norm, 240),
                            ));
                            count += 1;
                        }
                        Ok(run) => {
                            out.fuzz_crashes += 1;
                            out.feedback = format!(
                                "Public tests passed, but crashed/timed out on boundary/fuzz input {idx}: input={:?} err={}",
                                truncate_chars(inp, 140),
                                tail_chars(run.stderr.trim(), 200)
                            );
                            out.runtime_ms = t_total.elapsed().as_millis() as u64;
                            return out;
                        }
                        Err(_) => {
                            out.fuzz_crashes += 1;
                            break;
                        }
                    }
                }
                if count > 0 {
                    out.fuzz_count = count;
                    out.fuzz_sig = Some(format!("{:x}", hasher.finalize()));
                    out.fuzz_outputs = fuzz_outputs;
                }
            }
        }
    }

    // 4. Max-constraint TLE check (`max_cases.json`)
    let max_json_path = ws.join("max_cases.json");
    if max_json_path.is_file() {
        if let Ok(raw) = std::fs::read_to_string(&max_json_path) {
            if let Ok(max_cases) = serde_json::from_str::<Vec<String>>(&raw) {
                if !max_cases.is_empty() {
                    out.max_valid = true;
                    let hard_cap = Duration::from_millis(tle_ms + 1500);
                    let mut worst_ms = 0u64;
                    for (idx, inp) in max_cases.iter().enumerate() {
                        match run_python_stdin_case(python_bin, &sol_path, ws, inp, hard_cap).await
                        {
                            Ok(run) => {
                                worst_ms = worst_ms.max(run.elapsed_ms);
                                if run.timed_out || run.elapsed_ms > tle_ms {
                                    out.max_wall_ms = worst_ms;
                                    out.tle_passed = false;
                                    out.feedback = format!(
                                        "Public & small tests passed, but MAX-CONSTRAINT TLE [case {idx}]: took {}ms > {}ms limit! Optimize asymptotic time complexity.",
                                        run.elapsed_ms, tle_ms
                                    );
                                    out.runtime_ms = worst_ms;
                                    return out;
                                }
                                if run.exit_code != Some(0) {
                                    out.max_wall_ms = worst_ms;
                                    out.tle_passed = false;
                                    out.feedback = format!(
                                        "Public & small tests passed, but MAX-CONSTRAINT ERROR [case {idx}] (rc={:?}): {}",
                                        run.exit_code,
                                        tail_chars(run.stderr.trim(), 260)
                                    );
                                    out.runtime_ms = worst_ms;
                                    return out;
                                }
                            }
                            Err(e) => {
                                out.tle_passed = false;
                                out.feedback = format!("MAX-CONSTRAINT SPAWN ERROR: {e}");
                                out.runtime_ms = t_total.elapsed().as_millis() as u64;
                                return out;
                            }
                        }
                    }
                    out.max_wall_ms = worst_ms;
                }
            }
        }
    }

    out.verified_all = out.public_all
        && out.oracle_all
        && out.tle_passed
        && out.verify_cmd_passed
        && out.fuzz_crashes == 0;
    out.runtime_ms = if out.max_wall_ms > 0 {
        out.max_wall_ms
    } else {
        pub_ms
    };
    out
}

/// Functional verifier (LeetCode-style `class Solution: def <func_name>(...)`) executed inside an
/// isolated Python subprocess managed by pure Rust `tokio::process::Command` with hard timeout.
#[allow(clippy::too_many_arguments)]
pub async fn verify_functional_candidate(
    python_bin: &str,
    ws: &Path,
    code: &str,
    func_name: &str,
    oracle_valid: bool,
    max_valid: bool,
    tle_ms: u64,
    verify_cmd: Option<&str>,
) -> VerificationOutcome {
    let mut out = VerificationOutcome {
        oracle_valid,
        oracle_all: !oracle_valid,
        max_valid,
        tle_passed: !max_valid,
        verify_cmd_passed: verify_cmd.is_none(),
        runtime_ms: 99_999,
        ..Default::default()
    };

    if code.trim().is_empty() {
        out.feedback =
            "Empty code block emitted; output a complete ```python ... ``` solution.".into();
        return out;
    }

    let syn = crate::syntax_gate::check_code(
        crate::syntax_gate::SyntaxLang::Python,
        code,
        Some(python_bin),
    )
    .await;
    if !syn.ok {
        out.public_all = false;
        out.oracle_all = false;
        out.tle_passed = false;
        out.verify_cmd_passed = false;
        out.feedback = syn.format_diagnostic();
        return out;
    }

    let sol_path = ws.join("solution.py");
    if let Err(e) = std::fs::write(&sol_path, format!("{code}\n")) {
        out.feedback = format!("failed writing solution.py: {e}");
        return out;
    }
    if let Err(e) = std::fs::write(
        ws.join(FUNCTIONAL_PREPARED_FILE),
        with_python_preamble(FUNCTIONAL_PREAMBLE, code),
    ) {
        out.feedback = format!("failed writing {FUNCTIONAL_PREPARED_FILE}: {e}");
        return out;
    }

    let runner_path = ws.join("_gen_functional_verify.py");
    let script = build_functional_verifier_script(func_name, oracle_valid, max_valid, tle_ms);
    if let Err(e) = std::fs::write(&runner_path, script) {
        out.feedback = format!("failed writing functional verifier: {e}");
        return out;
    }

    let hard_timeout = Duration::from_millis((tle_ms * 3 + 9000).max(14000));
    let t0 = Instant::now();
    let resolved_bin = exe::find(python_bin).unwrap_or_else(|| PathBuf::from(python_bin));
    let mut cmd = exe::tokio_command(&resolved_bin);
    cmd.arg(&runner_path)
        .current_dir(ws)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            out.feedback = format!("spawn error: {e}");
            return out;
        }
    };

    match tokio::time::timeout(hard_timeout, child.wait_with_output()).await {
        Ok(Ok(proc_out)) => {
            let stdout = String::from_utf8_lossy(&proc_out.stdout);
            let last_line = stdout
                .lines()
                .rev()
                .find(|l| !l.trim().is_empty())
                .unwrap_or("");
            if let Ok(mut parsed) = serde_json::from_str::<VerificationOutcome>(last_line) {
                parsed.verify_cmd_passed = verify_cmd.is_none();
                if parsed.public_all {
                    if let Some(cmd_str) = verify_cmd {
                        match run_verify_cmd(cmd_str, &sol_path, ws, hard_timeout).await {
                            Ok((true, _, _)) => parsed.verify_cmd_passed = true,
                            Ok((false, msg, _)) => {
                                parsed.verify_cmd_passed = false;
                                parsed.verified_all = false;
                                parsed.feedback =
                                    format!("Public tests passed, but --verify-cmd failed:\n{msg}");
                            }
                            Err(e) => {
                                parsed.verify_cmd_passed = false;
                                parsed.verified_all = false;
                                parsed.feedback = format!("--verify-cmd error: {e}");
                            }
                        }
                    }
                }
                parsed.verified_all = parsed.public_all
                    && parsed.oracle_all
                    && parsed.tle_passed
                    && parsed.verify_cmd_passed
                    && parsed.fuzz_crashes == 0;
                parsed
            } else {
                let stderr = String::from_utf8_lossy(&proc_out.stderr);
                out.feedback = format!(
                    "Execution error: {}",
                    tail_chars(
                        if !stderr.trim().is_empty() {
                            stderr.trim()
                        } else {
                            stdout.trim()
                        },
                        360
                    )
                );
                out.runtime_ms = t0.elapsed().as_millis() as u64;
                out
            }
        }
        Ok(Err(e)) => {
            out.feedback = format!("verifier wait error: {e}");
            out.runtime_ms = t0.elapsed().as_millis() as u64;
            out
        }
        Err(_) => {
            out.tle_passed = false;
            out.max_wall_ms = hard_timeout.as_millis() as u64;
            out.runtime_ms = hard_timeout.as_millis() as u64;
            out.feedback = format!(
                "HARD TIMEOUT ({} ms) — infinite loop or severe asymptotic TLE! Rewrite with O(N) / O(N log N) algorithm.",
                hard_timeout.as_millis()
            );
            out
        }
    }
}

fn build_functional_verifier_script(
    func_name: &str,
    oracle_valid: bool,
    max_valid: bool,
    tle_ms: u64,
) -> String {
    let fn_json = serde_json::to_string(func_name).unwrap_or_else(|_| "\"solve\"".into());
    let or_py = if oracle_valid { "True" } else { "False" };
    let max_py = if max_valid { "True" } else { "False" };
    let tle_s = (tle_ms as f64) / 1000.0;
    format!(
        r#"#!/usr/bin/env python3
import ast, copy, hashlib, json, math, pickle, sys, time, traceback
from pathlib import Path

sys.setrecursionlimit(200000)
FUNC_NAME = {fn_json}
ORACLE_VALID = {or_py}
MAX_VALID = {max_py}
TLE_LIMIT_S = {tle_s:.3}

def pv(s):
    s = s.strip()
    try: return json.loads(s)
    except Exception:
        try: return ast.literal_eval(s)
        except Exception: return s

def eq(a, b):
    if a == b: return True
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return math.isclose(float(a), float(b), rel_tol=1e-5, abs_tol=1e-5)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        return all(eq(x, y) for x, y in zip(a, b))
    return False

def load_fn():
    prepared = Path("{FUNCTIONAL_PREPARED_FILE}").read_text(encoding="utf-8", errors="replace")
    ns = {{}}
    exec(compile(prepared, "solution.py", "exec"), ns)
    if "Solution" in ns:
        return getattr(ns["Solution"](), FUNC_NAME)
    return ns[FUNC_NAME]

def main():
    t_total = time.monotonic()
    out = {{
        "public_passed": 0,
        "public_total": 0,
        "public_all": False,
        "oracle_valid": ORACLE_VALID,
        "oracle_passed": 0,
        "oracle_total": 0,
        "oracle_all": (not ORACLE_VALID),
        "fuzz_crashes": 0,
        "fuzz_count": 0,
        "fuzz_sig": None,
        "fuzz_outputs": [],
        "oracle_first_mismatch": None,
        "max_valid": MAX_VALID,
        "tle_passed": (not MAX_VALID),
        "max_wall_ms": 0,
        "runtime_ms": 0,
        "verify_cmd_passed": True,
        "verified_all": False,
        "feedback": "",
    }}
    try:
        fn = load_fn()
    except Exception:
        tb = traceback.format_exc(limit=3)
        out["feedback"] = f"LOAD/SYNTAX ERROR:\n{{tb[-420:]}}"
        out["runtime_ms"] = int((time.monotonic() - t_total) * 1000)
        print(json.dumps(out))
        return

    pub_tests = json.load(open("public_tests.json"))
    out["public_total"] = len(pub_tests)
    pub_fails = []
    t_pub = time.monotonic()
    for idx, t in enumerate(pub_tests):
        try:
            arg_lines = [ln for ln in str(t["input"]).splitlines() if ln.strip() != ""]
            args = tuple(pv(ln) for ln in arg_lines)
            exp = pv(str(t["output"]))
            got = fn(*copy.deepcopy(args))
            if eq(got, exp):
                out["public_passed"] += 1
            else:
                pub_fails.append(f"Public test {{idx}} WRONG ANSWER:\n  input={{args!r}}\n  expected={{exp!r}}\n  got={{got!r}}"[:450])
        except Exception as e:
            tb = traceback.format_exc(limit=3)
            pub_fails.append(f"Public test {{idx}} EXCEPTION ({{type(e).__name__}}: {{e}}):\n{{tb[-300:]}}"[:450])
    pub_ms = int((time.monotonic() - t_pub) * 1000)
    out["public_all"] = (out["public_passed"] == out["public_total"] and out["public_total"] > 0)
    if not out["public_all"]:
        out["feedback"] = f"Passed {{out['public_passed']}}/{{out['public_total']}} public tests.\n" + "\n".join(pub_fails[:2])
        out["runtime_ms"] = pub_ms
        print(json.dumps(out))
        return

    if ORACLE_VALID and Path("oracle_cases.pkl").is_file():
        pairs = pickle.load(open("oracle_cases.pkl", "rb"))[:350]
        out["oracle_total"] = len(pairs)
        mismatches = []
        t_or = time.monotonic()
        for idx, (inp, exp) in enumerate(pairs):
            if time.monotonic() - t_or > 7.5:
                mismatches.append((999999, f"ORACLE TIMEOUT after {{idx}}/{{len(pairs)}} small/boundary cases", None))
                break
            try:
                got = fn(*copy.deepcopy(inp))
                if eq(got, exp):
                    out["oracle_passed"] += 1
                else:
                    mismatches.append((
                        len(repr(inp)),
                        f"Counterexample {{idx}}: input={{inp!r}} expected={{exp!r}} got={{got!r}}"[:360],
                        [repr(inp)[:360], repr(got)[:200], repr(exp)[:200]],
                    ))
            except Exception as e:
                mismatches.append((len(repr(inp)), f"Oracle crash {{idx}}: input={{inp!r}} err={{type(e).__name__}}: {{e}}"[:360], None))
        out["oracle_all"] = (out["oracle_passed"] == out["oracle_total"] and out["oracle_total"] > 0)
        if not out["oracle_all"]:
            mismatches.sort(key=lambda x: x[0])
            for m in mismatches:
                if m[2] is not None:
                    out["oracle_first_mismatch"] = m[2]
                    break
            top = [m[1] for m in mismatches[:3]]
            out["feedback"] = (
                f"Public tests ALL PASSED ({{out['public_passed']}}/{{out['public_total']}}), "
                f"but differential brute-force oracle (boundary + small random) passed only {{out['oracle_passed']}}/{{out['oracle_total']}}.\n"
                f"Smallest failing counterexamples:\n- " + "\n- ".join(top)
            )
            out["runtime_ms"] = int((time.monotonic() - t_total) * 1000)
            print(json.dumps(out))
            return
    elif Path("small_inputs.pkl").is_file():
        smalls = pickle.load(open("small_inputs.pkl", "rb"))[:350]
        outs = []
        fuzz_pairs = []
        t_fz = time.monotonic()
        for idx, inp in enumerate(smalls):
            if time.monotonic() - t_fz > 7.5:
                break
            try:
                got = fn(*copy.deepcopy(inp))
                outs.append(got)
                fuzz_pairs.append([repr(inp)[:360], repr(got)[:240]])
            except Exception as e:
                out["fuzz_crashes"] += 1
                out["feedback"] = f"Public tests passed, but crashed on boundary/fuzz input {{idx}}: input={{inp!r}} err={{type(e).__name__}}: {{e}}"[:420]
                out["runtime_ms"] = int((time.monotonic() - t_total) * 1000)
                print(json.dumps(out))
                return
        if outs:
            out["fuzz_count"] = len(outs)
            out["fuzz_sig"] = hashlib.sha256(repr(outs).encode("utf-8")).hexdigest()
            out["fuzz_outputs"] = fuzz_pairs

    if MAX_VALID and Path("max_cases.pkl").is_file():
        max_cases = pickle.load(open("max_cases.pkl", "rb"))
        worst_dt = 0.0
        tle_err = ""
        for idx, inp in enumerate(max_cases):
            t0 = time.monotonic()
            try:
                _ = fn(*copy.deepcopy(inp))
                dt = time.monotonic() - t0
                worst_dt = max(worst_dt, dt)
                if dt > TLE_LIMIT_S:
                    tle_err = f"MAX-CONSTRAINT TLE [case {{idx}}]: took {{dt:.3f}}s > {{TLE_LIMIT_S:.2f}}s limit! Optimize asymptotic time complexity."
                    break
            except Exception as e:
                dt = time.monotonic() - t0
                worst_dt = max(worst_dt, dt)
                tle_err = f"MAX-CONSTRAINT ERROR [case {{idx}}] after {{dt:.3f}}s: {{type(e).__name__}}: {{e}}"[:360]
                break
        out["max_wall_ms"] = int(worst_dt * 1000)
        out["tle_passed"] = (tle_err == "")
        if not out["tle_passed"]:
            out["feedback"] = f"Public & small tests passed, but failed max-constraint benchmark:\n{{tle_err}}"
            out["runtime_ms"] = out["max_wall_ms"]
            print(json.dumps(out))
            return

    out["verified_all"] = bool(out["public_all"] and out["oracle_all"] and out["tle_passed"] and out["fuzz_crashes"] == 0)
    out["runtime_ms"] = out["max_wall_ms"] if out["max_wall_ms"] > 0 else pub_ms
    print(json.dumps(out))

if __name__ == "__main__":
    main()
"#
    )
}

// ---------------------------------------------------------------------------
// Stage 0: Decoupled Stress & Boundary Generator + 3-Attempt Brute-Force Oracle
// ---------------------------------------------------------------------------

/// Parse a numeric constraint bound token such as `10^5`, `10**5`, `2 * 10^5`, `5 * 10^4`,
/// `100000`, `200,000`, or `10^4` from a constraint line.
fn parse_constraint_upper_bound(line: &str) -> Option<usize> {
    let cleaned = line
        .replace("\\times", "*")
        .replace('×', "*")
        .replace('·', "*")
        .replace("\\le", "<=")
        .replace("\\leq", "<=")
        .replace('≤', "<=")
        .replace(['{', '}', '$', ','], "");
    let mut best: Option<usize> = None;

    let parse_u64 = |s: &str| -> Option<u64> {
        let d: String = s.chars().take_while(|c| c.is_ascii_digit()).collect();
        if d.is_empty() {
            None
        } else {
            d.parse::<u64>().ok()
        }
    };

    let rhs = cleaned
        .rsplit("<=")
        .next()
        .or_else(|| cleaned.rsplit('<').next())
        .unwrap_or(&cleaned)
        .trim();

    let mut i = 0usize;
    let rbytes = rhs.as_bytes();
    while i < rbytes.len() {
        if rbytes[i].is_ascii_digit() {
            let start = i;
            while i < rbytes.len() && rbytes[i].is_ascii_digit() {
                i += 1;
            }
            let base_val = parse_u64(&rhs[start..i]).unwrap_or(0);
            let rest = rhs[i..].trim_start();
            let val = if let Some(exp_rest) =
                rest.strip_prefix("**").or_else(|| rest.strip_prefix('^'))
            {
                let exp = parse_u64(exp_rest.trim_start()).unwrap_or(0).min(9) as u32;
                base_val.saturating_pow(exp)
            } else if let Some(mul_rest) = rest.strip_prefix('*') {
                let m = mul_rest.trim_start();
                if let Some(after_ten) = m.strip_prefix("10") {
                    let after_ten = after_ten.trim_start();
                    if let Some(exp_rest) = after_ten
                        .strip_prefix("**")
                        .or_else(|| after_ten.strip_prefix('^'))
                    {
                        let exp = parse_u64(exp_rest.trim_start()).unwrap_or(0).min(9) as u32;
                        base_val.saturating_mul(10u64.saturating_pow(exp))
                    } else {
                        base_val
                    }
                } else {
                    base_val
                }
            } else {
                base_val
            };
            if (200..=500_000).contains(&val) {
                let v = val as usize;
                best = Some(best.map_or(v, |b| b.max(v)));
            }
        } else {
            i += 1;
        }
    }
    best
}

/// Infer the expected worst-case input size bound (`N`) from the problem statement's
/// Constraints section so Stage 0 can reject tiny toy `max_cases` (e.g. `N=20` when
/// constraints specify `1 <= nums.length <= 10^5`).
pub fn infer_expected_max_scale(problem_text: &str) -> Option<usize> {
    let lower_all = problem_text.to_ascii_lowercase();
    let scan_slice = if let Some(pos) = lower_all.find("constraints") {
        &problem_text[pos..]
    } else {
        problem_text
    };

    let mut best_size: Option<usize> = None;
    for raw_line in scan_slice.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let low = trimmed.to_ascii_lowercase();
        if !low.contains("<=") && !low.contains('≤') && !low.contains("\\le") && !low.contains('<') {
            continue;
        }
        let is_value_bound = low.contains("[i]")
            || low.contains("[j]")
            || low.contains("[k]")
            || low.contains("[0]")
            || low.contains("[1]")
            || low.contains("nums[")
            || low.contains("arr[")
            || low.contains("grid[")
            || low.contains("mat[")
            || low.contains("prices[")
            || low.contains("cost")
            || low.contains("weight")
            || low.contains("value")
            || low.contains("profit")
            || low.contains("score");
        if is_value_bound {
            continue;
        }
        let is_size_line = low.contains(".length")
            || low.contains("length")
            || low.contains("len(")
            || low.contains("|s|")
            || low.contains("|t|")
            || low.contains("queries")
            || low.contains("edges")
            || low.contains("nodes")
            || low.contains("vertices")
            || low.contains("rows")
            || low.contains("cols")
            || low.contains("<= n <=")
            || low.contains("<= n ≤")
            || low.contains("n <=")
            || low.contains("n ≤")
            || low.contains("n, m");
        if !is_size_line {
            continue;
        }
        if let Some(bound) = parse_constraint_upper_bound(trimmed) {
            best_size = Some(best_size.map_or(bound, |cur| cur.max(bound)));
        }
    }
    best_size
}

fn infer_functional_arity(public_tests: &[PublicTestCase]) -> (usize, String) {
    let Some(first) = public_tests.first() else {
        return (1, "unknown".into());
    };
    let lines: Vec<&str> = first
        .input
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    let n = lines.len().max(1);
    let hints: Vec<String> = lines
        .iter()
        .enumerate()
        .map(|(i, l)| format!("arg{i} (example={})", truncate_chars(l, 60)))
        .collect();
    (n, hints.join(", "))
}

fn build_gen_cases_prompt(
    problem_text: &str,
    public_tests: &[PublicTestCase],
    is_functional: bool,
    func_name: &str,
    expected_max_scale: Option<usize>,
    prev_code: &str,
    prev_error: &str,
) -> String {
    let pub_preview = truncate_chars(
        &serde_json::to_string_pretty(&public_tests.iter().take(4).collect::<Vec<_>>())
            .unwrap_or_default(),
        1200,
    );
    let max_scale_hint = match expected_max_scale {
        Some(n) => format!(
            "CRITICAL MAX-BOUND REQUIREMENT: Constraints specify max size up to ~{n}. `gen_max_cases()` MUST actually scale to the problem's stated upper bound (~{n} elements/length, NEVER shrinking N=10^5 down to 20 or 1000!) via fast O(N) Python comprehensions so O(N^2) & O(N*K) solutions are caught by TLE!\n"
        ),
        None => "CRITICAL MAX-BOUND REQUIREMENT: `gen_max_cases()` MUST hit the problem's ACTUAL stated upper-bound constraints (NEVER shrinking N!) via fast O(N) Python comprehensions so O(N^2) & O(N*K) solutions are caught by TLE!\n".into(),
    };
    let repair_block = if prev_error.trim().is_empty() {
        String::new()
    } else {
        format!(
            "\nPrevious gen_cases.py failed validation:\n{}\nPrevious code:\n```python\n{}\n```\nFix the exact syntax/constraint/arity/max-scale error cleanly without hardcoding arrays.\n",
            truncate_chars(prev_error, 700),
            truncate_chars(prev_code, 2600)
        )
    };

    if is_functional {
        let (n_args, sig_hint) = infer_functional_arity(public_tests);
        format!(
            "Write an ULTRA-CONCISE programmatic Python 3 test-case generator module (<= 95 lines, NO comments, NO blank lines, NO docstrings).\nCRITICAL RULE: NEVER write hardcoded literal test arrays, graphs, or tables! Build ALL cases via short Python loops and `random.Random(seed)` so output finishes fast and NEVER truncates.\n\nPROBLEM:\n{problem_text}\n\nPUBLIC TESTS (for exact schema/types of `{func_name}`):\n{pub_preview}\n\nEXACT ARITY ({n_args} args): {sig_hint}\n{max_scale_hint}{repair_block}\nOutput ONLY ONE ```python ... ``` block defining these 4 functions (each returning a list of tuples of EXACT length {n_args}, strictly obeying ALL problem constraints):\n1. `def gen_boundary_cases():` returns ~25-50 targeted adversarial edge/corner/stress-boundary tuples built via compact expressions/loops: minimum sizes (`n=0` if allowed, `n=1`, `n=2`, `n=3`), parameter extremes (`k=0`, `k=1`, `k=n-1`, `k=n`), all-zeros/min-values, all-equal, duplicate values, single-outlier, negative extremes (if allowed), huge-value extremes (`10^8..10^9` or max stated value bound with small `N <= 8`), sorted ascending, reverse-sorted, alternating/sawtooth, disconnected/chain/star/cycle topologies (if graph/tree), large prime/modulo wraparound boundaries (`10^9+7`, `998244353`, 64-bit integer overflow), and already-satisfied/impossible cases.\n2. `def gen_small_cases(seed=42):` uses `rng = random.Random(seed)` to generate 300 VALID small-N (`N <= 8`) tuples split across TWO MANDATORY REGIMES so brute force stays `<0.35s` while catching BOTH structural logic and modulo/overflow bugs:\n   (a) ~180 tiny-value brute-forceable cases (100 with `N <= 5` and 80 with `N <= 8`, small element values) for dense combinatorial/logic coverage; AND\n   (b) ~120 small-N (`N <= 8`) HUGE-VALUE & EXTREME-BOUNDARY cases (strictly within stated value bounds): huge element/parameter values in `10^8..10^9` (or near max stated value bound) to trigger `MOD 10^9+7` / `998244353` wraparound, negative modulo, and 64-bit overflow, plus negative extremes (if allowed), boundary `N=1`, all-equal, all-zero, strictly increasing, and strictly decreasing inputs. NEVER call `rng.randint(a, b)` with `a > b`.\n3. `def gen_medium_cases(seed=77):` uses `rng = random.Random(seed)` to generate 64 VALID medium-N (`N = 20..250`, or up to the stated max `N` if smaller) tuples for cross-branch differential fuzzing: mix random sizes across `20..250` with large values / max-modulo ranges (`10^8..10^9` or stated max value bound), negative extremes (if allowed), all-equal, duplicate-heavy, sorted, reverse-sorted, alternating/sawtooth, boundary secondary parameters (`k=1, 2, N//2, N-1, N`), and chain/star/random trees/graphs strictly obeying ALL problem constraints.\n4. `def gen_max_cases():` uses `rng = random.Random(123)` to generate 3 VALID max-constraint worst-case TLE tuples strictly hitting the ACTUAL stated upper bounds (NEVER shrink `N=10^5` down to `1000`!): (a) max `N` + uniform/all-equal/constant/maximal-tie worst-case structure, (b) max `N` + mid secondary param (`k=N//2` if `k<=N`) with strictly alternating / increasing-decreasing / sawtooth / deep-chain-tree / dense-graph adversarial pattern breaking `O(N*K)` & `O(N^2)`, (c) max `N` + max secondary param (`k=max_k`) with extreme value magnitudes."
        )
    } else {
        format!(
            "Write an ULTRA-CONCISE programmatic Python 3 test-case generator module (<= 95 lines, NO comments, NO blank lines) for the stdin/stdout problem below.\nCRITICAL RULE: NEVER write hardcoded literal test tables! Build ALL cases via compact Python loops and `random.Random(seed)`.\n\nPROBLEM:\n{problem_text}\n\nPUBLIC TESTS:\n{pub_preview}\n{max_scale_hint}{repair_block}\nOutput ONLY ONE ```python ... ``` block defining:\n1. `def gen_boundary_cases() -> list[str]:` ~25-50 targeted adversarial edge/corner/stress-boundary stdin strings (`n=1,2,3`, `k=0,1,n-1,n`, all-zeros, all-equal, duplicates, negative extremes, huge-value extremes `10^8..10^9` with small `N <= 8`, sorted, reverse-sorted, alternating/sawtooth, chain/star/disconnected graphs, large prime/mod `10^9+7` wraparound & 64-bit overflow, impossible/already-satisfied).\n2. `def gen_small_cases(seed: int = 42) -> list[str]:` 300 valid small-N (`N <= 8`) stdin strings via `random.Random(seed)` split across TWO MANDATORY REGIMES so brute force stays `<0.35s` while catching BOTH structural logic and modulo/overflow bugs:\n   (a) ~180 tiny-value cases (100 with `N <= 5` and 80 with `N <= 8`, small values); AND\n   (b) ~120 small-N (`N <= 8`) HUGE-VALUE & EXTREME-BOUNDARY cases (strictly within stated value bounds): huge values in `10^8..10^9` (or near max stated value bound) to trigger `MOD 10^9+7` / `998244353` wraparound, negative modulo, and 64-bit overflow, plus negative extremes (if allowed), boundary `N=1`, all-equal, all-zero, strictly increasing, and strictly decreasing inputs.\n3. `def gen_medium_cases(seed: int = 77) -> list[str]:` 64 valid medium-N (`N = 20..250`, or up to stated max `N` if smaller) stdin strings via `random.Random(seed)` covering random sizes `20..250`, large values / max-modulo ranges (`10^8..10^9` or max stated value bound), negative extremes (if allowed), duplicates, sorted/reverse/alternating/sawtooth, boundary `k`, and chain/star/random trees/graphs strictly obeying ALL problem constraints.\n4. `def gen_max_cases() -> list[str]:` 3 valid max-constraint worst-case TLE stdin strings via `random.Random(123)` hitting the ACTUAL stated upper bounds (NEVER shrink `N`!): (a) max `N` + uniform/all-equal/maximal-tie structure, (b) max `N` + mid param (`k=N//2`) with strictly alternating / increasing-decreasing / deep-tree / dense-graph adversarial pattern, (c) max `N` + max param with extreme value magnitudes."
        )
    }
}

fn build_oracle_only_prompt(
    problem_text: &str,
    public_tests: &[PublicTestCase],
    is_functional: bool,
    func_name: &str,
    prev_code: &str,
    prev_error: &str,
    include_formal_checklist: bool,
) -> String {
    let pub_preview = truncate_chars(
        &serde_json::to_string_pretty(&public_tests.iter().take(5).collect::<Vec<_>>())
            .unwrap_or_default(),
        1500,
    );
    let checklist = if include_formal_checklist {
        FORMAL_SPEC_CHECKLIST
    } else {
        ""
    };
    let repair_block = if prev_error.trim().is_empty() {
        String::new()
    } else if include_formal_checklist {
        format!(
            "\nPREVIOUS ORACLE STILL FAILED PUBLIC TEST VALIDATION (FINAL HIGH-EFFORT ATTEMPT):\n{}\n\nPrevious oracle.py:\n```python\n{}\n```\nSTOP and diagnose WHY the previous brute-force oracle disagreed with the public test(s). Re-read EVERY word of the formal specification (operation order, simultaneity, tie-breaking, 0-vs-1 indexing, inclusive/exclusive bounds, edge/boundary rules, modulo/impossible sentinels), hand-trace EACH failing public test step by step to prove the exact ground-truth output, then rewrite a 100% faithful `brute` from scratch.\n",
            truncate_chars(prev_error, 1100),
            truncate_chars(prev_code, 2800)
        )
    } else {
        format!(
            "\nPREVIOUS ORACLE FAILED PUBLIC TEST VALIDATION:\n{}\n\nPrevious oracle.py:\n```python\n{}\n```\nRe-read the formal specification carefully (operation order, tie-breaking, 0-vs-1 indexing, edge/boundary constraints, modulo semantics), trace the exact failing public test(s) above by hand, and fix `brute` so it passes 100% of public tests.\n",
            truncate_chars(prev_error, 900),
            truncate_chars(prev_code, 2600)
        )
    };

    if is_functional {
        let (n_args, sig_hint) = infer_functional_arity(public_tests);
        format!(
            "Write a SINGLE compact, obviously-correct Python 3 brute-force oracle module (<= 75 lines) for differential testing of small inputs.\nBefore coding, carefully check the formal specification: exact operation order, tie-breaking rules, 0-vs-1 indexing, inclusive/exclusive bounds, and modulo/impossible sentinels.\n\nPROBLEM:\n{problem_text}{checklist}\n\nPUBLIC TESTS:\n{pub_preview}\n\nEXACT ARITY ({n_args} args): {sig_hint}\n{repair_block}\nOutput ONLY ONE ```python ... ``` block defining:\n1. `UNIQUE_OUTPUT = True` (set False ONLY if multiple distinct outputs are valid; if False also define `def check_valid(args, out) -> bool:`).\n2. `def brute(*args):` (exact {n_args} positional args matching `{func_name}`): simple, obviously-correct naive/brute-force/backtracking/simulation implementation for small inputs (`N <= 8`) that passes 100% of the public tests, stays `<0.35s` even when element values are huge (`10^8..10^9`, iterating over `N`/indices/subsets rather than value ranges), and applies exact modulo arithmetic when required.\nDo NOT define test generators here — ONLY `UNIQUE_OUTPUT` and `brute`."
        )
    } else {
        format!(
            "Write a SINGLE compact, obviously-correct Python 3 brute-force oracle module (<= 75 lines) for differential testing of the stdin/stdout problem below.\nCarefully verify operation order, tie-breaking, indexing, and edge constraints.\n\nPROBLEM:\n{problem_text}{checklist}\n\nPUBLIC TESTS:\n{pub_preview}\n{repair_block}\nOutput ONLY ONE ```python ... ``` block defining:\n1. `UNIQUE_OUTPUT = True`\n2. `def brute(inp: str) -> str:` simple, obviously-correct naive/brute-force oracle for small inputs (`N <= 8`) that passes 100% of the public tests, stays `<0.35s` even when element values are huge (`10^8..10^9`, iterating over `N`/indices/subsets rather than value ranges), and applies exact modulo arithmetic when required.\nDo NOT define test generators here — ONLY `UNIQUE_OUTPUT` and `brute`."
        )
    }
}

/// Build a completely independent second brute-force oracle prompt (`brute_b`) using ONLY the
/// raw problem statement and public examples (NEVER showing `brute_a` or any branch output!).
/// Explicitly requests a different naive paradigm (iterative / BFS / exhaustive state-enumeration /
/// literal direct simulation) with heightened scrutiny of negative values, boundary conditions,
/// exact inequalities (`<` vs `<=`), and modulo rules to catch shared-misreading oracle poisoning.
pub fn build_second_independent_oracle_prompt(
    problem_text: &str,
    public_tests: &[PublicTestCase],
    is_functional: bool,
    func_name: &str,
) -> String {
    let pub_preview = truncate_chars(
        &serde_json::to_string_pretty(&public_tests.iter().take(5).collect::<Vec<_>>())
            .unwrap_or_default(),
        1500,
    );
    let spec_audit = "\nINDEPENDENT LITERAL SPECIFICATION AUDIT (check EVERY detail from scratch):\n\
1. PARADIGM DIVERSITY: Write a completely literal, independent brute-force reference using a DIFFERENT naive paradigm from top-down DP/memoized recursion — e.g., explicit iterative state enumeration, BFS/shortest-path over reachable states, exhaustive subset/permutation/pair enumeration, or literal step-by-step simulation of the problem rules.\n\
2. EXACT INEQUALITIES & INDEXING: Verify every strict `<` vs non-strict `<=` (and `>` vs `>=`), inclusive vs exclusive interval endpoints, and 0-based vs 1-based indexing.\n\
3. NEGATIVE VALUES & SENTINELS: Handle negative weights/elements/sums cleanly (never initialize a maximum to `0` when answers can be negative; handle negative modulo carefully).\n\
4. BOUNDARY CONDITIONS: Double-check `N=0/1/2`, empty/zero-operation cases, ties, duplicates, unreachable/impossible sentinels, and already-satisfied inputs.\n\
5. MODULO RULES: Apply modulo (`10^9+7` / `998244353`) ONLY where the specification defines it — e.g., optimize (max/min) BEFORE taking modulo, never compare post-modulo values unless explicitly specified.\n";

    if is_functional {
        let (n_args, sig_hint) = infer_functional_arity(public_tests);
        format!(
            "Write an INDEPENDENT, completely literal Python 3 brute-force reference oracle module (<= 80 lines) for cross-checking small inputs (`N <= 8`).\n\nPROBLEM:\n{problem_text}\n{spec_audit}\nPUBLIC EXAMPLES:\n{pub_preview}\n\nEXACT ARITY ({n_args} args): {sig_hint}\n\nOutput ONLY ONE ```python ... ``` block defining:\n1. `UNIQUE_OUTPUT = True`\n2. `def brute_b(*args):` (exact {n_args} positional args matching `{func_name}`): a completely literal, paradigm-diverse naive/iterative/BFS/state-enumeration reference that passes 100% of the public examples, stays `<0.35s` per small input even when values are huge (`10^8..10^9`), and faithfully obeys every inequality, negative-value, boundary, and modulo rule.\nDo NOT define test generators — ONLY `UNIQUE_OUTPUT` and `brute_b`."
        )
    } else {
        format!(
            "Write an INDEPENDENT, completely literal Python 3 brute-force reference oracle module (<= 80 lines) for cross-checking small inputs (`N <= 8`) of the stdin/stdout problem below.\n\nPROBLEM:\n{problem_text}\n{spec_audit}\nPUBLIC EXAMPLES:\n{pub_preview}\n\nOutput ONLY ONE ```python ... ``` block defining:\n1. `UNIQUE_OUTPUT = True`\n2. `def brute_b(inp: str) -> str:` a completely literal, paradigm-diverse naive/iterative/BFS/state-enumeration reference that passes 100% of the public examples, stays `<0.35s` per small input even when values are huge (`10^8..10^9`), and faithfully obeys every inequality, negative-value, boundary, and modulo rule.\nDo NOT define test generators — ONLY `UNIQUE_OUTPUT` and `brute_b`."
        )
    }
}

#[derive(Debug, Default, Clone, Deserialize)]
struct GenCasesValidationJson {
    n_boundary_cases: usize,
    n_small_inputs: usize,
    #[serde(default)]
    n_medium_cases: usize,
    n_max_cases: usize,
    #[serde(default)]
    max_scale_ok: bool,
    #[serde(default)]
    observed_max_scale: usize,
    #[serde(default)]
    syntax_err: String,
    #[serde(default)]
    boundary_err: String,
    #[serde(default)]
    small_gen_err: String,
    #[serde(default)]
    medium_gen_err: String,
    #[serde(default)]
    max_gen_err: String,
}

#[derive(Debug, Default, Clone, Deserialize)]
struct OraclePubValidationJson {
    pub_all: bool,
    pub_ok: usize,
    pub_total: usize,
    unique_output: bool,
    #[serde(default)]
    syntax_err: String,
    #[serde(default)]
    pub_err: String,
}

#[derive(Debug, Default, Clone, Deserialize)]
struct OraclePairsBuildJson {
    n_oracle_pairs: usize,
    #[serde(default)]
    build_err: String,
}

const PY_STAGE0_PREAMBLE: &str = "from typing import *\nfrom collections import *\nfrom itertools import *\nfrom functools import *\nfrom heapq import *\nfrom bisect import *\nimport math, random, sys, re, json\nsys.setrecursionlimit(200000)\n\n";

/// Shared Python helper embedded into Stage-0 validation and Medium-N cross-branch differential
/// probing to synthesize up to 64 constraint-respecting medium-N (`N = 20..250`) inputs when
/// `gen_medium_cases()` is absent or returns fewer than 64 cases.
const PY_MEDIUM_SCALER_LIB: &str = r#"
def _is_pure_int(x):
    return isinstance(x, int) and not isinstance(x, bool)

def _parse_int_tokens(line):
    toks = line.split()
    if not toks:
        return None
    out = []
    for t in toks:
        try:
            out.append(int(t))
        except Exception:
            return None
    return out

def synthesize_fallback_medium_inputs(
    small_cases, boundary_cases, max_cases, pub_tests, expected_tags, target_count=64
):
    rng = random.Random(2026122205)
    out = []
    seen = set()

    def add_case(c):
        try:
            key = repr(c)
        except Exception:
            return False
        if key in seen:
            return False
        seen.add(key)
        out.append(c)
        return True

    sizes = [20, 24, 28, 32, 36, 40, 48, 50, 60, 72, 80, 96, 100, 120, 150, 180, 200, 250]

    if TESTTYPE == "functional":
        donors = []
        for src in (small_cases, boundary_cases):
            for c in src:
                if isinstance(c, tuple) and schema_ok(c, expected_tags):
                    donors.append(c)
        for t in pub_tests:
            try:
                arg_lines = [ln for ln in str(t["input"]).splitlines() if ln.strip() != ""]
                tup = tuple(pv(ln) for ln in arg_lines)
                if schema_ok(tup, expected_tags):
                    donors.append(tup)
            except Exception:
                continue
        max_donors = [
            c for c in max_cases if isinstance(c, tuple) and schema_ok(c, expected_tags)
        ]
        if not donors and not max_donors:
            return out

        all_donors = donors + max_donors
        n_args = len(all_donors[0])

        # Determine primary collection length cap from max_cases if present (respects tight N caps!)
        max_n_cap = 250
        if max_donors:
            obs_max_lens = []
            for tup in max_donors:
                for a in tup:
                    if isinstance(a, (list, str)):
                        obs_max_lens.append(len(a))
            if obs_max_lens:
                m = max(obs_max_lens)
                if 20 <= m < max_n_cap:
                    max_n_cap = m
        valid_sizes = [n for n in sizes if n <= max_n_cap] or [max(20, max_n_cap)]

        # Analyze each argument slot strictly from observed valid donors
        arg_info = []
        primary_col = None
        for ai in range(n_args):
            vals = [tup[ai] for tup in all_donors]
            sample = vals[0]
            info = {"kind": "other"}
            if isinstance(sample, list):
                non_empty = [v for v in vals if isinstance(v, list) and len(v) > 0]
                if non_empty and all(all(_is_pure_int(x) for x in v) for v in non_empty):
                    flat = [x for v in non_empty for x in v]
                    vmin, vmax = min(flat), max(flat)
                    # Detect permutation of 0..n-1 or 1..n
                    len_ge2 = [v for v in non_empty if len(v) >= 2]
                    is_perm0 = bool(len_ge2) and all(sorted(v) == list(range(len(v))) for v in len_ge2)
                    is_perm1 = bool(len_ge2) and all(sorted(v) == list(range(1, len(v) + 1)) for v in len_ge2)
                    is_distinct = bool(len_ge2) and all(len(set(v)) == len(v) for v in len_ge2)
                    is_sorted_asc = bool(len_ge2) and all(v == sorted(v) for v in len_ge2)
                    info = {
                        "kind": "int_list",
                        "min": vmin,
                        "max": vmax,
                        "pool": flat[:4000],
                        "perm0": is_perm0,
                        "perm1": is_perm1,
                        "distinct": is_distinct,
                        "sorted": is_sorted_asc,
                    }
                    if primary_col is None:
                        primary_col = ai
                elif non_empty and all(
                    isinstance(v[0], list)
                    and all(isinstance(row, list) and len(row) in (2, 3) and all(_is_pure_int(x) for x in row) for row in v)
                    for v in non_empty
                ):
                    row_len = len(non_empty[0][0])
                    if all(len(row) == row_len for v in non_empty for row in v):
                        u_vals = [row[0] for v in non_empty for row in v]
                        v_vals = [row[1] for v in non_empty for row in v]
                        w_vals = [row[2] for v in non_empty for row in v] if row_len == 3 else []
                        # Check if intervals [l, r] with l <= r vs graph edges
                        is_interval = row_len == 2 and all(row[0] <= row[1] for v in non_empty for row in v) and max(v_vals) > max(len(v) + 2 for v in non_empty)
                        info = {
                            "kind": "interval_list" if is_interval else "edge_list",
                            "row_len": row_len,
                            "min_u": min(u_vals),
                            "max_u": max(u_vals),
                            "min_v": min(v_vals),
                            "max_v": max(v_vals),
                            "min_w": min(w_vals) if w_vals else 0,
                            "max_w": max(w_vals) if w_vals else 1,
                            "w_pool": w_vals[:2000],
                            "base": 0 if min(min(u_vals), min(v_vals)) == 0 else 1,
                        }
                        if primary_col is None:
                            primary_col = ai
                elif non_empty and all(all(isinstance(x, str) for x in v) for v in non_empty):
                    chars = sorted(set("".join(x for v in non_empty for x in v))) or ["a", "b"]
                    str_lens = [len(x) for v in non_empty for x in v]
                    info = {
                        "kind": "str_list",
                        "chars": chars,
                        "min_slen": max(1, min(str_lens)),
                        "max_slen": min(16, max(1, max(str_lens))),
                    }
                    if primary_col is None:
                        primary_col = ai
            elif isinstance(sample, str):
                chars = sorted(set("".join(v for v in vals if isinstance(v, str)))) or ["a", "b"]
                info = {"kind": "str", "chars": chars}
                if primary_col is None:
                    primary_col = ai
            elif _is_pure_int(sample):
                ivals = [v for v in vals if _is_pure_int(v)]
                info = {
                    "kind": "int",
                    "min": min(ivals),
                    "max": max(ivals),
                    "pool": ivals[:2000],
                }
            arg_info.append(info)

        # Detect length coupling between collections and scalar bounds relative to primary_col
        same_len_as_primary = set()
        if primary_col is not None:
            for ai in range(n_args):
                if ai == primary_col:
                    continue
                if arg_info[ai]["kind"] in ("int_list", "str", "str_list", "interval_list"):
                    if all(
                        isinstance(t[ai], (list, str)) and isinstance(t[primary_col], (list, str)) and len(t[ai]) == len(t[primary_col])
                        for t in all_donors
                    ):
                        same_len_as_primary.add(ai)
                elif arg_info[ai]["kind"] == "int":
                    if all(
                        isinstance(t[primary_col], (list, str)) and t[ai] == len(t[primary_col])
                        for t in all_donors
                    ):
                        arg_info[ai]["rel"] = "eq_n"
                    elif all(
                        isinstance(t[primary_col], (list, str)) and 0 <= t[ai] <= len(t[primary_col])
                        for t in all_donors
                    ):
                        arg_info[ai]["rel"] = "le_n"

        def make_int_list(info, n, mode):
            if info["perm0"]:
                arr = list(range(n))
                if mode == 1: arr.reverse()
                elif mode == 2: pass
                elif mode == 3: arr = arr[::2] + arr[1::2]
                else: rng.shuffle(arr)
                return arr
            if info["perm1"]:
                arr = list(range(1, n + 1))
                if mode == 1: arr.reverse()
                elif mode == 2: pass
                elif mode == 3: arr = arr[::2] + arr[1::2]
                else: rng.shuffle(arr)
                return arr
            vmin, vmax = info["min"], info["max"]
            pool = info["pool"]
            if info["distinct"] and (vmax - vmin + 1) >= n:
                span = vmax - vmin + 1
                if span <= 4000:
                    arr = rng.sample(range(vmin, vmax + 1), n)
                else:
                    s = set()
                    while len(s) < n:
                        s.add(rng.randint(vmin, vmax))
                    arr = list(s)
                if mode == 1 or info["sorted"]:
                    arr.sort()
                elif mode == 2:
                    arr.sort(reverse=True)
                return arr
            if mode == 0:
                arr = [rng.choice(pool) for _ in range(n)]
            elif mode == 1:
                arr = [rng.randint(vmin, vmax) for _ in range(n)]
            elif mode == 2:
                # High-magnitude / extreme boundary regime within observed [vmin, vmax]
                hi = max(vmin, vmax - max(1, (vmax - vmin) // 10))
                arr = [rng.randint(hi, vmax) if (i % 3 != 0) else rng.choice((vmin, vmax)) for i in range(n)]
            elif mode == 3:
                arr = sorted(rng.randint(vmin, vmax) for _ in range(n))
            elif mode == 4:
                arr = sorted((rng.randint(vmin, vmax) for _ in range(n)), reverse=True)
            elif mode == 5:
                v = rng.choice((vmin, vmax, rng.choice(pool)))
                arr = [v] * n
            elif mode == 6:
                lo_v = vmin
                hi_v = vmax
                arr = [lo_v if (i % 2 == 0) else hi_v for i in range(n)]
            else:
                k_vals = [rng.choice(pool) for _ in range(min(4, max(2, len(pool))))]
                arr = [rng.choice(k_vals) for _ in range(n)]
            if info["sorted"]:
                arr.sort()
            return arr

        # First try clean downscaled slices from max_cases when single int_list/str or coupled simple args
        if max_donors and primary_col is not None and arg_info[primary_col]["kind"] in ("int_list", "str"):
            for md in max_donors:
                p_val = md[primary_col]
                if len(p_val) < 20:
                    continue
                for n in (20, 32, 50, 80, 120, 200):
                    if n > len(p_val) or n > max_n_cap:
                        continue
                    ok_slice = True
                    tup_list = list(copy.deepcopy(md))
                    tup_list[primary_col] = p_val[:n]
                    for ai in range(n_args):
                        if ai == primary_col:
                            continue
                        if ai in same_len_as_primary:
                            if len(md[ai]) >= n:
                                tup_list[ai] = md[ai][:n]
                            else:
                                ok_slice = False
                                break
                        elif arg_info[ai].get("rel") == "eq_n":
                            tup_list[ai] = n
                        elif arg_info[ai].get("rel") == "le_n":
                            tup_list[ai] = min(md[ai], n)
                    if ok_slice:
                        cand = tuple(tup_list)
                        if schema_ok(cand, expected_tags):
                            add_case(cand)
                    if len(out) >= min(12, target_count):
                        break
                if len(out) >= min(12, target_count):
                    break

        # Synthesize remaining constraint-respecting medium-N cases up to target_count
        attempt = 0
        while len(out) < target_count and attempt < target_count * 4:
            attempt += 1
            n = valid_sizes[(attempt - 1) % len(valid_sizes)]
            mode = (attempt - 1) % 8
            base_donor = all_donors[(attempt - 1) % len(all_donors)]
            built = []
            for ai in range(n_args):
                info = arg_info[ai]
                kind = info["kind"]
                cur_n = n if (ai == primary_col or ai in same_len_as_primary) else min(n, max(20, len(base_donor[ai]) if isinstance(base_donor[ai], (list, str)) else n))
                if kind == "int_list":
                    built.append(make_int_list(info, cur_n, mode))
                elif kind == "str":
                    chars = info["chars"]
                    if mode == 5:
                        built.append(rng.choice(chars) * cur_n)
                    elif mode == 6 and len(chars) >= 2:
                        c0, c1 = chars[0], chars[-1]
                        built.append("".join(c0 if (i % 2 == 0) else c1 for i in range(cur_n)))
                    else:
                        built.append("".join(rng.choice(chars) for _ in range(cur_n)))
                elif kind == "str_list":
                    chars = info["chars"]
                    lo_s, hi_s = info["min_slen"], info["max_slen"]
                    built.append(["".join(rng.choice(chars) for _ in range(rng.randint(lo_s, hi_s))) for _ in range(cur_n)])
                elif kind == "interval_list":
                    lo, hi = info["min_u"], info["max_v"]
                    ivs = []
                    for _ in range(cur_n):
                        a = rng.randint(lo, hi)
                        b = rng.randint(lo, hi)
                        ivs.append([min(a, b), max(a, b)])
                    built.append(ivs)
                elif kind == "edge_list":
                    base = info["base"]
                    nodes = cur_n
                    edges = []
                    for i in range(1, nodes):
                        if mode == 1:
                            p = i - 1  # chain
                        elif mode == 2:
                            p = 0      # star
                        else:
                            p = rng.randint(0, i - 1)
                        u, v = p + base, i + base
                        if info["row_len"] == 3:
                            w = rng.choice(info["w_pool"]) if (info["w_pool"] and mode % 2 == 0) else rng.randint(info["min_w"], info["max_w"])
                            edges.append([u, v, w])
                        else:
                            edges.append([u, v])
                    built.append(edges)
                elif kind == "int":
                    rel = info.get("rel")
                    if rel == "eq_n":
                        built.append(n)
                    elif rel == "le_n":
                        lo = max(info["min"], 0)
                        hi = min(n, max(lo, n))
                        choices = [lo, min(1, hi), max(lo, hi // 2), max(lo, hi - 1), hi]
                        built.append(choices[mode % len(choices)] if mode < 5 else rng.randint(lo, hi))
                    else:
                        if mode == 2:
                            built.append(info["max"])
                        elif mode == 5:
                            built.append(info["min"])
                        elif mode % 2 == 0 and info["pool"]:
                            built.append(rng.choice(info["pool"]))
                        else:
                            built.append(rng.randint(info["min"], info["max"]))
                else:
                    built.append(copy.deepcopy(base_donor[ai]))
            cand = tuple(built)
            if schema_ok(cand, expected_tags):
                add_case(cand)
        return out[:target_count]

    # Stdin mode fallback scaling
    donors = []
    for src in (small_cases, boundary_cases):
        for s in src:
            if isinstance(s, str) and s.strip():
                donors.append(s.strip())
    for t in pub_tests:
        s = str(t.get("input", "")).strip()
        if s:
            donors.append(s)
    if not donors:
        return out

    # Inspect 2-line `n [extra...]\n<n ints or string>` pattern
    two_line_int_samples = []
    two_line_str_samples = []
    for s in donors:
        lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
        if len(lines) == 2:
            hdr = _parse_int_tokens(lines[0])
            row = _parse_int_tokens(lines[1])
            if hdr and len(hdr) >= 1 and row and len(row) == hdr[0] and hdr[0] >= 1:
                two_line_int_samples.append((hdr, row))
            elif hdr and len(hdr) >= 1 and len(lines[1]) == hdr[0] and " " not in lines[1]:
                two_line_str_samples.append((hdr, lines[1]))

    if two_line_int_samples:
        flat_vals = [x for _, row in two_line_int_samples for x in row]
        vmin, vmax = min(flat_vals), max(flat_vals)
        n_hdr = len(two_line_int_samples[0][0])
        same_hdr_len = all(len(h) == n_hdr for h, _ in two_line_int_samples)
        extra_bounds = []
        if same_hdr_len and n_hdr > 1:
            for j in range(1, n_hdr):
                ej = [h[j] for h, _ in two_line_int_samples]
                le_n = all(0 <= h[j] <= h[0] for h, _ in two_line_int_samples)
                extra_bounds.append((min(ej), max(ej), le_n, ej))
        for idx in range(target_count * 2):
            if len(out) >= target_count:
                break
            n = sizes[idx % len(sizes)]
            mode = idx % 7
            if mode == 0:
                arr = [rng.choice(flat_vals) for _ in range(n)]
            elif mode == 1:
                arr = [rng.randint(vmin, vmax) for _ in range(n)]
            elif mode == 2:
                hi = max(vmin, vmax - max(1, (vmax - vmin) // 10))
                arr = [rng.randint(hi, vmax) if (i % 3 != 0) else rng.choice((vmin, vmax)) for i in range(n)]
            elif mode == 3:
                arr = sorted(rng.randint(vmin, vmax) for _ in range(n))
            elif mode == 4:
                arr = sorted((rng.randint(vmin, vmax) for _ in range(n)), reverse=True)
            elif mode == 5:
                v = rng.choice((vmin, vmax, rng.choice(flat_vals)))
                arr = [v] * n
            else:
                arr = [vmin if (i % 2 == 0) else vmax for i in range(n)]
            hdr_out = [n]
            for (emin, emax, le_n, epool) in extra_bounds:
                if le_n:
                    lo = max(emin, 0)
                    choices = [lo, min(1, n), max(lo, n // 2), max(lo, n - 1), n]
                    hdr_out.append(choices[mode % len(choices)] if mode < 5 else rng.randint(lo, n))
                else:
                    hdr_out.append(rng.choice(epool) if mode % 2 == 0 else rng.randint(emin, emax))
            add_case(" ".join(str(x) for x in hdr_out) + "\n" + " ".join(str(x) for x in arr) + "\n")
    elif two_line_str_samples:
        chars = sorted(set("".join(s for _, s in two_line_str_samples))) or ["a", "b"]
        n_hdr = len(two_line_str_samples[0][0])
        same_hdr_len = all(len(h) == n_hdr for h, _ in two_line_str_samples)
        extra_bounds = []
        if same_hdr_len and n_hdr > 1:
            for j in range(1, n_hdr):
                ej = [h[j] for h, _ in two_line_str_samples]
                le_n = all(0 <= h[j] <= h[0] for h, _ in two_line_str_samples)
                extra_bounds.append((min(ej), max(ej), le_n, ej))
        for idx in range(target_count * 2):
            if len(out) >= target_count:
                break
            n = sizes[idx % len(sizes)]
            mode = idx % 5
            if mode == 0:
                s = rng.choice(chars) * n
            elif mode == 1 and len(chars) >= 2:
                s = "".join(chars[0] if i % 2 == 0 else chars[-1] for i in range(n))
            else:
                s = "".join(rng.choice(chars) for _ in range(n))
            hdr_out = [n]
            for (emin, emax, le_n, epool) in extra_bounds:
                if le_n:
                    hdr_out.append(rng.randint(max(emin, 0), n))
                else:
                    hdr_out.append(rng.choice(epool))
            add_case(" ".join(str(x) for x in hdr_out) + "\n" + s + "\n")

    return out[:target_count]
"#;

/// Validate a standalone `gen_cases.py` module (boundary + small random + max-constraint TLE),
/// completely decoupled from whether `oracle.py` succeeds or fails.
pub async fn validate_gen_cases_code(
    python_bin: &str,
    stage0_dir: &Path,
    gen_code: &str,
    public_tests: &[PublicTestCase],
    is_functional: bool,
) -> (usize, usize, usize, Option<String>) {
    let (n_bnd, n_sm, n_mx, _scale_ok, err) = validate_gen_cases_code_with_scale(
        python_bin,
        stage0_dir,
        gen_code,
        public_tests,
        is_functional,
        None,
    )
    .await;
    (n_bnd, n_sm, n_mx, err)
}

/// Validate `gen_cases.py` with optional constraint-magnitude verification on `gen_max_cases()`.
pub async fn validate_gen_cases_code_with_scale(
    python_bin: &str,
    stage0_dir: &Path,
    gen_code: &str,
    public_tests: &[PublicTestCase],
    is_functional: bool,
    expected_max_scale: Option<usize>,
) -> (usize, usize, usize, bool, Option<String>) {
    let gen_src = with_python_preamble(PY_STAGE0_PREAMBLE, gen_code);
    if let Err(e) = std::fs::write(stage0_dir.join("gen_cases_mod.py"), &gen_src) {
        return (0, 0, 0, false, Some(format!("write gen_cases_mod.py: {e}")));
    }
    if let Err(e) = std::fs::write(
        stage0_dir.join("public_tests.json"),
        serde_json::to_string(public_tests).unwrap_or_else(|_| "[]".into()),
    ) {
        return (0, 0, 0, false, Some(format!("write public_tests.json: {e}")));
    }

    let (n_args, _) = infer_functional_arity(public_tests);
    let mode_str = if is_functional { "functional" } else { "stdin" };
    let exp_scale = expected_max_scale.unwrap_or(0);
    let validator_script = format!(
        r#"import ast, copy, json, pickle, random, sys, types
from pathlib import Path

TESTTYPE = {mode_str:?}
N_ARGS = {n_args}
EXPECTED_MAX_SCALE = {exp_scale}

def pv(s):
    s = s.strip()
    try: return json.loads(s)
    except Exception:
        try: return ast.literal_eval(s)
        except Exception: return s

def type_tag(v):
    if isinstance(v, bool): return "bool"
    if isinstance(v, int): return "int"
    if isinstance(v, float): return "float"
    if isinstance(v, str): return "str"
    if isinstance(v, list): return "list"
    if isinstance(v, dict): return "dict"
    return type(v).__name__

def schema_ok(tup, expected_tags):
    if len(tup) != N_ARGS:
        return False
    if not expected_tags or len(expected_tags) != N_ARGS:
        return True
    for val, want in zip(tup, expected_tags):
        got = type_tag(val)
        if want == "float" and got in ("int", "float"):
            continue
        if got != want:
            return False
    return True

def load_module_with_salvage(path, mod_name):
    src = Path(path).read_text(encoding="utf-8", errors="replace")
    mod = types.ModuleType(mod_name)
    syntax_err = ""
    try:
        code_obj = compile(src, path, "exec")
        exec(code_obj, mod.__dict__)
        return mod, syntax_err
    except SyntaxError as e:
        syntax_err = f"SyntaxError line {{e.lineno}}: {{e.msg}}"[:220]
    except Exception as e:
        syntax_err = f"ImportError: {{type(e).__name__}}: {{e}}"[:220]
        return mod, syntax_err
    lines = src.splitlines()
    for cut in range(len(lines) - 1, 0, -1):
        prefix = "\n".join(lines[:cut])
        try:
            ast.parse(prefix)
            code_obj = compile(prefix, path, "exec")
            exec(code_obj, mod.__dict__)
            break
        except SyntaxError:
            continue
        except Exception as e:
            syntax_err = f"{{syntax_err}}; salvage exec: {{type(e).__name__}}: {{e}}"[:220]
            break
    return mod, syntax_err

def mutate_value(v, rng, variant):
    if isinstance(v, bool):
        return (not v) if (variant % 2 == 1) else v
    if isinstance(v, int):
        if variant == 0: return v
        if variant == 1: return max(0, v - 1) if v >= 0 else v - 1
        if variant == 2: return v + 1
        if variant == 3: return 0 if v >= 0 else -1
        if variant == 4: return 1
        return max(0, v + rng.randint(-2, 2)) if v >= 0 else v + rng.randint(-2, 2)
    if isinstance(v, str):
        if not v: return v
        if variant == 1: return v[::-1]
        if variant == 2: return v[0]
        if variant == 3: return v[0] * len(v)
        if variant == 4: return "".join(sorted(v))
        chars = list(v)
        rng.shuffle(chars)
        return "".join(chars)
    if isinstance(v, list):
        if not v: return v
        if all(isinstance(x, int) and not isinstance(x, bool) for x in v):
            if variant == 1: return list(reversed(v))
            if variant == 2: return sorted(v)
            if variant == 3: return sorted(v, reverse=True)
            if variant == 4: return [v[0]] * len(v)
            if variant == 5: return [v[0]]
            if variant == 6: return [0 if x >= 0 else x for x in v]
            cp = list(v)
            rng.shuffle(cp)
            return cp
        if variant == 1: return list(reversed(v))
        if variant == 2: return [copy.deepcopy(v[0])]
        return [mutate_value(x, rng, variant % 5) for x in v]
    return copy.deepcopy(v)

def synthesize_fallback_small_inputs(pub_tests):
    rng = random.Random(20261221)
    out = []
    seen = set()
    def add_case(c):
        try:
            key = repr(c)
        except Exception:
            return
        if key not in seen:
            seen.add(key)
            out.append(c)
    if TESTTYPE == "functional":
        parsed_pubs = []
        for t in pub_tests:
            try:
                arg_lines = [ln for ln in str(t["input"]).splitlines() if ln.strip() != ""]
                args = tuple(pv(ln) for ln in arg_lines)
                if len(args) == N_ARGS:
                    parsed_pubs.append(args)
                    add_case(args)
            except Exception:
                continue
        for args in parsed_pubs:
            for variant in range(1, 14):
                mut = tuple(mutate_value(a, rng, variant) for a in args)
                add_case(mut)
                if len(out) >= 48:
                    return out
    else:
        for t in pub_tests:
            s = str(t.get("input", ""))
            if s.strip():
                add_case(s)
    return out
{PY_MEDIUM_SCALER_LIB}

gmod, syntax_err = load_module_with_salvage("gen_cases_mod.py", "gen_cases_mod")
pub_tests = json.load(open("public_tests.json"))
expected_tags = []
if TESTTYPE == "functional" and pub_tests:
    arg_lines = [ln for ln in str(pub_tests[0]["input"]).splitlines() if ln.strip() != ""]
    expected_tags = [type_tag(pv(ln)) for ln in arg_lines]

boundary_cases = []
boundary_err = ""
if callable(getattr(gmod, "gen_boundary_cases", None)):
    try:
        for c in list(gmod.gen_boundary_cases())[:75]:
            if TESTTYPE == "functional":
                tup = c if isinstance(c, tuple) else (c,)
                if schema_ok(tup, expected_tags):
                    boundary_cases.append(tup)
            else:
                if isinstance(c, str) and c.strip():
                    boundary_cases.append(c)
    except Exception as e:
        boundary_err = f"gen_boundary_cases: {{type(e).__name__}}: {{e}}"[:200]

small_raw = []
small_gen_err = ""
if callable(getattr(gmod, "gen_small_cases", None)):
    try:
        for c in list(gmod.gen_small_cases(42))[:350]:
            if TESTTYPE == "functional":
                tup = c if isinstance(c, tuple) else (c,)
                if schema_ok(tup, expected_tags):
                    small_raw.append(tup)
            else:
                if isinstance(c, str) and c.strip():
                    small_raw.append(c)
    except Exception as e:
        small_gen_err = f"gen_small_cases: {{type(e).__name__}}: {{e}}"[:200]

def case_complexity(c):
    if TESTTYPE != "functional":
        s = str(c)
        return (len(s.split()), len(s))
    def count_elems(v, depth=0):
        if depth > 4:
            return 1
        if isinstance(v, (list, tuple)):
            if not v:
                return 0
            if isinstance(v[0], (list, tuple, str)):
                return sum(count_elems(x, depth + 1) for x in v)
            return len(v)
        if isinstance(v, str):
            return len(v)
        if isinstance(v, dict):
            return len(v)
        return 1
    return (sum(count_elems(arg) for arg in c), len(repr(c)))

try:
    small_raw.sort(key=case_complexity)
except Exception:
    pass

# Deduplicate while preserving order: canonical degenerate/boundary cases ALWAYS come first!
seen = set()
combined_small = []
for c in boundary_cases + small_raw:
    key = repr(c)
    if key not in seen:
        seen.add(key)
        combined_small.append(c)
    if len(combined_small) >= 350:
        break

if len(combined_small) < 12:
    for fb in synthesize_fallback_small_inputs(pub_tests):
        key = repr(fb)
        if key not in seen:
            seen.add(key)
            combined_small.append(fb)

def measure_case_scale(c):
    if TESTTYPE != "functional":
        s = str(c)
        return max(len(s.split()), len(s) // 2)
    def count_elems(v, depth=0):
        if depth > 4:
            return 1
        if isinstance(v, (list, tuple)):
            if not v:
                return 0
            if isinstance(v[0], (list, tuple, str)):
                return sum(count_elems(x, depth + 1) for x in v)
            return len(v)
        if isinstance(v, str):
            return len(v)
        if isinstance(v, dict):
            return len(v)
        return 0
    total_coll = sum(count_elems(arg) for arg in c)
    if total_coll > 0:
        return total_coll
    max_scalar = 0
    for arg in c:
        if isinstance(arg, int) and not isinstance(arg, bool):
            max_scalar = max(max_scalar, abs(arg))
    return max_scalar

max_cases = []
max_gen_err = ""
if callable(getattr(gmod, "gen_max_cases", None)):
    try:
        for c in list(gmod.gen_max_cases())[:3]:
            if TESTTYPE == "functional":
                tup = c if isinstance(c, tuple) else (c,)
                if schema_ok(tup, expected_tags):
                    max_cases.append(tup)
            else:
                if isinstance(c, str) and c.strip():
                    max_cases.append(c)
    except Exception as e:
        max_gen_err = f"gen_max_cases: {{type(e).__name__}}: {{e}}"[:200]

observed_max_scale = max((measure_case_scale(c) for c in max_cases), default=0)
max_scale_ok = len(max_cases) >= 1
if EXPECTED_MAX_SCALE > 0 and max_cases:
    min_req = max(50, min(EXPECTED_MAX_SCALE // 10, 10000))
    if observed_max_scale < min_req:
        max_scale_ok = False
        scale_msg = (
            f"max_cases too small (observed scale={{observed_max_scale}}, expected >= {{min_req}} "
            f"for problem constraint ~{{EXPECTED_MAX_SCALE}}): emit TRUE worst-case max-constraint inputs!"
        )
        max_gen_err = f"{{max_gen_err}}; {{scale_msg}}" if max_gen_err else scale_msg

medium_cases = []
medium_gen_err = ""
med_seen = set()
if callable(getattr(gmod, "gen_medium_cases", None)):
    try:
        for c in list(gmod.gen_medium_cases(77))[:96]:
            if TESTTYPE == "functional":
                tup = c if isinstance(c, tuple) else (c,)
                if schema_ok(tup, expected_tags):
                    k = repr(tup)
                    if k not in med_seen:
                        med_seen.add(k)
                        medium_cases.append(tup)
            else:
                if isinstance(c, str) and c.strip():
                    if c not in med_seen:
                        med_seen.add(c)
                        medium_cases.append(c)
            if len(medium_cases) >= 64:
                break
    except Exception as e:
        medium_gen_err = f"gen_medium_cases: {{type(e).__name__}}: {{e}}"[:200]

if len(medium_cases) < 64:
    try:
        fb_med = synthesize_fallback_medium_inputs(
            combined_small, boundary_cases, max_cases, pub_tests, expected_tags, 64
        )
        for c in fb_med:
            k = repr(c) if TESTTYPE == "functional" else str(c)
            if k not in med_seen:
                med_seen.add(k)
                medium_cases.append(c)
            if len(medium_cases) >= 64:
                break
    except Exception:
        pass

if TESTTYPE == "functional":
    with open("boundary_cases.pkl", "wb") as fh:
        pickle.dump(boundary_cases, fh)
    with open("small_inputs.pkl", "wb") as fh:
        pickle.dump(combined_small, fh)
    with open("medium_cases.pkl", "wb") as fh:
        pickle.dump(medium_cases, fh)
    with open("max_cases.pkl", "wb") as fh:
        pickle.dump(max_cases, fh)
else:
    with open("boundary_cases.json", "w", encoding="utf-8") as fh:
        json.dump(boundary_cases, fh)
    with open("small_inputs.json", "w", encoding="utf-8") as fh:
        json.dump(combined_small, fh)
    with open("medium_cases.json", "w", encoding="utf-8") as fh:
        json.dump(medium_cases, fh)
    with open("max_cases.json", "w", encoding="utf-8") as fh:
        json.dump(max_cases, fh)

print(json.dumps({{
    "n_boundary_cases": len(boundary_cases),
    "n_small_inputs": len(combined_small),
    "n_medium_cases": len(medium_cases),
    "n_max_cases": len(max_cases),
    "max_scale_ok": max_scale_ok,
    "observed_max_scale": observed_max_scale,
    "syntax_err": syntax_err,
    "boundary_err": boundary_err,
    "small_gen_err": small_gen_err,
    "medium_gen_err": medium_gen_err,
    "max_gen_err": max_gen_err,
}}))
"#
    );

    let val_path = stage0_dir.join("_validate_gen_cases.py");
    if let Err(e) = std::fs::write(&val_path, validator_script) {
        return (0, 0, 0, false, Some(format!("write gen validator: {e}")));
    }

    let resolved_bin = exe::find(python_bin).unwrap_or_else(|| PathBuf::from(python_bin));
    let mut cmd = exe::tokio_command(&resolved_bin);
    cmd.arg(&val_path)
        .current_dir(stage0_dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return (0, 0, 0, false, Some(format!("spawn gen validator: {e}"))),
    };

    match tokio::time::timeout(Duration::from_secs(12), child.wait_with_output()).await {
        Ok(Ok(out)) => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let last_line = stdout
                .lines()
                .rev()
                .find(|l| !l.trim().is_empty())
                .unwrap_or("");
            if out.status.success() {
                if let Ok(parsed) = serde_json::from_str::<GenCasesValidationJson>(last_line) {
                    let _ = parsed.observed_max_scale;
                    let _ = std::fs::write(
                        stage0_dir.join("medium_cases_count.txt"),
                        parsed.n_medium_cases.to_string(),
                    );
                    let err_note = [
                        parsed.syntax_err,
                        parsed.boundary_err,
                        parsed.small_gen_err,
                        parsed.medium_gen_err,
                        parsed.max_gen_err,
                    ]
                    .into_iter()
                    .filter(|s| !s.trim().is_empty())
                    .collect::<Vec<_>>()
                    .join("; ");
                    return (
                        parsed.n_boundary_cases,
                        parsed.n_small_inputs,
                        parsed.n_max_cases,
                        parsed.max_scale_ok,
                        if err_note.is_empty() {
                            None
                        } else {
                            Some(err_note)
                        },
                    );
                }
            }
            let stderr = String::from_utf8_lossy(&out.stderr);
            let msg = tail_chars(
                if !stderr.trim().is_empty() {
                    stderr.trim()
                } else {
                    stdout.trim()
                },
                240,
            );
            (0, 0, 0, false, Some(msg))
        }
        Ok(Err(e)) => (0, 0, 0, false, Some(format!("gen validator wait error: {e}"))),
        Err(_) => (0, 0, 0, false, Some("GenCasesValidationTimeout(12s)".into())),
    }
}

/// Validate a standalone `oracle.py` module strictly against 100% of `public_tests`.
async fn validate_oracle_pub_code(
    python_bin: &str,
    stage0_dir: &Path,
    oracle_code: &str,
    public_tests: &[PublicTestCase],
    is_functional: bool,
) -> OraclePubValidationJson {
    let mut fallback = OraclePubValidationJson {
        pub_total: public_tests.len(),
        ..Default::default()
    };

    if let Err(e) = std::fs::write(
        stage0_dir.join("oracle_mod.py"),
        with_python_preamble(PY_STAGE0_PREAMBLE, oracle_code),
    ) {
        fallback.syntax_err = format!("write oracle_mod.py: {e}");
        return fallback;
    }
    if let Err(e) = std::fs::write(
        stage0_dir.join("public_tests.json"),
        serde_json::to_string(public_tests).unwrap_or_else(|_| "[]".into()),
    ) {
        fallback.syntax_err = format!("write public_tests.json: {e}");
        return fallback;
    }

    let mode_str = if is_functional { "functional" } else { "stdin" };
    let validator_script = format!(
        r#"import ast, copy, json, math, sys, time, traceback, types
from pathlib import Path

TESTTYPE = {mode_str:?}

def pv(s):
    s = s.strip()
    try: return json.loads(s)
    except Exception:
        try: return ast.literal_eval(s)
        except Exception: return s

def eq(a, b):
    if a == b: return True
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return math.isclose(float(a), float(b), rel_tol=1e-5, abs_tol=1e-5)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        return all(eq(x, y) for x, y in zip(a, b))
    return False

def norm_s(s):
    lines = [ln.rstrip() for ln in str(s).strip().splitlines()]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)

def load_module_with_salvage(path, mod_name):
    src = Path(path).read_text(encoding="utf-8", errors="replace")
    mod = types.ModuleType(mod_name)
    syntax_err = ""
    try:
        code_obj = compile(src, path, "exec")
        exec(code_obj, mod.__dict__)
        return mod, syntax_err
    except SyntaxError as e:
        syntax_err = f"SyntaxError line {{e.lineno}}: {{e.msg}}"[:220]
    except Exception as e:
        syntax_err = f"ImportError: {{type(e).__name__}}: {{e}}"[:220]
        return mod, syntax_err
    lines = src.splitlines()
    for cut in range(len(lines) - 1, 0, -1):
        prefix = "\n".join(lines[:cut])
        try:
            ast.parse(prefix)
            code_obj = compile(prefix, path, "exec")
            exec(code_obj, mod.__dict__)
            break
        except SyntaxError:
            continue
        except Exception as e:
            syntax_err = f"{{syntax_err}}; salvage exec: {{type(e).__name__}}: {{e}}"[:220]
            break
    return mod, syntax_err

pub_tests = json.load(open("public_tests.json"))
omod, syntax_err = load_module_with_salvage("oracle_mod.py", "oracle_mod")
unique_out = bool(getattr(omod, "UNIQUE_OUTPUT", True))
pub_ok = 0
diffs = []
t_pub = time.monotonic()
if not callable(getattr(omod, "brute", None)):
    diffs.append("missing brute() function")
else:
    for idx, t in enumerate(pub_tests):
        if time.monotonic() - t_pub > 3.5:
            diffs.append(f"public test {{idx}}: brute TIMEOUT (>3.5s)")
            break
        try:
            if TESTTYPE == "functional":
                arg_lines = [ln for ln in str(t["input"]).splitlines() if ln.strip() != ""]
                args = tuple(pv(ln) for ln in arg_lines)
                exp = pv(str(t["output"]))
                got = omod.brute(*copy.deepcopy(args))
                ok = eq(got, exp) if unique_out else (bool(omod.check_valid(copy.deepcopy(args), got)) and bool(omod.check_valid(copy.deepcopy(args), exp)))
                if ok:
                    pub_ok += 1
                else:
                    diffs.append(f"public test {{idx}}: input={{args!r}} expected={{exp!r}} brute_got={{got!r}}"[:280])
            else:
                got = norm_s(omod.brute(str(t["input"])))
                exp = norm_s(str(t["output"]))
                if got == exp:
                    pub_ok += 1
                else:
                    diffs.append(f"public test {{idx}}: input={{str(t['input'])[:80]!r}} expected={{exp[:80]!r}} brute_got={{got[:80]!r}}"[:280])
        except Exception as e:
            tb = traceback.format_exc(limit=2)
            diffs.append(f"public test {{idx}} EXCEPTION ({{type(e).__name__}}: {{e}}): {{tb[-160:]}}"[:280])

pub_all = (pub_ok == len(pub_tests) and len(pub_tests) > 0)
print(json.dumps({{
    "pub_all": pub_all,
    "pub_ok": pub_ok,
    "pub_total": len(pub_tests),
    "unique_output": unique_out,
    "syntax_err": syntax_err,
    "pub_err": "\n".join(diffs[:3]),
}}))
"#
    );

    let val_path = stage0_dir.join("_validate_oracle_pub.py");
    if let Err(e) = std::fs::write(&val_path, validator_script) {
        fallback.syntax_err = format!("write oracle validator: {e}");
        return fallback;
    }

    let resolved_bin = exe::find(python_bin).unwrap_or_else(|| PathBuf::from(python_bin));
    let mut cmd = exe::tokio_command(&resolved_bin);
    cmd.arg(&val_path)
        .current_dir(stage0_dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            fallback.syntax_err = format!("spawn oracle validator: {e}");
            return fallback;
        }
    };

    match tokio::time::timeout(Duration::from_secs(12), child.wait_with_output()).await {
        Ok(Ok(out)) => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let last_line = stdout
                .lines()
                .rev()
                .find(|l| !l.trim().is_empty())
                .unwrap_or("");
            if out.status.success() {
                if let Ok(parsed) = serde_json::from_str::<OraclePubValidationJson>(last_line) {
                    return parsed;
                }
            }
            let stderr = String::from_utf8_lossy(&out.stderr);
            fallback.pub_err = tail_chars(
                if !stderr.trim().is_empty() {
                    stderr.trim()
                } else {
                    stdout.trim()
                },
                240,
            );
            fallback
        }
        Ok(Err(e)) => {
            fallback.pub_err = format!("oracle validator wait error: {e}");
            fallback
        }
        Err(_) => {
            fallback.pub_err = "OraclePubValidationTimeout(8s)".into();
            fallback
        }
    }
}

/// Combine validated `oracle_mod.py` + `small_inputs.{pkl,json}` (boundary cases first!)
/// to precompute `oracle_cases.{pkl,json}`.
async fn build_oracle_pairs(
    python_bin: &str,
    stage0_dir: &Path,
    is_functional: bool,
) -> (usize, Option<String>) {
    let mode_str = if is_functional { "functional" } else { "stdin" };
    let script = format!(
        r#"import ast, copy, json, pickle, signal, time, types
from pathlib import Path

TESTTYPE = {mode_str:?}

class _CaseTimeout(Exception):
    pass

HAS_ITIMER = hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")
if HAS_ITIMER:
    def _alarm_handler(_signum, _frame):
        raise _CaseTimeout()
    signal.signal(signal.SIGALRM, _alarm_handler)

def load_module_with_salvage(path, mod_name):
    src = Path(path).read_text(encoding="utf-8", errors="replace")
    mod = types.ModuleType(mod_name)
    try:
        exec(compile(src, path, "exec"), mod.__dict__)
        return mod
    except SyntaxError:
        lines = src.splitlines()
        for cut in range(len(lines) - 1, 0, -1):
            prefix = "\n".join(lines[:cut])
            try:
                ast.parse(prefix)
                exec(compile(prefix, path, "exec"), mod.__dict__)
                return mod
            except Exception:
                continue
    except Exception:
        pass
    return mod

omod = load_module_with_salvage("oracle_mod.py", "oracle_mod")

def norm_s(s):
    lines = [ln.rstrip() for ln in str(s).strip().splitlines()]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)

if TESTTYPE == "functional":
    p = Path("small_inputs.pkl")
    small_inputs = pickle.load(open(p, "rb")) if p.is_file() else []
else:
    p = Path("small_inputs.json")
    small_inputs = json.load(open(p, encoding="utf-8")) if p.is_file() else []

def case_complexity(c):
    if TESTTYPE != "functional":
        s = str(c)
        return (len(s.split()), len(s))
    def count_elems(v, depth=0):
        if depth > 4:
            return 1
        if isinstance(v, (list, tuple)):
            if not v:
                return 0
            if isinstance(v[0], (list, tuple, str)):
                return sum(count_elems(x, depth + 1) for x in v)
            return len(v)
        if isinstance(v, str):
            return len(v)
        if isinstance(v, dict):
            return len(v)
        return 1
    return (sum(count_elems(arg) for arg in c), len(repr(c)))

# Sort smallest-N first (stable) so tiny AND small-N huge-value cases ALWAYS finish in ms
# before any slow exponential N=10 case can eat the pair-building wall budget!
indexed = list(enumerate(small_inputs[:350]))
indexed.sort(key=lambda item: (case_complexity(item[1]), item[0]))

oracle_pairs = []
skipped_slow = 0
t0 = time.monotonic()
for _, c in indexed:
    if time.monotonic() - t0 > 7.5:
        break
    try:
        if HAS_ITIMER:
            signal.setitimer(signal.ITIMER_REAL, 0.35)
        if TESTTYPE == "functional":
            exp = omod.brute(*copy.deepcopy(c))
        else:
            exp = norm_s(omod.brute(c))
        if HAS_ITIMER:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        oracle_pairs.append((c, exp))
    except _CaseTimeout:
        if HAS_ITIMER:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        skipped_slow += 1
        continue
    except Exception:
        if HAS_ITIMER:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        continue

if TESTTYPE == "functional":
    with open("oracle_cases.pkl", "wb") as fh:
        pickle.dump(oracle_pairs, fh)
else:
    with open("oracle_cases.json", "w", encoding="utf-8") as fh:
        json.dump(oracle_pairs, fh)

err = f"skipped {{skipped_slow}} slow oracle cases (>0.35s)" if (skipped_slow and len(oracle_pairs) < 15) else ""
print(json.dumps({{"n_oracle_pairs": len(oracle_pairs), "build_err": err}}))
"#
    );

    let builder_path = stage0_dir.join("_build_oracle_pairs.py");
    if let Err(e) = std::fs::write(&builder_path, script) {
        return (0, Some(format!("write pair builder: {e}")));
    }

    let resolved_bin = exe::find(python_bin).unwrap_or_else(|| PathBuf::from(python_bin));
    let mut cmd = exe::tokio_command(&resolved_bin);
    cmd.arg(&builder_path)
        .current_dir(stage0_dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return (0, Some(format!("spawn pair builder: {e}"))),
    };

    match tokio::time::timeout(Duration::from_secs(14), child.wait_with_output()).await {
        Ok(Ok(out)) => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let last_line = stdout
                .lines()
                .rev()
                .find(|l| !l.trim().is_empty())
                .unwrap_or("");
            if out.status.success() {
                if let Ok(parsed) = serde_json::from_str::<OraclePairsBuildJson>(last_line) {
                    return (
                        parsed.n_oracle_pairs,
                        if parsed.build_err.is_empty() {
                            None
                        } else {
                            Some(parsed.build_err)
                        },
                    );
                }
            }
            let stderr = String::from_utf8_lossy(&out.stderr);
            (
                0,
                Some(tail_chars(
                    if !stderr.trim().is_empty() {
                        stderr.trim()
                    } else {
                        stdout.trim()
                    },
                    200,
                )),
            )
        }
        Ok(Err(e)) => (0, Some(format!("pair builder wait error: {e}"))),
        Err(_) => (0, Some("OraclePairsBuildTimeout(10s)".into())),
    }
}

/// Convenience combined validator (used by unit tests and single-module verification).
#[cfg(test)]
async fn validate_oracle_code(
    python_bin: &str,
    stage0_dir: &Path,
    oracle_code: &str,
    public_tests: &[PublicTestCase],
    is_functional: bool,
) -> OracleStageReport {
    let (n_boundary, n_small, n_max, gen_err) =
        validate_gen_cases_code(python_bin, stage0_dir, oracle_code, public_tests, is_functional)
            .await;
    let pub_val =
        validate_oracle_pub_code(python_bin, stage0_dir, oracle_code, public_tests, is_functional)
            .await;
    let (n_pairs, pair_err) = if pub_val.pub_all && pub_val.unique_output && n_small > 0 {
        build_oracle_pairs(python_bin, stage0_dir, is_functional).await
    } else {
        (0, None)
    };
    let err_note = [
        gen_err.unwrap_or_default(),
        pub_val.syntax_err,
        pub_val.pub_err,
        pair_err.unwrap_or_default(),
    ]
    .into_iter()
    .filter(|s| !s.trim().is_empty())
    .collect::<Vec<_>>()
    .join("; ");
    OracleStageReport {
        enabled: true,
        oracle_valid: pub_val.pub_all && pub_val.unique_output && n_pairs >= 15,
        max_valid: n_max >= 1,
        pub_all: pub_val.pub_all,
        pub_ok: pub_val.pub_ok,
        pub_total: pub_val.pub_total,
        unique_output: pub_val.unique_output,
        n_boundary_cases: n_boundary,
        n_small_inputs: n_small,
        n_oracle_pairs: n_pairs,
        n_max_cases: n_max,
        error: if err_note.is_empty() {
            None
        } else {
            Some(err_note)
        },
        ..Default::default()
    }
}

#[derive(Debug, Default)]
struct GenCasesTaskOutcome {
    n_boundary: usize,
    n_small: usize,
    n_medium: usize,
    n_max: usize,
    max_scale_ok: bool,
    attempts: usize,
    api_calls: usize,
    pt: u64,
    ct: u64,
    rt: u64,
    error: Option<String>,
}

#[allow(clippy::too_many_arguments)]
async fn run_stage0_gen_cases(
    client: &reqwest::Client,
    url: &str,
    api_key: &str,
    model: &str,
    python_bin: &str,
    stage0_dir: &Path,
    problem_text: &str,
    public_tests: &[PublicTestCase],
    is_functional: bool,
    func_name: &str,
    budget: Duration,
    semaphore: Option<&Arc<tokio::sync::Semaphore>>,
) -> GenCasesTaskOutcome {
    let t0 = Instant::now();
    let mut out = GenCasesTaskOutcome::default();
    let expected_max_scale = infer_expected_max_scale(problem_text);
    let mut best_artifacts: HashMap<&'static str, Vec<u8>> = HashMap::new();
    let artifact_names: &[&'static str] = if is_functional {
        &[
            "boundary_cases.pkl",
            "small_inputs.pkl",
            "medium_cases.pkl",
            "max_cases.pkl",
        ]
    } else {
        &[
            "boundary_cases.json",
            "small_inputs.json",
            "medium_cases.json",
            "max_cases.json",
        ]
    };
    let mut prev_code = String::new();
    let mut prev_err = String::new();

    for attempt in 0..2 {
        let elapsed = t0.elapsed();
        if elapsed + Duration::from_secs(12) >= budget {
            break;
        }
        let rem = budget.saturating_sub(elapsed);
        out.attempts += 1;

        let prompt = build_gen_cases_prompt(
            problem_text,
            public_tests,
            is_functional,
            func_name,
            expected_max_scale,
            &prev_code,
            &prev_err,
        );
        let call_timeout = rem.min(Duration::from_secs(60)).max(Duration::from_secs(20));
        let res = stream_chat_completion(
            client,
            ChatRequestOpts {
                url,
                api_key,
                model,
                messages: vec![
                    json!({"role": "system", "content": GEN_CASES_SYSTEM_PROMPT}),
                    json!({"role": "user", "content": prompt}),
                ],
                temperature: if attempt == 0 { 0.0 } else { 0.15 },
                max_tokens: if attempt == 0 { 3584 } else { 4096 },
                reasoning_effort: "low",
                max_thinking_tokens: Some(if attempt == 0 { 200 } else { 300 }),
                timeout: call_timeout,
            },
            None,
            semaphore,
        )
        .await;

        if res.api_called {
            out.api_calls += 1;
            out.pt += res.prompt_tokens;
            out.ct += res.completion_tokens;
            out.rt += res.reasoning_tokens;
        }

        let code = extract_code_block(&res.content);
        if code.trim().is_empty() {
            prev_err = res.error.unwrap_or_else(|| "empty_gen_cases_code".into());
            continue;
        }
        prev_code = code.clone();

        let (n_bnd, n_sm, n_mx, scale_ok, err) = validate_gen_cases_code_with_scale(
            python_bin,
            stage0_dir,
            &code,
            public_tests,
            is_functional,
            expected_max_scale,
        )
        .await;
        let cur_score = (
            u8::from(n_mx >= 1 && scale_ok),
            u8::from(n_mx >= 2 && scale_ok),
            u8::from(n_mx >= 1),
            u8::from(n_sm >= 40),
            n_bnd,
            n_sm,
        );
        let best_score = (
            u8::from(out.n_max >= 1 && out.max_scale_ok),
            u8::from(out.n_max >= 2 && out.max_scale_ok),
            u8::from(out.n_max >= 1),
            u8::from(out.n_small >= 40),
            out.n_boundary,
            out.n_small,
        );
        if cur_score >= best_score {
            out.n_boundary = n_bnd;
            out.n_small = n_sm;
            out.n_medium = std::fs::read_to_string(stage0_dir.join("medium_cases_count.txt"))
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or(0);
            out.n_max = n_mx;
            out.max_scale_ok = scale_ok;
            out.error = err.clone();
            for &name in artifact_names {
                if let Ok(bytes) = std::fs::read(stage0_dir.join(name)) {
                    best_artifacts.insert(name, bytes);
                }
            }
        }
        if n_sm >= 80 && n_mx >= 2 && scale_ok && n_bnd >= 8 {
            break;
        }
        prev_err = err.unwrap_or_else(|| {
            format!(
                "incomplete generators: boundary={n_bnd}, small={n_sm}, max={n_mx}, max_scale_ok={scale_ok}"
            )
        });
    }

    for (name, bytes) in best_artifacts {
        let _ = std::fs::write(stage0_dir.join(name), bytes);
    }
    out
}

#[derive(Debug, Default)]
struct OracleOnlyTaskOutcome {
    pub_all: bool,
    pub_ok: usize,
    pub_total: usize,
    unique_output: bool,
    attempts: usize,
    repaired: bool,
    api_calls: usize,
    pt: u64,
    ct: u64,
    rt: u64,
    error: Option<String>,
    best_code: String,
}

#[allow(clippy::too_many_arguments)]
async fn run_stage0_oracle_only(
    client: &reqwest::Client,
    url: &str,
    api_key: &str,
    model: &str,
    python_bin: &str,
    stage0_dir: &Path,
    problem_text: &str,
    public_tests: &[PublicTestCase],
    is_functional: bool,
    func_name: &str,
    escalate_effort: SolveEffort,
    budget: Duration,
    semaphore: Option<&Arc<tokio::sync::Semaphore>>,
) -> OracleOnlyTaskOutcome {
    let t0 = Instant::now();
    let mut out = OracleOnlyTaskOutcome {
        pub_total: public_tests.len(),
        unique_output: true,
        ..Default::default()
    };
    let mut prev_code = String::new();
    let mut prev_err = String::new();

    // 3-Attempt Oracle Escalation (`low -> medium -> high`):
    // Attempt 3 ONLY fires when Attempt 2 still fails public tests, injecting
    // Attempt 2's exact public-test diff + Formal Spec Checklist.
    for attempt in 0..3 {
        let elapsed = t0.elapsed();
        if elapsed + Duration::from_secs(15) >= budget {
            break;
        }
        let rem = budget.saturating_sub(elapsed);
        out.attempts += 1;

        let include_checklist = attempt == 2;
        let prompt = build_oracle_only_prompt(
            problem_text,
            public_tests,
            is_functional,
            func_name,
            &prev_code,
            &prev_err,
            include_checklist,
        );
        let (effort_str, max_tok, max_think, temp, cap_secs) = match attempt {
            0 => ("low", 3072u32, 320u32, 0.0, 50u64),
            1 => ("medium", 4096u32, 650u32, 0.15, 65u64),
            _ => (escalate_effort.as_str(), 6144u32, 1100u32, 0.10, 85u64),
        };
        let call_timeout = rem.min(Duration::from_secs(cap_secs)).max(Duration::from_secs(20));
        let res = stream_chat_completion(
            client,
            ChatRequestOpts {
                url,
                api_key,
                model,
                messages: vec![
                    json!({"role": "system", "content": ORACLE_SYSTEM_PROMPT}),
                    json!({"role": "user", "content": prompt}),
                ],
                temperature: temp,
                max_tokens: max_tok,
                reasoning_effort: effort_str,
                max_thinking_tokens: Some(max_think),
                timeout: call_timeout,
            },
            None,
            semaphore,
        )
        .await;

        if res.api_called {
            out.api_calls += 1;
            out.pt += res.prompt_tokens;
            out.ct += res.completion_tokens;
            out.rt += res.reasoning_tokens;
        }

        let code = extract_code_block(&res.content);
        if code.trim().is_empty() {
            prev_err = res.error.unwrap_or_else(|| "empty_oracle_code".into());
            continue;
        }
        prev_code = code.clone();

        let val = validate_oracle_pub_code(python_bin, stage0_dir, &code, public_tests, is_functional)
            .await;
        let err_str = [val.syntax_err.clone(), val.pub_err.clone()]
            .into_iter()
            .filter(|s| !s.trim().is_empty())
            .collect::<Vec<_>>()
            .join("\n");

        if (u8::from(val.pub_all), val.pub_ok) >= (u8::from(out.pub_all), out.pub_ok) {
            out.pub_all = val.pub_all;
            out.pub_ok = val.pub_ok;
            out.pub_total = val.pub_total;
            out.unique_output = val.unique_output;
            out.best_code = code;
            out.error = if err_str.is_empty() {
                None
            } else {
                Some(err_str.clone())
            };
        }
        if val.pub_all {
            if attempt > 0 {
                out.repaired = true;
            }
            break;
        }
        prev_err = if err_str.is_empty() {
            "oracle_failed_public_tests".into()
        } else {
            err_str
        };
    }

    if !out.best_code.trim().is_empty() {
        let _ = std::fs::write(
            stage0_dir.join("oracle_mod.py"),
            with_python_preamble(PY_STAGE0_PREAMBLE, &out.best_code),
        );
    }
    out
}

#[allow(clippy::too_many_arguments)]
async fn run_stage0_decoupled(
    client: &reqwest::Client,
    url: &str,
    api_key: &str,
    model: &str,
    python_bin: &str,
    stage0_dir: &Path,
    problem_text: &str,
    public_tests: &[PublicTestCase],
    is_functional: bool,
    func_name: &str,
    escalate_effort: SolveEffort,
    budget: Duration,
    semaphore: Option<&Arc<tokio::sync::Semaphore>>,
) -> OracleStageReport {
    let t0 = Instant::now();

    // Run Stress+Boundary Generator (`gen_cases.py`) and 3-Attempt Oracle (`oracle.py`)
    // completely decoupled and concurrently!
    let (gen_res, or_res) = tokio::join!(
        run_stage0_gen_cases(
            client,
            url,
            api_key,
            model,
            python_bin,
            stage0_dir,
            problem_text,
            public_tests,
            is_functional,
            func_name,
            budget,
            semaphore,
        ),
        run_stage0_oracle_only(
            client,
            url,
            api_key,
            model,
            python_bin,
            stage0_dir,
            problem_text,
            public_tests,
            is_functional,
            func_name,
            escalate_effort,
            budget,
            semaphore,
        ),
    );

    let (n_oracle_pairs, pair_err) =
        if or_res.pub_all && or_res.unique_output && gen_res.n_small > 0 {
            build_oracle_pairs(python_bin, stage0_dir, is_functional).await
        } else {
            (0, None)
        };

    let err_note = [
        gen_res.error.unwrap_or_default(),
        or_res.error.unwrap_or_default(),
        pair_err.unwrap_or_default(),
    ]
    .into_iter()
    .filter(|s| !s.trim().is_empty())
    .collect::<Vec<_>>()
    .join("; ");

    OracleStageReport {
        enabled: true,
        oracle_valid: or_res.pub_all && or_res.unique_output && n_oracle_pairs >= 15,
        max_valid: gen_res.n_max >= 1,
        pub_all: or_res.pub_all,
        pub_ok: or_res.pub_ok,
        pub_total: or_res.pub_total,
        unique_output: or_res.unique_output,
        n_boundary_cases: gen_res.n_boundary,
        n_small_inputs: gen_res.n_small,
        n_medium_cases: gen_res.n_medium,
        n_oracle_pairs,
        n_max_cases: gen_res.n_max,
        attempts: gen_res.attempts + or_res.attempts,
        gen_attempts: gen_res.attempts,
        oracle_attempts: or_res.attempts,
        oracle_repaired: or_res.repaired,
        oracle_dual_checked: false,
        oracle_dual_verified: false,
        oracle_dual_replaced: false,
        oracle_dual_disagreements: 0,
        api_calls: gen_res.api_calls + or_res.api_calls,
        prompt_tokens: gen_res.pt + or_res.pt,
        completion_tokens: gen_res.ct + or_res.ct,
        reasoning_tokens: gen_res.rt + or_res.rt,
        wall_ms: t0.elapsed().as_millis() as u64,
        error: if err_note.is_empty() {
            None
        } else {
            Some(err_note)
        },
    }
}

// ---------------------------------------------------------------------------
// Core Native Rust Parallel Solver Entry Point
// ---------------------------------------------------------------------------

fn build_shared_problem_prefix(
    problem_text: &str,
    starter_code: Option<&str>,
    is_functional: bool,
    func_name: Option<&str>,
    lean: bool,
) -> String {
    let mut s = String::new();
    s.push_str(problem_text.trim());
    s.push('\n');
    if let Some(starter) = starter_code {
        let st = starter.trim();
        if !st.is_empty() {
            s.push_str("\nStarter code:\n```python\n");
            s.push_str(st);
            s.push_str("\n```\n");
        }
    }
    if is_functional {
        if let Some(fn_name) = func_name {
            if !fn_name.is_empty() {
                s.push_str(&format!(
                    "\nImplement `class Solution:` with method `{fn_name}`.\n"
                ));
            }
        }
    } else if !lean {
        s.push_str("\nRead input from standard input (`sys.stdin`) and write output to standard output.\n");
    }
    s
}

const FORMAL_SPEC_CHECKLIST: &str = "\nFORMAL SPEC & INVARIANT CHECKLIST (verify mentally before coding):\n1. Exact operation order, simultaneity, and mutation semantics.\n2. Tie-breaking rules, 0-based vs 1-based indexing, and inclusive vs exclusive bounds.\n3. Degenerate boundaries: n=0/1/2, all-zeros, all-equal, sorted/reverse-sorted, k=0/k=n, impossible/already-satisfied sentinels, modulo/negative handling.\n4. Exact worst-case time & space complexity proof for max constraints.\n";

fn build_round1_prompt(
    shared_prefix: &str,
    strategy: &BranchStrategy,
    tle_ms: u64,
    include_formal_checklist: bool,
    wave_hint: Option<&str>,
) -> String {
    let checklist = if include_formal_checklist {
        FORMAL_SPEC_CHECKLIST
    } else {
        ""
    };
    let hint_block = match wave_hint {
        Some(h) if !h.trim().is_empty() => format!("\n{h}\n"),
        _ => String::new(),
    };
    format!(
        "{shared_prefix}{hint_block}{checklist}\n{}\n(If this algorithmic family does not fit cleanly, switch immediately to the optimal algorithm.)\nEnsure time/space complexity passes max constraints well under {:.1}s. Return ONLY one complete, self-contained ```python ... ``` block.",
        strategy.directive,
        (tle_ms as f64) / 1000.0
    )
}

fn build_repair_prompt(
    shared_prefix: &str,
    strategy: &BranchStrategy,
    round_num: usize,
    prev_code: &str,
    feedback: &str,
    prior_trace: &[String],
    include_formal_checklist: bool,
) -> String {
    let trace_block = if prior_trace.is_empty() {
        String::new()
    } else {
        let recent: Vec<String> = prior_trace
            .iter()
            .rev()
            .take(3)
            .rev()
            .map(|l| format!("- {l}"))
            .collect();
        format!("Prior rounds summary:\n{}\n\n", recent.join("\n"))
    };
    let checklist = if include_formal_checklist {
        FORMAL_SPEC_CHECKLIST
    } else {
        ""
    };
    let hint = if round_num >= 3 {
        "If the previous approach is fundamentally flawed or too slow, replace it with a clean, provably optimal algorithm."
    } else {
        "Trace the failing input step by step, pinpoint the exact bug (formal spec misread, edge case, indexing, modulo, or complexity), and fix it."
    };
    format!(
        "{shared_prefix}{checklist}\n{}\n\n{trace_block}Previous code (Round {}):\n```python\n{}\n```\n\nLOCAL EXECUTION FEEDBACK:\n{}\n\n{hint}\nOutput ONLY the complete corrected ```python ... ``` solution.",
        strategy.directive,
        round_num - 1,
        truncate_chars(prev_code, 4200),
        truncate_chars(feedback, 1400)
    )
}

fn copy_stage0_artifacts(stage0_dir: &Path, branch_dir: &Path) {
    for fname in [
        "public_tests.json",
        "boundary_cases.pkl",
        "oracle_cases.pkl",
        "small_inputs.pkl",
        "medium_cases.pkl",
        "max_cases.pkl",
        "boundary_cases.json",
        "oracle_cases.json",
        "small_inputs.json",
        "medium_cases.json",
        "max_cases.json",
    ] {
        let src = stage0_dir.join(fname);
        if src.is_file() {
            let _ = std::fs::copy(&src, branch_dir.join(fname));
        }
    }
}

struct WaveConfig {
    strategies: Vec<BranchStrategy>,
    branch_idx_offset: usize,
    max_rounds: usize,
    effort_r1: SolveEffort,
    effort_r2: SolveEffort,
    effort_r3: SolveEffort,
    max_tokens_r1: u32,
    max_tokens_r2: u32,
    max_tokens_r3: u32,
    think_r1_override: Option<u32>,
    think_r2: u32,
    think_r3: u32,
    budget: Duration,
    call_cap_r1: Duration,
    call_cap_repair: Duration,
    include_formal_checklist: bool,
    wave_hint: Option<String>,
    /// Optional `(best_code, feedback)` from prior wave handed to Branch H
    /// for surgical high-effort counterexample repair while E/F/G explore fresh Hard priors.
    seed_repair: Option<(String, String)>,
    /// When true (Wave 2), ensure ALL branches finish Round 1 before ANY branch acquires a
    /// semaphore slot for Round 2 — eliminates `branch_g`/`branch_h` starvation under low concurrency.
    round1_first: bool,
}

/// Deadlock-free RAII guard tracking how many branches have not yet completed Round 1.
struct R1Guard {
    pending: Arc<AtomicUsize>,
    notify: Arc<Notify>,
    released: bool,
}

impl R1Guard {
    fn new(pending: Arc<AtomicUsize>, notify: Arc<Notify>) -> Self {
        Self {
            pending,
            notify,
            released: false,
        }
    }

    fn finish_r1(&mut self) {
        if !self.released {
            self.released = true;
            if self.pending.fetch_sub(1, Ordering::AcqRel) == 1 {
                self.notify.notify_waiters();
            }
        }
    }
}

impl Drop for R1Guard {
    fn drop(&mut self) {
        self.finish_r1();
    }
}

struct WaveOutcome {
    branches: Vec<BranchInternalResult>,
    winner_snapshot: WinnerState,
    wall_ms: u64,
}

#[allow(clippy::too_many_arguments)]
async fn run_branch_wave(
    client: &reqwest::Client,
    chat_url: &str,
    cli: &SolveCli,
    system_prompt: &'static str,
    shared_prefix: &str,
    public_tests: &[PublicTestCase],
    is_functional: bool,
    func_name: &str,
    stage0_dir: &Path,
    temp_root: &Path,
    oracle_requested: bool,
    oracle_valid: bool,
    n_oracle_pairs: usize,
    max_valid: bool,
    cfg: WaveConfig,
    semaphore: Option<&Arc<tokio::sync::Semaphore>>,
) -> Result<WaveOutcome> {
    let wave_t0 = Instant::now();
    let k_branches = cfg.strategies.len();
    let cancel = Arc::new(SharedCancel::new());
    let round1_first = cfg.round1_first && k_branches > 1;
    let r1_pending = Arc::new(AtomicUsize::new(k_branches));
    let r1_done_notify = Arc::new(Notify::new());
    let has_branch_h = cfg.strategies.iter().any(|s| s.id == "branch_h");
    let mut join_set: JoinSet<BranchInternalResult> = JoinSet::new();

    for (local_i, strategy) in cfg.strategies.into_iter().enumerate() {
        let b_idx = cfg.branch_idx_offset + local_i;
        let client_c = client.clone();
        let url_c = chat_url.to_string();
        let api_key_c = cli.api_key.clone();
        let model_c = cli.model.clone();
        let python_c = cli.python_bin.clone();
        let shared_prefix_c = shared_prefix.to_string();
        let public_tests_c = public_tests.to_vec();
        let verify_cmd_c = cli.verify_cmd.clone();
        let func_name_c = func_name.to_string();
        let tle_ms = cli.tle_ms;
        let cancel_c = Arc::clone(&cancel);
        let sem_c = semaphore.cloned();
        let r1_pending_c = Arc::clone(&r1_pending);
        let r1_notify_c = Arc::clone(&r1_done_notify);
        let max_rounds = cfg.max_rounds.max(1);
        let effort_r1 = cfg.effort_r1;
        let effort_r2 = cfg.effort_r2;
        let effort_r3 = cfg.effort_r3;
        let max_tokens_r1 = cfg.max_tokens_r1;
        let max_tokens_r2 = cfg.max_tokens_r2;
        let max_tokens_r3 = cfg.max_tokens_r3;
        let think_r1_override = cfg.think_r1_override;
        let think_r2 = cfg.think_r2;
        let think_r3 = cfg.think_r3;
        let wave_budget = cfg.budget;
        let call_cap_r1 = cfg.call_cap_r1;
        let call_cap_repair = cfg.call_cap_repair;
        let include_formal_checklist = cfg.include_formal_checklist;
        let wave_hint = cfg.wave_hint.clone();
        let is_seed_target = if has_branch_h {
            strategy.id == "branch_h"
        } else {
            k_branches >= 2 && local_i == k_branches - 1
        };
        let branch_seed_repair = if is_seed_target {
            cfg.seed_repair.clone()
        } else {
            None
        };

        let branch_dir = temp_root.join(&strategy.id);
        std::fs::create_dir_all(&branch_dir)?;
        copy_stage0_artifacts(stage0_dir, &branch_dir);
        let stage0_dir_c = stage0_dir.to_path_buf();
        let temp_root_c = temp_root.to_path_buf();

        join_set.spawn(async move {
            let b_t0 = Instant::now();
            let mut r1_guard = R1Guard::new(Arc::clone(&r1_pending_c), Arc::clone(&r1_notify_c));
            let mut best_code = String::new();
            let mut best_ev = VerificationOutcome {
                public_total: public_tests_c.len(),
                oracle_valid,
                oracle_total: n_oracle_pairs,
                max_valid,
                runtime_ms: 99_999,
                feedback: "no_attempt".into(),
                ..Default::default()
            };
            let mut cur_code = String::new();
            let mut cur_feedback = String::new();
            let mut prior_trace: Vec<String> = Vec::new();
            let mut b_pt = 0u64;
            let mut b_ct = 0u64;
            let mut b_rt = 0u64;
            let mut b_calls = 0usize;
            let mut rounds_done = 0usize;
            let mut repair_improved = false;
            let mut b_cancelled = false;
            let mut saw_oracle_mismatch = false;
            let mut first_oracle_mismatch_code: Option<String> = None;

            for rnd in 1..=max_rounds {
                if rnd == 2 && round1_first {
                    while r1_pending_c.load(Ordering::Acquire) > 0 {
                        if cancel_c.is_cancelled() {
                            b_cancelled = true;
                            break;
                        }
                        let rem_wait = wave_budget.saturating_sub(wave_t0.elapsed());
                        if rem_wait <= Duration::from_secs(25).min(wave_budget / 2) {
                            break;
                        }
                        let notified = r1_notify_c.notified();
                        if r1_pending_c.load(Ordering::Acquire) == 0 {
                            break;
                        }
                        tokio::select! {
                            biased;
                            _ = cancel_c.notify.notified() => {
                                b_cancelled = true;
                                break;
                            }
                            _ = notified => {}
                            _ = tokio::time::sleep(rem_wait) => {
                                break;
                            }
                        }
                    }
                    if b_cancelled {
                        break;
                    }
                }

                if cancel_c.is_cancelled() {
                    b_cancelled = true;
                    break;
                }
                // If another branch already passed public + small-N oracle + max-TLE cleanly
                // (without medium-N disagreement) and we're past half the wave budget on R3+,
                // stop hopeless retries so wall-clock is preserved for escalation/adjudication.
                if rnd >= 3 && oracle_valid && n_oracle_pairs > 0 && k_branches > 1 {
                    let w = cancel_c.winner.lock().unwrap();
                    if !w.verified_candidates.is_empty()
                        && !w.medium_diff_disagreed
                        && wave_t0.elapsed() > wave_budget / 2
                    {
                        break;
                    }
                }
                let elapsed = wave_t0.elapsed();
                let min_needed = if rnd == 1 {
                    Duration::from_secs(24).min(wave_budget / 2)
                } else {
                    Duration::from_secs(25).min(wave_budget / 2)
                };
                if elapsed + min_needed >= wave_budget {
                    break;
                }
                let rem = wave_budget.saturating_sub(elapsed);

                let (user_msg, temp, eff_str, max_tok, max_think, call_timeout) = if rnd == 1 {
                    let r1_msg = if let Some((ref seed_code, ref seed_fb)) = branch_seed_repair {
                        build_repair_prompt(
                            &shared_prefix_c,
                            &strategy,
                            2,
                            seed_code,
                            seed_fb,
                            &[],
                            include_formal_checklist,
                        )
                    } else {
                        build_round1_prompt(
                            &shared_prefix_c,
                            &strategy,
                            tle_ms,
                            include_formal_checklist,
                            wave_hint.as_deref(),
                        )
                    };
                    (
                        r1_msg,
                        strategy.temp_r1,
                        effort_r1.as_str(),
                        max_tokens_r1,
                        think_r1_override.unwrap_or(strategy.think_r1),
                        rem.min(call_cap_r1),
                    )
                } else {
                    let base_code = if cur_code.trim().is_empty() {
                        &best_code
                    } else {
                        &cur_code
                    };
                    let base_think = if rnd == 2 { think_r2 } else { think_r3 };
                    let scaled = if base_think >= 700 {
                        // Deep xhigh/high repair: preserve deep reasoning while leaving ample code room.
                        base_think
                    } else {
                        rem.as_secs()
                            .saturating_sub(20)
                            .saturating_mul(5)
                            .clamp(180.min(base_think as u64), base_think as u64) as u32
                    };
                    (
                        build_repair_prompt(
                            &shared_prefix_c,
                            &strategy,
                            rnd,
                            base_code,
                            &cur_feedback,
                            &prior_trace,
                            include_formal_checklist,
                        ),
                        if rnd == 2 {
                            0.20
                        } else if rnd == 3 {
                            0.25
                        } else {
                            0.35
                        },
                        if rnd == 2 {
                            effort_r2.as_str()
                        } else {
                            effort_r3.as_str()
                        },
                        if rnd == 2 {
                            max_tokens_r2
                        } else {
                            max_tokens_r3
                        },
                        scaled,
                        rem.min(call_cap_repair),
                    )
                };

                let res = stream_chat_completion(
                    &client_c,
                    ChatRequestOpts {
                        url: &url_c,
                        api_key: &api_key_c,
                        model: &model_c,
                        messages: vec![
                            json!({"role": "system", "content": system_prompt}),
                            json!({"role": "user", "content": user_msg}),
                        ],
                        temperature: temp,
                        max_tokens: max_tok,
                        reasoning_effort: eff_str,
                        max_thinking_tokens: Some(max_think),
                        timeout: call_timeout,
                    },
                    Some(&cancel_c),
                    sem_c.as_ref(),
                )
                .await;

                if res.api_called {
                    b_calls += 1;
                    b_pt += res.prompt_tokens;
                    b_ct += res.completion_tokens;
                    b_rt += res.reasoning_tokens;
                }
                if res.cancelled || cancel_c.is_cancelled() {
                    if rnd == 1 {
                        r1_guard.finish_r1();
                    }
                    b_cancelled = true;
                    break;
                }
                if !res.api_called {
                    if rnd == 1 {
                        r1_guard.finish_r1();
                    }
                    break;
                }

                rounds_done = rnd;
                let code = extract_code_block(&res.content);
                let ev = if is_functional {
                    verify_functional_candidate(
                        &python_c,
                        &branch_dir,
                        &code,
                        &func_name_c,
                        oracle_valid,
                        max_valid,
                        tle_ms,
                        verify_cmd_c.as_deref(),
                    )
                    .await
                } else {
                    verify_stdin_candidate(
                        &python_c,
                        &branch_dir,
                        &code,
                        &public_tests_c,
                        oracle_valid,
                        tle_ms,
                        verify_cmd_c.as_deref(),
                    )
                    .await
                };
                if rnd == 1 {
                    r1_guard.finish_r1();
                }

                if oracle_valid && ev.public_all && !ev.oracle_all && !code.trim().is_empty() {
                    saw_oracle_mismatch = true;
                    if first_oracle_mismatch_code.is_none() {
                        first_oracle_mismatch_code = Some(code.clone());
                    }
                }

                if candidate_rank_key(&ev, &code, 0) > candidate_rank_key(&best_ev, &best_code, 0) {
                    if rnd > 1 && !best_code.trim().is_empty() {
                        repair_improved = true;
                    }
                    best_code = code.clone();
                    best_ev = ev.clone();
                }

                let first_line = ev
                    .feedback
                    .lines()
                    .next()
                    .map(|l| truncate_chars(l, 90))
                    .unwrap_or_else(|| "PASS".into());
                prior_trace.push(format!(
                    "R{rnd}: pub={}/{} or={}/{} tle={} ({})",
                    ev.public_passed,
                    ev.public_total,
                    ev.oracle_passed,
                    ev.oracle_total,
                    u8::from(ev.tle_passed),
                    if first_line.is_empty() {
                        "PASS"
                    } else {
                        &first_line
                    }
                ));
                cur_code = code;
                cur_feedback = ev.feedback.clone();

                // Early-cancel check (v2.5 Medium-N Differential Gate):
                // - When `!oracle_requested || k_branches == 1`: instant early-cancel!
                // - When `oracle_valid && n_oracle_pairs > 0 && k_branches > 1`:
                //   DO NOT early-cancel on a single branch (small-N blind spot!). Wait until >= 2
                //   independent branches pass public + small-N oracle + max-TLE, then run 64
                //   medium-N (`N = 20..250`) differential cases across them:
                //   * 100% agreement -> high-confidence consensus PASS -> instant early-cancel (0 extra LLM calls)!
                //   * Any disagreement -> DO NOT early-cancel! Let post-wave Adjudicator resolve `x*`!
                // - When `oracle_valid == false` and `--oracle` was requested with K > 1:
                //   NEVER early-cancel! Let ALL K branches finish for cross-branch differential voting.
                if ev.verified_all {
                    let mut should_cancel = false;
                    let mut medium_snapshot: Option<Vec<(usize, usize, u64, String)>> = None;
                    {
                        let mut w = cancel_c.winner.lock().unwrap();
                        if !oracle_requested || k_branches == 1 {
                            if w.branch_idx.is_none() {
                                w.branch_idx = Some(b_idx);
                                w.early_cancelled = k_branches > 1;
                                w.winning_round = rnd;
                                should_cancel = true;
                            }
                        } else if oracle_valid && n_oracle_pairs > 0 {
                            if !w.verified_candidates.iter().any(|(idx, _, _, _)| *idx == b_idx) {
                                w.verified_candidates.push((
                                    b_idx,
                                    rnd,
                                    ev.runtime_ms,
                                    cur_code.clone(),
                                ));
                            }
                            if w.verified_candidates.len() >= 2
                                && !w.medium_diff_disagreed
                                && w.branch_idx.is_none()
                            {
                                medium_snapshot = Some(w.verified_candidates.clone());
                            }
                        } else if oracle_valid {
                            if w.branch_idx.is_none() {
                                w.branch_idx = Some(b_idx);
                                w.early_cancelled = k_branches > 1;
                                w.winning_round = rnd;
                                should_cancel = true;
                            }
                        } else if let Some(sig) = ev.fuzz_sig.as_ref() {
                            w.verified_sigs.insert(b_idx, sig.clone());
                        }
                    }

                    if let Some(snap) = medium_snapshot {
                        let probe_cands: Vec<ProbeCandidate<'_>> = snap
                            .iter()
                            .map(|(idx, _, rt, c)| ProbeCandidate {
                                branch_idx: *idx,
                                code: c.as_str(),
                                tle_passed: true,
                                runtime_ms: *rt,
                            })
                            .collect();
                        let med_res = probe_medium_n_disagreements(
                            &python_c,
                            &stage0_dir_c,
                            &temp_root_c,
                            &public_tests_c,
                            is_functional,
                            &func_name_c,
                            tle_ms,
                            &probe_cands,
                        )
                        .await;
                        let mut w = cancel_c.winner.lock().unwrap();
                        if let Ok(mres) = med_res {
                            if mres.probed_inputs > 0 {
                                w.medium_diff_checked = true;
                                w.medium_diff_cases = w.medium_diff_cases.max(mres.probed_inputs);
                                w.medium_diff_branch_count =
                                    w.medium_diff_branch_count.max(snap.len());
                            }
                            if mres.disagreement.is_some() {
                                w.medium_diff_disagreed = true;
                                w.medium_diff_agreed = false;
                            } else if !w.medium_diff_disagreed
                                && w.branch_idx.is_none()
                                && mres.probed_inputs > 0
                                && mres.agreeing_branches.len() >= 2
                            {
                                let win_bidx = mres.agreeing_branches[0];
                                let win_rnd = snap
                                    .iter()
                                    .find(|(idx, _, _, _)| *idx == win_bidx)
                                    .map(|(_, r, _, _)| *r)
                                    .unwrap_or(rnd);
                                w.medium_diff_agreed = true;
                                w.branch_idx = Some(win_bidx);
                                w.early_cancelled = k_branches > 1;
                                w.winning_round = win_rnd;
                                should_cancel = true;
                            } else if !w.medium_diff_disagreed
                                && w.branch_idx.is_none()
                                && mres.probed_inputs == 0
                            {
                                // Fallback only if medium-N inputs could not be generated for this schema.
                                let (win_bidx, win_rnd) = snap
                                    .iter()
                                    .min_by_key(|(idx, _, rt, _)| (*rt, *idx))
                                    .map(|(idx, r, _, _)| (*idx, *r))
                                    .unwrap_or((b_idx, rnd));
                                w.branch_idx = Some(win_bidx);
                                w.early_cancelled = k_branches > 1;
                                w.winning_round = win_rnd;
                                should_cancel = true;
                            }
                        } else if !w.medium_diff_disagreed && w.branch_idx.is_none() {
                            let (win_bidx, win_rnd) = snap
                                .iter()
                                .min_by_key(|(idx, _, rt, _)| (*rt, *idx))
                                .map(|(idx, r, _, _)| (*idx, *r))
                                .unwrap_or((b_idx, rnd));
                            w.branch_idx = Some(win_bidx);
                            w.early_cancelled = k_branches > 1;
                            w.winning_round = win_rnd;
                            should_cancel = true;
                        }
                    }

                    if should_cancel {
                        cancel_c.trigger_cancel();
                    }
                    // This branch passed all local checks; stop repairing it.
                    break;
                }
            }

            let report = BranchReport {
                branch_idx: b_idx,
                branch_id: strategy.id,
                label: strategy.label,
                rounds_done,
                repair_improved,
                cancelled: b_cancelled,
                wall_ms: b_t0.elapsed().as_millis() as u64,
                api_calls: b_calls,
                prompt_tokens: b_pt,
                completion_tokens: b_ct,
                reasoning_tokens: b_rt,
                public_passed: best_ev.public_passed,
                public_total: best_ev.public_total,
                public_all: best_ev.public_all,
                oracle_passed: best_ev.oracle_passed,
                oracle_total: best_ev.oracle_total,
                oracle_all: best_ev.oracle_all,
                tle_passed: best_ev.tle_passed,
                max_wall_ms: best_ev.max_wall_ms,
                verified_all: best_ev.verified_all,
                saw_oracle_mismatch,
                last_feedback: truncate_chars(&best_ev.feedback, 220),
            };
            BranchInternalResult {
                report,
                best_code,
                best_eval: best_ev,
                first_oracle_mismatch_code,
            }
        });
    }

    let mut branches: Vec<BranchInternalResult> = Vec::with_capacity(k_branches);
    while let Some(res) = join_set.join_next().await {
        match res {
            Ok(br) => branches.push(br),
            Err(e) => tracing::warn!("branch join error: {e}"),
        }
    }
    branches.sort_by_key(|b| b.report.branch_idx);
    if branches.is_empty() {
        bail!("all parallel solver branches failed to join");
    }
    let winner_snapshot = cancel.winner.lock().unwrap().clone();
    Ok(WaveOutcome {
        branches,
        winner_snapshot,
        wall_ms: wave_t0.elapsed().as_millis() as u64,
    })
}

/// Candidate slice passed into `probe_cross_branch_disagreements`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeCandidate<'a> {
    pub branch_idx: usize,
    pub code: &'a str,
    pub tle_passed: bool,
    pub runtime_ms: u64,
}

/// Output of the fast cross-branch differential fuzzing probe (Fix 4B).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CrossBranchProbeResult {
    pub probed_inputs: usize,
    pub branch_outputs: HashMap<usize, Vec<(String, String)>>,
    pub branch_sigs: HashMap<usize, String>,
    pub disagreement: Option<(usize, usize, DisagreementCase, Vec<DisagreementCase>)>,
}

#[derive(Debug, Clone, Deserialize)]
struct ProbeCaseMetaJson {
    idx: usize,
    #[serde(default)]
    is_max: bool,
    input_bytes: usize,
    input_preview: String,
}

#[derive(Debug, Clone, Deserialize)]
struct ProbeCandRunJson {
    /// `(case_idx, ok, out_preview, out_hash)`
    results: Vec<(usize, bool, String, String)>,
}

/// Fast cross-branch differential fuzzing probe used whenever Stage-0 oracle pairs are unavailable
/// (`oracle_pairs == 0` / `!oracle_valid`) AND `>= 2` branches pass 100% of public tests.
/// Combines any available Stage-0 `boundary_cases`, `small_inputs`, `max_cases`, AND deterministic
/// perturbed public-test inputs, runs all public-passing branches in isolated subprocesses, and
/// surfaces the minimal distinguishing input `x*` + diverse extras to the Adjudicator whenever
/// ANY two public-passing branches produce different outputs on a valid input.
#[allow(clippy::too_many_arguments)]
pub async fn probe_cross_branch_disagreements(
    python_bin: &str,
    stage0_dir: &Path,
    temp_root: &Path,
    public_tests: &[PublicTestCase],
    is_functional: bool,
    func_name: &str,
    tle_ms: u64,
    candidates: &[ProbeCandidate<'_>],
) -> Result<CrossBranchProbeResult> {
    let mut out = CrossBranchProbeResult::default();
    if candidates.len() < 2 {
        return Ok(out);
    }

    static PROBE_SEQ: AtomicUsize = AtomicUsize::new(0);
    let seq = PROBE_SEQ.fetch_add(1, Ordering::Relaxed);
    let probe_dir = temp_root.join(format!("diff_probe_{seq}"));
    std::fs::create_dir_all(&probe_dir)?;
    copy_stage0_artifacts(stage0_dir, &probe_dir);
    std::fs::write(
        probe_dir.join("public_tests.json"),
        serde_json::to_string(public_tests).unwrap_or_else(|_| "[]".into()),
    )?;

    let (n_args, _) = infer_functional_arity(public_tests);
    let mode_str = if is_functional { "functional" } else { "stdin" };
    let build_script = format!(
        r#"import ast, copy, json, pickle, random
from pathlib import Path

TESTTYPE = {mode_str:?}
N_ARGS = {n_args}

def pv(s):
    s = s.strip()
    try: return json.loads(s)
    except Exception:
        try: return ast.literal_eval(s)
        except Exception: return s

def type_tag(v):
    if isinstance(v, bool): return "bool"
    if isinstance(v, int): return "int"
    if isinstance(v, float): return "float"
    if isinstance(v, str): return "str"
    if isinstance(v, list): return "list"
    if isinstance(v, dict): return "dict"
    return type(v).__name__

def schema_ok(tup, expected_tags):
    if len(tup) != N_ARGS:
        return False
    if not expected_tags or len(expected_tags) != N_ARGS:
        return True
    for val, want in zip(tup, expected_tags):
        got = type_tag(val)
        if want == "float" and got in ("int", "float"):
            continue
        if got != want:
            return False
    return True

def mutate_value(v, rng, variant):
    if isinstance(v, bool):
        return (not v) if (variant % 2 == 1) else v
    if isinstance(v, int):
        if variant == 0: return v
        if variant == 1: return max(0, v - 1) if v >= 0 else v - 1
        if variant == 2: return v + 1
        if variant == 3: return 0 if v >= 0 else -1
        if variant == 4: return 1
        if variant == 5: return -v
        if variant == 6: return v * 2
        if variant == 7: return v + 100000007 if v >= 0 else v - 100000007
        return max(0, v + rng.randint(-3, 3)) if v >= 0 else v + rng.randint(-3, 3)
    if isinstance(v, str):
        if not v: return v
        if variant == 1: return v[::-1]
        if variant == 2: return v[0]
        if variant == 3: return v[0] * len(v)
        if variant == 4: return "".join(sorted(v))
        if variant == 5: return "".join(sorted(v, reverse=True))
        if variant == 6: return v + v
        chars = list(v)
        rng.shuffle(chars)
        return "".join(chars)
    if isinstance(v, list):
        if not v: return v
        if all(isinstance(x, int) and not isinstance(x, bool) for x in v):
            if variant == 1: return list(reversed(v))
            if variant == 2: return sorted(v)
            if variant == 3: return sorted(v, reverse=True)
            if variant == 4: return [v[0]] * len(v)
            if variant == 5: return [v[0]]
            if variant == 6: return [0] * len(v)
            if variant == 7: return [-x for x in v]
            if variant == 8: return [x + 1 for x in v]
            if variant == 9: return [x - 1 for x in v]
            if variant == 10: return v[:2] if len(v) >= 2 else v + v
            if variant == 11: return v + list(reversed(v))
            if variant == 12: return [x + 100000007 if x >= 0 else x - 100000007 for x in v]
            cp = list(v)
            rng.shuffle(cp)
            return cp
        if variant == 1: return list(reversed(v))
        if variant == 2: return [copy.deepcopy(v[0])]
        if variant == 3: return [copy.deepcopy(v[0])] * len(v)
        return [mutate_value(x, rng, (variant % 6) + 1) for x in v]
    return copy.deepcopy(v)

def parse_int_line(line):
    toks = line.split()
    if not toks:
        return None
    vals = []
    for t in toks:
        try:
            vals.append(int(t))
        except Exception:
            return None
    return vals

def synth_perturbed_public(pub_tests, expected_tags):
    rng = random.Random(20261222)
    out = []
    seen = set()
    def add_c(c):
        key = repr(c)
        if key not in seen:
            seen.add(key)
            out.append(c)

    if TESTTYPE == "functional":
        parsed = []
        for t in pub_tests:
            try:
                arg_lines = [ln for ln in str(t["input"]).splitlines() if ln.strip() != ""]
                args = tuple(pv(ln) for ln in arg_lines)
                if schema_ok(args, expected_tags):
                    parsed.append(args)
            except Exception:
                continue
        for args in parsed:
            # Single-argument targeted perturbations keep secondary params valid
            for ai in range(len(args)):
                for variant in range(1, 14):
                    mut_list = list(copy.deepcopy(args))
                    mut_list[ai] = mutate_value(mut_list[ai], rng, variant)
                    tup = tuple(mut_list)
                    if schema_ok(tup, expected_tags):
                        add_c(tup)
                    if len(out) >= 44:
                        return out
            # Joint perturbations across all arguments
            for variant in range(1, 8):
                tup = tuple(mutate_value(a, rng, variant) for a in args)
                if schema_ok(tup, expected_tags):
                    add_c(tup)
                if len(out) >= 48:
                    return out
    else:
        for t in pub_tests:
            s = str(t.get("input", "")).strip()
            if not s:
                continue
            lines = [ln.rstrip() for ln in s.splitlines() if ln.strip()]
            if not lines:
                continue
            if len(lines) == 1:
                vals = parse_int_line(lines[0])
                if vals and len(vals) >= 2:
                    cands = [
                        list(reversed(vals)),
                        sorted(vals),
                        sorted(vals, reverse=True),
                        [vals[0]] * len(vals),
                        [vals[1], vals[0]] + vals[2:],
                        vals[:-1] + [vals[-1] + 1],
                        vals[:-1] + [max(0, vals[-1] - 1) if vals[-1] >= 0 else vals[-1] - 1],
                        [-x for x in vals],
                        [x + 100000007 if x >= 0 else x - 100000007 for x in vals],
                    ]
                    for v in cands:
                        add_c(" ".join(str(x) for x in v) + "\n")
                else:
                    add_c(lines[0][::-1] + "\n")
                    add_c("".join(sorted(lines[0])) + "\n")
            else:
                hdr = parse_int_line(lines[0])
                for li in range(1, len(lines)):
                    vals = parse_int_line(lines[li])
                    if vals and len(vals) >= 2:
                        cands = [
                            list(reversed(vals)),
                            sorted(vals),
                            sorted(vals, reverse=True),
                            [vals[0]] * len(vals),
                            vals[1:] + vals[:1],
                            [x + 1 for x in vals],
                            [x - 1 for x in vals],
                            [-x for x in vals],
                            [0] * len(vals),
                            [x + 100000007 if x >= 0 else x - 100000007 for x in vals],
                        ]
                        shuf = list(vals)
                        rng.shuffle(shuf)
                        cands.append(shuf)
                        for v in cands:
                            nl = list(lines)
                            nl[li] = " ".join(str(x) for x in v)
                            add_c("\n".join(nl) + "\n")
                            if len(out) >= 48:
                                return out
                    elif len(lines[li]) >= 2:
                        for sv in (lines[li][::-1], "".join(sorted(lines[li])), lines[li][0] * len(lines[li])):
                            nl = list(lines)
                            nl[li] = sv
                            add_c("\n".join(nl) + "\n")
                if len(lines) == 2 and hdr and len(hdr) >= 1:
                    vals1 = parse_int_line(lines[1])
                    if vals1 and len(vals1) == hdr[0] and hdr[0] >= 2:
                        h1 = [1] + hdr[1:]
                        add_c(" ".join(str(x) for x in h1) + "\n" + str(vals1[0]) + "\n")
                        h2 = [2] + hdr[1:]
                        add_c(" ".join(str(x) for x in h2) + "\n" + f"{{vals1[0]}} {{vals1[-1]}}\n")
    return out[:48]

pub_tests = json.load(open("public_tests.json"))
expected_tags = []
if TESTTYPE == "functional" and pub_tests:
    arg_lines = [ln for ln in str(pub_tests[0]["input"]).splitlines() if ln.strip() != ""]
    expected_tags = [type_tag(pv(ln)) for ln in arg_lines]

def load_artifact(base):
    p = Path(f"{{base}}.pkl" if TESTTYPE == "functional" else f"{{base}}.json")
    if not p.is_file():
        return []
    try:
        return pickle.load(open(p, "rb")) if TESTTYPE == "functional" else json.load(open(p, encoding="utf-8"))
    except Exception:
        return []

boundary = load_artifact("boundary_cases")[:60]
small = load_artifact("small_inputs")[:160]
perturbed = synth_perturbed_public(pub_tests, expected_tags)
max_cases = load_artifact("max_cases")[:3]

seen = set()
suite = []
meta = []

def push_case(c, is_max):
    try:
        raw_repr = repr(c) if TESTTYPE == "functional" else str(c)
    except Exception:
        return
    if raw_repr in seen:
        return
    seen.add(raw_repr)
    idx = len(suite)
    suite.append((c, is_max))
    meta.append({{
        "idx": idx,
        "is_max": is_max,
        "input_bytes": len(raw_repr),
        "input_preview": raw_repr[:360],
    }})

for c in boundary:
    if len(suite) < 160:
        push_case(c, False)
for c in perturbed:
    if len(suite) < 208:
        push_case(c, False)
for c in small:
    if len(suite) < 220:
        push_case(c, False)
for c in max_cases:
    push_case(c, True)

if TESTTYPE == "functional":
    with open("probe_suite.pkl", "wb") as fh:
        pickle.dump(suite, fh)
else:
    with open("probe_suite.json", "w", encoding="utf-8") as fh:
        json.dump(suite, fh)
with open("probe_meta.json", "w", encoding="utf-8") as fh:
    json.dump(meta, fh)
print(json.dumps({{"count": len(suite)}}))
"#
    );

    let builder_path = probe_dir.join("_build_probe_suite.py");
    std::fs::write(&builder_path, build_script)?;
    let resolved_bin = exe::find(python_bin).unwrap_or_else(|| PathBuf::from(python_bin));
    let mut bcmd = exe::tokio_command(&resolved_bin);
    bcmd.arg(&builder_path)
        .current_dir(&probe_dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let bchild = bcmd.spawn().context("spawning probe suite builder")?;
    let bout = match tokio::time::timeout(Duration::from_secs(8), bchild.wait_with_output()).await {
        Ok(Ok(o)) if o.status.success() => o,
        _ => return Ok(out),
    };
    let _ = bout;
    let meta_raw = match std::fs::read_to_string(probe_dir.join("probe_meta.json")) {
        Ok(s) => s,
        Err(_) => return Ok(out),
    };
    let metas: Vec<ProbeCaseMetaJson> = match serde_json::from_str(&meta_raw) {
        Ok(m) => m,
        Err(_) => return Ok(out),
    };
    if metas.is_empty() {
        return Ok(out);
    }
    out.probed_inputs = metas.len();

    let fn_json = serde_json::to_string(func_name).unwrap_or_else(|_| "\"solve\"".into());
    let max_case_timeout_s = ((tle_ms as f64) / 1000.0).clamp(0.5, 2.0);
    let runner_script = format!(
        r#"import copy, hashlib, io, json, math, pickle, signal, sys, time
from pathlib import Path

sys.setrecursionlimit(200000)
TESTTYPE = {mode_str:?}
FUNC_NAME = {fn_json}
MAX_CASE_TIMEOUT_S = {max_case_timeout_s:.3}
SOL_PATH = sys.argv[1]

class _CaseTimeout(Exception):
    pass

HAS_ITIMER = hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")
if HAS_ITIMER:
    def _alarm_handler(_s, _f):
        raise _CaseTimeout()
    signal.signal(signal.SIGALRM, _alarm_handler)

def norm_s(s):
    lines = [ln.rstrip() for ln in str(s).strip().splitlines()]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)

def canonicalize(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        if math.isnan(v):
            return "NaN"
        if math.isinf(v):
            return "Inf" if v > 0 else "-Inf"
        r = round(v, 5)
        return 0.0 if r == 0.0 else r
    if isinstance(v, (list, tuple)):
        return [canonicalize(x) for x in v]
    return v

raw_src = Path(SOL_PATH).read_text(encoding="utf-8", errors="replace")
if TESTTYPE == "functional":
    suite = pickle.load(open("probe_suite.pkl", "rb"))
    preamble = (
        "from typing import *\nfrom collections import *\nfrom itertools import *\n"
        "from functools import *\nfrom heapq import *\nfrom bisect import *\n"
        "import math, sys, re, json\nsys.setrecursionlimit(200000)\n\n"
    )
    ns = {{}}
    exec(compile(preamble + raw_src, SOL_PATH, "exec"), ns)
    fn = getattr(ns["Solution"](), FUNC_NAME) if "Solution" in ns else ns[FUNC_NAME]
else:
    suite = json.load(open("probe_suite.json", encoding="utf-8"))
    code_obj = compile(raw_src, SOL_PATH, "exec")

results = []
t0 = time.monotonic()
for idx, (inp, is_max) in enumerate(suite):
    if time.monotonic() - t0 > 6.5:
        break
    lim = MAX_CASE_TIMEOUT_S if is_max else 0.35
    try:
        if HAS_ITIMER:
            signal.setitimer(signal.ITIMER_REAL, lim)
        if TESTTYPE == "functional":
            got = fn(*copy.deepcopy(inp))
            out_str = repr(canonicalize(got))
        else:
            raw_bytes = str(inp).encode("utf-8")
            fake_in = io.TextIOWrapper(io.BytesIO(raw_bytes), encoding="utf-8")
            raw_out_buf = io.BytesIO()
            fake_out = io.TextIOWrapper(raw_out_buf, encoding="utf-8")
            old_in, old_out = sys.stdin, sys.stdout
            sys.stdin, sys.stdout = fake_in, fake_out
            try:
                exec(code_obj, {{"__name__": "__main__"}})
            except SystemExit as se:
                if se.code not in (None, 0):
                    raise
            finally:
                try:
                    fake_out.flush()
                except Exception:
                    pass
                sys.stdin, sys.stdout = old_in, old_out
            out_str = norm_s(raw_out_buf.getvalue().decode("utf-8", errors="replace"))
        if HAS_ITIMER:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        h = hashlib.sha256(out_str.encode("utf-8")).hexdigest()[:16]
        results.append([idx, True, out_str[:240], h])
    except Exception:
        if HAS_ITIMER:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        results.append([idx, False, "", ""])

print(json.dumps({{"results": results}}))
"#
    );
    let runner_path = probe_dir.join("_run_probe_cand.py");
    std::fs::write(&runner_path, runner_script)?;

    // Execute all public-passing candidates concurrently in isolated Python subprocesses.
    let mut join_set: JoinSet<(usize, Option<ProbeCandRunJson>)> = JoinSet::new();
    for cand in candidates {
        let sol_file = probe_dir.join(format!("cand_{}.py", cand.branch_idx));
        std::fs::write(&sol_file, format!("{}\n", cand.code))?;
        let py_bin = resolved_bin.clone();
        let rpath = runner_path.clone();
        let pdir = probe_dir.clone();
        let bidx = cand.branch_idx;
        join_set.spawn(async move {
            let mut cmd = exe::tokio_command(&py_bin);
            cmd.arg(&rpath)
                .arg(&sol_file)
                .current_dir(&pdir)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true);
            let Ok(child) = cmd.spawn() else {
                return (bidx, None);
            };
            let parsed = match tokio::time::timeout(Duration::from_secs(10), child.wait_with_output())
                .await
            {
                Ok(Ok(o)) if o.status.success() => {
                    let stdout = String::from_utf8_lossy(&o.stdout);
                    let last = stdout
                        .lines()
                        .rev()
                        .find(|l| !l.trim().is_empty())
                        .unwrap_or("");
                    serde_json::from_str::<ProbeCandRunJson>(last).ok()
                }
                _ => None,
            };
            (bidx, parsed)
        });
    }

    let mut per_branch: HashMap<usize, HashMap<usize, (String, String)>> = HashMap::new();
    while let Some(res) = join_set.join_next().await {
        if let Ok((bidx, Some(run))) = res {
            use sha2::{Digest, Sha256};
            let mut map: HashMap<usize, (String, String)> = HashMap::new();
            let mut hasher = Sha256::new();
            let mut outs: Vec<(String, String)> = Vec::new();
            for (cidx, ok, out_preview, out_hash) in run.results {
                if ok {
                    if let Some(m) = metas.get(cidx) {
                        if !m.is_max {
                            hasher.update(cidx.to_le_bytes());
                            hasher.update(b":");
                            hasher.update(out_hash.as_bytes());
                            hasher.update(b"\x1f");
                            outs.push((m.input_preview.clone(), out_preview.clone()));
                        }
                    }
                    map.insert(cidx, (out_preview, out_hash));
                }
            }
            if !outs.is_empty() {
                out.branch_sigs
                    .insert(bidx, format!("{:x}", hasher.finalize()));
                out.branch_outputs.insert(bidx, outs);
            }
            per_branch.insert(bidx, map);
        }
    }

    // Rank candidates so TLE-passing + faster branches come first.
    let mut ordered: Vec<&ProbeCandidate<'_>> = candidates.iter().collect();
    ordered.sort_by_key(|c| (std::cmp::Reverse(c.tle_passed), c.runtime_ms, c.branch_idx));

    // Compare pairwise across all public-passing branches; prefer a disagreeing pair where both
    // passed TLE if one exists, otherwise any public-passing pair that disagrees on a valid input.
    let mut best_disagreement: Option<(bool, usize, usize, DisagreementCase, Vec<DisagreementCase>)> =
        None;
    for i in 0..ordered.len() {
        let Some(map_a) = per_branch.get(&ordered[i].branch_idx) else {
            continue;
        };
        for j in (i + 1)..ordered.len() {
            let Some(map_b) = per_branch.get(&ordered[j].branch_idx) else {
                continue;
            };
            let mut diffs: Vec<DisagreementCase> = Vec::new();
            for m in &metas {
                if let (Some((out_a, hash_a)), Some((out_b, hash_b))) =
                    (map_a.get(&m.idx), map_b.get(&m.idx))
                {
                    if hash_a != hash_b || out_a != out_b {
                        diffs.push(DisagreementCase {
                            case_idx: m.idx,
                            input_repr: m.input_preview.clone(),
                            output_a: out_a.clone(),
                            output_b: out_b.clone(),
                            input_bytes: m.input_bytes,
                        });
                    }
                }
            }
            if diffs.is_empty() {
                continue;
            }
            diffs.sort_by_key(|d| (d.input_bytes, d.case_idx));
            let minimal = diffs[0].clone();
            let extra = select_diverse_extra_disagreements(&diffs);
            let both_tle = ordered[i].tle_passed && ordered[j].tle_passed;
            let should_replace = match &best_disagreement {
                None => true,
                Some((prev_both_tle, _, _, prev_min, _)) => {
                    (both_tle, std::cmp::Reverse(minimal.input_bytes))
                        > (*prev_both_tle, std::cmp::Reverse(prev_min.input_bytes))
                }
            };
            if should_replace {
                best_disagreement = Some((
                    both_tle,
                    ordered[i].branch_idx,
                    ordered[j].branch_idx,
                    minimal,
                    extra,
                ));
            }
        }
    }

    if let Some((_, a_idx, b_idx, minimal, extra)) = best_disagreement {
        out.disagreement = Some((a_idx, b_idx, minimal, extra));
    }

    Ok(out)
}

/// Output of Medium-N (`N = 20..250`) Cross-Branch Differential Verification (v2.5).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MediumDiffResult {
    pub probed_inputs: usize,
    pub agreeing_branches: Vec<usize>,
    pub disagreement_count: usize,
    pub disagreement: Option<(usize, usize, DisagreementCase, Vec<DisagreementCase>)>,
}

/// Medium-N (`N = 20..250`) Cross-Branch Differential Verification (v2.5):
/// Runs all oracle-passing branches on 64 medium-N inputs (`medium_cases.{pkl,json}` from Stage 0,
/// with automatic constraint-respecting fallback scaling when absent) under a strict per-input
/// CPU timeout. Catches large-N / large-magnitude bugs (modulo, overflow, greedy/DP transitions,
/// off-by-one boundaries) invisible to small-N (`N <= 8`) brute-force oracles!
#[allow(clippy::too_many_arguments)]
pub async fn probe_medium_n_disagreements(
    python_bin: &str,
    stage0_dir: &Path,
    temp_root: &Path,
    public_tests: &[PublicTestCase],
    is_functional: bool,
    func_name: &str,
    tle_ms: u64,
    candidates: &[ProbeCandidate<'_>],
) -> Result<MediumDiffResult> {
    let mut out = MediumDiffResult::default();
    if candidates.len() < 2 {
        return Ok(out);
    }

    static MED_PROBE_SEQ: AtomicUsize = AtomicUsize::new(0);
    let seq = MED_PROBE_SEQ.fetch_add(1, Ordering::Relaxed);
    let probe_dir = temp_root.join(format!("medium_diff_{seq}"));
    std::fs::create_dir_all(&probe_dir)?;
    copy_stage0_artifacts(stage0_dir, &probe_dir);
    std::fs::write(
        probe_dir.join("public_tests.json"),
        serde_json::to_string(public_tests).unwrap_or_else(|_| "[]".into()),
    )?;

    let (n_args, _) = infer_functional_arity(public_tests);
    let mode_str = if is_functional { "functional" } else { "stdin" };
    let build_script = format!(
        r#"import ast, copy, json, pickle, random
from pathlib import Path

TESTTYPE = {mode_str:?}
N_ARGS = {n_args}

def pv(s):
    s = s.strip()
    try: return json.loads(s)
    except Exception:
        try: return ast.literal_eval(s)
        except Exception: return s

def type_tag(v):
    if isinstance(v, bool): return "bool"
    if isinstance(v, int): return "int"
    if isinstance(v, float): return "float"
    if isinstance(v, str): return "str"
    if isinstance(v, list): return "list"
    if isinstance(v, dict): return "dict"
    return type(v).__name__

def schema_ok(tup, expected_tags):
    if len(tup) != N_ARGS:
        return False
    if not expected_tags or len(expected_tags) != N_ARGS:
        return True
    for val, want in zip(tup, expected_tags):
        got = type_tag(val)
        if want == "float" and got in ("int", "float"):
            continue
        if got != want:
            return False
    return True
{PY_MEDIUM_SCALER_LIB}

pub_tests = json.load(open("public_tests.json"))
expected_tags = []
if TESTTYPE == "functional" and pub_tests:
    arg_lines = [ln for ln in str(pub_tests[0]["input"]).splitlines() if ln.strip() != ""]
    expected_tags = [type_tag(pv(ln)) for ln in arg_lines]

def load_artifact(base):
    p = Path(f"{{base}}.pkl" if TESTTYPE == "functional" else f"{{base}}.json")
    if not p.is_file():
        return []
    try:
        return pickle.load(open(p, "rb")) if TESTTYPE == "functional" else json.load(open(p, encoding="utf-8"))
    except Exception:
        return []

medium_raw = load_artifact("medium_cases")[:64]
small_raw = load_artifact("small_inputs")[:120]
boundary_raw = load_artifact("boundary_cases")[:50]
max_raw = load_artifact("max_cases")[:3]

seen = set()
suite = []
meta = []

def push_case(c):
    if TESTTYPE == "functional":
        tup = c if isinstance(c, tuple) else (c,)
        if not schema_ok(tup, expected_tags):
            return
        c = tup
    else:
        if not isinstance(c, str) or not c.strip():
            return
    try:
        raw_repr = repr(c) if TESTTYPE == "functional" else str(c)
    except Exception:
        return
    if raw_repr in seen:
        return
    seen.add(raw_repr)
    idx = len(suite)
    suite.append(c)
    meta.append({{
        "idx": idx,
        "is_max": False,
        "input_bytes": len(raw_repr),
        "input_preview": raw_repr[:1200],
    }})

for c in medium_raw:
    if len(suite) >= 64:
        break
    push_case(c)

if len(suite) < 64:
    try:
        fb = synthesize_fallback_medium_inputs(
            small_raw, boundary_raw, max_raw, pub_tests, expected_tags, 64
        )
        for c in fb:
            if len(suite) >= 64:
                break
            push_case(c)
    except Exception:
        pass

if TESTTYPE == "functional":
    with open("medium_suite.pkl", "wb") as fh:
        pickle.dump(suite, fh)
else:
    with open("medium_suite.json", "w", encoding="utf-8") as fh:
        json.dump(suite, fh)
with open("medium_meta.json", "w", encoding="utf-8") as fh:
    json.dump(meta, fh)
print(json.dumps({{"count": len(suite)}}))
"#
    );

    let builder_path = probe_dir.join("_build_medium_suite.py");
    std::fs::write(&builder_path, build_script)?;
    let resolved_bin = exe::find(python_bin).unwrap_or_else(|| PathBuf::from(python_bin));
    let mut bcmd = exe::tokio_command(&resolved_bin);
    bcmd.arg(&builder_path)
        .current_dir(&probe_dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let bchild = bcmd.spawn().context("spawning medium-N suite builder")?;
    match tokio::time::timeout(Duration::from_secs(8), bchild.wait_with_output()).await {
        Ok(Ok(o)) if o.status.success() => {}
        _ => return Ok(out),
    }

    let meta_raw = match std::fs::read_to_string(probe_dir.join("medium_meta.json")) {
        Ok(s) => s,
        Err(_) => return Ok(out),
    };
    let metas: Vec<ProbeCaseMetaJson> = match serde_json::from_str(&meta_raw) {
        Ok(m) => m,
        Err(_) => return Ok(out),
    };
    if metas.is_empty() {
        return Ok(out);
    }
    out.probed_inputs = metas.len();

    let fn_json = serde_json::to_string(func_name).unwrap_or_else(|_| "\"solve\"".into());
    let per_case_timeout_s = ((tle_ms as f64) / 1000.0).clamp(0.25, 0.75);
    let runner_script = format!(
        r#"import copy, hashlib, io, json, math, pickle, signal, sys, time
from pathlib import Path

sys.setrecursionlimit(200000)
TESTTYPE = {mode_str:?}
FUNC_NAME = {fn_json}
PER_CASE_TIMEOUT_S = {per_case_timeout_s:.3}
SOL_PATH = sys.argv[1]

class _CaseTimeout(Exception):
    pass

HAS_ITIMER = hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")
if HAS_ITIMER:
    def _alarm_handler(_s, _f):
        raise _CaseTimeout()
    signal.signal(signal.SIGALRM, _alarm_handler)

def norm_s(s):
    lines = [ln.rstrip() for ln in str(s).strip().splitlines()]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)

def canonicalize(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        if math.isnan(v):
            return "NaN"
        if math.isinf(v):
            return "Inf" if v > 0 else "-Inf"
        r = round(v, 5)
        return 0.0 if r == 0.0 else r
    if isinstance(v, (list, tuple)):
        return [canonicalize(x) for x in v]
    return v

raw_src = Path(SOL_PATH).read_text(encoding="utf-8", errors="replace")
if TESTTYPE == "functional":
    suite = pickle.load(open("medium_suite.pkl", "rb"))
    preamble = (
        "from typing import *\nfrom collections import *\nfrom itertools import *\n"
        "from functools import *\nfrom heapq import *\nfrom bisect import *\n"
        "import math, sys, re, json\nsys.setrecursionlimit(200000)\n\n"
    )
    ns = {{}}
    exec(compile(preamble + raw_src, SOL_PATH, "exec"), ns)
    fn = getattr(ns["Solution"](), FUNC_NAME) if "Solution" in ns else ns[FUNC_NAME]
else:
    suite = json.load(open("medium_suite.json", encoding="utf-8"))
    code_obj = compile(raw_src, SOL_PATH, "exec")

results = []
t0 = time.monotonic()
for idx, inp in enumerate(suite):
    if time.monotonic() - t0 > 8.5:
        break
    try:
        if HAS_ITIMER:
            signal.setitimer(signal.ITIMER_REAL, PER_CASE_TIMEOUT_S)
        if TESTTYPE == "functional":
            got = fn(*copy.deepcopy(inp))
            out_str = repr(canonicalize(got))
        else:
            raw_bytes = str(inp).encode("utf-8")
            fake_in = io.TextIOWrapper(io.BytesIO(raw_bytes), encoding="utf-8")
            raw_out_buf = io.BytesIO()
            fake_out = io.TextIOWrapper(raw_out_buf, encoding="utf-8")
            old_in, old_out = sys.stdin, sys.stdout
            sys.stdin, sys.stdout = fake_in, fake_out
            try:
                exec(code_obj, {{"__name__": "__main__"}})
            except SystemExit as se:
                if se.code not in (None, 0):
                    raise
            finally:
                try:
                    fake_out.flush()
                except Exception:
                    pass
                sys.stdin, sys.stdout = old_in, old_out
            out_str = norm_s(raw_out_buf.getvalue().decode("utf-8", errors="replace"))
        if HAS_ITIMER:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        h = hashlib.sha256(out_str.encode("utf-8")).hexdigest()[:16]
        results.append([idx, True, out_str[:240], h])
    except Exception:
        if HAS_ITIMER:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        results.append([idx, False, "", ""])

print(json.dumps({{"results": results}}))
"#
    );
    let runner_path = probe_dir.join("_run_medium_cand.py");
    std::fs::write(&runner_path, runner_script)?;

    let mut join_set: JoinSet<(usize, Option<ProbeCandRunJson>)> = JoinSet::new();
    for cand in candidates {
        let sol_file = probe_dir.join(format!("med_cand_{}.py", cand.branch_idx));
        std::fs::write(&sol_file, format!("{}\n", cand.code))?;
        let py_bin = resolved_bin.clone();
        let rpath = runner_path.clone();
        let pdir = probe_dir.clone();
        let bidx = cand.branch_idx;
        join_set.spawn(async move {
            let mut cmd = exe::tokio_command(&py_bin);
            cmd.arg(&rpath)
                .arg(&sol_file)
                .current_dir(&pdir)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true);
            let Ok(child) = cmd.spawn() else {
                return (bidx, None);
            };
            let parsed =
                match tokio::time::timeout(Duration::from_secs(12), child.wait_with_output()).await
                {
                    Ok(Ok(o)) if o.status.success() => {
                        let stdout = String::from_utf8_lossy(&o.stdout);
                        let last = stdout
                            .lines()
                            .rev()
                            .find(|l| !l.trim().is_empty())
                            .unwrap_or("");
                        serde_json::from_str::<ProbeCandRunJson>(last).ok()
                    }
                    _ => None,
                };
            (bidx, parsed)
        });
    }

    let mut per_branch: HashMap<usize, HashMap<usize, (String, String)>> = HashMap::new();
    while let Some(res) = join_set.join_next().await {
        if let Ok((bidx, Some(run))) = res {
            let mut map: HashMap<usize, (String, String)> = HashMap::new();
            for (cidx, ok, out_preview, out_hash) in run.results {
                if ok {
                    map.insert(cidx, (out_preview, out_hash));
                }
            }
            if !map.is_empty() {
                per_branch.insert(bidx, map);
            }
        }
    }

    let mut ordered: Vec<&ProbeCandidate<'_>> = candidates.iter().collect();
    ordered.sort_by_key(|c| (std::cmp::Reverse(c.tle_passed), c.runtime_ms, c.branch_idx));

    let mut best_disagreement: Option<(
        bool,
        usize,
        usize,
        usize,
        DisagreementCase,
        Vec<DisagreementCase>,
    )> = None;
    let mut compared_any_pair = false;

    for i in 0..ordered.len() {
        let Some(map_a) = per_branch.get(&ordered[i].branch_idx) else {
            continue;
        };
        for j in (i + 1)..ordered.len() {
            let Some(map_b) = per_branch.get(&ordered[j].branch_idx) else {
                continue;
            };
            let mut diffs: Vec<DisagreementCase> = Vec::new();
            let mut shared_ok = 0usize;
            for m in &metas {
                if let (Some((out_a, hash_a)), Some((out_b, hash_b))) =
                    (map_a.get(&m.idx), map_b.get(&m.idx))
                {
                    shared_ok += 1;
                    if hash_a != hash_b || out_a != out_b {
                        diffs.push(DisagreementCase {
                            case_idx: m.idx,
                            input_repr: m.input_preview.clone(),
                            output_a: out_a.clone(),
                            output_b: out_b.clone(),
                            input_bytes: m.input_bytes,
                        });
                    }
                }
            }
            if shared_ok > 0 {
                compared_any_pair = true;
            }
            if diffs.is_empty() {
                continue;
            }
            let n_diffs = diffs.len();
            diffs.sort_by_key(|d| (d.input_bytes, d.case_idx));
            let minimal = diffs[0].clone();
            let extra = select_diverse_extra_disagreements(&diffs);
            let both_tle = ordered[i].tle_passed && ordered[j].tle_passed;
            let should_replace = match &best_disagreement {
                None => true,
                Some((prev_both_tle, _, _, _, prev_min, _)) => {
                    (both_tle, std::cmp::Reverse(minimal.input_bytes))
                        > (*prev_both_tle, std::cmp::Reverse(prev_min.input_bytes))
                }
            };
            if should_replace {
                best_disagreement = Some((
                    both_tle,
                    n_diffs,
                    ordered[i].branch_idx,
                    ordered[j].branch_idx,
                    minimal,
                    extra,
                ));
            }
        }
    }

    if let Some((_, n_diffs, a_idx, b_idx, minimal, extra)) = best_disagreement {
        out.disagreement_count = n_diffs;
        out.disagreement = Some((a_idx, b_idx, minimal, extra));
    } else if compared_any_pair {
        out.agreeing_branches = ordered
            .iter()
            .filter(|c| per_branch.contains_key(&c.branch_idx))
            .map(|c| c.branch_idx)
            .collect();
    }

    Ok(out)
}

/// Evaluate cross-branch differential voting with Fix 4B's fallback differential probe whenever
/// `oracle_pairs == 0` (`!oracle_valid`) AND `>= 2` branches pass all public tests.
#[allow(clippy::too_many_arguments)]
async fn resolve_cross_branch_verdict_with_probe(
    python_bin: &str,
    stage0_dir: &Path,
    temp_root: &Path,
    public_tests: &[PublicTestCase],
    is_functional: bool,
    func_name: &str,
    tle_ms: u64,
    all_branches: &mut [BranchInternalResult],
) -> CrossBranchVerdict {
    let vote_inputs: Vec<(usize, &VerificationOutcome, &str)> = all_branches
        .iter()
        .enumerate()
        .map(|(i, b)| (i, &b.best_eval, b.best_code.as_str()))
        .collect();
    let mut verdict = analyze_cross_branch_votes(&vote_inputs);

    let public_passing_count = all_branches
        .iter()
        .filter(|b| b.best_eval.public_all && !b.best_code.trim().is_empty())
        .count();

    if public_passing_count >= 2 && !matches!(verdict, CrossBranchVerdict::Disagreement { .. }) {
        let probe_cands: Vec<ProbeCandidate<'_>> = all_branches
            .iter()
            .enumerate()
            .filter(|(_, b)| b.best_eval.public_all && !b.best_code.trim().is_empty())
            .map(|(i, b)| ProbeCandidate {
                branch_idx: i,
                code: b.best_code.as_str(),
                tle_passed: b.best_eval.tle_passed,
                runtime_ms: b.best_eval.runtime_ms,
            })
            .collect();

        if let Ok(probe) = probe_cross_branch_disagreements(
            python_bin,
            stage0_dir,
            temp_root,
            public_tests,
            is_functional,
            func_name,
            tle_ms,
            &probe_cands,
        )
        .await
        {
            if let Some((branch_a_idx, branch_b_idx, minimal, extra)) = probe.disagreement {
                return CrossBranchVerdict::Disagreement {
                    branch_a_idx,
                    branch_b_idx,
                    minimal,
                    extra,
                };
            }
            if matches!(verdict, CrossBranchVerdict::InsufficientBranches { .. })
                && probe.probed_inputs > 0
            {
                for (idx, sig) in &probe.branch_sigs {
                    if let Some(br) = all_branches.get_mut(*idx) {
                        if br.best_eval.fuzz_sig.is_none() {
                            br.best_eval.fuzz_sig = Some(sig.clone());
                            if let Some(outs) = probe.branch_outputs.get(idx) {
                                br.best_eval.fuzz_count = outs.len();
                                br.best_eval.fuzz_outputs = outs.clone();
                            }
                        }
                    }
                }
                let refreshed: Vec<(usize, &VerificationOutcome, &str)> = all_branches
                    .iter()
                    .enumerate()
                    .map(|(i, b)| (i, &b.best_eval, b.best_code.as_str()))
                    .collect();
                verdict = analyze_cross_branch_votes(&refreshed);
            }
        }
    }

    verdict
}

/// Parse an explicit dual-oracle adjudicator verdict (`VERDICT: BRUTE_A` / `VERDICT: BRUTE_B` /
/// `VERDICT: A` / `VERDICT: B`) by scanning non-thinking lines from bottom to top so the final
/// verdict line wins over any quoted instructions in the analysis body.
fn parse_oracle_adjudicator_verdict(raw_response: &str) -> Option<&'static str> {
    let clean = strip_think_tags(raw_response);
    for raw_line in clean.lines().rev() {
        let up = raw_line
            .trim()
            .trim_matches(|c: char| matches!(c, '*' | '`' | '_' | '>' | '-'))
            .trim()
            .to_ascii_uppercase();
        if let Some(pos) = up.rfind("VERDICT:") {
            let rhs = up[pos + "VERDICT:".len()..]
                .trim()
                .trim_matches(|c: char| matches!(c, '*' | '`' | '_' | '"' | '\'' | '.' | '!'))
                .trim();
            if rhs.starts_with("NEITHER") || rhs.starts_with("BOTH") {
                return None;
            }
            if rhs == "B"
                || rhs.starts_with("BRUTE_B")
                || rhs.starts_with("BRUTE B")
                || rhs.starts_with("ORACLE_B")
                || rhs.starts_with("ORACLE B")
                || rhs.starts_with("CANDIDATE B")
                || rhs.starts_with("CANDIDATE_B")
                || rhs.starts_with("B ")
                || rhs.starts_with("B(")
                || rhs.starts_with("B:")
            {
                return Some("B");
            }
            if rhs == "A"
                || rhs.starts_with("BRUTE_A")
                || rhs.starts_with("BRUTE A")
                || rhs.starts_with("ORACLE_A")
                || rhs.starts_with("ORACLE A")
                || rhs.starts_with("CANDIDATE A")
                || rhs.starts_with("CANDIDATE_A")
                || rhs.starts_with("A ")
                || rhs.starts_with("A(")
                || rhs.starts_with("A:")
            {
                return Some("A");
            }
        }
    }
    None
}

/// Fallback evaluator when an oracle adjudicator returns Python code instead of an explicit
/// `VERDICT:` line: runs the adjudicator's code on `minimal_x_star` inside `cross_dir` and checks
/// whether its output matches `brute_b` (`"B"`) or `brute_a` (`"A"`).
async fn evaluate_adjudicator_code_on_x_star(
    python_bin: &str,
    cross_dir: &Path,
    code: &str,
    is_functional: bool,
    func_name: &str,
) -> Option<&'static str> {
    if code.trim().is_empty() {
        return None;
    }
    let x_path = if is_functional {
        cross_dir.join("minimal_x_star.pkl")
    } else {
        cross_dir.join("minimal_x_star.json")
    };
    if !x_path.is_file() {
        return None;
    }
    let cand_path = cross_dir.join("_adj_oracle_cand.py");
    if std::fs::write(&cand_path, format!("{PY_STAGE0_PREAMBLE}{code}\n")).is_err() {
        return None;
    }
    let mode_str = if is_functional { "functional" } else { "stdin" };
    let fn_json = serde_json::to_string(func_name).unwrap_or_else(|_| "\"solve\"".into());
    let eval_script = format!(
        r#"import copy, io, json, math, pickle, signal, sys, types
from pathlib import Path

TESTTYPE = {mode_str:?}
FUNC_NAME = {fn_json}

class _CaseTimeout(Exception):
    pass

HAS_ITIMER = hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")
if HAS_ITIMER:
    def _alarm_handler(_s, _f):
        raise _CaseTimeout()
    signal.signal(signal.SIGALRM, _alarm_handler)

def eq(a, b):
    if a == b: return True
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return math.isclose(float(a), float(b), rel_tol=1e-5, abs_tol=1e-5)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        return all(eq(x, y) for x, y in zip(a, b))
    return False

def norm_s(s):
    lines = [ln.rstrip() for ln in str(s).strip().splitlines()]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)

src = Path("_adj_oracle_cand.py").read_text(encoding="utf-8", errors="replace")
ns = {{}}
picked = ""
try:
    if HAS_ITIMER:
        signal.setitimer(signal.ITIMER_REAL, 1.5)
    if TESTTYPE == "functional":
        inp, exp_a, exp_b = pickle.load(open("minimal_x_star.pkl", "rb"))
        exec(compile(src, "_adj_oracle_cand.py", "exec"), ns)
        fn = ns.get("brute_b") or ns.get("brute")
        if not callable(fn):
            if "Solution" in ns and hasattr(ns["Solution"](), FUNC_NAME):
                fn = getattr(ns["Solution"](), FUNC_NAME)
            elif callable(ns.get(FUNC_NAME)):
                fn = ns[FUNC_NAME]
        if callable(fn):
            got = fn(*copy.deepcopy(inp))
            ma = eq(got, exp_a)
            mb = eq(got, exp_b)
            if mb and not ma:
                picked = "B"
            elif ma and not mb:
                picked = "A"
    else:
        inp, exp_a, exp_b = json.load(open("minimal_x_star.json", encoding="utf-8"))
        exec(compile(src, "_adj_oracle_cand.py", "exec"), ns)
        fn = ns.get("brute_b") or ns.get("brute")
        if callable(fn):
            got = norm_s(fn(str(inp)))
        else:
            raw_bytes = str(inp).encode("utf-8")
            fake_in = io.TextIOWrapper(io.BytesIO(raw_bytes), encoding="utf-8")
            raw_out_buf = io.BytesIO()
            fake_out = io.TextIOWrapper(raw_out_buf, encoding="utf-8")
            old_in, old_out = sys.stdin, sys.stdout
            sys.stdin, sys.stdout = fake_in, fake_out
            try:
                exec(compile(src, "_adj_oracle_cand.py", "exec"), {{"__name__": "__main__"}})
            except SystemExit:
                pass
            finally:
                try:
                    fake_out.flush()
                except Exception:
                    pass
                sys.stdin, sys.stdout = old_in, old_out
            got = norm_s(raw_out_buf.getvalue().decode("utf-8", errors="replace"))
        ma = (got == norm_s(exp_a))
        mb = (got == norm_s(exp_b))
        if mb and not ma:
            picked = "B"
        elif ma and not mb:
            picked = "A"
except Exception:
    picked = ""
finally:
    if HAS_ITIMER:
        signal.setitimer(signal.ITIMER_REAL, 0.0)

print(json.dumps({{"picked": picked}}))
"#
    );
    let eval_path = cross_dir.join("_eval_adj_x_star.py");
    if std::fs::write(&eval_path, eval_script).is_err() {
        return None;
    }
    let resolved_bin = exe::find(python_bin).unwrap_or_else(|| PathBuf::from(python_bin));
    let mut cmd = exe::tokio_command(&resolved_bin);
    cmd.arg(&eval_path)
        .current_dir(cross_dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let child = cmd.spawn().ok()?;
    let out = tokio::time::timeout(Duration::from_secs(4), child.wait_with_output())
        .await
        .ok()?
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let last = stdout
        .lines()
        .rev()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("");
    let v: Value = serde_json::from_str(last).ok()?;
    match v.get("picked").and_then(Value::as_str) {
        Some("B") => Some("B"),
        Some("A") => Some("A"),
        _ => None,
    }
}

/// Mathematical Disagreement Adjudicator (`--effort high/xhigh`, `max_tokens = 8192`).
/// Invoked in two modes:
/// 1. Fast-branch mode (`oracle_cross_dir == None`): when `oracle_valid == false` and two
///    public-passing branches disagree on a small/boundary/perturbed/max input `x*`. Hand-traces
///    `x*`, proves the true output, identifies the bug, and emits/verifies a corrected `solution.py`.
/// 2. Dual-oracle mode (`oracle_cross_dir == Some(dir)`): when two independent Stage-0 brute-force
///    oracles (`brute_a` vs `brute_b`) pass 100% of public examples yet disagree on `x*`. Hand-traces
///    `x*` against the exact problem specification and sets `rep.picked_side` to `"A"` or `"B"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AdjudicatorMode<'a> {
    /// Standard cross-branch disagreement when no Stage-0 oracle is available.
    CrossBranch,
    /// Dual independent brute-force oracle adjudication (`VERDICT: BRUTE_A` / `VERDICT: BRUTE_B`).
    DualOracle(&'a Path),
    /// Medium-N (`N = 20..250`) disagreement between two branches that both passed public + small-N oracle tests.
    MediumNDiff,
}

#[allow(clippy::too_many_arguments)]
async fn run_mathematical_adjudicator(
    client: &reqwest::Client,
    chat_url: &str,
    cli: &SolveCli,
    system_prompt: &'static str,
    shared_prefix: &str,
    public_tests: &[PublicTestCase],
    is_functional: bool,
    func_name: &str,
    stage0_dir: &Path,
    temp_root: &Path,
    max_valid: bool,
    branch_a: &BranchInternalResult,
    branch_b: &BranchInternalResult,
    minimal: &DisagreementCase,
    extra: &[DisagreementCase],
    budget: Duration,
    semaphore: Option<&Arc<tokio::sync::Semaphore>>,
    mode: AdjudicatorMode<'_>,
) -> Result<(AdjudicatorReport, Option<(String, VerificationOutcome)>)> {
    let t0 = Instant::now();
    let oracle_cross_dir = match mode {
        AdjudicatorMode::DualOracle(dir) => Some(dir),
        _ => None,
    };
    let is_oracle_mode = oracle_cross_dir.is_some();
    let is_medium_mode = matches!(mode, AdjudicatorMode::MediumNDiff);
    let mut rep = AdjudicatorReport {
        ran: true,
        branch_a: branch_a.report.branch_id.clone(),
        branch_b: branch_b.report.branch_id.clone(),
        minimal_input_bytes: minimal.input_bytes,
        minimal_input_preview: truncate_chars(&minimal.input_repr, 200),
        branch_a_output: truncate_chars(&minimal.output_a, 140),
        branch_b_output: truncate_chars(&minimal.output_b, 140),
        ..Default::default()
    };

    let adj_dir = temp_root.join(format!(
        "adjudicator_{}_{}_{}",
        if is_medium_mode { "med" } else { "std" },
        branch_a.report.branch_id,
        branch_b.report.branch_id
    ));
    std::fs::create_dir_all(&adj_dir)?;
    copy_stage0_artifacts(stage0_dir, &adj_dir);

    let extra_block = if extra.is_empty() {
        String::new()
    } else {
        let lines: Vec<String> = extra
            .iter()
            .map(|d| {
                format!(
                    "- input={}: A={} vs B={}",
                    truncate_chars(&d.input_repr, if is_medium_mode { 260 } else { 140 }),
                    truncate_chars(&d.output_a, 80),
                    truncate_chars(&d.output_b, 80)
                )
            })
            .collect();
        format!(
            "\nAdditional {}distinguishing inputs:\n{}\n",
            if is_medium_mode { "medium-N " } else { "small " },
            lines.join("\n")
        )
    };

    let branch_qual = if is_oracle_mode {
        "are independent brute-force reference oracles that BOTH passed 100% of public examples"
    } else if is_medium_mode {
        "passed ALL public tests AND ALL small-N (N <= 8) brute-force oracle pairs"
    } else if branch_a.best_eval.tle_passed && branch_b.best_eval.tle_passed {
        "passed ALL public tests and max-constraint TLE checks"
    } else {
        "passed ALL public tests"
    };
    let mut prompt = if is_oracle_mode {
        format!(
            "{shared_prefix}{FORMAL_SPEC_CHECKLIST}\nMATHEMATICAL DISAGREEMENT ADJUDICATION (DUAL INDEPENDENT ORACLES):\nTwo independent brute-force reference oracles {branch_qual}, but DISAGREE on the smallest distinguishing input `x*` (by byte length):\n\nMINIMAL DISTINGUISHING INPUT x* (case #{}, {} bytes):\n{}\n\n- Candidate A ({}) output on x*: {}\n- Candidate B ({}) output on x*: {}\n{extra_block}\nCandidate A ({}):\n```python\n{}\n```\n\nCandidate B ({}):\n```python\n{}\n```\n\nINSTRUCTIONS:\n1. Carefully hand-trace `x*` (and any additional distinguishing inputs) strictly from the exact formal problem specification step by step — check strict `<` vs `<=`, negative values, 0-vs-1 indexing, off-by-one boundaries, tie-breaking, and modulo rules — to PROVE the exact true mathematical output of `x*`.\n2. Identify the exact specification misreading in the wrong oracle.\n3. End your response with an exact verdict line:\n   - `VERDICT: BRUTE_A` if Candidate A (`{}`) is mathematically faithful to the specification, OR\n   - `VERDICT: BRUTE_B` if Candidate B (`{}`) is mathematically faithful to the specification.",
            minimal.case_idx,
            minimal.input_bytes,
            truncate_chars(&minimal.input_repr, 360),
            branch_a.report.branch_id,
            truncate_chars(&minimal.output_a, 200),
            branch_b.report.branch_id,
            truncate_chars(&minimal.output_b, 200),
            branch_a.report.branch_id,
            truncate_chars(&branch_a.best_code, 3800),
            branch_b.report.branch_id,
            truncate_chars(&branch_b.best_code, 3800),
            branch_a.report.branch_id,
            branch_b.report.branch_id,
        )
    } else if is_medium_mode {
        format!(
            "{shared_prefix}{FORMAL_SPEC_CHECKLIST}\nMATHEMATICAL DISAGREEMENT ADJUDICATION (MEDIUM-N DIFFERENTIAL COUNTEREXAMPLE):\nTwo independent candidate solutions {branch_qual}, yet DISAGREE on the minimal medium-N (`N = 20..250`) input `x*`!\n\nMINIMAL MEDIUM-N DISTINGUISHING INPUT x* (case #{}, {} bytes):\n{}\n\n- Candidate A ({}) output on x*: {}\n- Candidate B ({}) output on x*: {}\n{extra_block}\nCandidate A ({}):\n```python\n{}\n```\n\nCandidate B ({}):\n```python\n{}\n```\n\nINSTRUCTIONS:\n1. Both candidates passed every small-N (`N <= 8`) oracle case, so the divergence is a LARGE-N / LARGE-MAGNITUDE defect! Audit BOTH candidates specifically for:\n   (a) missing/misplaced modulo (`10^9+7` / `998244353`), comparing post-modulo values instead of true values, or negative modulo;\n   (b) integer overflow, float precision loss, or fixed bit-width / horizon truncation;\n   (c) faulty greedy choice, premature pruning, or incomplete DP state/transition that holds for `N <= 8` but fails on `N >= 20`;\n   (d) boundary off-by-one, tie-breaking, or duplicate handling at medium/large scale.\n2. Prove mathematically which candidate violates the formal specification on `x*` (or whether BOTH contain flaws).\n3. Output ONLY a single complete, provably optimal, corrected ```python ... ``` solution passing all public tests, small-N oracle pairs, `x*`, and max constraints under {:.1}s.",
            minimal.case_idx,
            minimal.input_bytes,
            truncate_chars(&minimal.input_repr, 1200),
            branch_a.report.branch_id,
            truncate_chars(&minimal.output_a, 200),
            branch_b.report.branch_id,
            truncate_chars(&minimal.output_b, 200),
            branch_a.report.branch_id,
            truncate_chars(&branch_a.best_code, 3800),
            branch_b.report.branch_id,
            truncate_chars(&branch_b.best_code, 3800),
            (cli.tle_ms as f64) / 1000.0
        )
    } else {
        format!(
            "{shared_prefix}{FORMAL_SPEC_CHECKLIST}\nMATHEMATICAL DISAGREEMENT ADJUDICATION:\nTwo candidate solutions {branch_qual}, but DISAGREE on the smallest distinguishing input `x*` (by byte length):\n\nMINIMAL DISTINGUISHING INPUT x* (case #{}, {} bytes):\n{}\n\n- Candidate A ({}) output on x*: {}\n- Candidate B ({}) output on x*: {}\n{extra_block}\nCandidate A ({}):\n```python\n{}\n```\n\nCandidate B ({}):\n```python\n{}\n```\n\nINSTRUCTIONS:\n1. Carefully hand-trace `x*` strictly from the formal problem specification step by step to PROVE the exact true mathematical output of `x*`.\n2. Identify the exact bug in the wrong candidate (or in BOTH candidates if both contain flaws).\n3. Output ONLY a single complete, provably optimal, corrected ```python ... ``` solution passing `x*`, all boundary cases, and max constraints under {:.1}s.",
            minimal.case_idx,
            minimal.input_bytes,
            truncate_chars(&minimal.input_repr, 360),
            branch_a.report.branch_id,
            truncate_chars(&minimal.output_a, 200),
            branch_b.report.branch_id,
            truncate_chars(&minimal.output_b, 200),
            branch_a.report.branch_id,
            truncate_chars(&branch_a.best_code, 3800),
            branch_b.report.branch_id,
            truncate_chars(&branch_b.best_code, 3800),
            (cli.tle_ms as f64) / 1000.0
        )
    };

    let sys_msg = if is_oracle_mode {
        "You are a formal competitive programming specification referee adjudicating two independent brute-force reference oracles. Hand-trace `x*` strictly from the problem statement and end with `VERDICT: BRUTE_A` or `VERDICT: BRUTE_B`."
    } else {
        system_prompt
    };
    let max_attempts = if is_oracle_mode { 1 } else { 2 };
    let min_attempt_budget = if is_oracle_mode {
        Duration::from_secs(12)
    } else {
        Duration::from_secs(35)
    };

    let mut best_cand: Option<(String, VerificationOutcome)> = None;
    for attempt in 0..max_attempts {
        let elapsed = t0.elapsed();
        if elapsed + min_attempt_budget >= budget {
            break;
        }
        let call_timeout = budget.saturating_sub(elapsed).min(Duration::from_secs(175));
        let res = stream_chat_completion(
            client,
            ChatRequestOpts {
                url: chat_url,
                api_key: &cli.api_key,
                model: &cli.model,
                messages: vec![
                    json!({"role": "system", "content": sys_msg}),
                    json!({"role": "user", "content": prompt}),
                ],
                temperature: if attempt == 0 { 0.0 } else { 0.15 },
                max_tokens: if is_oracle_mode { 4096 } else { 8192 },
                reasoning_effort: cli.escalate_effort.as_str(),
                max_thinking_tokens: Some(if attempt == 0 { 1400 } else { 1000 }),
                timeout: call_timeout,
            },
            None,
            semaphore,
        )
        .await;

        if res.api_called {
            rep.api_calls += 1;
            rep.prompt_tokens += res.prompt_tokens;
            rep.completion_tokens += res.completion_tokens;
            rep.reasoning_tokens += res.reasoning_tokens;
        }

        if let Some(cross_dir) = oracle_cross_dir {
            let mut picked = parse_oracle_adjudicator_verdict(&res.content);
            if picked.is_none() {
                let code = extract_code_block(&res.content);
                if !code.trim().is_empty() {
                    picked = evaluate_adjudicator_code_on_x_star(
                        &cli.python_bin,
                        cross_dir,
                        &code,
                        is_functional,
                        func_name,
                    )
                    .await;
                }
            }
            if let Some(side) = picked {
                rep.picked_side = side.to_string();
                rep.resolved = true;
                rep.improved = side == "B";
            }
            break;
        }

        let code = extract_code_block(&res.content);
        if code.trim().is_empty() {
            break;
        }
        let verify_with_oracle = is_medium_mode;
        let ev = if is_functional {
            verify_functional_candidate(
                &cli.python_bin,
                &adj_dir,
                &code,
                func_name,
                verify_with_oracle,
                max_valid,
                cli.tle_ms,
                cli.verify_cmd.as_deref(),
            )
            .await
        } else {
            verify_stdin_candidate(
                &cli.python_bin,
                &adj_dir,
                &code,
                public_tests,
                verify_with_oracle,
                cli.tle_ms,
                cli.verify_cmd.as_deref(),
            )
            .await
        };

        let is_better = match &best_cand {
            None => true,
            Some((bc, bev)) => {
                candidate_rank_key(&ev, &code, 0) > candidate_rank_key(bev, bc, 0)
            }
        };
        if is_better {
            best_cand = Some((code.clone(), ev.clone()));
        }

        let adj_passed = if verify_with_oracle {
            ev.verified_all
        } else {
            ev.public_all && ev.tle_passed && ev.verify_cmd_passed && ev.fuzz_crashes == 0
        };
        if adj_passed {
            rep.resolved = true;
            rep.improved = true;
            break;
        }

        prompt = format!(
            "{shared_prefix}{FORMAL_SPEC_CHECKLIST}\nYour adjudicated solution failed local verification:\n{}\n\nPrevious adjudicated code:\n```python\n{}\n```\n\nFix the exact failure while preserving the proved correct behavior on x* ({}) and output ONLY the complete corrected ```python ... ``` solution.",
            truncate_chars(&ev.feedback, 1200),
            truncate_chars(&code, 4200),
            truncate_chars(&minimal.input_repr, 200),
        );
    }

    rep.wall_ms = t0.elapsed().as_millis() as u64;
    Ok((rep, best_cand))
}

/// Outcome of the Dual Independent Oracle Cross-Check & Poisoning Guard (v2.4).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DualOracleCrossCheckOutcome {
    pub checked: bool,
    pub oracle_dual_verified: bool,
    pub replaced_with_brute_b: bool,
    pub brute_b_discarded: bool,
    pub compared_cases: usize,
    pub disagreement_count: usize,
    pub n_oracle_pairs: usize,
    pub minimal_disagreement: Option<DisagreementCase>,
    pub adjudicator_verdict: String,
    pub api_calls: usize,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: u64,
    pub wall_ms: u64,
    pub note: Option<String>,
}

#[derive(Debug, Default, Clone, Deserialize)]
struct DualOracleLocalCheckJson {
    pub_all: bool,
    pub_ok: usize,
    pub_total: usize,
    compared: usize,
    #[serde(default)]
    skipped_slow: usize,
    #[serde(default)]
    b_errors: usize,
    #[serde(default)]
    prev_pairs: usize,
    #[serde(default)]
    disagreements: Vec<DisagreementCase>,
    #[serde(default)]
    syntax_err: String,
    #[serde(default)]
    pub_err: String,
}

/// Dual Independent Oracle Cross-Check & Poisoning Guard (v2.4):
/// 1. Independently synthesizes `brute_b()` from ONLY the raw problem statement + public examples
///    (NEVER showing `brute_a`).
/// 2. Validates `brute_b()` against 100% of public examples in an isolated subprocess (if it fails
///    or crashes, discards `brute_b` and keeps `brute_a` unchanged — zero regression!).
/// 3. Runs `brute_b()` against the existing Stage-0 `oracle_cases` / `small_inputs` with tight
///    `0.35s` `SIGALRM` per-case timeout and compares `brute_b(x)` vs `brute_a(x)`:
///    - 100% agreement -> certifies `oracle_dual_verified = true`.
///    - Any disagreement on a valid input `x*` -> extracts smallest `x*` + up to 2 diverse
///      disagreements and invokes `run_mathematical_adjudicator(...)` comparing `brute_a` vs
///      `brute_b` against the exact problem specification.
///    - If Adjudicator picks `brute_b` -> replaces `oracle_mod.py` and rebuilds
///      `oracle_cases.{pkl,json}` using `brute_b`'s ground truth!
///    - If Adjudicator picks `brute_a` -> keeps `brute_a` (now adjudicated & verified).
#[allow(clippy::too_many_arguments)]
pub async fn cross_check_dual_oracles(
    client: &reqwest::Client,
    chat_url: &str,
    cli: &SolveCli,
    shared_prefix: &str,
    raw_problem_text: &str,
    public_tests: &[PublicTestCase],
    is_functional: bool,
    func_name: &str,
    stage0_dir: &Path,
    temp_root: &Path,
    budget: Duration,
    semaphore: Option<&Arc<tokio::sync::Semaphore>>,
) -> Result<DualOracleCrossCheckOutcome> {
    let t0 = Instant::now();
    let mut out = DualOracleCrossCheckOutcome::default();

    if public_tests.is_empty() || budget < Duration::from_secs(15) {
        out.wall_ms = t0.elapsed().as_millis() as u64;
        return Ok(out);
    }

    let oracle_a_path = stage0_dir.join("oracle_mod.py");
    let oracle_cases_file = if is_functional {
        "oracle_cases.pkl"
    } else {
        "oracle_cases.json"
    };
    if !oracle_a_path.is_file() || !stage0_dir.join(oracle_cases_file).is_file() {
        out.note = Some("missing_stage0_oracle_artifacts".into());
        out.wall_ms = t0.elapsed().as_millis() as u64;
        return Ok(out);
    }

    // 1. Synthesize an independent, paradigm-diverse `brute_b` using ONLY raw problem + public examples.
    let prompt_b = build_second_independent_oracle_prompt(
        raw_problem_text,
        public_tests,
        is_functional,
        func_name,
    );
    let call_timeout = budget.min(Duration::from_secs(75)).max(Duration::from_secs(15));
    let res_b = stream_chat_completion(
        client,
        ChatRequestOpts {
            url: chat_url,
            api_key: &cli.api_key,
            model: &cli.model,
            messages: vec![
                json!({"role": "system", "content": ORACLE_B_SYSTEM_PROMPT}),
                json!({"role": "user", "content": prompt_b}),
            ],
            temperature: 0.25,
            max_tokens: 4096,
            reasoning_effort: cli.escalate_effort.as_str(),
            max_thinking_tokens: Some(900),
            timeout: call_timeout,
        },
        None,
        semaphore,
    )
    .await;

    if res_b.api_called {
        out.api_calls += 1;
        out.prompt_tokens += res_b.prompt_tokens;
        out.completion_tokens += res_b.completion_tokens;
        out.reasoning_tokens += res_b.reasoning_tokens;
    }

    out.checked = true;
    let brute_b_code = extract_code_block(&res_b.content);
    if brute_b_code.trim().is_empty() {
        out.brute_b_discarded = true;
        out.note = Some(
            res_b
                .error
                .unwrap_or_else(|| "empty_brute_b_code_discarded".into()),
        );
        out.wall_ms = t0.elapsed().as_millis() as u64;
        return Ok(out);
    }

    // 2. Run `brute_b` in an isolated subprocess: verify 100% public tests + compare against `brute_a`
    //    over Stage-0 `oracle_cases` / `small_inputs` with tight 0.35s `SIGALRM` per-case timeout.
    static DUAL_SEQ: AtomicUsize = AtomicUsize::new(0);
    let seq = DUAL_SEQ.fetch_add(1, Ordering::Relaxed);
    let cross_dir = temp_root.join(format!("dual_oracle_check_{seq}"));
    std::fs::create_dir_all(&cross_dir)?;
    copy_stage0_artifacts(stage0_dir, &cross_dir);
    let _ = std::fs::copy(&oracle_a_path, cross_dir.join("oracle_mod.py"));
    std::fs::write(
        cross_dir.join("public_tests.json"),
        serde_json::to_string(public_tests).unwrap_or_else(|_| "[]".into()),
    )?;
    std::fs::write(
        cross_dir.join("oracle_b_mod.py"),
        format!("{PY_STAGE0_PREAMBLE}{brute_b_code}\n"),
    )?;

    let mode_str = if is_functional { "functional" } else { "stdin" };
    let compare_script = format!(
        r#"import ast, copy, json, math, pickle, signal, sys, time, traceback, types
from pathlib import Path

sys.setrecursionlimit(200000)
TESTTYPE = {mode_str:?}

class _CaseTimeout(Exception):
    pass

HAS_ITIMER = hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")
if HAS_ITIMER:
    def _alarm_handler(_signum, _frame):
        raise _CaseTimeout()
    signal.signal(signal.SIGALRM, _alarm_handler)

def pv(s):
    s = s.strip()
    try: return json.loads(s)
    except Exception:
        try: return ast.literal_eval(s)
        except Exception: return s

def eq(a, b):
    if a == b: return True
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return math.isclose(float(a), float(b), rel_tol=1e-5, abs_tol=1e-5)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        return all(eq(x, y) for x, y in zip(a, b))
    return False

def norm_s(s):
    lines = [ln.rstrip() for ln in str(s).strip().splitlines()]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)

def load_module_with_salvage(path, mod_name):
    src = Path(path).read_text(encoding="utf-8", errors="replace")
    mod = types.ModuleType(mod_name)
    syntax_err = ""
    try:
        exec(compile(src, path, "exec"), mod.__dict__)
        return mod, syntax_err
    except SyntaxError as e:
        syntax_err = f"SyntaxError line {{e.lineno}}: {{e.msg}}"[:220]
    except Exception as e:
        syntax_err = f"ImportError: {{type(e).__name__}}: {{e}}"[:220]
        return mod, syntax_err
    lines = src.splitlines()
    for cut in range(len(lines) - 1, 0, -1):
        prefix = "\n".join(lines[:cut])
        try:
            ast.parse(prefix)
            exec(compile(prefix, path, "exec"), mod.__dict__)
            break
        except SyntaxError:
            continue
        except Exception as e:
            syntax_err = f"{{syntax_err}}; salvage exec: {{type(e).__name__}}: {{e}}"[:220]
            break
    return mod, syntax_err

pub_tests = json.load(open("public_tests.json", encoding="utf-8"))
if TESTTYPE == "functional":
    pairs = pickle.load(open("oracle_cases.pkl", "rb")) if Path("oracle_cases.pkl").is_file() else []
else:
    pairs = json.load(open("oracle_cases.json", encoding="utf-8")) if Path("oracle_cases.json").is_file() else []

bmod, syntax_err = load_module_with_salvage("oracle_b_mod.py", "oracle_b_mod")
fn_b = getattr(bmod, "brute_b", None)
if not callable(fn_b):
    fn_b = getattr(bmod, "brute", None)

pub_ok = 0
pub_diffs = []
t_pub = time.monotonic()
if not callable(fn_b):
    pub_diffs.append("missing brute_b() function")
else:
    for idx, t in enumerate(pub_tests):
        if time.monotonic() - t_pub > 3.5:
            pub_diffs.append(f"public test {{idx}}: brute_b TIMEOUT (>3.5s)")
            break
        try:
            if HAS_ITIMER:
                signal.setitimer(signal.ITIMER_REAL, 0.75)
            if TESTTYPE == "functional":
                arg_lines = [ln for ln in str(t["input"]).splitlines() if ln.strip() != ""]
                args = tuple(pv(ln) for ln in arg_lines)
                exp = pv(str(t["output"]))
                got = fn_b(*copy.deepcopy(args))
                ok = eq(got, exp)
            else:
                got = norm_s(fn_b(str(t["input"])))
                exp = norm_s(str(t["output"]))
                ok = (got == exp)
            if HAS_ITIMER:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
            if ok:
                pub_ok += 1
            else:
                pub_diffs.append(f"public test {{idx}}: expected={{exp!r}} got={{got!r}}"[:220])
        except _CaseTimeout:
            if HAS_ITIMER:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
            pub_diffs.append(f"public test {{idx}}: brute_b per-case TIMEOUT")
        except Exception as e:
            if HAS_ITIMER:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
            tb = traceback.format_exc(limit=2)
            pub_diffs.append(f"public test {{idx}} EXCEPTION ({{type(e).__name__}}: {{e}}): {{tb[-140:]}}"[:240])

pub_all = (pub_ok == len(pub_tests) and len(pub_tests) > 0)
compared = 0
skipped_slow = 0
b_errors = 0
raw_diffs = []

if pub_all and pairs:
    t_cmp = time.monotonic()
    for idx, (inp, exp_a) in enumerate(pairs[:350]):
        if time.monotonic() - t_cmp > 7.5:
            break
        try:
            if HAS_ITIMER:
                signal.setitimer(signal.ITIMER_REAL, 0.35)
            if TESTTYPE == "functional":
                got_b = fn_b(*copy.deepcopy(inp))
                same = eq(got_b, exp_a)
                inp_repr = repr(inp)
                out_a_s = repr(exp_a)
                out_b_s = repr(got_b)
            else:
                got_b = norm_s(fn_b(str(inp)))
                exp_a_n = norm_s(exp_a)
                same = (got_b == exp_a_n)
                inp_repr = str(inp)
                out_a_s = exp_a_n
                out_b_s = got_b
            if HAS_ITIMER:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
            compared += 1
            if not same:
                raw_diffs.append((
                    len(inp_repr),
                    idx,
                    {{
                        "case_idx": idx,
                        "input_repr": inp_repr[:360],
                        "output_a": out_a_s[:200],
                        "output_b": out_b_s[:200],
                        "input_bytes": len(inp_repr),
                    }},
                    inp,
                    exp_a if TESTTYPE == "functional" else out_a_s,
                    got_b,
                ))
        except _CaseTimeout:
            if HAS_ITIMER:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
            skipped_slow += 1
            continue
        except Exception:
            if HAS_ITIMER:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
            b_errors += 1
            continue

raw_diffs.sort(key=lambda item: (item[0], item[1]))
if raw_diffs:
    _, _, _, min_inp, min_a, min_b = raw_diffs[0]
    if TESTTYPE == "functional":
        with open("minimal_x_star.pkl", "wb") as fh:
            pickle.dump((min_inp, min_a, min_b), fh)
    else:
        with open("minimal_x_star.json", "w", encoding="utf-8") as fh:
            json.dump([str(min_inp), str(min_a), str(min_b)], fh)

print(json.dumps({{
    "pub_all": pub_all,
    "pub_ok": pub_ok,
    "pub_total": len(pub_tests),
    "compared": compared,
    "skipped_slow": skipped_slow,
    "b_errors": b_errors,
    "prev_pairs": len(pairs),
    "disagreements": [item[2] for item in raw_diffs[:32]],
    "syntax_err": syntax_err,
    "pub_err": "\n".join(pub_diffs[:3]),
}}))
"#
    );

    let cmp_path = cross_dir.join("_dual_oracle_crosscheck.py");
    std::fs::write(&cmp_path, compare_script)?;
    let resolved_bin = exe::find(&cli.python_bin).unwrap_or_else(|| PathBuf::from(&cli.python_bin));
    let mut cmd = exe::tokio_command(&resolved_bin);
    cmd.arg(&cmp_path)
        .current_dir(&cross_dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let child = cmd
        .spawn()
        .context("spawning dual-oracle cross-check subprocess")?;
    let local: DualOracleLocalCheckJson =
        match tokio::time::timeout(Duration::from_secs(14), child.wait_with_output()).await {
            Ok(Ok(proc_out)) if proc_out.status.success() => {
                let stdout = String::from_utf8_lossy(&proc_out.stdout);
                let last_line = stdout
                    .lines()
                    .rev()
                    .find(|l| !l.trim().is_empty())
                    .unwrap_or("");
                match serde_json::from_str::<DualOracleLocalCheckJson>(last_line) {
                    Ok(parsed) => parsed,
                    Err(e) => {
                        out.brute_b_discarded = true;
                        out.note = Some(format!("dual_oracle_json_parse_error: {e}"));
                        out.wall_ms = t0.elapsed().as_millis() as u64;
                        return Ok(out);
                    }
                }
            }
            Ok(Ok(proc_out)) => {
                let stderr = String::from_utf8_lossy(&proc_out.stderr);
                out.brute_b_discarded = true;
                out.note = Some(format!(
                    "dual_oracle_subprocess_failed: {}",
                    tail_chars(stderr.trim(), 200)
                ));
                out.wall_ms = t0.elapsed().as_millis() as u64;
                return Ok(out);
            }
            Ok(Err(e)) => {
                out.brute_b_discarded = true;
                out.note = Some(format!("dual_oracle_wait_error: {e}"));
                out.wall_ms = t0.elapsed().as_millis() as u64;
                return Ok(out);
            }
            Err(_) => {
                out.brute_b_discarded = true;
                out.note = Some("dual_oracle_subprocess_timeout(14s)".into());
                out.wall_ms = t0.elapsed().as_millis() as u64;
                return Ok(out);
            }
        };

    out.n_oracle_pairs = local.prev_pairs;
    out.compared_cases = local.compared;

    // Gate 1: `brute_b` MUST pass 100% of public examples, otherwise discard with zero regression.
    if !local.pub_all {
        let err_detail = [local.syntax_err, local.pub_err]
            .into_iter()
            .filter(|s| !s.trim().is_empty())
            .collect::<Vec<_>>()
            .join("; ");
        out.brute_b_discarded = true;
        out.note = Some(format!(
            "brute_b_failed_public({}/{}; {})",
            local.pub_ok, local.pub_total, err_detail
        ));
        out.wall_ms = t0.elapsed().as_millis() as u64;
        return Ok(out);
    }

    // Gate 2: discard `brute_b` if it crashed/timed out on too many valid inputs without running cleanly.
    if local.compared == 0
        || (local.disagreements.is_empty()
            && local.b_errors > 0
            && local.b_errors * 4 > local.compared)
    {
        out.brute_b_discarded = true;
        out.note = Some(format!(
            "brute_b_unreliable(compared={}, errors={}, skipped={})",
            local.compared, local.b_errors, local.skipped_slow
        ));
        out.wall_ms = t0.elapsed().as_millis() as u64;
        return Ok(out);
    }

    // Case A: 100% agreement across all tested inputs -> high-confidence dual-verified oracle!
    if local.disagreements.is_empty() {
        out.oracle_dual_verified = true;
        out.disagreement_count = 0;
        out.note = Some(format!(
            "dual_oracle_agreed({}/{})",
            local.compared, local.prev_pairs
        ));
        out.wall_ms = t0.elapsed().as_millis() as u64;
        return Ok(out);
    }

    // Case B: `brute_a` and `brute_b` disagree on >= 1 valid input `x*` -> invoke Mathematical Adjudicator!
    let mut diffs = local.disagreements;
    diffs.sort_by_key(|d| (d.input_bytes, d.case_idx));
    out.disagreement_count = diffs.len();
    let minimal = diffs[0].clone();
    let extra = select_diverse_extra_disagreements(&diffs);
    out.minimal_disagreement = Some(minimal.clone());

    let raw_a_src = std::fs::read_to_string(&oracle_a_path).unwrap_or_default();
    let brute_a_clean = raw_a_src
        .strip_prefix(PY_STAGE0_PREAMBLE)
        .unwrap_or(&raw_a_src)
        .trim()
        .to_string();

    let branch_a = BranchInternalResult {
        report: BranchReport {
            branch_idx: 0,
            branch_id: "oracle_brute_a".into(),
            label: "Stage-0 Oracle A (brute_a)".into(),
            public_passed: public_tests.len(),
            public_total: public_tests.len(),
            public_all: true,
            ..Default::default()
        },
        best_code: brute_a_clean,
        best_eval: VerificationOutcome {
            public_passed: public_tests.len(),
            public_total: public_tests.len(),
            public_all: true,
            ..Default::default()
        },
        first_oracle_mismatch_code: None,
    };
    let branch_b = BranchInternalResult {
        report: BranchReport {
            branch_idx: 1,
            branch_id: "oracle_brute_b".into(),
            label: "Independent Oracle B (brute_b)".into(),
            public_passed: public_tests.len(),
            public_total: public_tests.len(),
            public_all: true,
            ..Default::default()
        },
        best_code: brute_b_code.clone(),
        best_eval: VerificationOutcome {
            public_passed: public_tests.len(),
            public_total: public_tests.len(),
            public_all: true,
            ..Default::default()
        },
        first_oracle_mismatch_code: None,
    };

    let adj_budget = budget.saturating_sub(t0.elapsed());
    if adj_budget < Duration::from_secs(14) {
        out.adjudicator_verdict = "budget_exhausted".into();
        out.note = Some("dual_oracle_adjudicator_skipped_budget".into());
        out.wall_ms = t0.elapsed().as_millis() as u64;
        return Ok(out);
    }

    let (adj_rep, _adj_cand) = run_mathematical_adjudicator(
        client,
        chat_url,
        cli,
        ORACLE_B_SYSTEM_PROMPT,
        shared_prefix,
        public_tests,
        is_functional,
        func_name,
        stage0_dir,
        temp_root,
        false,
        &branch_a,
        &branch_b,
        &minimal,
        &extra,
        adj_budget,
        semaphore,
        AdjudicatorMode::DualOracle(&cross_dir),
    )
    .await?;

    out.api_calls += adj_rep.api_calls;
    out.prompt_tokens += adj_rep.prompt_tokens;
    out.completion_tokens += adj_rep.completion_tokens;
    out.reasoning_tokens += adj_rep.reasoning_tokens;

    match adj_rep.picked_side.as_str() {
        "B" => {
            // Adjudicator confirmed `brute_a` was poisoned and picked `brute_b`!
            // Back up original Stage-0 oracle files before rebuilding `oracle_cases.{pkl,json}` with `brute_b`.
            let backup_mod = std::fs::read(&oracle_a_path).ok();
            let cases_path = stage0_dir.join(oracle_cases_file);
            let backup_cases = std::fs::read(&cases_path).ok();

            let replacement_src = format!(
                "{PY_STAGE0_PREAMBLE}{brute_b_code}\n\nif not callable(globals().get(\"brute\")) and callable(globals().get(\"brute_b\")):\n    brute = brute_b\n"
            );
            std::fs::write(&oracle_a_path, &replacement_src)?;

            let (new_pairs, pair_err) =
                build_oracle_pairs(&cli.python_bin, stage0_dir, is_functional).await;
            let min_needed = local.prev_pairs.min(15).max(1);
            if new_pairs >= min_needed {
                out.oracle_dual_verified = true;
                out.replaced_with_brute_b = true;
                out.n_oracle_pairs = new_pairs;
                out.adjudicator_verdict = "brute_b".into();
                out.note = Some(format!(
                    "oracle_a_poisoned_replaced_with_brute_b(pairs={new_pairs}, diffs={})",
                    out.disagreement_count
                ));
            } else {
                // Roll back atomically if `brute_b` failed to produce enough oracle pairs.
                if let Some(orig) = backup_mod {
                    let _ = std::fs::write(&oracle_a_path, orig);
                }
                if let Some(orig_cases) = backup_cases {
                    let _ = std::fs::write(&cases_path, orig_cases);
                }
                out.adjudicator_verdict = "brute_b_rebuild_failed".into();
                out.note = Some(format!(
                    "brute_b_rebuild_insufficient(new_pairs={new_pairs}, min={min_needed}, err={pair_err:?})"
                ));
            }
        }
        "A" => {
            out.oracle_dual_verified = true;
            out.replaced_with_brute_b = false;
            out.adjudicator_verdict = "brute_a".into();
            out.note = Some(format!(
                "oracle_a_confirmed_by_adjudicator(diffs={})",
                out.disagreement_count
            ));
        }
        _ => {
            out.oracle_dual_verified = false;
            out.replaced_with_brute_b = false;
            out.adjudicator_verdict = "unresolved".into();
            out.note = Some(format!(
                "dual_oracle_adjudicator_unresolved(diffs={})",
                out.disagreement_count
            ));
        }
    }

    out.wall_ms = t0.elapsed().as_millis() as u64;
    Ok(out)
}

/// Build a Counterexample-Guided Paradigm Switch block from Wave 1's exact minimal failing
/// oracle counterexamples (or public/TLE diagnostics) to inject into ALL Wave 2 Hard branches.
fn build_wave2_paradigm_switch_hint(
    branches: &[BranchInternalResult],
    chosen_idx: usize,
) -> Option<String> {
    let primary_fb = branches
        .get(chosen_idx)
        .map(|b| b.best_eval.feedback.trim())
        .filter(|s| !s.is_empty() && *s != "no_attempt");

    let best_fb = primary_fb
        .filter(|s| s.contains("Smallest failing counterexamples") || s.contains("MAX-CONSTRAINT"))
        .or_else(|| {
            branches
                .iter()
                .map(|b| b.best_eval.feedback.trim())
                .find(|s| s.contains("Smallest failing counterexamples"))
        })
        .or_else(|| {
            branches
                .iter()
                .map(|b| b.best_eval.feedback.trim())
                .find(|s| s.contains("MAX-CONSTRAINT"))
        })
        .or(primary_fb)
        .or_else(|| {
            branches
                .iter()
                .map(|b| b.best_eval.feedback.trim())
                .find(|s| !s.is_empty() && *s != "no_attempt")
        })?;

    Some(format!(
        "COUNTEREXAMPLE-GUIDED PARADIGM SWITCH (Wave-1 FAILED):\n{}\nWave-1's approach FAILED these exact minimal counterexamples — diagnose WHY mathematically, abandon that flawed assumption, and derive the exact optimal invariant from scratch before coding!",
        truncate_chars(best_fb, 1250)
    ))
}

fn select_best_branch_idx(
    branches: &[BranchInternalResult],
    forced_branch_idx: Option<usize>,
) -> usize {
    if let Some(target_b_idx) = forced_branch_idx {
        if let Some(pos) = branches
            .iter()
            .position(|b| b.report.branch_idx == target_b_idx)
        {
            return pos;
        }
    }
    let mut sig_counts: HashMap<String, usize> = HashMap::new();
    for br in branches {
        if br.best_eval.verified_all {
            if let Some(sig) = &br.best_eval.fuzz_sig {
                *sig_counts.entry(sig.clone()).or_insert(0) += 1;
            }
        }
    }
    branches
        .iter()
        .enumerate()
        .max_by_key(|(_, br)| {
            let votes = br
                .best_eval
                .fuzz_sig
                .as_deref()
                .and_then(|s| sig_counts.get(s).copied())
                .unwrap_or(0);
            candidate_rank_key(&br.best_eval, &br.best_code, votes)
        })
        .map(|(idx, _)| idx)
        .unwrap_or(0)
}

/// Audit a suspect Stage 0 brute-force oracle when multiple independent public-passing
/// Wave-1 branches unanimously disagree with it on the exact same smallest counterexample `x*`.
/// Returns `(oracle_is_buggy, api_calls, prompt_tokens, completion_tokens, reasoning_tokens, wall_ms)`.
#[allow(clippy::too_many_arguments)]
async fn run_oracle_consensus_audit(
    client: &reqwest::Client,
    chat_url: &str,
    cli: &SolveCli,
    shared_prefix: &str,
    input_repr: &str,
    consensus_got: &str,
    oracle_exp: &str,
    agreeing_count: usize,
    budget: Duration,
    semaphore: Option<&Arc<tokio::sync::Semaphore>>,
) -> (bool, usize, u64, u64, u64, u64) {
    let t0 = Instant::now();
    let prompt = format!(
        "{shared_prefix}{FORMAL_SPEC_CHECKLIST}\nORACLE SANITY AUDIT:\n{agreeing_count} independent solutions that passed 100% of public tests UNANIMOUSLY output `{}` on the small/boundary input:\n  x* = {}\nwhile the auto-generated Stage 0 brute-force oracle output `{}`.\n\nCarefully hand-trace `x*` strictly from the formal problem specification (checking degenerate boundary semantics, initial/zero-op moves, indexing, and constraints).\n- If the {agreeing_count} branches' output (`{}`) is mathematically RIGHT and the oracle (`{}`) has a bug, end your response with exact line: `VERDICT: CONSENSUS`\n- If the oracle (`{}`) is mathematically RIGHT and the branches share a bug, end your response with exact line: `VERDICT: ORACLE`",
        truncate_chars(consensus_got, 180),
        truncate_chars(input_repr, 360),
        truncate_chars(oracle_exp, 180),
        truncate_chars(consensus_got, 180),
        truncate_chars(oracle_exp, 180),
        truncate_chars(oracle_exp, 180),
    );
    let res = stream_chat_completion(
        client,
        ChatRequestOpts {
            url: chat_url,
            api_key: &cli.api_key,
            model: &cli.model,
            messages: vec![
                json!({"role": "system", "content": "You are a formal competitive programming specification referee. Hand-trace the exact boundary case and end with `VERDICT: CONSENSUS` or `VERDICT: ORACLE`."}),
                json!({"role": "user", "content": prompt}),
            ],
            temperature: 0.0,
            max_tokens: 2048,
            reasoning_effort: cli.escalate_effort.as_str(),
            max_thinking_tokens: Some(900),
            timeout: budget.min(Duration::from_secs(90)),
        },
        None,
        semaphore,
    )
    .await;

    let clean = strip_think_tags(&res.content).to_ascii_uppercase();
    let oracle_is_buggy = clean.contains("VERDICT: CONSENSUS") && !clean.contains("VERDICT: ORACLE");
    (
        oracle_is_buggy,
        usize::from(res.api_called),
        res.prompt_tokens,
        res.completion_tokens,
        res.reasoning_tokens,
        t0.elapsed().as_millis() as u64,
    )
}

/// Run the full native Rust parallel solver v2 and return the complete telemetry report.
pub async fn execute_solve(cli: &SolveCli) -> Result<SolveReport> {
    let t_start = Instant::now();
    if let Ok(mut g) = SERVED_MODELS.lock() {
        g.clear();
    }
    let problem_text = std::fs::read_to_string(&cli.problem)
        .with_context(|| format!("reading problem file {}", cli.problem.display()))?;
    let starter_code = match &cli.starter_code {
        Some(p) => Some(
            std::fs::read_to_string(p)
                .with_context(|| format!("reading starter code {}", p.display()))?,
        ),
        None => None,
    };

    let public_tests: Vec<PublicTestCase> = match &cli.public_tests {
        Some(p) => {
            let raw = std::fs::read_to_string(p)
                .with_context(|| format!("reading public tests {}", p.display()))?;
            serde_json::from_str(&raw)
                .with_context(|| format!("parsing public tests JSON {}", p.display()))?
        }
        None => Vec::new(),
    };

    if public_tests.is_empty() && cli.verify_cmd.is_none() {
        bail!("solve requires at least one of --public-tests or --verify-cmd");
    }

    let is_functional = match cli.test_type {
        TestMode::Functional => true,
        TestMode::Stdin => false,
        TestMode::Auto => {
            cli.func_name.as_deref().is_some_and(|s| !s.trim().is_empty())
                || public_tests.iter().any(|t| {
                    t.testtype
                        .as_deref()
                        .is_some_and(|tt| tt.eq_ignore_ascii_case("functional"))
                })
        }
    };
    let func_name = cli.func_name.clone().unwrap_or_default();
    if is_functional && func_name.trim().is_empty() {
        bail!("functional test mode requires --func-name <METHOD_NAME>");
    }

    let chat_url = resolve_chat_url(&cli.base_url);
    let http_cap_secs = cli
        .escalate_timeout_secs
        .max(cli.timeout_secs)
        .max(200)
        + 60;
    let client = build_http_client(false, Duration::from_secs(http_cap_secs))?;
    let semaphore: Option<Arc<tokio::sync::Semaphore>> = if cli.max_concurrency > 0 {
        Some(Arc::new(tokio::sync::Semaphore::new(cli.max_concurrency)))
    } else {
        None
    };

    let system_prompt = if cli.lean {
        SOLVER_SYSTEM_PROMPT_LEAN
    } else {
        SOLVER_SYSTEM_PROMPT_STANDARD
    };
    let shared_prefix = build_shared_problem_prefix(
        &problem_text,
        starter_code.as_deref(),
        is_functional,
        Some(&func_name),
        cli.lean,
    );

    let temp_root = tempfile::Builder::new()
        .prefix("hanzo_gen_solve_")
        .tempdir()
        .context("creating isolated solver temp directory")?;
    let stage0_dir = temp_root.path().join("stage0");
    std::fs::create_dir_all(&stage0_dir)?;
    std::fs::write(
        stage0_dir.join("public_tests.json"),
        serde_json::to_string(&public_tests)?,
    )?;

    // Overall wall-clock safety deadline so `hanzo-gen solve` ALWAYS exits cleanly and writes outputs.
    let direct_high_effort = matches!(cli.effort, SolveEffort::High | SolveEffort::XHigh);
    let total_wall_cap = Duration::from_secs(if cli.adaptive_escalate {
        cli.escalate_timeout_secs.max(cli.timeout_secs + 120)
    } else if direct_high_effort {
        cli.timeout_secs.max(30)
    } else {
        cli.timeout_secs + 150
    });

    // ---- STAGE 0: Decoupled Stress+Boundary Generator (`gen_cases.py`) + 3-Attempt Oracle (`oracle.py`) ----
    let oracle_requested = cli.oracle && !public_tests.is_empty();
    let mut stage0_report = if oracle_requested {
        let stage0_budget = Duration::from_secs(145)
            .min(total_wall_cap / 3)
            .max(Duration::from_secs(45));
        run_stage0_decoupled(
            &client,
            &chat_url,
            &cli.api_key,
            &cli.model,
            &cli.python_bin,
            &stage0_dir,
            &shared_prefix,
            &public_tests,
            is_functional,
            &func_name,
            cli.escalate_effort,
            stage0_budget,
            semaphore.as_ref(),
        )
        .await
    } else {
        OracleStageReport {
            enabled: false,
            pub_total: public_tests.len(),
            ..Default::default()
        }
    };

    let mut oracle_valid = stage0_report.oracle_valid;
    let max_valid = stage0_report.max_valid;

    // ---- STAGE 1 / WAVE 1: K-Way Parallel Branching (fast `--effort low`, or direct high-effort on Hard) ----
    let w1_strategies = if direct_high_effort && !cli.adaptive_escalate {
        wave2_hard_branch_strategies(cli.parallel)
    } else {
        default_branch_strategies(cli.parallel)
    };
    let k_branches = w1_strategies.len();
    let w1_max_rounds = cli.max_rounds.max(1);
    let w1_budget = if direct_high_effort && !cli.adaptive_escalate {
        let s2_reserve = if cli.stage2 {
            Duration::from_secs(125).min(total_wall_cap / 3)
        } else {
            Duration::ZERO
        };
        total_wall_cap
            .saturating_sub(t_start.elapsed())
            .saturating_sub(s2_reserve)
            .max(Duration::from_secs(15))
    } else if cli.adaptive_escalate && total_wall_cap >= Duration::from_secs(360) {
        Duration::from_secs(cli.timeout_secs.min(145).max(10))
    } else {
        Duration::from_secs(cli.timeout_secs.max(10))
    };

    let w1_cfg = if direct_high_effort {
        WaveConfig {
            strategies: w1_strategies,
            branch_idx_offset: 0,
            max_rounds: w1_max_rounds,
            effort_r1: cli.effort,
            effort_r2: cli.effort,
            effort_r3: cli.effort,
            max_tokens_r1: 8192,
            max_tokens_r2: 8192,
            max_tokens_r3: 8192,
            think_r1_override: Some(1400),
            think_r2: 1000,
            think_r3: 900,
            budget: w1_budget,
            call_cap_r1: Duration::from_secs(165),
            call_cap_repair: Duration::from_secs(140),
            include_formal_checklist: true,
            wave_hint: None,
            seed_repair: None,
            round1_first: true,
        }
    } else {
        WaveConfig {
            strategies: w1_strategies,
            branch_idx_offset: 0,
            max_rounds: w1_max_rounds,
            effort_r1: cli.effort,
            effort_r2: SolveEffort::Low,
            effort_r3: SolveEffort::Medium,
            max_tokens_r1: 2200,
            max_tokens_r2: 2400,
            max_tokens_r3: 2800,
            think_r1_override: None,
            think_r2: 360,
            think_r3: 480,
            budget: w1_budget,
            call_cap_r1: Duration::from_secs(115),
            call_cap_repair: Duration::from_secs(105),
            include_formal_checklist: false,
            wave_hint: None,
            seed_repair: None,
            round1_first: false,
        }
    };

    let w1 = run_branch_wave(
        &client,
        &chat_url,
        cli,
        system_prompt,
        &shared_prefix,
        &public_tests,
        is_functional,
        &func_name,
        &stage0_dir,
        temp_root.path(),
        oracle_requested,
        oracle_valid,
        stage0_report.n_oracle_pairs,
        max_valid,
        w1_cfg,
        semaphore.as_ref(),
    )
    .await?;

    let mut all_branches: Vec<BranchInternalResult> = w1.branches;
    let mut early_cancelled = w1.winner_snapshot.early_cancelled;
    let mut consensus_won = w1.winner_snapshot.consensus_won;
    let mut medium_diff_checked = w1.winner_snapshot.medium_diff_checked;
    let mut medium_diff_cases = w1.winner_snapshot.medium_diff_cases;
    let mut medium_diff_agreed = w1.winner_snapshot.medium_diff_agreed;
    let mut medium_diff_disagreements = usize::from(w1.winner_snapshot.medium_diff_disagreed);
    let mut medium_diff_checked_branch_count = w1.winner_snapshot.medium_diff_branch_count;
    let mut medium_diff_unresolved = false;
    let mut medium_diff_hint: Option<String> = None;
    let mut chosen_idx = select_best_branch_idx(&all_branches, w1.winner_snapshot.branch_idx);
    let mut chosen_code = all_branches[chosen_idx].best_code.clone();
    let mut chosen_ev = all_branches[chosen_idx].best_eval.clone();
    let mut winning_branch = all_branches[chosen_idx].report.branch_id.clone();
    let mut winning_round = if w1.winner_snapshot.winning_round > 0 {
        w1.winner_snapshot.winning_round
    } else {
        all_branches[chosen_idx].report.rounds_done.max(1)
    };

    // ---- Stage 1.5 (v2.4/v2.5): Dual Independent Oracle Cross-Check & Poisoning Guard ----
    // Gated strictly so it runs ONLY after >= 1 branch passes all public tests (v2.5):
    // never burn 2 high-effort oracle verification calls while 0 branches even pass public samples!
    let (w2_preview_escalate, _) = should_escalate_to_wave2(
        cli.adaptive_escalate,
        oracle_requested,
        oracle_valid,
        k_branches,
        &chosen_ev,
        consensus_won,
        false,
    );
    let any_branch_passed_public = all_branches
        .iter()
        .any(|b| b.best_eval.public_all && !b.best_code.trim().is_empty());
    let any_pub_oracle_disagreement = all_branches.iter().any(|b| {
        b.report.saw_oracle_mismatch
            || (b.best_eval.public_all
                && b.best_eval.oracle_valid
                && !b.best_eval.oracle_all
                && !b.best_code.trim().is_empty())
    });
    let (run_dual_check, _dual_reason) = should_trigger_dual_oracle_crosscheck(
        oracle_valid,
        &chosen_ev,
        w2_preview_escalate,
        any_pub_oracle_disagreement,
    );
    if run_dual_check && (any_branch_passed_public || any_pub_oracle_disagreement) {
        let dual_rem = total_wall_cap
            .saturating_sub(t_start.elapsed())
            .min(Duration::from_secs(140));
        if dual_rem >= Duration::from_secs(20) {
            if let Ok(dual_out) = cross_check_dual_oracles(
                &client,
                &chat_url,
                cli,
                &shared_prefix,
                &problem_text,
                &public_tests,
                is_functional,
                &func_name,
                &stage0_dir,
                temp_root.path(),
                dual_rem,
                semaphore.as_ref(),
            )
            .await
            {
                stage0_report.api_calls += dual_out.api_calls;
                stage0_report.prompt_tokens += dual_out.prompt_tokens;
                stage0_report.completion_tokens += dual_out.completion_tokens;
                stage0_report.reasoning_tokens += dual_out.reasoning_tokens;
                stage0_report.wall_ms += dual_out.wall_ms;
                stage0_report.oracle_dual_checked = dual_out.checked;
                stage0_report.oracle_dual_verified = dual_out.oracle_dual_verified;
                stage0_report.oracle_dual_replaced = dual_out.replaced_with_brute_b;
                stage0_report.oracle_dual_disagreements = dual_out.disagreement_count;
                if dual_out.replaced_with_brute_b {
                    stage0_report.n_oracle_pairs = dual_out.n_oracle_pairs;
                    // `brute_a` was poisoned and replaced by adjudicated `brute_b`:
                    // refresh all Wave-1 branch workspaces with the rebuilt `oracle_cases.{pkl,json}`
                    // and re-verify both `best_code` and any pre-repair `first_oracle_mismatch_code`
                    // so poisoned branches lose `verified_all` and clean branches immediately recover.
                    early_cancelled = false;
                    medium_diff_agreed = false;
                    medium_diff_checked_branch_count = 0;
                    for br in &mut all_branches {
                        let b_dir = temp_root.path().join(&br.report.branch_id);
                        copy_stage0_artifacts(&stage0_dir, &b_dir);
                        let mut candidates_to_check: Vec<String> = Vec::new();
                        if !br.best_code.trim().is_empty() {
                            candidates_to_check.push(br.best_code.clone());
                        }
                        if let Some(ref pre) = br.first_oracle_mismatch_code {
                            if !pre.trim().is_empty() && pre != &br.best_code {
                                candidates_to_check.push(pre.clone());
                            }
                        }
                        let mut best_recheck: Option<(String, VerificationOutcome)> = None;
                        for cand_code in candidates_to_check {
                            let rev = if is_functional {
                                verify_functional_candidate(
                                    &cli.python_bin,
                                    &b_dir,
                                    &cand_code,
                                    &func_name,
                                    oracle_valid,
                                    max_valid,
                                    cli.tle_ms,
                                    cli.verify_cmd.as_deref(),
                                )
                                .await
                            } else {
                                verify_stdin_candidate(
                                    &cli.python_bin,
                                    &b_dir,
                                    &cand_code,
                                    &public_tests,
                                    oracle_valid,
                                    cli.tle_ms,
                                    cli.verify_cmd.as_deref(),
                                )
                                .await
                            };
                            let better = match &best_recheck {
                                None => true,
                                Some((bc, bev)) => {
                                    candidate_rank_key(&rev, &cand_code, 0)
                                        > candidate_rank_key(bev, bc, 0)
                                }
                            };
                            if better {
                                best_recheck = Some((cand_code, rev));
                            }
                        }
                        if let Some((new_code, new_ev)) = best_recheck {
                            br.report.oracle_passed = new_ev.oracle_passed;
                            br.report.oracle_total = new_ev.oracle_total;
                            br.report.oracle_all = new_ev.oracle_all;
                            br.report.tle_passed = new_ev.tle_passed;
                            br.report.max_wall_ms = new_ev.max_wall_ms;
                            br.report.verified_all = new_ev.verified_all;
                            br.report.last_feedback = truncate_chars(&new_ev.feedback, 220);
                            br.best_code = new_code;
                            br.best_eval = new_ev;
                        }
                    }
                    chosen_idx = select_best_branch_idx(&all_branches, None);
                    chosen_code = all_branches[chosen_idx].best_code.clone();
                    chosen_ev = all_branches[chosen_idx].best_eval.clone();
                    winning_branch = all_branches[chosen_idx].report.branch_id.clone();
                    winning_round = all_branches[chosen_idx].report.rounds_done.max(1);
                }
            }
        }
    }

    // ---- Oracle Poison-Pill Guard: Unanimous Multi-Branch Veto Audit ----
    // If Stage 0 oracle failed 100% of Wave-1 branches yet >= 3 (or 2/2) independent public-passing
    // branches unanimously disagree with the oracle on the exact same smallest counterexample `x*`,
    // audit `x*` against the formal spec so a buggy oracle NEVER poisons Wave 2 / Stage 2!
    if oracle_valid && !chosen_ev.verified_all && !stage0_report.oracle_dual_replaced {
        let audit_inputs: Vec<(&VerificationOutcome, &str)> = all_branches
            .iter()
            .map(|b| (&b.best_eval, b.best_code.as_str()))
            .collect();
        if let Some((ref x_inp, ref cons_got, ref or_exp, agree_n)) =
            detect_suspect_oracle_consensus(&audit_inputs)
        {
            let audit_rem = total_wall_cap.saturating_sub(t_start.elapsed());
            if audit_rem >= Duration::from_secs(45) {
                let (oracle_is_buggy, a_calls, a_pt, a_ct, a_rt, a_ms) =
                    run_oracle_consensus_audit(
                        &client,
                        &chat_url,
                        cli,
                        &shared_prefix,
                        x_inp,
                        cons_got,
                        or_exp,
                        agree_n,
                        audit_rem,
                        semaphore.as_ref(),
                    )
                    .await;
                stage0_report.api_calls += a_calls;
                stage0_report.prompt_tokens += a_pt;
                stage0_report.completion_tokens += a_ct;
                stage0_report.reasoning_tokens += a_rt;
                stage0_report.wall_ms += a_ms;
                if oracle_is_buggy {
                    oracle_valid = false;
                    stage0_report.oracle_valid = false;
                    stage0_report.error = Some(match stage0_report.error.take() {
                        Some(prev) if !prev.is_empty() => {
                            format!("{prev}; oracle_vetoed_by_consensus_audit")
                        }
                        _ => "oracle_vetoed_by_consensus_audit".into(),
                    });
                    // Re-verify public-passing Wave-1 branches cleanly WITHOUT the poisoned oracle
                    // so we obtain exact 200-case fuzz signatures + max-constraint TLE verification!
                    for br in &mut all_branches {
                        if br.best_eval.public_all && !br.best_code.trim().is_empty() {
                            let b_dir = temp_root.path().join(&br.report.branch_id);
                            let rev = if is_functional {
                                verify_functional_candidate(
                                    &cli.python_bin,
                                    &b_dir,
                                    &br.best_code,
                                    &func_name,
                                    false,
                                    max_valid,
                                    cli.tle_ms,
                                    cli.verify_cmd.as_deref(),
                                )
                                .await
                            } else {
                                verify_stdin_candidate(
                                    &cli.python_bin,
                                    &b_dir,
                                    &br.best_code,
                                    &public_tests,
                                    false,
                                    cli.tle_ms,
                                    cli.verify_cmd.as_deref(),
                                )
                                .await
                            };
                            br.report.oracle_passed = 0;
                            br.report.oracle_total = 0;
                            br.report.oracle_all = rev.oracle_all;
                            br.report.tle_passed = rev.tle_passed;
                            br.report.max_wall_ms = rev.max_wall_ms;
                            br.report.verified_all = rev.verified_all;
                            br.report.last_feedback = truncate_chars(&rev.feedback, 220);
                            br.best_eval = rev;
                        }
                    }
                    chosen_idx = select_best_branch_idx(&all_branches, None);
                    chosen_code = all_branches[chosen_idx].best_code.clone();
                    chosen_ev = all_branches[chosen_idx].best_eval.clone();
                    winning_branch = all_branches[chosen_idx].report.branch_id.clone();
                    winning_round = all_branches[chosen_idx].report.rounds_done.max(1);
                }
            }
        }
    }

    // ---- Post-Wave-1 Cross-Branch Differential Voting, Fallback Probe & Adjudicator ----
    let mut adjudicator_report = AdjudicatorReport::default();

    // ---- Stage 1.7 (v2.5): Post-Wave-1 Medium-N Cross-Branch Differential Verification ----
    // When `oracle_valid && oracle_pairs > 0` and >= 2 independent branches passed ALL public +
    // small-N oracle tests, verify them on 64 medium-N (`N = 20..250`) inputs.
    // - 100% agreement -> high-confidence consensus PASS (0 extra LLM calls!).
    // - Disagreement -> DO NOT early-cancel! Feed minimal medium-N counterexample `x*` into
    //   the Adjudicator (or Wave 2 targeted repair) to catch modulo/overflow/greedy/off-by-one bugs!
    if oracle_valid && stage0_report.n_oracle_pairs > 0 {
        let oracle_passing_cands: Vec<ProbeCandidate<'_>> = all_branches
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                b.best_eval.public_all
                    && b.best_eval.oracle_all
                    && !b.best_code.trim().is_empty()
            })
            .map(|(i, b)| ProbeCandidate {
                branch_idx: i,
                code: b.best_code.as_str(),
                tle_passed: b.best_eval.tle_passed,
                runtime_ms: b.best_eval.runtime_ms,
            })
            .collect();

        let already_certified_same_set = medium_diff_agreed
            && medium_diff_disagreements == 0
            && oracle_passing_cands.len() == medium_diff_checked_branch_count;

        if oracle_passing_cands.len() >= 2 && !already_certified_same_set {
            if let Ok(med) = probe_medium_n_disagreements(
                &cli.python_bin,
                &stage0_dir,
                temp_root.path(),
                &public_tests,
                is_functional,
                &func_name,
                cli.tle_ms,
                &oracle_passing_cands,
            )
            .await
            {
                if med.probed_inputs > 0 {
                    medium_diff_checked = true;
                    medium_diff_cases = medium_diff_cases.max(med.probed_inputs);
                    medium_diff_checked_branch_count = oracle_passing_cands.len();
                }
                if let Some((a_idx, b_idx, minimal, extra)) = med.disagreement {
                    early_cancelled = false;
                    medium_diff_agreed = false;
                    medium_diff_disagreements = med.disagreement_count.max(1);
                    medium_diff_hint = Some(format!(
                        "MEDIUM-N DIFFERENTIAL DISAGREEMENT ({} vs {} BOTH passed all public + small-N oracle pairs, yet DISAGREED on medium-N input x*):\nx* = {}\n- {} output: {}\n- {} output: {}\nAudit for modulo, integer overflow, faulty greedy/DP transition, or off-by-one boundary at large N!",
                        all_branches[a_idx].report.branch_id,
                        all_branches[b_idx].report.branch_id,
                        truncate_chars(&minimal.input_repr, 600),
                        all_branches[a_idx].report.branch_id,
                        truncate_chars(&minimal.output_a, 140),
                        all_branches[b_idx].report.branch_id,
                        truncate_chars(&minimal.output_b, 140),
                    ));
                    let adj_budget = total_wall_cap
                        .saturating_sub(t_start.elapsed())
                        .min(Duration::from_secs(210));
                    if adj_budget >= Duration::from_secs(30) {
                        let (adj_rep, adj_cand) = run_mathematical_adjudicator(
                            &client,
                            &chat_url,
                            cli,
                            system_prompt,
                            &shared_prefix,
                            &public_tests,
                            is_functional,
                            &func_name,
                            &stage0_dir,
                            temp_root.path(),
                            max_valid,
                            &all_branches[a_idx],
                            &all_branches[b_idx],
                            &minimal,
                            &extra,
                            adj_budget,
                            semaphore.as_ref(),
                            AdjudicatorMode::MediumNDiff,
                        )
                        .await?;
                        adjudicator_report = adj_rep;
                        if adjudicator_report.resolved {
                            if let Some((adj_code, adj_ev)) = adj_cand {
                                let adj_label = format!(
                                    "adjudicator_med({}v{})",
                                    all_branches[a_idx].report.branch_id,
                                    all_branches[b_idx].report.branch_id
                                );
                                chosen_code = adj_code.clone();
                                chosen_ev = adj_ev.clone();
                                winning_branch = adj_label.clone();
                                winning_round = 1;
                                // Register adjudicated candidate with 0 branch tokens (usage is
                                // already honestly tracked in `adjudicator_report`).
                                let adj_idx = all_branches.len();
                                all_branches.push(BranchInternalResult {
                                    report: BranchReport {
                                        branch_idx: adj_idx,
                                        branch_id: adj_label,
                                        label: "Medium-N Adjudicated Candidate".into(),
                                        rounds_done: 1,
                                        repair_improved: true,
                                        public_passed: adj_ev.public_passed,
                                        public_total: adj_ev.public_total,
                                        public_all: adj_ev.public_all,
                                        oracle_passed: adj_ev.oracle_passed,
                                        oracle_total: adj_ev.oracle_total,
                                        oracle_all: adj_ev.oracle_all,
                                        tle_passed: adj_ev.tle_passed,
                                        max_wall_ms: adj_ev.max_wall_ms,
                                        verified_all: adj_ev.verified_all,
                                        last_feedback: truncate_chars(&adj_ev.feedback, 220),
                                        ..Default::default()
                                    },
                                    best_code: adj_code,
                                    best_eval: adj_ev,
                                    first_oracle_mismatch_code: None,
                                });
                                chosen_idx = adj_idx;
                                medium_diff_unresolved = false;
                            }
                        } else {
                            medium_diff_unresolved = true;
                        }
                    } else {
                        medium_diff_unresolved = true;
                    }
                } else if med.probed_inputs > 0 && med.agreeing_branches.len() >= 2 {
                    medium_diff_agreed = true;
                    medium_diff_disagreements = 0;
                    let best_agree = med
                        .agreeing_branches
                        .iter()
                        .copied()
                        .max_by_key(|&i| {
                            candidate_rank_key(
                                &all_branches[i].best_eval,
                                &all_branches[i].best_code,
                                1,
                            )
                        })
                        .unwrap_or(chosen_idx);
                    chosen_idx = best_agree;
                    chosen_code = all_branches[best_agree].best_code.clone();
                    chosen_ev = all_branches[best_agree].best_eval.clone();
                    winning_branch = all_branches[best_agree].report.branch_id.clone();
                    winning_round = all_branches[best_agree].report.rounds_done.max(1);
                }
            }
        }
    }

    if !oracle_valid && k_branches > 1 && (oracle_requested || !early_cancelled) {
        let w1_verdict = resolve_cross_branch_verdict_with_probe(
            &cli.python_bin,
            &stage0_dir,
            temp_root.path(),
            &public_tests,
            is_functional,
            &func_name,
            cli.tle_ms,
            &mut all_branches,
        )
        .await;
        match w1_verdict {
            CrossBranchVerdict::UnanimousConsensus { winner_idx, .. } => {
                consensus_won = true;
                chosen_idx = winner_idx;
                chosen_code = all_branches[winner_idx].best_code.clone();
                chosen_ev = all_branches[winner_idx].best_eval.clone();
                winning_branch = all_branches[winner_idx].report.branch_id.clone();
                winning_round = all_branches[winner_idx].report.rounds_done.max(1);
            }
            CrossBranchVerdict::Disagreement {
                branch_a_idx,
                branch_b_idx,
                minimal,
                extra,
            } => {
                let adj_budget = total_wall_cap
                    .saturating_sub(t_start.elapsed())
                    .min(Duration::from_secs(220));
                if adj_budget >= Duration::from_secs(50) {
                    let (adj_rep, adj_cand) = run_mathematical_adjudicator(
                        &client,
                        &chat_url,
                        cli,
                        system_prompt,
                        &shared_prefix,
                        &public_tests,
                        is_functional,
                        &func_name,
                        &stage0_dir,
                        temp_root.path(),
                        max_valid,
                        &all_branches[branch_a_idx],
                        &all_branches[branch_b_idx],
                        &minimal,
                        &extra,
                        adj_budget,
                        semaphore.as_ref(),
                        AdjudicatorMode::CrossBranch,
                    )
                    .await?;
                    adjudicator_report = adj_rep;
                    if adjudicator_report.resolved {
                        if let Some((adj_code, adj_ev)) = adj_cand {
                            // Consensus-gated resolution: only short-circuit Wave 2 if the adjudicated
                            // solution CONFIRMS an existing Wave-1 branch (true 2-way consensus).
                            // If it invents an unconfirmed 3rd algorithm and we have ample budget for
                            // Wave 2, keep it as `chosen_code` and let Wave 2 verify/challenge it!
                            let confirms_existing = adj_ev.fuzz_sig.as_deref().is_some_and(|sig| {
                                all_branches.iter().any(|b| {
                                    b.best_eval.public_all
                                        && b.best_eval.tle_passed
                                        && b.best_eval.fuzz_sig.as_deref() == Some(sig)
                                })
                            });
                            let rem_after_adj = total_wall_cap.saturating_sub(t_start.elapsed());
                            let adj_label = format!(
                                "adjudicator({}v{})",
                                all_branches[branch_a_idx].report.branch_id,
                                all_branches[branch_b_idx].report.branch_id
                            );
                            chosen_code = adj_code.clone();
                            chosen_ev = adj_ev.clone();
                            winning_branch = adj_label.clone();
                            winning_round = 1;
                            if !confirms_existing
                                && cli.adaptive_escalate
                                && rem_after_adj >= Duration::from_secs(145)
                            {
                                adjudicator_report.resolved = false;
                                // Register adjudicated candidate with 0 branch tokens (its usage is
                                // already honestly tracked in `adjudicator_report`) so its `fuzz_sig`
                                // participates in post-Wave-2 cross-branch consensus voting!
                                let adj_idx = all_branches.len();
                                all_branches.push(BranchInternalResult {
                                    report: BranchReport {
                                        branch_idx: adj_idx,
                                        branch_id: adj_label,
                                        label: "Adjudicator Synthesized Candidate".into(),
                                        rounds_done: 1,
                                        repair_improved: true,
                                        public_passed: adj_ev.public_passed,
                                        public_total: adj_ev.public_total,
                                        public_all: adj_ev.public_all,
                                        oracle_passed: adj_ev.oracle_passed,
                                        oracle_total: adj_ev.oracle_total,
                                        oracle_all: adj_ev.oracle_all,
                                        tle_passed: adj_ev.tle_passed,
                                        max_wall_ms: adj_ev.max_wall_ms,
                                        verified_all: adj_ev.verified_all,
                                        last_feedback: truncate_chars(&adj_ev.feedback, 220),
                                        ..Default::default()
                                    },
                                    best_code: adj_code,
                                    best_eval: adj_ev,
                                    first_oracle_mismatch_code: None,
                                });
                                chosen_idx = adj_idx;
                            }
                        }
                    }
                }
            }
            CrossBranchVerdict::InsufficientBranches { .. } => {}
        }
    }

    // ---- WAVE 2: Adaptive Deep `--effort high/xhigh` Escalation (ONLY if Wave 1 has NO verified winner!) ----
    let mut wave2_report = Wave2Report::default();
    let (mut escalate, mut escalate_reason) = should_escalate_to_wave2(
        cli.adaptive_escalate,
        oracle_requested,
        oracle_valid,
        k_branches,
        &chosen_ev,
        consensus_won,
        adjudicator_report.resolved,
    );
    if cli.adaptive_escalate && medium_diff_unresolved {
        escalate = true;
        escalate_reason = "wave1_medium_n_disagreement_unresolved";
    }
    wave2_report.trigger_reason = escalate_reason.into();

    if escalate {
        let s2_reserve = if cli.stage2 {
            Duration::from_secs(125).min(total_wall_cap / 3)
        } else {
            Duration::ZERO
        };
        let w2_rem = total_wall_cap
            .saturating_sub(t_start.elapsed())
            .saturating_sub(s2_reserve);
        let w2_budget = w2_rem.min(Duration::from_secs(300));
        if w2_budget >= Duration::from_secs(50) {
        wave2_report.escalated = true;
        let w1_hint = medium_diff_hint
            .clone()
            .or_else(|| build_wave2_paradigm_switch_hint(&all_branches, chosen_idx));
        let seed_repair = if !chosen_code.trim().is_empty()
            && !chosen_ev.feedback.trim().is_empty()
            && chosen_ev.feedback != "no_attempt"
        {
            let rich_fb = format!(
                "{}\nWave-1's approach FAILED these exact minimal counterexamples — diagnose WHY mathematically, abandon that flawed assumption, and derive the exact optimal invariant!",
                chosen_ev.feedback
            );
            Some((chosen_code.clone(), rich_fb))
        } else {
            None
        };

        let mut w2_strategies = wave2_hard_branch_strategies(cli.parallel);
        // When surgical repair handoff is active, prioritize `branch_h` FIRST so it immediately
        // acquires permit #1 instead of starving at the tail of the concurrency queue!
        if seed_repair.is_some() {
            if let Some(pos) = w2_strategies.iter().position(|s| s.id == "branch_h") {
                let bh = w2_strategies.remove(pos);
                w2_strategies.insert(0, bh);
            }
        }
        let w2_offset = all_branches.len();
        let w2 = run_branch_wave(
            &client,
            &chat_url,
            cli,
            system_prompt,
            &shared_prefix,
            &public_tests,
            is_functional,
            &func_name,
            &stage0_dir,
            temp_root.path(),
            oracle_requested,
            oracle_valid,
            stage0_report.n_oracle_pairs,
            max_valid,
            WaveConfig {
                strategies: w2_strategies,
                branch_idx_offset: w2_offset,
                max_rounds: 3, // R1 initial + 2 targeted counterexample repair rounds
                effort_r1: cli.escalate_effort,
                effort_r2: cli.escalate_effort,
                effort_r3: cli.escalate_effort,
                max_tokens_r1: 8192,
                max_tokens_r2: 8192,
                max_tokens_r3: 8192,
                think_r1_override: Some(1400),
                think_r2: 1000,
                think_r3: 900,
                budget: w2_budget,
                call_cap_r1: Duration::from_secs(165),
                call_cap_repair: Duration::from_secs(140),
                include_formal_checklist: true,
                wave_hint: w1_hint,
                seed_repair,
                round1_first: true,
            },
            semaphore.as_ref(),
        )
        .await?;

        wave2_report.wall_ms = w2.wall_ms;
        wave2_report.early_cancelled = w2.winner_snapshot.early_cancelled;
        wave2_report.api_calls = w2.branches.iter().map(|b| b.report.api_calls).sum();
        wave2_report.prompt_tokens = w2.branches.iter().map(|b| b.report.prompt_tokens).sum();
        wave2_report.completion_tokens =
            w2.branches.iter().map(|b| b.report.completion_tokens).sum();
        wave2_report.reasoning_tokens = w2.branches.iter().map(|b| b.report.reasoning_tokens).sum();

        let prev_rank = candidate_rank_key(&chosen_ev, &chosen_code, 0);
        all_branches.extend(w2.branches);

        // If Wave 2 found an oracle-verified early-cancel winner, take it immediately!
        if let Some(w2_win_bidx) = w2.winner_snapshot.branch_idx {
            if let Some(pos) = all_branches
                .iter()
                .position(|b| b.report.branch_idx == w2_win_bidx)
            {
                chosen_idx = pos;
                chosen_code = all_branches[pos].best_code.clone();
                chosen_ev = all_branches[pos].best_eval.clone();
                winning_branch = all_branches[pos].report.branch_id.clone();
                winning_round = w2.winner_snapshot.winning_round.max(1);
                early_cancelled = early_cancelled || w2.winner_snapshot.early_cancelled;
                wave2_report.improved = true;
                wave2_report.verified_all = chosen_ev.verified_all;
            }
        } else if !oracle_valid && k_branches > 1 && (oracle_requested || !early_cancelled) {
            // Pool ALL Wave 1 + Wave 2 branches for cross-branch differential voting + fallback probe!
            let w2_verdict = resolve_cross_branch_verdict_with_probe(
                &cli.python_bin,
                &stage0_dir,
                temp_root.path(),
                &public_tests,
                is_functional,
                &func_name,
                cli.tle_ms,
                &mut all_branches,
            )
            .await;
            match w2_verdict {
                CrossBranchVerdict::UnanimousConsensus { winner_idx, .. } => {
                    consensus_won = true;
                    wave2_report.consensus_won = true;
                    chosen_idx = winner_idx;
                    chosen_code = all_branches[winner_idx].best_code.clone();
                    chosen_ev = all_branches[winner_idx].best_eval.clone();
                    winning_branch = all_branches[winner_idx].report.branch_id.clone();
                    winning_round = all_branches[winner_idx].report.rounds_done.max(1);
                    wave2_report.improved =
                        candidate_rank_key(&chosen_ev, &chosen_code, 1) > prev_rank
                            || winner_idx >= k_branches;
                    wave2_report.verified_all = chosen_ev.verified_all;
                }
                CrossBranchVerdict::Disagreement {
                    branch_a_idx,
                    branch_b_idx,
                    minimal,
                    extra,
                } => {
                    let adj2_budget = total_wall_cap
                        .saturating_sub(t_start.elapsed())
                        .clamp(Duration::from_secs(60), Duration::from_secs(210));
                    let (adj2_rep, adj2_cand) = run_mathematical_adjudicator(
                        &client,
                        &chat_url,
                        cli,
                        system_prompt,
                        &shared_prefix,
                        &public_tests,
                        is_functional,
                        &func_name,
                        &stage0_dir,
                        temp_root.path(),
                        max_valid,
                        &all_branches[branch_a_idx],
                        &all_branches[branch_b_idx],
                        &minimal,
                        &extra,
                        adj2_budget,
                        semaphore.as_ref(),
                        AdjudicatorMode::CrossBranch,
                    )
                    .await?;
                    // Accumulate honest telemetry if Adjudicator also ran in Wave 1.
                    adjudicator_report.ran = true;
                    adjudicator_report.api_calls += adj2_rep.api_calls;
                    adjudicator_report.prompt_tokens += adj2_rep.prompt_tokens;
                    adjudicator_report.completion_tokens += adj2_rep.completion_tokens;
                    adjudicator_report.reasoning_tokens += adj2_rep.reasoning_tokens;
                    adjudicator_report.wall_ms += adj2_rep.wall_ms;
                    adjudicator_report.branch_a = adj2_rep.branch_a;
                    adjudicator_report.branch_b = adj2_rep.branch_b;
                    adjudicator_report.minimal_input_bytes = adj2_rep.minimal_input_bytes;
                    adjudicator_report.minimal_input_preview = adj2_rep.minimal_input_preview;
                    adjudicator_report.branch_a_output = adj2_rep.branch_a_output;
                    adjudicator_report.branch_b_output = adj2_rep.branch_b_output;
                    if adj2_rep.resolved {
                        adjudicator_report.resolved = true;
                        adjudicator_report.improved = true;
                        if let Some((adj_code, adj_ev)) = adj2_cand {
                            chosen_code = adj_code;
                            chosen_ev = adj_ev;
                            winning_branch = format!(
                                "adjudicator({}v{})",
                                all_branches[branch_a_idx].report.branch_id,
                                all_branches[branch_b_idx].report.branch_id
                            );
                            winning_round = 1;
                            wave2_report.improved = true;
                            wave2_report.verified_all = chosen_ev.verified_all;
                        }
                    } else {
                        let best_pos = select_best_branch_idx(&all_branches, None);
                        if candidate_rank_key(
                            &all_branches[best_pos].best_eval,
                            &all_branches[best_pos].best_code,
                            0,
                        ) > prev_rank
                        {
                            chosen_idx = best_pos;
                            chosen_code = all_branches[best_pos].best_code.clone();
                            chosen_ev = all_branches[best_pos].best_eval.clone();
                            winning_branch = all_branches[best_pos].report.branch_id.clone();
                            winning_round = all_branches[best_pos].report.rounds_done.max(1);
                            wave2_report.improved = true;
                            wave2_report.verified_all = chosen_ev.verified_all;
                        }
                    }
                }
                CrossBranchVerdict::InsufficientBranches { .. } => {
                    let best_pos = select_best_branch_idx(&all_branches, None);
                    if candidate_rank_key(
                        &all_branches[best_pos].best_eval,
                        &all_branches[best_pos].best_code,
                        0,
                    ) > prev_rank
                    {
                        chosen_idx = best_pos;
                        chosen_code = all_branches[best_pos].best_code.clone();
                        chosen_ev = all_branches[best_pos].best_eval.clone();
                        winning_branch = all_branches[best_pos].report.branch_id.clone();
                        winning_round = all_branches[best_pos].report.rounds_done.max(1);
                        wave2_report.improved = true;
                        wave2_report.verified_all = chosen_ev.verified_all;
                    }
                }
            }
        } else {
            let best_pos = select_best_branch_idx(&all_branches, None);
            if candidate_rank_key(
                &all_branches[best_pos].best_eval,
                &all_branches[best_pos].best_code,
                0,
            ) > prev_rank
            {
                chosen_idx = best_pos;
                chosen_code = all_branches[best_pos].best_code.clone();
                chosen_ev = all_branches[best_pos].best_eval.clone();
                winning_branch = all_branches[best_pos].report.branch_id.clone();
                winning_round = all_branches[best_pos].report.rounds_done.max(1);
                wave2_report.improved = true;
                wave2_report.verified_all = chosen_ev.verified_all;
            }
        }
        if w2.winner_snapshot.medium_diff_checked {
            medium_diff_checked = true;
            medium_diff_cases = medium_diff_cases.max(w2.winner_snapshot.medium_diff_cases);
            if w2.winner_snapshot.medium_diff_agreed && !w2.winner_snapshot.medium_diff_disagreed {
                medium_diff_agreed = true;
            }
        }
        }
    }

    // ---- Post-Wave-2 Deferred Dual Oracle Check (only if Wave 1 skipped because 0 branches passed public tests) ----
    if oracle_valid && !stage0_report.oracle_dual_checked && wave2_report.escalated {
        let any_pub_now = all_branches
            .iter()
            .any(|b| b.best_eval.public_all && !b.best_code.trim().is_empty());
        let any_dis_now = all_branches.iter().any(|b| {
            b.report.saw_oracle_mismatch
                || (b.best_eval.public_all
                    && b.best_eval.oracle_valid
                    && !b.best_eval.oracle_all
                    && !b.best_code.trim().is_empty())
        });
        if any_pub_now && (!chosen_ev.verified_all || any_dis_now) {
            let dual_rem = total_wall_cap
                .saturating_sub(t_start.elapsed())
                .min(Duration::from_secs(120));
            if dual_rem >= Duration::from_secs(25) {
                if let Ok(dual_out) = cross_check_dual_oracles(
                    &client,
                    &chat_url,
                    cli,
                    &shared_prefix,
                    &problem_text,
                    &public_tests,
                    is_functional,
                    &func_name,
                    &stage0_dir,
                    temp_root.path(),
                    dual_rem,
                    semaphore.as_ref(),
                )
                .await
                {
                    stage0_report.api_calls += dual_out.api_calls;
                    stage0_report.prompt_tokens += dual_out.prompt_tokens;
                    stage0_report.completion_tokens += dual_out.completion_tokens;
                    stage0_report.reasoning_tokens += dual_out.reasoning_tokens;
                    stage0_report.wall_ms += dual_out.wall_ms;
                    stage0_report.oracle_dual_checked = dual_out.checked;
                    stage0_report.oracle_dual_verified = dual_out.oracle_dual_verified;
                    stage0_report.oracle_dual_replaced = dual_out.replaced_with_brute_b;
                    stage0_report.oracle_dual_disagreements = dual_out.disagreement_count;
                    if dual_out.replaced_with_brute_b {
                        stage0_report.n_oracle_pairs = dual_out.n_oracle_pairs;
                        early_cancelled = false;
                        medium_diff_agreed = false;
                        medium_diff_checked_branch_count = 0;
                        for br in &mut all_branches {
                            let b_dir = temp_root.path().join(&br.report.branch_id);
                            let _ = std::fs::create_dir_all(&b_dir);
                            copy_stage0_artifacts(&stage0_dir, &b_dir);
                            let mut cands = Vec::new();
                            if !br.best_code.trim().is_empty() {
                                cands.push(br.best_code.clone());
                            }
                            if let Some(ref pre) = br.first_oracle_mismatch_code {
                                if !pre.trim().is_empty() && pre != &br.best_code {
                                    cands.push(pre.clone());
                                }
                            }
                            let mut best_re: Option<(String, VerificationOutcome)> = None;
                            for cand_code in cands {
                                let rev = if is_functional {
                                    verify_functional_candidate(
                                        &cli.python_bin,
                                        &b_dir,
                                        &cand_code,
                                        &func_name,
                                        oracle_valid,
                                        max_valid,
                                        cli.tle_ms,
                                        cli.verify_cmd.as_deref(),
                                    )
                                    .await
                                } else {
                                    verify_stdin_candidate(
                                        &cli.python_bin,
                                        &b_dir,
                                        &cand_code,
                                        &public_tests,
                                        oracle_valid,
                                        cli.tle_ms,
                                        cli.verify_cmd.as_deref(),
                                    )
                                    .await
                                };
                                let better = match &best_re {
                                    None => true,
                                    Some((bc, bev)) => {
                                        candidate_rank_key(&rev, &cand_code, 0)
                                            > candidate_rank_key(bev, bc, 0)
                                    }
                                };
                                if better {
                                    best_re = Some((cand_code, rev));
                                }
                            }
                            if let Some((new_code, new_ev)) = best_re {
                                br.report.oracle_passed = new_ev.oracle_passed;
                                br.report.oracle_total = new_ev.oracle_total;
                                br.report.oracle_all = new_ev.oracle_all;
                                br.report.tle_passed = new_ev.tle_passed;
                                br.report.max_wall_ms = new_ev.max_wall_ms;
                                br.report.verified_all = new_ev.verified_all;
                                br.report.last_feedback = truncate_chars(&new_ev.feedback, 220);
                                br.best_code = new_code;
                                br.best_eval = new_ev;
                            }
                        }
                        chosen_idx = select_best_branch_idx(&all_branches, None);
                        chosen_code = all_branches[chosen_idx].best_code.clone();
                        chosen_ev = all_branches[chosen_idx].best_eval.clone();
                        winning_branch = all_branches[chosen_idx].report.branch_id.clone();
                        winning_round = all_branches[chosen_idx].report.rounds_done.max(1);
                    }
                }
            }
        }
    }

    // ---- Post-Wave-2 Medium-N Cross-Branch Differential Check (across ALL Wave 1 + Wave 2 oracle-passing branches) ----
    if oracle_valid && stage0_report.n_oracle_pairs > 0 && wave2_report.escalated {
        let oracle_passing_all: Vec<ProbeCandidate<'_>> = all_branches
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                b.best_eval.public_all
                    && b.best_eval.oracle_all
                    && !b.best_code.trim().is_empty()
            })
            .map(|(i, b)| ProbeCandidate {
                branch_idx: i,
                code: b.best_code.as_str(),
                tle_passed: b.best_eval.tle_passed,
                runtime_ms: b.best_eval.runtime_ms,
            })
            .collect();
        let already_certified = medium_diff_agreed
            && medium_diff_disagreements == 0
            && oracle_passing_all.len() == medium_diff_checked_branch_count;
        if oracle_passing_all.len() >= 2 && !already_certified {
            if let Ok(med2) = probe_medium_n_disagreements(
                &cli.python_bin,
                &stage0_dir,
                temp_root.path(),
                &public_tests,
                is_functional,
                &func_name,
                cli.tle_ms,
                &oracle_passing_all,
            )
            .await
            {
                if med2.probed_inputs > 0 {
                    medium_diff_checked = true;
                    medium_diff_cases = medium_diff_cases.max(med2.probed_inputs);
                }
                if let Some((a_idx, b_idx, minimal, extra)) = med2.disagreement {
                    early_cancelled = false;
                    medium_diff_agreed = false;
                    medium_diff_disagreements = med2.disagreement_count.max(1);
                    let adj2_budget = total_wall_cap
                        .saturating_sub(t_start.elapsed())
                        .min(Duration::from_secs(180));
                    if adj2_budget >= Duration::from_secs(30) {
                        let (adj2_rep, adj2_cand) = run_mathematical_adjudicator(
                            &client,
                            &chat_url,
                            cli,
                            system_prompt,
                            &shared_prefix,
                            &public_tests,
                            is_functional,
                            &func_name,
                            &stage0_dir,
                            temp_root.path(),
                            max_valid,
                            &all_branches[a_idx],
                            &all_branches[b_idx],
                            &minimal,
                            &extra,
                            adj2_budget,
                            semaphore.as_ref(),
                            AdjudicatorMode::MediumNDiff,
                        )
                        .await?;
                        adjudicator_report.ran = true;
                        adjudicator_report.api_calls += adj2_rep.api_calls;
                        adjudicator_report.prompt_tokens += adj2_rep.prompt_tokens;
                        adjudicator_report.completion_tokens += adj2_rep.completion_tokens;
                        adjudicator_report.reasoning_tokens += adj2_rep.reasoning_tokens;
                        adjudicator_report.wall_ms += adj2_rep.wall_ms;
                        adjudicator_report.branch_a = adj2_rep.branch_a;
                        adjudicator_report.branch_b = adj2_rep.branch_b;
                        adjudicator_report.minimal_input_bytes = adj2_rep.minimal_input_bytes;
                        adjudicator_report.minimal_input_preview = adj2_rep.minimal_input_preview;
                        adjudicator_report.branch_a_output = adj2_rep.branch_a_output;
                        adjudicator_report.branch_b_output = adj2_rep.branch_b_output;
                        if adj2_rep.resolved {
                            adjudicator_report.resolved = true;
                            adjudicator_report.improved = true;
                            if let Some((adj_code, adj_ev)) = adj2_cand {
                                chosen_code = adj_code;
                                chosen_ev = adj_ev;
                                winning_branch = format!(
                                    "adjudicator_med({}v{})",
                                    all_branches[a_idx].report.branch_id,
                                    all_branches[b_idx].report.branch_id
                                );
                                winning_round = 1;
                                wave2_report.improved = true;
                                wave2_report.verified_all = chosen_ev.verified_all;
                            }
                        }
                    }
                } else if med2.probed_inputs > 0 && med2.agreeing_branches.len() >= 2 {
                    medium_diff_agreed = true;
                    medium_diff_disagreements = 0;
                }
            }
        }
    }

    // ---- STAGE 2: Optional `--effort xhigh` Final Synthesis/Repair Pass (strictly non-regressing) ----
    let mut stage2_report = Stage2Report::default();
    let strongly_verified = if oracle_valid {
        chosen_ev.verified_all
    } else if oracle_requested && k_branches > 1 {
        consensus_won || adjudicator_report.resolved
    } else {
        chosen_ev.verified_all
    };
    let s2_rem = total_wall_cap.saturating_sub(t_start.elapsed());
    if cli.stage2 && !early_cancelled && !strongly_verified && s2_rem >= Duration::from_secs(45) {
        stage2_report.ran = true;
        let s2_t0 = Instant::now();
        let s2_dir = temp_root.path().join("stage2");
        std::fs::create_dir_all(&s2_dir)?;
        copy_stage0_artifacts(&stage0_dir, &s2_dir);

        let other_notes: Vec<String> = all_branches
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != chosen_idx)
            .map(|(_, br)| {
                let fb = br
                    .best_eval
                    .feedback
                    .lines()
                    .next()
                    .map(|l| truncate_chars(l, 110))
                    .unwrap_or_else(|| "ok".into());
                format!(
                    "- {} ({}): pub={}/{} or={}/{} tle={} | {}",
                    br.report.branch_id,
                    br.report.label,
                    br.report.public_passed,
                    br.report.public_total,
                    br.report.oracle_passed,
                    br.report.oracle_total,
                    u8::from(br.report.tle_passed),
                    fb
                )
            })
            .collect();

        let mut s2_prompt = format!(
            "{shared_prefix}{FORMAL_SPEC_CHECKLIST}\nFINAL XHIGH SYNTHESIS & REPAIR PASS:\nBest candidate so far ({} — {}):\n```python\n{}\n```\n\nEXACT LOCAL VERIFICATION FAILURE:\n{}\n\nOther attempted branches:\n{}\n\nFirst verify the Formal Spec & Invariant Checklist from scratch, identify the exact algorithmic/spec/edge-case/complexity flaw, and output ONLY a single clean, provably optimal, complete ```python ... ``` solution.",
            all_branches[chosen_idx].report.branch_id,
            all_branches[chosen_idx].report.label,
            truncate_chars(&chosen_code, 4500),
            truncate_chars(&chosen_ev.feedback, 1400),
            other_notes.join("\n")
        );

        let base_winning_branch = winning_branch.clone();
        for s2_attempt in 0..2 {
            let rem_now = total_wall_cap.saturating_sub(t_start.elapsed());
            let min_req = if s2_attempt == 0 {
                Duration::from_secs(40)
            } else {
                Duration::from_secs(55)
            };
            if rem_now < min_req {
                break;
            }
            let r2 = stream_chat_completion(
                &client,
                ChatRequestOpts {
                    url: &chat_url,
                    api_key: &cli.api_key,
                    model: &cli.model,
                    messages: vec![
                        json!({"role": "system", "content": system_prompt}),
                        json!({"role": "user", "content": s2_prompt}),
                    ],
                    temperature: if s2_attempt == 0 { 0.10 } else { 0.20 },
                    max_tokens: 8192,
                    reasoning_effort: cli.escalate_effort.as_str(),
                    max_thinking_tokens: Some(if s2_attempt == 0 { 1100 } else { 900 }),
                    timeout: rem_now.min(Duration::from_secs(150)),
                },
                None,
                semaphore.as_ref(),
            )
            .await;

            if r2.api_called {
                stage2_report.api_calls += 1;
                stage2_report.prompt_tokens += r2.prompt_tokens;
                stage2_report.completion_tokens += r2.completion_tokens;
                stage2_report.reasoning_tokens += r2.reasoning_tokens;
            }
            let s2_code = extract_code_block(&r2.content);
            if s2_code.trim().is_empty() {
                break;
            }
            let s2_ev = if is_functional {
                verify_functional_candidate(
                    &cli.python_bin,
                    &s2_dir,
                    &s2_code,
                    &func_name,
                    oracle_valid,
                    max_valid,
                    cli.tle_ms,
                    cli.verify_cmd.as_deref(),
                )
                .await
            } else {
                verify_stdin_candidate(
                    &cli.python_bin,
                    &s2_dir,
                    &s2_code,
                    &public_tests,
                    oracle_valid,
                    cli.tle_ms,
                    cli.verify_cmd.as_deref(),
                )
                .await
            };
            if candidate_rank_key(&s2_ev, &s2_code, 0)
                > candidate_rank_key(&chosen_ev, &chosen_code, 0)
            {
                chosen_code = s2_code.clone();
                chosen_ev = s2_ev.clone();
                winning_branch = format!("{base_winning_branch}+stage2");
                stage2_report.improved = true;
            }
            if s2_ev.verified_all {
                break;
            }
            s2_prompt = format!(
                "{shared_prefix}{FORMAL_SPEC_CHECKLIST}\nYour Stage-2 synthesis failed local verification:\n{}\n\nPrevious Stage-2 code:\n```python\n{}\n```\n\nTrace the exact failing test/counterexample above step by step and output ONLY a single clean, provably optimal, complete ```python ... ``` solution.",
                truncate_chars(&s2_ev.feedback, 1400),
                truncate_chars(&s2_code, 4500),
            );
        }
        stage2_report.wall_ms = s2_t0.elapsed().as_millis() as u64;
    }

    // Write winning code to `--output`
    if let Some(parent) = cli.output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(&cli.output, format!("{chosen_code}\n"))
        .with_context(|| format!("writing winning solution to {}", cli.output.display()))?;

    // Aggregate 100% honest telemetry across Stage 0 + ALL Wave 1 & Wave 2 branches + Adjudicator + Stage 2
    // (Note: `wave2_report` holds the Wave 2 branch subtotal for inspection and is already inside `branch_reports`!)
    let branch_reports: Vec<BranchReport> = all_branches.into_iter().map(|b| b.report).collect();
    let prompt_tokens = stage0_report.prompt_tokens
        + branch_reports.iter().map(|b| b.prompt_tokens).sum::<u64>()
        + adjudicator_report.prompt_tokens
        + stage2_report.prompt_tokens;
    let completion_tokens = stage0_report.completion_tokens
        + branch_reports
            .iter()
            .map(|b| b.completion_tokens)
            .sum::<u64>()
        + adjudicator_report.completion_tokens
        + stage2_report.completion_tokens;
    let reasoning_tokens = stage0_report.reasoning_tokens
        + branch_reports
            .iter()
            .map(|b| b.reasoning_tokens)
            .sum::<u64>()
        + adjudicator_report.reasoning_tokens
        + stage2_report.reasoning_tokens;
    let api_calls = stage0_report.api_calls
        + branch_reports.iter().map(|b| b.api_calls).sum::<usize>()
        + adjudicator_report.api_calls
        + stage2_report.api_calls;
    let repair_rounds_total = branch_reports
        .iter()
        .map(|b| b.rounds_done.saturating_sub(1))
        .sum::<usize>();
    let repair_improved = branch_reports.iter().any(|b| b.repair_improved)
        || adjudicator_report.improved
        || wave2_report.improved
        || stage2_report.improved;

    // Self-hosted reference pricing ($0.05/1M in, $0.15/1M out)
    let estimated_cost_usd_local =
        (prompt_tokens as f64 * 0.05 + completion_tokens as f64 * 0.15) / 1_000_000.0;

    let mut label_flags: Vec<&str> = Vec::new();
    if cli.lean {
        label_flags.push("--lean");
    }
    if cli.adaptive_escalate {
        label_flags.push("--adaptive-escalate");
    }
    let harness_label = if label_flags.is_empty() {
        format!("harness-assisted (native Rust hanzo-gen solve v2 --parallel {k_branches})")
    } else {
        format!(
            "harness-assisted (native Rust hanzo-gen solve v2 {})",
            label_flags.join(" ")
        )
    };

    let report = SolveReport {
        schema: "hanzo_gen_solve_report/v2".into(),
        harness_label,
        model: cli.model.clone(),
        served_models: SERVED_MODELS.lock().map(|g| g.clone()).unwrap_or_default(),
        base_url: cli.base_url.clone(),
        test_type: if is_functional {
            "functional".into()
        } else {
            "stdin".into()
        },
        lean: cli.lean,
        adaptive_escalate: cli.adaptive_escalate,
        parallel: k_branches,
        max_rounds: cli.max_rounds.max(1),
        tle_ms: cli.tle_ms,
        prompt_tokens,
        completion_tokens,
        reasoning_tokens,
        api_calls,
        wall_ms: t_start.elapsed().as_millis() as u64,
        oracle_valid,
        oracle_dual_verified: stage0_report.oracle_dual_verified,
        oracle_dual_replaced: stage0_report.oracle_dual_replaced,
        medium_diff_checked,
        medium_diff_cases,
        medium_diff_agreed,
        medium_diff_disagreements,
        early_cancelled,
        consensus_won,
        wave2_escalated: wave2_report.escalated,
        adjudicator_ran: adjudicator_report.ran,
        adjudicator_resolved: adjudicator_report.resolved,
        winning_branch,
        winning_round,
        public_passed: chosen_ev.public_passed,
        public_total: chosen_ev.public_total,
        public_all: chosen_ev.public_all,
        oracle_passed: chosen_ev.oracle_passed,
        oracle_total: chosen_ev.oracle_total,
        oracle_all: chosen_ev.oracle_all,
        tle_passed: chosen_ev.tle_passed,
        max_wall_ms: chosen_ev.max_wall_ms,
        verified_all: chosen_ev.verified_all,
        repair_rounds_total,
        repair_improved,
        estimated_cost_usd_local,
        stage0_report,
        wave2_report,
        adjudicator_report,
        stage2_report,
        branch_reports,
        output_path: cli.output.display().to_string(),
        code_len: chosen_code.len(),
    };

    if let Some(ref rpath) = cli.report_json {
        if let Some(parent) = rpath.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(rpath, format!("{}\n", serde_json::to_string_pretty(&report)?))
            .with_context(|| format!("writing solve report JSON to {}", rpath.display()))?;
    }

    Ok(report)
}

/// CLI entrypoint dispatched from `main.rs` for `gen solve ...`.
pub async fn run_argv(argv: &[String]) -> Result<()> {
    let mut full = Vec::with_capacity(argv.len() + 1);
    full.push("gen solve".to_string());
    full.extend_from_slice(argv);
    let cli = match SolveCli::try_parse_from(full) {
        Ok(cli) => cli,
        Err(err)
            if matches!(
                err.kind(),
                clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion
            ) =>
        {
            print!("{err}");
            return Ok(());
        }
        Err(err) => return Err(err.into()),
    };

    let report = execute_solve(&cli).await?;
    if cli.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        eprintln!(
            "[hanzo-gen solve v2] winner={} (R{}) verified={} pub={}/{} oracle={}/{} (valid={} dual={}/{}) tle={} ec={} cons={} w2={} adj={}/{} calls={} tok={}/{} (rtok={}) wall={}ms -> {}",
            report.winning_branch,
            report.winning_round,
            report.verified_all,
            report.public_passed,
            report.public_total,
            report.oracle_passed,
            report.oracle_total,
            report.oracle_valid,
            report.oracle_dual_verified,
            report.oracle_dual_replaced,
            report.tle_passed,
            report.early_cancelled,
            report.consensus_won,
            report.wave2_escalated,
            report.adjudicator_ran,
            report.adjudicator_resolved,
            report.api_calls,
            report.prompt_tokens,
            report.completion_tokens,
            report.reasoning_tokens,
            report.wall_ms,
            report.output_path,
        );
    }
    if report.code_len == 0 {
        return Err(anyhow!("no candidate code extracted from any branch"));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn code_block_extraction_strips_think_and_picks_longest() {
        let raw = "<think>Let me consider two approaches:\n```python\nx = 1\n```\n</think>\nHere is the solution:\n```python\nimport sys\ndef solve():\n    a, b = map(int, sys.stdin.read().split())\n    print(a + b)\n\nsolve()\n```\n";
        let code = extract_code_block(raw);
        assert!(code.contains("def solve():"));
        assert!(code.contains("print(a + b)"));
        assert!(!code.contains("<think>"));
    }

    #[test]
    fn code_block_extraction_handles_unclosed_fence_and_empty() {
        let unclosed = "```py\ndef f(x):\n    return x * 2";
        assert_eq!(extract_code_block(unclosed), "def f(x):\n    return x * 2");
        assert_eq!(extract_code_block("no code here at all"), "");
    }

    #[test]
    fn normalize_stdout_trims_trailing_spaces_and_crlf() {
        assert_eq!(normalize_stdout("  1 2  \r\n3 4   \r\n\r\n"), "1 2\n3 4");
        assert_eq!(normalize_stdout("42\n"), "42");
    }

    #[test]
    fn cli_defaults_match_lean_parallel_spec() {
        let cli = SolveCli::try_parse_from([
            "gen solve",
            "--problem",
            "p.md",
            "--public-tests",
            "tests.json",
            "--output",
            "sol.py",
        ])
        .unwrap();
        assert!(cli.lean);
        assert!(cli.adaptive_escalate);
        assert_eq!(cli.escalate_effort, SolveEffort::High);
        assert_eq!(cli.escalate_timeout_secs, 360);
        assert_eq!(cli.max_concurrency, 0);
        assert_eq!(cli.parallel, 4);
        assert_eq!(cli.max_rounds, 4);
        assert_eq!(cli.timeout_secs, 150);
        assert_eq!(cli.tle_ms, 1500);
        assert!(!cli.oracle);

        // Bare boolean flags `--lean --adaptive-escalate` also parse cleanly.
        let cli_bare = SolveCli::try_parse_from([
            "gen solve",
            "--problem",
            "p.md",
            "--public-tests",
            "tests.json",
            "--output",
            "sol.py",
            "--lean",
            "--adaptive-escalate",
            "--max-concurrency",
            "2",
        ])
        .unwrap();
        assert!(cli_bare.lean);
        assert!(cli_bare.adaptive_escalate);
        assert_eq!(cli_bare.max_concurrency, 2);
    }

    #[tokio::test]
    async fn stdin_verifier_covers_pass_wrong_answer_runtime_error_and_tle() {
        let td = tempfile::tempdir().unwrap();
        let tests = vec![
            PublicTestCase {
                input: "2 3\n".into(),
                output: "5\n".into(),
                testtype: None,
            },
            PublicTestCase {
                input: "10 25\n".into(),
                output: "35\n".into(),
                testtype: None,
            },
        ];

        // 1. Passing candidate (with trailing whitespace)
        let pass_code = "import sys\na, b = map(int, sys.stdin.read().split())\nprint(f'{a + b}   ')\n";
        let ev_pass =
            verify_stdin_candidate("python3", td.path(), pass_code, &tests, false, 1500, None)
                .await;
        assert!(ev_pass.verified_all, "feedback={}", ev_pass.feedback);
        assert_eq!(ev_pass.public_passed, 2);
        assert_eq!(ev_pass.public_total, 2);

        // 2. Wrong answer
        let wa_code = "import sys\na, b = map(int, sys.stdin.read().split())\nprint(a - b)\n";
        let ev_wa =
            verify_stdin_candidate("python3", td.path(), wa_code, &tests, false, 1500, None).await;
        assert!(!ev_wa.verified_all);
        assert_eq!(ev_wa.public_passed, 0);
        assert!(ev_wa.feedback.contains("WRONG ANSWER"));

        // 3. Runtime error
        let re_code = "raise ValueError('boom')\n";
        let ev_re =
            verify_stdin_candidate("python3", td.path(), re_code, &tests, false, 1500, None).await;
        assert!(!ev_re.verified_all);
        assert!(ev_re.feedback.contains("RUNTIME ERROR"));
        assert!(ev_re.feedback.contains("ValueError"));

        // 4. TLE timeout on max_cases.json
        std::fs::write(td.path().join("max_cases.json"), r#"["1 2\n"]"#).unwrap();
        let slow_code = "import sys, time\na, b = map(int, sys.stdin.read().split())\nif a == 1: time.sleep(0.45)\nprint(a + b)\n";
        let ev_tle =
            verify_stdin_candidate("python3", td.path(), slow_code, &tests, false, 150, None).await;
        assert!(!ev_tle.verified_all);
        assert!(!ev_tle.tle_passed);
        assert!(ev_tle.feedback.contains("MAX-CONSTRAINT TLE"));
    }

    #[tokio::test]
    async fn parallel_early_cancel_races_branches_and_sums_honest_telemetry() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let req_counter = Arc::new(AtomicUsize::new(0));
        let req_counter_srv = Arc::clone(&req_counter);

        let server = tokio::spawn(async move {
            for _ in 0..8 {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let counter = Arc::clone(&req_counter_srv);
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 16384];
                    let n = socket.read(&mut buf).await.unwrap_or(0);
                    let req_str = String::from_utf8_lossy(&buf[..n]).to_string();
                    let _ = counter.fetch_add(1, Ordering::SeqCst);

                    let is_fast_branch = req_str.contains("Strategy A");
                    let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n";
                    if socket.write_all(header.as_bytes()).await.is_err() {
                        return;
                    }

                    if is_fast_branch {
                        let code_chunk = serde_json::json!({
                            "choices": [{"delta": {"content": "```python\nimport sys\na, b = map(int, sys.stdin.read().split())\nprint(a + b)\n```"}, "finish_reason": null}]
                        });
                        let usage_chunk = serde_json::json!({
                            "choices": [{"delta": {}, "finish_reason": "stop"}],
                            "usage": {
                                "prompt_tokens": 120,
                                "completion_tokens": 45,
                                "completion_tokens_details": {"reasoning_tokens": 10}
                            }
                        });
                        let payload = format!(
                            "data: {code_chunk}\n\ndata: {usage_chunk}\n\ndata: [DONE]\n\n"
                        );
                        let frame = format!("{:x}\r\n{payload}\r\n0\r\n\r\n", payload.len());
                        let _ = socket.write_all(frame.as_bytes()).await;
                    } else {
                        // Slow sibling branches stream reasoning tokens slowly until cancelled (~9s total).
                        for step in 0..60 {
                            let chunk = serde_json::json!({
                                "choices": [{"delta": {"reasoning_content": format!("step{step} ")}, "finish_reason": null}]
                            });
                            let payload = format!("data: {chunk}\n\n");
                            let frame = format!("{:x}\r\n{payload}\r\n", payload.len());
                            if socket.write_all(frame.as_bytes()).await.is_err() {
                                return;
                            }
                            tokio::time::sleep(Duration::from_millis(150)).await;
                        }
                        let _ = socket.write_all(b"0\r\n\r\n").await;
                    }
                });
            }
        });

        let td = tempfile::tempdir().unwrap();
        let prob_path = td.path().join("problem.md");
        let tests_path = td.path().join("public_tests.json");
        let out_path = td.path().join("solution.py");
        let rep_path = td.path().join("report.json");
        std::fs::write(&prob_path, "Read two integers a and b from stdin and print a + b.\n")
            .unwrap();
        std::fs::write(
            &tests_path,
            r#"[{"input":"2 3\n","output":"5\n"},{"input":"7 8\n","output":"15\n"}]"#,
        )
        .unwrap();

        let cli = SolveCli {
            problem: prob_path,
            public_tests: Some(tests_path),
            verify_cmd: None,
            starter_code: None,
            func_name: None,
            test_type: TestMode::Stdin,
            output: out_path.clone(),
            report_json: Some(rep_path.clone()),
            parallel: 4,
            max_rounds: 2,
            oracle: false,
            lean: true,
            stage2: false,
            adaptive_escalate: false,
            escalate_timeout_secs: 60,
            max_concurrency: 0,
            base_url: format!("http://{addr}"),
            model: "mock-model".into(),
            api_key: String::new(),
            effort: SolveEffort::Low,
            escalate_effort: SolveEffort::High,
            timeout_secs: 15,
            tle_ms: 1500,
            python_bin: "python3".into(),
            json: false,
        };

        let report = execute_solve(&cli).await.unwrap();
        server.abort();

        // Early-cancel must fire well before the ~9s slow sibling branches finish and pick branch_a
        assert!(report.verified_all);
        assert!(report.early_cancelled);
        assert_eq!(report.winning_branch, "branch_a");
        assert_eq!(report.public_passed, 2);
        assert_eq!(report.public_total, 2);
        assert!(report.wall_ms < 7500, "early cancel was too slow: {}ms", report.wall_ms);

        // Honest telemetry sums across ALL 4 branches (including cancelled slow siblings!)
        let sum_pt: u64 = report.branch_reports.iter().map(|b| b.prompt_tokens).sum();
        let sum_ct: u64 = report
            .branch_reports
            .iter()
            .map(|b| b.completion_tokens)
            .sum();
        let sum_rt: u64 = report
            .branch_reports
            .iter()
            .map(|b| b.reasoning_tokens)
            .sum();
        assert_eq!(report.prompt_tokens, sum_pt);
        assert_eq!(report.completion_tokens, sum_ct);
        assert_eq!(report.reasoning_tokens, sum_rt);
        assert!(report.prompt_tokens > 120, "must include sibling prompt tokens");
        assert!(report.api_calls >= 2);
        assert!(report.branch_reports.iter().any(|b| b.cancelled));

        // Written files exist and are valid JSON / Python
        let saved_code = std::fs::read_to_string(&out_path).unwrap();
        assert!(saved_code.contains("print(a + b)"));
        let saved_json: Value =
            serde_json::from_str(&std::fs::read_to_string(&rep_path).unwrap()).unwrap();
        assert_eq!(saved_json["winning_branch"], "branch_a");
        assert_eq!(saved_json["early_cancelled"], true);
    }

    #[tokio::test]
    async fn verify_cmd_and_functional_oracle_verifier_work_end_to_end() {
        let td = tempfile::tempdir().unwrap();
        let tests = vec![
            PublicTestCase {
                input: "[1, 2, 3]\n".into(),
                output: "6\n".into(),
                testtype: Some("functional".into()),
            },
            PublicTestCase {
                input: "[10, -2]\n".into(),
                output: "8\n".into(),
                testtype: Some("functional".into()),
            },
        ];

        // Validate Stage 0 functional oracle
        let oracle_code = r#"
UNIQUE_OUTPUT = True
def brute(nums):
    return sum(nums)
def gen_small_cases(seed=42):
    rng = random.Random(seed)
    cases = [([0],), ([1, -1],)]
    for _ in range(25):
        n = rng.randint(1, 6)
        cases.append(([rng.randint(-10, 10) for _ in range(n)],))
    return cases
def gen_max_cases():
    return [([1] * 1000,)]
"#;
        let orep = validate_oracle_code("python3", td.path(), oracle_code, &tests, true).await;
        assert!(orep.oracle_valid, "oracle error={:?}", orep.error);
        assert!(orep.max_valid);
        assert!(orep.n_oracle_pairs >= 20);

        // Functional passing candidate + custom --verify-cmd
        let good_sol = "class Solution:\n    def totalSum(self, nums):\n        return sum(nums)\n";
        let ev_ok = verify_functional_candidate(
            "python3",
            td.path(),
            good_sol,
            "totalSum",
            true,
            true,
            1500,
            Some("test -s \"$SOLUTION_PATH\""),
        )
        .await;
        assert!(ev_ok.verified_all, "feedback={}", ev_ok.feedback);
        assert_eq!(ev_ok.public_passed, 2);
        assert!(ev_ok.oracle_passed >= 20);
        assert!(ev_ok.tle_passed);
        assert!(ev_ok.verify_cmd_passed);

        // Functional candidate that passes public tests but fails oracle differential stress check
        let sneaky_sol = "class Solution:\n    def totalSum(self, nums):\n        if nums == [1, 2, 3]: return 6\n        if nums == [10, -2]: return 8\n        return 0\n";
        let ev_bad = verify_functional_candidate(
            "python3",
            td.path(),
            sneaky_sol,
            "totalSum",
            true,
            true,
            1500,
            None,
        )
        .await;
        assert!(ev_bad.public_all);
        assert!(!ev_bad.oracle_all);
        assert!(!ev_bad.verified_all);
        assert!(ev_bad.feedback.contains("Smallest failing counterexamples"));
    }

    #[tokio::test]
    async fn decoupled_boundary_and_max_tle_runner_works_without_oracle() {
        let td = tempfile::tempdir().unwrap();
        let tests = vec![
            PublicTestCase {
                input: "[1, 2, 3]\n".into(),
                output: "6\n".into(),
                testtype: Some("functional".into()),
            },
            PublicTestCase {
                input: "[10, -2]\n".into(),
                output: "8\n".into(),
                testtype: Some("functional".into()),
            },
        ];

        // Stand-alone `gen_cases.py` (NO `brute` oracle at all!) with canonical degenerate
        // boundary cases + small random cases + max-constraint TLE cases.
        let gen_code = r#"
def gen_boundary_cases():
    return [([0],), ([1],), ([5, 5, 5],), ([-10, 0, 10],), ([1, 2, 3, 4],), ([4, 3, 2, 1],)]
def gen_small_cases(seed=42):
    rng = random.Random(seed)
    return [([rng.randint(-10, 10) for _ in range(rng.randint(1, 6))],) for _ in range(40)]
def gen_max_cases():
    return [([1] * 2000,)]
"#;
        let (n_bnd, n_sm, n_mx, err) =
            validate_gen_cases_code("python3", td.path(), gen_code, &tests, true).await;
        assert!(err.is_none(), "gen_cases err={err:?}");
        assert_eq!(n_bnd, 6);
        assert!(n_sm >= 35);
        assert_eq!(n_mx, 1);

        // Even with `oracle_valid == false`, a candidate that crashes on a degenerate boundary case
        // (`len(nums) == 1`) is caught immediately!
        let boundary_crash_sol = "class Solution:\n    def totalSum(self, nums):\n        assert len(nums) >= 2\n        return sum(nums)\n";
        let ev_crash = verify_functional_candidate(
            "python3",
            td.path(),
            boundary_crash_sol,
            "totalSum",
            false,
            true,
            1500,
            None,
        )
        .await;
        assert!(ev_crash.public_all);
        assert!(ev_crash.fuzz_crashes > 0);
        assert!(!ev_crash.verified_all);
        assert!(ev_crash.feedback.contains("boundary/fuzz"));

        // Even with `oracle_valid == false`, an O(N^2) TLE solution is caught by max_cases.pkl!
        let slow_sol = "class Solution:\n    def totalSum(self, nums):\n        import time\n        if len(nums) >= 1000:\n            time.sleep(0.35)\n        return sum(nums)\n";
        let ev_tle = verify_functional_candidate(
            "python3",
            td.path(),
            slow_sol,
            "totalSum",
            false,
            true,
            150,
            None,
        )
        .await;
        assert!(ev_tle.public_all);
        assert!(!ev_tle.tle_passed);
        assert!(!ev_tle.verified_all);
        assert!(ev_tle.feedback.contains("MAX-CONSTRAINT TLE"));

        // Clean fast candidate passes public + boundary + small fuzz + max TLE and records fuzz_outputs!
        let good_sol = "class Solution:\n    def totalSum(self, nums):\n        return sum(nums)\n";
        let ev_good = verify_functional_candidate(
            "python3",
            td.path(),
            good_sol,
            "totalSum",
            false,
            true,
            1500,
            None,
        )
        .await;
        assert!(ev_good.verified_all, "feedback={}", ev_good.feedback);
        assert!(ev_good.fuzz_count >= 35);
        assert!(ev_good.fuzz_sig.is_some());
        assert_eq!(ev_good.fuzz_outputs.len(), ev_good.fuzz_count);
    }

    #[test]
    fn cross_branch_disagreement_finder_picks_minimal_x_star() {
        let outs_a = vec![
            ("([1, 2, 3, 4, 5, 6],)".into(), "21".into()),
            ("([1, 2, 3, 4],)".into(), "10".into()),
            ("([0],)".into(), "-1".into()),
            ("([2, 2],)".into(), "4".into()),
        ];
        let outs_b = vec![
            ("([1, 2, 3, 4, 5, 6],)".into(), "20".into()), // disagrees (21 bytes)
            ("([1, 2, 3, 4],)".into(), "10".into()),       // agrees
            ("([0],)".into(), "0".into()),                 // disagrees (6 bytes — SMALLEST!)
            ("([2, 2],)".into(), "5".into()),              // disagrees (9 bytes)
        ];

        let min = find_minimal_disagreement(&outs_a, &outs_b).unwrap();
        assert_eq!(min.case_idx, 2);
        assert_eq!(min.input_repr, "([0],)");
        assert_eq!(min.input_bytes, 6);
        assert_eq!(min.output_a, "-1");
        assert_eq!(min.output_b, "0");

        let ev_a = VerificationOutcome {
            public_all: true,
            tle_passed: true,
            verify_cmd_passed: true,
            fuzz_crashes: 0,
            fuzz_count: 4,
            fuzz_sig: Some("sig_a".into()),
            fuzz_outputs: outs_a,
            runtime_ms: 20,
            ..Default::default()
        };
        let ev_b = VerificationOutcome {
            public_all: true,
            tle_passed: true,
            verify_cmd_passed: true,
            fuzz_crashes: 0,
            fuzz_count: 4,
            fuzz_sig: Some("sig_b".into()),
            fuzz_outputs: outs_b,
            runtime_ms: 25,
            ..Default::default()
        };
        let verdict = analyze_cross_branch_votes(&[
            (0, &ev_a, "def f(): pass"),
            (1, &ev_b, "def f(): pass"),
        ]);
        match verdict {
            CrossBranchVerdict::Disagreement {
                branch_a_idx,
                branch_b_idx,
                minimal,
                extra,
            } => {
                assert_eq!(branch_a_idx, 0);
                assert_eq!(branch_b_idx, 1);
                assert_eq!(minimal.input_repr, "([0],)");
                assert_eq!(extra.len(), 2);
            }
            other => panic!("expected Disagreement, got {other:?}"),
        }
    }

    #[test]
    fn cross_branch_consensus_fast_path_accepts_unanimous_branches() {
        let shared_outs = vec![
            ("([0],)".into(), "0".into()),
            ("([1, 2],)".into(), "3".into()),
        ];
        let ev1 = VerificationOutcome {
            public_all: true,
            tle_passed: true,
            verify_cmd_passed: true,
            fuzz_crashes: 0,
            fuzz_count: 2,
            fuzz_sig: Some("same_sig_123".into()),
            fuzz_outputs: shared_outs.clone(),
            runtime_ms: 30,
            ..Default::default()
        };
        let ev2 = VerificationOutcome {
            public_all: true,
            tle_passed: true,
            verify_cmd_passed: true,
            fuzz_crashes: 0,
            fuzz_count: 2,
            fuzz_sig: Some("same_sig_123".into()),
            fuzz_outputs: shared_outs,
            runtime_ms: 15,
            ..Default::default()
        };

        // Single branch alone is insufficient when oracle is absent
        assert_eq!(
            analyze_cross_branch_votes(&[(0, &ev1, "code1")]),
            CrossBranchVerdict::InsufficientBranches { passing_count: 1 }
        );

        // Two distinct branches agreeing 100% reach unanimous consensus and pick faster branch
        assert_eq!(
            analyze_cross_branch_votes(&[(0, &ev1, "code1"), (1, &ev2, "code2")]),
            CrossBranchVerdict::UnanimousConsensus {
                winner_idx: 1,
                agreeing_count: 2,
            }
        );
    }

    #[tokio::test]
    async fn adaptive_escalation_trigger_logic_and_wave2_end_to_end() {
        // 1. Unit-test pure trigger logic across all branches
        let verified_ev = VerificationOutcome {
            public_all: true,
            oracle_all: true,
            tle_passed: true,
            verified_all: true,
            ..Default::default()
        };
        let unverified_ev = VerificationOutcome {
            public_all: false,
            tle_passed: true,
            verified_all: false,
            ..Default::default()
        };
        assert_eq!(
            should_escalate_to_wave2(false, true, true, 4, &unverified_ev, false, false).0,
            false
        );
        assert_eq!(
            should_escalate_to_wave2(true, true, true, 4, &verified_ev, false, false),
            (false, "wave1_oracle_verified")
        );
        assert_eq!(
            should_escalate_to_wave2(true, true, true, 4, &unverified_ev, false, false),
            (true, "wave1_failed_oracle_or_tle")
        );
        // No oracle: single branch passing without consensus MUST escalate!
        assert_eq!(
            should_escalate_to_wave2(true, true, false, 4, &verified_ev, false, false),
            (true, "wave1_unverified_single_or_no_consensus")
        );
        // No oracle: unanimous cross-branch consensus skips Wave 2!
        assert_eq!(
            should_escalate_to_wave2(true, true, false, 4, &verified_ev, true, false),
            (false, "wave1_cross_branch_consensus")
        );
        // No oracle: adjudicator resolved skips Wave 2!
        assert_eq!(
            should_escalate_to_wave2(true, true, false, 4, &verified_ev, false, true),
            (false, "wave1_adjudicator_resolved")
        );

        // 2. End-to-end mock HTTP test: Wave 1 (Strategies A-D) emits wrong code ->
        //    automatically escalates to Wave 2 (Strategies E-H at `--effort xhigh`, `max_tokens=8192`),
        //    which solves the problem and sums honest telemetry across Wave 1 + Wave 2!
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let saw_xhigh = Arc::new(AtomicBool::new(false));
        let saw_xhigh_srv = Arc::clone(&saw_xhigh);

        let server = tokio::spawn(async move {
            for _ in 0..20 {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let flag = Arc::clone(&saw_xhigh_srv);
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 32768];
                    let n = socket.read(&mut buf).await.unwrap_or(0);
                    let req_str = String::from_utf8_lossy(&buf[..n]).to_string();

                    let is_wave2 = req_str.contains("Strategy E")
                        || req_str.contains("Strategy F")
                        || req_str.contains("Strategy G")
                        || req_str.contains("Strategy H");
                    if is_wave2
                        && req_str.contains("\"reasoning_effort\":\"high\"")
                        && req_str.contains("\"max_tokens\":8192")
                    {
                        flag.store(true, Ordering::SeqCst);
                    }

                    let code = if req_str.contains("Strategy E") {
                        "```python\nimport sys\na, b = map(int, sys.stdin.read().split())\nprint(a + b)\n```"
                    } else {
                        "```python\nimport sys\na, b = map(int, sys.stdin.read().split())\nprint(a - b)\n```"
                    };

                    let resp_json = serde_json::json!({
                        "choices": [{
                            "message": {"content": code, "reasoning_content": "trace"},
                            "finish_reason": "stop"
                        }],
                        "usage": {
                            "prompt_tokens": 100,
                            "completion_tokens": 40,
                            "completion_tokens_details": {"reasoning_tokens": 12}
                        }
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_json}",
                        resp_json.len()
                    );
                    let _ = socket.write_all(resp.as_bytes()).await;
                });
            }
        });

        let td = tempfile::tempdir().unwrap();
        let prob_path = td.path().join("problem.md");
        let tests_path = td.path().join("public_tests.json");
        let out_path = td.path().join("solution.py");
        std::fs::write(&prob_path, "Read a and b and print a + b.\n").unwrap();
        std::fs::write(&tests_path, r#"[{"input":"2 3\n","output":"5\n"}]"#).unwrap();

        let cli = SolveCli {
            problem: prob_path,
            public_tests: Some(tests_path),
            verify_cmd: None,
            starter_code: None,
            func_name: None,
            test_type: TestMode::Stdin,
            output: out_path.clone(),
            report_json: None,
            parallel: 2,
            max_rounds: 1,
            oracle: false,
            lean: true,
            stage2: false,
            adaptive_escalate: true,
            escalate_timeout_secs: 60,
            max_concurrency: 0,
            base_url: format!("http://{addr}"),
            model: "mock-model".into(),
            api_key: String::new(),
            effort: SolveEffort::Low,
            escalate_effort: SolveEffort::High,
            timeout_secs: 15,
            tle_ms: 1500,
            python_bin: "python3".into(),
            json: false,
        };

        let report = execute_solve(&cli).await.unwrap();
        server.abort();

        assert!(report.wave2_escalated);
        assert!(report.wave2_report.escalated);
        assert!(report.wave2_report.improved);
        assert!(saw_xhigh.load(Ordering::SeqCst), "Wave 2 must send high + max_tokens=8192");
        assert!(report.verified_all);
        assert_eq!(report.winning_branch, "branch_e");
        assert_eq!(report.branch_reports.len(), 4); // 2 Wave 1 + 2 Wave 2
        // Honest telemetry: total equals sum of all branch_reports (no double-counting wave2_report!)
        let sum_pt: u64 = report.branch_reports.iter().map(|b| b.prompt_tokens).sum();
        assert_eq!(report.prompt_tokens, sum_pt);
        assert_eq!(
            report.harness_label,
            "harness-assisted (native Rust hanzo-gen solve v2 --lean --adaptive-escalate)"
        );
    }

    #[tokio::test]
    async fn validate_oracle_salvages_truncated_tail_and_synthesizes_fallback_fuzz_inputs() {
        let td = tempfile::tempdir().unwrap();
        let tests = vec![
            PublicTestCase {
                input: "[1, 2, 3]\n".into(),
                output: "6\n".into(),
                testtype: Some("functional".into()),
            },
            PublicTestCase {
                input: "[10, -2]\n".into(),
                output: "8\n".into(),
                testtype: Some("functional".into()),
            },
        ];

        let truncated_oracle = r#"
UNIQUE_OUTPUT = True
def brute(nums):
    return sum(nums)
def gen_small_cases(seed=42):
    rng = random.Random(seed)
    cases = [([0],), ([1, -1],)]
    for _ in range(25):
        n = rng.randint(1, 6)
        cases.append(([rng.randint(-10, 10) for _ in range(n)],))
    return cases
def gen_max_cases():
    cases = [
        ([1000000, -1000000, 100000
"#;
        let rep = validate_oracle_code("python3", td.path(), truncated_oracle, &tests, true).await;
        assert!(rep.oracle_valid, "expected salvaged oracle_valid, err={:?}", rep.error);
        assert!(rep.n_oracle_pairs >= 20, "n_oracle_pairs={}", rep.n_oracle_pairs);
        assert!(!rep.max_valid, "truncated gen_max_cases must not claim max_valid");
        assert!(
            rep.error.as_deref().unwrap_or("").contains("SyntaxError"),
            "must still surface SyntaxError so Stage 0 retries for max_cases: {:?}",
            rep.error
        );

        let td2 = tempfile::tempdir().unwrap();
        let broken_oracle = "def brute(nums):\n    x = [1, 2, 3\n";
        let rep2 = validate_oracle_code("python3", td2.path(), broken_oracle, &tests, true).await;
        assert!(!rep2.oracle_valid);
        assert!(
            rep2.n_small_inputs >= 12,
            "expected fallback mutant small_inputs >= 12, got {}",
            rep2.n_small_inputs
        );
        assert!(td2.path().join("small_inputs.pkl").exists());
    }

    #[test]
    fn extract_code_block_with_meta_flags_unclosed_fence_truncation() {
        let closed = "```python\ndef f(x):\n    return x\n```\n";
        let (c1, u1) = extract_code_block_with_meta(closed);
        assert_eq!(c1, "def f(x):\n    return x");
        assert!(!u1);

        let truncated = "```python\ndef f(x):\n    arr = [1, 2, 3";
        let (c2, u2) = extract_code_block_with_meta(truncated);
        assert!(c2.contains("arr = [1, 2, 3"));
        assert!(u2, "unclosed fence must be flagged as truncated");
    }

    #[test]
    fn served_model_is_taken_from_the_endpoint_payload() {
        let body = r#"{"model":"endpoint-reported-id","choices":[{"message":{"content":"x"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":1}}"#;
        let _ = parse_non_streaming_completion(body, 0, Duration::from_millis(1));
        assert!(SERVED_MODELS
            .lock()
            .unwrap()
            .iter()
            .any(|m| m == "endpoint-reported-id"));
    }

    #[tokio::test]
    async fn build_oracle_pairs_skips_slow_input_via_per_case_timeout_and_sorts_smallest_first() {
        let td = tempfile::tempdir().unwrap();
        let tests = vec![
            PublicTestCase {
                input: "[1, 2]\n".into(),
                output: "3\n".into(),
                testtype: Some("functional".into()),
            },
        ];
        // Deliberately place a hanging/slow input FIRST (and large) before 25 fast small inputs!
        // Without per-case SIGALRM timeout + smallest-first sort, this would hit the 9s timeout and return 0 pairs.
        let gen_code = r#"
def gen_boundary_cases():
    return [([999] * 50,), ([0],), ([1],), ([-5],)]
def gen_small_cases(seed=42):
    rng = random.Random(seed)
    return [([rng.randint(-5, 5) for _ in range(rng.randint(1, 4))],) for _ in range(25)]
def gen_max_cases():
    return [([1] * 1000,), ([2] * 1000,), ([3] * 1000,)]
"#;
        let oracle_code = r#"
import time
UNIQUE_OUTPUT = True
def brute(nums):
    if len(nums) >= 40:
        time.sleep(15.0)
    return sum(nums)
"#;
        let (n_bnd, n_sm, n_mx, gen_err) =
            validate_gen_cases_code("python3", td.path(), gen_code, &tests, true).await;
        assert!(gen_err.is_none(), "gen_err={gen_err:?}");
        assert_eq!(n_bnd, 4);
        assert!(n_sm >= 20);
        assert_eq!(n_mx, 3, "must preserve all 3 adversarial max_cases");

        let pub_val =
            validate_oracle_pub_code("python3", td.path(), oracle_code, &tests, true).await;
        assert!(pub_val.pub_all);
        std::fs::write(
            td.path().join("oracle_mod.py"),
            format!("{PY_STAGE0_PREAMBLE}{oracle_code}\n"),
        )
        .unwrap();

        let (n_pairs, pair_err) = build_oracle_pairs("python3", td.path(), true).await;
        assert!(pair_err.is_none(), "pair_err={pair_err:?}");
        assert!(
            n_pairs >= 20,
            "per-case SIGALRM must skip the single 15s hanging input and keep >= 20 valid pairs, got {n_pairs}"
        );
    }

    #[test]
    fn detect_suspect_oracle_consensus_catches_unanimous_branch_disagreement() {
        let mk_fail = |inp: &str, got: &str, exp: &str| VerificationOutcome {
            public_all: true,
            oracle_valid: true,
            oracle_all: false,
            oracle_first_mismatch: Some((inp.into(), got.into(), exp.into())),
            ..Default::default()
        };
        let b1 = mk_fail("([[-1000]],)", "0", "-1000");
        let b2 = mk_fail("([[-1000]],)", "0", "-1000");
        let b3 = mk_fail("([[-1000]],)", "0", "-1000");
        let b4 = mk_fail("([[0, -1000]],)", "0", "-1000");

        let hit = detect_suspect_oracle_consensus(&[
            (&b1, "c1"),
            (&b2, "c2"),
            (&b3, "c3"),
            (&b4, "c4"),
        ]);
        assert_eq!(
            hit,
            Some(("([[-1000]],)".into(), "0".into(), "-1000".into(), 3))
        );

        // If ANY branch passed the oracle 100%, NEVER flag the oracle as suspect!
        let b_ok = VerificationOutcome {
            public_all: true,
            oracle_valid: true,
            oracle_all: true,
            ..Default::default()
        };
        assert_eq!(
            detect_suspect_oracle_consensus(&[(&b1, "c1"), (&b2, "c2"), (&b3, "c3"), (&b_ok, "ok")]),
            None
        );
    }

    #[test]
    fn select_diverse_extra_disagreements_includes_nontrivial_midsize_case() {
        let diffs = vec![
            DisagreementCase {
                case_idx: 0,
                input_repr: "(1, 1, [0], [1])".into(),
                output_a: "0".into(),
                output_b: "1".into(),
                input_bytes: 16,
            },
            DisagreementCase {
                case_idx: 1,
                input_repr: "(2, 1, [0], [1])".into(),
                output_a: "1".into(),
                output_b: "2".into(),
                input_bytes: 16,
            },
            DisagreementCase {
                case_idx: 2,
                input_repr: "(3, 1, [0], [2])".into(),
                output_a: "1".into(),
                output_b: "2".into(),
                input_bytes: 16,
            },
            DisagreementCase {
                case_idx: 3,
                input_repr: "(10, 2, [0, 2, 5, 8], [1, 4, 6, 10])".into(),
                output_a: "6".into(),
                output_b: "7".into(),
                input_bytes: 36,
            },
            DisagreementCase {
                case_idx: 4,
                input_repr: "(15, 3, [0, 1, 3, 6, 9], [1, 2, 5, 8, 12])".into(),
                output_a: "8".into(),
                output_b: "9".into(),
                input_bytes: 42,
            },
        ];
        let extra = select_diverse_extra_disagreements(&diffs);
        assert_eq!(extra.len(), 2);
        assert!(
            extra.iter().any(|d| d.input_bytes >= 32),
            "must include a non-trivial structural disagreement beyond N=1 clones: {extra:?}"
        );
    }

    #[tokio::test]
    async fn wave2_round1_first_scheduling_prevents_branch_starvation() {
        // With `max_concurrency = 1` and 4 branches (`e, f, g, h`) + `max_rounds = 2`,
        // `round1_first = true` MUST run all 4 branches' Round 1 before ANY branch runs Round 2!
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let call_order = Arc::new(Mutex::new(Vec::<String>::new()));
        let order_srv = Arc::clone(&call_order);

        let server = tokio::spawn(async move {
            for _ in 0..16 {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let ord = Arc::clone(&order_srv);
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 32768];
                    let n = socket.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]).to_string();
                    let tag = if req.contains("Previous code (Round 1)") {
                        "R2"
                    } else if req.contains("Strategy H") {
                        "R1_H"
                    } else if req.contains("Strategy E") {
                        "R1_E"
                    } else if req.contains("Strategy F") {
                        "R1_F"
                    } else if req.contains("Strategy G") {
                        "R1_G"
                    } else {
                        "OTHER"
                    };
                    ord.lock().unwrap().push(tag.to_string());

                    // Always return wrong code so every branch wants to enter Round 2
                    let code = "```python\nprint(-999)\n```";
                    let resp_json = serde_json::json!({
                        "choices": [{
                            "message": {"content": code},
                            "finish_reason": "stop"
                        }],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5}
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_json}",
                        resp_json.len()
                    );
                    let _ = socket.write_all(resp.as_bytes()).await;
                });
            }
        });

        let td = tempfile::tempdir().unwrap();
        let stage0_dir = td.path().join("stage0");
        std::fs::create_dir_all(&stage0_dir).unwrap();
        let tests = vec![PublicTestCase {
            input: "1 2\n".into(),
            output: "3\n".into(),
            testtype: Some("stdin".into()),
        }];
        let client = build_http_client(false, Duration::from_secs(15)).unwrap();
        let sem = Arc::new(tokio::sync::Semaphore::new(1));
        let cli = SolveCli {
            problem: td.path().join("p.md"),
            public_tests: None,
            verify_cmd: None,
            starter_code: None,
            func_name: None,
            test_type: TestMode::Stdin,
            output: td.path().join("out.py"),
            report_json: None,
            parallel: 4,
            max_rounds: 2,
            oracle: false,
            lean: true,
            stage2: false,
            adaptive_escalate: true,
            escalate_timeout_secs: 60,
            max_concurrency: 1,
            base_url: format!("http://{addr}"),
            model: "mock".into(),
            api_key: String::new(),
            effort: SolveEffort::Low,
            escalate_effort: SolveEffort::High,
            timeout_secs: 15,
            tle_ms: 1500,
            python_bin: "python3".into(),
            json: false,
        };

        let out = run_branch_wave(
            &client,
            &resolve_chat_url(&cli.base_url),
            &cli,
            SOLVER_SYSTEM_PROMPT_LEAN,
            "PROBLEM:\nAdd two ints",
            &tests,
            false,
            "",
            &stage0_dir,
            td.path(),
            false,
            false,
            0,
            false,
            WaveConfig {
                strategies: wave2_hard_branch_strategies(4),
                branch_idx_offset: 4,
                max_rounds: 2,
                effort_r1: SolveEffort::High,
                effort_r2: SolveEffort::High,
                effort_r3: SolveEffort::High,
                max_tokens_r1: 256,
                max_tokens_r2: 256,
                max_tokens_r3: 256,
                think_r1_override: Some(900),
                think_r2: 750,
                think_r3: 750,
                budget: Duration::from_secs(60),
                call_cap_r1: Duration::from_secs(30),
                call_cap_repair: Duration::from_secs(30),
                include_formal_checklist: false,
                wave_hint: None,
                seed_repair: None,
                round1_first: true,
            },
            Some(&sem),
        )
        .await
        .unwrap();
        server.abort();

        let order = call_order.lock().unwrap().clone();
        assert_eq!(out.branches.len(), 4);
        assert!(order.len() >= 4, "expected >= 4 calls, got {order:?}");
        assert!(
            order[..4].iter().all(|t| t.starts_with("R1_")),
            "all 4 branches MUST complete Round 1 before any Round 2 call runs: {order:?}"
        );
    }

    #[tokio::test]
    async fn max_scale_constraint_inference_and_toy_max_case_rejection() {
        let prob = "Given an array nums.\nConstraints:\n- 1 <= nums.length <= 10^5\n- 1 <= nums[i] <= 10^9\n";
        assert_eq!(infer_expected_max_scale(prob), Some(100_000));

        let prob2 = "Constraints:\n1 <= n <= 2 * 10^5\n-10^9 <= arr[i] <= 10^9\n";
        assert_eq!(infer_expected_max_scale(prob2), Some(200_000));

        let prob_small = "Constraints:\n1 <= nums.length <= 50\n1 <= nums[i] <= 10^9\n";
        assert_eq!(infer_expected_max_scale(prob_small), None);

        let td = tempfile::tempdir().unwrap();
        let tests = vec![PublicTestCase {
            input: "[1, 2, 3]\n".into(),
            output: "6\n".into(),
            testtype: Some("functional".into()),
        }];

        let toy_gen = r#"
def gen_boundary_cases():
    return [([0],), ([1],)]
def gen_small_cases(seed=42):
    return [([1, 2],), ([3, 4],)]
def gen_max_cases():
    return [([1] * 20,), ([i for i in range(20)],)]
"#;
        let (_b, _s, n_mx, scale_ok, err) = validate_gen_cases_code_with_scale(
            "python3",
            td.path(),
            toy_gen,
            &tests,
            true,
            Some(100_000),
        )
        .await;
        assert_eq!(n_mx, 2);
        assert!(!scale_ok, "toy N=20 max_cases must be rejected for 10^5 constraint");
        assert!(err.as_deref().unwrap_or("").contains("max_cases too small"));

        let real_gen = r#"
def gen_boundary_cases():
    return [([0],), ([1],)]
def gen_small_cases(seed=42):
    return [([1, 2],), ([3, 4],)]
def gen_max_cases():
    return [([7] * 100000,), ([i if i % 2 == 0 else -i for i in range(100000)],)]
"#;
        let (_b2, _s2, n_mx2, scale_ok2, err2) = validate_gen_cases_code_with_scale(
            "python3",
            td.path(),
            real_gen,
            &tests,
            true,
            Some(100_000),
        )
        .await;
        assert_eq!(n_mx2, 2);
        assert!(scale_ok2, "true 10^5 max_cases must pass scale check, err={err2:?}");
        assert!(err2.is_none());
    }

    #[tokio::test]
    async fn three_attempt_oracle_escalation_recovers_on_high_attempt3() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let attempt_counter = Arc::new(AtomicUsize::new(0));
        let saw_high_checklist = Arc::new(AtomicBool::new(false));
        let cnt_srv = Arc::clone(&attempt_counter);
        let flag_srv = Arc::clone(&saw_high_checklist);

        let server = tokio::spawn(async move {
            for _ in 0..6 {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let cnt = Arc::clone(&cnt_srv);
                let flag = Arc::clone(&flag_srv);
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 32768];
                    let n = socket.read(&mut buf).await.unwrap_or(0);
                    let req_str = String::from_utf8_lossy(&buf[..n]).to_string();
                    let idx = cnt.fetch_add(1, Ordering::SeqCst);

                    if idx == 2
                        && req_str.contains("\"reasoning_effort\":\"high\"")
                        && req_str.contains("FORMAL SPEC & INVARIANT CHECKLIST")
                    {
                        flag.store(true, Ordering::SeqCst);
                    }
                    let code = if idx < 2 {
                        "```python\nUNIQUE_OUTPUT = True\ndef brute(nums):\n    return sum(nums) + 1\n```"
                    } else {
                        "```python\nUNIQUE_OUTPUT = True\ndef brute(nums):\n    return sum(nums)\n```"
                    };
                    let resp_json = serde_json::json!({
                        "choices": [{
                            "message": {"content": code, "reasoning_content": "trace"},
                            "finish_reason": "stop"
                        }],
                        "usage": {"prompt_tokens": 80, "completion_tokens": 30}
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_json}",
                        resp_json.len()
                    );
                    let _ = socket.write_all(resp.as_bytes()).await;
                });
            }
        });

        let td = tempfile::tempdir().unwrap();
        let tests = vec![PublicTestCase {
            input: "[1, 2, 3]\n".into(),
            output: "6\n".into(),
            testtype: Some("functional".into()),
        }];
        let client = build_http_client(false, Duration::from_secs(15)).unwrap();
        let url = format!("http://{addr}/v1/chat/completions");
        let res = run_stage0_oracle_only(
            &client,
            &url,
            "",
            "mock-model",
            "python3",
            td.path(),
            "Return sum(nums).",
            &tests,
            true,
            "totalSum",
            SolveEffort::High,
            Duration::from_secs(45),
            None,
        )
        .await;
        server.abort();

        assert!(res.pub_all, "3rd high-effort attempt must recover oracle");
        assert!(res.repaired);
        assert_eq!(res.attempts, 3);
        assert!(saw_high_checklist.load(Ordering::SeqCst));
    }

    #[test]
    fn wave2_paradigm_switch_hint_surfaces_minimal_counterexamples() {
        let br = BranchInternalResult {
            report: BranchReport {
                branch_idx: 0,
                branch_id: "branch_a".into(),
                ..Default::default()
            },
            best_code: "def f(): pass".into(),
            best_eval: VerificationOutcome {
                feedback: "Public tests ALL PASSED (2/2), but differential oracle passed only 10/350.\nSmallest failing counterexamples:\n- Counterexample 0: input=([1,2],) expected=3 got=2".into(),
                ..Default::default()
            },
            first_oracle_mismatch_code: None,
        };
        let hint = build_wave2_paradigm_switch_hint(&[br], 0).unwrap();
        assert!(hint.contains("COUNTEREXAMPLE-GUIDED PARADIGM SWITCH"));
        assert!(hint.contains("Counterexample 0"));
        assert!(hint.contains("abandon that flawed assumption"));
    }

    #[tokio::test]
    async fn stage0_gen_cases_prompt_enforces_small_n_huge_value_mod_regime() {
        let tests = vec![PublicTestCase {
            input: "[1, 2, 3]\n".into(),
            output: "6\n".into(),
            testtype: Some("functional".into()),
        }];
        let prob = "Return sum(a[i]*a[j]) mod (10^9 + 7).\nConstraints:\n1 <= n <= 10^5\n-10^9 <= a[i] <= 10^9\n";

        // 1. Both functional and stdin generator prompts MUST mandate dual regimes in `gen_small_cases`:
        //    tiny-value N<=8 AND small-N (N<=8) huge-value (10^8..10^9, MOD 10^9+7, negative extremes,
        //    N=1, all-equal, all-zero, strictly increasing/decreasing).
        for is_func in [true, false] {
            let prompt =
                build_gen_cases_prompt(prob, &tests, is_func, "solveMod", Some(100_000), "", "");
            assert!(prompt.contains("TWO MANDATORY REGIMES"), "is_func={is_func}");
            assert!(prompt.contains("10^8..10^9"), "is_func={is_func}");
            assert!(prompt.contains("10^9+7"), "is_func={is_func}");
            assert!(prompt.contains("negative extremes"), "is_func={is_func}");
            assert!(prompt.contains("boundary `N=1`"), "is_func={is_func}");
            assert!(prompt.contains("all-equal"), "is_func={is_func}");
            assert!(prompt.contains("all-zero"), "is_func={is_func}");
            assert!(prompt.contains("strictly increasing"), "is_func={is_func}");
            assert!(prompt.contains("strictly decreasing"), "is_func={is_func}");
        }

        // 2. End-to-end Stage 0 validation: small-N huge-value cases MUST NOT be dropped by the 350 cap
        //    and MUST catch a MOD 10^9+7 bug that passes 100% of tiny-value inputs (lcbv6_3737 pattern).
        let td = tempfile::tempdir().unwrap();
        let gen_code = r#"
def gen_boundary_cases():
    return [([0],), ([10**9],), ([10**9, 10**9],), ([999999937, 999999937, 999999937],)]
def gen_small_cases(seed=42):
    rng = random.Random(seed)
    cases = []
    # 340 tiny-value cases (N up to 8)
    for _ in range(340):
        n = rng.randint(1, 8)
        cases.append(([rng.randint(1, 5) for _ in range(n)],))
    # 40 small-N (N<=4) huge-value cases triggering MOD 10^9+7
    for _ in range(40):
        n = rng.randint(2, 4)
        cases.append(([rng.randint(10**8, 10**9) for _ in range(n)],))
    return cases
def gen_max_cases():
    return [([10**9] * 1000,)]
"#;
        let oracle_code = r#"
UNIQUE_OUTPUT = True
MOD = 10**9 + 7
def brute(nums):
    return sum(nums) % MOD
"#;
        let (n_bnd, n_sm, n_mx, err) =
            validate_gen_cases_code("python3", td.path(), gen_code, &tests, true).await;
        assert!(err.is_none(), "err={err:?}");
        assert_eq!(n_bnd, 4);
        assert!(n_sm >= 100);
        assert_eq!(n_mx, 1);

        let pub_val =
            validate_oracle_pub_code("python3", td.path(), oracle_code, &tests, true).await;
        assert!(pub_val.pub_all);
        std::fs::write(
            td.path().join("oracle_mod.py"),
            format!("{PY_STAGE0_PREAMBLE}{oracle_code}\n"),
        )
        .unwrap();
        let (n_pairs, pair_err) = build_oracle_pairs("python3", td.path(), true).await;
        assert!(pair_err.is_none(), "pair_err={pair_err:?}");
        assert!(n_pairs >= 100);

        // Candidate forgetting `% (10**9 + 7)` passes all tiny-value cases, but MUST be caught by
        // the small-N huge-value oracle pairs!
        let missing_mod_sol = "class Solution:\n    def solveMod(self, nums):\n        return sum(nums)\n";
        let ev_bad = verify_functional_candidate(
            "python3",
            td.path(),
            missing_mod_sol,
            "solveMod",
            true,
            true,
            1500,
            None,
        )
        .await;
        assert!(ev_bad.public_all);
        assert!(!ev_bad.oracle_all, "huge-value small-N oracle pair must catch missing MOD 10^9+7");
    }

    #[tokio::test]
    async fn cross_branch_differential_probe_catches_disagreement_when_oracle_pairs_zero() {
        // 1. Direct unit test (functional mode): NO small_inputs.pkl at all (`oracle_pairs == 0`),
        //    two branches BOTH pass 2/2 public tests, yet disagree on perturbed public inputs!
        let td = tempfile::tempdir().unwrap();
        let stage0 = td.path().join("stage0");
        std::fs::create_dir_all(&stage0).unwrap();
        let pub_tests = vec![
            PublicTestCase {
                input: "[1, 2, 3]\n".into(),
                output: "6\n".into(),
                testtype: Some("functional".into()),
            },
            PublicTestCase {
                input: "[2, 4, 6]\n".into(),
                output: "12\n".into(),
                testtype: Some("functional".into()),
            },
        ];
        // Branch A has a hidden bug when nums is NOT strictly increasing (e.g. reversed/negative/equal)
        let code_a = "class Solution:\n    def totalVal(self, nums):\n        if nums == sorted(nums) and len(set(nums)) == len(nums):\n            return sum(nums)\n        return 38846\n";
        // Branch B computes the true sum
        let code_b = "class Solution:\n    def totalVal(self, nums):\n        return sum(nums)\n";

        let probe = probe_cross_branch_disagreements(
            "python3",
            &stage0,
            td.path(),
            &pub_tests,
            true,
            "totalVal",
            1500,
            &[
                ProbeCandidate {
                    branch_idx: 0,
                    code: code_a,
                    tle_passed: true,
                    runtime_ms: 10,
                },
                ProbeCandidate {
                    branch_idx: 1,
                    code: code_b,
                    tle_passed: true,
                    runtime_ms: 12,
                },
            ],
        )
        .await
        .unwrap();

        assert!(probe.probed_inputs >= 10, "must synthesize perturbed public inputs");
        let (a_idx, b_idx, minimal, _extra) = probe
            .disagreement
            .expect("must detect disagreement between two public-passing branches when oracle_pairs == 0");
        assert_eq!((a_idx, b_idx), (0, 1));
        assert_eq!(minimal.output_a, "38846");
        assert_ne!(minimal.output_a, minimal.output_b);

        // 2. Direct unit test (stdin mode): NO small_inputs.json, only public tests -> perturbed stdin catches bug!
        let td_in = tempfile::tempdir().unwrap();
        let stage0_in = td_in.path().join("stage0");
        std::fs::create_dir_all(&stage0_in).unwrap();
        let stdin_tests = vec![
            PublicTestCase {
                input: "3\n1 2 3\n".into(),
                output: "6\n".into(),
                testtype: Some("stdin".into()),
            },
            PublicTestCase {
                input: "3\n2 4 6\n".into(),
                output: "12\n".into(),
                testtype: Some("stdin".into()),
            },
        ];
        let stdin_a = "import sys\ndata = list(map(int, sys.stdin.read().split()))\nn, arr = data[0], data[1:]\nprint(sum(arr) if arr == sorted(arr) and len(set(arr)) == len(arr) else 38846)\n";
        let stdin_b = "import sys\ndata = list(map(int, sys.stdin.read().split()))\nprint(sum(data[1:]))\n";
        let probe_in = probe_cross_branch_disagreements(
            "python3",
            &stage0_in,
            td_in.path(),
            &stdin_tests,
            false,
            "",
            1500,
            &[
                ProbeCandidate {
                    branch_idx: 0,
                    code: stdin_a,
                    tle_passed: true,
                    runtime_ms: 10,
                },
                ProbeCandidate {
                    branch_idx: 1,
                    code: stdin_b,
                    tle_passed: false, // Even if challenger failed TLE, probe still catches bug in branch_a!
                    runtime_ms: 2000,
                },
            ],
        )
        .await
        .unwrap();
        let (ia, ib, min_in, _) = probe_in
            .disagreement
            .expect("stdin probe must catch disagreement even when small_inputs is absent");
        assert_eq!((ia, ib), (0, 1));
        assert_eq!(min_in.output_a, "38846");
        assert_ne!(min_in.output_a, min_in.output_b);

        // 3. End-to-end mock HTTP `execute_solve` with `--oracle` where Stage-0 oracle fails
        //    (`oracle_pairs == 0`) AND `gen_cases.py` returns empty -> Fix 4B probes perturbed
        //    public inputs, catches `branch_a` (38846) vs `branch_b` (-7652 / exact), triggers the
        //    Adjudicator with those exact disagreeing outputs, and ships the adjudicated fix!
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let saw_adjudicator_diff = Arc::new(AtomicBool::new(false));
        let saw_adj_srv = Arc::clone(&saw_adjudicator_diff);

        let server = tokio::spawn(async move {
            for _ in 0..24 {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let adj_flag = Arc::clone(&saw_adj_srv);
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 65536];
                    let n = socket.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]).to_string();

                    let code = if req.contains("MATHEMATICAL DISAGREEMENT ADJUDICATION") {
                        if req.contains("38846") {
                            adj_flag.store(true, Ordering::SeqCst);
                        }
                        "```python\nimport sys\ndata = list(map(int, sys.stdin.read().split()))\nprint(sum(data[1:]))\n```"
                    } else if req.contains("gen_boundary_cases") || req.contains("UNIQUE_OUTPUT") {
                        // Simulate Stage-0 failure -> `oracle_valid == false`, `oracle_pairs == 0`, no small_inputs!
                        "no code"
                    } else if req.contains("Strategy A") {
                        // Buggy branch_a: passes 2/2 public tests, outputs 38846 on non-strictly-increasing
                        "```python\nimport sys\ndata = list(map(int, sys.stdin.read().split()))\narr = data[1:]\nprint(sum(arr) if arr == sorted(arr) and len(set(arr)) == len(arr) else 38846)\n```"
                    } else {
                        // Correct branch_b: passes 2/2 public tests and all perturbed inputs
                        "```python\nimport sys\ndata = list(map(int, sys.stdin.read().split()))\nprint(sum(data[1:]))\n```"
                    };

                    let resp_json = serde_json::json!({
                        "choices": [{
                            "message": {"content": code},
                            "finish_reason": "stop"
                        }],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 25}
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_json}",
                        resp_json.len()
                    );
                    let _ = socket.write_all(resp.as_bytes()).await;
                });
            }
        });

        let td_e2e = tempfile::tempdir().unwrap();
        let prob_path = td_e2e.path().join("p.md");
        let tests_path = td_e2e.path().join("pub.json");
        let out_path = td_e2e.path().join("sol.py");
        std::fs::write(&prob_path, "Read N and N integers from stdin and print their sum.\n").unwrap();
        std::fs::write(
            &tests_path,
            serde_json::to_string(&stdin_tests).unwrap(),
        )
        .unwrap();

        let cli = SolveCli {
            problem: prob_path,
            public_tests: Some(tests_path),
            verify_cmd: None,
            starter_code: None,
            func_name: None,
            test_type: TestMode::Stdin,
            output: out_path.clone(),
            report_json: None,
            parallel: 2,
            max_rounds: 1,
            oracle: true,
            lean: true,
            stage2: false,
            adaptive_escalate: false,
            escalate_timeout_secs: 60,
            max_concurrency: 0,
            base_url: format!("http://{addr}"),
            model: "mock".into(),
            api_key: String::new(),
            effort: SolveEffort::Low,
            escalate_effort: SolveEffort::High,
            timeout_secs: 20,
            tle_ms: 1500,
            python_bin: "python3".into(),
            json: false,
        };

        let rep = execute_solve(&cli).await.unwrap();
        server.abort();

        assert!(!rep.oracle_valid);
        assert_eq!(rep.stage0_report.n_oracle_pairs, 0);
        assert!(
            rep.adjudicator_ran,
            "Adjudicator MUST trigger via Fix 4B differential probe when oracle_pairs == 0 and >=2 branches disagree"
        );
        assert!(rep.adjudicator_resolved);
        assert!(
            saw_adjudicator_diff.load(Ordering::SeqCst),
            "Adjudicator prompt must include the exact disagreeing output 38846"
        );
        assert!(rep.winning_branch.starts_with("adjudicator("));
        let final_code = std::fs::read_to_string(&out_path).unwrap();
        assert!(!final_code.contains("38846"), "buggy branch_a must be replaced by adjudicated solution");
    }

    #[tokio::test]
    async fn dual_oracle_cross_check_agrees_and_certifies_clean_oracle() {
        let prob = "Given an integer array nums and integer k, return the sum of all elements x in nums with x <= k.\n";
        let tests = vec![
            PublicTestCase {
                input: "[1, 2, 3]\n5\n".into(),
                output: "6\n".into(),
                testtype: Some("functional".into()),
            },
            PublicTestCase {
                input: "[10, 20]\n15\n".into(),
                output: "10\n".into(),
                testtype: Some("functional".into()),
            },
        ];

        // 1. Prompt builder takes ONLY raw problem + public examples (never brute_a) and requests
        //    a paradigm-diverse literal `brute_b` scrutinizing inequalities, negatives, boundaries, and modulo.
        for is_func in [true, false] {
            let prompt = build_second_independent_oracle_prompt(prob, &tests, is_func, "sumLeq");
            assert!(prompt.contains("def brute_b("), "is_func={is_func}");
            assert!(prompt.contains("DIFFERENT naive paradigm"), "is_func={is_func}");
            assert!(prompt.contains("<` vs non-strict `<=`"), "is_func={is_func}");
            assert!(prompt.contains("NEGATIVE VALUES"), "is_func={is_func}");
            assert!(prompt.contains("BOUNDARY CONDITIONS"), "is_func={is_func}");
            assert!(prompt.contains("MODULO RULES"), "is_func={is_func}");
            assert!(prompt.contains(prob.trim()), "is_func={is_func}");
        }

        // 2. Zero-Easy-overhead trigger logic
        let verified_ev = VerificationOutcome {
            public_all: true,
            oracle_valid: true,
            oracle_all: true,
            tle_passed: true,
            verified_all: true,
            ..Default::default()
        };
        let failed_ev = VerificationOutcome {
            public_all: true,
            oracle_valid: true,
            oracle_all: false,
            tle_passed: true,
            verified_all: false,
            ..Default::default()
        };
        assert_eq!(
            should_trigger_dual_oracle_crosscheck(true, &verified_ev, false, false),
            (false, "wave1_unanimous_fast_consensus")
        );
        assert_eq!(
            should_trigger_dual_oracle_crosscheck(false, &failed_ev, true, true),
            (false, "oracle_not_valid")
        );
        assert_eq!(
            should_trigger_dual_oracle_crosscheck(true, &failed_ev, true, false),
            (true, "wave2_escalation_contentious")
        );
        assert_eq!(
            should_trigger_dual_oracle_crosscheck(true, &verified_ev, false, true),
            (true, "branch_disagreed_with_brute_a")
        );

        // 3. Verdict parser checks bottom-up and ignores <think> blocks
        assert_eq!(
            parse_oracle_adjudicator_verdict("<think>VERDICT: BRUTE_A</think>\nProof...\nVERDICT: BRUTE_B\n"),
            Some("B")
        );
        assert_eq!(
            parse_oracle_adjudicator_verdict("Compare VERDICT: BRUTE_B vs VERDICT: BRUTE_A.\nFinal:\nVERDICT: BRUTE_A"),
            Some("A")
        );

        // 4. Local Stage-0 clean `brute_a` + mock HTTP returning agreeing iterative `brute_b`
        let td = tempfile::tempdir().unwrap();
        let stage0 = td.path().join("stage0");
        std::fs::create_dir_all(&stage0).unwrap();
        let gen_code = r#"
def gen_boundary_cases():
    return [([5], 5), ([-5, 0, 5], 5), ([0], 0), ([5, 5, 5], 5), ([-10, -2], -2)]
def gen_small_cases(seed=42):
    rng = random.Random(seed)
    return [([rng.randint(-8, 8) for _ in range(rng.randint(1, 5))], rng.randint(-8, 8)) for _ in range(25)]
def gen_max_cases():
    return [([1] * 200, 1)]
"#;
        let brute_a = r#"
UNIQUE_OUTPUT = True
def brute(nums, k):
    # Recursive reference (clean)
    def rec(i):
        if i == len(nums):
            return 0
        return (nums[i] if nums[i] <= k else 0) + rec(i + 1)
    return rec(0)
"#;
        let (_b, _s, _m, gen_err) =
            validate_gen_cases_code("python3", &stage0, gen_code, &tests, true).await;
        assert!(gen_err.is_none(), "gen_err={gen_err:?}");
        let pv = validate_oracle_pub_code("python3", &stage0, brute_a, &tests, true).await;
        assert!(pv.pub_all);
        std::fs::write(
            stage0.join("oracle_mod.py"),
            format!("{PY_STAGE0_PREAMBLE}{brute_a}\n"),
        )
        .unwrap();
        let (n_pairs, p_err) = build_oracle_pairs("python3", &stage0, true).await;
        assert!(p_err.is_none(), "p_err={p_err:?}");
        assert!(n_pairs >= 20);

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            for _ in 0..4 {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 65536];
                    let _ = socket.read(&mut buf).await;
                    let brute_b = "```python\nUNIQUE_OUTPUT = True\ndef brute_b(nums, k):\n    total = 0\n    for x in nums:\n        if x <= k:\n            total += x\n    return total\n```";
                    let resp_json = serde_json::json!({
                        "choices": [{"message": {"content": brute_b}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 90, "completion_tokens": 35}
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_json}",
                        resp_json.len()
                    );
                    let _ = socket.write_all(resp.as_bytes()).await;
                });
            }
        });

        let client = build_http_client(false, Duration::from_secs(15)).unwrap();
        let cli = SolveCli {
            problem: td.path().join("p.md"),
            public_tests: None,
            verify_cmd: None,
            starter_code: None,
            func_name: Some("sumLeq".into()),
            test_type: TestMode::Functional,
            output: td.path().join("out.py"),
            report_json: None,
            parallel: 2,
            max_rounds: 1,
            oracle: true,
            lean: true,
            stage2: false,
            adaptive_escalate: true,
            escalate_timeout_secs: 60,
            max_concurrency: 0,
            base_url: format!("http://{addr}"),
            model: "mock".into(),
            api_key: String::new(),
            effort: SolveEffort::Low,
            escalate_effort: SolveEffort::High,
            timeout_secs: 20,
            tle_ms: 1500,
            python_bin: "python3".into(),
            json: false,
        };

        let out = cross_check_dual_oracles(
            &client,
            &resolve_chat_url(&cli.base_url),
            &cli,
            prob,
            prob,
            &tests,
            true,
            "sumLeq",
            &stage0,
            td.path(),
            Duration::from_secs(30),
            None,
        )
        .await
        .unwrap();
        server.abort();

        assert!(out.checked);
        assert!(out.oracle_dual_verified, "note={:?}", out.note);
        assert!(!out.replaced_with_brute_b);
        assert!(!out.brute_b_discarded);
        assert_eq!(out.disagreement_count, 0);
        assert!(out.compared_cases >= 20);
        assert_eq!(out.api_calls, 1, "agreeing oracles must NOT invoke Adjudicator");
    }

    #[tokio::test]
    async fn dual_oracle_cross_check_catches_poisoned_brute_a_and_replaces_with_adjudicated_brute_b()
    {
        let prob = "Given an integer array nums and integer k, return the sum of all elements x in nums with x <= k (inclusive).\n";
        // Public examples deliberately have no element equal to k so poisoned `<` passes 100% of public tests!
        let tests = vec![
            PublicTestCase {
                input: "[1, 2, 3]\n5\n".into(),
                output: "6\n".into(),
                testtype: Some("functional".into()),
            },
            PublicTestCase {
                input: "[10, 20]\n15\n".into(),
                output: "10\n".into(),
                testtype: Some("functional".into()),
            },
        ];

        // 1. Direct `cross_check_dual_oracles` test verifying `oracle_cases.pkl` rebuild using `brute_b`
        let td = tempfile::tempdir().unwrap();
        let stage0 = td.path().join("stage0");
        std::fs::create_dir_all(&stage0).unwrap();
        let gen_code = r#"
def gen_boundary_cases():
    return [([5], 5), ([-3, 0, 5], 5), ([5, 5], 5), ([0], 0), ([1, 2, 3], 3)]
def gen_small_cases(seed=42):
    rng = random.Random(seed)
    return [([rng.randint(-5, 5) for _ in range(rng.randint(1, 5))], rng.randint(-5, 5)) for _ in range(25)]
def gen_max_cases():
    return [([5] * 200, 5)]
"#;
        let poisoned_brute_a = r#"
# POISONED_BRUTE_A_SECRET_MARKER
UNIQUE_OUTPUT = True
def brute(nums, k):
    # Bug: strict `<` instead of inclusive `<=`!
    return sum(x for x in nums if x < k)
"#;
        let (_b, _s, _m, gen_err) =
            validate_gen_cases_code("python3", &stage0, gen_code, &tests, true).await;
        assert!(gen_err.is_none(), "gen_err={gen_err:?}");
        let pv = validate_oracle_pub_code("python3", &stage0, poisoned_brute_a, &tests, true).await;
        assert!(pv.pub_all, "poisoned brute_a must pass public examples");
        std::fs::write(
            stage0.join("oracle_mod.py"),
            format!("{PY_STAGE0_PREAMBLE}{poisoned_brute_a}\n"),
        )
        .unwrap();
        let (n_pairs_before, p_err) = build_oracle_pairs("python3", &stage0, true).await;
        assert!(p_err.is_none());
        assert!(n_pairs_before >= 20);

        let true_sol = "class Solution:\n    def sumLeq(self, nums, k):\n        return sum(x for x in nums if x <= k)\n";
        let poisoned_sol = "class Solution:\n    def sumLeq(self, nums, k):\n        return sum(x for x in nums if x < k)\n";

        // BEFORE cross-check: poisoned oracle accepts poisoned_sol and rejects true_sol!
        let ev_true_before = verify_functional_candidate(
            "python3", &stage0, true_sol, "sumLeq", true, true, 1500, None,
        )
        .await;
        assert!(ev_true_before.public_all);
        assert!(!ev_true_before.oracle_all, "poisoned brute_a must initially reject true_sol");

        let ev_poison_before = verify_functional_candidate(
            "python3", &stage0, poisoned_sol, "sumLeq", true, true, 1500, None,
        )
        .await;
        assert!(ev_poison_before.verified_all, "poisoned brute_a initially certifies poisoned_sol");

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let leaked_brute_a = Arc::new(AtomicBool::new(false));
        let saw_adjudicator_call = Arc::new(AtomicBool::new(false));
        let leaked_srv = Arc::clone(&leaked_brute_a);
        let adj_srv = Arc::clone(&saw_adjudicator_call);

        let server = tokio::spawn(async move {
            for _ in 0..8 {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let leak_f = Arc::clone(&leaked_srv);
                let adj_f = Arc::clone(&adj_srv);
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 65536];
                    let n = socket.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]).to_string();

                    let content = if req.contains("MATHEMATICAL DISAGREEMENT ADJUDICATION") {
                        if req.contains("oracle_brute_a") && req.contains("oracle_brute_b") {
                            adj_f.store(true, Ordering::SeqCst);
                        }
                        "Hand-tracing x* = ([5], 5): the spec states x <= k (inclusive), so 5 <= 5 is True and the true sum is 5 (Candidate B), while Candidate A wrongly used strict `<`.\nVERDICT: BRUTE_B"
                    } else {
                        // Independent `brute_b` prompt MUST NEVER contain `brute_a`!
                        if req.contains("POISONED_BRUTE_A_SECRET_MARKER") {
                            leak_f.store(true, Ordering::SeqCst);
                        }
                        "```python\nUNIQUE_OUTPUT = True\ndef brute_b(nums, k):\n    ans = 0\n    for idx in range(len(nums)):\n        if nums[idx] <= k:\n            ans += nums[idx]\n    return ans\n```"
                    };

                    let resp_json = serde_json::json!({
                        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 110, "completion_tokens": 45}
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_json}",
                        resp_json.len()
                    );
                    let _ = socket.write_all(resp.as_bytes()).await;
                });
            }
        });

        let client = build_http_client(false, Duration::from_secs(15)).unwrap();
        let cli = SolveCli {
            problem: td.path().join("p.md"),
            public_tests: None,
            verify_cmd: None,
            starter_code: None,
            func_name: Some("sumLeq".into()),
            test_type: TestMode::Functional,
            output: td.path().join("out.py"),
            report_json: None,
            parallel: 2,
            max_rounds: 2,
            oracle: true,
            lean: true,
            stage2: false,
            adaptive_escalate: true,
            escalate_timeout_secs: 60,
            max_concurrency: 0,
            base_url: format!("http://{addr}"),
            model: "mock".into(),
            api_key: String::new(),
            effort: SolveEffort::Low,
            escalate_effort: SolveEffort::High,
            timeout_secs: 20,
            tle_ms: 1500,
            python_bin: "python3".into(),
            json: false,
        };

        let out = cross_check_dual_oracles(
            &client,
            &resolve_chat_url(&cli.base_url),
            &cli,
            prob,
            prob,
            &tests,
            true,
            "sumLeq",
            &stage0,
            td.path(),
            Duration::from_secs(30),
            None,
        )
        .await
        .unwrap();
        server.abort();

        assert!(
            !leaked_brute_a.load(Ordering::SeqCst),
            "brute_b prompt MUST NEVER expose brute_a!"
        );
        assert!(
            saw_adjudicator_call.load(Ordering::SeqCst),
            "disagreement must invoke run_mathematical_adjudicator comparing oracle_brute_a vs oracle_brute_b"
        );
        assert!(out.checked);
        assert!(out.oracle_dual_verified);
        assert!(out.replaced_with_brute_b, "note={:?}", out.note);
        assert!(!out.brute_b_discarded);
        assert!(out.disagreement_count >= 1);
        assert!(out.minimal_disagreement.is_some());
        assert_eq!(out.adjudicator_verdict, "brute_b");
        assert_eq!(out.api_calls, 2);
        assert!(out.n_oracle_pairs >= 20);

        // AFTER cross-check: rebuilt `oracle_cases.pkl` MUST use `brute_b`'s ground truth!
        let ev_true_after = verify_functional_candidate(
            "python3", &stage0, true_sol, "sumLeq", true, true, 1500, None,
        )
        .await;
        assert!(
            ev_true_after.verified_all,
            "rebuilt oracle_pairs from brute_b MUST verify true_sol: {}",
            ev_true_after.feedback
        );
        assert!(ev_true_after.oracle_passed >= 20);

        let ev_poison_after = verify_functional_candidate(
            "python3", &stage0, poisoned_sol, "sumLeq", true, true, 1500, None,
        )
        .await;
        assert!(ev_poison_after.public_all);
        assert!(
            !ev_poison_after.oracle_all,
            "rebuilt oracle_pairs from brute_b MUST reject poisoned_sol!"
        );

        // 2. End-to-end `execute_solve` poisoning-recovery test:
        //    Stage 0 produces poisoned `brute_a` (`<`). Wave-1 Round 1 writes TRUE solution (`<=`)
        //    which fails `brute_a`; Round 2 gets "repaired" INTO poisoned `<` and passes `brute_a`!
        //    Stage 1.5 Dual Oracle Cross-Check triggers (since Round 1 disagreed with `brute_a`),
        //    replaces `brute_a` with adjudicated `brute_b`, re-verifies Wave-1's pre-repair code,
        //    rejects poisoned `<`, and writes the TRUE `<=` solution to `--output`!
        let e2e_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let e2e_addr = e2e_listener.local_addr().unwrap();
        let e2e_server = tokio::spawn(async move {
            for _ in 0..24 {
                let Ok((mut socket, _)) = e2e_listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 65536];
                    let n = socket.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]).to_string();

                    let content = if req.contains("MATHEMATICAL DISAGREEMENT ADJUDICATION") {
                        "x* = ([5], 5) requires x <= k, so output is 5 (Candidate B).\nVERDICT: BRUTE_B"
                    } else if req.contains("def brute_b(") {
                        "```python\nUNIQUE_OUTPUT = True\ndef brute_b(nums, k):\n    return sum(x for x in nums if x <= k)\n```"
                    } else if req.contains("gen_boundary_cases") {
                        "```python\ndef gen_boundary_cases():\n    return [([5], 5), ([0], 0), ([-3, 5], 5), ([5, 5], 5)]\ndef gen_small_cases(seed=42):\n    rng = random.Random(seed)\n    return [([rng.randint(-5, 5) for _ in range(rng.randint(1, 5))], rng.randint(-5, 5)) for _ in range(25)]\ndef gen_max_cases():\n    return [([5] * 200, 5)]\n```"
                    } else if req.contains("UNIQUE_OUTPUT") {
                        "```python\nUNIQUE_OUTPUT = True\ndef brute(nums, k):\n    return sum(x for x in nums if x < k)\n```"
                    } else if req.contains("Previous code (Round 1)") {
                        // Round 2 gets brainwashed/repaired INTO poisoned `<`!
                        "```python\nclass Solution:\n    def sumLeq(self, nums, k):\n        return sum(x for x in nums if x < k)\n```"
                    } else {
                        // Round 1 writes the TRUE `<=` solution!
                        "```python\nclass Solution:\n    def sumLeq(self, nums, k):\n        return sum(x for x in nums if x <= k)\n```"
                    };

                    let resp_json = serde_json::json!({
                        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 60, "completion_tokens": 30}
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_json}",
                        resp_json.len()
                    );
                    let _ = socket.write_all(resp.as_bytes()).await;
                });
            }
        });

        let td_e2e = tempfile::tempdir().unwrap();
        let prob_path = td_e2e.path().join("p.md");
        let tests_path = td_e2e.path().join("pub.json");
        let out_path = td_e2e.path().join("sol.py");
        std::fs::write(&prob_path, prob).unwrap();
        std::fs::write(&tests_path, serde_json::to_string(&tests).unwrap()).unwrap();

        let e2e_cli = SolveCli {
            problem: prob_path,
            public_tests: Some(tests_path),
            verify_cmd: None,
            starter_code: None,
            func_name: Some("sumLeq".into()),
            test_type: TestMode::Functional,
            output: out_path.clone(),
            report_json: None,
            parallel: 2,
            max_rounds: 2,
            oracle: true,
            lean: true,
            stage2: false,
            adaptive_escalate: false,
            escalate_timeout_secs: 60,
            max_concurrency: 0,
            base_url: format!("http://{e2e_addr}"),
            model: "mock".into(),
            api_key: String::new(),
            effort: SolveEffort::Low,
            escalate_effort: SolveEffort::High,
            timeout_secs: 25,
            tle_ms: 1500,
            python_bin: "python3".into(),
            json: false,
        };

        let rep = execute_solve(&e2e_cli).await.unwrap();
        e2e_server.abort();

        assert!(rep.oracle_valid);
        assert!(rep.oracle_dual_verified);
        assert!(rep.oracle_dual_replaced);
        assert!(rep.stage0_report.oracle_dual_checked);
        assert!(rep.stage0_report.oracle_dual_replaced);
        assert!(rep.verified_all);
        let final_code = std::fs::read_to_string(&out_path).unwrap();
        assert!(
            final_code.contains("x <= k"),
            "end-to-end solver MUST rescue true `<=` solution instead of poisoned `<`: {final_code}"
        );
    }

    #[tokio::test]
    async fn dual_oracle_cross_check_ignores_broken_brute_b_without_regression() {
        let prob = "Given an integer array nums, return sum(nums).\n";
        let tests = vec![
            PublicTestCase {
                input: "[1, 2, 3]\n".into(),
                output: "6\n".into(),
                testtype: Some("functional".into()),
            },
            PublicTestCase {
                input: "[10, -2]\n".into(),
                output: "8\n".into(),
                testtype: Some("functional".into()),
            },
        ];

        let td = tempfile::tempdir().unwrap();
        let stage0 = td.path().join("stage0");
        std::fs::create_dir_all(&stage0).unwrap();
        let gen_code = r#"
def gen_boundary_cases():
    return [([0],), ([1],), ([-5, 5],), ([7, 7, 7],)]
def gen_small_cases(seed=42):
    rng = random.Random(seed)
    return [([rng.randint(-10, 10) for _ in range(rng.randint(1, 5))],) for _ in range(25)]
def gen_max_cases():
    return [([1] * 200,)]
"#;
        let clean_brute_a = r#"
UNIQUE_OUTPUT = True
def brute(nums):
    return sum(nums)
"#;
        let (_b, _s, _m, gen_err) =
            validate_gen_cases_code("python3", &stage0, gen_code, &tests, true).await;
        assert!(gen_err.is_none());
        let pv = validate_oracle_pub_code("python3", &stage0, clean_brute_a, &tests, true).await;
        assert!(pv.pub_all);
        std::fs::write(
            stage0.join("oracle_mod.py"),
            format!("{PY_STAGE0_PREAMBLE}{clean_brute_a}\n"),
        )
        .unwrap();
        let (n_pairs, p_err) = build_oracle_pairs("python3", &stage0, true).await;
        assert!(p_err.is_none());
        assert!(n_pairs >= 20);

        let orig_mod_bytes = std::fs::read(stage0.join("oracle_mod.py")).unwrap();
        let orig_cases_bytes = std::fs::read(stage0.join("oracle_cases.pkl")).unwrap();

        // Test BOTH broken `brute_b` failure modes:
        // (1) fails public tests (wrong answer), (2) crashes / raises RuntimeError on public tests
        for broken_code in [
            "```python\nUNIQUE_OUTPUT = True\ndef brute_b(nums):\n    return sum(nums) + 1\n```",
            "```python\nUNIQUE_OUTPUT = True\ndef brute_b(nums):\n    raise RuntimeError('broken brute_b')\n```",
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let body_str = broken_code.to_string();
            let server = tokio::spawn(async move {
                for _ in 0..4 {
                    let Ok((mut socket, _)) = listener.accept().await else {
                        break;
                    };
                    let b = body_str.clone();
                    tokio::spawn(async move {
                        let mut buf = vec![0u8; 65536];
                        let _ = socket.read(&mut buf).await;
                        let resp_json = serde_json::json!({
                            "choices": [{"message": {"content": b}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 70, "completion_tokens": 25}
                        })
                        .to_string();
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_json}",
                            resp_json.len()
                        );
                        let _ = socket.write_all(resp.as_bytes()).await;
                    });
                }
            });

            let client = build_http_client(false, Duration::from_secs(15)).unwrap();
            let cli = SolveCli {
                problem: td.path().join("p.md"),
                public_tests: None,
                verify_cmd: None,
                starter_code: None,
                func_name: Some("totalSum".into()),
                test_type: TestMode::Functional,
                output: td.path().join("out.py"),
                report_json: None,
                parallel: 2,
                max_rounds: 1,
                oracle: true,
                lean: true,
                stage2: false,
                adaptive_escalate: true,
                escalate_timeout_secs: 60,
                max_concurrency: 0,
                base_url: format!("http://{addr}"),
                model: "mock".into(),
                api_key: String::new(),
                effort: SolveEffort::Low,
                escalate_effort: SolveEffort::High,
                timeout_secs: 20,
                tle_ms: 1500,
                python_bin: "python3".into(),
                json: false,
            };

            let out = cross_check_dual_oracles(
                &client,
                &resolve_chat_url(&cli.base_url),
                &cli,
                prob,
                prob,
                &tests,
                true,
                "totalSum",
                &stage0,
                td.path(),
                Duration::from_secs(30),
                None,
            )
            .await
            .unwrap();
            server.abort();

            assert!(out.checked);
            assert!(out.brute_b_discarded, "broken brute_b must be discarded: {out:?}");
            assert!(!out.oracle_dual_verified);
            assert!(!out.replaced_with_brute_b);
            assert_eq!(out.api_calls, 1, "broken brute_b must NOT invoke Adjudicator");
            assert_eq!(
                std::fs::read(stage0.join("oracle_mod.py")).unwrap(),
                orig_mod_bytes,
                "stage0 oracle_mod.py must remain byte-for-byte unchanged"
            );
            assert_eq!(
                std::fs::read(stage0.join("oracle_cases.pkl")).unwrap(),
                orig_cases_bytes,
                "stage0 oracle_cases.pkl must remain byte-for-byte unchanged"
            );

            // Clean candidate still passes 100% of original brute_a oracle_cases with zero regression!
            let good_sol = "class Solution:\n    def totalSum(self, nums):\n        return sum(nums)\n";
            let ev = verify_functional_candidate(
                "python3", &stage0, good_sol, "totalSum", true, true, 1500, None,
            )
            .await;
            assert!(ev.verified_all, "zero regression check failed: {}", ev.feedback);
        }
    }

    #[tokio::test]
    async fn medium_n_cross_branch_diff_detects_disagreement_and_adjudicates() {
        let prob = "Given an integer array nums, return sum(nums) % (10^9 + 7).\nConstraints:\n1 <= len(nums) <= 10^5\n1 <= nums[i] <= 10^9\n";
        let tests = vec![
            PublicTestCase {
                input: "[1, 2, 3]\n".into(),
                output: "6\n".into(),
                testtype: Some("functional".into()),
            },
            PublicTestCase {
                input: "[10, 20, 30]\n".into(),
                output: "60\n".into(),
                testtype: Some("functional".into()),
            },
        ];

        // 1. Stage-0 generator prompt must request `gen_medium_cases(seed=77)` for both modes.
        for is_func in [true, false] {
            let prompt = build_gen_cases_prompt(prob, &tests, is_func, "modSum", Some(100_000), "", "");
            assert!(prompt.contains("gen_medium_cases"), "is_func={is_func}");
            assert!(prompt.contains("20..250"), "is_func={is_func}");
        }

        // Synthetic two-branch fixture:
        // - Branch A agrees 100% on ALL public tests and ALL small-N (N <= 8) inputs,
        //   but has a subtle large-N defect when len(nums) >= 40 (drops elements past index 39!).
        // - Branch B computes the exact true sum % MOD for every N.
        let buggy_large_n = "class Solution:\n    def modSum(self, nums):\n        MOD = 10**9 + 7\n        if len(nums) >= 40:\n            return sum(nums[:39]) % MOD\n        return sum(nums) % MOD\n";
        let true_sol = "class Solution:\n    def modSum(self, nums):\n        MOD = 10**9 + 7\n        return sum(nums) % MOD\n";

        // 2a. Direct Medium-N probe WITH explicit `gen_medium_cases()` (includes N=50)
        let td = tempfile::tempdir().unwrap();
        let stage0 = td.path().join("stage0");
        std::fs::create_dir_all(&stage0).unwrap();
        let gen_with_med = r#"
def gen_boundary_cases():
    return [([1],), ([10**9, 10**9],), ([5, 5, 5],)]
def gen_small_cases(seed=42):
    rng = random.Random(seed)
    return [([rng.randint(1, 100) for _ in range(rng.randint(1, 8))],) for _ in range(30)]
def gen_medium_cases(seed=77):
    rng = random.Random(seed)
    sizes = [20, 30, 50, 80, 120, 200]
    return [([rng.randint(10**7, 10**9) for _ in range(sizes[i % len(sizes)])],) for i in range(64)]
def gen_max_cases():
    return [([10**9] * 2000,)]
"#;
        let (_b, _s, _m, gen_err) =
            validate_gen_cases_code("python3", &stage0, gen_with_med, &tests, true).await;
        assert!(gen_err.is_none(), "gen_err={gen_err:?}");
        assert!(stage0.join("medium_cases.pkl").is_file());

        let oracle_code = "UNIQUE_OUTPUT = True\ndef brute(nums):\n    return sum(nums) % (10**9 + 7)\n";
        let pv = validate_oracle_pub_code("python3", &stage0, oracle_code, &tests, true).await;
        assert!(pv.pub_all);
        std::fs::write(stage0.join("oracle_mod.py"), format!("{PY_STAGE0_PREAMBLE}{oracle_code}\n")).unwrap();
        let (n_pairs, p_err) = build_oracle_pairs("python3", &stage0, true).await;
        assert!(p_err.is_none());
        assert!(n_pairs >= 20);

        // Confirm BOTH branches pass 100% of public + small-N oracle + max-TLE!
        let ev_a = verify_functional_candidate("python3", &stage0, buggy_large_n, "modSum", true, true, 1500, None).await;
        let ev_b = verify_functional_candidate("python3", &stage0, true_sol, "modSum", true, true, 1500, None).await;
        assert!(ev_a.verified_all, "buggy_large_n must pass small-N oracle: {}", ev_a.feedback);
        assert!(ev_b.verified_all, "true_sol must pass small-N oracle: {}", ev_b.feedback);

        let med = probe_medium_n_disagreements(
            "python3",
            &stage0,
            td.path(),
            &tests,
            true,
            "modSum",
            1500,
            &[
                ProbeCandidate { branch_idx: 0, code: buggy_large_n, tle_passed: true, runtime_ms: 5 },
                ProbeCandidate { branch_idx: 1, code: true_sol, tle_passed: true, runtime_ms: 6 },
            ],
        )
        .await
        .unwrap();
        assert_eq!(med.probed_inputs, 64);
        assert!(med.disagreement_count >= 1);
        let (a_idx, b_idx, minimal, _extra) = med.disagreement.expect("must detect N=50 disagreement");
        assert_eq!((a_idx, b_idx), (0, 1));
        assert_ne!(minimal.output_a, minimal.output_b);

        // 2b. Fallback scaling when `gen_medium_cases()` is ABSENT still generates 64 medium-N cases
        //     and catches the N >= 40 disagreement!
        let td_fb = tempfile::tempdir().unwrap();
        let stage0_fb = td_fb.path().join("stage0");
        std::fs::create_dir_all(&stage0_fb).unwrap();
        let gen_no_med = r#"
def gen_boundary_cases():
    return [([1],), ([10**9, 10**9],), ([5, 5, 5],)]
def gen_small_cases(seed=42):
    rng = random.Random(seed)
    return [([rng.randint(1, 1000) for _ in range(rng.randint(1, 8))],) for _ in range(30)]
def gen_max_cases():
    return [([10**9] * 1000,)]
"#;
        let (_b2, _s2, _m2, err2) =
            validate_gen_cases_code("python3", &stage0_fb, gen_no_med, &tests, true).await;
        assert!(err2.is_none(), "err2={err2:?}");
        let med_fb = probe_medium_n_disagreements(
            "python3",
            &stage0_fb,
            td_fb.path(),
            &tests,
            true,
            "modSum",
            1500,
            &[
                ProbeCandidate { branch_idx: 0, code: buggy_large_n, tle_passed: true, runtime_ms: 5 },
                ProbeCandidate { branch_idx: 1, code: true_sol, tle_passed: true, runtime_ms: 6 },
            ],
        )
        .await
        .unwrap();
        assert_eq!(med_fb.probed_inputs, 64, "fallback scaling must produce 64 medium-N cases");
        assert!(med_fb.disagreement.is_some(), "fallback scaling must catch N >= 40 disagreement");

        // 2c. Two agreeing branches achieve 100% consensus on all 64 medium-N cases
        let med_agree = probe_medium_n_disagreements(
            "python3",
            &stage0,
            td.path(),
            &tests,
            true,
            "modSum",
            1500,
            &[
                ProbeCandidate { branch_idx: 0, code: true_sol, tle_passed: true, runtime_ms: 5 },
                ProbeCandidate { branch_idx: 1, code: true_sol, tle_passed: true, runtime_ms: 6 },
            ],
        )
        .await
        .unwrap();
        assert_eq!(med_agree.probed_inputs, 64);
        assert!(med_agree.disagreement.is_none());
        assert_eq!(med_agree.agreeing_branches, vec![0, 1]);

        // 3. End-to-end mock HTTP `execute_solve`:
        //    Branch A (`buggy_large_n`) and Branch B (`true_sol`) BOTH pass 100% of public + small-N oracle,
        //    yet disagree at N=50 -> MUST NOT early-cancel, MUST invoke Medium-N Adjudicator with
        //    `MEDIUM-N DIFFERENTIAL COUNTEREXAMPLE`, and MUST ship the adjudicated true solution!
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let saw_med_adj = Arc::new(AtomicBool::new(false));
        let saw_med_adj_srv = Arc::clone(&saw_med_adj);

        let server = tokio::spawn(async move {
            for _ in 0..24 {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let adj_f = Arc::clone(&saw_med_adj_srv);
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 65536];
                    let n = socket.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]).to_string();

                    let content = if req.contains("MEDIUM-N DIFFERENTIAL COUNTEREXAMPLE") {
                        adj_f.store(true, Ordering::SeqCst);
                        "```python\nclass Solution:\n    def modSum(self, nums):\n        return sum(nums) % (10**9 + 7)\n```"
                    } else if req.contains("gen_boundary_cases") {
                        "```python\ndef gen_boundary_cases():\n    return [([1],), ([10**9, 10**9],), ([5, 5, 5],)]\ndef gen_small_cases(seed=42):\n    rng = random.Random(seed)\n    return [([rng.randint(1, 100) for _ in range(rng.randint(1, 8))],) for _ in range(30)]\ndef gen_medium_cases(seed=77):\n    rng = random.Random(seed)\n    return [([rng.randint(10**7, 10**9) for _ in range(50)],) for _ in range(64)]\ndef gen_max_cases():\n    return [([10**9] * 500,)]\n```"
                    } else if req.contains("UNIQUE_OUTPUT") {
                        "```python\nUNIQUE_OUTPUT = True\ndef brute(nums):\n    return sum(nums) % (10**9 + 7)\n```"
                    } else if req.contains("Strategy A") {
                        "```python\nclass Solution:\n    def modSum(self, nums):\n        MOD = 10**9 + 7\n        if len(nums) >= 40:\n            return sum(nums[:39]) % MOD\n        return sum(nums) % MOD\n```"
                    } else {
                        "```python\nclass Solution:\n    def modSum(self, nums):\n        MOD = 10**9 + 7\n        return sum(nums) % MOD\n```"
                    };

                    let resp_json = serde_json::json!({
                        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 60, "completion_tokens": 30}
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_json}",
                        resp_json.len()
                    );
                    let _ = socket.write_all(resp.as_bytes()).await;
                });
            }
        });

        let td_e2e = tempfile::tempdir().unwrap();
        let prob_path = td_e2e.path().join("p.md");
        let tests_path = td_e2e.path().join("pub.json");
        let out_path = td_e2e.path().join("sol.py");
        std::fs::write(&prob_path, prob).unwrap();
        std::fs::write(&tests_path, serde_json::to_string(&tests).unwrap()).unwrap();

        let cli = SolveCli {
            problem: prob_path,
            public_tests: Some(tests_path),
            verify_cmd: None,
            starter_code: None,
            func_name: Some("modSum".into()),
            test_type: TestMode::Functional,
            output: out_path.clone(),
            report_json: None,
            parallel: 2,
            max_rounds: 1,
            oracle: true,
            lean: true,
            stage2: false,
            adaptive_escalate: false,
            escalate_timeout_secs: 60,
            max_concurrency: 0,
            base_url: format!("http://{addr}"),
            model: "mock".into(),
            api_key: String::new(),
            effort: SolveEffort::Low,
            escalate_effort: SolveEffort::High,
            timeout_secs: 30,
            tle_ms: 1500,
            python_bin: "python3".into(),
            json: false,
        };

        let rep = execute_solve(&cli).await.unwrap();
        server.abort();

        assert!(rep.oracle_valid);
        assert!(rep.medium_diff_checked, "medium-N diff check must run");
        assert!(!rep.early_cancelled, "disagreeing branches MUST NOT early-cancel");
        assert!(rep.medium_diff_disagreements >= 1);
        assert!(rep.adjudicator_ran, "medium-N disagreement must invoke Adjudicator");
        assert!(rep.adjudicator_resolved);
        assert!(saw_med_adj.load(Ordering::SeqCst), "Adjudicator must receive MEDIUM-N DIFFERENTIAL COUNTEREXAMPLE");
        assert!(rep.winning_branch.starts_with("adjudicator_med("));
        let final_code = std::fs::read_to_string(&out_path).unwrap();
        assert!(!final_code.contains("[:39]"), "buggy large-N branch must be replaced: {final_code}");

        // 4. Easy-problem zero-overhead consensus check:
        //    When >=2 oracle-passing branches AGREE 100% on all 64 medium-N cases,
        //    early_cancel fires with ZERO Adjudicator / extra LLM calls!
        let listener_ok = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr_ok = listener_ok.local_addr().unwrap();
        let server_ok = tokio::spawn(async move {
            for _ in 0..16 {
                let Ok((mut socket, _)) = listener_ok.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 65536];
                    let n = socket.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]).to_string();
                    let content = if req.contains("gen_boundary_cases") {
                        "```python\ndef gen_boundary_cases():\n    return [([1],), ([10**9, 10**9],), ([5, 5, 5],)]\ndef gen_small_cases(seed=42):\n    rng = random.Random(seed)\n    return [([rng.randint(1, 100) for _ in range(rng.randint(1, 8))],) for _ in range(30)]\ndef gen_medium_cases(seed=77):\n    rng = random.Random(seed)\n    return [([rng.randint(10**7, 10**9) for _ in range(50)],) for _ in range(64)]\ndef gen_max_cases():\n    return [([10**9] * 500,)]\n```"
                    } else if req.contains("UNIQUE_OUTPUT") {
                        "```python\nUNIQUE_OUTPUT = True\ndef brute(nums):\n    return sum(nums) % (10**9 + 7)\n```"
                    } else {
                        "```python\nclass Solution:\n    def modSum(self, nums):\n        return sum(nums) % (10**9 + 7)\n```"
                    };
                    let resp_json = serde_json::json!({
                        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 25}
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_json}",
                        resp_json.len()
                    );
                    let _ = socket.write_all(resp.as_bytes()).await;
                });
            }
        });

        let mut cli_ok = cli;
        cli_ok.base_url = format!("http://{addr_ok}");
        cli_ok.output = td_e2e.path().join("sol_ok.py");
        let rep_ok = execute_solve(&cli_ok).await.unwrap();
        server_ok.abort();

        assert!(rep_ok.oracle_valid);
        assert!(rep_ok.verified_all);
        assert!(rep_ok.medium_diff_checked);
        assert!(rep_ok.medium_diff_agreed);
        assert_eq!(rep_ok.medium_diff_disagreements, 0);
        assert!(rep_ok.early_cancelled);
        assert!(!rep_ok.adjudicator_ran, "agreeing branches must incur 0 extra Adjudicator LLM calls");
    }

    #[tokio::test]
    async fn candidate_rank_key_enforces_strict_public_test_dominance_and_dual_oracle_gate() {
        let code = "def solve(x): return x";

        // 1. Passing MORE public tests ALWAYS beats fewer public tests even with 300/300 oracle + TLE + votes!
        let pub_2_of_3_no_oracle = VerificationOutcome {
            public_passed: 2,
            public_total: 3,
            public_all: false,
            oracle_valid: true,
            oracle_passed: 0,
            oracle_total: 300,
            oracle_all: false,
            tle_passed: false,
            verify_cmd_passed: false,
            verified_all: false,
            runtime_ms: 500,
            ..Default::default()
        };
        let pub_1_of_3_full_oracle = VerificationOutcome {
            public_passed: 1,
            public_total: 3,
            public_all: false,
            oracle_valid: true,
            oracle_passed: 300,
            oracle_total: 300,
            oracle_all: true,
            tle_passed: true,
            verify_cmd_passed: true,
            verified_all: true, // even a spurious verified_all MUST NOT override public_passed < public_total!
            runtime_ms: 1,
            ..Default::default()
        };
        assert!(
            candidate_rank_key(&pub_2_of_3_no_oracle, code, 0)
                > candidate_rank_key(&pub_1_of_3_full_oracle, code, 4),
            "2/3 public tests must strictly dominate 1/3 public tests regardless of partial oracle/TLE/votes"
        );

        // 2. Passing ALL public tests (2/2) ALWAYS beats partial public (1/2) regardless of oracle!
        let pub_all_zero_oracle = VerificationOutcome {
            public_passed: 2,
            public_total: 2,
            public_all: true,
            oracle_valid: true,
            oracle_passed: 0,
            oracle_total: 300,
            oracle_all: false,
            tle_passed: false,
            verify_cmd_passed: true,
            verified_all: false,
            runtime_ms: 900,
            ..Default::default()
        };
        let pub_half_full_oracle = VerificationOutcome {
            public_passed: 1,
            public_total: 2,
            public_all: false,
            oracle_valid: true,
            oracle_passed: 300,
            oracle_total: 300,
            oracle_all: true,
            tle_passed: true,
            verify_cmd_passed: true,
            verified_all: true,
            runtime_ms: 1,
            ..Default::default()
        };
        assert!(
            candidate_rank_key(&pub_all_zero_oracle, code, 0)
                > candidate_rank_key(&pub_half_full_oracle, code, 4),
            "2/2 public tests must strictly dominate 1/2 public tests"
        );

        // 3. Within `public_all == true`, full verification & higher oracle score still win cleanly.
        let pub_all_verified = VerificationOutcome {
            public_passed: 2,
            public_total: 2,
            public_all: true,
            oracle_valid: true,
            oracle_passed: 300,
            oracle_total: 300,
            oracle_all: true,
            tle_passed: true,
            verify_cmd_passed: true,
            verified_all: true,
            runtime_ms: 10,
            ..Default::default()
        };
        assert!(
            candidate_rank_key(&pub_all_verified, code, 0)
                > candidate_rank_key(&pub_all_zero_oracle, code, 0)
        );

        // 4. Dual Independent Oracle MUST NOT fire when 0 branches passed public tests!
        let zero_pub_ev = VerificationOutcome {
            public_passed: 1,
            public_total: 2,
            public_all: false,
            oracle_valid: true,
            oracle_passed: 0,
            oracle_total: 300,
            oracle_all: false,
            verified_all: false,
            ..Default::default()
        };
        assert_eq!(
            should_trigger_dual_oracle_crosscheck(true, &zero_pub_ev, true, false),
            (false, "no_branch_passed_public_tests"),
            "Dual Oracle must NOT burn 2 high-effort LLM calls while 0 branches pass public tests!"
        );

        // 5. Direct high-effort Wave-1 fast-path (`effort = High`, `adaptive_escalate = false`)
        //    sends `reasoning_effort = "high"` and `max_tokens = 8192` immediately on Wave 1!
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let saw_direct_high = Arc::new(AtomicBool::new(false));
        let saw_direct_high_srv = Arc::clone(&saw_direct_high);

        let server = tokio::spawn(async move {
            for _ in 0..8 {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let flag = Arc::clone(&saw_direct_high_srv);
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 32768];
                    let n = socket.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]).to_string();
                    if req.contains("\"reasoning_effort\":\"high\"")
                        && req.contains("\"max_tokens\":8192")
                    {
                        flag.store(true, Ordering::SeqCst);
                    }
                    let resp_json = serde_json::json!({
                        "choices": [{"message": {"content": "```python\na, b = map(int, input().split())\nprint(a + b)\n```"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 20}
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_json}",
                        resp_json.len()
                    );
                    let _ = socket.write_all(resp.as_bytes()).await;
                });
            }
        });

        let td = tempfile::tempdir().unwrap();
        let prob_path = td.path().join("p.md");
        let tests_path = td.path().join("pub.json");
        let out_path = td.path().join("sol.py");
        std::fs::write(&prob_path, "Read a and b and print a + b.\n").unwrap();
        std::fs::write(&tests_path, r#"[{"input":"2 3\n","output":"5\n"}]"#).unwrap();

        let cli = SolveCli {
            problem: prob_path,
            public_tests: Some(tests_path),
            verify_cmd: None,
            starter_code: None,
            func_name: None,
            test_type: TestMode::Stdin,
            output: out_path,
            report_json: None,
            parallel: 2,
            max_rounds: 1,
            oracle: false,
            lean: true,
            stage2: false,
            adaptive_escalate: false,
            escalate_timeout_secs: 60,
            max_concurrency: 0,
            base_url: format!("http://{addr}"),
            model: "mock".into(),
            api_key: String::new(),
            effort: SolveEffort::High,
            escalate_effort: SolveEffort::High,
            timeout_secs: 60,
            tle_ms: 1500,
            python_bin: "python3".into(),
            json: false,
        };
        let rep = execute_solve(&cli).await.unwrap();
        server.abort();

        assert!(saw_direct_high.load(Ordering::SeqCst), "direct high-effort Wave 1 must send high + 8192");
        assert!(!rep.wave2_escalated);
        assert!(rep.verified_all);
    }
}
