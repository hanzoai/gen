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
use std::sync::atomic::{AtomicBool, Ordering};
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
}

impl SolveEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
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
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub lean: bool,

    /// Enable optional Stage 2 medium-reasoning synthesis pass if no branch reaches full verification
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub stage2: bool,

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
    pub n_small_inputs: usize,
    pub n_oracle_pairs: usize,
    pub n_max_cases: usize,
    pub attempts: usize,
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
    pub fuzz_sig: Option<String>,
    pub max_valid: bool,
    pub tle_passed: bool,
    pub max_wall_ms: u64,
    pub runtime_ms: u64,
    pub verify_cmd_passed: bool,
    pub verified_all: bool,
    pub feedback: String,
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
    pub base_url: String,
    pub test_type: String,
    pub lean: bool,
    pub parallel: usize,
    pub max_rounds: usize,
    pub tle_ms: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: u64,
    pub api_calls: usize,
    pub wall_ms: u64,
    pub oracle_valid: bool,
    pub early_cancelled: bool,
    pub consensus_won: bool,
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
    verified_no_sig: Vec<usize>,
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
}

// ---------------------------------------------------------------------------
// Strategy Directives & Prompts
// ---------------------------------------------------------------------------

const SOLVER_SYSTEM_PROMPT_LEAN: &str = "You are an expert competitive programmer solving algorithmic problems in Python 3. Design an asymptotically optimal algorithm for the stated constraints (O(N) or O(N log N) when N >= 10^5), handle all edge cases and modulo arithmetic cleanly, and output a SINGLE complete ```python ... ``` block.";

const SOLVER_SYSTEM_PROMPT_STANDARD: &str = "You are a senior algorithms engineer writing clean, fast, self-contained Python 3 solutions. Carefully analyze constraints, prove correctness on edge cases (empty/min/max/duplicates/ties/modulo), verify worst-case time and space complexity, and output a SINGLE complete ```python ... ``` code block with no trailing commentary.";

const ORACLE_SYSTEM_PROMPT: &str = "You are an expert competitive programming test-suite engineer. Output ONLY ONE concise (<85 lines) ```python ... ``` module.";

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

/// Extract the primary Python code block from an LLM response, plus whether the
/// code fence was left unclosed (a strong signal of mid-code truncation).
pub fn extract_code_block_with_meta(text: &str) -> (String, bool) {
    let clean = strip_think_tags(text);
    let mut blocks: Vec<(String, bool)> = Vec::new();
    let mut in_fence = false;
    let mut cur = String::new();

    for line in clean.lines() {
        let trimmed = line.trim();
        if !in_fence {
            if let Some(after) = trimmed.strip_prefix("```") {
                let lang = after.trim().to_ascii_lowercase();
                if lang.is_empty() || lang == "python" || lang == "py" || lang == "python3" {
                    in_fence = true;
                    cur.clear();
                }
            }
        } else if trimmed.starts_with("```") {
            let candidate = cur.trim().to_string();
            if !candidate.is_empty() {
                blocks.push((candidate, false));
            }
            cur.clear();
            in_fence = false;
        } else {
            cur.push_str(line);
            cur.push('\n');
        }
    }
    // Recover unclosed code fence if truncated near end of stream.
    if in_fence {
        let candidate = cur.trim().to_string();
        if !candidate.is_empty() {
            blocks.push((candidate, true));
        }
    }

    if let Some((best, unclosed)) = blocks.into_iter().max_by_key(|(b, _)| b.len()) {
        return (best, unclosed);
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

/// Deterministic candidate ranking tuple:
/// `(verified_all, public_bps, oracle_bps, tle_passed, verify_cmd_passed, consensus_votes, has_code, neg_runtime_ms)`
pub fn candidate_rank_key(
    ev: &VerificationOutcome,
    code: &str,
    consensus_votes: usize,
) -> (u8, u32, u32, u8, u8, usize, u8, i64) {
    let pub_bps = if ev.public_total > 0 {
        ((ev.public_passed as u64 * 10_000) / ev.public_total as u64) as u32
    } else if ev.public_all {
        10_000
    } else {
        0
    };
    let oracle_bps = if ev.oracle_valid {
        if ev.oracle_total > 0 {
            ((ev.oracle_passed as u64 * 10_000) / ev.oracle_total as u64) as u32
        } else {
            0
        }
    } else if ev.public_all && ev.fuzz_crashes == 0 {
        10_000
    } else {
        0
    };
    let has_code = u8::from(!code.trim().is_empty());
    let neg_rt = -(ev.runtime_ms.min(i64::MAX as u64) as i64);
    (
        u8::from(ev.verified_all),
        pub_bps,
        oracle_bps,
        u8::from(ev.tle_passed),
        u8::from(ev.verify_cmd_passed),
        consensus_votes,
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

    let t0 = Instant::now();
    let deadline = tokio::time::Instant::now() + opts.timeout;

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
    let oracle_json_path = ws.join("oracle_cases.json");
    let small_json_path = ws.join("small_inputs.json");
    if oracle_valid && oracle_json_path.is_file() {
        if let Ok(raw) = std::fs::read_to_string(&oracle_json_path) {
            if let Ok(pairs) = serde_json::from_str::<Vec<(String, String)>>(&raw) {
                let capped: Vec<(String, String)> = pairs.into_iter().take(100).collect();
                out.oracle_total = capped.len();
                let mut mismatches: Vec<(usize, String)> = Vec::new();
                let t_or = Instant::now();
                let small_timeout = Duration::from_millis(1200);
                for (idx, (inp, exp)) in capped.iter().enumerate() {
                    if t_or.elapsed() > Duration::from_secs(6) {
                        mismatches.push((
                            999_999,
                            format!(
                                "ORACLE TIMEOUT after {idx}/{} small cases",
                                out.oracle_total
                            ),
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
                                        truncate_chars(inp, 120),
                                        truncate_chars(&exp_n, 100),
                                        truncate_chars(&got, 100)
                                    ),
                                ));
                            }
                        }
                        Ok(run) => {
                            mismatches.push((
                                inp.len(),
                                format!(
                                    "Oracle crash/timeout {idx}: input={:?} err={}",
                                    truncate_chars(inp, 120),
                                    tail_chars(run.stderr.trim(), 180)
                                ),
                            ));
                        }
                        Err(e) => {
                            mismatches.push((inp.len(), format!("Oracle spawn error {idx}: {e}")));
                        }
                    }
                }
                out.oracle_all = out.oracle_total > 0 && out.oracle_passed == out.oracle_total;
                if !out.oracle_all {
                    mismatches.sort_by_key(|(sz, _)| *sz);
                    let top: Vec<String> = mismatches.into_iter().take(3).map(|(_, s)| s).collect();
                    out.feedback = format!(
                        "Public tests ALL PASSED ({}/{}), but differential oracle passed only {}/{}.\nSmallest failing counterexamples:\n- {}",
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
                for (idx, inp) in smalls.iter().take(25).enumerate() {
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
                            hasher.update(normalize_stdout(&run.stdout).as_bytes());
                            hasher.update(b"\x1f");
                            count += 1;
                        }
                        Ok(run) => {
                            out.fuzz_crashes += 1;
                            out.feedback = format!(
                                "Public tests passed, but crashed/timed out on small fuzz input {idx}: input={:?} err={}",
                                truncate_chars(inp, 120),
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
                    out.fuzz_sig = Some(format!("{:x}", hasher.finalize()));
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

    let runner_path = ws.join("_gen_functional_verify.py");
    if !runner_path.is_file() {
        let script = build_functional_verifier_script(func_name, oracle_valid, max_valid, tle_ms);
        if let Err(e) = std::fs::write(&runner_path, script) {
            out.feedback = format!("failed writing functional verifier: {e}");
            return out;
        }
    }

    let hard_timeout = Duration::from_millis((tle_ms * 3 + 5000).max(9000));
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
    raw = Path("solution.py").read_text(encoding="utf-8", errors="replace")
    preamble = (
        "from typing import *\nfrom collections import *\nfrom itertools import *\n"
        "from functools import *\nfrom heapq import *\nfrom bisect import *\n"
        "import math, sys, re, json\nsys.setrecursionlimit(200000)\n\n"
    )
    ns = {{}}
    exec(compile(preamble + raw, "solution.py", "exec"), ns)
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
        "fuzz_sig": None,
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
        pairs = pickle.load(open("oracle_cases.pkl", "rb"))
        out["oracle_total"] = len(pairs)
        mismatches = []
        t_or = time.monotonic()
        for idx, (inp, exp) in enumerate(pairs):
            if time.monotonic() - t_or > 3.5:
                mismatches.append((999999, f"ORACLE TIMEOUT after {{idx}}/{{len(pairs)}} small cases"))
                break
            try:
                got = fn(*copy.deepcopy(inp))
                if eq(got, exp):
                    out["oracle_passed"] += 1
                else:
                    mismatches.append((len(repr(inp)), f"Counterexample {{idx}}: input={{inp!r}} expected={{exp!r}} got={{got!r}}"[:360]))
            except Exception as e:
                mismatches.append((len(repr(inp)), f"Oracle crash {{idx}}: input={{inp!r}} err={{type(e).__name__}}: {{e}}"[:360]))
        out["oracle_all"] = (out["oracle_passed"] == out["oracle_total"] and out["oracle_total"] > 0)
        if not out["oracle_all"]:
            mismatches.sort(key=lambda x: x[0])
            top = [m[1] for m in mismatches[:3]]
            out["feedback"] = (
                f"Public tests ALL PASSED ({{out['public_passed']}}/{{out['public_total']}}), "
                f"but differential brute-force oracle passed only {{out['oracle_passed']}}/{{out['oracle_total']}}.\n"
                f"Smallest failing counterexamples:\n- " + "\n- ".join(top)
            )
            out["runtime_ms"] = int((time.monotonic() - t_total) * 1000)
            print(json.dumps(out))
            return
    elif Path("small_inputs.pkl").is_file():
        smalls = pickle.load(open("small_inputs.pkl", "rb"))[:35]
        outs = []
        for idx, inp in enumerate(smalls):
            try:
                outs.append(fn(*copy.deepcopy(inp)))
            except Exception as e:
                out["fuzz_crashes"] += 1
                out["feedback"] = f"Public tests passed, but crashed on small fuzz input {{idx}}: input={{inp!r}} err={{type(e).__name__}}: {{e}}"[:420]
                out["runtime_ms"] = int((time.monotonic() - t_total) * 1000)
                print(json.dumps(out))
                return
        if outs:
            out["fuzz_sig"] = hashlib.sha256(repr(outs).encode("utf-8")).hexdigest()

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
// Stage 0: Shared Brute-Force Oracle & Stress Generator
// ---------------------------------------------------------------------------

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

fn build_oracle_prompt(
    problem_text: &str,
    public_tests: &[PublicTestCase],
    is_functional: bool,
    func_name: &str,
    prev_error: &str,
) -> String {
    let pub_preview = truncate_chars(
        &serde_json::to_string_pretty(&public_tests.iter().take(4).collect::<Vec<_>>())
            .unwrap_or_default(),
        1200,
    );
    let err_block = if prev_error.trim().is_empty() {
        String::new()
    } else if prev_error.contains("TRUNCATED")
        || prev_error.contains("SyntaxError")
        || prev_error.contains("never closed")
    {
        format!(
            "\nCRITICAL — Previous attempt failed with syntax/truncation:\n{prev_error}\nDO NOT write hardcoded literal arrays or matrices (>4 elements)! Use ONLY compact programmatic `random.Random` loops and keep the ENTIRE module strictly under 55 lines so it cannot truncate.\n"
        )
    } else {
        format!("\nPrevious attempt failed validation with:\n{prev_error}\nFix the exact bug cleanly.\n")
    };

    if is_functional {
        let (n_args, sig_hint) = infer_functional_arity(public_tests);
        format!(
            "Write a SINGLE ultra-compact Python 3 module (<60 lines, NO comments, NO hardcoded literal arrays >4 elements — use ONLY programmatic `random.Random` loops!) for differential testing and max-constraint TLE checking:\n\nPROBLEM:\n{problem_text}\n\nPUBLIC TESTS:\n{pub_preview}\n\nEXACT ARITY ({n_args} args): {sig_hint}\n{err_block}\nOutput ONLY ONE ```python ... ``` block defining:\n1. `UNIQUE_OUTPUT = True` (set False ONLY if multiple distinct outputs are valid; if False also define `def check_valid(args, out) -> bool:`).\n2. `def brute(*args):` (exact {n_args} positional args matching `{func_name}`): simple, obviously-correct naive/brute-force implementation for small inputs that passes 100% of the public tests.\n3. `def gen_small_cases(seed=42):` returns ~120 VALID tuples of length {n_args} strictly obeying ALL problem constraints: FIRST ~20 deterministic degenerate/boundary cases (minimum size n=1/n=2, all-zeros, all-equal, min/max values, sorted, reverse-sorted, k=0/1/n), THEN ~100 small random cases (N<=7 so `brute` runs <2ms each) built in a short `for` loop.\n4. `def gen_max_cases():` returns 2 VALID max-constraint tuples of length {n_args} constructed programmatically with `random.Random(123)` (NEVER paste literal arrays!).\nDouble-check `gen_small_cases` NEVER calls `randint(a, b)` with `a > b` and NEVER violates any constraint."
        )
    } else {
        format!(
            "Write a SINGLE ultra-compact Python 3 module (<60 lines, NO comments, NO hardcoded literal arrays — programmatic `random.Random` loops only) for differential testing and max-constraint TLE checking of the stdin/stdout problem below.\n\nPROBLEM:\n{problem_text}\n\nPUBLIC TESTS:\n{pub_preview}\n{err_block}\nOutput ONLY ONE ```python ... ``` block defining:\n1. `UNIQUE_OUTPUT = True`\n2. `def brute(inp: str) -> str:` obviously-correct brute-force oracle for small inputs.\n3. `def gen_small_cases(seed: int = 42) -> list[str]:` ~100 valid small stdin strings (include minimum-size n=1/2, all-zeros/all-equal, sorted/reverse-sorted boundary cases + random small cases via a short loop).\n4. `def gen_max_cases() -> list[str]:` 2 valid max-constraint stdin strings built programmatically.\n"
        )
    }
}

#[derive(Debug, Deserialize)]
struct OracleValidationJson {
    pub_all: bool,
    pub_ok: usize,
    pub_total: usize,
    pub_err: String,
    unique_output: bool,
    n_small_inputs: usize,
    n_oracle_pairs: usize,
    n_max_cases: usize,
    small_gen_err: String,
    max_gen_err: String,
    #[serde(default)]
    syntax_err: String,
}

async fn validate_oracle_code(
    python_bin: &str,
    stage0_dir: &Path,
    oracle_code: &str,
    public_tests: &[PublicTestCase],
    is_functional: bool,
) -> OracleStageReport {
    let mut rep = OracleStageReport {
        enabled: true,
        pub_total: public_tests.len(),
        ..Default::default()
    };

    let preamble = "from typing import *\nfrom collections import *\nfrom itertools import *\nfrom functools import *\nfrom heapq import *\nfrom bisect import *\nimport math, random, sys, re, json\nsys.setrecursionlimit(200000)\n\n";
    if let Err(e) = std::fs::write(
        stage0_dir.join("oracle_suite.py"),
        format!("{preamble}{oracle_code}\n"),
    ) {
        rep.error = Some(format!("write oracle_suite.py: {e}"));
        return rep;
    }
    if let Err(e) = std::fs::write(
        stage0_dir.join("public_tests.json"),
        serde_json::to_string(public_tests).unwrap_or_else(|_| "[]".into()),
    ) {
        rep.error = Some(format!("write public_tests.json: {e}"));
        return rep;
    }

    let (n_args, _) = infer_functional_arity(public_tests);
    let mode_str = if is_functional { "functional" } else { "stdin" };
    let validator_script = format!(
        r#"import ast, copy, json, math, pickle, random, sys, time, types

TESTTYPE = {mode_str:?}
N_ARGS = {n_args}

def load_oracle_module_with_salvage(path):
    src = open(path, "r", encoding="utf-8").read()
    mod = types.ModuleType("oracle_suite")
    syntax_err = ""
    try:
        code_obj = compile(src, path, "exec")
        exec(code_obj, mod.__dict__)
        return mod, syntax_err
    except SyntaxError as e:
        syntax_err = f"SyntaxError line {{e.lineno}}: {{e.msg}}"
    except Exception as e:
        syntax_err = f"ImportError: {{type(e).__name__}}: {{e}}"
        return mod, syntax_err

    # Tail-truncation AST salvage: walk back to the last complete top-level statement
    # so an unclosed list/paren in gen_max_cases() does not discard a valid brute()/gen_small_cases().
    lines = src.splitlines()
    for cut in range(len(lines) - 1, 0, -1):
        # Prefer cutting right before a top-level def/class/assignment or at line boundaries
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

osmod, syntax_err = load_oracle_module_with_salvage("oracle_suite.py")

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
        cp = [mutate_value(x, rng, variant % 5) for x in v]
        return cp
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

pub_tests = json.load(open("public_tests.json"))
unique_out = bool(getattr(osmod, "UNIQUE_OUTPUT", True))
pub_ok = 0
pub_err = ""
has_brute = callable(getattr(osmod, "brute", None))
t_pub = time.monotonic()
if not has_brute:
    pub_err = "missing brute() function"
else:
    for idx, t in enumerate(pub_tests):
        if time.monotonic() - t_pub > 2.5:
            pub_err = f"brute timeout on public test {{idx}}"
            break
        try:
            if TESTTYPE == "functional":
                arg_lines = [ln for ln in str(t["input"]).splitlines() if ln.strip() != ""]
                args = tuple(pv(ln) for ln in arg_lines)
                exp = pv(str(t["output"]))
                got = osmod.brute(*copy.deepcopy(args))
                ok = eq(got, exp) if unique_out else (bool(osmod.check_valid(copy.deepcopy(args), got)) and bool(osmod.check_valid(copy.deepcopy(args), exp)))
                if ok:
                    pub_ok += 1
                else:
                    pub_err = f"public test {{idx}}: brute got {{got!r}}, expected {{exp!r}}"[:220]
                    break
            else:
                got = norm_s(osmod.brute(str(t["input"])))
                exp = norm_s(str(t["output"]))
                if got == exp:
                    pub_ok += 1
                else:
                    pub_err = f"public test {{idx}}: brute got {{got[:80]!r}}, expected {{exp[:80]!r}}"[:220]
                    break
        except Exception as e:
            pub_err = f"public test {{idx}}: {{type(e).__name__}}: {{e}}"[:220]
            break

pub_all = (pub_ok == len(pub_tests) and len(pub_tests) > 0)

small_inputs = []
small_gen_err = ""
if callable(getattr(osmod, "gen_small_cases", None)):
    try:
        raw_small = osmod.gen_small_cases(42)
        for c in list(raw_small)[:180]:
            if TESTTYPE == "functional":
                tup = c if isinstance(c, tuple) else (c,)
                if len(tup) == N_ARGS:
                    small_inputs.append(tup)
            else:
                if isinstance(c, str) and c.strip():
                    small_inputs.append(c)
    except Exception as e:
        small_gen_err = f"gen_small_cases: {{type(e).__name__}}: {{e}}"[:180]
else:
    small_gen_err = "missing gen_small_cases()"

if len(small_inputs) < 12:
    for fb in synthesize_fallback_small_inputs(pub_tests):
        small_inputs.append(fb)
        if len(small_inputs) >= 48:
            break

oracle_pairs = []
if pub_all and unique_out and small_inputs and has_brute:
    t0 = time.monotonic()
    for c in small_inputs:
        if time.monotonic() - t0 > 2.5:
            break
        try:
            if TESTTYPE == "functional":
                exp = osmod.brute(*copy.deepcopy(c))
            else:
                exp = norm_s(osmod.brute(c))
            oracle_pairs.append((c, exp))
        except Exception:
            continue

max_cases = []
max_gen_err = ""
if callable(getattr(osmod, "gen_max_cases", None)):
    try:
        raw_max = osmod.gen_max_cases()
        for c in list(raw_max)[:2]:
            if TESTTYPE == "functional":
                tup = c if isinstance(c, tuple) else (c,)
                if len(tup) == N_ARGS:
                    max_cases.append(tup)
            else:
                if isinstance(c, str) and c.strip():
                    max_cases.append(c)
    except Exception as e:
        max_gen_err = f"gen_max_cases: {{type(e).__name__}}: {{e}}"[:180]
else:
    max_gen_err = "missing gen_max_cases()"

if TESTTYPE == "functional":
    with open("oracle_cases.pkl", "wb") as fh:
        pickle.dump(oracle_pairs, fh)
    with open("small_inputs.pkl", "wb") as fh:
        pickle.dump(small_inputs, fh)
    with open("max_cases.pkl", "wb") as fh:
        pickle.dump(max_cases, fh)
else:
    with open("oracle_cases.json", "w", encoding="utf-8") as fh:
        json.dump(oracle_pairs, fh)
    with open("small_inputs.json", "w", encoding="utf-8") as fh:
        json.dump(small_inputs, fh)
    with open("max_cases.json", "w", encoding="utf-8") as fh:
        json.dump(max_cases, fh)

print(json.dumps({{
    "pub_all": pub_all,
    "pub_ok": pub_ok,
    "pub_total": len(pub_tests),
    "pub_err": pub_err,
    "unique_output": unique_out,
    "n_small_inputs": len(small_inputs),
    "n_oracle_pairs": len(oracle_pairs),
    "n_max_cases": len(max_cases),
    "small_gen_err": small_gen_err,
    "max_gen_err": max_gen_err,
    "syntax_err": syntax_err,
}}))
"#
    );

    let val_path = stage0_dir.join("_validate_oracle.py");
    if let Err(e) = std::fs::write(&val_path, validator_script) {
        rep.error = Some(format!("write validator: {e}"));
        return rep;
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
            rep.error = Some(format!("spawn validator: {e}"));
            return rep;
        }
    };

    match tokio::time::timeout(Duration::from_secs(8), child.wait_with_output()).await {
        Ok(Ok(out)) => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let last_line = stdout
                .lines()
                .rev()
                .find(|l| !l.trim().is_empty())
                .unwrap_or("");
            if out.status.success() {
                if let Ok(parsed) = serde_json::from_str::<OracleValidationJson>(last_line) {
                    rep.pub_all = parsed.pub_all;
                    rep.pub_ok = parsed.pub_ok;
                    rep.pub_total = parsed.pub_total;
                    rep.unique_output = parsed.unique_output;
                    rep.n_small_inputs = parsed.n_small_inputs;
                    rep.n_oracle_pairs = parsed.n_oracle_pairs;
                    rep.n_max_cases = parsed.n_max_cases;
                    rep.oracle_valid =
                        parsed.pub_all && parsed.unique_output && parsed.n_oracle_pairs >= 15;
                    rep.max_valid = parsed.n_max_cases >= 1;
                    let err_note = [
                        parsed.syntax_err,
                        parsed.pub_err,
                        parsed.small_gen_err,
                        parsed.max_gen_err,
                    ]
                    .into_iter()
                    .filter(|s| !s.trim().is_empty())
                    .collect::<Vec<_>>()
                    .join("; ");
                    if !err_note.is_empty() {
                        rep.error = Some(err_note);
                    }
                    return rep;
                }
            }
            let stderr = String::from_utf8_lossy(&out.stderr);
            rep.error = Some(tail_chars(
                if !stderr.trim().is_empty() {
                    stderr.trim()
                } else {
                    stdout.trim()
                },
                240,
            ));
            rep
        }
        Ok(Err(e)) => {
            rep.error = Some(format!("validator wait error: {e}"));
            rep
        }
        Err(_) => {
            rep.error = Some("OracleValidationTimeout(8s)".into());
            rep
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_stage0_oracle(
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
) -> OracleStageReport {
    let t0 = Instant::now();
    let mut best = OracleStageReport {
        enabled: true,
        pub_total: public_tests.len(),
        ..Default::default()
    };
    let mut best_artifacts: HashMap<&'static str, Vec<u8>> = HashMap::new();
    let artifact_names: &[&'static str] = if is_functional {
        &["oracle_cases.pkl", "small_inputs.pkl", "max_cases.pkl"]
    } else {
        &["oracle_cases.json", "small_inputs.json", "max_cases.json"]
    };

    let mut tot_pt = 0u64;
    let mut tot_ct = 0u64;
    let mut tot_rt = 0u64;
    let mut api_calls = 0usize;
    let mut attempts = 0usize;
    let mut prev_err = String::new();

    for attempt in 0..3 {
        let elapsed = t0.elapsed();
        if elapsed + Duration::from_secs(12) >= budget {
            break;
        }
        let rem = budget.saturating_sub(elapsed);
        attempts += 1;

        let prompt =
            build_oracle_prompt(problem_text, public_tests, is_functional, func_name, &prev_err);
        let call_timeout = rem.min(Duration::from_secs(75)).max(Duration::from_secs(20));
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
                temperature: if attempt == 0 {
                    0.0
                } else if attempt == 1 {
                    0.15
                } else {
                    0.25
                },
                max_tokens: 3072,
                reasoning_effort: "low",
                max_thinking_tokens: Some(256),
                timeout: call_timeout,
            },
            None,
        )
        .await;

        if res.api_called {
            api_calls += 1;
            tot_pt += res.prompt_tokens;
            tot_ct += res.completion_tokens;
            tot_rt += res.reasoning_tokens;
        }

        let (code, unclosed_fence) = extract_code_block_with_meta(&res.content);
        let truncated =
            unclosed_fence || res.finish_reason == "length" || res.finish_reason == "timeout";
        if code.trim().is_empty() {
            prev_err = if truncated {
                format!("TRUNCATED ({}): empty code block", res.finish_reason)
            } else {
                res.error.unwrap_or_else(|| "empty_code".into())
            };
            continue;
        }

        let val = validate_oracle_code(python_bin, stage0_dir, &code, public_tests, is_functional)
            .await;
        let cur_score = (
            u8::from(val.oracle_valid && val.max_valid),
            u8::from(val.oracle_valid),
            u8::from(val.max_valid),
            val.n_oracle_pairs,
            val.n_max_cases,
            val.n_small_inputs,
        );
        let best_score = (
            u8::from(best.oracle_valid && best.max_valid),
            u8::from(best.oracle_valid),
            u8::from(best.max_valid),
            best.n_oracle_pairs,
            best.n_max_cases,
            best.n_small_inputs,
        );
        if cur_score >= best_score {
            best = val.clone();
            for &name in artifact_names {
                if let Ok(bytes) = std::fs::read(stage0_dir.join(name)) {
                    best_artifacts.insert(name, bytes);
                }
            }
        }
        if val.oracle_valid && val.max_valid {
            break;
        }
        let val_err = val.error.unwrap_or_else(|| "oracle_invalid".into());
        prev_err = if truncated {
            format!("TRUNCATED (finish_reason={}): {val_err}", res.finish_reason)
        } else {
            val_err
        };
    }

    for (name, bytes) in best_artifacts {
        let _ = std::fs::write(stage0_dir.join(name), bytes);
    }

    best.enabled = true;
    best.attempts = attempts;
    best.api_calls = api_calls;
    best.prompt_tokens = tot_pt;
    best.completion_tokens = tot_ct;
    best.reasoning_tokens = tot_rt;
    best.wall_ms = t0.elapsed().as_millis() as u64;
    best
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

fn build_round1_prompt(shared_prefix: &str, strategy: &BranchStrategy, tle_ms: u64) -> String {
    format!(
        "{shared_prefix}\n{}\n(If this algorithmic family does not fit cleanly, switch immediately to the optimal algorithm.)\nEnsure time/space complexity passes max constraints well under {:.1}s. Return ONLY one complete, self-contained ```python ... ``` block.",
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
    let hint = if round_num >= 3 {
        "If the previous approach is fundamentally flawed or too slow, replace it with a clean, provably optimal algorithm."
    } else {
        "Trace the failing input step by step, pinpoint the exact bug (logic, edge case, indexing, modulo, or complexity), and fix it."
    };
    format!(
        "{shared_prefix}\n{}\n\n{trace_block}Previous code (Round {}):\n```python\n{}\n```\n\nLOCAL EXECUTION FEEDBACK:\n{}\n\n{hint}\nOutput ONLY the complete corrected ```python ... ``` solution.",
        strategy.directive,
        round_num - 1,
        truncate_chars(prev_code, 4200),
        truncate_chars(feedback, 1200)
    )
}

fn copy_stage0_artifacts(stage0_dir: &Path, branch_dir: &Path) {
    for fname in [
        "public_tests.json",
        "oracle_cases.pkl",
        "small_inputs.pkl",
        "max_cases.pkl",
        "oracle_cases.json",
        "small_inputs.json",
        "max_cases.json",
    ] {
        let src = stage0_dir.join(fname);
        if src.is_file() {
            let _ = std::fs::copy(&src, branch_dir.join(fname));
        }
    }
}

/// Run the full native Rust parallel solver and return the complete telemetry report.
pub async fn execute_solve(cli: &SolveCli) -> Result<SolveReport> {
    let t_start = Instant::now();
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
    let client = build_http_client(
        false,
        Duration::from_secs(cli.timeout_secs.max(120) + 30),
    )?;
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

    // ---- STAGE 0: Shared Brute-Force Oracle & Stress Generator ----
    let stage0_report = if cli.oracle && !public_tests.is_empty() {
        let stage0_budget = Duration::from_secs((cli.timeout_secs / 2).clamp(55, 105));
        run_stage0_oracle(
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
            stage0_budget,
        )
        .await
    } else {
        OracleStageReport {
            enabled: false,
            pub_total: public_tests.len(),
            ..Default::default()
        }
    };

    let oracle_valid = stage0_report.oracle_valid;
    let max_valid = stage0_report.max_valid;
    let oracle_requested = cli.oracle && !public_tests.is_empty();

    // ---- STAGE 1: K-Way Concurrent Tokio Hypothesis Branching + Counterexample Repair ----
    let strategies = default_branch_strategies(cli.parallel);
    let k_branches = strategies.len();
    let max_rounds = cli.max_rounds.max(1);
    let stage1_budget = Duration::from_secs(cli.timeout_secs.max(10));
    let stage1_t0 = Instant::now();
    let cancel = Arc::new(SharedCancel::new());

    let mut join_set: JoinSet<BranchInternalResult> = JoinSet::new();
    for (b_idx, strategy) in strategies.into_iter().enumerate() {
        let client_c = client.clone();
        let url_c = chat_url.clone();
        let api_key_c = cli.api_key.clone();
        let model_c = cli.model.clone();
        let python_c = cli.python_bin.clone();
        let shared_prefix_c = shared_prefix.clone();
        let public_tests_c = public_tests.clone();
        let verify_cmd_c = cli.verify_cmd.clone();
        let func_name_c = func_name.clone();
        let effort_r1 = cli.effort;
        let tle_ms = cli.tle_ms;
        let cancel_c = Arc::clone(&cancel);
        let branch_dir = temp_root.path().join(&strategy.id);
        std::fs::create_dir_all(&branch_dir)?;
        copy_stage0_artifacts(&stage0_dir, &branch_dir);

        join_set.spawn(async move {
            let b_t0 = Instant::now();
            let mut best_code = String::new();
            let mut best_ev = VerificationOutcome {
                public_total: public_tests_c.len(),
                oracle_valid,
                oracle_total: stage0_report.n_oracle_pairs,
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

            for rnd in 1..=max_rounds {
                if cancel_c.is_cancelled() {
                    b_cancelled = true;
                    break;
                }
                let elapsed = stage1_t0.elapsed();
                if rnd > 1 && elapsed + Duration::from_secs(20) >= stage1_budget {
                    break;
                }
                let rem = stage1_budget
                    .saturating_sub(elapsed)
                    .max(Duration::from_secs(12));

                let (user_msg, temp, eff_str, max_tok, max_think, call_timeout) = if rnd == 1 {
                    (
                        build_round1_prompt(&shared_prefix_c, &strategy, tle_ms),
                        strategy.temp_r1,
                        effort_r1.as_str(),
                        2400u32,
                        strategy.think_r1,
                        rem.min(Duration::from_secs(115)).max(Duration::from_secs(45)),
                    )
                } else {
                    let base_code = if cur_code.trim().is_empty() {
                        &best_code
                    } else {
                        &cur_code
                    };
                    let base_think = if rnd == 2 { 450u32 } else { 640u32 };
                    let scaled = rem
                        .as_secs()
                        .saturating_sub(25)
                        .saturating_mul(4)
                        .clamp(160, base_think as u64) as u32;
                    (
                        build_repair_prompt(
                            &shared_prefix_c,
                            &strategy,
                            rnd,
                            base_code,
                            &cur_feedback,
                            &prior_trace,
                        ),
                        if rnd == 2 {
                            0.20
                        } else if rnd == 3 {
                            0.25
                        } else {
                            0.35
                        },
                        if rnd == 2 { "low" } else { "medium" },
                        if rnd == 2 { 2600u32 } else { 3072u32 },
                        scaled,
                        rem.min(Duration::from_secs(115)).max(Duration::from_secs(40)),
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
                )
                .await;

                if res.api_called {
                    b_calls += 1;
                    b_pt += res.prompt_tokens;
                    b_ct += res.completion_tokens;
                    b_rt += res.reasoning_tokens;
                }
                if res.cancelled || cancel_c.is_cancelled() {
                    b_cancelled = true;
                    break;
                }

                rounds_done = rnd;
                let (mut code, mut unclosed_fence) = extract_code_block_with_meta(&res.content);
                let mut branch_truncated =
                    unclosed_fence || res.finish_reason == "length" || res.finish_reason == "timeout";

                // Native multi-language syntax gate: never let a rookie SyntaxError/truncation
                // waste a full test/repair round — run an instant low-thinking syntax-only repair.
                if !code.trim().is_empty() && !cancel_c.is_cancelled() {
                    let syn = crate::syntax_gate::check_code(
                        crate::syntax_gate::SyntaxLang::Python,
                        &code,
                        Some(&python_c),
                    )
                    .await;
                    if !syn.ok && stage1_t0.elapsed() + Duration::from_secs(18) < stage1_budget {
                        let syn_prompt = format!(
                            "Your Python code failed the native syntax check:\n{}\n\nBROKEN CODE:\n```python\n{}\n```\n\nFix ONLY the syntax/truncation issue cleanly (NO comments, NO giant literal tables) and output ONE complete, syntactically valid ```python ... ``` block.",
                            syn.format_diagnostic(),
                            truncate_chars(&code, 5500),
                        );
                        let fix_res = stream_chat_completion(
                            &client_c,
                            ChatRequestOpts {
                                url: &url_c,
                                api_key: &api_key_c,
                                model: &model_c,
                                messages: vec![
                                    json!({"role": "system", "content": system_prompt}),
                                    json!({"role": "user", "content": syn_prompt}),
                                ],
                                temperature: 0.05,
                                max_tokens: max_tok.saturating_add(512).min(4096),
                                reasoning_effort: "low",
                                max_thinking_tokens: Some(64),
                                timeout: Duration::from_secs(45),
                            },
                            Some(&cancel_c),
                        )
                        .await;
                        if fix_res.api_called {
                            b_calls += 1;
                            b_pt += fix_res.prompt_tokens;
                            b_ct += fix_res.completion_tokens;
                            b_rt += fix_res.reasoning_tokens;
                        }
                        if fix_res.cancelled || cancel_c.is_cancelled() {
                            b_cancelled = true;
                            break;
                        }
                        let (fixed_code, fixed_unclosed) =
                            extract_code_block_with_meta(&fix_res.content);
                        if !fixed_code.trim().is_empty() {
                            code = fixed_code;
                            unclosed_fence = fixed_unclosed;
                            branch_truncated = unclosed_fence
                                || fix_res.finish_reason == "length"
                                || fix_res.finish_reason == "timeout";
                        }
                    }
                }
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
                cur_feedback = if branch_truncated && !ev.verified_all {
                    format!(
                        "TRUNCATED OUTPUT (finish_reason={}) caused incomplete/broken code. Write a concise, complete solution with NO comments.\n{}",
                        res.finish_reason, ev.feedback
                    )
                } else {
                    ev.feedback.clone()
                };

                // Instant early-cancel check:
                // - When oracle is valid & complete (and TLE checked), 1 verified branch can early-cancel.
                // - When oracle is INVALID (`oracle_requested && !oracle_valid`), NEVER claim fake
                //   consensus from `verified_no_sig` (zero fuzz inputs); require >=2 independent
                //   branches agreeing on a real non-empty differential `fuzz_sig`.
                if ev.verified_all {
                    let mut should_cancel = false;
                    {
                        let mut w = cancel_c.winner.lock().unwrap();
                        if !oracle_requested || k_branches == 1 || (oracle_valid && ev.oracle_total >= 50) {
                            if w.branch_idx.is_none() {
                                w.branch_idx = Some(b_idx);
                                w.early_cancelled = k_branches > 1;
                                w.winning_round = rnd;
                                should_cancel = true;
                            }
                        } else if let Some(sig) = ev.fuzz_sig.as_ref().filter(|s| !s.is_empty()) {
                            w.verified_sigs.insert(b_idx, sig.clone());
                            let agreeing = w.verified_sigs.values().filter(|s| *s == sig).count();
                            if agreeing >= 2 && w.branch_idx.is_none() {
                                w.branch_idx = Some(b_idx);
                                w.early_cancelled = true;
                                w.consensus_won = true;
                                w.winning_round = rnd;
                                should_cancel = true;
                            }
                        } else {
                            // No fuzz signature available: record completion without falsely
                            // triggering early-cancel or consensus_won.
                            if !w.verified_no_sig.contains(&b_idx) {
                                w.verified_no_sig.push(b_idx);
                            }
                        }
                    }
                    if should_cancel {
                        cancel_c.trigger_cancel();
                    }
                    // This branch has 0 local errors remaining; stop repairing it.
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
                last_feedback: truncate_chars(&best_ev.feedback, 220),
            };
            BranchInternalResult {
                report,
                best_code,
                best_eval: best_ev,
            }
        });
    }

    let mut branch_results: Vec<BranchInternalResult> = Vec::with_capacity(k_branches);
    while let Some(res) = join_set.join_next().await {
        match res {
            Ok(br) => branch_results.push(br),
            Err(e) => tracing::warn!("branch join error: {e}"),
        }
    }
    branch_results.sort_by_key(|b| b.report.branch_idx);
    if branch_results.is_empty() {
        bail!("all parallel solver branches failed to join");
    }

    // Cross-branch fuzz consensus counts
    let mut sig_counts: HashMap<String, usize> = HashMap::new();
    for br in &branch_results {
        if br.best_eval.verified_all {
            if let Some(sig) = &br.best_eval.fuzz_sig {
                *sig_counts.entry(sig.clone()).or_insert(0) += 1;
            }
        }
    }

    let winner_snapshot = cancel.winner.lock().unwrap().clone();
    let chosen_idx = winner_snapshot
        .branch_idx
        .filter(|&i| i < branch_results.len())
        .unwrap_or_else(|| {
            branch_results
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
        });

    let mut chosen_code = branch_results[chosen_idx].best_code.clone();
    let mut chosen_ev = branch_results[chosen_idx].best_eval.clone();
    let mut winning_branch = branch_results[chosen_idx].report.branch_id.clone();
    let winning_round = if winner_snapshot.winning_round > 0 {
        winner_snapshot.winning_round
    } else {
        branch_results[chosen_idx].report.rounds_done.max(1)
    };

    // ---- STAGE 2: Optional 1 Medium-Reasoning Synthesis/Repair Pass (strictly non-regressing) ----
    let mut stage2_report = Stage2Report::default();
    if cli.stage2 && !winner_snapshot.early_cancelled && !chosen_ev.verified_all {
        stage2_report.ran = true;
        let s2_t0 = Instant::now();
        let s2_dir = temp_root.path().join("stage2");
        std::fs::create_dir_all(&s2_dir)?;
        copy_stage0_artifacts(&stage0_dir, &s2_dir);

        let other_notes: Vec<String> = branch_results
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

        let s2_prompt = format!(
            "{shared_prefix}\nFINAL SYNTHESIS & REPAIR PASS:\nBest candidate so far ({} — {}):\n```python\n{}\n```\n\nEXACT LOCAL VERIFICATION FAILURE:\n{}\n\nOther attempted branches:\n{}\n\nThink carefully from first principles, identify the exact algorithmic/edge-case/complexity flaw, and write a clean, provably optimal, complete ```python ... ``` solution.",
            branch_results[chosen_idx].report.branch_id,
            branch_results[chosen_idx].report.label,
            truncate_chars(&chosen_code, 4500),
            truncate_chars(&chosen_ev.feedback, 1400),
            other_notes.join("\n")
        );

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
                temperature: 0.10,
                max_tokens: 4096,
                reasoning_effort: "high",
                max_thinking_tokens: Some(1200),
                timeout: Duration::from_secs(140),
            },
            None,
        )
        .await;

        if r2.api_called {
            stage2_report.api_calls = 1;
            stage2_report.prompt_tokens = r2.prompt_tokens;
            stage2_report.completion_tokens = r2.completion_tokens;
            stage2_report.reasoning_tokens = r2.reasoning_tokens;
        }
        let s2_code = extract_code_block(&r2.content);
        if !s2_code.trim().is_empty() {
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
                chosen_code = s2_code;
                chosen_ev = s2_ev;
                winning_branch = format!("{winning_branch}+stage2");
                stage2_report.improved = true;
            }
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

    // Aggregate 100% honest telemetry across Stage 0 + ALL K branches + Stage 2
    let branch_reports: Vec<BranchReport> = branch_results.into_iter().map(|b| b.report).collect();
    let prompt_tokens = stage0_report.prompt_tokens
        + branch_reports.iter().map(|b| b.prompt_tokens).sum::<u64>()
        + stage2_report.prompt_tokens;
    let completion_tokens = stage0_report.completion_tokens
        + branch_reports
            .iter()
            .map(|b| b.completion_tokens)
            .sum::<u64>()
        + stage2_report.completion_tokens;
    let reasoning_tokens = stage0_report.reasoning_tokens
        + branch_reports
            .iter()
            .map(|b| b.reasoning_tokens)
            .sum::<u64>()
        + stage2_report.reasoning_tokens;
    let api_calls = stage0_report.api_calls
        + branch_reports.iter().map(|b| b.api_calls).sum::<usize>()
        + stage2_report.api_calls;
    let repair_rounds_total = branch_reports
        .iter()
        .map(|b| b.rounds_done.saturating_sub(1))
        .sum::<usize>();
    let repair_improved =
        branch_reports.iter().any(|b| b.repair_improved) || stage2_report.improved;

    // Self-hosted reference pricing ($0.05/1M in, $0.15/1M out)
    let estimated_cost_usd_local =
        (prompt_tokens as f64 * 0.05 + completion_tokens as f64 * 0.15) / 1_000_000.0;

    let report = SolveReport {
        schema: "hanzo_gen_solve_report/v1".into(),
        harness_label: format!(
            "harness-assisted (native Rust hanzo-gen solve {}--parallel {})",
            if cli.lean { "--lean " } else { "" },
            k_branches
        ),
        model: cli.model.clone(),
        base_url: cli.base_url.clone(),
        test_type: if is_functional {
            "functional".into()
        } else {
            "stdin".into()
        },
        lean: cli.lean,
        parallel: k_branches,
        max_rounds,
        tle_ms: cli.tle_ms,
        prompt_tokens,
        completion_tokens,
        reasoning_tokens,
        api_calls,
        wall_ms: t_start.elapsed().as_millis() as u64,
        oracle_valid,
        early_cancelled: winner_snapshot.early_cancelled,
        consensus_won: winner_snapshot.consensus_won,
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
            "[hanzo-gen solve] winner={} (R{}) verified={} pub={}/{} oracle={}/{} (valid={}) tle={} ec={} calls={} tok={}/{} (rtok={}) wall={}ms -> {}",
            report.winning_branch,
            report.winning_round,
            report.verified_all,
            report.public_passed,
            report.public_total,
            report.oracle_passed,
            report.oracle_total,
            report.oracle_valid,
            report.tle_passed,
            report.early_cancelled,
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
        assert_eq!(cli.parallel, 4);
        assert_eq!(cli.max_rounds, 4);
        assert_eq!(cli.timeout_secs, 150);
        assert_eq!(cli.tle_ms, 1500);
        assert!(!cli.oracle);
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
            base_url: format!("http://{addr}"),
            model: "mock-model".into(),
            api_key: String::new(),
            effort: SolveEffort::Low,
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

        // Exact reproduction of the LCBv6 Stage-0 failure mode:
        // brute() and gen_small_cases() are valid, but gen_max_cases() truncated mid-list!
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
        // Salvage recovers brute() + gen_small_cases() cleanly instead of crashing the whole module!
        assert!(rep.oracle_valid, "expected salvaged oracle_valid, err={:?}", rep.error);
        assert!(rep.n_oracle_pairs >= 20, "n_oracle_pairs={}", rep.n_oracle_pairs);
        assert!(!rep.max_valid, "truncated gen_max_cases must not claim max_valid");
        assert!(
            rep.error.as_deref().unwrap_or("").contains("SyntaxError"),
            "must still surface SyntaxError so Stage 0 retries for max_cases: {:?}",
            rep.error
        );

        // Even if the ENTIRE module is unparseable syntax garbage, fallback mutant fuzz inputs
        // must still be synthesized from public_tests.json so cross-branch fuzzing has real inputs!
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
}
