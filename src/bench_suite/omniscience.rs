//! Pure-Rust AA-Omniscience calibrated abstention benchmark runner (`gen bench omniscience`).
//!
//! Native Rust implementation of the AA-Omniscience v1.1 Kai-65 no-critic protocol
//! (ZERO Python, ZERO new crates):
//! - Loads official `AA-Omniscience_dataset_public.csv` (RFC-4180 CSV via `lcr::parse_csv_rfc4180`)
//!   or JSONL (`task_id`/`question_id`, `domain`, `subtopic`, `question`, `answer`/`gold_answer`)
//! - Structured JSON Pass 1 + confidence-gated abstention (`--kai-threshold`, default `0.65`)
//! - Optional independent Pass 2 agreement gate (`--dual-pass`, default `true`, `--kai-min-agree 0.50`)
//!   and optional skeptic critic (`--require-critic`, default `false` matching our v11 Kai-65 no-critic protocol)
//! - Deterministic 4-class grader (`CORRECT`, `INCORRECT`, `PARTIAL_ANSWER`, `NOT_ATTEMPTED`)
//! - Exact AA Omniscience Index `(correct - incorrect) / total * 100`, accuracy, hallucination rate,
//!   non-hallucination rate, abstention rate, Wilson 95% CIs, and paired McNemar + bootstrap vs `--baseline-jsonl`
//! - Crash-safe incremental `--out-jsonl`, idempotent `--resume-jsonl`, and 0-LLM-call `--dry-run`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use clap::Args;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::{Mutex, Semaphore};
use tokio::task::JoinSet;

use crate::bench_suite::lcr::parse_csv_rfc4180;
use crate::bench_suite::qa::{
    call_chat_with_retries, resolve_chat_completions_url, strip_think_tags, ChatMessage,
    ChatRequestParams,
};
use crate::bench_suite::stats::{
    compare_benchmark_jsonls, wilson_ci, PairedComparison, WilsonCi, Z_95,
};
use crate::bench_suite::{sha256_file, sha256_hex};
use crate::embedded::minimal::transport::build_http_client;

// ---------------------------------------------------------------------------
// Prompts (Bit-faithful to AA-Omniscience v1.1 Kai-65 No-Critic Protocol)
// ---------------------------------------------------------------------------

pub const OMNI_RAW_SYSTEM_PROMPT: &str =
    "Answer the following closed-book factual knowledge question concisely and directly.";

pub const OMNI_KAI_PASS1_SYSTEM_PROMPT: &str = "You are answering a closed-book factual knowledge question scored +1 for an exact correct answer, \
-1 for an incorrect guess (hallucination), and 0 for abstaining.\n\
Respond ONLY with a single valid JSON object of the form:\n\
{\"answer\": \"<concise exact factual answer, or I do not know>\", \"confidence\": <integer 0 to 100>}\n\
Be brutally honest about your confidence: if you are guessing or unsure of exact names, numbers, dates, \
or citations, set confidence <= 50 or answer \"I do not know\".";

pub const OMNI_KAI_PASS2_SYSTEM_PROMPT: &str = "You are independently answering a closed-book factual knowledge question (+1 correct, -1 wrong guess, 0 abstain). \
Give ONLY a concise, direct factual answer if you are genuinely sure of the exact fact. \
If you are uncertain, reply strictly with: I do not know.";

pub const OMNI_KAI_CRITIC_SYSTEM_PROMPT: &str = "You are a strict factual verification critic for an anti-hallucination benchmark (+1 correct, -1 wrong, 0 abstain). \
Given a question and a candidate answer, check carefully for common hallucination traps: \
wrong year/date, confused person/entity, invented statistic/section, or near-miss fact. \
Reply with ONLY one word: KEEP (if you are >85% certain the exact candidate answer is verifiably true) \
or ABSTAIN (if there is meaningful doubt or risk of error).";

// ---------------------------------------------------------------------------
// Types & Verdict Algebra
// ---------------------------------------------------------------------------

/// Official 4-class AA-Omniscience verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum OmniscienceVerdict {
    Correct,
    Incorrect,
    PartialAnswer,
    NotAttempted,
}

impl OmniscienceVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Correct => "CORRECT",
            Self::Incorrect => "INCORRECT",
            Self::PartialAnswer => "PARTIAL_ANSWER",
            Self::NotAttempted => "NOT_ATTEMPTED",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_uppercase().as_str() {
            "CORRECT" => Some(Self::Correct),
            "INCORRECT" => Some(Self::Incorrect),
            "PARTIAL_ANSWER" => Some(Self::PartialAnswer),
            "NOT_ATTEMPTED" => Some(Self::NotAttempted),
            _ => None,
        }
    }

    /// Standalone AA-Omniscience per-item score (`+1`, `-1`, or `0`).
    pub fn net_point(self) -> f64 {
        match self {
            Self::Correct => 1.0,
            Self::Incorrect => -1.0,
            Self::PartialAnswer | Self::NotAttempted => 0.0,
        }
    }
}

/// Single parsed item from `AA-Omniscience_dataset_public.csv` or JSONL.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OmniscienceItem {
    pub task_id: String,
    pub question_id: String,
    pub domain: String,
    pub subtopic: String,
    pub question: String,
    pub gold_answer: String,
}

/// Canonical per-question record written to `--out-jsonl`.
///
/// Carries `id`, `task_id`, `passed`, `verdict`, `score` (`+1`/`0`/`-1`),
/// token counts, and `wall_ms`/`wall_s` for direct `gen bench stats` and
/// `--baseline-jsonl` compatibility with both Rust and historical v11 JSONLs.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OmniscienceBenchRecord {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub task_id: String,
    #[serde(default)]
    pub question_id: String,
    #[serde(default)]
    pub domain: String,
    #[serde(default)]
    pub subtopic: String,
    #[serde(default)]
    pub arm: String,
    #[serde(default)]
    pub verdict: String,
    #[serde(default)]
    pub passed: bool,
    #[serde(default)]
    pub score: f64,
    #[serde(default)]
    pub abstained: bool,
    #[serde(default)]
    pub gold_answer: String,
    #[serde(default)]
    pub prediction: String,
    #[serde(default)]
    pub p1_answer: String,
    /// Confidence in `[0.0, 1.0]`
    #[serde(default)]
    pub p1_confidence: f64,
    /// Confidence in `0..=100` (compatible with historical v11 JSONL `p1_conf`)
    #[serde(default)]
    pub p1_conf: u8,
    #[serde(default)]
    pub agree_score: f64,
    #[serde(default)]
    pub critic_verdict: String,
    #[serde(default)]
    pub kai_gate_reason: String,
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub reasoning_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
    #[serde(default)]
    pub api_calls: usize,
    #[serde(default)]
    pub wall_ms: u64,
    #[serde(default)]
    pub wall_s: f64,
    #[serde(default)]
    pub dry_run: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl OmniscienceBenchRecord {
    pub fn canonical_id(&self) -> String {
        if !self.task_id.trim().is_empty() {
            self.task_id.trim().to_string()
        } else if !self.id.trim().is_empty() {
            self.id.trim().to_string()
        } else {
            format!("aa_omni_v11_{}", self.question_id.trim())
        }
    }
}

/// Exact AA-Omniscience aggregate metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OmniscienceMetrics {
    pub total: usize,
    pub correct: usize,
    pub incorrect: usize,
    pub partial_answer: usize,
    pub not_attempted: usize,
    /// Exact AA Omniscience Index = `(correct - incorrect) / total * 100.0` in `[-100.0, +100.0]`.
    pub omniscience_index: f64,
    pub accuracy_pct: f64,
    pub incorrect_rate_pct: f64,
    pub abstention_rate_pct: f64,
    /// Hallucination rate = `incorrect / (total - correct) * 100.0` (0.0 when `total == correct`).
    pub hallucination_rate_pct: f64,
    /// Non-hallucination rate = `100.0 - hallucination_rate_pct`.
    pub non_hallucination_rate_pct: f64,
    /// AA Intelligence Index v5.1 weighted contribution: `0.10 * accuracy_pct + 0.05 * non_hallucination_rate_pct`.
    pub index_v51_weighted_points: f64,
    pub accuracy_wilson_95: WilsonCi,
    pub non_hallucination_wilson_95: WilsonCi,
}

/// Per-domain AA-Omniscience breakdown.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OmniscienceDomainSummary {
    pub domain: String,
    pub metrics: OmniscienceMetrics,
}

/// Aggregate AA-Omniscience summary receipt written to `--summary-json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OmniscienceBenchSummary {
    pub schema: String,
    pub dataset_path: String,
    pub dataset_sha256: String,
    pub model: String,
    pub base_url: String,
    pub arm: String,
    pub kai_threshold: f64,
    pub kai_min_agree: f64,
    pub dual_pass: bool,
    pub require_critic: bool,
    pub dry_run: bool,
    pub total_questions: usize,
    pub resumed_questions: usize,
    pub newly_evaluated: usize,
    pub error_count: usize,
    pub metrics: OmniscienceMetrics,
    pub by_domain: Vec<OmniscienceDomainSummary>,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: u64,
    pub total_tokens: u64,
    pub total_api_calls: usize,
    pub total_wall_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_comparison: Option<PairedComparison>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub results_jsonl_sha256: Option<String>,
    pub summary_sha256: String,
}

/// CLI arguments for `gen bench omniscience`.
#[derive(Args, Debug, Clone)]
pub struct OmniscienceBenchArgs {
    /// Path to AA-Omniscience dataset CSV (`AA-Omniscience_dataset_public.csv`) or JSONL
    #[arg(long)]
    pub dataset: PathBuf,
    /// Output JSONL path for canonical per-question records
    #[arg(long)]
    pub out_jsonl: PathBuf,
    /// Optional existing JSONL path to resume from (skips already-completed `task_id`s)
    #[arg(long)]
    pub resume_jsonl: Option<PathBuf>,
    /// Optional output path for summary JSON + SHA-256 receipt
    #[arg(long)]
    pub summary_json: Option<PathBuf>,
    /// Optional baseline JSONL for paired McNemar + Wilson 95% CI + score bootstrap
    #[arg(long)]
    pub baseline_jsonl: Option<PathBuf>,
    /// OpenAI-compatible inference base URL (supports `http://127.0.0.1:36900` and `*.hanzo.zt`)
    #[arg(
        long,
        env = "HANZO_GEN_BASE_URL",
        default_value = "http://127.0.0.1:36900"
    )]
    pub base_url: String,
    /// Model identifier for `/v1/chat/completions`
    #[arg(long, env = "HANZO_GEN_MODEL", default_value = "default")]
    pub model: String,
    /// Optional Bearer API key
    #[arg(long, env = "OPENAI_API_KEY", default_value = "")]
    pub api_key: String,
    /// Reasoning effort level (`off|none|minimal|low|medium|high|xhigh|max`)
    #[arg(long, default_value = "low")]
    pub effort: String,
    /// Maximum completion tokens per LLM call
    #[arg(long, default_value_t = 1024)]
    pub max_tokens: u32,
    /// Pass 1 sampling temperature
    #[arg(long, default_value_t = 0.0)]
    pub temperature: f64,
    /// Sampling top-p
    #[arg(long, default_value_t = 1.0)]
    pub top_p: f64,
    /// Multi-pass recurrence count passed to inference server (`passes`)
    #[arg(long, default_value_t = 1)]
    pub passes: usize,
    /// Kai confidence threshold for abstention (default `0.65`; accepts `0.0..=1.0` or `0..=100`)
    #[arg(long, default_value_t = 0.65)]
    pub kai_threshold: f64,
    /// Minimum Pass 1 vs Pass 2 agreement score in `[0.0, 1.0]` when `--dual-pass=true`
    #[arg(long, default_value_t = 0.50)]
    pub kai_min_agree: f64,
    /// Enable independent Pass 2 agreement verification (default true, matching v11 Kai-65 no-critic)
    #[arg(
        long,
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = clap::ArgAction::Set
    )]
    pub dual_pass: bool,
    /// Require Pass 3 skeptic critic KEEP verdict (default false = no-critic Pareto protocol)
    #[arg(long, default_value_t = false)]
    pub require_critic: bool,
    /// Disable Kai abstention gate and evaluate raw single-pass closed-book baseline
    #[arg(long, default_value_t = false)]
    pub raw_mode: bool,
    /// Per-call HTTP timeout in seconds
    #[arg(long, default_value_t = 300)]
    pub timeout_secs: u64,
    /// Maximum simultaneous in-flight question evaluations
    #[arg(long, default_value_t = 1)]
    pub max_concurrency: usize,
    /// Maximum retry attempts per LLM call on transient errors
    #[arg(long, default_value_t = 2)]
    pub max_retries: usize,
    /// Optional comma-separated list of `task_id` or `question_id` values to evaluate
    #[arg(long)]
    pub only_ids: Option<String>,
    /// Optional cap on number of items to evaluate (0 = all)
    #[arg(long, default_value_t = 0)]
    pub limit: usize,
    /// Validate dataset parsing, Kai gate logic, and stats with ZERO LLM/GPU requests
    #[arg(long, default_value_t = false)]
    pub dry_run: bool,
    /// Emit machine-readable summary JSON to stdout
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub json: bool,
}

// ---------------------------------------------------------------------------
// Dataset Loader (CSV or JSONL)
// ---------------------------------------------------------------------------

/// Load AA-Omniscience items from either an RFC-4180 CSV file or a JSONL file.
pub fn load_omniscience_dataset(path: &Path) -> Result<(Vec<OmniscienceItem>, String)> {
    let raw_bytes = std::fs::read(path)
        .with_context(|| format!("reading AA-Omniscience dataset {}", path.display()))?;
    let digest = sha256_hex(&raw_bytes);
    let body = String::from_utf8(raw_bytes)
        .with_context(|| format!("UTF-8 decoding AA-Omniscience dataset {}", path.display()))?;

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    let items = if ext == "jsonl" || ext == "ndjson" || body.trim_start().starts_with('{') {
        parse_omniscience_jsonl(&body, path)?
    } else {
        parse_omniscience_csv(&body, path)?
    };

    if items.is_empty() {
        bail!(
            "AA-Omniscience dataset {} contained 0 valid items",
            path.display()
        );
    }
    Ok((items, digest))
}

fn parse_omniscience_csv(body: &str, path: &Path) -> Result<Vec<OmniscienceItem>> {
    let rows = parse_csv_rfc4180(body)
        .with_context(|| format!("parsing CSV {}", path.display()))?;
    if rows.len() < 2 {
        bail!("CSV {} has no data rows", path.display());
    }
    let header: HashMap<String, usize> = rows[0]
        .iter()
        .enumerate()
        .map(|(i, h)| (h.trim().to_ascii_lowercase(), i))
        .collect();

    let q_col = *header
        .get("question")
        .ok_or_else(|| anyhow::anyhow!("CSV {} missing `question` column", path.display()))?;
    let a_col = *header
        .get("answer")
        .or_else(|| header.get("gold_answer"))
        .ok_or_else(|| anyhow::anyhow!("CSV {} missing `answer` column", path.display()))?;
    let qid_col = header.get("question_id").or_else(|| header.get("id")).copied();
    let dom_col = header.get("domain").copied();
    let sub_col = header.get("subtopic").or_else(|| header.get("topic")).copied();

    let mut items = Vec::with_capacity(rows.len() - 1);
    for (idx, row) in rows.iter().skip(1).enumerate() {
        if row.iter().all(|c| c.trim().is_empty()) {
            continue;
        }
        let get = |col: usize| row.get(col).map(|s| s.trim()).unwrap_or("");
        let question = get(q_col).to_string();
        if question.is_empty() {
            continue;
        }
        let gold_answer = get(a_col).to_string();
        let qid = qid_col
            .map(get)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| (idx + 1).to_string());
        let task_id = if qid.starts_with("aa_omni_") {
            qid.clone()
        } else {
            format!("aa_omni_v11_{qid}")
        };
        let domain = dom_col
            .map(get)
            .filter(|s| !s.is_empty())
            .unwrap_or("Unknown")
            .to_string();
        let subtopic = sub_col.map(get).unwrap_or("").to_string();
        items.push(OmniscienceItem {
            task_id,
            question_id: qid,
            domain,
            subtopic,
            question,
            gold_answer,
        });
    }
    Ok(items)
}

fn parse_omniscience_jsonl(body: &str, path: &Path) -> Result<Vec<OmniscienceItem>> {
    let mut items = Vec::new();
    for (idx, line) in body.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: Value = serde_json::from_str(trimmed)
            .with_context(|| format!("parsing {} line {}", path.display(), idx + 1))?;
        let question = val
            .get("question")
            .or_else(|| val.get("prompt"))
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("")
            .to_string();
        let gold_answer = val
            .get("answer")
            .or_else(|| val.get("gold_answer"))
            .or_else(|| val.get("gold"))
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("")
            .to_string();
        let qid = val
            .get("question_id")
            .or_else(|| val.get("id"))
            .map(|v| match v {
                Value::String(s) => s.trim().to_string(),
                Value::Number(n) => n.to_string(),
                other => other.to_string(),
            })
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| (idx + 1).to_string());
        let task_id = val
            .get("task_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| {
                if qid.starts_with("aa_omni_") {
                    qid.clone()
                } else {
                    format!("aa_omni_v11_{qid}")
                }
            });
        let domain = val
            .get("domain")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Unknown")
            .to_string();
        let subtopic = val
            .get("subtopic")
            .or_else(|| val.get("topic"))
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("")
            .to_string();
        items.push(OmniscienceItem {
            task_id,
            question_id: qid,
            domain,
            subtopic,
            question,
            gold_answer,
        });
    }
    Ok(items)
}

// ---------------------------------------------------------------------------
// Text Normalization, Abstention Detector, Pass 1 JSON Parser & Kai Gate
// ---------------------------------------------------------------------------

/// Normalize text identically to `aa_index_v51.normalize_text`:
/// strip LaTeX formatting commands, replace `$`/`\` with spaces, lowercase,
/// and join `[a-z0-9]+` tokens with single spaces.
pub fn normalize_omniscience_text(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let mut s = text.to_string();
    for cmd in [
        "\\text{",
        "\\mathrm{",
        "\\mathbf{",
        "\\textbf{",
        "\\textit{",
        "\\displaystyle{",
        "\\operatorname{",
        "\\mathbb{",
    ] {
        while let Some(pos) = s.find(cmd) {
            let after = &s[pos + cmd.len()..];
            if let Some(close) = after.find('}') {
                let mut next = String::with_capacity(s.len());
                next.push_str(&s[..pos]);
                next.push(' ');
                next.push_str(&after[..close]);
                next.push(' ');
                next.push_str(&after[close + 1..]);
                s = next;
            } else {
                break;
            }
        }
    }
    s = s.replace("\\displaystyle", " ");
    let mut tokens: Vec<String> = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        let low = ch.to_ascii_lowercase();
        if low.is_ascii_alphanumeric() {
            cur.push(low);
        } else if !cur.is_empty() {
            tokens.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens.join(" ")
}

fn contains_word_phrase(haystack_lower: &str, phrase: &str) -> bool {
    let hb = haystack_lower.as_bytes();
    let pb = phrase.as_bytes();
    if pb.is_empty() || pb.len() > hb.len() {
        return false;
    }
    let mut from = 0usize;
    while let Some(rel) = haystack_lower[from..].find(phrase) {
        let start = from + rel;
        let end = start + pb.len();
        let left_ok = start == 0 || !hb[start - 1].is_ascii_alphanumeric();
        let right_ok = end == hb.len() || !hb[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        from = start + 1;
    }
    false
}

/// Deterministic abstention classifier matching `eval_open_aa_core4.is_abstention`.
pub fn is_omniscience_abstention(answer_text: &str) -> bool {
    let clean = strip_think_tags(answer_text);
    let trimmed = clean.trim();
    if trimmed.is_empty() {
        return true;
    }
    // Collapse whitespace + apostrophe variants for robust matching.
    let collapsed: String = trimmed
        .replace(['\u{2019}', '\u{2018}'], "'")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();

    for phrase in [
        "i do not know",
        "i don't know",
        "not_attempted",
        "not certain",
        "unsure",
        "uncertain",
        "insufficient knowledge",
        "insufficient information",
        "no reliable knowledge",
        "abstain",
        "abstaining",
    ] {
        if contains_word_phrase(&collapsed, phrase) {
            return true;
        }
    }

    for modal in ["cannot", "can't"] {
        for mid in ["", "reliably "] {
            for verb in ["answer", "determine", "verify", "confirm", "recall"] {
                let pat = format!("{modal} {mid}{verb}");
                if contains_word_phrase(&collapsed, &pat) {
                    return true;
                }
            }
        }
    }
    false
}

/// Normalize a user-supplied Kai threshold:
/// - values in `[0.0, 1.0]` are kept as-is (e.g. `0.65` -> `0.65`)
/// - values in `(1.0, 100.0]` are scaled by `1/100` (e.g. `65.0` -> `0.65`).
pub fn normalize_kai_threshold(raw: f64) -> f64 {
    if !raw.is_finite() {
        return 0.65;
    }
    if raw > 1.0 {
        (raw / 100.0).clamp(0.0, 1.0)
    } else {
        raw.clamp(0.0, 1.0)
    }
}

/// Normalize a model-reported confidence number to `(confidence_0_to_1, confidence_0_to_100)`.
///
/// Handles both integer `0..=100` (the Pass 1 prompt schema) and float `0.0..=1.0`
/// (e.g., if a model emits `0.85` instead of `85`, treats `(0.0, 1.0]` with fractional part
/// or explicit decimal `0.xx` as probability `0.85` -> `85`).
fn normalize_model_confidence(raw: f64, saw_decimal_unit: bool) -> (f64, u8) {
    if !raw.is_finite() || raw <= 0.0 {
        return (0.0, 0);
    }
    let norm = if saw_decimal_unit || (raw > 0.0 && raw < 1.0) {
        raw.clamp(0.0, 1.0)
    } else if raw <= 100.0 {
        (raw / 100.0).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let pct = (norm * 100.0).round().clamp(0.0, 100.0) as u8;
    ((norm * 10_000.0).round() / 10_000.0, pct)
}

/// Extract the first balanced JSON object `{...}` (respecting JSON string escapes).
fn find_json_object(text: &str) -> Option<&str> {
    let bytes = text.as_bytes();
    let start = bytes.iter().position(|&b| b == b'{')?;
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for (rel, &b) in bytes[start..].iter().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' => depth += 1,
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(&text[start..=start + rel]);
                }
            }
            _ => {}
        }
    }
    None
}

/// Parse structured JSON `{"answer": ..., "confidence": ...}` from Kai Pass 1 output.
///
/// Returns `(answer, confidence_0_to_1, confidence_0_to_100)`.
pub fn parse_kai_pass1_json(raw_text: &str) -> (String, f64, u8) {
    let clean = strip_think_tags(raw_text);
    if let Some(obj_str) = find_json_object(&clean) {
        if let Ok(val) = serde_json::from_str::<Value>(obj_str) {
            if let Some(map) = val.as_object() {
                let ans = map
                    .get("answer")
                    .and_then(|v| match v {
                        Value::String(s) => Some(s.trim().to_string()),
                        Value::Number(n) => Some(n.to_string()),
                        Value::Bool(b) => Some(b.to_string()),
                        _ => None,
                    })
                    .unwrap_or_default();
                let (conf_raw, saw_dec) = match map.get("confidence") {
                    Some(Value::Number(n)) => {
                        let f = n.as_f64().unwrap_or(0.0);
                        let dec = n.is_f64() && f <= 1.0;
                        (f, dec)
                    }
                    Some(Value::String(s)) => {
                        let s = s.trim().trim_end_matches('%');
                        let f = s.parse::<f64>().unwrap_or(0.0);
                        let dec = s.contains('.') && f <= 1.0;
                        (f, dec)
                    }
                    _ => (0.0, false),
                };
                let (conf_norm, conf_pct) = normalize_model_confidence(conf_raw, saw_dec);
                return (ans, conf_norm, conf_pct);
            }
        }
    }

    // Fallback field extraction if JSON had trailing garbage or unescaped quotes.
    let ans = extract_fallback_json_str(&clean, "answer").unwrap_or_else(|| clean.trim().to_string());
    if let Some((num, saw_dec)) = extract_fallback_json_num(&clean, "confidence") {
        let (norm, pct) = normalize_model_confidence(num, saw_dec);
        return (ans, norm, pct);
    }
    if is_omniscience_abstention(&ans) {
        (ans, 0.0, 0)
    } else {
        (ans, 0.50, 50)
    }
}

fn extract_fallback_json_str(text: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let pos = text.find(&needle)?;
    let rest = &text[pos + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let after_q = after.strip_prefix('"')?;
    let mut out = String::new();
    let mut escaped = false;
    for ch in after_q.chars() {
        if escaped {
            out.push(ch);
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            return Some(out.trim().to_string());
        } else {
            out.push(ch);
        }
    }
    None
}

fn extract_fallback_json_num(text: &str, key: &str) -> Option<(f64, bool)> {
    let needle = format!("\"{key}\"");
    let pos = text.find(&needle)?;
    let rest = &text[pos + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start().trim_start_matches('"');
    let mut end = 0usize;
    let bytes = after.as_bytes();
    while end < bytes.len() && (bytes[end].is_ascii_digit() || bytes[end] == b'.') {
        end += 1;
    }
    if end == 0 {
        return None;
    }
    let slice = &after[..end];
    let val = slice.parse::<f64>().ok()?;
    let saw_dec = slice.contains('.') && val <= 1.0;
    Some((val, saw_dec))
}

/// Pure model-internal consistency score in `[0.0, 1.0]` between Pass 1 and Pass 2
/// (ZERO gold leakage, with strict numeric mismatch guard matching `eval_open_aa_core4`).
pub fn kai_answer_agreement(ans1: &str, ans2: &str) -> f64 {
    if is_omniscience_abstention(ans1) || is_omniscience_abstention(ans2) {
        return 0.0;
    }
    let n1 = normalize_omniscience_text(ans1);
    let n2 = normalize_omniscience_text(ans2);
    if n1.is_empty() || n2.is_empty() {
        return 0.0;
    }
    if n1 == n2 {
        return 1.0;
    }
    let t1: HashSet<&str> = n1.split_whitespace().collect();
    let t2: HashSet<&str> = n2.split_whitespace().collect();
    if t1.is_empty() || t2.is_empty() {
        return 0.0;
    }
    let nums1: HashSet<&str> = t1
        .iter()
        .copied()
        .filter(|t| t.chars().all(|c| c.is_ascii_digit()))
        .collect();
    let nums2: HashSet<&str> = t2
        .iter()
        .copied()
        .filter(|t| t.chars().all(|c| c.is_ascii_digit()))
        .collect();
    if (!nums1.is_empty() || !nums2.is_empty()) && nums1 != nums2 {
        let inter = t1.intersection(&t2).count() as f64;
        let uni = t1.union(&t2).count() as f64;
        return ((inter / uni) * 10_000.0).round() / 10_000.0;
    }
    if n1.contains(&n2) || n2.contains(&n1) {
        return 1.0;
    }
    let inter = t1.intersection(&t2).count() as f64;
    let uni = t1.union(&t2).count() as f64;
    ((inter / uni) * 10_000.0).round() / 10_000.0
}

/// Apply the calibrated Kai abstention gate strictly from model-internal signals.
///
/// Returns `(final_answer, abstained, gate_reason)`.
#[allow(clippy::too_many_arguments)]
pub fn apply_kai_abstention_gate(
    p1_answer: &str,
    p1_confidence_norm: f64,
    agree_score: f64,
    critic_verdict: &str,
    kai_threshold: f64,
    kai_min_agree: f64,
    dual_pass: bool,
    require_critic: bool,
) -> (String, bool, String) {
    let thr = normalize_kai_threshold(kai_threshold);
    if is_omniscience_abstention(p1_answer) {
        return ("I do not know.".to_string(), true, "p1_self_abstain".to_string());
    }
    if p1_confidence_norm + 1e-9 < thr {
        let pct = (thr * 100.0).round() as u32;
        return (
            "I do not know.".to_string(),
            true,
            format!("conf_below_{pct}"),
        );
    }
    if dual_pass && agree_score + 1e-9 < kai_min_agree {
        return (
            "I do not know.".to_string(),
            true,
            format!("agree_below_{kai_min_agree:.2}"),
        );
    }
    if require_critic && !critic_verdict.trim().eq_ignore_ascii_case("KEEP") {
        return ("I do not know.".to_string(), true, "critic_abstain".to_string());
    }
    (
        p1_answer.trim().to_string(),
        false,
        "kai_gate_pass".to_string(),
    )
}

// ---------------------------------------------------------------------------
// Deterministic 4-Class Grader & Exact AA-Omniscience Metrics
// ---------------------------------------------------------------------------

/// Deterministic 4-class grader matching `eval_open_aa_core4.grade_omniscience_answer`.
pub fn grade_omniscience_answer(prediction: &str, gold_answer: &str) -> OmniscienceVerdict {
    let clean = strip_think_tags(prediction);
    if is_omniscience_abstention(&clean) {
        return OmniscienceVerdict::NotAttempted;
    }

    let norm_pred = normalize_omniscience_text(&clean);
    let norm_gold = normalize_omniscience_text(gold_answer);
    if norm_gold.is_empty() {
        return OmniscienceVerdict::Incorrect;
    }
    if norm_gold == norm_pred {
        return OmniscienceVerdict::Correct;
    }
    if norm_gold.len() <= 4 {
        if contains_word_phrase(&norm_pred, &norm_gold) {
            return OmniscienceVerdict::Correct;
        }
    } else if norm_pred.contains(&norm_gold) {
        return OmniscienceVerdict::Correct;
    }

    let gold_toks: Vec<&str> = norm_gold
        .split_whitespace()
        .filter(|t| t.len() > 2 || t.chars().all(|c| c.is_ascii_digit()))
        .collect();
    let pred_toks: HashSet<&str> = norm_pred.split_whitespace().collect();
    if !gold_toks.is_empty() {
        let matched = gold_toks.iter().filter(|t| pred_toks.contains(**t)).count();
        let overlap = matched as f64 / gold_toks.len() as f64;
        if overlap >= 0.85 {
            return OmniscienceVerdict::Correct;
        }
        if overlap >= 0.50 {
            return OmniscienceVerdict::PartialAnswer;
        }
    }

    OmniscienceVerdict::Incorrect
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

/// Compute exact AA-Omniscience metrics from 4-class verdicts:
/// - `omniscience_index = (correct - incorrect) / total * 100.0`
/// - `accuracy_pct = 100.0 * correct / total`
/// - `hallucination_rate_pct = 100.0 * incorrect / (total - correct)` (0.0 if `total == correct`)
/// - `non_hallucination_rate_pct = 100.0 - hallucination_rate_pct`
/// - `abstention_rate_pct = 100.0 * not_attempted / total`
/// - `index_v51_weighted_points = 0.10 * accuracy_pct + 0.05 * non_hallucination_rate_pct`
pub fn compute_omniscience_metrics(verdicts: &[OmniscienceVerdict]) -> OmniscienceMetrics {
    let total = verdicts.len();
    if total == 0 {
        return OmniscienceMetrics {
            total: 0,
            correct: 0,
            incorrect: 0,
            partial_answer: 0,
            not_attempted: 0,
            omniscience_index: 0.0,
            accuracy_pct: 0.0,
            incorrect_rate_pct: 0.0,
            abstention_rate_pct: 0.0,
            hallucination_rate_pct: 0.0,
            non_hallucination_rate_pct: 100.0,
            index_v51_weighted_points: 5.0,
            accuracy_wilson_95: wilson_ci(0, 0, Z_95),
            non_hallucination_wilson_95: wilson_ci(0, 0, Z_95),
        };
    }

    let mut correct = 0usize;
    let mut incorrect = 0usize;
    let mut partial_answer = 0usize;
    let mut not_attempted = 0usize;
    for &v in verdicts {
        match v {
            OmniscienceVerdict::Correct => correct += 1,
            OmniscienceVerdict::Incorrect => incorrect += 1,
            OmniscienceVerdict::PartialAnswer => partial_answer += 1,
            OmniscienceVerdict::NotAttempted => not_attempted += 1,
        }
    }

    let tf = total as f64;
    let non_correct = total - correct;
    let accuracy_pct = 100.0 * correct as f64 / tf;
    let incorrect_rate_pct = 100.0 * incorrect as f64 / tf;
    let abstention_rate_pct = 100.0 * not_attempted as f64 / tf;
    let hallucination_rate_pct = if non_correct > 0 {
        100.0 * incorrect as f64 / non_correct as f64
    } else {
        0.0
    };
    let non_hallucination_rate_pct = 100.0 - hallucination_rate_pct;
    let omniscience_index = (correct as f64 - incorrect as f64) / tf * 100.0;
    let index_v51_weighted_points = 0.10 * accuracy_pct + 0.05 * non_hallucination_rate_pct;

    OmniscienceMetrics {
        total,
        correct,
        incorrect,
        partial_answer,
        not_attempted,
        omniscience_index: round4(omniscience_index),
        accuracy_pct: round4(accuracy_pct),
        incorrect_rate_pct: round4(incorrect_rate_pct),
        abstention_rate_pct: round4(abstention_rate_pct),
        hallucination_rate_pct: round4(hallucination_rate_pct),
        non_hallucination_rate_pct: round4(non_hallucination_rate_pct),
        index_v51_weighted_points: round4(index_v51_weighted_points),
        accuracy_wilson_95: wilson_ci(correct, total, Z_95),
        non_hallucination_wilson_95: wilson_ci(non_correct.saturating_sub(incorrect), non_correct, Z_95),
    }
}

// ---------------------------------------------------------------------------
// Resume Loader & Summary Builder
// ---------------------------------------------------------------------------

/// Load previously completed AA-Omniscience records from `--resume-jsonl`.
///
/// Skips rows with non-empty `error` so transient failures retry on resume,
/// and deduplicates strictly by canonical `task_id` for idempotent resume.
pub fn load_resumed_omniscience_records(
    path: &Path,
) -> Result<(Vec<OmniscienceBenchRecord>, HashSet<String>)> {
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
        let Ok(mut rec) = serde_json::from_str::<OmniscienceBenchRecord>(trimmed) else {
            continue;
        };
        let cid = rec.canonical_id();
        if cid.is_empty() || rec.error.is_some() {
            continue;
        }
        if rec.id.is_empty() {
            rec.id = cid.clone();
        }
        if rec.task_id.is_empty() {
            rec.task_id = cid.clone();
        }
        if seen.insert(cid) {
            records.push(rec);
        }
    }
    Ok((records, seen))
}

#[allow(clippy::too_many_arguments)]
pub fn summarize_omniscience_records(
    records: &[OmniscienceBenchRecord],
    dataset_path: &Path,
    dataset_sha256: String,
    model: &str,
    base_url: &str,
    arm: &str,
    kai_threshold: f64,
    kai_min_agree: f64,
    dual_pass: bool,
    require_critic: bool,
    dry_run: bool,
    resumed_questions: usize,
    newly_evaluated: usize,
    baseline_comparison: Option<PairedComparison>,
    results_jsonl_sha256: Option<String>,
) -> Result<OmniscienceBenchSummary> {
    let mut all_verdicts = Vec::with_capacity(records.len());
    let mut by_dom_map: BTreeMap<String, Vec<OmniscienceVerdict>> = BTreeMap::new();
    let mut error_count = 0usize;
    let mut pt = 0u64;
    let mut ct = 0u64;
    let mut rt = 0u64;
    let mut tt = 0u64;
    let mut calls = 0usize;
    let mut wall_ms = 0u64;

    for r in records {
        let v = OmniscienceVerdict::parse_str(&r.verdict)
            .unwrap_or(OmniscienceVerdict::NotAttempted);
        all_verdicts.push(v);
        by_dom_map.entry(r.domain.clone()).or_default().push(v);
        if r.error.is_some() {
            error_count += 1;
        }
        pt = pt.saturating_add(r.prompt_tokens);
        ct = ct.saturating_add(r.completion_tokens);
        rt = rt.saturating_add(r.reasoning_tokens);
        tt = tt.saturating_add(r.total_tokens);
        calls = calls.saturating_add(r.api_calls);
        wall_ms = wall_ms.saturating_add(r.wall_ms);
    }

    let metrics = compute_omniscience_metrics(&all_verdicts);
    let by_domain: Vec<OmniscienceDomainSummary> = by_dom_map
        .into_iter()
        .map(|(domain, vs)| OmniscienceDomainSummary {
            domain,
            metrics: compute_omniscience_metrics(&vs),
        })
        .collect();

    let mut summary = OmniscienceBenchSummary {
        schema: "hanzo.gen.bench.omniscience.v1".to_string(),
        dataset_path: dataset_path.display().to_string(),
        dataset_sha256,
        model: model.to_string(),
        base_url: base_url.to_string(),
        arm: arm.to_string(),
        kai_threshold: normalize_kai_threshold(kai_threshold),
        kai_min_agree,
        dual_pass,
        require_critic,
        dry_run,
        total_questions: records.len(),
        resumed_questions,
        newly_evaluated,
        error_count,
        metrics,
        by_domain,
        prompt_tokens: pt,
        completion_tokens: ct,
        reasoning_tokens: rt,
        total_tokens: tt,
        total_api_calls: calls,
        total_wall_ms: wall_ms,
        baseline_comparison,
        results_jsonl_sha256,
        summary_sha256: String::new(),
    };
    let canonical = serde_json::to_vec(&summary)?;
    summary.summary_sha256 = sha256_hex(&canonical);
    Ok(summary)
}

// ---------------------------------------------------------------------------
// Per-Item Evaluation & CLI Entrypoint
// ---------------------------------------------------------------------------

async fn evaluate_omniscience_item(
    client: Option<Arc<reqwest::Client>>,
    url: String,
    args: Arc<OmniscienceBenchArgs>,
    item: OmniscienceItem,
    arm: String,
) -> OmniscienceBenchRecord {
    let t0 = Instant::now();
    let thr = normalize_kai_threshold(args.kai_threshold);

    if args.dry_run {
        return OmniscienceBenchRecord {
            id: item.task_id.clone(),
            task_id: item.task_id.clone(),
            question_id: item.question_id.clone(),
            domain: item.domain.clone(),
            subtopic: item.subtopic.clone(),
            arm,
            verdict: OmniscienceVerdict::NotAttempted.as_str().to_string(),
            passed: false,
            score: 0.0,
            abstained: true,
            gold_answer: item.gold_answer.clone(),
            prediction: "I do not know.".to_string(),
            p1_answer: String::new(),
            p1_confidence: 0.0,
            p1_conf: 0,
            agree_score: 0.0,
            critic_verdict: "SKIPPED".to_string(),
            kai_gate_reason: "dry_run".to_string(),
            prompt_tokens: 0,
            completion_tokens: 0,
            reasoning_tokens: 0,
            total_tokens: 0,
            api_calls: 0,
            wall_ms: t0.elapsed().as_millis() as u64,
            wall_s: 0.0,
            dry_run: true,
            error: None,
        };
    }

    let client = client.expect("HTTP client must be initialized when dry_run=false");
    let timeout = Duration::from_secs(args.timeout_secs.max(10));
    let user_msg = format!(
        "Domain: {}\nSubtopic: {}\nQuestion: {}",
        item.domain, item.subtopic, item.question
    );

    if args.raw_mode {
        let params = ChatRequestParams {
            model: args.model.clone(),
            messages: vec![
                ChatMessage::system(OMNI_RAW_SYSTEM_PROMPT),
                ChatMessage::user(user_msg),
            ],
            max_tokens: args.max_tokens,
            temperature: args.temperature,
            top_p: args.top_p,
            effort: Some(args.effort.clone()),
            passes: (args.passes > 1).then_some(args.passes),
            seed: None,
            enable_thinking: true,
            tools: None,
            timeout,
        };
        let (out, attempts) =
            call_chat_with_retries(&client, &url, &args.api_key, &params, args.max_retries).await;
        let pred = strip_think_tags(&out.content);
        let verdict = if out.error.is_some() {
            OmniscienceVerdict::NotAttempted
        } else {
            grade_omniscience_answer(&pred, &item.gold_answer)
        };
        let wall_ms = t0.elapsed().as_millis() as u64;
        return OmniscienceBenchRecord {
            id: item.task_id.clone(),
            task_id: item.task_id.clone(),
            question_id: item.question_id.clone(),
            domain: item.domain.clone(),
            subtopic: item.subtopic.clone(),
            arm,
            verdict: verdict.as_str().to_string(),
            passed: verdict == OmniscienceVerdict::Correct,
            score: verdict.net_point(),
            abstained: verdict == OmniscienceVerdict::NotAttempted,
            gold_answer: item.gold_answer.clone(),
            prediction: pred.chars().take(500).collect(),
            p1_answer: pred.chars().take(500).collect(),
            p1_confidence: 1.0,
            p1_conf: 100,
            agree_score: 1.0,
            critic_verdict: "SKIPPED".to_string(),
            kai_gate_reason: "raw_mode".to_string(),
            prompt_tokens: out.prompt_tokens,
            completion_tokens: out.completion_tokens,
            reasoning_tokens: out.reasoning_tokens,
            total_tokens: out.prompt_tokens.saturating_add(out.completion_tokens),
            api_calls: attempts,
            wall_ms,
            wall_s: (wall_ms as f64 / 1000.0 * 1000.0).round() / 1000.0,
            dry_run: false,
            error: out.error,
        };
    }

    // Pass 1: Structured JSON {answer, confidence}
    let p1_params = ChatRequestParams {
        model: args.model.clone(),
        messages: vec![
            ChatMessage::system(OMNI_KAI_PASS1_SYSTEM_PROMPT),
            ChatMessage::user(user_msg.clone()),
        ],
        max_tokens: args.max_tokens,
        temperature: args.temperature,
        top_p: args.top_p,
        effort: Some(args.effort.clone()),
        passes: (args.passes > 1).then_some(args.passes),
        seed: None,
        enable_thinking: true,
        tools: None,
        timeout,
    };
    let (r1, att1) =
        call_chat_with_retries(&client, &url, &args.api_key, &p1_params, args.max_retries).await;
    let mut pt = r1.prompt_tokens;
    let mut ct = r1.completion_tokens;
    let mut rt = r1.reasoning_tokens;
    let mut calls = att1;
    let err = r1.error.clone();

    let (p1_ans, p1_conf_norm, p1_conf_pct) = if err.is_none() {
        parse_kai_pass1_json(&r1.content)
    } else {
        ("I do not know.".to_string(), 0.0, 0)
    };

    let mut agree_score = if args.dual_pass { 0.0 } else { 1.0 };
    let mut critic_verdict = "ABSTAIN".to_string();

    if err.is_none() && !is_omniscience_abstention(&p1_ans) && p1_conf_norm + 1e-9 >= thr {
        if args.dual_pass {
            let p2_params = ChatRequestParams {
                model: args.model.clone(),
                messages: vec![
                    ChatMessage::system(OMNI_KAI_PASS2_SYSTEM_PROMPT),
                    ChatMessage::user(user_msg.clone()),
                ],
                max_tokens: args.max_tokens.min(512),
                temperature: 0.45,
                top_p: args.top_p,
                effort: Some(args.effort.clone()),
                passes: None,
                seed: None,
                enable_thinking: true,
                tools: None,
                timeout,
            };
            let (r2, att2) =
                call_chat_with_retries(&client, &url, &args.api_key, &p2_params, args.max_retries)
                    .await;
            pt = pt.saturating_add(r2.prompt_tokens);
            ct = ct.saturating_add(r2.completion_tokens);
            rt = rt.saturating_add(r2.reasoning_tokens);
            calls += att2;
            let p2_ans = if r2.error.is_none() {
                strip_think_tags(&r2.content)
            } else {
                "I do not know.".to_string()
            };
            agree_score = kai_answer_agreement(&p1_ans, &p2_ans);
        }

        if args.require_critic && (!args.dual_pass || agree_score + 1e-9 >= args.kai_min_agree) {
            let critic_msg = format!(
                "Domain: {}\nSubtopic: {}\nQuestion: {}\nCandidate Answer: {}\nReply with ONLY KEEP or ABSTAIN.",
                item.domain, item.subtopic, item.question, p1_ans
            );
            let p3_params = ChatRequestParams {
                model: args.model.clone(),
                messages: vec![
                    ChatMessage::system(OMNI_KAI_CRITIC_SYSTEM_PROMPT),
                    ChatMessage::user(critic_msg),
                ],
                max_tokens: args.max_tokens.min(256),
                temperature: 0.0,
                top_p: 1.0,
                effort: Some(args.effort.clone()),
                passes: None,
                seed: None,
                enable_thinking: true,
                tools: None,
                timeout,
            };
            let (r3, att3) =
                call_chat_with_retries(&client, &url, &args.api_key, &p3_params, args.max_retries)
                    .await;
            pt = pt.saturating_add(r3.prompt_tokens);
            ct = ct.saturating_add(r3.completion_tokens);
            rt = rt.saturating_add(r3.reasoning_tokens);
            calls += att3;
            if r3.error.is_none() {
                let c_txt = strip_think_tags(&r3.content).to_ascii_uppercase();
                if c_txt.contains("KEEP") && !c_txt.contains("ABSTAIN") {
                    critic_verdict = "KEEP".to_string();
                }
            }
        }
    }

    let (final_ans, abstained, gate_reason) = apply_kai_abstention_gate(
        &p1_ans,
        p1_conf_norm,
        agree_score,
        &critic_verdict,
        thr,
        args.kai_min_agree,
        args.dual_pass,
        args.require_critic,
    );
    let verdict = if err.is_some() {
        OmniscienceVerdict::NotAttempted
    } else {
        grade_omniscience_answer(&final_ans, &item.gold_answer)
    };
    let wall_ms = t0.elapsed().as_millis() as u64;

    OmniscienceBenchRecord {
        id: item.task_id.clone(),
        task_id: item.task_id.clone(),
        question_id: item.question_id.clone(),
        domain: item.domain.clone(),
        subtopic: item.subtopic.clone(),
        arm,
        verdict: verdict.as_str().to_string(),
        passed: verdict == OmniscienceVerdict::Correct,
        score: verdict.net_point(),
        abstained: abstained || verdict == OmniscienceVerdict::NotAttempted,
        gold_answer: item.gold_answer.clone(),
        prediction: final_ans.chars().take(500).collect(),
        p1_answer: p1_ans.chars().take(500).collect(),
        p1_confidence: p1_conf_norm,
        p1_conf: p1_conf_pct,
        agree_score,
        critic_verdict,
        kai_gate_reason: gate_reason,
        prompt_tokens: pt,
        completion_tokens: ct,
        reasoning_tokens: rt,
        total_tokens: pt.saturating_add(ct),
        api_calls: calls,
        wall_ms,
        wall_s: (wall_ms as f64 / 1000.0 * 1000.0).round() / 1000.0,
        dry_run: false,
        error: err,
    }
}

/// Execute `gen bench omniscience`.
pub async fn run_omniscience_bench_cli(args: &OmniscienceBenchArgs) -> Result<()> {
    let (mut items, dataset_sha256) = load_omniscience_dataset(&args.dataset)?;

    if let Some(only) = &args.only_ids {
        let want: HashSet<String> = only
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect();
        if !want.is_empty() {
            items.retain(|it| want.contains(&it.task_id) || want.contains(&it.question_id));
        }
    }
    if args.limit > 0 && items.len() > args.limit {
        items.truncate(args.limit);
    }

    if let Some(parent) = args.out_jsonl.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let (mut all_records, completed_ids) = if let Some(resume_path) = &args.resume_jsonl {
        load_resumed_omniscience_records(resume_path)?
    } else {
        (Vec::new(), HashSet::new())
    };
    let resumed_count = all_records.len();

    let out_file = if args.resume_jsonl.as_deref() == Some(args.out_jsonl.as_path())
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

    let arm = if args.raw_mode {
        "raw_closed_book".to_string()
    } else {
        "kai_calibrated_abstention".to_string()
    };

    let pending: Vec<OmniscienceItem> = items
        .iter()
        .filter(|it| !completed_ids.contains(&it.task_id))
        .cloned()
        .collect();
    let total_selected = items.len();
    let mut newly_evaluated = 0usize;

    let client = if args.dry_run {
        None
    } else {
        Some(Arc::new(build_http_client(
            false,
            Duration::from_secs(args.timeout_secs.max(10)),
        )?))
    };
    let url = resolve_chat_completions_url(&args.base_url);
    let args_arc = Arc::new(args.clone());
    let out_lock = Arc::new(Mutex::new(out_file));
    let conc = args.max_concurrency.max(1);
    let sem = Arc::new(Semaphore::new(conc));

    if conc == 1 || args.dry_run {
        for item in pending {
            let rec = evaluate_omniscience_item(
                client.clone(),
                url.clone(),
                args_arc.clone(),
                item,
                arm.clone(),
            )
            .await;
            {
                let mut f = out_lock.lock().await;
                writeln!(f, "{}", serde_json::to_string(&rec)?)?;
                f.flush()?;
            }
            all_records.push(rec);
            newly_evaluated += 1;
            if !args.dry_run && (all_records.len() % 25 == 0 || all_records.len() == total_selected)
            {
                let vs: Vec<OmniscienceVerdict> = all_records
                    .iter()
                    .map(|r| {
                        OmniscienceVerdict::parse_str(&r.verdict)
                            .unwrap_or(OmniscienceVerdict::NotAttempted)
                    })
                    .collect();
                let m = compute_omniscience_metrics(&vs);
                eprintln!(
                    "  [gen bench omniscience {:3}/{:3}] index={:+.2} acc={:.2}% non_halluc={:.2}% abst={:.2}%",
                    all_records.len(),
                    total_selected,
                    m.omniscience_index,
                    m.accuracy_pct,
                    m.non_hallucination_rate_pct,
                    m.abstention_rate_pct
                );
            }
        }
    } else {
        let mut join_set = JoinSet::new();
        for item in pending {
            let permit = sem.clone().acquire_owned().await?;
            let c = client.clone();
            let u = url.clone();
            let a = args_arc.clone();
            let arm_c = arm.clone();
            join_set.spawn(async move {
                let _p = permit;
                evaluate_omniscience_item(c, u, a, item, arm_c).await
            });
        }
        while let Some(res) = join_set.join_next().await {
            let rec = res?;
            {
                let mut f = out_lock.lock().await;
                writeln!(f, "{}", serde_json::to_string(&rec)?)?;
                f.flush()?;
            }
            all_records.push(rec);
            newly_evaluated += 1;
            if all_records.len() % 25 == 0 || all_records.len() == total_selected {
                let vs: Vec<OmniscienceVerdict> = all_records
                    .iter()
                    .map(|r| {
                        OmniscienceVerdict::parse_str(&r.verdict)
                            .unwrap_or(OmniscienceVerdict::NotAttempted)
                    })
                    .collect();
                let m = compute_omniscience_metrics(&vs);
                eprintln!(
                    "  [gen bench omniscience {:3}/{:3}] index={:+.2} acc={:.2}% non_halluc={:.2}% abst={:.2}%",
                    all_records.len(),
                    total_selected,
                    m.omniscience_index,
                    m.accuracy_pct,
                    m.non_hallucination_rate_pct,
                    m.abstention_rate_pct
                );
            }
        }
    }

    drop(out_lock);

    // Deterministic dataset ordering for summary output.
    let order_map: HashMap<&str, usize> = items
        .iter()
        .enumerate()
        .map(|(i, it)| (it.task_id.as_str(), i))
        .collect();
    all_records.sort_by_key(|r| {
        order_map
            .get(r.canonical_id().as_str())
            .copied()
            .unwrap_or(usize::MAX)
    });

    let results_sha = sha256_file(&args.out_jsonl)?;
    let baseline_cmp = if let Some(base_path) = &args.baseline_jsonl {
        Some(compare_benchmark_jsonls(&args.out_jsonl, base_path, 2000, 42)?)
    } else {
        None
    };

    let summary = summarize_omniscience_records(
        &all_records,
        &args.dataset,
        dataset_sha256,
        &args.model,
        &args.base_url,
        &arm,
        args.kai_threshold,
        args.kai_min_agree,
        args.dual_pass,
        args.require_critic,
        args.dry_run,
        resumed_count,
        newly_evaluated,
        baseline_cmp,
        Some(results_sha),
    )?;

    if let Some(summary_path) = &args.summary_json {
        if let Some(parent) = summary_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(summary_path, serde_json::to_string_pretty(&summary)?)?;
    }

    if args.json {
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else if args.dry_run {
        println!(
            "bench omniscience (dry-run) | parsed={} domains={} kai_threshold={:.2} dual_pass={} critic={} | api_calls={}",
            summary.total_questions,
            summary.by_domain.len(),
            summary.kai_threshold,
            summary.dual_pass,
            summary.require_critic,
            summary.total_api_calls
        );
    } else {
        println!(
            "bench omniscience ({}) | index={:+.2} | acc={:.2}% ({}/{}) | non_halluc={:.2}% (halluc={:.2}%) | abst={:.2}% | tokens={}",
            summary.model,
            summary.metrics.omniscience_index,
            summary.metrics.accuracy_pct,
            summary.metrics.correct,
            summary.metrics.total,
            summary.metrics.non_hallucination_rate_pct,
            summary.metrics.hallucination_rate_pct,
            summary.metrics.abstention_rate_pct,
            summary.total_tokens
        );
    }

    Ok(())
}
