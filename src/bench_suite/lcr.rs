//! Pure-Rust resumable AA-LCR (Artificial Analysis Long Context Reasoning) benchmark
//! runner (`gen bench lcr`).
//!
//! Eliminates all external Python benchmark wrappers:
//! - Parses `AA-LCR_Dataset.csv` via a zero-dependency RFC-4180 CSV parser
//!   (quoted commas, escaped `""`, embedded newlines, CRLF/LF, optional UTF-8 BOM)
//! - Verifies every document-set directory under `extracted/` exists and is non-empty
//! - Invokes `hanzo-gen`'s native Rust `doc_solve::run_doc_solve` directly in-process
//!   (zero Python, zero child process spawn)
//! - Applies conservative fail-closed deterministic equivalence scoring
//!   (exact numeric / polarity / period / entity / ranked-list checks + explicit
//!   `tool_leak` detection so stray `<search>`/`<tool_call>`/`<calc>` NEVER pass)
//! - Flushes each JSONL record immediately for crash-safe `--resume-jsonl`
//! - Emits `bench stats`-compatible JSONL + summary JSON with Wilson 95% CI,
//!   optional paired McNemar + bootstrap vs `--baseline-jsonl`, tool-leak count,
//!   abstention count, and SHA-256 receipt
//! - Supports `--dry-run` for offline 0-LLM-call CSV validation, directory verification,
//!   and full `doc_solve` indexing/retrieval latency & coverage verification.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::Args;
use serde::{Deserialize, Serialize};

use crate::bench_suite::stats::{
    compare_benchmark_jsonls, wilson_ci, PairedComparison, WilsonCi, Z_95,
};
use crate::bench_suite::{sha256_file, sha256_hex};
use crate::doc_solve::{
    has_tool_tags, is_incomplete_tool_preamble, run_doc_solve, DocSolveCli, DocSolveEffort,
};

/// Single parsed row from `AA-LCR_Dataset.csv`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LcrQuestion {
    pub task_id: String,
    pub question_id: String,
    pub document_category: String,
    pub document_set_id: String,
    pub question: String,
    pub gold_answer: String,
    pub data_source_filenames: Vec<String>,
    pub dataset_input_tokens: u64,
}

/// Deterministic conservative scoring outcome for a single AA-LCR answer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LcrScoreResult {
    pub passed: bool,
    pub tool_leak: bool,
    pub abstained: bool,
    pub score_kind: String,
    pub reason: String,
}

fn deserialize_string_or_int<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let val = serde_json::Value::deserialize(deserializer)?;
    Ok(match val {
        serde_json::Value::Null => String::new(),
        serde_json::Value::String(s) => s,
        serde_json::Value::Number(n) => n.to_string(),
        other => other.to_string(),
    })
}

/// Canonical per-question result record written to `--out-jsonl`.
///
/// Carries both `id` and `task_id` alongside `passed`, `wall_ms`, `prompt_tokens`,
/// `completion_tokens`, `reasoning_tokens`, and `total_tokens` for seamless
/// `gen bench stats` and `--baseline-jsonl` compatibility.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LcrBenchRecord {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub task_id: String,
    #[serde(default, deserialize_with = "deserialize_string_or_int")]
    pub question_id: String,
    #[serde(default)]
    pub document_category: String,
    #[serde(default)]
    pub document_set_id: String,
    #[serde(default)]
    pub passed: bool,
    #[serde(default)]
    pub tool_leak: bool,
    #[serde(default)]
    pub abstained: bool,
    #[serde(default)]
    pub verdict: String,
    #[serde(default)]
    pub score_kind: String,
    #[serde(default)]
    pub score_reason: String,
    #[serde(default)]
    pub question: String,
    #[serde(default)]
    pub gold_answer: String,
    #[serde(default)]
    pub prediction: String,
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
    pub index_ms: f64,
    #[serde(default)]
    pub retrieve_ms: f64,
    #[serde(default)]
    pub llm_ms: u64,
    #[serde(default)]
    pub docs_indexed: usize,
    #[serde(default)]
    pub docs_dropped: usize,
    #[serde(default)]
    pub total_chars: usize,
    #[serde(default)]
    pub total_chunks: usize,
    #[serde(default)]
    pub total_tables: usize,
    #[serde(default)]
    pub dataset_input_tokens: u64,
    #[serde(default)]
    pub citations_count: usize,
    #[serde(default)]
    pub table_hits_count: usize,
    #[serde(default)]
    pub carveouts_count: usize,
    #[serde(default)]
    pub calc_count: usize,
    #[serde(default)]
    pub dry_run: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl LcrBenchRecord {
    /// Canonical task identifier used for resume deduplication (`task_id` -> `id` -> `aa_lcr_{qid}`).
    pub fn canonical_task_id(&self) -> String {
        if !self.task_id.trim().is_empty() {
            self.task_id.trim().to_string()
        } else if !self.id.trim().is_empty() {
            self.id.trim().to_string()
        } else {
            format!("aa_lcr_{}", self.question_id.trim())
        }
    }
}

/// Per-category accuracy summary with exact Wilson 95% CI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CategorySummary {
    pub document_category: String,
    pub passed: usize,
    pub total: usize,
    pub wilson_95: WilsonCi,
}

/// Aggregate AA-LCR benchmark summary receipt written to `--summary-json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LcrBenchSummary {
    pub schema: String,
    pub data_dir: String,
    pub dataset_csv_path: String,
    pub dataset_sha256: String,
    pub model: String,
    pub base_url: String,
    pub dry_run: bool,
    pub total_questions: usize,
    pub resumed_questions: usize,
    pub newly_evaluated: usize,
    pub passed: usize,
    pub overall_wilson_95: WilsonCi,
    pub by_category: Vec<CategorySummary>,
    pub tool_leak_count: usize,
    pub abstention_count: usize,
    pub error_count: usize,
    pub doc_dirs_verified: usize,
    pub zero_truncation_verified: bool,
    pub total_docs_indexed: usize,
    pub total_docs_dropped: usize,
    pub total_chars_indexed: usize,
    pub total_chunks_indexed: usize,
    pub total_tables_indexed: usize,
    pub total_index_ms: f64,
    pub avg_index_ms: f64,
    pub max_index_ms: f64,
    pub total_retrieve_ms: f64,
    pub avg_retrieve_ms: f64,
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

/// CLI arguments for `gen bench lcr`.
#[derive(Args, Debug, Clone)]
pub struct LcrBenchArgs {
    /// Directory containing `AA-LCR_Dataset.csv` and `extracted/` document bundles
    #[arg(long)]
    pub data_dir: PathBuf,
    /// Output JSONL path for canonical per-question records
    #[arg(long)]
    pub out_jsonl: PathBuf,
    /// Optional existing JSONL path to resume from (skips already-completed `task_id`s)
    #[arg(long)]
    pub resume_jsonl: Option<PathBuf>,
    /// Optional output path for summary JSON + SHA-256 receipt
    #[arg(long)]
    pub summary_json: Option<PathBuf>,
    /// Optional baseline JSONL for paired McNemar + bootstrap significance testing
    #[arg(long)]
    pub baseline_jsonl: Option<PathBuf>,
    /// Optional comma-separated question IDs (e.g. `18,22,41` or `aa_lcr_18,22`)
    #[arg(long)]
    pub qids: Option<String>,
    /// Optional cap on number of questions to evaluate (0 = all)
    #[arg(long, default_value_t = 0)]
    pub limit: usize,
    /// Parse CSV, verify all doc directories exist, and run offline `doc_solve` indexing/retrieval with 0 LLM calls
    #[arg(long, default_value_t = false)]
    pub dry_run: bool,
    /// OpenAI-compatible inference base URL
    #[arg(
        long,
        env = "HANZO_GEN_BASE_URL",
        default_value = "http://127.0.0.1:36900"
    )]
    pub base_url: String,
    /// Model identifier passed to in-process `doc_solve`
    #[arg(long, env = "HANZO_GEN_MODEL", default_value = "default")]
    pub model: String,
    /// Optional Bearer API key
    #[arg(long, env = "OPENAI_API_KEY", default_value = "")]
    pub api_key: String,
    /// Reasoning effort level for `doc_solve`
    #[arg(long, value_enum, default_value_t = DocSolveEffort::Medium)]
    pub effort: DocSolveEffort,
    /// Maximum completion tokens per LLM call
    #[arg(long, default_value_t = 4096)]
    pub max_tokens: u32,
    /// Per-call HTTP timeout in seconds
    #[arg(long, default_value_t = 600)]
    pub timeout_secs: u64,
    /// Maximum character budget for the initial evidence packet
    #[arg(long, default_value_t = 120_000)]
    pub context_chars: usize,
    /// Top-K verbatim spans to retrieve across all documents
    #[arg(long, default_value_t = 36)]
    pub top_k: usize,
    /// Maximum pure-Rust `<search>` retrieval rounds before finalizing
    #[arg(long, default_value_t = 2)]
    pub max_search_rounds: usize,
    /// Emit machine-readable summary JSON to stdout
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub json: bool,
}

// ---------------------------------------------------------------------------
// Zero-Dependency RFC-4180 CSV Parser & AA-LCR Dataset Loader
// ---------------------------------------------------------------------------

/// Parse a UTF-8 CSV payload following RFC-4180:
/// - Strips optional leading UTF-8 BOM (`\u{feff}`)
/// - Handles quoted fields with embedded commas, CR/LF/CRLF newlines, and escaped `""`
/// - Preserves empty fields (e.g. unnamed index column `,document_category,...`)
/// - Returns an explicit error on unterminated quoted fields.
pub fn parse_csv_rfc4180(input: &str) -> Result<Vec<Vec<String>>> {
    let text = input.strip_prefix('\u{feff}').unwrap_or(input);
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut field_started = false;
    let mut chars = text.chars().peekable();

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    field.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                field.push(ch);
            }
        } else {
            match ch {
                '"' if !field_started => {
                    in_quotes = true;
                    field_started = true;
                }
                ',' => {
                    row.push(std::mem::take(&mut field));
                    field_started = false;
                }
                '\r' => {
                    if chars.peek() == Some(&'\n') {
                        chars.next();
                    }
                    row.push(std::mem::take(&mut field));
                    rows.push(std::mem::take(&mut row));
                    field_started = false;
                }
                '\n' => {
                    row.push(std::mem::take(&mut field));
                    rows.push(std::mem::take(&mut row));
                    field_started = false;
                }
                other => {
                    field.push(other);
                    field_started = true;
                }
            }
        }
    }

    if in_quotes {
        bail!("unterminated quoted CSV field at EOF");
    }

    if !row.is_empty() || !field.is_empty() || field_started {
        row.push(field);
        rows.push(row);
    }

    Ok(rows)
}

/// Locate the AA-LCR CSV file inside `data_dir`.
pub fn resolve_lcr_csv_path(data_dir: &Path) -> Result<PathBuf> {
    let direct = data_dir.join("AA-LCR_Dataset.csv");
    if direct.is_file() {
        return Ok(direct);
    }
    if data_dir.is_file() {
        return Ok(data_dir.to_path_buf());
    }
    bail!(
        "AA-LCR_Dataset.csv not found in {} (checked {})",
        data_dir.display(),
        direct.display()
    );
}

/// Load and validate all questions from `AA-LCR_Dataset.csv`.
pub fn load_lcr_dataset(csv_path: &Path) -> Result<Vec<LcrQuestion>> {
    let raw = std::fs::read_to_string(csv_path)
        .with_context(|| format!("reading AA-LCR CSV {}", csv_path.display()))?;
    let rows = parse_csv_rfc4180(&raw)
        .with_context(|| format!("parsing RFC-4180 CSV {}", csv_path.display()))?;
    if rows.is_empty() {
        bail!("CSV {} is empty", csv_path.display());
    }

    let header = &rows[0];
    let mut col_idx: HashMap<String, usize> = HashMap::new();
    for (idx, col) in header.iter().enumerate() {
        let key = col.trim().to_ascii_lowercase();
        if !key.is_empty() {
            col_idx.insert(key, idx);
        }
    }

    let req = |name: &str| -> Result<usize> {
        col_idx
            .get(name)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("missing required CSV column `{name}` in {}", csv_path.display()))
    };

    let i_cat = req("document_category")?;
    let i_set = req("document_set_id")?;
    let i_qid = req("question_id")?;
    let i_q = req("question")?;
    let i_ans = req("answer")?;
    let i_files = col_idx.get("data_source_filenames").copied();
    let i_toks = col_idx.get("input_tokens").copied();

    let mut out = Vec::with_capacity(rows.len().saturating_sub(1));
    for (row_num, cols) in rows.iter().enumerate().skip(1) {
        if cols.iter().all(|c| c.trim().is_empty()) {
            continue;
        }
        let get = |idx: usize| -> &str { cols.get(idx).map(String::as_str).unwrap_or("") };
        let qid = get(i_qid).trim().to_string();
        if qid.is_empty() {
            bail!("empty question_id at CSV row {}", row_num + 1);
        }
        let category = get(i_cat).trim().to_string();
        let set_id = get(i_set).trim().to_string();
        let question = get(i_q).trim().to_string();
        let gold_answer = get(i_ans).trim().to_string();
        let data_source_filenames: Vec<String> = i_files
            .map(|idx| {
                get(idx)
                    .split(';')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let dataset_input_tokens = i_toks
            .and_then(|idx| get(idx).trim().replace(',', "").parse::<u64>().ok())
            .unwrap_or(0);

        let task_id = if qid.starts_with("aa_lcr_") {
            qid.clone()
        } else {
            format!("aa_lcr_{qid}")
        };
        out.push(LcrQuestion {
            task_id,
            question_id: qid,
            document_category: category,
            document_set_id: set_id,
            question,
            gold_answer,
            data_source_filenames,
            dataset_input_tokens,
        });
    }

    Ok(out)
}

fn dir_has_readable_files(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        let name = entry.file_name();
        if name.to_string_lossy().starts_with('.') {
            continue;
        }
        if p.is_file() || (p.is_dir() && dir_has_readable_files(&p)) {
            return true;
        }
    }
    false
}

/// Resolve and verify the document-set directory for a question inside `data_dir`.
pub fn resolve_doc_set_dir(
    data_dir: &Path,
    document_category: &str,
    document_set_id: &str,
) -> Result<PathBuf> {
    let cat_under = document_category.replace(' ', "_");
    let candidates = [
        data_dir
            .join("extracted")
            .join("lcr")
            .join(document_category)
            .join(document_set_id),
        data_dir
            .join("extracted")
            .join("lcr")
            .join(&cat_under)
            .join(document_set_id),
        data_dir
            .join("extracted")
            .join(document_category)
            .join(document_set_id),
        data_dir
            .join("extracted")
            .join(&cat_under)
            .join(document_set_id),
        data_dir
            .join("lcr")
            .join(document_category)
            .join(document_set_id),
        data_dir.join(document_category).join(document_set_id),
    ];

    for cand in &candidates {
        if cand.is_dir() && dir_has_readable_files(cand) {
            return Ok(cand.clone());
        }
    }

    let checked: Vec<String> = candidates.iter().map(|p| p.display().to_string()).collect();
    bail!(
        "document set directory missing or empty for {}/{}; checked: {}",
        document_category,
        document_set_id,
        checked.join(", ")
    );
}

/// Parse `--qids` comma-separated slice selector (`"18,22,41"` or `"aa_lcr_18,22"`).
pub fn parse_qids_filter(raw: &str) -> HashSet<String> {
    let mut set = HashSet::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        set.insert(trimmed.to_string());
        if let Some(stripped) = trimmed.strip_prefix("aa_lcr_") {
            set.insert(stripped.to_string());
        } else {
            set.insert(format!("aa_lcr_{trimmed}"));
        }
    }
    set
}

/// Load already-completed JSONL records for crash-safe resumable execution,
/// deduplicating by canonical `task_id`.
pub fn load_existing_lcr_records(path: &Path) -> Result<(Vec<LcrBenchRecord>, HashSet<String>)> {
    if !path.is_file() {
        return Ok((Vec::new(), HashSet::new()));
    }
    let body = std::fs::read_to_string(path)
        .with_context(|| format!("reading resume JSONL {}", path.display()))?;
    let mut records = Vec::new();
    let mut seen = HashSet::new();
    for (idx, line) in body.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut rec: LcrBenchRecord = serde_json::from_str(trimmed)
            .with_context(|| format!("parsing resume {} line {}", path.display(), idx + 1))?;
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

// ---------------------------------------------------------------------------
// Conservative Fail-Closed Deterministic Equivalence Scoring + Tool-Leak Gate
// ---------------------------------------------------------------------------

/// Strict tool-leak detector: returns `true` if ANY stray `<search>`, `<scan_docs>`, `<calc>`,
/// `<tool_call>`, `<function=`, `<tool_response>`, closing tool tag, or raw `SCAN_DOCS(...)` /
/// `CALC(...)` / `SEARCH("...")` tool syntax remains.
pub fn detect_tool_leak(text: &str) -> bool {
    if has_tool_tags(text) {
        return true;
    }
    let lower = text.to_ascii_lowercase();
    [
        "</search>",
        "</scan_docs>",
        "</calc>",
        "</tool_call>",
        "</function>",
        "<tool_response",
        "</tool_response>",
        "<search ",
        "<scan_docs ",
        "<calc ",
    ]
    .iter()
    .any(|pat| lower.contains(pat))
}

fn normalize_unicode_punct(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\u{2014}' | '\u{2013}' | '\u{2212}' => out.push('-'),
            '\u{2018}' | '\u{2019}' => out.push('\''),
            '\u{201c}' | '\u{201d}' => out.push('"'),
            '\u{00a0}' => out.push(' '),
            other => out.push(other),
        }
    }
    out
}

/// Strip inline evidence citation brackets like `[doc_01 | p.1 | L52-56]` so citation
/// page/line numbers can never falsely match numeric gold answers.
fn strip_citation_tags(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    let bytes = text.as_bytes();
    while cursor < bytes.len() {
        if bytes[cursor] == b'[' {
            if let Some(rel_end) = text[cursor + 1..].find(']') {
                let inner = &text[cursor + 1..cursor + 1 + rel_end];
                let looks_like_citation = inner.contains('|')
                    && (inner.contains("p.") || inner.contains("| L") || inner.contains("|L"));
                if looks_like_citation {
                    cursor = cursor + 1 + rel_end + 1;
                    continue;
                }
            }
        }
        let ch = text[cursor..].chars().next().unwrap();
        out.push(ch);
        cursor += ch.len_utf8();
    }
    out
}

/// Extract the primary answer section before any standalone Grounding / Evidence / Citations section.
fn extract_answer_head(prediction: &str) -> String {
    let norm = normalize_unicode_punct(prediction);
    let mut lines: Vec<&str> = Vec::new();
    for line in norm.lines() {
        let t = line.trim();
        let low = t
            .trim_start_matches('#')
            .trim()
            .trim_matches('*')
            .trim()
            .to_ascii_lowercase();
        let is_section_divider = !lines.is_empty()
            && (low == "---"
                || low.starts_with("grounding:")
                || low == "grounding"
                || low.starts_with("evidence:")
                || low == "evidence"
                || low.starts_with("citations:")
                || low == "citations"
                || low.starts_with("sources:")
                || low == "sources"
                || low.starts_with("rust-verified arithmetic:")
                || low.starts_with("supporting evidence:"));
        if is_section_divider {
            break;
        }
        lines.push(line);
    }
    let joined = lines.join("\n").trim().to_string();
    strip_leading_answer_label(&joined)
}

fn strip_leading_answer_label(s: &str) -> String {
    let mut cur = s.trim();
    loop {
        let stripped_md = cur.trim_start_matches('*').trim_start_matches('`').trim();
        let low = stripped_md.to_ascii_lowercase();
        let prefix_len = if low.starts_with("final answer:") {
            Some("final answer:".len())
        } else if low.starts_with("answer:") {
            Some("answer:".len())
        } else {
            None
        };
        if let Some(n) = prefix_len {
            cur = stripped_md[n..].trim_start_matches('*').trim();
        } else {
            break;
        }
    }
    cur.to_string()
}

fn normalize_plain(s: &str) -> String {
    let unescaped = normalize_unicode_punct(&s.replace("\\n", "\n"));
    let mut out = String::with_capacity(unescaped.len());
    let mut prev_space = true;
    for ch in unescaped.chars() {
        let c = ch.to_ascii_lowercase();
        if c == '*' || c == '`' || c == '"' {
            continue;
        }
        if c.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(c);
            prev_space = false;
        }
    }
    out.trim()
        .trim_end_matches(|c| c == '.' || c == ',' || c == ';')
        .trim()
        .to_string()
}

fn normalize_alnum_spaces(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = true;
    for ch in normalize_unicode_punct(s).chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    out.trim().to_string()
}

/// Remove rubric notes from gold answers (e.g. `. Accept ...`, `(round up from ...)`)
/// and split explicit `"X or Y - both are correct"` alternatives.
fn expand_gold_alternatives(gold: &str) -> Vec<String> {
    let mut base = normalize_unicode_punct(&gold.replace("\\n", "\n"))
        .trim()
        .to_string();

    // Strip trailing grader rubric notes like ". Accept alphabetical ordering..."
    if let Some(pos) = base.find(". Accept ") {
        base = base[..pos].trim().to_string();
    } else if let Some(pos) = base.find(" Accept ") {
        if pos > 8 {
            base = base[..pos].trim().to_string();
        }
    }

    // Handle explicit "X or Y - both are correct..."
    let lower = base.to_ascii_lowercase();
    if let Some(pos) = lower.find(" - both are correct") {
        let lhs = base[..pos].trim();
        let alts: Vec<String> = lhs
            .split(" or ")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if !alts.is_empty() {
            return alts;
        }
    }

    // Strip parenthetical rounding explanations like "(round up from 1947.4)"
    let mut cleaned = base.clone();
    loop {
        let low = cleaned.to_ascii_lowercase();
        let marker = low
            .find("(round up from")
            .or_else(|| low.find("(round down from"))
            .or_else(|| low.find("(rounded from"));
        let Some(start) = marker else {
            break;
        };
        if let Some(rel_end) = cleaned[start..].find(')') {
            let end = start + rel_end + 1;
            cleaned = format!("{}{}", cleaned[..start].trim_end(), &cleaned[end..]);
        } else {
            break;
        }
    }

    vec![cleaned.trim().to_string()]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Polarity {
    Yes,
    No,
}

fn detect_leading_yes_no(text: &str) -> Option<Polarity> {
    let clean = normalize_alnum_spaces(&strip_leading_answer_label(text));
    let mut words = clean.split_whitespace();
    let w0 = words.next()?;
    let w1 = words.next().unwrap_or("");
    match w0 {
        "yes" | "true" => Some(Polarity::Yes),
        "no" | "false" => Some(Polarity::No),
        "not" if w1 == "applicable" || w1 == "triggered" || w1 == "required" => Some(Polarity::No),
        _ => {
            if clean.starts_with("does not apply") || clean.starts_with("do not apply") {
                Some(Polarity::No)
            } else {
                None
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Direction {
    Increase,
    Decrease,
}

fn detect_unambiguous_direction(text: &str) -> Option<Direction> {
    let low = normalize_alnum_spaces(text);
    // Explicitly handle "increase not decrease" / "decrease not increase"
    if low.contains("increase not decrease") || low.contains("increased not decreased") {
        return Some(Direction::Increase);
    }
    if low.contains("decrease not increase") || low.contains("decreased not increased") {
        return Some(Direction::Decrease);
    }

    let words: Vec<&str> = low.split_whitespace().collect();
    let has_inc = words.iter().any(|w| {
        matches!(
            *w,
            "increase" | "increased" | "increasing" | "grew" | "growth" | "rose" | "higher" | "gain"
        )
    });
    let has_dec = words.iter().any(|w| {
        matches!(
            *w,
            "decrease"
                | "decreased"
                | "decreasing"
                | "decline"
                | "declined"
                | "declining"
                | "fell"
                | "dropped"
                | "lower"
                | "reduction"
                | "reduced"
        )
    });
    match (has_inc, has_dec) {
        (true, false) => Some(Direction::Increase),
        (false, true) => Some(Direction::Decrease),
        _ => None,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum PeriodToken {
    Quarter(u8, Option<u16>),
    Half(u8, Option<u16>),
    MonthDayYear(u8, u8, u16),
    MonthYear(u8, u16),
}

fn month_number(word: &str) -> Option<u8> {
    match word {
        "january" | "jan" => Some(1),
        "february" | "feb" => Some(2),
        "march" | "mar" => Some(3),
        "april" | "apr" => Some(4),
        "may" => Some(5),
        "june" | "jun" => Some(6),
        "july" | "jul" => Some(7),
        "august" | "aug" => Some(8),
        "september" | "sep" | "sept" => Some(9),
        "october" | "oct" => Some(10),
        "november" | "nov" => Some(11),
        "december" | "dec" => Some(12),
        _ => None,
    }
}

fn parse_ordinal_day(word: &str) -> Option<u8> {
    let trimmed = word
        .trim_end_matches("st")
        .trim_end_matches("nd")
        .trim_end_matches("rd")
        .trim_end_matches("th");
    let d: u8 = trimmed.parse().ok()?;
    (1..=31).contains(&d).then_some(d)
}

fn parse_year_4(word: &str) -> Option<u16> {
    if word.len() == 4 && word.bytes().all(|b| b.is_ascii_digit()) {
        let y: u16 = word.parse().ok()?;
        if (1900..=2099).contains(&y) {
            return Some(y);
        }
    }
    None
}

fn expand_two_digit_year(two: &str) -> Option<u16> {
    if two.len() == 2 && two.bytes().all(|b| b.is_ascii_digit()) {
        let y: u16 = two.parse().ok()?;
        return Some(2000 + y);
    }
    None
}

fn extract_periods(text: &str) -> Vec<PeriodToken> {
    let norm = normalize_alnum_spaces(text);
    let toks: Vec<&str> = norm.split_whitespace().collect();
    let mut out: Vec<PeriodToken> = Vec::new();
    let mut i = 0usize;

    while i < toks.len() {
        let t = toks[i];
        let b = t.as_bytes();

        // Form: 1Q23 / 2Q2023 / 1H24 / 1H2024
        if b.len() >= 3
            && (b[0] == b'1' || b[0] == b'2' || b[0] == b'3' || b[0] == b'4')
            && (b[1] == b'q' || b[1] == b'h')
        {
            let rest = &t[2..];
            let yr = parse_year_4(rest).or_else(|| expand_two_digit_year(rest));
            if b[1] == b'q' {
                out.push(PeriodToken::Quarter(b[0] - b'0', yr));
                i += 1;
                continue;
            } else if b[0] == b'1' || b[0] == b'2' {
                out.push(PeriodToken::Half(b[0] - b'0', yr));
                i += 1;
                continue;
            }
        }

        // Form: Q1 2023 / Q4 of 2023 / Q4 / H1 2024
        if b.len() == 2
            && ((b[0] == b'q' && (b'1'..=b'4').contains(&b[1]))
                || (b[0] == b'h' && (b'1'..=b'2').contains(&b[1])))
        {
            let idx = b[1] - b'0';
            let mut yr = None;
            let mut step = 1usize;
            if let Some(next) = toks.get(i + 1) {
                if let Some(y) = parse_year_4(next) {
                    yr = Some(y);
                    step = 2;
                } else if *next == "of" {
                    if let Some(y) = toks.get(i + 2).and_then(|w| parse_year_4(w)) {
                        yr = Some(y);
                        step = 3;
                    }
                }
            }
            if b[0] == b'q' {
                out.push(PeriodToken::Quarter(idx, yr));
            } else {
                out.push(PeriodToken::Half(idx, yr));
            }
            i += step;
            continue;
        }

        // Form: Month Day Year (e.g. "august 2 2026", "april 2nd 2024") or Month Year ("june 2024")
        if let Some(m) = month_number(t) {
            if let (Some(d), Some(y)) = (
                toks.get(i + 1).and_then(|w| parse_ordinal_day(w)),
                toks.get(i + 2).and_then(|w| parse_year_4(w)),
            ) {
                out.push(PeriodToken::MonthDayYear(m, d, y));
                i += 3;
                continue;
            }
            if let Some(y) = toks.get(i + 1).and_then(|w| parse_year_4(w)) {
                out.push(PeriodToken::MonthYear(m, y));
                i += 2;
                continue;
            }
        }

        // Form: Day Month Year (e.g. "2 august 2026")
        if let (Some(d), Some(m), Some(y)) = (
            parse_ordinal_day(t),
            toks.get(i + 1).and_then(|w| month_number(w)),
            toks.get(i + 2).and_then(|w| parse_year_4(w)),
        ) {
            out.push(PeriodToken::MonthDayYear(m, d, y));
            i += 3;
            continue;
        }

        i += 1;
    }

    out
}

fn period_matches(gold_p: &PeriodToken, pred_periods: &[PeriodToken]) -> bool {
    pred_periods.iter().any(|p| match (gold_p, p) {
        (PeriodToken::Quarter(gq, Some(gy)), PeriodToken::Quarter(pq, Some(py))) => {
            gq == pq && gy == py
        }
        (PeriodToken::Quarter(gq, None), PeriodToken::Quarter(pq, _)) => gq == pq,
        (PeriodToken::Half(gh, Some(gy)), PeriodToken::Half(ph, Some(py))) => gh == ph && gy == py,
        (PeriodToken::Half(gh, None), PeriodToken::Half(ph, _)) => gh == ph,
        (
            PeriodToken::MonthDayYear(gm, gd, gy),
            PeriodToken::MonthDayYear(pm, pd, py),
        ) => gm == pm && gd == pd && gy == py,
        (PeriodToken::MonthYear(gm, gy), PeriodToken::MonthYear(pm, py)) => gm == pm && gy == py,
        (PeriodToken::MonthYear(gm, gy), PeriodToken::MonthDayYear(pm, _, py)) => {
            gm == pm && gy == py
        }
        _ => false,
    })
}

#[derive(Debug, Clone)]
struct ParsedNum {
    raw: f64,
    scaled: f64,
    has_scale: bool,
    is_integer: bool,
    is_percent: bool,
    is_negative: bool,
}

/// Remove period tokens (e.g. `1Q23`, `Q1 2023`, `H1 2024`, `August 2, 2026`) and leading
/// numbered-list indices (`1. `, `2. `) before numeric extraction so period years/days
/// and rank ordinals are scored via dedicated period & rank checks rather than raw numbers.
fn mask_periods_and_rank_indices(text: &str) -> String {
    let norm = normalize_unicode_punct(text);
    let mut cleaned_lines = Vec::new();
    for line in norm.lines() {
        let trimmed = line.trim_start();
        let after_rank = strip_rank_prefix(trimmed).unwrap_or(trimmed);
        cleaned_lines.push(after_rank);
    }
    let joined = cleaned_lines.join("\n");
    let words: Vec<&str> = joined.split_whitespace().collect();
    let mut kept: Vec<&str> = Vec::new();
    let mut i = 0usize;
    while i < words.len() {
        let w_clean = words[i]
            .trim_matches(|c: char| !c.is_ascii_alphanumeric())
            .to_ascii_lowercase();
        let b = w_clean.as_bytes();
        // Skip 1Q23, 2Q2023, 1H24
        if b.len() >= 3
            && (b'1'..=b'4').contains(&b[0])
            && (b[1] == b'q' || b[1] == b'h')
            && (parse_year_4(&w_clean[2..]).is_some()
                || expand_two_digit_year(&w_clean[2..]).is_some())
        {
            i += 1;
            continue;
        }
        // Skip Q1 2023 / Q4 of 2023 / H1 2024
        if b.len() == 2
            && ((b[0] == b'q' && (b'1'..=b'4').contains(&b[1]))
                || (b[0] == b'h' && (b'1'..=b'2').contains(&b[1])))
        {
            if let Some(nxt) = words.get(i + 1) {
                let nc = nxt
                    .trim_matches(|c: char| !c.is_ascii_alphanumeric())
                    .to_ascii_lowercase();
                if parse_year_4(&nc).is_some() {
                    i += 2;
                    continue;
                }
                if nc == "of" {
                    if let Some(nxt2) = words.get(i + 2) {
                        let nc2 = nxt2
                            .trim_matches(|c: char| !c.is_ascii_alphanumeric())
                            .to_ascii_lowercase();
                        if parse_year_4(&nc2).is_some() {
                            i += 3;
                            continue;
                        }
                    }
                }
            }
            i += 1;
            continue;
        }
        // Skip Month Day, Year and Month Year
        if month_number(&w_clean).is_some() {
            if let (Some(w1), Some(w2)) = (words.get(i + 1), words.get(i + 2)) {
                let c1 = w1
                    .trim_matches(|c: char| !c.is_ascii_alphanumeric())
                    .to_ascii_lowercase();
                let c2 = w2
                    .trim_matches(|c: char| !c.is_ascii_alphanumeric())
                    .to_ascii_lowercase();
                if parse_ordinal_day(&c1).is_some() && parse_year_4(&c2).is_some() {
                    i += 3;
                    continue;
                }
            }
            if let Some(w1) = words.get(i + 1) {
                let c1 = w1
                    .trim_matches(|c: char| !c.is_ascii_alphanumeric())
                    .to_ascii_lowercase();
                if parse_year_4(&c1).is_some() {
                    i += 2;
                    continue;
                }
            }
        }
        // Skip Day Month Year
        if parse_ordinal_day(&w_clean).is_some() {
            if let (Some(w1), Some(w2)) = (words.get(i + 1), words.get(i + 2)) {
                let c1 = w1
                    .trim_matches(|c: char| !c.is_ascii_alphanumeric())
                    .to_ascii_lowercase();
                let c2 = w2
                    .trim_matches(|c: char| !c.is_ascii_alphanumeric())
                    .to_ascii_lowercase();
                if month_number(&c1).is_some() && parse_year_4(&c2).is_some() {
                    i += 3;
                    continue;
                }
            }
        }
        kept.push(words[i]);
        i += 1;
    }
    kept.join(" ")
}

fn strip_rank_prefix(line: &str) -> Option<&str> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == 0 || i > 2 || i >= bytes.len() {
        return None;
    }
    if (bytes[i] == b'.' || bytes[i] == b')')
        && bytes.get(i + 1).is_some_and(|b| b.is_ascii_whitespace())
    {
        Some(line[i + 1..].trim_start())
    } else {
        None
    }
}

fn extract_numbers(text: &str) -> Vec<ParsedNum> {
    let cleaned = mask_periods_and_rank_indices(&strip_citation_tags(text));
    let bytes = cleaned.as_bytes();
    let n = bytes.len();
    let mut out = Vec::new();
    let mut i = 0usize;

    while i < n {
        // Skip numbers glued inside identifiers like "fy24" or "sb1047"
        if bytes[i].is_ascii_alphabetic() {
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            continue;
        }

        let start = i;
        let mut neg = false;
        if bytes[i] == b'-' {
            // Treat `-` as unary minus only when immediately followed by digit or currency+digit,
            // and NOT preceded by an alphanumeric character (e.g. "Melbourne - 2" has space after `-`).
            let next_is_num = (i + 1 < n && bytes[i + 1].is_ascii_digit())
                || (i + 2 < n
                    && matches!(bytes[i + 1], b'$' | b'.')
                    && bytes[i + 2].is_ascii_digit());
            let prev_is_alnum = i > 0 && bytes[i - 1].is_ascii_alphanumeric();
            if next_is_num && !prev_is_alnum {
                neg = true;
                i += 1;
            } else {
                i += 1;
                continue;
            }
        }
        if i < n && bytes[i] == b'$' {
            i += 1;
        }
        if i >= n || !bytes[i].is_ascii_digit() {
            i = start + 1;
            continue;
        }

        let num_start = i;
        let mut seen_dot = false;
        while i < n {
            let b = bytes[i];
            if b.is_ascii_digit() {
                i += 1;
            } else if b == b',' && i + 3 < n && bytes[i + 1..i + 4].iter().all(|c| c.is_ascii_digit())
            {
                i += 1;
            } else if b == b'.' && !seen_dot && i + 1 < n && bytes[i + 1].is_ascii_digit() {
                seen_dot = true;
                i += 1;
            } else {
                break;
            }
        }

        let raw_slice = &cleaned[num_start..i];
        let compact = raw_slice.replace(',', "");
        let Ok(mag) = compact.parse::<f64>() else {
            continue;
        };

        let mut is_percent = false;
        if i < n && bytes[i] == b'%' {
            is_percent = true;
            i += 1;
        }

        // Check optional scale word following optional whitespace
        let save_i = i;
        while i < n && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let word_start = i;
        while i < n && bytes[i].is_ascii_alphabetic() {
            i += 1;
        }
        let next_word = cleaned[word_start..i].to_ascii_lowercase();
        let (scale, has_scale) = match next_word.as_str() {
            "thousand" | "thousands" => (1e3, true),
            "million" | "millions" | "mn" => (1e6, true),
            "billion" | "billions" | "bn" => (1e9, true),
            "trillion" | "trillions" => (1e12, true),
            "percent" | "percentage" => {
                is_percent = true;
                (1.0, false)
            }
            _ => {
                i = save_i;
                (1.0, false)
            }
        };

        let signed_raw = if neg { -mag } else { mag };
        let signed_scaled = signed_raw * scale;
        out.push(ParsedNum {
            raw: signed_raw,
            scaled: signed_scaled,
            has_scale,
            is_integer: !seen_dot && !has_scale,
            is_percent,
            is_negative: neg,
        });
    }

    out
}

fn numbers_close(a: f64, b: f64, require_exact_int: bool) -> bool {
    let diff = (a - b).abs();
    if require_exact_int {
        return diff < 1e-6;
    }
    let scale = a.abs().max(b.abs()).max(1.0);
    diff <= 1e-6 || diff / scale <= 1e-4
}

fn gold_number_matched(g: &ParsedNum, pred_nums: &[ParsedNum], pred_has_decrease: bool) -> bool {
    pred_nums.iter().any(|p| {
        if g.is_percent && !p.is_percent {
            return false;
        }
        if g.is_negative {
            // Negative gold value matches either exact signed negative OR magnitude paired
            // with explicit decrease/decline language.
            let sign_ok = p.is_negative || pred_has_decrease;
            if !sign_ok {
                return false;
            }
            let exact_int = g.is_integer && !p.has_scale;
            numbers_close(g.scaled.abs(), p.scaled.abs(), exact_int)
                || (g.has_scale && numbers_close(g.raw.abs(), p.raw.abs(), false))
        } else {
            if p.is_negative {
                return false;
            }
            let exact_int = g.is_integer && !g.has_scale && !p.has_scale;
            numbers_close(g.scaled, p.scaled, exact_int)
                || (g.has_scale && !p.has_scale && numbers_close(g.scaled, p.raw, false))
                || (!g.has_scale && p.has_scale && numbers_close(g.raw, p.scaled, false))
        }
    })
}

fn parse_ranked_list_items(gold: &str) -> Option<Vec<String>> {
    let norm = normalize_unicode_punct(&gold.replace("\\n", "\n"));
    let mut items = Vec::new();
    for line in norm.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(body) = strip_rank_prefix(trimmed) {
            let clean = body.trim().trim_end_matches(',').trim().to_string();
            if !clean.is_empty() {
                items.push(clean);
            }
        }
    }
    if items.len() >= 2 {
        Some(items)
    } else {
        None
    }
}

fn is_stopword(w: &str) -> bool {
    matches!(
        w,
        "the"
            | "a"
            | "an"
            | "of"
            | "in"
            | "is"
            | "was"
            | "were"
            | "are"
            | "be"
            | "by"
            | "to"
            | "for"
            | "and"
            | "or"
            | "from"
            | "when"
            | "it"
            | "its"
            | "with"
            | "on"
            | "at"
            | "as"
            | "that"
            | "this"
            | "their"
            | "there"
            | "has"
            | "have"
            | "had"
            | "will"
            | "per"
            | "not"
            | "do"
            | "does"
            | "did"
            | "than"
            | "into"
            | "over"
            | "more"
            | "less"
            | "previous"
            | "quarter"
            | "total"
            | "companies"
            | "company"
            | "shares"
            | "analysts"
            | "analyst"
            | "times"
            | "time"
            | "industry"
            | "year"
            | "non"
    )
}

fn extract_content_tokens(text: &str) -> Vec<String> {
    let masked = mask_periods_and_rank_indices(text);
    let norm = normalize_alnum_spaces(&masked);
    let mut out = Vec::new();
    for w in norm.split_whitespace() {
        if w.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        if w.len() == 1 && !matches!(w, "a" | "b" | "c" | "d" | "e" | "v") {
            continue;
        }
        if is_stopword(w) {
            continue;
        }
        if w == "v" {
            continue;
        }
        if !out.iter().any(|x| x == w) {
            out.push(w.to_string());
        }
    }
    out
}

fn find_item_position(pred_norm: &str, item: &str) -> Option<usize> {
    let item_norm = normalize_alnum_spaces(item);
    if !item_norm.is_empty() {
        if let Some(pos) = pred_norm.find(&item_norm) {
            return Some(pos);
        }
    }
    // Check periods inside ranked item (e.g. "H1 2024", "Q4 2024 - 10 analysts")
    let periods = extract_periods(item);
    let mut anchor_pos: Option<usize> = None;
    for p in &periods {
        let patterns: Vec<String> = match p {
            PeriodToken::Quarter(q, Some(y)) => vec![
                format!("q{q} {y}"),
                format!("q{q} of {y}"),
                format!("{q}q{:02}", y % 100),
                format!("{q}q{y}"),
            ],
            PeriodToken::Quarter(q, None) => vec![format!("q{q}")],
            PeriodToken::Half(h, Some(y)) => vec![
                format!("h{h} {y}"),
                format!("{h}h{:02}", y % 100),
                format!("{h}h{y}"),
            ],
            PeriodToken::Half(h, None) => vec![format!("h{h}")],
            PeriodToken::MonthDayYear(_, _, y) | PeriodToken::MonthYear(_, y) => {
                vec![y.to_string()]
            }
        };
        let found = patterns.iter().filter_map(|pat| pred_norm.find(pat)).min()?;
        anchor_pos = Some(anchor_pos.map_or(found, |cur| cur.min(found)));
    }

    let tokens = extract_content_tokens(item);
    for tok in &tokens {
        let pos = pred_norm.find(tok.as_str())?;
        anchor_pos = Some(anchor_pos.map_or(pos, |cur| cur.min(pos)));
    }

    // Also verify item-specific numbers exist in pred_norm
    let item_nums = extract_numbers(item);
    if !item_nums.is_empty() {
        let pred_nums = extract_numbers(pred_norm);
        for g in &item_nums {
            if !gold_number_matched(g, &pred_nums, false) {
                return None;
            }
        }
    }

    anchor_pos
}

fn split_entity_list(gold: &str) -> Option<Vec<String>> {
    // Only treat as comma-separated entity list when gold has no sentence-ending period inside
    // and contains multiple non-numeric comma-separated entries (not "$1,338,724").
    if gold.contains('\n') {
        return None;
    }
    let bytes = gold.as_bytes();
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b',' {
            let is_thousands_sep = i > 0
                && i + 3 < bytes.len()
                && bytes[i - 1].is_ascii_digit()
                && bytes[i + 1..i + 4].iter().all(|b| b.is_ascii_digit());
            if !is_thousands_sep {
                parts.push(gold[start..i].trim().to_string());
                start = i + 1;
            }
        }
        i += 1;
    }
    parts.push(gold[start..].trim().to_string());
    let non_empty: Vec<String> = parts.into_iter().filter(|p| !p.is_empty()).collect();
    if non_empty.len() < 2 {
        return None;
    }
    // Exclude dates like "August 2, 2026" and clauses like "In Q1 2023, when..."
    if non_empty.len() == 2 && parse_year_4(non_empty[1].trim_end_matches('.')).is_some() {
        return None;
    }
    if non_empty.iter().any(|p| p.split_whitespace().count() > 10) {
        return None;
    }
    Some(non_empty)
}

fn score_single_gold_alternative(pred_head: &str, gold_alt: &str) -> LcrScoreResult {
    let norm_pred = normalize_plain(pred_head);
    let norm_gold = normalize_plain(gold_alt);

    // 1. Exact normalized match
    if !norm_gold.is_empty() && norm_pred == norm_gold {
        return LcrScoreResult {
            passed: true,
            tool_leak: false,
            abstained: false,
            score_kind: "exact".to_string(),
            reason: "exact_normalized_match".to_string(),
        };
    }

    // 2. Polarity (Yes/No and Increase/Decrease) — fail-closed!
    if let Some(gold_yn) = detect_leading_yes_no(gold_alt) {
        let pred_yn = detect_leading_yes_no(pred_head);
        let pred_low = normalize_alnum_spaces(pred_head);
        let matches_yn = match gold_yn {
            Polarity::Yes => pred_yn == Some(Polarity::Yes),
            Polarity::No => {
                pred_yn == Some(Polarity::No)
                    || (pred_yn != Some(Polarity::Yes)
                        && (pred_low.contains("does not apply")
                            || pred_low.contains("no alert")
                            || pred_low.contains("not triggered")))
            }
        };
        if !matches_yn {
            return LcrScoreResult {
                passed: false,
                tool_leak: false,
                abstained: false,
                score_kind: "polarity".to_string(),
                reason: "yes_no_polarity_mismatch".to_string(),
            };
        }
    }

    let gold_dir = detect_unambiguous_direction(gold_alt);
    let pred_dir = detect_unambiguous_direction(pred_head);
    if let Some(gd) = gold_dir {
        let pred_low = normalize_alnum_spaces(pred_head);
        let has_matching_dir = match gd {
            Direction::Increase => {
                pred_dir == Some(Direction::Increase)
                    || pred_low.contains("increase")
                    || pred_low.contains("increased")
                    || pred_low.contains("grew")
                    || pred_low.contains("higher")
                    || pred_low.contains("rose")
            }
            Direction::Decrease => {
                pred_dir == Some(Direction::Decrease)
                    || pred_low.contains("decrease")
                    || pred_low.contains("decreased")
                    || pred_low.contains("decline")
                    || pred_low.contains("declined")
                    || pred_low.contains("fell")
                    || pred_low.contains("dropped")
                    || pred_low.contains("lower")
            }
        };
        let explicitly_opposite = match gd {
            Direction::Increase => pred_dir == Some(Direction::Decrease),
            Direction::Decrease => pred_dir == Some(Direction::Increase),
        };
        if explicitly_opposite || !has_matching_dir {
            return LcrScoreResult {
                passed: false,
                tool_leak: false,
                abstained: false,
                score_kind: "polarity".to_string(),
                reason: "direction_polarity_mismatch".to_string(),
            };
        }
    }

    let pred_alnum = normalize_alnum_spaces(&strip_citation_tags(pred_head));

    // 3. Ranked list check (order-sensitive!)
    if let Some(ranked_items) = parse_ranked_list_items(gold_alt) {
        let mut last_pos: Option<usize> = None;
        for (idx, item) in ranked_items.iter().enumerate() {
            let Some(pos) = find_item_position(&pred_alnum, item) else {
                return LcrScoreResult {
                    passed: false,
                    tool_leak: false,
                    abstained: false,
                    score_kind: "ranked_list".to_string(),
                    reason: format!("ranked_list_missing_item_{}", idx + 1),
                };
            };
            if let Some(prev) = last_pos {
                if pos <= prev {
                    return LcrScoreResult {
                        passed: false,
                        tool_leak: false,
                        abstained: false,
                        score_kind: "ranked_list".to_string(),
                        reason: format!("ranked_list_order_mismatch_at_{}", idx + 1),
                    };
                }
            }
            last_pos = Some(pos);
        }
        return LcrScoreResult {
            passed: true,
            tool_leak: false,
            abstained: false,
            score_kind: "ranked_list".to_string(),
            reason: format!("ranked_list_exact_order_{}_items", ranked_items.len()),
        };
    }

    // 4. Period check (quarters, half-years, calendar dates)
    let gold_periods = extract_periods(gold_alt);
    if !gold_periods.is_empty() {
        let pred_periods = extract_periods(pred_head);
        for gp in &gold_periods {
            if !period_matches(gp, &pred_periods) {
                return LcrScoreResult {
                    passed: false,
                    tool_leak: false,
                    abstained: false,
                    score_kind: "period".to_string(),
                    reason: "period_mismatch".to_string(),
                };
            }
        }
    }

    // 5. Numeric check (strict tolerance, sign-aware, scale-aware, citation-stripped!)
    let gold_nums = extract_numbers(gold_alt);
    if !gold_nums.is_empty() {
        let pred_nums = extract_numbers(pred_head);
        let pred_has_dec = pred_dir == Some(Direction::Decrease)
            || pred_alnum.contains("decrease")
            || pred_alnum.contains("decreased")
            || pred_alnum.contains("decline")
            || pred_alnum.contains("declined")
            || pred_alnum.contains("negative");
        for g in &gold_nums {
            if !gold_number_matched(g, &pred_nums, pred_has_dec) {
                return LcrScoreResult {
                    passed: false,
                    tool_leak: false,
                    abstained: false,
                    score_kind: "numeric".to_string(),
                    reason: format!("numeric_mismatch_missing_{}", g.raw),
                };
            }
        }
    }

    // 6. Comma-separated multi-entity check
    if let Some(items) = split_entity_list(gold_alt) {
        for (idx, item) in items.iter().enumerate() {
            // Skip direction-only clause like "increase not decrease" (already verified above)
            let item_low = normalize_alnum_spaces(item);
            if item_low == "increase not decrease" || item_low == "decrease not increase" {
                continue;
            }
            if find_item_position(&pred_alnum, item).is_none() {
                return LcrScoreResult {
                    passed: false,
                    tool_leak: false,
                    abstained: false,
                    score_kind: "entity_set".to_string(),
                    reason: format!("entity_list_missing_item_{}", idx + 1),
                };
            }
        }
        return LcrScoreResult {
            passed: true,
            tool_leak: false,
            abstained: false,
            score_kind: "entity_set".to_string(),
            reason: format!("entity_set_exact_{}_items", items.len()),
        };
    }

    // 7. Content / entity token check (conservative!)
    let gold_tokens = extract_content_tokens(gold_alt);
    let pred_token_set: HashSet<&str> = pred_alnum.split_whitespace().collect();
    if !gold_tokens.is_empty() {
        let matched = gold_tokens
            .iter()
            .filter(|t| {
                pred_token_set.contains(t.as_str())
                    || (t.len() >= 4 && pred_alnum.contains(t.as_str()))
            })
            .count();
        let req_ratio = if gold_tokens.len() <= 4 { 1.0 } else { 0.85 };
        let got_ratio = matched as f64 / gold_tokens.len() as f64;
        if got_ratio + 1e-9 < req_ratio {
            return LcrScoreResult {
                passed: false,
                tool_leak: false,
                abstained: false,
                score_kind: "entity".to_string(),
                reason: format!("entity_token_coverage_{matched}_of_{}", gold_tokens.len()),
            };
        }
    } else if gold_nums.is_empty() && gold_periods.is_empty() && detect_leading_yes_no(gold_alt).is_none() {
        return LcrScoreResult {
            passed: false,
            tool_leak: false,
            abstained: false,
            score_kind: "mismatch".to_string(),
            reason: "unverifiable_gold_answer".to_string(),
        };
    }

    let kind = if !gold_nums.is_empty() && !gold_tokens.is_empty() {
        "numeric_entity"
    } else if !gold_nums.is_empty() {
        "numeric"
    } else if !gold_periods.is_empty() {
        "period"
    } else if detect_leading_yes_no(gold_alt).is_some() {
        "polarity"
    } else {
        "entity"
    };

    LcrScoreResult {
        passed: true,
        tool_leak: false,
        abstained: false,
        score_kind: kind.to_string(),
        reason: format!("exact_{kind}_match"),
    }
}

/// Conservative fail-closed deterministic equivalence scorer for AA-LCR predictions.
///
/// Guarantees:
/// - Any stray `<search>`, `<tool_call>`, `<calc>`, `<function=`, or closing tool tag
///   sets `tool_leak = true` and `passed = false` (NEVER passes!).
/// - Empty predictions, `NOT_ATTEMPTED` abstentions, and incomplete tool preambles NEVER pass.
/// - Exact numeric, polarity, period, ranked-list ordering, and multi-entity checks.
pub fn score_lcr_answer(prediction: &str, gold: &str, abstained: bool) -> LcrScoreResult {
    // 1. Explicit tool-leak gate (highest priority — fail closed!)
    if detect_tool_leak(prediction) {
        return LcrScoreResult {
            passed: false,
            tool_leak: true,
            abstained,
            score_kind: "tool_leak".to_string(),
            reason: "tool_leak_detected".to_string(),
        };
    }

    // 2. Empty / abstention / incomplete preamble gates
    let trimmed = prediction.trim();
    if trimmed.is_empty() {
        return LcrScoreResult {
            passed: false,
            tool_leak: false,
            abstained,
            score_kind: "empty".to_string(),
            reason: "empty_prediction".to_string(),
        };
    }
    let gold_has_not_attempted = gold.to_ascii_uppercase().contains("NOT_ATTEMPTED");
    if abstained
        || (!gold_has_not_attempted && trimmed.to_ascii_uppercase().contains("NOT_ATTEMPTED"))
    {
        return LcrScoreResult {
            passed: false,
            tool_leak: false,
            abstained: true,
            score_kind: "abstained".to_string(),
            reason: "abstained_not_attempted".to_string(),
        };
    }
    if is_incomplete_tool_preamble(trimmed) {
        return LcrScoreResult {
            passed: false,
            tool_leak: false,
            abstained: false,
            score_kind: "incomplete_preamble".to_string(),
            reason: "incomplete_tool_preamble".to_string(),
        };
    }

    let pred_head = extract_answer_head(trimmed);
    let alternatives = expand_gold_alternatives(gold);
    let mut last_res = LcrScoreResult {
        passed: false,
        tool_leak: false,
        abstained: false,
        score_kind: "mismatch".to_string(),
        reason: "no_matching_alternative".to_string(),
    };
    for alt in &alternatives {
        let res = score_single_gold_alternative(&pred_head, alt);
        if res.passed {
            return res;
        }
        last_res = res;
    }
    last_res
}

// ---------------------------------------------------------------------------
// Summary Aggregation & CLI Runner
// ---------------------------------------------------------------------------

/// Build aggregate AA-LCR summary receipt with Wilson 95% CI, per-category breakdown,
/// tool-leak & abstention counts, indexing/retrieval coverage metrics, paired baseline
/// comparison, and deterministic SHA-256 receipt.
#[allow(clippy::too_many_arguments)]
pub fn summarize_lcr_records(
    records: &[LcrBenchRecord],
    data_dir: &Path,
    dataset_csv_path: &Path,
    dataset_sha256: String,
    model: &str,
    base_url: &str,
    dry_run: bool,
    resumed_questions: usize,
    newly_evaluated: usize,
    doc_dirs_verified: usize,
    baseline_comparison: Option<PairedComparison>,
    results_jsonl_sha256: Option<String>,
) -> Result<LcrBenchSummary> {
    let total = records.len();
    let passed = records.iter().filter(|r| r.passed).count();
    let overall_wilson_95 = wilson_ci(passed, total, Z_95);

    let mut cat_buckets: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut tool_leak_count = 0usize;
    let mut abstention_count = 0usize;
    let mut error_count = 0usize;
    let mut total_docs_indexed = 0usize;
    let mut total_docs_dropped = 0usize;
    let mut total_chars_indexed = 0usize;
    let mut total_chunks_indexed = 0usize;
    let mut total_tables_indexed = 0usize;
    let mut total_index_ms = 0.0f64;
    let mut max_index_ms = 0.0f64;
    let mut total_retrieve_ms = 0.0f64;
    let mut prompt_tokens = 0u64;
    let mut completion_tokens = 0u64;
    let mut reasoning_tokens = 0u64;
    let mut total_tokens = 0u64;
    let mut total_api_calls = 0usize;
    let mut total_wall_ms = 0u64;

    for r in records {
        let cat = if r.document_category.trim().is_empty() {
            "unknown".to_string()
        } else {
            r.document_category.clone()
        };
        let entry = cat_buckets.entry(cat).or_insert((0, 0));
        entry.1 += 1;
        if r.passed {
            entry.0 += 1;
        }
        if r.tool_leak {
            tool_leak_count += 1;
        }
        if r.abstained {
            abstention_count += 1;
        }
        if r.error.is_some() {
            error_count += 1;
        }
        total_docs_indexed += r.docs_indexed;
        total_docs_dropped += r.docs_dropped;
        total_chars_indexed += r.total_chars;
        total_chunks_indexed += r.total_chunks;
        total_tables_indexed += r.total_tables;
        total_index_ms += r.index_ms;
        if r.index_ms > max_index_ms {
            max_index_ms = r.index_ms;
        }
        total_retrieve_ms += r.retrieve_ms;
        prompt_tokens += r.prompt_tokens;
        completion_tokens += r.completion_tokens;
        reasoning_tokens += r.reasoning_tokens;
        total_tokens += r.total_tokens;
        total_api_calls += r.api_calls;
        total_wall_ms += r.wall_ms;
    }

    let by_category: Vec<CategorySummary> = cat_buckets
        .into_iter()
        .map(|(cat, (p, t))| CategorySummary {
            document_category: cat,
            passed: p,
            total: t,
            wilson_95: wilson_ci(p, t, Z_95),
        })
        .collect();

    let denom = total.max(1) as f64;
    let zero_truncation_verified = total > 0
        && total_docs_dropped == 0
        && records.iter().all(|r| r.docs_indexed > 0 && r.docs_dropped == 0);

    let mut summary = LcrBenchSummary {
        schema: "hanzo.gen.bench.lcr.v1".to_string(),
        data_dir: data_dir.display().to_string(),
        dataset_csv_path: dataset_csv_path.display().to_string(),
        dataset_sha256,
        model: model.to_string(),
        base_url: base_url.to_string(),
        dry_run,
        total_questions: total,
        resumed_questions,
        newly_evaluated,
        passed,
        overall_wilson_95,
        by_category,
        tool_leak_count,
        abstention_count,
        error_count,
        doc_dirs_verified,
        zero_truncation_verified,
        total_docs_indexed,
        total_docs_dropped,
        total_chars_indexed,
        total_chunks_indexed,
        total_tables_indexed,
        total_index_ms: (total_index_ms * 1000.0).round() / 1000.0,
        avg_index_ms: ((total_index_ms / denom) * 1000.0).round() / 1000.0,
        max_index_ms: (max_index_ms * 1000.0).round() / 1000.0,
        total_retrieve_ms: (total_retrieve_ms * 1000.0).round() / 1000.0,
        avg_retrieve_ms: ((total_retrieve_ms / denom) * 1000.0).round() / 1000.0,
        prompt_tokens,
        completion_tokens,
        reasoning_tokens,
        total_tokens,
        total_api_calls,
        total_wall_ms,
        baseline_comparison,
        results_jsonl_sha256,
        summary_sha256: String::new(),
    };

    let digest_input = serde_json::to_vec(&summary)?;
    summary.summary_sha256 = sha256_hex(&digest_input);
    Ok(summary)
}

/// Execute `gen bench lcr`.
pub async fn run_lcr_bench_cli(args: &LcrBenchArgs) -> Result<()> {
    let csv_path = resolve_lcr_csv_path(&args.data_dir)?;
    let dataset_sha256 = sha256_file(&csv_path)?;
    let mut questions = load_lcr_dataset(&csv_path)?;

    if let Some(raw_qids) = &args.qids {
        let wanted = parse_qids_filter(raw_qids);
        if !wanted.is_empty() {
            questions
                .retain(|q| wanted.contains(&q.task_id) || wanted.contains(&q.question_id));
        }
    }
    if args.limit > 0 {
        questions.truncate(args.limit);
    }

    // Verify ALL selected document directories exist upfront before running any item.
    let mut resolved_dirs: Vec<PathBuf> = Vec::with_capacity(questions.len());
    for q in &questions {
        let dir = resolve_doc_set_dir(&args.data_dir, &q.document_category, &q.document_set_id)
            .with_context(|| format!("verifying document bundle for {}", q.task_id))?;
        resolved_dirs.push(dir);
    }
    let doc_dirs_verified = resolved_dirs.len();

    if let Some(parent) = args.out_jsonl.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    // Load resumed records from `--resume-jsonl` if provided.
    let (mut all_records, mut completed_ids) = if let Some(resume_path) = &args.resume_jsonl {
        load_existing_lcr_records(resume_path)?
    } else {
        (Vec::new(), HashSet::new())
    };
    let resumed_count = all_records.len();

    // Open output JSONL (append if resuming in-place, otherwise seed with resumed records).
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
    let total_selected = questions.len();

    for (q, doc_dir) in questions.iter().zip(resolved_dirs.iter()) {
        if completed_ids.contains(&q.task_id) || completed_ids.contains(&q.question_id) {
            continue;
        }

        let t0 = Instant::now();
        let doc_cli = DocSolveCli {
            docs: vec![doc_dir.clone()],
            question: Some(q.question.clone()),
            question_file: None,
            base_url: args.base_url.clone(),
            model: args.model.clone(),
            api_key: args.api_key.clone(),
            effort: args.effort,
            max_tokens: args.max_tokens,
            timeout_secs: args.timeout_secs,
            top_k: args.top_k,
            context_chars: args.context_chars,
            max_search_rounds: args.max_search_rounds,
            offline_retrieve_only: args.dry_run,
            strict_abstain: false,
            calc: Vec::new(),
            output: None,
            report_json: None,
            json: false,
        };

        let report = run_doc_solve(&doc_cli)
            .await
            .with_context(|| format!("running in-process doc_solve for {}", q.task_id))?;

        let wall_ms = t0.elapsed().as_millis() as u64;
        let total_tokens = report
            .prompt_tokens
            .saturating_add(report.completion_tokens);

        let rec = if args.dry_run {
            let dry_summary = format!(
                "[dry-run] docs={} dropped={} chars={} chunks={} tables={} citations={} verdict={}",
                report.docs_indexed,
                report.docs_dropped,
                report.total_chars,
                report.total_chunks,
                report.total_tables,
                report.citations.len(),
                report.verdict
            );
            LcrBenchRecord {
                id: q.task_id.clone(),
                task_id: q.task_id.clone(),
                question_id: q.question_id.clone(),
                document_category: q.document_category.clone(),
                document_set_id: q.document_set_id.clone(),
                passed: false,
                tool_leak: false,
                abstained: report.abstained,
                verdict: report.verdict,
                score_kind: "dry_run".to_string(),
                score_reason: "dry_run_offline_indexed".to_string(),
                question: q.question.clone(),
                gold_answer: q.gold_answer.clone(),
                prediction: dry_summary,
                prompt_tokens: 0,
                completion_tokens: 0,
                reasoning_tokens: 0,
                total_tokens: 0,
                api_calls: report.api_calls,
                wall_ms,
                index_ms: report.index_ms,
                retrieve_ms: report.retrieve_ms,
                llm_ms: 0,
                docs_indexed: report.docs_indexed,
                docs_dropped: report.docs_dropped,
                total_chars: report.total_chars,
                total_chunks: report.total_chunks,
                total_tables: report.total_tables,
                dataset_input_tokens: q.dataset_input_tokens,
                citations_count: report.citations.len(),
                table_hits_count: report.table_hits.len(),
                carveouts_count: report.carveout_citations.len(),
                calc_count: report.calc_results.len(),
                dry_run: true,
                error: report.error,
            }
        } else {
            let score = score_lcr_answer(&report.answer, &q.gold_answer, report.abstained);
            LcrBenchRecord {
                id: q.task_id.clone(),
                task_id: q.task_id.clone(),
                question_id: q.question_id.clone(),
                document_category: q.document_category.clone(),
                document_set_id: q.document_set_id.clone(),
                passed: score.passed,
                tool_leak: score.tool_leak,
                abstained: score.abstained,
                verdict: report.verdict,
                score_kind: score.score_kind,
                score_reason: score.reason,
                question: q.question.clone(),
                gold_answer: q.gold_answer.clone(),
                prediction: report.answer,
                prompt_tokens: report.prompt_tokens,
                completion_tokens: report.completion_tokens,
                reasoning_tokens: report.reasoning_tokens,
                total_tokens,
                api_calls: report.api_calls,
                wall_ms,
                index_ms: report.index_ms,
                retrieve_ms: report.retrieve_ms,
                llm_ms: report.llm_ms,
                docs_indexed: report.docs_indexed,
                docs_dropped: report.docs_dropped,
                total_chars: report.total_chars,
                total_chunks: report.total_chunks,
                total_tables: report.total_tables,
                dataset_input_tokens: q.dataset_input_tokens,
                citations_count: report.citations.len(),
                table_hits_count: report.table_hits.len(),
                carveouts_count: report.carveout_citations.len(),
                calc_count: report.calc_results.len(),
                dry_run: false,
                error: report.error,
            }
        };

        writeln!(out_file, "{}", serde_json::to_string(&rec)?)?;
        out_file.flush()?;
        completed_ids.insert(rec.task_id.clone());
        all_records.push(rec.clone());
        newly_evaluated += 1;

        if !args.dry_run {
            let done = all_records.len();
            let ok = all_records.iter().filter(|r| r.passed).count();
            let leaks = all_records.iter().filter(|r| r.tool_leak).count();
            let abst = all_records.iter().filter(|r| r.abstained).count();
            eprintln!(
                "  [gen bench lcr {:3}/{:3}] {:10} ({:24}) pass={} leak={} abst={} docs={} idx={:.1}ms ret={:.1}ms tok={}/{} wall={:.1}s | running={}/{} ({:.1}%, leaks={} abst={}) | {}",
                done,
                total_selected,
                rec.task_id,
                rec.document_category,
                u8::from(rec.passed),
                u8::from(rec.tool_leak),
                u8::from(rec.abstained),
                rec.docs_indexed,
                rec.index_ms,
                rec.retrieve_ms,
                rec.prompt_tokens,
                rec.completion_tokens,
                rec.wall_ms as f64 / 1000.0,
                ok,
                done,
                100.0 * ok as f64 / done.max(1) as f64,
                leaks,
                abst,
                rec.score_reason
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

    let summary = summarize_lcr_records(
        &all_records,
        &args.data_dir,
        &csv_path,
        dataset_sha256,
        &args.model,
        &args.base_url,
        args.dry_run,
        resumed_count,
        newly_evaluated,
        doc_dirs_verified,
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

    if args.dry_run {
        eprintln!(
            "bench lcr (dry-run) | parsed={}/{} dirs_verified={} docs_indexed={} docs_dropped={} zero_trunc={} chars={} chunks={} tables={} | index_ms: total={:.1}ms avg={:.2}ms max={:.2}ms | retrieve_ms: total={:.1}ms avg={:.2}ms | api_calls={}",
            summary.total_questions,
            total_selected,
            summary.doc_dirs_verified,
            summary.total_docs_indexed,
            summary.total_docs_dropped,
            summary.zero_truncation_verified,
            summary.total_chars_indexed,
            summary.total_chunks_indexed,
            summary.total_tables_indexed,
            summary.total_index_ms,
            summary.avg_index_ms,
            summary.max_index_ms,
            summary.total_retrieve_ms,
            summary.avg_retrieve_ms,
            summary.total_api_calls,
        );
    }

    if args.json {
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else {
        println!(
            "bench lcr ({}) | {}/{} ({:.1}%, 95% CI [{:.1}%, {:.1}%]) | leaks={} abst={} | tokens={}",
            if summary.dry_run { "dry-run" } else { "live" },
            summary.passed,
            summary.total_questions,
            summary.overall_wilson_95.rate * 100.0,
            summary.overall_wilson_95.lower * 100.0,
            summary.overall_wilson_95.upper * 100.0,
            summary.tool_leak_count,
            summary.abstention_count,
            summary.total_tokens,
        );
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Unit & Async Tests (`bench_suite::lcr::tests`)
// ---------------------------------------------------------------------------

#[cfg(test)]
pub mod tests {
    use super::*;

    #[test]
    fn rfc4180_csv_handles_quoted_commas_escaped_quotes_newlines_and_bom() {
        let csv = concat!(
            "\u{feff},document_category,document_set_id,question_id,question,answer,data_source_filenames,data_source_urls,input_tokens\r\n",
            "0,Academia,ac_markets,1,\"Identify and rank, with \"\"quotes\"\" and\nembedded newline.\",\"1. Airline Industry (12)\\n2. Accommodation Industry (4)\",a.txt;b.txt,https://example.com,94494\r\n",
            "1,Legal,legal_eu_ai,80,\"Does EU AI Act apply?\",\"No. The AI Act does not apply to public authorities in non-EU countries.\",ai.txt,,12345\n"
        );
        let rows = parse_csv_rfc4180(csv).expect("valid RFC-4180 CSV");
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0][0], "");
        assert_eq!(rows[0][1], "document_category");
        assert_eq!(rows[1][3], "1");
        assert_eq!(
            rows[1][4],
            "Identify and rank, with \"quotes\" and\nembedded newline."
        );
        assert_eq!(rows[2][3], "80");
        assert_eq!(rows[2][8], "12345");

        // Unterminated quote must fail closed.
        let bad = "a,b\n1,\"unterminated";
        assert!(parse_csv_rfc4180(bad).is_err());
    }

    #[test]
    fn resume_deduplication_skips_completed_and_normalizes_ids() {
        let dir = tempfile::tempdir().unwrap();
        let resume_path = dir.path().join("resume.jsonl");
        let lines = [
            serde_json::json!({
                "task_id": "aa_lcr_18",
                "question_id": 18,
                "document_category": "Company_Documents",
                "passed": true,
                "wall_ms": 100
            })
            .to_string(),
            // Duplicate task_id should be ignored on load
            serde_json::json!({
                "id": "aa_lcr_18",
                "task_id": "aa_lcr_18",
                "question_id": "18",
                "document_category": "Company_Documents",
                "passed": false,
                "wall_ms": 999
            })
            .to_string(),
            // Legacy record with only `id` and integer `question_id`
            serde_json::json!({
                "id": "aa_lcr_22",
                "question_id": 22,
                "document_category": "Company_Documents",
                "passed": true,
                "wall_ms": 200
            })
            .to_string(),
        ];
        std::fs::write(&resume_path, lines.join("\n")).unwrap();

        let (records, seen) = load_existing_lcr_records(&resume_path).unwrap();
        assert_eq!(records.len(), 2);
        assert!(seen.contains("aa_lcr_18"));
        assert!(seen.contains("aa_lcr_22"));
        assert!(records[0].passed, "first record should win on duplicate");
        assert_eq!(records[0].id, "aa_lcr_18");
        assert_eq!(records[1].task_id, "aa_lcr_22");
        assert_eq!(records[1].question_id, "22");
    }

    #[test]
    fn tool_leak_fail_closed_never_passes_even_with_correct_answer() {
        let leaks = [
            "<search>equinix headcount</search>\n**Answer: $5,000**",
            "**Answer: $5,000** <calc>944000000/12348</calc>",
            "<scan_docs>133BXF</scan_docs> 5000",
            "5000 SCAN_DOCS(\"133BXF\")",
            "5000 CALC(944 - 936)",
            "SEARCH(\"revenue\") 5000",
            "<tool_call>{\"name\":\"search\"}</tool_call> 5000",
            "<function=lookup>5000</function>",
            "5000 </search>",
            "5000 </scan_docs>",
        ];
        for pred in leaks {
            let res = score_lcr_answer(pred, "5000", false);
            assert!(res.tool_leak, "must flag tool_leak for: {pred}");
            assert!(!res.passed, "tool leak must NEVER pass: {pred}");
            assert_eq!(res.score_kind, "tool_leak");
        }
    }

    #[test]
    fn conservative_equivalence_scoring_handles_numeric_polarity_ranked_and_entities() {
        // Numeric + currency + comma + grounding citation isolation
        let ok_num = score_lcr_answer(
            "**Answer:** Q1 2023 exceeds Q3 2023 by approximately $5,000.\n\n**Grounding:**\n- [03_Equinix | p.1 | L52-56]",
            "5000",
            false,
        );
        assert!(ok_num.passed && !ok_num.tool_leak);

        // Citation line number L5000 must NOT falsely match gold 5000!
        let fake_cite = score_lcr_answer(
            "**Answer:** $4,200 [03_Equinix | p.1 | L5000-5005]",
            "5000",
            false,
        );
        assert!(!fake_cite.passed, "citation line number must not match gold");

        // Scale equivalence ($16.4 million == $16,400,000) and strict percent matching
        assert!(score_lcr_answer("The total funding was $16.4 million.", "$16,400,000", false).passed);
        assert!(!score_lcr_answer("The total funding was $16.4 billion.", "$16,400,000", false).passed);
        assert!(score_lcr_answer("The share was 10 percent.", "10%", false).passed);
        assert!(!score_lcr_answer("There were 10 analysts on the call.", "10%", false).passed);

        // Rounding editorial note in gold ("1948 (round up from 1947.4)")
        assert!(score_lcr_answer("**Answer: 1,948 customers**", "1948 (round up from 1947.4)", false).passed);
        assert!(!score_lcr_answer("**Answer: 1,947 customers**", "1948 (round up from 1947.4)", false).passed);

        // Polarity: Yes/No & increase/decrease fail-closed
        assert!(score_lcr_answer("No. The EU AI Act does not apply to non-EU public authorities.", "No. The AI Act does not apply to public authorities in non-EU countries.", false).passed);
        assert!(!score_lcr_answer("Yes, the EU AI Act applies to public authorities in non-EU countries.", "No. The AI Act does not apply to public authorities in non-EU countries.", false).passed);
        assert!(score_lcr_answer("Total revenue increased by 8.57%.", "8.57%, increase not decrease", false).passed);
        assert!(!score_lcr_answer("Total revenue decreased by 8.57%.", "8.57%, increase not decrease", false).passed);

        // Ranked list: correct order passes, reversed order fails!
        let gold_rank = "1. Airline Industry (12)\\n2. Accommodation Industry (4)";
        assert!(score_lcr_answer("1. Airline Industry (12)\n2. Accommodation Industry (4)", gold_rank, false).passed);
        assert!(!score_lcr_answer("1. Accommodation Industry (4)\n2. Airline Industry (12)", gold_rank, false).passed);

        // Multi-entity list: all entities required
        assert!(score_lcr_answer("**Answer:** Melbourne — 2 data centers; Sydney — 4 data centers.", "Melbourne - 2, Sydney - 4", false).passed);
        assert!(!score_lcr_answer("**Answer:** Melbourne — 2 data centers.", "Melbourne - 2, Sydney - 4", false).passed);

        // Explicit gold alternative ("6.2 (Q3 2023) or 6.4 (Q2 2023) - both are correct...")
        let gold_alt = "6.2 (Q3 2023) or 6.4 (Q2 2023) - both are correct and one or both is a correct answer";
        assert!(score_lcr_answer("The ratio was 6.4 in Q2 2023.", gold_alt, false).passed);
        assert!(!score_lcr_answer("The ratio was 7.1 in Q1 2023.", gold_alt, false).passed);

        // Abstention never passes
        let abst = score_lcr_answer("NOT_ATTEMPTED: missing data", "5000", true);
        assert!(abst.abstained && !abst.passed);
    }

    #[tokio::test]
    async fn dry_run_validates_csv_doc_dirs_offline_indexing_and_resume() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("aa_lcr_data");
        let doc_dir_1 = data_dir.join("extracted/lcr/Academia/ac_demo");
        let doc_dir_2 = data_dir.join("extracted/lcr/Legal/leg_demo");
        std::fs::create_dir_all(&doc_dir_1).unwrap();
        std::fs::create_dir_all(&doc_dir_2).unwrap();

        std::fs::write(
            doc_dir_1.join("paper1.txt"),
            "Empirical Study of Prompt Hacking.\nAirline Industry had 12 infringements.\nAccommodation Industry had 4 infringements.\n",
        )
        .unwrap();
        std::fs::write(
            doc_dir_2.join("eu_ai_act.txt"),
            "Article 2(4): This Regulation shall not apply to public authorities in a third country.\n",
        )
        .unwrap();

        let csv_content = concat!(
            ",document_category,document_set_id,question_id,question,answer,data_source_filenames,data_source_urls,input_tokens\n",
            "0,Academia,ac_demo,1,\"Rank the industries by infringements.\",\"1. Airline Industry (12)\\n2. Accommodation Industry (4)\",paper1.txt,,120\n",
            "1,Legal,leg_demo,80,\"Does the regulation apply to third-country public authorities?\",\"No. It does not apply.\",eu_ai_act.txt,,95\n"
        );
        std::fs::write(data_dir.join("AA-LCR_Dataset.csv"), csv_content).unwrap();

        let out_jsonl = dir.path().join("dry_out.jsonl");
        let summary_json = dir.path().join("dry_summary.json");
        let baseline_jsonl = dir.path().join("baseline.jsonl");
        std::fs::write(
            &baseline_jsonl,
            concat!(
                "{\"task_id\":\"aa_lcr_1\",\"question_id\":1,\"passed\":false,\"wall_ms\":100,\"total_tokens\":500}\n",
                "{\"task_id\":\"aa_lcr_80\",\"question_id\":80,\"passed\":true,\"wall_ms\":120,\"total_tokens\":600}\n"
            ),
        )
        .unwrap();

        let args = LcrBenchArgs {
            data_dir: data_dir.clone(),
            out_jsonl: out_jsonl.clone(),
            resume_jsonl: None,
            summary_json: Some(summary_json.clone()),
            baseline_jsonl: Some(baseline_jsonl.clone()),
            qids: None,
            limit: 0,
            dry_run: true,
            base_url: "http://127.0.0.1:36900".to_string(),
            model: "default".to_string(),
            api_key: String::new(),
            effort: DocSolveEffort::Medium,
            max_tokens: 4096,
            timeout_secs: 600,
            context_chars: 120_000,
            top_k: 36,
            max_search_rounds: 2,
            json: false,
        };

        run_lcr_bench_cli(&args).await.expect("dry-run succeeds");

        let sum_str = std::fs::read_to_string(&summary_json).unwrap();
        let sum: LcrBenchSummary = serde_json::from_str(&sum_str).unwrap();
        assert!(sum.dry_run);
        assert_eq!(sum.total_questions, 2);
        assert_eq!(sum.newly_evaluated, 2);
        assert_eq!(sum.doc_dirs_verified, 2);
        assert_eq!(sum.total_api_calls, 0);
        assert_eq!(sum.total_docs_indexed, 2);
        assert_eq!(sum.total_docs_dropped, 0);
        assert!(sum.zero_truncation_verified);
        assert_eq!(sum.summary_sha256.len(), 64);
        assert!(sum.results_jsonl_sha256.as_ref().is_some_and(|s| s.len() == 64));
        let cmp = sum.baseline_comparison.expect("paired baseline comparison");
        assert_eq!(cmp.shared_tasks, 2);

        // Verify resuming in-place skips all 2 already-completed questions (0 newly evaluated).
        let mut resume_args = args.clone();
        resume_args.resume_jsonl = Some(out_jsonl.clone());
        run_lcr_bench_cli(&resume_args)
            .await
            .expect("resume succeeds");
        let sum2: LcrBenchSummary =
            serde_json::from_str(&std::fs::read_to_string(&summary_json).unwrap()).unwrap();
        assert_eq!(sum2.resumed_questions, 2);
        assert_eq!(sum2.newly_evaluated, 0);
        assert_eq!(sum2.total_questions, 2);
    }
}
