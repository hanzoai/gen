//! Pure-Rust RLVR rollout exporter (`gen bench export-rlvr`).
//!
//! Converts results JSONL (and optional multi-turn `<task_id>.trace.json` files)
//! produced by `gen bench {tb,automation,omniscience,code,ifbench,qa}` directly
//! into `zen7-qat grpo-rlvr --rollouts` JSONL (`messages`, `reward`, `group_id`,
//! `task_id`, `source`):
//! - Multi-turn expansion: expands each trace with `K` assistant turns into `K`
//!   per-turn decision rows `(messages[..=turn_k], reward, group_id)` so
//!   `zen7-qat grpo-rlvr` (which unmasks the final assistant turn) trains every
//!   agentic tool-use decision cleanly.
//! - SHA-256 eval decontamination (`--decontaminate-eval`): hashes normalized
//!   prompts from eval CSV/JSONL files and drops colliding training rows,
//!   reporting exact dropped counts.
//! - Fail-closed privacy guard (`validate_privacy_text`): blocks any output row
//!   containing street addresses, suite/unit numbers, postal/ZIP codes, or
//!   prohibited executive titles (`Co-CEO`) before writing `--out`.

use std::collections::{BTreeMap, HashSet};
use std::path::{Component, Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::Args;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::bench_suite::{sha256_file, sha256_hex};

/// CLI arguments for `gen bench export-rlvr`.
#[derive(Args, Debug, Clone)]
pub struct ExportRlvrArgs {
    /// Input results JSONL from `gen bench {tb,automation,omniscience,code,ifbench,qa}`
    #[arg(long)]
    pub results: PathBuf,
    /// Optional directory containing `<task_id>.trace.json` multi-turn traces
    #[arg(long)]
    pub trace_dir: Option<PathBuf>,
    /// Output JSONL path matching `zen7-qat grpo-rlvr --rollouts` schema
    #[arg(long)]
    pub out: PathBuf,
    /// Eval CSV/JSONL files whose normalized prompts are SHA-256 hashed for decontamination (repeatable)
    #[arg(long = "decontaminate-eval")]
    pub decontaminate_eval: Vec<PathBuf>,
    /// Reward assigned to passed / correct rollouts
    #[arg(long, default_value_t = 1.0)]
    pub reward_correct: f32,
    /// Reward assigned to calibrated abstentions (e.g. Omniscience abstain)
    #[arg(long, default_value_t = 0.25)]
    pub reward_abstain: f32,
    /// Reward assigned to wrong / failed rollouts
    #[arg(long, default_value_t = -1.0)]
    pub reward_wrong: f32,
    /// Optional source label override (auto-detected per row when omitted)
    #[arg(long)]
    pub source: Option<String>,
    /// Emit machine-readable JSON summary to stdout
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub json: bool,
}

/// Chat message matching `zen7-qat`'s `SftChatMessage` (`role`, `content`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RlvrChatMessage {
    pub role: String,
    pub content: String,
}

/// Exported RLVR training row matching `zen7-qat grpo-rlvr --rollouts`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RlvrExportRow {
    pub messages: Vec<RlvrChatMessage>,
    pub reward: f32,
    pub group_id: String,
    pub task_id: String,
    pub source: String,
}

/// Machine-readable summary emitted by `gen bench export-rlvr`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportRlvrSummary {
    pub schema: String,
    pub input_rows: usize,
    pub exported_rows: usize,
    pub exported_tasks: usize,
    pub multi_turn_expanded_rows: usize,
    pub dropped_decontaminated: usize,
    pub dropped_decontaminated_tasks: usize,
    pub eval_hashes_loaded: usize,
    pub skipped_dry_run: usize,
    pub skipped_no_messages: usize,
    pub counts_by_source: BTreeMap<String, usize>,
    pub counts_by_reward_tier: BTreeMap<String, usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_jsonl_sha256: Option<String>,
}

/// Normalize prompt text for deterministic SHA-256 decontamination:
/// lowercase Unicode + collapse all whitespace runs to single ASCII spaces + trim.
pub fn normalize_for_decontam(text: &str) -> String {
    text.split_whitespace()
        .map(str::to_lowercase)
        .collect::<Vec<_>>()
        .join(" ")
}

/// SHA-256 digest of a normalized prompt string (returns `None` for empty strings).
pub fn normalized_prompt_sha256(text: &str) -> Option<String> {
    let norm = normalize_for_decontam(text);
    if norm.is_empty() {
        None
    } else {
        Some(sha256_hex(norm.as_bytes()))
    }
}

/// Fail-closed privacy & corporate compliance guard for tool execution stdout/stderr.
///
/// Enforces full `Co-CEO`, suite/unit, postal/ZIP, and street-address protections while
/// excluding Terminal-Bench compiler/build stdout false-positives such as
/// `"2 errors while building"` or `"14 seconds building"`.
pub fn validate_privacy_text_for_role(role: &str, text: &str) -> Result<()> {
    let is_tool = role.trim().eq_ignore_ascii_case("tool");
    validate_privacy_text_impl(text, is_tool)
}

/// Fail-closed privacy & corporate compliance guard matching `zen7-qat::validate_privacy_text`.
///
/// Rejects:
/// - Street addresses (e.g. `123 Main Street`, `1 Ferry Building`, `1828 Golden Gate Ave`)
/// - Suite/unit numbers (e.g. `Suite 201`, `Ste. #4B`)
/// - Postal/ZIP codes (5+4 ZIPs or context-anchored 5-digit ZIPs like `CA 94111`, `ZIP 94105`)
/// - Prohibited executive title (`Co-CEO` / `co_ceo` / `co ceo`)
pub fn validate_privacy_text(text: &str) -> Result<()> {
    validate_privacy_text_impl(text, false)
}

fn validate_privacy_text_impl(text: &str, allow_tool_build_phrases: bool) -> Result<()> {
    let lower = text.to_ascii_lowercase();
    let bytes = lower.as_bytes();

    // 1. Forbidden executive title: `\bco[-_\s]?ceo\b`
    if contains_co_ceo(&lower) {
        bail!("FAIL-CLOSED privacy guard triggered: forbidden executive title detected");
    }

    // 2. Suite / unit number: `\b(?:suite|ste\.?)\s*#?\s*\d+[a-z]?\b`
    if contains_suite_number(&lower) {
        bail!("FAIL-CLOSED privacy guard triggered: suite/unit number detected");
    }

    // 3. Postal / ZIP code: `\b\d{5}-\d{4}\b` or context-anchored `\b\d{5}\b`
    if contains_postal_zip(&lower, bytes) {
        bail!("FAIL-CLOSED privacy guard triggered: postal/ZIP code detected");
    }

    // 4. Street address: `\b\d{1,5}\s+[a-z0-9.\s]{2,40}\b(ave|avenue|street|blvd|boulevard|road|drive|lane|building|bldg|pkwy|parkway|plaza)\b`
    if contains_street_address(&lower, bytes, allow_tool_build_phrases) {
        bail!("FAIL-CLOSED privacy guard triggered: street address detected");
    }

    Ok(())
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn word_boundary_before(bytes: &[u8], idx: usize) -> bool {
    idx == 0 || !is_word_byte(bytes[idx - 1])
}

fn word_boundary_after(bytes: &[u8], end: usize) -> bool {
    end >= bytes.len() || !is_word_byte(bytes[end])
}

fn contains_co_ceo(lower: &str) -> bool {
    let bytes = lower.as_bytes();
    let mut i = 0;
    while i + 5 <= bytes.len() {
        if &bytes[i..i + 2] == b"co" && word_boundary_before(bytes, i) {
            let mut j = i + 2;
            if j < bytes.len() && matches!(bytes[j], b'-' | b'_' | b' ' | b'\t') {
                j += 1;
            }
            if j + 3 <= bytes.len()
                && &bytes[j..j + 3] == b"ceo"
                && word_boundary_after(bytes, j + 3)
            {
                return true;
            }
        }
        i += 1;
    }
    false
}

fn contains_suite_number(lower: &str) -> bool {
    let bytes = lower.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let kw_len = if bytes[i..].starts_with(b"suite") {
            5
        } else if bytes[i..].starts_with(b"ste") {
            3
        } else {
            i += 1;
            continue;
        };
        if !word_boundary_before(bytes, i) {
            i += 1;
            continue;
        }
        let mut j = i + kw_len;
        if kw_len == 3 && j < bytes.len() && bytes[j] == b'.' {
            j += 1;
        } else if j < bytes.len() && is_word_byte(bytes[j]) {
            i += 1;
            continue;
        }
        let ws_start = j;
        while j < bytes.len() && bytes[j].is_ascii_whitespace() {
            j += 1;
        }
        let had_sep = j > ws_start || (kw_len == 3 && j > i + 3);
        if j < bytes.len() && bytes[j] == b'#' {
            j += 1;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
        } else if !had_sep {
            i += 1;
            continue;
        }
        let digit_start = j;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
        }
        if j > digit_start {
            if j < bytes.len() && bytes[j].is_ascii_alphabetic() {
                j += 1;
            }
            if word_boundary_after(bytes, j) {
                return true;
            }
        }
        i += 1;
    }
    false
}

fn contains_postal_zip(lower: &str, bytes: &[u8]) -> bool {
    // 5+4 ZIP anywhere: `\b\d{5}-\d{4}\b`
    let mut i = 0;
    while i + 10 <= bytes.len() {
        if word_boundary_before(bytes, i)
            && bytes[i..i + 5].iter().all(u8::is_ascii_digit)
            && bytes[i + 5] == b'-'
            && bytes[i + 6..i + 10].iter().all(u8::is_ascii_digit)
            && word_boundary_after(bytes, i + 10)
        {
            return true;
        }
        i += 1;
    }

    // Context-anchored 5-digit ZIP within 24 bytes (excluding `.`, `\n`, `"`).
    const ANCHORS: &[&str] = &[
        "san francisco",
        "california",
        "postal code",
        "zip code",
        "postal",
        "zip",
        "ca",
        "sf",
    ];
    for &anchor in ANCHORS {
        let ab = anchor.as_bytes();
        let mut pos = 0;
        while let Some(rel) = lower[pos..].find(anchor) {
            let start = pos + rel;
            let end = start + ab.len();
            pos = start + 1;
            if !word_boundary_before(bytes, start) || !word_boundary_after(bytes, end) {
                continue;
            }
            let scan_limit = (end + 24).min(bytes.len());
            let mut k = end;
            while k + 5 <= bytes.len() && k <= scan_limit {
                if matches!(bytes[k], b'.' | b'\n' | b'"') {
                    break;
                }
                if word_boundary_before(bytes, k)
                    && bytes[k..k + 5].iter().all(u8::is_ascii_digit)
                    && word_boundary_after(bytes, k + 5)
                {
                    return true;
                }
                k += 1;
            }
        }
    }
    false
}

fn is_tool_build_false_positive(middle_words: &str) -> bool {
    const BUILD_WORDS: &[&str] = &[
        "while",
        "error",
        "errors",
        "warning",
        "warnings",
        "second",
        "seconds",
        "sec",
        "secs",
        "ms",
        "minute",
        "minutes",
        "min",
        "mins",
        "file",
        "files",
        "target",
        "targets",
        "crate",
        "crates",
        "package",
        "packages",
        "step",
        "steps",
        "stage",
        "stages",
        "test",
        "tests",
        "failed",
        "finished",
        "took",
        "after",
        "during",
    ];
    middle_words
        .split_whitespace()
        .any(|w| BUILD_WORDS.contains(&w.trim_matches('.')))
}

fn contains_street_address(lower: &str, bytes: &[u8], allow_tool_build_phrases: bool) -> bool {
    const SUFFIXES: &[&str] = &[
        "avenue",
        "ave",
        "street",
        "boulevard",
        "blvd",
        "road",
        "drive",
        "lane",
        "building",
        "bldg",
        "parkway",
        "pkwy",
        "plaza",
    ];
    let mut i = 0;
    while i < bytes.len() {
        if !bytes[i].is_ascii_digit() || !word_boundary_before(bytes, i) {
            i += 1;
            continue;
        }
        let num_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        let num_len = i - num_start;
        if !(1..=5).contains(&num_len) || i >= bytes.len() || !bytes[i].is_ascii_whitespace() {
            continue;
        }
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let name_start = i;
        let max_end = (name_start + 40).min(bytes.len());
        let mut cur = name_start;
        while cur < max_end {
            let b = bytes[cur];
            if !(b.is_ascii_alphanumeric() || b == b'.' || b.is_ascii_whitespace()) || b == b'\n' {
                break;
            }
            cur += 1;
        }
        let window = &lower[name_start..cur];
        if window.len() >= 2 {
            for &suf in SUFFIXES {
                let mut spos = 0;
                while let Some(rel) = window[spos..].find(suf) {
                    let abs_start = name_start + spos + rel;
                    let abs_end = abs_start + suf.len();
                    spos += rel + 1;
                    if abs_start > name_start + 1
                        && word_boundary_before(bytes, abs_start)
                        && word_boundary_after(bytes, abs_end)
                    {
                        if allow_tool_build_phrases
                            && suf == "building"
                            && is_tool_build_false_positive(&lower[name_start..abs_start])
                        {
                            continue;
                        }
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Parse an RFC 4180 delimited file (CSV `','` or TSV `'\t'`, tolerating spaces around quoted fields).
fn parse_delimited_rows(content: &str, delim: char) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    let mut row = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut after_closing_quote = false;
    let mut chars = content.chars().peekable();

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    field.push('"');
                } else {
                    in_quotes = false;
                    after_closing_quote = true;
                }
            } else {
                field.push(ch);
            }
        } else if after_closing_quote {
            if ch == delim {
                row.push(std::mem::take(&mut field));
                after_closing_quote = false;
            } else {
                match ch {
                    ' ' | '\t' => {}
                    '\r' => {
                        if chars.peek() == Some(&'\n') {
                            chars.next();
                        }
                        row.push(std::mem::take(&mut field));
                        after_closing_quote = false;
                        if row.iter().any(|c| !c.trim().is_empty()) {
                            rows.push(std::mem::take(&mut row));
                        } else {
                            row.clear();
                        }
                    }
                    '\n' => {
                        row.push(std::mem::take(&mut field));
                        after_closing_quote = false;
                        if row.iter().any(|c| !c.trim().is_empty()) {
                            rows.push(std::mem::take(&mut row));
                        } else {
                            row.clear();
                        }
                    }
                    _ => {
                        after_closing_quote = false;
                        field.push(ch);
                    }
                }
            }
        } else if ch == delim {
            row.push(std::mem::take(&mut field));
        } else {
            match ch {
                '"' if field.trim().is_empty() => {
                    field.clear();
                    in_quotes = true;
                }
                '\r' => {
                    if chars.peek() == Some(&'\n') {
                        chars.next();
                    }
                    row.push(std::mem::take(&mut field));
                    if row.iter().any(|c| !c.trim().is_empty()) {
                        rows.push(std::mem::take(&mut row));
                    } else {
                        row.clear();
                    }
                }
                '\n' => {
                    row.push(std::mem::take(&mut field));
                    if row.iter().any(|c| !c.trim().is_empty()) {
                        rows.push(std::mem::take(&mut row));
                    } else {
                        row.clear();
                    }
                }
                _ => field.push(ch),
            }
        }
    }
    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        if row.iter().any(|c| !c.trim().is_empty()) {
            rows.push(row);
        }
    }
    rows
}

fn collect_json_prompt_hashes(val: &Value, hashes: &mut HashSet<String>) {
    const PROMPT_KEYS: &[&str] = &[
        "prompt",
        "question",
        "instruction",
        "problem",
        "input",
        "query",
        "text",
        "task",
        "task_prompt",
    ];
    if let Some(obj) = val.as_object() {
        for &key in PROMPT_KEYS {
            if let Some(s) = obj.get(key).and_then(Value::as_str) {
                if let Some(h) = normalized_prompt_sha256(s) {
                    hashes.insert(h);
                }
            }
        }
        if let Some(msgs) = obj.get("messages").and_then(Value::as_array) {
            for m in msgs {
                let is_user = m
                    .get("role")
                    .and_then(Value::as_str)
                    .is_some_and(|r| r.trim().eq_ignore_ascii_case("user"));
                if is_user {
                    if let Some(c) = m.get("content").and_then(Value::as_str) {
                        if let Some(h) = normalized_prompt_sha256(c) {
                            hashes.insert(h);
                        }
                    }
                }
            }
        }
    }
}

/// Load normalized SHA-256 prompt digests from eval CSV/JSONL/JSON files.
pub fn load_eval_decontam_hashes(paths: &[PathBuf]) -> Result<HashSet<String>> {
    let mut hashes = HashSet::new();
    for path in paths {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading eval decontamination file {}", path.display()))?;
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext == "csv" || ext == "tsv" {
            let delim = if ext == "tsv" { '\t' } else { ',' };
            let rows = parse_delimited_rows(&raw, delim);
            if rows.is_empty() {
                continue;
            }
            let header = &rows[0];
            const COL_NAMES: &[&str] = &[
                "question",
                "prompt",
                "instruction",
                "problem",
                "input",
                "query",
                "text",
                "task",
            ];
            let target_cols: Vec<usize> = header
                .iter()
                .enumerate()
                .filter_map(|(idx, col)| {
                    let norm = col.trim().to_ascii_lowercase();
                    COL_NAMES.contains(&norm.as_str()).then_some(idx)
                })
                .collect();
            for row in rows.iter().skip(1) {
                if target_cols.is_empty() {
                    for cell in row {
                        if cell.trim().len() >= 12 {
                            if let Some(h) = normalized_prompt_sha256(cell) {
                                hashes.insert(h);
                            }
                        }
                    }
                } else {
                    for &ci in &target_cols {
                        if let Some(cell) = row.get(ci) {
                            if let Some(h) = normalized_prompt_sha256(cell) {
                                hashes.insert(h);
                            }
                        }
                    }
                }
            }
        } else if ext == "json" {
            let val: Value = serde_json::from_str(&raw)
                .with_context(|| format!("parsing eval JSON {}", path.display()))?;
            if let Some(arr) = val.as_array() {
                for item in arr {
                    collect_json_prompt_hashes(item, &mut hashes);
                }
            } else {
                collect_json_prompt_hashes(&val, &mut hashes);
            }
        } else {
            for (idx, line) in raw.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let val: Value = serde_json::from_str(trimmed).with_context(|| {
                    format!(
                        "parsing eval JSONL {} line {}",
                        path.display(),
                        idx + 1
                    )
                })?;
                collect_json_prompt_hashes(&val, &mut hashes);
            }
        }
    }
    Ok(hashes)
}

fn sanitize_task_filename(task_id: &str) -> String {
    let safe: String = task_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if safe.is_empty() || safe == "." || safe == ".." {
        "task".to_string()
    } else {
        safe
    }
}

fn safe_relative_join(base: &Path, rel: &str) -> Option<PathBuf> {
    let p = Path::new(rel);
    if p.is_absolute() {
        return None;
    }
    let mut clean = PathBuf::new();
    for comp in p.components() {
        match comp {
            Component::Normal(seg) => clean.push(seg),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    if clean.as_os_str().is_empty() {
        None
    } else {
        Some(base.join(clean))
    }
}

fn first_non_empty_str<'a>(obj: &'a serde_json::Map<String, Value>, keys: &[&str]) -> Option<&'a str> {
    for &k in keys {
        if let Some(s) = obj.get(k).and_then(Value::as_str) {
            let t = s.trim();
            if !t.is_empty() {
                return Some(t);
            }
        }
    }
    None
}

fn detect_source(obj: &serde_json::Map<String, Value>, override_src: Option<&str>) -> String {
    if let Some(s) = override_src.map(str::trim).filter(|s| !s.is_empty()) {
        return s.to_string();
    }
    if let Some(s) = first_non_empty_str(obj, &["source"]) {
        return s.to_string();
    }
    if obj.contains_key("checkpoint")
        || obj.contains_key("verifier_exit_code")
        || obj
            .get("suite")
            .and_then(Value::as_str)
            .is_some_and(|s| s.to_ascii_lowercase().starts_with("tb") || s.contains("terminal"))
    {
        return "tb".to_string();
    }
    if obj.contains_key("assertions_total")
        || obj.contains_key("partial_credit")
        || obj.contains_key("task_name")
    {
        return "automation".to_string();
    }
    if obj.contains_key("abstained")
        || obj.contains_key("kai_gate_reason")
        || obj.contains_key("p1_confidence")
        || obj.contains_key("question_id")
    {
        return "omniscience".to_string();
    }
    if obj.contains_key("strict_follow_all") || obj.contains_key("instruction_id_list") {
        return "ifbench".to_string();
    }
    if obj.contains_key("private_total")
        || obj.contains_key("candidate_file")
        || obj.contains_key("candidate_sha256")
        || obj.contains_key("winning_branch")
    {
        return "code".to_string();
    }
    if obj.contains_key("extract_method")
        || obj.contains_key("majority_k")
        || obj.contains_key("raw_extracted")
    {
        return "qa".to_string();
    }
    "bench".to_string()
}

fn determine_reward(
    obj: &serde_json::Map<String, Value>,
    trace_passed: Option<bool>,
    reward_correct: f32,
    reward_abstain: f32,
    reward_wrong: f32,
) -> (f32, &'static str) {
    let verdict = obj
        .get("verdict")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let abstained = obj
        .get("abstained")
        .and_then(Value::as_bool)
        .unwrap_or(false)
        || matches!(
            verdict.as_str(),
            "abstain" | "abstained" | "not_attempted" | "not_answered"
        );
    if abstained {
        return (reward_abstain, "abstain");
    }

    let passed = obj
        .get("passed")
        .and_then(Value::as_bool)
        .or_else(|| obj.get("strict_follow_all").and_then(Value::as_bool))
        .or_else(|| {
            matches!(
                verdict.as_str(),
                "correct" | "pass" | "passed" | "all_hidden_pass"
            )
            .then_some(true)
        })
        .or(trace_passed)
        .unwrap_or(false);

    if passed {
        (reward_correct, "correct")
    } else {
        (reward_wrong, "wrong")
    }
}

fn format_tool_calls_block(calls: &[Value]) -> String {
    let mut parts = Vec::with_capacity(calls.len());
    for call in calls {
        // Support both `TbTraceMessage`'s `ToolCallRecord { id, name, arguments }`
        // and OpenAI's `{ id, type, function: { name, arguments } }`.
        let (name, arguments) = if let Some(func) = call.get("function") {
            (
                func.get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("tool"),
                func.get("arguments")
                    .cloned()
                    .unwrap_or_else(|| Value::String(String::new())),
            )
        } else {
            (
                call.get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("tool"),
                call.get("arguments")
                    .cloned()
                    .unwrap_or_else(|| Value::String(String::new())),
            )
        };
        let payload = serde_json::json!({
            "name": name,
            "arguments": arguments,
        });
        parts.push(format!("<tool_call>{payload}</tool_call>"));
    }
    parts.join("\n")
}

fn parse_chat_messages(raw_messages: &[Value]) -> Vec<RlvrChatMessage> {
    let mut out = Vec::with_capacity(raw_messages.len());
    for msg in raw_messages {
        let Some(role) = msg
            .get("role")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|r| !r.is_empty())
        else {
            continue;
        };
        let mut content = msg
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if let Some(calls) = msg
            .get("tool_calls")
            .and_then(Value::as_array)
            .filter(|a| !a.is_empty())
        {
            let rendered = format_tool_calls_block(calls);
            if content.is_empty() {
                content = rendered;
            } else {
                content.push('\n');
                content.push_str(&rendered);
            }
        }
        out.push(RlvrChatMessage {
            role: role.to_string(),
            content,
        });
    }
    out
}

/// Expand a multi-turn conversation into per-turn decision rows, one per non-empty
/// assistant turn `k`, each containing `messages[..=k]`.
pub fn expand_multiturn_messages(messages: &[RlvrChatMessage]) -> Vec<Vec<RlvrChatMessage>> {
    let mut expanded = Vec::new();
    for (idx, msg) in messages.iter().enumerate() {
        if msg.role.eq_ignore_ascii_case("assistant") && !msg.content.trim().is_empty() {
            expanded.push(messages[..=idx].to_vec());
        }
    }
    expanded
}

fn load_trace_for_task(
    trace_dir: &Path,
    task_id: &str,
    row_obj: &serde_json::Map<String, Value>,
) -> Result<Option<(Vec<RlvrChatMessage>, Option<bool>)>> {
    let safe = sanitize_task_filename(task_id);
    let mut candidates = Vec::new();
    if let Some(tf) = row_obj.get("trace_file").and_then(Value::as_str) {
        if let Some(p) = safe_relative_join(trace_dir, tf) {
            candidates.push(p);
        }
    }
    candidates.push(trace_dir.join(format!("{safe}.trace.json")));
    candidates.push(trace_dir.join(format!("{task_id}.trace.json")));
    candidates.push(trace_dir.join(format!("{safe}.json")));

    for path in candidates {
        if path.is_file() {
            let raw = std::fs::read_to_string(&path)
                .with_context(|| format!("reading trace JSON {}", path.display()))?;
            let val: Value = serde_json::from_str(&raw)
                .with_context(|| format!("parsing trace JSON {}", path.display()))?;
            let trace_passed = val.get("passed").and_then(Value::as_bool);
            if let Some(arr) = val.get("messages").and_then(Value::as_array) {
                return Ok(Some((parse_chat_messages(arr), trace_passed)));
            }
            return Ok(None);
        }
    }
    Ok(None)
}

fn build_single_turn_messages(
    obj: &serde_json::Map<String, Value>,
    results_dir: &Path,
) -> Option<Vec<RlvrChatMessage>> {
    let prompt = first_non_empty_str(
        obj,
        &[
            "prompt",
            "question",
            "instruction",
            "problem",
            "input",
            "query",
            "task_name",
        ],
    )?;

    let completion = first_non_empty_str(
        obj,
        &[
            "completion",
            "response",
            "prediction",
            "p1_answer",
            "candidate_code",
            "code",
            "solution",
            "pred",
            "raw_extracted",
            "content_tail",
        ],
    )
    .map(str::to_string)
    .or_else(|| {
        let cf = obj.get("candidate_file").and_then(Value::as_str)?.trim();
        if cf.is_empty() {
            return None;
        }
        let path = safe_relative_join(results_dir, cf)?;
        std::fs::read_to_string(path)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    })?;

    let mut msgs = Vec::with_capacity(3);
    if let Some(sys) = first_non_empty_str(obj, &["system"]) {
        msgs.push(RlvrChatMessage {
            role: "system".to_string(),
            content: sys.to_string(),
        });
    }
    msgs.push(RlvrChatMessage {
        role: "user".to_string(),
        content: prompt.to_string(),
    });
    msgs.push(RlvrChatMessage {
        role: "assistant".to_string(),
        content: completion,
    });
    Some(msgs)
}

fn row_is_contaminated(
    eval_hashes: &HashSet<String>,
    messages: &[RlvrChatMessage],
    row_obj: &serde_json::Map<String, Value>,
) -> bool {
    if eval_hashes.is_empty() {
        return false;
    }
    for msg in messages {
        if msg.role.eq_ignore_ascii_case("user") {
            if let Some(h) = normalized_prompt_sha256(&msg.content) {
                if eval_hashes.contains(&h) {
                    return true;
                }
            }
        }
    }
    for key in ["prompt", "question", "instruction", "problem", "input", "query"] {
        if let Some(s) = row_obj.get(key).and_then(Value::as_str) {
            if let Some(h) = normalized_prompt_sha256(s) {
                if eval_hashes.contains(&h) {
                    return true;
                }
            }
        }
    }
    false
}

/// Core pure-Rust exporter used by `gen bench export-rlvr`.
pub fn export_rlvr_rows(args: &ExportRlvrArgs) -> Result<(Vec<RlvrExportRow>, ExportRlvrSummary)> {
    if !args.reward_correct.is_finite()
        || !args.reward_abstain.is_finite()
        || !args.reward_wrong.is_finite()
    {
        bail!("reward values must be finite");
    }

    let eval_hashes = load_eval_decontam_hashes(&args.decontaminate_eval)?;
    let raw = std::fs::read_to_string(&args.results)
        .with_context(|| format!("reading results JSONL {}", args.results.display()))?;
    let results_dir = args
        .results
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));

    let mut exported = Vec::new();
    let mut input_rows = 0usize;
    let mut exported_tasks = 0usize;
    let mut multi_turn_expanded_rows = 0usize;
    let mut dropped_decontaminated = 0usize;
    let mut dropped_decontaminated_tasks = 0usize;
    let mut skipped_dry_run = 0usize;
    let mut skipped_no_messages = 0usize;
    let mut counts_by_source: BTreeMap<String, usize> = BTreeMap::new();
    let mut counts_by_reward_tier: BTreeMap<String, usize> = BTreeMap::new();

    for (line_idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        input_rows += 1;
        let line_no = line_idx + 1;
        let val: Value = serde_json::from_str(trimmed).with_context(|| {
            format!("parsing {} line {line_no}", args.results.display())
        })?;
        let Some(obj) = val.as_object() else {
            bail!("{} line {line_no}: expected JSON object", args.results.display());
        };
        if obj.get("dry_run").and_then(Value::as_bool).unwrap_or(false) {
            skipped_dry_run += 1;
            continue;
        }

        let task_id = first_non_empty_str(obj, &["task_id", "id", "prompt_id", "question_id", "key"])
            .map(str::to_string)
            .unwrap_or_else(|| format!("row_{line_no}"));
        let group_id = first_non_empty_str(
            obj,
            &["group_id", "prompt_id", "task_id", "id", "question_id", "key"],
        )
        .map(str::to_string)
        .unwrap_or_else(|| task_id.clone());
        let source = detect_source(obj, args.source.as_deref());

        let (messages, trace_passed) = if let Some(ref trace_dir) = args.trace_dir {
            if let Some((t_msgs, t_pass)) = load_trace_for_task(trace_dir, &task_id, obj)? {
                (Some(t_msgs), t_pass)
            } else if let Some(arr) = obj.get("messages").and_then(Value::as_array) {
                (Some(parse_chat_messages(arr)), None)
            } else {
                (build_single_turn_messages(obj, results_dir), None)
            }
        } else if let Some(arr) = obj.get("messages").and_then(Value::as_array) {
            (Some(parse_chat_messages(arr)), None)
        } else {
            (build_single_turn_messages(obj, results_dir), None)
        };

        let Some(messages) = messages else {
            skipped_no_messages += 1;
            continue;
        };

        let expanded = expand_multiturn_messages(&messages);
        if expanded.is_empty() {
            skipped_no_messages += 1;
            continue;
        }

        if row_is_contaminated(&eval_hashes, &messages, obj) {
            dropped_decontaminated += expanded.len();
            dropped_decontaminated_tasks += 1;
            continue;
        }

        let (reward, tier) = determine_reward(
            obj,
            trace_passed,
            args.reward_correct,
            args.reward_abstain,
            args.reward_wrong,
        );

        exported_tasks += 1;
        if expanded.len() > 1 {
            multi_turn_expanded_rows += expanded.len();
        }

        for turn_msgs in expanded {
            validate_privacy_text(&task_id)
                .with_context(|| format!("export-rlvr task_id '{task_id}'"))?;
            validate_privacy_text(&group_id)
                .with_context(|| format!("export-rlvr group_id '{group_id}'"))?;
            for (mi, msg) in turn_msgs.iter().enumerate() {
                validate_privacy_text_for_role(&msg.role, &msg.content).with_context(|| {
                    format!("export-rlvr task '{task_id}' message[{mi}] ({})", msg.role)
                })?;
            }
            *counts_by_source.entry(source.clone()).or_insert(0) += 1;
            *counts_by_reward_tier.entry(tier.to_string()).or_insert(0) += 1;
            exported.push(RlvrExportRow {
                messages: turn_msgs,
                reward,
                group_id: group_id.clone(),
                task_id: task_id.clone(),
                source: source.clone(),
            });
        }
    }

    let summary = ExportRlvrSummary {
        schema: "hanzo.gen.bench.export_rlvr.v1".to_string(),
        input_rows,
        exported_rows: exported.len(),
        exported_tasks,
        multi_turn_expanded_rows,
        dropped_decontaminated,
        dropped_decontaminated_tasks,
        eval_hashes_loaded: eval_hashes.len(),
        skipped_dry_run,
        skipped_no_messages,
        counts_by_source,
        counts_by_reward_tier,
        output_jsonl_sha256: None,
    };

    Ok((exported, summary))
}

/// Execute `gen bench export-rlvr` CLI subcommand.
pub fn run_export_rlvr_cli(args: &ExportRlvrArgs) -> Result<()> {
    let (rows, mut summary) = export_rlvr_rows(args)?;

    if let Some(parent) = args.out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut buf = String::new();
    for row in &rows {
        buf.push_str(&serde_json::to_string(row)?);
        buf.push('\n');
    }
    std::fs::write(&args.out, &buf)
        .with_context(|| format!("writing RLVR JSONL {}", args.out.display()))?;
    summary.output_jsonl_sha256 = Some(sha256_file(&args.out)?);

    if args.json {
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else {
        println!(
            "exported {} RLVR rows from {} tasks (multi_turn={}, dropped_decontam={}) -> {}",
            summary.exported_rows,
            summary.exported_tasks,
            summary.multi_turn_expanded_rows,
            summary.dropped_decontaminated,
            args.out.display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench_suite::qa::ToolCallRecord;
    use crate::bench_suite::tb::{write_task_trace, TbTaskTrace, TbTraceMessage};
    use serde_json::json;

    #[test]
    fn multiturn_trace_expands_every_assistant_decision_and_serializes_tool_calls() {
        let dir = tempfile::tempdir().unwrap();
        let trace_dir = dir.path().join("traces");
        let results_path = dir.path().join("tb_results.jsonl");
        let out_path = dir.path().join("rlvr.jsonl");

        let trace = TbTaskTrace {
            task_id: "tb-science/fix-pytest".to_string(),
            turns: 3,
            api_calls: 3,
            passed: true,
            score: 1.0,
            done_signaled: true,
            timed_out: false,
            error: None,
            messages: vec![
                TbTraceMessage {
                    role: "system".into(),
                    content: "You are a terminal science agent.".into(),
                    turn: None,
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                    reasoning_preview: None,
                    action: None,
                    finish_reason: None,
                    prompt_tokens: None,
                    completion_tokens: None,
                },
                TbTraceMessage {
                    role: "user".into(),
                    content: "Fix the failing unit test in /workspace/app.py".into(),
                    turn: None,
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                    reasoning_preview: None,
                    action: None,
                    finish_reason: None,
                    prompt_tokens: None,
                    completion_tokens: None,
                },
                TbTraceMessage {
                    role: "assistant".into(),
                    content: String::new(),
                    turn: Some(1),
                    tool_calls: Some(vec![ToolCallRecord {
                        id: "call_1".into(),
                        name: "bash".into(),
                        arguments: r#"{"cmd":"pytest -q"}"#.into(),
                    }]),
                    tool_call_id: None,
                    name: None,
                    reasoning_preview: None,
                    action: None,
                    finish_reason: Some("tool_calls".into()),
                    prompt_tokens: Some(120),
                    completion_tokens: Some(20),
                },
                TbTraceMessage {
                    role: "tool".into(),
                    content: "FAILED test_add: assert 3 == 4".into(),
                    turn: Some(1),
                    tool_calls: None,
                    tool_call_id: Some("call_1".into()),
                    name: Some("bash".into()),
                    reasoning_preview: None,
                    action: None,
                    finish_reason: None,
                    prompt_tokens: None,
                    completion_tokens: None,
                },
                TbTraceMessage {
                    role: "assistant".into(),
                    content: "Patching app.py to fix off-by-one bug.".into(),
                    turn: Some(2),
                    tool_calls: Some(vec![ToolCallRecord {
                        id: "call_2".into(),
                        name: "bash".into(),
                        arguments: r#"{"cmd":"sed -i 's/+ 0/+ 1/' app.py && pytest -q"}"#.into(),
                    }]),
                    tool_call_id: None,
                    name: None,
                    reasoning_preview: None,
                    action: None,
                    finish_reason: Some("tool_calls".into()),
                    prompt_tokens: Some(180),
                    completion_tokens: Some(35),
                },
                TbTraceMessage {
                    role: "tool".into(),
                    content: "1 passed in 0.02s".into(),
                    turn: Some(2),
                    tool_calls: None,
                    tool_call_id: Some("call_2".into()),
                    name: Some("bash".into()),
                    reasoning_preview: None,
                    action: None,
                    finish_reason: None,
                    prompt_tokens: None,
                    completion_tokens: None,
                },
                TbTraceMessage {
                    role: "assistant".into(),
                    content: "All tests now pass.".into(),
                    turn: Some(3),
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                    reasoning_preview: None,
                    action: None,
                    finish_reason: Some("stop".into()),
                    prompt_tokens: Some(210),
                    completion_tokens: Some(8),
                },
            ],
            verifier_exit_code: Some(0),
            verifier_stdout: "PASSED".into(),
            verifier_stderr: String::new(),
        };
        write_task_trace(&trace_dir, &trace).unwrap();

        let rec = json!({
            "id": "tb-science/fix-pytest",
            "task_id": "tb-science/fix-pytest",
            "suite": "tb-science",
            "checkpoint": "tbench-science-v4",
            "passed": true,
            "score": 1.0,
            "turns": 3
        });
        std::fs::write(&results_path, format!("{rec}\n")).unwrap();

        let args = ExportRlvrArgs {
            results: results_path,
            trace_dir: Some(trace_dir),
            out: out_path,
            decontaminate_eval: vec![],
            reward_correct: 1.0,
            reward_abstain: 0.25,
            reward_wrong: -1.0,
            source: None,
            json: true,
        };
        let (rows, summary) = export_rlvr_rows(&args).unwrap();
        assert_eq!(rows.len(), 3);
        assert_eq!(summary.exported_rows, 3);
        assert_eq!(summary.exported_tasks, 1);
        assert_eq!(summary.multi_turn_expanded_rows, 3);
        assert_eq!(summary.dropped_decontaminated, 0);

        // Turn 1: [system, user, assistant(tool_call)]
        assert_eq!(rows[0].messages.len(), 3);
        assert_eq!(rows[0].messages[2].role, "assistant");
        assert!(rows[0].messages[2].content.contains("<tool_call>"));
        assert!(rows[0].messages[2].content.contains("pytest -q"));

        // Turn 2: [system, user, assistant, tool, assistant(text + tool_call)]
        assert_eq!(rows[1].messages.len(), 5);
        assert_eq!(rows[1].messages[4].role, "assistant");
        assert!(rows[1].messages[4].content.contains("Patching app.py"));
        assert!(rows[1].messages[4].content.contains("<tool_call>"));

        // Turn 3: full 7-message history ending in final assistant answer
        assert_eq!(rows[2].messages.len(), 7);
        assert_eq!(rows[2].messages[6].role, "assistant");
        assert_eq!(rows[2].messages[6].content, "All tests now pass.");

        for row in &rows {
            assert_eq!(row.reward, 1.0);
            assert_eq!(row.group_id, "tb-science/fix-pytest");
            assert_eq!(row.task_id, "tb-science/fix-pytest");
            assert_eq!(row.source, "tb");
        }
    }

    #[test]
    fn rewards_correct_abstain_wrong_and_drops_sha256_eval_collisions() {
        let dir = tempfile::tempdir().unwrap();
        let results_path = dir.path().join("omni.jsonl");
        let eval_csv = dir.path().join("eval_omni.csv");
        let eval_jsonl = dir.path().join("eval_qa.jsonl");
        let out_path = dir.path().join("rlvr.jsonl");

        std::fs::write(
            &eval_csv,
            "id,question,answer\nq_eval,  \"What is the exact boiling point of helium-4 at 1 atm?\" ,4.22 K\n",
        )
        .unwrap();
        std::fs::write(
            &eval_jsonl,
            format!(
                "{}\n",
                json!({"id": "e2", "prompt": "Compute the 10th Fibonacci number."})
            ),
        )
        .unwrap();

        let rows_in = [
            // Clean correct (+1.0)
            json!({
                "task_id": "omni_1",
                "group_id": "grp_1",
                "question": "Who proved Fermat's Last Theorem?",
                "prediction": "Andrew Wiles",
                "passed": true,
                "abstained": false,
                "verdict": "correct"
            }),
            // Clean calibrated abstention (+0.25)
            json!({
                "task_id": "omni_2",
                "group_id": "grp_2",
                "question": "What was the serial number of an undocumented 1973 prototype?",
                "prediction": "I don't know.",
                "passed": false,
                "abstained": true,
                "verdict": "abstained"
            }),
            // Clean hallucinated wrong (-1.0)
            json!({
                "task_id": "omni_3",
                "group_id": "grp_3",
                "question": "What is the capital of Australia?",
                "prediction": "Sydney",
                "passed": false,
                "abstained": false,
                "verdict": "incorrect"
            }),
            // Collides with eval CSV (different casing & whitespace!) -> MUST BE DROPPED
            json!({
                "task_id": "omni_leak_csv",
                "question": "what is the exact   boiling point of Helium-4 at 1 atm?",
                "prediction": "4.22 K",
                "passed": true,
                "abstained": false
            }),
            // Collides with eval JSONL -> MUST BE DROPPED
            json!({
                "task_id": "qa_leak_jsonl",
                "prompt": "compute   the 10th fibonacci number.",
                "response": "55",
                "passed": true,
                "extract_method": "boxed"
            }),
        ];
        std::fs::write(
            &results_path,
            rows_in
                .iter()
                .map(|r| r.to_string())
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .unwrap();

        let args = ExportRlvrArgs {
            results: results_path,
            trace_dir: None,
            out: out_path,
            decontaminate_eval: vec![eval_csv, eval_jsonl],
            reward_correct: 1.0,
            reward_abstain: 0.25,
            reward_wrong: -1.0,
            source: None,
            json: true,
        };
        let (exported, summary) = export_rlvr_rows(&args).unwrap();
        assert_eq!(summary.input_rows, 5);
        assert_eq!(summary.eval_hashes_loaded, 2);
        assert_eq!(summary.dropped_decontaminated, 2);
        assert_eq!(summary.dropped_decontaminated_tasks, 2);
        assert_eq!(exported.len(), 3);

        assert_eq!(exported[0].task_id, "omni_1");
        assert_eq!(exported[0].reward, 1.0);
        assert_eq!(exported[0].source, "omniscience");

        assert_eq!(exported[1].task_id, "omni_2");
        assert_eq!(exported[1].reward, 0.25);

        assert_eq!(exported[2].task_id, "omni_3");
        assert_eq!(exported[2].reward, -1.0);
    }

    #[test]
    fn privacy_guard_fails_closed_on_street_zip_suite_and_co_ceo() {
        assert!(validate_privacy_text("Hanzo AI, Inc. · San Francisco, CA (https://hanzo.ai)").is_ok());
        assert!(validate_privacy_text("Antje Worring is CEO of Hanzo AI.").is_ok());
        assert!(validate_privacy_text("Run pytest on 10000 items in 12 ms.").is_ok());

        for bad in [
            "Ship to 123 Market Street today.",
            "Office at 1 Ferry Building.",
            "Location: Suite 201 downtown.",
            "San Francisco, CA 94111",
            "ZIP code: 94105",
            "Postal 94107-1234",
            "Antje Worring is Co-CEO of Hanzo AI.",
        ] {
            assert!(
                validate_privacy_text(bad).is_err(),
                "expected privacy guard to reject: {bad}"
            );
        }

        // End-to-end CLI must fail closed without creating `--out`.
        let dir = tempfile::tempdir().unwrap();
        let results_path = dir.path().join("leaky.jsonl");
        let out_path = dir.path().join("should_not_exist.jsonl");
        std::fs::write(
            &results_path,
            format!(
                "{}\n",
                json!({
                    "task_id": "pii_row",
                    "prompt": "Who leads Hanzo AI?",
                    "response": "She is Co-CEO at 1 Ferry Building, CA 94111.",
                    "passed": true
                })
            ),
        )
        .unwrap();

        let args = ExportRlvrArgs {
            results: results_path,
            trace_dir: None,
            out: out_path.clone(),
            decontaminate_eval: vec![],
            reward_correct: 1.0,
            reward_abstain: 0.25,
            reward_wrong: -1.0,
            source: None,
            json: true,
        };
        assert!(run_export_rlvr_cli(&args).is_err());
        assert!(!out_path.exists(), "output file must not be written on privacy failure");
    }

    #[test]
    fn tsv_decontamination_splits_on_tab_and_tool_build_stdout_avoids_false_positives() {
        let dir = tempfile::tempdir().unwrap();
        let eval_tsv = dir.path().join("eval.tsv");
        let results_path = dir.path().join("tb_build.jsonl");
        let out_path = dir.path().join("out.jsonl");

        // TSV with commas inside the question column must split on '\t', not ','
        std::fs::write(
            &eval_tsv,
            "id\tquestion\tanswer\nt1\tGiven a, b, and c, compute a + b + c.\t42\n",
        )
        .unwrap();

        // Tool stdout contains Terminal-Bench build logs ("2 errors while building", "14 seconds building")
        // which MUST pass for role=="tool", while real addresses/ZIP/Co-CEO in tool or assistant MUST still fail.
        assert!(validate_privacy_text_for_role(
            "tool",
            "gcc failed with 2 errors while building target; finished in 14 seconds building wheel"
        )
        .is_ok());
        assert!(validate_privacy_text_for_role("tool", "Located at 1 Ferry Building").is_err());
        assert!(validate_privacy_text_for_role("tool", "Ship to 123 Market Street").is_err());
        assert!(validate_privacy_text_for_role("tool", "San Francisco, CA 94111").is_err());
        assert!(validate_privacy_text_for_role("tool", "Title: Co-CEO").is_err());
        assert!(validate_privacy_text_for_role(
            "assistant",
            "Located at 1 Ferry Building"
        )
        .is_err());

        let rows_in = [
            // Collides with TSV prompt (contains commas) -> MUST be dropped
            json!({
                "task_id": "tsv_collision",
                "prompt": "Given a, b, and c, compute a + b + c.",
                "response": "42",
                "passed": true
            }),
            // Clean multi-turn Terminal-Bench trace with build stdout -> MUST succeed
            json!({
                "task_id": "tb_build_ok",
                "checkpoint": "tbench-science-v4",
                "passed": true,
                "messages": [
                    {"role": "user", "content": "Fix the C extension build."},
                    {"role": "assistant", "content": "Running build."},
                    {"role": "tool", "content": "cargo build: 2 errors while building crate; 14 seconds building"},
                    {"role": "assistant", "content": "Patched header and build succeeded."}
                ]
            }),
        ];
        std::fs::write(
            &results_path,
            rows_in
                .iter()
                .map(|r| r.to_string())
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .unwrap();

        let args = ExportRlvrArgs {
            results: results_path,
            trace_dir: None,
            out: out_path,
            decontaminate_eval: vec![eval_tsv],
            reward_correct: 1.0,
            reward_abstain: 0.25,
            reward_wrong: -1.0,
            source: None,
            json: true,
        };
        let (exported, summary) = export_rlvr_rows(&args).unwrap();
        assert_eq!(summary.dropped_decontaminated, 1);
        assert_eq!(summary.exported_tasks, 1);
        assert_eq!(exported.len(), 2);
        assert_eq!(exported[1].task_id, "tb_build_ok");
    }
}
