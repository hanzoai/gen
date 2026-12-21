//! Pure-Rust GDP.pdf v1.1 Clean-Room Mirror evaluator (`gen eval wedge gdp-pdf-mirror`).
//!
//! Always stamps `"suite_kind": "cleanroom_mirror"` in every receipt so results are
//! never misrepresented as official private AA GDP.pdf scores.
//! Uses a 100% pure-Rust decimal/rational parser and citation verifier (zero Python/numpy).

use std::path::Path;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};

use crate::rsi::stats::{wilson_ci_95, WilsonCi95};

use super::{
    check_dropped_sample_cap, median_f64, new_wedge_run_id, pair_with_baseline,
    resolve_controller_sha256, sha256_hex, strip_think_blocks, DirectEngineClient, WedgeItemRecord,
    WedgeKind, WedgeReceipt, WedgeRunConfig, WEDGE_RECEIPT_SCHEMA,
};

/// Mandatory receipt provenance stamp for the GDP.pdf v1.1 clean-room mirror.
pub const GDP_MIRROR_SUITE_KIND: &str = "cleanroom_mirror";

const GDP_SYSTEM_PROMPT: &str = "You are analyzing a document extract to answer a quantitative or factual question. \
Provide the exact value requested and, when a source section/table/page is present, cite it clearly. \
Format your final line as: Value: <exact value> | Citation: <source citation>";

/// One JSONL item in a `gdp-pdf-mirror` suite.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GdpMirrorItem {
    pub id: String,
    pub document_text_or_path: String,
    pub question: String,
    pub expected_value: String,
    #[serde(default)]
    pub tolerance: Option<f64>,
    #[serde(default)]
    pub expected_citation: Option<String>,
    #[serde(default)]
    pub history: Option<String>,
}

/// Exact pure-Rust rational representation `num / den` (`den > 0`), with `is_percent` marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExactNumber {
    pub num: i128,
    pub den: i128,
    pub is_percent: bool,
}

impl ExactNumber {
    pub fn from_ratio(mut num: i128, mut den: i128, is_percent: bool) -> Option<Self> {
        if den == 0 {
            return None;
        }
        if den < 0 {
            num = num.checked_neg()?;
            den = den.checked_neg()?;
        }
        let g = gcd_i128(num.unsigned_abs(), den.unsigned_abs()) as i128;
        Some(Self {
            num: num / g,
            den: den / g,
            is_percent,
        })
    }

    pub fn as_f64(self) -> f64 {
        self.num as f64 / self.den as f64
    }

    /// Exact rational equality (`a.num * b.den == b.num * a.den`) without float rounding drift.
    pub fn eq_exact(self, other: Self) -> bool {
        self.num == other.num && self.den == other.den
    }
}

fn gcd_i128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

fn pow10_i128(exp: u32) -> Option<i128> {
    if exp > 18 {
        return None;
    }
    10i128.checked_pow(exp)
}

/// Parse a decimal, currency, percentage, parenthesized negative, suffix (`K/M/B/T`),
/// scientific notation, or rational (`a/b`) numeric string into an [`ExactNumber`].
pub fn parse_exact_number(raw: &str) -> Option<ExactNumber> {
    let mut s = raw.trim().to_string();
    if s.is_empty() {
        return None;
    }

    // Accounting negative `(123.45)` -> `-123.45`
    let mut neg = false;
    if s.starts_with('(') && s.ends_with(')') && s.len() > 2 {
        neg = true;
        s = s[1..s.len() - 1].trim().to_string();
    }

    // Strip common currency prefixes
    for sym in ["USD", "EUR", "GBP", "$", "€", "£", "¥"] {
        if let Some(rest) = s.strip_prefix(sym) {
            s = rest.trim().to_string();
        }
    }
    if let Some(rest) = s.strip_prefix('-') {
        neg = !neg;
        s = rest.trim().to_string();
    } else if let Some(rest) = s.strip_prefix('+') {
        s = rest.trim().to_string();
    }
    for sym in ["$", "€", "£", "¥"] {
        if let Some(rest) = s.strip_prefix(sym) {
            s = rest.trim().to_string();
        }
    }

    let mut is_percent = false;
    if let Some(rest) = s.strip_suffix('%') {
        is_percent = true;
        s = rest.trim().to_string();
    } else if let Some(rest) = s.to_ascii_lowercase().strip_suffix(" percent") {
        is_percent = true;
        s = rest.trim().to_string();
    }

    let mut mult: i128 = 1;
    let lower = s.to_ascii_lowercase();
    for (suffix, factor) in [
        (" trillion", 1_000_000_000_000i128),
        (" billion", 1_000_000_000i128),
        (" million", 1_000_000i128),
        (" thousand", 1_000i128),
        ("t", 1_000_000_000_000i128),
        ("bn", 1_000_000_000i128),
        ("b", 1_000_000_000i128),
        ("mm", 1_000_000i128),
        ("m", 1_000_000i128),
        ("k", 1_000i128),
    ] {
        if let Some(prefix) = lower.strip_suffix(suffix) {
            if !prefix.is_empty() && prefix.chars().last().is_some_and(|c| c.is_ascii_digit()) {
                mult = factor;
                s = s[..prefix.len()].trim().to_string();
                break;
            }
        }
    }

    // Rational `a/b`
    if let Some((a_raw, b_raw)) = s.split_once('/') {
        let a_clean = a_raw.trim().replace(',', "");
        let b_clean = b_raw.trim().replace(',', "");
        let a = a_clean.parse::<i128>().ok()?;
        let b = b_clean.parse::<i128>().ok()?;
        let signed = if neg { a.checked_neg()? } else { a };
        let scaled = signed.checked_mul(mult)?;
        return ExactNumber::from_ratio(scaled, b, is_percent);
    }

    let clean = s.replace([',', '_'], "");
    let (mantissa_str, exp10): (&str, i32) =
        if let Some((m, e)) = clean.split_once('e').or_else(|| clean.split_once('E')) {
            (m, e.parse::<i32>().ok()?)
        } else {
            (clean.as_str(), 0)
        };

    if mantissa_str.is_empty()
        || !mantissa_str.chars().all(|c| c.is_ascii_digit() || c == '.')
        || mantissa_str.matches('.').count() > 1
    {
        return None;
    }

    let (int_part, frac_part) = mantissa_str.split_once('.').unwrap_or((mantissa_str, ""));
    if int_part.is_empty() && frac_part.is_empty() {
        return None;
    }
    let digits = format!("{int_part}{frac_part}");
    if digits.len() > 18 {
        return None;
    }
    let base_num = digits.parse::<i128>().ok()?;
    let signed_num = if neg {
        base_num.checked_neg()?
    } else {
        base_num
    };
    let net_exp = exp10 - (frac_part.len() as i32);

    let (num, den) = if net_exp >= 0 {
        let factor = pow10_i128(net_exp as u32)?;
        (signed_num.checked_mul(factor)?.checked_mul(mult)?, 1i128)
    } else {
        let denom = pow10_i128((-net_exp) as u32)?;
        (signed_num.checked_mul(mult)?, denom)
    };
    ExactNumber::from_ratio(num, den, is_percent)
}

/// Compare two [`ExactNumber`] values under absolute tolerance `tol` (`0.0` => exact rational match).
/// Supports percent-vs-decimal equivalence (`12.5%` == `0.125`) when one side carries `%`.
pub fn numbers_match(got: &ExactNumber, expected: &ExactNumber, tol: f64) -> bool {
    let check_pair = |a: ExactNumber, b: ExactNumber| -> bool {
        if tol <= 0.0 {
            a.eq_exact(b)
        } else {
            (a.as_f64() - b.as_f64()).abs() <= tol + 1e-12
        }
    };
    if check_pair(*got, *expected) {
        return true;
    }
    if got.is_percent != expected.is_percent {
        if let Some(scaled) = ExactNumber::from_ratio(got.num, got.den.saturating_mul(100), false) {
            if check_pair(scaled, *expected) {
                return true;
            }
        }
        if let Some(scaled) = ExactNumber::from_ratio(got.num.saturating_mul(100), got.den, true) {
            if check_pair(scaled, *expected) {
                return true;
            }
        }
    }
    false
}

/// Result of deterministic GDP.pdf mirror grading for one item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GdpGrade {
    pub value_matched: bool,
    pub citation_matched: Option<bool>,
    pub passed: bool,
    pub detail: String,
}

fn extract_candidate_numbers(text: &str) -> Vec<ExactNumber> {
    let mut out = Vec::new();
    let tokens: Vec<&str> = text
        .split(|c: char| c.is_whitespace() || matches!(c, '|' | ';' | ':' | '[' | ']' | '=' | '"'))
        .map(|t| t.trim_matches(|c: char| matches!(c, ',' | '.' | '\'')))
        .filter(|t| !t.is_empty())
        .collect();

    for idx in 0..tokens.len() {
        let tok = tokens[idx];
        if let Some(num) = parse_exact_number(tok) {
            out.push(num);
        }
        if idx + 1 < tokens.len() {
            let pair = format!("{tok} {}", tokens[idx + 1]);
            if let Some(num) = parse_exact_number(&pair) {
                out.push(num);
            }
        }
    }
    out
}

fn normalize_citation(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_space = true;
    for ch in raw.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_space = false;
        } else if ch == '.' {
            out.push('.');
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    out.trim()
        .replace("page ", "p.")
        .replace("p. ", "p.")
        .replace("section ", "sec.")
        .replace("sec. ", "sec.")
        .replace("table ", "tbl.")
        .replace("tbl. ", "tbl.")
}

/// Deterministically grade one `gdp-pdf-mirror` response (value + optional citation).
pub fn grade_response(
    response: &str,
    expected_value: &str,
    tolerance: Option<f64>,
    expected_citation: Option<&str>,
) -> GdpGrade {
    let cleaned = strip_think_blocks(response);
    let tol = tolerance.unwrap_or(0.0).max(0.0);

    let value_matched = if let Some(exp_num) = parse_exact_number(expected_value) {
        extract_candidate_numbers(&cleaned)
            .iter()
            .any(|cand| numbers_match(cand, &exp_num, tol))
    } else {
        let exp_norm = super::omniscience::normalize_answer(expected_value);
        let got_norm = super::omniscience::normalize_answer(&cleaned);
        !exp_norm.is_empty() && (got_norm == exp_norm || got_norm.contains(&exp_norm))
    };

    let citation_matched = expected_citation
        .map(str::trim)
        .filter(|c| !c.is_empty())
        .map(|exp_cit| {
            let exp_norm = normalize_citation(exp_cit);
            let got_norm = normalize_citation(&cleaned);
            !exp_norm.is_empty() && got_norm.contains(&exp_norm)
        });

    let passed = value_matched && citation_matched.unwrap_or(true);
    let detail = match (value_matched, citation_matched) {
        (true, Some(true)) => "value+citation_matched".to_string(),
        (true, Some(false)) => "value_matched_citation_missed".to_string(),
        (true, None) => "value_matched".to_string(),
        (false, Some(true)) => "value_missed_citation_matched".to_string(),
        (false, _) => "value_missed".to_string(),
    };
    GdpGrade {
        value_matched,
        citation_matched,
        passed,
        detail,
    }
}

/// Aggregate GDP.pdf clean-room mirror metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GdpMirrorMetrics {
    pub suite_kind: String,
    pub n_total: usize,
    pub n_scored: usize,
    pub n_passed: usize,
    pub n_value_matched: usize,
    pub n_citation_total: usize,
    pub n_citation_matched: usize,
    pub n_infra_error: usize,
    pub infra_error_rate: f64,
    pub accuracy: f64,
    pub value_accuracy: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub citation_accuracy: Option<f64>,
    pub accuracy_wilson_ci95: WilsonCi95,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub citation_wilson_ci95: Option<WilsonCi95>,
    pub median_ttft_ms: f64,
    pub mean_ttft_ms: f64,
    pub tokens_per_sec: f64,
    pub wall_time_ms: u64,
}

/// Load a JSONL `gdp-pdf-mirror` suite from disk.
pub fn load_suite(path: &Path) -> Result<(Vec<GdpMirrorItem>, String)> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading gdp-pdf-mirror suite {}", path.display()))?;
    let digest = sha256_hex(raw.as_bytes());
    let mut items = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let item: GdpMirrorItem = serde_json::from_str(trimmed).with_context(|| {
            format!(
                "parsing gdp-pdf-mirror JSONL line {} in {}",
                idx + 1,
                path.display()
            )
        })?;
        if item.id.trim().is_empty() || item.question.trim().is_empty() {
            bail!(
                "gdp-pdf-mirror item at line {} has empty id or question",
                idx + 1
            );
        }
        items.push(item);
    }
    if items.is_empty() {
        bail!("gdp-pdf-mirror suite {} contains no items", path.display());
    }
    Ok((items, digest))
}

fn resolve_document_text(spec: &str, suite_dir: Option<&Path>) -> Result<String> {
    if !spec.contains('\n') && spec.len() < 512 {
        let direct = Path::new(spec);
        if direct.is_file() {
            return std::fs::read_to_string(direct)
                .with_context(|| format!("reading document {}", direct.display()));
        }
        if let Some(base) = suite_dir {
            let rel = base.join(spec);
            if rel.is_file() {
                return std::fs::read_to_string(&rel)
                    .with_context(|| format!("reading document {}", rel.display()));
            }
        }
    }
    Ok(spec.to_string())
}

/// Run the full `gdp-pdf-mirror` clean-room evaluation directly against the verified engine.
pub async fn run_gdp_mirror(cfg: &WedgeRunConfig) -> Result<WedgeReceipt> {
    if cfg.no_sandbox {
        bail!("--no-sandbox is forbidden on Frontier Wedge evaluators");
    }
    let (suite_items, suite_sha256) = load_suite(&cfg.suite)?;
    let suite_dir = cfg.suite.parent();
    let controller_sha256 = resolve_controller_sha256(cfg.controller_sha256.as_deref())?;
    let client = DirectEngineClient::connect_verified(
        &cfg.engine_url,
        &cfg.checkpoint_sha256,
        cfg.model.as_deref(),
        cfg.token.clone(),
    )
    .await?;

    let started = Instant::now();
    let mut records = Vec::with_capacity(suite_items.len());
    let mut ttfts = Vec::with_capacity(suite_items.len());
    let mut total_output_tokens = 0u64;
    let mut n_value_matched = 0usize;
    let mut n_passed = 0usize;
    let mut n_citation_total = 0usize;
    let mut n_citation_matched = 0usize;
    let mut n_infra_error = 0usize;

    for item in &suite_items {
        let doc_text = resolve_document_text(&item.document_text_or_path, suite_dir)?;
        let history = match item.history.as_deref() {
            Some(h) if !h.trim().is_empty() => format!("{h}\n\nDocument:\n{doc_text}"),
            _ => format!("Document:\n{doc_text}"),
        };

        let turn = client
            .chat_completion(
                GDP_SYSTEM_PROMPT,
                Some(&history),
                &item.question,
                cfg.hmem_mode,
                controller_sha256.as_deref(),
                cfg.temperature,
                cfg.max_tokens,
            )
            .await;

        match turn {
            Ok(out) => {
                let g = grade_response(
                    &out.content,
                    &item.expected_value,
                    item.tolerance,
                    item.expected_citation.as_deref(),
                );
                if g.value_matched {
                    n_value_matched += 1;
                }
                if g.passed {
                    n_passed += 1;
                }
                if let Some(cm) = g.citation_matched {
                    n_citation_total += 1;
                    if cm {
                        n_citation_matched += 1;
                    }
                }
                ttfts.push(out.ttft_ms);
                total_output_tokens = total_output_tokens.saturating_add(out.completion_tokens);
                records.push(WedgeItemRecord {
                    id: item.id.clone(),
                    group: Some(GDP_MIRROR_SUITE_KIND.to_string()),
                    passed: g.passed,
                    verdict: if g.passed { "pass" } else { "fail" }.to_string(),
                    infra_error: None,
                    request_id: Some(out.request_id),
                    ttft_ms: out.ttft_ms,
                    itl_ms: out.itl_ms,
                    wall_ms: out.wall_ms,
                    output_tokens: out.completion_tokens,
                    detail: g.detail,
                    citation_matched: g.citation_matched,
                    session_memory_evidence: out.session_memory_evidence,
                });
            }
            Err(err) => {
                if err
                    .downcast_ref::<crate::learning::engine_identity::Drift>()
                    .is_some()
                {
                    return Err(err);
                }
                n_infra_error += 1;
                records.push(WedgeItemRecord {
                    id: item.id.clone(),
                    group: Some(GDP_MIRROR_SUITE_KIND.to_string()),
                    passed: false,
                    verdict: "infra_error".to_string(),
                    infra_error: Some(err.to_string()),
                    request_id: None,
                    ttft_ms: 0.0,
                    itl_ms: 0.0,
                    wall_ms: 0,
                    output_tokens: 0,
                    detail: err.to_string(),
                    citation_matched: None,
                    session_memory_evidence: None,
                });
            }
        }
    }

    client.recheck().await?;
    check_dropped_sample_cap(n_infra_error, suite_items.len())?;

    let wall_time_ms = started.elapsed().as_millis() as u64;
    let n_scored = suite_items.len().saturating_sub(n_infra_error);
    let accuracy = if n_scored > 0 {
        n_passed as f64 / n_scored as f64
    } else {
        0.0
    };
    let value_accuracy = if n_scored > 0 {
        n_value_matched as f64 / n_scored as f64
    } else {
        0.0
    };
    let citation_accuracy =
        (n_citation_total > 0).then(|| n_citation_matched as f64 / n_citation_total as f64);
    let citation_wilson_ci95 =
        (n_citation_total > 0).then(|| wilson_ci_95(n_citation_matched, n_citation_total));
    let mean_ttft_ms = if !ttfts.is_empty() {
        ttfts.iter().sum::<f64>() / ttfts.len() as f64
    } else {
        0.0
    };
    let tokens_per_sec = if wall_time_ms > 0 {
        total_output_tokens as f64 / (wall_time_ms as f64 / 1000.0)
    } else {
        0.0
    };

    let metrics = GdpMirrorMetrics {
        suite_kind: GDP_MIRROR_SUITE_KIND.to_string(),
        n_total: suite_items.len(),
        n_scored,
        n_passed,
        n_value_matched,
        n_citation_total,
        n_citation_matched,
        n_infra_error,
        infra_error_rate: n_infra_error as f64 / suite_items.len() as f64,
        accuracy,
        value_accuracy,
        citation_accuracy,
        accuracy_wilson_ci95: wilson_ci_95(n_passed, n_scored),
        citation_wilson_ci95,
        median_ttft_ms: median_f64(&ttfts),
        mean_ttft_ms,
        tokens_per_sec,
        wall_time_ms,
    };

    let run_id = new_wedge_run_id(WedgeKind::GdpPdfMirror);
    let paired_vs_baseline = match cfg.baseline_receipt.as_deref() {
        Some(path) => Some(pair_with_baseline(&run_id, &records, path)?),
        None => None,
    };

    Ok(WedgeReceipt {
        schema_version: WEDGE_RECEIPT_SCHEMA.to_string(),
        run_id,
        generated_at: Utc::now().to_rfc3339(),
        wedge: WedgeKind::GdpPdfMirror.as_str().to_string(),
        suite_kind: GDP_MIRROR_SUITE_KIND.to_string(),
        suite_path: cfg.suite.display().to_string(),
        suite_sha256,
        study_id: cfg.study.clone(),
        visibility: "private".to_string(),
        trainable: false,
        publishable: false,
        confined: true,
        sandbox_runtime: None,
        hmem_mode: cfg.hmem_mode.as_str().to_string(),
        engine: client.stamp(cfg.hmem_mode),
        metrics: serde_json::to_value(&metrics)?,
        paired_vs_baseline,
        items: records,
    })
}
