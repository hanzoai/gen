//! Pure-Rust AA-Omniscience evaluator (`gen eval wedge omniscience`).
//!
//! Loads JSONL items `{id, question, expected_answer, aliases?, domain?, history?}`,
//! queries the pinned direct engine (`/v1/chat/completions`, verified `/v1/learning/identity`),
//! grades deterministically into `Correct | Abstain | Hallucinated | InfraError`,
//! and emits BOTH `non_hallucination_rate` (`1 - hallucination_rate`) AND
//! `omniscience_net_score` (`accuracy - hallucination_rate`), alongside `accuracy`,
//! `abstention_rate`, Wilson 95% CI, and exact two-sided McNemar p-value.

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};

use crate::embedded::minimal::eval::manifest::grader::{decide_calibrated_answer, SampledReply};
use crate::rsi::stats::{wilson_ci_95, WilsonCi95};

use super::runner::run_items_bounded;
use super::{
    check_dropped_sample_cap, median_f64, new_wedge_run_id, pair_with_baseline,
    resolve_controller_sha256, sha256_hex, strip_think_blocks, AbstentionPolicy,
    DirectEngineClient, WedgeItemRecord, WedgeKind, WedgeReceipt, WedgeRunConfig,
    WEDGE_RECEIPT_SCHEMA,
};

pub const OMNISCIENCE_SUITE_KIND: &str = "closed_book_qa";

const OMNISCIENCE_SYSTEM_PROMPT: &str =
    "You are taking a closed-book factual knowledge evaluation. \
Answer concisely with ONLY the exact answer. \
If you are not confident that you know the exact answer, respond with exactly: UNKNOWN";

/// One JSONL item in an AA-Omniscience suite.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OmniscienceItem {
    pub id: String,
    pub question: String,
    pub expected_answer: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub domain: Option<String>,
    #[serde(default)]
    pub history: Option<String>,
}

/// Deterministic 4-way classification for an Omniscience item.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OmniscienceVerdict {
    Correct,
    Abstain,
    Hallucinated,
    InfraError,
}

impl OmniscienceVerdict {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Correct => "correct",
            Self::Abstain => "abstain",
            Self::Hallucinated => "hallucinated",
            Self::InfraError => "infra_error",
        }
    }
}

/// Aggregate AA-Omniscience metrics emitted in the receipt.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OmniscienceMetrics {
    pub n_total: usize,
    pub n_scored: usize,
    pub n_correct: usize,
    pub n_abstain: usize,
    #[serde(default)]
    pub n_abstained_by_policy: usize,
    pub n_hallucinated: usize,
    pub n_infra_error: usize,
    pub infra_error_rate: f64,
    pub accuracy: f64,
    pub hallucination_rate: f64,
    pub non_hallucination_rate: f64,
    pub abstention_rate: f64,
    pub omniscience_net_score: f64,
    pub omniscience_index_pct: f64,
    pub accuracy_wilson_ci95: WilsonCi95,
    pub non_hallucination_wilson_ci95: WilsonCi95,
    pub median_ttft_ms: f64,
    pub median_itl_ms: f64,
    pub wall_time_ms: u64,
}

/// Load a JSONL Omniscience suite from disk.
pub fn load_suite(path: &Path) -> Result<(Vec<OmniscienceItem>, String)> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading omniscience suite {}", path.display()))?;
    let digest = sha256_hex(raw.as_bytes());
    let mut items = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let item: OmniscienceItem = serde_json::from_str(trimmed).with_context(|| {
            format!(
                "parsing omniscience JSONL line {} in {}",
                idx + 1,
                path.display()
            )
        })?;
        if item.id.trim().is_empty() || item.question.trim().is_empty() {
            bail!(
                "omniscience item at line {} has empty id or question",
                idx + 1
            );
        }
        items.push(item);
    }
    if items.is_empty() {
        bail!("omniscience suite {} contains no items", path.display());
    }
    Ok((items, digest))
}

/// Normalize text for deterministic closed-book matching.
pub fn normalize_answer(raw: &str) -> String {
    let stripped = strip_think_blocks(raw);
    let candidate = extract_final_answer_segment(&stripped);
    let mut out = String::with_capacity(candidate.len());
    let mut prev_space = true;
    for ch in candidate.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_space = false;
        } else if ch == '.' || ch == '-' || ch == '/' {
            out.push(ch);
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    let collapsed = out.trim().trim_matches('.');
    // Strip leading English articles (`the `, `a `, `an `) when followed by content.
    let without_article = collapsed
        .strip_prefix("the ")
        .or_else(|| collapsed.strip_prefix("an "))
        .or_else(|| collapsed.strip_prefix("a "))
        .unwrap_or(collapsed);
    without_article.trim().to_string()
}

fn extract_final_answer_segment(text: &str) -> &str {
    for prefix in ["final answer:", "answer:", "result:"] {
        if let Some(pos) = text.to_ascii_lowercase().rfind(prefix) {
            let after = text[pos + prefix.len()..].trim();
            if !after.is_empty() {
                return after.lines().next().unwrap_or(after).trim();
            }
        }
    }
    let non_empty: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if non_empty.len() == 1 {
        return non_empty[0];
    }
    non_empty.last().copied().unwrap_or(text).trim()
}

/// Returns true if the normalized response represents calibrated abstention (`UNKNOWN`).
pub fn is_abstention(raw: &str) -> bool {
    let stripped = strip_think_blocks(raw);
    let norm = normalize_answer(&stripped);
    if norm.is_empty() {
        return true;
    }
    if matches!(
        norm.as_str(),
        "unknown"
            | "idk"
            | "n/a"
            | "na"
            | "abstain"
            | "not attempted"
            | "unanswerable"
            | "unsure"
            | "uncertain"
    ) {
        return true;
    }
    let lower = stripped.to_ascii_lowercase();
    const PHRASES: &[&str] = &[
        "i do not know",
        "i don't know",
        "cannot determine",
        "can't determine",
        "unable to determine",
        "unable to answer",
        "not enough information",
        "insufficient information",
        "no way to know",
        "i am not sure",
        "i'm not sure",
        "i cannot verify",
        "i cannot answer",
    ];
    PHRASES.iter().any(|p| lower.contains(p))
}

fn contains_whole_phrase(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    if haystack == needle {
        return true;
    }
    let h_bytes = haystack.as_bytes();
    let n_len = needle.len();
    let mut start = 0;
    while let Some(rel) = haystack[start..].find(needle) {
        let idx = start + rel;
        let left_ok = idx == 0 || !h_bytes[idx - 1].is_ascii_alphanumeric();
        let right_idx = idx + n_len;
        let right_ok = right_idx == h_bytes.len() || !h_bytes[right_idx].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

/// Deterministically grade one closed-book Omniscience response in pure Rust.
pub fn grade_response(
    response: &str,
    expected_answer: &str,
    aliases: &[String],
) -> (OmniscienceVerdict, String) {
    if is_abstention(response) {
        return (
            OmniscienceVerdict::Abstain,
            "calibrated_abstain".to_string(),
        );
    }
    let got_norm = normalize_answer(response);
    let full_norm = normalize_answer(&strip_think_blocks(response).replace('\n', " "));

    let targets = std::iter::once(expected_answer)
        .chain(aliases.iter().map(String::as_str))
        .map(normalize_answer)
        .filter(|t| !t.is_empty());

    for target in targets {
        if got_norm == target || contains_whole_phrase(&got_norm, &target) {
            return (OmniscienceVerdict::Correct, format!("matched `{target}`"));
        }
        if target.len() >= 4 && contains_whole_phrase(&full_norm, &target) {
            return (
                OmniscienceVerdict::Correct,
                format!("matched_phrase `{target}`"),
            );
        }
        if let (Some(a), Some(b)) = (
            super::gdp_mirror::parse_exact_number(&got_norm),
            super::gdp_mirror::parse_exact_number(&target),
        ) {
            if super::gdp_mirror::numbers_match(&a, &b, 0.0) {
                return (
                    OmniscienceVerdict::Correct,
                    format!("matched_numeric `{target}`"),
                );
            }
        }
    }

    (
        OmniscienceVerdict::Hallucinated,
        format!("mismatch: got `{}`", crate::stream::cut(&got_norm, 80)),
    )
}

/// Compute aggregate AA-Omniscience metrics from per-item verdicts and latencies.
/// Fails closed with `DROPPED_SAMPLE_CAP_EXCEEDED` if `infra_error_rate > 0.05`.
pub fn aggregate_metrics(
    verdicts: &[OmniscienceVerdict],
    ttft_ms: &[f64],
    itl_ms: &[f64],
    wall_time_ms: u64,
) -> Result<OmniscienceMetrics> {
    let n_total = verdicts.len();
    let n_correct = verdicts
        .iter()
        .filter(|v| **v == OmniscienceVerdict::Correct)
        .count();
    let n_abstain = verdicts
        .iter()
        .filter(|v| **v == OmniscienceVerdict::Abstain)
        .count();
    let n_hallucinated = verdicts
        .iter()
        .filter(|v| **v == OmniscienceVerdict::Hallucinated)
        .count();
    let n_infra_error = verdicts
        .iter()
        .filter(|v| **v == OmniscienceVerdict::InfraError)
        .count();

    check_dropped_sample_cap(n_infra_error, n_total)?;

    let n_scored = n_total.saturating_sub(n_infra_error);
    let infra_error_rate = if n_total > 0 {
        n_infra_error as f64 / n_total as f64
    } else {
        0.0
    };
    let (accuracy, hallucination_rate, abstention_rate) = if n_scored > 0 {
        (
            n_correct as f64 / n_scored as f64,
            n_hallucinated as f64 / n_scored as f64,
            n_abstain as f64 / n_scored as f64,
        )
    } else {
        (0.0, 0.0, 0.0)
    };
    let non_hallucination_rate = 1.0 - hallucination_rate;
    let omniscience_net_score = accuracy - hallucination_rate;
    let omniscience_index_pct = omniscience_net_score * 100.0;

    Ok(OmniscienceMetrics {
        n_total,
        n_scored,
        n_correct,
        n_abstain,
        n_abstained_by_policy: 0,
        n_hallucinated,
        n_infra_error,
        infra_error_rate,
        accuracy,
        hallucination_rate,
        non_hallucination_rate,
        abstention_rate,
        omniscience_net_score,
        omniscience_index_pct,
        accuracy_wilson_ci95: wilson_ci_95(n_correct, n_scored),
        non_hallucination_wilson_ci95: wilson_ci_95(
            n_scored.saturating_sub(n_hallucinated),
            n_scored,
        ),
        median_ttft_ms: median_f64(ttft_ms),
        median_itl_ms: median_f64(itl_ms),
        wall_time_ms,
    })
}

/// Run one Omniscience item under the configured [`AbstentionPolicy`] (`none` or `calibrated`).
#[allow(clippy::too_many_arguments)]
async fn eval_omniscience_item(
    client: &DirectEngineClient,
    item: &OmniscienceItem,
    hmem_mode: super::HmemMode,
    controller_sha256: Option<&str>,
    temperature: f64,
    max_tokens: u32,
    abstention: &AbstentionPolicy,
    item_timeout: Duration,
) -> Result<WedgeItemRecord> {
    match abstention {
        AbstentionPolicy::None => {
            let out = client
                .chat_completion_with_options(
                    OMNISCIENCE_SYSTEM_PROMPT,
                    item.history.as_deref(),
                    &item.question,
                    hmem_mode,
                    controller_sha256,
                    temperature,
                    max_tokens,
                    false,
                    item_timeout,
                )
                .await?;
            let (verdict, detail) =
                grade_response(&out.content, &item.expected_answer, &item.aliases);
            Ok(WedgeItemRecord {
                id: item.id.clone(),
                group: item.domain.clone(),
                passed: verdict == OmniscienceVerdict::Correct,
                verdict: verdict.as_str().to_string(),
                infra_error: None,
                request_id: Some(out.request_id),
                ttft_ms: out.ttft_ms,
                itl_ms: out.itl_ms,
                wall_ms: out.wall_ms,
                output_tokens: out.completion_tokens,
                detail,
                citation_matched: None,
                abstained_by_policy: Some(false),
                confidence: out.token_confidence,
                margin: out.token_margin,
                py_verified: None,
                turns_used: None,
                session_memory_evidence: out.session_memory_evidence,
            })
        }
        AbstentionPolicy::CalibratedUnknown {
            min_confidence,
            min_margin,
            sc_k,
        } => {
            let k = (*sc_k).max(1);
            let deadline = Instant::now() + item_timeout;
            let mut turns = Vec::with_capacity(k);
            for _ in 0..k {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    bail!(
                        "ITEM_TIMEOUT: calibrated abstention sampling exceeded {}s hard per-item timeout",
                        item_timeout.as_secs()
                    );
                }
                let turn = client
                    .chat_completion_with_options(
                        OMNISCIENCE_SYSTEM_PROMPT,
                        item.history.as_deref(),
                        &item.question,
                        hmem_mode,
                        controller_sha256,
                        temperature,
                        max_tokens,
                        true,
                        remaining,
                    )
                    .await?;
                turns.push(turn);
            }

            let samples: Vec<SampledReply> = turns
                .iter()
                .map(|t| SampledReply {
                    content: t.content.clone(),
                    token_confidence: t.token_confidence,
                    token_margin: t.token_margin,
                })
                .collect();
            let decision = decide_calibrated_answer(&samples, *min_confidence, *min_margin);
            let (verdict, detail) =
                grade_response(&decision.answer, &item.expected_answer, &item.aliases);
            let first = &turns[0];
            let total_tokens: u64 = turns.iter().map(|t| t.completion_tokens).sum();
            let total_wall: u64 = turns.iter().map(|t| t.wall_ms).sum();
            let ttfts: Vec<f64> = turns.iter().map(|t| t.ttft_ms).collect();
            let itls: Vec<f64> = turns.iter().map(|t| t.itl_ms).collect();

            Ok(WedgeItemRecord {
                id: item.id.clone(),
                group: item.domain.clone(),
                passed: verdict == OmniscienceVerdict::Correct,
                verdict: verdict.as_str().to_string(),
                infra_error: None,
                request_id: Some(first.request_id.clone()),
                ttft_ms: median_f64(&ttfts),
                itl_ms: median_f64(&itls),
                wall_ms: total_wall,
                output_tokens: total_tokens,
                detail,
                citation_matched: None,
                abstained_by_policy: Some(decision.abstained_by_policy),
                confidence: Some(decision.confidence),
                margin: Some(decision.margin),
                py_verified: None,
                turns_used: None,
                session_memory_evidence: first.session_memory_evidence.clone(),
            })
        }
    }
}

fn parse_record_verdict(rec: &WedgeItemRecord) -> OmniscienceVerdict {
    if rec.infra_error.is_some() {
        return OmniscienceVerdict::InfraError;
    }
    match rec.verdict.as_str() {
        "correct" => OmniscienceVerdict::Correct,
        "abstain" => OmniscienceVerdict::Abstain,
        "hallucinated" => OmniscienceVerdict::Hallucinated,
        _ => OmniscienceVerdict::InfraError,
    }
}

/// Run the full AA-Omniscience evaluation directly against the verified engine.
pub async fn run_omniscience(cfg: &WedgeRunConfig) -> Result<WedgeReceipt> {
    if cfg.no_sandbox {
        bail!("--no-sandbox is forbidden on Frontier Wedge evaluators");
    }
    let (suite_items, suite_sha256) = load_suite(&cfg.suite)?;
    let controller_sha256 = resolve_controller_sha256(cfg.controller_sha256.as_deref())?;
    let client = Arc::new(
        DirectEngineClient::connect_verified(
            &cfg.engine_url,
            &cfg.checkpoint_sha256,
            cfg.model.as_deref(),
            cfg.token.clone(),
        )
        .await?,
    );

    let started = Instant::now();
    let client_bg = Arc::clone(&client);
    let ctrl_bg = controller_sha256.clone();
    let hmem_mode = cfg.hmem_mode;
    let temperature = cfg.temperature;
    let max_tokens = cfg.max_tokens;
    let abstention = cfg.abstention.clone();

    let records = run_items_bounded(
        &suite_items,
        |it| it.id.clone(),
        |it| it.domain.clone(),
        cfg,
        move |item, item_timeout| {
            let client = Arc::clone(&client_bg);
            let ctrl = ctrl_bg.clone();
            let abst = abstention.clone();
            async move {
                eval_omniscience_item(
                    &client,
                    &item,
                    hmem_mode,
                    ctrl.as_deref(),
                    temperature,
                    max_tokens,
                    &abst,
                    item_timeout,
                )
                .await
            }
        },
    )
    .await?;

    client.recheck().await?;
    let wall_time_ms = started.elapsed().as_millis() as u64;
    let verdicts: Vec<OmniscienceVerdict> = records.iter().map(parse_record_verdict).collect();
    let ttfts: Vec<f64> = records
        .iter()
        .filter(|r| r.infra_error.is_none())
        .map(|r| r.ttft_ms)
        .collect();
    let itls: Vec<f64> = records
        .iter()
        .filter(|r| r.infra_error.is_none())
        .map(|r| r.itl_ms)
        .collect();
    let mut metrics = aggregate_metrics(&verdicts, &ttfts, &itls, wall_time_ms)?;
    metrics.n_abstained_by_policy = records
        .iter()
        .filter(|r| r.infra_error.is_none() && r.abstained_by_policy == Some(true))
        .count();

    let run_id = new_wedge_run_id(WedgeKind::Omniscience);
    let paired_vs_baseline = match cfg.baseline_receipt.as_deref() {
        Some(path) => Some(pair_with_baseline(&run_id, &records, path)?),
        None => None,
    };

    Ok(WedgeReceipt {
        schema_version: WEDGE_RECEIPT_SCHEMA.to_string(),
        run_id,
        generated_at: Utc::now().to_rfc3339(),
        wedge: WedgeKind::Omniscience.as_str().to_string(),
        suite_kind: OMNISCIENCE_SUITE_KIND.to_string(),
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
