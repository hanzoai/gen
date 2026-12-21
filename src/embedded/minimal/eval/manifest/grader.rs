//! Pure graders, calibrated `UNKNOWN` abstention logic, and `hanzo-rsi` stats adapters.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{bail, Context, Result};
use hanzo_rsi::eval_tool::{exact_mcnemar_p_value, wilson_ci};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::wedges::omniscience::{
    grade_response as grade_omniscience, is_abstention, normalize_answer, OmniscienceVerdict,
};
use crate::wedges::strip_think_blocks;

use super::super::ablation::stats::Z_95;
use super::{DatasetItem, GraderKind, ItemVerdict, ManifestItemRecord};

/// Deterministic grading outcome for a single item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GradeOutcome {
    pub passed: bool,
    pub verdict: ItemVerdict,
    pub detail: String,
}

/// Wilson 95% confidence interval computed directly via `hanzo_rsi::eval_tool::wilson_ci`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WilsonCi {
    pub passes: usize,
    pub total: usize,
    pub rate: f64,
    pub lower: f64,
    pub upper: f64,
}

/// Exact Wilson 95% CI backed by `hanzo_rsi::eval_tool::wilson_ci`.
pub fn wilson_95(passes: usize, total: usize) -> WilsonCi {
    if total == 0 {
        return WilsonCi {
            passes: 0,
            total: 0,
            rate: 0.0,
            lower: 0.0,
            upper: 1.0,
        };
    }
    let clamped = passes.min(total);
    let (lower, upper) = wilson_ci(clamped as u64, total as u64, Z_95).unwrap_or((0.0, 1.0));
    WilsonCi {
        passes: clamped,
        total,
        rate: clamped as f64 / total as f64,
        lower,
        upper,
    }
}

/// Exact paired McNemar comparison backed by `hanzo_rsi::eval_tool::exact_mcnemar_p_value`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManifestBaselineComparison {
    pub baseline_run_id: String,
    pub paired_items: usize,
    pub n11_both_pass: u64,
    pub b_baseline_only: u64,
    pub c_candidate_only: u64,
    pub n00_both_fail: u64,
    pub delta_pp: f64,
    pub exact_mcnemar_p: f64,
}

/// One sampled model reply with optional logprob confidence/margin statistics.
#[derive(Debug, Clone)]
pub struct SampledReply {
    pub content: String,
    pub token_confidence: Option<f64>,
    pub token_margin: Option<f64>,
}

/// Output of the calibrated `UNKNOWN` abstention policy.
#[derive(Debug, Clone, PartialEq)]
pub struct AbstentionDecision {
    pub answer: String,
    pub abstained_by_policy: bool,
    pub confidence: f64,
    pub margin: f64,
}

/// Extract `(mean_token_prob, mean_top1_top2_margin)` from an OpenAI-compatible `logprobs` object.
pub fn extract_logprob_stats(logprobs: Option<&Value>) -> (Option<f64>, Option<f64>) {
    let Some(content) = logprobs
        .and_then(|v| v.get("content"))
        .and_then(Value::as_array)
    else {
        return (None, None);
    };
    let mut probs = Vec::new();
    let mut margins = Vec::new();
    for entry in content {
        let Some(lp) = entry.get("logprob").and_then(Value::as_f64) else {
            continue;
        };
        if !lp.is_finite() {
            continue;
        }
        let p1 = lp.exp().clamp(0.0, 1.0);
        probs.push(p1);
        if let Some(tops) = entry.get("top_logprobs").and_then(Value::as_array) {
            let mut top_ps: Vec<f64> = tops
                .iter()
                .filter_map(|t| t.get("logprob").and_then(Value::as_f64))
                .filter(|x| x.is_finite())
                .map(|x| x.exp().clamp(0.0, 1.0))
                .collect();
            top_ps.sort_by(|a, b| b.total_cmp(a));
            if top_ps.len() >= 2 {
                margins.push((top_ps[0] - top_ps[1]).clamp(0.0, 1.0));
            }
        }
    }
    let conf = (!probs.is_empty()).then(|| probs.iter().sum::<f64>() / probs.len() as f64);
    let margin = (!margins.is_empty()).then(|| margins.iter().sum::<f64>() / margins.len() as f64);
    (conf, margin)
}

/// Apply calibrated `UNKNOWN` abstention across `sc_k` samples using consensus voting + logprobs.
pub fn decide_calibrated_answer(
    samples: &[SampledReply],
    min_confidence: f64,
    min_margin: f64,
) -> AbstentionDecision {
    if samples.is_empty() {
        return AbstentionDecision {
            answer: "UNKNOWN".to_string(),
            abstained_by_policy: true,
            confidence: 0.0,
            margin: 0.0,
        };
    }

    if samples.len() == 1 {
        let s = &samples[0];
        if is_abstention(&s.content) {
            return AbstentionDecision {
                answer: "UNKNOWN".to_string(),
                abstained_by_policy: false,
                confidence: s.token_confidence.unwrap_or(0.0),
                margin: s.token_margin.unwrap_or(0.0),
            };
        }
        let conf = s.token_confidence.unwrap_or(1.0);
        let margin = s.token_margin.unwrap_or(1.0);
        if conf + 1e-12 < min_confidence || margin + 1e-12 < min_margin {
            return AbstentionDecision {
                answer: "UNKNOWN".to_string(),
                abstained_by_policy: true,
                confidence: conf,
                margin,
            };
        }
        return AbstentionDecision {
            answer: s.content.clone(),
            abstained_by_policy: false,
            confidence: conf,
            margin,
        };
    }

    // Self-consistency voting across k > 1 samples.
    struct VoteBucket {
        key: String,
        count: usize,
        raw: String,
        confs: Vec<f64>,
        margins: Vec<f64>,
    }

    let k = samples.len() as f64;
    let mut counts: BTreeMap<String, VoteBucket> = BTreeMap::new();
    for s in samples {
        let key = if is_abstention(&s.content) {
            "__abstain__".to_string()
        } else {
            normalize_answer(&s.content)
        };
        let entry = counts.entry(key.clone()).or_insert_with(|| VoteBucket {
            key,
            count: 0,
            raw: s.content.clone(),
            confs: Vec::new(),
            margins: Vec::new(),
        });
        entry.count += 1;
        if let Some(c) = s.token_confidence {
            entry.confs.push(c);
        }
        if let Some(m) = s.token_margin {
            entry.margins.push(m);
        }
    }

    let mut ranked: Vec<VoteBucket> = counts.into_values().collect();
    ranked.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.key.cmp(&b.key)));

    let top = &ranked[0];
    let c1 = top.count;
    let c2 = ranked.get(1).map(|r| r.count).unwrap_or(0);
    let sc_conf = c1 as f64 / k;
    let sc_margin = (c1 as f64 - c2 as f64) / k;
    let lp_conf =
        (!top.confs.is_empty()).then(|| top.confs.iter().sum::<f64>() / top.confs.len() as f64);
    let lp_margin = (!top.margins.is_empty())
        .then(|| top.margins.iter().sum::<f64>() / top.margins.len() as f64);

    let confidence = lp_conf.map(|lp| sc_conf.min(lp)).unwrap_or(sc_conf);
    let margin = lp_margin.map(|lp| sc_margin.min(lp)).unwrap_or(sc_margin);

    if top.key == "__abstain__" {
        return AbstentionDecision {
            answer: "UNKNOWN".to_string(),
            abstained_by_policy: false,
            confidence,
            margin,
        };
    }

    if confidence + 1e-12 < min_confidence || margin + 1e-12 < min_margin {
        return AbstentionDecision {
            answer: "UNKNOWN".to_string(),
            abstained_by_policy: true,
            confidence,
            margin,
        };
    }

    AbstentionDecision {
        answer: top.raw.clone(),
        abstained_by_policy: false,
        confidence,
        margin,
    }
}

/// Grade one item deterministically according to [`GraderKind`].
pub fn grade_item(grader: GraderKind, item: &DatasetItem, response: &str) -> GradeOutcome {
    match grader {
        GraderKind::ExactMatch => grade_exact_match(item, response),
        GraderKind::ContainsToken => grade_contains_token(item, response),
        GraderKind::FourClassOmniscience => {
            let expected = item.expected.as_deref().unwrap_or("");
            let (v, detail) = grade_omniscience(response, expected, &item.aliases);
            let (passed, verdict) = match v {
                OmniscienceVerdict::Correct => (true, ItemVerdict::Correct),
                OmniscienceVerdict::Abstain => (false, ItemVerdict::Abstain),
                OmniscienceVerdict::Hallucinated => (false, ItemVerdict::Hallucinated),
                OmniscienceVerdict::InfraError => (false, ItemVerdict::InfraError),
            };
            GradeOutcome {
                passed,
                verdict,
                detail,
            }
        }
        GraderKind::JsonSchema => grade_json_schema(item, response),
    }
}

fn grade_exact_match(item: &DatasetItem, response: &str) -> GradeOutcome {
    let got = normalize_answer(response);
    let targets = item
        .expected
        .iter()
        .chain(item.aliases.iter())
        .map(|s| normalize_answer(s))
        .filter(|s| !s.is_empty());
    for target in targets {
        if got == target {
            return GradeOutcome {
                passed: true,
                verdict: ItemVerdict::Correct,
                detail: format!("exact_match `{target}`"),
            };
        }
    }
    GradeOutcome {
        passed: false,
        verdict: ItemVerdict::Wrong,
        detail: format!("exact_match miss: got `{}`", crate::stream::cut(&got, 80)),
    }
}

fn grade_contains_token(item: &DatasetItem, response: &str) -> GradeOutcome {
    let cleaned = strip_think_blocks(response).to_ascii_lowercase();
    let targets = item
        .expected
        .iter()
        .chain(item.aliases.iter())
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());
    for token in targets {
        if contains_token_boundary(&cleaned, &token) {
            return GradeOutcome {
                passed: true,
                verdict: ItemVerdict::Correct,
                detail: format!("contains_token `{token}`"),
            };
        }
    }
    GradeOutcome {
        passed: false,
        verdict: ItemVerdict::Wrong,
        detail: format!(
            "contains_token miss: got `{}`",
            crate::stream::cut(cleaned.trim(), 80)
        ),
    }
}

fn contains_token_boundary(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    let hb = haystack.as_bytes();
    let nlen = needle.len();
    let mut start = 0;
    while let Some(rel) = haystack[start..].find(needle) {
        let idx = start + rel;
        let left_ok = idx == 0 || !hb[idx - 1].is_ascii_alphanumeric();
        let right_idx = idx + nlen;
        let right_ok = right_idx == hb.len() || !hb[right_idx].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

fn grade_json_schema(item: &DatasetItem, response: &str) -> GradeOutcome {
    let cleaned = extract_json_payload(&strip_think_blocks(response));
    let parsed: Value = match serde_json::from_str(&cleaned) {
        Ok(v) => v,
        Err(err) => {
            return GradeOutcome {
                passed: false,
                verdict: ItemVerdict::Wrong,
                detail: format!("invalid JSON: {err}"),
            };
        }
    };
    let Some(schema) = item.schema.as_ref() else {
        return GradeOutcome {
            passed: true,
            verdict: ItemVerdict::Correct,
            detail: "valid_json".to_string(),
        };
    };
    match validate_json_schema(&parsed, schema, "$") {
        Ok(()) => GradeOutcome {
            passed: true,
            verdict: ItemVerdict::Correct,
            detail: "json_schema_valid".to_string(),
        },
        Err(reason) => GradeOutcome {
            passed: false,
            verdict: ItemVerdict::Wrong,
            detail: format!("json_schema_invalid: {reason}"),
        },
    }
}

fn extract_json_payload(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some(start) = trimmed.find("```json") {
        let rest = &trimmed[start + "```json".len()..];
        if let Some(end) = rest.find("```") {
            return rest[..end].trim().to_string();
        }
    }
    if let Some(start) = trimmed.find("```") {
        let rest = &trimmed[start + 3..];
        let rest = rest.split_once('\n').map(|(_, tail)| tail).unwrap_or(rest);
        if let Some(end) = rest.find("```") {
            return rest[..end].trim().to_string();
        }
    }
    trimmed.to_string()
}

fn validate_json_schema(
    value: &Value,
    schema: &Value,
    path: &str,
) -> std::result::Result<(), String> {
    let Some(s) = schema.as_object() else {
        return Ok(());
    };

    if let Some(ty) = s.get("type") {
        let matches = match ty {
            Value::String(t) => json_type_matches(value, t),
            Value::Array(arr) => arr
                .iter()
                .filter_map(Value::as_str)
                .any(|t| json_type_matches(value, t)),
            _ => true,
        };
        if !matches {
            return Err(format!("{path}: type mismatch (expected {ty})"));
        }
    }

    if let Some(allowed) = s.get("enum").and_then(Value::as_array) {
        if !allowed.iter().any(|v| v == value) {
            return Err(format!("{path}: value not in enum"));
        }
    }

    if let Some(obj) = value.as_object() {
        if let Some(req) = s.get("required").and_then(Value::as_array) {
            for r in req.iter().filter_map(Value::as_str) {
                if !obj.contains_key(r) {
                    return Err(format!("{path}: missing required field '{r}'"));
                }
            }
        }
        let props = s.get("properties").and_then(Value::as_object);
        if let Some(pmap) = props {
            for (k, sub) in pmap {
                if let Some(v) = obj.get(k) {
                    validate_json_schema(v, sub, &format!("{path}.{k}"))?;
                }
            }
        }
        if let Some(addl) = s.get("additionalProperties") {
            for (k, v) in obj {
                if props.is_some_and(|p| p.contains_key(k)) {
                    continue;
                }
                match addl {
                    Value::Bool(false) => {
                        return Err(format!("{path}: unexpected additional property '{k}'"));
                    }
                    Value::Object(_) => {
                        validate_json_schema(v, addl, &format!("{path}.{k}"))?;
                    }
                    _ => {}
                }
            }
        }
    }

    if let Some(arr) = value.as_array() {
        if let Some(min) = s.get("minItems").and_then(Value::as_u64) {
            if (arr.len() as u64) < min {
                return Err(format!("{path}: len {} < minItems {min}", arr.len()));
            }
        }
        if let Some(max) = s.get("maxItems").and_then(Value::as_u64) {
            if (arr.len() as u64) > max {
                return Err(format!("{path}: len {} > maxItems {max}", arr.len()));
            }
        }
        if let Some(item_schema) = s.get("items") {
            for (idx, elem) in arr.iter().enumerate() {
                validate_json_schema(elem, item_schema, &format!("{path}[{idx}]"))?;
            }
        }
    }

    if let Some(text) = value.as_str() {
        let len = text.chars().count() as u64;
        if let Some(min) = s.get("minLength").and_then(Value::as_u64) {
            if len < min {
                return Err(format!("{path}: length {len} < minLength {min}"));
            }
        }
        if let Some(max) = s.get("maxLength").and_then(Value::as_u64) {
            if len > max {
                return Err(format!("{path}: length {len} > maxLength {max}"));
            }
        }
    }

    if let Some(n) = value.as_f64() {
        if let Some(min) = s.get("minimum").and_then(Value::as_f64) {
            if n < min {
                return Err(format!("{path}: {n} < minimum {min}"));
            }
        }
        if let Some(max) = s.get("maximum").and_then(Value::as_f64) {
            if n > max {
                return Err(format!("{path}: {n} > maximum {max}"));
            }
        }
    }

    Ok(())
}

fn json_type_matches(v: &Value, expected: &str) -> bool {
    match expected {
        "object" => v.is_object(),
        "array" => v.is_array(),
        "string" => v.is_string(),
        "boolean" => v.is_boolean(),
        "null" => v.is_null(),
        "integer" => v.is_i64() || v.is_u64(),
        "number" => v.is_number(),
        _ => false,
    }
}

/// Pair scored candidate items against a baseline receipt JSON file using `hanzo_rsi::eval_tool::exact_mcnemar_p_value`.
pub fn pair_with_baseline_file(
    candidate_run_id: &str,
    candidate_items: &[ManifestItemRecord],
    baseline_path: &Path,
) -> Result<ManifestBaselineComparison> {
    let raw = std::fs::read_to_string(baseline_path)
        .with_context(|| format!("reading baseline receipt '{}'", baseline_path.display()))?;
    let val: Value = serde_json::from_str(&raw)
        .with_context(|| format!("parsing baseline receipt '{}'", baseline_path.display()))?;
    pair_with_baseline_value(candidate_run_id, candidate_items, &val)
}

/// Pure paired McNemar comparison against a parsed baseline receipt JSON value
/// (compatible with both `VerifiedReceipt` and `WedgeReceipt`).
pub fn pair_with_baseline_value(
    candidate_run_id: &str,
    candidate_items: &[ManifestItemRecord],
    baseline: &Value,
) -> Result<ManifestBaselineComparison> {
    let baseline_run_id = baseline
        .get("run_id")
        .or_else(|| baseline.get("runId"))
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| anyhow::anyhow!("baseline receipt missing run_id"))?;
    if baseline_run_id == candidate_run_id {
        bail!("SELF_PAIRED_REFUSAL: baseline run_id '{baseline_run_id}' equals candidate run_id");
    }

    let base_items = baseline
        .get("items")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("baseline receipt missing items array"))?;

    let mut base_map: BTreeMap<&str, bool> = BTreeMap::new();
    for it in base_items {
        let Some(id) = it.get("id").and_then(Value::as_str) else {
            continue;
        };
        let has_infra = it.get("infra_error").is_some_and(|v| !v.is_null())
            || it.get("verdict").and_then(Value::as_str) == Some("infra_error");
        if has_infra {
            continue;
        }
        if let Some(passed) = it.get("passed").and_then(Value::as_bool) {
            base_map.insert(id, passed);
        }
    }

    let (mut n11, mut b, mut c, mut n00) = (0u64, 0u64, 0u64, 0u64);
    for cand in candidate_items
        .iter()
        .filter(|it| it.verdict != ItemVerdict::InfraError)
    {
        let Some(&base_pass) = base_map.get(cand.id.as_str()) else {
            continue;
        };
        match (base_pass, cand.passed) {
            (true, true) => n11 += 1,
            (true, false) => b += 1,
            (false, true) => c += 1,
            (false, false) => n00 += 1,
        }
    }

    let paired = (n11 + b + c + n00) as usize;
    let delta_pp = if paired > 0 {
        ((c as f64 - b as f64) / paired as f64) * 100.0
    } else {
        0.0
    };
    let exact_mcnemar_p = exact_mcnemar_p_value(b, c);

    Ok(ManifestBaselineComparison {
        baseline_run_id: baseline_run_id.to_string(),
        paired_items: paired,
        n11_both_pass: n11,
        b_baseline_only: b,
        c_candidate_only: c,
        n00_both_fail: n00,
        delta_pp,
        exact_mcnemar_p,
    })
}
