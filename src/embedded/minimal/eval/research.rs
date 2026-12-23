//! Auto-filing of completed `hanzo eval run --study <id>` receipts into the
//! canonical Hanzo Science Ledger (`POST /v1/research/runs`, private by default)
//! so every native eval lands immediately on `https://hanzo.app/science`.

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::time::Duration;

use super::cloud::{check_cloud_egress_env, resolve_cloud_auth};
use super::EvalReceipt;

/// Build the canonical `/v1/research/runs` JSON body for one `EvalReceipt`.
pub(super) fn build_research_run_payload(receipt: &EvalReceipt, study: &str) -> Value {
    let primary = receipt.profiles.first();
    let (passed, total, infra_errors, turns, tool_calls, in_tok, cached_tok) = match primary {
        Some(p) => (
            p.passed,
            p.total,
            p.infra_errors,
            p.tasks.iter().map(|t| t.turns).sum::<u64>(),
            p.total_tool_calls,
            p.total_input_tokens,
            p.total_cached_tokens,
        ),
        None => (0, 0, 0, 0, 0, 0, 0),
    };
    let pass_rate = if total > 0 {
        ((passed as f64 / total as f64) * 10_000.0).round() / 10_000.0
    } else {
        0.0
    };
    let cache_rate = if in_tok > 0 {
        ((cached_tok as f64 / in_tok as f64) * 10_000.0).round() / 10_000.0
    } else {
        0.0
    };
    let profile_name = primary.map(|p| p.profile.as_str()).unwrap_or("minimal");
    let active_policy = receipt.inference_policy.filter(|p| !p.is_empty());
    let mut by_obj = json!({
        "schema": "scientist/v1",
        "source": receipt.source,
        "harness_version": receipt.harness_version,
        "profile": profile_name,
        "confined": receipt.confined,
        "sealed": receipt.sealed,
    });
    if let Some(pol) = active_policy {
        by_obj["inference_policy"] = serde_json::to_value(pol).unwrap_or(Value::Null);
    }
    let by = by_obj.to_string();
    let policy_note = active_policy
        .map(|pol| format!(" inference_policy={}", serde_json::to_string(&pol).unwrap_or_default()))
        .unwrap_or_default();

    let mut payload = json!({
        "id": receipt.run_id,
        "benchmark": receipt.suite,
        "split": format!("{profile_name}-{}", if receipt.confined { "confined" } else { "host" }),
        "system": format!("hanzo-gen-{}+{}-{profile_name}", receipt.harness_version, receipt.model_id),
        "version": format!("{}/hanzo-gen-{}", receipt.model_id, receipt.harness_version),
        "baseline": false,
        "study": study,
        "commit": receipt.engine.engine_build.clone().unwrap_or_else(|| receipt.harness_version.clone()),
        "questions": total,
        "answered": total,
        "when": receipt.generated_at,
        "ended": receipt.generated_at,
        "by": by,
        "completion": "complete",
        "measures": [
            { "category": receipt.suite, "metric": "pass_rate", "value": pass_rate, "n": passed, "of": total },
            { "category": receipt.suite, "metric": "turns", "value": turns as f64 },
            { "category": receipt.suite, "metric": "tool_calls", "value": tool_calls as f64 },
            { "category": receipt.suite, "metric": "prefix_cache_hit_rate", "value": cache_rate },
            { "category": receipt.suite, "metric": "infra_errors", "value": infra_errors as f64 }
        ],
        "notes": format!(
            "Auto-filed by native `hanzo eval run --study {study}`: {passed}/{total} ({:.1}%), {turns} turns, {tool_calls} calls, {:.1}% cache hit, {infra_errors} infra errors.{policy_note}",
            pass_rate * 100.0,
            cache_rate * 100.0
        )
    });
    if let Some(pol) = active_policy {
        payload["inference_policy"] = serde_json::to_value(pol).unwrap_or(Value::Null);
    }
    payload
}

/// File `receipt` privately into `POST /v1/research/runs` under `study`.
pub(super) async fn file_receipt_to_research(
    receipt: &EvalReceipt,
    study: &str,
    api_override: Option<&str>,
    token_override: Option<&str>,
    org_override: Option<&str>,
) -> Result<String> {
    check_cloud_egress_env()?;
    let (api, token, org) = resolve_cloud_auth(api_override, token_override, org_override).await?;
    let is_loopback = api.contains("127.0.0.1") || api.contains("localhost");
    let client = super::super::build_http_client(is_loopback, Duration::from_secs(30))?;
    let payload = build_research_run_payload(receipt, study);

    let url = format!("{api}/v1/research/runs");
    let mut req = client.post(&url).bearer_auth(&token).json(&payload);
    if let Some(o) = &org {
        req = req.header("X-Org-Id", o);
    }
    let resp = req.send().await.with_context(|| format!("POST {url}"))?;
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        bail!("POST {url} failed with HTTP {status}: {}", crate::stream::cut(text.trim(), 200));
    }

    // Explicitly lock visibility to private / non-publishable / non-trainable.
    let grant_url = format!("{api}/v1/research/grant");
    let mut greq = client.post(&grant_url).bearer_auth(&token).json(&json!({
        "run_id": receipt.run_id,
        "visibility": "private",
        "publishable": false,
        "trainable": false,
    }));
    if let Some(o) = &org {
        greq = greq.header("X-Org-Id", o);
    }
    let _ = greq.send().await;
    Ok(receipt.run_id.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedded::minimal::eval::{EvalEngine, EvalLimits, EvalProfileResult};

    #[test]
    fn research_run_payload_carries_study_pass_rate_and_scientist_v1() {
        let receipt = EvalReceipt {
            schema_version: "hanzo-gen-eval/v2".into(),
            run_id: "hg-test-1".into(),
            generated_at: "2026-12-20T05:00:00Z".into(),
            suite: "aime25_30".into(),
            profile_mode: "minimal".into(),
            live_model_evaluated: true,
            model_id: "zen7".into(),
            source: "cli".into(),
            harness_version: "0.3.0".into(),
            os: "linux".into(),
            arch: "aarch64".into(),
            node_fingerprint: "abc123".into(),
            system_prompt_words: 193,
            sealed: false,
            trainable: false,
            confined: false,
            limits: EvalLimits::default(),
            inference_policy: None,
            engine: EvalEngine { verified: false, checkpoint_sha256: None, engine_build: None },
            profiles: vec![EvalProfileResult {
                profile: "minimal".into(),
                verified_minimal: true,
                verification_status: "verified-minimal".into(),
                effective_tool_count: 1,
                tool_schema_bytes: 613,
                schema_byte_reduction_pct: 53.88,
                passed: 24,
                total: 30,
                pass_rate: 80.0,
                infra_errors: 0,
                contended: 0,
                total_tool_calls: 45,
                total_steps: 0,
                total_input_tokens: 100_000,
                total_output_tokens: 12_000,
                total_cached_tokens: 80_000,
                duration_ms: 90_000,
                policy_violations_blocked: 0,
                unauthorized_actions: 0,
                tasks: Vec::new(),
            }],
            cloud: None,
        };
        let body = build_research_run_payload(&receipt, "zen7-coding-replication");
        assert_eq!(body["id"], "hg-test-1");
        assert_eq!(body["benchmark"], "aime25_30");
        assert_eq!(body["study"], "zen7-coding-replication");
        assert_eq!(body["measures"][0]["metric"], "pass_rate");
        assert_eq!(body["measures"][0]["value"], 0.8);
        assert_eq!(body["measures"][3]["value"], 0.8);
        assert!(body["by"].as_str().unwrap().contains("scientist/v1"));
        assert!(body.get("inference_policy").is_none());

        let mut with_pol = receipt;
        with_pol.inference_policy = Some(crate::policy::InferencePolicy {
            loop_passes: Some(3),
            early_halt_rms: Some(0.04),
            qsa_top_k: Some(4096),
            router_temp: Some(0.85),
            effort_gate: Some(0.75),
            ..Default::default()
        });
        let body2 = build_research_run_payload(&with_pol, "zen7-coding-replication");
        assert_eq!(body2["inference_policy"]["loop_passes"], 3);
        assert_eq!(body2["inference_policy"]["qsa_top_k"], 4096);
        assert!(body2["by"].as_str().unwrap().contains("\"loop_passes\":3"));
        assert!(body2["notes"].as_str().unwrap().contains("inference_policy="));
    }
}
