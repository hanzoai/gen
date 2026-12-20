//! The fail-closed placement policy guard, the credential the cloud client signs in with, and the
//! read of Hanzo Gen results from `/v1/eval/datasets/{dataset}/items`. Nothing here writes a result:
//! a score is made by the cloud (`remote.rs`).

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;
use std::fmt;
use std::time::Duration;

use crate::host::{Command as HostCommand, Host, Provider, BRAND};

use super::{EvalCloudEntry, EvalCloudResultsReport};

/// Structured fail-closed error returned when local placement policy forbids
/// remote Hanzo Cloud egress (`run`, `show` or `results`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlacementPolicyError {
    pub code: String,
    pub placement: String,
    pub air_gapped: bool,
    pub local_only: bool,
    pub reason: String,
}

impl fmt::Display for PlacementPolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} (placement={}, air_gapped={}, local_only={}): {}",
            self.code, self.placement, self.air_gapped, self.local_only, self.reason
        )
    }
}

impl std::error::Error for PlacementPolicyError {}

fn is_env_truthy(val: Option<&str>) -> bool {
    matches!(
        val.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("1" | "true" | "yes" | "on")
    )
}

/// Pure fail-closed placement policy evaluator.
///
/// Refuses remote Cloud egress whenever:
/// - `HANZO_PLACEMENT` is `sovereign` (case-insensitive, trimmed), OR
/// - `HANZO_AIRGAPPED` is truthy (`1`, `true`, `yes`, `on`), OR
/// - `HANZO_LOCAL_ONLY` is truthy (`1`, `true`, `yes`, `on`).
///
/// Allows normal egress under `cloud`, `hybrid`, `private`, or unset placement
/// when neither `HANZO_AIRGAPPED` nor `HANZO_LOCAL_ONLY` is enabled.
pub fn check_cloud_egress_policy(
    placement: Option<&str>,
    airgapped: Option<&str>,
    local_only: Option<&str>,
) -> std::result::Result<(), PlacementPolicyError> {
    let air_gapped = is_env_truthy(airgapped);
    let local_only_flag = is_env_truthy(local_only);
    let placement_norm = placement
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();

    if placement_norm == "sovereign" || air_gapped || local_only_flag {
        let mut triggers = Vec::new();
        if placement_norm == "sovereign" {
            triggers.push("HANZO_PLACEMENT=sovereign");
        }
        if air_gapped {
            triggers.push("HANZO_AIRGAPPED");
        }
        if local_only_flag {
            triggers.push("HANZO_LOCAL_ONLY");
        }
        return Err(PlacementPolicyError {
            code: "PLACEMENT_POLICY_DENIED".to_string(),
            placement: if placement_norm.is_empty() {
                "default".to_string()
            } else {
                placement_norm
            },
            air_gapped,
            local_only: local_only_flag,
            reason: format!(
                "remote Cloud sharing and fetching are disabled fail-closed by {}",
                triggers.join(", ")
            ),
        });
    }
    Ok(())
}

/// Evaluate fail-closed Cloud egress policy from the process environment.
pub fn check_cloud_egress_env() -> std::result::Result<(), PlacementPolicyError> {
    let placement = std::env::var("HANZO_PLACEMENT").ok();
    let airgapped = std::env::var("HANZO_AIRGAPPED").ok();
    let local_only = std::env::var("HANZO_LOCAL_ONLY").ok();
    check_cloud_egress_policy(
        placement.as_deref(),
        airgapped.as_deref(),
        local_only.as_deref(),
    )
}

/// Resolve Hanzo Cloud API origin, bearer token, and org without leaking secrets.
pub async fn resolve_cloud_auth(
    api_override: Option<&str>,
    token_override: Option<&str>,
    org_override: Option<&str>,
) -> Result<(String, String, Option<String>)> {
    let host = HostCommand::found().await;
    let profile = host.profile().await;

    let api = api_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            std::env::var("HANZO_API_URL")
                .ok()
                .filter(|s| !s.trim().is_empty())
        })
        .unwrap_or_else(|| {
            if profile.api.trim().is_empty() {
                "https://api.hanzo.ai".to_string()
            } else {
                profile.api.clone()
            }
        });
    let api = api.trim_end_matches('/').trim_end_matches("/v1").to_string();

    if let Some(tok) = token_override.map(str::trim).filter(|s| !s.is_empty()) {
        return Ok((api, tok.to_string(), org_override.map(str::to_string).or(profile.org)));
    }
    for key_env in ["HANZO_API_KEY", "HANZO_TOKEN"] {
        if let Ok(tok) = std::env::var(key_env) {
            let t = tok.trim();
            if !t.is_empty() {
                return Ok((api, t.to_string(), org_override.map(str::to_string).or(profile.org)));
            }
        }
    }
    if let Ok(Some(acct)) = host.account(BRAND).await {
        if !acct.token.trim().is_empty() {
            let org = org_override
                .map(str::to_string)
                .or(profile.org)
                .or(Some(acct.owner));
            return Ok((api, acct.token, org));
        }
    }
    if let Ok(Some(stored_key)) = host.key(Provider::Hanzo) {
        if !stored_key.trim().is_empty() {
            return Ok((api, stored_key, org_override.map(str::to_string).or(profile.org)));
        }
    }
    bail!(
        "no Hanzo Cloud credential found (sign in with `hanzo auth login` or set HANZO_API_KEY)"
    )
}

/// Query & aggregate Hanzo Gen results from Hanzo Cloud.
pub async fn fetch_cloud_results(
    api_override: Option<&str>,
    token_override: Option<&str>,
    org_override: Option<&str>,
    dataset: &str,
    suite_filter: Option<&str>,
    model_filter: Option<&str>,
    limit: usize,
) -> Result<EvalCloudResultsReport> {
    check_cloud_egress_env()?;
    let (api, token, org) = resolve_cloud_auth(api_override, token_override, org_override).await?;
    let is_loopback = api.contains("127.0.0.1") || api.contains("localhost");
    let client = super::super::build_http_client(is_loopback, Duration::from_secs(30))?;

    let url = format!("{api}/v1/eval/datasets/{dataset}/items");
    let mut req = client.get(&url).bearer_auth(&token);
    if let Some(o) = &org {
        req = req.header("X-Org-Id", o);
    }
    let resp = req
        .send()
        .await
        .context("fetching Hanzo Gen results from Hanzo Cloud")?;
    if resp.status().as_u16() == 404 {
        return Ok(EvalCloudResultsReport {
            api,
            dataset: dataset.to_string(),
            total_runs: 0,
            live_runs: 0,
            unique_models: 0,
            unique_nodes: 0,
            avg_minimal_pass_rate: None,
            avg_structured_pass_rate: None,
            avg_schema_reduction_pct: None,
            entries: Vec::new(),
        });
    }
    if !resp.status().is_success() {
        let code = resp.status().as_u16();
        let text = resp.text().await.unwrap_or_default();
        bail!(
            "Hanzo Cloud returned HTTP {code}: {}",
            crate::stream::cut(text.trim(), 240)
        );
    }

    let body: Value = resp.json().await.context("decoding cloud dataset items")?;
    let items = body
        .get("data")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    let mut entries = Vec::new();
    for item in items {
        let meta = item.get("metadata").cloned().unwrap_or(Value::Null);
        let input = item.get("input").cloned().unwrap_or(Value::Null);
        if !matches!(
            meta.get("kind").and_then(Value::as_str),
            Some("hanzo-gen-eval-receipt" | "freehand-eval-receipt")
        ) {
            continue;
        }
        let suite = meta
            .get("suite")
            .or_else(|| input.get("suite"))
            .and_then(Value::as_str)
            .unwrap_or("core")
            .to_string();
        let model_id = meta
            .get("modelId")
            .or_else(|| input.get("modelId"))
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();

        if let Some(sf) = suite_filter.map(str::trim).filter(|s| !s.is_empty()) {
            if !suite.eq_ignore_ascii_case(sf) {
                continue;
            }
        }
        if let Some(mf) = model_filter.map(str::trim).filter(|s| !s.is_empty()) {
            if !model_id.to_ascii_lowercase().contains(&mf.to_ascii_lowercase()) {
                continue;
            }
        }

        entries.push(EvalCloudEntry {
            run_id: item
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            created_at: item
                .get("updatedAt")
                .or_else(|| item.get("createdAt"))
                .or_else(|| input.get("generatedAt"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            suite,
            profile_mode: meta
                .get("profileMode")
                .and_then(Value::as_str)
                .unwrap_or("minimal")
                .to_string(),
            model_id,
            live_model_evaluated: meta
                .get("liveModelEvaluated")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            source: meta
                .get("source")
                .and_then(Value::as_str)
                .unwrap_or("cli")
                .to_string(),
            harness_version: meta
                .get("harnessVersion")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            os: meta
                .get("os")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            arch: meta
                .get("arch")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            node_fingerprint: meta
                .get("nodeFingerprint")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            minimal_pass_rate: meta.get("minimalPassRate").and_then(Value::as_f64),
            structured_pass_rate: meta.get("structuredPassRate").and_then(Value::as_f64),
            verified_minimal: meta
                .get("verifiedMinimal")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            schema_byte_reduction_pct: meta.get("schemaByteReductionPct").and_then(Value::as_f64),
            total_tokens: meta.get("totalTokens").and_then(Value::as_u64).unwrap_or(0),
            duration_ms: meta.get("durationMs").and_then(Value::as_u64).unwrap_or(0),
            passed: meta.get("passed").and_then(Value::as_u64).unwrap_or(0) as usize,
            total: meta.get("total").and_then(Value::as_u64).unwrap_or(0) as usize,
        });
    }

    entries.sort_by(|a, b| b.created_at.cmp(&a.created_at));
    let total_runs = entries.len();
    let live_runs = entries.iter().filter(|e| e.live_model_evaluated).count();
    let unique_models = entries
        .iter()
        .map(|e| e.model_id.as_str())
        .collect::<BTreeSet<_>>()
        .len();
    let unique_nodes = entries
        .iter()
        .filter(|e| !e.node_fingerprint.is_empty())
        .map(|e| e.node_fingerprint.as_str())
        .collect::<BTreeSet<_>>()
        .len();

    let avg = |vals: Vec<f64>| -> Option<f64> {
        if vals.is_empty() {
            None
        } else {
            let sum: f64 = vals.iter().sum();
            Some(((sum / vals.len() as f64) * 100.0).round() / 100.0)
        }
    };
    let avg_minimal_pass_rate = avg(entries.iter().filter_map(|e| e.minimal_pass_rate).collect());
    let avg_structured_pass_rate =
        avg(entries.iter().filter_map(|e| e.structured_pass_rate).collect());
    let avg_schema_reduction_pct = avg(
        entries
            .iter()
            .filter_map(|e| e.schema_byte_reduction_pct)
            .collect(),
    );

    if limit > 0 && entries.len() > limit {
        entries.truncate(limit);
    }

    Ok(EvalCloudResultsReport {
        api,
        dataset: dataset.to_string(),
        total_runs,
        live_runs,
        unique_models,
        unique_nodes,
        avg_minimal_pass_rate,
        avg_structured_pass_rate,
        avg_schema_reduction_pct,
        entries,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placement_policy_refuses_sovereign_airgapped_and_local_only_fail_closed() {
        for sovereign in ["sovereign", "SOVEREIGN", " Sovereign "] {
            let err = check_cloud_egress_policy(Some(sovereign), None, None).unwrap_err();
            assert_eq!(err.code, "PLACEMENT_POLICY_DENIED");
            assert_eq!(err.placement, "sovereign");
            assert!(!err.air_gapped);
            assert!(!err.local_only);
        }

        for truthy in ["1", "true", "TRUE", " True "] {
            let err = check_cloud_egress_policy(Some("cloud"), Some(truthy), None).unwrap_err();
            assert_eq!(err.code, "PLACEMENT_POLICY_DENIED");
            assert!(err.air_gapped);

            let err2 = check_cloud_egress_policy(Some("hybrid"), None, Some(truthy)).unwrap_err();
            assert_eq!(err2.code, "PLACEMENT_POLICY_DENIED");
            assert!(err2.local_only);
        }
    }

    #[test]
    fn placement_policy_allows_cloud_hybrid_private_and_unset() {
        for allowed in [None, Some(""), Some("cloud"), Some("CLOUD"), Some("hybrid"), Some("private")] {
            assert!(
                check_cloud_egress_policy(allowed, None, None).is_ok(),
                "expected allowed for placement={allowed:?}"
            );
            assert!(
                check_cloud_egress_policy(allowed, Some("0"), Some("false")).is_ok(),
                "expected allowed for placement={allowed:?} with falsy flags"
            );
        }
    }
}
