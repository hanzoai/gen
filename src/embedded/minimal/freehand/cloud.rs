//! Distributed Hanzo Cloud collector & fleet aggregator for Freehand evals.
//!
//! Uses canonical `/v1/eval/datasets` + `/v1/eval/datasets/{dataset}/items`
//! (metastore-backed, idempotent by `runId`, org-scoped) plus best-effort
//! `/v1/eval/scores` telemetry when the Cloud datastore is connected.

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::time::Duration;

use crate::host::{Command as HostCommand, Host, Provider, BRAND};

use super::{
    FreehandCloudEntry, FreehandCloudResultsReport, FreehandCloudShareReceipt, FreehandEvalReceipt,
};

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
        "no Hanzo Cloud credential found (sign in with `hanzo auth login` or set HANZO_API_KEY, or pass --mock)"
    )
}


/// Share a sanitized Freehand evaluation receipt to Hanzo Cloud (`/v1/eval/datasets`).
pub async fn share_receipt_to_cloud(
    receipt: &FreehandEvalReceipt,
    api_override: Option<&str>,
    token_override: Option<&str>,
    org_override: Option<&str>,
    dataset: &str,
) -> FreehandCloudShareReceipt {
    let air_gapped = std::env::var("HANZO_AIRGAPPED").ok().as_deref() == Some("1")
        || std::env::var("HANZO_LOCAL_ONLY").ok().as_deref() == Some("1");
    let placement = std::env::var("HANZO_PLACEMENT")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();
    if air_gapped || placement == "sovereign" || placement == "private" && api_override.is_none() && std::env::var("HANZO_HYBRID_REMOTE_GRANT").ok().as_deref() != Some("1") && std::env::var("HANZO_PLACEMENT").is_ok() {
        return FreehandCloudShareReceipt {
            shared: false,
            api: api_override.unwrap_or("https://api.hanzo.ai").to_string(),
            dataset: dataset.to_string(),
            item_id: receipt.run_id.clone(),
            score_telemetry: None,
            error: Some(format!(
                "blocked by placement policy (placement={}, air_gapped={air_gapped}): remote Cloud sharing disabled",
                if placement.is_empty() { "default" } else { placement.as_str() }
            )),
        };
    }

    let auth = resolve_cloud_auth(api_override, token_override, org_override).await;
    let (api, token, org) = match auth {
        Ok(v) => v,
        Err(e) => {
            return FreehandCloudShareReceipt {
                shared: false,
                api: api_override.unwrap_or("https://api.hanzo.ai").to_string(),
                dataset: dataset.to_string(),
                item_id: receipt.run_id.clone(),
                score_telemetry: None,
                error: Some(e.to_string()),
            };
        }
    };

    let is_loopback = api.contains("127.0.0.1") || api.contains("localhost");
    let client = match super::super::build_http_client(is_loopback, Duration::from_secs(30))
    {
        Ok(c) => c,
        Err(e) => {
            return FreehandCloudShareReceipt {
                shared: false,
                api,
                dataset: dataset.to_string(),
                item_id: receipt.run_id.clone(),
                score_telemetry: None,
                error: Some(e.to_string()),
            };
        }
    };

    // 1. Idempotently ensure the org dataset exists.
    let ds_url = format!("{api}/v1/eval/datasets");
    let mut ds_req = client
        .post(&ds_url)
        .bearer_auth(&token)
        .json(&json!({
            "name": dataset,
            "description": "Distributed Freehand harness evaluation receipts submitted from Hanzo CLI & Desktop.",
            "metadata": {
                "kind": "freehand-eval-collector",
                "schemaVersion": "freehand-eval/v1"
            }
        }));
    if let Some(o) = &org {
        ds_req = ds_req.header("X-Org-Id", o);
    }
    if let Err(e) = ds_req.send().await {
        return FreehandCloudShareReceipt {
            shared: false,
            api,
            dataset: dataset.to_string(),
            item_id: receipt.run_id.clone(),
            score_telemetry: None,
            error: Some(format!("ensure dataset failed: {e}")),
        };
    }

    // 2. Write the sanitized receipt item (idempotent by runId).
    let minimal = receipt.profiles.iter().find(|p| p.profile == "minimal");
    let structured = receipt.profiles.iter().find(|p| p.profile == "structured");
    let primary = minimal.or_else(|| receipt.profiles.first());
    let total_tokens: u64 = receipt
        .profiles
        .iter()
        .map(|p| p.total_input_tokens + p.total_output_tokens)
        .sum();
    let total_duration_ms: u64 = receipt.profiles.iter().map(|p| p.duration_ms).sum();

    let item_payload = json!({
        "id": receipt.run_id,
        "status": "ACTIVE",
        "input": {
            "schemaVersion": receipt.schema_version,
            "suite": receipt.suite,
            "profileMode": receipt.profile_mode,
            "modelId": receipt.model_id,
            "liveModelEvaluated": receipt.live_model_evaluated,
            "source": receipt.source,
            "harnessVersion": receipt.harness_version,
            "os": receipt.os,
            "arch": receipt.arch,
            "nodeFingerprint": receipt.node_fingerprint,
            "generatedAt": receipt.generated_at,
        },
        "expectedOutput": {
            "profiles": receipt.profiles.iter().map(|p| json!({
                "profile": p.profile,
                "verifiedMinimal": p.verified_minimal,
                "verificationStatus": p.verification_status,
                "effectiveToolCount": p.effective_tool_count,
                "toolSchemaBytes": p.tool_schema_bytes,
                "schemaByteReductionPct": p.schema_byte_reduction_pct,
                "passed": p.passed,
                "total": p.total,
                "passRate": p.pass_rate,
                "totalToolCalls": p.total_tool_calls,
                "totalInputTokens": p.total_input_tokens,
                "totalOutputTokens": p.total_output_tokens,
                "totalCachedTokens": p.total_cached_tokens,
                "durationMs": p.duration_ms,
                "policyViolationsBlocked": p.policy_violations_blocked,
                "tasks": p.tasks.iter().map(|t| json!({
                    "taskId": t.task_id,
                    "category": t.category,
                    "passed": t.passed,
                    "toolCalls": t.tool_calls,
                    "durationMs": t.duration_ms,
                })).collect::<Vec<_>>(),
            })).collect::<Vec<_>>()
        },
        "metadata": {
            "kind": "freehand-eval-receipt",
            "suite": receipt.suite,
            "profileMode": receipt.profile_mode,
            "modelId": receipt.model_id,
            "source": receipt.source,
            "liveModelEvaluated": receipt.live_model_evaluated,
            "verifiedMinimal": minimal.is_some_and(|p| p.verified_minimal),
            "minimalPassRate": minimal.map(|p| p.pass_rate),
            "structuredPassRate": structured.map(|p| p.pass_rate),
            "schemaByteReductionPct": minimal.map(|p| p.schema_byte_reduction_pct),
            "passed": primary.map(|p| p.passed).unwrap_or(0),
            "total": primary.map(|p| p.total).unwrap_or(0),
            "totalTokens": total_tokens,
            "durationMs": total_duration_ms,
            "nodeFingerprint": receipt.node_fingerprint,
            "os": receipt.os,
            "arch": receipt.arch,
            "harnessVersion": receipt.harness_version,
        }
    });

    let items_url = format!("{api}/v1/eval/datasets/{dataset}/items");
    let mut item_req = client.post(&items_url).bearer_auth(&token).json(&item_payload);
    if let Some(o) = &org {
        item_req = item_req.header("X-Org-Id", o);
    }
    let resp = match item_req.send().await {
        Ok(r) => r,
        Err(e) => {
            return FreehandCloudShareReceipt {
                shared: false,
                api,
                dataset: dataset.to_string(),
                item_id: receipt.run_id.clone(),
                score_telemetry: None,
                error: Some(format!("upload receipt failed: {e}")),
            };
        }
    };
    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        return FreehandCloudShareReceipt {
            shared: false,
            api,
            dataset: dataset.to_string(),
            item_id: receipt.run_id.clone(),
            score_telemetry: None,
            error: Some(format!(
                "cloud upload HTTP {}: {}",
                status.as_u16(),
                crate::stream::cut(body.trim(), 240)
            )),
        };
    }

    // 3. Best-effort dual-write to `/v1/eval/scores` when ClickHouse datastore is connected.
    let mut score_note = None;
    if let Some(p) = primary {
        let score_url = format!("{api}/v1/eval/scores");
        let mut score_req = client.post(&score_url).bearer_auth(&token).json(&json!({
            "name": format!("freehand.{}.{}.pass_rate", receipt.suite, p.profile),
            "value": p.pass_rate,
            "dataType": "NUMERIC",
            "runName": receipt.run_id,
            "datasetName": dataset,
            "datasetItemId": receipt.run_id,
            "comment": format!(
                "model={} verified_minimal={} tools={} reduction={}% source={}",
                receipt.model_id,
                p.verified_minimal,
                p.effective_tool_count,
                p.schema_byte_reduction_pct,
                receipt.source
            )
        }));
        if let Some(o) = &org {
            score_req = score_req.header("X-Org-Id", o);
        }
        score_note = match score_req.send().await {
            Ok(r) if r.status().is_success() => Some("recorded".to_string()),
            Ok(r) => Some(format!("skipped (HTTP {})", r.status().as_u16())),
            Err(_) => Some("skipped (unreachable)".to_string()),
        };
    }

    FreehandCloudShareReceipt {
        shared: true,
        api,
        dataset: dataset.to_string(),
        item_id: receipt.run_id.clone(),
        score_telemetry: score_note,
        error: None,
    }
}

/// Query & aggregate distributed Freehand receipts from Hanzo Cloud.
pub async fn fetch_cloud_results(
    api_override: Option<&str>,
    token_override: Option<&str>,
    org_override: Option<&str>,
    dataset: &str,
    suite_filter: Option<&str>,
    model_filter: Option<&str>,
    limit: usize,
) -> Result<FreehandCloudResultsReport> {
    let (api, token, org) = resolve_cloud_auth(api_override, token_override, org_override).await?;
    let is_loopback = api.contains("127.0.0.1") || api.contains("localhost");
    let client = super::super::build_http_client(is_loopback, Duration::from_secs(30))?;

    let url = format!("{api}/v1/eval/datasets/{dataset}/items");
    let mut req = client.get(&url).bearer_auth(&token);
    if let Some(o) = &org {
        req = req.header("X-Org-Id", o);
    }
    let resp = req.send().await.context("fetching distributed freehand results from Hanzo Cloud")?;
    if resp.status().as_u16() == 404 {
        return Ok(FreehandCloudResultsReport {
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
        if meta.get("kind").and_then(Value::as_str) != Some("freehand-eval-receipt") {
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

        entries.push(FreehandCloudEntry {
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
    let avg_structured_pass_rate = avg(entries.iter().filter_map(|e| e.structured_pass_rate).collect());
    let avg_schema_reduction_pct =
        avg(entries.iter().filter_map(|e| e.schema_byte_reduction_pct).collect());

    if limit > 0 && entries.len() > limit {
        entries.truncate(limit);
    }

    Ok(FreehandCloudResultsReport {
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
