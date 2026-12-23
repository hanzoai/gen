//! Distributed Hanzo Cloud collector, fail-closed placement policy guard, and
//! blind FHE cohort submission for Hanzo Gen evals and Hanzo Gen results.
//!
//! Uses canonical `/v1/eval/datasets` + `/v1/eval/datasets/{dataset}/items`
//! (metastore-backed, idempotent by `runId`, org-scoped) plus best-effort
//! `/v1/eval/scores` telemetry when plaintext `--share` is used.

use anyhow::{bail, Context, Result};
use rand::RngCore;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::fmt;
use std::time::Duration;

use crate::host::{Command as HostCommand, Host, Provider, BRAND};

use super::fhe::{
    encrypt_receipt_blind_cohort, BfvPublicKey, BFV_PARAMS_NAME, BFV_SCHEME_ID,
    BLIND_COHORT_SCHEMA_VERSION,
};
use super::{
    EvalCloudEntry, EvalCloudResultsReport, EvalCloudShareReceipt, EvalReceipt,
};

/// Structured fail-closed error returned when local placement policy forbids
/// remote Hanzo Cloud egress (`--share`, `--share-private`, or `results` fetch).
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
        "no Hanzo Cloud credential found (sign in with `hanzo auth login` or set HANZO_API_KEY, or pass --mock)"
    )
}

fn failed_share_receipt(
    api: String,
    dataset: &str,
    item_id: String,
    error: String,
    privacy_mode: Option<&str>,
) -> EvalCloudShareReceipt {
    EvalCloudShareReceipt {
        shared: false,
        api,
        dataset: dataset.to_string(),
        item_id,
        score_telemetry: None,
        error: Some(error),
        privacy_mode: privacy_mode.map(str::to_string),
        fhe_scheme: None,
        pubkey_fingerprint: None,
        ciphertext_bytes: None,
    }
}

/// Share a sanitized Hanzo Gen evaluation receipt to Hanzo Cloud (`/v1/eval/datasets`).
pub async fn share_receipt_to_cloud(
    receipt: &EvalReceipt,
    api_override: Option<&str>,
    token_override: Option<&str>,
    org_override: Option<&str>,
    dataset: &str,
) -> EvalCloudShareReceipt {
    if receipt.sealed {
        return failed_share_receipt(
            api_override.unwrap_or("https://api.hanzo.ai").to_string(),
            dataset,
            receipt.run_id.clone(),
            "sealed receipt is private and is never shared in plaintext".to_string(),
            None,
        );
    }
    if let Err(policy_err) = check_cloud_egress_env() {
        return failed_share_receipt(
            api_override.unwrap_or("https://api.hanzo.ai").to_string(),
            dataset,
            receipt.run_id.clone(),
            policy_err.to_string(),
            None,
        );
    }

    let auth = resolve_cloud_auth(api_override, token_override, org_override).await;
    let (api, token, org) = match auth {
        Ok(v) => v,
        Err(e) => {
            return failed_share_receipt(
                api_override.unwrap_or("https://api.hanzo.ai").to_string(),
                dataset,
                receipt.run_id.clone(),
                e.to_string(),
                None,
            );
        }
    };

    let is_loopback = api.contains("127.0.0.1") || api.contains("localhost");
    let client = match super::super::build_http_client(is_loopback, Duration::from_secs(30)) {
        Ok(c) => c,
        Err(e) => {
            return failed_share_receipt(api, dataset, receipt.run_id.clone(), e.to_string(), None);
        }
    };

    // 1. Idempotently ensure the org dataset exists.
    let ds_url = format!("{api}/v1/eval/datasets");
    let mut ds_req = client
        .post(&ds_url)
        .bearer_auth(&token)
        .json(&json!({
            "name": dataset,
            "description": "Hanzo Gen evaluation results submitted from Hanzo CLI & Desktop.",
            "metadata": {
                "kind": "hanzo-gen-eval-collector",
                "schemaVersion": "hanzo-gen-eval/v2"
            }
        }));
    if let Some(o) = &org {
        ds_req = ds_req.header("X-Org-Id", o);
    }
    if let Err(e) = ds_req.send().await {
        return failed_share_receipt(
            api,
            dataset,
            receipt.run_id.clone(),
            format!("ensure dataset failed: {e}"),
            None,
        );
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
            "sealed": receipt.sealed,
            "trainable": receipt.trainable,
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
                "totalSteps": p.total_steps,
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
                    "steps": t.steps,
                    "toolCalls": t.tool_calls,
                    "durationMs": t.duration_ms,
                })).collect::<Vec<_>>(),
            })).collect::<Vec<_>>()
        },
        "metadata": {
            "kind": "hanzo-gen-eval-receipt",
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
            return failed_share_receipt(
                api,
                dataset,
                receipt.run_id.clone(),
                format!("upload receipt failed: {e}"),
                None,
            );
        }
    };
    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        return failed_share_receipt(
            api,
            dataset,
            receipt.run_id.clone(),
            format!(
                "cloud upload HTTP {}: {}",
                status.as_u16(),
                crate::stream::cut(body.trim(), 240)
            ),
            None,
        );
    }

    // 3. Best-effort dual-write to `/v1/eval/scores` when ClickHouse datastore is connected.
    let mut score_note = None;
    if let Some(p) = primary {
        let score_url = format!("{api}/v1/eval/scores");
        let mut score_req = client.post(&score_url).bearer_auth(&token).json(&json!({
            "name": format!("hanzo-gen.{}.{}.pass_rate", receipt.suite, p.profile),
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

    EvalCloudShareReceipt {
        shared: true,
        api,
        dataset: dataset.to_string(),
        item_id: receipt.run_id.clone(),
        score_telemetry: score_note,
        error: None,
        privacy_mode: None,
        fhe_scheme: None,
        pubkey_fingerprint: None,
        ciphertext_bytes: None,
    }
}

fn new_blind_item_id() -> String {
    let mut b = [0u8; 8];
    rand::rngs::OsRng.fill_bytes(&mut b);
    let hex: String = b.iter().map(|x| format!("{x:02x}")).collect();
    format!("hg-blind-{hex}")
}

async fn resolve_cohort_pubkey(
    explicit: Option<&str>,
    client: &reqwest::Client,
    api: &str,
    token: &str,
    org: Option<&str>,
    dataset: &str,
) -> Result<BfvPublicKey> {
    if let Some(spec) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return BfvPublicKey::load_from_spec(spec)
            .context("loading --cohort-pubkey for blind FHE submission");
    }
    if let Ok(env_spec) = std::env::var("HANZO_FHE_COHORT_PUBKEY") {
        let trimmed = env_spec.trim();
        if !trimmed.is_empty() {
            return BfvPublicKey::load_from_spec(trimmed)
                .context("loading HANZO_FHE_COHORT_PUBKEY for blind FHE submission");
        }
    }

    // Fallback: ask the cohort dataset endpoint for its published BFV public key.
    let key_url = format!("{api}/v1/eval/datasets/{dataset}/cohort-pubkey");
    let mut req = client.get(&key_url).bearer_auth(token);
    if let Some(o) = org {
        req = req.header("X-Org-Id", o);
    }
    if let Ok(resp) = req.send().await {
        if resp.status().is_success() {
            if let Ok(body) = resp.text().await {
                if let Ok(pk) = BfvPublicKey::decode_base64(&body) {
                    return Ok(pk);
                }
            }
        }
    }

    bail!(
        "no FHE cohort public key configured: pass --cohort-pubkey <path|b64>, set HANZO_FHE_COHORT_PUBKEY, or configure {key_url} (generate a keypair with `hanzo eval fhe-keygen`)"
    )
}

/// Encrypt a Hanzo Gen receipt under the cohort BFV public key and upload ONLY
/// the blind additive-homomorphic ciphertext envelope to Hanzo Cloud.
///
/// Zero individual scores, pass rates, token counts, task outcomes, or node
/// fingerprints are ever transmitted in plaintext.
pub async fn share_private_cohort_to_cloud(
    receipt: &EvalReceipt,
    api_override: Option<&str>,
    token_override: Option<&str>,
    org_override: Option<&str>,
    dataset: &str,
    cohort_pubkey_override: Option<&str>,
) -> EvalCloudShareReceipt {
    let blind_id = new_blind_item_id();
    if let Err(policy_err) = check_cloud_egress_env() {
        return failed_share_receipt(
            api_override.unwrap_or("https://api.hanzo.ai").to_string(),
            dataset,
            blind_id,
            policy_err.to_string(),
            Some("blind-fhe"),
        );
    }

    let (api, token, org) = match resolve_cloud_auth(api_override, token_override, org_override).await {
        Ok(v) => v,
        Err(e) => {
            return failed_share_receipt(
                api_override.unwrap_or("https://api.hanzo.ai").to_string(),
                dataset,
                blind_id,
                e.to_string(),
                Some("blind-fhe"),
            );
        }
    };

    let is_loopback = api.contains("127.0.0.1") || api.contains("localhost");
    let client = match super::super::build_http_client(is_loopback, Duration::from_secs(30)) {
        Ok(c) => c,
        Err(e) => {
            return failed_share_receipt(api, dataset, blind_id, e.to_string(), Some("blind-fhe"));
        }
    };

    let pk = match resolve_cohort_pubkey(
        cohort_pubkey_override,
        &client,
        &api,
        &token,
        org.as_deref(),
        dataset,
    )
    .await
    {
        Ok(k) => k,
        Err(e) => {
            return failed_share_receipt(api, dataset, blind_id, e.to_string(), Some("blind-fhe"));
        }
    };

    let envelope = match encrypt_receipt_blind_cohort(receipt, &pk) {
        Ok(env) => env,
        Err(e) => {
            return failed_share_receipt(
                api,
                dataset,
                blind_id,
                format!("blind FHE encryption failed: {e}"),
                Some("blind-fhe"),
            );
        }
    };

    // 1. Idempotently ensure the org dataset exists.
    let ds_url = format!("{api}/v1/eval/datasets");
    let mut ds_req = client.post(&ds_url).bearer_auth(&token).json(&json!({
        "name": dataset,
        "description": "Hanzo Gen evaluation results & blind FHE cohorts.",
        "metadata": {
            "kind": "hanzo-gen-eval-collector",
            "schemaVersion": BLIND_COHORT_SCHEMA_VERSION,
        }
    }));
    if let Some(o) = &org {
        ds_req = ds_req.header("X-Org-Id", o);
    }
    if let Err(e) = ds_req.send().await {
        return failed_share_receipt(
            api,
            dataset,
            blind_id,
            format!("ensure dataset failed: {e}"),
            Some("blind-fhe"),
        );
    }

    // 2. Upload ONLY the blind ciphertext envelope (zero plaintext metrics/PII, no /v1/eval/scores).
    let item_payload = json!({
        "id": blind_id,
        "status": "ACTIVE",
        "input": {
            "schemaVersion": envelope.schema_version,
            "suite": envelope.suite,
            "modelId": envelope.model_id,
            "pubkeyFingerprint": envelope.pubkey_fingerprint,
        },
        "expectedOutput": {
            "blindCohort": envelope,
        },
        "metadata": {
            "kind": "hanzo-gen-eval-blind-cohort",
            "privacyMode": "blind-fhe",
            "scheme": envelope.scheme,
            "params": envelope.params,
            "pubkeyFingerprint": envelope.pubkey_fingerprint,
            "suite": envelope.suite,
            "modelId": envelope.model_id,
            "ciphertextBytes": envelope.ciphertext_bytes,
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
            return failed_share_receipt(
                api,
                dataset,
                blind_id,
                format!("upload blind cohort failed: {e}"),
                Some("blind-fhe"),
            );
        }
    };
    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        return failed_share_receipt(
            api,
            dataset,
            blind_id,
            format!(
                "cloud blind upload HTTP {}: {}",
                status.as_u16(),
                crate::stream::cut(body.trim(), 240)
            ),
            Some("blind-fhe"),
        );
    }

    EvalCloudShareReceipt {
        shared: true,
        api,
        dataset: dataset.to_string(),
        item_id: blind_id,
        score_telemetry: Some("omitted (blind-fhe)".to_string()),
        error: None,
        privacy_mode: Some("blind-fhe".to_string()),
        fhe_scheme: Some(format!("{BFV_SCHEME_ID}/{BFV_PARAMS_NAME}")),
        pubkey_fingerprint: Some(envelope.pubkey_fingerprint),
        ciphertext_bytes: Some(envelope.ciphertext_bytes),
    }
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
