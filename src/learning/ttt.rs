//! Ephemeral task-scoped Test-Time Training (`TTT-NeuralEdit`) session lifecycle.
//!
//! Contamination-free, resident-only, zero-double-load weight adaptation per task:
//! `begin` -> `compile_and_activate_ephemeral` -> `inference_headers` -> `deactivate_and_cleanup`.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::compiler::{resolve_engine_admin_token, EngineMemoryClient};
use super::engine_compile::{
    is_loopback_url, resolve_resident_model_id, submit_and_poll_compile_job,
};
use super::format::{
    sha256_bytes, verify_compressed_delta_safetensors, verify_real_identity_digests, ArtifactKind,
    DELTA_SAFETENSORS_FILE,
};
use super::policy::{effective_org_id, LearningPolicy};
use super::redact::{detect_policy_mutation, reject_if_secret, LearningError};
use super::runtime::{
    EngineLearningActivateRequest, EngineLearningDeactivateResponse, EngineLearningIdentity,
};

/// Verified activation receipt returned by [`TaskNeuralEditSession::compile_and_activate_ephemeral`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EphemeralActivation {
    pub project_id: String,
    pub eval_probe_id: String,
    pub delta_sha256: String,
    pub delta_sku: String,
    pub compiler_id: String,
    pub delta_path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mvcc_rev: Option<u32>,
}

/// Contamination-free, resident-only `TTT-NeuralEdit` session scoped to a single task.
#[derive(Debug, Clone)]
pub struct TaskNeuralEditSession {
    engine_url: String,
    model: String,
    org_id: String,
    task_id: String,
    project_id: String,
    admin_token: Option<String>,
    identity: EngineLearningIdentity,
    client: EngineMemoryClient,
    active_delta_sha256: Option<String>,
    active_delta_sku: Option<String>,
    active_compiler_id: Option<String>,
    temp_artifacts: Vec<PathBuf>,
    active: bool,
}

impl TaskNeuralEditSession {
    /// Begin an isolated task-scoped TTT session against a resident loopback Engine,
    /// capturing verified `GET /v1/learning/identity` and binding `project_id = "ttt-<task_id>"`.
    pub async fn begin(
        engine_url: &str,
        model: &str,
        org_id: &str,
        task_id: &str,
        admin_token: Option<String>,
    ) -> Result<Self> {
        let base_url = engine_url.trim().trim_end_matches('/').to_string();
        if base_url.is_empty() || !is_loopback_url(&base_url) {
            bail!("refusing non-loopback TTT-NeuralEdit URL `{engine_url}` (loopback only)");
        }
        let clean_task_id = validate_task_id(task_id)?;
        let project_id = format!("ttt-{clean_task_id}");
        let clean_org_id = effective_org_id(Some(org_id));

        let policy = LearningPolicy::default();
        policy.ensure_endpoint_allowed(&base_url)?;
        let resolved_token = resolve_engine_admin_token(admin_token.as_deref(), &policy);
        let client = EngineMemoryClient::new(&base_url, resolved_token.clone(), &policy)?
            .with_authorized_projects(vec![project_id.clone()]);

        let identity = client
            .learning_identity(Some(model), Some(&clean_org_id), Some(&project_id))
            .await
            .context("capturing live Engine /v1/learning/identity for TTT-NeuralEdit session")?;
        let identity_val = serde_json::to_value(&identity)?;
        let resolved_model = resolve_resident_model_id(model, &identity_val)
            .unwrap_or_else(|| identity.model_id.clone());
        verify_real_identity_digests(
            identity.base_model_sha256.as_deref(),
            identity.tokenizer_sha256.as_deref(),
            &resolved_model,
        )
        .context("Engine /v1/learning/identity returned invalid or synthetic digests")?;

        Ok(Self {
            engine_url: base_url, model: resolved_model, org_id: clean_org_id,
            task_id: clean_task_id, project_id, admin_token: resolved_token,
            identity, client, active_delta_sha256: None, active_delta_sku: None,
            active_compiler_id: None, temp_artifacts: Vec::new(), active: false,
        })
    }

    /// Compile edits in-process via `POST /v1/neural-edit` (`202 Accepted` -> poll
    /// `GET /v1/learning/jobs/{job_id}` until `status == "compiled"`, resident-only, zero
    /// double-load, NO external binary fallback) and activate via `POST /v1/learning/activate`
    /// (`mode = "eval_probe"`, `eval_probe_id = task_id`).
    pub async fn compile_and_activate_ephemeral(
        &mut self,
        edits: &[(String, String)],
        out_dir: &Path,
    ) -> Result<EphemeralActivation> {
        let facts_json = validate_and_pack_facts(edits)?;
        std::fs::create_dir_all(out_dir)
            .with_context(|| format!("creating TTT output dir {}", out_dir.display()))?;
        let canon_out = std::fs::canonicalize(out_dir)
            .with_context(|| format!("canonicalizing TTT output dir {}", out_dir.display()))?;
        let default_delta = canon_out.join(DELTA_SAFETENSORS_FILE);
        let revision = format!("ttt-{}", self.task_id);

        let url = format!("{}/v1/neural-edit", self.engine_url);
        let payload = json!({
            "project_id": self.project_id,
            "org_id": self.org_id,
            "scope": "project",
            "revision": revision,
            "model": self.model,
            "tier": "engine:neural_edit",
            "facts": facts_json,
            "experiences": [],
            "out_dir": canon_out.display().to_string(),
        });
        let receipt = submit_and_poll_compile_job(
            &self.client.http,
            &self.engine_url,
            &url,
            &payload,
            self.admin_token.as_deref(),
            Some(&self.org_id),
            &self.project_id,
            Some(&self.task_id),
        )
        .await
        .with_context(|| format!("resident-only POST {url} — no external fallback"))?;

        let canon_delta = resolve_and_verify_delta_path(&receipt, &canon_out, &default_delta, &url)?;
        if !self.temp_artifacts.iter().any(|p| p == &canon_delta) {
            self.temp_artifacts.push(canon_delta.clone());
        }
        verify_compressed_delta_safetensors(&canon_delta, &extract_changed_modules(&receipt))
            .context("verifying TTT CompressedDeltaBundle safetensors framing")?;
        let local_sha256 = sha256_bytes(
            &std::fs::read(&canon_delta).with_context(|| format!("reading {}", canon_delta.display()))?,
        );
        if let Some(reported) = receipt.get("delta_sha256").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) {
            if !reported.eq_ignore_ascii_case(&local_sha256) {
                bail!("POST {url} delta_sha256 `{reported}` != disk `{local_sha256}`");
            }
        }
        let compiler_id = resolve_compiler_id(&receipt);
        let base_sha = self.identity.base_model_sha256.clone()
            .ok_or_else(|| anyhow!("missing verified base_model_sha256 in session identity"))?;
        let tok_sha = self.identity.tokenizer_sha256.clone()
            .ok_or_else(|| anyhow!("missing verified tokenizer_sha256 in session identity"))?;

        let activate_req = EngineLearningActivateRequest {
            org_id: Some(self.org_id.clone()),
            project_id: self.project_id.clone(),
            revision: format!("ttt-{}", self.task_id),
            model: Some(self.model.clone()),
            bank_path: None,
            hmem_path: None,
            delta_path: Some(canon_delta.display().to_string()),
            base_model_sha256: base_sha.clone(),
            tokenizer_sha256: tok_sha.clone(),
            expected_base_model_sha256: Some(base_sha),
            expected_tokenizer_sha256: Some(tok_sha),
            delta_sha256: Some(local_sha256.clone()),
            eval_receipt_path: None, eval_manifest_path: None, checksums_path: None,
            artifact_kind: Some(ArtifactKind::CompressedDeltaBundle),
            mode: Some("eval_probe".to_string()),
            eval_probe_id: Some(self.task_id.clone()),
        };
        let activated = self.client.activate_learning(&activate_req).await
            .context("activating ephemeral TTT-NeuralEdit delta via POST /v1/learning/activate")?;

        let verified_sha = activated.delta_sha256.unwrap_or(local_sha256);
        let delta_sku = activated.delta_sku
            .ok_or_else(|| anyhow!("POST /v1/learning/activate omitted delta_sku"))?;
        let eval_probe_id = activated.eval_probe_id.unwrap_or_else(|| self.task_id.clone());

        self.active = true;
        self.active_delta_sha256 = Some(verified_sha.clone());
        self.active_delta_sku = Some(delta_sku.clone());
        self.active_compiler_id = Some(compiler_id.clone());
        Ok(EphemeralActivation {
            project_id: self.project_id.clone(), eval_probe_id, delta_sha256: verified_sha,
            delta_sku, compiler_id, delta_path: canon_delta, mvcc_rev: activated.mvcc_rev,
        })
    }

    /// Return authorized HTTP headers (`x-org-id`, `x-project-id`, `x-hanzo-authorized-projects`,
    /// `eval_probe` routing headers, and loopback Bearer auth) for subsequent retry turns.
    pub fn inference_headers(&self) -> Vec<(String, String)> {
        let mut headers = vec![
            ("x-org-id".to_string(), self.org_id.clone()),
            ("x-project-id".to_string(), self.project_id.clone()),
            ("x-hanzo-authorized-projects".to_string(), self.project_id.clone()),
            ("x-hanzo-eval-probe-id".to_string(), self.task_id.clone()),
            ("x-hanzo-eval-probe".to_string(), self.task_id.clone()),
        ];
        if is_loopback_url(&self.engine_url) {
            if let Some(tok) = self.admin_token.as_deref() {
                headers.push(("authorization".to_string(), format!("Bearer {tok}")));
            }
        }
        headers
    }

    /// Call `POST /v1/learning/deactivate` and remove all temp delta artifacts so zero state leaks.
    pub async fn deactivate_and_cleanup(&mut self) -> Result<Option<EngineLearningDeactivateResponse>> {
        let deactivate_res = if self.active {
            Some(self.client.deactivate_learning_probe(
                Some(&self.org_id), &self.project_id, Some(&self.model), Some(&self.task_id),
            ).await)
        } else {
            None
        };
        let mut cleanup_err: Option<anyhow::Error> = None;
        for path in self.temp_artifacts.drain(..) {
            if path.is_file() {
                if let Err(e) = std::fs::remove_file(&path) {
                    cleanup_err.get_or_insert_with(|| anyhow!("removing temp TTT artifact {}: {e}", path.display()));
                }
            }
        }
        self.active = false;
        self.active_delta_sha256 = None;
        self.active_delta_sku = None;
        self.active_compiler_id = None;
        let resp = match deactivate_res { Some(Ok(r)) => Some(r), Some(Err(e)) => return Err(e), None => None };
        if let Some(e) = cleanup_err { return Err(e); }
        Ok(resp)
    }

    pub fn engine_url(&self) -> &str { &self.engine_url }
    pub fn model(&self) -> &str { &self.model }
    pub fn org_id(&self) -> &str { &self.org_id }
    pub fn task_id(&self) -> &str { &self.task_id }
    pub fn project_id(&self) -> &str { &self.project_id }
    pub fn identity(&self) -> &EngineLearningIdentity { &self.identity }
    pub fn is_active(&self) -> bool { self.active }
    pub fn active_delta_sha256(&self) -> Option<&str> { self.active_delta_sha256.as_deref() }
    pub fn active_delta_sku(&self) -> Option<&str> { self.active_delta_sku.as_deref() }
    pub fn active_compiler_id(&self) -> Option<&str> { self.active_compiler_id.as_deref() }
}

fn validate_task_id(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 96 || trimmed.contains("..") {
        bail!("invalid TTT task_id `{raw}`");
    }
    if !trimmed.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.')) {
        bail!("TTT task_id `{raw}` contains invalid characters");
    }
    Ok(trimmed.to_string())
}

fn validate_and_pack_facts(edits: &[(String, String)]) -> Result<Vec<Value>> {
    if edits.is_empty() {
        bail!("cannot compile empty TTT-NeuralEdit batch");
    }
    let mut out = Vec::with_capacity(edits.len());
    for (idx, (prompt, target)) in edits.iter().enumerate() {
        let (p, t) = (prompt.trim(), target.trim());
        if p.is_empty() || t.is_empty() {
            bail!("TTT-NeuralEdit prompt and target must be non-empty");
        }
        reject_if_secret(p)?;
        reject_if_secret(t)?;
        if let Some(rule) = detect_policy_mutation(p).or_else(|| detect_policy_mutation(t)) {
            return Err(LearningError::UntrustedPolicyMutation { rule }.into());
        }
        out.push(json!({
            "id": format!("ttt-{idx:03}"),
            "text": t,
            "train_prompts": [p],
        }));
    }
    Ok(out)
}

fn resolve_and_verify_delta_path(
    parsed: &Value,
    canon_out: &Path,
    default_delta: &Path,
    url: &str,
) -> Result<PathBuf> {
    let raw = parsed
        .get("delta_path")
        .or_else(|| parsed.get("compressed_delta_path"))
        .or_else(|| parsed.get("path"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| default_delta.to_path_buf());
    let resolved = if raw.is_absolute() { raw } else { canon_out.join(raw) };
    let canon = std::fs::canonicalize(&resolved)
        .with_context(|| format!("POST {url} did not write delta at {}", resolved.display()))?;
    if !canon.starts_with(canon_out) {
        bail!("refusing TTT delta artifact outside out_dir: {}", canon.display());
    }
    if canon.extension().and_then(|e| e.to_str()) != Some("safetensors") {
        bail!("refusing non-.safetensors TTT artifact: {}", canon.display());
    }
    Ok(canon)
}

fn resolve_compiler_id(parsed: &Value) -> String {
    parsed
        .get("compiler_id")
        .or_else(|| parsed.get("fitted_solver"))
        .or_else(|| parsed.get("backend"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| if s.contains(':') { s.to_string() } else { format!("hanzo-engine:{s}") })
        .or_else(|| {
            parsed
                .get("tier_used")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|t| format!("hanzo-engine:{t}"))
        })
        .unwrap_or_else(|| "hanzo-engine:in_process".to_string())
}

fn extract_changed_modules(resp: &Value) -> Vec<String> {
    let mut modules = BTreeSet::new();
    for key in ["trainable_variable_manifest", "changed_tensors"] {
        if let Some(arr) = resp.get(key).and_then(Value::as_array) {
            for item in arr {
                if let Some(name) = item.as_str().or_else(|| item.get("name").and_then(Value::as_str)) {
                    let module = name.split_once(".delta.").map(|(p, _)| p).unwrap_or(name).trim();
                    if !module.is_empty() {
                        modules.insert(module.to_string());
                    }
                }
            }
        }
    }
    modules.into_iter().collect()
}

#[cfg(test)]
#[path = "ttt_tests.rs"]
mod tests;
