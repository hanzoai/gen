//! Typed `hanzo-engine` `/v1/learning/*` runtime contract client, artifact-kind activation
//! router, and fresh-startup `reactivate_current_revision` lifecycle helper.
//!
//! Routing invariants:
//! - `ArtifactKind::CompressedDeltaBundle` NEVER calls `/v1/memory/banks/mount`! It verifies
//!   `GET /v1/learning/identity`, registers `delta.safetensors` via `POST /v1/learning/activate`,
//!   verifies returned `delta_sku` and exact `delta_sha256`, and retires via
//!   `POST /v1/learning/deactivate`.
//! - `ArtifactKind::Hybrid` prefers `/v1/learning/{identity,activate,deactivate}` to activate both
//!   `project.hmem` and `delta.safetensors` atomically, falling back to `/v1/memory/banks/*`
//!   with ONLY `project.hmem` (never `.safetensors`) when talking to a legacy Engine returning 404.
//! - `ArtifactKind::HmemMemoryBank` activates `project.hmem` via `/v1/learning/activate` when
//!   available or `/v1/memory/banks/mount`.

use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::compiler::{resolve_engine_admin_token, resolve_engine_url, EngineMemoryClient};
use super::format::{
    verify_compressed_delta_safetensors, verify_engine_hmem_file, verify_real_identity_digests,
    verify_revision_checksums, ArtifactKind, LifecycleEvent, RevisionRecord, RevisionStatus,
    DELTA_SAFETENSORS_FILE, PROJECT_HMEM_FILE, REVISION_TOML_FILE,
};
use super::policy::{atomic_write, effective_org_id, resolve_org_id, WeightScope};
use super::weights::WeightsManager;

fn default_true() -> bool {
    true
}

/// Active project entry returned inside `GET /v1/learning/identity`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineLearningActiveProject {
    pub project_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub org_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub namespace: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bank_id: Option<String>,
    pub revision: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_sku: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_sha256: Option<String>,
}

/// Verified Engine base model, tokenizer, and active project bindings from
/// `GET /v1/learning/identity?model=<optional>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineLearningIdentity {
    pub model_id: String,
    #[serde(default)]
    pub loaded_models: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_model_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_sha256: Option<String>,
    #[serde(default)]
    pub active_projects: Vec<EngineLearningActiveProject>,
}

/// Request payload for `POST /v1/learning/activate`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineLearningActivateRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub org_id: Option<String>,
    pub project_id: String,
    pub revision: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bank_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hmem_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_path: Option<String>,
    pub base_model_sha256: String,
    pub tokenizer_sha256: String,
    pub expected_base_model_sha256: String,
    pub expected_tokenizer_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_kind: Option<ArtifactKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    /// Caller-owned isolated evaluation handle, also used for error cleanup.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_probe_id: Option<String>,
}

/// Response payload from `POST /v1/learning/activate`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineLearningActivateResponse {
    #[serde(default = "default_true")]
    pub activated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_probe_id: Option<String>,
    pub project_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub org_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub namespace: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bank_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mvcc_rev: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_sku: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_sha256: Option<String>,
    #[serde(
        default,
        alias = "base_model_sha256",
        skip_serializing_if = "Option::is_none"
    )]
    pub verified_base_model_sha256: Option<String>,
    #[serde(
        default,
        alias = "tokenizer_sha256",
        skip_serializing_if = "Option::is_none"
    )]
    pub verified_tokenizer_sha256: Option<String>,
}

/// Response payload from `POST /v1/learning/deactivate`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineLearningDeactivateResponse {
    #[serde(default = "default_true")]
    pub deactivated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub org_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub namespace: Option<String>,
    #[serde(default)]
    pub unmounted_bank: bool,
    #[serde(default)]
    pub unmounted_delta: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mvcc_rev: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resident_bytes: Option<u64>,
}

/// Parsed chat completion reply including verified active delta headers echoed by Engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatCompletionReply {
    pub content: String,
    pub model: Option<String>,
    pub delta_sha256: Option<String>,
    pub delta_sku: Option<String>,
}

/// Options for reactivating an already-`Qualified` `current/` revision on fresh Gen/Engine start.
#[derive(Debug, Clone)]
pub struct ReactivateOptions {
    pub scope: WeightScope,
    pub engine_url: Option<String>,
    pub admin_token: Option<String>,
}

impl Default for ReactivateOptions {
    fn default() -> Self {
        Self {
            scope: WeightScope::Project,
            engine_url: None,
            admin_token: None,
        }
    }
}

/// Result of [`WeightsManager::reactivate_current_revision`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReactivationResult {
    pub reactivated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rev: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_kind: Option<ArtifactKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_sku: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_mvcc_rev: Option<u32>,
}

/// Internal result of activating a revision via either `/v1/learning/activate` or legacy `.hmem`.
#[derive(Debug, Clone)]
pub(super) struct TypedActivationOutcome {
    pub used_learning_api: bool,
    pub delta_sku: Option<String>,
    pub delta_sha256: Option<String>,
    pub engine_mvcc_rev: Option<u32>,
    pub engine_bank_id: Option<String>,
}

impl EngineMemoryClient {
    /// `GET /v1/learning/identity?model=<optional>` — fetch verified base model & tokenizer
    /// SHA-256 digests and currently active project delta SKUs.
    pub async fn learning_identity(
        &self,
        model: Option<&str>,
        org_id: Option<&str>,
        project_id: Option<&str>,
    ) -> Result<EngineLearningIdentity> {
        let Some(id) = self
            .try_learning_identity(model, org_id, project_id)
            .await?
        else {
            bail!(
                "Engine at {} does not expose GET /v1/learning/identity (404 Not Found)",
                self.base_url
            );
        };
        Ok(id)
    }

    /// Probe `GET /v1/learning/identity?model=<optional>`. Returns `Ok(None)` ONLY on `404 Not Found`
    /// (indicating a legacy Engine supporting only `/v1/memory/banks*`).
    pub async fn try_learning_identity(
        &self,
        model: Option<&str>,
        org_id: Option<&str>,
        project_id: Option<&str>,
    ) -> Result<Option<EngineLearningIdentity>> {
        let mut url = format!("{}/v1/learning/identity", self.base_url);
        if let Some(m) = model.filter(|s| !s.is_empty()) {
            url.push_str(&format!("?model={m}"));
        }
        let resp = self
            .apply_scoped_headers(self.http.get(&url), org_id, project_id, true)
            .send()
            .await
            .with_context(|| format!("GET {url}"))?;
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if status == reqwest::StatusCode::NOT_FOUND {
            return Ok(None);
        }
        if !status.is_success() {
            bail!("GET {url} failed ({status}): {body}");
        }
        let parsed: EngineLearningIdentity = serde_json::from_str(&body)
            .with_context(|| format!("invalid JSON response from GET {url}: {body}"))?;
        if parsed.model_id.trim().is_empty() {
            bail!("GET {url} returned empty model_id");
        }
        Ok(Some(parsed))
    }

    /// `POST /v1/learning/activate` — atomically register and activate a project's
    /// `CompressedDeltaBundle` (`.safetensors`) and/or `.hmem` bank, verifying exact
    /// `delta_sku` and `delta_sha256` parity.
    pub async fn activate_learning(
        &self,
        req: &EngineLearningActivateRequest,
    ) -> Result<EngineLearningActivateResponse> {
        super::eval_probe::validate_probe_request(req)?;
        if let Some(p) = req.delta_path.as_deref() {
            if Path::new(p).extension().and_then(|e| e.to_str()) != Some("safetensors") {
                bail!("refusing non-.safetensors delta_path `{p}` for POST /v1/learning/activate");
            }
        }
        if let Some(p) = req.bank_path.as_deref().or(req.hmem_path.as_deref()) {
            if Path::new(p).extension().and_then(|e| e.to_str()) != Some("hmem") {
                bail!("refusing non-.hmem bank_path `{p}` for POST /v1/learning/activate");
            }
        }
        let url = format!("{}/v1/learning/activate", self.base_url);
        let resp = self
            .apply_scoped_headers(
                self.http.post(&url).json(req),
                req.org_id.as_deref(),
                Some(&req.project_id),
                true,
            )
            .send()
            .await
            .with_context(|| format!("POST {url}"))?;
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!("POST {url} failed ({status}): {body}");
        }
        let parsed: EngineLearningActivateResponse = serde_json::from_str(&body)
            .with_context(|| format!("invalid JSON response from POST {url}: {body}"))?;
        super::eval_probe::validate_probe_response(req, &parsed)?;
        if !parsed.activated {
            bail!("POST {url} reported activated=false");
        }
        if let Some(ref base) = parsed.verified_base_model_sha256 {
            if !base.eq_ignore_ascii_case(&req.base_model_sha256) {
                bail!(
                    "POST {url} verified_base_model_sha256 `{base}` != expected `{}`",
                    req.base_model_sha256
                );
            }
        }
        if let Some(ref tok) = parsed.verified_tokenizer_sha256 {
            if !tok.eq_ignore_ascii_case(&req.tokenizer_sha256) {
                bail!(
                    "POST {url} verified_tokenizer_sha256 `{tok}` != expected `{}`",
                    req.tokenizer_sha256
                );
            }
        }
        if let Some(expected_delta_sha) = req.delta_sha256.as_deref() {
            let sku = parsed
                .delta_sku
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow!("POST {url} returned missing or empty delta_sku"))?;
            if !sku.contains(&req.project_id) {
                bail!(
                    "POST {url} returned delta_sku `{sku}` not bound to project `{}`",
                    req.project_id
                );
            }
            let returned_sha = parsed
                .delta_sha256
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    anyhow!(
                        "POST {url} omitted delta_sha256 for activated CompressedDeltaBundle `{sku}`"
                    )
                })?;
            if !returned_sha.eq_ignore_ascii_case(expected_delta_sha) {
                bail!(
                    "POST {url} delta_sha256 mismatch: Engine returned `{returned_sha}`, local artifact is `{expected_delta_sha}`"
                );
            }
        }
        Ok(parsed)
    }

    /// `POST /v1/learning/deactivate` — retire/unmount a project's activated `delta_sku`
    /// (and optional `.hmem` bank) back to pure baseline.
    pub async fn deactivate_learning(
        &self,
        org_id: Option<&str>,
        project_id: &str,
        model: Option<&str>,
    ) -> Result<EngineLearningDeactivateResponse> {
        self.deactivate_learning_scoped(org_id, project_id, model, None)
            .await
    }

    pub(super) async fn deactivate_learning_scoped(
        &self,
        org_id: Option<&str>,
        project_id: &str,
        model: Option<&str>,
        eval_probe_id: Option<&str>,
    ) -> Result<EngineLearningDeactivateResponse> {
        let url = format!("{}/v1/learning/deactivate", self.base_url);
        let mut payload = json!({
            "org_id": org_id,
            "project_id": project_id,
            "model": model,
        });
        if let Some(probe_id) = eval_probe_id {
            super::eval_probe::validate_probe_id(probe_id)?;
            payload["eval_probe_id"] = json!(probe_id);
        }
        let resp = self
            .apply_scoped_headers(
                self.http.post(&url).json(&payload),
                org_id,
                Some(project_id),
                true,
            )
            .send()
            .await
            .with_context(|| format!("POST {url}"))?;
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!("POST {url} failed ({status}): {body}");
        }
        let parsed: EngineLearningDeactivateResponse = serde_json::from_str(&body)
            .with_context(|| format!("invalid JSON response from POST {url}: {body}"))?;
        if !parsed.deactivated {
            bail!("POST {url} reported deactivated=false");
        }
        if let Some(probe_id) = eval_probe_id {
            let expected = super::eval_probe::probe_namespace(org_id, project_id, probe_id);
            if parsed.namespace.as_deref() != Some(expected.as_str()) {
                bail!("POST {url} did not confirm isolated namespace `{expected}` cleanup");
            }
        }
        Ok(parsed)
    }

    /// `POST /v1/chat/completions` scoped by `(x-org-id, x-project-id)`, returning both the
    /// HTTP status code and parsed reply (with `x-hanzo-delta-sha256` header) so callers can
    /// verify exact digest attribution AND assert `403 Forbidden` isolation failures.
    pub async fn chat_completion_raw_status(
        &self,
        model: &str,
        org_id: Option<&str>,
        project_id: Option<&str>,
        prompt: &str,
    ) -> Result<(u16, Option<ChatCompletionReply>, String)> {
        self.chat_completion_raw_status_with_probe(model, org_id, project_id, prompt, None)
            .await
    }

    pub(super) async fn chat_completion_raw_status_with_probe(
        &self,
        model: &str,
        org_id: Option<&str>,
        project_id: Option<&str>,
        prompt: &str,
        eval_probe_id: Option<&str>,
    ) -> Result<(u16, Option<ChatCompletionReply>, String)> {
        let url = format!("{}/v1/chat/completions", self.base_url);
        let payload = json!({
            "model": model,
            "messages": [
                { "role": "user", "content": prompt }
            ],
            "temperature": 0.0,
        });
        let mut request = self.apply_scoped_headers(
            self.http.post(&url).json(&payload),
            org_id,
            project_id,
            eval_probe_id.is_some(),
        );
        if let Some(probe_id) = eval_probe_id {
            super::eval_probe::validate_probe_id(probe_id)?;
            request = request.header("x-hanzo-eval-probe", probe_id);
        }
        let resp = request
            .send()
            .await
            .with_context(|| format!("POST {url}"))?;
        let status = resp.status();
        let header_delta_sha = resp
            .headers()
            .get("x-hanzo-delta-sha256")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from);
        let header_delta_sku = resp
            .headers()
            .get("x-hanzo-delta-sku")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from);
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            return Ok((status.as_u16(), None, body));
        }
        let parsed: Value = serde_json::from_str(&body)
            .with_context(|| format!("invalid JSON response from POST {url}: {body}"))?;
        let content = parsed
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("POST {url} response missing choices[0].message.content"))?
            .to_string();
        let resp_model = parsed
            .get("model")
            .and_then(Value::as_str)
            .map(String::from);
        let delta_sha256 = header_delta_sha.or_else(|| {
            parsed
                .get("delta_sha256")
                .and_then(Value::as_str)
                .map(String::from)
        });
        let delta_sku = header_delta_sku.or_else(|| {
            parsed
                .get("delta_sku")
                .and_then(Value::as_str)
                .map(String::from)
        });
        Ok((
            status.as_u16(),
            Some(ChatCompletionReply {
                content,
                model: resp_model,
                delta_sha256,
                delta_sku,
            }),
            body,
        ))
    }

    /// `POST /v1/chat/completions` scoped by `(x-org-id, x-project-id)`, returning a parsed
    /// [`ChatCompletionReply`] (including `x-hanzo-delta-sha256`).
    pub async fn chat_completion_scoped(
        &self,
        model: &str,
        org_id: Option<&str>,
        project_id: Option<&str>,
        prompt: &str,
    ) -> Result<ChatCompletionReply> {
        let (code, reply, body) = self
            .chat_completion_raw_status(model, org_id, project_id, prompt)
            .await?;
        match reply {
            Some(r) => Ok(r),
            None => bail!(
                "POST {}/v1/chat/completions failed ({code}): {body}",
                self.base_url
            ),
        }
    }
}

/// Fail-closed verification that Engine's live identity matches the revision's bound digests.
pub(super) fn verify_engine_identity_matches(
    identity: &EngineLearningIdentity,
    record: &RevisionRecord,
) -> Result<()> {
    verify_real_identity_digests(
        identity.base_model_sha256.as_deref(),
        identity.tokenizer_sha256.as_deref(),
        &record.model,
    )
    .context("Engine /v1/learning/identity returned invalid or synthetic model/tokenizer hashes")?;
    let want_base = record
        .base_model_sha256
        .as_deref()
        .ok_or_else(|| anyhow!("revision `{}` missing base_model_sha256", record.rev))?;
    let want_tok = record
        .tokenizer_sha256
        .as_deref()
        .ok_or_else(|| anyhow!("revision `{}` missing tokenizer_sha256", record.rev))?;
    let live_base = identity.base_model_sha256.as_deref().unwrap_or("");
    let live_tok = identity.tokenizer_sha256.as_deref().unwrap_or("");
    if !live_base.eq_ignore_ascii_case(want_base) {
        bail!(
            "Engine base_model_sha256 `{live_base}` does not match revision `{}` bound `{want_base}`",
            record.rev
        );
    }
    if !live_tok.eq_ignore_ascii_case(want_tok) {
        bail!(
            "Engine tokenizer_sha256 `{live_tok}` does not match revision `{}` bound `{want_tok}`",
            record.rev
        );
    }
    Ok(())
}

impl WeightsManager {
    pub(super) fn resolved_org_for(&self, record: &RevisionRecord) -> String {
        let org = record
            .org_id
            .as_deref()
            .map(String::from)
            .or_else(|| resolve_org_id(None, &self.policy));
        effective_org_id(org.as_deref())
    }

    pub(super) fn build_activate_request(
        &self,
        ver_dir: &Path,
        record: &RevisionRecord,
        mode: &str,
    ) -> Result<EngineLearningActivateRequest> {
        let kind = record.effective_artifact_kind();
        let base_sha = record
            .base_model_sha256
            .clone()
            .ok_or_else(|| anyhow!("revision `{}` missing base_model_sha256", record.rev))?;
        let tok_sha = record
            .tokenizer_sha256
            .clone()
            .ok_or_else(|| anyhow!("revision `{}` missing tokenizer_sha256", record.rev))?;

        let (delta_path, delta_sha256) = if kind.has_delta() {
            let p = ver_dir.join(DELTA_SAFETENSORS_FILE);
            let canon = std::fs::canonicalize(&p)
                .with_context(|| format!("canonicalizing {}", p.display()))?;
            let sha = record
                .resolved_delta_sha256()
                .ok_or_else(|| anyhow!("revision `{}` missing delta_sha256", record.rev))?
                .to_string();
            (Some(canon.display().to_string()), Some(sha))
        } else {
            (None, None)
        };

        let bank_path = if kind.has_hmem() {
            let p = ver_dir.join(PROJECT_HMEM_FILE);
            let canon = std::fs::canonicalize(&p)
                .with_context(|| format!("canonicalizing {}", p.display()))?;
            Some(canon.display().to_string())
        } else {
            None
        };

        let org_id = Some(self.resolved_org_for(record));
        Ok(EngineLearningActivateRequest {
            org_id,
            project_id: record.project_id.clone(),
            revision: record.rev.clone(),
            model: Some(record.model.clone()),
            bank_path: bank_path.clone(),
            hmem_path: bank_path,
            delta_path,
            base_model_sha256: base_sha.clone(),
            tokenizer_sha256: tok_sha.clone(),
            expected_base_model_sha256: base_sha,
            expected_tokenizer_sha256: tok_sha,
            delta_sha256,
            artifact_kind: Some(kind),
            mode: Some(mode.to_string()),
            eval_probe_id: (mode == "eval_probe")
                .then(|| format!("probe-{:032x}", rand::random::<u128>())),
        })
    }

    /// Route runtime activation strictly by `ArtifactKind`:
    /// - `CompressedDeltaBundle`: `/v1/learning/identity` + `/v1/learning/activate` ONLY.
    /// - `Hybrid`: `/v1/learning/activate` when supported; legacy `.hmem`-only fallback on 404.
    /// - `HmemMemoryBank`: `/v1/learning/activate` when supported, else `/v1/memory/banks/mount`.
    pub(super) async fn activate_revision_on_engine(
        &self,
        client: &EngineMemoryClient,
        ver_dir: &Path,
        record: &RevisionRecord,
        mode: &str,
    ) -> Result<TypedActivationOutcome> {
        let kind = record.effective_artifact_kind();
        let org_id = self.resolved_org_for(record);

        match kind {
            ArtifactKind::CompressedDeltaBundle => {
                let identity = client
                    .learning_identity(
                        Some(&record.model),
                        Some(&org_id),
                        Some(&record.project_id),
                    )
                    .await
                    .context("verifying Engine identity before CompressedDeltaBundle activation")?;
                verify_engine_identity_matches(&identity, record)?;
                let req = self.build_activate_request(ver_dir, record, mode)?;
                let resp = client.activate_learning(&req).await?;
                Ok(TypedActivationOutcome {
                    used_learning_api: true,
                    delta_sku: resp.delta_sku,
                    delta_sha256: resp.delta_sha256.or(req.delta_sha256),
                    engine_mvcc_rev: resp.mvcc_rev,
                    engine_bank_id: resp.bank_id,
                })
            }
            ArtifactKind::Hybrid | ArtifactKind::HmemMemoryBank => {
                if let Some(identity) = client
                    .try_learning_identity(
                        Some(&record.model),
                        Some(&org_id),
                        Some(&record.project_id),
                    )
                    .await?
                {
                    verify_engine_identity_matches(&identity, record)?;
                    let req = self.build_activate_request(ver_dir, record, mode)?;
                    let resp = client.activate_learning(&req).await?;
                    Ok(TypedActivationOutcome {
                        used_learning_api: true,
                        delta_sku: resp.delta_sku,
                        delta_sha256: resp.delta_sha256.or(req.delta_sha256),
                        engine_mvcc_rev: resp.mvcc_rev,
                        engine_bank_id: resp.bank_id,
                    })
                } else {
                    // Legacy Engine without `/v1/learning/*`: mount ONLY `.hmem` (NEVER `.safetensors`).
                    let hmem_path = ver_dir.join(PROJECT_HMEM_FILE);
                    let mount_resp = client
                        .mount_bank(&hmem_path, Some(&record.model), &record.namespace)
                        .await?;
                    Ok(TypedActivationOutcome {
                        used_learning_api: false,
                        delta_sku: None,
                        delta_sha256: record.resolved_delta_sha256().map(String::from),
                        engine_mvcc_rev: Some(mount_resp.mvcc_rev),
                        engine_bank_id: mount_resp.bank_id,
                    })
                }
            }
        }
    }

    /// Re-verify checksums, artifact framing, and live Engine identity for the currently
    /// promoted `Qualified` revision under `current/`, and reactivate its exact `delta_sha256`
    /// SKU (or `.hmem` bank) on a fresh Engine/Gen startup BEFORE serving inference.
    pub async fn reactivate_current_revision(
        &self,
        opts: ReactivateOptions,
    ) -> Result<ReactivationResult> {
        let mut manifest = self.load_manifest(&opts.scope)?;
        let Some(active_rev) = manifest.active_rev.clone() else {
            return Ok(ReactivationResult {
                reactivated: false,
                rev: None,
                artifact_kind: None,
                delta_sku: None,
                delta_sha256: None,
                engine_mvcc_rev: None,
            });
        };
        let current_dir = self.current_dir(&opts.scope)?;
        if !current_dir.exists() {
            bail!(
                "manifest declares active_rev `{active_rev}` but `{}` is missing",
                current_dir.display()
            );
        }
        let rev_toml_raw = std::fs::read_to_string(current_dir.join(REVISION_TOML_FILE))
            .with_context(|| format!("reading {}/{REVISION_TOML_FILE}", current_dir.display()))?;
        let current_record: RevisionRecord =
            toml::from_str(&rev_toml_raw).context("parsing current/revision.toml")?;
        if current_record.rev != active_rev {
            bail!(
                "current/revision.toml rev `{}` does not match manifest active_rev `{active_rev}`",
                current_record.rev
            );
        }
        if current_record.status != RevisionStatus::Qualified {
            let delta_sha256 = current_record.resolved_delta_sha256().map(String::from);
            return Ok(ReactivationResult {
                reactivated: false,
                rev: Some(active_rev),
                artifact_kind: Some(current_record.effective_artifact_kind()),
                delta_sku: current_record.delta_sku.clone(),
                delta_sha256,
                engine_mvcc_rev: current_record.engine_mvcc_rev,
            });
        }

        // Re-verify checksums, real identity digests, and binary framing fail-closed.
        verify_revision_checksums(&current_dir, &current_record)?;
        verify_real_identity_digests(
            current_record.base_model_sha256.as_deref(),
            current_record.tokenizer_sha256.as_deref(),
            &current_record.model,
        )?;
        let kind = current_record.effective_artifact_kind();
        if kind.has_delta() {
            let expected_manifest = current_record
                .artifacts
                .as_ref()
                .map(|a| a.trainable_variable_manifest.as_slice())
                .unwrap_or(&[]);
            verify_compressed_delta_safetensors(
                &current_dir.join(DELTA_SAFETENSORS_FILE),
                expected_manifest,
            )?;
        }
        if kind.has_hmem() {
            verify_engine_hmem_file(
                &current_dir.join(PROJECT_HMEM_FILE),
                Some(&current_record.namespace),
                self.policy.privacy.exclude_secrets,
            )?;
        }

        let engine_url = resolve_engine_url(opts.engine_url.as_deref(), &self.policy).ok_or_else(
            || {
                anyhow!(
                    "cannot reactivate Qualified revision `{active_rev}` without `--engine-url` or `HANZO_ENGINE_URL`"
                )
            },
        )?;
        let admin_token = resolve_engine_admin_token(opts.admin_token.as_deref(), &self.policy);
        let client = EngineMemoryClient::new(&engine_url, admin_token, &self.policy)?;
        let ver_dir = self.version_dir(&opts.scope, &active_rev)?;
        let outcome = self
            .activate_revision_on_engine(&client, &ver_dir, &current_record, "activate")
            .await
            .with_context(|| format!("reactivating Qualified revision `{active_rev}` on Engine"))?;

        if let Some(entry) = manifest.find_rev_mut(&active_rev) {
            entry.artifact_kind = kind;
            if outcome.delta_sku.is_some() {
                entry.delta_sku = outcome.delta_sku.clone();
            }
            if outcome.delta_sha256.is_some() {
                entry.delta_sha256 = outcome.delta_sha256.clone();
            }
            if outcome.engine_mvcc_rev.is_some() {
                entry.engine_mvcc_rev = outcome.engine_mvcc_rev;
            }
            if outcome.engine_bank_id.is_some() {
                entry.engine_bank_id = outcome.engine_bank_id.clone();
            }
            let rev_toml = toml::to_string_pretty(entry).context("updating revision.toml")?;
            atomic_write(&ver_dir.join(REVISION_TOML_FILE), rev_toml.as_bytes())?;
        }
        let fallback_sha = current_record.resolved_delta_sha256().map(String::from);
        manifest.artifact_kind = Some(kind);
        manifest.delta_sku = outcome.delta_sku.clone().or(current_record.delta_sku);
        manifest.delta_sha256 = outcome.delta_sha256.clone().or(fallback_sha);
        manifest.events.push(LifecycleEvent {
            timestamp: Utc::now().to_rfc3339(),
            action: "reactivate".to_string(),
            rev: active_rev.clone(),
            from_rev: None,
            detail: format!(
                "reactivated Qualified `{kind}` revision on Engine (delta_sku={:?}, mvcc_rev={:?})",
                manifest.delta_sku, outcome.engine_mvcc_rev
            ),
        });
        self.save_manifest(&opts.scope, &manifest)?;

        Ok(ReactivationResult {
            reactivated: true,
            rev: Some(active_rev),
            artifact_kind: Some(kind),
            delta_sku: manifest.delta_sku,
            delta_sha256: manifest.delta_sha256,
            engine_mvcc_rev: outcome.engine_mvcc_rev,
        })
    }

    /// Roll back Engine runtime to `target` (either via `/v1/learning/activate` or legacy MVCC).
    pub(super) async fn rollback_engine_to_revision(
        &self,
        client: &EngineMemoryClient,
        target_ver_dir: &Path,
        target: &RevisionRecord,
        active_record: Option<&RevisionRecord>,
    ) -> Result<(Option<u32>, Option<String>, Option<String>)> {
        let target_kind = target.effective_artifact_kind();
        let org_id = self.resolved_org_for(target);
        let use_learning_api = target_kind == ArtifactKind::CompressedDeltaBundle
            || active_record.is_some_and(|r| r.delta_sku.is_some())
            || client
                .try_learning_identity(
                    Some(&target.model),
                    Some(&org_id),
                    Some(&target.project_id),
                )
                .await?
                .is_some();

        if use_learning_api {
            let outcome = self
                .activate_revision_on_engine(client, target_ver_dir, target, "activate")
                .await
                .with_context(|| {
                    format!("reactivating prior revision `{}` during rollback", target.rev)
                })?;
            Ok((outcome.engine_mvcc_rev, outcome.delta_sku, outcome.delta_sha256))
        } else {
            let target_mvcc = target.engine_mvcc_rev.unwrap_or(0);
            let rb = client
                .rollback_banks(target_mvcc, Some(&target.model), &target.namespace)
                .await
                .with_context(|| {
                    format!(
                        "rolling back Engine to mvcc_rev={target_mvcc} for `{}`",
                        target.rev
                    )
                })?;
            Ok((
                Some(rb.mvcc_rev),
                target.delta_sku.clone(),
                target.resolved_delta_sha256().map(String::from),
            ))
        }
    }

    /// Deactivate Engine runtime back to pure baseline via `/v1/learning/deactivate` (or legacy
    /// `/v1/memory/banks/rollback` to `target_rev = 0`).
    pub(super) async fn deactivate_engine_to_baseline(
        &self,
        client: &EngineMemoryClient,
        project_id: &str,
        namespace: &str,
        manifest_org_id: Option<&str>,
        active_record: Option<&RevisionRecord>,
    ) -> Result<(Option<u32>, bool)> {
        let active_kind = active_record.map(RevisionRecord::effective_artifact_kind);
        let active_org = active_record
            .map(|r| self.resolved_org_for(r))
            .unwrap_or_else(|| {
                effective_org_id(manifest_org_id.or(self.policy.org_id.as_deref()))
            });
        let use_learning_api = active_kind == Some(ArtifactKind::CompressedDeltaBundle)
            || active_record.is_some_and(|r| r.delta_sku.is_some())
            || client
                .try_learning_identity(
                    Some(&self.policy.model),
                    Some(&active_org),
                    Some(project_id),
                )
                .await?
                .is_some();

        if use_learning_api {
            let deact = client
                .deactivate_learning(Some(&active_org), project_id, Some(&self.policy.model))
                .await
                .context("deactivating project learning via POST /v1/learning/deactivate")?;
            if active_record.is_some_and(|r| r.delta_sku.is_some()) && !deact.unmounted_delta {
                bail!(
                    "POST /v1/learning/deactivate reported unmounted_delta=false for active delta_sku"
                );
            }
            Ok((deact.mvcc_rev.or(Some(0)), deact.unmounted_delta))
        } else {
            let rb = client
                .rollback_banks(0, Some(&self.policy.model), namespace)
                .await
                .context("rolling back Engine to baseline (mvcc_rev=0)")?;
            if rb.active_banks > 0 {
                if let Some(bank_id) = active_record.and_then(|r| r.engine_bank_id.as_deref()) {
                    let _ = client
                        .unmount_bank(bank_id, Some(namespace), Some(&self.policy.model))
                        .await?;
                }
            }
            Ok((Some(rb.mvcc_rev), false))
        }
    }
}
