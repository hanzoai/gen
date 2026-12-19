//! Native Rust HTTP client for the research & GPU workflow control plane:
//! - `POST /v1/research/expected-runs` (pre-register surgical run)
//! - `POST /v1/workflow/namespaces/gpu-jobs/activities` (`when_idle_only: true`)
//! - `POST /v1/research/artifacts` (base64 immutable artifact upload -> `EvidenceRef`)

use std::time::Duration;

use anyhow::{bail, Context, Result};
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::wsp::math::sha256_hex_bytes;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpectedRunRegistration {
    pub run_id: String,
    pub protocol: String,
    pub model_id: String,
    pub checkpoint_sha256: String,
    pub harness_sha256: String,
    pub max_tensors: usize,
    pub max_rel_frob: f64,
    pub max_calign_leak: f64,
    pub watermark_interval_k: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpectedRunReceipt {
    pub run_id: String,
    pub accepted: bool,
    #[serde(default)]
    pub server_ref: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuActivityDispatch {
    pub run_id: String,
    pub activity_type: String,
    pub priority: String,
    /// Fair-share guard: MUST be `true` for background surgical/eval activities.
    pub when_idle_only: bool,
    pub payload: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuActivityReceipt {
    pub activity_id: String,
    pub queued: bool,
    pub when_idle_only: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceRef {
    pub artifact_id: String,
    pub name: String,
    pub content_type: String,
    pub sha256: String,
    pub uri: String,
}

#[derive(Debug, Clone)]
pub struct ResearchPlaneClient {
    base_url: String,
    bearer_token: Option<String>,
    http: reqwest::Client,
}

impl ResearchPlaneClient {
    pub fn new(base_url: impl Into<String>, bearer_token: Option<String>) -> Result<Self> {
        let trimmed = base_url.into().trim_end_matches('/').to_string();
        if trimmed.is_empty() {
            bail!("research plane base_url must be non-empty");
        }
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .context("building reqwest client for research plane")?;
        Ok(Self {
            base_url: trimmed,
            bearer_token,
            http,
        })
    }

    fn apply_auth(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        if let Some(tok) = &self.bearer_token {
            req.bearer_auth(tok)
        } else {
            req
        }
    }

    /// Pre-register an expected run on `POST /v1/research/expected-runs`.
    pub async fn register_expected_run(
        &self,
        reg: &ExpectedRunRegistration,
    ) -> Result<ExpectedRunReceipt> {
        let url = format!("{}/v1/research/expected-runs", self.base_url);
        let resp = self
            .apply_auth(self.http.post(&url).json(reg))
            .send()
            .await
            .with_context(|| format!("POST {url}"))?;
        let status = resp.status();
        let body: Value = resp
            .json()
            .await
            .unwrap_or_else(|_| json!({ "run_id": reg.run_id, "accepted": status.is_success() }));
        if !status.is_success() {
            bail!("POST {url} failed ({status}): {body}");
        }
        Ok(ExpectedRunReceipt {
            run_id: body["run_id"]
                .as_str()
                .unwrap_or(&reg.run_id)
                .to_string(),
            accepted: body["accepted"].as_bool().unwrap_or(true),
            server_ref: body["server_ref"]
                .as_str()
                .or_else(|| body["id"].as_str())
                .map(ToString::to_string),
        })
    }

    /// Dispatch a fair-share GPU job activity to
    /// `POST /v1/workflow/namespaces/gpu-jobs/activities` enforcing `when_idle_only: true`.
    pub async fn dispatch_gpu_activity(
        &self,
        mut req_body: GpuActivityDispatch,
    ) -> Result<GpuActivityReceipt> {
        if !req_body.when_idle_only {
            bail!("refusing GPU activity dispatch without when_idle_only=true (fair-share gate)");
        }
        req_body.when_idle_only = true;
        let url = format!(
            "{}/v1/workflow/namespaces/gpu-jobs/activities",
            self.base_url
        );
        let resp = self
            .apply_auth(self.http.post(&url).json(&req_body))
            .send()
            .await
            .with_context(|| format!("POST {url}"))?;
        let status = resp.status();
        let body: Value = resp.json().await.unwrap_or_else(|_| json!({}));
        if !status.is_success() {
            bail!("POST {url} failed ({status}): {body}");
        }
        Ok(GpuActivityReceipt {
            activity_id: body["activity_id"]
                .as_str()
                .or_else(|| body["id"].as_str())
                .unwrap_or("activity-unknown")
                .to_string(),
            queued: body["queued"].as_bool().unwrap_or(true),
            when_idle_only: body["when_idle_only"].as_bool().unwrap_or(true),
        })
    }

    /// Upload an immutable base64-encoded artifact to `POST /v1/research/artifacts`
    /// and return its canonical `EvidenceRef`.
    pub async fn upload_artifact(
        &self,
        run_id: &str,
        name: &str,
        content_type: &str,
        raw_bytes: &[u8],
    ) -> Result<EvidenceRef> {
        let sha256 = sha256_hex_bytes(raw_bytes);
        let content_base64 = base64::engine::general_purpose::STANDARD.encode(raw_bytes);
        let payload = json!({
            "run_id": run_id,
            "name": name,
            "content_type": content_type,
            "encoding": "base64",
            "immutable": true,
            "sha256": sha256,
            "content_base64": content_base64,
        });
        let url = format!("{}/v1/research/artifacts", self.base_url);
        let resp = self
            .apply_auth(self.http.post(&url).json(&payload))
            .send()
            .await
            .with_context(|| format!("POST {url}"))?;
        let status = resp.status();
        let body: Value = resp.json().await.unwrap_or_else(|_| json!({}));
        if !status.is_success() {
            bail!("POST {url} failed ({status}): {body}");
        }
        let artifact_id = body["artifact_id"]
            .as_str()
            .or_else(|| body["id"].as_str())
            .unwrap_or(&sha256[..16])
            .to_string();
        let uri = body["uri"]
            .as_str()
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("{}/v1/research/artifacts/{artifact_id}", self.base_url));
        Ok(EvidenceRef {
            artifact_id,
            name: name.to_string(),
            content_type: content_type.to_string(),
            sha256,
            uri,
        })
    }
}
