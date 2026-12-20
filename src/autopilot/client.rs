//! Native Rust HTTP client for the research & GPU workflow control plane:
//! - `POST /v1/research/expected-runs` (pre-register surgical run)
//! - `POST /v1/workflow/namespaces/gpu-jobs/activities` (`when_idle_only: true`)
//! - `POST /v1/research/artifacts` (the server hashes the bytes -> `EvidenceRef`), `GET` them back by hash
//! - `POST /v1/research/candidates`, `/v1/research/expected-runs` and `/v1/science/review` (`post_json`)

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
            .timeout(Duration::from_secs(300))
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

    /// The client for the signed-in account: the API and the IAM token the `hanzo` CLI holds.
    pub async fn signed_in(api: Option<&str>) -> Result<Self> {
        let (api, token, _) = crate::embedded::minimal::eval::resolve_cloud_auth(api, None, None).await?;
        Self::new(api, Some(token))
    }

    /// `POST <path>` with a JSON body; a status other than 2xx is an error carrying the body.
    pub async fn post_json(&self, path: &str, body: &Value) -> Result<Value> {
        let url = format!("{}{path}", self.base_url);
        let resp = self.apply_auth(self.http.post(&url).json(body)).send().await.with_context(|| format!("POST {url}"))?;
        let status = resp.status();
        let text = resp.text().await.with_context(|| format!("POST {url}"))?;
        if !status.is_success() {
            bail!("POST {url} answered {status}: {text}");
        }
        serde_json::from_str(&text).with_context(|| format!("POST {url} did not answer JSON"))
    }

    /// The bytes the ledger holds under a SHA-256, checked against it.
    pub async fn get_artifact(&self, sha256: &str) -> Result<Vec<u8>> {
        let url = format!("{}/v1/research/artifacts/{sha256}", self.base_url);
        let resp = self.apply_auth(self.http.get(&url)).send().await.with_context(|| format!("GET {url}"))?;
        let status = resp.status();
        if !status.is_success() {
            bail!("GET {url} answered {status}");
        }
        let bytes = resp.bytes().await.with_context(|| format!("GET {url}"))?.to_vec();
        if sha256_hex_bytes(&bytes) != sha256 {
            bail!("GET {url} answered bytes of another digest");
        }
        Ok(bytes)
    }

    /// File bytes in the ledger (`POST /v1/research/artifacts`). The server hashes them and that
    /// hash is the artifact's identity; an answer naming another digest is refused.
    pub async fn upload_artifact(&self, run_id: &str, name: &str, kind: &str, media_type: &str, raw_bytes: &[u8]) -> Result<EvidenceRef> {
        let sha256 = sha256_hex_bytes(raw_bytes);
        let body = json!({
            "run_id": run_id, "artifact_id": name, "kind": kind, "media_type": media_type, "content_sha256": sha256,
            "content": base64::engine::general_purpose::STANDARD.encode(raw_bytes),
        });
        let answer = self.post_json("/v1/research/artifacts", &body).await?;
        if answer["sha256"].as_str() != Some(sha256.as_str()) {
            bail!("the ledger filed {name} under {}, not its digest {sha256}", answer["sha256"]);
        }
        Ok(EvidenceRef {
            artifact_id: format!("sha256:{sha256}"),
            name: name.to_string(),
            content_type: media_type.to_string(),
            uri: format!("{}/v1/research/artifacts/{sha256}", self.base_url),
            sha256,
        })
    }
}
