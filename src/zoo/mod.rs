//! Typed async client for the canonical `/v1/zoo/*` Intelligence Network API.
//!
//! Speaks:
//! - `GET /v1/zoo/health`
//! - `GET /v1/zoo/overview`
//! - `GET /v1/zoo/models`
//! - `GET /v1/zoo/models/:id`
//! - `GET /v1/zoo/datasets`
//! - `GET /v1/zoo/runs`
//! - `GET /v1/zoo/federated`
//! - `GET /v1/zoo/chain`
//! - `GET /v1/zoo/memory-banks`
//! - `GET /v1/zoo/commons`
//!
//! Defaults to `HANZO_API_URL` or `https://api.hanzo.ai`, attaches Bearer
//! Pure-PQ/IAM credentials when present, and fails closed on HTTP `401`/`403`
//! (private visibility gates), non-2xx status codes, and malformed payloads.

pub mod cli;

#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::fmt;
use std::time::Duration;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::embedded::minimal::build_http_client;
use crate::embedded::minimal::eval::check_cloud_egress_env;
use crate::native_repl::is_loopback_api;

/// Default public Hanzo API origin when `HANZO_API_URL` is unset.
pub const DEFAULT_ZOO_API_URL: &str = "https://api.hanzo.ai";

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);

/// Structured fail-closed error returned by [`ZooClient`].
#[derive(Debug)]
pub enum ZooError {
    /// HTTP 403 — private visibility gate or missing scope/grant.
    Forbidden { endpoint: String, message: String },
    /// HTTP 401 — missing or invalid Bearer token.
    Unauthorized { endpoint: String, message: String },
    /// HTTP 404 — requested model or resource does not exist.
    NotFound { endpoint: String, message: String },
    /// Any other non-2xx HTTP response.
    HttpStatus {
        endpoint: String,
        status: u16,
        message: String,
    },
    /// Blocked by local placement/egress policy (`HANZO_AIRGAPPED` / `HANZO_LOCAL_ONLY`).
    EgressDenied(String),
    /// Network or HTTP client transport failure.
    Transport { endpoint: String, message: String },
    /// JSON response failed typed deserialization.
    Decode { endpoint: String, message: String },
    /// Caller supplied an invalid argument (e.g., empty model id).
    InvalidInput(String),
}

impl fmt::Display for ZooError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Forbidden { endpoint, message } => {
                write!(f, "zoo access forbidden (HTTP 403) at {endpoint}: {message}")
            }
            Self::Unauthorized { endpoint, message } => {
                write!(f, "zoo authentication required (HTTP 401) at {endpoint}: {message}")
            }
            Self::NotFound { endpoint, message } => {
                write!(f, "zoo resource not found (HTTP 404) at {endpoint}: {message}")
            }
            Self::HttpStatus {
                endpoint,
                status,
                message,
            } => write!(f, "zoo request failed (HTTP {status}) at {endpoint}: {message}"),
            Self::EgressDenied(msg) => write!(f, "zoo egress denied: {msg}"),
            Self::Transport { endpoint, message } => {
                write!(f, "zoo transport error at {endpoint}: {message}")
            }
            Self::Decode { endpoint, message } => {
                write!(f, "zoo response decode error at {endpoint}: {message}")
            }
            Self::InvalidInput(msg) => write!(f, "invalid zoo input: {msg}"),
        }
    }
}

impl std::error::Error for ZooError {}

/// Normalized base URL (strips trailing `/` and `/v1`).
pub fn normalize_base_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    trimmed
        .strip_suffix("/v1")
        .unwrap_or(trimmed)
        .trim_end_matches('/')
        .to_string()
}

/// Percent-encode a single URL path segment (RFC 3986 unreserved set).
fn encode_path_segment(seg: &str) -> String {
    let mut out = String::with_capacity(seg.len());
    for b in seg.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Async client for the canonical `/v1/zoo/*` Intelligence Network endpoints.
#[derive(Debug, Clone)]
pub struct ZooClient {
    base_url: String,
    token: Option<String>,
    org: Option<String>,
    http: reqwest::Client,
}

impl ZooClient {
    /// Construct a client targeting `base_url` with optional Bearer token and org.
    pub fn new(
        base_url: impl AsRef<str>,
        token: Option<String>,
        org: Option<String>,
    ) -> Result<Self, ZooError> {
        let normalized = normalize_base_url(base_url.as_ref());
        if normalized.is_empty() {
            return Err(ZooError::InvalidInput("base_url must not be empty".into()));
        }
        let loopback = is_loopback_api(&normalized);
        if !loopback {
            check_cloud_egress_env().map_err(|e| ZooError::EgressDenied(e.to_string()))?;
        }
        let http = build_http_client(loopback, DEFAULT_TIMEOUT)
            .map_err(|e| ZooError::Transport {
                endpoint: normalized.clone(),
                message: e.to_string(),
            })?;
        Ok(Self {
            base_url: normalized,
            token: token.map(|t| t.trim().to_string()).filter(|t| !t.is_empty()),
            org: org.map(|o| o.trim().to_string()).filter(|o| !o.is_empty()),
            http,
        })
    }

    /// Resolve base URL (`api_override` -> `HANZO_API_URL` -> `https://api.hanzo.ai`)
    /// and optional Pure-PQ/IAM Bearer token (`token_override` -> `HANZO_API_KEY` /
    /// `HANZO_TOKEN` / `HANZO_PQ_TOKEN`).
    pub fn from_env(
        api_override: Option<&str>,
        token_override: Option<&str>,
        org_override: Option<&str>,
    ) -> Result<Self, ZooError> {
        let base = api_override
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| {
                std::env::var("HANZO_API_URL")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or_else(|| DEFAULT_ZOO_API_URL.to_string());

        let token = token_override
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| {
                ["HANZO_API_KEY", "HANZO_TOKEN", "HANZO_PQ_TOKEN"]
                    .iter()
                    .find_map(|k| {
                        std::env::var(k)
                            .ok()
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty())
                    })
            });

        let org = org_override
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        Self::new(base, token, org)
    }

    /// The normalized API origin this client targets.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    async fn get_json<T: DeserializeOwned>(&self, path: &str) -> Result<T, ZooError> {
        let url = format!("{}{path}", self.base_url);
        let mut req = self.http.get(&url).header("Accept", "application/json");
        if let Some(tok) = &self.token {
            req = req.bearer_auth(tok);
        }
        if let Some(org) = &self.org {
            req = req.header("X-Org-Id", org);
        }
        let resp = req.send().await.map_err(|e| ZooError::Transport {
            endpoint: path.to_string(),
            message: e.to_string(),
        })?;
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            let msg = extract_error_message(&body);
            return Err(match status.as_u16() {
                401 => ZooError::Unauthorized {
                    endpoint: path.to_string(),
                    message: msg,
                },
                403 => ZooError::Forbidden {
                    endpoint: path.to_string(),
                    message: msg,
                },
                404 => ZooError::NotFound {
                    endpoint: path.to_string(),
                    message: msg,
                },
                code => ZooError::HttpStatus {
                    endpoint: path.to_string(),
                    status: code,
                    message: msg,
                },
            });
        }
        serde_json::from_str(&body).map_err(|e| ZooError::Decode {
            endpoint: path.to_string(),
            message: format!("{e}: {}", crate::stream::cut(body.trim(), 200)),
        })
    }

    pub async fn health(&self) -> Result<ZooHealth, ZooError> {
        self.get_json("/v1/zoo/health").await
    }

    pub async fn overview(&self) -> Result<ZooOverview, ZooError> {
        self.get_json("/v1/zoo/overview").await
    }

    pub async fn models(&self) -> Result<ZooModelsResponse, ZooError> {
        self.get_json("/v1/zoo/models").await
    }

    pub async fn model(&self, id: &str) -> Result<ZooModel, ZooError> {
        let trimmed = id.trim();
        if trimmed.is_empty() {
            return Err(ZooError::InvalidInput("model id must not be empty".into()));
        }
        let encoded = encode_path_segment(trimmed);
        self.get_json(&format!("/v1/zoo/models/{encoded}")).await
    }

    pub async fn datasets(&self) -> Result<ZooDatasetsResponse, ZooError> {
        self.get_json("/v1/zoo/datasets").await
    }

    pub async fn runs(&self) -> Result<ZooRunsResponse, ZooError> {
        self.get_json("/v1/zoo/runs").await
    }

    pub async fn federated(&self) -> Result<ZooFederatedResponse, ZooError> {
        self.get_json("/v1/zoo/federated").await
    }

    pub async fn chain(&self) -> Result<ZooChainStatus, ZooError> {
        self.get_json("/v1/zoo/chain").await
    }

    pub async fn memory_banks(&self) -> Result<ZooMemoryBanksResponse, ZooError> {
        self.get_json("/v1/zoo/memory-banks").await
    }

    pub async fn commons(&self) -> Result<ZooCommonsResponse, ZooError> {
        self.get_json("/v1/zoo/commons").await
    }
}

fn extract_error_message(body: &str) -> String {
    if let Ok(v) = serde_json::from_str::<Value>(body) {
        if let Some(m) = v
            .pointer("/error/message")
            .or_else(|| v.get("message"))
            .or_else(|| v.get("error"))
            .and_then(Value::as_str)
        {
            if !m.trim().is_empty() {
                return crate::stream::cut(m.trim(), 240);
            }
        }
    }
    let trimmed = body.trim();
    if trimmed.is_empty() {
        "empty error body".to_string()
    } else {
        crate::stream::cut(trimmed, 240)
    }
}

/// `GET /v1/zoo/health`
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ZooHealth {
    pub status: String,
    pub ok: Option<bool>,
    pub service: Option<String>,
    pub version: Option<String>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// `GET /v1/zoo/overview`
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ZooOverview {
    pub status: Option<String>,
    pub network: Option<String>,
    #[serde(alias = "modelsCount", alias = "model_count")]
    pub models: Option<u64>,
    #[serde(alias = "datasetsCount", alias = "dataset_count")]
    pub datasets: Option<u64>,
    #[serde(alias = "runsCount", alias = "run_count")]
    pub runs: Option<u64>,
    #[serde(alias = "memoryBanks", alias = "memory_bank_count")]
    pub memory_banks: Option<u64>,
    #[serde(alias = "federatedNodes", alias = "active_nodes")]
    pub federated_nodes: Option<u64>,
    #[serde(alias = "chainId")]
    pub chain_id: Option<u64>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// One model entry returned by `/v1/zoo/models` or `/v1/zoo/models/:id`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ZooModel {
    pub id: String,
    pub name: Option<String>,
    pub family: Option<String>,
    pub visibility: Option<String>,
    pub license: Option<String>,
    #[serde(alias = "contextWindow")]
    pub context_window: Option<u64>,
    #[serde(alias = "checkpointSha256")]
    pub checkpoint_sha256: Option<String>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// `GET /v1/zoo/models`
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ZooModelsResponse {
    #[serde(alias = "data", alias = "items")]
    pub models: Vec<ZooModel>,
    pub total: Option<usize>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// One dataset entry returned by `/v1/zoo/datasets`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ZooDataset {
    pub id: String,
    pub name: Option<String>,
    pub visibility: Option<String>,
    pub license: Option<String>,
    pub records: Option<u64>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// `GET /v1/zoo/datasets`
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ZooDatasetsResponse {
    #[serde(alias = "data", alias = "items")]
    pub datasets: Vec<ZooDataset>,
    pub total: Option<usize>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// One training/eval run entry returned by `/v1/zoo/runs`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ZooRun {
    pub id: String,
    pub model: Option<String>,
    pub status: Option<String>,
    pub visibility: Option<String>,
    #[serde(alias = "createdAt")]
    pub created_at: Option<String>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// `GET /v1/zoo/runs`
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ZooRunsResponse {
    #[serde(alias = "data", alias = "items")]
    pub runs: Vec<ZooRun>,
    pub total: Option<usize>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// One federated node/round entry returned by `/v1/zoo/federated`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ZooFederatedRound {
    pub id: String,
    pub status: Option<String>,
    pub participants: Option<u64>,
    pub model: Option<String>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// `GET /v1/zoo/federated`
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ZooFederatedResponse {
    pub status: Option<String>,
    #[serde(alias = "activeNodes")]
    pub active_nodes: Option<u64>,
    #[serde(alias = "data", alias = "items")]
    pub rounds: Vec<ZooFederatedRound>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// `GET /v1/zoo/chain`
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ZooChainStatus {
    pub network: Option<String>,
    #[serde(alias = "chainId")]
    pub chain_id: Option<u64>,
    #[serde(alias = "blockHeight", alias = "block_number")]
    pub block_height: Option<u64>,
    pub synced: Option<bool>,
    pub rpc: Option<String>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// Memory bank kind returned by `/v1/zoo/memory-banks`.
///
/// Canonical public spelling is `Mem` (`"mem"` / `.mem`); also accepts legacy
/// `"hmem_episodic"` on the wire for compatibility.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemBankKind {
    #[serde(alias = "hmem_episodic", alias = "hmem", alias = "mem_episodic")]
    Mem,
    #[serde(untagged)]
    Other(String),
}

impl MemBankKind {
    pub fn as_str(&self) -> &str {
        match self {
            Self::Mem => "mem",
            Self::Other(s) => s.as_str(),
        }
    }
}

/// One shared `Mem` (`.mem`) Memory Bank entry returned by `/v1/zoo/memory-banks`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ZooMemoryBank {
    pub id: String,
    pub name: Option<String>,
    #[serde(alias = "bank_type", alias = "bankType", alias = "format")]
    pub kind: Option<MemBankKind>,
    pub visibility: Option<String>,
    pub namespace: Option<String>,
    pub entries: Option<u64>,
    #[serde(alias = "sizeBytes")]
    pub size_bytes: Option<u64>,
    pub sha256: Option<String>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// `GET /v1/zoo/memory-banks`
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ZooMemoryBanksResponse {
    #[serde(alias = "memory_banks", alias = "memoryBanks", alias = "data", alias = "items")]
    pub banks: Vec<ZooMemoryBank>,
    pub total: Option<usize>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// One entry in the `zoo.network` Commons catalog returned by `/v1/zoo/commons`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ZooCommonsItem {
    pub id: String,
    pub title: Option<String>,
    pub kind: Option<String>,
    pub license: Option<String>,
    pub visibility: Option<String>,
    pub url: Option<String>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// `GET /v1/zoo/commons`
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ZooCommonsResponse {
    pub network: Option<String>,
    #[serde(alias = "commons", alias = "data")]
    pub items: Vec<ZooCommonsItem>,
    pub total: Option<usize>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}
