//! Verified direct loopback serving engine handle (`EngineHandle`).
//!
//! Type-safe invariant: an [`EngineHandle`] cannot be constructed without first
//! refusing gateway aliases / non-loopback hosts and verifying
//! `GET /v1/learning/identity` against the expected 64-hex checkpoint SHA-256.

use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};

use crate::embedded::minimal::boundary::{extract_url_host, is_gateway_alias_host};
use crate::learning::engine_identity::{self, ensure_response_model, VerifiedEngine};
use crate::wedges::{
    build_user_and_session_memory, reject_gateway_endpoint, HmemMode, WedgeEngineStamp,
};

use super::{extract_logprob_stats, EvalPolicy};

/// Type-safe proof of a verified direct loopback serving engine.
#[derive(Debug, Clone)]
pub struct EngineHandle {
    verified: VerifiedEngine,
    token: Option<String>,
    http: reqwest::Client,
}

#[derive(Debug, Clone)]
pub(crate) struct EngineTurn {
    pub content: String,
    pub request_id: String,
    pub completion_tokens: u64,
    pub ttft_ms: f64,
    pub itl_ms: f64,
    pub wall_ms: u64,
    pub token_confidence: Option<f64>,
    pub token_margin: Option<f64>,
    pub session_memory_evidence: Option<Value>,
}

impl EngineHandle {
    /// Refuse gateway aliases / non-loopback endpoints, verify `/v1/learning/identity`
    /// against `expected_checkpoint_sha256`, and return a pinned handle.
    pub async fn connect(policy: &EvalPolicy) -> Result<Self> {
        policy.validate()?;
        let trimmed = policy.engine_url.trim().trim_end_matches('/');
        let host = extract_url_host(trimmed)?;
        if is_gateway_alias_host(&host) {
            bail!("GATEWAY_ALIAS_REFUSED: refusing gateway endpoint '{trimmed}' (host '{host}')");
        }
        reject_gateway_endpoint(trimmed)?;
        let verified = engine_identity::verify(
            trimmed,
            policy.expected_checkpoint_sha256.trim(),
            policy.model.as_deref(),
            policy.token.clone(),
        )
        .await?;
        let http = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .context("building manifest eval HTTP client")?;
        Ok(Self {
            verified,
            token: policy.token.clone(),
            http,
        })
    }

    pub fn verified(&self) -> &VerifiedEngine {
        &self.verified
    }

    pub fn stamp(&self, hmem_mode: HmemMode) -> WedgeEngineStamp {
        WedgeEngineStamp {
            verified: true,
            engine_url: self.verified.url.clone(),
            model_id: self.verified.model_id.clone(),
            checkpoint_sha256: self.verified.base_model_sha256.clone(),
            tokenizer_sha256: self.verified.tokenizer_sha256.clone(),
            engine_build: self.verified.build.clone(),
            session_memory_mode: hmem_mode.as_str().to_string(),
        }
    }

    /// Re-verify `/v1/learning/identity` after the final item (zero drift invariant).
    pub async fn recheck(&self) -> Result<()> {
        self.verified.recheck(self.token.clone()).await
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn complete(
        &self,
        system_prompt: &str,
        history_prefix: Option<&str>,
        user_prompt: &str,
        hmem_mode: HmemMode,
        controller_sha256: Option<&str>,
        temperature: f64,
        max_tokens: u32,
        request_logprobs: bool,
        timeout: Duration,
    ) -> Result<EngineTurn> {
        let (user_content, session_memory) = build_user_and_session_memory(
            history_prefix,
            user_prompt,
            hmem_mode,
            controller_sha256,
        )?;
        let mut body = json!({
            "model": self.verified.model_id,
            "messages": [
                { "role": "system", "content": system_prompt },
                { "role": "user", "content": user_content }
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": false
        });
        if request_logprobs {
            body["logprobs"] = json!(true);
            body["top_logprobs"] = json!(2);
        }
        if let Some(sm) = session_memory {
            body["session_memory"] = serde_json::to_value(sm)?;
        }

        let url = format!("{}/v1/chat/completions", self.verified.url);
        let mut req = self.http.post(&url).json(&body);
        if let Some(tok) = self.token.as_deref().filter(|t| !t.trim().is_empty()) {
            req = req.bearer_auth(tok);
        }

        let started = Instant::now();
        let fut = async {
            let resp = req.send().await.with_context(|| format!("POST {url}"))?;
            let status = resp.status();
            let header_req_id = resp
                .headers()
                .get("x-request-id")
                .and_then(|v| v.to_str().ok())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let raw_text = resp.text().await.unwrap_or_default();
            Ok::<_, anyhow::Error>((status, header_req_id, raw_text))
        };

        let (status, header_req_id, raw_text) =
            tokio::time::timeout(timeout, fut).await.map_err(|_| {
                anyhow!(
                    "ITEM_TIMEOUT: engine call exceeded {}s hard per-item timeout",
                    timeout.as_secs()
                )
            })??;
        let wall_ms = started.elapsed().as_millis() as u64;

        if !status.is_success() {
            bail!(
                "engine POST {url} failed with HTTP {}: {}",
                status.as_u16(),
                crate::stream::cut(raw_text.trim(), 240)
            );
        }

        let payload: Value =
            serde_json::from_str(&raw_text).context("decoding /v1/chat/completions JSON")?;
        ensure_response_model(
            &self.verified.model_id,
            payload.get("model").and_then(Value::as_str),
        )?;

        let request_id = header_req_id
            .or_else(|| {
                payload
                    .get("id")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
            })
            .ok_or_else(|| anyhow!("engine response missing request id"))?;

        let content = payload
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let completion_tokens = payload
            .pointer("/usage/completion_tokens")
            .and_then(Value::as_u64)
            .unwrap_or_else(|| content.split_whitespace().count() as u64);
        let ttft_ms = payload
            .pointer("/timings/ttft_ms")
            .or_else(|| payload.pointer("/timings/prompt_ms"))
            .and_then(Value::as_f64)
            .unwrap_or(wall_ms as f64);
        let itl_ms = payload
            .pointer("/timings/predicted_per_token_ms")
            .and_then(Value::as_f64)
            .unwrap_or_else(|| {
                if completion_tokens > 0 {
                    wall_ms as f64 / completion_tokens as f64
                } else {
                    wall_ms as f64
                }
            });
        let (token_confidence, token_margin) =
            extract_logprob_stats(payload.pointer("/choices/0/logprobs"));
        let session_memory_evidence = payload
            .pointer("/timings/run/session_memory")
            .cloned()
            .filter(|v| !v.is_null());

        Ok(EngineTurn {
            content,
            request_id,
            completion_tokens,
            ttft_ms,
            itl_ms,
            wall_ms,
            token_confidence,
            token_margin,
            session_memory_evidence,
        })
    }
}
