//! Pure-Rust evaluators for the 3 Frontier Wedges:
//! - `omniscience`: AA-Omniscience closed-book accuracy, abstention, non-hallucination & net score
//! - `gdp-pdf-mirror`: GDP.pdf v1.1 clean-room mirror (`suite_kind = "cleanroom_mirror"`)
//! - `terminal-bench`: Terminal-Bench 4.1 confined execution (`frontier` vs `grid`, Hierarchical Memory (HMEM))
//!
//! Zero Python, zero numpy, zero gateway alias benchmarking: every run verifies
//! `GET /v1/learning/identity` against a required 64-hex `--checkpoint-sha256`
//! on an explicit direct `--engine-url` before item 0, reuses `crate::rsi::stats`
//! for exact Wilson 95% CI and exact two-sided McNemar p-values, and fails closed
//! if `infra_error_rate > 0.05` (`DROPPED_SAMPLE_CAP_EXCEEDED`).

pub mod cli;
pub mod gdp_mirror;
pub mod omniscience;
pub mod runner;
pub mod terminal_bench;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_booster;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use chrono::Utc;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::embedded::minimal::eval::manifest::grader::extract_logprob_stats;
pub use crate::embedded::minimal::eval::manifest::AbstentionPolicy;
use crate::embedded::minimal::eval::{check_cloud_egress_env, resolve_cloud_auth};
use crate::learning::engine_identity::{self, ensure_response_model, VerifiedEngine};
use crate::learning::format::is_valid_sha256_hex;
use crate::rsi::stats::{paired_mcnemar, McNemarResult};

/// Schema identifier emitted on every wedge evaluation receipt.
pub const WEDGE_RECEIPT_SCHEMA: &str = "hanzo-gen-wedge/v1";

/// Maximum share of items that may fail with infrastructure errors (`5%` = 50 per mille).
pub const MAX_DROPPED_PER_MILLE: usize = 50;

/// Maximum permitted Grid regression (in percentage points) under the stop rule.
pub const GRID_STOP_RULE_MAX_REGRESSION_PP: f64 = 1.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WedgeKind {
    Omniscience,
    GdpPdfMirror,
    TerminalBench,
}

impl WedgeKind {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "omniscience" | "aa-omniscience" | "aa_omniscience" => Ok(Self::Omniscience),
            "gdp-pdf-mirror" | "gdp_pdf_mirror" | "gdp-pdf-cleanroom-mirror" | "gdp" => {
                Ok(Self::GdpPdfMirror)
            }
            "terminal-bench" | "terminal_bench" | "terminal-bench-4.1" | "tb41" => {
                Ok(Self::TerminalBench)
            }
            other => bail!(
                "unknown wedge `{other}` (expected: omniscience | gdp-pdf-mirror | terminal-bench)"
            ),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Omniscience => "omniscience",
            Self::GdpPdfMirror => "gdp-pdf-mirror",
            Self::TerminalBench => "terminal-bench",
        }
    }

    pub const fn benchmark_id(self) -> &'static str {
        match self {
            Self::Omniscience => "aa_omniscience",
            Self::GdpPdfMirror => "gdp_pdf_cleanroom_mirror",
            Self::TerminalBench => "terminal_bench_41",
        }
    }
}

/// Request-local Hierarchical Memory (HMEM) session memory mode supported by `hanzo-engine v1.7.121`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HmemMode {
    #[default]
    Off,
    Gate,
    Combined,
}

impl HmemMode {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" => Ok(Self::Off),
            "gate" => Ok(Self::Gate),
            "combined" => Ok(Self::Combined),
            other => bail!("invalid --hmem-mode `{other}` (expected: off | gate | combined)"),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Gate => "gate",
            Self::Combined => "combined",
        }
    }
}

/// Configuration for running a single Frontier Wedge evaluation.
#[derive(Debug, Clone)]
pub struct WedgeRunConfig {
    pub wedge: WedgeKind,
    pub suite: PathBuf,
    pub engine_url: String,
    pub checkpoint_sha256: String,
    pub hmem_mode: HmemMode,
    pub controller_sha256: Option<String>,
    pub model: Option<String>,
    pub token: Option<String>,
    pub study: Option<String>,
    pub baseline_receipt: Option<PathBuf>,
    pub out: Option<PathBuf>,
    pub json: bool,
    pub no_sandbox: bool,
    pub sandbox_runtime: String,
    pub temperature: f64,
    pub max_tokens: u32,
    pub abstention: AbstentionPolicy,
    pub verify_py: bool,
    pub resume: bool,
    pub concurrency: usize,
    pub item_timeout_s: u64,
    pub max_turns: Option<usize>,
}

/// One role/content message in a multi-turn `/v1/chat/completions` conversation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".to_string(),
            content: content.into(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_string(),
            content: content.into(),
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".to_string(),
            content: content.into(),
        }
    }
}

/// Wire payload matching `hanzo_engine::memory::session::SessionRequest`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionMemoryRequest {
    pub mode: HmemMode,
    pub history_bytes: usize,
    pub history_sha256: String,
    pub controller_sha256: String,
}

/// Verified engine identity recorded in every wedge receipt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WedgeEngineStamp {
    pub verified: bool,
    pub engine_url: String,
    pub model_id: String,
    pub checkpoint_sha256: String,
    pub tokenizer_sha256: String,
    pub engine_build: String,
    pub session_memory_mode: String,
}

/// Per-item evaluation record stored inside a [`WedgeReceipt`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WedgeItemRecord {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
    pub passed: bool,
    pub verdict: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub infra_error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    pub ttft_ms: f64,
    pub itl_ms: f64,
    pub wall_ms: u64,
    pub output_tokens: u64,
    pub detail: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub citation_matched: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abstained_by_policy: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub py_verified: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turns_used: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_memory_evidence: Option<Value>,
}

/// Paired McNemar comparison against a baseline receipt.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BaselineComparison {
    pub baseline_run_id: String,
    pub paired_items: usize,
    pub mcnemar: McNemarResult,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub non_hallucination_mcnemar: Option<McNemarResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frontier_mcnemar: Option<McNemarResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_mcnemar: Option<McNemarResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_delta_pp: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_stop_rule_passed: Option<bool>,
}

/// Top-level JSON receipt emitted by `gen eval wedge`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WedgeReceipt {
    pub schema_version: String,
    pub run_id: String,
    pub generated_at: String,
    pub wedge: String,
    pub suite_kind: String,
    pub suite_path: String,
    pub suite_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub study_id: Option<String>,
    pub visibility: String,
    pub trainable: bool,
    pub publishable: bool,
    pub confined: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sandbox_runtime: Option<String>,
    pub hmem_mode: String,
    pub engine: WedgeEngineStamp,
    pub metrics: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paired_vs_baseline: Option<BaselineComparison>,
    pub items: Vec<WedgeItemRecord>,
}

/// Single direct-engine `/v1/chat/completions` turn output.
#[derive(Debug, Clone)]
pub struct ChatTurnOutput {
    pub content: String,
    pub request_id: String,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub ttft_ms: f64,
    pub itl_ms: f64,
    pub wall_ms: u64,
    pub token_confidence: Option<f64>,
    pub token_margin: Option<f64>,
    pub session_memory_evidence: Option<Value>,
}

/// Direct verified engine client (never routes through gateway aliases).
#[derive(Debug, Clone)]
pub struct DirectEngineClient {
    pub verified: VerifiedEngine,
    token: Option<String>,
    http: reqwest::Client,
}

impl DirectEngineClient {
    /// Reject gateway aliases, verify `/v1/learning/identity` against the required
    /// 64-hex `--checkpoint-sha256`, and return a pinned direct client.
    pub async fn connect_verified(
        engine_url: &str,
        checkpoint_sha256: &str,
        requested_model: Option<&str>,
        token: Option<String>,
    ) -> Result<Self> {
        let trimmed = engine_url.trim().trim_end_matches('/');
        if trimmed.is_empty() {
            bail!("--engine-url is required (direct engine endpoint, never a gateway alias)");
        }
        if !is_valid_sha256_hex(checkpoint_sha256.trim()) {
            bail!(
                "invalid --checkpoint-sha256 `{}`: must be a 64-hex SHA-256 digest",
                checkpoint_sha256.trim()
            );
        }
        reject_gateway_endpoint(trimmed)?;
        let verified = engine_identity::verify(
            trimmed,
            checkpoint_sha256.trim(),
            requested_model,
            token.clone(),
        )
        .await?;
        let http = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .context("building direct engine HTTP client")?;
        Ok(Self {
            verified,
            token,
            http,
        })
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

    pub async fn recheck(&self) -> Result<()> {
        self.verified.recheck(self.token.clone()).await
    }

    /// Execute one non-streaming `/v1/chat/completions` turn against the pinned engine.
    #[allow(clippy::too_many_arguments)]
    pub async fn chat_completion(
        &self,
        system_prompt: &str,
        history_prefix: Option<&str>,
        user_question: &str,
        hmem_mode: HmemMode,
        controller_sha256: Option<&str>,
        temperature: f64,
        max_tokens: u32,
    ) -> Result<ChatTurnOutput> {
        self.chat_completion_with_options(
            system_prompt,
            history_prefix,
            user_question,
            hmem_mode,
            controller_sha256,
            temperature,
            max_tokens,
            false,
            Duration::from_secs(runner::DEFAULT_ITEM_TIMEOUT_SECS),
        )
        .await
    }

    /// Execute one non-streaming `/v1/chat/completions` turn with optional logprob
    /// extraction (for calibrated abstention) and an explicit per-call timeout.
    #[allow(clippy::too_many_arguments)]
    pub async fn chat_completion_with_options(
        &self,
        system_prompt: &str,
        history_prefix: Option<&str>,
        user_question: &str,
        hmem_mode: HmemMode,
        controller_sha256: Option<&str>,
        temperature: f64,
        max_tokens: u32,
        request_logprobs: bool,
        timeout: Duration,
    ) -> Result<ChatTurnOutput> {
        let (user_content, session_memory) = build_user_and_session_memory(
            history_prefix,
            user_question,
            hmem_mode,
            controller_sha256,
        )?;
        let messages = [
            ChatMessage::system(system_prompt),
            ChatMessage::user(user_content),
        ];
        self.chat_completion_messages(
            &messages,
            session_memory,
            temperature,
            max_tokens,
            request_logprobs,
            timeout,
        )
        .await
    }

    /// Execute one non-streaming `/v1/chat/completions` turn for an explicit
    /// multi-turn `messages` array, reusing pinned identity checks, HMEM session
    /// memory payloads, logprobs, and hard per-call timeout.
    #[allow(clippy::too_many_arguments)]
    pub async fn chat_completion_messages(
        &self,
        messages: &[ChatMessage],
        session_memory: Option<SessionMemoryRequest>,
        temperature: f64,
        max_tokens: u32,
        request_logprobs: bool,
        timeout: Duration,
    ) -> Result<ChatTurnOutput> {
        let mut body = json!({
            "model": self.verified.model_id,
            "messages": messages,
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
                anyhow::anyhow!(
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
            .ok_or_else(|| anyhow::anyhow!("engine response missing request id"))?;

        let content = payload
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let prompt_tokens = payload
            .pointer("/usage/prompt_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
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
            .or_else(|| {
                let pred_ms = payload
                    .pointer("/timings/predicted_ms")
                    .and_then(Value::as_f64)?;
                (completion_tokens > 0).then(|| pred_ms / completion_tokens as f64)
            })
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

        Ok(ChatTurnOutput {
            content,
            request_id,
            prompt_tokens,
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

/// Refuse gateway aliases (`api.hanzo.ai`, etc.) before attempting identity verification.
pub fn reject_gateway_endpoint(engine_url: &str) -> Result<()> {
    let parsed = reqwest::Url::parse(engine_url)
        .with_context(|| format!("invalid --engine-url `{engine_url}`"))?;
    let host = parsed.host_str().unwrap_or_default().to_ascii_lowercase();
    if host.contains("api.hanzo.ai")
        || !matches!(host.as_str(), "127.0.0.1" | "localhost" | "::1" | "[::1]")
    {
        bail!(
            "refusing non-local or gateway endpoint `{engine_url}`: Frontier Wedge evaluations must hit the serving engine directly on loopback with a verified 64-hex --checkpoint-sha256"
        );
    }
    Ok(())
}

/// Resolve controller SHA-256 from explicit `--controller-sha256` or `HANZO_MEMORY_CONTROLLER` file.
pub fn resolve_controller_sha256(explicit: Option<&str>) -> Result<Option<String>> {
    if let Some(raw) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        if !is_valid_sha256_hex(raw) {
            bail!("invalid --controller-sha256 `{raw}`: expected 64-hex SHA-256");
        }
        return Ok(Some(raw.to_ascii_lowercase()));
    }
    if let Ok(path) = std::env::var("HANZO_MEMORY_CONTROLLER") {
        let trimmed = path.trim();
        if !trimmed.is_empty() && Path::new(trimmed).is_file() {
            let bytes = std::fs::read(trimmed)
                .with_context(|| format!("reading HANZO_MEMORY_CONTROLLER `{trimmed}`"))?;
            return Ok(Some(sha256_hex(&bytes)));
        }
    }
    Ok(None)
}

/// Construct the user turn text and optional `SessionMemoryRequest` conforming to
/// `hanzo-engine v1.7.121` (`<history>\n\n<question>` with exact `history_bytes` & `history_sha256`).
pub fn build_user_and_session_memory(
    history_prefix: Option<&str>,
    question: &str,
    hmem_mode: HmemMode,
    controller_sha256: Option<&str>,
) -> Result<(String, Option<SessionMemoryRequest>)> {
    let q = question.trim();
    let hist = history_prefix.map(str::trim).filter(|s| !s.is_empty());
    let combined = match hist {
        Some(h) => format!("{h}\n\n{q}"),
        None => q.to_string(),
    };

    if hmem_mode == HmemMode::Off {
        if let (Some(ctrl), Some(h)) = (controller_sha256, hist) {
            return Ok((
                combined,
                Some(SessionMemoryRequest {
                    mode: HmemMode::Off,
                    history_bytes: h.len(),
                    history_sha256: sha256_hex(h.as_bytes()),
                    controller_sha256: ctrl.to_ascii_lowercase(),
                }),
            ));
        }
        return Ok((combined, None));
    }

    let Some(ctrl) = controller_sha256 else {
        return Ok((combined, None));
    };
    let effective_history = hist.unwrap_or("Session context: closed-book frontier evaluation.");
    let user_text = format!("{effective_history}\n\n{q}");
    Ok((
        user_text,
        Some(SessionMemoryRequest {
            mode: hmem_mode,
            history_bytes: effective_history.len(),
            history_sha256: sha256_hex(effective_history.as_bytes()),
            controller_sha256: ctrl.to_ascii_lowercase(),
        }),
    ))
}

/// Fail closed when infrastructure errors exceed `5%` of total suite items.
pub fn check_dropped_sample_cap(infra_errors: usize, total: usize) -> Result<()> {
    if total > 0 && infra_errors * 1000 > total * MAX_DROPPED_PER_MILLE {
        let pct = (infra_errors as f64 / total as f64) * 100.0;
        bail!(
            "DROPPED_SAMPLE_CAP_EXCEEDED: {infra_errors}/{total} ({pct:.2}%) infra errors exceed 5.00% fail-closed cap"
        );
    }
    Ok(())
}

/// Remove `<think>...</think>` reasoning spans (including unclosed trailing think blocks).
pub fn strip_think_blocks(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(start) = rest.find("<think>") {
        out.push_str(&rest[..start]);
        let after = &rest[start + "<think>".len()..];
        if let Some(end) = after.find("</think>") {
            rest = &after[end + "</think>".len()..];
        } else {
            return out.trim().to_string();
        }
    }
    out.push_str(rest);
    out.trim().to_string()
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn new_wedge_run_id(wedge: WedgeKind) -> String {
    let mut buf = [0u8; 6];
    rand::rngs::OsRng.fill_bytes(&mut buf);
    let hex: String = buf.iter().map(|b| format!("{b:02x}")).collect();
    format!(
        "wedge-{}-{}-{hex}",
        wedge.as_str(),
        Utc::now().format("%Y%m%d%H%M%S")
    )
}

pub fn median_f64(values: &[f64]) -> f64 {
    percentile_f64(values, 0.50)
}

pub fn percentile_f64(values: &[f64], p: f64) -> f64 {
    let mut finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return 0.0;
    }
    finite.sort_by(f64::total_cmp);
    if finite.len() == 1 {
        return finite[0];
    }
    let clamped = p.clamp(0.0, 1.0);
    let pos = clamped * (finite.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        finite[lo]
    } else {
        let frac = pos - lo as f64;
        finite[lo] + frac * (finite[hi] - finite[lo])
    }
}

/// Pair scored items against a baseline [`WedgeReceipt`] JSON by item ID and compute exact McNemar p.
pub fn pair_with_baseline(
    candidate_run_id: &str,
    candidate_items: &[WedgeItemRecord],
    baseline_path: &Path,
) -> Result<BaselineComparison> {
    let raw = std::fs::read_to_string(baseline_path)
        .with_context(|| format!("reading baseline receipt {}", baseline_path.display()))?;
    let baseline: WedgeReceipt = serde_json::from_str(&raw)
        .with_context(|| format!("parsing baseline receipt {}", baseline_path.display()))?;
    pair_with_baseline_receipt(candidate_run_id, candidate_items, &baseline)
}

/// Pure pairing helper operating on an already-parsed baseline [`WedgeReceipt`].
pub fn pair_with_baseline_receipt(
    candidate_run_id: &str,
    candidate_items: &[WedgeItemRecord],
    baseline: &WedgeReceipt,
) -> Result<BaselineComparison> {
    if baseline.run_id == candidate_run_id {
        bail!(
            "refusing self-paired McNemar comparison: baseline run_id `{}` equals candidate run_id",
            baseline.run_id
        );
    }
    let base_map: BTreeMap<&str, &WedgeItemRecord> = baseline
        .items
        .iter()
        .filter(|it| it.infra_error.is_none())
        .map(|it| (it.id.as_str(), it))
        .collect();

    let mut all_pairs = Vec::new();
    let mut non_halluc_pairs = Vec::new();
    let mut frontier_pairs = Vec::new();
    let mut grid_pairs = Vec::new();
    let is_omniscience = baseline.wedge == WedgeKind::Omniscience.as_str();

    for cand in candidate_items.iter().filter(|it| it.infra_error.is_none()) {
        let Some(base) = base_map.get(cand.id.as_str()) else {
            continue;
        };
        all_pairs.push((base.passed, cand.passed));
        if is_omniscience {
            non_halluc_pairs.push((
                base.verdict != "hallucinated",
                cand.verdict != "hallucinated",
            ));
        }
        match cand.group.as_deref() {
            Some("frontier") => frontier_pairs.push((base.passed, cand.passed)),
            Some("grid") => grid_pairs.push((base.passed, cand.passed)),
            _ => {}
        }
    }

    let mcnemar = paired_mcnemar(&all_pairs);
    let non_hallucination_mcnemar =
        (!non_halluc_pairs.is_empty()).then(|| paired_mcnemar(&non_halluc_pairs));
    let frontier_mcnemar = (!frontier_pairs.is_empty()).then(|| paired_mcnemar(&frontier_pairs));
    let (grid_mcnemar, grid_delta_pp, grid_stop_rule_passed) = if !grid_pairs.is_empty() {
        let gm = paired_mcnemar(&grid_pairs);
        let delta = gm.delta_pp;
        let ok = delta >= -GRID_STOP_RULE_MAX_REGRESSION_PP - 1e-9;
        (Some(gm), Some(delta), Some(ok))
    } else {
        (None, None, None)
    };

    Ok(BaselineComparison {
        baseline_run_id: baseline.run_id.clone(),
        paired_items: all_pairs.len(),
        mcnemar,
        non_hallucination_mcnemar,
        frontier_mcnemar,
        grid_mcnemar,
        grid_delta_pp,
        grid_stop_rule_passed,
    })
}

/// File a completed [`WedgeReceipt`] privately into `/v1/research/runs` + `/v1/research/grant`
/// (`visibility: "private", publishable: false, trainable: false`).
pub async fn file_wedge_receipt_to_research(receipt: &WedgeReceipt, study: &str) -> Result<String> {
    check_cloud_egress_env()?;
    let (api, token, org) = resolve_cloud_auth(None, None, None).await?;
    let is_loopback = api.contains("127.0.0.1") || api.contains("localhost");
    let client = crate::embedded::minimal::build_http_client(is_loopback, Duration::from_secs(30))?;

    let scored = receipt
        .items
        .iter()
        .filter(|it| it.infra_error.is_none())
        .count();
    let passed = receipt
        .items
        .iter()
        .filter(|it| it.infra_error.is_none() && it.passed)
        .count();
    let rate = if scored > 0 {
        passed as f64 / scored as f64
    } else {
        0.0
    };

    let payload = json!({
        "id": receipt.run_id,
        "benchmark": receipt.wedge,
        "split": format!("{}-hmem-{}", receipt.suite_kind, receipt.hmem_mode),
        "system": format!("hanzo-gen-{}+{}", env!("CARGO_PKG_VERSION"), receipt.engine.model_id),
        "version": format!("{}/{}", receipt.engine.model_id, receipt.engine.engine_build),
        "baseline": receipt.hmem_mode == "off",
        "study": study,
        "commit": receipt.engine.engine_build,
        "candidate": format!("sha256:{}", receipt.engine.checkpoint_sha256),
        "questions": receipt.items.len(),
        "answered": scored,
        "when": receipt.generated_at,
        "ended": receipt.generated_at,
        "completion": "complete",
        "measures": [
            { "category": receipt.wedge, "metric": "pass_rate", "value": rate, "n": passed, "of": scored }
        ],
        "notes": format!(
            "Pure-Rust `gen eval wedge {}` (suite_kind={}, hmem={}, confined={}): {passed}/{scored}",
            receipt.wedge, receipt.suite_kind, receipt.hmem_mode, receipt.confined
        )
    });

    let url = format!("{api}/v1/research/runs");
    let mut req = client.post(&url).bearer_auth(&token).json(&payload);
    if let Some(o) = &org {
        req = req.header("X-Org-Id", o);
    }
    let resp = req.send().await.with_context(|| format!("POST {url}"))?;
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        bail!(
            "POST {url} failed with HTTP {}: {}",
            status.as_u16(),
            crate::stream::cut(text.trim(), 200)
        );
    }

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
