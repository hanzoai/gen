//! Pure-Rust resumable QA benchmark runner (`gen bench qa`) for AIME 2025, GPQA Diamond,
//! and HLE Diamond (Humanity's Last Exam).
//!
//! Replaces external Python benchmark wrappers completely (ZERO Python, ZERO new crates):
//! - `--suite aime2025`: exact 0..999 integer extraction (`\boxed{...}` -> `FINAL_ANSWER:` ->
//!   conclusion phrase -> last integer fallback), optional `--majority-k N` self-consistency
//!   voting with deterministic tie-break, AIME2025-I / AIME2025-II breakdown
//! - `--suite gpqa`: blind 4-choice A/B/C/D extraction (strips `<think>...</think>` reasoning
//!   noise, handles `\boxed{C}`, `Answer: B`, `(D)`), optional `--shuffle-choices` deterministic
//!   choice shuffling with canonical gold remapping, Physics / Chemistry / Biology breakdown
//! - `--suite hle-diamond`: official HLE `Exact Answer:` + `Confidence:` extraction and
//!   deterministic pure-Rust grader for both `multipleChoice` (A–Z letter normalization) and
//!   `exactMatch` (LaTeX/fraction/numeric with 1e-4 relative tolerance, exact big-int/rational,
//!   and comma-separated list/set normalization) with per-category breakdown
//! - Crash-safe incremental `--out-jsonl` + `--resume-jsonl`
//! - Exact Wilson 95% CIs, optional paired McNemar + bootstrap vs `--baseline-jsonl` via `stats.rs`
//! - Pure-Rust OpenAI-compatible streaming SSE `/v1/chat/completions` client reusing
//!   `crate::embedded::minimal::transport::build_http_client` (works with `*.hanzo.zt` & TLS)
//! - `--dry-run` for offline 0-LLM-call dataset parsing, prompt/shuffle validation, and receipts.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use clap::{Args, ValueEnum};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::AsyncReadExt;
use tokio::sync::{Mutex, Semaphore};
use tokio::task::JoinSet;

use crate::bench_suite::stats::{
    compare_benchmark_jsonls, wilson_ci, DeterministicRng, PairedComparison, WilsonCi, Z_95,
};
use crate::bench_suite::{sha256_file, sha256_hex};
use crate::embedded::minimal::transport::build_http_client;

// ---------------------------------------------------------------------------
// Shared Pure-Rust OpenAI-Compatible Streaming SSE Client
// ---------------------------------------------------------------------------

/// A single OpenAI-compatible function tool call returned in a chat completion.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallRecord {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub arguments: String,
}

/// Single chat message for `/v1/chat/completions`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".to_string(),
            content: content.into(),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_string(),
            content: content.into(),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".to_string(),
            content: content.into(),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    pub fn assistant_with_tool_calls(
        content: impl Into<String>,
        tool_calls: &[ToolCallRecord],
    ) -> Self {
        let wire_calls: Vec<Value> = tool_calls
            .iter()
            .enumerate()
            .map(|(idx, tc)| {
                let id = if tc.id.trim().is_empty() {
                    format!("call_{idx}")
                } else {
                    tc.id.clone()
                };
                json!({
                    "id": id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments,
                    }
                })
            })
            .collect();
        Self {
            role: "assistant".to_string(),
            content: content.into(),
            tool_calls: if wire_calls.is_empty() {
                None
            } else {
                Some(wire_calls)
            },
            tool_call_id: None,
            name: None,
        }
    }

    pub fn tool_result(
        tool_call_id: impl Into<String>,
        name: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        let name_str = name.into();
        Self {
            role: "tool".to_string(),
            content: content.into(),
            tool_calls: None,
            tool_call_id: Some(tool_call_id.into()),
            name: (!name_str.trim().is_empty()).then_some(name_str),
        }
    }
}

/// Request parameters for `/v1/chat/completions`.
#[derive(Debug, Clone)]
pub struct ChatRequestParams {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub max_tokens: u32,
    pub temperature: f64,
    pub top_p: f64,
    pub effort: Option<String>,
    pub passes: Option<usize>,
    pub seed: Option<u64>,
    pub enable_thinking: bool,
    pub tools: Option<Vec<Value>>,
    pub timeout: Duration,
}

/// Outcome of a single `/v1/chat/completions` call (streaming SSE or JSON fallback).
#[derive(Debug, Clone, Default)]
pub struct ChatCompletionOutcome {
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Vec<ToolCallRecord>,
    pub finish_reason: String,
    pub saw_done: bool,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: u64,
    pub wall_ms: u64,
    pub ttft_ms: Option<f64>,
    pub error: Option<String>,
}

impl ChatCompletionOutcome {
    /// True when the inference server terminated generation due to hitting `max_tokens`.
    pub fn is_truncated(&self) -> bool {
        self.finish_reason.eq_ignore_ascii_case("length")
    }
}

/// Resolve an OpenAI-compatible `/v1/chat/completions` URL from any base URL
/// (including `http://127.0.0.1:36900`, `http://inference.example.com:36900`, or `.../v1`).
pub fn resolve_chat_completions_url(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.ends_with("/v1/chat/completions") {
        trimmed.to_string()
    } else if trimmed.ends_with("/v1") {
        format!("{trimmed}/chat/completions")
    } else {
        format!("{trimmed}/v1/chat/completions")
    }
}

fn truncate_err(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars).collect();
        out.push_str("...");
        out
    }
}

/// Strip `<think>...</think>` blocks (and stray leading reasoning before `</think>`).
pub fn strip_think_tags(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("<think>") {
        out.push_str(&rest[..start]);
        let after_open = &rest[start + "<think>".len()..];
        if let Some(end) = after_open.find("</think>") {
            rest = &after_open[end + "</think>".len()..];
        } else {
            // Unclosed <think> tag — discard trailing unclosed think body.
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    if let Some(close_pos) = out.rfind("</think>") {
        return out[close_pos + "</think>".len()..].trim().to_string();
    }
    out.trim().to_string()
}

/// Split inline `<think>...</think>` into `(reasoning, visible_content)` when a server
/// returns reasoning inline rather than in `reasoning_content`.
pub fn split_inline_think(text: &str) -> (String, String) {
    if !text.contains("<think>") && !text.contains("</think>") {
        return (String::new(), text.to_string());
    }
    let mut reasoning = String::new();
    let mut visible = String::new();
    let mut rest = text;
    while let Some(start) = rest.find("<think>") {
        visible.push_str(&rest[..start]);
        let after = &rest[start + "<think>".len()..];
        if let Some(end) = after.find("</think>") {
            if !reasoning.is_empty() {
                reasoning.push('\n');
            }
            reasoning.push_str(&after[..end]);
            rest = &after[end + "</think>".len()..];
        } else {
            if !reasoning.is_empty() {
                reasoning.push('\n');
            }
            reasoning.push_str(after);
            rest = "";
            break;
        }
    }
    if let Some(close) = rest.find("</think>") {
        if !reasoning.is_empty() {
            reasoning.push('\n');
        }
        reasoning.push_str(&visible);
        reasoning.push_str(&rest[..close]);
        visible = rest[close + "</think>".len()..].to_string();
    } else {
        visible.push_str(rest);
    }
    (reasoning.trim().to_string(), visible.trim().to_string())
}

/// Build the JSON body for `/v1/chat/completions`.
pub fn build_chat_request_json(params: &ChatRequestParams) -> Value {
    let mut body = json!({
        "model": params.model,
        "messages": params.messages,
        "max_tokens": params.max_tokens,
        "temperature": params.temperature,
        "top_p": params.top_p,
        "stream": true,
        "stream_options": { "include_usage": true },
    });
    if let Some(effort) = params.effort.as_deref() {
        let trimmed = effort.trim();
        if !trimmed.is_empty() {
            body["reasoning_effort"] = json!(trimmed);
        }
    }
    if let Some(passes) = params.passes {
        if passes > 1 {
            body["passes"] = json!(passes);
        }
    }
    if let Some(seed) = params.seed {
        body["seed"] = json!(seed);
    }
    if params.enable_thinking {
        body["enable_thinking"] = json!(true);
        body["chat_template_kwargs"] = json!({ "enable_thinking": true });
    }
    if let Some(tools) = params.tools.as_ref().filter(|t| !t.is_empty()) {
        body["tools"] = json!(tools);
    }
    body
}

#[allow(clippy::too_many_arguments)]
fn process_sse_event_line(
    line: &str,
    content: &mut String,
    reasoning: &mut String,
    tool_calls: &mut BTreeMap<usize, ToolCallRecord>,
    finish_reason: &mut String,
    pt: &mut u64,
    ct: &mut u64,
    rt: &mut u64,
    content_chunks: &mut u64,
    reasoning_chunks: &mut u64,
    tool_call_chunks: &mut u64,
    ttft_ms: &mut Option<f64>,
    t0: Instant,
    err_msg: &mut Option<String>,
) -> bool {
    let Some(payload) = line.strip_prefix("data:") else {
        return false;
    };
    let data = payload.trim();
    if data.is_empty() {
        return false;
    }
    if data == "[DONE]" {
        return true;
    }
    let Ok(ev) = serde_json::from_str::<Value>(data) else {
        return false;
    };
    if let Some(err_val) = ev.get("error").filter(|v| !v.is_null()) {
        let msg = err_val
            .get("message")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| err_val.to_string());
        *err_msg = Some(format!("SSEError: {}", truncate_err(&msg, 220)));
        return true;
    }
    if let Some(u) = ev.get("usage").and_then(Value::as_object) {
        if let Some(v) = u.get("prompt_tokens").and_then(Value::as_u64) {
            if v > 0 {
                *pt = v;
            }
        }
        if let Some(v) = u.get("completion_tokens").and_then(Value::as_u64) {
            if v > 0 {
                *ct = v;
            }
        }
        let r_tok = u
            .get("completion_tokens_details")
            .and_then(|d| d.get("reasoning_tokens"))
            .and_then(Value::as_u64)
            .or_else(|| u.get("reasoning_tokens").and_then(Value::as_u64))
            .unwrap_or(0);
        if r_tok > 0 {
            *rt = r_tok;
        }
    }
    if let Some(choice) = ev
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
    {
        if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
            if !fr.is_empty() {
                *finish_reason = fr.to_string();
            }
        }
        if let Some(delta) = choice.get("delta").and_then(Value::as_object) {
            let rc = delta
                .get("reasoning_content")
                .or_else(|| delta.get("reasoning"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let cc = delta.get("content").and_then(Value::as_str).unwrap_or("");
            let tcs_opt = delta.get("tool_calls").and_then(Value::as_array);
            let has_tc = tcs_opt.is_some_and(|a| !a.is_empty());
            if (!rc.is_empty() || !cc.is_empty() || has_tc) && ttft_ms.is_none() {
                *ttft_ms = Some((t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0);
            }
            if !rc.is_empty() {
                reasoning.push_str(rc);
                *reasoning_chunks += 1;
            }
            if !cc.is_empty() {
                content.push_str(cc);
                *content_chunks += 1;
            }
            if let Some(tcs) = tcs_opt {
                for (pos, tc) in tcs.iter().enumerate() {
                    let idx = tc
                        .get("index")
                        .and_then(Value::as_u64)
                        .map(|n| n as usize)
                        .unwrap_or(pos);
                    let acc = tool_calls.entry(idx).or_default();
                    if let Some(tc_id) = tc.get("id").and_then(Value::as_str) {
                        if !tc_id.is_empty() {
                            acc.id = tc_id.to_string();
                        }
                    }
                    if let Some(func) = tc.get("function").and_then(Value::as_object) {
                        if let Some(name) = func.get("name").and_then(Value::as_str) {
                            if !name.is_empty() {
                                acc.name.push_str(name);
                            }
                        }
                        if let Some(args) = func.get("arguments") {
                            match args {
                                Value::String(s) if !s.is_empty() => acc.arguments.push_str(s),
                                other if other.is_object() => {
                                    acc.arguments.push_str(&other.to_string());
                                }
                                _ => {}
                            }
                        }
                    }
                    *tool_call_chunks += 1;
                }
            }
        }
    }
    false
}

fn parse_non_streaming_chat_json(
    raw: &str,
    est_pt: u64,
    elapsed: Duration,
) -> ChatCompletionOutcome {
    let wall_ms = elapsed.as_millis() as u64;
    let Ok(v) = serde_json::from_str::<Value>(raw) else {
        return ChatCompletionOutcome {
            prompt_tokens: est_pt,
            wall_ms,
            error: Some(format!("invalid JSON response: {}", truncate_err(raw, 180))),
            ..Default::default()
        };
    };
    if let Some(err_val) = v.get("error").filter(|e| !e.is_null()) {
        let msg = err_val
            .get("message")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| err_val.to_string());
        return ChatCompletionOutcome {
            prompt_tokens: est_pt,
            wall_ms,
            error: Some(format!("APIError: {}", truncate_err(&msg, 220))),
            ..Default::default()
        };
    }
    let choice = v
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first());
    let msg = choice.and_then(|c| c.get("message"));
    let mut content = msg
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let mut reasoning = msg
        .and_then(|m| m.get("reasoning_content").or_else(|| m.get("reasoning")))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if reasoning.is_empty() && (content.contains("<think>") || content.contains("</think>")) {
        let (r, c) = split_inline_think(&content);
        reasoning = r;
        content = c;
    }
    let mut tool_calls = Vec::new();
    if let Some(tcs) = msg
        .and_then(|m| m.get("tool_calls"))
        .and_then(Value::as_array)
    {
        for tc in tcs {
            let id = tc
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let func = tc.get("function");
            let name = func
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let arguments = match func.and_then(|f| f.get("arguments")) {
                Some(Value::String(s)) => s.clone(),
                Some(other) if !other.is_null() => other.to_string(),
                _ => String::new(),
            };
            if !name.is_empty() || !arguments.is_empty() {
                tool_calls.push(ToolCallRecord {
                    id,
                    name,
                    arguments,
                });
            }
        }
    }
    let finish_reason = choice
        .and_then(|c| c.get("finish_reason"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let usage = v.get("usage");
    let pt = usage
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(Value::as_u64)
        .filter(|&x| x > 0)
        .unwrap_or(est_pt);
    let ct = usage
        .and_then(|u| u.get("completion_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let rt = usage
        .and_then(|u| {
            u.get("completion_tokens_details")
                .and_then(|d| d.get("reasoning_tokens"))
                .or_else(|| u.get("reasoning_tokens"))
        })
        .and_then(Value::as_u64)
        .unwrap_or(0);
    ChatCompletionOutcome {
        content,
        reasoning,
        tool_calls,
        finish_reason,
        saw_done: true,
        prompt_tokens: pt,
        completion_tokens: ct,
        reasoning_tokens: rt,
        wall_ms,
        ttft_ms: Some((elapsed.as_secs_f64() * 1000.0 * 10.0).round() / 10.0),
        error: None,
    }
}

/// Execute a single OpenAI-compatible `/v1/chat/completions` streaming SSE request.
pub async fn call_chat_completions_streaming(
    client: &reqwest::Client,
    url: &str,
    api_key: &str,
    params: &ChatRequestParams,
) -> ChatCompletionOutcome {
    let prompt_chars: usize = params.messages.iter().map(|m| m.content.len()).sum();
    let est_pt = ((prompt_chars / 4) as u64 + 16).max(1);
    let body = build_chat_request_json(params);

    let mut req = client
        .post(url)
        .header("Accept", "text/event-stream")
        .header("Content-Type", "application/json")
        .json(&body);
    if !api_key.trim().is_empty() {
        req = req.bearer_auth(api_key.trim());
    }

    let t0 = Instant::now();
    let deadline = tokio::time::Instant::now() + params.timeout;

    let mut resp = match tokio::time::timeout_at(deadline, req.send()).await {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => {
            return ChatCompletionOutcome {
                prompt_tokens: est_pt,
                wall_ms: t0.elapsed().as_millis() as u64,
                error: Some(truncate_err(&e.to_string(), 240)),
                ..Default::default()
            };
        }
        Err(_) => {
            return ChatCompletionOutcome {
                prompt_tokens: est_pt,
                wall_ms: t0.elapsed().as_millis() as u64,
                error: Some(format!("request_timeout({}s)", params.timeout.as_secs())),
                ..Default::default()
            };
        }
    };

    if !resp.status().is_success() {
        let code = resp.status().as_u16();
        let err_body = resp.text().await.unwrap_or_default();
        return ChatCompletionOutcome {
            prompt_tokens: est_pt,
            wall_ms: t0.elapsed().as_millis() as u64,
            error: Some(format!("HTTP {code}: {}", truncate_err(&err_body, 220))),
            ..Default::default()
        };
    }

    let is_json = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.to_ascii_lowercase().contains("application/json"));
    if is_json {
        let raw = resp.text().await.unwrap_or_default();
        return parse_non_streaming_chat_json(&raw, est_pt, t0.elapsed());
    }

    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls_map: BTreeMap<usize, ToolCallRecord> = BTreeMap::new();
    let mut finish_reason = String::new();
    let mut pt = 0u64;
    let mut ct = 0u64;
    let mut rt = 0u64;
    let mut content_chunks = 0u64;
    let mut reasoning_chunks = 0u64;
    let mut tool_call_chunks = 0u64;
    let mut ttft_ms: Option<f64> = None;
    let mut buf = String::new();
    let mut saw_done = false;
    let mut err_msg: Option<String> = None;

    loop {
        let chunk = match tokio::time::timeout_at(deadline, resp.chunk()).await {
            Ok(Ok(Some(b))) => b,
            Ok(Ok(None)) => break,
            Ok(Err(e)) => {
                err_msg = Some(truncate_err(&e.to_string(), 240));
                break;
            }
            Err(_) => {
                err_msg = Some(format!("stream_timeout({}s)", params.timeout.as_secs()));
                break;
            }
        };
        buf.push_str(&String::from_utf8_lossy(&chunk));
        while let Some(nl) = buf.find('\n') {
            let line = buf[..nl].trim_end_matches('\r').trim().to_string();
            buf.drain(..=nl);
            if process_sse_event_line(
                &line,
                &mut content,
                &mut reasoning,
                &mut tool_calls_map,
                &mut finish_reason,
                &mut pt,
                &mut ct,
                &mut rt,
                &mut content_chunks,
                &mut reasoning_chunks,
                &mut tool_call_chunks,
                &mut ttft_ms,
                t0,
                &mut err_msg,
            ) {
                saw_done = true;
                break;
            }
        }
        if saw_done {
            break;
        }
    }
    if !buf.trim().is_empty() && !saw_done {
        let _ = process_sse_event_line(
            buf.trim(),
            &mut content,
            &mut reasoning,
            &mut tool_calls_map,
            &mut finish_reason,
            &mut pt,
            &mut ct,
            &mut rt,
            &mut content_chunks,
            &mut reasoning_chunks,
            &mut tool_call_chunks,
            &mut ttft_ms,
            t0,
            &mut err_msg,
        );
    }

    if reasoning.is_empty() && (content.contains("<think>") || content.contains("</think>")) {
        let (r, c) = split_inline_think(&content);
        reasoning = r;
        content = c;
    }

    let tool_calls: Vec<ToolCallRecord> = tool_calls_map
        .into_values()
        .filter(|tc| !tc.name.is_empty() || !tc.arguments.is_empty())
        .collect();

    if pt == 0 {
        pt = est_pt;
    }
    if content_chunks > 0 || reasoning_chunks > 0 || tool_call_chunks > 0 {
        ct = ct.max(content_chunks + reasoning_chunks + tool_call_chunks);
        rt = rt.max(reasoning_chunks);
    }
    if err_msg.is_none() && content.is_empty() && reasoning.is_empty() && tool_calls.is_empty() {
        err_msg =
            Some("EmptyStreamError: SSE stream closed with no content or reasoning".to_string());
    }

    ChatCompletionOutcome {
        content,
        reasoning,
        tool_calls,
        finish_reason,
        saw_done,
        prompt_tokens: pt,
        completion_tokens: ct,
        reasoning_tokens: rt,
        wall_ms: t0.elapsed().as_millis() as u64,
        ttft_ms,
        error: err_msg,
    }
}

/// Call `/v1/chat/completions` with deterministic exponential backoff retries on transient errors.
pub async fn call_chat_with_retries(
    client: &reqwest::Client,
    url: &str,
    api_key: &str,
    params: &ChatRequestParams,
    max_retries: usize,
) -> (ChatCompletionOutcome, usize) {
    let mut last = ChatCompletionOutcome::default();
    let total_attempts = max_retries.saturating_add(1);
    for attempt in 0..total_attempts {
        let out = call_chat_completions_streaming(client, url, api_key, params).await;
        let is_empty = out.content.trim().is_empty()
            && out.reasoning.trim().is_empty()
            && out.tool_calls.is_empty();
        if out.error.is_none() && !is_empty {
            return (out, attempt + 1);
        }
        last = out;
        if attempt + 1 < total_attempts {
            let backoff_secs = (attempt as u64 + 1) * 3;
            tokio::time::sleep(Duration::from_secs(backoff_secs)).await;
        }
    }
    (last, total_attempts)
}

// ---------------------------------------------------------------------------
// QA Benchmark Types & Prompts
// ---------------------------------------------------------------------------

/// Supported QA benchmark suites for `gen bench qa`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QaSuite {
    /// Official AIME 2025 (30 math competition problems, 0..999 exact integer answers)
    #[value(alias = "aime")]
    Aime2025,
    /// Official GPQA Diamond (198 PhD-level science 4-choice A/B/C/D questions)
    #[value(alias = "gpqa-diamond", alias = "gpqa_diamond")]
    Gpqa,
    /// Humanity's Last Exam Diamond (stratified text-only multipleChoice + exactMatch benchmark)
    #[value(name = "hle-diamond", alias = "hle", alias = "hle_diamond")]
    #[serde(alias = "hle-diamond", alias = "hle_diamond", alias = "hle")]
    HleDiamond,
}

impl QaSuite {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Aime2025 => "aime2025",
            Self::Gpqa => "gpqa",
            Self::HleDiamond => "hle-diamond",
        }
    }

    pub fn default_max_tokens(self) -> u32 {
        match self {
            Self::Aime2025 => 65_536,
            Self::Gpqa => 32_768,
            Self::HleDiamond => 65_536,
        }
    }
}

pub const AIME2025_SYSTEM_PROMPT: &str =
    "You are an International Mathematical Olympiad gold medalist. \
Solve the problem carefully and verify every step. \
The final answer is always an integer from 0 to 999 inclusive. \
Put ONLY the final integer inside \\boxed{} at the end of your response.";

pub const GPQA_SYSTEM_PROMPT: &str = "You are a PhD-level research scientist specializing in physics, chemistry, and molecular biology. \
Analyze the problem rigorously from first principles before choosing the single best answer. \
Conclude with your final choice clearly formatted as \\boxed{A}, \\boxed{B}, \\boxed{C}, or \\boxed{D}.";

pub const HLE_DIAMOND_SYSTEM_PROMPT: &str =
    "You are a world-class research expert across mathematics, \
the physical and biological sciences, computer science, engineering, and the humanities. \
Solve the problem rigorously from first principles and verify every step. \
Your response should end in the following exact format:\n\
Explanation: {your explanation for your final answer}\n\
Exact Answer: {your succinct, final answer}\n\
Confidence: {your confidence score between 0% and 100% for your answer}";

/// Normalized QA dataset item supporting AIME 2025, GPQA Diamond, and HLE Diamond.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct QaDatasetItem {
    pub id: String,
    pub group: String,
    pub question: String,
    pub gold: String,
    /// Optional explicit 4 choices when provided separately from `question`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub choices: Option<Vec<String>>,
    /// Optional answer type (`"multipleChoice"` or `"exactMatch"`, used by HLE Diamond).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answer_type: Option<String>,
    /// Optional fine-grained subject label (e.g. HLE `raw_subject`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_subject: Option<String>,
    /// Optional dataset partition (e.g. HLE `"reasoning"` | `"knowledge"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partition: Option<String>,
}

/// Canonical per-question result record written to `--out-jsonl`.
///
/// Compatible with `gen bench stats` (`id`, `task_id`, `passed`, `score`,
/// `prompt_tokens`, `completion_tokens`, `total_tokens`, `wall_ms`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct QaBenchRecord {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub task_id: String,
    #[serde(default)]
    pub suite: String,
    #[serde(default)]
    pub group: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answer_type: Option<String>,
    #[serde(default)]
    pub gold: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presented_gold: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pred: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
    #[serde(default)]
    pub passed: bool,
    #[serde(default)]
    pub score: f64,
    #[serde(default)]
    pub extract_method: String,
    #[serde(default)]
    pub raw_extracted: String,
    #[serde(default)]
    pub majority_k: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub votes: Vec<Option<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub choice_permutation: Option<Vec<String>>,
    #[serde(default)]
    pub finish_reason: String,
    #[serde(default)]
    pub truncated: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub branch_truncated: Vec<bool>,
    #[serde(default)]
    pub verify_code_ran: bool,
    #[serde(default)]
    pub verify_code_exit_ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verify_code_stdout_preview: Option<String>,
    #[serde(default)]
    pub verify_code_flipped: bool,
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub reasoning_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
    #[serde(default)]
    pub api_calls: usize,
    #[serde(default)]
    pub wall_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<f64>,
    #[serde(default)]
    pub dry_run: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_tail: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl QaBenchRecord {
    pub fn canonical_id(&self) -> String {
        if !self.id.trim().is_empty() {
            self.id.trim().to_string()
        } else {
            self.task_id.trim().to_string()
        }
    }
}

/// Per-group (AIME part or GPQA domain) breakdown with Wilson 95% CI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QaGroupSummary {
    pub group: String,
    pub passed: usize,
    pub total: usize,
    pub accuracy_pct: f64,
    pub wilson_95: WilsonCi,
}

/// Aggregate QA benchmark summary receipt written to `--summary-json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QaBenchSummary {
    pub schema: String,
    pub suite: String,
    pub dataset_path: String,
    pub dataset_sha256: String,
    pub model: String,
    pub base_url: String,
    pub effort: String,
    pub max_tokens: u32,
    pub temperature: f64,
    pub top_p: f64,
    #[serde(default)]
    pub passes: usize,
    pub majority_k: usize,
    pub shuffle_choices: bool,
    #[serde(default)]
    pub verify_code: bool,
    pub dry_run: bool,
    pub total_questions: usize,
    pub resumed_questions: usize,
    pub newly_evaluated: usize,
    pub passed: usize,
    pub accuracy_pct: f64,
    pub error_count: usize,
    pub unparsed_count: usize,
    #[serde(default)]
    pub truncated_count: usize,
    #[serde(default)]
    pub verify_code_ran_count: usize,
    #[serde(default)]
    pub verify_code_flipped_count: usize,
    pub overall_wilson_95: WilsonCi,
    pub by_group: Vec<QaGroupSummary>,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: u64,
    pub total_tokens: u64,
    pub total_api_calls: usize,
    pub total_wall_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_comparison: Option<PairedComparison>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub results_jsonl_sha256: Option<String>,
    pub summary_sha256: String,
}

/// CLI arguments for `gen bench qa`.
#[derive(Args, Debug, Clone)]
pub struct QaBenchArgs {
    /// QA benchmark suite (`aime2025`, `gpqa`, or `hle-diamond`)
    #[arg(long, value_enum)]
    pub suite: QaSuite,
    /// Path to dataset JSONL file (e.g. `aime2025_30.jsonl`, `gpqa_diamond_questions.jsonl`, or `hle_diamond_728.jsonl`)
    #[arg(long)]
    pub dataset: PathBuf,
    /// Output JSONL path for canonical per-question records
    #[arg(long)]
    pub out_jsonl: PathBuf,
    /// Optional existing JSONL path to resume from (skips already-completed IDs)
    #[arg(long)]
    pub resume_jsonl: Option<PathBuf>,
    /// Optional output path for summary JSON + SHA-256 receipt
    #[arg(long)]
    pub summary_json: Option<PathBuf>,
    /// Optional baseline JSONL for paired McNemar + Wilson 95% CI comparison
    #[arg(long)]
    pub baseline_jsonl: Option<PathBuf>,
    /// OpenAI-compatible inference base URL (supports `http://127.0.0.1:36900` and `*.hanzo.zt`)
    #[arg(
        long,
        env = "HANZO_GEN_BASE_URL",
        default_value = "http://127.0.0.1:36900"
    )]
    pub base_url: String,
    /// Model identifier for `/v1/chat/completions`
    #[arg(long, env = "HANZO_GEN_MODEL", default_value = "default")]
    pub model: String,
    /// Optional Bearer API key
    #[arg(long, env = "OPENAI_API_KEY", default_value = "")]
    pub api_key: String,
    /// Reasoning effort level (`off|none|minimal|low|medium|high|xhigh|max`)
    #[arg(long, default_value = "xhigh")]
    pub effort: String,
    /// Maximum completion tokens per LLM call (0 = suite default: 65536 for AIME2025/HLE Diamond, 32768 for GPQA; supports up to 60000+ without artificial clamp)
    #[arg(long, default_value_t = 0)]
    pub max_tokens: u32,
    /// Sampling temperature
    #[arg(long, default_value_t = 0.6)]
    pub temperature: f64,
    /// Nucleus sampling top-p
    #[arg(long, default_value_t = 0.95)]
    pub top_p: f64,
    /// Multi-pass engine recurrence count passed to inference server (`passes`, omitted when 1)
    #[arg(long, default_value_t = 1)]
    pub passes: usize,
    /// Base deterministic seed (sample `i` in `--majority-k` uses `seed + i`)
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Self-consistency majority-vote sample count (default 1 = single-pass; >1 votes with deterministic tie-break)
    #[arg(long, default_value_t = 1)]
    pub majority_k: usize,
    /// Deterministically shuffle GPQA A/B/C/D options per item and remap gold letter blindly
    #[arg(long, default_value_t = false)]
    pub shuffle_choices: bool,
    /// Enable blind sandboxed Python code verification & adjudication (zero access to gold answer)
    #[arg(long, default_value_t = false)]
    pub verify_code: bool,
    /// Per-call HTTP timeout in seconds (supports up to 14400+ without artificial lower clamp)
    #[arg(long, default_value_t = 1800)]
    pub timeout_secs: u64,
    /// Maximum simultaneous in-flight question evaluations
    #[arg(long, default_value_t = 1)]
    pub max_concurrency: usize,
    /// Maximum retry attempts per LLM call on transient errors
    #[arg(long, default_value_t = 2)]
    pub max_retries: usize,
    /// Optional comma-separated list of item IDs to evaluate
    #[arg(long)]
    pub only_ids: Option<String>,
    /// Optional cap on number of items to evaluate (0 = all)
    #[arg(long, default_value_t = 0)]
    pub limit: usize,
    /// Validate dataset parsing, prompts, choice shuffling, and stats with ZERO LLM/GPU requests
    #[arg(long, default_value_t = false)]
    pub dry_run: bool,
    /// Emit machine-readable summary JSON to stdout
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub json: bool,
}

// ---------------------------------------------------------------------------
// Dataset Loaders (AIME 2025 & GPQA Diamond)
// ---------------------------------------------------------------------------

/// Load a QA dataset JSONL for either AIME 2025 or GPQA Diamond.
pub fn load_qa_dataset(path: &Path, suite: QaSuite) -> Result<(Vec<QaDatasetItem>, String)> {
    let raw_bytes =
        std::fs::read(path).with_context(|| format!("reading QA dataset {}", path.display()))?;
    let digest = sha256_hex(&raw_bytes);
    let body = String::from_utf8(raw_bytes)
        .with_context(|| format!("UTF-8 decoding QA dataset {}", path.display()))?;

    let mut items = Vec::new();
    for (idx, line) in body.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: Value = serde_json::from_str(trimmed)
            .with_context(|| format!("parsing {} line {}", path.display(), idx + 1))?;

        let id = val
            .get("id")
            .or_else(|| val.get("task_id"))
            .or_else(|| val.get("question_id"))
            .map(|v| match v {
                Value::String(s) => s.trim().to_string(),
                Value::Number(n) => n.to_string(),
                other => other.to_string(),
            })
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("{}-{:03}", suite.as_str(), idx + 1));

        let question = val
            .get("question")
            .or_else(|| val.get("problem"))
            .or_else(|| val.get("prompt"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "missing question/problem field in {} line {}",
                    path.display(),
                    idx + 1
                )
            })?
            .to_string();

        let (group, gold, choices, answer_type, raw_subject, partition) = match suite {
            QaSuite::Aime2025 => {
                let part = val
                    .get("part")
                    .or_else(|| val.get("split"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| {
                        if id.contains("II") {
                            "AIME2025-II".to_string()
                        } else if id.contains("-I-") || id.ends_with("-I") {
                            "AIME2025-I".to_string()
                        } else {
                            "AIME2025".to_string()
                        }
                    });
                let ans_val = val
                    .get("answer")
                    .or_else(|| val.get("gold"))
                    .or_else(|| val.get("raw_answer"))
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "missing answer/gold in AIME2025 {} line {}",
                            path.display(),
                            idx + 1
                        )
                    })?;
                let gold_int: i32 = match ans_val {
                    Value::Number(n) => {
                        n.as_i64()
                            .and_then(|x| i32::try_from(x).ok())
                            .ok_or_else(|| {
                                anyhow::anyhow!("non-integer AIME answer at line {}", idx + 1)
                            })?
                    }
                    Value::String(s) => s.trim().parse::<i32>().with_context(|| {
                        format!("parsing integer AIME answer {s:?} at line {}", idx + 1)
                    })?,
                    other => bail!("invalid AIME answer {other} at line {}", idx + 1),
                };
                if !(0..=999).contains(&gold_int) {
                    bail!(
                        "AIME answer {gold_int} out of 0..=999 range at {} line {}",
                        path.display(),
                        idx + 1
                    );
                }
                (part, gold_int.to_string(), None, None, None, None)
            }
            QaSuite::Gpqa => {
                let domain = val
                    .get("domain")
                    .or_else(|| val.get("subdomain"))
                    .or_else(|| val.get("category"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("Unknown")
                    .to_string();
                let raw_gold = val
                    .get("gold")
                    .or_else(|| val.get("answer"))
                    .or_else(|| val.get("correct_letter"))
                    .and_then(Value::as_str)
                    .map(|s| s.trim().to_ascii_uppercase())
                    .filter(|s| matches!(s.as_str(), "A" | "B" | "C" | "D"))
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "missing/invalid GPQA gold letter A..D in {} line {}",
                            path.display(),
                            idx + 1
                        )
                    })?;
                let choices = val
                    .get("choices")
                    .or_else(|| val.get("options"))
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(|s| s.trim().to_string())
                            .collect::<Vec<_>>()
                    })
                    .filter(|v| v.len() == 4);
                (domain, raw_gold, choices, None, None, None)
            }
            QaSuite::HleDiamond => {
                let category = val
                    .get("category")
                    .or_else(|| val.get("raw_subject"))
                    .or_else(|| val.get("domain"))
                    .or_else(|| val.get("partition"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("Unknown")
                    .to_string();
                let raw_answer = val
                    .get("answer")
                    .or_else(|| val.get("gold"))
                    .map(|v| match v {
                        Value::String(s) => s.trim().to_string(),
                        Value::Number(n) => n.to_string(),
                        Value::Bool(b) => b.to_string(),
                        other => other.to_string(),
                    })
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "missing answer/gold in HLE Diamond {} line {}",
                            path.display(),
                            idx + 1
                        )
                    })?;
                let raw_atype = val
                    .get("answer_type")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let canonical_atype = match raw_atype {
                    Some(t) if is_hle_multiple_choice(Some(t)) => "multipleChoice".to_string(),
                    Some(_) => "exactMatch".to_string(),
                    None => {
                        let looks_mc = raw_answer.len() == 1
                            && raw_answer.as_bytes()[0].is_ascii_uppercase()
                            && (question.contains("Answer Choices:")
                                || question.contains("\nA. ")
                                || question.contains("\n(A) "));
                        if looks_mc {
                            "multipleChoice".to_string()
                        } else {
                            "exactMatch".to_string()
                        }
                    }
                };
                let gold = if canonical_atype == "multipleChoice" {
                    let ch = normalize_hle_mcq_letter(&raw_answer).ok_or_else(|| {
                        anyhow::anyhow!(
                            "invalid HLE multipleChoice gold {raw_answer:?} in {} line {}",
                            path.display(),
                            idx + 1
                        )
                    })?;
                    ch.to_string()
                } else {
                    raw_answer
                };
                let raw_subject = val
                    .get("raw_subject")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned);
                let partition = val
                    .get("partition")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned);
                (
                    category,
                    gold,
                    None,
                    Some(canonical_atype),
                    raw_subject,
                    partition,
                )
            }
        };

        items.push(QaDatasetItem {
            id,
            group,
            question,
            gold,
            choices,
            answer_type,
            raw_subject,
            partition,
        });
    }

    if items.is_empty() {
        bail!("QA dataset {} contained 0 valid items", path.display());
    }
    Ok((items, digest))
}

// ---------------------------------------------------------------------------
// AIME 2025 Exact 0..999 Integer Extraction & Majority Voting
// ---------------------------------------------------------------------------

/// Find all balanced `\boxed{...}` inner substrings in `text`, in order of appearance.
pub fn find_balanced_boxed(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let needle = b"\\boxed{";
    let mut i = 0usize;
    while i + needle.len() <= bytes.len() {
        if &bytes[i..i + needle.len()] == needle {
            let start = i + needle.len();
            let mut depth = 0usize;
            let mut j = start;
            let mut found_end = None;
            while j < bytes.len() {
                match bytes[j] {
                    b'{' => depth += 1,
                    b'}' => {
                        if depth == 0 {
                            found_end = Some(j);
                            break;
                        }
                        depth -= 1;
                    }
                    _ => {}
                }
                j += 1;
            }
            if let Some(end) = found_end {
                out.push(text[start..end].trim().to_string());
                i = end + 1;
                continue;
            } else {
                break;
            }
        }
        i += 1;
    }
    out
}

/// Strip common LaTeX wrapper macros like `\text{...}`, `\mathrm{...}`, `\mathbf{...}`, `\textbf{...}`.
fn strip_latex_wrappers(raw: &str) -> String {
    let mut s = raw.to_string();
    for cmd in [
        "\\text{",
        "\\mathrm{",
        "\\mathbf{",
        "\\textbf{",
        "\\textit{",
        "\\operatorname{",
        "\\mathbb{",
    ] {
        while let Some(pos) = s.find(cmd) {
            let after = &s[pos + cmd.len()..];
            if let Some(close) = after.find('}') {
                let inner = &after[..close];
                let mut next = String::with_capacity(s.len());
                next.push_str(&s[..pos]);
                next.push_str(inner);
                next.push_str(&after[close + 1..]);
                s = next;
            } else {
                break;
            }
        }
    }
    s.replace("\\displaystyle", "")
        .replace("^\\circ", "")
        .replace('°', "")
        .replace('$', "")
        .replace(',', "")
        .trim()
        .to_string()
}

/// Parse an integer in `0..=999` from a cleaned boxed expression.
fn parse_aime_int_from_expr(expr: &str) -> Option<i32> {
    let cleaned = strip_latex_wrappers(expr);
    if cleaned.is_empty() {
        return None;
    }
    // First try exact integer (handles leading zeros like "042" -> 42 and optional leading +).
    let trimmed = cleaned
        .trim()
        .trim_matches(|c: char| matches!(c, '.' | '*' | '(' | ')' | '`'));
    if let Ok(v) = trimmed.parse::<i32>() {
        if (0..=999).contains(&v) {
            return Some(v);
        }
        return None;
    }
    // Next scan for signed/unsigned integer tokens inside the boxed payload (e.g. "N = 70" or "070").
    let mut last_valid: Option<i32> = None;
    let bytes = cleaned.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let neg = bytes[i] == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit();
        if neg || bytes[i].is_ascii_digit() {
            let start = i;
            if neg {
                i += 1;
            }
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            // Skip decimals like 70.5 if directly followed by '.' + digit
            let is_decimal =
                i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit();
            if is_decimal {
                while i < bytes.len() && (bytes[i] == b'.' || bytes[i].is_ascii_digit()) {
                    i += 1;
                }
                continue;
            }
            if let Ok(v) = cleaned[start..i].parse::<i32>() {
                if (0..=999).contains(&v) {
                    last_valid = Some(v);
                }
            }
        } else {
            i += 1;
        }
    }
    last_valid
}

/// Tail slice of `text` containing at most the last `max_chars` Unicode scalar values.
fn tail_chars(text: &str, max_chars: usize) -> &str {
    let total = text.chars().count();
    if total <= max_chars {
        return text;
    }
    let skip = total - max_chars;
    let byte_idx = text
        .char_indices()
        .nth(skip)
        .map(|(idx, _)| idx)
        .unwrap_or(0);
    &text[byte_idx..]
}

/// Extract the first standalone integer `0..=999` immediately following an answer cue.
fn extract_first_int_in_window(window: &str) -> Option<(i32, String)> {
    let bytes = window.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let neg = i > 0 && bytes[i - 1] == b'-';
            let start = if neg { i - 1 } else { i };
            let mut end = i;
            while end < bytes.len() && bytes[end].is_ascii_digit() {
                end += 1;
            }
            let is_decimal =
                end + 1 < bytes.len() && bytes[end] == b'.' && bytes[end + 1].is_ascii_digit();
            if !is_decimal {
                let raw = &window[start..end];
                if let Ok(v) = raw.parse::<i32>() {
                    if (0..=999).contains(&v) {
                        return Some((v, raw.to_string()));
                    }
                }
            }
            i = end;
        } else {
            i += 1;
        }
    }
    None
}

/// Extract an AIME 2025 integer answer in `0..=999`:
/// 1. Last balanced `\boxed{...}` containing an integer in `0..=999`
/// 2. Explicit `FINAL_ANSWER:` / `final answer is` / `answer:` phrase in the tail
/// 3. Conclusion phrase (`therefore`, `thus`, `hence`) in the tail
/// 4. Last standalone `0..=999` integer in the final 200 chars
pub fn extract_aime_int(text: &str) -> (Option<i32>, &'static str, String) {
    let visible = strip_think_tags(text);
    let target = if visible.is_empty() {
        text.trim()
    } else {
        visible.as_str()
    };
    if target.is_empty() {
        return (None, "empty", String::new());
    }

    // 1. Balanced \boxed{...} (last valid match wins)
    let boxed = find_balanced_boxed(target);
    for raw in boxed.iter().rev() {
        if let Some(v) = parse_aime_int_from_expr(raw) {
            return (Some(v), "boxed", raw.clone());
        }
    }

    // 2. Explicit FINAL_ANSWER: / final answer / answer phrase in tail
    let tail = tail_chars(target, 600);
    let tail_lower = tail.to_ascii_lowercase();
    let cues = [
        "final_answer:",
        "final_answer =",
        "final answer:",
        "final answer is",
        "final answer =",
        "the answer is",
        "answer:",
        "answer =",
    ];
    let mut best_cue: Option<(usize, i32, String)> = None;
    for cue in cues {
        let mut search_from = 0usize;
        while let Some(rel) = tail_lower[search_from..].find(cue) {
            let abs = search_from + rel;
            let after_start = abs + cue.len();
            let after_slice = &tail[after_start..];
            // Inspect up to 48 bytes right after the cue (before next newline if any)
            let cap = after_slice.find('\n').unwrap_or(after_slice.len()).min(48);
            let window = &after_slice[..cap];
            if let Some((val, raw)) = extract_first_int_in_window(window) {
                if best_cue.as_ref().is_none_or(|(pos, _, _)| abs >= *pos) {
                    best_cue = Some((abs, val, raw));
                }
            }
            search_from = after_start;
        }
    }
    if let Some((_, val, raw)) = best_cue {
        return (Some(val), "final_answer", raw);
    }

    // 3. Conclusion phrases ("therefore", "thus", "hence")
    let mut best_concl: Option<(usize, i32, String)> = None;
    for cue in ["therefore", "thus", "hence"] {
        if let Some(pos) = tail_lower.rfind(cue) {
            let after = &tail[pos + cue.len()..];
            let cap = after.find('\n').unwrap_or(after.len()).min(80);
            if let Some((val, raw)) = extract_last_standalone_aime_int(&after[..cap]) {
                if best_concl.as_ref().is_none_or(|(p, _, _)| pos >= *p) {
                    best_concl = Some((pos, val, raw));
                }
            }
        }
    }
    if let Some((_, val, raw)) = best_concl {
        return (Some(val), "tail_phrase", raw);
    }

    // 4. Last standalone 0..=999 integer in final 200 chars
    let short_tail = tail_chars(target, 200);
    if let Some((val, raw)) = extract_last_standalone_aime_int(short_tail) {
        return (Some(val), "last_int", raw);
    }

    (None, "unparsed", String::new())
}

fn extract_last_standalone_aime_int(text: &str) -> Option<(i32, String)> {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut last: Option<(i32, String)> = None;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let prev_is_alnum =
                i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            let neg = i > 0 && bytes[i - 1] == b'-';
            let start = if neg { i - 1 } else { i };
            let mut end = i;
            while end < bytes.len() && bytes[end].is_ascii_digit() {
                end += 1;
            }
            let next_is_alnum =
                end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_');
            let is_decimal =
                end + 1 < bytes.len() && bytes[end] == b'.' && bytes[end + 1].is_ascii_digit();
            if !prev_is_alnum && !next_is_alnum && !is_decimal {
                let raw = &text[start..end];
                if let Ok(v) = raw.parse::<i32>() {
                    if (0..=999).contains(&v) {
                        last = Some((v, raw.to_string()));
                    }
                }
            }
            i = end;
        } else {
            i += 1;
        }
    }
    last
}

/// Deterministic majority voting over `k` candidate predictions (`Option<String>`).
///
/// Highest vote count wins; ties are broken deterministically by earliest first-occurrence
/// index in `votes` (so sample 0 / base seed wins ties).
pub fn majority_vote(votes: &[Option<String>]) -> Option<String> {
    let mut counts: HashMap<&str, (usize, usize)> = HashMap::new();
    for (idx, v) in votes.iter().enumerate() {
        if let Some(ans) = v.as_deref() {
            counts
                .entry(ans)
                .and_modify(|(c, _)| *c += 1)
                .or_insert((1, idx));
        }
    }
    counts
        .into_iter()
        .max_by(|(a_str, (a_cnt, a_first)), (b_str, (b_cnt, b_first))| {
            a_cnt
                .cmp(b_cnt)
                .then_with(|| b_first.cmp(a_first))
                .then_with(|| b_str.cmp(a_str))
        })
        .map(|(ans, _)| ans.to_string())
}

// ---------------------------------------------------------------------------
// GPQA Diamond Blind 4-Choice Extraction & Deterministic Choice Shuffling
// ---------------------------------------------------------------------------

fn parse_choice_letter_clean(raw: &str) -> Option<char> {
    let cleaned = strip_latex_wrappers(raw);
    let trimmed = cleaned
        .trim()
        .trim_matches(|c: char| matches!(c, '*' | '`' | '(' | ')' | '[' | ']' | '.' | ':' | ' '));
    let mut chars = trimmed.chars();
    let first = chars.next()?.to_ascii_uppercase();
    if !matches!(first, 'A' | 'B' | 'C' | 'D') {
        return None;
    }
    match chars.next() {
        None => Some(first),
        Some(c) if matches!(c, '.' | ')' | ':' | ' ') => Some(first),
        _ => None,
    }
}

/// Extract a GPQA 4-choice letter (`A`, `B`, `C`, or `D`) from a model response.
///
/// Strips `<think>...</think>` reasoning noise first so scratchpad mentions of A/B/C/D
/// never override the final answer.
pub fn extract_gpqa_letter(text: &str) -> (Option<char>, &'static str, String) {
    let stripped = strip_think_tags(text);
    let vis = if stripped.is_empty() {
        text.trim()
    } else {
        stripped.as_str()
    };
    if vis.is_empty() {
        return (None, "empty", String::new());
    }

    // 1. Explicit \boxed{A..D} or \boxed{\text{A}} (last match wins)
    let boxed = find_balanced_boxed(vis);
    for raw in boxed.iter().rev() {
        if let Some(ch) = parse_choice_letter_clean(raw) {
            return (Some(ch), "boxed", raw.clone());
        }
    }

    // 2. Explicit answer declaration phrases (last match wins)
    let lower = vis.to_ascii_lowercase();
    let cues = [
        "final_answer:",
        "final answer is",
        "final answer:",
        "correct answer is",
        "correct answer:",
        "correct option is",
        "correct option:",
        "correct choice is",
        "correct choice:",
        "the answer is",
        "answer is",
        "answer:",
    ];
    let mut best_phrase: Option<(usize, char, String)> = None;
    for cue in cues {
        let mut from = 0usize;
        while let Some(rel) = lower[from..].find(cue) {
            let abs = from + rel;
            let after = &vis[abs + cue.len()..];
            let cap = after.find('\n').unwrap_or(after.len()).min(48);
            let window = &after[..cap];
            if let Some((ch, raw)) = extract_first_choice_letter_after_cue(window) {
                if best_phrase.as_ref().is_none_or(|(pos, _, _)| abs >= *pos) {
                    best_phrase = Some((abs, ch, raw));
                }
            }
            from = abs + cue.len();
        }
    }
    if let Some((_, ch, raw)) = best_phrase {
        return (Some(ch), "answer_phrase", raw);
    }

    // 3. Standalone letter line at end (e.g. `**B**`, `(D)`, `C.`, `D)`)
    for line in vis.lines().rev() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if let Some(ch) = parse_standalone_choice_line(t) {
            return (Some(ch), "standalone_line", t.to_string());
        }
        break;
    }

    // 4. Explicit parenthesized `(A)`..`(D)` in last 200 chars
    let tail = tail_chars(vis, 200);
    let tail_bytes = tail.as_bytes();
    let mut last_paren: Option<char> = None;
    for i in 0..tail_bytes.len().saturating_sub(2) {
        if tail_bytes[i] == b'('
            && tail_bytes[i + 2] == b')'
            && matches!(tail_bytes[i + 1], b'A'..=b'D')
        {
            last_paren = Some(tail_bytes[i + 1] as char);
        }
    }
    if let Some(ch) = last_paren {
        return (Some(ch), "paren_letter", format!("({ch})"));
    }

    // 5. Last standalone uppercase A/B/C/D in final 160 chars
    let short_tail = tail_chars(vis, 160);
    let sb = short_tail.as_bytes();
    let mut last_upper: Option<char> = None;
    for i in 0..sb.len() {
        if matches!(sb[i], b'A'..=b'D') {
            let prev_ok = i == 0 || !sb[i - 1].is_ascii_alphanumeric();
            let next_ok = i + 1 == sb.len() || !sb[i + 1].is_ascii_alphanumeric();
            if prev_ok && next_ok {
                last_upper = Some(sb[i] as char);
            }
        }
    }
    if let Some(ch) = last_upper {
        return (Some(ch), "tail_letter", ch.to_string());
    }

    (None, "unparsed", String::new())
}

fn extract_first_choice_letter_after_cue(window: &str) -> Option<(char, String)> {
    let trimmed = window.trim_start_matches(|c: char| {
        c.is_whitespace() || matches!(c, '*' | '`' | ':' | '=' | '$' | '\\')
    });
    // Handle `option B`, `choice C`, `letter D`
    let stripped = trimmed
        .strip_prefix("option ")
        .or_else(|| trimmed.strip_prefix("Option "))
        .or_else(|| trimmed.strip_prefix("choice "))
        .or_else(|| trimmed.strip_prefix("Choice "))
        .or_else(|| trimmed.strip_prefix("letter "))
        .or_else(|| trimmed.strip_prefix("Letter "))
        .unwrap_or(trimmed)
        .trim_start_matches(|c: char| c.is_whitespace() || matches!(c, '*' | '`' | '(' | '['));

    let bytes = stripped.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let ch = (bytes[0] as char).to_ascii_uppercase();
    if !matches!(ch, 'A' | 'B' | 'C' | 'D') {
        return None;
    }
    let next_ok = bytes.len() == 1 || !bytes[1].is_ascii_alphanumeric();
    if next_ok {
        return Some((ch, stripped[..1].to_string()));
    }
    None
}

fn parse_standalone_choice_line(line: &str) -> Option<char> {
    let trimmed = line
        .trim()
        .trim_matches(|c: char| matches!(c, '*' | '`' | '$'));
    let trimmed = trimmed.trim();
    if trimmed.len() == 1 {
        let ch = trimmed.chars().next()?.to_ascii_uppercase();
        return matches!(ch, 'A' | 'B' | 'C' | 'D').then_some(ch);
    }
    let bytes = trimmed.as_bytes();
    // `(D)` or `[D]`
    if bytes.len() == 3
        && ((bytes[0] == b'(' && bytes[2] == b')') || (bytes[0] == b'[' && bytes[2] == b']'))
    {
        let ch = (bytes[1] as char).to_ascii_uppercase();
        return matches!(ch, 'A' | 'B' | 'C' | 'D').then_some(ch);
    }
    // `D.` or `D)`
    if bytes.len() == 2 && matches!(bytes[1], b'.' | b')') {
        let ch = (bytes[0] as char).to_ascii_uppercase();
        return matches!(ch, 'A' | 'B' | 'C' | 'D').then_some(ch);
    }
    None
}

/// Result of deterministic GPQA 4-choice shuffling.
#[derive(Debug, Clone)]
pub struct PreparedGpqaPrompt {
    pub rendered_question: String,
    pub presented_gold: String,
    /// `permutation[presented_idx] = original_letter` (e.g. `["C","A","D","B"]`).
    pub permutation: Vec<String>,
}

/// Parse inline `(A) ... (B) ... (C) ... (D) ...` options from a GPQA question string.
fn split_inline_gpqa_choices(question: &str) -> Option<(String, [String; 4], String)> {
    let markers = ["\n(A) ", "\n(B) ", "\n(C) ", "\n(D) "];
    let mut positions = [0usize; 4];
    let mut search_from = 0usize;
    for (idx, m) in markers.iter().enumerate() {
        let rel = question[search_from..].find(m)?;
        let abs = search_from + rel;
        positions[idx] = abs;
        search_from = abs + m.len();
    }
    let stem = question[..positions[0]].trim_end().to_string();
    let opt_a = question[positions[0] + markers[0].len()..positions[1]]
        .trim()
        .to_string();
    let opt_b = question[positions[1] + markers[1].len()..positions[2]]
        .trim()
        .to_string();
    let opt_c = question[positions[2] + markers[2].len()..positions[3]]
        .trim()
        .to_string();
    let after_d = &question[positions[3] + markers[3].len()..];
    let (opt_d, suffix) = if let Some(blank) = after_d.find("\n\n") {
        (
            after_d[..blank].trim().to_string(),
            after_d[blank + 2..].trim().to_string(),
        )
    } else {
        (after_d.trim().to_string(), String::new())
    };
    Some((stem, [opt_a, opt_b, opt_c, opt_d], suffix))
}

fn fnv1a_seed(base_seed: u64, item_id: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ base_seed;
    for b in item_id.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Prepare a GPQA prompt with optional deterministic Fisher-Yates choice shuffling
/// and canonical gold letter remapping.
pub fn prepare_gpqa_prompt(item: &QaDatasetItem, shuffle: bool, seed: u64) -> PreparedGpqaPrompt {
    let letters = ['A', 'B', 'C', 'D'];
    if !shuffle {
        let rendered = if let Some(choices) = &item.choices {
            if !item.question.contains("(A)") {
                format!(
                    "{}\n\n(A) {}\n(B) {}\n(C) {}\n(D) {}\n\nPlease write your final answer in the form of \\boxed{{A}}, \\boxed{{B}}, \\boxed{{C}}, or \\boxed{{D}}",
                    item.question.trim(),
                    choices[0],
                    choices[1],
                    choices[2],
                    choices[3]
                )
            } else {
                item.question.clone()
            }
        } else {
            item.question.clone()
        };
        return PreparedGpqaPrompt {
            rendered_question: rendered,
            presented_gold: item.gold.clone(),
            permutation: letters.iter().map(|c| c.to_string()).collect(),
        };
    }

    let extracted = if let Some(choices) = &item.choices {
        if choices.len() == 4 {
            Some((
                item.question.trim().to_string(),
                [
                    choices[0].clone(),
                    choices[1].clone(),
                    choices[2].clone(),
                    choices[3].clone(),
                ],
                "Please write your final answer in the form of \\boxed{A}, \\boxed{B}, \\boxed{C}, or \\boxed{D}"
                    .to_string(),
            ))
        } else {
            split_inline_gpqa_choices(&item.question)
        }
    } else {
        split_inline_gpqa_choices(&item.question)
    };

    let Some((stem, opts, suffix)) = extracted else {
        return PreparedGpqaPrompt {
            rendered_question: item.question.clone(),
            presented_gold: item.gold.clone(),
            permutation: letters.iter().map(|c| c.to_string()).collect(),
        };
    };

    let mut order = [0usize, 1, 2, 3];
    let mut rng = DeterministicRng::new(fnv1a_seed(seed, &item.id));
    for i in (1..4).rev() {
        let j = rng.gen_index(i + 1);
        order.swap(i, j);
    }

    let orig_gold_idx = match item.gold.as_str() {
        "A" => 0,
        "B" => 1,
        "C" => 2,
        "D" => 3,
        _ => 0,
    };
    let new_gold_pos = order
        .iter()
        .position(|&orig| orig == orig_gold_idx)
        .unwrap_or(0);

    let mut rendered = format!(
        "{stem}\n\n(A) {}\n(B) {}\n(C) {}\n(D) {}",
        opts[order[0]], opts[order[1]], opts[order[2]], opts[order[3]]
    );
    if !suffix.is_empty() {
        rendered.push_str("\n\n");
        rendered.push_str(&suffix);
    }

    PreparedGpqaPrompt {
        rendered_question: rendered,
        presented_gold: letters[new_gold_pos].to_string(),
        permutation: order.iter().map(|&idx| letters[idx].to_string()).collect(),
    }
}

// ---------------------------------------------------------------------------
// HLE Diamond (Humanity's Last Exam) Prompting, Extraction & Deterministic Grader
// ---------------------------------------------------------------------------

/// Relative tolerance for floating-point / decimal / evaluated constant comparisons in HLE exactMatch.
pub const HLE_NUMERIC_REL_TOL: f64 = 1e-4;

/// Return true if an HLE `answer_type` string indicates a multiple-choice item.
pub fn is_hle_multiple_choice(answer_type: Option<&str>) -> bool {
    answer_type.is_some_and(|t| {
        let lower = t.trim().to_ascii_lowercase();
        matches!(
            lower.as_str(),
            "multiplechoice" | "multiple_choice" | "multiple-choice" | "mcq"
        )
    })
}

/// Build the official-format `(system_prompt, user_prompt)` for an HLE Diamond item.
pub fn prepare_hle_prompt(item: &QaDatasetItem) -> (String, String) {
    let format_hint = if is_hle_multiple_choice(item.answer_type.as_deref()) {
        "Respond using the exact format:\n\
         Explanation: <concise explanation of your reasoning>\n\
         Exact Answer: <single uppercase choice letter, e.g. A, B, C, ...>\n\
         Confidence: <0-100>%"
    } else {
        "Respond using the exact format:\n\
         Explanation: <concise explanation of your reasoning>\n\
         Exact Answer: <your succinct, exact final answer>\n\
         Confidence: <0-100>%"
    };
    let user_prompt = format!("{}\n\n{format_hint}", item.question.trim());
    (HLE_DIAMOND_SYSTEM_PROMPT.to_string(), user_prompt)
}

/// Locate the matching `}` for a `{` at `open_brace_idx` (byte index, UTF-8 safe since ASCII braces
/// never appear inside multi-byte UTF-8 sequences).
fn find_matching_brace(bytes: &[u8], open_brace_idx: usize) -> Option<usize> {
    if bytes.get(open_brace_idx) != Some(&b'{') {
        return None;
    }
    let mut depth = 0usize;
    let mut i = open_brace_idx + 1;
    while i < bytes.len() {
        match bytes[i] {
            b'{' => depth += 1,
            b'}' => {
                if depth == 0 {
                    return Some(i);
                }
                depth -= 1;
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Recursively unwrap all balanced occurrences of `macro_prefix` (must end with `{`, e.g. `\\boxed{`).
fn unwrap_balanced_macro(input: &str, macro_prefix: &str) -> String {
    let mut s = input.to_string();
    for _ in 0..64 {
        let Some(pos) = s.find(macro_prefix) else {
            break;
        };
        let open = pos + macro_prefix.len() - 1;
        let Some(close) = find_matching_brace(s.as_bytes(), open) else {
            break;
        };
        let mut next = String::with_capacity(s.len());
        next.push_str(&s[..pos]);
        next.push_str(&s[open + 1..close]);
        next.push_str(&s[close + 1..]);
        s = next;
    }
    s
}

/// True if `s` is a simple atomic math token that needs no extra parentheses when placed inside a
/// fraction numerator/denominator or exponent (e.g. `3`, `42`, `x`, `sqrt(2)`).
fn is_simple_math_atom(s: &str) -> bool {
    let t = s.trim();
    if t.is_empty() {
        return false;
    }
    let mut depth = 0usize;
    for (idx, b) in t.bytes().enumerate() {
        match b {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b'+' | b'-' | b'*' | b'/' | b' ' | b'\t' if depth == 0 => {
                // Allow a leading unary minus only if not at the very start? No, wrap `-3` in parens if denominator.
                let _ = idx;
                return false;
            }
            _ => {}
        }
    }
    true
}

/// Parse one LaTeX argument starting at `idx`: either `{balanced}` or a single ASCII alphanumeric char.
fn read_latex_arg(s: &str, mut idx: usize) -> Option<(String, usize)> {
    let bytes = s.as_bytes();
    while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
        idx += 1;
    }
    if idx >= bytes.len() {
        return None;
    }
    if bytes[idx] == b'{' {
        let close = find_matching_brace(bytes, idx)?;
        return Some((s[idx + 1..close].trim().to_string(), close + 1));
    }
    if bytes[idx].is_ascii_alphanumeric() {
        return Some((s[idx..idx + 1].to_string(), idx + 1));
    }
    None
}

/// Convert `\frac{a}{b}`, `\dfrac{a}{b}`, `\tfrac{a}{b}`, `\cfrac{a}{b}` into `a/b` or `(a)/(b)`.
fn replace_latex_fracs(input: &str) -> String {
    let mut s = input.to_string();
    let cmds = ["\\dfrac", "\\tfrac", "\\cfrac", "\\frac"];
    for _ in 0..32 {
        let mut changed = false;
        for cmd in cmds {
            let mut search = 0usize;
            while let Some(rel) = s[search..].find(cmd) {
                let pos = search + rel;
                let after_cmd = pos + cmd.len();
                if s.as_bytes()
                    .get(after_cmd)
                    .is_some_and(u8::is_ascii_alphabetic)
                {
                    search = after_cmd;
                    continue;
                }
                if let Some((num, after_num)) = read_latex_arg(&s, after_cmd) {
                    if let Some((den, after_den)) = read_latex_arg(&s, after_num) {
                        let num_fmt = if is_simple_math_atom(&num) {
                            num
                        } else {
                            format!("({num})")
                        };
                        let den_fmt = if is_simple_math_atom(&den) {
                            den
                        } else {
                            format!("({den})")
                        };
                        let mut next = String::with_capacity(s.len());
                        next.push_str(&s[..pos]);
                        next.push_str(&num_fmt);
                        next.push('/');
                        next.push_str(&den_fmt);
                        next.push_str(&s[after_den..]);
                        s = next;
                        changed = true;
                        break;
                    }
                }
                search = after_cmd;
            }
            if changed {
                break;
            }
        }
        if !changed {
            break;
        }
    }
    s
}

/// Convert `\sqrt{x}` -> `sqrt(x)` and `\sqrt[n]{x}` -> `(x)^(1/(n))`.
fn replace_latex_sqrts(input: &str) -> String {
    let mut s = input.to_string();
    for _ in 0..32 {
        let mut changed = false;
        let mut search = 0usize;
        while let Some(rel) = s[search..].find("\\sqrt") {
            let pos = search + rel;
            let mut idx = pos + "\\sqrt".len();
            if s.as_bytes().get(idx).is_some_and(u8::is_ascii_alphabetic) {
                search = idx;
                continue;
            }
            while idx < s.len() && s.as_bytes()[idx].is_ascii_whitespace() {
                idx += 1;
            }
            let mut root_n: Option<String> = None;
            if s.as_bytes().get(idx) == Some(&b'[') {
                if let Some(rel_close) = s[idx + 1..].find(']') {
                    let close = idx + 1 + rel_close;
                    root_n = Some(s[idx + 1..close].trim().to_string());
                    idx = close + 1;
                }
            }
            if let Some((arg, after_arg)) = read_latex_arg(&s, idx) {
                let repl = if let Some(n) = root_n {
                    format!("({arg})^(1/({n}))")
                } else {
                    format!("sqrt({arg})")
                };
                let mut next = String::with_capacity(s.len());
                next.push_str(&s[..pos]);
                next.push_str(&repl);
                next.push_str(&s[after_arg..]);
                s = next;
                changed = true;
                break;
            }
            search = idx;
        }
        if !changed {
            break;
        }
    }
    s
}

/// Convert `^{expr}` into `^expr` (if atomic) or `^(expr)` so LaTeX and plain-text exponents match.
fn replace_latex_braced_exponents(input: &str) -> String {
    let mut s = input.to_string();
    for _ in 0..32 {
        let Some(pos) = s.find("^{") else {
            break;
        };
        let open = pos + 1;
        let Some(close) = find_matching_brace(s.as_bytes(), open) else {
            break;
        };
        let inner = s[open + 1..close].trim();
        let repl = if is_simple_math_atom(inner) {
            format!("^{inner}")
        } else {
            format!("^({inner})")
        };
        let mut next = String::with_capacity(s.len());
        next.push_str(&s[..pos]);
        next.push_str(&repl);
        next.push_str(&s[close + 1..]);
        s = next;
    }
    s
}

/// Replace a LaTeX command (e.g. `\pi`) only when not immediately followed by an ASCII letter.
fn replace_latex_command_word(input: &str, cmd: &str, replacement: &str) -> String {
    if !input.contains(cmd) {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(pos) = rest.find(cmd) {
        out.push_str(&rest[..pos]);
        let after = pos + cmd.len();
        let next_is_alpha = rest
            .as_bytes()
            .get(after)
            .is_some_and(u8::is_ascii_alphabetic);
        if next_is_alpha {
            out.push_str(cmd);
        } else {
            out.push_str(replacement);
        }
        rest = &rest[after..];
    }
    out.push_str(rest);
    out
}

/// Normalize LaTeX expressions for deterministic HLE Diamond exact-match grading:
/// strips `\boxed{}`, math `$` delimiters, `\text{}` / font macros, converts `\frac`/`\sqrt`/`^{}`,
/// and normalizes Greek letters, operators, and formatting spacing.
pub fn normalize_hle_latex(raw: &str) -> String {
    let mut s = raw
        .replace(['\u{200b}', '\u{200c}', '\u{200d}', '\u{feff}'], "")
        .replace("^{\\circ}", "")
        .replace("^\\circ", "")
        .replace('°', "")
        .replace("\\{", "{")
        .replace("\\}", "}")
        .replace("$$", "")
        .replace("\\[", "")
        .replace("\\]", "")
        .replace("\\(", "")
        .replace("\\)", "")
        .replace('$', "")
        .replace('\u{2212}', "-")
        .replace('\u{2013}', "-")
        .replace('×', "*")
        .replace('·', "*")
        .replace("\\%", "%");

    // Unwrap \boxed{} and font/text wrappers cleanly (nested-safe)
    for prefix in [
        "\\boxed{",
        "\\text{",
        "\\textrm{",
        "\\textbf{",
        "\\textit{",
        "\\mathrm{",
        "\\mathbf{",
        "\\mathit{",
        "\\mathcal{",
        "\\mathbb{",
        "\\mathsf{",
        "\\mathtt{",
        "\\operatorname{",
        "\\boldsymbol{",
        "\\bm{",
        "\\mbox{",
        "\\hbox{",
    ] {
        s = unwrap_balanced_macro(&s, prefix);
    }

    s = replace_latex_fracs(&s);
    s = replace_latex_sqrts(&s);
    s = replace_latex_braced_exponents(&s);

    // Strip layout-only LaTeX spacing/sizing commands
    for strip_cmd in [
        "\\scriptscriptstyle",
        "\\displaystyle",
        "\\scriptstyle",
        "\\textstyle",
        "\\qquad",
        "\\quad",
        "\\right",
        "\\left",
        "\\Bigg",
        "\\bigg",
        "\\Big",
        "\\big",
    ] {
        s = replace_latex_command_word(&s, strip_cmd, " ");
    }
    s = s
        .replace("\\,", " ")
        .replace("\\;", " ")
        .replace("\\:", " ")
        .replace("\\!", "")
        .replace("~", " ");

    // Operator macros
    s = replace_latex_command_word(&s, "\\times", "*");
    s = replace_latex_command_word(&s, "\\cdot", "*");
    s = replace_latex_command_word(&s, "\\pm", "±");

    // Greek & special LaTeX symbols (longest first)
    for (cmd, repl) in [
        ("\\varepsilon", "epsilon"),
        ("\\vartheta", "theta"),
        ("\\varsigma", "sigma"),
        ("\\upsilon", "upsilon"),
        ("\\Upsilon", "Upsilon"),
        ("\\varphi", "phi"),
        ("\\varrho", "rho"),
        ("\\lambda", "lambda"),
        ("\\Lambda", "Lambda"),
        ("\\infty", "infinity"),
        ("\\alpha", "alpha"),
        ("\\gamma", "gamma"),
        ("\\Gamma", "Gamma"),
        ("\\delta", "delta"),
        ("\\Delta", "Delta"),
        ("\\theta", "theta"),
        ("\\Theta", "Theta"),
        ("\\kappa", "kappa"),
        ("\\sigma", "sigma"),
        ("\\Sigma", "Sigma"),
        ("\\omega", "omega"),
        ("\\Omega", "Omega"),
        ("\\beta", "beta"),
        ("\\zeta", "zeta"),
        ("\\iota", "iota"),
        ("\\ell", "l"),
        ("\\eta", "eta"),
        ("\\tau", "tau"),
        ("\\phi", "phi"),
        ("\\Phi", "Phi"),
        ("\\chi", "chi"),
        ("\\psi", "psi"),
        ("\\Psi", "Psi"),
        ("\\rho", "rho"),
        ("\\mu", "mu"),
        ("\\nu", "nu"),
        ("\\xi", "xi"),
        ("\\Xi", "Xi"),
        ("\\pi", "pi"),
        ("\\Pi", "Pi"),
    ] {
        s = replace_latex_command_word(&s, cmd, repl);
    }

    // Unicode Greek & infinity normalization
    for (uni, repl) in [
        ("∞", "infinity"),
        ("α", "alpha"),
        ("β", "beta"),
        ("γ", "gamma"),
        ("Γ", "gamma"),
        ("δ", "delta"),
        ("Δ", "delta"),
        ("ε", "epsilon"),
        ("ζ", "zeta"),
        ("η", "eta"),
        ("θ", "theta"),
        ("Θ", "theta"),
        ("ι", "iota"),
        ("κ", "kappa"),
        ("λ", "lambda"),
        ("Λ", "lambda"),
        ("μ", "mu"),
        ("µ", "mu"),
        ("ν", "nu"),
        ("ξ", "xi"),
        ("Ξ", "xi"),
        ("π", "pi"),
        ("Π", "pi"),
        ("ρ", "rho"),
        ("σ", "sigma"),
        ("Σ", "sigma"),
        ("τ", "tau"),
        ("υ", "upsilon"),
        ("φ", "phi"),
        ("ϕ", "phi"),
        ("Φ", "phi"),
        ("χ", "chi"),
        ("ψ", "psi"),
        ("Ψ", "psi"),
        ("ω", "omega"),
        ("Ω", "omega"),
    ] {
        if s.contains(uni) {
            s = s.replace(uni, repl);
        }
    }

    // Strip markdown bold/code wrappers
    s = s.replace("**", "").replace("__", "").replace('`', "");
    s.trim().to_string()
}

fn collapse_whitespace(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_ws = false;
    for ch in s.trim().chars() {
        if ch.is_whitespace() {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            out.push(ch);
            prev_ws = false;
        }
    }
    out
}

fn strip_outer_matching_quotes(s: &str) -> &str {
    let t = s.trim();
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')))
    {
        t[1..t.len() - 1].trim()
    } else {
        t
    }
}

fn normalize_hle_text_canonical(raw: &str) -> String {
    let latex_norm = normalize_hle_latex(raw);
    let unquoted = strip_outer_matching_quotes(&latex_norm);
    let collapsed = collapse_whitespace(unquoted).to_lowercase();
    let trimmed = collapsed.trim_end_matches(|c: char| matches!(c, '.' | ';' | ':'));
    trimmed.trim().to_string()
}

/// Remove whitespace adjacent to punctuation/math operators so `1, 3` == `1,3` and `a + b` == `a+b`.
fn normalize_hle_compact_math(canonical: &str) -> String {
    let mut out = String::with_capacity(canonical.len());
    let chars: Vec<char> = canonical.chars().collect();
    let is_tight_op = |c: char| {
        matches!(
            c,
            '+' | '-' | '*' | '/' | '=' | '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | ':' | '^'
        )
    };
    for (i, &c) in chars.iter().enumerate() {
        if c.is_whitespace() {
            let prev_tight = i > 0 && is_tight_op(chars[i - 1]);
            let next_tight = i + 1 < chars.len() && is_tight_op(chars[i + 1]);
            if prev_tight || next_tight {
                continue;
            }
        }
        out.push(c);
    }
    out
}

/// Strip matching outer `(...)` if they wrap the entire expression.
fn strip_enclosing_parens(s: &str) -> &str {
    let mut cur = s.trim();
    while cur.len() >= 2 && cur.starts_with('(') && cur.ends_with(')') {
        let mut depth = 0usize;
        let mut wraps_all = true;
        for (i, b) in cur.bytes().enumerate() {
            match b {
                b'(' => depth += 1,
                b')' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 && i + 1 < cur.len() {
                        wraps_all = false;
                        break;
                    }
                }
                _ => {}
            }
        }
        if wraps_all {
            cur = cur[1..cur.len() - 1].trim();
        } else {
            break;
        }
    }
    cur
}

/// Check whether `s` (no sign) is a valid thousands-formatted integer (`1,234` or `12,345,678`).
fn strip_thousands_commas_if_valid(digits_and_commas: &str) -> Option<String> {
    if !digits_and_commas.contains(',') {
        return digits_and_commas
            .bytes()
            .all(|b| b.is_ascii_digit())
            .then(|| digits_and_commas.to_string());
    }
    let parts: Vec<&str> = digits_and_commas.split(',').collect();
    if parts.len() < 2 {
        return None;
    }
    if parts[0].is_empty() || parts[0].len() > 3 || !parts[0].bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    for p in &parts[1..] {
        if p.len() != 3 || !p.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
    }
    Some(parts.concat())
}

/// Parse an exact arbitrary-length pure integer (with optional sign and valid thousands commas).
/// Returns `(is_negative, canonical_digits_without_leading_zeros)`.
fn parse_pure_integer_canonical(raw: &str) -> Option<(bool, String)> {
    let s = strip_enclosing_parens(raw);
    if s.is_empty() {
        return None;
    }
    let (neg, body) = if let Some(rest) = s.strip_prefix('-') {
        (true, rest.trim())
    } else if let Some(rest) = s.strip_prefix('+') {
        (false, rest.trim())
    } else {
        (false, s)
    };
    if body.is_empty() {
        return None;
    }
    let digits = strip_thousands_commas_if_valid(body)?;
    let stripped = digits.trim_start_matches('0');
    if stripped.is_empty() {
        Some((false, "0".to_string()))
    } else {
        Some((neg, stripped.to_string()))
    }
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Parse an exact reduced rational `(num, den)` (`den > 0`) from an integer or `p/q` expression.
fn parse_pure_rational(raw: &str) -> Option<(i128, i128)> {
    let s = strip_enclosing_parens(raw);
    if let Some((neg, digits)) = parse_pure_integer_canonical(s) {
        let abs_v = digits.parse::<i128>().ok()?;
        let v = if neg { abs_v.checked_neg()? } else { abs_v };
        return Some((v, 1));
    }
    // Split on a single top-level '/'
    let mut depth = 0usize;
    let mut slash_pos: Option<usize> = None;
    for (i, b) in s.bytes().enumerate() {
        match b {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b'/' if depth == 0 => {
                if slash_pos.is_some() {
                    return None;
                }
                slash_pos = Some(i);
            }
            _ => {}
        }
    }
    let pos = slash_pos?;
    let lhs = s[..pos].trim();
    let rhs = s[pos + 1..].trim();
    let (n_neg, n_dig) = parse_pure_integer_canonical(lhs)?;
    let (d_neg, d_dig) = parse_pure_integer_canonical(rhs)?;
    let n_abs = n_dig.parse::<i128>().ok()?;
    let d_abs = d_dig.parse::<i128>().ok()?;
    if d_abs == 0 {
        return None;
    }
    let mut num = if n_neg { n_abs.checked_neg()? } else { n_abs };
    let mut den = if d_neg { d_abs.checked_neg()? } else { d_abs };
    if den < 0 {
        num = num.checked_neg()?;
        den = den.checked_neg()?;
    }
    let g = gcd_u128(num.unsigned_abs(), den.unsigned_abs()) as i128;
    Some((num / g, den / g))
}

#[derive(Debug, Clone, PartialEq)]
enum MathTok {
    Num(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LParen,
    RParen,
}

fn tokenize_hle_math(input: &str) -> Option<Vec<MathTok>> {
    // Strip valid thousands commas from standalone numeric spans first (never strip list commas).
    let trimmed = input.trim();
    let pre_cleaned = if trimmed.contains(',') {
        // Only allow thousands commas if entire input is a single formatted number (possibly decimal).
        let (sign, rest) = if let Some(r) = trimmed.strip_prefix('-') {
            ("-", r.trim())
        } else if let Some(r) = trimmed.strip_prefix('+') {
            ("", r.trim())
        } else {
            ("", trimmed)
        };
        let (int_part, frac_part) = match rest.split_once('.') {
            Some((a, b)) => (a, Some(b)),
            None => (rest, None),
        };
        let clean_int = strip_thousands_commas_if_valid(int_part)?;
        if let Some(fp) = frac_part {
            if !fp.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            format!("{sign}{clean_int}.{fp}")
        } else {
            format!("{sign}{clean_int}")
        }
    } else {
        trimmed.to_string()
    };

    let bytes = pre_cleaned.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b.is_ascii_digit() || (b == b'.' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit())
        {
            let start = i;
            let mut saw_dot = b == b'.';
            i += 1;
            while i < bytes.len() {
                if bytes[i].is_ascii_digit() {
                    i += 1;
                } else if bytes[i] == b'.' && !saw_dot {
                    saw_dot = true;
                    i += 1;
                } else {
                    break;
                }
            }
            // Optional scientific notation exponent e.g. 1.5e-4
            if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
                let mut exp_i = i + 1;
                if exp_i < bytes.len() && matches!(bytes[exp_i], b'+' | b'-') {
                    exp_i += 1;
                }
                if exp_i < bytes.len() && bytes[exp_i].is_ascii_digit() {
                    while exp_i < bytes.len() && bytes[exp_i].is_ascii_digit() {
                        exp_i += 1;
                    }
                    i = exp_i;
                }
            }
            let val: f64 = pre_cleaned[start..i].parse().ok()?;
            if !val.is_finite() {
                return None;
            }
            tokens.push(MathTok::Num(val));
            continue;
        }
        if b.is_ascii_alphabetic() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                i += 1;
            }
            tokens.push(MathTok::Ident(pre_cleaned[start..i].to_ascii_lowercase()));
            continue;
        }
        let tok = match b {
            b'+' => MathTok::Plus,
            b'-' => MathTok::Minus,
            b'*' => MathTok::Star,
            b'/' => MathTok::Slash,
            b'^' => MathTok::Caret,
            b'(' => MathTok::LParen,
            b')' => MathTok::RParen,
            _ => return None,
        };
        tokens.push(tok);
        i += 1;
    }
    if tokens.is_empty() {
        None
    } else {
        Some(tokens)
    }
}

struct MathParser<'a> {
    toks: &'a [MathTok],
    pos: usize,
    depth: usize,
}

impl<'a> MathParser<'a> {
    fn peek(&self) -> Option<&MathTok> {
        self.toks.get(self.pos)
    }

    fn parse_expr(&mut self) -> Option<f64> {
        if self.depth > 32 {
            return None;
        }
        self.depth += 1;
        let mut lhs = self.parse_term()?;
        while let Some(tok) = self.peek() {
            match tok {
                MathTok::Plus => {
                    self.pos += 1;
                    lhs += self.parse_term()?;
                }
                MathTok::Minus => {
                    self.pos += 1;
                    lhs -= self.parse_term()?;
                }
                _ => break,
            }
        }
        self.depth -= 1;
        lhs.is_finite().then_some(lhs)
    }

    fn parse_term(&mut self) -> Option<f64> {
        let mut lhs = self.parse_unary()?;
        loop {
            match self.peek() {
                Some(MathTok::Star) => {
                    self.pos += 1;
                    lhs *= self.parse_unary()?;
                }
                Some(MathTok::Slash) => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    if rhs == 0.0 {
                        return None;
                    }
                    lhs /= rhs;
                }
                // Safe implicit multiplication: `2pi`, `2sqrt(3)`, `2(3+4)`, `(1+2)(3+4)`
                Some(MathTok::LParen) | Some(MathTok::Ident(_)) => {
                    lhs *= self.parse_unary()?;
                }
                _ => break,
            }
        }
        lhs.is_finite().then_some(lhs)
    }

    fn parse_unary(&mut self) -> Option<f64> {
        match self.peek() {
            Some(MathTok::Plus) => {
                self.pos += 1;
                self.parse_unary()
            }
            Some(MathTok::Minus) => {
                self.pos += 1;
                Some(-self.parse_unary()?)
            }
            _ => self.parse_power(),
        }
    }

    fn parse_power(&mut self) -> Option<f64> {
        let base = self.parse_primary()?;
        if matches!(self.peek(), Some(MathTok::Caret)) {
            self.pos += 1;
            let exp = self.parse_unary()?;
            let val = base.powf(exp);
            return val.is_finite().then_some(val);
        }
        Some(base)
    }

    fn parse_primary(&mut self) -> Option<f64> {
        match self.peek()?.clone() {
            MathTok::Num(v) => {
                self.pos += 1;
                Some(v)
            }
            MathTok::LParen => {
                self.pos += 1;
                let v = self.parse_expr()?;
                if !matches!(self.peek(), Some(MathTok::RParen)) {
                    return None;
                }
                self.pos += 1;
                Some(v)
            }
            MathTok::Ident(name) => {
                self.pos += 1;
                match name.as_str() {
                    "pi" => Some(std::f64::consts::PI),
                    "e" => Some(std::f64::consts::E),
                    "sqrt" => {
                        if !matches!(self.peek(), Some(MathTok::LParen)) {
                            return None;
                        }
                        self.pos += 1;
                        let inner = self.parse_expr()?;
                        if !matches!(self.peek(), Some(MathTok::RParen)) || inner < 0.0 {
                            return None;
                        }
                        self.pos += 1;
                        Some(inner.sqrt())
                    }
                    "abs" => {
                        if !matches!(self.peek(), Some(MathTok::LParen)) {
                            return None;
                        }
                        self.pos += 1;
                        let inner = self.parse_expr()?;
                        if !matches!(self.peek(), Some(MathTok::RParen)) {
                            return None;
                        }
                        self.pos += 1;
                        Some(inner.abs())
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }
}

/// Evaluate a pure numeric/fraction/constant expression (e.g. `3/4`, `-0.08`, `sqrt(2)/2`, `117*pi`)
/// to a finite `f64`. Returns `None` if the string contains unknown variables or non-math text.
pub fn eval_hle_numeric(raw: &str) -> Option<f64> {
    let norm = normalize_hle_latex(raw);
    let toks = tokenize_hle_math(&norm)?;
    let mut parser = MathParser {
        toks: &toks,
        pos: 0,
        depth: 0,
    };
    let val = parser.parse_expr()?;
    if parser.pos == toks.len() && val.is_finite() {
        Some(val)
    } else {
        None
    }
}

/// Split `s` by `delim` only at nesting depth 0 with respect to `()`, `[]`, `{}`.
fn split_top_level(s: &str, delim: char) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth = depth.saturating_sub(1),
            c if c == delim && depth == 0 => {
                parts.push(s[start..idx].trim());
                start = idx + c.len_utf8();
            }
            _ => {}
        }
    }
    parts.push(s[start..].trim());
    parts
}

/// Unwrap matching outer delimiter pair (`{...}`, `[...]`, `(...)`) when they enclose the entire string.
fn strip_matching_outer_pair(s: &str, open: char, close: char) -> Option<&str> {
    let t = s.trim();
    if !t.starts_with(open) || !t.ends_with(close) || t.len() < 2 {
        return None;
    }
    let mut depth = 0usize;
    for (i, ch) in t.char_indices() {
        if ch == open {
            depth += 1;
        } else if ch == close {
            depth = depth.saturating_sub(1);
            if depth == 0 && i + ch.len_utf8() < t.len() {
                return None;
            }
        }
    }
    Some(t[open.len_utf8()..t.len() - close.len_utf8()].trim())
}

/// Exact bipartite matching for order-insensitive set comparison using the element grader.
fn match_unordered_elements(xs: &[&str], ys: &[&str], depth: usize) -> bool {
    if xs.len() != ys.len() || xs.is_empty() || xs.len() > 64 {
        return false;
    }
    let n = xs.len();
    let mut adj: Vec<Vec<usize>> = Vec::with_capacity(n);
    for &x in xs {
        let mut row = Vec::new();
        for (j, &y) in ys.iter().enumerate() {
            if grade_hle_exact_match_inner(x, y, depth + 1) {
                row.push(j);
            }
        }
        if row.is_empty() {
            return false;
        }
        adj.push(row);
    }

    fn dfs(
        u: usize,
        adj: &[Vec<usize>],
        visited: &mut [bool],
        match_y: &mut [Option<usize>],
    ) -> bool {
        for &v in &adj[u] {
            if visited[v] {
                continue;
            }
            visited[v] = true;
            if match_y[v].is_none() || dfs(match_y[v].unwrap(), adj, visited, match_y) {
                match_y[v] = Some(u);
                return true;
            }
        }
        false
    }

    let mut match_y: Vec<Option<usize>> = vec![None; n];
    for u in 0..n {
        let mut visited = vec![false; n];
        if !dfs(u, &adj, &mut visited, &mut match_y) {
            return false;
        }
    }
    true
}

/// Normalize an HLE multiple-choice letter (`A`..`Z`, covering A–J and K–L in HLE Diamond).
pub fn normalize_hle_mcq_letter(raw: &str) -> Option<char> {
    let norm = normalize_hle_latex(raw);
    let mut s = norm.trim();
    // Strip optional leading prefixes ("Option ", "Choice ", "Letter ", "Answer ")
    for prefix in [
        "option ", "Option ", "OPTION ", "choice ", "Choice ", "CHOICE ", "letter ", "Letter ",
        "LETTER ", "answer ", "Answer ", "ANSWER ",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim();
            break;
        }
    }
    // Handle parenthesized/bracketed leading option like `(G)`, `[C]`, `(B) (1,6)`
    if let Some(rest) = s.strip_prefix('(').or_else(|| s.strip_prefix('[')) {
        let close = if s.starts_with('(') { ')' } else { ']' };
        let mut chars = rest.chars();
        if let Some(first) = chars.next() {
            if first.is_ascii_alphabetic() && chars.next() == Some(close) {
                return Some(first.to_ascii_uppercase());
            }
        }
    }
    let cleaned = s.trim_matches(|c: char| matches!(c, '*' | '`' | '"' | '\'' | ' '));
    let mut chars = cleaned.chars();
    let first = chars.next()?;
    if !first.is_ascii_alphabetic() {
        return None;
    }
    match chars.next() {
        None => Some(first.to_ascii_uppercase()),
        // Accept `B.`, `B)`, `B:`, `B. text`, `B) text`, `B: text`, `B - text`
        Some(c) if matches!(c, '.' | ')' | ':' | ']') => Some(first.to_ascii_uppercase()),
        Some(' ') => {
            // Only accept `B - ...` or `B — ...` so prose like `A cat` is NOT misparsed as choice A.
            let rest = chars.as_str().trim_start();
            if rest.is_empty() || rest.starts_with('-') || rest.starts_with('—') {
                Some(first.to_ascii_uppercase())
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Deterministic pure-Rust grader for HLE Diamond `exactMatch` items.
fn grade_hle_exact_match_inner(pred: &str, gold: &str, depth: usize) -> bool {
    let p_trim = pred.trim();
    let g_trim = gold.trim();
    if p_trim.is_empty() || g_trim.is_empty() {
        return false;
    }

    // 1. Canonical text / LaTeX / compact math equality
    let p_norm = normalize_hle_text_canonical(p_trim);
    let g_norm = normalize_hle_text_canonical(g_trim);
    if !p_norm.is_empty() && p_norm == g_norm {
        return true;
    }
    let p_compact = normalize_hle_compact_math(&p_norm);
    let g_compact = normalize_hle_compact_math(&g_norm);
    if !p_compact.is_empty() && p_compact == g_compact {
        return true;
    }

    // 2. Exact arbitrary-precision pure integer check (never apply fuzzy float tolerance to two pure ints!)
    let p_latex = normalize_hle_latex(p_trim);
    let g_latex = normalize_hle_latex(g_trim);
    if let (Some(pi), Some(gi)) = (
        parse_pure_integer_canonical(&p_latex),
        parse_pure_integer_canonical(&g_latex),
    ) {
        return pi == gi;
    }

    // 3. Exact reduced rational check when both are exact integer/fraction ratios
    if (p_latex.contains('/') || g_latex.contains('/'))
        && parse_pure_rational(&p_latex).is_some()
        && parse_pure_rational(&g_latex).is_some()
    {
        return parse_pure_rational(&p_latex) == parse_pure_rational(&g_latex);
    }

    // 4. Numeric & constant expression evaluation with 1e-4 relative tolerance
    //    (strip matching trailing `%` only if both end with `%`)
    let (p_num_src, g_num_src) = if p_latex.ends_with('%') && g_latex.ends_with('%') {
        (
            p_latex.trim_end_matches('%').trim(),
            g_latex.trim_end_matches('%').trim(),
        )
    } else {
        (p_latex.as_str(), g_latex.as_str())
    };
    if let (Some(pv), Some(gv)) = (eval_hle_numeric(p_num_src), eval_hle_numeric(g_num_src)) {
        let diff = (pv - gv).abs();
        if gv == 0.0 || pv == 0.0 {
            return diff <= 1e-9;
        }
        let scale = pv.abs().max(gv.abs());
        return diff <= HLE_NUMERIC_REL_TOL * scale + 1e-12;
    }

    if depth >= 2 {
        return false;
    }

    // 5. List & set normalization (braced sets `{...}`, ordered lists `[...]` / `(...)`,
    //    bare comma-separated lists/sets, and semicolon-separated tuples)
    let p_brace = strip_matching_outer_pair(&p_latex, '{', '}');
    let g_brace = strip_matching_outer_pair(&g_latex, '{', '}');
    if p_brace.is_some() || g_brace.is_some() {
        let p_inner = p_brace.unwrap_or(p_latex.as_str());
        let g_inner = g_brace.unwrap_or(g_latex.as_str());
        let p_items = split_top_level(p_inner, ',');
        let g_items = split_top_level(g_inner, ',');
        if p_items.len() == g_items.len() && !p_items.is_empty() {
            if match_unordered_elements(&p_items, &g_items, depth) {
                return true;
            }
        }
    }

    // Ordered bracketed lists `[...]` or tuples `(...)`
    for (open, close) in [('[', ']'), ('(', ')')] {
        if let (Some(pi), Some(gi)) = (
            strip_matching_outer_pair(&p_latex, open, close),
            strip_matching_outer_pair(&g_latex, open, close),
        ) {
            let p_items = split_top_level(pi, ',');
            let g_items = split_top_level(gi, ',');
            if p_items.len() == g_items.len()
                && p_items.len() >= 2
                && p_items
                    .iter()
                    .zip(g_items.iter())
                    .all(|(&a, &b)| grade_hle_exact_match_inner(a, b, depth + 1))
            {
                return true;
            }
        }
    }

    // Bare comma-separated lists/sets (guard against single thousands-formatted integers)
    if parse_pure_integer_canonical(&p_latex).is_none()
        && parse_pure_integer_canonical(&g_latex).is_none()
    {
        let p_items = split_top_level(&p_latex, ',');
        let g_items = split_top_level(&g_latex, ',');
        if p_items.len() == g_items.len() && p_items.len() >= 2 {
            if p_items
                .iter()
                .zip(g_items.iter())
                .all(|(&a, &b)| grade_hle_exact_match_inner(a, b, depth + 1))
            {
                return true;
            }
            if match_unordered_elements(&p_items, &g_items, depth) {
                return true;
            }
        }
    }

    // Semicolon-separated structured answers (e.g. `2024; Sarah; $100`)
    let p_semi = split_top_level(&p_latex, ';');
    let g_semi = split_top_level(&g_latex, ';');
    if p_semi.len() == g_semi.len()
        && p_semi.len() >= 2
        && p_semi
            .iter()
            .zip(g_semi.iter())
            .all(|(&a, &b)| grade_hle_exact_match_inner(a, b, depth + 1))
    {
        return true;
    }

    false
}

/// Deterministic pure-Rust grader for HLE Diamond supporting both `multipleChoice` and `exactMatch`.
pub fn grade_hle_answer(pred: &str, gold: &str, is_multiple_choice: bool) -> bool {
    if is_multiple_choice {
        match (
            normalize_hle_mcq_letter(pred),
            normalize_hle_mcq_letter(gold),
        ) {
            (Some(p), Some(g)) => p == g,
            _ => false,
        }
    } else {
        grade_hle_exact_match_inner(pred, gold, 0)
    }
}

/// Equivalence-aware majority voting for HLE Diamond (`--majority-k`).
///
/// Groups votes that are equivalent under [`grade_hle_answer`] and returns the representative of
/// the highest-count cluster, breaking ties deterministically by earliest first-occurrence index.
pub fn majority_vote_hle(votes: &[Option<String>], is_multiple_choice: bool) -> Option<String> {
    let mut clusters: Vec<(usize, usize, &str)> = Vec::new();
    for (idx, v) in votes.iter().enumerate() {
        let Some(ans) = v.as_deref() else {
            continue;
        };
        if let Some(c) = clusters
            .iter_mut()
            .find(|(_, _, rep)| grade_hle_answer(ans, rep, is_multiple_choice))
        {
            c.1 += 1;
        } else {
            clusters.push((idx, 1, ans));
        }
    }
    clusters
        .into_iter()
        .max_by(|(a_first, a_cnt, a_str), (b_first, b_cnt, b_str)| {
            a_cnt
                .cmp(b_cnt)
                .then_with(|| b_first.cmp(a_first))
                .then_with(|| b_str.cmp(a_str))
        })
        .map(|(_, _, ans)| ans.to_string())
}

/// Find the last value following one of `field_names` (case-insensitive ASCII), tolerating
/// markdown formatting like `**Exact Answer:**`, `**Exact Answer**:`, or next-line payloads.
fn find_last_hle_field(
    text: &str,
    field_names: &[&str],
    stop_before_confidence: bool,
) -> Option<String> {
    let lower = text.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut best: Option<(usize, String)> = None;

    for name in field_names {
        let mut from = 0usize;
        while let Some(rel) = lower[from..].find(name) {
            let abs = from + rel;
            let prev_ok = abs == 0 || !bytes[abs - 1].is_ascii_alphanumeric();
            let mut idx = abs + name.len();
            from = idx;
            if !prev_ok {
                continue;
            }
            // Skip markdown bold/italic/backtick/spaces before ':'
            while idx < bytes.len() && matches!(bytes[idx], b' ' | b'\t' | b'*' | b'`' | b'_') {
                idx += 1;
            }
            if idx >= bytes.len() || !matches!(bytes[idx], b':' | b'=') {
                continue;
            }
            idx += 1;
            // Skip trailing markdown formatting & horizontal whitespace after ':'
            while idx < bytes.len() && matches!(bytes[idx], b' ' | b'\t' | b'*' | b'`' | b'_') {
                idx += 1;
            }
            if idx >= bytes.len() {
                continue;
            }
            // Read current line, or if empty before newline, read the next non-empty line.
            let raw_val = if matches!(bytes[idx], b'\n' | b'\r') {
                let rest = &text[idx..];
                let mut chosen = "";
                for line in rest.lines() {
                    let lt = line.trim();
                    if lt.is_empty() {
                        continue;
                    }
                    if stop_before_confidence
                        && lt
                            .trim_start_matches(|c: char| matches!(c, '*' | '`' | '_' | '#' | ' '))
                            .to_ascii_lowercase()
                            .starts_with("confidence")
                    {
                        break;
                    }
                    chosen = lt;
                    break;
                }
                chosen
            } else {
                let line_end = text[idx..]
                    .find('\n')
                    .map(|p| idx + p)
                    .unwrap_or(text.len());
                text[idx..line_end].trim()
            };

            let mut val = raw_val.trim();
            if stop_before_confidence {
                let v_lower = val.to_ascii_lowercase();
                if let Some(cpos) = v_lower.find("confidence") {
                    let after_c = &v_lower[cpos + "confidence".len()..];
                    let trimmed_c = after_c
                        .trim_start_matches(|c: char| matches!(c, ' ' | '\t' | '*' | '`' | '_'));
                    if trimmed_c.starts_with(':')
                        || trimmed_c.starts_with("score:")
                        || trimmed_c.starts_with("level:")
                    {
                        val = val[..cpos]
                            .trim()
                            .trim_end_matches(|c: char| matches!(c, '.' | ';' | '*' | '`' | ' '));
                    }
                }
            }

            // Strip outer markdown bold/backtick wrappers cleanly
            let mut cleaned = val.trim().to_string();
            for wrap in ["**", "__", "`"] {
                if cleaned.len() >= wrap.len() * 2
                    && cleaned.starts_with(wrap)
                    && cleaned.ends_with(wrap)
                {
                    cleaned = cleaned[wrap.len()..cleaned.len() - wrap.len()]
                        .trim()
                        .to_string();
                }
            }
            // Unwrap a single outer `\boxed{...}` (or `$\boxed{...}$`)
            let unboxed_probe = cleaned.trim_matches('$').trim();
            if unboxed_probe.starts_with("\\boxed{") && unboxed_probe.ends_with('}') {
                if find_matching_brace(unboxed_probe.as_bytes(), "\\boxed{".len() - 1)
                    == Some(unboxed_probe.len() - 1)
                {
                    cleaned = unboxed_probe["\\boxed{".len()..unboxed_probe.len() - 1]
                        .trim()
                        .to_string();
                }
            }

            if !cleaned.is_empty() && best.as_ref().is_none_or(|(p, _)| abs >= *p) {
                best = Some((abs, cleaned));
            }
        }
    }

    best.map(|(_, v)| v)
}

/// Extract calibrated confidence percentage (`0.0..=100.0`) from an HLE response (`Confidence: 85%`).
pub fn extract_hle_confidence(text: &str) -> Option<f64> {
    let stripped = strip_think_tags(text);
    let vis = if stripped.is_empty() {
        text.trim()
    } else {
        stripped.as_str()
    };
    let raw = find_last_hle_field(
        vis,
        &["confidence score", "confidence level", "confidence"],
        false,
    )?;
    let cleaned = normalize_hle_latex(&raw);
    let trimmed = cleaned.trim_start_matches(|c: char| {
        c.is_whitespace() || matches!(c, '~' | '≈' | '(' | '[' | '"' | '\'')
    });
    let bytes = trimmed.as_bytes();
    let mut i = 0usize;
    let mut saw_dot = false;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            i += 1;
        } else if bytes[i] == b'.'
            && !saw_dot
            && i + 1 < bytes.len()
            && bytes[i + 1].is_ascii_digit()
        {
            saw_dot = true;
            i += 1;
        } else {
            break;
        }
    }
    if i == 0 {
        return None;
    }
    let num_str = &trimmed[..i];
    let mut val = num_str.parse::<f64>().ok()?;
    let after = trimmed[i..].trim_start();
    let has_percent = after.starts_with('%') || after.to_ascii_lowercase().starts_with("percent");
    if !has_percent && num_str.contains('.') && (0.0..=1.0).contains(&val) {
        val *= 100.0;
    }
    if (0.0..=100.0).contains(&val) {
        Some((val * 100.0).round() / 100.0)
    } else {
        None
    }
}

fn is_confidence_line(line: &str) -> bool {
    line.trim()
        .trim_start_matches(|c: char| matches!(c, '*' | '`' | '_' | '#' | '-' | ' '))
        .to_ascii_lowercase()
        .starts_with("confidence")
}

/// Extract an HLE Diamond answer + optional confidence percentage from a model response.
///
/// Priority:
/// 1. Official `Exact Answer:` field
/// 2. Last balanced `\boxed{...}`
/// 3. Generic answer declaration (`Final Answer:`, `Answer:`, etc.)
/// 4. Suite-specific tail fallback (standalone letter line / `(X)` for MCQ; short last line for exactMatch)
pub fn extract_hle_answer(
    text: &str,
    is_multiple_choice: bool,
) -> (Option<String>, &'static str, String, Option<f64>) {
    let stripped = strip_think_tags(text);
    let vis = if stripped.is_empty() {
        text.trim()
    } else {
        stripped.as_str()
    };
    if vis.is_empty() {
        return (None, "empty", String::new(), None);
    }
    let confidence = extract_hle_confidence(vis);

    // 1. Official HLE `Exact Answer:` field
    if let Some(exact_val) = find_last_hle_field(vis, &["exact answer"], true) {
        if is_multiple_choice {
            if let Some(ch) = normalize_hle_mcq_letter(&exact_val) {
                return (Some(ch.to_string()), "exact_answer", exact_val, confidence);
            }
        } else {
            return (
                Some(exact_val.clone()),
                "exact_answer",
                exact_val,
                confidence,
            );
        }
    }

    // 2. Last balanced `\boxed{...}`
    let boxed = find_balanced_boxed(vis);
    for raw in boxed.iter().rev() {
        if is_multiple_choice {
            if let Some(ch) = normalize_hle_mcq_letter(raw) {
                return (Some(ch.to_string()), "boxed", raw.clone(), confidence);
            }
        } else if !raw.trim().is_empty() {
            return (
                Some(raw.trim().to_string()),
                "boxed",
                raw.clone(),
                confidence,
            );
        }
    }

    // 3. Generic answer declaration phrases
    if let Some(ans_val) = find_last_hle_field(
        vis,
        &[
            "final_answer",
            "final answer",
            "correct answer",
            "correct option",
            "correct choice",
            "answer",
        ],
        true,
    ) {
        if is_multiple_choice {
            if let Some(ch) = normalize_hle_mcq_letter(&ans_val) {
                return (Some(ch.to_string()), "answer_phrase", ans_val, confidence);
            }
        } else {
            return (Some(ans_val.clone()), "answer_phrase", ans_val, confidence);
        }
    }

    // 4. Tail fallback (skipping any trailing `Confidence:` line)
    if is_multiple_choice {
        for line in vis.lines().rev() {
            let t = line.trim();
            if t.is_empty() || is_confidence_line(t) {
                continue;
            }
            if let Some(ch) = normalize_hle_mcq_letter(t) {
                return (
                    Some(ch.to_string()),
                    "standalone_line",
                    t.to_string(),
                    confidence,
                );
            }
            break;
        }
        // Check parenthesized `(A)`..`(Z)` in tail (excluding confidence lines)
        let non_conf: String = vis
            .lines()
            .filter(|l| !is_confidence_line(l))
            .collect::<Vec<_>>()
            .join("\n");
        let tail = tail_chars(&non_conf, 200);
        let tb = tail.as_bytes();
        let mut last_paren: Option<char> = None;
        for i in 0..tb.len().saturating_sub(2) {
            if tb[i] == b'(' && tb[i + 2] == b')' && tb[i + 1].is_ascii_uppercase() {
                last_paren = Some(tb[i + 1] as char);
            }
        }
        if let Some(ch) = last_paren {
            return (
                Some(ch.to_string()),
                "paren_letter",
                format!("({ch})"),
                confidence,
            );
        }
    } else {
        for line in vis.lines().rev() {
            let t = line.trim();
            if t.is_empty() || is_confidence_line(t) {
                continue;
            }
            if t.chars().count() <= 80 && t.split_whitespace().count() <= 10 && !t.ends_with(':') {
                return (Some(t.to_string()), "tail_line", t.to_string(), confidence);
            }
            break;
        }
    }

    (None, "unparsed", String::new(), confidence)
}

// ---------------------------------------------------------------------------
// Blind Sandboxed Code-Verification & Adjudication (`--verify-code`)
// ---------------------------------------------------------------------------

/// Hard wall-clock timeout for each sandboxed Python verification script.
pub const VERIFY_CODE_TIMEOUT_SECS: u64 = 15;
/// Maximum characters retained from sandbox stdout or stderr.
pub const VERIFY_CODE_MAX_OUTPUT_CHARS: usize = 4096;
/// Maximum characters stored in JSONL `verify_code_stdout_preview`.
pub const VERIFY_CODE_PREVIEW_CHARS: usize = 512;
/// Maximum raw bytes read from each sandbox stream pipe to prevent OOM on runaway prints.
const VERIFY_CODE_MAX_PIPE_BYTES: usize = 32 * 1024;

/// Outcome of executing a model-generated verification script in the bounded sandbox.
#[derive(Debug, Clone, Default)]
pub struct CodeSandboxResult {
    pub exit_ok: bool,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub stdout: String,
    pub stderr: String,
    pub wall_ms: u64,
}

fn cap_output_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let suffix = "\n...[truncated]";
    let keep = max_chars.saturating_sub(suffix.len());
    let mut out: String = s.chars().take(keep).collect();
    out.push_str(suffix);
    out
}

/// Heuristic detecting quantitative / calculation GPQA science questions suitable for
/// blind Python verification (never touches gold answers).
pub fn is_gpqa_calculation_question(question: &str) -> bool {
    let lower = question.to_ascii_lowercase();
    let digit_count = question.bytes().filter(u8::is_ascii_digit).count();
    let has_math_syntax = question.contains("\\frac")
        || question.contains("\\sqrt")
        || question.contains("10^")
        || question.contains("e^")
        || question.contains(" = ")
        || question.contains("×")
        || question.contains("·");
    let has_calc_keyword = [
        "calculate",
        "compute",
        "determine the value",
        "find the",
        "how many",
        "what is the ratio",
        "what is the probability",
        "what is the energy",
        "what is the frequency",
        "what is the wavelength",
        "what is the velocity",
        "what is the mass",
        "what is the temperature",
        "what is the concentration",
        "what is the ph",
        "what is the distance",
        "what is the time",
        "what is the angle",
        "what is the volume",
        "what is the pressure",
        "what is the current",
        "what is the voltage",
        "what is the power",
        "what is the rate",
        "eigenvalue",
        "integral",
        "derivative",
        "molar",
        "gev",
        "mev",
        "kev",
        "ev",
    ]
    .iter()
    .any(|kw| lower.contains(kw));
    (digit_count >= 2 && (has_math_syntax || has_calc_keyword))
        || (has_math_syntax && has_calc_keyword)
}

/// Decide blindly whether to trigger sandboxed Python verification & adjudication.
///
/// Triggers iff `--verify-code` is enabled, not all branches errored, the suite/problem
/// is eligible (all AIME 2025 problems; calculation GPQA problems), AND either
/// `majority_k == 1` OR the branches did NOT unanimously agree on one parsed answer.
pub fn should_run_verify_code(
    verify_code: bool,
    suite: QaSuite,
    blind_question: &str,
    majority_k: usize,
    votes: &[Option<String>],
    all_errored: bool,
) -> bool {
    if !verify_code || all_errored {
        return false;
    }
    let suite_eligible = match suite {
        QaSuite::Aime2025 | QaSuite::HleDiamond => true,
        QaSuite::Gpqa => is_gpqa_calculation_question(blind_question),
    };
    if !suite_eligible {
        return false;
    }
    if majority_k <= 1 {
        return true;
    }
    // Check whether all `k` branches unanimously agreed on the same non-empty answer.
    let Some(first) = votes.first().and_then(Option::as_deref) else {
        return true;
    };
    let unanimous = votes.len() == majority_k && votes.iter().all(|v| v.as_deref() == Some(first));
    !unanimous
}

/// Extract a self-contained Python verification script from a model response.
///
/// Strips `<think>...</think>` first, prefers the last non-empty ```` ```python ```` or
/// ```` ```py ```` fenced block, and falls back to the last non-empty generic fenced block.
pub fn extract_verification_python(text: &str) -> Option<String> {
    let stripped = strip_think_tags(text);
    let target = if stripped.is_empty() {
        text.trim()
    } else {
        stripped.as_str()
    };
    if target.is_empty() {
        return None;
    }

    let mut python_blocks: Vec<String> = Vec::new();
    let mut generic_blocks: Vec<String> = Vec::new();
    let mut in_fence = false;
    let mut is_python_fence = false;
    let mut cur = String::new();

    for line in target.lines() {
        let trimmed = line.trim();
        if !in_fence {
            if let Some(rest) = trimmed.strip_prefix("```") {
                let lang = rest.trim().to_ascii_lowercase();
                let lang_tok = lang.split_whitespace().next().unwrap_or("");
                in_fence = true;
                is_python_fence = matches!(lang_tok, "python" | "python3" | "py");
                cur.clear();
            }
        } else if trimmed.starts_with("```") {
            let block = cur.trim().to_string();
            if !block.is_empty() {
                if is_python_fence {
                    python_blocks.push(block);
                } else {
                    generic_blocks.push(block);
                }
            }
            in_fence = false;
            is_python_fence = false;
            cur.clear();
        } else {
            cur.push_str(line);
            cur.push('\n');
        }
    }

    python_blocks.pop().or_else(|| generic_blocks.pop())
}

#[cfg(unix)]
fn killpg_terminate_and_reap(pgid: u32, grace_ms: u64) {
    let pgrp = pgid as libc::pid_t;
    if pgrp <= 0 {
        return;
    }
    unsafe {
        if libc::killpg(pgrp, 0) != 0 {
            return;
        }
        let _ = libc::killpg(pgrp, libc::SIGTERM);
    }
    let steps = (grace_ms / 20).max(1);
    for _ in 0..steps {
        std::thread::sleep(Duration::from_millis(20));
        let alive = unsafe { libc::killpg(pgrp, 0) == 0 };
        if !alive {
            return;
        }
    }
    unsafe {
        let _ = libc::killpg(pgrp, libc::SIGKILL);
    }
}

#[cfg(not(unix))]
fn killpg_terminate_and_reap(_pgid: u32, _grace_ms: u64) {}

#[cfg(unix)]
fn killpg_force(pgid: u32) {
    let pgrp = pgid as libc::pid_t;
    if pgrp > 0 {
        unsafe {
            let _ = libc::killpg(pgrp, libc::SIGKILL);
        }
    }
}

#[cfg(not(unix))]
fn killpg_force(_pgid: u32) {}

async fn read_pipe_bounded<R>(mut reader: R, max_bytes: usize) -> String
where
    R: tokio::io::AsyncRead + Unpin,
{
    let mut captured = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut truncated = false;
    loop {
        match reader.read(&mut chunk).await {
            Ok(0) => break,
            Ok(n) => {
                if captured.len() < max_bytes {
                    let take = (max_bytes - captured.len()).min(n);
                    captured.extend_from_slice(&chunk[..take]);
                    if take < n {
                        truncated = true;
                    }
                } else {
                    truncated = true;
                }
            }
            Err(_) => break,
        }
    }
    let mut text = String::from_utf8_lossy(&captured).to_string();
    if truncated && !text.ends_with("...[truncated]") {
        text.push_str("\n...[truncated]");
    }
    cap_output_chars(&text, VERIFY_CODE_MAX_OUTPUT_CHARS)
}

/// Execute a verification script inside a strict CPU/wall-time bounded sandbox:
/// isolated temporary directory, clean environment (zero secrets/API keys),
/// disabled proxy/network env, bounded stdout/stderr (`4096` chars), hard timeout,
/// and deterministic Unix process-group cleanup (`killpg`).
pub async fn execute_verification_python_sandbox(
    code: &str,
    timeout: Duration,
) -> CodeSandboxResult {
    let t0 = Instant::now();
    let tmp_dir = match tempfile::tempdir() {
        Ok(d) => d,
        Err(e) => {
            return CodeSandboxResult {
                stderr: format!("sandbox tempdir error: {e}"),
                wall_ms: t0.elapsed().as_millis() as u64,
                ..Default::default()
            };
        }
    };

    let script_path = tmp_dir.path().join("verify.py");
    if let Err(e) = std::fs::write(&script_path, code) {
        return CodeSandboxResult {
            stderr: format!("sandbox script write error: {e}"),
            wall_ms: t0.elapsed().as_millis() as u64,
            ..Default::default()
        };
    }

    let path_env =
        std::env::var("PATH").unwrap_or_else(|_| "/usr/local/bin:/usr/bin:/bin".to_string());

    let mut cmd = tokio::process::Command::new("python3");
    cmd.arg(&script_path)
        .current_dir(tmp_dir.path())
        .env_clear()
        .env("PATH", path_env)
        .env("HOME", tmp_dir.path())
        .env("TMPDIR", tmp_dir.path())
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("PYTHONUNBUFFERED", "1")
        .env("LC_ALL", "C.UTF-8")
        .env("LANG", "C.UTF-8")
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
        .env("MKL_NUM_THREADS", "1")
        .env("NO_PROXY", "*")
        .env("HTTP_PROXY", "http://127.0.0.1:0")
        .env("HTTPS_PROXY", "http://127.0.0.1:0")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    #[cfg(unix)]
    cmd.process_group(0);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return CodeSandboxResult {
                stderr: format!("sandbox python3 spawn error: {e}"),
                wall_ms: t0.elapsed().as_millis() as u64,
                ..Default::default()
            };
        }
    };

    let pgid = child.id();
    let stdout_task = child
        .stdout
        .take()
        .map(|s| tokio::spawn(read_pipe_bounded(s, VERIFY_CODE_MAX_PIPE_BYTES)));
    let stderr_task = child
        .stderr
        .take()
        .map(|s| tokio::spawn(read_pipe_bounded(s, VERIFY_CODE_MAX_PIPE_BYTES)));

    let (exit_ok, exit_code, timed_out) = match tokio::time::timeout(timeout, child.wait()).await {
        Ok(Ok(status)) => {
            if let Some(p) = pgid {
                killpg_force(p);
            }
            (status.success(), status.code(), false)
        }
        Ok(Err(e)) => {
            if let Some(p) = pgid {
                killpg_force(p);
            }
            return CodeSandboxResult {
                stderr: format!("sandbox wait error: {e}"),
                wall_ms: t0.elapsed().as_millis() as u64,
                ..Default::default()
            };
        }
        Err(_) => {
            if let Some(p) = pgid {
                let _ =
                    tokio::task::spawn_blocking(move || killpg_terminate_and_reap(p, 100)).await;
            }
            let _ = child.kill().await;
            let _ = child.wait().await;
            (false, None, true)
        }
    };

    let stdout = match stdout_task {
        Some(h) => tokio::time::timeout(Duration::from_secs(2), h)
            .await
            .ok()
            .and_then(Result::ok)
            .unwrap_or_default(),
        None => String::new(),
    };
    let mut stderr = match stderr_task {
        Some(h) => tokio::time::timeout(Duration::from_secs(2), h)
            .await
            .ok()
            .and_then(Result::ok)
            .unwrap_or_default(),
        None => String::new(),
    };
    if timed_out {
        if !stderr.is_empty() {
            stderr.push('\n');
        }
        stderr.push_str(&format!(
            "sandbox_timeout({:.1}s): killed process group",
            timeout.as_secs_f64()
        ));
        stderr = cap_output_chars(&stderr, VERIFY_CODE_MAX_OUTPUT_CHARS);
    }

    CodeSandboxResult {
        exit_ok,
        exit_code,
        timed_out,
        stdout,
        stderr,
        wall_ms: t0.elapsed().as_millis() as u64,
    }
}

fn collect_unique_candidates(votes: &[Option<String>]) -> Vec<String> {
    let mut out = Vec::new();
    for v in votes.iter().flatten() {
        if !out.contains(v) {
            out.push(v.clone());
        }
    }
    out
}

fn build_verify_code_script_messages(
    suite: QaSuite,
    blind_question: &str,
    candidates: &[String],
) -> Vec<ChatMessage> {
    let cand_list = if candidates.is_empty() {
        "(none parsed)".to_string()
    } else {
        format!("[{}]", candidates.join(", "))
    };
    match suite {
        QaSuite::Aime2025 => vec![
            ChatMessage::system(
                "You are an International Mathematical Olympiad gold medalist and computational \
                 mathematics specialist. Write a clean, self-contained Python 3 verification script \
                 (using standard library math/fractions/itertools/decimal, or sympy/numpy if installed) \
                 to independently solve and verify the problem. Never assume prior candidate answers \
                 are right; independently verify equations, small cases, and exact integer results.",
            ),
            ChatMessage::user(format!(
                "Problem:\n{blind_question}\n\n\
                 Candidate answer(s) from prior reasoning branch(es): {cand_list}\n\n\
                 Write a self-contained Python 3 verification script inside a single ```python ... ``` \
                 code block that:\n\
                 1. Independently checks the problem's equations, constraints, and small cases.\n\
                 2. Uses exact arithmetic (int, Fraction, Decimal, or sympy) where possible to avoid rounding errors.\n\
                 3. Tests the candidate answer(s) {cand_list} and independently computes the verified integer answer (0..999).\n\
                 4. Finishes in well under 10 seconds and prints the verified integer answer clearly (e.g. `VERIFIED_ANSWER: <int>`)."
            )),
        ],
        QaSuite::Gpqa => vec![
            ChatMessage::system(
                "You are a PhD-level computational scientist specializing in physics, chemistry, and \
                 molecular biology. Write a clean, self-contained Python 3 verification script \
                 (using math/fractions/decimal/cmath, or numpy/scipy/sympy if installed) to independently \
                 compute and check the quantitative calculations in the problem.",
            ),
            ChatMessage::user(format!(
                "Problem:\n{blind_question}\n\n\
                 Candidate choice(s) from prior reasoning branch(es): {cand_list}\n\n\
                 Write a self-contained Python 3 verification script inside a single ```python ... ``` \
                 code block that independently computes the relevant quantities, compares them with \
                 choices (A), (B), (C), (D), finishes in well under 10 seconds, and prints the verified \
                 choice clearly (e.g. `VERIFIED_CHOICE: <A|B|C|D>`)."
            )),
        ],
        QaSuite::HleDiamond => vec![
            ChatMessage::system(
                "You are a world-class computational research scientist and mathematician. \
                 Write a concise, self-contained Python 3 verification script (using standard library \
                 math/fractions/decimal/itertools/collections, or sympy/numpy if installed) to \
                 independently compute, simulate, or verify the problem's equations, combinatorics, \
                 logic, or quantitative constraints. Never assume prior candidate answers are right. \
                 If the problem is purely factual/conceptual and cannot be verified computationally, \
                 reply with NO_CODE_NEEDED.",
            ),
            ChatMessage::user(format!(
                "Problem:\n{blind_question}\n\n\
                 Candidate answer(s) from prior reasoning branch(es): {cand_list}\n\n\
                 Write a concise, self-contained Python 3 verification script inside a single ```python ... ``` \
                 code block that independently solves or checks the problem, tests candidate(s) {cand_list}, \
                 finishes in well under 10 seconds, and prints the verified answer clearly \
                 (e.g. `VERIFIED_ANSWER: <answer>`). If code verification does not apply, reply `NO_CODE_NEEDED`."
            )),
        ],
    }
}

fn build_verify_code_adjudication_messages(
    suite: QaSuite,
    answer_type: Option<&str>,
    blind_question: &str,
    candidates: &[String],
    script: &str,
    sandbox: &CodeSandboxResult,
) -> Vec<ChatMessage> {
    let cand_list = if candidates.is_empty() {
        "(none parsed)".to_string()
    } else {
        format!("[{}]", candidates.join(", "))
    };
    let status_str = if sandbox.timed_out {
        "timed_out".to_string()
    } else if sandbox.exit_ok {
        "exit_code=0 (ok)".to_string()
    } else {
        format!("exit_code={:?} (failed)", sandbox.exit_code)
    };
    let stdout_disp = if sandbox.stdout.trim().is_empty() {
        "(empty)".to_string()
    } else {
        cap_output_chars(sandbox.stdout.trim(), VERIFY_CODE_MAX_OUTPUT_CHARS)
    };
    let stderr_disp = if sandbox.stderr.trim().is_empty() {
        "(empty)".to_string()
    } else {
        cap_output_chars(sandbox.stderr.trim(), VERIFY_CODE_MAX_OUTPUT_CHARS)
    };
    let sys_prompt = match suite {
        QaSuite::Aime2025 => AIME2025_SYSTEM_PROMPT,
        QaSuite::Gpqa => GPQA_SYSTEM_PROMPT,
        QaSuite::HleDiamond => HLE_DIAMOND_SYSTEM_PROMPT,
    };
    let format_reminder = match suite {
        QaSuite::Aime2025 => "Put ONLY the single verified integer in [0, 999] inside \\boxed{} at the end.",
        QaSuite::Gpqa => "Put ONLY the single verified choice letter inside \\boxed{A}, \\boxed{B}, \\boxed{C}, or \\boxed{D} at the end.",
        QaSuite::HleDiamond => {
            if is_hle_multiple_choice(answer_type) {
                "End with:\nExplanation: <concise justification>\nExact Answer: <single uppercase choice letter>\nConfidence: <0-100>%"
            } else {
                "End with:\nExplanation: <concise justification>\nExact Answer: <succinct exact final answer>\nConfidence: <0-100>%"
            }
        }
    };
    vec![
        ChatMessage::system(sys_prompt),
        ChatMessage::user(format!(
            "Problem:\n{blind_question}\n\n\
             Prior reasoning branch candidate answer(s): {cand_list}\n\n\
             An independent Python verification script was executed in a sandbox:\n\
             ```python\n{script}\n```\n\n\
             Sandbox status: {status_str}\n\
             Stdout:\n```\n{stdout_disp}\n```\n\
             Stderr:\n```\n{stderr_disp}\n```\n\n\
             Audit both the problem statement and the verification script + sandbox output carefully. \
             Determine the single true final answer. {format_reminder}"
        )),
    ]
}

struct VerifyCodeOutcome {
    ran: bool,
    exit_ok: bool,
    stdout_preview: Option<String>,
    pred: Option<String>,
    confidence: Option<f64>,
    method: String,
    raw: String,
    prompt_tokens: u64,
    completion_tokens: u64,
    reasoning_tokens: u64,
    api_calls: usize,
    truncated: bool,
    finish_reason: Option<String>,
    content_tail: Option<String>,
}

/// Run strictly blind code verification + adjudication (ZERO access to gold answer).
#[allow(clippy::too_many_arguments)]
async fn run_blind_code_verification(
    client: &reqwest::Client,
    url: &str,
    args: &QaBenchArgs,
    answer_type: Option<&str>,
    blind_question: &str,
    votes: &[Option<String>],
    max_tokens: u32,
    timeout: Duration,
) -> VerifyCodeOutcome {
    let mut res = VerifyCodeOutcome {
        ran: false,
        exit_ok: false,
        stdout_preview: None,
        pred: None,
        confidence: None,
        method: String::new(),
        raw: String::new(),
        prompt_tokens: 0,
        completion_tokens: 0,
        reasoning_tokens: 0,
        api_calls: 0,
        truncated: false,
        finish_reason: None,
        content_tail: None,
    };

    let candidates = collect_unique_candidates(votes);

    // 1. Ask model (same effort/passes) for a self-contained Python verification script.
    let script_params = ChatRequestParams {
        model: args.model.clone(),
        messages: build_verify_code_script_messages(args.suite, blind_question, &candidates),
        max_tokens,
        temperature: args.temperature,
        top_p: args.top_p,
        effort: Some(args.effort.clone()),
        passes: (args.passes > 1).then_some(args.passes),
        seed: Some(args.seed.saturating_add(1_000)),
        enable_thinking: true,
        tools: None,
        timeout,
    };
    let (script_out, script_attempts) =
        call_chat_with_retries(client, url, &args.api_key, &script_params, args.max_retries).await;
    res.api_calls += script_attempts;
    res.prompt_tokens = res.prompt_tokens.saturating_add(script_out.prompt_tokens);
    res.completion_tokens = res
        .completion_tokens
        .saturating_add(script_out.completion_tokens);
    res.reasoning_tokens = res
        .reasoning_tokens
        .saturating_add(script_out.reasoning_tokens);
    res.truncated |= script_out.is_truncated();

    if script_out.error.is_some() {
        return res;
    }

    let script = extract_verification_python(&script_out.content)
        .or_else(|| extract_verification_python(&script_out.reasoning));
    let Some(script) = script else {
        return res;
    };

    // 2. Execute script in strict 15s isolated sandbox with process-group cleanup (killpg).
    let sandbox =
        execute_verification_python_sandbox(&script, Duration::from_secs(VERIFY_CODE_TIMEOUT_SECS))
            .await;
    res.ran = true;
    res.exit_ok = sandbox.exit_ok;
    let preview_src = if !sandbox.stdout.trim().is_empty() {
        Some(sandbox.stdout.trim().to_string())
    } else if !sandbox.stderr.trim().is_empty() {
        Some(format!("[stderr] {}", sandbox.stderr.trim()))
    } else if sandbox.timed_out {
        Some("[timeout]".to_string())
    } else {
        None
    };
    res.stdout_preview = preview_src.map(|s| cap_output_chars(&s, VERIFY_CODE_PREVIEW_CHARS));

    // 3. Feed exact script + stdout/stderr to a clean final adjudication turn.
    let adj_params = ChatRequestParams {
        model: args.model.clone(),
        messages: build_verify_code_adjudication_messages(
            args.suite,
            answer_type,
            blind_question,
            &candidates,
            &script,
            &sandbox,
        ),
        max_tokens,
        temperature: args.temperature,
        top_p: args.top_p,
        effort: Some(args.effort.clone()),
        passes: (args.passes > 1).then_some(args.passes),
        seed: Some(args.seed.saturating_add(2_000)),
        enable_thinking: true,
        tools: None,
        timeout,
    };
    let (adj_out, adj_attempts) =
        call_chat_with_retries(client, url, &args.api_key, &adj_params, args.max_retries).await;
    res.api_calls += adj_attempts;
    res.prompt_tokens = res.prompt_tokens.saturating_add(adj_out.prompt_tokens);
    res.completion_tokens = res
        .completion_tokens
        .saturating_add(adj_out.completion_tokens);
    res.reasoning_tokens = res
        .reasoning_tokens
        .saturating_add(adj_out.reasoning_tokens);
    res.truncated |= adj_out.is_truncated();
    if !adj_out.finish_reason.is_empty() {
        res.finish_reason = Some(adj_out.finish_reason.clone());
    }
    if !adj_out.content.is_empty() {
        res.content_tail = Some(tail_chars(&adj_out.content, 360).to_string());
    }

    if adj_out.error.is_some() {
        return res;
    }

    let (pred_opt, method, raw_ext, conf_opt) = match args.suite {
        QaSuite::Aime2025 => {
            let (p, m, r) = extract_aime_int(&adj_out.content);
            if let Some(v) = p {
                (Some(v.to_string()), m.to_string(), r, None)
            } else if !adj_out.reasoning.is_empty() {
                let (p2, m2, r2) = extract_aime_int(&adj_out.reasoning);
                (
                    p2.map(|v| v.to_string()),
                    format!("reasoning_{m2}"),
                    r2,
                    None,
                )
            } else {
                (None, m.to_string(), r, None)
            }
        }
        QaSuite::Gpqa => {
            let (p, m, r) = extract_gpqa_letter(&adj_out.content);
            if let Some(ch) = p {
                (Some(ch.to_string()), m.to_string(), r, None)
            } else if !adj_out.reasoning.is_empty() {
                let (p2, m2, r2) = extract_gpqa_letter(&adj_out.reasoning);
                (
                    p2.map(|c| c.to_string()),
                    format!("reasoning_{m2}"),
                    r2,
                    None,
                )
            } else {
                (None, m.to_string(), r, None)
            }
        }
        QaSuite::HleDiamond => {
            let is_mc = is_hle_multiple_choice(answer_type);
            let (p, m, r, c) = extract_hle_answer(&adj_out.content, is_mc);
            if p.is_some() {
                (p, m.to_string(), r, c)
            } else if !adj_out.reasoning.is_empty() {
                let (p2, m2, r2, c2) = extract_hle_answer(&adj_out.reasoning, is_mc);
                (p2, format!("reasoning_{m2}"), r2, c.or(c2))
            } else {
                (None, m.to_string(), r, c)
            }
        }
    };
    res.pred = pred_opt;
    res.confidence = conf_opt;
    res.method = method;
    res.raw = raw_ext;
    res
}

// ---------------------------------------------------------------------------
// Resume Loader & Summary Aggregator
// ---------------------------------------------------------------------------

/// Load previously completed QA records from `--resume-jsonl` (skipping error rows so they retry).
pub fn load_resumed_qa_records(path: &Path) -> Result<(Vec<QaBenchRecord>, HashSet<String>)> {
    if !path.is_file() {
        return Ok((Vec::new(), HashSet::new()));
    }
    let body = std::fs::read_to_string(path)
        .with_context(|| format!("reading resume JSONL {}", path.display()))?;
    let mut records = Vec::new();
    let mut seen = HashSet::new();
    for line in body.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(rec) = serde_json::from_str::<QaBenchRecord>(trimmed) else {
            continue;
        };
        let cid = rec.canonical_id();
        if cid.is_empty() || rec.error.is_some() {
            continue;
        }
        if seen.insert(cid) {
            records.push(rec);
        }
    }
    Ok((records, seen))
}

#[allow(clippy::too_many_arguments)]
pub fn summarize_qa_records(
    records: &[QaBenchRecord],
    suite: QaSuite,
    dataset_path: &Path,
    dataset_sha256: String,
    model: &str,
    base_url: &str,
    effort: &str,
    max_tokens: u32,
    temperature: f64,
    top_p: f64,
    passes: usize,
    majority_k: usize,
    shuffle_choices: bool,
    verify_code: bool,
    dry_run: bool,
    resumed_questions: usize,
    newly_evaluated: usize,
    baseline_comparison: Option<PairedComparison>,
    results_jsonl_sha256: Option<String>,
) -> Result<QaBenchSummary> {
    let total = records.len();
    let passed = records.iter().filter(|r| r.passed).count();
    let error_count = records.iter().filter(|r| r.error.is_some()).count();
    let unparsed_count = records
        .iter()
        .filter(|r| !r.dry_run && r.error.is_none() && r.pred.is_none())
        .count();
    let truncated_count = records.iter().filter(|r| r.truncated).count();
    let verify_code_ran_count = records.iter().filter(|r| r.verify_code_ran).count();
    let verify_code_flipped_count = records.iter().filter(|r| r.verify_code_flipped).count();

    let mut groups: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut pt = 0u64;
    let mut ct = 0u64;
    let mut rt = 0u64;
    let mut tt = 0u64;
    let mut calls = 0usize;
    let mut wall_ms = 0u64;

    for r in records {
        let e = groups.entry(r.group.clone()).or_insert((0, 0));
        e.1 += 1;
        if r.passed {
            e.0 += 1;
        }
        pt = pt.saturating_add(r.prompt_tokens);
        ct = ct.saturating_add(r.completion_tokens);
        rt = rt.saturating_add(r.reasoning_tokens);
        tt = tt.saturating_add(r.total_tokens);
        calls = calls.saturating_add(r.api_calls);
        wall_ms = wall_ms.saturating_add(r.wall_ms);
    }

    let by_group: Vec<QaGroupSummary> = groups
        .into_iter()
        .map(|(group, (gp, gt))| QaGroupSummary {
            group,
            passed: gp,
            total: gt,
            accuracy_pct: if gt > 0 {
                (100.0 * gp as f64 / gt as f64 * 100.0).round() / 100.0
            } else {
                0.0
            },
            wilson_95: wilson_ci(gp, gt, Z_95),
        })
        .collect();

    let accuracy_pct = if total > 0 {
        (100.0 * passed as f64 / total as f64 * 100.0).round() / 100.0
    } else {
        0.0
    };

    let mut summary = QaBenchSummary {
        schema: "hanzo.gen.bench.qa.v1".to_string(),
        suite: suite.as_str().to_string(),
        dataset_path: dataset_path.display().to_string(),
        dataset_sha256,
        model: model.to_string(),
        base_url: base_url.to_string(),
        effort: effort.to_string(),
        max_tokens,
        temperature,
        top_p,
        passes,
        majority_k,
        shuffle_choices,
        verify_code,
        dry_run,
        total_questions: total,
        resumed_questions,
        newly_evaluated,
        passed,
        accuracy_pct,
        error_count,
        unparsed_count,
        truncated_count,
        verify_code_ran_count,
        verify_code_flipped_count,
        overall_wilson_95: wilson_ci(passed, total, Z_95),
        by_group,
        prompt_tokens: pt,
        completion_tokens: ct,
        reasoning_tokens: rt,
        total_tokens: tt,
        total_api_calls: calls,
        total_wall_ms: wall_ms,
        baseline_comparison,
        results_jsonl_sha256,
        summary_sha256: String::new(),
    };
    let canonical = serde_json::to_vec(&summary)?;
    summary.summary_sha256 = sha256_hex(&canonical);
    Ok(summary)
}

// ---------------------------------------------------------------------------
// Per-Item Evaluation & CLI Entrypoint
// ---------------------------------------------------------------------------

async fn evaluate_qa_item(
    client: Option<Arc<reqwest::Client>>,
    url: String,
    args: Arc<QaBenchArgs>,
    item: QaDatasetItem,
    max_tokens: u32,
) -> QaBenchRecord {
    let k = args.majority_k.max(1);
    let t0 = Instant::now();

    let is_hle_mc = is_hle_multiple_choice(item.answer_type.as_deref());
    let (sys_prompt, user_prompt, presented_gold, permutation) = match args.suite {
        QaSuite::Aime2025 => (
            AIME2025_SYSTEM_PROMPT.to_string(),
            format!(
                "{}\n\nRemember: end with \\boxed{{N}} where N is an integer in [0, 999].",
                item.question
            ),
            item.gold.clone(),
            None,
        ),
        QaSuite::Gpqa => {
            let prep = prepare_gpqa_prompt(&item, args.shuffle_choices, args.seed);
            (
                GPQA_SYSTEM_PROMPT.to_string(),
                prep.rendered_question,
                prep.presented_gold,
                Some(prep.permutation),
            )
        }
        QaSuite::HleDiamond => {
            let (sys, usr) = prepare_hle_prompt(&item);
            (sys, usr, item.gold.clone(), None)
        }
    };

    if args.dry_run {
        return QaBenchRecord {
            id: item.id.clone(),
            task_id: item.id.clone(),
            suite: args.suite.as_str().to_string(),
            group: item.group.clone(),
            answer_type: item.answer_type.clone(),
            gold: item.gold.clone(),
            presented_gold: Some(presented_gold),
            pred: None,
            confidence: None,
            passed: false,
            score: 0.0,
            extract_method: "dry_run".to_string(),
            raw_extracted: format!("prompt_chars={}", user_prompt.len()),
            majority_k: k,
            votes: Vec::new(),
            choice_permutation: permutation,
            finish_reason: "dry_run".to_string(),
            truncated: false,
            branch_truncated: Vec::new(),
            verify_code_ran: false,
            verify_code_exit_ok: false,
            verify_code_stdout_preview: None,
            verify_code_flipped: false,
            prompt_tokens: 0,
            completion_tokens: 0,
            reasoning_tokens: 0,
            total_tokens: 0,
            api_calls: 0,
            wall_ms: t0.elapsed().as_millis() as u64,
            ttft_ms: None,
            dry_run: true,
            content_tail: None,
            error: None,
        };
    }

    let client = client.expect("HTTP client must be initialized when dry_run=false");
    let timeout = Duration::from_secs(args.timeout_secs.max(10));

    let mut votes: Vec<Option<String>> = Vec::with_capacity(k);
    let mut confidences: Vec<Option<f64>> = Vec::with_capacity(k);
    let mut methods: Vec<String> = Vec::with_capacity(k);
    let mut raws: Vec<String> = Vec::with_capacity(k);
    let mut branch_truncated: Vec<bool> = Vec::with_capacity(k);
    let mut any_truncated = false;
    let mut pt = 0u64;
    let mut ct = 0u64;
    let mut rt = 0u64;
    let mut api_calls = 0usize;
    let mut last_finish = String::new();
    let mut first_ttft: Option<f64> = None;
    let mut last_tail: Option<String> = None;
    let mut last_err: Option<String> = None;

    for sample_idx in 0..k {
        let params = ChatRequestParams {
            model: args.model.clone(),
            messages: vec![
                ChatMessage::system(sys_prompt.clone()),
                ChatMessage::user(user_prompt.clone()),
            ],
            max_tokens,
            temperature: args.temperature,
            top_p: args.top_p,
            effort: Some(args.effort.clone()),
            passes: (args.passes > 1).then_some(args.passes),
            seed: Some(args.seed.saturating_add(sample_idx as u64)),
            enable_thinking: true,
            tools: None,
            timeout,
        };

        let (out, attempts) =
            call_chat_with_retries(&client, &url, &args.api_key, &params, args.max_retries).await;
        api_calls += attempts;
        pt = pt.saturating_add(out.prompt_tokens);
        ct = ct.saturating_add(out.completion_tokens);
        rt = rt.saturating_add(out.reasoning_tokens);
        last_finish = out.finish_reason.clone();
        let is_trunc = out.is_truncated();
        branch_truncated.push(is_trunc);
        any_truncated |= is_trunc;
        if first_ttft.is_none() {
            first_ttft = out.ttft_ms;
        }
        if !out.content.is_empty() {
            last_tail = Some(tail_chars(&out.content, 360).to_string());
        }
        if out.error.is_some() {
            last_err = out.error.clone();
            votes.push(None);
            confidences.push(None);
            methods.push("error".to_string());
            raws.push(String::new());
            continue;
        }

        let (pred_opt, method, raw_ext, conf_opt) = match args.suite {
            QaSuite::Aime2025 => {
                let (p, m, r) = extract_aime_int(&out.content);
                if let Some(v) = p {
                    (Some(v.to_string()), m.to_string(), r, None)
                } else if !out.reasoning.is_empty() {
                    let (p2, m2, r2) = extract_aime_int(&out.reasoning);
                    (
                        p2.map(|v| v.to_string()),
                        format!("reasoning_{m2}"),
                        r2,
                        None,
                    )
                } else {
                    (None, m.to_string(), r, None)
                }
            }
            QaSuite::Gpqa => {
                let (p, m, r) = extract_gpqa_letter(&out.content);
                if let Some(ch) = p {
                    (Some(ch.to_string()), m.to_string(), r, None)
                } else if !out.reasoning.is_empty() {
                    let (p2, m2, r2) = extract_gpqa_letter(&out.reasoning);
                    (
                        p2.map(|c| c.to_string()),
                        format!("reasoning_{m2}"),
                        r2,
                        None,
                    )
                } else {
                    (None, m.to_string(), r, None)
                }
            }
            QaSuite::HleDiamond => {
                let (p, m, r, c) = extract_hle_answer(&out.content, is_hle_mc);
                if p.is_some() {
                    (p, m.to_string(), r, c)
                } else if !out.reasoning.is_empty() {
                    let (p2, m2, r2, c2) = extract_hle_answer(&out.reasoning, is_hle_mc);
                    (p2, format!("reasoning_{m2}"), r2, c.or(c2))
                } else {
                    (None, m.to_string(), r, c)
                }
            }
        };
        votes.push(pred_opt);
        confidences.push(conf_opt);
        methods.push(method);
        raws.push(raw_ext);
    }

    let pre_verify_pred = if k == 1 {
        votes.first().cloned().flatten()
    } else if args.suite == QaSuite::HleDiamond {
        majority_vote_hle(&votes, is_hle_mc)
    } else {
        majority_vote(&votes)
    };
    let winning_idx = pre_verify_pred
        .as_deref()
        .and_then(|fp| votes.iter().position(|v| v.as_deref() == Some(fp)))
        .unwrap_or(0);
    let mut final_pred = pre_verify_pred.clone();
    let mut final_confidence = confidences.get(winning_idx).copied().flatten();
    let mut extract_method = if k > 1 {
        format!(
            "majority_{k}({})",
            methods
                .get(winning_idx)
                .map(String::as_str)
                .unwrap_or("unparsed")
        )
    } else {
        methods
            .first()
            .cloned()
            .unwrap_or_else(|| "unparsed".to_string())
    };
    let mut raw_extracted = raws.get(winning_idx).cloned().unwrap_or_default();

    let all_errored = votes.iter().all(Option::is_none) && last_err.is_some();

    let mut verify_code_ran = false;
    let mut verify_code_exit_ok = false;
    let mut verify_code_stdout_preview: Option<String> = None;
    let mut verify_code_flipped = false;

    let votes_for_verify: Vec<Option<String>> = if args.suite == QaSuite::HleDiamond && k > 1 {
        // Canonicalize mutually equivalent HLE branches to the same representative so unanimous
        // equivalence (e.g. `\frac{3}{4}` and `0.75`) cleanly skips redundant code verification.
        let mut reps: Vec<String> = Vec::new();
        votes
            .iter()
            .map(|v| {
                let ans = v.as_deref()?;
                if let Some(existing) = reps.iter().find(|r| grade_hle_answer(ans, r, is_hle_mc)) {
                    Some(existing.clone())
                } else {
                    reps.push(ans.to_string());
                    Some(ans.to_string())
                }
            })
            .collect()
    } else {
        votes.clone()
    };

    if should_run_verify_code(
        args.verify_code,
        args.suite,
        &user_prompt,
        k,
        &votes_for_verify,
        all_errored,
    ) {
        let vc = run_blind_code_verification(
            &client,
            &url,
            &args,
            item.answer_type.as_deref(),
            &user_prompt,
            &votes,
            max_tokens,
            timeout,
        )
        .await;
        api_calls += vc.api_calls;
        pt = pt.saturating_add(vc.prompt_tokens);
        ct = ct.saturating_add(vc.completion_tokens);
        rt = rt.saturating_add(vc.reasoning_tokens);
        any_truncated |= vc.truncated;
        verify_code_ran = vc.ran;
        verify_code_exit_ok = vc.exit_ok;
        verify_code_stdout_preview = vc.stdout_preview;
        if let Some(fr) = vc.finish_reason {
            last_finish = fr;
        }
        if let Some(tail) = vc.content_tail {
            last_tail = Some(tail);
        }
        if let Some(adj_pred) = vc.pred {
            verify_code_flipped = match (args.suite, pre_verify_pred.as_deref()) {
                (QaSuite::HleDiamond, Some(prev)) => !grade_hle_answer(prev, &adj_pred, is_hle_mc),
                (_, prev) => prev != Some(adj_pred.as_str()),
            };
            final_pred = Some(adj_pred);
            if vc.confidence.is_some() {
                final_confidence = vc.confidence;
            }
            extract_method = format!("verify_code({})", vc.method);
            raw_extracted = vc.raw;
        }
    }

    let passed = !all_errored
        && match args.suite {
            QaSuite::Aime2025 | QaSuite::Gpqa => {
                final_pred.as_deref() == Some(presented_gold.as_str())
            }
            QaSuite::HleDiamond => final_pred
                .as_deref()
                .is_some_and(|p| grade_hle_answer(p, &presented_gold, is_hle_mc)),
        };

    QaBenchRecord {
        id: item.id.clone(),
        task_id: item.id.clone(),
        suite: args.suite.as_str().to_string(),
        group: item.group.clone(),
        answer_type: item.answer_type.clone(),
        gold: item.gold.clone(),
        presented_gold: Some(presented_gold),
        pred: final_pred,
        confidence: final_confidence,
        passed,
        score: if passed { 1.0 } else { 0.0 },
        extract_method,
        raw_extracted,
        majority_k: k,
        votes,
        choice_permutation: permutation,
        finish_reason: last_finish,
        truncated: any_truncated,
        branch_truncated,
        verify_code_ran,
        verify_code_exit_ok,
        verify_code_stdout_preview,
        verify_code_flipped,
        prompt_tokens: pt,
        completion_tokens: ct,
        reasoning_tokens: rt,
        total_tokens: pt.saturating_add(ct),
        api_calls,
        wall_ms: t0.elapsed().as_millis() as u64,
        ttft_ms: first_ttft,
        dry_run: false,
        content_tail: last_tail,
        error: if all_errored { last_err } else { None },
    }
}

fn print_qa_progress(
    suite: QaSuite,
    total_selected: usize,
    all_records: &[QaBenchRecord],
    rec: &QaBenchRecord,
) {
    let done = all_records.len();
    let ok = all_records.iter().filter(|r| r.passed).count();
    let mut flags = String::new();
    if rec.truncated {
        flags.push_str(" [TRUNC]");
    }
    if rec.verify_code_ran {
        flags.push_str(if rec.verify_code_flipped {
            " [verify_code:FLIP]"
        } else if rec.verify_code_exit_ok {
            " [verify_code:ok]"
        } else {
            " [verify_code:err]"
        });
    }
    eprintln!(
        "  [gen bench qa:{} {:3}/{:3}] {:14} ({:11}) {} gold={} pred={} tok={}/{} wall={:.1}s{} | running={}/{} ({:.1}%)",
        suite.as_str(),
        done,
        total_selected,
        rec.id,
        rec.group,
        if rec.passed { "PASS" } else { "FAIL" },
        rec.presented_gold.as_deref().unwrap_or(&rec.gold),
        rec.pred.as_deref().unwrap_or("None"),
        rec.prompt_tokens,
        rec.completion_tokens,
        rec.wall_ms as f64 / 1000.0,
        flags,
        ok,
        done,
        100.0 * ok as f64 / done.max(1) as f64
    );
}

/// Execute `gen bench qa`.
pub async fn run_qa_bench_cli(args: &QaBenchArgs) -> Result<()> {
    let (mut items, dataset_sha256) = load_qa_dataset(&args.dataset, args.suite)?;

    if let Some(only) = &args.only_ids {
        let want: HashSet<String> = only
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect();
        if !want.is_empty() {
            items.retain(|it| want.contains(&it.id));
        }
    }
    if args.limit > 0 && items.len() > args.limit {
        items.truncate(args.limit);
    }

    if let Some(parent) = args.out_jsonl.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let (mut all_records, completed_ids) = if let Some(resume_path) = &args.resume_jsonl {
        load_resumed_qa_records(resume_path)?
    } else {
        (Vec::new(), HashSet::new())
    };
    let resumed_count = all_records.len();

    let out_file = if args.resume_jsonl.as_deref() == Some(args.out_jsonl.as_path())
        && args.out_jsonl.is_file()
    {
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&args.out_jsonl)?
    } else {
        let mut f = std::fs::File::create(&args.out_jsonl)?;
        for rec in &all_records {
            writeln!(f, "{}", serde_json::to_string(rec)?)?;
        }
        f.flush()?;
        f
    };

    let max_tokens = if args.max_tokens > 0 {
        args.max_tokens
    } else {
        args.suite.default_max_tokens()
    };

    let pending: Vec<QaDatasetItem> = items
        .iter()
        .filter(|it| !completed_ids.contains(&it.id))
        .cloned()
        .collect();
    let total_selected = items.len();
    let mut newly_evaluated = 0usize;

    let client = if args.dry_run {
        None
    } else {
        Some(Arc::new(build_http_client(
            false,
            Duration::from_secs(args.timeout_secs.max(10)),
        )?))
    };
    let url = resolve_chat_completions_url(&args.base_url);
    let args_arc = Arc::new(args.clone());
    let out_lock = Arc::new(Mutex::new(out_file));
    let conc = args.max_concurrency.max(1);
    let sem = Arc::new(Semaphore::new(conc));

    if conc == 1 || args.dry_run {
        for item in pending {
            let rec = evaluate_qa_item(
                client.clone(),
                url.clone(),
                args_arc.clone(),
                item,
                max_tokens,
            )
            .await;
            {
                let mut f = out_lock.lock().await;
                writeln!(f, "{}", serde_json::to_string(&rec)?)?;
                f.flush()?;
            }
            all_records.push(rec.clone());
            newly_evaluated += 1;
            if !args.dry_run {
                print_qa_progress(args.suite, total_selected, &all_records, &rec);
            }
        }
    } else {
        let mut join_set: JoinSet<QaBenchRecord> = JoinSet::new();
        for item in pending {
            while join_set.len() >= conc {
                if let Some(res) = join_set.join_next().await {
                    let rec = res?;
                    {
                        let mut f = out_lock.lock().await;
                        writeln!(f, "{}", serde_json::to_string(&rec)?)?;
                        f.flush()?;
                    }
                    all_records.push(rec.clone());
                    newly_evaluated += 1;
                    print_qa_progress(args.suite, total_selected, &all_records, &rec);
                }
            }
            let permit = sem.clone().acquire_owned().await?;
            let c = client.clone();
            let u = url.clone();
            let a = args_arc.clone();
            join_set.spawn(async move {
                let _p = permit;
                evaluate_qa_item(c, u, a, item, max_tokens).await
            });
        }
        while let Some(res) = join_set.join_next().await {
            let rec = res?;
            {
                let mut f = out_lock.lock().await;
                writeln!(f, "{}", serde_json::to_string(&rec)?)?;
                f.flush()?;
            }
            all_records.push(rec.clone());
            newly_evaluated += 1;
            print_qa_progress(args.suite, total_selected, &all_records, &rec);
        }
    }

    drop(out_lock);

    // Order records deterministically by dataset order for summary reporting.
    let order_map: HashMap<&str, usize> = items
        .iter()
        .enumerate()
        .map(|(i, it)| (it.id.as_str(), i))
        .collect();
    all_records.sort_by_key(|r| {
        order_map
            .get(r.canonical_id().as_str())
            .copied()
            .unwrap_or(usize::MAX)
    });

    let results_sha = sha256_file(&args.out_jsonl)?;
    let baseline_cmp = if let Some(base_path) = &args.baseline_jsonl {
        Some(compare_benchmark_jsonls(
            &args.out_jsonl,
            base_path,
            2000,
            42,
        )?)
    } else {
        None
    };

    let summary = summarize_qa_records(
        &all_records,
        args.suite,
        &args.dataset,
        dataset_sha256,
        &args.model,
        &args.base_url,
        &args.effort,
        max_tokens,
        args.temperature,
        args.top_p,
        args.passes.max(1),
        args.majority_k.max(1),
        args.shuffle_choices,
        args.verify_code,
        args.dry_run,
        resumed_count,
        newly_evaluated,
        baseline_cmp,
        Some(results_sha),
    )?;

    if let Some(summary_path) = &args.summary_json {
        if let Some(parent) = summary_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(summary_path, serde_json::to_string_pretty(&summary)?)?;
    }

    if args.json {
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else if args.dry_run {
        println!(
            "bench qa:{} (dry-run) | parsed={} groups={} majority_k={} shuffle={} | api_calls={}",
            summary.suite,
            summary.total_questions,
            summary.by_group.len(),
            summary.majority_k,
            summary.shuffle_choices,
            summary.total_api_calls
        );
    } else {
        println!(
            "bench qa:{} ({}) | {}/{} ({:.2}%, 95% CI [{:.1}%, {:.1}%]) | errors={} unparsed={} | tokens={}",
            summary.suite,
            summary.model,
            summary.passed,
            summary.total_questions,
            summary.accuracy_pct,
            summary.overall_wilson_95.lower * 100.0,
            summary.overall_wilson_95.upper * 100.0,
            summary.error_count,
            summary.unparsed_count,
            summary.total_tokens
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench_suite::{BenchCli, BenchSubcommand};
    use clap::Parser;

    #[test]
    fn hle_suite_cli_aliases_and_limit_parse_cleanly() {
        for alias in ["hle-diamond", "hle", "hle_diamond"] {
            let cli = BenchCli::try_parse_from([
                "gen bench",
                "qa",
                "--suite",
                alias,
                "--dataset",
                "hle_diamond_728.jsonl",
                "--out-jsonl",
                "out.jsonl",
                "--limit",
                "100",
                "--majority-k",
                "3",
                "--verify-code",
                "--dry-run",
            ])
            .unwrap_or_else(|e| panic!("failed to parse --suite {alias}: {e}"));
            let BenchSubcommand::Qa(qa_args) = cli.command else {
                panic!("expected Qa subcommand");
            };
            assert_eq!(qa_args.suite, QaSuite::HleDiamond);
            assert_eq!(qa_args.suite.as_str(), "hle-diamond");
            assert_eq!(qa_args.limit, 100);
            assert_eq!(qa_args.majority_k, 3);
            assert!(qa_args.verify_code);
            assert!(qa_args.dry_run);
        }
    }

    #[test]
    fn hle_mcq_normalization_extraction_and_grading_a_through_l() {
        // Letters A-J plus K-L present in HLE Diamond
        assert_eq!(normalize_hle_mcq_letter("A"), Some('A'));
        assert_eq!(normalize_hle_mcq_letter("  (g) "), Some('G'));
        assert_eq!(normalize_hle_mcq_letter("\\boxed{\\text{J}}"), Some('J'));
        assert_eq!(normalize_hle_mcq_letter("Option E"), Some('E'));
        assert_eq!(normalize_hle_mcq_letter("Choice H."), Some('H'));
        assert_eq!(normalize_hle_mcq_letter("B. (1,6)"), Some('B'));
        assert_eq!(normalize_hle_mcq_letter("K) Impossible"), Some('K'));
        assert_eq!(normalize_hle_mcq_letter("l"), Some('L'));
        // Must NOT misread normal English prose starting with "A "
        assert_eq!(normalize_hle_mcq_letter("A difficult question"), None);

        // Full official HLE MCQ response with <think> noise
        let resp = "<think>Maybe A or D? Wait, check parity -> G works.</think>\n\
                    Explanation: Option G uniquely preserves the parity invariant.\n\
                    Exact Answer: **G**\n\
                    Confidence: 88%";
        let (pred, method, _, conf) = extract_hle_answer(resp, true);
        assert_eq!(pred.as_deref(), Some("G"));
        assert_eq!(method, "exact_answer");
        assert_eq!(conf, Some(88.0));
        assert!(grade_hle_answer(pred.as_deref().unwrap(), "G", true));
        assert!(!grade_hle_answer(pred.as_deref().unwrap(), "F", true));

        // Standalone letter line above Confidence line
        let resp2 = "After checking every option:\n(J)\nConfidence: 62%";
        let (pred2, method2, _, conf2) = extract_hle_answer(resp2, true);
        assert_eq!(pred2.as_deref(), Some("J"));
        assert_eq!(method2, "standalone_line");
        assert_eq!(conf2, Some(62.0));
    }

    #[test]
    fn hle_exact_match_latex_boxed_and_symbol_normalization() {
        assert!(grade_hle_answer(
            "\\boxed{\\Delta(G) + 1}",
            "$\\Delta(G)+1$",
            false
        ));
        assert!(grade_hle_answer("Δ(G)+1", "$\\Delta(G)+1$", false));
        assert!(grade_hle_answer("\\boxed{\\infty}", "$\\infty$.", false));
        assert!(grade_hle_answer("∞", "$\\infty$.", false));
        assert!(grade_hle_answer(
            "$\\mathbf{117}\\,\\pi$",
            "$117 \\pi$",
            false
        ));
        assert!(grade_hle_answer("117*pi", "$117 \\pi$", false));
        assert!(grade_hle_answer("\\text{whale}.", "whale", false));
        assert!(grade_hle_answer(
            "$g_1=\\frac{2}{1+S}, g_2=\\frac{2}{1+2M-S}$",
            "$g_1=\\frac{2}{1+S}, g_2\u{200b}=\\frac{2}{1+2M−S}$",
            false
        ));
    }

    #[test]
    fn hle_exact_match_fractions_numeric_tolerance_and_exact_integers() {
        // Fractions & decimals with 1e-4 relative tolerance
        assert!(grade_hle_answer("0.75", "$\\frac{3}{4}$", false));
        assert!(grade_hle_answer("\\dfrac{6}{8}", "3/4", false));
        assert!(grade_hle_answer("-0.75", "$-\\frac{3}{4}$", false));
        assert!(grade_hle_answer("0.33333", "\\frac{1}{3}", false));
        assert!(!grade_hle_answer("0.33", "\\frac{1}{3}", false));
        assert!(grade_hle_answer(
            "0.707107",
            "$\\frac{\\sqrt{2}}{2}$",
            false
        ));
        assert!(grade_hle_answer(
            "1/\\sqrt{2}",
            "$\\frac{\\sqrt{2}}{2}$",
            false
        ));
        assert!(grade_hle_answer("2.5 \\times 10^{-3}", "0.0025", false));
        assert!(grade_hle_answer("-0.08000", "-0.08", false));
        assert!(grade_hle_answer("1.00005", "1.0", false));
        assert!(!grade_hle_answer("1.001", "1.0", false));

        // Thousands commas vs exact integer precision (no fuzzy float false positives!)
        assert!(grade_hle_answer("41622", "41,622", false));
        assert!(!grade_hle_answer("10001", "10000", false));
        assert!(!grade_hle_answer(
            "3126826975036021918421449648904939195595",
            "3126826975036021918421449648904939195594",
            false
        ));
        assert!(grade_hle_answer(
            "3126826975036021918421449648904939195594",
            "3126826975036021918421449648904939195594",
            false
        ));
        assert!(!grade_hle_answer("13", "1,3", false));
    }

    #[test]
    fn hle_exact_match_lists_sets_and_semicolon_tuples() {
        // Ordered bracketed list: spacing normalized, order preserved
        assert!(grade_hle_answer(
            "[11, 19, 22, 23, 29, 30, 31, 36]",
            "[11,19,22,23,29,30,31,36]",
            false
        ));
        assert!(!grade_hle_answer("[19, 11, 22]", "[11, 19, 22]", false));
        assert!(grade_hle_answer(
            "[0.5, 0.75]",
            "[\\frac{1}{2}, \\frac{3}{4}]",
            false
        ));

        // Unordered braced sets & bare comma-separated lists/sets
        assert!(grade_hle_answer("{612, 378, 945}", "{378,945,612}", false));
        assert!(grade_hle_answer(
            "\\{595, 496, 397, 37, 1\\}",
            "{1 , 37, 397, 496, 595}",
            false
        ));
        assert!(grade_hle_answer("378, 612, 945", "{378,945,612}", false));
        assert!(grade_hle_answer(
            "-0.0625, 0.707107",
            "$\\frac{\\sqrt{2}}{2},-\\frac{1}{16}$",
            false
        ));
        assert!(grade_hle_answer("1, 3", "1,3", false));

        // Semicolon-separated structured tuple
        assert!(grade_hle_answer(
            "2024; sarah; 100",
            "2024; Sarah; $100",
            false
        ));
        assert!(grade_hle_answer(
            "PFOS:1185; PFOA:6077127",
            "PFOS: 1185; PFOA: 6077127",
            false
        ));
    }

    #[test]
    fn hle_exact_text_boxed_and_confidence_extraction_edge_cases() {
        // Exact text case/whitespace/quote/period normalization
        assert!(grade_hle_answer("  \"Whale\"  ", "whale", false));
        assert!(grade_hle_answer("aristokrateia.", "ARISTOKRATEIA", false));
        assert!(!grade_hle_answer("dolphin", "whale", false));

        // Official Exact Answer + Confidence extraction variants
        let r1 = "Explanation: We compute the Kronecker coefficient.\n\
                  Exact Answer: \\boxed{53}\n\
                  Confidence: 94.5%";
        let (p1, m1, _, c1) = extract_hle_answer(r1, false);
        assert_eq!(p1.as_deref(), Some("53"));
        assert_eq!(m1, "exact_answer");
        assert_eq!(c1, Some(94.5));

        // Next-line Exact Answer + decimal confidence (0.85 -> 85.0)
        let r2 = "Explanation: Direct calculation.\n\
                  **Exact Answer:**\n\
                  $-\\frac{3}{4}$\n\
                  **Confidence:** 0.85";
        let (p2, m2, _, c2) = extract_hle_answer(r2, false);
        assert_eq!(p2.as_deref(), Some("$-\\frac{3}{4}$"));
        assert_eq!(m2, "exact_answer");
        assert_eq!(c2, Some(85.0));
        assert!(grade_hle_answer(p2.as_deref().unwrap(), "-0.75", false));

        // Inline Confidence on the same line as Exact Answer
        let r3 = "Exact Answer: 624. Confidence: 99%";
        let (p3, m3, _, c3) = extract_hle_answer(r3, false);
        assert_eq!(p3.as_deref(), Some("624"));
        assert_eq!(m3, "exact_answer");
        assert_eq!(c3, Some(99.0));

        // Pure \boxed{} fallback without Exact Answer header
        let r4 =
            "<think>Wait, maybe \\boxed{100}</think>\nThus the result is \\boxed{\\frac{9}{4}}.";
        let (p4, m4, _, c4) = extract_hle_answer(r4, false);
        assert_eq!(p4.as_deref(), Some("\\frac{9}{4}"));
        assert_eq!(m4, "boxed");
        assert_eq!(c4, None);
        assert!(grade_hle_answer(p4.as_deref().unwrap(), "2.25", false));

        // Equivalence-aware majority vote clusters `\frac{3}{4}` and `0.75` together
        let votes = vec![
            Some("1/2".to_string()),
            Some("\\frac{3}{4}".to_string()),
            Some("0.75".to_string()),
        ];
        assert_eq!(
            majority_vote_hle(&votes, false).as_deref(),
            Some("\\frac{3}{4}")
        );
    }

    #[tokio::test]
    async fn hle_diamond_loader_dry_run_limit_and_mock_verify_code() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let dir = tempfile::tempdir().unwrap();
        let ds = dir.path().join("hle_sample.jsonl");
        std::fs::write(
            &ds,
            concat!(
                "{\"task_id\":\"hle-1\",\"question\":\"Compute 3/4 as a fraction.\",\"answer\":\"$\\\\frac{3}{4}$\",\"answer_type\":\"exactMatch\",\"category\":\"Math\",\"raw_subject\":\"Mathematics\",\"partition\":\"reasoning\",\"has_image\":false}\n",
                "{\"task_id\":\"hle-2\",\"question\":\"Pick the best letter.\\nA. One\\nB. Two\\nG. Seven\",\"answer\":\"G\",\"answer_type\":\"multipleChoice\",\"category\":\"Physics\",\"raw_subject\":\"Physics\",\"partition\":\"knowledge\",\"has_image\":false}\n",
                "{\"task_id\":\"hle-3\",\"question\":\"What is 10 + 5?\",\"answer\":\"15\",\"answer_type\":\"exactMatch\",\"category\":\"Math\",\"raw_subject\":\"Mathematics\",\"partition\":\"reasoning\",\"has_image\":false}\n"
            ),
        )
        .unwrap();

        // 1. Native loader
        let (loaded, _) = load_qa_dataset(&ds, QaSuite::HleDiamond).unwrap();
        assert_eq!(loaded.len(), 3);
        assert_eq!(loaded[0].id, "hle-1");
        assert_eq!(loaded[0].group, "Math");
        assert_eq!(loaded[0].answer_type.as_deref(), Some("exactMatch"));
        assert_eq!(loaded[1].answer_type.as_deref(), Some("multipleChoice"));
        assert_eq!(loaded[1].gold, "G");

        // 2. Dry-run with --limit 2 (0 HTTP calls, unreachable port)
        let dry_out = dir.path().join("dry_out.jsonl");
        let dry_sum = dir.path().join("dry_sum.json");
        run_qa_bench_cli(&QaBenchArgs {
            suite: QaSuite::HleDiamond,
            dataset: ds.clone(),
            out_jsonl: dry_out.clone(),
            resume_jsonl: None,
            summary_json: Some(dry_sum.clone()),
            baseline_jsonl: None,
            base_url: "http://127.0.0.1:1".to_string(),
            model: "dry-model".to_string(),
            api_key: String::new(),
            effort: "xhigh".to_string(),
            max_tokens: 0,
            temperature: 0.6,
            top_p: 0.95,
            passes: 1,
            seed: 42,
            majority_k: 1,
            shuffle_choices: false,
            verify_code: true,
            timeout_secs: 30,
            max_concurrency: 2,
            max_retries: 0,
            only_ids: None,
            limit: 2,
            dry_run: true,
            json: false,
        })
        .await
        .unwrap();

        let summary: QaBenchSummary =
            serde_json::from_str(&std::fs::read_to_string(&dry_sum).unwrap()).unwrap();
        assert!(summary.dry_run);
        assert_eq!(summary.suite, "hle-diamond");
        assert_eq!(summary.total_questions, 2);
        assert_eq!(summary.total_api_calls, 0);
        assert_eq!(summary.by_group.len(), 2);

        // 3. Mock-SSE end-to-end test for HLE exactMatch + --verify-code flip (0 GPU calls!)
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let req_idx = Arc::new(AtomicUsize::new(0));
        let req_idx_srv = req_idx.clone();

        let server = tokio::spawn(async move {
            for _ in 0..3 {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let idx = req_idx_srv.fetch_add(1, Ordering::SeqCst);
                let mut buf = [0u8; 8192];
                let _ = sock.read(&mut buf).await;

                let content = match idx {
                    0 => "Explanation: Guessing.\nExact Answer: 0.5\nConfidence: 40%".to_string(),
                    1 => "```python\nfrom fractions import Fraction\nprint('VERIFIED_ANSWER:', Fraction(3, 4))\n```".to_string(),
                    _ => "Explanation: Verified by sandbox.\nExact Answer: 0.75\nConfidence: 98%".to_string(),
                };
                let chunk = json!({
                    "choices": [{"delta": {"content": content}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 25}
                });
                let sse = format!("data: {chunk}\n\ndata: [DONE]\n\n");
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    sse.len(),
                    sse
                );
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.shutdown().await;
            }
        });

        let vc_out = dir.path().join("vc_out.jsonl");
        let vc_sum = dir.path().join("vc_sum.json");
        run_qa_bench_cli(&QaBenchArgs {
            suite: QaSuite::HleDiamond,
            dataset: ds,
            out_jsonl: vc_out.clone(),
            resume_jsonl: None,
            summary_json: Some(vc_sum.clone()),
            baseline_jsonl: None,
            base_url: format!("http://{addr}"),
            model: "mock-hle".to_string(),
            api_key: String::new(),
            effort: "xhigh".to_string(),
            max_tokens: 4096,
            temperature: 0.6,
            top_p: 0.95,
            passes: 1,
            seed: 42,
            majority_k: 1,
            shuffle_choices: false,
            verify_code: true,
            timeout_secs: 30,
            max_concurrency: 1,
            max_retries: 0,
            only_ids: Some("hle-1".to_string()),
            limit: 1,
            dry_run: false,
            json: false,
        })
        .await
        .unwrap();
        let _ = server.await;

        let rec_line = std::fs::read_to_string(&vc_out).unwrap();
        let rec: QaBenchRecord = serde_json::from_str(rec_line.trim()).unwrap();
        assert!(rec.passed, "expected 0.75 to match gold $\\frac{{3}}{{4}}$");
        assert!(rec.verify_code_ran);
        assert!(rec.verify_code_exit_ok);
        assert!(rec.verify_code_flipped);
        assert_eq!(rec.pred.as_deref(), Some("0.75"));
        assert_eq!(rec.confidence, Some(98.0));
        assert_eq!(rec.answer_type.as_deref(), Some("exactMatch"));
    }

    #[test]
    fn hle_prompt_format_and_verify_code_trigger_policy() {
        let mc_item = QaDatasetItem {
            id: "hle-mc".to_string(),
            group: "Math".to_string(),
            question: "Pick one:\nA. 1\nB. 2".to_string(),
            gold: "B".to_string(),
            answer_type: Some("multipleChoice".to_string()),
            ..Default::default()
        };
        let (sys_mc, usr_mc) = prepare_hle_prompt(&mc_item);
        assert!(sys_mc.contains("Exact Answer:"));
        assert!(sys_mc.contains("Confidence:"));
        assert!(usr_mc.contains("Exact Answer:"));
        assert!(usr_mc.contains("single uppercase choice letter"));

        let em_item = QaDatasetItem {
            id: "hle-em".to_string(),
            group: "Physics".to_string(),
            question: "Compute the decay rate.".to_string(),
            gold: "0".to_string(),
            answer_type: Some("exactMatch".to_string()),
            ..Default::default()
        };
        let (_, usr_em) = prepare_hle_prompt(&em_item);
        assert!(usr_em.contains("Exact Answer:"));
        assert!(usr_em.contains("Confidence:"));

        // verify-code policy for HleDiamond
        assert!(should_run_verify_code(
            true,
            QaSuite::HleDiamond,
            &usr_em,
            1,
            &[Some("0".into())],
            false
        ));
        assert!(!should_run_verify_code(
            true,
            QaSuite::HleDiamond,
            &usr_em,
            3,
            &[Some("0".into()), Some("0".into()), Some("0".into())],
            false
        ));
        assert!(should_run_verify_code(
            true,
            QaSuite::HleDiamond,
            &usr_em,
            3,
            &[Some("0".into()), Some("1".into()), Some("0".into())],
            false
        ));
        let script_msgs =
            build_verify_code_script_messages(QaSuite::HleDiamond, &usr_em, &["0".into()]);
        assert_eq!(script_msgs.len(), 2);
        assert!(script_msgs[1].content.contains("```python"));
        assert!(script_msgs[1].content.contains("NO_CODE_NEEDED"));
    }

    #[test]
    fn hle_confidence_extraction_variants_and_bounds() {
        assert_eq!(extract_hle_confidence("Confidence: 85%"), Some(85.0));
        assert_eq!(extract_hle_confidence("**Confidence:** 92.5%"), Some(92.5));
        assert_eq!(
            extract_hle_confidence("Confidence Score: \\boxed{75}%"),
            Some(75.0)
        );
        assert_eq!(extract_hle_confidence("Confidence Level: 0.85"), Some(85.0));
        assert_eq!(extract_hle_confidence("Confidence: 0%"), Some(0.0));
        assert_eq!(extract_hle_confidence("Confidence: 100%"), Some(100.0));
        assert_eq!(extract_hle_confidence("Confidence: 150%"), None);
        assert_eq!(
            extract_hle_confidence(
                "<think>Confidence: 10%</think>\nExact Answer: 7\nConfidence: 91%"
            ),
            Some(91.0)
        );
    }

    #[test]
    fn hle_boxed_nested_and_answer_phrase_fallbacks() {
        // Multiple \boxed{}: last valid wins
        let r1 = "Intermediate \\boxed{12}, final result \\boxed{\\text{42}}.";
        let (p1, m1, _, _) = extract_hle_answer(r1, false);
        assert_eq!(p1.as_deref(), Some("\\text{42}"));
        assert_eq!(m1, "boxed");
        assert!(grade_hle_answer(p1.as_deref().unwrap(), "42", false));

        // Answer phrase fallback when neither Exact Answer nor \boxed{} is present
        let r2 = "Reasoning complete.\nFinal Answer: $\\frac{139}{216}$\nConfidence: 77%";
        let (p2, m2, _, c2) = extract_hle_answer(r2, false);
        assert_eq!(p2.as_deref(), Some("$\\frac{139}{216}$"));
        assert_eq!(m2, "answer_phrase");
        assert_eq!(c2, Some(77.0));
        assert!(grade_hle_answer(p2.as_deref().unwrap(), "139/216", false));

        // MCQ \boxed{} fallback with <think> noise
        let r3 = "<think>Could be A or B</think>\nTherefore \\boxed{\\mathbf{L}}.\nConfidence: 80%";
        let (p3, m3, _, c3) = extract_hle_answer(r3, true);
        assert_eq!(p3.as_deref(), Some("L"));
        assert_eq!(m3, "boxed");
        assert_eq!(c3, Some(80.0));
        assert!(grade_hle_answer(p3.as_deref().unwrap(), "L", true));
    }

    #[test]
    fn sse_tool_calls_accumulation_and_wire_serialization() {
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut tool_calls: BTreeMap<usize, ToolCallRecord> = BTreeMap::new();
        let mut finish_reason = String::new();
        let mut pt = 0u64;
        let mut ct = 0u64;
        let mut rt = 0u64;
        let mut content_chunks = 0u64;
        let mut reasoning_chunks = 0u64;
        let mut tool_call_chunks = 0u64;
        let mut ttft_ms: Option<f64> = None;
        let mut err_msg: Option<String> = None;
        let t0 = Instant::now();

        let lines = [
            r#"data: {"choices":[{"index":0,"delta":{"reasoning_content":"Inspect files"},"finish_reason":null}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"ba","arguments":"{\"com"}}]},"finish_reason":null}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"sh","arguments":"mand\":\"ls -la /app\"}"}}]},"finish_reason":null}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_2","type":"function","function":{"name":"bash","arguments":"{\"command\":\"pwd\"}"}}]},"finish_reason":null}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":120,"completion_tokens":25}}"#,
            "data: [DONE]",
        ];

        let mut saw_done = false;
        for line in lines {
            if process_sse_event_line(
                line,
                &mut content,
                &mut reasoning,
                &mut tool_calls,
                &mut finish_reason,
                &mut pt,
                &mut ct,
                &mut rt,
                &mut content_chunks,
                &mut reasoning_chunks,
                &mut tool_call_chunks,
                &mut ttft_ms,
                t0,
                &mut err_msg,
            ) {
                saw_done = true;
                break;
            }
        }

        assert!(saw_done);
        assert!(err_msg.is_none());
        assert_eq!(reasoning, "Inspect files");
        assert_eq!(content, "");
        assert_eq!(finish_reason, "tool_calls");
        assert_eq!(pt, 120);
        assert_eq!(ct, 25);
        assert!(ttft_ms.is_some());
        assert_eq!(tool_call_chunks, 3);
        let collected: Vec<ToolCallRecord> = tool_calls.into_values().collect();
        assert_eq!(collected.len(), 2);
        assert_eq!(
            collected[0],
            ToolCallRecord {
                id: "call_1".to_string(),
                name: "bash".to_string(),
                arguments: r#"{"command":"ls -la /app"}"#.to_string(),
            }
        );
        assert_eq!(
            collected[1],
            ToolCallRecord {
                id: "call_2".to_string(),
                name: "bash".to_string(),
                arguments: r#"{"command":"pwd"}"#.to_string(),
            }
        );

        // Verify non-streaming JSON tool_calls parsing too
        let non_stream = r#"{
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_ns_1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": "{\"command\":\"echo hi\"}"}
                    }]
                }
            }],
            "usage": {"prompt_tokens": 50, "completion_tokens": 12}
        }"#;
        let ns_out = parse_non_streaming_chat_json(non_stream, 10, Duration::from_millis(25));
        assert!(ns_out.error.is_none());
        assert_eq!(ns_out.finish_reason, "tool_calls");
        assert_eq!(ns_out.tool_calls.len(), 1);
        assert_eq!(ns_out.tool_calls[0].id, "call_ns_1");
        assert_eq!(ns_out.tool_calls[0].name, "bash");
        assert_eq!(ns_out.tool_calls[0].arguments, r#"{"command":"echo hi"}"#);

        // Verify ChatRequestParams wire serialization with tools + assistant/tool messages
        let assistant_msg = ChatMessage::assistant_with_tool_calls("", &ns_out.tool_calls);
        let tool_msg = ChatMessage::tool_result("call_ns_1", "bash", "Exit code: 0\nhi\n");
        let tool_schema = json!({
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Execute bash",
                "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}
            }
        });
        let params = ChatRequestParams {
            model: "test-model".to_string(),
            messages: vec![
                ChatMessage::system("sys"),
                ChatMessage::user("run echo"),
                assistant_msg,
                tool_msg,
            ],
            max_tokens: 512,
            temperature: 0.2,
            top_p: 0.95,
            effort: None,
            passes: None,
            seed: None,
            enable_thinking: false,
            tools: Some(vec![tool_schema]),
            timeout: Duration::from_secs(30),
        };
        let wire = build_chat_request_json(&params);
        assert_eq!(wire["tools"][0]["function"]["name"], json!("bash"));
        assert_eq!(wire["messages"][2]["role"], json!("assistant"));
        assert_eq!(
            wire["messages"][2]["tool_calls"][0]["id"],
            json!("call_ns_1")
        );
        assert_eq!(wire["messages"][3]["role"], json!("tool"));
        assert_eq!(wire["messages"][3]["tool_call_id"], json!("call_ns_1"));
        assert_eq!(wire["messages"][3]["name"], json!("bash"));
        // System/user messages must NOT include null tool_calls / tool_call_id keys
        assert!(wire["messages"][0].get("tool_calls").is_none());
        assert!(wire["messages"][0].get("tool_call_id").is_none());
        assert!(wire["messages"][1].get("name").is_none());
    }

    #[tokio::test]
    async fn call_chat_with_retries_accepts_pure_tool_call_sse_stream_without_empty_error() {
        use tokio::io::AsyncWriteExt;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut req_buf = [0u8; 4096];
            let _ = sock.read(&mut req_buf).await;
            let sse_body = concat!(
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_live_1\",\"type\":\"function\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\"}}]},\"finish_reason\":null}]}\n\n",
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"ls /app\\\"}\"}}]},\"finish_reason\":null}]}\n\n",
                "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":88,\"completion_tokens\":14}}\n\n",
                "data: [DONE]\n\n"
            );
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                sse_body.len(),
                sse_body
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let client = build_http_client(false, Duration::from_secs(10)).unwrap();
        let url = format!("http://{addr}/v1/chat/completions");
        let params = ChatRequestParams {
            model: "test-model".to_string(),
            messages: vec![ChatMessage::user("list /app")],
            max_tokens: 256,
            temperature: 0.0,
            top_p: 1.0,
            effort: None,
            passes: None,
            seed: None,
            enable_thinking: false,
            tools: Some(vec![json!({
                "type": "function",
                "function": {"name": "bash", "parameters": {"type": "object"}}
            })]),
            timeout: Duration::from_secs(10),
        };
        let (out, attempts) = call_chat_with_retries(&client, &url, "", &params, 2).await;
        let _ = server.await;

        assert_eq!(
            attempts, 1,
            "pure tool_calls SSE stream must succeed on attempt 1"
        );
        assert!(out.error.is_none(), "unexpected error: {:?}", out.error);
        assert_eq!(out.content, "");
        assert_eq!(out.reasoning, "");
        assert_eq!(out.finish_reason, "tool_calls");
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].id, "call_live_1");
        assert_eq!(out.tool_calls[0].name, "bash");
        assert_eq!(out.tool_calls[0].arguments, r#"{"command":"ls /app"}"#);
    }
}
