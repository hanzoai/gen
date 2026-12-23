//! Pure-Rust resumable QA benchmark runner (`gen bench qa`) for AIME 2025, GPQA Diamond,
//! and CAIS HLE-Diamond.
//!
//! Replaces external Python benchmark wrappers completely (ZERO Python, ZERO new crates):
//! - `--suite aime2025`: exact 0..999 integer extraction (`\boxed{...}` -> `FINAL_ANSWER:` ->
//!   conclusion phrase -> last integer fallback), optional `--majority-k N` self-consistency
//!   voting with deterministic tie-break, AIME2025-I / AIME2025-II breakdown
//! - `--suite gpqa`: blind 4-choice A/B/C/D extraction (strips `<think>...</think>` reasoning
//!   noise, handles `\boxed{C}`, `Answer: B`, `(D)`), optional `--shuffle-choices` deterministic
//!   choice shuffling with canonical gold remapping, Physics / Chemistry / Biology breakdown
//! - `--suite hle-diamond`: native pure-Rust `.parquet` & `.jsonl` loader with `--text-only`
//!   multimodal filtering (`skipped_multimodal` telemetry), category breakdown, deterministic
//!   `exactMatch` (LaTeX/whitespace/comma/numeric + case-insensitive) and `multipleChoice`
//!   (canonical A..Z letter) grading, and full `--verify-code` / `--majority-k` / `--passes` support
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
use arrow_array::{
    Array, BinaryArray, BooleanArray, Float32Array, Float64Array, Int32Array, Int64Array,
    LargeBinaryArray, LargeStringArray, RecordBatchReader, StringArray, StringViewArray,
    UInt32Array, UInt64Array,
};
use clap::{Args, ValueEnum};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ProjectionMask;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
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
    /// Official CAIS HLE-Diamond (Humanity's Last Exam Diamond: exactMatch & multipleChoice)
    #[value(name = "hle-diamond", alias = "hle", alias = "hle_diamond")]
    #[serde(rename = "hle-diamond")]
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
            Self::HleDiamond => 32_768,
        }
    }

    pub fn default_max_tokens_for_effort(self, effort: &str) -> u32 {
        match self {
            Self::Aime2025 => 65_536,
            Self::Gpqa => 32_768,
            Self::HleDiamond => {
                let e = effort.trim().to_ascii_lowercase();
                if e == "xhigh" || e == "max" {
                    49_152
                } else {
                    32_768
                }
            }
        }
    }
}

pub const AIME2025_SYSTEM_PROMPT: &str = "You are an International Mathematical Olympiad gold medalist. \
Solve the problem carefully and verify every step. \
The final answer is always an integer from 0 to 999 inclusive. \
Put ONLY the final integer inside \\boxed{} at the end of your response.";

pub const GPQA_SYSTEM_PROMPT: &str = "You are a PhD-level research scientist specializing in physics, chemistry, and molecular biology. \
Analyze the problem rigorously from first principles before choosing the single best answer. \
Conclude with your final choice clearly formatted as \\boxed{A}, \\boxed{B}, \\boxed{C}, or \\boxed{D}.";

pub const HLE_EXACT_SYSTEM_PROMPT: &str = "You are a world-leading research scientist and domain expert. \
Solve the question rigorously from first principles and verify every step, calculation, and edge case. \
Conclude with ONLY your exact final answer inside \\boxed{...} at the end of your response.";

pub const HLE_MC_SYSTEM_PROMPT: &str = "You are a world-leading research scientist and domain expert. \
Analyze the question rigorously from first principles before selecting the single best answer option. \
Conclude with ONLY the exact final option letter inside \\boxed{...} (for example, \\boxed{A}) at the end of your response.";

/// Normalized QA dataset item supporting AIME 2025, GPQA Diamond, and HLE-Diamond.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QaDatasetItem {
    pub id: String,
    pub group: String,
    pub question: String,
    pub gold: String,
    /// Optional explicit 4 choices when provided separately from `question`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub choices: Option<Vec<String>>,
    /// Optional answer type (`exactMatch` or `multipleChoice` for HLE-Diamond).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answer_type: Option<String>,
    /// Optional fine-grained subject label (`raw_subject` for HLE-Diamond).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_subject: Option<String>,
    /// Optional dataset partition (`reasoning` / `knowledge` for HLE-Diamond).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partition: Option<String>,
}

/// Loaded QA dataset bundle with SHA-256 receipt and multimodal filtering telemetry.
#[derive(Debug, Clone)]
pub struct LoadedQaDataset {
    pub items: Vec<QaDatasetItem>,
    pub sha256: String,
    pub total_rows: usize,
    pub skipped_multimodal: usize,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_subject: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partition: Option<String>,
    #[serde(default)]
    pub gold: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presented_gold: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pred: Option<String>,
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
    pub text_only: bool,
    #[serde(default)]
    pub skipped_multimodal: usize,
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
    /// Path to dataset file or directory (`.jsonl`, `.parquet`, or HF dataset dir)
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
    /// Maximum completion tokens per LLM call (0 = suite default: 65536 AIME2025, 32768 GPQA, 32768 HLE-Diamond or 49152 for xhigh)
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
    /// Filter out multimodal rows with non-empty `image` (default `true` for text-only HLE-Diamond runs)
    #[arg(
        long,
        default_value_t = true,
        default_missing_value = "true",
        num_args = 0..=1,
        action = clap::ArgAction::Set
    )]
    pub text_only: bool,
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
// Dataset Loaders (AIME 2025, GPQA Diamond & HLE-Diamond: Parquet + JSONL)
// ---------------------------------------------------------------------------

fn arrow_cell_to_json(col: &dyn Array, row: usize) -> Value {
    if col.is_null(row) {
        return Value::Null;
    }
    let any = col.as_any();
    if let Some(a) = any.downcast_ref::<StringArray>() {
        return Value::String(a.value(row).to_string());
    }
    if let Some(a) = any.downcast_ref::<LargeStringArray>() {
        return Value::String(a.value(row).to_string());
    }
    if let Some(a) = any.downcast_ref::<StringViewArray>() {
        return Value::String(a.value(row).to_string());
    }
    if let Some(a) = any.downcast_ref::<Int64Array>() {
        return Value::from(a.value(row));
    }
    if let Some(a) = any.downcast_ref::<Int32Array>() {
        return Value::from(a.value(row));
    }
    if let Some(a) = any.downcast_ref::<UInt64Array>() {
        return Value::from(a.value(row));
    }
    if let Some(a) = any.downcast_ref::<UInt32Array>() {
        return Value::from(a.value(row));
    }
    if let Some(a) = any.downcast_ref::<Float64Array>() {
        return Value::from(a.value(row));
    }
    if let Some(a) = any.downcast_ref::<Float32Array>() {
        return Value::from(a.value(row));
    }
    if let Some(a) = any.downcast_ref::<BooleanArray>() {
        return Value::Bool(a.value(row));
    }
    if let Some(a) = any.downcast_ref::<BinaryArray>() {
        return Value::String(String::from_utf8_lossy(a.value(row)).to_string());
    }
    if let Some(a) = any.downcast_ref::<LargeBinaryArray>() {
        return Value::String(String::from_utf8_lossy(a.value(row)).to_string());
    }
    Value::Null
}

fn arrow_cell_is_non_empty(col: &dyn Array, row: usize) -> bool {
    if col.is_null(row) {
        return false;
    }
    let any = col.as_any();
    if let Some(a) = any.downcast_ref::<StringArray>() {
        return !a.value(row).trim().is_empty();
    }
    if let Some(a) = any.downcast_ref::<LargeStringArray>() {
        return !a.value(row).trim().is_empty();
    }
    if let Some(a) = any.downcast_ref::<StringViewArray>() {
        return !a.value(row).trim().is_empty();
    }
    if let Some(a) = any.downcast_ref::<BinaryArray>() {
        return !a.value(row).is_empty()
            && !String::from_utf8_lossy(a.value(row)).trim().is_empty();
    }
    if let Some(a) = any.downcast_ref::<LargeBinaryArray>() {
        return !a.value(row).is_empty()
            && !String::from_utf8_lossy(a.value(row)).trim().is_empty();
    }
    if let Some(a) = any.downcast_ref::<BooleanArray>() {
        return a.value(row);
    }
    true
}

fn resolve_qa_dataset_files(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    if !path.is_dir() {
        bail!("QA dataset path does not exist: {}", path.display());
    }
    let mut parquets = Vec::new();
    for dir in [path.join("data"), path.to_path_buf()] {
        if dir.is_dir() {
            for entry in std::fs::read_dir(&dir)? {
                let p = entry?.path();
                if p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("parquet"))
                {
                    parquets.push(p);
                }
            }
            if !parquets.is_empty() {
                parquets.sort();
                return Ok(parquets);
            }
        }
    }
    let mut jsonls = Vec::new();
    for dir in [path.to_path_buf(), path.join("data")] {
        if dir.is_dir() {
            for entry in std::fs::read_dir(&dir)? {
                let p = entry?.path();
                if p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("jsonl"))
                {
                    jsonls.push(p);
                }
            }
            if !jsonls.is_empty() {
                jsonls.sort();
                return Ok(jsonls);
            }
        }
    }
    bail!(
        "no .parquet or .jsonl QA dataset files found under {}",
        path.display()
    )
}

fn read_qa_parquet_rows(raw_bytes: &[u8], path: &Path) -> Result<Vec<Value>> {
    const WANTED_COLS: &[&str] = &[
        "id",
        "task_id",
        "question_id",
        "question",
        "problem",
        "prompt",
        "answer",
        "gold",
        "raw_answer",
        "correct_letter",
        "answer_type",
        "category",
        "domain",
        "subdomain",
        "part",
        "split",
        "raw_subject",
        "partition",
        "image",
    ];
    const BOOL_ONLY_COLS: &[&str] = &["image"];

    // 1. Native `parquet` + `arrow-array` reader with column projection (UNCOMPRESSED / ZSTD).
    let arrow_res: Result<Vec<Value>> = (|| {
        let builder =
            ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::copy_from_slice(raw_bytes))
                .with_context(|| format!("opening parquet {}", path.display()))?;
        let pq_schema = builder.parquet_schema();
        let wanted_leaves: Vec<usize> = pq_schema
            .columns()
            .iter()
            .enumerate()
            .filter_map(|(i, col)| {
                let parts = col.path().parts();
                (parts.len() == 1 && WANTED_COLS.contains(&parts[0].as_str())).then_some(i)
            })
            .collect();
        let mask = ProjectionMask::leaves(pq_schema, wanted_leaves);
        let reader = builder
            .with_projection(mask)
            .build()
            .with_context(|| format!("building parquet reader for {}", path.display()))?;
        let schema = reader.schema();
        let mut rows = Vec::new();
        for batch_res in reader {
            let batch = batch_res
                .with_context(|| format!("reading parquet batch from {}", path.display()))?;
            for r in 0..batch.num_rows() {
                let mut obj = Map::new();
                for (c_idx, field) in schema.fields().iter().enumerate() {
                    let name = field.name();
                    if BOOL_ONLY_COLS.contains(&name.as_str()) {
                        obj.insert(
                            name.clone(),
                            Value::Bool(arrow_cell_is_non_empty(batch.column(c_idx).as_ref(), r)),
                        );
                    } else {
                        let val = arrow_cell_to_json(batch.column(c_idx).as_ref(), r);
                        if !val.is_null() {
                            obj.insert(name.clone(), val);
                        }
                    }
                }
                rows.push(Value::Object(obj));
            }
        }
        Ok(rows)
    })();

    match arrow_res {
        Ok(rows) => Ok(rows),
        Err(arrow_err) => {
            // 2. Fallback for SNAPPY / GZIP Parquet files (e.g. HuggingFace datasets) via our
            //    zero-dependency pure-Rust Parquet reader in `ifbench.rs` (ZERO extra crates).
            let flat_rows = crate::bench_suite::ifbench::read_parquet_selected_columns(
                raw_bytes,
                path,
                WANTED_COLS,
                BOOL_ONLY_COLS,
            )
            .with_context(|| {
                format!(
                    "reading parquet {} (arrow reader error: {arrow_err})",
                    path.display()
                )
            })?;
            Ok(flat_rows
                .into_iter()
                .map(|m| Value::Object(m.into_iter().collect()))
                .collect())
        }
    }
}

fn json_row_has_image(val: &Value) -> bool {
    if let Some(img) = val.get("image") {
        match img {
            Value::Null => {}
            Value::Bool(b) => return *b,
            Value::String(s) => return !s.trim().is_empty(),
            Value::Array(a) => return !a.is_empty(),
            Value::Object(m) => return !m.is_empty(),
            Value::Number(_) => return true,
        }
    }
    if let Some(Value::Bool(b)) = val.get("has_image") {
        return *b;
    }
    false
}

fn parse_qa_row_value(
    val: &Value,
    suite: QaSuite,
    path: &Path,
    row_idx: usize,
    text_only: bool,
) -> Result<Option<QaDatasetItem>> {
    if suite == QaSuite::HleDiamond && text_only && json_row_has_image(val) {
        return Ok(None);
    }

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
        .unwrap_or_else(|| format!("{}-{:04}", suite.as_str(), row_idx + 1));

    let question = val
        .get("question")
        .or_else(|| val.get("problem"))
        .or_else(|| val.get("prompt"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "missing question/problem field in {} row {}",
                path.display(),
                row_idx + 1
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
                        "missing answer/gold in AIME2025 {} row {}",
                        path.display(),
                        row_idx + 1
                    )
                })?;
            let gold_int: i32 = match ans_val {
                Value::Number(n) => n
                    .as_i64()
                    .and_then(|x| i32::try_from(x).ok())
                    .ok_or_else(|| {
                        anyhow::anyhow!("non-integer AIME answer at row {}", row_idx + 1)
                    })?,
                Value::String(s) => s.trim().parse::<i32>().with_context(|| {
                    format!("parsing integer AIME answer {s:?} at row {}", row_idx + 1)
                })?,
                other => bail!("invalid AIME answer {other} at row {}", row_idx + 1),
            };
            if !(0..=999).contains(&gold_int) {
                bail!(
                    "AIME answer {gold_int} out of 0..=999 range at {} row {}",
                    path.display(),
                    row_idx + 1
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
                        "missing/invalid GPQA gold letter A..D in {} row {}",
                        path.display(),
                        row_idx + 1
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
                .or_else(|| val.get("domain"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("Other")
                .to_string();
            let ans_val = val
                .get("answer")
                .or_else(|| val.get("gold"))
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "missing answer/gold in HLE-Diamond {} row {}",
                        path.display(),
                        row_idx + 1
                    )
                })?;
            let raw_answer = match ans_val {
                Value::String(s) => s.trim().to_string(),
                Value::Number(n) => n.to_string(),
                Value::Bool(b) => b.to_string(),
                other => other.to_string(),
            };
            if raw_answer.is_empty() {
                bail!(
                    "empty answer/gold in HLE-Diamond {} row {}",
                    path.display(),
                    row_idx + 1
                );
            }
            let answer_type_str = val
                .get("answer_type")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| "exactMatch".to_string());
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
            let gold = if answer_type_str.eq_ignore_ascii_case("multipleChoice") {
                parse_hle_choice_letter_clean(&raw_answer)
                    .map(|c| c.to_string())
                    .unwrap_or(raw_answer)
            } else {
                raw_answer
            };
            (
                category,
                gold,
                None,
                Some(answer_type_str),
                raw_subject,
                partition,
            )
        }
    };

    Ok(Some(QaDatasetItem {
        id,
        group,
        question,
        gold,
        choices,
        answer_type,
        raw_subject,
        partition,
    }))
}

/// Load a QA dataset (`.parquet`, `.jsonl`, or directory) with explicit multimodal filtering.
pub fn load_qa_dataset_with_options(
    path: &Path,
    suite: QaSuite,
    text_only: bool,
) -> Result<LoadedQaDataset> {
    let files = resolve_qa_dataset_files(path)?;
    let mut items = Vec::new();
    let mut total_rows = 0usize;
    let mut skipped_multimodal = 0usize;
    let mut file_digests: Vec<String> = Vec::with_capacity(files.len());

    for file in &files {
        let raw_bytes =
            std::fs::read(file).with_context(|| format!("reading QA dataset {}", file.display()))?;
        file_digests.push(sha256_hex(&raw_bytes));

        let is_parquet = (raw_bytes.len() >= 8
            && &raw_bytes[..4] == b"PAR1"
            && &raw_bytes[raw_bytes.len() - 4..] == b"PAR1")
            || file
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("parquet"));

        if is_parquet {
            let rows = read_qa_parquet_rows(&raw_bytes, file)?;
            for (idx, val) in rows.iter().enumerate() {
                total_rows += 1;
                match parse_qa_row_value(val, suite, file, idx, text_only)? {
                    Some(item) => items.push(item),
                    None => skipped_multimodal += 1,
                }
            }
        } else {
            let body = String::from_utf8(raw_bytes)
                .with_context(|| format!("UTF-8 decoding QA dataset {}", file.display()))?;
            for (idx, line) in body.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let val: Value = serde_json::from_str(trimmed)
                    .with_context(|| format!("parsing {} line {}", file.display(), idx + 1))?;
                total_rows += 1;
                match parse_qa_row_value(&val, suite, file, idx, text_only)? {
                    Some(item) => items.push(item),
                    None => skipped_multimodal += 1,
                }
            }
        }
    }

    if items.is_empty() {
        bail!("QA dataset {} contained 0 valid items", path.display());
    }

    let digest = if file_digests.len() == 1 {
        file_digests.remove(0)
    } else {
        sha256_hex(file_digests.join(":").as_bytes())
    };

    Ok(LoadedQaDataset {
        items,
        sha256: digest,
        total_rows,
        skipped_multimodal,
    })
}

/// Load a QA dataset (`.jsonl` or `.parquet`) for AIME 2025, GPQA Diamond, or HLE-Diamond.
pub fn load_qa_dataset(path: &Path, suite: QaSuite) -> Result<(Vec<QaDatasetItem>, String)> {
    let loaded = load_qa_dataset_with_options(path, suite, true)?;
    Ok((loaded.items, loaded.sha256))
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
        .replace(['°', '$', ','], "")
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
    let trimmed = cleaned.trim().trim_matches(|c: char| matches!(c, '.' | '*' | '(' | ')' | '`'));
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
            let is_decimal = i + 1 < bytes.len()
                && bytes[i] == b'.'
                && bytes[i + 1].is_ascii_digit();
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
            let is_decimal = end + 1 < bytes.len()
                && bytes[end] == b'.'
                && bytes[end + 1].is_ascii_digit();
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
    let target = if visible.is_empty() { text.trim() } else { visible.as_str() };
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
            let cap = after_slice
                .find('\n')
                .unwrap_or(after_slice.len())
                .min(48);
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
            let prev_is_alnum = i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            let neg = i > 0 && bytes[i - 1] == b'-';
            let start = if neg { i - 1 } else { i };
            let mut end = i;
            while end < bytes.len() && bytes[end].is_ascii_digit() {
                end += 1;
            }
            let next_is_alnum = end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_');
            let is_decimal = end + 1 < bytes.len()
                && bytes[end] == b'.'
                && bytes[end + 1].is_ascii_digit();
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
        Some('.' | ')' | ':' | ' ') => Some(first),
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
pub fn prepare_gpqa_prompt(
    item: &QaDatasetItem,
    shuffle: bool,
    seed: u64,
) -> PreparedGpqaPrompt {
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
// HLE-Diamond Extraction & Strict Deterministic Normalization / Grading
// ---------------------------------------------------------------------------

fn unwrap_balanced_latex_cmd(input: &str, cmd_prefix: &str) -> String {
    let mut s = input.to_string();
    while let Some(pos) = s.find(cmd_prefix) {
        let start = pos + cmd_prefix.len();
        let bytes = s.as_bytes();
        let mut depth = 0usize;
        let mut j = start;
        let mut found = None;
        while j < bytes.len() {
            match bytes[j] {
                b'{' => depth += 1,
                b'}' => {
                    if depth == 0 {
                        found = Some(j);
                        break;
                    }
                    depth -= 1;
                }
                _ => {}
            }
            j += 1;
        }
        let Some(end) = found else {
            break;
        };
        let mut next = String::with_capacity(s.len());
        next.push_str(&s[..pos]);
        next.push_str(&s[start..end]);
        next.push_str(&s[end + 1..]);
        s = next;
    }
    s
}

fn strip_outer_answer_delimiters(raw: &str) -> String {
    let mut s = raw.trim().to_string();
    for _ in 0..6 {
        let prev_len = s.len();
        let trimmed = s.trim();
        let next = if let Some(inner) = trimmed.strip_prefix("$$").and_then(|t| t.strip_suffix("$$"))
        {
            inner.trim()
        } else if let Some(inner) = trimmed.strip_prefix('$').and_then(|t| t.strip_suffix('$')) {
            inner.trim()
        } else if let Some(inner) = trimmed
            .strip_prefix("\\(")
            .and_then(|t| t.strip_suffix("\\)"))
        {
            inner.trim()
        } else if let Some(inner) = trimmed
            .strip_prefix("\\[")
            .and_then(|t| t.strip_suffix("\\]"))
        {
            inner.trim()
        } else if let Some(inner) = trimmed.strip_prefix("**").and_then(|t| t.strip_suffix("**")) {
            inner.trim()
        } else if let Some(inner) = trimmed.strip_prefix('`').and_then(|t| t.strip_suffix('`')) {
            inner.trim()
        } else if trimmed.len() >= 2
            && ((trimmed.starts_with('"') && trimmed.ends_with('"'))
                || (trimmed.starts_with('\'') && trimmed.ends_with('\'')))
        {
            trimmed[1..trimmed.len() - 1].trim()
        } else {
            trimmed
        };
        s = next.to_string();
        if s.len() == prev_len {
            break;
        }
    }
    s
}

/// Remove thousands-separator commas inside numeric literals (`1,000,000` -> `1000000`,
/// `12,345.6` -> `12345.6`) while preserving commas in tuples/lists (`(1, 2, 3)`).
fn strip_thousands_commas(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b','
            && i > 0
            && bytes[i - 1].is_ascii_digit()
            && i + 3 < bytes.len()
            && bytes[i + 1].is_ascii_digit()
            && bytes[i + 2].is_ascii_digit()
            && bytes[i + 3].is_ascii_digit()
            && (i + 4 == bytes.len() || !bytes[i + 4].is_ascii_digit())
        {
            i += 1;
            continue;
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Deterministic canonical normalizer for HLE-Diamond `exactMatch` answers.
///
/// Normalizes outer math/quote delimiters, LaTeX text/font wrappers, spacing macros,
/// thousands-separator commas, trailing sentence periods, whitespace, and Unicode case.
pub fn normalize_hle_exact_answer(raw: &str) -> String {
    let mut s = strip_outer_answer_delimiters(raw);
    for _ in 0..8 {
        let prev = s.clone();
        for cmd in [
            "\\boxed{",
            "\\text{",
            "\\mathrm{",
            "\\mathbf{",
            "\\textbf{",
            "\\textit{",
            "\\mathit{",
            "\\mathcal{",
            "\\mathbb{",
            "\\operatorname{",
            "\\boldsymbol{",
            "\\rm{",
            "\\bf{",
        ] {
            s = unwrap_balanced_latex_cmd(&s, cmd);
        }
        s = strip_outer_answer_delimiters(&s);
        if s == prev {
            break;
        }
    }

    s = s
        .replace("\\displaystyle", "")
        .replace("\\textstyle", "")
        .replace("\\scriptstyle", "")
        .replace("\\left", "")
        .replace("\\right", "")
        .replace("\\dfrac", "\\frac")
        .replace("\\tfrac", "\\frac")
        .replace("\\cdot", "*")
        .replace("\\times", "*")
        .replace("^\\circ", "")
        .replace('°', "")
        .replace("\\%", "%")
        .replace("\\qquad", " ")
        .replace("\\quad", " ")
        .replace("\\,", " ")
        .replace("\\;", " ")
        .replace("\\:", " ")
        .replace("\\!", "")
        .replace("\\ ", " ")
        .replace('∞', "\\infty")
        .replace('π', "\\pi")
        .replace(['−', '–', '—'], "-")
        .replace(['×', '·'], "*")
        .replace('$', "");

    s = strip_thousands_commas(&s);

    // Strip trailing sentence period (e.g. `$\infty$.` -> `\infty`) without breaking `..`
    let trimmed = s.trim();
    let no_dot = if trimmed.ends_with('.') && !trimmed.ends_with("..") {
        trimmed.trim_end_matches('.').trim()
    } else {
        trimmed
    };

    // Collapse internal whitespace and lowercase
    let collapsed = no_dot.split_whitespace().collect::<Vec<_>>().join(" ");
    collapsed.to_lowercase()
}

fn parse_latex_frac(norm: &str) -> Option<(String, String)> {
    let rest = norm.strip_prefix("\\frac{")?;
    let bytes = rest.as_bytes();
    let mut depth = 0usize;
    let mut i = 0usize;
    let mut num_end = None;
    while i < bytes.len() {
        match bytes[i] {
            b'{' => depth += 1,
            b'}' => {
                if depth == 0 {
                    num_end = Some(i);
                    break;
                }
                depth -= 1;
            }
            _ => {}
        }
        i += 1;
    }
    let num_end = num_end?;
    let num = rest[..num_end].trim().to_string();
    let after_num = rest[num_end + 1..].trim_start();
    let den_rest = after_num.strip_prefix('{')?;
    let den_bytes = den_rest.as_bytes();
    let mut depth2 = 0usize;
    let mut j = 0usize;
    let mut den_end = None;
    while j < den_bytes.len() {
        match den_bytes[j] {
            b'{' => depth2 += 1,
            b'}' => {
                if depth2 == 0 {
                    den_end = Some(j);
                    break;
                }
                depth2 -= 1;
            }
            _ => {}
        }
        j += 1;
    }
    let den_end = den_end?;
    if !den_rest[den_end + 1..].trim().is_empty() {
        return None;
    }
    let den = den_rest[..den_end].trim().to_string();
    Some((num, den))
}

/// Parse a normalized HLE exact answer as a finite numeric scalar (supports integers,
/// decimals, scientific notation, `a/b`, and `\frac{a}{b}`).
pub fn parse_hle_numeric(norm: &str) -> Option<f64> {
    let s = norm.trim().replace(' ', "");
    if s.is_empty() || s.contains('%') {
        return None;
    }
    if let Ok(v) = s.parse::<f64>() {
        if v.is_finite() {
            return Some(if v == 0.0 { 0.0 } else { v });
        }
    }
    if let Some(rest) = s.strip_prefix('-') {
        if rest.starts_with("\\frac{") {
            return parse_hle_numeric(rest).map(|v| if v == 0.0 { 0.0 } else { -v });
        }
    }
    if let Some(rest) = s.strip_prefix('+') {
        return parse_hle_numeric(rest);
    }
    if let Some((num_s, den_s)) = parse_latex_frac(&s) {
        let num = parse_hle_numeric(&num_s)?;
        let den = parse_hle_numeric(&den_s)?;
        if den != 0.0 {
            let v = num / den;
            if v.is_finite() {
                return Some(if v == 0.0 { 0.0 } else { v });
            }
        }
    }
    if let Some((a, b)) = s.split_once('/') {
        if !b.contains('/') {
            let num = a.parse::<f64>().ok()?;
            let den = b.parse::<f64>().ok()?;
            if num.is_finite() && den.is_finite() && den != 0.0 {
                let v = num / den;
                if v.is_finite() {
                    return Some(if v == 0.0 { 0.0 } else { v });
                }
            }
        }
    }
    None
}

fn looks_symbolic_math(s: &str) -> bool {
    s.chars().any(|c| {
        c.is_ascii_digit()
            || matches!(c, '\\' | '^' | '_' | '/' | '*' | '+' | '=' | '(' | ')' | '[' | ']')
    })
}

/// Parse a single canonical uppercase option letter `A..=Z` from a cleaned HLE choice payload.
pub fn parse_hle_choice_letter_clean(raw: &str) -> Option<char> {
    let cleaned = strip_latex_wrappers(raw);
    let trimmed = cleaned
        .trim()
        .trim_matches(|c: char| matches!(c, '*' | '`' | '(' | ')' | '[' | ']' | '.' | ':' | ' '));
    let mut chars = trimmed.chars();
    let first = chars.next()?.to_ascii_uppercase();
    if !first.is_ascii_uppercase() {
        return None;
    }
    match chars.next() {
        None => Some(first),
        Some('.' | ')' | ':') => Some(first),
        _ => None,
    }
}

fn extract_first_hle_letter_after_cue(window: &str) -> Option<(char, String)> {
    let trimmed = window.trim_start_matches(|c: char| {
        c.is_whitespace() || matches!(c, '*' | '`' | ':' | '=' | '$' | '\\')
    });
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
    if !ch.is_ascii_uppercase() {
        return None;
    }
    let next_ok = bytes.len() == 1 || !bytes[1].is_ascii_alphanumeric();
    if next_ok {
        return Some((ch, stripped[..1].to_string()));
    }
    None
}

fn parse_standalone_hle_choice_line(line: &str) -> Option<char> {
    let trimmed = line
        .trim()
        .trim_matches(|c: char| matches!(c, '*' | '`' | '$'));
    let trimmed = trimmed.trim();
    if trimmed.len() == 1 {
        let ch = trimmed.chars().next()?.to_ascii_uppercase();
        return ch.is_ascii_uppercase().then_some(ch);
    }
    let bytes = trimmed.as_bytes();
    if bytes.len() == 3
        && ((bytes[0] == b'(' && bytes[2] == b')') || (bytes[0] == b'[' && bytes[2] == b']'))
    {
        let ch = (bytes[1] as char).to_ascii_uppercase();
        return ch.is_ascii_uppercase().then_some(ch);
    }
    if bytes.len() == 2 && matches!(bytes[1], b'.' | b')') {
        let ch = (bytes[0] as char).to_ascii_uppercase();
        return ch.is_ascii_uppercase().then_some(ch);
    }
    None
}

/// Extract an HLE-Diamond multiple-choice letter (`A`..`Z`, since HLE items can have >4 options).
pub fn extract_hle_choice_letter(text: &str) -> (Option<char>, &'static str, String) {
    let stripped = strip_think_tags(text);
    let vis = if stripped.is_empty() {
        text.trim()
    } else {
        stripped.as_str()
    };
    if vis.is_empty() {
        return (None, "empty", String::new());
    }

    // 1. Balanced \boxed{...} (last valid match wins)
    let boxed = find_balanced_boxed(vis);
    for raw in boxed.iter().rev() {
        if let Some(ch) = parse_hle_choice_letter_clean(raw) {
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
            if let Some((ch, raw)) = extract_first_hle_letter_after_cue(window) {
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

    // 3. Standalone letter line at end (e.g. `**K**`, `(G)`, `E.`, `D)`)
    for line in vis.lines().rev() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if let Some(ch) = parse_standalone_hle_choice_line(t) {
            return (Some(ch), "standalone_line", t.to_string());
        }
        break;
    }

    // 4. Explicit parenthesized `(A)`..`(Z)` in last 200 chars
    let tail = tail_chars(vis, 200);
    let tail_bytes = tail.as_bytes();
    let mut last_paren: Option<char> = None;
    for i in 0..tail_bytes.len().saturating_sub(2) {
        if tail_bytes[i] == b'('
            && tail_bytes[i + 2] == b')'
            && tail_bytes[i + 1].is_ascii_uppercase()
        {
            last_paren = Some(tail_bytes[i + 1] as char);
        }
    }
    if let Some(ch) = last_paren {
        return (Some(ch), "paren_letter", format!("({ch})"));
    }

    (None, "unparsed", String::new())
}

/// Extract an HLE-Diamond `exactMatch` answer string from a model response.
pub fn extract_hle_exact_answer(text: &str) -> (Option<String>, &'static str, String) {
    let stripped = strip_think_tags(text);
    let vis = if stripped.is_empty() {
        text.trim()
    } else {
        stripped.as_str()
    };
    if vis.is_empty() {
        return (None, "empty", String::new());
    }

    // 1. Balanced \boxed{...} (last non-empty match wins)
    let boxed = find_balanced_boxed(vis);
    for raw in boxed.iter().rev() {
        let t = raw.trim();
        if !t.is_empty() {
            return (Some(t.to_string()), "boxed", raw.clone());
        }
    }

    // 2. Explicit answer declaration phrases in tail
    let tail = tail_chars(vis, 800);
    let tail_lower = tail.to_ascii_lowercase();
    let cues = [
        "final_answer:",
        "final_answer =",
        "final answer is",
        "final answer:",
        "final answer =",
        "exact answer is",
        "exact answer:",
        "the answer is",
        "answer is",
        "answer:",
        "answer =",
    ];
    let mut best_phrase: Option<(usize, String)> = None;
    for cue in cues {
        let mut from = 0usize;
        while let Some(rel) = tail_lower[from..].find(cue) {
            let abs = from + rel;
            let after = &tail[abs + cue.len()..];
            let line = after.lines().next().unwrap_or(after);
            let cleaned = line
                .trim_start_matches(|c: char| c.is_whitespace() || matches!(c, ':' | '='))
                .trim()
                .trim_end_matches('.')
                .trim();
            if !cleaned.is_empty() && best_phrase.as_ref().is_none_or(|(pos, _)| abs >= *pos) {
                best_phrase = Some((abs, cleaned.to_string()));
            }
            from = abs + cue.len();
        }
    }
    if let Some((_, ans)) = best_phrase {
        return (Some(ans.clone()), "answer_phrase", ans);
    }

    // 3. Concise final non-empty line fallback
    if let Some(last_line) = vis.lines().rev().map(str::trim).find(|l| !l.is_empty()) {
        if last_line.chars().count() <= 120 && !last_line.ends_with('?') {
            let cleaned = strip_outer_answer_delimiters(last_line);
            if !cleaned.is_empty() {
                return (Some(cleaned.clone()), "last_line", last_line.to_string());
            }
        }
    }

    (None, "unparsed", String::new())
}

/// Strictly deterministic HLE-Diamond grader for both `exactMatch` and `multipleChoice`.
pub fn grade_hle_answer(pred: &str, gold: &str, answer_type: Option<&str>) -> bool {
    if answer_type.is_some_and(|t| t.eq_ignore_ascii_case("multipleChoice")) {
        let p = parse_hle_choice_letter_clean(pred);
        let g = parse_hle_choice_letter_clean(gold);
        return match (p, g) {
            (Some(pc), Some(gc)) => pc == gc,
            _ => pred.trim().eq_ignore_ascii_case(gold.trim()),
        };
    }

    let p_norm = normalize_hle_exact_answer(pred);
    let g_norm = normalize_hle_exact_answer(gold);
    if p_norm.is_empty() || g_norm.is_empty() {
        return false;
    }
    if p_norm == g_norm {
        return true;
    }
    // Space-insensitive match for symbolic/mathematical expressions (e.g. `2 \pi` vs `2\pi`)
    if looks_symbolic_math(&p_norm) && looks_symbolic_math(&g_norm) {
        let p_compact: String = p_norm.chars().filter(|c| !c.is_whitespace()).collect();
        let g_compact: String = g_norm.chars().filter(|c| !c.is_whitespace()).collect();
        if p_compact == g_compact {
            return true;
        }
    }
    // Strict numeric equivalence (e.g. `0.5` == `1/2` == `\frac{1}{2}`, `1,000` == `1000.0`)
    if let (Some(pv), Some(gv)) = (parse_hle_numeric(&p_norm), parse_hle_numeric(&g_norm)) {
        let tol = 1e-9 * pv.abs().max(gv.abs()).max(1.0);
        if (pv - gv).abs() <= tol {
            return true;
        }
    }
    false
}

/// Heuristic detecting mathematical / computational / quantitative HLE-Diamond questions
/// eligible for blind sandboxed Python verification (never touches gold answers).
pub fn is_hle_verifiable_question(question: &str) -> bool {
    if is_gpqa_calculation_question(question) {
        return true;
    }
    let lower = question.to_ascii_lowercase();
    let has_latex = question.contains("\\begin{")
        || question.contains("\\sum")
        || question.contains("\\int")
        || question.contains("\\prod")
        || question.contains("\\lim")
        || question.contains("\\binom")
        || question.contains("\\pmod");
    let has_quant_kw = [
        "polynomial",
        "matrix",
        "determinant",
        "eigenvalue",
        "prime",
        "modulo",
        "remainder",
        "divisor",
        "factorial",
        "fraction",
        "equation",
        "integral",
        "derivative",
        "combinator",
        "graph",
        "recurrence",
        "sequence",
        "series",
        "algorithm",
        "complexity",
        "circuit",
        "qubit",
        "differential equation",
        "manifold",
        "homology",
        "cohomology",
        "expected value",
        "variance",
    ]
    .iter()
    .any(|kw| lower.contains(kw));
    has_latex || has_quant_kw
}

fn extract_hle_prediction(
    content: &str,
    reasoning: &str,
    answer_type: Option<&str>,
) -> (Option<String>, String, String) {
    if answer_type.is_some_and(|t| t.eq_ignore_ascii_case("multipleChoice")) {
        let (p, m, r) = extract_hle_choice_letter(content);
        if let Some(ch) = p {
            (Some(ch.to_string()), m.to_string(), r)
        } else if !reasoning.is_empty() {
            let (p2, m2, r2) = extract_hle_choice_letter(reasoning);
            (p2.map(|c| c.to_string()), format!("reasoning_{m2}"), r2)
        } else {
            (None, m.to_string(), r)
        }
    } else {
        let (p, m, r) = extract_hle_exact_answer(content);
        if let Some(ans) = p {
            (Some(ans), m.to_string(), r)
        } else if !reasoning.is_empty() {
            let (p2, m2, r2) = extract_hle_exact_answer(reasoning);
            (p2, format!("reasoning_{m2}"), r2)
        } else {
            (None, m.to_string(), r)
        }
    }
}

fn majority_vote_hle(votes: &[Option<String>], answer_type: Option<&str>) -> Option<String> {
    if answer_type.is_some_and(|t| t.eq_ignore_ascii_case("multipleChoice")) {
        return majority_vote(votes);
    }
    let mut counts: HashMap<String, (usize, usize, String)> = HashMap::new();
    for (idx, v) in votes.iter().enumerate() {
        if let Some(ans) = v.as_deref() {
            let key = normalize_hle_exact_answer(ans);
            if key.is_empty() {
                continue;
            }
            counts
                .entry(key)
                .and_modify(|(c, _, _)| *c += 1)
                .or_insert_with(|| (1, idx, ans.to_string()));
        }
    }
    counts
        .into_iter()
        .max_by(|(a_k, (a_cnt, a_first, _)), (b_k, (b_cnt, b_first, _))| {
            a_cnt
                .cmp(b_cnt)
                .then_with(|| b_first.cmp(a_first))
                .then_with(|| b_k.cmp(a_k))
        })
        .map(|(_, (_, _, rep))| rep)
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
        QaSuite::Aime2025 => true,
        QaSuite::Gpqa => is_gpqa_calculation_question(blind_question),
        QaSuite::HleDiamond => is_hle_verifiable_question(blind_question),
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
    let unanimous = votes.len() == majority_k
        && votes.iter().all(|v| v.as_deref() == Some(first));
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

    python_blocks
        .pop()
        .or_else(|| generic_blocks.pop())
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

    let search = crate::exe::search_path();
    let path_env = if search.is_empty() {
        std::ffi::OsString::from("/usr/local/bin:/usr/bin:/bin")
    } else {
        search
    };

    let mut cmd = tokio::process::Command::from(crate::exe::confined(
        "python3",
        &path_env,
        tmp_dir.path(),
    ));
    cmd.arg(&script_path)
        .current_dir(tmp_dir.path())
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
                let _ = tokio::task::spawn_blocking(move || killpg_terminate_and_reap(p, 100)).await;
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
                "You are a world-leading computational scientist and mathematician. Write a clean, \
                 self-contained Python 3 verification script (using standard library \
                 math/fractions/itertools/decimal/cmath, or sympy/numpy/scipy if installed) to \
                 independently compute, check small cases, and verify the problem from first principles. \
                 Never assume prior candidate answers are right.",
            ),
            ChatMessage::user(format!(
                "Problem:\n{blind_question}\n\n\
                 Candidate answer(s) from prior reasoning branch(es): {cand_list}\n\n\
                 Write a self-contained Python 3 verification script inside a single ```python ... ``` \
                 code block that:\n\
                 1. Independently verifies equations, calculations, algebraic identities, or small cases.\n\
                 2. Uses exact arithmetic where possible to avoid rounding errors.\n\
                 3. Tests candidate answer(s) {cand_list} and computes the verified final answer.\n\
                 4. Finishes in well under 10 seconds and prints the verified answer clearly (e.g. `VERIFIED_ANSWER: <answer>`)."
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
    let is_hle_mc = suite == QaSuite::HleDiamond
        && answer_type.is_some_and(|t| t.eq_ignore_ascii_case("multipleChoice"));
    let sys_prompt = match suite {
        QaSuite::Aime2025 => AIME2025_SYSTEM_PROMPT,
        QaSuite::Gpqa => GPQA_SYSTEM_PROMPT,
        QaSuite::HleDiamond if is_hle_mc => HLE_MC_SYSTEM_PROMPT,
        QaSuite::HleDiamond => HLE_EXACT_SYSTEM_PROMPT,
    };
    let format_reminder = match suite {
        QaSuite::Aime2025 => "Put ONLY the single verified integer in [0, 999] inside \\boxed{} at the end.",
        QaSuite::Gpqa => "Put ONLY the single verified choice letter inside \\boxed{A}, \\boxed{B}, \\boxed{C}, or \\boxed{D} at the end.",
        QaSuite::HleDiamond if is_hle_mc => "Put ONLY the single verified option letter inside \\boxed{...} at the end.",
        QaSuite::HleDiamond => "Put ONLY the exact verified final answer inside \\boxed{...} at the end.",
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
        timeout,
            tools: None,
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
    let sandbox = execute_verification_python_sandbox(
        &script,
        Duration::from_secs(VERIFY_CODE_TIMEOUT_SECS),
    )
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
        timeout,
            tools: None,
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

    let (pred_opt, method, raw_ext) = match args.suite {
        QaSuite::Aime2025 => {
            let (p, m, r) = extract_aime_int(&adj_out.content);
            if let Some(v) = p {
                (Some(v.to_string()), m.to_string(), r)
            } else if !adj_out.reasoning.is_empty() {
                let (p2, m2, r2) = extract_aime_int(&adj_out.reasoning);
                (p2.map(|v| v.to_string()), format!("reasoning_{m2}"), r2)
            } else {
                (None, m.to_string(), r)
            }
        }
        QaSuite::Gpqa => {
            let (p, m, r) = extract_gpqa_letter(&adj_out.content);
            if let Some(ch) = p {
                (Some(ch.to_string()), m.to_string(), r)
            } else if !adj_out.reasoning.is_empty() {
                let (p2, m2, r2) = extract_gpqa_letter(&adj_out.reasoning);
                (p2.map(|c| c.to_string()), format!("reasoning_{m2}"), r2)
            } else {
                (None, m.to_string(), r)
            }
        }
        QaSuite::HleDiamond => {
            extract_hle_prediction(&adj_out.content, &adj_out.reasoning, answer_type)
        }
    };
    res.pred = pred_opt;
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
    text_only: bool,
    skipped_multimodal: usize,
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
        text_only,
        skipped_multimodal,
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
            let is_mc = item
                .answer_type
                .as_deref()
                .is_some_and(|t| t.eq_ignore_ascii_case("multipleChoice"));
            if is_mc {
                (
                    HLE_MC_SYSTEM_PROMPT.to_string(),
                    format!(
                        "{}\n\nProvide ONLY the exact final option letter inside \\boxed{{...}} at the end of your response.",
                        item.question
                    ),
                    item.gold.clone(),
                    None,
                )
            } else {
                (
                    HLE_EXACT_SYSTEM_PROMPT.to_string(),
                    format!(
                        "{}\n\nProvide ONLY your exact final answer inside \\boxed{{...}} at the end of your response.",
                        item.question
                    ),
                    item.gold.clone(),
                    None,
                )
            }
        }
    };

    if args.dry_run {
        return QaBenchRecord {
            id: item.id.clone(),
            task_id: item.id.clone(),
            suite: args.suite.as_str().to_string(),
            group: item.group.clone(),
            answer_type: item.answer_type.clone(),
            raw_subject: item.raw_subject.clone(),
            partition: item.partition.clone(),
            gold: item.gold.clone(),
            presented_gold: Some(presented_gold),
            pred: None,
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
            timeout,
                tools: None,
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
            methods.push("error".to_string());
            raws.push(String::new());
            continue;
        }

        let (pred_opt, method, raw_ext) = match args.suite {
            QaSuite::Aime2025 => {
                let (p, m, r) = extract_aime_int(&out.content);
                if let Some(v) = p {
                    (Some(v.to_string()), m.to_string(), r)
                } else if !out.reasoning.is_empty() {
                    let (p2, m2, r2) = extract_aime_int(&out.reasoning);
                    (p2.map(|v| v.to_string()), format!("reasoning_{m2}"), r2)
                } else {
                    (None, m.to_string(), r)
                }
            }
            QaSuite::Gpqa => {
                let (p, m, r) = extract_gpqa_letter(&out.content);
                if let Some(ch) = p {
                    (Some(ch.to_string()), m.to_string(), r)
                } else if !out.reasoning.is_empty() {
                    let (p2, m2, r2) = extract_gpqa_letter(&out.reasoning);
                    (p2.map(|c| c.to_string()), format!("reasoning_{m2}"), r2)
                } else {
                    (None, m.to_string(), r)
                }
            }
            QaSuite::HleDiamond => extract_hle_prediction(
                &out.content,
                &out.reasoning,
                item.answer_type.as_deref(),
            ),
        };
        votes.push(pred_opt);
        methods.push(method);
        raws.push(raw_ext);
    }

    let pre_verify_pred = if k == 1 {
        votes.first().cloned().flatten()
    } else if args.suite == QaSuite::HleDiamond {
        majority_vote_hle(&votes, item.answer_type.as_deref())
    } else {
        majority_vote(&votes)
    };
    let winning_idx = pre_verify_pred
        .as_deref()
        .and_then(|fp| votes.iter().position(|v| v.as_deref() == Some(fp)))
        .unwrap_or(0);
    let mut final_pred = pre_verify_pred.clone();
    let mut extract_method = if k > 1 {
        format!(
            "majority_{k}({})",
            methods.get(winning_idx).map(String::as_str).unwrap_or("unparsed")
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

    if should_run_verify_code(args.verify_code, args.suite, &user_prompt, k, &votes, all_errored) {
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
            verify_code_flipped = pre_verify_pred.as_deref() != Some(adj_pred.as_str());
            final_pred = Some(adj_pred);
            extract_method = format!("verify_code({})", vc.method);
            raw_extracted = vc.raw;
        }
    }

    let passed = if all_errored {
        false
    } else {
        match args.suite {
            QaSuite::Aime2025 | QaSuite::Gpqa => {
                final_pred.as_deref() == Some(presented_gold.as_str())
            }
            QaSuite::HleDiamond => final_pred.as_deref().is_some_and(|pred| {
                grade_hle_answer(pred, &presented_gold, item.answer_type.as_deref())
            }),
        }
    };

    QaBenchRecord {
        id: item.id.clone(),
        task_id: item.id.clone(),
        suite: args.suite.as_str().to_string(),
        group: item.group.clone(),
        answer_type: item.answer_type.clone(),
        raw_subject: item.raw_subject.clone(),
        partition: item.partition.clone(),
        gold: item.gold.clone(),
        presented_gold: Some(presented_gold),
        pred: final_pred,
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
    let loaded = load_qa_dataset_with_options(&args.dataset, args.suite, args.text_only)?;
    let mut items = loaded.items;
    let dataset_sha256 = loaded.sha256;
    let skipped_multimodal = loaded.skipped_multimodal;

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
        args.suite.default_max_tokens_for_effort(&args.effort)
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
            let rec =
                evaluate_qa_item(client.clone(), url.clone(), args_arc.clone(), item, max_tokens)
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
        Some(compare_benchmark_jsonls(&args.out_jsonl, base_path, 2000, 42)?)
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
        args.text_only,
        skipped_multimodal,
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
            "bench qa:{} (dry-run) | parsed={} skipped_multimodal={} groups={} majority_k={} shuffle={} text_only={} | api_calls={}",
            summary.suite,
            summary.total_questions,
            summary.skipped_multimodal,
            summary.by_group.len(),
            summary.majority_k,
            summary.shuffle_choices,
            summary.text_only,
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
