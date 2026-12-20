//! Session persistence separating mutable model-owned working context
//! (`working_context.json`) from the append-only immutable audit transcript
//! (`audit_transcript.jsonl`) and deterministic output spill directory (`scratch/`).

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;

use crate::root::Root;

use super::identity::{self, ServedIdentity};
use super::shell::take_utf8_prefix;

/// Model-owned working context stored separately from the immutable audit trail.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkingContext {
    pub session_id: String,
    pub turn: u64,
    pub compactions: u64,
    pub messages: Vec<Value>,
}

impl WorkingContext {
    pub(super) fn new(session_id: String, system_prompt: &str) -> Self {
        Self {
            session_id,
            turn: 0,
            compactions: 0,
            messages: vec![json!({
                "role": "system",
                "content": system_prompt,
            })],
        }
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        serde_json::to_string(&self.messages)
            .map(|s| s.len())
            .unwrap_or(0)
    }

    /// Compact older non-system messages into a deterministic summary checkpoint
    /// while preserving index 0 (the stable system prompt prefix for prefix caching)
    /// and the most recent message(s). Does NOT touch the immutable audit transcript.
    pub fn compact(&mut self) -> bool {
        if self.messages.len() <= 2 {
            return false;
        }
        let system = self.messages[0].clone();
        let tail_keep = if self.messages.len() >= 4 { 2 } else { 1 };
        let split_at = self.messages.len().saturating_sub(tail_keep);
        if split_at <= 1 {
            return false;
        }
        let dropped = &self.messages[1..split_at];
        let mut bullets = Vec::new();
        for msg in dropped {
            let role = msg.get("role").and_then(Value::as_str).unwrap_or("unknown");
            let content = msg
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if !content.is_empty() {
                let excerpt = take_utf8_prefix(content, 160).replace('\n', " ");
                bullets.push(format!("- [{role}] {excerpt}"));
            } else if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
                bullets.push(format!("- [{role}] invoked {} tool call(s)", tcs.len()));
            }
            if bullets.len() >= 8 {
                break;
            }
        }
        self.compactions += 1;
        let summary = format!(
            "[compacted working context #{}: summarized {} earlier message(s); immutable audit log preserved]\n{}",
            self.compactions,
            dropped.len(),
            bullets.join("\n")
        );
        let tail = self.messages[split_at..].to_vec();
        let mut next = Vec::with_capacity(2 + tail.len());
        next.push(system);
        next.push(json!({
            "role": "user",
            "content": summary,
        }));
        next.extend(tail);
        self.messages = next;
        true
    }
}

/// On-disk layout separating mutable working context from immutable audit trail.
pub struct SessionStore {
    pub dir: PathBuf,
    pub context_dir: PathBuf,
    pub working_context_path: PathBuf,
    pub audit_transcript_path: PathBuf,
    pub scratch_dir: PathBuf,
    pub tmp_dir: PathBuf,
}

impl SessionStore {
    pub fn open(root: &Root, session_id: &str) -> Result<Self> {
        let safe: String = session_id
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
            .collect();
        if safe.is_empty() {
            bail!("invalid minimal session id '{session_id}'");
        }
        let dir = root.data().join("minimal-sessions").join(safe);
        let context_dir = dir.join("context");
        let scratch_dir = dir.join("scratch");
        let tmp_dir = scratch_dir.join("tmp");
        std::fs::create_dir_all(&context_dir)
            .with_context(|| format!("creating minimal context dir {}", context_dir.display()))?;
        std::fs::create_dir_all(&tmp_dir)
            .with_context(|| format!("creating minimal session tmp dir {}", tmp_dir.display()))?;
        Ok(Self {
            working_context_path: context_dir.join("working_context.json"),
            audit_transcript_path: dir.join("audit_transcript.jsonl"),
            context_dir,
            scratch_dir,
            tmp_dir,
            dir,
        })
    }

    pub fn load_context(&self) -> Result<Option<WorkingContext>> {
        let path = if self.working_context_path.exists() {
            &self.working_context_path
        } else {
            let legacy = self.dir.join("working_context.json");
            if legacy.exists() {
                let raw = std::fs::read_to_string(&legacy)
                    .context("reading legacy minimal working_context.json")?;
                return Ok(Some(
                    serde_json::from_str(&raw).context("parsing minimal working_context.json")?,
                ));
            }
            &self.working_context_path
        };
        match std::fs::read_to_string(path) {
            Ok(raw) => Ok(Some(
                serde_json::from_str(&raw).context("parsing minimal working_context.json")?,
            )),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e).context("reading minimal working_context.json"),
        }
    }

    pub fn save_context(&self, ctx: &WorkingContext) -> Result<()> {
        let bytes =
            serde_json::to_vec_pretty(ctx).context("serializing minimal working_context.json")?;
        crate::private::write(&self.working_context_path, &bytes)
            .context("writing minimal working_context.json")
    }

    /// Append one immutable audit record to `audit_transcript.jsonl`.
    pub fn append_audit(&self, entry: &Value) -> Result<()> {
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.audit_transcript_path)
            .with_context(|| format!("opening {}", self.audit_transcript_path.display()))?;
        let line = serde_json::to_string(entry).context("serializing audit entry")?;
        writeln!(file, "{line}")
            .with_context(|| format!("appending {}", self.audit_transcript_path.display()))?;
        Ok(())
    }

    pub fn spill_path(&self, turn: u64, step: u32, call_idx: usize) -> PathBuf {
        self.scratch_dir
            .join(format!("spill-t{turn:04}-s{step:04}-c{call_idx:02}.log"))
    }

    /// Snapshot `working_context.json` before shell execution and return its bytes.
    pub fn snapshot_context(&self, ctx: &WorkingContext) -> Result<Vec<u8>> {
        let bytes =
            serde_json::to_vec_pretty(ctx).context("serializing minimal working_context.json")?;
        crate::private::write(&self.working_context_path, &bytes)
            .context("writing minimal working_context.json")?;
        Ok(bytes)
    }

    /// Reload `$GEN_HISTORY_FILE` if the model edited it; revert and return Err if malformed.
    pub fn sync_model_history_edit(&self, ctx: &mut WorkingContext, before: &[u8]) -> std::result::Result<bool, String> {
        let Ok(after) = std::fs::read(&self.working_context_path) else {
            return Ok(false);
        };
        if after == before {
            return Ok(false);
        }
        let parsed: Option<Vec<Value>> = serde_json::from_slice::<WorkingContext>(&after)
            .ok()
            .map(|wc| wc.messages)
            .or_else(|| serde_json::from_slice::<Vec<Value>>(&after).ok());
        let Some(mut msgs) = parsed.filter(|m| !m.is_empty()) else {
            let _ = crate::private::write(&self.working_context_path, before);
            return Err("invalid JSON or empty message array; reverted $GEN_HISTORY_FILE".into());
        };
        if let Some(s) = ctx.messages.first().cloned() {
            if msgs.first() != Some(&s) {
                msgs.insert(0, s);
            }
        }
        ctx.messages = msgs;
        Ok(true)
    }
}

/// Exponential backoff schedule for transient HTTP retries (500ms, 1s, 2s, 4s).
/// Must stay synchronized with `spec/fixtures/retry.json`.
pub const HTTP_RETRY_BACKOFFS_MS: [u64; 4] = [500, 1_000, 2_000, 4_000];
/// Extended rolling-deploy backoff (~60.5s) used for non-loopback remote gateways.
pub const REMOTE_RETRY_BACKOFFS_MS: [u64; 7] = [500, 1_000, 2_000, 4_000, 8_000, 15_000, 30_000];

/// Whether an HTTP status code represents a transient upstream fault that
/// should be retried with bounded exponential backoff (never 400/401/403/404).
pub fn is_retryable_http_status(code: u16) -> bool {
    matches!(code, 429 | 500 | 502 | 503 | 504)
}

// Some proxies return a JSON error with a successful HTTP status. Only
// replay explicit transient failures without output or reported usage.
pub(crate) fn embedded_failure(body: &str) -> Option<u16> {
    let v: Value = serde_json::from_str(body).ok()?;
    if v.get("usage").is_some_and(|u| !u.is_null())
        || v.get("choices").is_some_and(|c| !c.is_null() && c.as_array().is_none_or(|a| !a.is_empty()))
        || v.get("output").is_some()
    {
        return None;
    }
    let err = v.get("error").filter(|e| !e.is_null());
    if err.is_none() && !v["detail"].is_string() {
        return None;
    }
    for code in [v.get("status"), v.pointer("/error/status"), v.pointer("/error/code")].into_iter().flatten() {
        let parsed = code.as_u64().and_then(|n| u16::try_from(n).ok())
            .or_else(|| code.as_str()?.parse::<u16>().ok());
        if let Some(status @ 400..=599) = parsed {
            return Some(status);
        }
    }
    None
}

#[test]
fn embedded_failure_does_not_retry_ambiguous_or_billable_output() {
    assert_eq!(embedded_failure(r#"{"error":{"code":"503"}}"#), Some(503));
    assert_eq!(embedded_failure(r#"{"status":503,"detail":"mount unavailable"}"#), Some(503));
    assert_eq!(embedded_failure(r#"{"status":403,"error":{"code":503}}"#), Some(403));
    for body in [r#"{"choices":[]}"#,r#"{"error":{"code":503},"usage":{"total_tokens":1}}"#,
        r#"{"choices":[{"message":{}}],"error":{"code":503}}"#,r#"{"error":{"code":66039}}"#] {
        assert_eq!(embedded_failure(body), None);
    }
}

/// Whether an HTTP 2xx chat-completions response body is empty or truncated /
/// non-JSON (for example, a mid-stream proxy disconnect or HTML error page
/// returned with HTTP 200) and should be retried with bounded backoff.
pub fn is_retryable_malformed_json_body(code: u16, body: &str) -> bool {
    if !(200..300).contains(&code) {
        return false;
    }
    let trimmed = body.trim();
    trimmed.is_empty() || serde_json::from_str::<Value>(trimmed).is_err()
}

/// Whether a `reqwest` transport error is transient (connection reset, timeout,
/// broken/decoded body, or transient connect/request failure).
fn is_retryable_transport_error(err: &reqwest::Error) -> bool {
    err.is_timeout() || err.is_connect() || err.is_body() || err.is_decode() || err.is_request()
}

#[tokio::test]
async fn gateway_status_in_success_envelope_uses_existing_retry_budget() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1/chat/completions", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        for body in [
            r#"{"status":503,"detail":"mount unavailable"}"#,
            r#"{"choices":[{"message":{"content":"ok"}}]}"#,
            r#"{"error":{"code":403}}"#,
            r#"{"error":{"code":503}}"#,
        ] {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            while !request.ends_with(b"\r\n\r\n{}") {
                assert!(stream.read_buf(&mut request).await.unwrap() > 0);
            }
            let reply = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body);
            stream.write_all(reply.as_bytes()).await.unwrap();
        }
    });
    let http = reqwest::Client::builder().no_proxy().timeout(std::time::Duration::from_secs(3)).build().unwrap();
    let send = |budget| send_http_with_backoff(&http, &url, "", None, "{}", budget);
    let (code, text) = send(&[1]).await.unwrap();
    assert_eq!(code, 200);
    assert!(text.contains("choices"));
    assert_eq!(send(&[1]).await.unwrap().0, 403);
    assert_eq!(send(&[]).await.unwrap().0, 503);
    server.await.unwrap();
}

/// Send an HTTP POST JSON request with up to 4 bounded exponential-backoff
/// retries (`500ms, 1s, 2s, 4s`) on transient HTTP `429`/`500`/`502`/`503`/`504`
/// and transport errors. Non-retryable client errors (`400`/`401`/`403`/`404`)
/// return immediately on the first attempt.
pub(super) async fn send_http_with_retry(
    http: &reqwest::Client,
    url: &str,
    token: &str,
    org: Option<&str>,
    body_json: &str,
) -> Result<(u16, String)> {
    send_http_with_backoff(http, url, token, org, body_json, &HTTP_RETRY_BACKOFFS_MS).await
}

pub(super) async fn send_http_with_backoff(
    http: &reqwest::Client,
    url: &str,
    token: &str,
    org: Option<&str>,
    body_json: &str,
    backoffs_ms: &[u64],
) -> Result<(u16, String)> {
    let (code, body, _) =
        send_http_with_backoff_headers(http, url, token, org, &[], body_json, backoffs_ms).await?;
    Ok((code, body))
}

/// Whether an HTTP response is an OpenAI-compatible Server-Sent Events stream.
pub(super) fn is_sse_response(headers: &[(String, String)], body: &str) -> bool {
    headers.iter().any(|(k, v)| {
        k.eq_ignore_ascii_case("content-type")
            && v.to_ascii_lowercase().contains("text/event-stream")
    }) || body.trim_start().starts_with("data:")
}

/// Reassemble an OpenAI Chat Completions SSE (`text/event-stream`) payload into
/// a canonical non-streaming Chat Completion JSON object so downstream decoding
/// of `choices[0].message.{content,tool_calls}` and `usage` is identical across
/// streaming and non-streaming upstreams.
pub fn reassemble_sse_chat_completion(sse: &str) -> Result<Value> {
    #[derive(Default)]
    struct ToolCallAcc {
        id: String,
        kind: String,
        name: String,
        arguments: String,
    }

    let mut id = String::new();
    let mut model = String::new();
    let mut finish_reason: Option<String> = None;
    let mut content = String::new();
    let mut tool_calls: BTreeMap<usize, ToolCallAcc> = BTreeMap::new();
    let mut usage: Option<Value> = None;
    let mut served_identity: Option<Value> = None;
    let mut chunks_seen = 0usize;
    let mut saw_done = false;

    for raw_line in sse.lines() {
        let line = raw_line.trim_end_matches('\r').trim();
        if line.is_empty() || line.starts_with(':') {
            continue;
        }
        let Some(payload) = line.strip_prefix("data:") else {
            continue;
        };
        let data = payload.trim();
        if data.is_empty() {
            continue;
        }
        if data == "[DONE]" {
            saw_done = true;
            break;
        }
        let chunk: Value =
            serde_json::from_str(data).context("decoding SSE chat completion chunk JSON")?;
        chunks_seen += 1;

        if id.is_empty() {
            if let Some(s) = chunk.get("id").and_then(Value::as_str) {
                id = s.to_string();
            }
        }
        if let Some(s) = chunk.get("model").and_then(Value::as_str) {
            if !s.is_empty() {
                model = s.to_string();
            }
        }
        if let Some(u) = chunk.get("usage") {
            if u.is_object() {
                usage = Some(u.clone());
            }
        }
        if served_identity.is_none() {
            served_identity = chunk.get("served_identity").filter(|v| !v.is_null()).cloned();
        }

        if let Some(choice) = chunk
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
        {
            if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
                finish_reason = Some(fr.to_string());
            }
            if let Some(delta) = choice.get("delta").and_then(Value::as_object) {
                if let Some(c) = delta.get("content").and_then(Value::as_str) {
                    content.push_str(c);
                }
                if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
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
                        if let Some(tc_ty) = tc.get("type").and_then(Value::as_str) {
                            if !tc_ty.is_empty() {
                                acc.kind = tc_ty.to_string();
                            }
                        }
                        if let Some(func) = tc.get("function").and_then(Value::as_object) {
                            if let Some(name) = func.get("name").and_then(Value::as_str) {
                                acc.name.push_str(name);
                            }
                            if let Some(args) = func.get("arguments").and_then(Value::as_str) {
                                acc.arguments.push_str(args);
                            }
                        }
                    }
                }
            } else if let Some(msg) = choice.get("message").and_then(Value::as_object) {
                if let Some(c) = msg.get("content").and_then(Value::as_str) {
                    content.push_str(c);
                }
                if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
                    for (pos, tc) in tcs.iter().enumerate() {
                        let acc = tool_calls.entry(pos).or_default();
                        if let Some(tc_id) = tc.get("id").and_then(Value::as_str) {
                            acc.id = tc_id.to_string();
                        }
                        if let Some(tc_ty) = tc.get("type").and_then(Value::as_str) {
                            acc.kind = tc_ty.to_string();
                        }
                        if let Some(func) = tc.get("function").and_then(Value::as_object) {
                            if let Some(name) = func.get("name").and_then(Value::as_str) {
                                acc.name = name.to_string();
                            }
                            if let Some(args) = func.get("arguments").and_then(Value::as_str) {
                                acc.arguments = args.to_string();
                            }
                        }
                    }
                }
            }
        }
    }

    if chunks_seen == 0 {
        bail!("empty SSE chat completion stream (0 data chunks)");
    }
    if !saw_done && finish_reason.is_none() {
        bail!("truncated SSE chat completion stream (missing finish_reason and [DONE])");
    }

    let mut message = serde_json::Map::new();
    message.insert("role".to_string(), json!("assistant"));
    if content.is_empty() && !tool_calls.is_empty() {
        message.insert("content".to_string(), Value::Null);
    } else {
        message.insert("content".to_string(), json!(content));
    }
    if !tool_calls.is_empty() {
        let assembled: Vec<Value> = tool_calls
            .into_iter()
            .map(|(idx, acc)| {
                let call_id = if acc.id.is_empty() {
                    format!("call_{idx}")
                } else {
                    acc.id
                };
                let kind = if acc.kind.is_empty() {
                    "function".to_string()
                } else {
                    acc.kind
                };
                json!({
                    "id": call_id,
                    "type": kind,
                    "function": {
                        "name": acc.name,
                        "arguments": acc.arguments,
                    }
                })
            })
            .collect();
        message.insert("tool_calls".to_string(), Value::Array(assembled));
    }

    let mut out = serde_json::Map::new();
    if !id.is_empty() {
        out.insert("id".to_string(), json!(id));
    }
    out.insert("object".to_string(), json!("chat.completion"));
    if !model.is_empty() {
        out.insert("model".to_string(), json!(model));
    }
    out.insert(
        "choices".to_string(),
        json!([{
            "index": 0,
            "message": Value::Object(message),
            "finish_reason": finish_reason.unwrap_or_else(|| "stop".to_string()),
        }]),
    );
    if let Some(u) = usage {
        out.insert("usage".to_string(), u);
    }
    if let Some(v) = served_identity {
        out.insert("served_identity".to_string(), v);
    }
    Ok(Value::Object(out))
}

/// The verdict on one HTTP response from the model endpoint.
///
/// `transient` says the response is a fault worth sending again; `reply` is what
/// the caller gets when it is not retried, either because it is final or because
/// the backoff schedule ran out. An SSE stream arrives reassembled into one chat
/// completion. `spec/fixtures/retry.json` is the contract; the Python mirror
/// (`hanzo_gen.retry.judge`) must agree.
pub(crate) struct Judged {
    pub transient: bool,
    pub reply: Result<(u16, String)>,
}

pub(crate) fn judge_response(code: u16, headers: &[(String, String)], text: &str) -> Judged {
    let is_ok = (200..300).contains(&code);
    let is_sse = is_ok && is_sse_response(headers, text);
    let code = if is_ok && !is_sse {
        embedded_failure(text).unwrap_or(code)
    } else {
        code
    };
    if is_retryable_http_status(code) {
        return Judged { transient: true, reply: Ok((code, text.to_string())) };
    }
    if is_sse {
        return match reassemble_sse_chat_completion(text) {
            Ok(assembled) => Judged {
                transient: false,
                reply: serde_json::to_string(&assembled)
                    .context("serializing reassembled SSE completion")
                    .map(|body| (code, body)),
            },
            Err(err) => Judged { transient: true, reply: Err(err) },
        };
    }
    Judged {
        transient: is_retryable_malformed_json_body(code, text),
        reply: Ok((code, text.to_string())),
    }
}

async fn read_response_body_streaming(mut resp: reqwest::Response) -> std::result::Result<String, reqwest::Error> {
    let mut buf = Vec::new();
    while let Some(chunk) = resp.chunk().await? {
        buf.extend_from_slice(&chunk);
    }
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

/// What a stream thrown away for a retry still told us: the id the server gave it, the usage
/// it had already reported and who served it. The model was called, so the turn that paid for it
/// must show it.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct Abandoned {
    pub request_id: Option<String>,
    pub usage: Option<Value>,
    pub served_identity: Option<ServedIdentity>,
}

/// The id and the last usage of a successful (2xx) event stream that was cut off, read from the
/// chunks that arrived. `None` when it is no event stream or no chunk arrived: nothing was called.
pub(crate) fn abandoned_stream(code: u16, headers: &[(String, String)], text: &str) -> Option<Abandoned> {
    if !(200..300).contains(&code) || !is_sse_response(headers, text) {
        return None;
    }
    let chunks: Vec<Value> = text
        .lines()
        .filter_map(|l| l.trim().strip_prefix("data:"))
        .map(str::trim)
        .filter(|d| *d != "[DONE]")
        .filter_map(|d| serde_json::from_str(d).ok())
        .collect();
    let first = chunks.first()?;
    let id = chunks.iter().find_map(|c| c.get("id").filter(|v| v.is_string()).cloned());
    let usage = chunks.iter().rev().find_map(|c| c.get("usage").filter(|u| !u.is_null()).cloned());
    Some(Abandoned {
        request_id: super::protocol::request_id(headers, &serde_json::json!({ "id": id.unwrap_or_else(|| first["id"].clone()) })),
        usage,
        served_identity: chunks.iter().find_map(identity::parse),
    })
}

pub(super) async fn send_http_with_backoff_headers(
    http: &reqwest::Client,
    url: &str,
    token: &str,
    org: Option<&str>,
    extra_headers: &[(String, String)],
    body_json: &str,
    backoffs_ms: &[u64],
) -> Result<(u16, String, Vec<(String, String)>)> {
    let (code, body, headers, _) =
        send_http_attempts(http, url, token, org, extra_headers, body_json, backoffs_ms).await?;
    Ok((code, body, headers))
}

/// As [`send_http_with_backoff_headers`], and the id and usage of every cut-off stream it retried past.
pub(super) async fn send_http_attempts(
    http: &reqwest::Client,
    url: &str,
    token: &str,
    org: Option<&str>,
    extra_headers: &[(String, String)],
    body_json: &str,
    backoffs_ms: &[u64],
) -> Result<(u16, String, Vec<(String, String)>, Vec<Abandoned>)> {
    let mut attempt = 0usize;
    let mut abandoned: Vec<Abandoned> = Vec::new();
    let extra_has_org = extra_headers
        .iter()
        .any(|(k, _)| k.eq_ignore_ascii_case("x-org-id"));
    let extra_has_auth = extra_headers
        .iter()
        .any(|(k, _)| k.eq_ignore_ascii_case("authorization"));
    loop {
        let mut req_builder = http
            .post(url)
            .header("content-type", "application/json")
            .body(body_json.to_string());
        if !extra_has_auth && !token.trim().is_empty() {
            req_builder = req_builder.bearer_auth(token);
        }
        if !extra_has_org {
            if let Some(org) = org {
                req_builder = req_builder.header("X-Org-Id", org);
            }
        }
        for (k, v) in extra_headers {
            req_builder = req_builder.header(k.as_str(), v.as_str());
        }
        match req_builder.send().await {
            Ok(resp) => {
                let code = resp.status().as_u16();
                let resp_headers: Vec<(String, String)> = resp
                    .headers()
                    .iter()
                    .filter_map(|(k, v)| {
                        v.to_str()
                            .ok()
                            .map(|val| (k.as_str().to_string(), val.to_string()))
                    })
                    .collect();
                match read_response_body_streaming(resp).await {
                    Ok(text) => {
                        let judged = judge_response(code, &resp_headers, &text);
                        if judged.transient && attempt < backoffs_ms.len() {
                            abandoned.extend(abandoned_stream(code, &resp_headers, &text));
                            tokio::time::sleep(std::time::Duration::from_millis(
                                backoffs_ms[attempt],
                            ))
                            .await;
                            attempt += 1;
                            continue;
                        }
                        let (code, body) = judged.reply?;
                        return Ok((code, body, resp_headers, abandoned));
                    }
                    Err(_) if attempt < backoffs_ms.len() => {
                        tokio::time::sleep(std::time::Duration::from_millis(backoffs_ms[attempt]))
                            .await;
                        attempt += 1;
                    }
                    Err(err) => {
                        return Err(err).with_context(|| {
                            format!(
                                "reading model response body after {} attempt(s) from {url}",
                                attempt + 1
                            )
                        });
                    }
                }
            }
            Err(err) if is_retryable_transport_error(&err) && attempt < backoffs_ms.len() => {
                tokio::time::sleep(std::time::Duration::from_millis(backoffs_ms[attempt])).await;
                attempt += 1;
            }
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("native minimal request failed (offline fail-closed) to {url}")
                });
            }
        }
    }
}

/// Format the 1-line execution meter (`ctx=P%` when budgeted, else `ctx=~NKt`).
pub fn format_live_meter(
    turn: u64,
    input_tokens: u64,
    output_tokens: u64,
    cached_tokens: u64,
    context_bytes: usize,
    context_budget_bytes: usize,
    elapsed_secs: u64,
) -> String {
    let ctx = if context_budget_bytes > 0 {
        format!("{}%", context_bytes.saturating_mul(100).checked_div(context_budget_bytes).unwrap_or(0).min(100))
    } else {
        let est = context_bytes / 4;
        if est >= 1000 { format!("~{:.1}kt", est as f64 / 1000.0) } else { format!("~{est}t") }
    };
    if cached_tokens > 0 {
        format!("[meter] turn={turn} in={input_tokens} out={output_tokens} cached={cached_tokens} ctx={ctx} elapsed={elapsed_secs}s")
    } else {
        format!("[meter] turn={turn} in={input_tokens} out={output_tokens} ctx={ctx} elapsed={elapsed_secs}s")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn retryable_malformed_json_body_only_triggers_on_invalid_2xx() {
        assert!(is_retryable_malformed_json_body(200, ""));
        assert!(is_retryable_malformed_json_body(200, "   \n  "));
        assert!(is_retryable_malformed_json_body(200, "{\"choices\":["));
        assert!(is_retryable_malformed_json_body(200, "<html>502 Bad Gateway</html>"));
        assert!(!is_retryable_malformed_json_body(200, "{\"choices\":[]}"));
        assert!(!is_retryable_malformed_json_body(400, "bad request"));
        assert!(!is_retryable_malformed_json_body(401, ""));
    }

    #[tokio::test]
    async fn send_http_retries_empty_and_truncated_200_until_valid_json() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = Arc::clone(&hits);

        let srv = tokio::spawn(async move {
            for _ in 0..3 {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = [0u8; 2048];
                let _ = stream.read(&mut buf).await;
                let n = hits_srv.fetch_add(1, Ordering::SeqCst);
                let body = match n {
                    0 => "",
                    1 => "{\"choices\":[{\"message\":",
                    _ => "{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"ok\"}}]}",
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes()).await;
            }
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let url = format!("http://{addr}/v1/chat/completions");
        let (code, text, _) = send_http_with_backoff_headers(
            &client,
            &url,
            "tok",
            None,
            &[],
            "{\"model\":\"enso\"}",
            &[1, 1, 1],
        )
        .await
        .unwrap();

        assert_eq!(code, 200);
        assert_eq!(hits.load(Ordering::SeqCst), 3);
        let parsed: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(parsed["choices"][0]["message"]["content"], "ok");
        srv.abort();
    }

    #[test]
    fn reassemble_sse_handles_content_tool_calls_and_usage() {
        let sse = concat!(
            ": keep-alive\n\n",
            "data: {\"id\":\"chatcmpl_1\",\"model\":\"enso-auto\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Plan: \"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"chatcmpl_1\",\"model\":\"enso-auto\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"run test\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"chatcmpl_1\",\"model\":\"enso-auto\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_abc\",\"type\":\"function\",\"function\":{\"name\":\"sh\",\"arguments\":\"{\\\"cmd\\\":\\\"ec\"}}]},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"chatcmpl_1\",\"model\":\"enso-auto\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"ho ok\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: {\"id\":\"chatcmpl_1\",\"model\":\"enso-auto\",\"choices\":[],\"usage\":{\"prompt_tokens\":120,\"completion_tokens\":34,\"total_tokens\":154}}\n\n",
            "data: [DONE]\n\n"
        );
        let assembled = reassemble_sse_chat_completion(sse).expect("reassemble SSE");
        assert_eq!(assembled["id"], "chatcmpl_1");
        assert_eq!(assembled["model"], "enso-auto");
        assert_eq!(assembled["choices"][0]["message"]["content"], "Plan: run test");
        assert_eq!(assembled["choices"][0]["finish_reason"], "tool_calls");
        let tc = &assembled["choices"][0]["message"]["tool_calls"][0];
        assert_eq!(tc["id"], "call_abc");
        assert_eq!(tc["function"]["name"], "sh");
        assert_eq!(tc["function"]["arguments"], "{\"cmd\":\"echo ok\"}");
        assert_eq!(assembled["usage"]["prompt_tokens"], 120);
        assert_eq!(assembled["usage"]["completion_tokens"], 34);
    }

    #[test]
    fn reassemble_sse_keeps_the_identity_the_stream_stated() {
        let who = r#""served_identity":{"engine":{"checkpoint_sha256":"abababababababababababababababababababababababababababababababab"}}"#;
        let sse = format!(
            "data: {{\"id\":\"c1\",{who},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"hi\"}}}}]}}\n\n\
             data: {{\"id\":\"c1\",{who},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\n\
             data: [DONE]\n\n"
        );
        let assembled = reassemble_sse_chat_completion(&sse).unwrap();
        assert_eq!(
            identity::parse(&assembled).map(|v| v.digest()).as_deref(),
            Some("a12ba28c162361a2a99ae515c311f114a25d189edbe96cbe62b86e5eb013c6ce")
        );
        let silent = reassemble_sse_chat_completion("data: {\"id\":\"c2\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n").unwrap();
        assert!(silent.get("served_identity").is_none(), "a stream that stated none records none");
    }

    #[test]
    fn reassemble_sse_rejects_empty_keepalive_only_stream() {
        let err = reassemble_sse_chat_completion(": ping\n\ndata: [DONE]\n\n")
            .expect_err("empty SSE stream should error");
        assert!(err.to_string().contains("0 data chunks"));
    }

    #[tokio::test]
    async fn send_http_reassembles_sse_on_first_attempt_without_spurious_retry() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = Arc::clone(&hits);

        let srv = tokio::spawn(async move {
            let Ok((mut stream, _)) = listener.accept().await else {
                return;
            };
            let mut buf = [0u8; 2048];
            let _ = stream.read(&mut buf).await;
            hits_srv.fetch_add(1, Ordering::SeqCst);
            let sse = "data: {\"id\":\"s1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                sse.len()
            );
            let _ = stream.write_all(resp.as_bytes()).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let url = format!("http://{addr}/v1/chat/completions");
        let (code, text, _) = send_http_with_backoff_headers(
            &client,
            &url,
            "tok",
            None,
            &[],
            "{\"model\":\"enso\",\"stream\":true}",
            &[1, 1, 1],
        )
        .await
        .unwrap();

        assert_eq!(code, 200);
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        let parsed: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(parsed["choices"][0]["message"]["content"], "hi");
        srv.abort();
    }

    #[test]
    fn reassemble_sse_rejects_truncated_stream_without_done_or_finish_reason() {
        let partial = "data: {\"id\":\"s1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"half\"},\"finish_reason\":null}]}\n\n";
        let err = reassemble_sse_chat_completion(partial)
            .expect_err("truncated SSE stream should trigger retry");
        assert!(err.to_string().contains("truncated SSE"));
    }

    #[tokio::test]
    async fn send_http_retries_truncated_sse_stream_until_complete() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = Arc::clone(&hits);

        let srv = tokio::spawn(async move {
            for _ in 0..2 {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = [0u8; 2048];
                let _ = stream.read(&mut buf).await;
                let n = hits_srv.fetch_add(1, Ordering::SeqCst);
                let sse = if n == 0 {
                    "data: {\"id\":\"s1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"cut\"},\"finish_reason\":null}]}\n\n"
                } else {
                    "data: {\"id\":\"s1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"recovered\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                    sse.len()
                );
                let _ = stream.write_all(resp.as_bytes()).await;
            }
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let url = format!("http://{addr}/v1/chat/completions");
        let (code, text, _) = send_http_with_backoff_headers(
            &client,
            &url,
            "tok",
            None,
            &[],
            "{\"model\":\"zen7\",\"stream\":true}",
            &[1, 1],
        )
        .await
        .unwrap();

        assert_eq!(code, 200);
        assert_eq!(hits.load(Ordering::SeqCst), 2);
        let parsed: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(parsed["choices"][0]["message"]["content"], "recovered");
        srv.abort();
    }

    #[tokio::test]
    async fn a_retried_cut_off_stream_reports_the_id_and_usage_it_had_sent() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = Arc::clone(&hits);
        let srv = tokio::spawn(async move {
            for _ in 0..2 {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = [0u8; 2048];
                let _ = stream.read(&mut buf).await;
                let (extra, sse) = if hits_srv.fetch_add(1, Ordering::SeqCst) == 0 {
                    (
                        "X-Request-Id: req-cut\r\n",
                        "data: {\"id\":\"s1\",\"served_identity\":{\"provider\":{\"model\":\"m\",\"provider\":\"p\"}},\"choices\":[{\"index\":0,\"delta\":{\"content\":\"cut\"}}]}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":40,\"completion_tokens\":7}}\n\n",
                    )
                } else {
                    ("", "data: {\"id\":\"s2\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n{extra}Content-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                    sse.len()
                );
                let _ = stream.write_all(resp.as_bytes()).await;
            }
        });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let url = format!("http://{addr}/v1/chat/completions");
        let (code, _, _, gone) =
            send_http_attempts(&client, &url, "tok", None, &[], "{\"stream\":true}", &[1, 1]).await.unwrap();
        assert_eq!(code, 200);
        assert_eq!(
            gone,
            vec![Abandoned {
                request_id: Some("req-cut".to_string()),
                usage: Some(serde_json::json!({ "prompt_tokens": 40, "completion_tokens": 7 })),
                served_identity: identity::parse(&serde_json::json!({
                    "served_identity": { "provider": { "model": "m", "provider": "p" } }
                })),
            }]
        );
        srv.abort();
    }
}
