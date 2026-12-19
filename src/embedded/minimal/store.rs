//! Session persistence separating mutable model-owned working context
//! (`working_context.json`) from the append-only immutable audit transcript
//! (`audit_transcript.jsonl`) and deterministic output spill directory (`scratch/`).

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;

use crate::root::Root;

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

    /// If the model edited `$GEN_HISTORY_FILE` during a shell call (accepting
    /// either a `WorkingContext` object or a plain JSON message array), reload
    /// `ctx.messages` while keeping index 0's static system prompt intact for
    /// prefix-cache stability. Returns `true` if modified.
    pub fn sync_model_history_edit(&self, ctx: &mut WorkingContext, before: &[u8]) -> bool {
        let Ok(after) = std::fs::read(&self.working_context_path) else {
            return false;
        };
        if after == before {
            return false;
        }
        let parsed: Option<Vec<Value>> = serde_json::from_slice::<WorkingContext>(&after)
            .ok()
            .map(|wc| wc.messages)
            .or_else(|| serde_json::from_slice::<Vec<Value>>(&after).ok());
        let Some(mut msgs) = parsed else {
            return false;
        };
        if msgs.is_empty() {
            return false;
        }
        let sys = ctx.messages.first().cloned();
        if let Some(s) = sys {
            let keeps_sys = msgs.first().is_some_and(|m| m == &s);
            if !keeps_sys {
                msgs.insert(0, s);
            }
        }
        ctx.messages = msgs;
        true
    }
}

/// Exponential backoff schedule for transient HTTP retries (500ms, 1s, 2s, 4s).
pub const HTTP_RETRY_BACKOFFS_MS: [u64; 4] = [500, 1_000, 2_000, 4_000];

/// Whether an HTTP status code represents a transient upstream fault that
/// should be retried with bounded exponential backoff (never 400/401/403/404).
pub fn is_retryable_http_status(code: u16) -> bool {
    matches!(code, 429 | 500 | 502 | 503 | 504)
}

// Some proxies return a JSON error with a successful HTTP status. Only
// replay explicit transient failures without output or reported usage.
fn embedded_failure(body: &str) -> Option<u16> {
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
/// broken body, or transient connect/request failure).
fn is_retryable_transport_error(err: &reqwest::Error) -> bool {
    err.is_timeout() || err.is_connect() || err.is_body() || err.is_request()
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
/// retries (`500ms, 1s, 2s, 4s`) on transient HTTP `429`/`502`/`503`/`504` and
/// transport errors. Non-retryable client errors (`400`/`401`/`403`/`404`)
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

pub(super) async fn send_http_with_backoff_headers(
    http: &reqwest::Client,
    url: &str,
    token: &str,
    org: Option<&str>,
    extra_headers: &[(String, String)],
    body_json: &str,
    backoffs_ms: &[u64],
) -> Result<(u16, String, Vec<(String, String)>)> {
    let mut attempt = 0usize;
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
                match resp.text().await {
                    Ok(text) => {
                        let code = if (200..300).contains(&code) {
                            embedded_failure(&text).unwrap_or(code)
                        } else {
                            code
                        };
                        if (is_retryable_http_status(code)
                            || is_retryable_malformed_json_body(code, &text))
                            && attempt < backoffs_ms.len()
                        {
                            tokio::time::sleep(std::time::Duration::from_millis(
                                backoffs_ms[attempt],
                            ))
                            .await;
                            attempt += 1;
                            continue;
                        }
                        return Ok((code, text, resp_headers));
                    }
                    Err(err) if is_retryable_transport_error(&err) && attempt < backoffs_ms.len() => {
                        tokio::time::sleep(std::time::Duration::from_millis(backoffs_ms[attempt]))
                            .await;
                        attempt += 1;
                    }
                    Err(err) => {
                        return Err(err).context("reading model response body");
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

/// Format the concise Hanzo Gen 1-line execution meter appended after tool output:
/// `[meter] turn=N in=X out=Y [cached=C] ctx=P% elapsed=Zs`.
pub fn format_live_meter(
    turn: u64,
    input_tokens: u64,
    output_tokens: u64,
    cached_tokens: u64,
    context_bytes: usize,
    context_budget_bytes: usize,
    elapsed_secs: u64,
) -> String {
    let ctx_pct = context_bytes
        .saturating_mul(100)
        .checked_div(context_budget_bytes)
        .unwrap_or(0)
        .min(100);
    if cached_tokens > 0 {
        format!(
            "[meter] turn={turn} in={input_tokens} out={output_tokens} cached={cached_tokens} ctx={ctx_pct}% elapsed={elapsed_secs}s"
        )
    } else {
        format!(
            "[meter] turn={turn} in={input_tokens} out={output_tokens} ctx={ctx_pct}% elapsed={elapsed_secs}s"
        )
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
}
