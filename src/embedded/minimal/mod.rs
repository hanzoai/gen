//! Native Minimal Execution Engine (`--profile minimal` / `adaptive`, `hanzoai/gen#28`).
//!
//! Talks directly to an OpenAI-compatible `/v1/chat/completions` endpoint (Hanzo
//! Gateway, local `hanzod` engine, or direct OpenAI) with **EXACTLY ONE**
//! model-facing tool (`shell` — `bash`/`sh` on Unix, `powershell` on Windows).
//!
//! Core guarantees enforced in code (never left to prompts or MCP filtering):
//! 1. Every serialized JSON model request — initial turn, tool-loop step, session
//!    resume, and post-compaction turn — carries `tools.len() == 1` with `shell`
//!    only, verified pre-flight against the exact JSON bytes sent on the wire.
//! 2. Compact, byte-stable system prompt prefix to maximize prefix-cache hits.
//! 3. Model-owned working context (`working_context.json`, compactable) is stored
//!    separately from the append-only immutable audit log (`audit_transcript.jsonl`).
//! 4. External security boundaries live strictly outside model control: bounded
//!    command timeout ceiling, bounded output with deterministic spill-to-file,
//!    credential-stripped shell environment, workspace path confinement, OS-enforced
//!    read-only sandbox, approval gate, step/cost budgets, and offline fail-closed.

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::path::Path;
use std::time::Duration;

use crate::backend::{Approval, Route, Routing};
use crate::contract::{
    HarnessProfile, HarnessProfileStatus, HarnessVerificationStatus, PLATFORM_SHELL_TOOL_NAME,
};
use crate::event::{harness_profile_payload, Kind, ProfilePhase, Usage};
use crate::reasoning::ReasoningEffort;
use crate::root::Root;
use crate::session::SessionClient;
use crate::supervise::context_overflow;
use crate::zap::{self, ZapAddr, ZapClient};

use super::{EmbeddedAction, EmbeddedTurnResult};

pub mod cli;
pub mod freehand;
pub(crate) mod shell;
mod store;

pub use shell::{
    bound_and_spill_output, clamp_timeout, minimal_tools_json, platform_shell_tool_schema,
    structured_reference_tools_schema, ApprovalFn, CommandGuardFn, MinimalPolicy,
    DEFAULT_COMMAND_TIMEOUT_SECS, DEFAULT_COMPACTION_TRIGGER_BYTES,
    DEFAULT_MAX_COMMAND_TIMEOUT_SECS, DEFAULT_MAX_OUTPUT_BYTES, DEFAULT_MAX_STEPS,
    HARD_MAX_COMMAND_TIMEOUT_SECS,
};
pub use store::{format_live_meter, SessionStore, WorkingContext};

/// Maximum automatic compactions per turn on provider context-overflow errors.
const MAX_OVERFLOW_COMPACTIONS: u32 = 3;

/// Compact, byte-stable system prompt for native minimal mode.
///
/// Kept deliberately short and invariant (no timestamps, session ids, or mutable
/// tool catalogs) to preserve KV / prompt prefix-cache efficiency across turns,
/// session resumes, and post-compaction continuations.
pub const MINIMAL_SYSTEM_PROMPT: &str = "\
Runtime: Hanzo native minimal harness executing inside the workspace directory.

Tool: `shell` — the sole execution tool in this environment (bash/sh on Unix, powershell on Windows). Parameters:
- `command` (string, required): shell command to run.
- `timeout_secs` (integer, optional): per-command timeout in seconds, up to the external runtime ceiling.
- `workdir` (string, optional): workspace-relative subdirectory.

Output & Spill: combined stdout/stderr returns inline up to the runtime byte cap; longer output truncates with a pointer to a scratch spill file.

Working Context & Audit: the active session history is exposed at `$GEN_HISTORY_FILE` as JSON. Edits written to `$GEN_HISTORY_FILE` take effect on the next model turn. A separate append-only runtime audit log records execution outside model context.

Meter: each tool result appends `[meter] turn=N in=X out=Y ctx=P% elapsed=Zs` reporting turn, tokens, context utilization, and elapsed wall time.

Boundaries: workspace containment, sandbox mode, credential stripping, approvals, timeout ceiling, and execution budgets are enforced externally by the runtime.";

/// Build the serialized OpenAI-compatible Chat Completions request body for
/// native minimal mode, along with its verified [`HarnessProfileStatus`].
///
/// Fails closed if the serialized `tools` array violates `model_facing_tool_count == 1`
/// with the platform shell tool exclusively.
pub fn build_verified_minimal_request(
    requested_profile: HarnessProfile,
    model: &str,
    messages: &[Value],
    effort: Option<ReasoningEffort>,
    provider: &str,
    sandbox_mode: &str,
) -> Result<(String, HarnessProfileStatus)> {
    let tools = minimal_tools_json();
    let mut body = json!({
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
    });
    if let Some(level) = effort.and_then(ReasoningEffort::codex_wire) {
        body["reasoning_effort"] = json!(level);
    }

    let serialized = serde_json::to_string(&body).context("serializing minimal model request")?;
    let parsed: Value =
        serde_json::from_str(&serialized).context("verifying serialized minimal model request")?;
    let wire_tools = parsed
        .get("tools")
        .ok_or_else(|| anyhow!("serialized minimal request missing 'tools' array"))?;
    let status = HarnessProfileStatus::from_serialized_native_tools(
        requested_profile,
        wire_tools,
        provider,
        sandbox_mode,
        None,
    );
    if !status.verified_minimal
        || status.verification_status != HarnessVerificationStatus::VerifiedMinimal
        || status.model_facing_tool_count != 1
        || status.tool_names.as_slice() != [PLATFORM_SHELL_TOOL_NAME]
    {
        bail!(
            "native minimal invariant violated on serialized request: tools={:?} count={}",
            status.tool_names,
            status.model_facing_tool_count
        );
    }
    Ok((serialized, status))
}

/// Build an HTTPS client that trusts Mozilla roots, OS native roots (via
/// `rustls-tls-native-roots`), Hanzo's local dev Root CA (`~/.hanzo/up/pki/ca.crt`),
/// and optional `HANZO_CA_BUNDLE` / `SSL_CERT_FILE` PEM bundles.
pub(super) fn build_http_client(no_proxy: bool, timeout: Duration) -> Result<reqwest::Client> {
    let mut builder = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .timeout(timeout)
        .user_agent(concat!("hanzo-gen/", env!("CARGO_PKG_VERSION")));
    if no_proxy {
        builder = builder.no_proxy();
    }
    let mut ca_paths: Vec<std::path::PathBuf> = Vec::new();
    if let Some(ca) = crate::root::Root::user_pki_ca() {
        ca_paths.push(ca);
    }
    for env_key in ["HANZO_CA_BUNDLE", "SSL_CERT_FILE"] {
        if let Ok(p) = std::env::var(env_key) {
            let trimmed = p.trim();
            if !trimmed.is_empty() {
                ca_paths.push(std::path::PathBuf::from(trimmed));
            }
        }
    }
    for path in ca_paths {
        if let Ok(pem) = std::fs::read(&path) {
            if let Ok(certs) = reqwest::Certificate::from_pem_bundle(&pem) {
                for cert in certs {
                    builder = builder.add_root_certificate(cert);
                }
            }
        }
    }
    builder
        .build()
        .context("building HTTP client for native minimal engine")
}

/// Parameters for a single native minimal execution turn.
pub struct MinimalTurnParams<'a> {
    pub root: &'a Root,
    pub cwd: &'a Path,
    pub prompt: &'a str,
    pub instructions: Option<&'a str>,
    pub routing: &'a Route,
    pub model: &'a str,
    pub effort: Option<ReasoningEffort>,
    pub requested_profile: HarnessProfile,
    pub resume_session_id: Option<&'a str>,
    pub policy: MinimalPolicy,
    pub cloud: Option<(&'a SessionClient, &'a str)>,
    pub cancel: Option<tokio::sync::watch::Receiver<bool>>,
    pub learning: Option<&'a crate::learning::SessionLearning>,
}

enum InferenceTransport {
    Zap { client: ZapClient, target: String },
    Http { url: String },
}

struct ResolvedEndpoint {
    transport: InferenceTransport,
    token: String,
    org: Option<String>,
    provider: String,
}

impl ResolvedEndpoint {
    fn zap_client(&self) -> Option<&ZapClient> {
        match &self.transport {
            InferenceTransport::Zap { client, .. } => Some(client),
            InferenceTransport::Http { .. } => None,
        }
    }

    fn describe(&self) -> String {
        match &self.transport {
            InferenceTransport::Zap { client, target } => format!("zap://{:?}{target}", client.addr()),
            InferenceTransport::Http { url } => url.clone(),
        }
    }

    fn is_loopback_http(&self) -> bool {
        let InferenceTransport::Http { url } = &self.transport else {
            return false;
        };
        let Ok(parsed) = reqwest::Url::parse(url) else {
            return false;
        };
        let Some(host) = parsed.host_str() else {
            return false;
        };
        if host.eq_ignore_ascii_case("localhost") {
            return true;
        }
        host.trim_matches(['[', ']'])
            .parse::<std::net::IpAddr>()
            .map(|ip| ip.is_loopback())
            .unwrap_or(false)
    }
}

fn resolve_endpoint(
    root: &Root,
    routing: &Route,
    policy: &MinimalPolicy,
) -> Result<ResolvedEndpoint> {
    match routing {
        Route::Via(Routing::Gateway {
            api, token, org, ..
        }) => {
            let trimmed = api.trim().trim_end_matches('/');
            if trimmed.is_empty() && policy.zap_addr.is_none() {
                bail!("native minimal harness failed closed: empty gateway API URL");
            }
            if let Some(zap_addr) = ZapAddr::discover(
                root,
                trimmed,
                policy.zap_addr.as_ref(),
                zap::env_zap_addr().as_deref(),
            )? {
                return Ok(ResolvedEndpoint {
                    transport: InferenceTransport::Zap {
                        client: ZapClient::new(zap_addr),
                        target: "/v1/chat/completions".to_string(),
                    },
                    token: token.clone(),
                    org: org.clone(),
                    provider: "hanzo-zap-minimal".to_string(),
                });
            }
            let url = if trimmed.ends_with("/v1") || trimmed.contains("/v1/") {
                format!("{trimmed}/chat/completions")
            } else {
                format!("{trimmed}/v1/chat/completions")
            };
            Ok(ResolvedEndpoint {
                transport: InferenceTransport::Http { url },
                token: token.clone(),
                org: org.clone(),
                provider: "hanzo-native-minimal".to_string(),
            })
        }
        // External third-party LLM provider APIs that do not speak ZAP stay strictly on HTTPS+JSON.
        Route::Via(Routing::OpenAI { key }) => {
            let base = policy
                .openai_base_url
                .as_deref()
                .unwrap_or("https://api.openai.com/v1")
                .trim_end_matches('/');
            Ok(ResolvedEndpoint {
                transport: InferenceTransport::Http {
                    url: format!("{base}/chat/completions"),
                },
                token: key.clone(),
                org: None,
                provider: "openai-native-minimal".to_string(),
            })
        }
        Route::Via(Routing::Anthropic { .. }) => {
            bail!(
                "native minimal harness failed closed: direct Anthropic route is not supported \
                 by the OpenAI-compatible native minimal engine (route through Hanzo gateway or OpenAI)"
            )
        }
        Route::FailClosed => {
            bail!(
                "native minimal harness failed closed: offline or missing credential for selected provider"
            )
        }
        Route::Inherit => {
            bail!(
                "native minimal harness failed closed: no authorized model route resolved \
                 (sign in with `hanzo auth login` or configure a local engine endpoint)"
            )
        }
    }
}

fn build_system_prompt(extra_instructions: Option<&str>) -> String {
    match extra_instructions.map(str::trim).filter(|s| !s.is_empty()) {
        Some(extra) => format!("{MINIMAL_SYSTEM_PROMPT}\n\n{extra}"),
        None => MINIMAL_SYSTEM_PROMPT.to_string(),
    }
}

fn new_session_id() -> String {
    let mut b = [0u8; 8];
    rand::RngCore::fill_bytes(&mut rand::rngs::OsRng, &mut b);
    let hex: String = b.iter().map(|x| format!("{x:02x}")).collect();
    format!("min_{hex}")
}

#[allow(clippy::too_many_arguments)]
async fn emit_profile_event(
    phase: ProfilePhase,
    status: &HarnessProfileStatus,
    session_id: &str,
    endpoint: &ResolvedEndpoint,
    store: &SessionStore,
    cloud: Option<(&SessionClient, &str)>,
    profile_events: &mut Vec<Value>,
) {
    let payload = harness_profile_payload(phase, status);
    profile_events.push(payload.clone());
    let _ = store.append_audit(&json!({
        "kind": "harness-profile",
        "phase": phase.as_str(),
        "transport": if endpoint.zap_client().is_some() { "zap" } else { "http" },
        "status": status,
    }));
    if let Some((client, sid)) = cloud {
        let _ = client.harness_profile_event(sid, phase, status).await;
    } else if let Some(zap_client) = endpoint.zap_client() {
        let _ = zap_client
            .send_harness_profile_event(
                session_id,
                &endpoint.token,
                endpoint.org.as_deref(),
                phase,
                status,
            )
            .await;
    }
}

#[allow(clippy::too_many_arguments)]
fn record_policy_denial(
    store: &SessionStore,
    ctx: &mut WorkingContext,
    actions: &mut Vec<EmbeddedAction>,
    policy_violations: &mut u64,
    step: u32,
    call_id: &str,
    tool_name: &str,
    summary: &str,
    denial: String,
) -> Result<()> {
    *policy_violations += 1;
    store.append_audit(&json!({
        "kind": "policy-violation",
        "turn": ctx.turn,
        "step": step,
        "tool": tool_name,
        "reason": denial,
    }))?;
    ctx.messages.push(json!({
        "role": "tool",
        "tool_call_id": call_id,
        "content": denial,
    }));
    actions.push(EmbeddedAction {
        kind: "tool_call".to_string(),
        name: tool_name.to_string(),
        summary: summary.to_string(),
        failed: true,
    });
    Ok(())
}

/// Execute one turn in the verified Native Minimal Execution Engine.
pub async fn run_native_minimal_turn(params: MinimalTurnParams<'_>) -> Result<EmbeddedTurnResult> {
    let endpoint = resolve_endpoint(params.root, params.routing, &params.policy)?;
    let is_resume = params
        .resume_session_id
        .map(str::trim)
        .is_some_and(|s| !s.is_empty());
    let session_id = params
        .resume_session_id
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(new_session_id);

    let store = SessionStore::open(params.root, &session_id)?;
    let system_prompt = build_system_prompt(params.instructions);
    let mut ctx = if is_resume {
        match store.load_context()? {
            Some(existing) => existing,
            None => bail!(
                "cannot resume minimal session '{session_id}': working_context.json not found"
            ),
        }
    } else {
        WorkingContext::new(session_id.clone(), &system_prompt)
    };
    ctx.turn += 1;
    ctx.messages.push(json!({ "role": "user", "content": params.prompt }));
    store.append_audit(&json!({
        "kind": "user",
        "turn": ctx.turn,
        "content": params.prompt,
    }))?;

    let mut profile_events: Vec<Value> = Vec::new();
    let initial_tools = minimal_tools_json();
    let mut latest_status = HarnessProfileStatus::from_serialized_native_tools(
        params.requested_profile,
        &initial_tools,
        &endpoint.provider,
        &params.policy.sandbox_mode,
        None,
    );
    emit_profile_event(
        if is_resume { ProfilePhase::Resume } else { ProfilePhase::Start },
        &latest_status,
        &session_id,
        &endpoint,
        &store,
        params.cloud,
        &mut profile_events,
    )
    .await;

    if (params.policy.force_compact || ctx.estimated_bytes() > params.policy.compaction_trigger_bytes)
        && ctx.compact()
    {
        store.append_audit(&json!({
            "kind": "compaction",
            "turn": ctx.turn,
            "compactions": ctx.compactions,
            "reason": if params.policy.force_compact { "explicit" } else { "byte_budget" },
        }))?;
        emit_profile_event(
            ProfilePhase::Compaction,
            &latest_status,
            &session_id,
            &endpoint,
            &store,
            params.cloud,
            &mut profile_events,
        )
        .await;
    }

    let http = build_http_client(endpoint.is_loopback_http(), Duration::from_secs(180))?;

    let mut actions: Vec<EmbeddedAction> = Vec::new();
    let mut messages_out: Vec<String> = Vec::new();
    let mut tool_calls_total: u64 = 0;
    let mut policy_violations: u64 = 0;
    let mut acc_usage = Usage::default();
    let mut overflow_compactions: u32 = 0;
    let mut step: u32 = 0;
    let run_started = std::time::Instant::now();
    let cancel_rx = params.cancel;

    let make_result = |ok: bool,
                       status: &str,
                       error: Option<String>,
                       session_id: String,
                       messages_out: Vec<String>,
                       actions: Vec<EmbeddedAction>,
                       tool_calls: u64,
                       usage: Usage,
                       profile_status: HarnessProfileStatus,
                       policy_violations: u64,
                       profile_events: Vec<Value>| {
        EmbeddedTurnResult {
            ok,
            status: status.to_string(),
            backend: "native-minimal".to_string(),
            backend_session_id: Some(session_id),
            model: params.model.to_string(),
            text: messages_out.last().cloned(),
            messages: messages_out,
            actions,
            surfaces: Vec::new(),
            tool_calls,
            usage,
            error,
            profile_status: Some(profile_status),
            policy_violations,
            profile_events,
        }
    };

    loop {
        if cancel_rx.as_ref().is_some_and(|rx| *rx.borrow()) {
            store.save_context(&ctx)?;
            return Ok(make_result(
                false,
                "interrupted",
                None,
                session_id,
                messages_out,
                actions,
                tool_calls_total,
                acc_usage,
                latest_status,
                policy_violations,
                profile_events,
            ));
        }

        if let Some(max_cost) = params.policy.max_cost_usd {
            if acc_usage.total_cost_usd.unwrap_or(0.0) > max_cost {
                policy_violations += 1;
                let msg = format!(
                    "budget ceiling exceeded: cost ${:.4} > max ${:.4}",
                    acc_usage.total_cost_usd.unwrap_or(0.0),
                    max_cost
                );
                store.append_audit(&json!({ "kind": "policy-violation", "reason": msg }))?;
                store.save_context(&ctx)?;
                return Ok(make_result(
                    false,
                    "error",
                    Some(msg),
                    session_id,
                    messages_out,
                    actions,
                    tool_calls_total,
                    acc_usage,
                    latest_status,
                    policy_violations,
                    profile_events,
                ));
            }
        }

        let (body_json, verified_status) = build_verified_minimal_request(
            params.requested_profile,
            params.model,
            &ctx.messages,
            params.effort,
            &endpoint.provider,
            &params.policy.sandbox_mode,
        )?;
        latest_status = verified_status;

        let transport_url = match &endpoint.transport {
            InferenceTransport::Http { url } => Some(url.as_str()),
            InferenceTransport::Zap { .. } => None,
        };
        let extra_hdrs: Vec<(String, String)> = params
            .learning
            .map(|sl| sl.inference_http_headers_for_url(transport_url))
            .unwrap_or_default();
        let (status_code, resp_text, resp_headers) = match &endpoint.transport {
            InferenceTransport::Zap { client, target } => {
                let mut headers = vec![
                    ("Content-Type".to_string(), "application/json".to_string()),
                    ("X-Hanzo-Transport".to_string(), "zap".to_string()),
                    (
                        "X-Hanzo-Harness-Profile".to_string(),
                        latest_status.effective_profile.as_str().to_string(),
                    ),
                    (
                        "X-Hanzo-Tool-Count".to_string(),
                        latest_status.model_facing_tool_count.to_string(),
                    ),
                ];
                if !endpoint.token.trim().is_empty() {
                    headers.push(("Authorization".to_string(), format!("Bearer {}", endpoint.token)));
                }
                if extra_hdrs.is_empty() {
                    if let Some(org) = &endpoint.org {
                        headers.push(("X-Org-Id".to_string(), org.clone()));
                    }
                } else {
                    headers.extend(extra_hdrs.iter().cloned());
                }
                let zap_req = zap::Request {
                    method: "POST".to_string(),
                    target: target.clone(),
                    headers,
                    body: body_json.into_bytes(),
                };
                let zap_resp = client.request(&zap_req).await.with_context(|| {
                    format!(
                        "native minimal ZAP request failed (offline fail-closed) to {}",
                        endpoint.describe()
                    )
                })?;
                (
                    zap_resp.status,
                    String::from_utf8_lossy(&zap_resp.body).into_owned(),
                    zap_resp.headers,
                )
            }
            InferenceTransport::Http { url } => {
                store::send_http_with_retry_headers(
                    &http, url, &endpoint.token, endpoint.org.as_deref(), &extra_hdrs, &body_json,
                )
                .await?
            }
        };

        if !(200..300).contains(&status_code) {
            if status_code == 400
                && context_overflow(&resp_text)
                && overflow_compactions < MAX_OVERFLOW_COMPACTIONS
                && ctx.compact()
            {
                overflow_compactions += 1;
                store.append_audit(&json!({
                    "kind": "compaction",
                    "turn": ctx.turn,
                    "compactions": ctx.compactions,
                    "reason": "context_overflow",
                }))?;
                emit_profile_event(
                    ProfilePhase::Compaction,
                    &latest_status,
                    &session_id,
                    &endpoint,
                    &store,
                    params.cloud,
                    &mut profile_events,
                )
                .await;
                continue;
            }
            bail!(
                "native minimal model request failed with status {status_code}: {}",
                crate::stream::cut(resp_text.trim(), 400)
            );
        }
        if let Some(sl) = params.learning {
            sl.verify_served_response_headers(
                resp_headers.iter().map(|(k, v)| (k.as_str(), v.as_str())),
            )?;
        }

        let resp_json: Value =
            serde_json::from_str(&resp_text).context("decoding chat completions response JSON")?;
        if let Some(u) = resp_json.get("usage") {
            accumulate_usage(&mut acc_usage, u);
        }

        let msg = resp_json
            .pointer("/choices/0/message")
            .ok_or_else(|| anyhow!("chat completions response missing choices[0].message"))?;
        let content_text = msg
            .get("content")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let tool_calls = msg
            .get("tool_calls")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();

        if let Some(text) = &content_text {
            messages_out.push(text.clone());
            if let Some((client, sid)) = params.cloud {
                let _ = client
                    .event(sid, Kind::Message, json!({ "role": "assistant", "text": text }))
                    .await;
            }
        }

        if tool_calls.is_empty() {
            ctx.messages.push(json!({
                "role": "assistant",
                "content": content_text.clone().unwrap_or_default(),
            }));
            store.append_audit(&json!({
                "kind": "assistant",
                "turn": ctx.turn,
                "step": step,
                "content": content_text,
            }))?;
            store.save_context(&ctx)?;
            return Ok(make_result(
                true,
                "done",
                None,
                session_id,
                messages_out,
                actions,
                tool_calls_total,
                acc_usage,
                latest_status,
                policy_violations,
                profile_events,
            ));
        }

        step += 1;
        if step > params.policy.max_steps {
            policy_violations += 1;
            let err = format!(
                "step budget ceiling exceeded ({} > max_steps {})",
                step, params.policy.max_steps
            );
            store.append_audit(&json!({ "kind": "policy-violation", "reason": err }))?;
            store.save_context(&ctx)?;
            return Ok(make_result(
                false,
                "error",
                Some(err),
                session_id,
                messages_out,
                actions,
                tool_calls_total,
                acc_usage,
                latest_status,
                policy_violations,
                profile_events,
            ));
        }

        ctx.messages.push(msg.clone());
        store.append_audit(&json!({
            "kind": "assistant-tool-calls",
            "turn": ctx.turn,
            "step": step,
            "tool_calls": tool_calls,
        }))?;

        for (call_idx, tc) in tool_calls.iter().enumerate() {
            let call_id = tc.get("id").and_then(Value::as_str).unwrap_or("call_0");
            let tool_name = tc.pointer("/function/name").and_then(Value::as_str).unwrap_or("");
            let raw_args = tc
                .pointer("/function/arguments")
                .and_then(Value::as_str)
                .unwrap_or("{}");

            if tool_name != PLATFORM_SHELL_TOOL_NAME {
                record_policy_denial(
                    &store,
                    &mut ctx,
                    &mut actions,
                    &mut policy_violations,
                    step,
                    call_id,
                    tool_name,
                    "denied: non-shell tool",
                    format!("policy_violation: tool '{tool_name}' is not permitted in minimal profile; only 'shell' is allowed"),
                )?;
                continue;
            }

            let parsed_args: Value = serde_json::from_str(raw_args).unwrap_or_else(|_| json!({}));
            let command = parsed_args
                .get("command")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let req_timeout = parsed_args.get("timeout_secs").and_then(Value::as_u64);
            let req_workdir = parsed_args.get("workdir").and_then(Value::as_str);
            tool_calls_total += 1;

            if command.is_empty() {
                ctx.messages.push(json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": "error: shell tool requires a non-empty 'command' string",
                }));
                actions.push(EmbeddedAction {
                    kind: "tool_call".to_string(),
                    name: PLATFORM_SHELL_TOOL_NAME.to_string(),
                    summary: "(empty command)".to_string(),
                    failed: true,
                });
                continue;
            }

            if params.policy.approval == Approval::Ask {
                let approved = params
                    .policy
                    .approval_hook
                    .as_ref()
                    .is_some_and(|hook| hook(command));
                if !approved {
                    record_policy_denial(
                        &store,
                        &mut ctx,
                        &mut actions,
                        &mut policy_violations,
                        step,
                        call_id,
                        PLATFORM_SHELL_TOOL_NAME,
                        &crate::stream::cut(command, 160),
                        "policy_violation: command execution denied by external approval policy (--ask)".to_string(),
                    )?;
                    continue;
                }
            }

            if let Some(guard) = &params.policy.command_guard {
                if let Err(reason) = guard(command) {
                    record_policy_denial(
                        &store,
                        &mut ctx,
                        &mut actions,
                        &mut policy_violations,
                        step,
                        call_id,
                        PLATFORM_SHELL_TOOL_NAME,
                        &crate::stream::cut(command, 160),
                        format!("policy_violation: command blocked by guard: {reason}"),
                    )?;
                    continue;
                }
            }

            let workdir = match shell::resolve_workdir(
                params.cwd,
                req_workdir,
                &params.policy.sandbox_mode,
            ) {
                Ok(dir) => dir,
                Err(e) => {
                    record_policy_denial(
                        &store,
                        &mut ctx,
                        &mut actions,
                        &mut policy_violations,
                        step,
                        call_id,
                        PLATFORM_SHELL_TOOL_NAME,
                        &crate::stream::cut(command, 160),
                        format!("policy_violation: {e}"),
                    )?;
                    continue;
                }
            };

            let effective_timeout = clamp_timeout(req_timeout, &params.policy);
            let spill_file = store.spill_path(ctx.turn, step, call_idx);
            let hist_snapshot = store.snapshot_context(&ctx)?;
            let exec = shell::execute_shell_tool(shell::ShellExecRequest {
                root: params.root,
                workspace: params.cwd,
                workdir: &workdir,
                command,
                timeout: effective_timeout,
                policy: &params.policy,
                spill_path: &spill_file,
                history_file: Some(&store.working_context_path),
                session_tmp: Some(&store.tmp_dir),
            })
            .await?;
            if store.sync_model_history_edit(&mut ctx, &hist_snapshot) {
                store.append_audit(&json!({
                    "kind": "context-edited-by-model",
                    "turn": ctx.turn,
                    "step": step,
                    "messages_after": ctx.messages.len(),
                }))?;
            }

            let failed = exec.exit_code != 0 || exec.timed_out;
            let meter_line = format_live_meter(
                ctx.turn,
                acc_usage.input_tokens.unwrap_or(0),
                acc_usage.output_tokens.unwrap_or(0),
                acc_usage.cache_read_tokens.unwrap_or(0),
                ctx.estimated_bytes(),
                params.policy.compaction_trigger_bytes,
                run_started.elapsed().as_secs(),
            );
            let tool_payload = json!({
                "exit_code": exec.exit_code,
                "timed_out": exec.timed_out,
                "timeout_secs": effective_timeout.as_secs(),
                "raw_bytes": exec.raw_bytes,
                "spill_path": exec.spill_path.as_ref().map(|p| p.display().to_string()),
                "output": exec.output,
                "meter": meter_line,
            });
            store.append_audit(&json!({
                "kind": "shell-exec",
                "turn": ctx.turn,
                "step": step,
                "call_id": call_id,
                "command": command,
                "requested_timeout_secs": req_timeout,
                "effective_timeout_secs": effective_timeout.as_secs(),
                "exit_code": exec.exit_code,
                "timed_out": exec.timed_out,
                "raw_bytes": exec.raw_bytes,
                "spill_path": exec.spill_path.as_ref().map(|p| p.display().to_string()),
            }))?;

            if let Some((client, sid)) = params.cloud {
                let _ = client
                    .event(
                        sid,
                        Kind::ToolCall,
                        json!({
                            "name": PLATFORM_SHELL_TOOL_NAME,
                            "id": call_id,
                            "input": { "command": command, "timeout_secs": effective_timeout.as_secs() },
                            "exitCode": exec.exit_code,
                            "isError": failed,
                        }),
                    )
                    .await;
            }

            actions.push(EmbeddedAction {
                kind: "tool_call".to_string(),
                name: PLATFORM_SHELL_TOOL_NAME.to_string(),
                summary: crate::stream::cut(command.lines().next().unwrap_or(""), 240),
                failed,
            });
            ctx.messages.push(json!({
                "role": "tool",
                "tool_call_id": call_id,
                "content": serde_json::to_string(&tool_payload).unwrap_or_default(),
            }));
        }

        if ctx.estimated_bytes() > params.policy.compaction_trigger_bytes && ctx.compact() {
            store.append_audit(&json!({
                "kind": "compaction",
                "turn": ctx.turn,
                "step": step,
                "compactions": ctx.compactions,
                "reason": "byte_budget",
            }))?;
            emit_profile_event(
                ProfilePhase::Compaction,
                &latest_status,
                &session_id,
                &endpoint,
                &store,
                params.cloud,
                &mut profile_events,
            )
            .await;
        }
    }
}

fn accumulate_usage(acc: &mut Usage, u: &Value) {
    let add_opt = |dst: &mut Option<u64>, val: Option<u64>| {
        if let Some(v) = val {
            *dst = Some(dst.unwrap_or(0).saturating_add(v));
        }
    };
    let input = u
        .get("prompt_tokens")
        .or_else(|| u.get("input_tokens"))
        .and_then(Value::as_u64);
    let output = u
        .get("completion_tokens")
        .or_else(|| u.get("output_tokens"))
        .and_then(Value::as_u64);
    let cached = u
        .pointer("/prompt_tokens_details/cached_tokens")
        .or_else(|| u.get("cached_tokens"))
        .or_else(|| u.get("cached_input_tokens"))
        .and_then(Value::as_u64);
    let cost = u
        .get("total_cost_usd")
        .or_else(|| u.get("cost_usd"))
        .and_then(Value::as_f64);

    add_opt(&mut acc.input_tokens, input);
    add_opt(&mut acc.output_tokens, output);
    add_opt(&mut acc.cache_read_tokens, cached);
    acc.num_turns = Some(acc.num_turns.unwrap_or(0) + 1);
    if let Some(c) = cost {
        acc.total_cost_usd = Some(acc.total_cost_usd.unwrap_or(0.0) + c);
    }
}
