//! Native `gen app-server` (and `gen serve`) JSON-RPC 2.0 over stdio server.
//!
//! Enables `hanzoai/dev` (t3.codes UI) and any JSON-RPC client to drive the
//! native in-process `hanzo-gen` engine directly without requiring an external
//! `dev` or `codex` binary.

use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::sync::{mpsc, watch, Mutex};

use crate::backend::{effective_sandbox_mode, Approval};
use crate::embedded::minimal::SessionStore;
use crate::exec::parse_config_overrides;
use crate::host::{self, Host};
use crate::reasoning::ReasoningEffort;
use crate::root::Root;
use crate::routing::DEFAULT_MODEL;
use crate::settings::Settings;

mod turn;

/// Parsed CLI options for `gen app-server` / `gen serve`.
#[derive(Debug, Clone)]
pub struct AppServerConfig {
    pub default_cwd: PathBuf,
    pub default_model: Option<String>,
    pub api_override: Option<String>,
    pub brand: String,
    pub config_overrides: Vec<String>,
}

impl Default for AppServerConfig {
    fn default() -> Self {
        Self {
            default_cwd: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            default_model: None,
            api_override: None,
            brand: host::BRAND.to_string(),
            config_overrides: Vec::new(),
        }
    }
}

fn print_help() {
    println!(
        "\
gen app-server / gen serve — native JSON-RPC 2.0 stdio server backed by hanzo-gen

USAGE:
  gen app-server [OPTIONS]
  gen serve [OPTIONS]

OPTIONS:
  -C, --cwd <DIR>            Default workspace directory for new threads
  -m, --model <MODEL>        Default model id
      --api <URL>            Override Hanzo gateway / OpenAI-compatible API URL
      --brand <BRAND>        Auth brand (default: hanzo)
  -c, --config <KEY=VALUE>   Config override (repeatable)
  -h, --help                 Print help"
    );
}

/// Parse `gen app-server` / `gen serve` CLI arguments.
pub fn parse_args(args: &[String]) -> Result<Option<AppServerConfig>> {
    let mut cfg = AppServerConfig::default();
    let mut i = 0;
    let next_val = |idx: &mut usize, flag: &str| -> Result<String> {
        *idx += 1;
        args.get(*idx)
            .cloned()
            .ok_or_else(|| anyhow!("{flag} requires a value"))
    };

    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => {
                print_help();
                return Ok(None);
            }
            "-C" | "--cwd" | "--cd" => cfg.default_cwd = PathBuf::from(next_val(&mut i, a)?),
            "-m" | "--model" => cfg.default_model = Some(next_val(&mut i, a)?),
            "--api" => cfg.api_override = Some(next_val(&mut i, a)?),
            "--brand" => cfg.brand = next_val(&mut i, a)?,
            "-c" | "--config" => cfg.config_overrides.push(next_val(&mut i, a)?),
            "--listen" => {
                let _ = next_val(&mut i, a)?;
            }
            other => {
                if let Some(v) = other
                    .strip_prefix("--cwd=")
                    .or_else(|| other.strip_prefix("-C="))
                {
                    cfg.default_cwd = PathBuf::from(v);
                } else if let Some(v) = other
                    .strip_prefix("--model=")
                    .or_else(|| other.strip_prefix("-m="))
                {
                    cfg.default_model = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--api=") {
                    cfg.api_override = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--brand=") {
                    cfg.brand = v.to_string();
                } else if let Some(v) = other
                    .strip_prefix("--config=")
                    .or_else(|| other.strip_prefix("-c="))
                {
                    cfg.config_overrides.push(v.to_string());
                } else if other.starts_with("--") {
                    // Tolerate unknown launch flags passed by external UI hosts.
                } else {
                    bail!("unexpected argument `{other}` to `gen app-server`");
                }
            }
        }
        i += 1;
    }
    Ok(Some(cfg))
}

#[derive(Debug, Clone)]
pub(super) struct ThreadState {
    pub(super) id: String,
    pub(super) cwd: PathBuf,
    pub(super) model: String,
    pub(super) approval: Approval,
    pub(super) sandbox: String,
    pub(super) effort: Option<ReasoningEffort>,
    pub(super) instructions: Option<String>,
    pub(super) created_at: i64,
    pub(super) updated_at: i64,
    pub(super) has_started_session: bool,
}

pub(super) struct ActiveTurn {
    pub(super) turn_id: String,
    pub(super) cancel_tx: watch::Sender<bool>,
}

pub(super) struct ServerState {
    pub(super) root: Root,
    pub(super) host: Arc<dyn Host>,
    pub(super) cfg: AppServerConfig,
    pub(super) overrides: crate::exec::ConfigOverrides,
    pub(super) threads: Mutex<HashMap<String, ThreadState>>,
    pub(super) active_turns: Mutex<HashMap<String, ActiveTurn>>,
    pub(super) out_tx: mpsc::UnboundedSender<Value>,
}

pub(super) fn unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

pub(super) fn unix_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn new_thread_id() -> String {
    let mut b = [0u8; 8];
    rand::RngCore::fill_bytes(&mut rand::rngs::OsRng, &mut b);
    let hex: String = b.iter().map(|x| format!("{x:02x}")).collect();
    format!("gen_th_{hex}")
}

fn sandbox_policy_json(mode: &str) -> Value {
    match mode {
        "read-only" | "readOnly" => json!({ "type": "readOnly" }),
        "danger-full-access" | "dangerFullAccess" => json!({ "type": "dangerFullAccess" }),
        _ => json!({
            "type": "workspaceWrite",
            "writableRoots": [],
            "networkAccess": false,
            "excludeTmpdirEnvVar": false,
            "excludeSlashTmp": false,
        }),
    }
}

fn approval_policy_wire(a: Approval) -> &'static str {
    match a {
        Approval::Ask => "on-request",
        Approval::Auto | Approval::Bypass => "never",
    }
}

pub(super) fn parse_approval_override(raw: Option<&Value>, fallback: Approval) -> Approval {
    let Some(s) = raw.and_then(Value::as_str) else {
        return fallback;
    };
    match s {
        "never" => Approval::Auto,
        "on-request" | "untrusted" | "on-failure" | "ask" => Approval::Ask,
        _ => fallback,
    }
}

pub(super) fn parse_sandbox_override(raw: Option<&Value>, fallback: &str) -> String {
    match raw {
        Some(Value::String(s)) => match s.as_str() {
            "readOnly" | "read-only" => "read-only".to_string(),
            "dangerFullAccess" | "danger-full-access" => "danger-full-access".to_string(),
            "workspaceWrite" | "workspace-write" => "workspace-write".to_string(),
            _ => fallback.to_string(),
        },
        Some(Value::Object(map)) => match map.get("type").and_then(Value::as_str) {
            Some("readOnly") => "read-only".to_string(),
            Some("dangerFullAccess") => "danger-full-access".to_string(),
            Some("workspaceWrite") => "workspace-write".to_string(),
            _ => fallback.to_string(),
        },
        _ => fallback.to_string(),
    }
}

fn thread_object_json(t: &ThreadState) -> Value {
    json!({
        "id": t.id,
        "extra": null,
        "sessionId": t.id,
        "forkedFromId": null,
        "parentThreadId": null,
        "preview": "",
        "projectId": null,
        "ephemeral": false,
        "historyMode": "legacy",
        "modelProvider": "hanzo",
        "createdAt": t.created_at,
        "updatedAt": t.updated_at,
        "recencyAt": t.updated_at,
        "status": { "type": "idle" },
        "path": null,
        "cwd": t.cwd.display().to_string(),
        "cliVersion": env!("CARGO_PKG_VERSION"),
        "source": "hanzo-gen",
        "canAcceptDirectInput": true,
        "threadSource": null,
        "agentNickname": null,
        "agentRole": null,
        "gitInfo": null,
        "name": null,
        "turns": [],
    })
}

fn thread_start_response_json(t: &ThreadState) -> Value {
    let cwd_str = t.cwd.display().to_string();
    json!({
        "thread": thread_object_json(t),
        "model": t.model,
        "modelProvider": "hanzo",
        "serviceTier": "default",
        "cwd": cwd_str,
        "runtimeWorkspaceRoots": [cwd_str],
        "instructionSources": [],
        "approvalPolicy": approval_policy_wire(t.approval),
        "approvalsReviewer": "auto_review",
        "sandbox": sandbox_policy_json(&t.sandbox),
        "activePermissionProfile": null,
        "reasoningEffort": t.effort.and_then(ReasoningEffort::codex_wire),
        "multiAgentMode": "explicitRequestOnly",
    })
}

pub(super) fn extract_prompt_from_params(params: &Value) -> Result<String> {
    if let Some(arr) = params.get("input").and_then(Value::as_array) {
        let mut parts = Vec::new();
        for item in arr {
            if let Some(text) = item.get("text").and_then(Value::as_str) {
                if !text.trim().is_empty() {
                    parts.push(text.to_string());
                }
            } else if let Some(s) = item.as_str() {
                if !s.trim().is_empty() {
                    parts.push(s.to_string());
                }
            }
        }
        if !parts.is_empty() {
            return Ok(parts.join("\n"));
        }
    }
    if let Some(p) = params.get("prompt").and_then(Value::as_str) {
        if !p.trim().is_empty() {
            return Ok(p.to_string());
        }
    }
    bail!("turn/start requires non-empty `input` or `prompt`")
}

/// CLI entrypoint for `gen app-server` / `gen serve` using stdio.
pub async fn run_argv(args: &[String], root: Root, host: Arc<dyn Host>) -> Result<()> {
    let Some(cfg) = parse_args(args)? else {
        return Ok(());
    };
    let stdin = BufReader::new(tokio::io::stdin());
    let stdout = tokio::io::stdout();
    run_io(cfg, root, host, stdin, stdout).await
}

/// Run the JSON-RPC 2.0 app-server over arbitrary async reader/writer streams
/// (used by both stdio production entrypoint and in-process tests).
pub async fn run_io<R, W>(
    cfg: AppServerConfig,
    root: Root,
    host: Arc<dyn Host>,
    mut reader: R,
    mut writer: W,
) -> Result<()>
where
    R: AsyncBufRead + Unpin,
    W: AsyncWrite + Unpin + Send + 'static,
{
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<Value>();
    let writer_task = tokio::spawn(async move {
        while let Some(msg) = out_rx.recv().await {
            if let Ok(mut line) = serde_json::to_string(&msg) {
                line.push('\n');
                if writer.write_all(line.as_bytes()).await.is_err() {
                    break;
                }
                let _ = writer.flush().await;
            }
        }
    });

    let overrides = parse_config_overrides(&cfg.config_overrides)?;
    overrides.limits.apply(&mut crate::embedded::minimal::MinimalPolicy::default())?;
    let state = Arc::new(ServerState {
        root,
        host,
        cfg,
        overrides,
        threads: Mutex::new(HashMap::new()),
        active_turns: Mutex::new(HashMap::new()),
        out_tx,
    });

    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line).await?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let msg: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let _ = state.out_tx.send(json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32700, "message": format!("parse error: {e}") }
                }));
                continue;
            }
        };

        let id = msg.get("id").cloned();
        let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
        let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));

        if method.is_empty() || method == "initialized" {
            continue;
        }
        if method == "exit" {
            break;
        }

        let should_shutdown = method == "shutdown";
        let result = dispatch(&state, method, params).await;
        if let Some(req_id) = id {
            let reply = match result {
                Ok(val) => json!({ "jsonrpc": "2.0", "id": req_id, "result": val }),
                Err((code, message)) => json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": { "code": code, "message": message }
                }),
            };
            let _ = state.out_tx.send(reply);
        }
        if should_shutdown {
            break;
        }
    }

    let active: Vec<watch::Sender<bool>> = state
        .active_turns
        .lock()
        .await
        .drain()
        .map(|(_, t)| t.cancel_tx)
        .collect();
    for tx in active {
        let _ = tx.send(true);
    }

    drop(state);
    let _ = writer_task.await;
    Ok(())
}

async fn dispatch(
    state: &Arc<ServerState>,
    method: &str,
    params: Value,
) -> std::result::Result<Value, (i32, String)> {
    match method {
        "initialize" => Ok(handle_initialize(state)),
        "account/read" => handle_account_read(state).await,
        "config/read" => Ok(handle_config_read(state).await),
        "skills/list" => Ok(json!({ "data": [] })),
        "model/list" => Ok(json!({
            "data": crate::catalog::app_server_model_list(),
            "nextCursor": null,
        })),
        "thread/start" => handle_thread_start(state, params).await,
        "thread/resume" => handle_thread_resume(state, params).await,
        "turn/start" => turn::handle_turn_start(state, params).await,
        "turn/interrupt" => turn::handle_turn_interrupt(state, params).await,
        "shutdown" => {
            let active: Vec<watch::Sender<bool>> = state
                .active_turns
                .lock()
                .await
                .drain()
                .map(|(_, t)| t.cancel_tx)
                .collect();
            for tx in active {
                let _ = tx.send(true);
            }
            Ok(json!({}))
        }
        other => Err((-32601, format!("method not found: {other}"))),
    }
}

fn handle_initialize(state: &Arc<ServerState>) -> Value {
    let platform_family = if cfg!(windows) { "windows" } else { "unix" };
    let platform_os = match std::env::consts::OS {
        "macos" => "macos",
        "windows" => "windows",
        _ => "linux",
    };
    json!({
        "userAgent": format!("hanzo-gen/{}", env!("CARGO_PKG_VERSION")),
        "codexHome": state.root.hanzo().join("dev").display().to_string(),
        "platformFamily": platform_family,
        "platformOs": platform_os,
    })
}

async fn effective_api(state: &Arc<ServerState>) -> (String, bool) {
    let profile = state.host.profile().await;
    let api = state
        .cfg
        .api_override
        .clone()
        .or_else(|| state.overrides.base_url.clone())
        .or_else(|| {
            std::env::var("HANZO_API_URL")
                .ok()
                .or_else(|| std::env::var("HANZO_API_BASE").ok())
                .filter(|s| !s.trim().is_empty())
        })
        .unwrap_or(profile.api);
    (api, profile.local)
}

async fn handle_account_read(state: &Arc<ServerState>) -> std::result::Result<Value, (i32, String)> {
    let (api, local) = effective_api(state).await;
    let identity = state.host.account(&state.cfg.brand).await.ok().flatten();
    let has_hanzo_key = state
        .host
        .key(host::Provider::Hanzo)
        .ok()
        .flatten()
        .is_some()
        || std::env::var("HANZO_USER_KEY")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .is_some();
    let has_openai_key = std::env::var("OPENAI_API_KEY")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .is_some();

    if api.contains("hanzo.ai") && (identity.is_some() || has_hanzo_key) {
        return Ok(json!({
            "account": null,
            "requiresOpenaiAuth": false,
        }));
    }
    if identity.is_some()
        || has_hanzo_key
        || has_openai_key
        || local
        || crate::native_repl::is_loopback_api(&api)
    {
        return Ok(json!({
            "account": { "type": "apiKey" },
            "requiresOpenaiAuth": false,
        }));
    }
    Ok(json!({
        "account": null,
        "requiresOpenaiAuth": false,
    }))
}

async fn handle_config_read(state: &Arc<ServerState>) -> Value {
    let (api, _) = effective_api(state).await;
    let trimmed = api.trim_end_matches('/');
    let base_url = if trimmed.ends_with("/v1") || trimmed.contains("/v1/") {
        trimmed.to_string()
    } else {
        format!("{trimmed}/v1")
    };
    let settings = Settings::load_readonly(&state.root);
    let model = state
        .cfg
        .default_model
        .clone()
        .or_else(|| state.overrides.model.clone())
        .or(settings.model)
        .unwrap_or_else(|| DEFAULT_MODEL.to_string());
    json!({
        "config": {
            "model": model,
            "model_provider": "hanzo",
            "model_providers": {
                "hanzo": {
                    "base_url": base_url,
                }
            }
        },
        "origins": {},
    })
}

async fn handle_thread_start(
    state: &Arc<ServerState>,
    params: Value,
) -> std::result::Result<Value, (i32, String)> {
    let settings = Settings::load_readonly(&state.root);
    let cwd = params
        .get("cwd")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| state.cfg.default_cwd.clone());
    let model = params
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|m| crate::enso::normalize_enso_model(m).to_string())
        .or_else(|| state.cfg.default_model.clone())
        .or_else(|| state.overrides.model.clone())
        .or(settings.model)
        .unwrap_or_else(|| DEFAULT_MODEL.to_string());
    let approval = parse_approval_override(params.get("approvalPolicy"), Approval::Auto);
    let default_sandbox = effective_sandbox_mode(approval, state.overrides.sandbox_mode.as_deref());
    let sandbox = parse_sandbox_override(params.get("sandbox"), &default_sandbox);
    let effort = params
        .get("effort")
        .or_else(|| params.get("reasoningEffort"))
        .and_then(Value::as_str)
        .and_then(ReasoningEffort::parse)
        .or(state.overrides.effort);
    let instructions = params
        .get("developerInstructions")
        .or_else(|| params.get("baseInstructions"))
        .and_then(Value::as_str)
        .map(String::from)
        .or_else(|| state.overrides.developer_instructions.clone());

    let now = unix_secs();
    let thread = ThreadState {
        id: new_thread_id(),
        cwd,
        model,
        approval,
        sandbox,
        effort,
        instructions,
        created_at: now,
        updated_at: now,
        has_started_session: false,
    };

    let resp = thread_start_response_json(&thread);
    let _ = state.out_tx.send(json!({
        "jsonrpc": "2.0",
        "method": "thread/started",
        "params": { "thread": thread_object_json(&thread) }
    }));
    state.threads.lock().await.insert(thread.id.clone(), thread);
    Ok(resp)
}

async fn handle_thread_resume(
    state: &Arc<ServerState>,
    params: Value,
) -> std::result::Result<Value, (i32, String)> {
    let thread_id = params
        .get("threadId")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| (-32602, "thread/resume requires `threadId`".to_string()))?
        .to_string();

    let mut threads = state.threads.lock().await;
    if let Some(existing) = threads.get_mut(&thread_id) {
        if let Some(cwd) = params
            .get("cwd")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        {
            existing.cwd = PathBuf::from(cwd);
        }
        if let Some(m) = params
            .get("model")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            existing.model = crate::enso::normalize_enso_model(m).to_string();
        }
        existing.updated_at = unix_secs();
        return Ok(thread_start_response_json(existing));
    }

    let persisted = SessionStore::open(&state.root, &thread_id)
        .ok()
        .and_then(|store| store.load_context().ok().flatten())
        .is_some();

    let settings = Settings::load_readonly(&state.root);
    let cwd = params
        .get("cwd")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| state.cfg.default_cwd.clone());
    let model = params
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|m| crate::enso::normalize_enso_model(m).to_string())
        .or_else(|| state.cfg.default_model.clone())
        .or(settings.model)
        .unwrap_or_else(|| DEFAULT_MODEL.to_string());
    let now = unix_secs();
    let thread = ThreadState {
        id: thread_id.clone(),
        cwd,
        model,
        approval: parse_approval_override(params.get("approvalPolicy"), Approval::Auto),
        sandbox: parse_sandbox_override(params.get("sandbox"), "workspace-write"),
        effort: params
            .get("effort")
            .and_then(Value::as_str)
            .and_then(ReasoningEffort::parse),
        instructions: state.overrides.developer_instructions.clone(),
        created_at: now,
        updated_at: now,
        has_started_session: persisted,
    };
    let resp = thread_start_response_json(&thread);
    threads.insert(thread_id, thread);
    Ok(resp)
}
