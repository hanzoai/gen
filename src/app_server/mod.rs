//! The app server: the JSON-RPC protocol `dev` speaks, answered by the in-process Gen engine.
//! `gen app-server` serves it on stdio; an interactive session serves it on a private socket
//! ([`socket`]) and runs `dev` against it.

use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::AtomicI64;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::sync::{mpsc, oneshot, watch};

use crate::backend::{Approval, Route};
use crate::contract::HarnessProfile;
use crate::embedded::minimal::MinimalPolicy;
use crate::exec::parse_config_overrides;
use crate::host::{self, Host};
use crate::learning::SessionLearning;
use crate::reasoning::ReasoningEffort;
use crate::root::Root;
use crate::session::SessionClient;

/// What a person types while a turn runs, as message content the turn takes.
type Steer = Arc<Mutex<Vec<Value>>>;

mod command;
mod info;
mod items;
pub mod socket;
mod thread;
mod turn;

/// Parsed CLI options for `gen app-server`.
#[derive(Debug, Clone)]
pub struct AppServerConfig {
    pub default_cwd: PathBuf,
    pub default_model: Option<String>,
    pub api_override: Option<String>,
    pub brand: String,
    pub config_overrides: Vec<String>,
    /// The session `hanzo` already resolved, when one is serving its own terminal.
    pub session: Option<Session>,
}

/// Async handle to a cloud session whose registration completes in the
/// background without blocking interactive startup.
#[derive(Clone)]
pub struct CloudLink {
    pub client: SessionClient,
    id: Arc<tokio::sync::OnceCell<String>>,
}

impl CloudLink {
    /// Create an unresolved link whose session id will be populated once
    /// background registration completes.
    pub fn new(client: SessionClient) -> Self {
        Self {
            client,
            id: Arc::new(tokio::sync::OnceCell::new()),
        }
    }

    /// Create an already-resolved link for callers that registered upfront.
    pub fn resolved(client: SessionClient, id: String) -> Self {
        let cell = tokio::sync::OnceCell::new();
        let _ = cell.set(id);
        Self {
            client,
            id: Arc::new(cell),
        }
    }

    /// Return the cloud session id once registration has completed, or `None`
    /// while registration is still pending or failed.
    pub fn session_id(&self) -> Option<&str> {
        self.id.get().map(String::as_str)
    }

    /// Store the registered cloud session id. Subsequent calls are no-ops.
    pub fn set(&self, id: String) {
        let _ = self.id.set(id);
    }
}

/// Thread-safe handle to project-local learning state whose activation and
/// engine restore may complete asynchronously after interactive startup.
#[derive(Clone, Default)]
pub struct SharedLearning {
    inner: Arc<std::sync::RwLock<Option<Arc<SessionLearning>>>>,
}

impl SharedLearning {
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn ready(learning: Arc<SessionLearning>) -> Self {
        Self {
            inner: Arc::new(std::sync::RwLock::new(Some(learning))),
        }
    }

    pub fn get(&self) -> Option<Arc<SessionLearning>> {
        self.inner
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub fn set(&self, learning: Arc<SessionLearning>) {
        *self.inner.write().unwrap_or_else(PoisonError::into_inner) = Some(learning);
    }
}

/// What an interactive session settled before it started serving: its route and model, its
/// permissions and limits, and the cloud session and project memory every turn feeds.
#[derive(Clone)]
pub struct Session {
    pub route: Route,
    pub model: String,
    pub effort: Option<ReasoningEffort>,
    pub approval: Approval,
    pub sandbox: String,
    pub policy: MinimalPolicy,
    pub profile: HarnessProfile,
    pub cloud: Option<CloudLink>,
    pub learning: Option<SharedLearning>,
    pub tally: Arc<Mutex<Tally>>,
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The route holds a credential: it is never printed.
        f.debug_struct("Session").field("model", &self.model).finish_non_exhaustive()
    }
}

/// What the session's turns added up to, for its summary.
#[derive(Debug, Clone, Default)]
pub struct Tally {
    pub thread: Option<String>,
    pub usage: crate::event::Usage,
    pub tool_calls: u64,
}

impl Default for AppServerConfig {
    fn default() -> Self {
        Self {
            default_cwd: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            default_model: None,
            api_override: None,
            brand: host::BRAND.to_string(),
            config_overrides: Vec::new(),
            session: None,
        }
    }
}

fn print_help() {
    println!(
        "\
gen app-server — native JSON-RPC 2.0 stdio server backed by hanzo-gen

USAGE:
  gen app-server [OPTIONS]

OPTIONS:
  -C, --cwd <DIR>            Default workspace directory for new threads
  -m, --model <MODEL>        Default model id
      --api <URL>            Override Hanzo gateway / OpenAI-compatible API URL
      --brand <BRAND>        Auth brand (default: hanzo)
  -c, --config <KEY=VALUE>   Config override (repeatable)
  -h, --help                 Print help"
    );
}

/// Parse `gen app-server` CLI arguments.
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

/// A request that could not be answered: its JSON-RPC code and why.
pub(super) type Fault = (i32, String);
pub(super) type Reply = std::result::Result<Value, Fault>;

pub(super) fn invalid(why: impl Into<String>) -> Fault {
    (-32602, why.into())
}

pub(super) fn failed(why: impl std::fmt::Display) -> Fault {
    (-32000, why.to_string())
}

/// A string parameter that is present and not blank.
pub(super) fn param<'a>(params: &'a Value, key: &str) -> Option<&'a str> {
    params.get(key).and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty())
}

pub(super) struct Active {
    pub(super) turn: String,
    pub(super) cancel: watch::Sender<bool>,
    pub(super) steer: Steer,
}

struct ServerState {
    pub(super) root: Root,
    pub(super) host: Arc<dyn Host>,
    pub(super) cfg: AppServerConfig,
    pub(super) overrides: crate::exec::ConfigOverrides,
    pub(super) threads: tokio::sync::Mutex<HashMap<String, thread::Thread>>,
    pub(super) active: Mutex<HashMap<String, Active>>,
    /// Requests this server sent the client that still wait for an answer.
    pub(super) asked: Mutex<HashMap<i64, oneshot::Sender<Value>>>,
    pub(super) next_ask: AtomicI64,
    /// Commands the person approved for the rest of the session, per thread.
    pub(super) allowed: Mutex<std::collections::HashSet<(String, String)>>,
    pub(super) out: mpsc::UnboundedSender<Value>,
}

impl ServerState {
    pub(super) fn notify(&self, method: &str, params: Value) {
        let _ = self.out.send(json!({ "jsonrpc": "2.0", "method": method, "params": params }));
    }

    fn answer(&self, id: Option<Value>, result: Reply) {
        let Some(id) = id else { return };
        let _ = self.out.send(match result {
            Ok(result) => json!({ "jsonrpc": "2.0", "id": id, "result": result }),
            Err((code, message)) => {
                json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } })
            }
        });
    }

    pub(super) fn active(&self) -> std::sync::MutexGuard<'_, HashMap<String, Active>> {
        self.active.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Stop every running turn and drop every unanswered question.
    fn stop(&self) {
        for (_, turn) in self.active().drain() {
            let _ = turn.cancel.send(true);
        }
        self.asked.lock().unwrap_or_else(PoisonError::into_inner).clear();
    }
}

pub(super) fn unix_secs() -> i64 {
    unix_ms() / 1000
}

pub(super) fn unix_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// CLI entrypoint for `gen app-server` using stdio.
pub async fn run_argv(args: &[String], root: Root, host: Arc<dyn Host>) -> Result<()> {
    let Some(cfg) = parse_args(args)? else {
        return Ok(());
    };
    let stdin = BufReader::new(tokio::io::stdin());
    let stdout = tokio::io::stdout();
    run_io(cfg, root, host, stdin, stdout).await
}

/// Serve one client: a JSON message per line in, a JSON message per line out. Stdio and the
/// session socket both come through here.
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
    let (out, mut outbox) = mpsc::unbounded_channel::<Value>();
    let writer_task = tokio::spawn(async move {
        while let Some(msg) = outbox.recv().await {
            let mut line = msg.to_string();
            line.push('\n');
            if writer.write_all(line.as_bytes()).await.is_err() {
                break;
            }
            let _ = writer.flush().await;
        }
    });

    let overrides = parse_config_overrides(&cfg.config_overrides)?;
    overrides.limits.apply(&mut MinimalPolicy::default())?;
    let state = Arc::new(ServerState {
        root,
        host,
        cfg,
        overrides,
        threads: Default::default(),
        active: Default::default(),
        asked: Default::default(),
        next_ask: AtomicI64::new(1),
        allowed: Default::default(),
        out,
    });

    let mut line = String::new();
    let mut commands = tokio::task::JoinSet::new();
    loop {
        line.clear();
        if reader.read_line(&mut line).await? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let msg: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let _ = state.out.send(json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32700, "message": format!("parse error: {e}") }
                }));
                continue;
            }
        };

        let id = msg.get("id").cloned();
        let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
        if method.is_empty() {
            // An answer to something this server asked.
            if let Some(waiting) = id.and_then(|id| id.as_i64()).and_then(|id| {
                state.asked.lock().unwrap_or_else(PoisonError::into_inner).remove(&id)
            }) {
                let _ = waiting.send(msg.get("result").cloned().unwrap_or(Value::Null));
            }
            continue;
        }
        if method == "initialized" {
            continue;
        }
        if method == "exit" {
            break;
        }

        let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));
        if method == "command/exec" {
            // Off the request loop: a slow command holds nothing else up.
            let state = state.clone();
            while commands.try_join_next().is_some() {}
            commands.spawn(async move {
                let result = command::exec(&state.cfg.default_cwd, &params).await;
                state.answer(id, result);
            });
            continue;
        }
        let result = dispatch(&state, method, params).await;
        state.answer(id, result);
        if method == "shutdown" {
            break;
        }
    }

    state.stop();
    commands.shutdown().await;
    drop(state);
    let _ = writer_task.await;
    Ok(())
}

async fn dispatch(state: &Arc<ServerState>, method: &str, params: Value) -> Reply {
    let empty_page = || Ok(json!({ "data": [], "nextCursor": null }));
    match method {
        "initialize" => Ok(info::initialize(state)),
        "account/read" => Ok(info::account(state).await),
        // The interface has run `hanzo auth logout` by now.
        "account/logout" => Ok(json!({})),
        "account/rateLimits/read" => Ok(json!({ "rateLimits": {} })),
        "config/read" => Ok(info::config(state).await),
        "config/value/write" => info::write(state, std::slice::from_ref(&params)),
        "config/batchWrite" => {
            info::write(state, params["edits"].as_array().map_or(&[][..], Vec::as_slice))
        }
        "configRequirements/read" => Ok(json!({ "requirements": null })),
        "model/list" => info::models(state, &params),
        "collaborationMode/list" => Ok(info::modes()),
        // Gen has no skills, hooks or MCP client of its own to list.
        "skills/list" | "hooks/list" => Ok(json!({ "data": [] })),
        "mcpServerStatus/list" => empty_page(),
        "permissionProfile/list" => Ok(info::permissions()),
        "thread/start" => thread::start(state, &params).await,
        "thread/resume" => thread::resume(state, &params).await,
        "thread/fork" => thread::fork(state, &params).await,
        "thread/read" => thread::read(state, &params).await,
        "thread/list" => Ok(thread::list(state, &params).await),
        "thread/turns/list" => thread::turns(state, &params).await,
        "thread/items/list" => thread::items(state, &params).await,
        "thread/loaded/list" => Ok(thread::loaded(state).await),
        "thread/unsubscribe" => thread::unsubscribe(state, &params).await,
        "thread/name/set" => thread::rename(state, &params).await,
        "thread/archive" => thread::archive(state, &params, true).await,
        "thread/unarchive" => thread::archive(state, &params, false).await,
        "thread/delete" => thread::delete(state, &params).await,
        "thread/settings/update" => thread::settings(state, &params).await,
        "thread/revert" => thread::revert(state, &params).await,
        "thread/inject_items" => turn::inject(state, &params).await,
        "thread/prepareApprovedPlan" => turn::approved(state, &params).await,
        "thread/compact/start" => turn::compact(state, &params).await,
        "thread/shellCommand" => turn::shell(state, &params).await,
        "review/start" => turn::review(state, &params).await,
        "turn/start" => turn::start(state, &params).await,
        "turn/steer" => turn::steer(state, &params),
        "turn/interrupt" => turn::interrupt(state, &params),
        "shutdown" => {
            state.stop();
            Ok(json!({}))
        }
        other => Err((-32601, format!("method not found: {other}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cloud_link_unresolved_then_set_is_idempotent() {
        let client = SessionClient::new("https://api.hanzo.ai", "test-token").unwrap();
        let link = CloudLink::new(client);
        let shared = link.clone();

        assert_eq!(link.session_id(), None);
        assert_eq!(shared.session_id(), None);

        link.set("sess_first".to_string());
        assert_eq!(link.session_id(), Some("sess_first"));
        assert_eq!(shared.session_id(), Some("sess_first"));

        // Second set is idempotent and preserves the first registered id.
        link.set("sess_second".to_string());
        assert_eq!(link.session_id(), Some("sess_first"));
        assert_eq!(shared.session_id(), Some("sess_first"));
    }

    #[test]
    fn cloud_link_resolved_starts_populated_and_is_idempotent() {
        let client = SessionClient::new("https://api.hanzo.ai", "test-token").unwrap();
        let link = CloudLink::resolved(client, "sess_ready".to_string());

        assert_eq!(link.session_id(), Some("sess_ready"));
        link.set("sess_other".to_string());
        assert_eq!(link.session_id(), Some("sess_ready"));
    }
}
