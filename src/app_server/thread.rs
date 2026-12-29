//! Threads: what each one is set to and what was said in it, kept beside the engine's own
//! session files, and the `thread/*` methods over them.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use crate::backend::{effective_sandbox_mode, Approval};
use crate::embedded::minimal::{new_session_id, SessionStore, WorkingContext};
use crate::reasoning::ReasoningEffort;
use crate::root::Root;

use super::{failed, info, invalid, param, unix_secs, Fault, Reply, ServerState};

/// Token counts of a thread, or of one model call.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub(super) struct Tokens {
    pub(super) input: u64,
    pub(super) cached: u64,
    pub(super) written: u64,
    pub(super) output: u64,
}

impl Tokens {
    pub(super) fn wire(self) -> Value {
        json!({
            "totalTokens": self.input.saturating_add(self.output),
            "inputTokens": self.input,
            "cachedInputTokens": self.cached,
            "cacheWriteInputTokens": self.written,
            "outputTokens": self.output,
            "reasoningOutputTokens": 0,
        })
    }
}

/// Where a turn starts in what the model sees. It holds until the context is compacted.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(super) struct Mark {
    messages: usize,
    compactions: u64,
}

impl Mark {
    pub(super) fn of(context: &WorkingContext) -> Self {
        Self { messages: context.messages.len(), compactions: context.compactions }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct Thread {
    pub(super) id: String,
    pub(super) cwd: PathBuf,
    pub(super) model: String,
    pub(super) effort: Option<ReasoningEffort>,
    pub(super) approval: Approval,
    pub(super) sandbox: String,
    /// The next turn plans and changes nothing.
    #[serde(default)]
    pub(super) plan: bool,
    /// It only writes: a title or a recap, with no tools and at once.
    #[serde(default)]
    pub(super) bare: bool,
    pub(super) instructions: Option<String>,
    pub(super) name: Option<String>,
    pub(super) preview: String,
    pub(super) forked: Option<String>,
    pub(super) archived: bool,
    /// A thread the interface uses for itself (a title, a side question): never saved or listed.
    pub(super) ephemeral: bool,
    pub(super) created: i64,
    pub(super) updated: i64,
    pub(super) usage: Tokens,
    /// The turns as the protocol describes them, items included.
    pub(super) turns: Vec<Value>,
    /// Where each turn starts, by its id.
    pub(super) marks: HashMap<String, Mark>,
}

impl Thread {
    /// Write the thread beside its engine session. A thread nothing was said in is not kept.
    pub(super) fn save(&self, root: &Root) {
        if self.ephemeral || (self.turns.is_empty() && self.name.is_none()) {
            return;
        }
        let Ok(store) = SessionStore::open(root, &self.id) else {
            return;
        };
        if let Ok(body) = serde_json::to_vec(self) {
            let _ = crate::private::write(&store.dir.join("thread.json"), &body);
        }
    }

    fn load(root: &Root, id: &str) -> Option<Self> {
        let store = existing(root, id)?;
        let body = std::fs::read(store.dir.join("thread.json")).ok()?;
        serde_json::from_slice::<Self>(&body).ok().filter(|t| t.id == id)
    }

    /// Take out turn `id` and every later one, from the record and from `context`, what the
    /// model sees. Files are left as they are.
    fn cut(&mut self, context: &mut WorkingContext, id: &str) -> Result<(), Fault> {
        let at = self
            .turns
            .iter()
            .position(|t| t["id"] == id)
            .ok_or_else(|| invalid(format!("no turn '{id}' in this session")))?;
        let mark = self
            .marks
            .get(id)
            .filter(|m| m.compactions == context.compactions)
            .ok_or_else(|| failed("the conversation was compacted after that message, so it cannot go back to it"))?;
        context.messages.truncate(mark.messages);
        for turn in self.turns.drain(at..) {
            if let Some(id) = turn["id"].as_str() {
                self.marks.remove(id);
            }
        }
        Ok(())
    }

    fn approval_wire(&self) -> &'static str {
        match self.approval {
            Approval::Ask => "on-request",
            Approval::Auto | Approval::Bypass => "never",
        }
    }

    /// The profile in force. Gen's `ask` confines as the workspace does; the interface knows
    /// it as that profile with an approval policy.
    pub(super) fn profile(&self) -> &'static (&'static str, &'static str, &'static str) {
        info::PROFILES.iter().find(|p| p.1 == self.sandbox).unwrap_or(&info::PROFILES[1])
    }

    /// The interface holds what is typed after `/permissions` until this names its choice.
    fn profile_wire(&self) -> Value {
        json!({ "id": self.profile().0, "extends": null })
    }

    fn mode_wire(&self) -> Value {
        json!({
            "mode": if self.plan { "plan" } else { "default" },
            "settings": {
                "model": self.model,
                "reasoning_effort": self.effort.and_then(ReasoningEffort::codex_wire),
                "developer_instructions": null,
            },
        })
    }

    fn sandbox_wire(&self) -> Value {
        match self.sandbox.as_str() {
            "read-only" => json!({ "type": "readOnly", "networkAccess": false }),
            "danger-full-access" => json!({ "type": "dangerFullAccess" }),
            // The confinement is on the filesystem; the network is open.
            _ => json!({
                "type": "workspaceWrite",
                "writableRoots": [],
                "networkAccess": true,
                "excludeTmpdirEnvVar": false,
                "excludeSlashTmp": false,
            }),
        }
    }

    pub(super) fn view(&self, status: &str, turns: bool) -> Value {
        let status = if status == "active" {
            json!({ "type": "active", "activeFlags": [] })
        } else {
            json!({ "type": status })
        };
        json!({
            "id": self.id,
            "sessionId": self.id,
            "forkedFromId": self.forked,
            "preview": self.preview,
            "ephemeral": self.ephemeral,
            "historyMode": "legacy",
            "modelProvider": "hanzo",
            "model": self.model,
            "reasoningEffort": self.effort.and_then(ReasoningEffort::codex_wire),
            "createdAt": self.created,
            "updatedAt": self.updated,
            "recencyAt": self.updated,
            "status": status,
            "path": null,
            "cwd": self.cwd.display().to_string(),
            "cliVersion": env!("CARGO_PKG_VERSION"),
            "source": "cli",
            "canAcceptDirectInput": true,
            "name": self.name,
            "turns": if turns { self.turns.clone() } else { Vec::new() },
        })
    }

    /// The reply of `thread/start`, `thread/resume` and `thread/fork`.
    fn opened(&self, turns: bool) -> Value {
        let cwd = self.cwd.display().to_string();
        json!({
            "thread": self.view("idle", turns),
            "model": self.model,
            "modelProvider": "hanzo",
            "serviceTier": null,
            "cwd": cwd,
            "runtimeWorkspaceRoots": [cwd],
            "instructionSources": [],
            "approvalPolicy": self.approval_wire(),
            "approvalsReviewer": "user",
            "sandbox": self.sandbox_wire(),
            "activePermissionProfile": self.profile_wire(),
            "reasoningEffort": self.effort.and_then(ReasoningEffort::codex_wire),
            "collaborationMode": self.mode_wire(),
        })
    }

    /// Take what a request sets: mode, model, effort, directory, approval and sandbox. Each
    /// holds from the next turn.
    pub(super) fn apply(&mut self, params: &Value) {
        if let Some(mode) = param(&params["collaborationMode"], "mode") {
            self.plan = mode == "plan";
        }
        let mode = &params["collaborationMode"]["settings"];
        if let Some(model) = param(mode, "model").or_else(|| param(params, "model")) {
            self.model = crate::enso::normalize_enso_model(model).to_string();
        }
        if let Some(effort) = param(mode, "reasoning_effort")
            .or_else(|| param(params, "effort"))
            .or_else(|| param(params, "reasoningEffort"))
            .and_then(ReasoningEffort::parse)
        {
            self.effort = Some(effort);
        }
        if let Some(cwd) = param(params, "cwd") {
            self.cwd = PathBuf::from(cwd);
        }
        match param(params, "approvalPolicy") {
            Some("never") => self.approval = Approval::Auto,
            Some("on-request" | "untrusted" | "on-failure" | "ask") => self.approval = Approval::Ask,
            _ => {}
        }
        let sandbox = [&params["sandboxPolicy"], &params["sandbox"]]
            .into_iter()
            .find_map(|v| v.as_str().or_else(|| v["type"].as_str()));
        match sandbox {
            Some("readOnly" | "read-only") => self.sandbox = "read-only".into(),
            Some("dangerFullAccess" | "danger-full-access") => self.sandbox = "danger-full-access".into(),
            Some("workspaceWrite" | "workspace-write") => self.sandbox = "workspace-write".into(),
            _ => {}
        }
        if let Some((_, mode, _)) = param(params, "permissions")
            .and_then(|id| info::PROFILES.iter().find(|p| p.0 == id))
        {
            self.sandbox = (*mode).to_string();
        }
    }
}

/// The store of a session that is on disk; asking after one that is not creates nothing.
fn existing(root: &Root, id: &str) -> Option<SessionStore> {
    let there = root.data().join("minimal-sessions").join(id).is_dir();
    there.then(|| SessionStore::open(root, id).ok()).flatten()
}

/// A new thread as the session, the flags and the request set it.
pub(super) fn fresh(state: &ServerState, params: &Value) -> Thread {
    let session = state.cfg.session.as_ref();
    let approval = session.map_or(Approval::Auto, |s| s.approval);
    let now = unix_secs();
    let mut thread = Thread {
        id: new_session_id(),
        cwd: state.cfg.default_cwd.clone(),
        model: info::model(state),
        effort: session.and_then(|s| s.effort).or(state.overrides.effort),
        approval,
        sandbox: session.map_or_else(
            || effective_sandbox_mode(approval, state.overrides.sandbox_mode.as_deref()),
            |s| s.sandbox.clone(),
        ),
        plan: false,
        bare: params["config"]["features.shell_tool"] == false,
        instructions: param(params, "developerInstructions")
            .or_else(|| param(params, "baseInstructions"))
            .map(String::from)
            .or_else(|| state.overrides.developer_instructions.clone()),
        name: None,
        preview: String::new(),
        forked: None,
        archived: false,
        ephemeral: params["ephemeral"] == true,
        created: now,
        updated: now,
        usage: Tokens::default(),
        turns: Vec::new(),
        marks: HashMap::new(),
    };
    if thread.bare {
        thread.effort = Some(ReasoningEffort::Off);
    }
    let asked = thread.approval;
    thread.apply(params);
    // Asking for approval confines the shell, unless a sandbox was named.
    if thread.approval != asked && params.get("sandbox").is_none() && session.is_none() {
        thread.sandbox = effective_sandbox_mode(thread.approval, state.overrides.sandbox_mode.as_deref());
    }
    thread
}

/// The thread `id` names: loaded, saved, or an engine session that has no thread record yet.
pub(super) async fn find(state: &ServerState, id: &str) -> Result<Thread, Fault> {
    if let Some(thread) = state.threads.lock().await.get(id) {
        return Ok(thread.clone());
    }
    if let Some(thread) = Thread::load(&state.root, id) {
        return Ok(thread);
    }
    existing(&state.root, id)
        .and_then(|store| store.load_context().ok().flatten())
        .map(|_| Thread { id: id.to_string(), ..fresh(state, &json!({})) })
        .ok_or_else(|| (-32600, format!("no session '{id}'")))
}

fn id(params: &Value) -> Result<&str, Fault> {
    param(params, "threadId").ok_or_else(|| invalid("`threadId` is required"))
}

/// What the model sees of a thread, and where that is kept; `None` before anything was said.
fn saved(state: &ServerState, id: &str) -> Result<Option<(SessionStore, WorkingContext)>, Fault> {
    let Some(store) = existing(&state.root, id) else {
        return Ok(None);
    };
    let context = store.load_context().map_err(failed)?;
    Ok(context.map(|context| (store, context)))
}

/// Keep `thread` loaded and saved.
pub(super) async fn keep(state: &ServerState, thread: Thread) {
    thread.save(&state.root);
    state.threads.lock().await.insert(thread.id.clone(), thread);
}

pub(super) async fn start(state: &Arc<ServerState>, params: &Value) -> Reply {
    let thread = fresh(state, params);
    let reply = thread.opened(false);
    state.notify("thread/started", json!({ "thread": thread.view("idle", false) }));
    keep(state, thread).await;
    Ok(reply)
}

pub(super) async fn resume(state: &Arc<ServerState>, params: &Value) -> Reply {
    let mut thread = find(state, id(params)?).await?;
    thread.apply(params);
    let mut reply = thread.opened(params["excludeTurns"] != true);
    if let Some(page) = params.get("initialTurnsPage").filter(|p| p.is_object()) {
        reply["initialTurnsPage"] = page_of(thread.turns.clone(), page);
    }
    keep(state, thread).await;
    Ok(reply)
}

pub(super) async fn fork(state: &Arc<ServerState>, params: &Value) -> Reply {
    let source = find(state, id(params)?).await?;
    let mut thread = Thread {
        id: new_session_id(),
        forked: Some(source.id.clone()),
        name: None,
        archived: false,
        ephemeral: params["ephemeral"] == true,
        created: unix_secs(),
        updated: unix_secs(),
        ..source.clone()
    };
    let first_left_out = match (param(params, "lastTurnId"), param(params, "beforeTurnId")) {
        (Some(_), Some(_)) => return Err(invalid("`lastTurnId` and `beforeTurnId` exclude each other")),
        (Some(last), None) => {
            let at = thread
                .turns
                .iter()
                .position(|t| t["id"] == last)
                .ok_or_else(|| invalid(format!("no turn '{last}' in this session")))?;
            thread.turns.get(at + 1).and_then(|t| t["id"].as_str()).map(String::from)
        }
        (None, before) => before.map(String::from),
    };
    thread.apply(params);
    if let Some((_, mut context)) = saved(state, &source.id)? {
        if let Some(turn) = first_left_out {
            thread.cut(&mut context, &turn)?;
        }
        context.session_id = thread.id.clone();
        SessionStore::open(&state.root, &thread.id)
            .and_then(|to| to.save_context(&context))
            .map_err(failed)?;
    }
    let reply = thread.opened(params["excludeTurns"] != true);
    state.notify("thread/started", json!({ "thread": thread.view("idle", false) }));
    keep(state, thread).await;
    Ok(reply)
}

/// Go back to before a turn, in place.
pub(super) async fn revert(state: &ServerState, params: &Value) -> Reply {
    let mut thread = find(state, id(params)?).await?;
    let before = param(params, "beforeTurnId").ok_or_else(|| invalid("`beforeTurnId` is required"))?;
    if state.active().contains_key(&thread.id) {
        return Err(failed("the session has a turn running"));
    }
    let (store, mut context) =
        saved(state, &thread.id)?.ok_or_else(|| failed("nothing was said in this session yet"))?;
    thread.cut(&mut context, before)?;
    store.save_context(&context).map_err(failed)?;
    thread.updated = unix_secs();
    // Paged backwards, position 0 is the last entry left.
    let last = |any: bool| any.then_some("0");
    let turns = last(!thread.turns.is_empty());
    let items = last(thread.turns.iter().any(|t| t["items"].as_array().is_some_and(|i| !i.is_empty())));
    let reply = json!({
        "thread": thread.view("idle", false),
        "turnsBackwardsCursor": turns,
        "itemsBackwardsCursor": items,
    });
    let gone = json!({ "threadId": thread.id });
    keep(state, thread).await;
    // The interface redraws the session once this says its history has changed.
    state.notify("thread/reverted", gone);
    Ok(reply)
}

pub(super) async fn read(state: &ServerState, params: &Value) -> Reply {
    let thread = find(state, id(params)?).await?;
    let status = if state.active().contains_key(&thread.id) { "active" } else { "idle" };
    Ok(json!({ "thread": thread.view(status, params["includeTurns"] == true) }))
}

/// Every saved thread, with what is loaded taking its place.
async fn all(state: &ServerState) -> Vec<Thread> {
    let mut found = HashMap::new();
    if let Ok(dirs) = std::fs::read_dir(state.root.data().join("minimal-sessions")) {
        for dir in dirs.flatten() {
            if let Some(t) = dir.file_name().to_str().and_then(|id| Thread::load(&state.root, id)) {
                found.insert(t.id.clone(), t);
            }
        }
    }
    for (id, t) in state.threads.lock().await.iter() {
        if !t.ephemeral && (!t.turns.is_empty() || t.name.is_some()) {
            found.insert(id.clone(), t.clone());
        }
    }
    found.into_values().collect()
}

/// One page of `entries`; the cursor is the position the next page starts at.
fn page_of(mut entries: Vec<Value>, params: &Value) -> Value {
    if params["sortDirection"] == "desc" {
        entries.reverse();
    }
    let from = param(params, "cursor").and_then(|c| c.parse::<usize>().ok()).unwrap_or(0);
    let limit = params["limit"].as_u64().map_or(usize::MAX, |n| n.max(1) as usize);
    let total = entries.len();
    let data: Vec<Value> = entries.into_iter().skip(from).take(limit).collect();
    let next = from.saturating_add(data.len());
    let next = (next < total).then(|| next.to_string());
    json!({ "data": data, "nextCursor": next, "backwardsCursor": null })
}

pub(super) async fn list(state: &ServerState, params: &Value) -> Value {
    let cwds: Vec<&str> = match &params["cwd"] {
        Value::String(one) => vec![one],
        Value::Array(many) => many.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    };
    let term = param(params, "searchTerm").map(str::to_lowercase);
    // A turn starts no threads of its own, so no thread is under another.
    let under = ["ancestorThreadId", "parentThreadId"].iter().any(|key| param(params, key).is_some());
    let mut threads = if under { Vec::new() } else { all(state).await };
    threads.retain(|t| {
        t.archived == (params["archived"] == true)
            && (cwds.is_empty() || cwds.iter().any(|c| t.cwd == std::path::Path::new(c)))
            && term.as_ref().is_none_or(|term| {
                t.preview.to_lowercase().contains(term)
                    || t.name.as_ref().is_some_and(|n| n.to_lowercase().contains(term))
            })
    });
    threads.sort_by(|a, b| b.updated.cmp(&a.updated).then_with(|| a.id.cmp(&b.id)));
    let entries = threads.iter().map(|t| t.view("notLoaded", false)).collect();
    let mut page = page_of(entries, &json!({ "cursor": params["cursor"], "limit": params["limit"] }));
    page["readStates"] = Value::Null;
    page
}

pub(super) async fn turns(state: &ServerState, params: &Value) -> Reply {
    let thread = find(state, id(params)?).await?;
    Ok(page_of(thread.turns, params))
}

pub(super) async fn items(state: &ServerState, params: &Value) -> Reply {
    let thread = find(state, id(params)?).await?;
    let only = param(params, "turnId");
    let entries = thread
        .turns
        .iter()
        .filter(|t| only.is_none_or(|id| t["id"] == id))
        .flat_map(|turn| {
            turn["items"].as_array().into_iter().flatten().map(|item| {
                json!({ "turnId": turn["id"], "item": item, "startedAtMs": null, "completedAtMs": null })
            })
        })
        .collect();
    Ok(page_of(entries, params))
}

pub(super) async fn loaded(state: &ServerState) -> Value {
    let ids: Vec<String> = state.threads.lock().await.keys().cloned().collect();
    json!({ "data": ids, "nextCursor": null })
}

pub(super) async fn unsubscribe(state: &ServerState, params: &Value) -> Reply {
    let id = id(params)?;
    // A running turn keeps its thread loaded.
    let running = state.active().contains_key(id);
    let status = if running || state.threads.lock().await.remove(id).is_some() {
        "unsubscribed"
    } else {
        "notLoaded"
    };
    Ok(json!({ "status": status }))
}

pub(super) async fn rename(state: &ServerState, params: &Value) -> Reply {
    let mut thread = find(state, id(params)?).await?;
    let name = param(params, "name").ok_or_else(|| invalid("`name` is required"))?;
    thread.name = Some(name.to_string());
    state.notify("thread/name/updated", json!({ "threadId": thread.id, "threadName": name }));
    keep(state, thread).await;
    Ok(json!({}))
}

pub(super) async fn archive(state: &ServerState, params: &Value, archived: bool) -> Reply {
    let mut thread = find(state, id(params)?).await?;
    thread.archived = archived;
    let (method, reply) = if archived {
        ("thread/archived", json!({}))
    } else {
        ("thread/unarchived", json!({ "thread": thread.view("notLoaded", false) }))
    };
    let moved = json!({ "threadId": thread.id });
    keep(state, thread).await;
    state.notify(method, moved);
    Ok(reply)
}

pub(super) async fn delete(state: &ServerState, params: &Value) -> Reply {
    let thread = find(state, id(params)?).await?;
    if state.active().contains_key(&thread.id) {
        return Err(failed("the session has a turn running"));
    }
    state.threads.lock().await.remove(&thread.id);
    let store = SessionStore::open(&state.root, &thread.id).map_err(failed)?;
    std::fs::remove_dir_all(&store.dir).map_err(failed)?;
    state.notify("thread/deleted", json!({ "threadId": thread.id }));
    Ok(json!({}))
}

pub(super) async fn settings(state: &ServerState, params: &Value) -> Reply {
    let mut thread = find(state, id(params)?).await?;
    thread.apply(params);
    let effort = thread.effort.and_then(ReasoningEffort::codex_wire);
    state.notify(
        "thread/settings/updated",
        json!({
            "threadId": thread.id,
            "threadSettings": {
                "cwd": thread.cwd.display().to_string(),
                "approvalPolicy": thread.approval_wire(),
                "approvalsReviewer": "user",
                "sandboxPolicy": thread.sandbox_wire(),
                "activePermissionProfile": thread.profile_wire(),
                "model": thread.model,
                "modelProvider": "hanzo",
                "effort": effort,
                "collaborationMode": thread.mode_wire(),
            }
        }),
    );
    keep(state, thread).await;
    Ok(json!({}))
}
