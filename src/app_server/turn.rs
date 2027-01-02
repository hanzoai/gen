//! Running turns: start, steer, interrupt, reviews, commands the person types, compaction, and
//! the approvals a turn asks for.

use base64::Engine as _;
use serde_json::{json, Value};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};
use tokio::sync::{oneshot, watch};

use crate::backend::BackendKind;
use crate::contract::HarnessProfile;
use crate::embedded::minimal::protocol::{new_turn_id, user_content, validate_schema_object};
use crate::embedded::minimal::shell::{execute_shell_tool, ShellExecRequest};
use crate::embedded::minimal::{
    build_native_system_prompt, run_native_minimal_turn, ApprovalFn, Ask, EventSink, MinimalPolicy,
    MinimalTurnParams, NativeTurnEvent, SessionStore, WorkingContext,
};
use crate::native_repl::resolve_native_route;
use crate::policy::InferencePolicy;
use crate::routing::resolve_routing;
use crate::settings::Settings;

use super::items::Watch;
use super::thread::{self, Mark, Thread};
use super::{
    failed, invalid, param, unix_secs, Active, Fault, Reply, ServerState, SharedLearning, Steer,
};

/// The longest a command the person typed may run when they set no limit.
const TYPED_LIMIT: Duration = Duration::from_secs(60 * 60);

const REVIEW: &str = "You are reviewing a change another engineer wrote. Change nothing.

Report each problem its author would want to fix: a bug, a security hole, a slowdown or lost data that this change introduces. Prove it from the code; leave out guesses, style, and faults that were there before. Follow the project's own review rules (AGENTS.md, LLM.md) where they apply.

For each finding give a title starting with its priority, [P0] to [P3], the file and line, and one short paragraph: what goes wrong, and when. List every finding, most serious first. With none, say so. End with one line saying whether the change is correct.";

const PLAN: &str = "Plan this; change nothing yet.

Read what you need: files, history, and commands that write nothing. Settle from the code whatever the code can answer, and take the sensible default for the rest. Ask only when a wrong guess would waste the work: a few short questions, each with the choices you see and the one you recommend, then stop.

When nothing is left to decide, give the plan once, between these two lines, each alone on its line:
<proposed_plan>
</proposed_plan>
Write it in Markdown so that another engineer can follow it without asking anything: a title, a short summary, the changes grouped by behaviour, how to test them, and what you assumed. A new plan replaces the last one, so always write it whole.";

/// What a person sent: the text, the images as URLs a model can read, and the parts as the
/// thread shows them. An attachment the model cannot be sent is refused, never dropped.
struct Input {
    text: String,
    images: Vec<String>,
    parts: Vec<Value>,
}

/// A local image as a data URL.
fn data_url(path: &str) -> Result<String, Fault> {
    let kind = match std::path::Path::new(path).extension().and_then(|e| e.to_str()) {
        Some(e) if e.eq_ignore_ascii_case("png") => "png",
        Some(e) if e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg") => "jpeg",
        Some(e) if e.eq_ignore_ascii_case("gif") => "gif",
        Some(e) if e.eq_ignore_ascii_case("webp") => "webp",
        _ => return Err(invalid(format!("{path}: images are png, jpeg, gif or webp"))),
    };
    let bytes = std::fs::read(path).map_err(|e| invalid(format!("{path}: {e}")))?;
    Ok(format!("data:image/{kind};base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes)))
}

fn input(params: &Value) -> Result<Input, Fault> {
    let (mut texts, mut images, mut parts) = (Vec::new(), Vec::new(), Vec::new());
    for item in params["input"].as_array().into_iter().flatten() {
        match item["type"].as_str() {
            Some("image") => {
                let url = item["url"].as_str().ok_or_else(|| invalid("an image needs a `url`"))?;
                images.push(url.to_string());
                parts.push(item.clone());
            }
            Some("localImage") => {
                let path = item["path"].as_str().ok_or_else(|| invalid("a local image needs a `path`"))?;
                images.push(data_url(path)?);
                parts.push(item.clone());
            }
            // Named in the text too.
            Some("skill" | "mention") => {}
            Some("text") | None => {
                let text = item["text"].as_str().or_else(|| item.as_str());
                if let Some(text) = text.filter(|t| !t.trim().is_empty()) {
                    texts.push(text);
                    parts.push(json!({ "type": "text", "text": text, "text_elements": [] }));
                }
            }
            Some(other) => return Err(invalid(format!("Gen cannot send `{other}` input to a model"))),
        }
    }
    if parts.is_empty() {
        let text = param(params, "prompt")
            .ok_or_else(|| invalid("non-empty `input` or `prompt` is required"))?;
        texts.push(text);
        parts.push(json!({ "type": "text", "text": text, "text_elements": [] }));
    }
    Ok(Input { text: texts.join("\n"), images, parts })
}

fn turn_json(id: &str, status: &str, started: i64) -> Value {
    json!({
        "id": id,
        "items": [],
        "itemsView": "notLoaded",
        "status": status,
        "error": null,
        "startedAt": started,
        "completedAt": null,
        "durationMs": null,
    })
}

/// Claim the thread for one turn.
fn claim(state: &ServerState, thread: &str) -> Result<(String, watch::Receiver<bool>, Steer), Fault> {
    let mut active = state.active();
    if active.contains_key(thread) {
        return Err(failed("a turn is already running on this thread"));
    }
    let turn = new_turn_id();
    let (cancel, stopped) = watch::channel(false);
    let steer = Arc::new(Mutex::new(Vec::new()));
    active.insert(thread.to_string(), Active { turn: turn.clone(), cancel, steer: steer.clone() });
    Ok((turn, stopped, steer))
}

fn no_tools(state: &ServerState, thread: &Thread) -> bool {
    thread.bare || state.cfg.session.as_ref().map_or(state.overrides.disable_tools, |s| s.policy.no_tools)
}

/// What the model sees of the thread. The thread's first use writes its system prompt.
fn context(state: &ServerState, thread: &Thread, schema: Option<&Value>) -> anyhow::Result<WorkingContext> {
    let store = SessionStore::open(&state.root, &thread.id)?;
    if let Some(context) = store.load_context()? {
        return Ok(context);
    }
    let system = build_native_system_prompt(no_tools(state, thread), thread.instructions.as_deref(), schema);
    let context = WorkingContext {
        session_id: thread.id.clone(),
        turn: 0,
        compactions: 0,
        messages: vec![json!({ "role": "system", "content": system })],
    };
    store.save_context(&context)?;
    Ok(context)
}

/// A message the interface hands over in the protocol's own form. The model's template takes a
/// system message only at the start, so a developer's is given as the person's.
fn message(item: &Value) -> Result<Value, Fault> {
    let role = match (item["type"].as_str(), item["role"].as_str()) {
        (Some("message"), Some("assistant")) => "assistant",
        (Some("message"), Some("user" | "developer")) => "user",
        _ => return Err(invalid("an item to add must be a user, developer or assistant `message`")),
    };
    let parts = item["content"].as_array().ok_or_else(|| invalid("a message needs `content`"))?;
    let texts = parts
        .iter()
        .map(|part| part["text"].as_str().ok_or_else(|| invalid("a message to add holds text only")))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(json!({ "role": role, "content": texts.join("\n") }))
}

/// Put `messages` before the model without starting a turn.
fn add(state: &ServerState, thread: &Thread, messages: Vec<Value>) -> Result<(), Fault> {
    if state.active().contains_key(&thread.id) {
        return Err(failed("the session has a turn running"));
    }
    let mut context = context(state, thread, None).map_err(failed)?;
    context.messages.extend(messages);
    SessionStore::open(&state.root, &thread.id).and_then(|store| store.save_context(&context)).map_err(failed)
}

pub(super) async fn inject(state: &ServerState, params: &Value) -> Reply {
    let id = param(params, "threadId").ok_or_else(|| invalid("`threadId` is required"))?;
    let items = params["items"].as_array().ok_or_else(|| invalid("`items` is required"))?;
    let messages = items.iter().map(message).collect::<Result<_, _>>()?;
    add(state, &thread::find(state, id).await?, messages)?;
    Ok(json!({}))
}

/// Give a fresh thread the plan the person approved; the reply is what to say to start on it.
pub(super) async fn approved(state: &ServerState, params: &Value) -> Reply {
    let id = param(params, "threadId").ok_or_else(|| invalid("`threadId` is required"))?;
    let plan = param(params, "markdown").ok_or_else(|| invalid("the approved plan is empty"))?;
    let said = json!({ "role": "user", "content": format!("The plan I approved:\n\n{plan}") });
    add(state, &thread::find(state, id).await?, vec![said])?;
    Ok(json!({ "prompt": "Implement the plan." }))
}

/// Put what the person said or ran before the model, for its next turn.
fn remember(state: &ServerState, thread: &str, said: Vec<Value>) -> anyhow::Result<()> {
    if said.is_empty() {
        return Ok(());
    }
    let store = SessionStore::open(&state.root, thread)?;
    let mut context = store.load_context()?.ok_or_else(|| anyhow::anyhow!("no session '{thread}'"))?;
    context.messages.extend(said.into_iter().map(|content| json!({ "role": "user", "content": content })));
    store.save_context(&context)
}

/// A turn that holds its thread.
struct Opened {
    turn: String,
    stopped: watch::Receiver<bool>,
    steer: Steer,
    started: i64,
}

/// Claim the thread for a turn, record the turn with the item it opens on, and tell the
/// interface.
async fn open(
    state: &ServerState,
    thread: &mut Thread,
    schema: Option<&Value>,
    first: Option<Value>,
) -> Result<Opened, Fault> {
    let mark = Mark::of(&context(state, thread, schema).map_err(failed)?);
    let (turn, stopped, steer) = claim(state, &thread.id)?;
    let started = unix_secs();
    let first = first.map(|mut item| {
        item["id"] = json!(format!("{turn}-0"));
        item
    });
    let mut record = turn_json(&turn, "inProgress", started);
    record["items"] = first.iter().cloned().collect();
    record["itemsView"] = json!("full");
    thread.turns.push(record);
    thread.marks.insert(turn.clone(), mark);
    thread.updated = started;
    thread::keep(state, thread.clone()).await;
    state.notify(
        "thread/status/changed",
        json!({ "threadId": thread.id, "status": { "type": "active", "activeFlags": [] } }),
    );
    state.notify("turn/started", json!({ "threadId": thread.id, "turn": turn_json(&turn, "inProgress", started) }));
    if let Some(item) = first {
        let now = super::unix_ms();
        for (method, at) in [("item/started", "startedAtMs"), ("item/completed", "completedAtMs")] {
            state.notify(method, json!({ "threadId": thread.id, "turnId": turn, "item": item, at: now }));
        }
    }
    Ok(Opened { turn, stopped, steer, started })
}

/// Record the turn on its thread and tell the interface how it ended.
async fn end(watch: &Watch, status: &str, error: Option<String>, model: &str, started: i64, clock: Instant) {
    let state = &watch.state;
    let (items, total) = {
        let mut live = watch.live();
        watch.close(&mut live, None);
        if let Some(target) = &watch.review {
            let item = json!({ "type": "exitedReviewMode", "id": watch.item_id("review"), "review": target });
            watch.completed(&mut live, item);
        }
        (std::mem::take(&mut live.items), live.total)
    };
    let mut turn = turn_json(&watch.turn, status, started);
    turn["error"] = error.map_or(Value::Null, |message| json!({ "message": message }));
    turn["completedAt"] = json!(unix_secs());
    turn["durationMs"] = json!(clock.elapsed().as_millis() as i64);
    if let Some(thread) = state.threads.lock().await.get_mut(&watch.thread) {
        if let Some(kept) = thread.turns.iter_mut().find(|t| t["id"] == watch.turn.as_str()) {
            let mut kept_items = kept["items"].as_array().cloned().unwrap_or_default();
            kept_items.extend(items);
            *kept = turn.clone();
            kept["items"] = json!(kept_items);
            kept["itemsView"] = json!("full");
        }
        thread.usage = total;
        thread.updated = unix_secs();
        thread.save(&state.root);
    }
    // What the person added after the model's last call is there for its next one.
    let added = state
        .active()
        .remove(&watch.thread)
        .map(|a| std::mem::take(&mut *a.steer.lock().unwrap_or_else(PoisonError::into_inner)));
    if let Err(e) = remember(state, &watch.thread, added.unwrap_or_default()) {
        state.notify("warning", json!({ "threadId": watch.thread, "message": format!("{e:#}") }));
    }
    state.notify("thread/status/changed", json!({ "threadId": watch.thread, "status": { "type": "idle" } }));
    state.notify("turn/completed", json!({ "threadId": watch.thread, "model": model, "turn": turn }));
}

/// Put the command to the person and wait. Accepting for the session remembers it; cancel
/// also ends the turn.
fn asker(watch: Arc<Watch>) -> ApprovalFn {
    Arc::new(move |ask: Ask| {
        let watch = watch.clone();
        Box::pin(async move {
            let state = &watch.state;
            let item = watch.command(&ask.id, &ask.command, &ask.cwd);
            let stopped = |state: &ServerState| {
                state.active().get(&watch.thread).is_none_or(|a| *a.cancel.borrow())
            };
            let remembered = (watch.thread.clone(), ask.command.clone());
            if state.allowed.lock().unwrap_or_else(PoisonError::into_inner).contains(&remembered) {
                return true;
            }
            if stopped(state) {
                watch.declined(&ask.id, &ask.command, &ask.cwd);
                return false;
            }
            let id = state.next_ask.fetch_add(1, Ordering::Relaxed);
            let (answer, answered) = oneshot::channel();
            state.asked.lock().unwrap_or_else(PoisonError::into_inner).insert(id, answer);
            let cancel = state.active().get(&watch.thread).map(|a| a.cancel.subscribe());
            let _ = state.out.send(json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "item/commandExecution/requestApproval",
                "params": {
                    "threadId": watch.thread,
                    "turnId": watch.turn,
                    "itemId": item,
                    "startedAtMs": super::unix_ms(),
                    "command": super::items::script(&ask.command),
                    "cwd": ask.cwd,
                    "commandActions": [],
                }
            }));
            let reply = tokio::select! {
                reply = answered => reply.ok(),
                _ = crate::embedded::minimal::cancelled(cancel) => None,
            };
            state.asked.lock().unwrap_or_else(PoisonError::into_inner).remove(&id);
            state.notify("serverRequest/resolved", json!({ "threadId": watch.thread, "requestId": id }));
            let run = match reply.as_ref().and_then(|r| r["decision"].as_str()) {
                Some("accept") => true,
                Some("acceptForSession") => {
                    state.allowed.lock().unwrap_or_else(PoisonError::into_inner).insert(remembered);
                    true
                }
                Some("cancel") => {
                    if let Some(turn) = state.active().get(&watch.thread) {
                        let _ = turn.cancel.send(true);
                    }
                    false
                }
                _ => false,
            };
            if !run {
                watch.declined(&ask.id, &ask.command, &ask.cwd);
            }
            run
        })
    })
}

/// The route a turn takes: the session's, else one resolved as a headless run resolves it.
async fn route(state: &ServerState, model: &str) -> anyhow::Result<(crate::backend::Route, String)> {
    let profile = state.host.profile().await;
    let identity = state.host.account(&state.cfg.brand).await.ok().flatten();
    let bearer = identity.as_ref().map(|a| a.token.clone());
    let settings = Settings::load_readonly(&state.root);
    let org = profile.org.as_deref().or_else(|| identity.as_ref().map(|a| a.owner.as_str()));
    let api = state.cfg.api_override.as_deref().or(state.overrides.base_url.as_deref());
    let routing = match &state.cfg.session {
        Some(session) => session.route.clone(),
        None => resolve_routing(
            &*state.host,
            profile.provider.as_deref(),
            &settings,
            true,
            BackendKind::Dev,
            &profile.api,
            bearer.as_deref(),
            org,
            Some(model),
        )?,
    };
    resolve_native_route(routing, &profile.api, profile.local, org, Some(model), &settings, api)
}

struct Job {
    thread: Thread,
    prompt: String,
    images: Vec<String>,
    schema: Option<Value>,
    inference: Option<InferencePolicy>,
    stopped: watch::Receiver<bool>,
    steer: Steer,
}

pub(super) async fn start(state: &Arc<ServerState>, params: &Value) -> Reply {
    let id = param(params, "threadId").ok_or_else(|| invalid("turn/start requires `threadId`"))?;
    let Input { text: mut prompt, images, parts } = input(params)?;
    let schema = match params.get("outputSchema") {
        Some(v) if !v.is_null() => Some(validate_schema_object(v.clone()).map_err(|e| invalid(e.to_string()))?),
        _ => None,
    };
    let inference = match params.get("inferencePolicy").or_else(|| params.get("inference_policy")) {
        Some(v) if !v.is_null() => serde_json::from_value::<InferencePolicy>(v.clone())
            .map_err(|e| invalid(format!("invalid inference_policy: {e}")))?
            .normalized()
            .map_err(|e| invalid(e.to_string()))?,
        _ => None,
    };
    let mut thread = thread::find(state, id).await?;
    thread.apply(params);
    if thread.preview.is_empty() {
        thread.preview = crate::stream::cut(&prompt, 200);
    }
    let user = json!({ "type": "userMessage", "content": parts });
    let Opened { turn, stopped, steer, started } = open(state, &mut thread, schema.as_ref(), Some(user)).await?;
    let reply = json!({ "turn": turn_json(&turn, "inProgress", started) });
    let mut watch = Watch::new(state, &thread, turn);
    if thread.plan {
        watch.plan = true;
        prompt = format!("{PLAN}\n\n{prompt}");
        // For this turn only: the thread that was kept has its own sandbox.
        thread.sandbox = "read-only".into();
    }
    let job = Job { thread, prompt, images, schema, inference, stopped, steer };
    tokio::spawn(run(Arc::new(watch), job, started));
    Ok(reply)
}

/// What a review looks at: its name on screen, and what the model is asked.
fn target(target: &Value) -> Result<(String, String), Fault> {
    let need = |key: &str| param(target, key).ok_or_else(|| invalid(format!("the review target needs `{key}`")));
    Ok(match target["type"].as_str() {
        Some("uncommittedChanges") => (
            "current changes".into(),
            "Review the uncommitted changes: staged, unstaged and untracked files.".into(),
        ),
        Some("baseBranch") => {
            let branch = need("branch")?;
            (
                format!("changes against '{branch}'"),
                format!("Review what this branch would merge into `{branch}`: find the merge base of HEAD and `{branch}` (its upstream when it has one), then read `git diff` against it."),
            )
        }
        Some("commit") => {
            let sha = need("sha")?;
            let short: String = sha.chars().take(7).collect();
            let title = param(target, "title").map(|t| format!(": {t}")).unwrap_or_default();
            (format!("commit {short}{title}"), format!("Review the change commit {sha} makes."))
        }
        Some("custom") => {
            let asked = need("instructions")?;
            (crate::stream::cut(asked, 80), asked.to_string())
        }
        _ => return Err(invalid("unknown review `target`")),
    })
}

/// A review is a turn that cannot write, between two markers.
pub(super) async fn review(state: &Arc<ServerState>, params: &Value) -> Reply {
    let id = param(params, "threadId").ok_or_else(|| invalid("`threadId` is required"))?;
    let (name, asked) = target(&params["target"])?;
    let mut thread = thread::find(state, id).await?;
    if thread.preview.is_empty() {
        thread.preview = format!("Review of {name}");
    }
    let entered = json!({ "type": "enteredReviewMode", "review": name });
    let Opened { turn, stopped, steer, started } = open(state, &mut thread, None, Some(entered)).await?;
    let reply = json!({ "turn": turn_json(&turn, "inProgress", started), "reviewThreadId": id });
    let mut watch = Watch::new(state, &thread, turn);
    watch.review = Some(name);
    // For this turn only: the thread that was kept has its own sandbox.
    thread.sandbox = "read-only".into();
    let job = Job {
        thread,
        prompt: format!("{REVIEW}\n\n{asked}"),
        images: Vec::new(),
        schema: None,
        inference: None,
        stopped,
        steer,
    };
    tokio::spawn(run(Arc::new(watch), job, started));
    Ok(reply)
}

/// A command the person typed: run as them, outside the sandbox, and shown to the model with
/// its output. It joins the running turn, else it is a turn of its own.
pub(super) async fn shell(state: &Arc<ServerState>, params: &Value) -> Reply {
    let id = param(params, "threadId").ok_or_else(|| invalid("`threadId` is required"))?;
    let command = param(params, "command").ok_or_else(|| invalid("`command` is required"))?.to_string();
    let limit = params["timeoutMs"].as_u64().map_or(TYPED_LIMIT, Duration::from_millis);
    let mut thread = thread::find(state, id).await?;
    let running = state.active().get(id).map(|a| (a.turn.clone(), a.cancel.subscribe()));
    let (turn, stopped, own) = match running {
        Some((turn, stopped)) => (turn, stopped, None),
        None => {
            if thread.preview.is_empty() {
                thread.preview = crate::stream::cut(&command, 200);
            }
            let opened = open(state, &mut thread, None, None).await?;
            (opened.turn, opened.stopped, Some(opened.started))
        }
    };
    let mut watch = Watch::new(state, &thread, turn);
    watch.source = "userShell";
    tokio::spawn(typed(Arc::new(watch), thread, command, limit, stopped, own));
    Ok(json!({}))
}

/// Run a typed command. `own` is when its turn started, when the turn is its own.
async fn typed(
    watch: Arc<Watch>,
    thread: Thread,
    command: String,
    limit: Duration,
    stopped: watch::Receiver<bool>,
    own: Option<i64>,
) {
    let clock = Instant::now();
    let state = watch.state.clone();
    let id = new_turn_id();
    let workdir = thread.cwd.display().to_string();
    let sink = watch.clone();
    let policy = MinimalPolicy {
        sandbox_mode: "danger-full-access".into(),
        event_sink: Some(Arc::new(move |event| sink.event(event))),
        ..Default::default()
    };
    watch.event(NativeTurnEvent::ToolStarted { id: id.clone(), command: command.clone(), workdir: workdir.clone() });
    let ran = match SessionStore::open(&state.root, &thread.id) {
        Err(e) => Err(e),
        Ok(store) => {
            execute_shell_tool(ShellExecRequest {
                root: &state.root,
                workspace: &thread.cwd,
                workdir: &thread.cwd,
                command: &command,
                timeout: limit,
                policy: &policy,
                spill_path: &store.scratch_dir.join(format!("{id}.log")),
                history_file: None,
                session_tmp: None,
                call: &id,
                cancel: Some(stopped.clone()),
            })
            .await
        }
    };
    let (exit_code, timed_out, output) = match ran {
        Ok(done) => (done.exit_code, done.timed_out, done.output),
        Err(e) => (-1, false, format!("{e:#}")),
    };
    let seen = json!(format!(
        "<user_shell_command>\n<command>\n{command}\n</command>\n<result>\nExit code: {exit_code}\nDuration: {:.1} seconds\nOutput:\n{output}\n</result>\n</user_shell_command>",
        clock.elapsed().as_secs_f64(),
    ));
    let duration_ms = clock.elapsed().as_millis() as u64;
    watch.event(NativeTurnEvent::ToolCompleted { id, command, workdir, output, exit_code, timed_out, duration_ms });

    if let Some(started) = own {
        let error = remember(&state, &watch.thread, vec![seen]).err().map(|e| format!("{e:#}"));
        let status = match &error {
            Some(_) => "failed",
            None if *stopped.borrow() => "interrupted",
            None => "completed",
        };
        return end(&watch, status, error, &thread.model, started, clock).await;
    }
    let items = std::mem::take(&mut watch.live().items);
    if let Some(thread) = state.threads.lock().await.get_mut(&watch.thread) {
        let turn = thread.turns.iter_mut().find(|t| t["id"] == watch.turn.as_str());
        if let Some(kept) = turn.and_then(|t| t["items"].as_array_mut()) {
            kept.extend(items);
        }
        thread.save(&state.root);
    }
    let late = match state.active().get(&watch.thread).filter(|a| a.turn == watch.turn) {
        Some(turn) => {
            turn.steer.lock().unwrap_or_else(PoisonError::into_inner).push(seen);
            Vec::new()
        }
        // The turn it joined is over.
        None => vec![seen],
    };
    if let Err(e) = remember(&state, &watch.thread, late) {
        state.notify("warning", json!({ "threadId": watch.thread, "message": format!("{e:#}") }));
    }
}

async fn run(watch: Arc<Watch>, job: Job, started: i64) {
    let clock = Instant::now();
    let state = watch.state.clone();
    let Job { thread, prompt, images, schema, inference, stopped, steer } = job;
    let (routing, model) = match route(&state, &thread.model).await {
        Ok(found) => found,
        Err(e) => return end(&watch, "failed", Some(format!("{e:#}")), &thread.model, started, clock).await,
    };
    let session = state.cfg.session.as_ref();
    let sink = watch.clone();
    let sink: EventSink = Arc::new(move |event| sink.event(event));
    let base = session.map(|s| s.policy.clone()).unwrap_or_default();
    let inference = inference
        .unwrap_or_default()
        .merge_with_default(&state.overrides.inference_policy)
        .normalized()
        .ok()
        .flatten()
        .or_else(|| base.inference_policy);
    let mut policy = MinimalPolicy {
        sandbox_mode: thread.sandbox.clone(),
        approval: thread.approval,
        approval_hook: Some(asker(watch.clone())),
        no_tools: no_tools(&state, &thread),
        output_schema: schema.or_else(|| base.output_schema.clone()),
        event_sink: Some(sink),
        inference_policy: inference,
        steer: Some(steer),
        images,
        ..base
    };

    let cloud = session
        .and_then(|s| s.cloud.as_ref())
        .and_then(|link| link.session_id().map(|id| (&link.client, id)));
    let learning = session
        .and_then(|s| s.learning.as_ref())
        .and_then(SharedLearning::get);
    let result = match state.overrides.limits.apply(&mut policy) {
        Err(e) => Err(e),
        Ok(()) => {
            run_native_minimal_turn(MinimalTurnParams {
                root: &state.root,
                cwd: &thread.cwd,
                prompt: &prompt,
                instructions: thread.instructions.as_deref(),
                routing: &routing,
                model: &model,
                effort: thread.effort,
                requested_profile: session.map_or(HarnessProfile::Adaptive, |s| s.profile),
                resume_session_id: Some(&thread.id),
                policy,
                cloud,
                cancel: Some(stopped),
                learning: learning.as_deref(),
            })
            .await
        }
    };
    match result {
        Ok(done) => {
            if let Some(session) = session {
                let mut tally = session.tally.lock().unwrap_or_else(PoisonError::into_inner);
                tally.thread = Some(thread.id.clone());
                tally.tool_calls += done.tool_calls;
                tally.usage.merge(done.usage);
            }
            let status = match done.status.as_str() {
                "done" => "completed",
                "interrupted" => "interrupted",
                _ => "failed",
            };
            end(&watch, status, done.error, &done.model, started, clock).await
        }
        Err(e) => end(&watch, "failed", Some(format!("{e:#}")), &model, started, clock).await,
    }
}

/// The running turn of a thread, when it is the one the request expects.
fn running<T>(state: &ServerState, params: &Value, key: &str, f: impl FnOnce(&Active) -> T) -> Result<Option<T>, Fault> {
    let id = param(params, "threadId").ok_or_else(|| invalid("`threadId` is required"))?;
    let expected = param(params, key);
    let active = state.active();
    Ok(active.get(id).filter(|turn| expected.is_none_or(|e| e == turn.turn)).map(f))
}

pub(super) fn steer(state: &ServerState, params: &Value) -> Reply {
    let sent = input(params)?;
    let content = user_content(&sent.text, &sent.images);
    let turn = running(state, params, "expectedTurnId", |active| {
        active.steer.lock().unwrap_or_else(PoisonError::into_inner).push(content.clone());
        active.turn.clone()
    })?
    .ok_or_else(|| (-32600, "no active turn to steer".to_string()))?;
    Ok(json!({ "turnId": turn }))
}

pub(super) fn interrupt(state: &ServerState, params: &Value) -> Reply {
    running(state, params, "turnId", |active| {
        let _ = active.cancel.send(true);
    })?;
    Ok(json!({}))
}

/// Compaction is a turn of its own, holding the one item.
pub(super) async fn compact(state: &Arc<ServerState>, params: &Value) -> Reply {
    let id = param(params, "threadId").ok_or_else(|| invalid("`threadId` is required"))?;
    let mut thread = thread::find(state, id).await?;
    let clock = Instant::now();
    let Opened { turn, started, .. } = open(state, &mut thread, None, None).await?;
    let watch = Watch::new(state, &thread, turn);
    let compacted = SessionStore::open(&state.root, id).and_then(|store| {
        if let Some(mut context) = store.load_context()? {
            if context.compact() {
                store.save_context(&context)?;
            }
        }
        Ok(())
    });
    let item = json!({ "type": "contextCompaction", "id": watch.item_id("compaction") });
    state.notify(
        "item/started",
        json!({ "threadId": id, "turnId": watch.turn, "startedAtMs": super::unix_ms(), "item": item }),
    );
    watch.completed(&mut watch.live(), item);
    let error = compacted.err().map(|e| format!("{e:#}"));
    let status = if error.is_some() { "failed" } else { "completed" };
    end(&watch, status, error, &thread.model, started, clock).await;
    Ok(json!({}))
}
