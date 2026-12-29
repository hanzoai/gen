//! Running turns: start, steer, interrupt, compaction, and the approvals a turn asks for.

use base64::Engine as _;
use serde_json::{json, Value};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, PoisonError};
use tokio::sync::{oneshot, watch};

use crate::backend::BackendKind;
use crate::contract::HarnessProfile;
use crate::embedded::minimal::protocol::{new_turn_id, user_content, validate_schema_object};
use crate::embedded::minimal::{
    build_native_system_prompt, run_native_minimal_turn, ApprovalFn, Ask, EventSink, MinimalPolicy,
    MinimalTurnParams, SessionStore, WorkingContext,
};
use crate::native_repl::resolve_native_route;
use crate::policy::InferencePolicy;
use crate::routing::resolve_routing;
use crate::settings::Settings;

use super::items::{Live, Watch};
use super::thread::{self, Thread};
use super::{failed, invalid, param, unix_secs, Active, Fault, Reply, ServerState, Steer};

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

fn user_item(id: &str, parts: &[Value]) -> Value {
    json!({ "type": "userMessage", "id": id, "content": parts })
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

/// Tell the interface a turn began.
fn begin(state: &ServerState, thread: &str, turn: &str, started: i64) {
    state.notify(
        "thread/status/changed",
        json!({ "threadId": thread, "status": { "type": "active", "activeFlags": [] } }),
    );
    state.notify("turn/started", json!({ "threadId": thread, "turn": turn_json(turn, "inProgress", started) }));
}

/// Record the turn on its thread and tell the interface how it ended.
async fn end(watch: &Watch, status: &str, error: Option<String>, model: &str, started: i64, clock: std::time::Instant) {
    let state = &watch.state;
    let (items, total) = {
        let mut live = watch.live();
        watch.close(&mut live, None);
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
    state.active().remove(&watch.thread);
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
                    "command": ask.command,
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
    let Input { text: prompt, images, parts } = input(params)?;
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
    let (turn, stopped, steer) = claim(state, id)?;
    let started = unix_secs();
    let user = user_item(&format!("{turn}-user"), &parts);
    if thread.preview.is_empty() {
        thread.preview = crate::stream::cut(&prompt, 200);
    }
    let mut record = turn_json(&turn, "inProgress", started);
    record["items"] = json!([user]);
    record["itemsView"] = json!("full");
    thread.turns.push(record);
    thread.updated = started;
    thread::keep(state, thread.clone()).await;

    let reply = json!({ "turn": turn_json(&turn, "inProgress", started) });
    let watch = Arc::new(Watch {
        state: state.clone(),
        thread: id.to_string(),
        turn,
        window: crate::catalog::context_window_for(&thread.model),
        live: Live::new(thread.usage),
    });
    begin(state, id, &watch.turn, started);
    for method in ["item/started", "item/completed"] {
        state.notify(
            method,
            json!({ "threadId": id, "turnId": watch.turn, "item": user, "startedAtMs": super::unix_ms(), "completedAtMs": super::unix_ms() }),
        );
    }
    let job = Job { thread, prompt, images, schema, inference, stopped, steer };
    tokio::spawn(run(watch, job, started));
    Ok(reply)
}

async fn run(watch: Arc<Watch>, job: Job, started: i64) {
    let clock = std::time::Instant::now();
    let state = watch.state.clone();
    let Job { thread, prompt, images, schema, inference, stopped, steer } = job;
    let (routing, model) = match route(&state, &thread.model).await {
        Ok(found) => found,
        Err(e) => return end(&watch, "failed", Some(format!("{e:#}")), &thread.model, started, clock).await,
    };
    let session = state.cfg.session.as_ref();
    let no_tools = session.map_or(state.overrides.disable_tools, |s| s.policy.no_tools);

    // A thread's first turn writes its system prompt, so resume finds one.
    if let Ok(store) = SessionStore::open(&state.root, &thread.id) {
        if store.load_context().ok().flatten().is_none() {
            let system = build_native_system_prompt(no_tools, thread.instructions.as_deref(), schema.as_ref());
            let _ = store.save_context(&WorkingContext {
                session_id: thread.id.clone(),
                turn: 0,
                compactions: 0,
                messages: vec![json!({ "role": "system", "content": system })],
            });
        }
    }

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
        no_tools,
        output_schema: schema.or_else(|| base.output_schema.clone()),
        event_sink: Some(sink),
        inference_policy: inference,
        steer: Some(steer),
        images,
        ..base
    };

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
                cloud: session.and_then(|s| s.cloud.as_ref()).map(|(c, id)| (c, id.as_str())),
                cancel: Some(stopped),
                learning: session.and_then(|s| s.learning.as_deref()),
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
    let (turn, _, _) = claim(state, id)?;
    let (started, clock) = (unix_secs(), std::time::Instant::now());
    let mut record = turn_json(&turn, "inProgress", started);
    record["items"] = json!([]);
    thread.turns.push(record);
    thread::keep(state, thread.clone()).await;
    let watch = Watch {
        state: state.clone(),
        thread: id.to_string(),
        turn,
        window: 0,
        live: Live::new(thread.usage),
    };
    begin(state, id, &watch.turn, started);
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
