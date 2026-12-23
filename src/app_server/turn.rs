//! Turn execution and streaming JSON-RPC 2.0 notifications for `gen app-server`.

use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::watch;

use crate::backend::BackendKind;
use crate::contract::HarnessProfile;
use crate::embedded::minimal::protocol::{new_turn_id, validate_schema_object};
use crate::embedded::minimal::{
    run_native_minimal_turn, EventSink, MinimalPolicy, MinimalTurnParams, NativeTurnEvent,
    SessionStore,
};
use crate::native_repl::resolve_native_route;
use crate::policy::InferencePolicy;
use crate::reasoning::ReasoningEffort;
use crate::routing::resolve_routing;
use crate::settings::Settings;

use super::{
    extract_prompt_from_params, parse_approval_override, parse_sandbox_override, unix_ms,
    unix_secs, ActiveTurn, ServerState, ThreadState,
};

pub(super) async fn handle_turn_start(
    state: &Arc<ServerState>,
    params: Value,
) -> std::result::Result<Value, (i32, String)> {
    let thread_id = params
        .get("threadId")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| (-32602, "turn/start requires `threadId`".to_string()))?
        .to_string();
    let prompt = extract_prompt_from_params(&params).map_err(|e| (-32602, e.to_string()))?;

    let output_schema = match params.get("outputSchema") {
        Some(v) if !v.is_null() => {
            Some(validate_schema_object(v.clone()).map_err(|e| (-32602, e.to_string()))?)
        }
        _ => None,
    };
    let inference_policy = match params
        .get("inferencePolicy")
        .or_else(|| params.get("inference_policy"))
    {
        Some(v) if !v.is_null() => {
            let parsed: InferencePolicy = serde_json::from_value(v.clone())
                .map_err(|e| (-32602, format!("invalid inference_policy: {e}")))?;
            parsed.normalized().map_err(|e| (-32602, e.to_string()))?
        }
        _ => None,
    };

    let (thread_snapshot, resume_existing) = {
        let mut threads = state.threads.lock().await;
        let t = threads
            .get_mut(&thread_id)
            .ok_or_else(|| (-32000, format!("unknown thread '{thread_id}'")))?;
        if let Some(m) = params
            .get("model")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            t.model = crate::enso::normalize_enso_model(m).to_string();
        }
        if let Some(cwd) = params
            .get("cwd")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        {
            t.cwd = PathBuf::from(cwd);
        }
        if let Some(eff) = params
            .get("effort")
            .and_then(Value::as_str)
            .and_then(ReasoningEffort::parse)
        {
            t.effort = Some(eff);
        }
        if params.get("approvalPolicy").is_some() {
            t.approval = parse_approval_override(params.get("approvalPolicy"), t.approval);
        }
        if params.get("sandboxPolicy").is_some() || params.get("sandbox").is_some() {
            t.sandbox = parse_sandbox_override(
                params.get("sandboxPolicy").or_else(|| params.get("sandbox")),
                &t.sandbox,
            );
        }
        let was_started = t.has_started_session;
        t.has_started_session = true;
        t.updated_at = unix_secs();
        (t.clone(), was_started)
    };

    let turn_id = new_turn_id();
    let (cancel_tx, cancel_rx) = watch::channel(false);
    state.active_turns.lock().await.insert(
        thread_id.clone(),
        ActiveTurn {
            turn_id: turn_id.clone(),
            cancel_tx,
        },
    );

    let ack_turn = json!({
        "id": turn_id,
        "items": [],
        "itemsView": "notLoaded",
        "status": "inProgress",
        "error": null,
        "startedAt": null,
        "completedAt": null,
        "durationMs": null,
    });

    let state_bg = Arc::clone(state);
    let tid_bg = thread_id.clone();
    let turn_id_bg = turn_id.clone();
    tokio::spawn(async move {
        execute_turn_bg(
            state_bg,
            tid_bg,
            turn_id_bg,
            thread_snapshot,
            resume_existing,
            prompt,
            output_schema,
            inference_policy,
            cancel_rx,
        )
        .await;
    });

    Ok(json!({ "turn": ack_turn }))
}

#[allow(clippy::too_many_arguments)]
async fn execute_turn_bg(
    state: Arc<ServerState>,
    thread_id: String,
    turn_id: String,
    thread: ThreadState,
    resume_existing: bool,
    prompt: String,
    output_schema: Option<Value>,
    inference_policy: Option<InferencePolicy>,
    cancel_rx: watch::Receiver<bool>,
) {
    let started_at = unix_secs();
    let started_inst = std::time::Instant::now();
    let out = state.out_tx.clone();

    let _ = out.send(json!({
        "jsonrpc": "2.0",
        "method": "thread/status/changed",
        "params": {
            "threadId": thread_id,
            "status": { "type": "active", "activeFlags": [] }
        }
    }));
    let _ = out.send(json!({
        "jsonrpc": "2.0",
        "method": "turn/started",
        "params": {
            "threadId": thread_id,
            "turn": {
                "id": turn_id,
                "items": [],
                "itemsView": "notLoaded",
                "status": "inProgress",
                "error": null,
                "startedAt": started_at,
                "completedAt": null,
                "durationMs": null,
            }
        }
    }));

    let profile = state.host.profile().await;
    let identity = state.host.account(&state.cfg.brand).await.ok().flatten();
    let bearer = identity.as_ref().map(|a| a.token.clone());
    let settings = Settings::load_readonly(&state.root);
    let active_org = profile
        .org
        .as_deref()
        .or_else(|| identity.as_ref().map(|a| a.owner.as_str()));
    let api_override = state
        .cfg
        .api_override
        .as_deref()
        .or(state.overrides.base_url.as_deref());

    let route_res = resolve_routing(
        &*state.host,
        profile.provider.as_deref(),
        &settings,
        true,
        BackendKind::Dev,
        &profile.api,
        bearer.as_deref(),
        active_org,
        Some(&thread.model),
    )
    .and_then(|r| {
        resolve_native_route(
            r,
            &profile.api,
            profile.local,
            active_org,
            Some(&thread.model),
            &settings,
            api_override,
        )
    });

    let (routing, model_id) = match route_res {
        Ok(pair) => pair,
        Err(e) => {
            finish_turn_notification(
                &state,
                &thread_id,
                &turn_id,
                "failed",
                Some(format!("{e:#}")),
                &thread.model,
                started_at,
                started_inst.elapsed().as_millis() as i64,
            )
            .await;
            return;
        }
    };

    let out_sink = out.clone();
    let tid_sink = thread_id.clone();
    let turn_sink = turn_id.clone();
    let cwd_sink = thread.cwd.display().to_string();
    let sink: EventSink = Arc::new(move |ev: NativeTurnEvent| match ev {
        NativeTurnEvent::ToolStarted {
            id,
            command,
            workdir,
        } => {
            let _ = out_sink.send(json!({
                "jsonrpc": "2.0",
                "method": "item/started",
                "params": {
                    "threadId": tid_sink,
                    "turnId": turn_sink,
                    "startedAtMs": unix_ms(),
                    "item": {
                        "type": "commandExecution",
                        "id": id,
                        "command": command,
                        "commandActions": [],
                        "cwd": if workdir.is_empty() { cwd_sink.clone() } else { workdir },
                        "status": "inProgress",
                    }
                }
            }));
        }
        NativeTurnEvent::ToolCompleted {
            id,
            command,
            workdir,
            output,
            exit_code,
            timed_out,
            duration_ms,
        } => {
            let status = if exit_code == 0 && !timed_out { "completed" } else { "failed" };
            let _ = out_sink.send(json!({
                "jsonrpc": "2.0",
                "method": "item/completed",
                "params": {
                    "threadId": tid_sink,
                    "turnId": turn_sink,
                    "completedAtMs": unix_ms(),
                    "item": {
                        "type": "commandExecution",
                        "id": id,
                        "command": command,
                        "commandActions": [],
                        "cwd": if workdir.is_empty() { cwd_sink.clone() } else { workdir },
                        "aggregatedOutput": output,
                        "exitCode": exit_code,
                        "durationMs": duration_ms,
                        "status": status,
                    }
                }
            }));
        }
        NativeTurnEvent::AssistantMessage { id, text } => {
            let now = unix_ms();
            let _ = out_sink.send(json!({
                "jsonrpc": "2.0",
                "method": "item/started",
                "params": {
                    "threadId": tid_sink,
                    "turnId": turn_sink,
                    "startedAtMs": now,
                    "item": { "type": "agentMessage", "id": id, "text": "" }
                }
            }));
            let _ = out_sink.send(json!({
                "jsonrpc": "2.0",
                "method": "item/agentMessage/delta",
                "params": {
                    "threadId": tid_sink,
                    "turnId": turn_sink,
                    "itemId": id,
                    "delta": text,
                }
            }));
            let _ = out_sink.send(json!({
                "jsonrpc": "2.0",
                "method": "item/completed",
                "params": {
                    "threadId": tid_sink,
                    "turnId": turn_sink,
                    "completedAtMs": unix_ms(),
                    "item": { "type": "agentMessage", "id": id, "text": text }
                }
            }));
        }
        NativeTurnEvent::TurnCompleted { model, usage, .. } => {
            let inp = usage.input_tokens.unwrap_or(0);
            let cached = usage.cache_read_tokens.unwrap_or(0);
            let out_tok = usage.output_tokens.unwrap_or(0);
            let total = inp.saturating_add(out_tok);
            let cw = crate::catalog::context_window_for(&model);
            let breakdown = json!({
                "totalTokens": total,
                "inputTokens": inp,
                "cachedInputTokens": cached,
                "cacheWriteInputTokens": usage.cache_write_tokens.unwrap_or(0),
                "outputTokens": out_tok,
                "reasoningOutputTokens": 0,
            });
            let _ = out_sink.send(json!({
                "jsonrpc": "2.0",
                "method": "thread/tokenUsage/updated",
                "params": {
                    "threadId": tid_sink,
                    "turnId": turn_sink,
                    "tokenUsage": {
                        "total": breakdown,
                        "last": breakdown,
                        "modelContextWindow": cw,
                    }
                }
            }));
        }
        _ => {}
    });

    if !resume_existing {
        if let Ok(store) = SessionStore::open(&state.root, &thread_id) {
            if store.load_context().ok().flatten().is_none() {
                let sys = crate::embedded::minimal::build_native_system_prompt(
                    state.overrides.disable_tools,
                    thread.instructions.as_deref(),
                    output_schema.as_ref(),
                );
                let _ = store.save_context(&crate::embedded::minimal::WorkingContext {
                    session_id: thread_id.clone(),
                    turn: 0,
                    compactions: 0,
                    messages: vec![json!({ "role": "system", "content": sys })],
                });
            }
        }
    }

    let merged_inference_policy = inference_policy
        .unwrap_or_default()
        .merge_with_default(&state.overrides.inference_policy)
        .normalized()
        .ok()
        .flatten();
    let mut policy = MinimalPolicy {
        sandbox_mode: thread.sandbox.clone(),
        approval: thread.approval,
        no_tools: state.overrides.disable_tools,
        output_schema,
        event_sink: Some(sink),
        inference_policy: merged_inference_policy,
        ..Default::default()
    };

    let res = match state.overrides.limits.apply(&mut policy) {
        Err(e) => Err(e),
        Ok(()) => run_native_minimal_turn(MinimalTurnParams {
        root: &state.root,
        cwd: &thread.cwd,
        prompt: &prompt,
        instructions: thread.instructions.as_deref(),
        routing: &routing,
        model: &model_id,
        effort: thread.effort,
        requested_profile: HarnessProfile::Adaptive,
        resume_session_id: Some(thread_id.as_str()),
        policy,
        cloud: None,
        cancel: Some(cancel_rx),
        learning: None,
    })
    .await,
    };

    let dur = started_inst.elapsed().as_millis() as i64;
    match res {
        Ok(turn_res) => {
            let status = match turn_res.status.as_str() {
                "done" => "completed",
                "interrupted" => "interrupted",
                _ => "failed",
            };
            finish_turn_notification(
                &state,
                &thread_id,
                &turn_id,
                status,
                turn_res.error,
                &turn_res.model,
                started_at,
                dur,
            )
            .await;
        }
        Err(e) => {
            finish_turn_notification(
                &state,
                &thread_id,
                &turn_id,
                "failed",
                Some(format!("{e:#}")),
                &model_id,
                started_at,
                dur,
            )
            .await;
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn finish_turn_notification(
    state: &Arc<ServerState>,
    thread_id: &str,
    turn_id: &str,
    status: &str,
    error: Option<String>,
    served_model: &str,
    started_at: i64,
    duration_ms: i64,
) {
    state.active_turns.lock().await.remove(thread_id);
    let _ = state.out_tx.send(json!({
        "jsonrpc": "2.0",
        "method": "thread/status/changed",
        "params": {
            "threadId": thread_id,
            "status": { "type": "idle" }
        }
    }));
    let err_obj = error.map(|m| json!({ "message": m }));
    let _ = state.out_tx.send(json!({
        "jsonrpc": "2.0",
        "method": "turn/completed",
        "params": {
            "threadId": thread_id,
            "model": served_model,
            "turn": {
                "id": turn_id,
                "items": [],
                "itemsView": "notLoaded",
                "status": status,
                "error": err_obj,
                "startedAt": started_at,
                "completedAt": unix_secs(),
                "durationMs": duration_ms,
            }
        }
    }));
}

pub(super) async fn handle_turn_interrupt(
    state: &Arc<ServerState>,
    params: Value,
) -> std::result::Result<Value, (i32, String)> {
    let thread_id = params
        .get("threadId")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| (-32602, "turn/interrupt requires `threadId`".to_string()))?;
    let expected_turn = params.get("turnId").and_then(Value::as_str);

    let active = state.active_turns.lock().await;
    if let Some(turn) = active.get(thread_id) {
        if expected_turn.is_none() || expected_turn == Some(turn.turn_id.as_str()) {
            let _ = turn.cancel_tx.send(true);
        }
    }
    Ok(json!({}))
}
