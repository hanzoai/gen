//! What bounds a turn: steps, repeated failures, compaction, timeouts; and what stays warm across it.

use super::*;

fn shell_call(command: &str) -> (u16, Value) {
    (
        200,
        json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "tc",
                        "type": "function",
                        "function": { "name": "shell", "arguments": json!({ "command": command }).to_string() }
                    }]
                }
            }],
            "usage": { "prompt_tokens": 10, "completion_tokens": 5 }
        }),
    )
}

async fn turn_with(server: &MockModelServer, policy: MinimalPolicy) -> EmbeddedTurnResult {
    let root_dir = tempfile::tempdir().unwrap();
    let ws_dir = tempfile::tempdir().unwrap();
    let host = Arc::new(StaticHost::local(server.base_url()));
    let mut req = EmbeddedTurnRequest::new(Root::at(root_dir.path()), ws_dir.path(), "Keep going");
    req.profile = HarnessProfile::Minimal;
    req.minimal_policy = Some(MinimalPolicy { sandbox_mode: "danger-full-access".into(), ..policy });
    run_embedded_turn(host, req).await.unwrap()
}

#[cfg(unix)]
#[tokio::test]
async fn a_turn_with_no_limit_runs_past_a_thousand_steps_and_finishes_when_the_model_does() {
    let server = MockModelServer::start(vec![shell_call("true"); 1100]).await;
    let res = turn_with(&server, MinimalPolicy::default()).await;
    assert!(res.ok, "{res:?}");
    assert_eq!(res.tool_calls, 1100, "{res:?}");
    assert_eq!(server.captured_json().len(), 1101, "1100 rounds of tools, then the model's last word");
}

#[cfg(unix)]
#[tokio::test]
async fn a_step_limit_a_caller_sets_still_stops_the_turn() {
    let server = MockModelServer::start(vec![shell_call("true"); 50]).await;
    let res = turn_with(&server, MinimalPolicy { max_steps: Some(7), ..Default::default() }).await;
    assert!(!res.ok, "{res:?}");
    let error = res.error.as_deref().unwrap_or_default();
    assert!(error.contains("step limit exceeded (8 > max_steps 7)"), "{error}");
    assert_eq!(res.tool_calls, 7, "{res:?}");
}

#[cfg(unix)]
#[tokio::test]
async fn a_command_that_keeps_failing_earns_the_model_a_note_and_the_turn_goes_on() {
    let server = MockModelServer::start(vec![shell_call("false"); 12]).await;
    let res = turn_with(&server, MinimalPolicy::default()).await;
    assert!(res.ok, "the run is never ended for it: {res:?}");
    assert_eq!(res.tool_calls, 12);
    let bodies = server.captured_json();
    let notes: Vec<usize> = bodies
        .iter()
        .enumerate()
        .filter(|(_, b)| b["messages"].as_array().unwrap().iter().any(|m| m["content"].as_str().is_some_and(|c| c.contains("failed 5 times in a row"))))
        .map(|(i, _)| i)
        .collect();
    assert_eq!(notes.first(), Some(&5), "the note first reaches the model in the request after the fifth failure");
    let last = bodies.last().unwrap()["messages"].to_string();
    assert!(last.contains("failed 10 times in a row"), "and again after the tenth");
}

#[test]
fn compaction_keeps_the_active_task_and_all_outstanding_tool_results() {
    use crate::embedded::minimal::WorkingContext;
    let mut ctx = WorkingContext {
        session_id: "tools".into(),
        turn: 2,
        compactions: 0,
        messages: vec![
            json!({"role":"system","content":"rules"}),
            json!({"role":"user","content":"earlier".repeat(300)}),
            json!({"role":"assistant","content":"finished"}),
            json!({"role":"developer","content":"scope"}),
            json!({"role":"user","content":"current".repeat(200)}),
            json!({"role":"assistant","tool_calls":[{"id":"a"},{"id":"b"}]}),
            json!({"role":"tool","tool_call_id":"a","content":"result one"}),
            json!({"role":"tool","tool_call_id":"b","content":"result two"}),
        ],
    };
    let original = ctx.messages.clone();
    assert!(ctx.compact());
    assert_eq!(ctx.messages[0], original[0]);
    assert!(ctx.messages.ends_with(&original[3..]));
    let mut bytes = serde_json::to_vec(&original).unwrap().len();
    loop {
        let next = serde_json::to_vec(&ctx.messages).unwrap().len();
        assert!(next < bytes);
        bytes = next;
        if !ctx.compact() {
            break;
        }
    }
    assert!(ctx.messages.ends_with(&original[3..]));
}

#[cfg(unix)]
#[tokio::test]
async fn compact_before_overflow_uses_last_usage_and_keeps_parallel_calls() {
    let shell = |id: &str, command: &str| json!({
        "id": id, "type": "function",
        "function": {"name": "shell", "arguments": json!({"command": command}).to_string()}
    });
    for (last, compact) in [(500_000, false), (930_000, true)] {
        let server = MockModelServer::start(vec![
            (200, json!({
                "choices":[{"message":{"role":"assistant","tool_calls":[shell("a","printf '%02000d' 1")]}}],
                "usage":{"prompt_tokens":500_000,"completion_tokens":25}
            })),
            (200, json!({
                "choices":[{"message":{"role":"assistant","tool_calls":[shell("b","printf ok"),shell("c","printf end")]}}],
                "usage":{"prompt_tokens":last,"completion_tokens":25}
            })),
            (200, json!({"choices":[{"message":{"role":"assistant","content":"done"}}]})),
        ]).await;
        let root = tempfile::tempdir().unwrap();
        let ws = tempfile::tempdir().unwrap();
        let mut req = EmbeddedTurnRequest::new(Root::at(root.path()), ws.path(), "complete both steps");
        req.profile = HarnessProfile::Minimal;
        req.model = Some("enso-pro".into());
        let result = run_embedded_turn(Arc::new(StaticHost::local(server.base_url())), req).await.unwrap();
        assert_eq!(result.text.as_deref(), Some("done"));
        let bodies = server.captured_json();
        assert_eq!(bodies.len(), 3);
        let messages = bodies[2]["messages"].as_array().unwrap();
        let tail = &messages[messages.len() - 3..];
        assert_eq!(tail[0]["tool_calls"][0]["id"], "b");
        assert_eq!(tail[0]["tool_calls"][1]["id"], "c");
        assert_eq!(tail[1]["tool_call_id"], "b");
        assert_eq!(tail[2]["tool_call_id"], "c");
        assert!(messages.iter().any(|m| m["content"] == "complete both steps"));
        assert_eq!(messages.iter().any(|m| m["tool_call_id"] == "a"), !compact);
        assert_eq!(result.profile_events.iter().filter(|e| e["phase"] == "compaction").count(), usize::from(compact));
    }
}

#[test]
fn agency_first_defaults_uncap_timeouts_disable_auto_compact_and_revert_bad_history() {
    use crate::embedded::minimal::protocol::format_live_meter_with_cost;
    use crate::embedded::minimal::{DEFAULT_COMPACTION_TRIGGER_BYTES, DEFAULT_MAX_COMMAND_TIMEOUT_SECS, WorkingContext};

    let policy = MinimalPolicy::default();
    assert_eq!(DEFAULT_COMPACTION_TRIGGER_BYTES, 0);
    assert_eq!(policy.compaction_trigger_bytes, 0);
    assert_eq!(DEFAULT_MAX_COMMAND_TIMEOUT_SECS, 86_400);
    assert_eq!(clamp_timeout(Some(1440), &policy), std::time::Duration::from_secs(1440));
    assert_eq!(clamp_timeout(Some(86_400), &policy), std::time::Duration::from_secs(86_400));

    let meter = format_live_meter_with_cost(3, 4200, 310, 2000, 16_000, 0, 42, Some(0.1234));
    assert!(meter.contains("ctx=~4.0kt"), "{meter}");
    assert!(meter.contains("cost=$0.1234"), "{meter}");

    let root_dir = tempfile::tempdir().unwrap();
    let store = SessionStore::open(&Root::at(root_dir.path()), "revert_check").unwrap();
    let mut ctx = WorkingContext {
        session_id: "revert_check".into(),
        turn: 1,
        compactions: 0,
        messages: vec![json!({"role": "system", "content": MINIMAL_SYSTEM_PROMPT})],
    };
    let snap = store.snapshot_context(&ctx).unwrap();
    std::fs::write(&store.working_context_path, b"{not json").unwrap();
    let err = store.sync_model_history_edit(&mut ctx, &snap).unwrap_err();
    assert!(err.contains("reverted"), "{err}");
    assert_eq!(std::fs::read(&store.working_context_path).unwrap(), snap);
}

#[cfg(unix)]
#[tokio::test]
async fn minimal_native_repl_persists_state_across_steps_resets_and_rejects_lang_p() {
    let root_dir = tempfile::tempdir().unwrap();
    let ws_dir = tempfile::tempdir().unwrap();
    let root = Root::at(root_dir.path());

    let server = MockModelServer::start(vec![
        // Step 1: set x = 21 in default py repl
        (
            200,
            json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [{
                            "id": "call_r1",
                            "type": "function",
                            "function": {
                                "name": "repl",
                                "arguments": r#"{"code":"x = 21\nimport math"}"#
                            }
                        }]
                    }
                }]
            }),
        ),
        // Step 2: evaluate x * 2 on the warm kernel + reject invalid lang "p"
        (
            200,
            json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [
                            {
                                "id": "call_r2",
                                "type": "function",
                                "function": {
                                    "name": "repl",
                                    "arguments": r#"{"code":"x * 2"}"#
                                }
                            },
                            {
                                "id": "call_bad_lang",
                                "type": "function",
                                "function": {
                                    "name": "repl",
                                    "arguments": r#"{"code":"1+1","lang":"p"}"#
                                }
                            }
                        ]
                    }
                }]
            }),
        ),
        // Step 3: reset kernel and confirm x is gone
        (
            200,
            json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [{
                            "id": "call_r3",
                            "type": "function",
                            "function": {
                                "name": "repl",
                                "arguments": r#"{"code":"x","reset":true}"#
                            }
                        }]
                    }
                }]
            }),
        ),
        (
            200,
            json!({
                "choices": [{ "message": { "role": "assistant", "content": "repl-verified" } }]
            }),
        ),
    ])
    .await;

    let host = Arc::new(StaticHost::local(server.base_url()));
    let mut req = EmbeddedTurnRequest::new(root.clone(), ws_dir.path(), "Run stateful python");
    req.profile = HarnessProfile::Minimal;
    let res = run_embedded_turn(host, req).await.unwrap();
    assert!(res.ok, "{res:?}");
    assert_eq!(res.text.as_deref(), Some("repl-verified"));
    assert_eq!(res.tool_calls, 4);

    let captured = server.captured_json();
    assert_eq!(captured.len(), 4);
    let final_msgs = captured[3]["messages"].as_array().unwrap();
    let msg_for = |id: &str| -> Value {
        let content = final_msgs
            .iter()
            .find(|m| m["tool_call_id"] == id)
            .unwrap()["content"]
            .as_str()
            .unwrap();
        serde_json::from_str(content).unwrap()
    };
    let r1 = msg_for("call_r1");
    let r2 = msg_for("call_r2");
    let r3 = msg_for("call_r3");
    assert_eq!(r1["exit_code"], 0);
    assert_eq!(r2["exit_code"], 0);
    assert_eq!(r2["output"].as_str().unwrap().trim(), "42");
    assert_eq!(r1["pid"], r2["pid"], "step 2 must reuse warm py kernel PID");
    assert_eq!(r3["exit_code"], 1);
    assert_eq!(r3["reset"], true);
    assert!(r3["output"].as_str().unwrap().contains("NameError"));
    assert_ne!(r3["pid"], r1["pid"], "reset must spawn fresh py kernel PID");

    let bad_lang_content = final_msgs
        .iter()
        .find(|m| m["tool_call_id"] == "call_bad_lang")
        .unwrap()["content"]
        .as_str()
        .unwrap();
    assert!(bad_lang_content.contains("invalid repl lang 'p'"), "{bad_lang_content}");
}
