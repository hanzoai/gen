//! End-to-end wire turn test executing `run_native_minimal_turn` with `ToolkitSpec::rsi()`
//! over real loopback HTTP, verifying `probe`, `edit`, `harness`, `eval`, and `repl` calls
//! in a single turn while failing closed on tools outside the active toolkit.

use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use hanzo_gen::backend::{Route, Routing};
use hanzo_gen::contract::HarnessProfile;
use hanzo_gen::embedded::minimal::{
    run_native_minimal_turn, MinimalPolicy, MinimalTurnParams, ToolkitSpec,
};
use hanzo_gen::Root;

async fn start_mock_engine(sha: String, build: String) -> (String, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let mut buf = [0u8; 4096];
            let n = stream.read(&mut buf).await.unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]);
            let body = if req.starts_with("GET /v1/learning/identity") {
                json!({
                    "base_model_sha256": sha,
                    "engine_build": build,
                    "model_id": "zen8-35b-a3b"
                })
                .to_string()
            } else {
                "{}".to_string()
            };
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes()).await;
        }
    });
    (format!("http://{addr}"), handle)
}

#[test]
fn toolkit_schema_byte_accounting_table_is_exact() {
    for expr in ["solve", "ops", "factory", "rsi", "rsi+ops", "rsi+factory"] {
        let spec = ToolkitSpec::parse(expr).unwrap();
        let acct = spec.accounting();
        assert!(acct.tool_schema_bytes > 0);
        eprintln!(
            "TOOLKIT_ACCOUNTING: expr={} count={} bytes={} lazy={:?} tools={:?}",
            acct.toolkit, acct.effective_tool_count, acct.tool_schema_bytes, acct.lazy_capabilities, acct.tools
        );
    }
}

#[tokio::test]
async fn end_to_end_wire_turn_with_rsi_toolkit_executes_probe_edit_harness_eval_repl_and_blocks_disallowed() {
    let w0_sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_string();
    let (engine_url, _engine_srv) = start_mock_engine(w0_sha.clone(), "hanzod-zen8-rc1".into()).await;

    let captured_requests: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let cap_clone = Arc::clone(&captured_requests);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let engine_url_for_mock = engine_url.clone();
    let w0_for_mock = w0_sha.clone();

    let _model_srv = tokio::spawn(async move {
        let mut step = 0usize;
        while let Ok((mut stream, _)) = listener.accept().await {
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let mut head_end = None;
            let mut clen = 0usize;
            while let Ok(n) = stream.read(&mut tmp).await {
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
                if head_end.is_none() {
                    if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        head_end = Some(p + 4);
                        for line in String::from_utf8_lossy(&buf[..p]).lines() {
                            if let Some((k, v)) = line.split_once(':') {
                                if k.trim().eq_ignore_ascii_case("content-length") {
                                    clen = v.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                    }
                }
                if let Some(s) = head_end {
                    if buf.len() >= s + clen {
                        break;
                    }
                }
            }
            if let Some(s) = head_end {
                if let Ok(req_json) = serde_json::from_slice::<Value>(&buf[s..s + clen]) {
                    cap_clone.lock().unwrap().push(req_json);
                }
            }

            step += 1;
            let body = if step == 1 {
                json!({
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [
                                {
                                    "id": "c_probe",
                                    "type": "function",
                                    "function": {
                                        "name": "probe",
                                        "arguments": json!({
                                            "op": "identity",
                                            "engine_url": engine_url_for_mock,
                                            "expected_sha256": w0_for_mock
                                        }).to_string()
                                    }
                                },
                                {
                                    "id": "c_edit",
                                    "type": "function",
                                    "function": {
                                        "name": "edit",
                                        "arguments": json!({
                                            "op": "nullspace_check",
                                            "preserved_basis": [[1.0, 0.0, 0.0]],
                                            "delta": [0.0, 0.3, 0.4]
                                        }).to_string()
                                    }
                                },
                                {
                                    "id": "c_harness",
                                    "type": "function",
                                    "function": {
                                        "name": "harness",
                                        "arguments": json!({ "op": "inspect" }).to_string()
                                    }
                                },
                                {
                                    "id": "c_eval",
                                    "type": "function",
                                    "function": {
                                        "name": "eval",
                                        "arguments": json!({
                                            "op": "m4_check",
                                            "baseline_w0_sha256": w0_for_mock,
                                            "candidate_w0_sha256": w0_for_mock,
                                            "delta_l2": 0.5,
                                            "b": 1,
                                            "c": 11
                                        }).to_string()
                                    }
                                },
                                {
                                    "id": "c_repl",
                                    "type": "function",
                                    "function": {
                                        "name": "repl",
                                        "arguments": json!({
                                            "lang": "sh",
                                            "code": "echo rsi-repl-ok"
                                        }).to_string()
                                    }
                                },
                                {
                                    "id": "c_denied",
                                    "type": "function",
                                    "function": {
                                        "name": "fs",
                                        "arguments": json!({ "op": "stat", "path": "." }).to_string()
                                    }
                                }
                            ]
                        }
                    }],
                    "usage": { "prompt_tokens": 200, "completion_tokens": 50 }
                })
            } else {
                json!({
                    "choices": [{
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "RSI turn verified: probe, edit, harness, eval, repl all passed."
                        }
                    }],
                    "usage": { "prompt_tokens": 350, "completion_tokens": 20 }
                })
            };
            let s = body.to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{s}",
                s.len()
            );
            let _ = stream.write_all(resp.as_bytes()).await;
        }
    });

    let root_dir = tempfile::tempdir().unwrap();
    let ws_dir = tempfile::tempdir().unwrap();
    let routing = Route::Via(Routing::Gateway {
        api: format!("http://{addr}"),
        token: "local-test".into(),
        org: None,
        model: "zen8-35b-a3b".into(),
        small_fast_model: "zen8-35b-a3b".into(),
        context_window: 262_144,
    });
    let policy = MinimalPolicy {
        toolkit: ToolkitSpec::rsi(),
        ..Default::default()
    };

    let res = run_native_minimal_turn(MinimalTurnParams {
        root: &Root::at(root_dir.path()),
        cwd: ws_dir.path(),
        prompt: "Verify engine identity, nullspace delta, harness config, M4 gate, and repl.",
        instructions: None,
        routing: &routing,
        model: "zen8-35b-a3b",
        effort: None,
        requested_profile: HarnessProfile::Minimal,
        resume_session_id: None,
        policy,
        cloud: None,
        cancel: None,
        learning: None,
    })
    .await
    .unwrap();

    assert!(res.ok, "expected RSI wire turn to succeed: {:?}", res.error);
    assert_eq!(res.policy_violations, 1, "disallowed tool `fs` must be blocked fail-closed");
    assert_eq!(res.tool_calls, 5, "5 allowed tools (probe, edit, harness, eval, repl) executed");

    let status = res.profile_status.as_ref().unwrap();
    assert_eq!(status.model_facing_tool_count, 9);
    assert_eq!(
        status.tool_names,
        vec!["shell", "repl", "corpus", "probe", "edit", "quant", "memory", "harness", "eval"]
    );
    assert!(status.validate().passed, "status must satisfy contract conformance");

    let reqs = captured_requests.lock().unwrap();
    assert_eq!(reqs.len(), 2);
    let wire_tools = reqs[0]["tools"].as_array().unwrap();
    assert_eq!(wire_tools.len(), 9);
    let msgs = reqs[1]["messages"].as_array().unwrap();
    for (cid, needle) in [
        ("c_probe", "\"verified\":true"),
        ("c_edit", "\"passed\":true"),
        ("c_harness", "\"active_toolkit\":\"rsi\""),
        ("c_eval", "\"m4_passed\":true"),
        ("c_repl", "rsi-repl-ok"),
        ("c_denied", "policy_violation"),
    ] {
        let tool_msg = msgs
            .iter()
            .find(|m| m["role"] == "tool" && m["tool_call_id"] == cid)
            .unwrap_or_else(|| panic!("missing tool response for {cid}"));
        let content = tool_msg["content"].as_str().unwrap();
        assert!(
            content.contains(needle),
            "tool {cid} expected '{needle}', got: {content}"
        );
    }
}
