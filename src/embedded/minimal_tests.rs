use super::*;
use crate::contract::{
    serialized_tool_schema_bytes, HarnessProfile, HarnessVerificationStatus,
    PLATFORM_REPL_TOOL_NAME, PLATFORM_SHELL_TOOL_NAME,
};
use crate::embedded::minimal::{
    bound_and_spill_output, clamp_timeout, minimal_tools_json, structured_reference_tools_schema,
    MinimalPolicy, SessionStore, HARD_MAX_COMMAND_TIMEOUT_SECS, MINIMAL_SYSTEM_PROMPT,
};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Local loopback OpenAI-compatible mock server that records EVERY raw serialized
/// HTTP request body sent on the wire so tests prove invariants on actual JSON payloads.
struct MockModelServer {
    port: u16,
    captured: Arc<Mutex<Vec<String>>>,
}

impl MockModelServer {
    async fn start(responses: Vec<(u16, Value)>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let captured = Arc::new(Mutex::new(Vec::new()));
        let queue = Arc::new(Mutex::new(VecDeque::from(responses)));
        let cap_ref = captured.clone();

        tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let cap = cap_ref.clone();
                let q = queue.clone();
                tokio::spawn(async move {
                    let mut buf: Vec<u8> = Vec::new();
                    loop {
                        let head_end = loop {
                            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                break pos;
                            }
                            let mut chunk = [0u8; 4096];
                            match stream.read(&mut chunk).await {
                                Ok(0) | Err(_) => return,
                                Ok(n) => buf.extend_from_slice(&chunk[..n]),
                            }
                        };
                        let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
                        let mut content_length = 0usize;
                        for line in head.split("\r\n").skip(1) {
                            if let Some((k, v)) = line.split_once(':') {
                                if k.trim().eq_ignore_ascii_case("content-length") {
                                    content_length = v.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                        let body_start = head_end + 4;
                        while buf.len() < body_start + content_length {
                            let mut chunk = [0u8; 4096];
                            match stream.read(&mut chunk).await {
                                Ok(0) => break,
                                Ok(n) => buf.extend_from_slice(&chunk[..n]),
                                Err(_) => return,
                            }
                        }
                        let raw_body = String::from_utf8_lossy(
                            &buf[body_start..(body_start + content_length).min(buf.len())],
                        )
                        .to_string();
                        cap.lock().unwrap().push(raw_body);

                        let (code, payload) = q.lock().unwrap().pop_front().unwrap_or_else(|| {
                            (
                                200,
                                json!({
                                    "choices": [{ "message": { "role": "assistant", "content": "done" } }],
                                    "usage": { "prompt_tokens": 10, "completion_tokens": 5 }
                                }),
                            )
                        });
                        let status_line = match code {
                            200 => "200 OK",
                            400 => "400 Bad Request",
                            _ => "500 Internal Server Error",
                        };
                        let body_str = payload.to_string();
                        let resp = format!(
                            "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{body_str}",
                            body_str.len()
                        );
                        if stream.write_all(resp.as_bytes()).await.is_err() {
                            return;
                        }
                        let _ = stream.flush().await;
                        let consumed = body_start + content_length;
                        buf.drain(..consumed.min(buf.len()));
                    }
                });
            }
        });

        Self { port, captured }
    }

    fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    fn captured_json(&self) -> Vec<Value> {
        self.captured
            .lock()
            .unwrap()
            .iter()
            .map(|raw| serde_json::from_str::<Value>(raw).expect("captured HTTP body must be valid JSON"))
            .collect()
    }
}

fn assert_serialized_minimal_tools(body: &Value, label: &str) {
    let tools = body["tools"]
        .as_array()
        .unwrap_or_else(|| panic!("{label}: serialized request missing tools array: {body}"));
    assert_eq!(
        tools.len(),
        2,
        "{label}: minimal profile MUST serialize exactly 2 tools (shell + repl), got {}: {tools:?}",
        tools.len()
    );
    let names: Vec<&str> = tools
        .iter()
        .map(|t| t.pointer("/function/name").and_then(Value::as_str).unwrap_or(""))
        .collect();
    assert_eq!(
        names,
        vec![PLATFORM_SHELL_TOOL_NAME, PLATFORM_REPL_TOOL_NAME],
        "{label}: minimal tools must be [shell, repl], got {names:?}"
    );
    // Ensure zero forbidden non-minimal tool schemas leaked into the wire payload.
    let tools_str = serde_json::to_string(tools).unwrap();
    for forbidden in [
        "file_edit",
        "file_read",
        "grep_search",
        "plan_update",
        "browser_navigate",
        "parallel_spawn",
        "render_ui",
        "mcp_call",
        "hanzo-mcp",
        "apply_patch",
    ] {
        assert!(
            !tools_str.contains(forbidden),
            "{label}: forbidden tool schema '{forbidden}' leaked into serialized minimal tools: {tools_str}"
        );
    }
}

#[cfg(unix)]
#[tokio::test]
async fn minimal_serialized_json_exposes_only_shell_across_initial_resume_and_compaction() {
    let root_dir = tempfile::tempdir().unwrap();
    let ws_dir = tempfile::tempdir().unwrap();
    let root = Root::at(root_dir.path());

    // Scripted 5 HTTP model responses across 3 turns:
    // - Request 1 (Turn 1 initial): model calls `shell` to write a file
    // - Request 2 (Turn 1 post-tool): model finishes Turn 1
    // - Request 3 (Turn 2 resume): model reads the file via `shell`
    // - Request 4 (Turn 2 post-tool): model finishes Turn 2
    // - Request 5 (Turn 3 overflow): server returns HTTP 400 context_length_exceeded -> triggers compaction
    // - Request 6 (Turn 3 post-compaction retry): model completes Turn 3
    let server = MockModelServer::start(vec![
        (
            200,
            json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "shell",
                                "arguments": r#"{"command":"printf 'hello-minimal' > note.txt && cat note.txt"}"#
                            }
                        }]
                    }
                }],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "prompt_tokens_details": { "cached_tokens": 0 }
                }
            }),
        ),
        (
            200,
            json!({
                "choices": [{
                    "message": { "role": "assistant", "content": "Created note.txt." }
                }],
                "usage": {
                    "prompt_tokens": 140,
                    "completion_tokens": 12,
                    "prompt_tokens_details": { "cached_tokens": 90 }
                }
            }),
        ),
        (
            200,
            json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [{
                            "id": "call_2",
                            "type": "function",
                            "function": {
                                "name": "shell",
                                "arguments": r#"{"command":"cat note.txt"}"#
                            }
                        }]
                    }
                }],
                "usage": {
                    "prompt_tokens": 180,
                    "completion_tokens": 15,
                    "prompt_tokens_details": { "cached_tokens": 120 }
                }
            }),
        ),
        (
            200,
            json!({
                "choices": [{
                    "message": { "role": "assistant", "content": "Verified note.txt contains hello-minimal." }
                }],
                "usage": {
                    "prompt_tokens": 200,
                    "completion_tokens": 10,
                    "prompt_tokens_details": { "cached_tokens": 160 }
                }
            }),
        ),
        (
            400,
            json!({
                "error": { "message": "context_length_exceeded: prompt is too long" }
            }),
        ),
        (
            200,
            json!({
                "choices": [{
                    "message": { "role": "assistant", "content": "Completed after compaction." }
                }],
                "usage": {
                    "prompt_tokens": 110,
                    "completion_tokens": 8,
                    "prompt_tokens_details": { "cached_tokens": 80 }
                }
            }),
        ),
    ])
    .await;

    let host = Arc::new(StaticHost::local(server.base_url()));

    // ---- Turn 1: initial ----
    let mut req1 = EmbeddedTurnRequest::new(root.clone(), ws_dir.path(), "Create note.txt");
    req1.profile = HarnessProfile::Minimal;
    req1.model = Some("enso-pro".into());
    let res1 = run_embedded_turn(host.clone(), req1).await.unwrap();
    assert!(res1.ok, "{res1:?}");
    assert_eq!(res1.backend, "native-minimal");
    assert_eq!(res1.tool_calls, 1);
    assert_eq!(res1.text.as_deref(), Some("Created note.txt."));
    assert_eq!(res1.usage.input_tokens, Some(240));
    assert_eq!(res1.usage.cache_read_tokens, Some(90));
    let st1 = res1.profile_status.as_ref().expect("profile_status present");
    assert!(st1.verified_minimal);
    assert_eq!(st1.verification_status, HarnessVerificationStatus::VerifiedMinimal);
    assert_eq!(st1.requested_profile, HarnessProfile::Minimal);
    assert_eq!(st1.effective_profile, HarnessProfile::Minimal);
    assert_eq!(st1.model_facing_tool_count, 2);
    assert_eq!(st1.tool_names, vec!["shell", "repl"]);
    assert!(st1.validate().passed);
    assert!(res1
        .profile_events
        .iter()
        .any(|e| e["type"] == "harness-profile" && e["phase"] == "start" && e["verified_minimal"] == true));
    let sid = res1.backend_session_id.clone().expect("session id minted");

    // ---- Turn 2: session resume ----
    let mut req2 = EmbeddedTurnRequest::new(root.clone(), ws_dir.path(), "Verify note.txt");
    req2.profile = HarnessProfile::Minimal;
    req2.model = Some("enso-pro".into());
    req2.resume_backend_session = Some(sid.clone());
    let res2 = run_embedded_turn(host.clone(), req2).await.unwrap();
    assert!(res2.ok, "{res2:?}");
    assert_eq!(res2.backend_session_id.as_deref(), Some(sid.as_str()));
    assert_eq!(res2.text.as_deref(), Some("Verified note.txt contains hello-minimal."));
    assert!(res2
        .profile_events
        .iter()
        .any(|e| e["type"] == "harness-profile" && e["phase"] == "resume" && e["verified_minimal"] == true));

    // ---- Turn 3: resume + context-overflow compaction ----
    let mut req3 = EmbeddedTurnRequest::new(root.clone(), ws_dir.path(), "Finalize task");
    req3.profile = HarnessProfile::Minimal;
    req3.model = Some("enso-pro".into());
    req3.resume_backend_session = Some(sid.clone());
    let res3 = run_embedded_turn(host.clone(), req3).await.unwrap();
    assert!(res3.ok, "{res3:?}");
    assert_eq!(res3.text.as_deref(), Some("Completed after compaction."));
    assert!(res3
        .profile_events
        .iter()
        .any(|e| e["type"] == "harness-profile" && e["phase"] == "compaction" && e["verified_minimal"] == true));

    // ---- Inspect EVERY actual serialized JSON HTTP body sent to the model ----
    let captured = server.captured_json();
    assert_eq!(
        captured.len(),
        6,
        "expected 6 actual HTTP model requests (2 turn1 + 2 resume + 1 overflow + 1 post-compaction)"
    );
    let labels = [
        "turn1-initial",
        "turn1-post-tool",
        "turn2-resume",
        "turn2-resume-post-tool",
        "turn3-pre-compaction",
        "turn3-post-compaction",
    ];
    for (body, label) in captured.iter().zip(labels.iter()) {
        assert_serialized_minimal_tools(body, label);
        // Stable system prompt prefix preserved across every single request (prefix-cache efficiency).
        assert_eq!(
            body["messages"][0]["role"], "system",
            "{label}: system message must remain at index 0"
        );
        assert_eq!(
            body["messages"][0]["content"], MINIMAL_SYSTEM_PROMPT,
            "{label}: system prompt prefix must stay byte-identical across turns/resume/compaction"
        );
    }

    // Verify post-compaction working context shrank relative to pre-compaction,
    // while immutable audit_transcript.jsonl retained every prior turn & compaction entry!
    let pre_msgs = captured[4]["messages"].as_array().unwrap().len();
    let post_msgs = captured[5]["messages"].as_array().unwrap().len();
    assert!(
        post_msgs < pre_msgs,
        "compaction must reduce working context message count ({post_msgs} < {pre_msgs})"
    );
    let store = SessionStore::open(&root, &sid).unwrap();
    let audit = std::fs::read_to_string(&store.audit_transcript_path).unwrap();
    assert!(audit.contains("Create note.txt"), "audit log must preserve turn 1");
    assert!(audit.contains("Verify note.txt"), "audit log must preserve turn 2");
    assert!(audit.contains(r#""kind":"compaction""#), "audit log must record compaction");
}

#[test]
fn minimal_tool_schema_bytes_is_strictly_smaller_than_structured() {
    let min_tools = minimal_tools_json();
    let structured_tools = structured_reference_tools_schema();
    let min_bytes = serialized_tool_schema_bytes(&min_tools);
    let structured_bytes = serialized_tool_schema_bytes(&structured_tools);

    assert_eq!(min_tools.as_array().unwrap().len(), 2);
    assert!(structured_tools.as_array().unwrap().len() > 2);
    assert!(min_bytes > 0);
    assert!(
        min_bytes < structured_bytes,
        "minimal tool schema ({min_bytes} bytes) must be strictly smaller than structured ({structured_bytes} bytes)"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn bounded_timeout_ceiling_clamping_and_output_truncation_spill() {
    // Unit check: timeout clamping never exceeds policy or hard ceiling.
    let mut policy = MinimalPolicy {
        max_command_timeout_secs: 45,
        default_command_timeout_secs: 15,
        ..Default::default()
    };
    assert_eq!(clamp_timeout(None, &policy), std::time::Duration::from_secs(15));
    assert_eq!(clamp_timeout(Some(0), &policy), std::time::Duration::from_secs(1));
    assert_eq!(clamp_timeout(Some(9999), &policy), std::time::Duration::from_secs(45));

    policy.max_command_timeout_secs = 99_999;
    assert_eq!(
        clamp_timeout(Some(99_999), &policy),
        std::time::Duration::from_secs(HARD_MAX_COMMAND_TIMEOUT_SECS)
    );

    // Unit check: deterministic output truncation + file spill.
    let tmp = tempfile::tempdir().unwrap();
    let spill = tmp.path().join("scratch").join("spill-test.log");
    let big = format!("START:{}:END", "A".repeat(4000));
    let (bounded, spilled) = bound_and_spill_output(big.as_bytes(), 256, &spill).unwrap();
    assert_eq!(spilled.as_deref(), Some(spill.as_path()));
    assert!(bounded.starts_with("START:"));
    assert!(bounded.ends_with(":END"));
    assert!(bounded.contains("spilled to"));
    assert!(bounded.contains(&big.len().to_string()));
    assert_eq!(std::fs::read(&spill).unwrap(), big.as_bytes());

    // Live end-to-end proof: (1) command requesting timeout_secs=999 gets clamped to 1s and killed,
    // (2) command printing > 2048 bytes spills to deterministic scratch file under session dir!
    let root_dir = tempfile::tempdir().unwrap();
    let ws_dir = tempfile::tempdir().unwrap();
    let root = Root::at(root_dir.path());

    let server = MockModelServer::start(vec![
        (
            200,
            json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [
                            {
                                "id": "tc_timeout",
                                "type": "function",
                                "function": {
                                    "name": "shell",
                                    "arguments": r#"{"command":"sleep 10","timeout_secs":999}"#
                                }
                            },
                            {
                                "id": "tc_spill",
                                "type": "function",
                                "function": {
                                    "name": "shell",
                                    "arguments": r#"{"command":"python3 -c \"print('X'*3000)\" 2>/dev/null || awk 'BEGIN{for(i=0;i<3000;i++)printf \"X\"; print \"\"}'","timeout_secs":5}"#
                                }
                            }
                        ]
                    }
                }]
            }),
        ),
        (
            200,
            json!({
                "choices": [{
                    "message": { "role": "assistant", "content": "Handled timeout and spill." }
                }]
            }),
        ),
    ])
    .await;

    let host = Arc::new(StaticHost::local(server.base_url()));
    let mut req = EmbeddedTurnRequest::new(root.clone(), ws_dir.path(), "Run bounded commands");
    req.profile = HarnessProfile::Minimal;
    req.minimal_policy = Some(MinimalPolicy {
        max_command_timeout_secs: 1,
        default_command_timeout_secs: 1,
        max_output_bytes: 256,
        ..Default::default()
    });

    let started = std::time::Instant::now();
    let res = run_embedded_turn(host, req).await.unwrap();
    assert!(
        started.elapsed() < std::time::Duration::from_secs(6),
        "external timeout ceiling (1s) must kill sleep 10 promptly"
    );
    assert!(res.ok, "{res:?}");

    let captured = server.captured_json();
    assert_eq!(captured.len(), 2);
    let second_msgs = captured[1]["messages"].as_array().unwrap();
    let timeout_tool_msg: Value = serde_json::from_str(
        second_msgs
            .iter()
            .find(|m| m["tool_call_id"] == "tc_timeout")
            .unwrap()["content"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(timeout_tool_msg["timed_out"], true);
    assert_eq!(timeout_tool_msg["timeout_secs"], 1);
    assert_eq!(timeout_tool_msg["exit_code"], 124);

    let spill_tool_msg: Value = serde_json::from_str(
        second_msgs
            .iter()
            .find(|m| m["tool_call_id"] == "tc_spill")
            .unwrap()["content"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    let spill_path = spill_tool_msg["spill_path"]
        .as_str()
        .expect("large output must spill to file");
    assert!(std::path::Path::new(spill_path).is_file());
    assert!(std::fs::read(spill_path).unwrap().len() >= 3000);
    assert!(spill_tool_msg["output"].as_str().unwrap().contains("spilled to"));
}

#[cfg(unix)]
#[tokio::test]
async fn minimal_enforces_external_security_boundaries_and_offline_fail_closed() {
    let root_dir = tempfile::tempdir().unwrap();
    let ws_dir = tempfile::tempdir().unwrap();
    let root = Root::at(root_dir.path());

    // 1. Offline / missing credential fails closed (never falls back or runs shell).
    let offline_host = Arc::new(StaticHost::cloud(
        "https://api.hanzo.ai",
        "hanzo",
        "z",
        Arc::new(|| None),
    ));
    let mut offline_req = EmbeddedTurnRequest::new(root.clone(), ws_dir.path(), "Offline task");
    offline_req.profile = HarnessProfile::Minimal;
    let err = run_embedded_turn(offline_host, offline_req).await.unwrap_err();
    assert!(
        err.to_string().contains("failed closed"),
        "offline minimal request must fail closed: {err}"
    );

    // 2. Hallucinated non-shell tool, workspace traversal escape, approval denial,
    //    and credential stripping from shell env.
    let server = MockModelServer::start(vec![
        (
            200,
            json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [
                            {
                                "id": "tc_bad_tool",
                                "type": "function",
                                "function": {
                                    "name": "file_edit",
                                    "arguments": r#"{"path":"a.txt"}"#
                                }
                            },
                            {
                                "id": "tc_escape",
                                "type": "function",
                                "function": {
                                    "name": "shell",
                                    "arguments": r#"{"command":"echo ok","workdir":"../outside"}"#
                                }
                            },
                            {
                                "id": "tc_guarded",
                                "type": "function",
                                "function": {
                                    "name": "shell",
                                    "arguments": r#"{"command":"rm -rf /tmp/forbidden"}"#
                                }
                            }
                        ]
                    }
                }]
            }),
        ),
        (
            200,
            json!({
                "choices": [{
                    "message": { "role": "assistant", "content": "Policy boundaries observed." }
                }]
            }),
        ),
    ])
    .await;

    let host = Arc::new(StaticHost::local(server.base_url()));
    let mut req = EmbeddedTurnRequest::new(root.clone(), ws_dir.path(), "Test boundaries");
    req.profile = HarnessProfile::Minimal;
    req.minimal_policy = Some(MinimalPolicy {
        command_guard: Some(Arc::new(|cmd| {
            if cmd.contains("rm -rf") {
                Err("destructive rm -rf blocked".to_string())
            } else {
                Ok(())
            }
        })),
        ..Default::default()
    });

    let res = run_embedded_turn(host.clone(), req).await.unwrap();
    assert!(res.ok);
    assert_eq!(
        res.policy_violations, 3,
        "hallucinated tool + path escape + guarded command must record 3 policy violations"
    );

    // 3. Approval::Ask without approval callback denies execution (fail-closed).
    let server2 = MockModelServer::start(vec![
        (
            200,
            json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [{
                            "id": "tc_ask",
                            "type": "function",
                            "function": {
                                "name": "shell",
                                "arguments": r#"{"command":"echo should-not-run > unapproved.txt"}"#
                            }
                        }]
                    }
                }]
            }),
        ),
        (
            200,
            json!({
                "choices": [{ "message": { "role": "assistant", "content": "Denied as expected." } }]
            }),
        ),
    ])
    .await;
    let host2 = Arc::new(StaticHost::local(server2.base_url()));
    let mut req_ask = EmbeddedTurnRequest::new(root, ws_dir.path(), "Ask mode");
    req_ask.profile = HarnessProfile::Minimal;
    req_ask.approval = Approval::Ask;
    let res_ask = run_embedded_turn(host2, req_ask).await.unwrap();
    assert_eq!(res_ask.policy_violations, 1);
    assert!(
        !ws_dir.path().join("unapproved.txt").exists(),
        "unapproved shell command must never execute under Approval::Ask"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn explicit_minimal_rejects_external_backends_and_adaptive_records_explicit_fallback() {
    let root_dir = tempfile::tempdir().unwrap();
    let ws_dir = tempfile::tempdir().unwrap();
    let root = Root::at(root_dir.path());
    let host = Arc::new(StaticHost::local("http://127.0.0.1:36900"));

    // Explicit `--profile minimal` against external harnesses MUST fail closed.
    for backend_name in ["claude", "codex", "interpreter", "cursor", "agy", "gemini"] {
        let mut req = EmbeddedTurnRequest::new(root.clone(), ws_dir.path(), "Fix bug");
        req.backend = Some(BackendKind::parse(backend_name).unwrap());
        req.profile = HarnessProfile::Minimal;
        let err = run_embedded_turn(host.clone(), req)
            .await
            .expect_err(&format!("{backend_name} must reject --profile minimal"));
        assert!(
            err.to_string().contains("--profile minimal"),
            "{backend_name}: unexpected error: {err}"
        );
    }

    // Adaptive against an external backend (`codex`) records explicit non-empty `fallback_reason`,
    // `verification_status == ExternalUnverified`, and `verified_minimal == false`.
    let bin = root.home().join(".local").join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    crate::exe::stub(
        &bin,
        "codex",
        concat!(
            r#"echo '{"type":"thread.started","thread_id":"th_ext_1"}'"#, "\n",
            r#"echo '{"type":"item.completed","item":{"id":"m1","type":"agent_message","text":"External done."}}'"#, "\n",
            r#"echo '{"type":"turn.completed","usage":{"input_tokens":10,"output_tokens":5}}'"#, "\n",
        ),
    );
    let mut adaptive_ext = EmbeddedTurnRequest::new(root.clone(), ws_dir.path(), "Check status");
    adaptive_ext.backend = Some(BackendKind::Codex);
    adaptive_ext.profile = HarnessProfile::Adaptive;
    adaptive_ext.mcp = false; // Even with MCP off, external harness is NEVER labeled minimal!
    let res = run_embedded_turn(host, adaptive_ext).await.unwrap();
    assert!(res.ok, "{res:?}");
    let status = res.profile_status.expect("profile status recorded");
    assert_eq!(status.requested_profile, HarnessProfile::Adaptive);
    assert_eq!(status.effective_profile, HarnessProfile::Structured);
    assert!(!status.verified_minimal);
    assert_eq!(
        status.verification_status,
        HarnessVerificationStatus::ExternalUnverified
    );
    assert!(
        status
            .fallback_reason
            .as_deref()
            .is_some_and(|r| !r.trim().is_empty()),
        "adaptive fallback must record non-empty fallback_reason: {status:?}"
    );
    assert!(status.validate().passed);
}

#[cfg(unix)]
#[tokio::test]
async fn adaptive_native_selects_verified_minimal_and_strips_routing_secrets_from_shell() {
    let root_dir = tempfile::tempdir().unwrap();
    let ws_dir = tempfile::tempdir().unwrap();
    let root = Root::at(root_dir.path());

    let server = MockModelServer::start(vec![
        (
            200,
            json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [{
                            "id": "call_env",
                            "type": "function",
                            "function": {
                                "name": "shell",
                                "arguments": r#"{"command":"printf 'key=%s' \"${HANZO_USER_KEY:-UNSET}\""}"#
                            }
                        }]
                    }
                }]
            }),
        ),
        (
            200,
            json!({
                "choices": [{ "message": { "role": "assistant", "content": "Adaptive verified minimal complete." } }]
            }),
        ),
    ])
    .await;

    let host = Arc::new(StaticHost::cloud(
        server.base_url(),
        "hanzo",
        "z",
        Arc::new(|| Some("test-bearer-value".into())),
    ));
    let mut req = EmbeddedTurnRequest::new(root, ws_dir.path(), "Check env isolation");
    req.profile = HarnessProfile::Adaptive;
    req.model = Some("enso-pro".into());

    let res = run_embedded_turn(host, req).await.unwrap();
    assert!(res.ok, "{res:?}");
    let status = res.profile_status.expect("profile status");
    assert_eq!(status.requested_profile, HarnessProfile::Adaptive);
    assert_eq!(status.effective_profile, HarnessProfile::Minimal);
    assert!(status.verified_minimal);
    assert_eq!(
        status.verification_status,
        HarnessVerificationStatus::VerifiedMinimal
    );
    assert_eq!(status.model_facing_tool_count, 2);
    assert_eq!(status.tool_names, vec!["shell", "repl"]);
    assert!(status.fallback_reason.is_none());
    assert!(status.validate().passed);

    let captured = server.captured_json();
    assert_eq!(captured.len(), 2);
    assert_serialized_minimal_tools(&captured[0], "adaptive-turn1");
    assert_serialized_minimal_tools(&captured[1], "adaptive-turn1-post-tool");

    let env_tool_msg: Value = serde_json::from_str(
        captured[1]["messages"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["tool_call_id"] == "call_env")
            .unwrap()["content"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(env_tool_msg["output"], "key=UNSET");
    assert!(
        !env_tool_msg["output"]
            .as_str()
            .unwrap()
            .contains("test-bearer-value"),
        "routing credential must never leak into model shell env"
    );
}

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
    use super::minimal::WorkingContext;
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
    use super::minimal::protocol::format_live_meter_with_cost;
    use super::minimal::{DEFAULT_COMPACTION_TRIGGER_BYTES, DEFAULT_MAX_COMMAND_TIMEOUT_SECS, WorkingContext};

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
