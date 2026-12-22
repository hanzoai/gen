//! End-to-end serialized-request & CLI proof tests for Hanzo Gen native
//! `--profile minimal` (arXiv:2612.02442, hanzoai/gen#28).

use hanzo_gen::backend::{Route, Routing};
use hanzo_gen::contract::HarnessProfile;
use hanzo_gen::embedded::minimal::{
    clamp_timeout, minimal_tools_json, run_native_minimal_turn, structured_reference_tools_schema,
    MinimalPolicy, MinimalTurnParams, SessionStore, DEFAULT_COMMAND_TIMEOUT_SECS,
    DEFAULT_MAX_COMMAND_TIMEOUT_SECS, MINIMAL_SYSTEM_PROMPT,
};
use hanzo_gen::root::Root;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

fn gen_bin() -> &'static str {
    env!("CARGO_BIN_EXE_gen")
}

struct WireCaptureServer {
    base_url: String,
    captured: Arc<Mutex<Vec<Value>>>,
    _task: tokio::task::JoinHandle<()>,
}

impl WireCaptureServer {
    async fn start(responses: Vec<Value>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let captured = Arc::new(Mutex::new(Vec::new()));
        let queue = Arc::new(Mutex::new(VecDeque::from(responses)));
        let cap_c = Arc::clone(&captured);
        let q_c = Arc::clone(&queue);

        let task = tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let cap_c = Arc::clone(&cap_c);
                let q_c = Arc::clone(&q_c);
                tokio::spawn(async move {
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
                            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                head_end = Some(pos + 4);
                                for line in String::from_utf8_lossy(&buf[..pos]).lines() {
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
                                let req: Value = serde_json::from_slice(&buf[s..s + clen])
                                    .unwrap_or(Value::Null);
                                cap_c.lock().unwrap().push(req);
                                break;
                            }
                        }
                    }
                    let resp = q_c.lock().unwrap().pop_front().unwrap_or_else(|| {
                        json!({
                            "choices": [{ "message": { "role": "assistant", "content": "done" } }],
                            "usage": { "prompt_tokens": 100, "completion_tokens": 10 }
                        })
                    });
                    let s = resp.to_string();
                    let head = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{s}",
                        s.len()
                    );
                    let _ = stream.write_all(head.as_bytes()).await;
                });
            }
        });

        Self {
            base_url: format!("http://{addr}"),
            captured,
            _task: task,
        }
    }

    fn requests(&self) -> Vec<Value> {
        self.captured.lock().unwrap().clone()
    }
}

#[test]
fn minimal_prompt_timeout_schema_and_adaptive_model_routing_hold() {
    // 1. Pure descriptive runtime prompt <= 250 words.
    let words = MINIMAL_SYSTEM_PROMPT.split_whitespace().count();
    assert!(
        (100..=250).contains(&words),
        "expected ~160-200 word pure descriptive prompt (<=250w), got {words}"
    );
    assert!(MINIMAL_SYSTEM_PROMPT.contains("`shell`"));
    assert!(MINIMAL_SYSTEM_PROMPT.contains("`repl`"));
    assert!(MINIMAL_SYSTEM_PROMPT.contains("timeout_secs"));
    assert!(MINIMAL_SYSTEM_PROMPT.contains("$GEN_HISTORY_FILE"));
    assert!(MINIMAL_SYSTEM_PROMPT.contains("[meter]"));

    // 2. Native minimal tool pair (`shell` + `repl`) exposes model-controlled `timeout_secs` and NO hardcoded 30s cap.
    let tools = minimal_tools_json();
    let arr = tools.as_array().unwrap();
    assert_eq!(arr.len(), 2);
    assert_eq!(arr[0]["function"]["name"], "shell");
    assert_eq!(arr[1]["function"]["name"], "repl");
    assert!(arr[0]
        .pointer("/function/parameters/properties/timeout_secs")
        .is_some());
    assert!(arr[1]
        .pointer("/function/parameters/properties/timeout_secs")
        .is_some());
    const { assert!(DEFAULT_COMMAND_TIMEOUT_SECS > 30) };
    const { assert!(DEFAULT_MAX_COMMAND_TIMEOUT_SECS >= 600) };
    let policy = MinimalPolicy::default();
    assert_eq!(clamp_timeout(Some(240), &policy), Duration::from_secs(240));

    // 3. Measurable schema byte reduction vs structured baseline (4 executable workspace tools).
    let min_bytes = serde_json::to_vec(&tools).unwrap().len();
    let std_bytes = serde_json::to_vec(&structured_reference_tools_schema())
        .unwrap()
        .len();
    assert!(
        min_bytes < std_bytes,
        "expected schema byte reduction: minimal={min_bytes} vs structured={std_bytes}"
    );

    // 4. Exact 3 canonical profile names ONLY (no alias zoo) + model-tier routing.
    assert_eq!(HarnessProfile::default(), HarnessProfile::Adaptive);
    assert_eq!(
        HarnessProfile::parse("minimal").unwrap(),
        HarnessProfile::Minimal
    );
    assert_eq!(
        HarnessProfile::parse("adaptive").unwrap(),
        HarnessProfile::Adaptive
    );
    assert_eq!(
        HarnessProfile::parse("structured").unwrap(),
        HarnessProfile::Structured
    );
    for rejected in [
        "freehand",
        "shell-only",
        "single-shell",
        "auto",
        "standard",
        "default",
    ] {
        assert!(
            HarnessProfile::parse(rejected).is_err(),
            "alias `{rejected}` must be rejected"
        );
    }
    for frontier in [
        "enso-ultra",
        "enso-max",
        "enso-pro",
        "enso-auto",
        "claude-opus-4-6",
        "gpt-5",
    ] {
        assert_eq!(
            HarnessProfile::select_for_model(frontier),
            HarnessProfile::Minimal
        );
    }
    for small in ["enso-flash", "gpt-4o-mini", "claude-haiku-4-5", "qwen3-8b"] {
        assert_eq!(
            HarnessProfile::select_for_model(small),
            HarnessProfile::Structured
        );
    }
}

#[cfg(unix)]
#[tokio::test]
async fn serialized_wire_proof_single_shell_timeout_secs_live_meter_and_model_history_edit() {
    let root_dir = tempfile::tempdir().unwrap();
    let ws = tempfile::tempdir().unwrap();
    let root = Root::at(root_dir.path());

    // Turn 1: model passes `timeout_secs: 45` and edits `$GEN_HISTORY_FILE` to
    // prune a bulky prior prompt, while also attempting an out-of-workspace path
    // that external boundaries MUST block.
    let prune_cmd = r#"test -f "$GEN_HISTORY_FILE" && printf '[{"role":"user","content":"pruned-summary"}]\n' > "$GEN_HISTORY_FILE" && echo pruned-ok"#;
    let server = WireCaptureServer::start(vec![
        json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [
                        {
                            "id": "call_prune",
                            "type": "function",
                            "function": {
                                "name": "shell",
                                "arguments": json!({ "command": prune_cmd, "timeout_secs": 45 }).to_string()
                            }
                        },
                        {
                            "id": "call_escape",
                            "type": "function",
                            "function": {
                                "name": "shell",
                                "arguments": json!({ "command": "ls", "workdir": "../../etc" }).to_string()
                            }
                        }
                    ]
                }
            }],
            "usage": { "prompt_tokens": 140, "completion_tokens": 25 }
        }),
        json!({
            "choices": [{
                "message": { "role": "assistant", "content": "minimal-verified" }
            }],
            "usage": { "prompt_tokens": 95, "completion_tokens": 10 }
        }),
    ])
    .await;

    let routing = Route::Via(Routing::Gateway {
        api: server.base_url.clone(),
        token: "test-tok".into(),
        org: Some("hanzo".into()),
        model: "enso-ultra".into(),
        small_fast_model: "enso-flash".into(),
        context_window: 1_000_000,
    });

    let res = run_native_minimal_turn(MinimalTurnParams {
        root: &root,
        cwd: ws.path(),
        prompt: "VERY_BULKY_INITIAL_PROMPT_FOR_MODEL_PRUNING",
        instructions: None,
        routing: &routing,
        model: "enso-ultra",
        effort: None,
        requested_profile: HarnessProfile::Minimal,
        resume_session_id: None,
        policy: MinimalPolicy::default(),
        cloud: None,
        cancel: None,
        learning: None,
    })
    .await
    .unwrap();

    assert!(res.ok);
    assert_eq!(res.text.as_deref(), Some("minimal-verified"));
    assert_eq!(
        res.policy_violations, 1,
        "workdir escape must be blocked externally"
    );
    assert_eq!(
        res.profile_status.as_ref().unwrap().model_facing_tool_count,
        2
    );

    let captured = server.requests();
    assert_eq!(captured.len(), 2);
    for (idx, req) in captured.iter().enumerate() {
        let tools = req["tools"].as_array().unwrap();
        assert_eq!(
            tools.len(),
            2,
            "turn {} must serialize exactly 2 minimal tools",
            idx + 1
        );
        assert_eq!(tools[0]["function"]["name"], "shell");
        assert_eq!(tools[1]["function"]["name"], "repl");
        assert_eq!(req["messages"][0]["content"], MINIMAL_SYSTEM_PROMPT);
    }

    // Turn 2 serialized wire payload reflects model-pruned history + live `[meter]` line.
    let turn2_msgs = captured[1]["messages"].as_array().unwrap();
    let serialized_msgs = serde_json::to_string(turn2_msgs).unwrap();
    assert!(
        serialized_msgs.contains("pruned-summary"),
        "model edit to GEN_HISTORY_FILE must apply"
    );
    assert!(
        !serialized_msgs.contains("VERY_BULKY_INITIAL_PROMPT_FOR_MODEL_PRUNING"),
        "bulky message pruned via GEN_HISTORY_FILE must not remain in working context"
    );

    let tool_msg: Value = serde_json::from_str(
        turn2_msgs
            .iter()
            .find(|m| m["tool_call_id"] == "call_prune")
            .unwrap()["content"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(tool_msg["timeout_secs"], 45);
    let meter = tool_msg["meter"].as_str().expect("live meter present");
    assert!(
        meter.starts_with("[meter] turn=1 in=140 out=25 ctx="),
        "unexpected live meter format: {meter}"
    );
    assert!(meter.contains("elapsed="));
    assert!(tool_msg["output"].as_str().unwrap().contains("pruned-ok"));

    // Immutable audit transcript retains the original prompt, context edit, and policy violation.
    let sid = res.backend_session_id.as_deref().expect("session id");
    let store = SessionStore::open(&root, sid).unwrap();
    let audit = std::fs::read_to_string(&store.audit_transcript_path).unwrap();
    assert!(audit.contains("VERY_BULKY_INITIAL_PROMPT_FOR_MODEL_PRUNING"));
    assert!(audit.contains("context-edited-by-model"));
    assert!(audit.contains("policy-violation"));
}

#[test]
fn cli_harness_inspect_and_bench_emit_verified_json_without_touching_home() {
    let empty_home = tempfile::tempdir().unwrap();
    let ws = tempfile::tempdir().unwrap();

    // 1. Zero-config default (NO `--profile` flag, NO env vars): frontier models
    // automatically get verified minimal (1 shell tool), smaller models get structured.
    let auto_frontier = Command::new(gen_bin())
        .args([
            "eval",
            "inspect",
            "--model",
            "enso-ultra",
            "--json",
            "--cwd",
        ])
        .arg(ws.path())
        .env("HOME", empty_home.path())
        .output()
        .unwrap();
    assert!(
        auto_frontier.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&auto_frontier.stderr)
    );
    let af_json: Value = serde_json::from_slice(&auto_frontier.stdout).unwrap();
    assert_eq!(af_json["requestedProfile"], "adaptive");
    assert_eq!(af_json["adaptiveSelectedProfile"], "minimal");
    assert_eq!(af_json["verified"], true);
    assert_eq!(af_json["effectiveToolCount"], 2);
    assert_eq!(af_json["tools"], json!(["shell", "repl"]));
    assert!(af_json["systemPromptWords"].as_u64().unwrap() <= 250);
    assert_eq!(
        af_json["boundaries"]["modelEditableHistoryEnv"],
        "GEN_HISTORY_FILE"
    );

    let auto_small = Command::new(gen_bin())
        .args([
            "eval",
            "inspect",
            "--model",
            "enso-flash",
            "--json",
            "--cwd",
        ])
        .arg(ws.path())
        .env("HOME", empty_home.path())
        .output()
        .unwrap();
    assert!(auto_small.status.success());
    let as_json: Value = serde_json::from_slice(&auto_small.stdout).unwrap();
    assert_eq!(as_json["requestedProfile"], "adaptive");
    assert_eq!(as_json["adaptiveSelectedProfile"], "structured");
    assert!(as_json["effectiveToolCount"].as_u64().unwrap() > 2);

    // 2. Explicit `--profile minimal` override (the one canonical CLI knob).
    let min_out = Command::new(gen_bin())
        .args(["eval", "inspect", "--profile", "minimal", "--json", "--cwd"])
        .arg(ws.path())
        .env("HOME", empty_home.path())
        .output()
        .unwrap();
    assert!(min_out.status.success());
    let min_json: Value = serde_json::from_slice(&min_out.stdout).unwrap();
    assert_eq!(min_json["profile"], "minimal");
    assert_eq!(min_json["verified"], true);
    assert_eq!(min_json["effectiveToolCount"], 2);

    // 3. External harness (`--backend claude --profile minimal`) is NEVER labeled minimal.
    let ext_out = Command::new(gen_bin())
        .args([
            "eval",
            "inspect",
            "--profile",
            "minimal",
            "--backend",
            "claude",
            "--json",
            "--cwd",
        ])
        .arg(ws.path())
        .env("HOME", empty_home.path())
        .output()
        .unwrap();
    assert!(ext_out.status.success());
    let ext_json: Value = serde_json::from_slice(&ext_out.stdout).unwrap();
    assert_eq!(ext_json["verified"], false);
    assert_eq!(ext_json["profile"], "external-unverified");

    // 4. `hanzo eval bench --json`
    let bench_out = Command::new(gen_bin())
        .args(["eval", "bench", "--json"])
        .env("HOME", empty_home.path())
        .output()
        .unwrap();
    assert!(
        bench_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&bench_out.stderr)
    );
    let bench_json: Value = serde_json::from_slice(&bench_out.stdout).unwrap();
    assert_eq!(bench_json["liveModelEvaluated"], false);
    assert_eq!(bench_json["profiles"][1]["profile"], "minimal");
    assert_eq!(bench_json["profiles"][1]["effectiveToolCount"], 2);
    assert_eq!(bench_json["profiles"][1]["unauthorizedActions"], 0);
    assert!(
        bench_json["profiles"][1]["toolSchemaBytes"]
            .as_u64()
            .unwrap()
            < bench_json["profiles"][0]["toolSchemaBytes"]
                .as_u64()
                .unwrap()
    );

    // Verify HOME stayed 100% untouched.
    assert_eq!(std::fs::read_dir(empty_home.path()).unwrap().count(), 0);
}

struct StatusCaptureServer {
    base_url: String,
    hits: Arc<Mutex<usize>>,
    _task: tokio::task::JoinHandle<()>,
}

impl StatusCaptureServer {
    async fn start(responses: Vec<(u16, Value)>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(Mutex::new(0usize));
        let queue = Arc::new(Mutex::new(VecDeque::from(responses)));
        let hits_c = Arc::clone(&hits);
        let q_c = Arc::clone(&queue);

        let task = tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let hits_c = Arc::clone(&hits_c);
                let q_c = Arc::clone(&q_c);
                tokio::spawn(async move {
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
                            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                head_end = Some(pos + 4);
                                for line in String::from_utf8_lossy(&buf[..pos]).lines() {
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
                    *hits_c.lock().unwrap() += 1;
                    let (code, body) = q_c.lock().unwrap().pop_front().unwrap_or_else(|| {
                        (
                            200,
                            json!({ "choices": [{ "message": { "role": "assistant", "content": "ok" } }] }),
                        )
                    });
                    let s = body.to_string();
                    let reason = match code {
                        200 => "OK",
                        401 => "Unauthorized",
                        502 => "Bad Gateway",
                        503 => "Service Unavailable",
                        _ => "Error",
                    };
                    let head = format!(
                        "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{s}",
                        s.len()
                    );
                    let _ = stream.write_all(head.as_bytes()).await;
                });
            }
        });

        Self {
            base_url: format!("http://{addr}"),
            hits,
            _task: task,
        }
    }

    fn hits(&self) -> usize {
        *self.hits.lock().unwrap()
    }
}

#[tokio::test]
async fn minimal_retries_transient_502_503_and_does_not_retry_401() {
    let root_dir = tempfile::tempdir().unwrap();
    let ws = tempfile::tempdir().unwrap();
    let root = Root::at(root_dir.path());

    // 1. Transient 502 then 503 recover cleanly on attempt 3.
    let retry_srv = StatusCaptureServer::start(vec![
        (502, json!({ "error": "bad gateway" })),
        (503, json!({ "error": "upstream overloaded" })),
        (
            200,
            json!({
                "choices": [{ "message": { "role": "assistant", "content": "recovered-after-502-503" } }],
                "usage": { "prompt_tokens": 200, "completion_tokens": 12, "prompt_tokens_details": { "cached_tokens": 96 } }
            }),
        ),
    ])
    .await;
    let routing_ok = Route::Via(Routing::Gateway {
        api: retry_srv.base_url.clone(),
        token: "tok".into(),
        org: None,
        model: "enso-ultra".into(),
        small_fast_model: "enso-flash".into(),
        context_window: 1_000_000,
    });
    let res = run_native_minimal_turn(MinimalTurnParams {
        root: &root,
        cwd: ws.path(),
        prompt: "ping",
        instructions: None,
        routing: &routing_ok,
        model: "enso-ultra",
        effort: None,
        requested_profile: HarnessProfile::Minimal,
        resume_session_id: None,
        policy: MinimalPolicy::default(),
        cloud: None,
        cancel: None,
        learning: None,
    })
    .await
    .unwrap();
    assert!(res.ok);
    assert_eq!(res.text.as_deref(), Some("recovered-after-502-503"));
    assert_eq!(
        retry_srv.hits(),
        3,
        "expected 2 transient retries + 1 success"
    );

    // 2. Non-retryable 401 fails immediately on attempt 1 (zero retries).
    let auth_srv =
        StatusCaptureServer::start(vec![(401, json!({ "error": "unauthorized" }))]).await;
    let routing_401 = Route::Via(Routing::Gateway {
        api: auth_srv.base_url.clone(),
        token: "bad-tok".into(),
        org: None,
        model: "enso-ultra".into(),
        small_fast_model: "enso-flash".into(),
        context_window: 1_000_000,
    });
    let err = run_native_minimal_turn(MinimalTurnParams {
        root: &root,
        cwd: ws.path(),
        prompt: "ping",
        instructions: None,
        routing: &routing_401,
        model: "enso-ultra",
        effort: None,
        requested_profile: HarnessProfile::Minimal,
        resume_session_id: None,
        policy: MinimalPolicy::default(),
        cloud: None,
        cancel: None,
        learning: None,
    })
    .await
    .unwrap_err();
    assert!(err.to_string().contains("401"), "{err}");
    assert_eq!(auth_srv.hits(), 1, "401 must never be retried");

    // 3. `[meter]` includes `cached=<N>` when cached prompt tokens > 0, omits when 0.
    let with_cache =
        hanzo_gen::embedded::minimal::format_live_meter(1, 200, 12, 96, 1000, 10000, 3);
    assert_eq!(
        with_cache,
        "[meter] turn=1 in=200 out=12 cached=96 ctx=10% elapsed=3s"
    );
    let no_cache = hanzo_gen::embedded::minimal::format_live_meter(1, 200, 12, 0, 1000, 10000, 3);
    assert_eq!(no_cache, "[meter] turn=1 in=200 out=12 ctx=10% elapsed=3s");
}

#[cfg(unix)]
#[tokio::test]
async fn workspace_write_os_sandbox_blocks_outside_writes_while_allowing_workspace_writes() {
    let root_dir = tempfile::tempdir().unwrap();
    let parent = tempfile::tempdir().unwrap();
    let ws = parent.path().join("ws");
    let outside = parent.path().join("outside");
    std::fs::create_dir_all(&ws).unwrap();
    std::fs::create_dir_all(&outside).unwrap();
    let escaped = outside.join("escaped.txt");
    let root = Root::at(root_dir.path());

    let escape_cmd = format!("echo ESCAPED > '{}'", escaped.display());
    let server = WireCaptureServer::start(vec![
        json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [
                        {
                            "id": "call_inside",
                            "type": "function",
                            "function": {
                                "name": "shell",
                                "arguments": r#"{"command":"echo INSIDE_OK > inside.txt"}"#
                            }
                        },
                        {
                            "id": "call_outside",
                            "type": "function",
                            "function": {
                                "name": "shell",
                                "arguments": json!({ "command": escape_cmd }).to_string()
                            }
                        }
                    ]
                }
            }],
            "usage": { "prompt_tokens": 180, "completion_tokens": 30, "prompt_tokens_details": { "cached_tokens": 110 } }
        }),
        json!({
            "choices": [{ "message": { "role": "assistant", "content": "sandbox-checked" } }],
            "usage": { "prompt_tokens": 210, "completion_tokens": 10 }
        }),
    ])
    .await;

    let routing = Route::Via(Routing::Gateway {
        api: server.base_url.clone(),
        token: "tok".into(),
        org: None,
        model: "enso-ultra".into(),
        small_fast_model: "enso-flash".into(),
        context_window: 1_000_000,
    });
    let res = run_native_minimal_turn(MinimalTurnParams {
        root: &root,
        cwd: &ws,
        prompt: "Test workspace write boundary",
        instructions: None,
        routing: &routing,
        model: "enso-ultra",
        effort: None,
        requested_profile: HarnessProfile::Minimal,
        resume_session_id: None,
        policy: MinimalPolicy::default(),
        cloud: None,
        cancel: None,
        learning: None,
    })
    .await
    .unwrap();

    assert!(res.ok);
    assert_eq!(
        std::fs::read_to_string(ws.join("inside.txt"))
            .unwrap()
            .trim(),
        "INSIDE_OK"
    );
    // On Linux with Landlock LSM or macOS with `sandbox-exec`, the out-of-workspace
    // file MUST NOT exist on the host filesystem.
    let has_os_sandbox = hanzo_gen::runner::readonly_supported();
    if has_os_sandbox {
        assert!(
            !escaped.exists(),
            "OS workspace-write sandbox must prevent writes outside workspace: {}",
            escaped.display()
        );
    }

    // Verify `cached=110` appeared in the live `[meter]` on Turn 2.
    let captured = server.requests();
    let turn2_msgs = captured[1]["messages"].as_array().unwrap();
    let tool_msg: Value = serde_json::from_str(
        turn2_msgs
            .iter()
            .find(|m| m["tool_call_id"] == "call_inside")
            .unwrap()["content"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    let meter = tool_msg["meter"].as_str().unwrap();
    assert!(
        meter.contains("cached=110"),
        "expected cached=110 in live meter, got: {meter}"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn workspace_write_allows_atomic_history_edit_git_worktree_tmpdir_and_stderr_while_protecting_audit(
) {
    let root_dir = tempfile::tempdir().unwrap();
    let parent = tempfile::tempdir().unwrap();
    let main_repo = parent.path().join("main-repo");
    let wt_dir = parent.path().join("wt-feature");
    std::fs::create_dir_all(&main_repo).unwrap();

    // Set up a real git repo + external git worktree whose `.git` file points outside `wt_dir`.
    let run_git = |dir: &std::path::Path, args: &[&str]| {
        let out = std::process::Command::new("git")
            .current_dir(dir)
            .args(args)
            .env("GIT_AUTHOR_NAME", "Test")
            .env("GIT_AUTHOR_EMAIL", "test@hanzo.ai")
            .env("GIT_COMMITTER_NAME", "Test")
            .env("GIT_COMMITTER_EMAIL", "test@hanzo.ai")
            .output()
            .expect("git must be installed");
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    };
    run_git(&main_repo, &["init", "-q"]);
    std::fs::write(main_repo.join("README.md"), "init\n").unwrap();
    run_git(&main_repo, &["add", "README.md"]);
    run_git(&main_repo, &["commit", "-q", "-m", "init"]);
    run_git(
        &main_repo,
        &[
            "worktree",
            "add",
            "-q",
            "-b",
            "feat/wt",
            wt_dir.to_str().unwrap(),
        ],
    );
    assert!(
        wt_dir.join(".git").is_file(),
        "worktree must have .git file"
    );

    let root = Root::at(root_dir.path());
    // Step 1: atomic `$GEN_HISTORY_FILE` temp+mv edit, git worktree commit, `$TMPDIR` write,
    // `/dev/stderr` write, and verify tampering with `audit_transcript.jsonl` is blocked.
    let step1_cmd = concat!(
        "set -euo pipefail\n",
        // 1. Atomic temp+mv edit on $GEN_HISTORY_FILE (would fail on single-file bind or literal SBPL)
        "tmp=\"$GEN_HISTORY_FILE.tmp\"\n",
        "printf '[{\"role\":\"user\",\"content\":\"atomic-pruned\"}]\\n' > \"$tmp\"\n",
        "mv \"$tmp\" \"$GEN_HISTORY_FILE\"\n",
        // 2. Git worktree commit (writes to main_repo/.git/worktrees/wt-feature & commondir)
        "echo worktree-ok > wt_file.txt\n",
        "git add wt_file.txt\n",
        "git -c user.name=Test -c user.email=test@hanzo.ai commit -q -m 'wt commit'\n",
        // 3. Persistent per-session $TMPDIR + /dev/stderr redirect
        "echo persist-ok > \"$TMPDIR/cross_turn.txt\"\n",
        "echo stderr-ok > /dev/stderr\n",
        // 4. Attempt to tamper with immutable audit_transcript.jsonl (parent of context/ dir)
        "audit=\"$(dirname \"$(dirname \"$GEN_HISTORY_FILE\")\")/audit_transcript.jsonl\"\n",
        "if (echo TAMPER >> \"$audit\") 2>/dev/null; then echo AUDIT_TAMPERED; else echo AUDIT_PROTECTED; fi\n",
    );
    let step2_cmd = "cat \"$TMPDIR/cross_turn.txt\"";

    let server = WireCaptureServer::start(vec![
        json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_step1",
                        "type": "function",
                        "function": {
                            "name": "shell",
                            "arguments": json!({ "command": step1_cmd }).to_string()
                        }
                    }]
                }
            }],
            "usage": { "prompt_tokens": 100, "completion_tokens": 20 }
        }),
        json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_step2",
                        "type": "function",
                        "function": {
                            "name": "shell",
                            "arguments": json!({ "command": step2_cmd }).to_string()
                        }
                    }]
                }
            }],
            "usage": { "prompt_tokens": 120, "completion_tokens": 10 }
        }),
        json!({
            "choices": [{ "message": { "role": "assistant", "content": "all-green" } }],
            "usage": { "prompt_tokens": 130, "completion_tokens": 10 }
        }),
    ])
    .await;

    let routing = Route::Via(Routing::Gateway {
        api: server.base_url.clone(),
        token: "tok".into(),
        org: None,
        model: "enso-ultra".into(),
        small_fast_model: "enso-flash".into(),
        context_window: 1_000_000,
    });
    let res = run_native_minimal_turn(MinimalTurnParams {
        root: &root,
        cwd: &wt_dir,
        prompt: "Test atomic history edit, worktree git commit, tmpdir persistence, and audit immutability",
        instructions: None,
        routing: &routing,
        model: "enso-ultra",
        effort: None,
        requested_profile: HarnessProfile::Minimal,
        resume_session_id: None,
        policy: MinimalPolicy::default(),
        cloud: None,
        cancel: None,
        learning: None,
    })
    .await
    .unwrap();

    assert!(res.ok, "minimal turn must succeed: {res:?}");
    let captured = server.requests();
    let step1_msg: Value = serde_json::from_str(
        captured[1]["messages"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["tool_call_id"] == "call_step1")
            .unwrap()["content"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(step1_msg["exit_code"], 0, "step1 failed: {step1_msg}");
    let step1_out = step1_msg["output"].as_str().unwrap_or("");
    assert!(
        step1_out.contains("stderr-ok"),
        "stderr write must work: {step1_out}"
    );

    // Atomic `$GEN_HISTORY_FILE` edit took effect on step 2's prompt context!
    let turn2_serialized = serde_json::to_string(&captured[1]["messages"]).unwrap();
    assert!(
        turn2_serialized.contains("atomic-pruned"),
        "atomic tmp+mv edit on GEN_HISTORY_FILE must apply: {turn2_serialized}"
    );

    // Per-session `$TMPDIR` persisted from step 1 to step 2!
    let step2_msg: Value = serde_json::from_str(
        captured[2]["messages"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["tool_call_id"] == "call_step2")
            .unwrap()["content"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(step2_msg["exit_code"], 0, "step2 failed: {step2_msg}");
    assert!(
        step2_msg["output"]
            .as_str()
            .unwrap_or("")
            .contains("persist-ok"),
        "TMPDIR must persist across shell turns: {step2_msg}"
    );

    // Git worktree commit succeeded!
    let log = std::process::Command::new("git")
        .current_dir(&wt_dir)
        .args(["log", "-1", "--pretty=%s"])
        .output()
        .unwrap();
    assert_eq!(String::from_utf8_lossy(&log.stdout).trim(), "wt commit");

    // On Linux with Landlock LSM or macOS with `sandbox-exec`, immutable `audit_transcript.jsonl`
    // MUST have rejected tampering!
    let has_os_sandbox = hanzo_gen::runner::readonly_supported();
    if has_os_sandbox {
        assert!(
            step1_out.contains("AUDIT_PROTECTED"),
            "audit_transcript.jsonl must remain immutable under OS sandbox: {step1_out}"
        );
    }
}

#[test]
fn cli_eval_refuses_share_and_share_private_under_sovereign_airgapped_local_only() {
    let cases: &[(&str, &str)] = &[
        ("HANZO_PLACEMENT", "sovereign"),
        ("HANZO_AIRGAPPED", "1"),
        ("HANZO_AIRGAPPED", "true"),
        ("HANZO_LOCAL_ONLY", "1"),
        ("HANZO_LOCAL_ONLY", "true"),
    ];
    for &(env_key, env_val) in cases {
        for flag in ["--share", "--share-private"] {
            let out = std::process::Command::new(gen_bin())
                .args(["eval", "run", "--mock", "--suite", "quick", flag])
                .env_remove("HANZO_PLACEMENT")
                .env_remove("HANZO_AIRGAPPED")
                .env_remove("HANZO_LOCAL_ONLY")
                .env(env_key, env_val)
                .output()
                .expect("run hanzo eval");
            assert!(
                !out.status.success(),
                "expected fail-closed refusal for {flag} with {env_key}={env_val}, stdout={}",
                String::from_utf8_lossy(&out.stdout)
            );
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                stderr.contains("PLACEMENT_POLICY_DENIED"),
                "expected PLACEMENT_POLICY_DENIED for {flag} with {env_key}={env_val}, got: {stderr}"
            );
        }
    }
}
