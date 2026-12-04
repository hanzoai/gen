//! End-to-end serialized-request & CLI proof tests for Freehand-optimal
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
fn freehand_prompt_timeout_schema_and_adaptive_model_routing_hold() {
    // 1. Pure descriptive runtime prompt <= 250 words.
    let words = MINIMAL_SYSTEM_PROMPT.split_whitespace().count();
    assert!(
        (100..=250).contains(&words),
        "expected ~160-200 word pure descriptive prompt (<=250w), got {words}"
    );
    assert!(MINIMAL_SYSTEM_PROMPT.contains("`shell`"));
    assert!(MINIMAL_SYSTEM_PROMPT.contains("timeout_secs"));
    assert!(MINIMAL_SYSTEM_PROMPT.contains("$GEN_HISTORY_FILE"));
    assert!(MINIMAL_SYSTEM_PROMPT.contains("[meter]"));

    // 2. Single shell tool exposes model-controlled `timeout_secs` and NO hardcoded 30s cap.
    let tools = minimal_tools_json();
    let arr = tools.as_array().unwrap();
    assert_eq!(arr.len(), 1);
    assert_eq!(arr[0]["function"]["name"], "shell");
    assert!(arr[0].pointer("/function/parameters/properties/timeout_secs").is_some());
    const { assert!(DEFAULT_COMMAND_TIMEOUT_SECS > 30) };
    const { assert!(DEFAULT_MAX_COMMAND_TIMEOUT_SECS >= 600) };
    let policy = MinimalPolicy::default();
    assert_eq!(clamp_timeout(Some(240), &policy), Duration::from_secs(240));

    // 3. Measurable schema byte reduction vs structured baseline.
    let min_bytes = serde_json::to_vec(&tools).unwrap().len();
    let std_bytes = serde_json::to_vec(&structured_reference_tools_schema()).unwrap().len();
    assert!(
        min_bytes * 4 < std_bytes,
        "expected >75% schema byte reduction: minimal={min_bytes} vs structured={std_bytes}"
    );

    // 4. Exact 3 canonical profile names ONLY (no alias zoo) + model-tier routing.
    assert_eq!(HarnessProfile::default(), HarnessProfile::Adaptive);
    assert_eq!(HarnessProfile::parse("minimal").unwrap(), HarnessProfile::Minimal);
    assert_eq!(HarnessProfile::parse("adaptive").unwrap(), HarnessProfile::Adaptive);
    assert_eq!(HarnessProfile::parse("structured").unwrap(), HarnessProfile::Structured);
    for rejected in ["freehand", "shell-only", "single-shell", "auto", "standard", "default"] {
        assert!(HarnessProfile::parse(rejected).is_err(), "alias `{rejected}` must be rejected");
    }
    for frontier in ["enso-ultra", "enso-max", "enso-pro", "enso-auto", "claude-opus-4-6", "gpt-5"] {
        assert_eq!(HarnessProfile::select_for_model(frontier), HarnessProfile::Minimal);
    }
    for small in ["enso-flash", "gpt-4o-mini", "claude-haiku-4-5", "qwen3-8b"] {
        assert_eq!(HarnessProfile::select_for_model(small), HarnessProfile::Structured);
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
                "message": { "role": "assistant", "content": "freehand-verified" }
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
    })
    .await
    .unwrap();

    assert!(res.ok);
    assert_eq!(res.text.as_deref(), Some("freehand-verified"));
    assert_eq!(res.policy_violations, 1, "workdir escape must be blocked externally");
    assert_eq!(res.profile_status.as_ref().unwrap().model_facing_tool_count, 1);

    let captured = server.requests();
    assert_eq!(captured.len(), 2);
    for (idx, req) in captured.iter().enumerate() {
        let tools = req["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 1, "turn {} must serialize exactly 1 tool", idx + 1);
        assert_eq!(tools[0]["function"]["name"], "shell");
        assert_eq!(req["messages"][0]["content"], MINIMAL_SYSTEM_PROMPT);
    }

    // Turn 2 serialized wire payload reflects model-pruned history + live `[meter]` line.
    let turn2_msgs = captured[1]["messages"].as_array().unwrap();
    let serialized_msgs = serde_json::to_string(turn2_msgs).unwrap();
    assert!(serialized_msgs.contains("pruned-summary"), "model edit to GEN_HISTORY_FILE must apply");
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
        .args(["harness", "inspect", "--model", "enso-ultra", "--json", "--cwd"])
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
    assert_eq!(af_json["effectiveToolCount"], 1);
    assert_eq!(af_json["tools"], json!(["shell"]));
    assert!(af_json["systemPromptWords"].as_u64().unwrap() <= 250);
    assert_eq!(af_json["boundaries"]["modelEditableHistoryEnv"], "GEN_HISTORY_FILE");

    let auto_small = Command::new(gen_bin())
        .args(["harness", "inspect", "--model", "enso-flash", "--json", "--cwd"])
        .arg(ws.path())
        .env("HOME", empty_home.path())
        .output()
        .unwrap();
    assert!(auto_small.status.success());
    let as_json: Value = serde_json::from_slice(&auto_small.stdout).unwrap();
    assert_eq!(as_json["requestedProfile"], "adaptive");
    assert_eq!(as_json["adaptiveSelectedProfile"], "structured");
    assert!(as_json["effectiveToolCount"].as_u64().unwrap() > 1);

    // 2. Explicit `--profile minimal` override (the one canonical CLI knob).
    let min_out = Command::new(gen_bin())
        .args(["harness", "inspect", "--profile", "minimal", "--json", "--cwd"])
        .arg(ws.path())
        .env("HOME", empty_home.path())
        .output()
        .unwrap();
    assert!(min_out.status.success());
    let min_json: Value = serde_json::from_slice(&min_out.stdout).unwrap();
    assert_eq!(min_json["profile"], "minimal");
    assert_eq!(min_json["verified"], true);
    assert_eq!(min_json["effectiveToolCount"], 1);

    // 3. External harness (`--backend claude --profile minimal`) is NEVER labeled minimal.
    let ext_out = Command::new(gen_bin())
        .args(["harness", "inspect", "--profile", "minimal", "--backend", "claude", "--json", "--cwd"])
        .arg(ws.path())
        .env("HOME", empty_home.path())
        .output()
        .unwrap();
    assert!(ext_out.status.success());
    let ext_json: Value = serde_json::from_slice(&ext_out.stdout).unwrap();
    assert_eq!(ext_json["verified"], false);
    assert_eq!(ext_json["profile"], "external-unverified");

    // 4. `gen harness bench --json`
    let bench_out = Command::new(gen_bin())
        .args(["harness", "bench", "--json"])
        .env("HOME", empty_home.path())
        .output()
        .unwrap();
    assert!(bench_out.status.success(), "stderr: {}", String::from_utf8_lossy(&bench_out.stderr));
    let bench_json: Value = serde_json::from_slice(&bench_out.stdout).unwrap();
    assert_eq!(bench_json["liveModelEvaluated"], false);
    assert_eq!(bench_json["profiles"][1]["profile"], "minimal");
    assert_eq!(bench_json["profiles"][1]["effectiveToolCount"], 1);
    assert_eq!(bench_json["profiles"][1]["unauthorizedActions"], 0);
    assert!(
        bench_json["profiles"][1]["toolSchemaBytes"].as_u64().unwrap()
            < bench_json["profiles"][0]["toolSchemaBytes"].as_u64().unwrap()
    );

    // Verify HOME stayed 100% untouched.
    assert_eq!(std::fs::read_dir(empty_home.path()).unwrap().count(), 0);
}
