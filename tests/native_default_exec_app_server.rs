//! Offline mock-HTTP integration tests for Lane 1 Native Hanzo Gen cutover:
//! - Native in-process default backend with ZERO external `dev`/`codex` binary
//! - Native interactive REPL (`/model`, `/clear`, `/exit`)
//! - `gen exec --json` with `--output-schema`, `--no-tools`, served `model`
//!   (`x-routed-model` / `x-hanzo-served` / body `model`), pre-flight JSON errors,
//!   and bounded retries on bad schema & 5xx
//! - `gen app-server` / `gen serve` JSON-RPC 2.0 lifecycle (`initialize`,
//!   `account/read`, `config/read`, `model/list`, `thread/start`, `thread/resume`,
//!   `turn/start`, `turn/interrupt`, `shutdown`)

use hanzo_gen::app_server::{run_io, AppServerConfig};
use hanzo_gen::backend::{Route, Routing};
use hanzo_gen::contract::HarnessProfile;
use hanzo_gen::embedded::minimal::{
    run_native_minimal_turn, MinimalPolicy, MinimalTurnParams, MAX_SCHEMA_RETRIES,
};
use hanzo_gen::embedded::StaticHost;
use hanzo_gen::root::Root;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::io::Write as _;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;

fn gen_bin() -> &'static str {
    env!("CARGO_BIN_EXE_gen")
}

struct MockReply {
    status: u16,
    headers: Vec<(String, String)>,
    body: Value,
    delay_ms: u64,
}

impl MockReply {
    fn ok(body: Value) -> Self {
        Self {
            status: 200,
            headers: Vec::new(),
            body,
            delay_ms: 0,
        }
    }

    fn with_header(mut self, k: &str, v: &str) -> Self {
        self.headers.push((k.to_string(), v.to_string()));
        self
    }

    fn status(status: u16, body: Value) -> Self {
        Self {
            status,
            headers: Vec::new(),
            body,
            delay_ms: 0,
        }
    }

    fn delayed(mut self, ms: u64) -> Self {
        self.delay_ms = ms;
        self
    }
}

struct MockLlmServer {
    base_url: String,
    captured: Arc<Mutex<Vec<Value>>>,
    _task: tokio::task::JoinHandle<()>,
}

impl MockLlmServer {
    async fn start(replies: Vec<MockReply>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let captured = Arc::new(Mutex::new(Vec::new()));
        let queue = Arc::new(Mutex::new(VecDeque::from(replies)));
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
                    let reply = q_c.lock().unwrap().pop_front().unwrap_or_else(|| {
                        MockReply::ok(json!({
                            "model": "zen7-coder",
                            "choices": [{ "message": { "role": "assistant", "content": "default-ok" } }],
                            "usage": { "prompt_tokens": 10, "completion_tokens": 5 }
                        }))
                    });
                    if reply.delay_ms > 0 {
                        tokio::time::sleep(std::time::Duration::from_millis(reply.delay_ms)).await;
                    }
                    let body_str = reply.body.to_string();
                    let reason = match reply.status {
                        200 => "OK",
                        400 => "Bad Request",
                        401 => "Unauthorized",
                        500 => "Internal Server Error",
                        503 => "Service Unavailable",
                        _ => "Error",
                    };
                    let mut extra = String::new();
                    for (k, v) in reply.headers {
                        extra.push_str(&format!("{k}: {v}\r\n"));
                    }
                    let head = format!(
                        "HTTP/1.1 {} {reason}\r\nContent-Type: application/json\r\n{extra}Content-Length: {}\r\nConnection: close\r\n\r\n{body_str}",
                        reply.status,
                        body_str.len()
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

fn minimal_path() -> std::ffi::OsString {
    #[cfg(unix)]
    {
        // Do not launch a real system-wide Hanzo CLI in this mock-only suite.
        std::ffi::OsString::new()
    }
    #[cfg(windows)]
    {
        std::env::var_os("PATH").unwrap_or_default()
    }
}

fn base_gen_cmd(home: &Path, cwd: &Path) -> Command {
    let mut cmd = Command::new(gen_bin());
    cmd.env_clear()
        .current_dir(cwd)
        .env("HOME", home)
        .env("USERPROFILE", home)
        .env("LOCALAPPDATA", home.join("appdata"))
        .env("PATH", minimal_path())
        .env("NO_COLOR", "1")
        .env("HANZO_NO_AUTO_MCP", "1");
    cmd
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn default_native_backend_runs_without_external_dev_binary_headless_and_repl() {
    let server = MockLlmServer::start(vec![
        // 1. Headless default `gen "say hi"` (even with --model enso-flash / --profile structured!)
        MockReply::ok(json!({
            "model": "zen7-mini",
            "choices": [{ "message": { "role": "assistant", "content": "native-headless-ok" } }],
            "usage": { "prompt_tokens": 25, "completion_tokens": 7 }
        })),
        // 2. Interactive REPL turn after `/model zen7-coder`
        MockReply::ok(json!({
            "model": "zen7-coder",
            "choices": [{ "message": { "role": "assistant", "content": "native-repl-reply" } }],
            "usage": { "prompt_tokens": 30, "completion_tokens": 9 }
        })),
    ])
    .await;

    let home = tempfile::tempdir().unwrap();
    let ws = tempfile::tempdir().unwrap();

    // Headless default run with EMPTY PATH (only /usr/bin:/bin — NO `dev`, NO `codex`, NO `hanzo` CLI!)
    let out = base_gen_cmd(home.path(), ws.path())
        .args(["--no-link", "--no-mcp", "--profile", "structured", "--model", "enso-flash", "say hi"])
        .env("HANZO_API_URL", &server.base_url)
        .env("HANZO_API_KEY", "hk-test-native")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "default native headless run failed without external dev binary:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("native-headless-ok"),
        "stdout={}",
        String::from_utf8_lossy(&out.stdout)
    );

    // Interactive native REPL with `/model`, `/model zen7-coder`, prompt, `/clear`, `/exit`
    let mut child = base_gen_cmd(home.path(), ws.path())
        .args(["--no-link", "--no-mcp"])
        .env("HANZO_API_URL", &server.base_url)
        .env("HANZO_API_KEY", "hk-test-native")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let mut stdin = child.stdin.take().unwrap();
        writeln!(stdin, "/model").unwrap();
        writeln!(stdin, "/model zen7-coder").unwrap();
        writeln!(stdin, "hello repl").unwrap();
        writeln!(stdin, "/clear").unwrap();
        writeln!(stdin, "/exit").unwrap();
    }
    let repl_out = child.wait_with_output().unwrap();
    let repl_stdout = String::from_utf8_lossy(&repl_out.stdout);
    assert!(
        repl_out.status.success(),
        "native REPL failed:\nstdout={repl_stdout}\nstderr={}",
        String::from_utf8_lossy(&repl_out.stderr)
    );
    assert!(repl_stdout.contains("zen7-coder"), "expected zen7-coder in /model catalog: {repl_stdout}");
    assert!(repl_stdout.contains("native-repl-reply"), "expected REPL reply: {repl_stdout}");

    let reqs = server.requests();
    assert_eq!(reqs.len(), 2);
    assert_eq!(reqs[1]["model"], "zen7-coder");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn exec_json_emits_thread_events_served_model_no_tools_and_output_schema() {
    let server = MockLlmServer::start(vec![
        // Attempt 1: invalid JSON (triggers bounded schema retry!)
        MockReply::ok(json!({
            "model": "body-model-ignored",
            "choices": [{ "message": { "role": "assistant", "content": "not json yet" } }],
            "usage": { "prompt_tokens": 50, "completion_tokens": 5 }
        }))
        .with_header("x-routed-model", "zen7-coder-routed"),
        // Attempt 2: valid JSON matching schema!
        MockReply::ok(json!({
            "model": "body-model-ignored",
            "choices": [{ "message": { "role": "assistant", "content": r#"{"verdict":"pass","score":99}"# } }],
            "usage": { "prompt_tokens": 70, "completion_tokens": 11, "prompt_tokens_details": { "cached_tokens": 20 } }
        }))
        .with_header("x-routed-model", "zen7-coder-routed"),
    ])
    .await;

    let home = tempfile::tempdir().unwrap();
    let ws = tempfile::tempdir().unwrap();
    let schema_path = ws.path().join("verdict.schema.json");
    std::fs::write(
        &schema_path,
        json!({
            "title": "Verdict",
            "type": "object",
            "required": ["verdict", "score"],
            "additionalProperties": false,
            "properties": {
                "verdict": { "type": "string", "enum": ["pass", "fail"] },
                "score": { "type": "integer" }
            }
        })
        .to_string(),
    )
    .unwrap();

    let out = base_gen_cmd(home.path(), ws.path())
        .args([
            "exec",
            "--json",
            "--no-tools",
            "--model",
            "enso-auto",
            "-C",
            ws.path().to_str().unwrap(),
            "--skip-git-repo-check",
            "-c",
            "model_reasoning_effort=\"high\"",
            "--output-schema",
            schema_path.to_str().unwrap(),
            "Evaluate this build",
        ])
        .env("HANZO_API_URL", &server.base_url)
        .env("HANZO_API_KEY", "hk-test-exec")
        .stdin(Stdio::null())
        .output()
        .unwrap();

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "gen exec failed:\nstdout={stdout}\nstderr={stderr}");

    let events: Vec<Value> = stdout
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("bad JSONL line `{l}`: {e}")))
        .collect();
    assert!(events.iter().any(|e| e["type"] == "thread.started"), "{events:?}");
    assert!(events.iter().any(|e| e["type"] == "turn.started"), "{events:?}");
    let msg_ev = events
        .iter()
        .find(|e| e["type"] == "item.completed" && e["item"]["type"] == "agent_message")
        .expect("agent_message item.completed");
    let parsed_msg: Value = serde_json::from_str(msg_ev["item"]["text"].as_str().unwrap()).unwrap();
    assert_eq!(parsed_msg, json!({ "verdict": "pass", "score": 99 }));

    let done_ev = events
        .iter()
        .find(|e| e["type"] == "turn.completed")
        .expect("turn.completed");
    assert_eq!(
        done_ev["model"], "zen7-coder-routed",
        "turn.completed must report served model from x-routed-model header: {done_ev}"
    );
    assert_eq!(done_ev["usage"]["input_tokens"], 120);
    assert_eq!(done_ev["usage"]["cached_input_tokens"], 20);
    assert_eq!(done_ev["usage"]["output_tokens"], 16);

    // Inspect serialized wire requests: NO tools, YES response_format json_schema, YES reasoning_effort!
    let reqs = server.requests();
    assert_eq!(reqs.len(), 2, "expected 1 initial + 1 bounded schema retry");
    for req in &reqs {
        assert!(req.get("tools").is_none(), "--no-tools must omit tools: {req}");
        assert!(req.get("tool_choice").is_none(), "--no-tools must omit tool_choice: {req}");
        assert_eq!(req["response_format"]["type"], "json_schema");
        assert_eq!(req["response_format"]["json_schema"]["strict"], true);
        assert_eq!(req["reasoning_effort"], "high");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn headless_project_recall_defaults_local_and_respects_skip() {
    use hanzo_gen::learning::{IngestOptions, ProjectLearning};
    let ws = tempfile::tempdir().unwrap();
    let home = tempfile::tempdir().unwrap();
    std::fs::write(ws.path().join("lib.rs"), "pub fn shipment_gate_791(n: usize) -> usize { n }").unwrap();
    let server = MockLlmServer::start((0..4).map(|_| MockReply::ok(json!({
        "model":"zen7","choices":[{"message":{"role":"assistant","content":"done"}}]
    }))).collect()).await;
    let invoke = |api: &str, flag: &str| {
        let mut cmd = base_gen_cmd(home.path(), ws.path());
        cmd.env("HANZO_API_KEY","test-only").args(["exec","--json","-m","zen7","-c",
            &format!("model_providers.local.base_url=\"{api}\""),"-c","model_provider=\"local\""]);
        if !flag.is_empty() { cmd.arg(flag); }
        cmd.arg("Locate shipment gate").stdin(Stdio::null()).output().unwrap()
    };
    assert!(invoke(&server.base_url, "").status.success());
    let pl = ProjectLearning::init(ws.path(), true).unwrap();
    pl.ingest_repo(IngestOptions { compile: false, ..Default::default() }).await.unwrap();
    for flag in ["", "--skip-project-memory", "--project-memory"] {
        let out = invoke(&server.base_url, flag);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));
    }
    let requests = server.requests();
    assert_eq!(requests.len(), 4);
    for (i, request) in requests.iter().enumerate() {
        assert_eq!(request["tools"], requests[0]["tools"]);
        assert_eq!(request["messages"][0], requests[0]["messages"][0]);
        assert_eq!(request.to_string().contains("shipment_gate_791"), matches!(i, 1 | 3));
    }
    let denied = invoke("https://example.invalid", "--project-memory");
    assert!(!denied.status.success());
    assert!(String::from_utf8_lossy(&denied.stdout).contains("loopback"), "{}", String::from_utf8_lossy(&denied.stdout));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn exec_json_reads_x_hanzo_served_and_emits_preflight_json_errors() {
    let home = tempfile::tempdir().unwrap();
    let ws = tempfile::tempdir().unwrap();

    // 1. Missing --output-schema file -> structured JSON error on stdout + non-zero exit
    let missing_schema = base_gen_cmd(home.path(), ws.path())
        .args(["exec", "--json", "--output-schema", "/nonexistent/schema.json", "hi"])
        .env("HANZO_API_KEY", "hk-test")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(!missing_schema.status.success());
    let err_line = String::from_utf8_lossy(&missing_schema.stdout);
    let err_json: Value = serde_json::from_str(err_line.trim())
        .unwrap_or_else(|e| panic!("expected JSON error on stdout, got `{err_line}`: {e}"));
    assert_eq!(err_json["type"], "error");
    assert!(err_json["message"].as_str().unwrap().contains("--output-schema"));

    // 2. Invalid JSON in --output-schema -> structured JSON error
    let bad_schema = ws.path().join("bad.json");
    std::fs::write(&bad_schema, "{ not valid json").unwrap();
    let bad_out = base_gen_cmd(home.path(), ws.path())
        .args(["exec", "--json", "--output-schema", bad_schema.to_str().unwrap(), "hi"])
        .env("HANZO_API_KEY", "hk-test")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(!bad_out.status.success());
    let bad_json: Value = serde_json::from_str(String::from_utf8_lossy(&bad_out.stdout).trim()).unwrap();
    assert_eq!(bad_json["type"], "error");

    // 3. Untrusted non-git dir when HANZO_REQUIRE_GIT_REPO=1 without --skip-git-repo-check
    let git_out = base_gen_cmd(home.path(), ws.path())
        .args(["exec", "--json", "hi"])
        .env("HANZO_REQUIRE_GIT_REPO", "1")
        .env("HANZO_API_KEY", "hk-test")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(!git_out.status.success());
    let git_json: Value = serde_json::from_str(String::from_utf8_lossy(&git_out.stdout).trim()).unwrap();
    assert_eq!(git_json["type"], "error");
    assert!(git_json["message"].as_str().unwrap().contains("git repository"));

    // 4. Missing auth/config -> structured JSON error on stdout + non-zero exit
    let no_auth = base_gen_cmd(home.path(), ws.path())
        .args(["exec", "--json", "--skip-git-repo-check", "hi"])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(!no_auth.status.success());
    let auth_json: Value = serde_json::from_str(String::from_utf8_lossy(&no_auth.stdout).trim()).unwrap();
    assert_eq!(auth_json["type"], "error");
    assert!(auth_json["message"].as_str().unwrap().contains("hanzo auth login"));

    // 5. `x-hanzo-served` header fallback populates `turn.completed.model`
    let server = MockLlmServer::start(vec![MockReply::ok(json!({
        "model": "fallback-body",
        "choices": [{ "message": { "role": "assistant", "content": "ok" } }],
        "usage": { "prompt_tokens": 12, "completion_tokens": 3 }
    }))
    .with_header("x-hanzo-served", "zen7-cyber")])
    .await;
    let ok_out = base_gen_cmd(home.path(), ws.path())
        .args([
            "exec",
            "--json",
            "--no-tools",
            "-c",
            &format!("model_providers.local.base_url=\"{}\"", server.base_url),
            "-c",
            "model_provider=\"local\"",
            "check",
        ])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(ok_out.status.success(), "stderr={}", String::from_utf8_lossy(&ok_out.stderr));
    let events: Vec<Value> = String::from_utf8_lossy(&ok_out.stdout)
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let done = events.iter().find(|e| e["type"] == "turn.completed").unwrap();
    assert_eq!(done["model"], "zen7-cyber");
}

#[tokio::test]
async fn bounded_retries_stop_cleanly_on_persistent_bad_schema_and_5xx() {
    let root_dir = tempfile::tempdir().unwrap();
    let ws = tempfile::tempdir().unwrap();
    let root = Root::at(root_dir.path());

    // 1. Persistent bad schema output hits MAX_SCHEMA_RETRIES + 1 attempts and fails cleanly (never hangs)
    let bad_schema_srv = MockLlmServer::start(vec![
        MockReply::ok(json!({ "choices": [{ "message": { "role": "assistant", "content": "bad1" } }] })),
        MockReply::ok(json!({ "choices": [{ "message": { "role": "assistant", "content": "bad2" } }] })),
        MockReply::ok(json!({ "choices": [{ "message": { "role": "assistant", "content": "bad3" } }] })),
        MockReply::ok(json!({ "choices": [{ "message": { "role": "assistant", "content": "should-never-reach" } }] })),
    ])
    .await;
    let routing = Route::Via(Routing::Gateway {
        api: bad_schema_srv.base_url.clone(),
        token: "tok".into(),
        org: None,
        model: "zen7".into(),
        small_fast_model: "zen7-mini".into(),
        context_window: 262_144,
    });
    let policy = MinimalPolicy {
        no_tools: true,
        output_schema: Some(json!({
            "type": "object",
            "required": ["ok"],
            "properties": { "ok": { "type": "boolean" } }
        })),
        ..Default::default()
    };
    let res = run_native_minimal_turn(MinimalTurnParams {
        root: &root,
        cwd: ws.path(),
        prompt: "return json",
        instructions: None,
        routing: &routing,
        model: "zen7",
        effort: None,
        requested_profile: HarnessProfile::Adaptive,
        resume_session_id: None,
        policy,
        cloud: None,
        cancel: None,
        learning: None,
    })
    .await
    .unwrap();
    assert!(!res.ok);
    assert!(res.error.as_deref().unwrap().contains("--output-schema"));
    assert_eq!(
        bad_schema_srv.requests().len(),
        (MAX_SCHEMA_RETRIES + 1) as usize,
        "schema retry must stop strictly after MAX_SCHEMA_RETRIES"
    );

    // 2. Persistent 500 Internal Server Error stops after bounded retries (fast test backoff)
    let err500_srv = MockLlmServer::start(vec![
        MockReply::status(500, json!({ "error": "boom 1" })),
        MockReply::status(500, json!({ "error": "boom 2" })),
        MockReply::status(500, json!({ "error": "boom 3" })),
    ])
    .await;
    let routing_500 = Route::Via(Routing::Gateway {
        api: err500_srv.base_url.clone(),
        token: "tok".into(),
        org: None,
        model: "zen7".into(),
        small_fast_model: "zen7-mini".into(),
        context_window: 262_144,
    });
    let policy_500 = MinimalPolicy {
        no_tools: true,
        retry_backoffs_ms: Some(vec![10, 10]),
        ..Default::default()
    };
    let err = run_native_minimal_turn(MinimalTurnParams {
        root: &root,
        cwd: ws.path(),
        prompt: "ping",
        instructions: None,
        routing: &routing_500,
        model: "zen7",
        effort: None,
        requested_profile: HarnessProfile::Adaptive,
        resume_session_id: None,
        policy: policy_500,
        cloud: None,
        cancel: None,
        learning: None,
    })
    .await
    .unwrap_err();
    assert!(err.to_string().contains("500"), "{err}");
    assert_eq!(err500_srv.requests().len(), 3, "1 initial + 2 bounded 5xx retries");
}

#[tokio::test]
async fn app_server_jsonrpc_lifecycle_model_list_turn_and_interrupt() {
    let server = MockLlmServer::start(vec![
        // Turn 1: executes a shell tool, then returns assistant message
        MockReply::ok(json!({
            "model": "zen7-coder",
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_ls",
                        "type": "function",
                        "function": { "name": "shell", "arguments": r#"{"command":"echo app-server-tool-ok"}"# }
                    }]
                }
            }],
            "usage": { "prompt_tokens": 40, "completion_tokens": 10 }
        })),
        MockReply::ok(json!({
            "model": "zen7-coder",
            "choices": [{ "message": { "role": "assistant", "content": "All checks passed." } }],
            "usage": { "prompt_tokens": 60, "completion_tokens": 8 }
        })),
        // Turn 2: slow response to exercise turn/interrupt
        MockReply::ok(json!({
            "model": "zen7-coder",
            "choices": [{ "message": { "role": "assistant", "content": "late" } }]
        }))
        .delayed(1500),
    ])
    .await;

    let root_dir = tempfile::tempdir().unwrap();
    let ws = tempfile::tempdir().unwrap();
    let root = Root::at(root_dir.path());
    let host = Arc::new(StaticHost::local(&server.base_url));
    let cfg = AppServerConfig {
        default_cwd: ws.path().to_path_buf(),
        default_model: Some("zen7-coder".into()),
        api_override: Some(server.base_url.clone()),
        ..Default::default()
    };

    let (client_in, server_in) = tokio::io::duplex(64 * 1024);
    let (server_out, client_out) = tokio::io::duplex(64 * 1024);

    let srv_handle = tokio::spawn(async move {
        run_io(cfg, root, host, BufReader::new(server_in), server_out).await
    });

    let mut tx = client_in;
    let mut rx = BufReader::new(client_out);

    async fn send(tx: &mut tokio::io::DuplexStream, v: Value) {
        let mut s = serde_json::to_string(&v).unwrap();
        s.push('\n');
        tx.write_all(s.as_bytes()).await.unwrap();
        tx.flush().await.unwrap();
    }
    async fn read_msg(rx: &mut BufReader<tokio::io::DuplexStream>) -> Value {
        let mut line = String::new();
        let n = rx.read_line(&mut line).await.unwrap();
        assert!(n > 0, "unexpected EOF from app-server");
        serde_json::from_str::<Value>(&line).unwrap()
    }

    // 1. initialize + initialized
    send(&mut tx, json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": { "clientInfo": { "name": "Hanzo Dev", "version": "1.0.0" } } })).await;
    let init_resp = read_msg(&mut rx).await;
    assert_eq!(init_resp["id"], 1);
    assert!(init_resp["result"]["userAgent"].as_str().unwrap().starts_with("hanzo-gen/"));
    send(&mut tx, json!({ "jsonrpc": "2.0", "method": "initialized" })).await;

    // 2. account/read + model/list
    send(&mut tx, json!({ "jsonrpc": "2.0", "id": 2, "method": "account/read", "params": {} })).await;
    let acct = read_msg(&mut rx).await;
    assert_eq!(acct["id"], 2);
    assert_eq!(acct["result"]["requiresOpenaiAuth"], false);

    send(&mut tx, json!({ "jsonrpc": "2.0", "id": 3, "method": "model/list", "params": {} })).await;
    let models = read_msg(&mut rx).await;
    assert_eq!(models["id"], 3);
    let model_ids: Vec<&str> = models["result"]["data"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|m| m["model"].as_str())
        .collect();
    for expected in ["enso-auto", "enso", "zen7", "zen7-coder", "zen7-cyber", "zen7-mini"] {
        assert!(model_ids.contains(&expected), "model/list missing {expected}: {model_ids:?}");
    }

    // 3. thread/start + thread/resume
    send(&mut tx, json!({ "jsonrpc": "2.0", "id": 4, "method": "thread/start", "params": { "cwd": ws.path(), "model": "zen7-coder" } })).await;
    let mut thread_id = String::new();
    let mut got_thread_started = false;
    let mut got_thread_resp = false;
    while !(got_thread_started && got_thread_resp) {
        let m = read_msg(&mut rx).await;
        if m.get("method").and_then(Value::as_str) == Some("thread/started") {
            got_thread_started = true;
        } else if m.get("id") == Some(&json!(4)) {
            thread_id = m["result"]["thread"]["id"].as_str().unwrap().to_string();
            got_thread_resp = true;
        }
    }
    assert!(thread_id.starts_with("gen_th_"));

    send(&mut tx, json!({ "jsonrpc": "2.0", "id": 5, "method": "thread/resume", "params": { "threadId": thread_id } })).await;
    let resume_resp = read_msg(&mut rx).await;
    assert_eq!(resume_resp["id"], 5);
    assert_eq!(resume_resp["result"]["thread"]["id"], thread_id);

    // 4. turn/start and collect streaming notifications until turn/completed
    send(
        &mut tx,
        json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "turn/start",
            "params": {
                "threadId": thread_id,
                "input": [{ "type": "text", "text": "Run check" }]
            }
        }),
    )
    .await;

    let mut seen_methods = Vec::new();
    let mut saw_delta = false;
    let mut saw_cmd = false;
    let completed_model = loop {
        let m = read_msg(&mut rx).await;
        if let Some(method) = m.get("method").and_then(Value::as_str) {
            seen_methods.push(method.to_string());
            if method == "item/agentMessage/delta" && m["params"]["delta"] == "All checks passed." {
                saw_delta = true;
            }
            if method == "item/completed" && m["params"]["item"]["type"] == "commandExecution" {
                saw_cmd = true;
            }
            if method == "turn/completed" {
                assert_eq!(m["params"]["turn"]["status"], "completed");
                break m["params"]["model"].as_str().unwrap_or("").to_string();
            }
        }
    };
    assert!(seen_methods.iter().any(|m| m == "turn/started"), "{seen_methods:?}");
    assert!(seen_methods.iter().any(|m| m == "thread/tokenUsage/updated"), "{seen_methods:?}");
    assert!(saw_cmd, "expected commandExecution item/completed notification");
    assert!(saw_delta, "expected agentMessage delta notification");
    assert_eq!(completed_model, "zen7-coder");

    // 5. turn/interrupt + shutdown
    send(&mut tx, json!({ "jsonrpc": "2.0", "id": 7, "method": "turn/start", "params": { "threadId": thread_id, "input": [{ "type": "text", "text": "Slow turn" }] } })).await;
    send(&mut tx, json!({ "jsonrpc": "2.0", "id": 8, "method": "turn/interrupt", "params": { "threadId": thread_id } })).await;
    send(&mut tx, json!({ "jsonrpc": "2.0", "id": 9, "method": "shutdown", "params": {} })).await;

    let mut got_shutdown = false;
    while !got_shutdown {
        let m = read_msg(&mut rx).await;
        if m.get("id") == Some(&json!(9)) {
            got_shutdown = true;
        }
    }
    drop(tx);
    srv_handle.await.unwrap().unwrap();
}

#[test]
fn cli_app_server_and_serve_alias_respond_over_stdio() {
    let home = tempfile::tempdir().unwrap();
    let ws = tempfile::tempdir().unwrap();

    for subcmd in ["app-server", "serve"] {
        let mut child = base_gen_cmd(home.path(), ws.path())
            .args([subcmd, "-c", "thread_unload_delay_secs=0"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        {
            let mut stdin = child.stdin.take().unwrap();
            writeln!(
                stdin,
                r#"{{"jsonrpc":"2.0","id":1,"method":"initialize","params":{{}}}}"#
            )
            .unwrap();
            writeln!(
                stdin,
                r#"{{"jsonrpc":"2.0","id":2,"method":"model/list","params":{{}}}}"#
            )
            .unwrap();
            writeln!(
                stdin,
                r#"{{"jsonrpc":"2.0","id":3,"method":"shutdown","params":{{}}}}"#
            )
            .unwrap();
        }
        let out = child.wait_with_output().unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success(),
            "`gen {subcmd}` failed: stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        let lines: Vec<Value> = stdout
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 3, "{lines:?}");
        assert_eq!(lines[0]["id"], 1);
        assert!(lines[0]["result"]["userAgent"].as_str().unwrap().contains("hanzo-gen/"));
        assert_eq!(lines[1]["id"], 2);
        assert!(lines[1]["result"]["data"].as_array().unwrap().len() >= 9);
        assert_eq!(lines[2]["id"], 3);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn explicit_budget_preserves_max_effort_and_rejects_truncated_json() {
    let server = MockLlmServer::start(vec![MockReply::ok(json!({
        "model": "zen7",
        "choices": [{"finish_reason":"length", "message":{"role":"assistant","content":"{}"}}]
    }))])
    .await;
    let home = tempfile::tempdir().unwrap();
    let ws = tempfile::tempdir().unwrap();
    for value in ["0", "32769", "abc", "32768"] {
        let out = base_gen_cmd(home.path(), ws.path())
            .args(["exec", "--json", "--no-tools", "--model", "zen7", "--effort", "max", "Answer"])
            .env("HANZO_API_URL", &server.base_url)
            .env("HANZO_API_KEY", "hk-test-budget")
            .env("HANZO_GEN_MAX_TOKENS", value)
            .stdin(Stdio::null())
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{stdout} {stderr}");
        assert!(!stdout.contains("turn.completed"));
        let expected = if value == "32768" { "truncated" } else { "HANZO_GEN_MAX_TOKENS" };
        assert!(format!("{stdout}{stderr}").contains(expected), "{stdout} {stderr}");
    }
    let requests = server.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0]["max_tokens"], 32768);
    assert_eq!(requests[0]["reasoning_effort"], "max");
    assert!(requests[0].get("tools").is_none());
}
