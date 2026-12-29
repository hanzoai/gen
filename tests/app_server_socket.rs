//! The app server as the terminal interface reaches it: a WebSocket client on the session
//! socket, against a mock model, with every message held to the protocol's shapes.

#![cfg(unix)]

use futures_util::{SinkExt, StreamExt};
use hanzo_gen::app_server::{socket, AppServerConfig};
use hanzo_gen::embedded::StaticHost;
use hanzo_gen::root::Root;
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::os::unix::fs::PermissionsExt;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, UnixStream};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::WebSocketStream;

/// One model reply: a status, then the body in pieces with a pause before each.
struct Answer {
    status: u16,
    stream: bool,
    pause: Duration,
    parts: Vec<String>,
}

fn json_answer(status: u16, body: Value) -> Answer {
    Answer { status, stream: false, pause: Duration::ZERO, parts: vec![body.to_string()] }
}

fn stream(deltas: &[Value], finish: &str) -> Answer {
    let chunk = |choice: Value| format!("data: {}\n\n", json!({ "model": "zen7-coder", "choices": [choice] }));
    let mut parts: Vec<String> = deltas.iter().map(|d| chunk(json!({ "index": 0, "delta": d }))).collect();
    parts.push(chunk(json!({ "index": 0, "delta": {}, "finish_reason": finish })));
    parts.push(format!(
        "data: {}\n\ndata: [DONE]\n\n",
        json!({ "choices": [], "usage": { "prompt_tokens": 40, "completion_tokens": 10 } })
    ));
    Answer { status: 200, stream: true, pause: Duration::from_millis(20), parts }
}

fn says(text: &[&str]) -> Answer {
    let deltas: Vec<Value> = text.iter().map(|t| json!({ "content": t })).collect();
    stream(&deltas, "stop")
}

fn runs(call: &str, command: &str) -> Answer {
    let arguments = json!({ "command": command }).to_string();
    stream(
        &[json!({ "tool_calls": [{ "index": 0, "id": call, "type": "function", "function": { "name": "shell", "arguments": arguments } }] })],
        "tool_calls",
    )
}

/// An OpenAI-compatible endpoint answering from a queue, keeping what it was asked.
async fn model(answers: Vec<Answer>) -> (String, Arc<Mutex<Vec<Value>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let asked = Arc::new(Mutex::new(Vec::new()));
    let queue = Arc::new(Mutex::new(VecDeque::from(answers)));
    let log = asked.clone();
    tokio::spawn(async move {
        while let Ok((mut conn, _)) = listener.accept().await {
            let (log, queue) = (log.clone(), queue.clone());
            tokio::spawn(async move {
                let mut request = Vec::new();
                loop {
                    let mut chunk = [0u8; 4096];
                    let n = conn.read(&mut chunk).await.unwrap_or(0);
                    if n == 0 {
                        return;
                    }
                    request.extend_from_slice(&chunk[..n]);
                    let text = String::from_utf8_lossy(&request);
                    let Some((head, body)) = text.split_once("\r\n\r\n") else {
                        continue;
                    };
                    if let Ok(body) = serde_json::from_str::<Value>(body) {
                        log.lock().unwrap().push(body);
                        break;
                    }
                    assert!(!head.is_empty());
                }
                let answer = queue.lock().unwrap().pop_front().unwrap_or_else(|| says(&["done"]));
                let kind = if answer.stream { "text/event-stream" } else { "application/json" };
                let head = format!("HTTP/1.1 {} X\r\nContent-Type: {kind}\r\nConnection: close\r\n\r\n", answer.status);
                let _ = conn.write_all(head.as_bytes()).await;
                for part in answer.parts {
                    tokio::time::sleep(answer.pause).await;
                    if conn.write_all(part.as_bytes()).await.is_err() {
                        return;
                    }
                    let _ = conn.flush().await;
                }
            });
        }
    });
    (url, asked)
}

fn shapes() -> Value {
    serde_json::from_str(include_str!("fixtures/app_server.json")).unwrap()
}

fn has(value: &Value, shape: &str) {
    for field in shapes()["required"][shape].as_array().unwrap_or_else(|| panic!("no shape {shape}")) {
        let field = field.as_str().unwrap();
        assert!(!value[field].is_null(), "{shape} is missing `{field}`: {value}");
    }
}

fn one_of(value: &Value, name: &str) {
    assert!(shapes()["enums"][name].as_array().unwrap().contains(value), "not a {name}: {value}");
}

/// Hold a message the server sent to its shape.
fn check(message: &Value) {
    let params = &message["params"];
    match message["method"].as_str().unwrap_or("") {
        "item/started" | "item/completed" => {
            let done = message["method"] == "item/completed";
            has(params, if done { "ItemCompleted" } else { "ItemStarted" });
            let kind = params["item"]["type"].as_str().unwrap();
            has(&params["item"], kind);
            if kind == "commandExecution" {
                one_of(&params["item"]["status"], "commandStatus");
            }
        }
        "item/agentMessage/delta" | "item/reasoning/summaryTextDelta" | "item/commandExecution/outputDelta" => {
            has(params, "Delta")
        }
        "thread/tokenUsage/updated" => {
            has(&params["tokenUsage"], "ThreadTokenUsage");
            has(&params["tokenUsage"]["total"], "TokenUsageBreakdown");
            has(&params["tokenUsage"]["last"], "TokenUsageBreakdown");
        }
        "turn/started" | "turn/completed" => {
            has(&params["turn"], "Turn");
            one_of(&params["turn"]["status"], "turnStatus");
        }
        "error" => has(params, "ErrorNotification"),
        "item/commandExecution/requestApproval" => has(params, "CommandExecutionRequestApprovalParams"),
        "thread/started" => has(&params["thread"], "Thread"),
        "thread/status/changed" => one_of(&params["status"]["type"], "threadStatus"),
        _ => {}
    }
}

struct Client {
    socket: WebSocketStream<UnixStream>,
    seen: Vec<Value>,
    next: i64,
}

impl Client {
    async fn connect(server: &socket::Listening) -> Self {
        let path = server.address.strip_prefix("unix://").unwrap();
        let stream = UnixStream::connect(path).await.unwrap();
        let (socket, _) = tokio_tungstenite::client_async("ws://localhost/rpc", stream).await.unwrap();
        let mut client = Self { socket, seen: Vec::new(), next: 0 };
        let hello = client.call("initialize", json!({ "clientInfo": { "name": "dev", "version": "1" } })).await;
        has(&hello["result"], "InitializeResponse");
        client.send(json!({ "method": "initialized" })).await;
        client
    }

    async fn send(&mut self, message: Value) {
        self.socket.send(Message::text(message.to_string())).await.unwrap();
    }

    async fn read(&mut self) -> Value {
        loop {
            let frame = tokio::time::timeout(Duration::from_secs(20), self.socket.next())
                .await
                .unwrap_or_else(|_| panic!("no message; saw {:#?}", self.seen))
                .unwrap()
                .unwrap();
            if let Message::Text(text) = frame {
                let message: Value = serde_json::from_str(text.as_str()).unwrap();
                check(&message);
                self.seen.push(message.clone());
                return message;
            }
        }
    }

    async fn call(&mut self, method: &str, params: Value) -> Value {
        self.next += 1;
        let id = self.next;
        self.send(json!({ "id": id, "method": method, "params": params })).await;
        loop {
            let message = self.read().await;
            if message["id"] == id && message.get("method").is_none() {
                return message;
            }
        }
    }

    /// Read until a message with `method`.
    async fn until(&mut self, method: &str) -> Value {
        loop {
            let message = self.read().await;
            if message["method"] == method {
                return message;
            }
        }
    }

    async fn thread(&mut self, params: Value) -> String {
        let reply = self.call("thread/start", params).await;
        let result = &reply["result"];
        has(result, "ThreadStartResponse");
        has(&result["thread"], "Thread");
        one_of(&result["approvalPolicy"], "approvalPolicy");
        one_of(&result["approvalsReviewer"], "approvalsReviewer");
        one_of(&result["sandbox"]["type"], "sandbox");
        one_of(&result["thread"]["source"], "sessionSource");
        result["thread"]["id"].as_str().unwrap().to_string()
    }

    async fn turn(&mut self, thread: &str, text: &str) -> String {
        let reply = self
            .call("turn/start", json!({ "threadId": thread, "input": [{ "type": "text", "text": text }] }))
            .await;
        has(&reply["result"]["turn"], "Turn");
        reply["result"]["turn"]["id"].as_str().unwrap().to_string()
    }

    fn methods(&self, method: &str) -> Vec<&Value> {
        self.seen.iter().filter(|m| m["method"] == method).collect()
    }

    /// Every item was started once and completed once, with its deltas in between.
    fn items_are_whole(&self) {
        let mut state: HashMap<String, u8> = HashMap::new();
        for message in &self.seen {
            let params = &message["params"];
            match message["method"].as_str().unwrap_or("") {
                "item/started" => {
                    let id = params["item"]["id"].as_str().unwrap().to_string();
                    assert_eq!(state.insert(id.clone(), 1), None, "{id} started twice");
                }
                "item/completed" => {
                    let id = params["item"]["id"].as_str().unwrap().to_string();
                    assert_eq!(state.insert(id.clone(), 2), Some(1), "{id} completed wrongly");
                }
                m if m.ends_with("Delta") || m.ends_with("/delta") => {
                    let id = params["itemId"].as_str().unwrap();
                    assert_eq!(state.get(id), Some(&1), "delta outside {id}");
                }
                _ => {}
            }
        }
        assert!(state.values().all(|s| *s == 2), "an item never completed: {state:?}");
    }
}

struct Rig {
    server: socket::Listening,
    cfg: AppServerConfig,
    root: tempfile::TempDir,
    _work: tempfile::TempDir,
    asked: Arc<Mutex<Vec<Value>>>,
    url: String,
}

impl Rig {
    async fn new(answers: Vec<Answer>) -> Self {
        let (url, asked) = model(answers).await;
        let root = tempfile::tempdir().unwrap();
        let work = tempfile::tempdir().unwrap();
        let cfg = AppServerConfig {
            default_cwd: work.path().to_path_buf(),
            default_model: Some("zen7-coder".into()),
            api_override: Some(url.clone()),
            ..Default::default()
        };
        let server = listen(&cfg, root.path(), &url).await;
        Self { server, cfg, root, _work: work, asked, url }
    }
}

async fn listen(cfg: &AppServerConfig, root: &std::path::Path, url: &str) -> socket::Listening {
    socket::listen(cfg.clone(), Root::at(root), Arc::new(StaticHost::local(url))).await.unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_socket_is_private_and_goes_with_the_server() {
    let rig = Rig::new(Vec::new()).await;
    let path = std::path::PathBuf::from(rig.server.address.strip_prefix("unix://").unwrap());
    assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
    assert_eq!(std::fs::metadata(path.parent().unwrap()).unwrap().permissions().mode() & 0o777, 0o700);
    drop(rig.server);
    assert!(!path.exists() && !path.parent().unwrap().exists());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn everything_the_interface_reads_at_start_is_shaped() {
    let rig = Rig::new(Vec::new()).await;
    let mut client = Client::connect(&rig.server).await;
    has(&client.call("account/read", json!({})).await["result"], "GetAccountResponse");
    let models = client.call("model/list", json!({ "includeHidden": true })).await;
    let data = models["result"]["data"].as_array().unwrap();
    for entry in data {
        has(entry, "Model");
        has(&entry["supportedReasoningEfforts"][0], "ReasoningEffortOption");
    }
    // The interface asks once per provider in its settings, and adds up the answers.
    let other = client.call("model/list", json!({ "modelProvider": "local" })).await;
    assert_eq!(other["error"]["code"], -32602, "{other}");
    let defaults: Vec<&str> = data.iter().filter(|m| m["isDefault"] == true).filter_map(|m| m["model"].as_str()).collect();
    assert_eq!(defaults, ["zen7-coder"]);
    let config = client.call("config/read", json!({})).await;
    has(&config["result"], "ConfigReadResponse");
    assert_eq!(config["result"]["config"]["model_context_window"], 1_048_576);
    let profiles = client.call("permissionProfile/list", json!({})).await;
    for profile in profiles["result"]["data"].as_array().unwrap() {
        has(profile, "PermissionProfileSummary");
    }
    assert!(client.call("configRequirements/read", json!({})).await["result"]["requirements"].is_null());
    assert!(client.call("account/rateLimits/read", json!({})).await["result"]["rateLimits"].is_object());
    for method in ["collaborationMode/list", "skills/list", "hooks/list", "mcpServerStatus/list", "thread/loaded/list", "thread/list"] {
        assert!(client.call(method, json!({})).await["result"]["data"].is_array(), "{method}");
    }
    let written = client
        .call("config/value/write", json!({ "keyPath": "model", "value": "zen7", "mergeStrategy": "replace" }))
        .await;
    has(&written["result"], "ConfigWriteResponse");
    let refused = client
        .call("config/value/write", json!({ "keyPath": "tui.theme", "value": "x", "mergeStrategy": "replace" }))
        .await;
    assert_eq!(refused["error"]["code"], -32601);
    assert_eq!(client.call("no/such", json!({})).await["error"]["code"], -32601);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_turn_streams_reasoning_command_output_and_text_then_resumes() {
    let rig = Rig::new(vec![
        stream(
            &[
                json!({ "reasoning_content": "Think" }),
                json!({ "reasoning_content": "ing" }),
                json!({ "tool_calls": [{ "index": 0, "id": "call_a", "type": "function", "function": { "name": "shell", "arguments": "{\"command\":\"echo one; sleep 0.3; echo two\"}" } }] }),
            ],
            "tool_calls",
        ),
        says(&["Hel", "lo"]),
    ])
    .await;
    let mut client = Client::connect(&rig.server).await;
    let thread = client.thread(json!({})).await;
    client.turn(&thread, "go").await;
    let done = client.until("turn/completed").await;
    assert_eq!(done["params"]["turn"]["status"], "completed", "{done}");
    client.items_are_whole();
    let deltas = |method: &str| -> Vec<String> {
        client.methods(method).iter().map(|m| m["params"]["delta"].as_str().unwrap().to_string()).collect()
    };
    assert_eq!(deltas("item/agentMessage/delta"), ["Hel", "lo"]);
    assert_eq!(deltas("item/reasoning/summaryTextDelta"), ["Think", "ing"]);
    let output = deltas("item/commandExecution/outputDelta");
    assert!(output.len() >= 2 && output.concat() == "one\ntwo\n", "{output:?}");
    let usage = client.methods("thread/tokenUsage/updated");
    let last = &usage.last().unwrap()["params"]["tokenUsage"];
    assert_eq!((&last["last"]["totalTokens"], &last["total"]["totalTokens"]), (&json!(50), &json!(100)));

    // A second server over the same home knows the thread and what was said in it.
    let again = listen(&rig.cfg, rig.root.path(), &rig.url).await;
    let mut other = Client::connect(&again).await;
    let listed = other.call("thread/list", json!({})).await;
    assert_eq!(listed["result"]["data"][0]["id"], thread);
    assert_eq!(listed["result"]["data"][0]["preview"], "go");
    let resumed = other.call("thread/resume", json!({ "threadId": thread })).await;
    let turns = resumed["result"]["thread"]["turns"].as_array().unwrap();
    let kinds: Vec<&str> = turns[0]["items"].as_array().unwrap().iter().filter_map(|i| i["type"].as_str()).collect();
    assert_eq!(kinds, ["userMessage", "reasoning", "commandExecution", "agentMessage"]);
    for item in turns[0]["items"].as_array().unwrap() {
        has(item, item["type"].as_str().unwrap());
    }
    let items = other.call("thread/items/list", json!({ "threadId": thread })).await;
    assert_eq!(items["result"]["data"].as_array().unwrap().len(), 4);
    other.call("thread/name/set", json!({ "threadId": thread, "name": "first" })).await;
    let read = other.call("thread/read", json!({ "threadId": thread })).await;
    assert_eq!(read["result"]["thread"]["name"], "first");
    let fork = other.call("thread/fork", json!({ "threadId": thread })).await;
    assert_eq!(fork["result"]["thread"]["forkedFromId"], thread);
    other.call("thread/compact/start", json!({ "threadId": thread })).await;
    other.call("thread/archive", json!({ "threadId": thread })).await;
    let listed = other.call("thread/list", json!({ "archived": true })).await;
    assert_eq!(listed["result"]["data"][0]["id"], thread);
    other.call("thread/unarchive", json!({ "threadId": thread })).await;
    other.call("thread/delete", json!({ "threadId": thread })).await;
    assert!(other.call("thread/read", json!({ "threadId": thread })).await["error"].is_object());
}

/// `hanzo --ask`, then `/permissions`: the interface refuses a sandbox it has no name for, and
/// sends nothing more until the profile it chose is the one in force.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_chosen_permission_is_the_one_in_force() {
    let mut rig = Rig::new(Vec::new()).await;
    rig.cfg.config_overrides = vec!["sandbox_mode=ask".into()];
    let server = listen(&rig.cfg, rig.root.path(), &rig.url).await;
    let mut client = Client::connect(&server).await;
    let config = client.call("config/read", json!({})).await;
    assert_eq!(config["result"]["config"]["sandbox_mode"], "workspace-write");
    let thread = client.thread(json!({ "approvalPolicy": "on-request" })).await;
    for profile in [":read-only", ":workspace", ":danger-full-access"] {
        client.call("thread/settings/update", json!({ "threadId": thread, "permissions": profile })).await;
        let now = client.until("thread/settings/updated").await;
        assert_eq!(now["params"]["threadSettings"]["activePermissionProfile"]["id"], profile, "{now}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_command_waits_for_approval_and_a_refusal_holds() {
    let rig = Rig::new(vec![
        runs("call_yes", "touch yes"),
        runs("call_no", "touch no"),
        says(&["ok"]),
    ])
    .await;
    let mut client = Client::connect(&rig.server).await;
    let thread = client.thread(json!({ "approvalPolicy": "on-request" })).await;
    client.turn(&thread, "go").await;
    for decision in ["accept", "decline"] {
        let ask = client.until("item/commandExecution/requestApproval").await;
        client.send(json!({ "id": ask["id"], "result": { "decision": decision } })).await;
    }
    let done = client.until("turn/completed").await;
    assert_eq!(done["params"]["turn"]["status"], "completed", "{done}");
    client.items_are_whole();
    let ended: Vec<&str> = client
        .methods("item/completed")
        .iter()
        .filter(|m| m["params"]["item"]["type"] == "commandExecution")
        .filter_map(|m| m["params"]["item"]["status"].as_str())
        .collect();
    assert_eq!(ended, ["completed", "declined"]);
    let work = rig.cfg.default_cwd.clone();
    assert!(work.join("yes").exists() && !work.join("no").exists());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn accepting_for_the_session_asks_once_and_cancel_ends_the_turn() {
    let rig = Rig::new(vec![
        runs("a", "echo same"),
        runs("b", "echo same"),
        says(&["ok"]),
        runs("c", "touch never"),
    ])
    .await;
    let mut client = Client::connect(&rig.server).await;
    let thread = client.thread(json!({ "approvalPolicy": "on-request" })).await;
    client.turn(&thread, "go").await;
    let ask = client.until("item/commandExecution/requestApproval").await;
    client.send(json!({ "id": ask["id"], "result": { "decision": "acceptForSession" } })).await;
    client.until("turn/completed").await;
    assert_eq!(client.methods("item/commandExecution/requestApproval").len(), 1);
    client.turn(&thread, "again").await;
    let ask = client.until("item/commandExecution/requestApproval").await;
    client.send(json!({ "id": ask["id"], "result": { "decision": "cancel" } })).await;
    let done = client.until("turn/completed").await;
    assert_eq!(done["params"]["turn"]["status"], "interrupted", "{done}");
    assert!(!rig.cfg.default_cwd.join("never").exists());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn interrupt_stops_a_running_command_and_steer_reaches_the_model() {
    let mut slow = says(&["first"]);
    slow.pause = Duration::from_millis(400);
    let rig = Rig::new(vec![runs("long", "echo up; sleep 60"), slow, says(&["second"])]).await;
    let mut client = Client::connect(&rig.server).await;
    let thread = client.thread(json!({})).await;
    let turn = client.turn(&thread, "go").await;
    client.until("item/commandExecution/outputDelta").await;
    let started = std::time::Instant::now();
    client.call("turn/interrupt", json!({ "threadId": thread, "turnId": turn })).await;
    let done = client.until("turn/completed").await;
    assert_eq!(done["params"]["turn"]["status"], "interrupted", "{done}");
    assert!(started.elapsed() < Duration::from_secs(10));

    let turn = client.turn(&thread, "once more").await;
    let steered = client
        .call("turn/steer", json!({ "threadId": thread, "expectedTurnId": turn, "input": [{ "type": "text", "text": "and this" }] }))
        .await;
    assert_eq!(steered["result"]["turnId"], turn);
    let done = client.until("turn/completed").await;
    assert_eq!(done["params"]["turn"]["status"], "completed", "{done}");
    let last = rig.asked.lock().unwrap().last().unwrap()["messages"].to_string();
    assert!(last.contains("and this"), "{last}");
    client.items_are_whole();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_retried_request_is_seen_and_then_answered() {
    let busy = json!({ "error": { "message": "your credential could not be checked just now" } });
    let rig = Rig::new(vec![json_answer(503, busy), says(&["back"])]).await;
    let mut client = Client::connect(&rig.server).await;
    let thread = client.thread(json!({})).await;
    client.turn(&thread, "go").await;
    let error = client.until("error").await;
    assert_eq!(error["params"]["willRetry"], true);
    assert!(error["params"]["error"]["message"].as_str().unwrap().contains("503"), "{error}");
    let done = client.until("turn/completed").await;
    assert_eq!(done["params"]["turn"]["status"], "completed", "{done}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_command_of_the_interface_runs_beside_other_requests() {
    let rig = Rig::new(Vec::new()).await;
    let mut client = Client::connect(&rig.server).await;
    let slow = json!({ "id": 900, "method": "command/exec", "params": {
        "command": ["sh", "-c", "sleep 1; printf \"$WORD\"; printf err >&2; exit 3"],
        "env": { "WORD": "late" }, "outputBytesCap": 2,
    } });
    client.send(slow).await;
    let listed = client.call("thread/list", json!({})).await;
    assert!(listed["result"]["data"].is_array(), "{listed}");
    assert!(client.seen.iter().all(|m| m["id"] != 900), "the slow command held the next request");
    let done = loop {
        let message = client.read().await;
        if message["id"] == 900 {
            break message;
        }
    };
    assert_eq!(done["result"], json!({ "exitCode": 3, "stdout": "la", "stderr": "er" }), "{done}");

    let here = client.call("command/exec", json!({ "command": ["pwd"] })).await;
    let cwd = rig.cfg.default_cwd.canonicalize().unwrap();
    assert_eq!(here["result"]["stdout"].as_str().unwrap().trim(), cwd.to_str().unwrap());

    let timed = json!({ "command": ["sleep", "20"], "timeoutMs": 100 });
    assert_eq!(client.call("command/exec", timed).await["result"]["exitCode"], 124);

    let tty = client.call("command/exec", json!({ "command": ["sh"], "tty": true, "processId": "1" })).await;
    assert!(tty["error"]["message"].as_str().unwrap().contains("buffered"), "{tty}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_attached_image_reaches_the_model_and_sound_is_refused() {
    let rig = Rig::new(vec![says(&["a dot"])]).await;
    let mut client = Client::connect(&rig.server).await;
    let thread = client.thread(json!({})).await;
    let picture = rig.cfg.default_cwd.join("dot.png");
    std::fs::write(&picture, b"png").unwrap();
    let input = json!([
        { "type": "text", "text": "what is this" },
        { "type": "localImage", "path": picture },
        { "type": "image", "url": "data:image/png;base64,AAAA" },
    ]);
    client.call("turn/start", json!({ "threadId": thread, "input": input })).await;
    client.until("turn/completed").await;
    let sent = rig.asked.lock().unwrap().last().unwrap().clone();
    let content = sent["messages"].as_array().unwrap().iter().rfind(|m| m["role"] == "user").unwrap()["content"].clone();
    assert_eq!(content[0]["text"], "what is this", "{content}");
    assert_eq!(content[1]["image_url"]["url"], "data:image/png;base64,cG5n", "{content}");
    assert_eq!(content[2]["image_url"]["url"], "data:image/png;base64,AAAA", "{content}");

    let sound = json!([{ "type": "localAudio", "path": "a.wav" }]);
    let refused = client.call("turn/start", json!({ "threadId": thread, "input": sound })).await;
    assert!(refused["error"]["message"].as_str().unwrap().contains("localAudio"), "{refused}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn folder_trust_is_kept_and_read_back() {
    let rig = Rig::new(Vec::new()).await;
    let mut client = Client::connect(&rig.server).await;
    let edit = json!({ "keyPath": "projects.\"/tmp/a b\".trust_level", "value": "trusted", "mergeStrategy": "replace" });
    let written = client.call("config/batchWrite", json!({ "edits": [edit] })).await;
    assert_eq!(written["result"]["status"], "ok", "{written}");
    let read = client.call("config/read", json!({})).await;
    assert_eq!(read["result"]["config"]["projects"]["/tmp/a b"]["trust_level"], "trusted", "{read}");
}

/// The user messages of a model request, as text.
fn said(request: &Value) -> Vec<String> {
    let messages = request["messages"].as_array().unwrap().iter();
    messages.filter(|m| m["role"] == "user").map(|m| m["content"].as_str().unwrap().to_string()).collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_typed_command_runs_and_the_model_sees_it() {
    let rig = Rig::new(vec![says(&["seen"])]).await;
    let mut client = Client::connect(&rig.server).await;
    let thread = client.thread(json!({})).await;
    let reply = client.call("thread/shellCommand", json!({ "threadId": thread, "command": "printf one | tr o O; exit 3" })).await;
    assert_eq!(reply["result"], json!({}));
    let done = client.until("turn/completed").await;
    assert_eq!(done["params"]["turn"]["status"], "completed");
    let item = client.methods("item/completed")[0]["params"]["item"].clone();
    assert_eq!((&item["source"], &item["aggregatedOutput"], &item["exitCode"]), (&json!("userShell"), &json!("One"), &json!(3)));
    assert!(rig.asked.lock().unwrap().is_empty(), "a typed command asks no model");

    client.turn(&thread, "what did I run?").await;
    client.until("turn/completed").await;
    let asked = said(&rig.asked.lock().unwrap()[0]);
    assert!(asked[0].contains("printf one | tr o O") && asked[0].contains("Exit code: 3") && asked[0].contains("One"), "{asked:?}");
    assert_eq!(asked[1], "what did I run?");
    client.items_are_whole();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_command_typed_during_a_turn_joins_it() {
    let rig = Rig::new(vec![runs("call_1", "sleep 2"), says(&["ok"])]).await;
    let mut client = Client::connect(&rig.server).await;
    let thread = client.thread(json!({ "approvalPolicy": "never" })).await;
    let turn = client.turn(&thread, "wait").await;
    while client.until("item/started").await["params"]["item"]["type"] != "commandExecution" {}
    client.call("thread/shellCommand", json!({ "threadId": thread, "command": "echo beside" })).await;
    client.until("turn/completed").await;
    assert_eq!(client.methods("turn/started").len(), 1);
    let typed: Vec<&Value> = client.methods("item/completed").into_iter().filter(|m| m["params"]["item"]["source"] == "userShell").collect();
    assert_eq!((typed.len(), &typed[0]["params"]["turnId"]), (1, &json!(turn)));
    let last = said(rig.asked.lock().unwrap().last().unwrap());
    assert!(last.last().unwrap().contains("echo beside"), "{last:?}");
    client.items_are_whole();

    let read = client.call("thread/read", json!({ "threadId": thread, "includeTurns": true })).await;
    let items = read["result"]["thread"]["turns"][0]["items"].as_array().unwrap();
    assert!(items.iter().any(|i| i["source"] == "userShell"), "{items:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_review_cannot_write_and_is_marked_at_both_ends() {
    let rig = Rig::new(vec![runs("call_1", "echo x > made.txt"), says(&["[P1] a finding"]), says(&["fixed"])]).await;
    let mut client = Client::connect(&rig.server).await;
    let thread = client.thread(json!({ "approvalPolicy": "never" })).await;
    let reply = client.call("review/start", json!({ "threadId": thread, "target": { "type": "baseBranch", "branch": "main" } })).await;
    has(&reply["result"], "ReviewStartResponse");
    assert_eq!(reply["result"]["reviewThreadId"], json!(thread));
    client.until("turn/completed").await;
    let kinds: Vec<&str> = client.methods("item/completed").iter().map(|m| m["params"]["item"]["type"].as_str().unwrap()).collect();
    assert_eq!((kinds[0], *kinds.last().unwrap()), ("enteredReviewMode", "exitedReviewMode"), "{kinds:?}");
    assert!(said(&rig.asked.lock().unwrap()[0])[0].contains("`main`"));
    assert!(!rig.cfg.default_cwd.join("made.txt").exists(), "a review wrote a file");

    // The findings are there for the next turn, which can write again.
    client.turn(&thread, "fix it").await;
    client.until("turn/completed").await;
    let asked = rig.asked.lock().unwrap().last().unwrap()["messages"].to_string();
    assert!(asked.contains("[P1] a finding"), "{asked}");
    let resumed = client.call("thread/resume", json!({ "threadId": thread })).await;
    assert_eq!(resumed["result"]["sandbox"]["type"], "workspaceWrite");
    let unknown = client.call("review/start", json!({ "threadId": thread, "target": { "type": "tuesday" } })).await;
    assert_eq!(unknown["error"]["code"], -32602);
    client.items_are_whole();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_plan_changes_nothing_and_is_an_item_of_its_own() {
    let plan = "Here it is.\n<proposed_plan>\n# Rename it\n- Change a.py\n</proposed_plan>";
    let rig = Rig::new(vec![runs("call_1", "echo x > made.txt"), says(&[plan]), says(&["done"])]).await;
    let mut client = Client::connect(&rig.server).await;
    let modes = client.call("collaborationMode/list", json!({})).await;
    let kinds: Vec<&Value> = modes["result"]["data"].as_array().unwrap().iter().map(|m| &m["mode"]).collect();
    assert_eq!(kinds, ["plan", "default"]);

    let thread = client.thread(json!({ "approvalPolicy": "never" })).await;
    let mode = |mode: &str| json!({ "mode": mode, "settings": { "model": "zen7", "reasoning_effort": null, "developer_instructions": null } });
    client.call("thread/settings/update", json!({ "threadId": thread, "collaborationMode": mode("plan") })).await;
    let told = client.methods("thread/settings/updated").last().unwrap()["params"]["threadSettings"].clone();
    assert_eq!(told["collaborationMode"]["mode"], "plan");
    client.turn(&thread, "rename it").await;
    client.until("turn/completed").await;
    let done: Vec<Value> = client.methods("item/completed").iter().map(|m| m["params"]["item"].clone()).collect();
    let of = |kind: &str| done.iter().filter(|i| i["type"] == kind).map(|i| i["text"].clone()).collect::<Vec<_>>();
    assert_eq!((of("agentMessage"), of("plan")), (vec![json!("Here it is.")], vec![json!("# Rename it\n- Change a.py")]));
    assert!(!rig.cfg.default_cwd.join("made.txt").exists(), "a plan wrote a file");
    assert!(said(&rig.asked.lock().unwrap()[0])[0].starts_with("Plan this"));

    // Work again: the mode is the request's, and the sandbox the thread's.
    let input = json!([{ "type": "text", "text": "Implement the plan." }]);
    client.call("turn/start", json!({ "threadId": thread, "input": input, "collaborationMode": mode("default") })).await;
    client.until("turn/completed").await;
    assert_eq!(said(rig.asked.lock().unwrap().last().unwrap()).last().unwrap(), "Implement the plan.");
    let resumed = client.call("thread/resume", json!({ "threadId": thread })).await;
    assert_eq!(resumed["result"]["sandbox"]["type"], "workspaceWrite");
    client.items_are_whole();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_side_thread_and_an_approved_plan_are_told_first() {
    let rig = Rig::new(vec![says(&["one"]), says(&["4"]), says(&["a title"]), says(&["built"])]).await;
    let mut client = Client::connect(&rig.server).await;
    let thread = client.thread(json!({})).await;
    client.turn(&thread, "main work").await;
    client.until("turn/completed").await;

    let side = client.call("thread/fork", json!({ "threadId": thread, "ephemeral": true })).await;
    let side = side["result"]["thread"]["id"].as_str().unwrap().to_string();
    let item = |role: &str, text: &str| json!({ "type": "message", "role": role, "content": [{ "type": "input_text", "text": text }] });
    let items = json!([item("developer", "Answer only."), item("user", "Side starts here.")]);
    let reply = client.call("thread/inject_items", json!({ "threadId": side, "items": items })).await;
    assert!(reply["error"].is_null(), "{reply}");
    client.turn(&side, "2+2?").await;
    client.until("turn/completed").await;
    let last = |rig: &Rig| said(rig.asked.lock().unwrap().last().unwrap());
    assert_eq!(last(&rig), ["main work", "Answer only.", "Side starts here.", "2+2?"]);
    let refused = client.call("thread/inject_items", json!({ "threadId": side, "items": [{ "type": "reasoning" }] })).await;
    assert_eq!(refused["error"]["code"], -32602);
    let under = client.call("thread/list", json!({ "ancestorThreadId": thread })).await;
    assert_eq!(under["result"]["data"], json!([]));

    // A title or a recap is written with no tools, whatever the session may use.
    let bare = client.thread(json!({ "ephemeral": true, "config": { "features.shell_tool": false } })).await;
    client.turn(&bare, "name it").await;
    client.until("turn/completed").await;
    assert!(rig.asked.lock().unwrap().last().unwrap()["tools"].is_null());

    let fresh = client.thread(json!({})).await;
    let ready = client.call("thread/prepareApprovedPlan", json!({ "threadId": fresh, "markdown": "# Build it" })).await;
    let prompt = ready["result"]["prompt"].as_str().unwrap().to_string();
    client.turn(&fresh, &prompt).await;
    client.until("turn/completed").await;
    assert_eq!(last(&rig), ["The plan I approved:\n\n# Build it", "Implement the plan."]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn going_back_takes_the_later_turns_from_the_model_too() {
    let answers = ["a1", "a2", "a3", "a4", "a5", "a6"].map(|a| says(&[a])).into_iter().collect();
    let rig = Rig::new(answers).await;
    let mut client = Client::connect(&rig.server).await;
    let thread = client.thread(json!({})).await;
    let mut turns = Vec::new();
    for text in ["one", "two", "three"] {
        turns.push(client.turn(&thread, text).await);
        client.until("turn/completed").await;
    }
    let last = |rig: &Rig| said(rig.asked.lock().unwrap().last().unwrap());

    for (cut, kept) in [("lastTurnId", vec!["one", "two", "next"]), ("beforeTurnId", vec!["one", "next"])] {
        let fork = client.call("thread/fork", json!({ "threadId": thread, cut: turns[1] })).await;
        let fork = fork["result"]["thread"]["id"].as_str().unwrap().to_string();
        client.turn(&fork, "next").await;
        client.until("turn/completed").await;
        assert_eq!(last(&rig), kept, "{cut}");
    }

    let reply = client.call("thread/revert", json!({ "threadId": thread, "beforeTurnId": turns[1] })).await;
    has(&reply["result"]["thread"], "Thread");
    assert_eq!(client.methods("thread/reverted").len(), 1);
    let page = json!({ "threadId": thread, "cursor": reply["result"]["turnsBackwardsCursor"], "sortDirection": "desc" });
    let page = client.call("thread/turns/list", page).await;
    let left: Vec<&Value> = page["result"]["data"].as_array().unwrap().iter().map(|t| &t["id"]).collect();
    assert_eq!(left, [&json!(turns[0])]);
    client.turn(&thread, "again").await;
    client.until("turn/completed").await;
    assert_eq!(last(&rig), ["one", "again"]);

    client.call("thread/compact/start", json!({ "threadId": thread })).await;
    let refused = client.call("thread/revert", json!({ "threadId": thread, "beforeTurnId": turns[0] })).await;
    assert!(refused["error"]["message"].as_str().unwrap().contains("compacted"), "{refused}");
}
