use super::*;
use crate::contract::{HarnessProfile, HarnessProfileStatus};
use crate::embedded::minimal::{
    minimal_tools_json, run_native_minimal_turn, MinimalPolicy, MinimalTurnParams,
};
use crate::embedded::{run_embedded_turn, EmbeddedTurnRequest, StaticHost};
use crate::event::ProfilePhase;
use crate::root::Root;
use crate::session::SessionClient;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;
#[cfg(unix)]
use tokio::net::UnixListener;

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

/// Built by `@zap-proto/zap` `buildRequest` with cap "tok.en.sig" (canonical vector from hanzoai/node/zap).
const FROM_TS: &str = "5a415000020000c8100000003b000000000000000700000000000000100000000a0000001200000005000000746f6b2e656e2e73696768656c6c6f";
/// Built by the Go router (`rpc.BuildRequest` / `rpc.BuildResponse`).
const REQ_FROM_GO: &str = "5a415000020000c810000000340000000100ffff090000000000000010000000060000000e00000002000000746f6b2e656e6869";
const RESP_FROM_GO: &str = "5a415000020000c81000000029000000c800000009000000000000000800000005000000626f647921";

#[test]
fn zaphttp_and_router_envelopes_are_byte_compatible_with_hanzod_go_and_ts() {
    let r = Request {
        method: "POST".into(),
        target: "/v1/chat/completions".into(),
        headers: vec![("Authorization".into(), "Bearer tok".into())],
        body: b"{}".to_vec(),
    };
    let f = encode_request(&r);
    assert_eq!(&f[0..4], MAGIC);
    assert_eq!(frame_type(&f), Some(FRAME_REQUEST));
    assert_eq!(decode_request(&f).unwrap(), r);

    let resp = Response::json(200, &json!({ "ok": true }));
    assert_eq!(decode_response(&encode_response(&resp)).unwrap(), resp);

    // Truncated / forged frames fail closed.
    assert!(decode_request(&f[..20]).is_err());
    let mut bad_magic = f.clone();
    bad_magic[0] = b'X';
    assert!(decode_request(&bad_magic).is_err());

    // Exact byte match against Go & TypeScript router vectors.
    assert_eq!(
        router_request(0xFFFF0001, 9, b"tok.en", b"hi"),
        unhex(REQ_FROM_GO)
    );
    assert_eq!(router_response(200, 9, b"body!"), unhex(RESP_FROM_GO));
    assert_eq!(
        router_request_parts(&unhex(REQ_FROM_GO)).unwrap(),
        (0xFFFF0001, 9, &b"tok.en"[..], &b"hi"[..])
    );
    assert_eq!(
        router_response_parts(&unhex(RESP_FROM_GO)).unwrap(),
        (200, 9, &b"body!"[..])
    );
    let ts_frame = unhex(FROM_TS);
    assert_eq!(frame_type(&ts_frame), Some(FRAME_ROUTER));
    assert_eq!(router_cap(&ts_frame).unwrap(), b"tok.en.sig");
}

#[test]
fn harness_profile_status_binary_zap_frame_round_trips_without_json() {
    let tools = minimal_tools_json();
    let verified = HarnessProfileStatus::from_serialized_native_tools(
        HarnessProfile::Minimal,
        &tools,
        "hanzo-zap-minimal",
        "workspace-write",
        None,
    );
    let frame = encode_harness_profile_frame(ProfilePhase::Start, &verified);
    assert_eq!(&frame[0..4], MAGIC);
    assert_eq!(frame_type(&frame), Some(FRAME_HARNESS_PROFILE));
    assert!(
        !frame.contains(&b'{'),
        "binary ZAP profile frame must not carry JSON braces"
    );
    let json_len = serde_json::to_vec(&verified).unwrap().len();
    assert!(
        frame.len() < json_len,
        "binary ZAP frame ({} bytes) should be more compact than JSON ({json_len} bytes)",
        frame.len()
    );
    let (phase, decoded) = decode_harness_profile_frame(&frame).unwrap();
    assert_eq!(phase, ProfilePhase::Start);
    assert_eq!(decoded, verified);

    let fallback = HarnessProfileStatus::external_unverified(
        HarnessProfile::Adaptive,
        "claude",
        "read-only",
        Some("external harness does not expose verifiable native minimal mode".to_string()),
    );
    let frame2 = encode_harness_profile_frame(ProfilePhase::Compaction, &fallback);
    let (phase2, decoded2) = decode_harness_profile_frame(&frame2).unwrap();
    assert_eq!(phase2, ProfilePhase::Compaction);
    assert_eq!(decoded2, fallback);
}

#[test]
fn zap_addr_parsing_and_scheme_detection() {
    assert!(ZapAddr::is_zap_url("zap://127.0.0.1:3690"));
    assert!(ZapAddr::is_zap_url("zap+unix:///tmp/hanzod.zap.sock"));
    assert!(!ZapAddr::is_zap_url("https://api.openai.com/v1"));

    assert_eq!(
        ZapAddr::parse("zap://127.0.0.1:4567").unwrap(),
        ZapAddr::Tcp("127.0.0.1:4567".into())
    );
    assert_eq!(
        ZapAddr::parse("zap://enso.hanzo.ai").unwrap(),
        ZapAddr::Tcp(format!("enso.hanzo.ai:{DEFAULT_ZAP_PORT}"))
    );
    #[cfg(unix)]
    assert_eq!(
        ZapAddr::parse("zap+unix:///tmp/hanzod.zap.sock").unwrap(),
        ZapAddr::Unix(PathBuf::from("/tmp/hanzod.zap.sock"))
    );
}

struct MockZapServer {
    addr: ZapAddr,
    captured: Arc<Mutex<Vec<Request>>>,
}

impl MockZapServer {
    async fn start_tcp(chat_responses: Vec<(u16, Value)>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let captured = Arc::new(Mutex::new(Vec::new()));
        let cap = captured.clone();
        let queue = Arc::new(Mutex::new(VecDeque::from(chat_responses)));

        tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let cap = cap.clone();
                let q = queue.clone();
                tokio::spawn(async move {
                    while let Ok(Some(raw)) = read_frame(&mut stream).await {
                        let req = decode_request(&raw).expect("valid zaphttp request");
                        cap.lock().unwrap().push(req.clone());
                        let resp = handle_mock_zap_req(&req, &q);
                        if write_frame(&mut stream, &encode_response(&resp))
                            .await
                            .is_err()
                        {
                            break;
                        }
                    }
                });
            }
        });

        Self {
            addr: ZapAddr::Tcp(format!("127.0.0.1:{port}")),
            captured,
        }
    }

    #[cfg(unix)]
    async fn start_unix(sock_path: PathBuf, chat_responses: Vec<(u16, Value)>) -> Self {
        if let Some(parent) = sock_path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        let _ = std::fs::remove_file(&sock_path);
        let listener = UnixListener::bind(&sock_path).unwrap();
        let captured = Arc::new(Mutex::new(Vec::new()));
        let cap = captured.clone();
        let queue = Arc::new(Mutex::new(VecDeque::from(chat_responses)));

        tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let cap = cap.clone();
                let q = queue.clone();
                tokio::spawn(async move {
                    while let Ok(Some(raw)) = read_frame(&mut stream).await {
                        let req = decode_request(&raw).expect("valid zaphttp request");
                        cap.lock().unwrap().push(req.clone());
                        let resp = handle_mock_zap_req(&req, &q);
                        if write_frame(&mut stream, &encode_response(&resp))
                            .await
                            .is_err()
                        {
                            break;
                        }
                    }
                });
            }
        });

        Self {
            addr: ZapAddr::Unix(sock_path),
            captured,
        }
    }

    fn url(&self) -> String {
        match &self.addr {
            ZapAddr::Tcp(a) => format!("zap://{a}"),
            #[cfg(unix)]
            ZapAddr::Unix(p) => format!("zap+unix://{}", p.display()),
        }
    }

    fn requests(&self) -> Vec<Request> {
        self.captured.lock().unwrap().clone()
    }
}

fn handle_mock_zap_req(req: &Request, queue: &Arc<Mutex<VecDeque<(u16, Value)>>>) -> Response {
    if req.method == "POST" && req.target == "/v1/agents/sessions" {
        return Response::json(201, &json!({ "id": "sess_zap_1", "status": "running" }));
    }
    if req.method == "POST" && req.target.ends_with("/events") {
        return Response::json(201, &json!({ "id": "evt_zap_1" }));
    }
    if req.method == "POST" && req.target == "/v1/chat/completions" {
        let (code, payload) = queue.lock().unwrap().pop_front().unwrap_or_else(|| {
            (
                200,
                json!({
                    "choices": [{ "message": { "role": "assistant", "content": "ok via zap" } }],
                    "usage": { "prompt_tokens": 12, "completion_tokens": 4 }
                }),
            )
        });
        return Response::json(code, &payload);
    }
    Response::json(200, &json!({}))
}

#[cfg(unix)]
#[tokio::test]
async fn minimal_tool_turn_resume_and_compaction_run_natively_over_zap_binary_frames() {
    let root_dir = tempfile::tempdir().unwrap();
    let ws_dir = tempfile::tempdir().unwrap();
    let root = Root::at(root_dir.path());

    let server = MockZapServer::start_tcp(vec![
        (
            200,
            json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [{
                            "id": "call_zap_1",
                            "type": "function",
                            "function": {
                                "name": "shell",
                                "arguments": r#"{"command":"printf 'zap-native-ok' > zap.txt && cat zap.txt"}"#
                            }
                        }]
                    }
                }],
                "usage": { "prompt_tokens": 90, "completion_tokens": 15 }
            }),
        ),
        (
            200,
            json!({
                "choices": [{ "message": { "role": "assistant", "content": "Wrote zap.txt over ZAP." } }],
                "usage": { "prompt_tokens": 120, "completion_tokens": 10 }
            }),
        ),
        (
            400,
            json!({ "error": { "message": "context_length_exceeded: prompt is too long" } }),
        ),
        (
            200,
            json!({
                "choices": [{ "message": { "role": "assistant", "content": "Resumed and compacted over ZAP." } }],
                "usage": { "prompt_tokens": 80, "completion_tokens": 12 }
            }),
        ),
    ])
    .await;

    let host = Arc::new(StaticHost::local(server.url()));

    // Turn 1: initial turn + shell tool call over ZAP TCP binary frames.
    let mut req1 = EmbeddedTurnRequest::new(root.clone(), ws_dir.path(), "Create zap.txt");
    req1.profile = HarnessProfile::Minimal;
    req1.model = Some("enso-pro".into());
    let res1 = run_embedded_turn(host.clone(), req1).await.unwrap();
    assert!(res1.ok, "{res1:?}");
    assert_eq!(res1.text.as_deref(), Some("Wrote zap.txt over ZAP."));
    assert_eq!(res1.tool_calls, 1);
    let st1 = res1.profile_status.as_ref().unwrap();
    assert_eq!(st1.provider, "hanzo-zap-minimal");
    assert!(st1.verified_minimal);
    assert_eq!(st1.model_facing_tool_count, 2);
    assert_eq!(st1.tool_names, vec!["shell", "repl"]);
    let sid = res1.backend_session_id.clone().unwrap();

    // Turn 2: session resume + overflow compaction over ZAP TCP binary frames.
    let mut req2 = EmbeddedTurnRequest::new(root.clone(), ws_dir.path(), "Compact and finish");
    req2.profile = HarnessProfile::Minimal;
    req2.model = Some("enso-pro".into());
    req2.resume_backend_session = Some(sid);
    let res2 = run_embedded_turn(host, req2).await.unwrap();
    assert!(res2.ok, "{res2:?}");
    assert_eq!(res2.text.as_deref(), Some("Resumed and compacted over ZAP."));

    let reqs = server.requests();
    let chat_reqs: Vec<&Request> = reqs
        .iter()
        .filter(|r| r.target == "/v1/chat/completions")
        .collect();
    assert_eq!(
        chat_reqs.len(),
        4,
        "expected 4 ZAP chat completion frames (2 turn1 + 1 overflow + 1 post-compaction)"
    );
    for (i, r) in chat_reqs.iter().enumerate() {
        assert_eq!(r.header("x-hanzo-transport"), Some("zap"));
        assert_eq!(r.header("x-hanzo-tool-count"), Some("2"));
        let body: Value = serde_json::from_slice(&r.body).unwrap();
        let tools = body["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 2, "ZAP request #{i} must have exactly 2 tools (shell + repl)");
        assert_eq!(tools[0].pointer("/function/name").and_then(Value::as_str), Some("shell"));
        assert_eq!(tools[1].pointer("/function/name").and_then(Value::as_str), Some("repl"));
    }

    // Verify native binary `FRAME_HARNESS_PROFILE` events arrived for start, resume, and compaction!
    let profile_frames: Vec<(ProfilePhase, HarnessProfileStatus)> = reqs
        .iter()
        .filter(|r| r.header("content-type") == Some(CONTENT_TYPE_ZAP_PROFILE))
        .map(|r| decode_harness_profile_frame(&r.body).expect("valid binary ZAP profile frame"))
        .collect();
    let phases: Vec<ProfilePhase> = profile_frames.iter().map(|(p, _)| *p).collect();
    assert!(phases.contains(&ProfilePhase::Start), "missing Start ZAP frame: {phases:?}");
    assert!(phases.contains(&ProfilePhase::Resume), "missing Resume ZAP frame: {phases:?}");
    assert!(phases.contains(&ProfilePhase::Compaction), "missing Compaction ZAP frame: {phases:?}");
    for (_, st) in &profile_frames {
        assert!(st.verified_minimal);
        assert_eq!(st.model_facing_tool_count, 2);
        assert_eq!(st.tool_names, vec!["shell", "repl"]);
        assert_eq!(st.provider, "hanzo-zap-minimal");
    }
}

#[cfg(unix)]
#[tokio::test]
async fn local_hanzod_unix_socket_is_auto_discovered_and_session_client_speaks_zap() {
    // Keep socket path short for macOS 104-byte sun_path limit.
    let short_dir = tempfile::Builder::new()
        .prefix("hz-z-")
        .tempdir_in("/tmp")
        .unwrap();
    let root = Root::at(short_dir.path());
    let sock_path = root.data().join("hanzod.zap.sock");
    let server = MockZapServer::start_unix(
        sock_path.clone(),
        vec![(
            200,
            json!({
                "choices": [{ "message": { "role": "assistant", "content": "Served over Unix ZAP." } }]
            }),
        )],
    )
    .await;

    // 1. Auto-discovery from default hanzod loopback HTTP API finds `<root.data()>/hanzod.zap.sock`,
    //    while explicit custom HTTP URLs (e.g. `http://127.0.0.1:19191`) are NEVER hijacked.
    let discovered = ZapAddr::discover(&root, "http://127.0.0.1:3690", None, None).unwrap();
    assert_eq!(discovered, Some(ZapAddr::Unix(sock_path.clone())));
    assert_eq!(
        ZapAddr::discover(&root, "http://127.0.0.1:19191", None, None).unwrap(),
        None,
        "explicit custom HTTP URL must not be hijacked to hanzod.zap.sock"
    );
    assert_eq!(
        ZapAddr::discover(&root, "http://localhost:8080/v1", None, None).unwrap(),
        None,
        "explicit custom localhost port must not be hijacked to hanzod.zap.sock"
    );

    let host = Arc::new(StaticHost::local("http://127.0.0.1:3690"));
    let mut req = EmbeddedTurnRequest::new(root.clone(), short_dir.path(), "Ping hanzod via ZAP");
    req.profile = HarnessProfile::Minimal;
    let res = run_embedded_turn(host, req).await.unwrap();
    assert!(res.ok, "{res:?}");
    assert_eq!(res.text.as_deref(), Some("Served over Unix ZAP."));
    assert_eq!(
        res.profile_status.as_ref().unwrap().provider,
        "hanzo-zap-minimal"
    );

    // 2. SessionClient pointed at `zap+unix://...` sends native ZAP binary frames!
    let sc = SessionClient::new(&server.url(), "tok-zap").unwrap();
    assert!(sc.uses_zap());
    let reg = sc.register("native-minimal", "zap test", "host", "/w").await.unwrap();
    assert_eq!(reg.id, "sess_zap_1");
    sc.harness_profile_event(
        &reg.id,
        ProfilePhase::Start,
        res.profile_status.as_ref().unwrap(),
    )
    .await
    .unwrap();

    let reqs = server.requests();
    assert!(reqs.iter().any(|r| r.target == "/v1/agents/sessions"));
    assert!(reqs
        .iter()
        .any(|r| r.target == "/v1/agents/sessions/sess_zap_1/events"
            && r.header("content-type") == Some(CONTENT_TYPE_ZAP_PROFILE)));
}

#[cfg(unix)]
#[tokio::test]
async fn external_third_party_openai_route_stays_on_http_even_when_zap_is_configured() {
    let root_dir = tempfile::tempdir().unwrap();
    let ws_dir = tempfile::tempdir().unwrap();
    let root = Root::at(root_dir.path());

    // Bind a dead ZAP port: if OpenAI mistakenly tried ZAP, it would fail connecting to it.
    let dead_zap = ZapAddr::Tcp("127.0.0.1:1".into());
    // Bind a minimal HTTP responder for the direct OpenAI route.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let http_port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        if let Ok((mut s, _)) = listener.accept().await {
            let mut buf = [0u8; 4096];
            let _ = s.read(&mut buf).await;
            let body = r#"{"choices":[{"message":{"role":"assistant","content":"Direct OpenAI HTTPS+JSON"}}]}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = s.write_all(resp.as_bytes()).await;
        }
    });

    let route = crate::backend::Route::Via(crate::backend::Routing::OpenAI {
        key: "sk-test-openai".into(),
    });
    let policy = MinimalPolicy {
        openai_base_url: Some(format!("http://127.0.0.1:{http_port}/v1")),
        zap_addr: Some(dead_zap),
        ..Default::default()
    };
    let res = run_native_minimal_turn(MinimalTurnParams {
        root: &root,
        cwd: ws_dir.path(),
        prompt: "Hello third-party provider",
        instructions: None,
        routing: &route,
        model: "gpt-5",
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
    assert!(res.ok, "{res:?}");
    assert_eq!(res.text.as_deref(), Some("Direct OpenAI HTTPS+JSON"));
    assert_eq!(
        res.profile_status.as_ref().unwrap().provider,
        "openai-native-minimal"
    );
}
