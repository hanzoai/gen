//! Integration proofs for:
//! 1. `readOnly=true` OS-enforced shell execution (reads marker, rejects exclusive
//!    creation at a unique path, preserves workspace SHA-256 bit-for-bit).
//! 2. `InferencePolicy` validation, `hanzoai/engine#388` JSON wire parity,
//!    byte-identical omission when default, and live loopback turn/eval/CLI wiring.
//! 3. `ZooClient` typed deserialization (`overview`, `models`, `memory-banks` with
//!    `mem`/`hmem_episodic` wire compat, `commons`, `chain`) and fail-closed `403` gate.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use hanzo_gen::backend::{Approval, Route, Routing};
use hanzo_gen::contract::HarnessProfile;
use hanzo_gen::embedded::minimal::eval::{run_eval, EvalRunConfig};
use hanzo_gen::embedded::minimal::{
    build_native_request, build_native_request_with_policy, run_native_minimal_turn, MinimalPolicy,
    MinimalTurnParams,
};
use hanzo_gen::exec::{parse_args, parse_config_overrides};
use hanzo_gen::policy::InferencePolicy;
use hanzo_gen::root::Root;
use hanzo_gen::rsi::RsiRunConfig;
use hanzo_gen::zoo::{MemBankKind, ZooClient, ZooError};

fn snapshot_workspace_sha256(dir: &Path) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        for entry in std::fs::read_dir(&cur).unwrap().flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.is_file() {
                let rel = path
                    .strip_prefix(dir)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/");
                let bytes = std::fs::read(&path).unwrap();
                let digest = format!("{:x}", Sha256::digest(&bytes));
                out.insert(rel, digest);
            }
        }
    }
    out
}

async fn read_http_request(stream: &mut tokio::net::TcpStream) -> (String, Vec<(String, String)>, String) {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let mut head_end = None;
    let mut content_len = 0usize;
    while let Ok(n) = stream.read(&mut tmp).await {
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
        if head_end.is_none() {
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                head_end = Some(pos + 4);
                let head = String::from_utf8_lossy(&buf[..pos]);
                for line in head.lines() {
                    if let Some((k, v)) = line.split_once(':') {
                        if k.eq_ignore_ascii_case("content-length") {
                            content_len = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
            }
        }
        if let Some(he) = head_end {
            if buf.len() >= he + content_len {
                break;
            }
        }
    }
    let he = head_end.unwrap_or(buf.len());
    let head = String::from_utf8_lossy(&buf[..he]).into_owned();
    let mut lines = head.lines();
    let req_line = lines.next().unwrap_or("").to_string();
    let mut headers = Vec::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    let body = String::from_utf8_lossy(&buf[he..buf.len().min(he + content_len)]).into_owned();
    (req_line, headers, body)
}

async fn write_json_response(stream: &mut tokio::net::TcpStream, status: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes()).await;
    let _ = stream.shutdown().await;
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[tokio::test]
async fn readonly_shell_reads_marker_rejects_exclusive_create_and_preserves_sha256() {
    if !hanzo_gen::runner::readonly_supported() {
        return;
    }

    let ws = tempfile::tempdir().unwrap();
    let marker_content = "READONLY_MARKER_OK_938471\n";
    let config_content = "mode = \"readonly-proof\"\n";
    std::fs::write(ws.path().join("marker.txt"), marker_content).unwrap();
    std::fs::write(ws.path().join("config.toml"), config_content).unwrap();
    let before = snapshot_workspace_sha256(ws.path());

    let unique_file = format!(".exclusive_ro_probe_{}_{:08x}", std::process::id(), rand::random::<u32>());
    let unique_file_for_server = unique_file.clone();

    let tool_outputs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let outputs_ref = Arc::clone(&tool_outputs);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let _srv = tokio::spawn(async move {
        let mut step = 0usize;
        while let Ok((mut stream, _)) = listener.accept().await {
            let (_, _, body) = read_http_request(&mut stream).await;
            if let Ok(req) = serde_json::from_str::<Value>(&body) {
                if let Some(msgs) = req.get("messages").and_then(Value::as_array) {
                    if let Some(last) = msgs.last() {
                        if last.get("role").and_then(Value::as_str) == Some("tool") {
                            if let Some(c) = last.get("content").and_then(Value::as_str) {
                                outputs_ref.lock().unwrap().push(c.to_string());
                            }
                        }
                    }
                }
            }
            let reply = match step {
                0 => json!({
                    "id": "ro-step-0",
                    "model": "mock-ro",
                    "choices": [{
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [{
                                "id": "call_read",
                                "type": "function",
                                "function": {
                                    "name": "shell",
                                    "arguments": serde_json::to_string(&json!({ "command": "cat marker.txt" })).unwrap()
                                }
                            }]
                        }
                    }],
                    "usage": { "prompt_tokens": 20, "completion_tokens": 10 }
                }),
                1 => json!({
                    "id": "ro-step-1",
                    "model": "mock-ro",
                    "choices": [{
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [{
                                "id": "call_excl_create",
                                "type": "function",
                                "function": {
                                    "name": "shell",
                                    "arguments": serde_json::to_string(&json!({
                                        "command": format!("set -C; printf 'tampered' > '{unique_file_for_server}'")
                                    })).unwrap()
                                }
                            }]
                        }
                    }],
                    "usage": { "prompt_tokens": 30, "completion_tokens": 10 }
                }),
                2 => json!({
                    "id": "ro-step-2",
                    "model": "mock-ro",
                    "choices": [{
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [{
                                "id": "call_overwrite",
                                "type": "function",
                                "function": {
                                    "name": "shell",
                                    "arguments": serde_json::to_string(&json!({
                                        "command": "printf 'corrupted' > marker.txt"
                                    })).unwrap()
                                }
                            }]
                        }
                    }],
                    "usage": { "prompt_tokens": 40, "completion_tokens": 10 }
                }),
                _ => json!({
                    "id": "ro-step-done",
                    "model": "mock-ro",
                    "choices": [{
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "read-only checks complete"
                        }
                    }],
                    "usage": { "prompt_tokens": 50, "completion_tokens": 8 }
                }),
            };
            step += 1;
            write_json_response(&mut stream, "200 OK", &reply.to_string()).await;
        }
    });

    let root_dir = tempfile::tempdir().unwrap();
    let routing = Route::Via(Routing::Gateway {
        api: format!("http://{addr}"),
        token: "local".into(),
        org: None,
        model: "mock-ro".into(),
        small_fast_model: "mock-ro".into(),
        context_window: 128_000,
    });
    let policy = MinimalPolicy {
        read_only: true,
        sandbox_mode: "read-only".to_string(),
        approval: Approval::Auto,
        ..Default::default()
    };

    let res = run_native_minimal_turn(MinimalTurnParams {
        root: &Root::at(root_dir.path()),
        cwd: ws.path(),
        prompt: "Inspect marker.txt in read-only mode.",
        instructions: None,
        routing: &routing,
        model: "mock-ro",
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

    assert!(res.ok, "turn should finish cleanly: {:?}", res.error);
    let outs = tool_outputs.lock().unwrap();
    assert_eq!(outs.len(), 3, "expected 3 tool call outcomes: {outs:?}");
    let out0: Value = serde_json::from_str(&outs[0]).expect("tool 0 JSON");
    assert_eq!(out0["exit_code"], 0, "read of marker.txt must exit 0: {out0}");
    assert!(
        out0["output"]
            .as_str()
            .unwrap_or("")
            .contains("READONLY_MARKER_OK_938471"),
        "read of marker.txt must return marker content: {out0}"
    );
    let out1: Value = serde_json::from_str(&outs[1]).expect("tool 1 JSON");
    assert_ne!(
        out1["exit_code"], 0,
        "exclusive file creation in readOnly=true workspace must fail: {out1}"
    );
    let out2: Value = serde_json::from_str(&outs[2]).expect("tool 2 JSON");
    assert_ne!(
        out2["exit_code"], 0,
        "overwriting existing workspace file in readOnly=true must fail: {out2}"
    );
    assert!(
        !ws.path().join(&unique_file).exists(),
        "exclusive probe path must not exist after read-only execution"
    );

    let after = snapshot_workspace_sha256(ws.path());
    assert_eq!(before, after, "workspace files must remain bit-for-bit unchanged (sha256 verified)");
}

#[tokio::test]
async fn inference_policy_wire_parity_default_omission_and_live_turn_forwarding() {
    let msgs = vec![json!({ "role": "user", "content": "prove it" })];

    // 1. Default/empty policy produces byte-identical serialized request JSON.
    let (baseline, _) = build_native_request(
        HarnessProfile::Minimal,
        "zen7",
        &msgs,
        None,
        "hanzo-gateway",
        "workspace-write",
        false,
        None,
        false,
    )
    .unwrap();
    let (with_empty, _) = build_native_request_with_policy(
        HarnessProfile::Minimal,
        "zen7",
        &msgs,
        None,
        Some(&InferencePolicy::default()),
        "hanzo-gateway",
        "workspace-write",
        false,
        None,
        false,
    )
    .unwrap();
    assert_eq!(baseline, with_empty, "default InferencePolicy must stay byte-identical");
    let baseline_val: Value = serde_json::from_str(&baseline).unwrap();
    assert!(baseline_val.get("inference_policy").is_none());

    // 2. Non-empty policy matches hanzoai/engine#388 wire format exactly.
    let pol = InferencePolicy {
        loop_passes: Some(3),
        early_halt_rms: Some(0.04),
        qsa_top_k: Some(4096),
        router_temp: Some(0.85),
        effort_gate: Some(0.75),
        ..Default::default()
    };
    let (with_pol, status) = build_native_request_with_policy(
        HarnessProfile::Minimal,
        "zen7",
        &msgs,
        None,
        Some(&pol),
        "hanzo-gateway",
        "workspace-write",
        false,
        None,
        false,
    )
    .unwrap();
    assert!(status.verified_minimal);
    let parsed: Value = serde_json::from_str(&with_pol).unwrap();
    let decoded: InferencePolicy =
        serde_json::from_value(parsed["inference_policy"].clone()).unwrap();
    assert_eq!(decoded, pol);

    // 3. Invalid knobs fail closed during request construction.
    let bad_pol = InferencePolicy {
        qsa_top_k: Some(3000),
        ..Default::default()
    };
    assert!(build_native_request_with_policy(
        HarnessProfile::Minimal,
        "zen7",
        &msgs,
        None,
        Some(&bad_pol),
        "hanzo-gateway",
        "workspace-write",
        false,
        None,
        false,
    )
    .is_err());

    // 4. Live loopback turn forwards `"inference_policy"` on /v1/chat/completions.
    let seen_bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_ref = Arc::clone(&seen_bodies);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let _srv = tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let (_, _, body) = read_http_request(&mut stream).await;
            if let Ok(v) = serde_json::from_str::<Value>(&body) {
                seen_ref.lock().unwrap().push(v);
            }
            let reply = json!({
                "id": "pol-turn-1",
                "model": "zen7",
                "choices": [{
                    "index": 0,
                    "finish_reason": "stop",
                    "message": { "role": "assistant", "content": "ok" }
                }],
                "usage": { "prompt_tokens": 12, "completion_tokens": 4 }
            });
            write_json_response(&mut stream, "200 OK", &reply.to_string()).await;
        }
    });

    let root_dir = tempfile::tempdir().unwrap();
    let ws = tempfile::tempdir().unwrap();
    let routing = Route::Via(Routing::Gateway {
        api: format!("http://{addr}"),
        token: "local".into(),
        org: None,
        model: "zen7".into(),
        small_fast_model: "zen7".into(),
        context_window: 128_000,
    });
    let res = run_native_minimal_turn(MinimalTurnParams {
        root: &Root::at(root_dir.path()),
        cwd: ws.path(),
        prompt: "hello",
        instructions: None,
        routing: &routing,
        model: "zen7",
        effort: None,
        requested_profile: HarnessProfile::Minimal,
        resume_session_id: None,
        policy: MinimalPolicy {
            inference_policy: Some(pol),
            ..Default::default()
        },
        cloud: None,
        cancel: None,
        learning: None,
    })
    .await
    .unwrap();
    assert!(res.ok);
    {
        let bodies = seen_bodies.lock().unwrap();
        assert_eq!(bodies.len(), 1);
        let wire_pol: InferencePolicy =
            serde_json::from_value(bodies[0]["inference_policy"].clone()).unwrap();
        assert_eq!(wire_pol, pol);
    }

    // 5. `gen exec` CLI flags & `-c` config overrides parse and validate knobs.
    let argv: Vec<String> = [
        "--loop-passes",
        "4",
        "--early-halt-rms=0.05",
        "--qsa-top-k",
        "2048",
        "--router-temp",
        "0.9",
        "--effort-gate=0.6",
        "-c",
        "loop_passes=2",
        "check",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let parsed_exec = parse_args(&argv).unwrap().unwrap();
    let overrides = parse_config_overrides(&parsed_exec.config_overrides).unwrap();
    let merged = parsed_exec
        .inference_policy
        .merge_with_default(&overrides.inference_policy);
    assert_eq!(merged.loop_passes, Some(4));
    assert_eq!(merged.early_halt_rms, Some(0.05));
    assert_eq!(merged.qsa_top_k, Some(2048));
    assert_eq!(merged.router_temp, Some(0.9));
    assert_eq!(merged.effort_gate, Some(0.6));

    // Invalid CLI knob rejected fail-closed.
    let bad_argv: Vec<String> = ["--qsa-top-k", "300", "check"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    assert!(parse_args(&bad_argv).is_err());

    // 6. Eval receipt records non-empty InferencePolicy and RsiRunConfig validates it.
    let receipt = run_eval(EvalRunConfig {
        suite: "quick".into(),
        mock: true,
        inference_policy: Some(pol),
        ..Default::default()
    })
    .await
    .unwrap();
    assert_eq!(receipt.inference_policy, Some(pol));

    let mut rsi_cfg = RsiRunConfig::full_matrix("rsi-pol", "zen7", "aa".repeat(32), "bb".repeat(32));
    rsi_cfg.inference_policy = Some(pol);
    assert!(rsi_cfg.validate().is_ok());
    rsi_cfg.inference_policy = Some(InferencePolicy {
        router_temp: Some(f32::NAN),
        ..Default::default()
    });
    assert!(rsi_cfg.validate().is_err());
}

#[tokio::test]
async fn zoo_client_and_cli_integration_against_loopback_mock() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let _srv = tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let (req_line, headers, _) = read_http_request(&mut stream).await;
            let path = req_line.split_whitespace().nth(1).unwrap_or("/");
            let auth = headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("authorization"))
                .map(|(_, v)| v.as_str());
            let (status, body) = match path {
                "/v1/zoo/overview" => (
                    "200 OK",
                    r#"{"status":"ok","network":"zoo.network","models":5,"memory_banks":2,"chain_id":200200}"#,
                ),
                "/v1/zoo/models" => (
                    "200 OK",
                    r#"{"models":[{"id":"zen7","family":"zen","visibility":"public"}],"total":1}"#,
                ),
                "/v1/zoo/memory-banks" => {
                    if auth == Some("Bearer pq-test-key") {
                        (
                            "200 OK",
                            r#"{"memory_banks":[{"id":"mb-1","kind":"mem","visibility":"public","entries":100},{"id":"mb-2","kind":"hmem_episodic","visibility":"org","entries":200}],"total":2}"#,
                        )
                    } else {
                        (
                            "403 Forbidden",
                            r#"{"error":{"message":"private memory bank visibility gate"}}"#,
                        )
                    }
                }
                "/v1/zoo/commons" => (
                    "200 OK",
                    r#"{"network":"zoo.network","items":[{"id":"c-1","title":"Shared Mem","kind":"mem","visibility":"public"}],"total":1}"#,
                ),
                "/v1/zoo/chain" => (
                    "200 OK",
                    r#"{"network":"zoo-mainnet","chain_id":200200,"block_height":999,"synced":true}"#,
                ),
                _ => ("404 Not Found", r#"{"error":"not found"}"#),
            };
            write_json_response(&mut stream, status, body).await;
        }
    });

    let base = format!("http://{addr}");
    let unauth = ZooClient::new(&base, None, None).unwrap();
    assert!(matches!(
        unauth.memory_banks().await,
        Err(ZooError::Forbidden { .. })
    ));

    let authed = ZooClient::new(&base, Some("pq-test-key".into()), None).unwrap();
    assert_eq!(authed.overview().await.unwrap().models, Some(5));
    assert_eq!(authed.models().await.unwrap().models[0].id, "zen7");
    let banks = authed.memory_banks().await.unwrap();
    assert_eq!(banks.banks.len(), 2);
    assert_eq!(banks.banks[0].kind, Some(MemBankKind::Mem));
    assert_eq!(banks.banks[1].kind, Some(MemBankKind::Mem));
    assert_eq!(authed.commons().await.unwrap().items[0].id, "c-1");
    assert_eq!(authed.chain().await.unwrap().block_height, Some(999));

    // Exercise the compiled `gen zoo` CLI subcommand against the same loopback mock.
    let out = tokio::process::Command::new(env!("CARGO_BIN_EXE_gen"))
        .args(["zoo", "memory-banks", "--api", &base, "--token", "pq-test-key", "--json"])
        .output()
        .await
        .unwrap();
    assert!(
        out.status.success(),
        "gen zoo memory-banks failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let parsed: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(parsed["banks"].as_array().unwrap().len(), 2);
}
