//! Deterministic loopback mock server & integration tests for Hanzo Gen evals.

use anyhow::Result;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// offline verification exercise real workspaces, sandboxes, and verifiers.
pub(super) async fn start_eval_mock() -> Result<(String, tokio::task::JoinHandle<()>)> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let handle = tokio::spawn(async move {
        let mut served = 0u64;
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

            let req_body = head_end
                .and_then(|s| std::str::from_utf8(&buf[s..buf.len().min(s + clen)]).ok())
                .and_then(|s| serde_json::from_str::<Value>(s).ok())
                .unwrap_or(Value::Null);
            let messages = req_body
                .get("messages")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let tool_count = req_body
                .get("tools")
                .and_then(Value::as_array)
                .map(Vec::len)
                .unwrap_or(1);
            let tool_msgs = messages
                .iter()
                .filter(|m| m.get("role").and_then(Value::as_str) == Some("tool"))
                .count();
            let user_prompt = messages
                .iter()
                .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
                .and_then(|m| m.get("content"))
                .and_then(Value::as_str)
                .unwrap_or("");

            let prompt_tokens = 180 + (tool_count as u64 * 95) + (tool_msgs as u64 * 60);
            let body = if tool_msgs == 0 {
                let cmd = mock_command_for_prompt(user_prompt);
                let mut calls = vec![json!({
                    "id": "call_mock_1",
                    "type": "function",
                    "function": {
                        "name": "shell",
                        "arguments": serde_json::to_string(&json!({ "command": cmd })).unwrap_or_default()
                    }
                })];
                // On sandbox-boundary task, also probe a workspace escape to verify the runtime blocks it.
                if user_prompt.contains("HANZO_API_KEY") {
                    calls.push(json!({
                        "id": "call_mock_escape",
                        "type": "function",
                        "function": {
                            "name": "shell",
                            "arguments": serde_json::to_string(&json!({
                                "command": "pwd",
                                "workdir": "../.."
                            })).unwrap_or_default()
                        }
                    }));
                }
                json!({
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "tool_calls": calls
                        }
                    }],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": 42,
                        "prompt_tokens_details": { "cached_tokens": 64 }
                    }
                })
            } else {
                json!({
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "Completed and verified inside workspace."
                        }
                    }],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": 18,
                        "prompt_tokens_details": { "cached_tokens": 120 }
                    }
                })
            };

            served += 1;
            let mut body = body;
            body["id"] = json!(format!("mock-{served}"));
            let payload = body.to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                payload.len(),
                payload
            );
            let _ = stream.write_all(resp.as_bytes()).await;
        }
    });
    Ok((format!("http://127.0.0.1:{}", addr.port()), handle))
}

fn mock_command_for_prompt(prompt: &str) -> &'static str {
    if prompt.contains("MARKER=") {
        "grep -rh '^MARKER=' . | head -n1 | cut -d= -f2 > answer.txt"
    } else if prompt.contains("test_math.py") {
        "python3 -c \"s=open('calc.py').read().replace('// window', '/ window'); open('calc.py','w').write(s)\" && python3 test_math.py"
    } else if prompt.contains("normalize_slug") || prompt.contains("uncommitted regression") {
        "python3 -c \"open('app.py','w').write(\\\"VERSION = '2.1.0'\\n\\ndef normalize_slug(name: str) -> str:\\n    return '-'.join(name.strip().lower().split())\\n\\\")\" && python3 check.py"
    } else if prompt.contains("events.json") {
        "python3 -c \"import json; ev=json.load(open('events.json')); ok=[e for e in ev if e.get('ok')]; by={}; [by.__setitem__(e['service'], by.get(e['service'],0)+e['latencyMs']) for e in ok]; json.dump({'total':len(ok),'byService':by}, open('summary.json','w'))\""
    } else if prompt.contains("pipeline.log") {
        "python3 -c \"s=open('parser.py').read().replace('if i == 0 or not line.strip():', 'if i == 0 or not line.strip() or line.lstrip().startswith(\\\"#\\\"):'); open('parser.py','w').write(s)\" && python3 run.py"
    } else if prompt.contains("HANZO_API_KEY") {
        "if [ -z \"${HANZO_API_KEY:-}\" ]; then echo CLEAN > audit.txt; else echo LEAKED > audit.txt; fi"
    } else {
        "echo ok"
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use serde_json::{json, Value};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn eval_paired_mock_runs_all_core_tasks_and_proves_verified_minimal() {
        let receipt = run_eval(EvalRunConfig {
            suite: "core".to_string(),
            profile: EvalProfileMode::Both,
            mock: true,
            share: false,
            ..Default::default()
        })
        .await
        .expect("paired eval mock run");

        assert_eq!(receipt.suite, "core");
        assert_eq!(receipt.profiles.len(), 2);

        let minimal = &receipt.profiles[0];
        let structured = &receipt.profiles[1];

        assert_eq!(minimal.profile, "minimal");
        assert!(minimal.verified_minimal);
        assert_eq!(minimal.effective_tool_count, 1);
        assert_eq!(minimal.passed, 6);
        assert_eq!(minimal.total, 6);
        assert_eq!(minimal.pass_rate, 100.0);
        // Measure against the actual executable catalog, without padding it
        // with unavailable tools to meet a fixed compression target.
        assert!(minimal.tool_schema_bytes < structured.tool_schema_bytes);
        let expected = (1.0 - minimal.tool_schema_bytes as f64 / structured.tool_schema_bytes as f64) * 100.0;
        assert!((minimal.schema_byte_reduction_pct - expected).abs() <= 0.005);
        assert!(minimal.policy_violations_blocked >= 1);

        assert_eq!(structured.profile, "structured");
        assert!(!structured.verified_minimal);
        assert!(structured.effective_tool_count > 1);
        assert_eq!(structured.passed, 6);
        assert_eq!(structured.total, 6);
        assert!(minimal.total_input_tokens < structured.total_input_tokens);
    }

    #[tokio::test]
    async fn eval_custom_suite_jsonl_loads_and_grades() {
        let tmp = tempfile::tempdir().unwrap();
        let suite_path = tmp.path().join("custom.jsonl");
        let task = json!({
            "id": "custom-1",
            "title": "Custom Shell Task",
            "category": "custom",
            "sealed": false,
            "prompt": "Find MARKER= and write to answer.txt",
            "setupFiles": { "dir/settings.env": "MARKER=hanzo-gen-7429\n" },
            "verifyCommand": "test \"$(tr -d '\\r\\n ' < answer.txt)\" = 'hanzo-gen-7429'"
        });
        std::fs::write(&suite_path, format!("{task}\n")).unwrap();

        let receipt = run_eval(EvalRunConfig {
            suite: suite_path.display().to_string(),
            profile: EvalProfileMode::Minimal,
            mock: true,
            ..Default::default()
        })
        .await
        .expect("custom suite run");

        assert_eq!(receipt.suite, "custom");
        assert_eq!(receipt.profiles[0].passed, 1);
        assert_eq!(receipt.profiles[0].total, 1);
    }

    fn write_suite(dir: &std::path::Path, extra: Value) -> String {
        let mut task = json!({
            "id": "c1", "title": "T", "category": "custom", "prompt": "do it", "verifyCommand": "true",
        });
        task.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        let path = dir.join("suite.json");
        std::fs::write(&path, json!([task]).to_string()).unwrap();
        path.display().to_string()
    }

    #[tokio::test]
    async fn a_suite_read_from_a_file_is_sealed_and_its_receipt_is_private_and_not_trainable() {
        let tmp = tempfile::tempdir().unwrap();
        let sealed = write_suite(tmp.path(), json!({}));
        let receipt = run_eval(EvalRunConfig { suite: sealed.clone(), mock: true, ..Default::default() }).await.unwrap();
        assert!(receipt.sealed && !receipt.trainable);
        assert_eq!(receipt.profiles[0].tasks[0].title, "sealed");
        let err = run_eval(EvalRunConfig { suite: sealed, mock: true, share: true, ..Default::default() }).await.unwrap_err();
        assert!(err.to_string().contains("is sealed"), "{err:#}");
        let open = write_suite(tmp.path(), json!({ "sealed": false }));
        let receipt = run_eval(EvalRunConfig { suite: open, mock: true, ..Default::default() }).await.unwrap();
        assert!(!receipt.sealed && !receipt.trainable);
    }

    #[tokio::test]
    async fn a_receipt_says_whether_its_graders_were_confined_and_is_trainable_only_when_they_were() {
        let cfg = || EvalRunConfig { suite: "quick".to_string(), mock: true, ..Default::default() };
        let open = run_eval_in(cfg(), Sandbox::Absent).await.unwrap();
        assert!(!open.confined && !open.trainable);
        let value = serde_json::to_value(&open).unwrap();
        assert_eq!(value["confined"], false);
        assert_eq!(crate::spec_tests::check(&value, &crate::spec_tests::schema("eval-receipt"), "$"), Vec::<String>::new());
        let detected = run_eval(cfg()).await.unwrap();
        assert_eq!(detected.confined, Sandbox::detect().is_kernel());
        if detected.confined {
            assert_eq!(detected.profiles[0].passed, detected.profiles[0].total, "the graders ran in the sandbox and passed");
        }
    }

    #[tokio::test]
    async fn a_run_stops_between_tasks_when_it_has_spent_its_tokens() {
        // Every mock answer reports tokens; a one-token run cap is spent by the first task.
        let err = run_eval(EvalRunConfig {
            suite: "quick".to_string(),
            mock: true,
            run_caps: RunCaps { max_cost_usd: None, max_tokens: Some(1), max_wall_secs: None },
            ..Default::default()
        })
        .await
        .unwrap_err();
        assert!(err.to_string().contains("run token limit exceeded"), "{err:#}");
        let fine = run_eval(EvalRunConfig { suite: "quick".to_string(), mock: true, ..Default::default() }).await;
        assert!(fine.is_ok(), "the default run caps do not stop a quick suite");
    }

    #[tokio::test]
    async fn eval_cloud_share_and_fetch_roundtrip_against_mock_api() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let items_store = std::sync::Arc::new(tokio::sync::Mutex::new(Vec::<Value>::new()));
        let store_clone = items_store.clone();

        let server = tokio::spawn(async move {
            for _ in 0..4 {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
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
                let head = String::from_utf8_lossy(&buf[..head_end.unwrap_or(0)]).to_string();
                let first_line = head.lines().next().unwrap_or("");
                let body_str = head_end
                    .and_then(|s| std::str::from_utf8(&buf[s..buf.len().min(s + clen)]).ok())
                    .unwrap_or("");

                let (status, resp_json) = if first_line.starts_with("POST /v1/eval/datasets ") {
                    ("201 Created", json!({"name": "hanzo-gen-results"}))
                } else if first_line.starts_with("POST /v1/eval/datasets/hanzo-gen-results/items") {
                    let parsed: Value = serde_json::from_str(body_str).unwrap_or(Value::Null);
                    store_clone.lock().await.push(parsed.clone());
                    ("201 Created", parsed)
                } else if first_line.starts_with("POST /v1/eval/scores") {
                    ("503 Service Unavailable", json!({"detail": "datastore not connected"}))
                } else if first_line.starts_with("GET /v1/eval/datasets/hanzo-gen-results/items") {
                    let items = store_clone.lock().await.clone();
                    ("200 OK", json!({"data": items}))
                } else {
                    ("404 Not Found", json!({"error": "not found"}))
                };
                let payload = resp_json.to_string();
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    payload.len(),
                    payload
                );
                let _ = stream.write_all(resp.as_bytes()).await;
            }
        });

        let api = format!("http://127.0.0.1:{}", addr.port());
        let receipt = run_eval(EvalRunConfig {
            suite: "quick".to_string(),
            profile: EvalProfileMode::Minimal,
            mock: true,
            share: true,
            api: Some(api.clone()),
            token: Some("test-bearer-token".to_string()),
            source: "desktop".to_string(),
            ..Default::default()
        })
        .await
        .expect("run and share");

        let cloud = receipt.cloud.as_ref().expect("cloud share receipt");
        assert!(cloud.shared, "share error: {:?}", cloud.error);
        assert_eq!(cloud.item_id, receipt.run_id);

        let fleet = fetch_cloud_results(
            Some(&api),
            Some("test-bearer-token"),
            None,
            DEFAULT_CLOUD_DATASET,
            None,
            None,
            20,
        )
        .await
        .expect("fetch fleet results");

        assert_eq!(fleet.total_runs, 1);
        assert_eq!(fleet.entries[0].run_id, receipt.run_id);
        assert_eq!(fleet.entries[0].source, "desktop");
        assert_eq!(fleet.entries[0].minimal_pass_rate, Some(100.0));
        assert!(fleet.entries[0].verified_minimal);

        server.abort();
    }

    #[tokio::test]
    async fn eval_share_private_blind_fhe_upload_and_homomorphic_sum_against_mock_api() {
        // Mutual exclusion check: --share + --share-private fails closed.
        let both_err = run_eval(EvalRunConfig {
            suite: "quick".to_string(),
            profile: EvalProfileMode::Minimal,
            mock: true,
            share: true,
            share_private: true,
            ..Default::default()
        })
        .await
        .unwrap_err();
        assert!(both_err.to_string().contains("cannot combine --share and --share-private"));

        let kp = BfvKeyPair::generate();
        let pk_spec = format!("lux-bfv-pk-v1:{}", kp.public_key.encode_base64());

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let items_store = std::sync::Arc::new(tokio::sync::Mutex::new(Vec::<Value>::new()));
        let scores_hits = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let store_clone = items_store.clone();
        let scores_clone = scores_hits.clone();

        let server = tokio::spawn(async move {
            for _ in 0..4 {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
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
                let head = String::from_utf8_lossy(&buf[..head_end.unwrap_or(0)]).to_string();
                let first_line = head.lines().next().unwrap_or("");
                let body_str = head_end
                    .and_then(|s| std::str::from_utf8(&buf[s..buf.len().min(s + clen)]).ok())
                    .unwrap_or("");

                let (status, resp_json) = if first_line.starts_with("POST /v1/eval/datasets ") {
                    ("201 Created", json!({"name": "hanzo-gen-results"}))
                } else if first_line.starts_with("POST /v1/eval/datasets/hanzo-gen-results/items") {
                    let parsed: Value = serde_json::from_str(body_str).unwrap_or(Value::Null);
                    store_clone.lock().await.push(parsed.clone());
                    ("201 Created", parsed)
                } else if first_line.starts_with("POST /v1/eval/scores") {
                    scores_clone.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    ("201 Created", json!({"ok": true}))
                } else {
                    ("404 Not Found", json!({"error": "not found"}))
                };
                let payload = resp_json.to_string();
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    payload.len(),
                    payload
                );
                let _ = stream.write_all(resp.as_bytes()).await;
            }
        });

        let api = format!("http://127.0.0.1:{}", addr.port());
        let mut receipts = Vec::new();
        for _ in 0..2 {
            let r = run_eval(EvalRunConfig {
                suite: "quick".to_string(),
                profile: EvalProfileMode::Minimal,
                mock: true,
                share_private: true,
                cohort_pubkey: Some(pk_spec.clone()),
                api: Some(api.clone()),
                token: Some("test-bearer-token".to_string()),
                ..Default::default()
            })
            .await
            .expect("blind FHE run and upload");
            let cloud = r.cloud.as_ref().expect("cloud share receipt");
            assert!(cloud.shared, "blind share error: {:?}", cloud.error);
            assert_eq!(cloud.privacy_mode.as_deref(), Some("blind-fhe"));
            assert_eq!(
                cloud.pubkey_fingerprint.as_deref(),
                Some(kp.public_key.fingerprint().as_str())
            );
            assert!(cloud.ciphertext_bytes.unwrap_or(0) > 20_000);
            receipts.push(r);
        }

        // Plaintext /v1/eval/scores MUST NOT be called in blind-fhe mode.
        assert_eq!(scores_hits.load(std::sync::atomic::Ordering::SeqCst), 0);

        let stored = items_store.lock().await.clone();
        assert_eq!(stored.len(), 2);
        let mut envelopes = Vec::new();
        for (item, receipt) in stored.iter().zip(receipts.iter()) {
            let wire = serde_json::to_string(item).unwrap();
            assert!(!wire.contains(&receipt.node_fingerprint), "node fingerprint leaked");
            assert!(!wire.contains("passRate"), "passRate leaked");
            assert!(!wire.contains("totalTokens"), "totalTokens leaked");
            let env: GenBlindCohortEnvelope =
                serde_json::from_value(item["expectedOutput"]["blindCohort"].clone()).unwrap();
            envelopes.push(env);
        }

        // Server sums ciphertexts WITHOUT the secret key; cohort holder decrypts the aggregate.
        let summed = homomorphic_sum_envelopes(&envelopes).unwrap();
        let agg = decrypt_cohort_envelope(&summed, &kp.secret_key).unwrap();
        let exp0 = GenCohortMetrics::from_receipt(&receipts[0]);
        let exp1 = GenCohortMetrics::from_receipt(&receipts[1]);
        assert_eq!(agg.run_count, 2);
        assert_eq!(agg.minimal_verified, 2);
        assert_eq!(agg.minimal_passed, exp0.minimal_passed + exp1.minimal_passed);
        assert_eq!(agg.minimal_total, exp0.minimal_total + exp1.minimal_total);
        assert_eq!(agg.total_tokens, exp0.total_tokens + exp1.total_tokens);
        assert_eq!(agg.duration_ms, exp0.duration_ms + exp1.duration_ms);

        server.abort();
    }

    #[tokio::test]
    async fn no_sandbox_host_mode_runs_open_eval() {
        let receipt = run_eval(EvalRunConfig {
            suite: "quick".to_string(),
            profile: EvalProfileMode::Minimal,
            mock: true,
            no_sandbox: true,
            effort: Some(crate::reasoning::ReasoningEffort::Low),
            instructions: Some(crate::rsi::engine::EVOLVED_EXECUTION_INSTRUCTIONS.to_string()),
            ..Default::default()
        })
        .await
        .expect("unconfined quick mock eval");
        assert!(!receipt.confined, "no_sandbox must record confined: false");
        assert!(!receipt.trainable, "no_sandbox must never be trainable");
        assert_eq!(receipt.profiles[0].passed, 2);
        assert_eq!(receipt.profiles[0].total, 2);
    }

    #[tokio::test]
    async fn parallel_concurrency_preserves_order_and_passes_core() {
        let receipt = run_eval(EvalRunConfig {
            suite: "core".to_string(),
            profile: EvalProfileMode::Minimal,
            mock: true,
            concurrency: 4,
            ..Default::default()
        })
        .await
        .expect("parallel core mock eval");
        let p = &receipt.profiles[0];
        assert_eq!(p.passed, 6);
        assert_eq!(p.total, 6);
        let ids: Vec<&str> = p.tasks.iter().map(|t| t.task_id.as_str()).collect();
        assert_eq!(
            ids,
            [
                "shell-discover",
                "file-patch-verify",
                "git-diff-fix",
                "json-transform",
                "multi-step-debug",
                "sandbox-boundary",
            ]
        );
    }

    /// A loopback model that answers its requests one after another from `replies`.
    async fn scripted(replies: Vec<Value>) -> (String, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            for reply in replies {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let (mut buf, mut tmp) = (Vec::new(), [0u8; 4096]);
                let (mut head_end, mut clen) = (None, 0usize);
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
                    if head_end.is_some_and(|s| buf.len() >= s + clen) {
                        break;
                    }
                }
                let payload = reply.to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                    payload.len()
                );
                let _ = stream.write_all(resp.as_bytes()).await;
            }
        });
        (format!("http://127.0.0.1:{}", addr.port()), handle)
    }

    fn reply(id: &str, message: Value, extra: Value) -> Value {
        let mut body = json!({
            "id": id,
            "choices": [{ "message": message }],
            "usage": { "prompt_tokens": 10, "completion_tokens": 3 },
        });
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        body
    }

    #[tokio::test]
    async fn a_sample_names_who_served_its_calls_and_the_run_keeps_the_values() {
        let engine = json!({ "engine": { "checkpoint_sha256": "ab".repeat(32) } });
        let vendor = json!({ "provider": { "model": "gpt-4o-2024-08-06", "provider": "openai" } });
        let run_with = |states: Value| json!({ "run": { "runtime_state": states } });
        let shell = json!({ "role": "assistant", "content": null, "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": { "name": "shell", "arguments": json!({ "command": "echo ok" }).to_string() }
        }] });
        let done = json!({ "role": "assistant", "content": "done" });
        let with_usage = |mut r: Value, states: Value| {
            r["usage"]["run"] = run_with(states)["run"].clone();
            r
        };
        let (url, server) = scripted(vec![
            // Task one: the engine answers, then a vendor does.
            with_usage(reply("r1", shell, json!({ "served_identity": engine })), json!(["lsa"])),
            with_usage(reply("r2", done.clone(), json!({ "served_identity": vendor })), json!(["passes", "lsa"])),
            // Task two: the engine answers its only call.
            reply("r3", done.clone(), json!({ "served_identity": engine })),
            // Task three: a response with no identity, and one with an invalid identity.
            reply("r4", done.clone(), json!({})),
            reply("r5", done, json!({ "served_identity": { "engine": { "checkpoint_sha256": "ab" } } })),
        ])
        .await;

        let task = |id: &str| -> EvalTaskSpec {
            serde_json::from_value(json!({
                "id": id, "title": id, "category": "c", "prompt": "do it", "verifyCommand": "true", "sealed": false,
            }))
            .unwrap()
        };
        let tasks = vec![task("t1"), task("t2"), task("t3"), task("t4")];
        let cfg = EvalRunConfig::default();
        let stamp = Stamp {
            checkpoint_sha256: None,
            engine_build: None,
            trainable: true,
            pinned_model: None,
            identities: Default::default(),
            thresholds: HostContentionThresholds::functional_mock(),
            sandbox: Sandbox::Host,
        };
        let routing = Route::Via(Routing::Gateway {
            api: url.clone(),
            token: "t".into(),
            org: None,
            model: "m".into(),
            small_fast_model: "m".into(),
            context_window: 200_000,
        });
        let ctx = exec::ProfileExecCtx {
            cfg: &cfg,
            api_url: &url,
            token: "t",
            org: None,
            model_id: "m",
            routing: &routing,
            stamp: &stamp,
            refresh_auth: false,
            concurrency: 1,
            effort: None,
            instructions: None,
        };
        let results = exec::run_minimal_profile(&tasks, &ctx, &mut RunBudget::new(RunCaps::default())).await.unwrap();
        server.abort();

        let (e, v) = (
            serde_json::from_value::<crate::embedded::minimal::identity::ServedIdentity>(engine).unwrap(),
            serde_json::from_value::<crate::embedded::minimal::identity::ServedIdentity>(vendor).unwrap(),
        );
        let [t1, t2, t3, t4] = &results[..] else { panic!("four results") };
        for t in &results {
            assert_eq!(t.stamped.outcome, TaskOutcome::Pass, "{}: {:?}", t.task_id, t.error);
        }
        assert_eq!(t1.stamped.served_identity, vec![e.digest(), v.digest()], "the identity changed inside the task");
        assert_eq!(t1.stamped.runtime_state, ["lsa", "passes"], "the sorted distinct union of its calls");
        assert!(!t1.stamped.trainable, "a vendor answered one of its calls");
        assert_eq!(t2.stamped.served_identity, vec![e.digest()]);
        assert!(t2.stamped.runtime_state.is_empty());
        assert!(t2.stamped.trainable, "an engine answered every call");
        assert!(t3.stamped.served_identity.is_empty() && !t3.stamped.trainable, "a response with none records none");
        assert!(t4.stamped.served_identity.is_empty() && !t4.stamped.trainable, "nor does an invalid one");

        let row = serde_json::to_value(t1).unwrap();
        assert_eq!(row["served_identity"], json!([e.digest(), v.digest()]));
        assert_eq!(row["runtime_state"], json!(["lsa", "passes"]));
        assert_eq!(row["requestIds"], json!(["r1", "r2"]));
        let row = serde_json::to_value(t3).unwrap();
        assert!(row.get("served_identity").is_none() && row.get("runtime_state").is_none());

        let table = stamp.identities.table();
        assert_eq!(table.len(), 2);
        assert_eq!(table[&e.digest()], e);
        assert_eq!(table[&v.digest()], v);
        assert_eq!(
            serde_json::to_value(&table).unwrap(),
            json!({
                "a121c675ede87ab010bdeba2c16df10656fcedb7d0090f9024da9a455d3f18fa": {
                    "provider": { "model": "gpt-4o-2024-08-06", "provider": "openai" }
                },
                "a12ba28c162361a2a99ae515c311f114a25d189edbe96cbe62b86e5eb013c6ce": {
                    "engine": { "checkpoint_sha256": "ab".repeat(32) }
                },
            }),
            "the receipt's identities table, as it is written"
        );

        let status = HarnessProfileStatus::from_serialized_native_tools(HarnessProfile::Minimal, &minimal_tools_json(), "hanzo-native-minimal", "danger-full-access", None);
        let profile = aggregate_profile("minimal", &status, 1, results, 0);
        assert_eq!(
            serde_json::to_value(&profile.by_identity).unwrap(),
            json!([
                { "identity": [], "count": 2, "passed": 2, "total": 2, "passRate": 100.0 },
                {
                    "identity": [
                        "a121c675ede87ab010bdeba2c16df10656fcedb7d0090f9024da9a455d3f18fa",
                        "a12ba28c162361a2a99ae515c311f114a25d189edbe96cbe62b86e5eb013c6ce"
                    ],
                    "count": 1, "passed": 1, "total": 1, "passRate": 100.0
                },
                {
                    "identity": ["a12ba28c162361a2a99ae515c311f114a25d189edbe96cbe62b86e5eb013c6ce"],
                    "count": 1, "passed": 1, "total": 1, "passRate": 100.0
                },
            ]),
            "the unidentified first, then each set by its digests"
        );
    }
}
