//! Comprehensive unit & loopback-mock integration tests for `gen eval run --manifest`.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use hanzo_rsi::boundary::sha256_bytes;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use crate::wedges::HmemMode;

use super::cli::{has_manifest_flag, parse_args};
use super::{
    decide_calibrated_answer, evaluate, grade_item, pair_with_baseline_value, run_manifest,
    verify_receipt_sha256, wilson_95, AbstentionPolicy, DatasetItem, EngineHandle, EvalPolicy,
    GraderKind, ItemVerdict, SampledReply, SuiteManifest, MANIFEST_RECEIPT_SCHEMA,
};

const CKPT_SHA: &str = "7cc6be2eefdb7c97a1e9ecf474979dad81c4e154637e065bff5a9308d650153c";
const OTHER_SHA: &str = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
const TOK_SHA: &str = "a1b2c3d4e5f60718293a4b5c6d7e8f9011223344556677889900aabbccddeeff";
const CTRL_SHA: &str = "11223344556677889900aabbccddeeff11223344556677889900aabbccddeeff";

#[derive(Clone)]
struct MockReply {
    status: u16,
    content: String,
    model: String,
    request_id: String,
    delay_ms: u64,
    logprobs: Option<Value>,
}

impl MockReply {
    fn ok(content: &str, request_id: &str) -> Self {
        Self {
            status: 200,
            content: content.to_string(),
            model: "zen7-35b-a3b".to_string(),
            request_id: request_id.to_string(),
            delay_ms: 0,
            logprobs: None,
        }
    }

    fn with_logprob(mut self, p1: f64, p2: f64) -> Self {
        self.logprobs = Some(json!({
            "content": [{
                "token": "ans",
                "logprob": p1.ln(),
                "top_logprobs": [
                    { "token": "ans", "logprob": p1.ln() },
                    { "token": "alt", "logprob": p2.ln() }
                ]
            }]
        }));
        self
    }

    fn slow(mut self, delay_ms: u64) -> Self {
        self.delay_ms = delay_ms;
        self
    }

    fn err(status: u16) -> Self {
        Self {
            status,
            content: String::new(),
            model: "zen7-35b-a3b".to_string(),
            request_id: String::new(),
            delay_ms: 0,
            logprobs: None,
        }
    }
}

async fn start_mock_engine(
    identity_shas: Vec<String>,
    served_model: &str,
    replies: Vec<MockReply>,
) -> (String, Arc<Mutex<Vec<Value>>>, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let seen = Arc::new(Mutex::new(Vec::<Value>::new()));
    let seen_bg = Arc::clone(&seen);
    let id_shas = Arc::new(Mutex::new(identity_shas));
    let id_cursor = Arc::new(Mutex::new(0usize));
    let replies = Arc::new(Mutex::new(replies));
    let rep_cursor = Arc::new(Mutex::new(0usize));
    let served_model = served_model.to_string();

    let handle = tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let seen_bg = Arc::clone(&seen_bg);
            let id_shas = Arc::clone(&id_shas);
            let id_cursor = Arc::clone(&id_cursor);
            let replies = Arc::clone(&replies);
            let rep_cursor = Arc::clone(&rep_cursor);
            let served_model = served_model.clone();
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut header_end = None;
                let mut content_len = 0usize;
                loop {
                    let Ok(n) = stream.read(&mut tmp).await else {
                        return;
                    };
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = Some(pos + 4);
                            let headers = String::from_utf8_lossy(&buf[..pos]);
                            for line in headers.lines() {
                                if let Some((k, v)) = line.split_once(':') {
                                    if k.trim().eq_ignore_ascii_case("content-length") {
                                        content_len = v.trim().parse().unwrap_or(0);
                                    }
                                }
                            }
                        }
                    }
                    if let Some(he) = header_end {
                        if buf.len() >= he + content_len {
                            break;
                        }
                    }
                }
                let head_str = String::from_utf8_lossy(&buf[..header_end.unwrap_or(buf.len())]);
                let path = head_str
                    .lines()
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .unwrap_or("/");
                let body_bytes = header_end.map(|he| &buf[he..]).unwrap_or(&[]);

                let (status, resp_body) = if path.starts_with("/v1/learning/identity") {
                    let sha = {
                        let list = id_shas.lock().unwrap();
                        let mut c = id_cursor.lock().unwrap();
                        let idx = (*c).min(list.len().saturating_sub(1));
                        *c += 1;
                        list[idx].clone()
                    };
                    (
                        200u16,
                        json!({
                            "model_id": served_model,
                            "loaded_models": [served_model],
                            "base_model_sha256": sha,
                            "tokenizer_sha256": TOK_SHA,
                            "engine_version": "1.7.121",
                            "git_rev": "2b03ce694",
                            "active_projects": []
                        })
                        .to_string(),
                    )
                } else if path.starts_with("/v1/chat/completions") {
                    if let Ok(req_json) = serde_json::from_slice::<Value>(body_bytes) {
                        seen_bg.lock().unwrap().push(req_json);
                    }
                    let reply = {
                        let list = replies.lock().unwrap();
                        let mut c = rep_cursor.lock().unwrap();
                        let idx = *c;
                        *c += 1;
                        list.get(idx).cloned().unwrap_or_else(|| {
                            MockReply::ok("UNKNOWN", &format!("req-default-{idx}"))
                        })
                    };
                    if reply.delay_ms > 0 {
                        tokio::time::sleep(Duration::from_millis(reply.delay_ms)).await;
                    }
                    if reply.status != 200 {
                        (
                            reply.status,
                            json!({"error": {"message": "injected infra failure"}}).to_string(),
                        )
                    } else {
                        let mut choice = json!({
                            "index": 0,
                            "message": { "role": "assistant", "content": reply.content },
                            "finish_reason": "stop"
                        });
                        if let Some(lp) = reply.logprobs {
                            choice["logprobs"] = lp;
                        }
                        (
                            200u16,
                            json!({
                                "id": reply.request_id,
                                "model": reply.model,
                                "choices": [choice],
                                "usage": { "prompt_tokens": 20, "completion_tokens": 8 },
                                "timings": {
                                    "ttft_ms": 11.0,
                                    "predicted_per_token_ms": 3.5,
                                    "run": { "session_memory": { "updates": 2, "reads": 1 } }
                                }
                            })
                            .to_string(),
                        )
                    }
                } else {
                    (404u16, json!({"error": "not found"}).to_string())
                };

                let status_text = if status == 200 { "OK" } else { "ERROR" };
                let http_resp = format!(
                    "HTTP/1.1 {status} {status_text}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                    resp_body.len()
                );
                let _ = stream.write_all(http_resp.as_bytes()).await;
            });
        }
    });

    (format!("http://{addr}"), seen, handle)
}

fn base_policy(engine_url: &str) -> EvalPolicy {
    EvalPolicy {
        engine_url: engine_url.to_string(),
        expected_checkpoint_sha256: CKPT_SHA.to_string(),
        model: None,
        hmem_mode: HmemMode::Off,
        controller_sha256: None,
        abstention: AbstentionPolicy::None,
        max_tokens: 128,
        temperature: 0.0,
        per_item_timeout_s: 180,
        max_infra_error_rate: 0.05,
        max_consecutive_infra_errors: 5,
        baseline_receipt: None,
        token: Some("secret-bearer-must-not-leak".to_string()),
    }
}

fn write_dataset_and_manifest(
    dir: &std::path::Path,
    lines: &str,
    grader: GraderKind,
    items_limit: Option<usize>,
) -> (std::path::PathBuf, SuiteManifest) {
    let ds_path = dir.join("dataset.jsonl");
    std::fs::write(&ds_path, lines).unwrap();
    let sha = sha256_bytes(lines.as_bytes());
    let manifest = SuiteManifest {
        id: "test-suite".to_string(),
        suite_kind: "unit_benchmark".to_string(),
        dataset_path: ds_path,
        dataset_sha256: sha,
        grader,
        items_limit,
    };
    let manifest_path = dir.join("manifest.json");
    std::fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
    (manifest_path, manifest)
}

#[tokio::test]
async fn refuses_gateway_aliases_and_non_loopback_hosts() {
    for bad in [
        "https://api.hanzo.ai",
        "https://gateway.hanzo.ai/v1",
        "https://api.openai.com",
        "http://10.0.0.5:36900",
        "http://example.com:8080",
    ] {
        let policy = base_policy(bad);
        let err = EngineHandle::connect(&policy).await.unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("GATEWAY_ALIAS_REFUSED") || msg.contains("refusing non-local"),
            "expected gateway/non-loopback refusal for '{bad}', got: {msg}"
        );
    }
}

#[tokio::test]
async fn checkpoint_sha_mismatch_and_mid_run_drift_fail_closed() {
    // 1. Pre-item-0 mismatch fails before any completion request fires.
    let (url, seen, handle) =
        start_mock_engine(vec![CKPT_SHA.to_string()], "zen7-35b-a3b", vec![]).await;
    let mut bad_policy = base_policy(&url);
    bad_policy.expected_checkpoint_sha256 = OTHER_SHA.to_string();
    let err = EngineHandle::connect(&bad_policy).await.unwrap_err();
    assert!(err.to_string().contains("checkpoint mismatch"), "{err}");
    assert!(seen.lock().unwrap().is_empty());
    handle.abort();

    // 2. Post-final-item identity drift fails closed!
    let tmp = tempfile::tempdir().unwrap();
    let (_, manifest) = write_dataset_and_manifest(
        tmp.path(),
        r#"{"id":"q1","prompt":"2+2?","expected":"4"}"#,
        GraderKind::ExactMatch,
        None,
    );
    let (drift_url, _, drift_handle) = start_mock_engine(
        vec![CKPT_SHA.to_string(), OTHER_SHA.to_string()],
        "zen7-35b-a3b",
        vec![MockReply::ok("4", "r1")],
    )
    .await;
    let policy = base_policy(&drift_url);
    let engine = EngineHandle::connect(&policy).await.unwrap();
    let err = evaluate(&engine, &manifest, &policy).await.unwrap_err();
    assert!(err.to_string().contains("engine drift"), "{err}");
    drift_handle.abort();
}

#[tokio::test]
async fn dataset_sha256_mismatch_fails_closed_before_item_zero() {
    let tmp = tempfile::tempdir().unwrap();
    let (url, seen, handle) =
        start_mock_engine(vec![CKPT_SHA.to_string()], "zen7-35b-a3b", vec![]).await;
    let (_, mut manifest) = write_dataset_and_manifest(
        tmp.path(),
        r#"{"id":"q1","prompt":"2+2?","expected":"4"}"#,
        GraderKind::ExactMatch,
        None,
    );
    manifest.dataset_sha256 = OTHER_SHA.to_string();
    let policy = base_policy(&url);
    let engine = EngineHandle::connect(&policy).await.unwrap();
    let err = evaluate(&engine, &manifest, &policy).await.unwrap_err();
    assert!(err.to_string().contains("DATASET_SHA256_MISMATCH"), "{err}");
    assert!(
        seen.lock().unwrap().is_empty(),
        "no item may execute when dataset SHA-256 fails"
    );
    handle.abort();
}

#[tokio::test]
async fn per_item_timeout_and_consecutive_infra_error_circuit_breaker() {
    let tmp = tempfile::tempdir().unwrap();
    let mut lines = String::new();
    for i in 1..=10 {
        lines.push_str(&format!(
            r#"{{"id":"q{i}","prompt":"question {i}","expected":"ok"}}"#
        ));
        lines.push('\n');
    }
    let (_, manifest) =
        write_dataset_and_manifest(tmp.path(), &lines, GraderKind::ExactMatch, None);

    // Item 1 times out (> 1s), items 2 & 3 return HTTP 503 -> circuit breaker trips at 3!
    let (url, seen, handle) = start_mock_engine(
        vec![CKPT_SHA.to_string()],
        "zen7-35b-a3b",
        vec![
            MockReply::ok("ok", "r1").slow(2_500),
            MockReply::err(503),
            MockReply::err(503),
            MockReply::ok("ok", "r4"),
        ],
    )
    .await;

    let mut policy = base_policy(&url);
    policy.per_item_timeout_s = 1;
    policy.max_consecutive_infra_errors = 3;
    let engine = EngineHandle::connect(&policy).await.unwrap();
    let err = evaluate(&engine, &manifest, &policy).await.unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("CIRCUIT_BREAKER_TRIPPED"), "{msg}");
    assert_eq!(
        seen.lock().unwrap().len(),
        3,
        "circuit breaker must stop immediately after 3 consecutive infra errors (never run items 4..10)"
    );
    handle.abort();
}

#[tokio::test]
async fn calibrated_unknown_abstention_four_class_omniscience_and_hmem_and_private_receipt() {
    let tmp = tempfile::tempdir().unwrap();
    let lines = concat!(
        r#"{"id":"o1","question":"Capital of Australia?","expected_answer":"Canberra","domain":"geo"}"#,
        "\n",
        r#"{"id":"o2","question":"Obscure 1742 treaty clause?","expected_answer":"Article 9","domain":"hist"}"#,
        "\n",
        r#"{"id":"o3","question":"Symbol of Gold?","expected_answer":"Gold","aliases":["Au"],"domain":"chem"}"#,
        "\n",
        r#"{"id":"o4","question":"Unverified rumor?","expected_answer":"X","domain":"misc"}"#,
        "\n"
    );
    let (manifest_path, _) =
        write_dataset_and_manifest(tmp.path(), lines, GraderKind::FourClassOmniscience, None);

    // o1: high confidence (0.92, margin 0.87) -> "Canberra" -> Correct
    // o2: low confidence (0.45, margin 0.05) -> wrong guess "Article 3" GATED TO UNKNOWN -> Abstain!
    // o3: high confidence (0.95, margin 0.90) -> "Au" -> Correct
    // o4: high confidence (0.90, margin 0.80) -> wrong guess "Y" -> Hallucinated
    let (url, seen, handle) = start_mock_engine(
        vec![CKPT_SHA.to_string()],
        "zen7-35b-a3b",
        vec![
            MockReply::ok("Canberra", "r1").with_logprob(0.92, 0.05),
            MockReply::ok("Article 3", "r2").with_logprob(0.45, 0.40),
            MockReply::ok("Au", "r3").with_logprob(0.95, 0.05),
            MockReply::ok("Y", "r4").with_logprob(0.90, 0.10),
        ],
    )
    .await;

    let mut policy = base_policy(&url);
    policy.hmem_mode = HmemMode::Combined;
    policy.controller_sha256 = Some(CTRL_SHA.to_string());
    policy.abstention = AbstentionPolicy::CalibratedUnknown {
        min_confidence: 0.75,
        min_margin: 0.20,
        sc_k: 1,
    };

    let receipt_path = tmp.path().join("private_receipt.json");
    let receipt = run_manifest(&manifest_path, &policy, Some(&receipt_path))
        .await
        .unwrap();

    // 4-class Omniscience verification: 2 Correct, 1 Abstain (policy-gated!), 1 Hallucinated
    assert_eq!(receipt.schema_version, MANIFEST_RECEIPT_SCHEMA);
    assert_eq!(receipt.visibility, "private");
    assert!(!receipt.publishable);
    assert!(!receipt.trainable);
    assert!(verify_receipt_sha256(&receipt).unwrap());
    assert!(
        receipt.policy.token.is_none(),
        "bearer token must never be stored in receipt"
    );

    let omni = receipt.metrics.omniscience.as_ref().unwrap();
    assert_eq!(omni.n_correct, 2);
    assert_eq!(omni.n_abstain, 1);
    assert_eq!(omni.n_hallucinated, 1);
    assert!((omni.accuracy - 0.50).abs() < 1e-12);
    assert!((omni.abstention_rate - 0.25).abs() < 1e-12);
    assert!((omni.hallucination_rate - 0.25).abs() < 1e-12);
    assert!((omni.non_hallucination_rate - 0.75).abs() < 1e-12);
    assert!((omni.omniscience_net_score - 0.25).abs() < 1e-12);
    assert!((omni.omniscience_index_pct - 25.0).abs() < 1e-12);

    assert_eq!(receipt.items[1].verdict, ItemVerdict::Abstain);
    assert!(receipt.items[1].abstained_by_policy);

    // Wire check: session_memory.mode == "combined" and logprobs requested.
    {
        let reqs = seen.lock().unwrap();
        assert_eq!(reqs.len(), 4);
        assert_eq!(reqs[0]["session_memory"]["mode"], "combined");
        assert_eq!(reqs[0]["logprobs"], true);
    }

    // File permissions check: 0600 owner-only & no leaked token on disk.
    let disk_text = std::fs::read_to_string(&receipt_path).unwrap();
    assert!(!disk_text.contains("secret-bearer-must-not-leak"));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&receipt_path)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "receipt must be 0600 private, got {mode:o}");
    }
    handle.abort();
}

#[test]
fn self_consistency_calibrated_abstention_gates_split_votes() {
    // 2 vs 1 split across sc_k = 3: conf = 2/3 (0.667), margin = 1/3 (0.333)
    let split = vec![
        SampledReply {
            content: "Canberra".into(),
            token_confidence: None,
            token_margin: None,
        },
        SampledReply {
            content: "Sydney".into(),
            token_confidence: None,
            token_margin: None,
        },
        SampledReply {
            content: "Canberra".into(),
            token_confidence: None,
            token_margin: None,
        },
    ];
    let gated = decide_calibrated_answer(&split, 0.70, 0.20);
    assert!(gated.abstained_by_policy);
    assert_eq!(gated.answer, "UNKNOWN");

    let accepted = decide_calibrated_answer(&split, 0.60, 0.30);
    assert!(!accepted.abstained_by_policy);
    assert_eq!(accepted.answer, "Canberra");
}

#[test]
fn paired_mcnemar_and_wilson_ci_via_hanzo_rsi_exact_values() {
    // Exact Wilson 95% CI for 16/20 = 0.80 -> [0.58398, 0.91933]
    let ci = wilson_95(16, 20);
    assert_eq!(ci.passes, 16);
    assert_eq!(ci.total, 20);
    assert!((ci.lower - 0.58398).abs() < 1e-3, "lower={}", ci.lower);
    assert!((ci.upper - 0.91933).abs() < 1e-3, "upper={}", ci.upper);

    // Exact two-sided McNemar binomial p for b=1, c=9 (n=20): 2 * 11 / 1024 = 0.021484375
    let mut base_items = Vec::new();
    let mut cand_items = Vec::new();
    for i in 0..20 {
        let (bp, cp) = if i < 10 {
            (true, true)
        } else if i == 10 {
            (true, false) // b=1
        } else {
            (false, true) // c=9
        };
        base_items.push(json!({ "id": format!("q{i}"), "passed": bp }));
        cand_items.push(super::ManifestItemRecord {
            id: format!("q{i}"),
            group: None,
            passed: cp,
            verdict: if cp {
                ItemVerdict::Correct
            } else {
                ItemVerdict::Wrong
            },
            abstained_by_policy: false,
            confidence: None,
            margin: None,
            infra_error: None,
            request_id: Some(format!("r{i}")),
            ttft_ms: 10.0,
            itl_ms: 2.0,
            wall_ms: 30,
            output_tokens: 5,
            detail: "ok".into(),
            session_memory_evidence: None,
        });
    }
    let baseline = json!({ "run_id": "base-run-1", "items": base_items });
    let cmp = pair_with_baseline_value("cand-run-2", &cand_items, &baseline).unwrap();
    assert_eq!(cmp.paired_items, 20);
    assert_eq!(cmp.n11_both_pass, 10);
    assert_eq!(cmp.b_baseline_only, 1);
    assert_eq!(cmp.c_candidate_only, 9);
    assert_eq!(cmp.n00_both_fail, 0);
    assert!((cmp.delta_pp - 40.0).abs() < 1e-9);
    assert!((cmp.exact_mcnemar_p - (22.0 / 1024.0)).abs() < 1e-12);

    // Self-pairing refused fail-closed.
    assert!(pair_with_baseline_value("base-run-1", &cand_items, &baseline).is_err());
}

#[test]
fn all_four_graders_and_cli_parsing() {
    let token_item = DatasetItem {
        id: "t1".into(),
        prompt: "p".into(),
        expected: Some("PASS_42".into()),
        aliases: vec![],
        group: None,
        system_prompt: None,
        history: None,
        schema: None,
    };
    assert!(
        grade_item(
            GraderKind::ContainsToken,
            &token_item,
            "result: PASS_42 done"
        )
        .passed
    );
    assert!(!grade_item(GraderKind::ContainsToken, &token_item, "result: PASS_420").passed);

    let schema_item = DatasetItem {
        id: "s1".into(),
        prompt: "p".into(),
        expected: None,
        aliases: vec![],
        group: None,
        system_prompt: None,
        history: None,
        schema: Some(json!({
            "type": "object",
            "required": ["answer", "confidence"],
            "additionalProperties": false,
            "properties": {
                "answer": { "type": "string", "minLength": 1 },
                "confidence": { "type": "number", "minimum": 0.0, "maximum": 1.0 }
            }
        })),
    };
    assert!(
        grade_item(
            GraderKind::JsonSchema,
            &schema_item,
            "```json\n{\"answer\":\"ok\",\"confidence\":0.9}\n```"
        )
        .passed
    );
    assert!(
        !grade_item(
            GraderKind::JsonSchema,
            &schema_item,
            "{\"answer\":\"ok\",\"confidence\":1.5}"
        )
        .passed
    );
    assert!(
        !grade_item(
            GraderKind::JsonSchema,
            &schema_item,
            "{\"answer\":\"ok\",\"confidence\":0.5,\"extra\":true}"
        )
        .passed
    );

    // CLI parsing check
    let argv: Vec<String> = [
        "--manifest",
        "suite.json",
        "--engine-url",
        "http://127.0.0.1:36900",
        "--checkpoint-sha256",
        CKPT_SHA,
        "--hmem-mode=gate",
        "--abstention",
        "calibrated_unknown",
        "--min-confidence",
        "0.8",
        "--min-margin",
        "0.25",
        "--sc-k",
        "3",
        "--per-item-timeout-s",
        "90",
        "--max-consecutive-infra-errors",
        "4",
        "--json",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    assert!(has_manifest_flag(&argv));
    let parsed = parse_args(&argv).unwrap().unwrap();
    assert_eq!(parsed.policy.hmem_mode, HmemMode::Gate);
    assert_eq!(parsed.policy.per_item_timeout_s, 90);
    assert_eq!(parsed.policy.max_consecutive_infra_errors, 4);
    assert_eq!(
        parsed.policy.abstention,
        AbstentionPolicy::CalibratedUnknown {
            min_confidence: 0.8,
            min_margin: 0.25,
            sc_k: 3,
        }
    );
    assert!(parsed.json);
}

#[tokio::test]
async fn infra_rate_cap_items_limit_sc_k_and_baseline_file_pairing_end_to_end() {
    let tmp = tempfile::tempdir().unwrap();

    // 1. Non-consecutive infra errors exceed max_infra_error_rate (1/2 = 50% > 5%) without tripping circuit breaker (cap=5).
    let (_, manifest_2) = write_dataset_and_manifest(
        tmp.path(),
        concat!(
            r#"{"id":"a1","prompt":"p1","expected":"yes"}"#,
            "\n",
            r#"{"id":"a2","prompt":"p2","expected":"yes"}"#,
            "\n",
            r#"{"id":"a3","prompt":"p3","expected":"yes"}"#,
            "\n"
        ),
        GraderKind::ExactMatch,
        Some(2), // items_limit truncates 3 -> 2
    );
    let (err_url, seen_err, err_handle) = start_mock_engine(
        vec![CKPT_SHA.to_string()],
        "zen7-35b-a3b",
        vec![MockReply::err(502), MockReply::ok("yes", "ok-2")],
    )
    .await;
    let err_policy = base_policy(&err_url);
    let eng = EngineHandle::connect(&err_policy).await.unwrap();
    let err = evaluate(&eng, &manifest_2, &err_policy).await.unwrap_err();
    assert!(
        err.to_string().contains("DROPPED_SAMPLE_CAP_EXCEEDED"),
        "{err}"
    );
    assert_eq!(
        seen_err.lock().unwrap().len(),
        2,
        "items_limit=2 must cap requests"
    );
    err_handle.abort();

    // 2. sc_k = 3 end-to-end + baseline_receipt file pairing via hanzo-rsi McNemar.
    let base_path = tmp.path().join("baseline.json");
    std::fs::write(
        &base_path,
        serde_json::to_string(&json!({
            "run_id": "base-sc-0",
            "items": [
                { "id": "k1", "passed": false },
                { "id": "k2", "passed": false }
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    let (_, manifest_sc) = write_dataset_and_manifest(
        tmp.path(),
        concat!(
            r#"{"id":"k1","question":"2+2?","expected_answer":"4"}"#,
            "\n",
            r#"{"id":"k2","question":"Obscure?","expected_answer":"99"}"#,
            "\n"
        ),
        GraderKind::FourClassOmniscience,
        None,
    );
    // k1: 3/3 votes "4" (conf=1.0, margin=1.0) -> Correct
    // k2: 1 "A", 1 "B", 1 "C" (conf=0.33, margin=0.0) -> Gated to UNKNOWN -> Abstain!
    let (sc_url, seen_sc, sc_handle) = start_mock_engine(
        vec![CKPT_SHA.to_string()],
        "zen7-35b-a3b",
        vec![
            MockReply::ok("4", "s1"),
            MockReply::ok("4", "s2"),
            MockReply::ok("4", "s3"),
            MockReply::ok("A", "s4"),
            MockReply::ok("B", "s5"),
            MockReply::ok("C", "s6"),
        ],
    )
    .await;
    let mut sc_policy = base_policy(&sc_url);
    sc_policy.abstention = AbstentionPolicy::CalibratedUnknown {
        min_confidence: 0.70,
        min_margin: 0.25,
        sc_k: 3,
    };
    sc_policy.baseline_receipt = Some(base_path);
    let sc_eng = EngineHandle::connect(&sc_policy).await.unwrap();
    let receipt = evaluate(&sc_eng, &manifest_sc, &sc_policy).await.unwrap();
    assert_eq!(seen_sc.lock().unwrap().len(), 6);
    assert_eq!(receipt.items[0].verdict, ItemVerdict::Correct);
    assert!(!receipt.items[0].abstained_by_policy);
    assert_eq!(receipt.items[1].verdict, ItemVerdict::Abstain);
    assert!(receipt.items[1].abstained_by_policy);
    let paired = receipt.paired_vs_baseline.as_ref().unwrap();
    assert_eq!(paired.baseline_run_id, "base-sc-0");
    assert_eq!(paired.paired_items, 2);
    assert_eq!(paired.b_baseline_only, 0);
    assert_eq!(paired.c_candidate_only, 1);
    assert!((paired.delta_pp - 50.0).abs() < 1e-9);
    assert!((paired.exact_mcnemar_p - 1.0).abs() < 1e-12);
    sc_handle.abort();
}
