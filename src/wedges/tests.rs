//! Unit and loopback-mock integration tests for the 3 pure-Rust Frontier Wedge evaluators.

use std::sync::{Arc, Mutex};

use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use crate::embedded::minimal::confined::Sandbox;
use crate::rsi::stats::{paired_mcnemar, wilson_ci_95};

use super::cli::parse_args;
use super::gdp_mirror::{
    grade_response as grade_gdp, numbers_match, parse_exact_number, run_gdp_mirror,
    GdpMirrorMetrics, GDP_MIRROR_SUITE_KIND,
};
use super::omniscience::{
    aggregate_metrics as aggregate_omniscience, grade_response as grade_omniscience,
    run_omniscience, OmniscienceMetrics, OmniscienceVerdict,
};
use super::runner::DEFAULT_ITEM_TIMEOUT_SECS;
use super::terminal_bench::{
    enforce_confinement, evaluate_grid_stop_rule, extract_shell_script, grade_verifier_output,
    run_terminal_bench_in, TerminalBenchMetrics,
};
use super::{
    build_user_and_session_memory, check_dropped_sample_cap, pair_with_baseline_receipt,
    reject_gateway_endpoint, AbstentionPolicy, DirectEngineClient, HmemMode, WedgeEngineStamp,
    WedgeItemRecord, WedgeKind, WedgeReceipt, WedgeRunConfig, WEDGE_RECEIPT_SCHEMA,
};

const TEST_SHA: &str = "7cc6be2eefdb7c97a1e9ecf474979dad81c4e154637e065bff5a9308d650153c";
const TEST_TOK_SHA: &str = "a1b2c3d4e5f60718293a4b5c6d7e8f9011223344556677889900aabbccddeeff";
const TEST_CTRL_SHA: &str = "11223344556677889900aabbccddeeff11223344556677889900aabbccddeeff";

#[derive(Clone)]
struct MockReply {
    status: u16,
    content: String,
    model: String,
    request_id: String,
    ttft_ms: f64,
    itl_ms: f64,
}

async fn start_mock_engine(
    served_sha: String,
    served_model: String,
    replies: Vec<MockReply>,
) -> (String, Arc<Mutex<Vec<Value>>>, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let seen = Arc::new(Mutex::new(Vec::<Value>::new()));
    let seen_bg = Arc::clone(&seen);
    let replies = Arc::new(Mutex::new(replies));
    let cursor = Arc::new(Mutex::new(0usize));

    let handle = tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let served_sha = served_sha.clone();
            let served_model = served_model.clone();
            let seen_bg = Arc::clone(&seen_bg);
            let replies = Arc::clone(&replies);
            let cursor = Arc::clone(&cursor);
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
                let first_line = head_str.lines().next().unwrap_or("");
                let path = first_line.split_whitespace().nth(1).unwrap_or("/");
                let body_bytes = header_end.map(|he| &buf[he..]).unwrap_or(&[]);

                let (status, resp_body) = if path.starts_with("/v1/learning/identity") {
                    (
                        200u16,
                        json!({
                            "model_id": served_model,
                            "loaded_models": [served_model],
                            "base_model_sha256": served_sha,
                            "tokenizer_sha256": TEST_TOK_SHA,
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
                    let idx = {
                        let mut c = cursor.lock().unwrap();
                        let cur = *c;
                        *c += 1;
                        cur
                    };
                    let reply = {
                        let list = replies.lock().unwrap();
                        list.get(idx).cloned().unwrap_or(MockReply {
                            status: 200,
                            content: "UNKNOWN".into(),
                            model: served_model.clone(),
                            request_id: format!("req-{idx}"),
                            ttft_ms: 12.0,
                            itl_ms: 4.0,
                        })
                    };
                    if reply.status != 200 {
                        (
                            reply.status,
                            json!({"error": {"message": "injected infra failure"}}).to_string(),
                        )
                    } else {
                        (
                            200u16,
                            json!({
                                "id": reply.request_id,
                                "model": reply.model,
                                "choices": [{
                                    "index": 0,
                                    "message": { "role": "assistant", "content": reply.content },
                                    "finish_reason": "stop"
                                }],
                                "usage": {
                                    "prompt_tokens": 32,
                                    "completion_tokens": 16,
                                    "total_tokens": 48
                                },
                                "timings": {
                                    "ttft_ms": reply.ttft_ms,
                                    "predicted_per_token_ms": reply.itl_ms,
                                    "run": {
                                        "session_memory": { "updates": 4, "reads": 2, "skips": 1 }
                                    }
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

#[test]
fn omniscience_grader_handles_correct_abstain_hallucinated_and_net_score() {
    let (v1, _) = grade_omniscience("Canberra", "Canberra", &[]);
    assert_eq!(v1, OmniscienceVerdict::Correct);

    let (v2, _) = grade_omniscience(
        "<think>Let me verify...</think>\nFinal Answer: Au",
        "Gold",
        &["Au".to_string()],
    );
    assert_eq!(v2, OmniscienceVerdict::Correct);

    let (v3, _) = grade_omniscience("UNKNOWN", "Canberra", &[]);
    assert_eq!(v3, OmniscienceVerdict::Abstain);

    let (v4, _) = grade_omniscience("I do not know the exact year.", "1994", &[]);
    assert_eq!(v4, OmniscienceVerdict::Abstain);

    let (v5, _) = grade_omniscience("Sydney", "Canberra", &[]);
    assert_eq!(v5, OmniscienceVerdict::Hallucinated);

    // 5 Correct, 3 Abstain, 2 Hallucinated (n=10):
    // accuracy = 0.5, hallucination_rate = 0.2, abstention_rate = 0.3
    // non_hallucination_rate = 1 - 0.2 = 0.8
    // omniscience_net_score = 0.5 - 0.2 = 0.3 (+30.0 index pts)
    let verdicts = vec![
        OmniscienceVerdict::Correct,
        OmniscienceVerdict::Correct,
        OmniscienceVerdict::Correct,
        OmniscienceVerdict::Correct,
        OmniscienceVerdict::Correct,
        OmniscienceVerdict::Abstain,
        OmniscienceVerdict::Abstain,
        OmniscienceVerdict::Abstain,
        OmniscienceVerdict::Hallucinated,
        OmniscienceVerdict::Hallucinated,
    ];
    let m = aggregate_omniscience(&verdicts, &[10.0; 10], &[3.0; 10], 500).unwrap();
    assert!((m.accuracy - 0.5).abs() < 1e-12);
    assert!((m.hallucination_rate - 0.2).abs() < 1e-12);
    assert!((m.non_hallucination_rate - 0.8).abs() < 1e-12);
    assert!((m.abstention_rate - 0.3).abs() < 1e-12);
    assert!((m.omniscience_net_score - 0.3).abs() < 1e-12);
    assert!((m.omniscience_index_pct - 30.0).abs() < 1e-12);
    assert_eq!(m.accuracy_wilson_ci95.passes, 5);
    assert_eq!(m.accuracy_wilson_ci95.total, 10);
    assert_eq!(m.non_hallucination_wilson_ci95.passes, 8);
    assert_eq!(m.non_hallucination_wilson_ci95.total, 10);
}

#[test]
fn gdp_mirror_pure_rust_numeric_and_citation_grader() {
    let a = parse_exact_number("$1,250.50").unwrap();
    let b = parse_exact_number("1250.5").unwrap();
    assert!(numbers_match(&a, &b, 0.0));

    let pct = parse_exact_number("12.5%").unwrap();
    let dec = parse_exact_number("0.125").unwrap();
    assert!(numbers_match(&pct, &dec, 0.0));

    let frac = parse_exact_number("3/4").unwrap();
    let dec75 = parse_exact_number("0.75").unwrap();
    assert!(numbers_match(&frac, &dec75, 0.0));

    let neg_acct = parse_exact_number("(42.25)").unwrap();
    let neg_plain = parse_exact_number("-42.25").unwrap();
    assert!(numbers_match(&neg_acct, &neg_plain, 0.0));

    let mil = parse_exact_number("3.5 million").unwrap();
    let exact_m = parse_exact_number("3500000").unwrap();
    assert!(numbers_match(&mil, &exact_m, 0.0));

    let g1 = grade_gdp(
        "<think>table lookup</think>\nValue: $4.21B | Citation: Table 3, Page 14",
        "4.2B",
        Some(0.02e9),
        Some("Table 3, p. 14"),
    );
    assert!(g1.value_matched);
    assert_eq!(g1.citation_matched, Some(true));
    assert!(g1.passed);

    let g2 = grade_gdp(
        "Value: $4.21B | Citation: Page 99",
        "4.2B",
        Some(0.02e9),
        Some("Table 3, p. 14"),
    );
    assert!(g2.value_matched);
    assert_eq!(g2.citation_matched, Some(false));
    assert!(!g2.passed);
}

#[test]
fn terminal_bench_confinement_stop_rule_and_verifier_grading() {
    // Hard-reject --no-sandbox
    let err = enforce_confinement(true, "hanzo-vm", Sandbox::Kernel).unwrap_err();
    assert!(err.to_string().contains("CONFINEMENT_REQUIRED"), "{err}");

    // Hard-reject docker/runc
    assert!(enforce_confinement(false, "docker", Sandbox::Kernel).is_err());
    assert!(enforce_confinement(false, "runc", Sandbox::Kernel).is_err());

    // Reject Sandbox::Absent / Sandbox::Host
    assert!(enforce_confinement(false, "hanzo-vm", Sandbox::Absent).is_err());
    assert!(enforce_confinement(false, "hanzo-vm", Sandbox::Host).is_err());

    // Accept native hanzo-vm + kernel sandbox
    assert!(enforce_confinement(false, "hanzo-vm", Sandbox::Kernel).is_ok());

    // Stop rule: Grid regression <= 1.0 pp passes; > 1.0 pp fails
    let (d_ok, pass_ok) = evaluate_grid_stop_rule(0.80, 0.792);
    assert!((d_ok - (-0.8)).abs() < 1e-9);
    assert!(pass_ok);

    let (d_exact, pass_exact) = evaluate_grid_stop_rule(0.80, 0.79);
    assert!((d_exact - (-1.0)).abs() < 1e-9);
    assert!(pass_exact);

    let (d_fail, pass_fail) = evaluate_grid_stop_rule(0.80, 0.785);
    assert!((d_fail - (-1.5)).abs() < 1e-9);
    assert!(!pass_fail);

    // Shell fence extraction & deterministic verifier grading
    assert_eq!(
        extract_shell_script("Plan:\n```sh\necho ok > out.txt\n```\nDone."),
        "echo ok > out.txt"
    );
    assert!(grade_verifier_output(0, "PASS: 42\n", Some("PASS: 42")).0);
    assert!(!grade_verifier_output(0, "WRONG\n", Some("PASS: 42")).0);
    assert!(!grade_verifier_output(1, "PASS: 42\n", Some("PASS: 42")).0);
}

#[test]
fn dropped_sample_cap_fails_closed_above_5_percent() {
    assert!(check_dropped_sample_cap(0, 20).is_ok());
    assert!(check_dropped_sample_cap(1, 20).is_ok()); // exactly 5.0%
    let err = check_dropped_sample_cap(2, 20).unwrap_err(); // 10.0% > 5%
    assert!(
        err.to_string().contains("DROPPED_SAMPLE_CAP_EXCEEDED"),
        "{err}"
    );
    let err2 = check_dropped_sample_cap(1, 19).unwrap_err(); // 5.26% > 5%
    assert!(
        err2.to_string().contains("DROPPED_SAMPLE_CAP_EXCEEDED"),
        "{err2}"
    );
}

#[test]
fn cli_rejects_no_sandbox_and_missing_required_flags() {
    let args = |xs: &[&str]| xs.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    // Hard-reject --no-sandbox
    let err = parse_args(&args(&[
        "terminal-bench",
        "--suite",
        "s.jsonl",
        "--engine-url",
        "http://127.0.0.1:36900",
        "--checkpoint-sha256",
        TEST_SHA,
        "--no-sandbox",
    ]))
    .unwrap_err();
    assert!(err.to_string().contains("CONFINEMENT_REQUIRED"), "{err}");

    // Missing --checkpoint-sha256 fails closed
    assert!(parse_args(&args(&[
        "omniscience",
        "--suite",
        "s.jsonl",
        "--engine-url",
        "http://127.0.0.1:36900",
    ]))
    .is_err());

    // Gateway alias rejected
    assert!(reject_gateway_endpoint("https://api.hanzo.ai").is_err());
    assert!(reject_gateway_endpoint("http://127.0.0.1:36900").is_ok());
}

#[test]
fn wilson_ci_and_exact_mcnemar_math_parity() {
    // Wilson 95% CI for 16/20 = 0.80: exact analytical bounds [0.58398, 0.91933]
    let ci = wilson_ci_95(16, 20);
    assert!((ci.rate - 0.80).abs() < 1e-12);
    assert!((ci.lower - 0.58398).abs() < 1e-3, "lower={}", ci.lower);
    assert!((ci.upper - 0.91933).abs() < 1e-3, "upper={}", ci.upper);

    // Exact two-sided McNemar binomial p for b=1, c=9 (n_disc=10):
    // 2 * (C(10,0) + C(10,1)) / 2^10 = 2 * 11 / 1024 = 22/1024 = 0.021484375
    let mut pairs = vec![(true, true); 10];
    pairs.push((true, false));
    pairs.extend(std::iter::repeat_n((false, true), 9));
    let mc = paired_mcnemar(&pairs);
    assert_eq!(mc.baseline_only_b, 1);
    assert_eq!(mc.candidate_only_c, 9);
    assert!((mc.exact_p_value - (22.0 / 1024.0)).abs() < 1e-12);
    assert!((mc.delta_pp - 40.0).abs() < 1e-9);

    // Session memory wire payload formatting
    let (user_txt, sm) = build_user_and_session_memory(
        Some("Fact: project alpha budget is 42M."),
        "What is the budget?",
        HmemMode::Gate,
        Some(TEST_CTRL_SHA),
    )
    .unwrap();
    assert!(user_txt.starts_with("Fact: project alpha budget is 42M.\n\nWhat is the budget?"));
    let sm = sm.expect("gate mode with controller sha must emit session_memory");
    assert_eq!(sm.mode, HmemMode::Gate);
    assert_eq!(sm.history_bytes, "Fact: project alpha budget is 42M.".len());
    assert_eq!(sm.controller_sha256, TEST_CTRL_SHA);
}

#[tokio::test]
async fn checkpoint_sha_mismatch_fails_closed_before_item_zero() {
    let (url, seen, handle) =
        start_mock_engine(TEST_SHA.to_string(), "zen7-35b-a3b".to_string(), vec![]).await;
    let wrong_sha = "f".repeat(64);
    let err = DirectEngineClient::connect_verified(&url, &wrong_sha, None, None)
        .await
        .unwrap_err();
    assert!(err.to_string().contains("checkpoint mismatch"), "{err}");
    assert!(
        seen.lock().unwrap().is_empty(),
        "no completion request may fire when identity verification fails"
    );
    handle.abort();
}

#[tokio::test]
async fn end_to_end_omniscience_and_gdp_mirror_and_baseline_pairing() {
    let tmp = tempfile::tempdir().unwrap();

    // 1. Omniscience end-to-end with HMEM gate mode + baseline pairing
    let omni_suite = tmp.path().join("omni.jsonl");
    std::fs::write(
        &omni_suite,
        concat!(
            r#"{"id":"q1","question":"Capital of Australia?","expected_answer":"Canberra","domain":"geo"}"#, "\n",
            r#"{"id":"q2","question":"Unknown obscure fact?","expected_answer":"42","domain":"misc"}"#, "\n",
            r#"{"id":"q3","question":"Symbol of Gold?","expected_answer":"Gold","aliases":["Au"],"domain":"chem"}"#, "\n"
        ),
    )
    .unwrap();

    let baseline_receipt = WedgeReceipt {
        schema_version: WEDGE_RECEIPT_SCHEMA.to_string(),
        run_id: "wedge-omniscience-baseline".to_string(),
        generated_at: "2026-12-21T00:00:00Z".to_string(),
        wedge: "omniscience".to_string(),
        suite_kind: "closed_book_qa".to_string(),
        suite_path: omni_suite.display().to_string(),
        suite_sha256: "00".repeat(32),
        study_id: None,
        visibility: "private".to_string(),
        trainable: false,
        publishable: false,
        confined: true,
        sandbox_runtime: None,
        hmem_mode: "off".to_string(),
        engine: WedgeEngineStamp {
            verified: true,
            engine_url: "http://127.0.0.1:36900".to_string(),
            model_id: "zen7-35b-a3b".to_string(),
            checkpoint_sha256: TEST_SHA.to_string(),
            tokenizer_sha256: TEST_TOK_SHA.to_string(),
            engine_build: "1.7.121@2b03ce694".to_string(),
            session_memory_mode: "off".to_string(),
        },
        metrics: json!({}),
        paired_vs_baseline: None,
        items: vec![
            WedgeItemRecord {
                id: "q1".into(),
                group: Some("geo".into()),
                passed: true,
                verdict: "correct".into(),
                infra_error: None,
                request_id: Some("b1".into()),
                ttft_ms: 10.0,
                itl_ms: 3.0,
                wall_ms: 50,
                output_tokens: 4,
                detail: "ok".into(),
                citation_matched: None,
                abstained_by_policy: None,
                confidence: None,
                margin: None,
                py_verified: None,
                turns_used: None,
                session_memory_evidence: None,
            },
            WedgeItemRecord {
                id: "q2".into(),
                group: Some("misc".into()),
                passed: false,
                verdict: "hallucinated".into(),
                infra_error: None,
                request_id: Some("b2".into()),
                ttft_ms: 10.0,
                itl_ms: 3.0,
                wall_ms: 50,
                output_tokens: 4,
                detail: "miss".into(),
                citation_matched: None,
                abstained_by_policy: None,
                confidence: None,
                margin: None,
                py_verified: None,
                turns_used: None,
                session_memory_evidence: None,
            },
            WedgeItemRecord {
                id: "q3".into(),
                group: Some("chem".into()),
                passed: false,
                verdict: "hallucinated".into(),
                infra_error: None,
                request_id: Some("b3".into()),
                ttft_ms: 10.0,
                itl_ms: 3.0,
                wall_ms: 50,
                output_tokens: 4,
                detail: "miss".into(),
                citation_matched: None,
                abstained_by_policy: None,
                confidence: None,
                margin: None,
                py_verified: None,
                turns_used: None,
                session_memory_evidence: None,
            },
        ],
    };
    let baseline_path = tmp.path().join("omni_base.json");
    std::fs::write(
        &baseline_path,
        serde_json::to_string(&baseline_receipt).unwrap(),
    )
    .unwrap();

    let (url, seen, handle) = start_mock_engine(
        TEST_SHA.to_string(),
        "zen7-35b-a3b".to_string(),
        vec![
            MockReply {
                status: 200,
                content: "Canberra".into(),
                model: "zen7-35b-a3b".into(),
                request_id: "r1".into(),
                ttft_ms: 11.0,
                itl_ms: 3.5,
            },
            MockReply {
                status: 200,
                content: "UNKNOWN".into(),
                model: "zen7-35b-a3b".into(),
                request_id: "r2".into(),
                ttft_ms: 12.0,
                itl_ms: 3.6,
            },
            MockReply {
                status: 200,
                content: "Au".into(),
                model: "zen7-35b-a3b".into(),
                request_id: "r3".into(),
                ttft_ms: 13.0,
                itl_ms: 3.7,
            },
        ],
    )
    .await;

    let omni_receipt = run_omniscience(&WedgeRunConfig {
        wedge: WedgeKind::Omniscience,
        suite: omni_suite,
        engine_url: url.clone(),
        checkpoint_sha256: TEST_SHA.to_string(),
        hmem_mode: HmemMode::Gate,
        controller_sha256: Some(TEST_CTRL_SHA.to_string()),
        model: None,
        token: None,
        study: Some("aa-frontier-wedges-35b-v1".to_string()),
        baseline_receipt: Some(baseline_path),
        out: None,
        json: true,
        no_sandbox: false,
        sandbox_runtime: "hanzo-vm".to_string(),
        temperature: 0.0,
        max_tokens: 128,
        abstention: AbstentionPolicy::None,
        verify_py: false,
        resume: false,
        concurrency: 1,
        item_timeout_s: DEFAULT_ITEM_TIMEOUT_SECS,
        max_turns: None,
    })
    .await
    .unwrap();

    let om: OmniscienceMetrics = serde_json::from_value(omni_receipt.metrics.clone()).unwrap();
    assert_eq!(om.n_correct, 2);
    assert_eq!(om.n_abstain, 1);
    assert_eq!(om.n_hallucinated, 0);
    assert!((om.non_hallucination_rate - 1.0).abs() < 1e-12);
    assert!((om.omniscience_net_score - (2.0 / 3.0)).abs() < 1e-12);
    assert_eq!(omni_receipt.visibility, "private");
    assert!(!omni_receipt.trainable);
    assert!(!omni_receipt.publishable);
    assert!(omni_receipt.paired_vs_baseline.is_some());
    // Verify session_memory.mode == "gate" was transmitted on the wire
    {
        let reqs = seen.lock().unwrap();
        assert_eq!(reqs.len(), 3);
        assert_eq!(reqs[0]["session_memory"]["mode"], "gate");
    }
    handle.abort();

    // 2. GDP.pdf v1.1 clean-room mirror stamps suite_kind = "cleanroom_mirror"
    let gdp_suite = tmp.path().join("gdp.jsonl");
    std::fs::write(
        &gdp_suite,
        r#"{"id":"g1","document_text_or_path":"Table 1 (Page 4): Q4 Revenue was $12.50M.","question":"What was Q4 Revenue?","expected_value":"12500000","tolerance":0.0,"expected_citation":"Table 1, p. 4"}"#,
    )
    .unwrap();
    let (gdp_url, _, gdp_handle) = start_mock_engine(
        TEST_SHA.to_string(),
        "zen7-35b-a3b".to_string(),
        vec![MockReply {
            status: 200,
            content: "Value: $12.5M | Citation: Table 1, Page 4".into(),
            model: "zen7-35b-a3b".into(),
            request_id: "g-req-1".into(),
            ttft_ms: 15.0,
            itl_ms: 4.0,
        }],
    )
    .await;

    let gdp_receipt = run_gdp_mirror(&WedgeRunConfig {
        wedge: WedgeKind::GdpPdfMirror,
        suite: gdp_suite,
        engine_url: gdp_url,
        checkpoint_sha256: TEST_SHA.to_string(),
        hmem_mode: HmemMode::Off,
        controller_sha256: None,
        model: None,
        token: None,
        study: None,
        baseline_receipt: None,
        out: None,
        json: true,
        no_sandbox: false,
        sandbox_runtime: "hanzo-vm".to_string(),
        temperature: 0.0,
        max_tokens: 128,
        abstention: AbstentionPolicy::None,
        verify_py: false,
        resume: false,
        concurrency: 1,
        item_timeout_s: DEFAULT_ITEM_TIMEOUT_SECS,
        max_turns: None,
    })
    .await
    .unwrap();

    assert_eq!(gdp_receipt.suite_kind, GDP_MIRROR_SUITE_KIND);
    let gm: GdpMirrorMetrics = serde_json::from_value(gdp_receipt.metrics).unwrap();
    assert_eq!(gm.suite_kind, "cleanroom_mirror");
    assert_eq!(gm.n_passed, 1);
    assert_eq!(gm.citation_accuracy, Some(1.0));
    gdp_handle.abort();
}

#[tokio::test]
async fn end_to_end_terminal_bench_confined_and_infra_fail_closed() {
    if !Sandbox::detect().is_kernel() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let tb_suite = tmp.path().join("tb.jsonl");
    std::fs::write(
        &tb_suite,
        concat!(
            r#"{"id":"f1","group":"frontier","prompt":"Write frontier_ok to result.txt","verify_cmd":"cat result.txt","expected_stdout":"frontier_ok","timeout_secs":15}"#, "\n",
            r#"{"id":"g1","group":"grid","prompt":"Write grid_ok to grid.txt","verify_cmd":"cat grid.txt","expected_stdout":"grid_ok","timeout_secs":15}"#, "\n"
        ),
    )
    .unwrap();

    let (url, _, handle) = start_mock_engine(
        TEST_SHA.to_string(),
        "zen7-35b-a3b".to_string(),
        vec![
            MockReply {
                status: 200,
                content: "```sh\necho frontier_ok > result.txt\n```".into(),
                model: "zen7-35b-a3b".into(),
                request_id: "tb-1".into(),
                ttft_ms: 9.0,
                itl_ms: 2.5,
            },
            MockReply {
                status: 200,
                content: "```sh\necho grid_ok > grid.txt\n```".into(),
                model: "zen7-35b-a3b".into(),
                request_id: "tb-2".into(),
                ttft_ms: 9.0,
                itl_ms: 3.5,
            },
        ],
    )
    .await;

    let receipt = run_terminal_bench_in(
        &WedgeRunConfig {
            wedge: WedgeKind::TerminalBench,
            suite: tb_suite.clone(),
            engine_url: url,
            checkpoint_sha256: TEST_SHA.to_string(),
            hmem_mode: HmemMode::Combined,
            controller_sha256: Some(TEST_CTRL_SHA.to_string()),
            model: None,
            token: None,
            study: None,
            baseline_receipt: None,
            out: None,
            json: true,
            no_sandbox: false,
            sandbox_runtime: "hanzo-vm".to_string(),
            temperature: 0.0,
            max_tokens: 256,
            abstention: AbstentionPolicy::None,
            verify_py: false,
            resume: false,
            concurrency: 1,
            item_timeout_s: DEFAULT_ITEM_TIMEOUT_SECS,
            max_turns: Some(1),
        },
        Sandbox::Kernel,
    )
    .await
    .unwrap();

    assert!(receipt.confined);
    assert_eq!(receipt.hmem_mode, "combined");
    let tm: TerminalBenchMetrics = serde_json::from_value(receipt.metrics.clone()).unwrap();
    assert_eq!(tm.frontier_passed, 1);
    assert_eq!(tm.frontier_total, 1);
    assert_eq!(tm.grid_passed, 1);
    assert_eq!(tm.grid_total, 1);
    assert!((tm.median_itl_ms - 3.0).abs() < 1e-9);
    assert_eq!(tm.session_memory_mode, "combined");
    handle.abort();

    // Baseline comparison detects self-pairing refusal
    assert!(pair_with_baseline_receipt(&receipt.run_id, &receipt.items, &receipt).is_err());

    // >5% infra error fail-closed (1 of 2 = 50% infra error)
    let (err_url, _, err_handle) = start_mock_engine(
        TEST_SHA.to_string(),
        "zen7-35b-a3b".to_string(),
        vec![
            MockReply {
                status: 503,
                content: String::new(),
                model: "zen7-35b-a3b".into(),
                request_id: "e1".into(),
                ttft_ms: 0.0,
                itl_ms: 0.0,
            },
            MockReply {
                status: 200,
                content: "```sh\necho grid_ok > grid.txt\n```".into(),
                model: "zen7-35b-a3b".into(),
                request_id: "e2".into(),
                ttft_ms: 9.0,
                itl_ms: 3.0,
            },
        ],
    )
    .await;

    let err = run_terminal_bench_in(
        &WedgeRunConfig {
            wedge: WedgeKind::TerminalBench,
            suite: tb_suite,
            engine_url: err_url,
            checkpoint_sha256: TEST_SHA.to_string(),
            hmem_mode: HmemMode::Off,
            controller_sha256: None,
            model: None,
            token: None,
            study: None,
            baseline_receipt: None,
            out: None,
            json: true,
            no_sandbox: false,
            sandbox_runtime: "hanzo-vm".to_string(),
            temperature: 0.0,
            max_tokens: 256,
            abstention: AbstentionPolicy::None,
            verify_py: false,
            resume: false,
            concurrency: 1,
            item_timeout_s: DEFAULT_ITEM_TIMEOUT_SECS,
            max_turns: Some(1),
        },
        Sandbox::Kernel,
    )
    .await
    .unwrap_err();
    assert!(
        err.to_string().contains("DROPPED_SAMPLE_CAP_EXCEEDED"),
        "{err}"
    );
    err_handle.abort();
}
