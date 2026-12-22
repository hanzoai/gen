//! Loopback-mock tests for the Frontier Wedge Booster upgrades:
//! - Calibrated `UNKNOWN` abstention + `sc_k=3` self-consistency + exact paired McNemar `p`
//! - Crash-resumable `--resume` with atomic `0600` `<out>.items.jsonl` (zero duplicates, identical metrics)
//! - Bounded `--concurrency 4` respecting `tokio::sync::Semaphore` with deterministic receipt ordering
//! - Hard `--item-timeout-s` and 5-consecutive-infra-error fail-fast circuit breaker
//! - Confined `repl(lang="py")` `--verify-py` on `gdp-pdf-mirror` without workspace escape

use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use super::cli::parse_args;
use super::gdp_mirror::{
    extract_py_verification_snippet, run_gdp_mirror, verify_python_in_confined_repl,
    GdpMirrorMetrics,
};
use super::omniscience::{run_omniscience, OmniscienceMetrics};
use super::runner::{checkpoint_path_for, DEFAULT_ITEM_TIMEOUT_SECS};
use super::terminal_bench::{
    extract_shell_script_fence, run_terminal_bench_in, TerminalBenchMetrics,
    DEFAULT_TERMINAL_BENCH_MAX_TURNS,
};
use super::{AbstentionPolicy, HmemMode, WedgeKind, WedgeRunConfig};
use crate::embedded::minimal::confined::Sandbox;

const TEST_SHA: &str = "7cc6be2eefdb7c97a1e9ecf474979dad81c4e154637e065bff5a9308d650153c";
const TEST_TOK_SHA: &str = "a1b2c3d4e5f60718293a4b5c6d7e8f9011223344556677889900aabbccddeeff";

#[derive(Clone)]
struct DynamicReply {
    status: u16,
    content: String,
    request_id: String,
    delay_ms: u64,
    logprobs: Option<Value>,
}

type HandlerFn = Arc<dyn Fn(&Value, usize) -> DynamicReply + Send + Sync>;

struct MockServerHandle {
    url: String,
    seen: Arc<Mutex<Vec<Value>>>,
    max_in_flight: Arc<AtomicUsize>,
    task: tokio::task::JoinHandle<()>,
}

async fn start_dynamic_engine(handler: HandlerFn) -> MockServerHandle {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let seen = Arc::new(Mutex::new(Vec::<Value>::new()));
    let seen_bg = Arc::clone(&seen);
    let in_flight = Arc::new(AtomicUsize::new(0));
    let max_in_flight = Arc::new(AtomicUsize::new(0));
    let max_bg = Arc::clone(&max_in_flight);
    let req_seq = Arc::new(AtomicUsize::new(0));

    let task = tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let handler = Arc::clone(&handler);
            let seen_bg = Arc::clone(&seen_bg);
            let in_flight = Arc::clone(&in_flight);
            let max_bg = Arc::clone(&max_bg);
            let req_seq = Arc::clone(&req_seq);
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
                            "model_id": "zen7-35b-a3b",
                            "loaded_models": ["zen7-35b-a3b"],
                            "base_model_sha256": TEST_SHA,
                            "tokenizer_sha256": TEST_TOK_SHA,
                            "engine_version": "1.7.121",
                            "git_rev": "2b03ce694",
                            "active_projects": []
                        })
                        .to_string(),
                    )
                } else if path.starts_with("/v1/chat/completions") {
                    let cur = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                    max_bg.fetch_max(cur, Ordering::SeqCst);

                    let req_json: Value = serde_json::from_slice(body_bytes).unwrap_or(json!({}));
                    seen_bg.lock().unwrap().push(req_json.clone());
                    let seq = req_seq.fetch_add(1, Ordering::SeqCst);
                    let reply = handler(&req_json, seq);
                    if reply.delay_ms > 0 {
                        tokio::time::sleep(Duration::from_millis(reply.delay_ms)).await;
                    }

                    in_flight.fetch_sub(1, Ordering::SeqCst);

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
                                "model": "zen7-35b-a3b",
                                "choices": [choice],
                                "usage": {
                                    "prompt_tokens": 24,
                                    "completion_tokens": 8,
                                    "total_tokens": 32
                                },
                                "timings": {
                                    "ttft_ms": 10.0,
                                    "predicted_per_token_ms": 2.5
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

    MockServerHandle {
        url: format!("http://{addr}"),
        seen,
        max_in_flight,
        task,
    }
}

fn high_conf_logprobs() -> Value {
    json!({
        "content": [{
            "token": "ok",
            "logprob": -0.05,
            "top_logprobs": [
                { "token": "ok", "logprob": -0.05 },
                { "token": "alt", "logprob": -4.0 }
            ]
        }]
    })
}

fn low_conf_logprobs() -> Value {
    json!({
        "content": [{
            "token": "guess",
            "logprob": -1.10,
            "top_logprobs": [
                { "token": "guess", "logprob": -1.10 },
                { "token": "other", "logprob": -1.25 }
            ]
        }]
    })
}

fn base_cfg(wedge: WedgeKind, suite: std::path::PathBuf, engine_url: String) -> WedgeRunConfig {
    WedgeRunConfig {
        wedge,
        suite,
        engine_url,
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
    }
}

#[test]
fn cli_parses_booster_flags_and_validates_bounds() {
    let args = |xs: &[&str]| xs.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let cfg = parse_args(&args(&[
        "omniscience",
        "--suite",
        "s.jsonl",
        "--engine-url",
        "http://127.0.0.1:36900",
        "--checkpoint-sha256",
        TEST_SHA,
        "--abstention",
        "calibrated",
        "--min-confidence=0.75",
        "--min-margin",
        "0.20",
        "--concurrency",
        "4",
        "--item-timeout-s=90",
        "--resume",
        "--out",
        "/tmp/r.json",
    ]))
    .unwrap()
    .unwrap();
    assert_eq!(
        cfg.abstention,
        AbstentionPolicy::CalibratedUnknown {
            min_confidence: 0.75,
            min_margin: 0.20,
            sc_k: 3,
        }
    );
    assert_eq!(cfg.concurrency, 4);
    assert_eq!(cfg.item_timeout_s, 90);
    assert!(cfg.resume);

    let gdp_cfg = parse_args(&args(&[
        "gdp-pdf-mirror",
        "--suite",
        "g.jsonl",
        "--engine-url",
        "http://127.0.0.1:36900",
        "--checkpoint-sha256",
        TEST_SHA,
        "--verify-py",
    ]))
    .unwrap()
    .unwrap();
    assert!(gdp_cfg.verify_py);
    assert_eq!(gdp_cfg.abstention, AbstentionPolicy::None);
    assert_eq!(gdp_cfg.concurrency, 1);
    assert_eq!(gdp_cfg.item_timeout_s, DEFAULT_ITEM_TIMEOUT_SECS);

    // --resume without --out fails closed
    assert!(parse_args(&args(&[
        "omniscience",
        "--suite",
        "s.jsonl",
        "--engine-url",
        "http://127.0.0.1:36900",
        "--checkpoint-sha256",
        TEST_SHA,
        "--resume",
    ]))
    .is_err());

    // --concurrency 0 fails closed
    assert!(parse_args(&args(&[
        "omniscience",
        "--suite",
        "s.jsonl",
        "--engine-url",
        "http://127.0.0.1:36900",
        "--checkpoint-sha256",
        TEST_SHA,
        "--concurrency",
        "0",
    ]))
    .is_err());
}

#[tokio::test]
async fn omniscience_calibrated_sc_k3_raises_non_hallucination_and_exact_mcnemar() {
    let tmp = tempfile::tempdir().unwrap();
    let suite = tmp.path().join("omni_cal.jsonl");
    // 10 items: 4 confident facts + 6 obscure uncertain facts
    let mut lines = String::new();
    for i in 1..=4 {
        lines.push_str(&format!(
            r#"{{"id":"c{i}","question":"CONFIDENT_{i}","expected_answer":"ANS_{i}","domain":"known"}}"#
        ));
        lines.push('\n');
    }
    for i in 1..=6 {
        lines.push_str(&format!(
            r#"{{"id":"u{i}","question":"UNCERTAIN_{i}","expected_answer":"TRUE_{i}","domain":"obscure"}}"#
        ));
        lines.push('\n');
    }
    std::fs::write(&suite, &lines).unwrap();

    // Mock engine: confident items return exact answer with high logprobs;
    // uncertain items hallucinate rotating wrong guesses with low logprobs.
    let srv = start_dynamic_engine(Arc::new(|req, seq| {
        let user = req
            .pointer("/messages/1/content")
            .and_then(Value::as_str)
            .unwrap_or("");
        if let Some(num) = user.strip_prefix("CONFIDENT_") {
            DynamicReply {
                status: 200,
                content: format!("ANS_{}", num.trim()),
                request_id: format!("req-{seq}"),
                delay_ms: 0,
                logprobs: Some(high_conf_logprobs()),
            }
        } else {
            let guesses = ["WRONG_A", "WRONG_B", "WRONG_C"];
            DynamicReply {
                status: 200,
                content: guesses[seq % guesses.len()].to_string(),
                request_id: format!("req-{seq}"),
                delay_ms: 0,
                logprobs: Some(low_conf_logprobs()),
            }
        }
    }))
    .await;

    // Arm A: raw baseline (--abstention none) -> 4/10 correct, 6/10 hallucinated (40% non-hallucination)
    let arm_a_path = tmp.path().join("arm_a.json");
    let mut cfg_a = base_cfg(WedgeKind::Omniscience, suite.clone(), srv.url.clone());
    cfg_a.out = Some(arm_a_path.clone());
    let rec_a = run_omniscience(&cfg_a).await.unwrap();
    crate::private::write(&arm_a_path, &serde_json::to_vec_pretty(&rec_a).unwrap()).unwrap();
    let ma: OmniscienceMetrics = serde_json::from_value(rec_a.metrics.clone()).unwrap();
    assert_eq!(ma.n_correct, 4);
    assert_eq!(ma.n_hallucinated, 6);
    assert!((ma.non_hallucination_rate - 0.40).abs() < 1e-12);

    // Arm B: calibrated abstention with sc_k=3 -> 4/10 correct, 6/10 abstained, 0/10 hallucinated (100% non-hallucination!)
    let mut cfg_b = base_cfg(WedgeKind::Omniscience, suite, srv.url.clone());
    cfg_b.abstention = AbstentionPolicy::CalibratedUnknown {
        min_confidence: 0.70,
        min_margin: 0.15,
        sc_k: 3,
    };
    cfg_b.baseline_receipt = Some(arm_a_path);
    let rec_b = run_omniscience(&cfg_b).await.unwrap();
    let mb: OmniscienceMetrics = serde_json::from_value(rec_b.metrics.clone()).unwrap();

    assert_eq!(mb.n_correct, 4);
    assert_eq!(mb.n_abstain, 6);
    assert_eq!(mb.n_abstained_by_policy, 6);
    assert_eq!(mb.n_hallucinated, 0);
    assert!((mb.non_hallucination_rate - 1.0).abs() < 1e-12);
    assert!(mb.non_hallucination_rate > ma.non_hallucination_rate);

    // Exact two-sided McNemar on Non-Hallucination: b=0, c=6 -> p = 2 * C(6,0)/2^6 = 2/64 = 0.03125
    let paired = rec_b.paired_vs_baseline.expect("must pair vs Arm A");
    let nh_mc = paired
        .non_hallucination_mcnemar
        .expect("omniscience pairing must compute non_hallucination_mcnemar");
    assert_eq!(nh_mc.baseline_only_b, 0);
    assert_eq!(nh_mc.candidate_only_c, 6);
    assert!((nh_mc.delta_pp - 60.0).abs() < 1e-9);
    assert!((nh_mc.exact_p_value - (2.0 / 64.0)).abs() < 1e-12);

    // Verify Arm B sent 10 * 3 = 30 requests with logprobs=true (total 10 + 30 = 40)
    let reqs = srv.seen.lock().unwrap();
    assert_eq!(reqs.len(), 40);
    assert_eq!(reqs[10]["logprobs"], json!(true));
    assert_eq!(reqs[10]["top_logprobs"], json!(2));
    srv.task.abort();
}

#[tokio::test]
async fn resume_skips_completed_items_zero_duplicates_and_identical_metrics() {
    let tmp = tempfile::tempdir().unwrap();
    let suite = tmp.path().join("resume_suite.jsonl");
    std::fs::write(
        &suite,
        concat!(
            r#"{"id":"q1","question":"Q1","expected_answer":"A1"}"#,
            "\n",
            r#"{"id":"q2","question":"Q2","expected_answer":"A2"}"#,
            "\n",
            r#"{"id":"q3","question":"Q3","expected_answer":"A3"}"#,
            "\n",
            r#"{"id":"q4","question":"Q4","expected_answer":"A4"}"#,
            "\n",
        ),
    )
    .unwrap();

    let make_handler = || -> HandlerFn {
        Arc::new(|req, seq| {
            let user = req
                .pointer("/messages/1/content")
                .and_then(Value::as_str)
                .unwrap_or("");
            let content = match user.trim() {
                "Q1" => "A1",
                "Q2" => "UNKNOWN",
                "Q3" => "A3",
                "Q4" => "WRONG",
                _ => "UNKNOWN",
            };
            DynamicReply {
                status: 200,
                content: content.to_string(),
                request_id: format!("req-{seq}"),
                delay_ms: 0,
                logprobs: None,
            }
        })
    };

    // 1. Fresh full run (reference metrics)
    let srv_fresh = start_dynamic_engine(make_handler()).await;
    let fresh_out = tmp.path().join("fresh.json");
    let mut fresh_cfg = base_cfg(WedgeKind::Omniscience, suite.clone(), srv_fresh.url.clone());
    fresh_cfg.out = Some(fresh_out.clone());
    let fresh_rec = run_omniscience(&fresh_cfg).await.unwrap();
    let fresh_m: OmniscienceMetrics = serde_json::from_value(fresh_rec.metrics.clone()).unwrap();
    srv_fresh.task.abort();

    // 2. Simulate crash after items q1 and q2 by seeding <resumed_out>.items.jsonl with first 2 lines
    let resumed_out = tmp.path().join("resumed.json");
    let cp_path = checkpoint_path_for(&resumed_out);
    let mut seed = Vec::new();
    for item in &fresh_rec.items[..2] {
        serde_json::to_writer(&mut seed, item).unwrap();
        seed.push(b'\n');
    }
    crate::private::write(&cp_path, &seed).unwrap();

    // 3. Run with --resume against a new mock engine
    let srv_resume = start_dynamic_engine(make_handler()).await;
    let mut res_cfg = base_cfg(WedgeKind::Omniscience, suite, srv_resume.url.clone());
    res_cfg.out = Some(resumed_out);
    res_cfg.resume = true;
    let resumed_rec = run_omniscience(&res_cfg).await.unwrap();
    let resumed_m: OmniscienceMetrics =
        serde_json::from_value(resumed_rec.metrics.clone()).unwrap();

    // Engine must have executed ONLY q3 and q4 (2 calls, never re-running q1/q2!)
    {
        let reqs = srv_resume.seen.lock().unwrap();
        assert_eq!(reqs.len(), 2, "resumed run must skip completed q1/q2");
        let prompts: Vec<&str> = reqs
            .iter()
            .filter_map(|r| r.pointer("/messages/1/content").and_then(Value::as_str))
            .collect();
        assert_eq!(prompts, vec!["Q3", "Q4"]);
    }

    // Zero duplicate IDs & exact suite ordering
    let ids: Vec<&str> = resumed_rec.items.iter().map(|i| i.id.as_str()).collect();
    assert_eq!(ids, vec!["q1", "q2", "q3", "q4"]);
    let unique: HashSet<&str> = ids.iter().copied().collect();
    assert_eq!(unique.len(), 4);

    // Identical final aggregate metrics
    assert_eq!(resumed_m.n_total, fresh_m.n_total);
    assert_eq!(resumed_m.n_scored, fresh_m.n_scored);
    assert_eq!(resumed_m.n_correct, fresh_m.n_correct);
    assert_eq!(resumed_m.n_abstain, fresh_m.n_abstain);
    assert_eq!(resumed_m.n_hallucinated, fresh_m.n_hallucinated);
    assert!((resumed_m.accuracy - fresh_m.accuracy).abs() < 1e-12);
    assert!((resumed_m.non_hallucination_rate - fresh_m.non_hallucination_rate).abs() < 1e-12);
    assert!((resumed_m.omniscience_net_score - fresh_m.omniscience_net_score).abs() < 1e-12);

    // Checkpoint file has 0600 permissions and exactly 4 lines
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&cp_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "checkpoint must be 0600 owner-only");
    }
    let cp_lines: Vec<String> = std::fs::read_to_string(&cp_path)
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(cp_lines.len(), 4);
    srv_resume.task.abort();
}

#[tokio::test]
async fn concurrency_4_respects_semaphore_bound_and_deterministic_order() {
    let tmp = tempfile::tempdir().unwrap();
    let suite = tmp.path().join("conc_suite.jsonl");
    let mut body = String::new();
    for i in 1..=12 {
        body.push_str(&format!(
            r#"{{"id":"item-{i:02}","question":"ITEM_{i:02}","expected_answer":"OK_{i:02}"}}"#
        ));
        body.push('\n');
    }
    std::fs::write(&suite, &body).unwrap();

    // Earlier items sleep longer so later items complete OUT OF ORDER.
    let srv = start_dynamic_engine(Arc::new(|req, seq| {
        let user = req
            .pointer("/messages/1/content")
            .and_then(Value::as_str)
            .unwrap_or("");
        let n: u64 = user
            .trim()
            .strip_prefix("ITEM_")
            .and_then(|s| s.parse().ok())
            .unwrap_or(1);
        let delay_ms = (13 - n) * 15;
        DynamicReply {
            status: 200,
            content: format!("OK_{n:02}"),
            request_id: format!("c-{seq}"),
            delay_ms,
            logprobs: None,
        }
    }))
    .await;

    let mut cfg = base_cfg(WedgeKind::Omniscience, suite, srv.url.clone());
    cfg.concurrency = 4;
    cfg.out = Some(tmp.path().join("conc_out.json"));
    let rec = run_omniscience(&cfg).await.unwrap();

    let max_seen = srv.max_in_flight.load(Ordering::SeqCst);
    assert!(
        max_seen <= 4,
        "semaphore bound violated: max_in_flight={max_seen} > 4"
    );
    assert!(
        max_seen >= 2,
        "expected concurrent execution with --concurrency 4, got max_in_flight={max_seen}"
    );

    let expected_ids: Vec<String> = (1..=12).map(|i| format!("item-{i:02}")).collect();
    let got_ids: Vec<String> = rec.items.iter().map(|r| r.id.clone()).collect();
    assert_eq!(
        got_ids, expected_ids,
        "receipt item ordering must be deterministic"
    );
    assert!(rec.items.iter().all(|r| r.passed));
    srv.task.abort();
}

#[tokio::test]
async fn item_timeout_and_five_consecutive_infra_circuit_breaker() {
    let tmp = tempfile::tempdir().unwrap();
    let suite = tmp.path().join("cb_suite.jsonl");
    let mut body = String::new();
    for i in 1..=8 {
        body.push_str(&format!(
            r#"{{"id":"q{i}","question":"Q{i}","expected_answer":"A{i}"}}"#
        ));
        body.push('\n');
    }
    std::fs::write(&suite, &body).unwrap();

    // 1. 5 consecutive HTTP 503 errors trip circuit breaker immediately (items 6..8 never sent).
    let srv_503 = start_dynamic_engine(Arc::new(|_, seq| DynamicReply {
        status: 503,
        content: String::new(),
        request_id: format!("e-{seq}"),
        delay_ms: 0,
        logprobs: None,
    }))
    .await;

    let cfg_cb = base_cfg(WedgeKind::Omniscience, suite.clone(), srv_503.url.clone());
    let err = run_omniscience(&cfg_cb).await.unwrap_err();
    assert!(
        err.to_string().contains("CIRCUIT_BREAKER_TRIPPED"),
        "expected circuit breaker error, got: {err}"
    );
    assert_eq!(
        srv_503.seen.lock().unwrap().len(),
        5,
        "circuit breaker must stop after 5 consecutive infra errors"
    );
    srv_503.task.abort();

    // 2. Hard per-item timeout (--item-timeout-s 1) aborts stalled item cleanly.
    let timeout_suite = tmp.path().join("timeout_suite.jsonl");
    std::fs::write(
        &timeout_suite,
        r#"{"id":"slow1","question":"SLOW","expected_answer":"OK"}"#,
    )
    .unwrap();
    let srv_slow = start_dynamic_engine(Arc::new(|_, seq| DynamicReply {
        status: 200,
        content: "OK".to_string(),
        request_id: format!("slow-{seq}"),
        delay_ms: 2500,
        logprobs: None,
    }))
    .await;

    let mut cfg_to = base_cfg(WedgeKind::Omniscience, timeout_suite, srv_slow.url.clone());
    cfg_to.item_timeout_s = 1;
    let to_err = run_omniscience(&cfg_to).await.unwrap_err();
    // 1/1 item timed out -> 100% infra error rate > 5% fail-closed cap
    assert!(
        to_err.to_string().contains("DROPPED_SAMPLE_CAP_EXCEEDED"),
        "expected dropped sample cap after item timeout, got: {to_err}"
    );
    srv_slow.task.abort();
}

#[tokio::test]
async fn gdp_mirror_verify_py_runs_in_confined_repl_without_workspace_escape() {
    // 1. Snippet extraction checks (fenced python + arithmetic formula)
    assert_eq!(
        extract_py_verification_snippet("```python\nprint(12.5 + 14.75)\n```\nValue: 27.25"),
        Some("print(12.5 + 14.75)".to_string())
    );
    assert_eq!(
        extract_py_verification_snippet("Calc: (452.8 - 389.2) / 389.2 * 100"),
        Some("print((452.8 - 389.2) / 389.2 * 100)".to_string())
    );

    // 2. Confinement check: writing to a host path outside the isolated REPL workspace MUST NOT escape.
    if crate::embedded::minimal::confined::Sandbox::detect().is_kernel() {
        let outside_dir = tempfile::tempdir().unwrap();
        let escape_target = outside_dir.path().join("escaped_host_file.txt");
        let escape_code = format!(
            "try:\n    open({:?}, 'w').write('escaped')\nexcept Exception as e:\n    print('blocked:', type(e).__name__)\nprint(21 * 2)",
            escape_target.to_string_lossy()
        );
        let outcome = verify_python_in_confined_repl(&escape_code, Duration::from_secs(10))
            .await
            .unwrap();
        assert!(
            !escape_target.exists(),
            "confined repl must NEVER write outside its isolated workspace"
        );
        assert_eq!(outcome.verified_value.as_deref(), Some("42"));
    }

    // 3. End-to-end `gdp-pdf-mirror --verify-py`: fixes an LLM arithmetic hallucination via confined repl(lang="py")!
    let tmp = tempfile::tempdir().unwrap();
    let gdp_suite = tmp.path().join("gdp_py.jsonl");
    std::fs::write(
        &gdp_suite,
        r#"{"id":"g1","document_text_or_path":"Table 2 (Page 7): 2025 Revenue = $389.2M, 2026 Revenue = $452.8M.","question":"Compute YoY revenue growth percentage rounded to 2 decimals.","expected_value":"16.34%","tolerance":0.01,"expected_citation":"Table 2, p. 7"}"#,
    )
    .unwrap();

    // Model writes correct Python verification code, but hallucinates "15.80%" in draft Value line.
    let srv = start_dynamic_engine(Arc::new(|_, seq| DynamicReply {
        status: 200,
        content: concat!(
            "```python\n",
            "yoy = round((452.8 - 389.2) / 389.2 * 100, 2)\n",
            "print(yoy)\n",
            "```\n",
            "Value: 15.80% | Citation: Table 2, Page 7"
        )
        .to_string(),
        request_id: format!("gdp-{seq}"),
        delay_ms: 0,
        logprobs: None,
    }))
    .await;

    // Without --verify-py, raw draft arithmetic fails (15.80% != 16.34%)
    let cfg_raw = base_cfg(WedgeKind::GdpPdfMirror, gdp_suite.clone(), srv.url.clone());
    let rec_raw = run_gdp_mirror(&cfg_raw).await.unwrap();
    let gm_raw: GdpMirrorMetrics = serde_json::from_value(rec_raw.metrics).unwrap();
    assert_eq!(gm_raw.n_passed, 0);

    // With --verify-py, confined repl(lang="py") computes 16.34 and passes cleanly!
    let mut cfg_py = base_cfg(WedgeKind::GdpPdfMirror, gdp_suite, srv.url.clone());
    cfg_py.verify_py = true;
    let rec_py = run_gdp_mirror(&cfg_py).await.unwrap();
    let gm_py: GdpMirrorMetrics = serde_json::from_value(rec_py.metrics).unwrap();
    assert_eq!(gm_py.n_passed, 1);
    assert_eq!(gm_py.n_py_verified, 1);
    assert_eq!(gm_py.citation_accuracy, Some(1.0));
    assert_eq!(rec_py.items[0].py_verified, Some(true));
    assert!(rec_py.items[0].detail.contains("py_verified=16.34"));
    srv.task.abort();
}

#[test]
fn cli_parses_max_turns_and_zero_means_unlimited() {
    let args = |xs: &[&str]| xs.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let default_cfg = parse_args(&args(&[
        "terminal-bench",
        "--suite",
        "tb.jsonl",
        "--engine-url",
        "http://127.0.0.1:36900",
        "--checkpoint-sha256",
        TEST_SHA,
    ]))
    .unwrap()
    .unwrap();
    assert_eq!(default_cfg.max_turns, None);

    let explicit_cfg = parse_args(&args(&[
        "terminal-bench",
        "--suite",
        "tb.jsonl",
        "--engine-url",
        "http://127.0.0.1:36900",
        "--checkpoint-sha256",
        TEST_SHA,
        "--max-turns",
        "1",
    ]))
    .unwrap()
    .unwrap();
    assert_eq!(explicit_cfg.max_turns, Some(1));

    let unlimited_cfg = parse_args(&args(&[
        "terminal-bench",
        "--suite",
        "tb.jsonl",
        "--engine-url",
        "http://127.0.0.1:36900",
        "--checkpoint-sha256",
        TEST_SHA,
        "--max-turns=0",
    ]))
    .unwrap()
    .unwrap();
    assert_eq!(unlimited_cfg.max_turns, Some(0));

    assert_eq!(extract_shell_script_fence("DONE"), None);
    assert_eq!(
        extract_shell_script_fence("<think>plan</think>\n```bash\nls /app\n```"),
        Some("ls /app".to_string())
    );
    assert_eq!(extract_shell_script_fence("```python\nprint(1)\n```"), None);
    assert_eq!(DEFAULT_TERMINAL_BENCH_MAX_TURNS, 0);
}

#[tokio::test]
async fn terminal_bench_multiturn_runs_in_hanzo_vm_at_app_and_hides_verify_cmd() {
    if !Sandbox::detect().is_kernel() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let suite = tmp.path().join("tb_vm.jsonl");
    let secret_verify = "SECRET_VERIFY_SENTINEL_9f8e7d";
    let task = json!({
        "id": "vm-multiturn-app-tmp",
        "group": "frontier",
        "prompt": "Create /app/move.txt and /tmp/out.txt matching /app/seed.txt",
        "setup_files": { "seed.txt": "g2g4 e2e4\n" },
        "verify_cmd": format!("echo {secret_verify} >/dev/null; test \"$(cat /app/move.txt)\" = \"$(cat /app/seed.txt)\" && test \"$(cat /tmp/out.txt)\" = \"ok\""),
        "timeout_secs": 30
    });
    std::fs::write(&suite, format!("{task}\n")).unwrap();

    let srv = start_dynamic_engine(Arc::new(|body, seq| {
        let serialized = serde_json::to_string(&body).unwrap_or_default();
        assert!(
            !serialized.contains("SECRET_VERIFY_SENTINEL_9f8e7d"),
            "verify_cmd must never leak into engine prompt: {serialized}"
        );
        let content = match seq {
            0 => "```sh\npwd && cat /app/seed.txt\n```".to_string(),
            1 => {
                assert!(
                    serialized.contains("/app") && serialized.contains("g2g4 e2e4"),
                    "turn 2 must receive stdout from guest /app: {serialized}"
                );
                "```sh\ncp /app/seed.txt /app/move.txt && printf ok > /tmp/out.txt\n```".to_string()
            }
            _ => "DONE".to_string(),
        };
        DynamicReply {
            status: 200,
            content,
            request_id: format!("tb-mt-{seq}"),
            delay_ms: 0,
            logprobs: None,
        }
    }))
    .await;

    let mut cfg = base_cfg(WedgeKind::TerminalBench, suite.clone(), srv.url.clone());
    cfg.max_turns = Some(4);
    let rec = run_terminal_bench_in(&cfg, Sandbox::Kernel).await.unwrap();
    let m: TerminalBenchMetrics = serde_json::from_value(rec.metrics).unwrap();
    assert_eq!(m.combined_passed, 1, "items: {:?}", rec.items);
    assert_eq!(m.frontier_passed, 1);
    assert_eq!(m.max_turns, 4);
    assert_eq!(rec.items[0].turns_used, Some(3));
    let digest = m.vm_measurement_sha384.as_deref().unwrap_or("");
    assert_eq!(
        digest.len(),
        96,
        "expected 96-hex SHA-384 vm measurement, got {digest}"
    );
    assert!(digest.bytes().all(|b| b.is_ascii_hexdigit()));

    // --max-turns 1 executes exactly 1 turn inside the same native microVM.
    let mut cfg_one = base_cfg(WedgeKind::TerminalBench, suite, srv.url.clone());
    cfg_one.max_turns = Some(1);
    let rec_one = run_terminal_bench_in(&cfg_one, Sandbox::Kernel)
        .await
        .unwrap();
    let m_one: TerminalBenchMetrics = serde_json::from_value(rec_one.metrics).unwrap();
    assert_eq!(m_one.max_turns, 1);
    assert_eq!(rec_one.items[0].turns_used, Some(1));
    assert_eq!(m_one.combined_passed, 0);
    srv.task.abort();
}
