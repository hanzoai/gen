//! The live path end to end: a loopback engine that counts the calls it answers.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use super::engine::EngineExecutor;
use super::*;
use crate::backend::{Approval, Route, Routing};
use crate::contract::HarnessProfile;
use crate::embedded::minimal::confined::Sandbox;
use crate::embedded::minimal::{run_native_minimal_turn, MinimalPolicy, MinimalTurnParams};
use crate::embedded::EmbeddedTurnResult;
use crate::root::Root;
use crate::learning::eval_receipt_v2::HostContentionThresholds;

const SHA: &str = "a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1";

const DRIFTED: &str = "d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4";

/// How the loopback engine misbehaves; the default is an honest engine.
#[derive(Clone)]
struct Fake {
    checkpoint: &'static str,
    /// The model id the identity reports.
    model_id: &'static str,
    /// The `model` every chat response names.
    reply_model: &'static str,
    /// From this identity probe on (1 is the first), report `DRIFTED` as the checkpoint.
    drift_on_probe: Option<usize>,
    /// Answer an identity probe with a redirect to `/elsewhere`, which serves an honest identity.
    redirect: bool,
    /// Every odd chat call asks for a shell command, so a task takes two calls.
    tool_first: bool,
    /// From this chat call on (1 is the first), answer 400.
    fail_chat_from: Option<usize>,
    /// The first chat call is an event stream cut off after reporting usage, under request id `req-cut`.
    cut_first: bool,
}

impl Fake {
    fn honest(checkpoint: &'static str) -> Self {
        Self {
            checkpoint,
            model_id: "zen7-35b",
            reply_model: "zen7-35b",
            drift_on_probe: None,
            redirect: false,
            tool_first: false,
            fail_chat_from: None,
            cut_first: false,
        }
    }
}

#[derive(Default)]
struct Seen {
    chats: Arc<AtomicUsize>,
    probes: AtomicUsize,
    elsewhere: AtomicUsize,
}

/// An engine on loopback: `GET /v1/learning/identity` and `POST /v1/chat/completions`.
/// It answers with a fresh `id` per call and counts each one.
async fn engine(checkpoint: &'static str) -> (String, Arc<AtomicUsize>) {
    let (url, seen) = fake(Fake::honest(checkpoint)).await;
    (url, seen.chats.clone())
}

async fn fake(behaviour: Fake) -> (String, Arc<Seen>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let seen = Arc::new(Seen::default());
    let shared = seen.clone();
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let seen = shared.clone();
            let b = behaviour.clone();
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                let (mut head_end, mut body_len) = (None, 0usize);
                loop {
                    let n = stream.read(&mut chunk).await.unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    if head_end.is_none() {
                        if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            head_end = Some(p + 4);
                            for line in String::from_utf8_lossy(&buf[..p]).lines() {
                                if let Some((k, v)) = line.split_once(':') {
                                    if k.trim().eq_ignore_ascii_case("content-length") {
                                        body_len = v.trim().parse().unwrap_or(0);
                                    }
                                }
                            }
                        }
                    }
                    if head_end.is_some_and(|h| buf.len() >= h + body_len) {
                        break;
                    }
                }
                let request_line = String::from_utf8_lossy(&buf).lines().next().unwrap_or("").to_string();
                let identity = |checkpoint: &str| {
                    json!({
                        "model_id": b.model_id, "loaded_models": [b.model_id],
                        "base_model_sha256": checkpoint, "tokenizer_sha256": "b2".repeat(32),
                        "engine_version": "1.7.110", "git_rev": "abcdef0"
                    })
                };
                if request_line.contains("/elsewhere") {
                    seen.elsewhere.fetch_add(1, Ordering::SeqCst);
                    let body = identity(b.checkpoint).to_string();
                    let reply = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(reply.as_bytes()).await;
                    return;
                }
                if request_line.contains("/v1/learning/identity") && b.redirect {
                    seen.probes.fetch_add(1, Ordering::SeqCst);
                    let reply = "HTTP/1.1 302 Found\r\nlocation: /elsewhere\r\ncontent-length: 0\r\nconnection: close\r\n\r\n";
                    let _ = stream.write_all(reply.as_bytes()).await;
                    return;
                }
                let body = if request_line.contains("/v1/learning/identity") {
                    let probe = seen.probes.fetch_add(1, Ordering::SeqCst) + 1;
                    let drifted = b.drift_on_probe.is_some_and(|k| probe >= k);
                    identity(if drifted { DRIFTED } else { b.checkpoint })
                } else {
                    let n = seen.chats.fetch_add(1, Ordering::SeqCst) + 1;
                    if b.fail_chat_from.is_some_and(|k| n >= k) {
                        let body = r#"{"error":"boom"}"#;
                        let reply = format!(
                            "HTTP/1.1 400 Bad Request\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = stream.write_all(reply.as_bytes()).await;
                        return;
                    }
                    if b.cut_first && n == 1 {
                        let sse = "data: {\"id\":\"cut-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ha\"}}]}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":40,\"completion_tokens\":7}}\n\n";
                        let reply = format!(
                            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nx-request-id: req-cut\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{sse}",
                            sse.len()
                        );
                        let _ = stream.write_all(reply.as_bytes()).await;
                        return;
                    }
                    let message = if b.tool_first && n % 2 == 1 {
                        json!({"role": "assistant", "content": null, "tool_calls": [
                            {"id": "c1", "type": "function", "function": {"name": "shell", "arguments": "{\"command\":\"true\"}"}}
                        ]})
                    } else {
                        json!({"role": "assistant", "content": "done"})
                    };
                    json!({
                        "id": format!("chatcmpl-{n}"), "model": b.reply_model,
                        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 3}
                    })
                }
                .to_string();
                let reply = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(reply.as_bytes()).await;
            });
        }
    });
    (url, seen)
}

fn task(id: &str, family: &str, split: Split, verifier: &str) -> RsiTask {
    RsiTask {
        item_id: id.into(),
        track: RsiTrack::RsiCode,
        family: family.into(),
        prompt: format!("task {id}"),
        verifier_cmd: verifier.into(),
        split,
        setup_files: Default::default(),
        verifier_files: Vec::new(),
        grader_files: Default::default(),
        sealed: false,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_outcome_is_a_model_call_the_engine_counted() {
    let (url, calls) = engine(SHA).await;
    let exec = EngineExecutor::connect(&url, SHA, Some("zen7-35b"), None)
        .await
        .unwrap()
        .with_thresholds(HostContentionThresholds::functional_mock());
    assert_eq!(exec.engine().build, "1.7.110@abcdef0");
    let mut cfg = RsiRunConfig::full_matrix("rsi-live-1", exec.engine().model_id.clone(), SHA, "b2".repeat(32));
    cfg.tracks = vec![RsiTrack::RsiCode];
    cfg.arms = vec![AblationArm::FrozenBaseline];
    let tasks = vec![
        task("sel-0", "fam-a", Split::Select, "true"),
        task("rep-0", "fam-b", Split::Report, "true"),
        task("rep-1", "fam-c", Split::Report, "false"),
    ];

    let report = run_recursive_si(&cfg, &tasks, &exec).unwrap();

    let counted = calls.load(Ordering::SeqCst);
    let claimed: u32 = report.outcomes.iter().map(|o| o.model_calls).sum();
    assert_eq!(report.outcomes.len(), 3);
    assert!(counted >= report.outcomes.len(), "an outcome per task needs a call per task: {counted}");
    assert_eq!(claimed as usize, counted, "the outcomes claim exactly the calls the engine answered");
    for o in &report.outcomes {
        assert!(o.request_ids.iter().all(|id| id.starts_with("chatcmpl-")), "{:?}", o.request_ids);
        assert!(o.scored());
    }
    let by = |id: &str| report.outcomes.iter().find(|o| o.item_id == id).unwrap();
    assert!(by("rep-0").passed, "the verifier said pass");
    assert!(!by("rep-1").passed, "the verifier said fail");
    assert_eq!(report.seal.checkpoint_sha256, SHA);
    assert!(report.verify_seal().is_ok());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_checkpoint_the_engine_does_not_serve_is_refused_before_any_call() {
    let (url, calls) = engine(SHA).await;
    let other = "c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3";
    let err = EngineExecutor::connect(&url, &other[..64], None, None).await.err().unwrap();
    assert!(err.to_string().contains("checkpoint mismatch"), "{err:#}");
    assert!(EngineExecutor::connect(&url, SHA, Some("zen7"), None).await.is_err(), "an alias is not a loaded model");
    assert_eq!(calls.load(Ordering::SeqCst), 0, "nothing was asked of the model");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rsi_run_with_no_engine_emits_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let tasks = dir.path().join("tasks.json");
    let out = dir.path().join("report.json");
    std::fs::write(&tasks, serde_json::to_string(&[task("rep-0", "fam-b", Split::Report, "true")]).unwrap()).unwrap();
    let argv: Vec<String> = [
        "run", "--engine-url", "http://127.0.0.1:9", "--checkpoint-sha256", SHA,
        "--tasks", tasks.to_str().unwrap(), "--out", out.to_str().unwrap(),
    ]
    .map(String::from)
    .to_vec();
    assert!(cli::run_argv(&argv, dir.path()).await.is_err());
    assert!(!out.exists(), "no report is written without a model run");

    // An arm this build cannot run is refused before the engine is even asked.
    let mut with_arm = argv.clone();
    with_arm.extend(["--arms".into(), "rag".into()]);
    let err = cli::run_argv(&with_arm, dir.path()).await.unwrap_err();
    assert!(err.to_string().contains("no live executor"), "{err:#}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_cap_past_its_hard_ceiling_is_refused_before_the_engine_is_asked() {
    let dir = tempfile::tempdir().unwrap();
    let past_cost = (crate::embedded::minimal::budget::HARD_RUN_MAX_COST_USD + 1.0).to_string();
    let past_tokens = (crate::embedded::minimal::budget::HARD_RUN_MAX_TOKENS + 1).to_string();
    for (flag, value) in [("--run-max-cost-usd", past_cost.as_str()), ("--run-max-tokens", past_tokens.as_str())] {
        // Nothing listens on port 9: a refusal about the cap means the cap was read first.
        let tasks = dir.path().join("tasks.json");
        let argv: Vec<String> = ["run", "--engine-url", "http://127.0.0.1:9", "--checkpoint-sha256", SHA, "--tasks", tasks.to_str().unwrap(), flag, value]
            .map(String::from)
            .to_vec();
        let err = cli::run_argv(&argv, dir.path()).await.unwrap_err();
        assert!(err.to_string().contains(flag) && err.to_string().contains("must be"), "{flag}: {err:#}");
    }
}

fn three_tasks() -> Vec<RsiTask> {
    vec![
        task("sel-0", "fam-a", Split::Select, "true"),
        task("rep-0", "fam-b", Split::Report, "true"),
        task("rep-1", "fam-c", Split::Report, "false"),
    ]
}

async fn connected(behaviour: Fake) -> (EngineExecutor, RsiRunConfig, Arc<Seen>) {
    let (url, seen) = fake(behaviour).await;
    let exec = EngineExecutor::connect(&url, SHA, Some("zen7-35b"), None)
        .await
        .unwrap()
        .with_thresholds(HostContentionThresholds::functional_mock());
    let mut cfg = RsiRunConfig::full_matrix("rsi-live-2", exec.engine().model_id.clone(), SHA, "b2".repeat(32));
    cfg.tracks = vec![RsiTrack::RsiCode];
    cfg.arms = vec![AblationArm::FrozenBaseline];
    (exec, cfg, seen)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_engine_that_changes_checkpoint_after_a_task_stops_the_run() {
    // Probe 1 is the pin; probe 2 is the check after the first task.
    let (exec, cfg, seen) = connected(Fake { drift_on_probe: Some(2), ..Fake::honest(SHA) }).await;
    let err = run_recursive_si(&cfg, &three_tasks(), &exec).unwrap_err();
    assert!(err.to_string().contains("engine drift"), "{err:#}");
    assert_eq!(seen.chats.load(Ordering::SeqCst), 1, "the second task was never started");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_engine_that_changes_checkpoint_after_the_last_task_is_caught_at_the_end() {
    // The pin, one check per task, then the end-of-run check is the fifth probe.
    let (exec, cfg, seen) = connected(Fake { drift_on_probe: Some(5), ..Fake::honest(SHA) }).await;
    let report = run_recursive_si(&cfg, &three_tasks(), &exec).unwrap();
    assert_eq!(report.outcomes.len(), 3);
    let err = exec.finish().await.unwrap_err();
    assert!(err.to_string().contains("engine drift"), "{err:#}");
    assert_eq!(seen.probes.load(Ordering::SeqCst), 5);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_response_from_another_model_stops_the_run() {
    let (exec, cfg, _) = connected(Fake { reply_model: "some-fallback-model", ..Fake::honest(SHA) }).await;
    let err = run_recursive_si(&cfg, &three_tasks(), &exec).unwrap_err();
    let text = format!("{err:#}");
    assert!(text.contains("engine drift") && text.contains("some-fallback-model"), "{text}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_identity_probe_does_not_follow_a_redirect() {
    let (url, seen) = fake(Fake { redirect: true, ..Fake::honest(SHA) }).await;
    let err = EngineExecutor::connect(&url, SHA, None, None).await.err().unwrap();
    assert!(!format!("{err:#}").is_empty());
    assert_eq!(seen.elsewhere.load(Ordering::SeqCst), 0, "the redirect target was never fetched");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_model_other_than_the_one_the_engine_serves_is_an_error() {
    let (url, seen) = fake(Fake::honest(SHA)).await;
    let err = EngineExecutor::connect(&url, SHA, Some("some-other-model"), None).await.err().unwrap();
    assert!(err.to_string().contains("was asked for"), "{err:#}");
    assert_eq!(seen.chats.load(Ordering::SeqCst), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_failure_on_a_later_call_makes_the_task_an_infra_error() {
    // Two calls per task: the first answers with a command, the second is refused.
    let (exec, cfg, _) = connected(Fake { tool_first: true, fail_chat_from: Some(2), ..Fake::honest(SHA) }).await;
    let t = task("rep-0", "fam-b", Split::Report, "true");
    let outcome = exec.execute_task(&cfg, &t, AblationArm::FrozenBaseline).unwrap();
    assert!(outcome.infra_error.is_some(), "{outcome:?}");
    assert!(!outcome.scored());
    assert!(!outcome.passed);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_sealed_task_that_failed_to_run_gives_no_error_text() {
    let (exec, cfg, _) = connected(Fake { tool_first: true, fail_chat_from: Some(2), ..Fake::honest(SHA) }).await;
    let mut sealed = task("rep-0", "fam-b", Split::Report, "true");
    sealed.sealed = true;
    let outcome = exec.execute_task(&cfg, &sealed, AblationArm::FrozenBaseline).unwrap();
    assert_eq!(outcome.infra_error.as_deref(), Some("sealed"), "{outcome:?}");
    let open = task("rep-1", "fam-c", Split::Report, "true");
    let outcome = exec.execute_task(&cfg, &open, AblationArm::FrozenBaseline).unwrap();
    assert!(outcome.infra_error.as_deref().is_some_and(|e| e != "sealed"), "an open task keeps what went wrong: {outcome:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_host_with_no_kernel_sandbox_is_refused_before_the_engine_is_asked() {
    let (url, seen) = fake(Fake::honest(SHA)).await;
    let err = EngineExecutor::connect_in(Sandbox::Absent, &url, SHA, None, None).await.err().unwrap();
    assert!(err.to_string().contains("no kernel sandbox"), "{err:#}");
    assert_eq!(seen.probes.load(Ordering::SeqCst), 0, "the engine was not probed");
    assert_eq!(seen.chats.load(Ordering::SeqCst), 0);
}

/// One turn against the loopback engine under `policy`.
async fn one_turn(url: &str, policy: MinimalPolicy) -> EmbeddedTurnResult {
    let state = tempfile::tempdir().unwrap();
    let work = tempfile::tempdir().unwrap();
    let route = Route::Via(Routing::Gateway {
        api: url.to_string(),
        token: String::new(),
        org: None,
        model: "zen7-35b".into(),
        small_fast_model: "zen7-35b".into(),
        context_window: 200_000,
    });
    run_native_minimal_turn(MinimalTurnParams {
        root: &Root::at(state.path()),
        cwd: work.path(),
        prompt: "do it",
        instructions: None,
        routing: &route,
        model: "zen7-35b",
        effort: None,
        requested_profile: HarnessProfile::Minimal,
        resume_session_id: None,
        policy: MinimalPolicy { approval: Approval::Auto, sandbox_mode: "workspace-write".into(), ..policy },
        cloud: None,
        cancel: None,
        learning: None,
    })
    .await
    .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_cut_off_stream_that_was_retried_keeps_its_id_and_usage_on_the_turn() {
    let (url, seen) = fake(Fake { cut_first: true, ..Fake::honest(SHA) }).await;
    let res = one_turn(&url, MinimalPolicy { retry_backoffs_ms: Some(vec![1, 1]), ..Default::default() }).await;
    assert!(res.ok, "{:?}", res.error);
    assert_eq!(seen.chats.load(Ordering::SeqCst), 2, "the cut stream was retried once");
    assert_eq!(res.usage.request_ids, ["req-cut", "chatcmpl-2"], "both model calls are named");
    assert_eq!(res.usage.input_tokens, Some(40 + 12), "the first attempt's tokens are counted");
    assert_eq!(res.usage.output_tokens, Some(7 + 3));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_turn_on_a_route_that_reports_no_cost_stops_at_its_token_cap() {
    let (url, seen) = fake(Fake { tool_first: true, ..Fake::honest(SHA) }).await;
    // Each call reports 12 + 3 tokens and no cost: the spend cap can never trip, the token cap does.
    let res = one_turn(&url, MinimalPolicy { max_tokens: Some(10), ..Default::default() }).await;
    assert!(!res.ok);
    assert!(res.error.as_deref().is_some_and(|e| e.contains("token ceiling exceeded")), "{:?}", res.error);
    assert_eq!(seen.chats.load(Ordering::SeqCst), 1, "no second call after the cap");
    let free = one_turn(&url, MinimalPolicy::default()).await;
    assert!(free.ok, "the default cap does not stop an ordinary turn: {:?}", free.error);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn paired_frozen_and_harness_evolution_arms_run_natively_with_seal() {
    let (url, calls) = engine(SHA).await;
    let exec = EngineExecutor::connect(&url, SHA, Some("zen7-35b"), None)
        .await
        .unwrap()
        .with_thresholds(HostContentionThresholds::functional_mock());
    let mut cfg = RsiRunConfig::full_matrix("rsi-live-pair", exec.engine().model_id.clone(), SHA, "b2".repeat(32));
    cfg.tracks = vec![RsiTrack::RsiCode];
    cfg.arms = vec![AblationArm::FrozenBaseline, AblationArm::HarnessEvolution];
    let tasks = vec![
        task("sel-0", "fam-a", Split::Select, "true"),
        task("rep-0", "fam-b", Split::Report, "true"),
    ];
    let report = run_recursive_si(&cfg, &tasks, &exec).unwrap();
    assert_eq!(report.outcomes.len(), 4);
    assert_eq!(calls.load(Ordering::SeqCst), 4);
    assert!(report.verify_seal().is_ok());
    assert!(report.outcomes.iter().any(|o| o.arm == AblationArm::FrozenBaseline));
    assert!(report.outcomes.iter().any(|o| o.arm == AblationArm::HarnessEvolution));
}
