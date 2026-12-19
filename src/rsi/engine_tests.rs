//! The live path end to end: a loopback engine that counts the calls it answers.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use super::engine::EngineExecutor;
use super::*;

const SHA: &str = "a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1";

/// An engine on loopback: `GET /v1/learning/identity` and `POST /v1/chat/completions`.
/// It answers with a fresh `id` per call and counts each one.
async fn engine(checkpoint: &'static str) -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let calls = Arc::new(AtomicUsize::new(0));
    let counted = calls.clone();
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let counted = counted.clone();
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
                let body = if request_line.contains("/v1/learning/identity") {
                    json!({
                        "model_id": "zen7-35b", "loaded_models": ["zen7-35b"],
                        "base_model_sha256": checkpoint, "tokenizer_sha256": "b2".repeat(32),
                        "engine_version": "1.7.110", "git_rev": "abcdef0"
                    })
                } else {
                    let n = counted.fetch_add(1, Ordering::SeqCst) + 1;
                    json!({
                        "id": format!("chatcmpl-{n}"), "model": "zen7-35b",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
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
    (url, calls)
}

fn task(id: &str, family: &str, split: Split, verifier: &str) -> RsiTask {
    RsiTask {
        item_id: id.into(),
        track: RsiTrack::RsiCode,
        family: family.into(),
        prompt: format!("task {id}"),
        verifier_cmd: verifier.into(),
        split,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_outcome_is_a_model_call_the_engine_counted() {
    let (url, calls) = engine(SHA).await;
    let exec = EngineExecutor::connect(&url, SHA, Some("zen7-35b"), None).await.unwrap();
    assert_eq!(exec.engine().build, "1.7.110@abcdef0");
    let mut cfg = RsiRunConfig::full_matrix("rsi-live-1", exec.engine().model_id.clone(), SHA, "harness-sha");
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
