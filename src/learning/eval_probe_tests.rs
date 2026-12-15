//! Wire-contract regressions against the isolated EvalProbe response shape in
//! hanzoai/engine@77041771390c3550cc00fcc24132319bf7553f95.
//! These exercise Gen's actual evaluation lifecycle, not model quality: the HTTP
//! fixture has no weights, compiler, learned-fact lookup, or GPU allocation.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;

use super::*;
use crate::learning::{EngineLearningActiveProject, LearningPolicy, RevisionStatus};

const ORG: &str = "wire-org";
const PROJECT: &str = "wire-project";
const ADMIN: &str = "wire-fixture-only";

#[derive(Clone, Copy, Default)]
enum Fault {
    #[default]
    None,
    Generation,
    MissingHandle,
    WrongHandle,
    Cleanup,
    ConcurrentPromotion,
}

#[derive(Clone, Debug)]
struct Request {
    path: String,
    headers: BTreeMap<String, String>,
    body: Value,
}

struct WireState {
    production: Option<String>,
    probe_id: Option<String>,
    requests: Vec<Request>,
}

struct WireEngine {
    url: String,
    state: Arc<Mutex<WireState>>,
    shutdown: oneshot::Sender<()>,
    task: tokio::task::JoinHandle<()>,
}

impl WireEngine {
    async fn stop(self) {
        let _ = self.shutdown.send(());
        self.task.await.unwrap();
    }
}

// Required activation fields are the Engine #297 contract, including the required
// hmem_path. This deliberately uses HMEM-only activation so the independently
// tracked pure-delta/missing-digest contract mismatch cannot mask probe bugs.
#[derive(Deserialize)]
struct ActivateRequest {
    project_id: String,
    org_id: Option<String>,
    revision: String,
    hmem_path: String,
    mode: String,
    eval_probe_id: Option<String>,
    expected_base_model_sha256: Option<String>,
    expected_tokenizer_sha256: Option<String>,
}

async fn read_request(socket: &mut TcpStream) -> Option<Request> {
    let mut bytes = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        let count = socket.read(&mut chunk).await.ok()?;
        if count == 0 {
            return None;
        }
        bytes.extend_from_slice(&chunk[..count]);
        if let Some(end) = bytes.windows(4).position(|s| s == b"\r\n\r\n") {
            break end;
        }
        if bytes.len() > 65536 {
            return None;
        }
    };
    let header = String::from_utf8_lossy(&bytes[..header_end]);
    let mut lines = header.lines();
    let path = lines.next()?.split_whitespace().nth(1)?.to_string();
    let headers: BTreeMap<String, String> = lines
        .filter_map(|line| line.split_once(':'))
        .map(|(key, value)| (key.to_lowercase(), value.trim().to_string()))
        .collect();
    let content_len: usize = headers.get("content-length")?.parse().ok()?;
    if content_len > 65536 {
        return None;
    }
    let start = header_end + 4;
    while bytes.len() < start + content_len {
        let count = socket.read(&mut chunk).await.ok()?;
        if count == 0 {
            return None;
        }
        bytes.extend_from_slice(&chunk[..count]);
    }
    Some(Request {
        path,
        headers,
        body: serde_json::from_slice(&bytes[start..start + content_len]).ok()?,
    })
}

fn respond(state: &mut WireState, req: Request, fault: Fault) -> (u16, Value) {
    state.requests.push(req.clone());
    let project = req.headers.get("x-project-id").map(String::as_str);
    match req.path.as_str() {
        "/v1/learning/activate" => {
            let parsed: ActivateRequest = serde_json::from_value(req.body).unwrap();
            assert_eq!(parsed.project_id, PROJECT);
            assert_eq!(parsed.org_id.as_deref(), Some(ORG));
            assert!(parsed.hmem_path.ends_with("project.hmem"));
            if parsed.mode != "eval_probe" {
                // A probe must never restore a stale production snapshot.
                state.production = Some(parsed.revision);
                return (409, json!({"error": "unexpected production mutation"}));
            }
            // Engine permits its own generated ID; the regression requires Gen
            // to supply one before sending so ambiguous replies are recoverable.
            let id = parsed
                .eval_probe_id
                .unwrap_or_else(|| "server-only-probe".into());
            state.probe_id = Some(id.clone());
            let mut reply = json!({
                "activated": true, "mode": "eval_probe", "project_id": PROJECT,
                "org_id": ORG,
                "namespace": format!("eval/{id}/org/{ORG}/project/{PROJECT}"),
                "bank_id": "wire-bank", "revision": parsed.revision, "model_id": "zen7",
                "mvcc_rev": 0, "eval_probe_id": id,
                "verified_base_model_sha256": parsed.expected_base_model_sha256,
                "verified_tokenizer_sha256": parsed.expected_tokenizer_sha256,
                "server_receipt_verified": false, "symbol_entries": 0, "sparse_rows": 0,
            });
            if matches!(fault, Fault::MissingHandle) {
                reply.as_object_mut().unwrap().remove("eval_probe_id");
            }
            if matches!(fault, Fault::WrongHandle) {
                reply["eval_probe_id"] = json!("another-evaluators-probe");
            }
            (200, reply)
        }
        "/v1/chat/completions" => {
            if let Some(id) = req.headers.get("x-hanzo-eval-probe") {
                assert_eq!(state.probe_id.as_deref(), Some(id.as_str()));
                assert_eq!(project, Some(PROJECT));
                assert_eq!(
                    req.headers.get("authorization").map(String::as_str),
                    Some(format!("Bearer {ADMIN}").as_str())
                );
                if matches!(fault, Fault::Generation) {
                    return (
                        500,
                        json!({"error": "injected candidate generation failure"}),
                    );
                }
                if matches!(fault, Fault::ConcurrentPromotion) {
                    state.production = Some("rev-concurrent".into());
                }
            }
            // Constant fixture response: no claim of generated/learned quality.
            let content = if project == Some(PROJECT) {
                "READY"
            } else {
                "NO_SCOPE"
            };
            (
                200,
                json!({"model": "zen7", "choices": [{"message": {"content": content}}]}),
            )
        }
        "/v1/learning/deactivate" => {
            let id = req.body.get("eval_probe_id").and_then(Value::as_str);
            if let Some(id) = id {
                assert_eq!(state.probe_id.as_deref(), Some(id));
                if matches!(fault, Fault::Cleanup) {
                    return (500, json!({"error": "injected probe unmount failure"}));
                }
                state.probe_id = None;
                (
                    200,
                    json!({
                        "deactivated": true, "project_id": PROJECT,
                        "namespace": format!("eval/{id}/org/{ORG}/project/{PROJECT}"),
                        "unmounted_bank": false, "unmounted_delta": false, "mvcc_rev": 0,
                    }),
                )
            } else {
                state.production = None;
                (
                    200,
                    json!({
                        "deactivated": true, "project_id": PROJECT,
                        "namespace": format!("org/{ORG}/project/{PROJECT}"),
                        "unmounted_bank": true, "unmounted_delta": false, "mvcc_rev": 2,
                    }),
                )
            }
        }
        _ => (404, json!({"error": "unexpected fixture route"})),
    }
}

async fn start_wire_engine(fault: Fault) -> WireEngine {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let state = Arc::new(Mutex::new(WireState {
        production: Some("rev-production".into()),
        probe_id: None,
        requests: Vec::new(),
    }));
    let task_state = state.clone();
    let (shutdown, mut rx) = oneshot::channel();
    let task = tokio::spawn(async move {
        loop {
            let accepted = tokio::select! {
                _ = &mut rx => break,
                accepted = listener.accept() => accepted,
            };
            let (mut socket, _) = accepted.unwrap();
            let req = read_request(&mut socket)
                .await
                .expect("read fixture request");
            let (code, response) = respond(&mut task_state.lock().unwrap(), req, fault);
            let body = serde_json::to_vec(&response).unwrap();
            let headers = format!(
                "HTTP/1.1 {code} fixture\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()
            );
            socket.write_all(headers.as_bytes()).await.unwrap();
            socket.write_all(&body).await.unwrap();
        }
    });
    WireEngine {
        url: format!("http://{addr}"),
        state,
        shutdown,
        task,
    }
}

async fn evaluate(engine: &WireEngine) -> Result<(Vec<EvalCheck>, Option<String>)> {
    let dir = tempfile::tempdir().unwrap();
    // run_typed_learning_eval validates the protocol after separate artifact
    // verification. This placeholder is a path fixture, never parsed as weights.
    std::fs::write(dir.path().join(PROJECT_HMEM_FILE), b"path fixture only").unwrap();
    let base = sha256_bytes(b"wire-contract-base-fixture");
    let tokenizer = sha256_bytes(b"wire-contract-tokenizer-fixture");
    let record: RevisionRecord = serde_json::from_value(json!({
        "rev": "rev-candidate", "status": "compiled", "created_at": "fixture",
        "model": "zen7", "artifact_kind": "hmem_memory_bank", "org_id": ORG,
        "base_model_sha256": base, "tokenizer_sha256": tokenizer,
        "project_id": PROJECT, "namespace": format!("org/{ORG}/project/{PROJECT}"),
        "git_rev": "fixture", "scope": "project", "compiler": "wire-fixture",
    }))
    .unwrap();
    let policy = LearningPolicy::default();
    let manager = WeightsManager::new(dir.path(), policy.clone());
    let client = EngineMemoryClient::new(&engine.url, Some(ADMIN.into()), &policy).unwrap();
    let mut prior = record.clone();
    prior.rev = "rev-production".into();
    prior.status = RevisionStatus::Qualified;
    let mut manifest = WeightsManifest::empty(PROJECT.into(), "zen7".into(), WeightScope::Project);
    manifest.active_rev = Some(prior.rev.clone());
    manifest.revisions.push(prior);
    let identity = EngineLearningIdentity {
        model_id: "zen7".into(),
        loaded_models: vec!["zen7".into()],
        base_model_sha256: Some(base),
        tokenizer_sha256: Some(tokenizer),
        active_projects: vec![EngineLearningActiveProject {
            project_id: PROJECT.into(),
            org_id: Some(ORG.into()),
            namespace: Some(format!("org/{ORG}/project/{PROJECT}")),
            bank_id: Some("production-bank".into()),
            revision: "rev-production".into(),
            model_id: Some("zen7".into()),
            delta_sku: None,
            delta_sha256: None,
        }],
    };
    manager
        .run_typed_learning_eval(
            &client,
            &identity,
            &WeightScope::Project,
            &manifest,
            dir.path(),
            &record,
            &[EvalProbe {
                id: "wire-only".into(),
                prompt: "Protocol fixture".into(),
                expected_contains: vec!["READY".into()],
                forbidden_in_other_projects: vec!["READY".into()],
            }],
            "other-project",
        )
        .await
}

fn assert_owned_cleanup(state: &WireState) {
    let activation = state
        .requests
        .iter()
        .find(|r| r.path == "/v1/learning/activate")
        .unwrap();
    let id = activation
        .body
        .get("eval_probe_id")
        .and_then(Value::as_str)
        .expect("caller must choose probe ID before activation");
    let cleanup: Vec<_> = state
        .requests
        .iter()
        .filter(|r| r.path == "/v1/learning/deactivate")
        .collect();
    assert_eq!(cleanup.len(), 1);
    assert_eq!(cleanup[0].body["eval_probe_id"], id);
    assert!(state
        .requests
        .iter()
        .filter(|r| r.path == "/v1/learning/activate")
        .all(|r| r.body["mode"] == "eval_probe"));
}

#[tokio::test]
async fn isolated_probe_routes_and_cleans_without_mutating_production() {
    let engine = start_wire_engine(Fault::None).await;
    let result = evaluate(&engine).await.unwrap();
    assert!(result.0.iter().all(|c| c.passed));
    {
        let state = engine.state.lock().unwrap();
        assert_eq!(state.production.as_deref(), Some("rev-production"));
        assert_eq!(state.probe_id, None);
        assert_owned_cleanup(&state);
        assert_eq!(
            state
                .requests
                .iter()
                .filter(|r| r.headers.contains_key("x-hanzo-eval-probe"))
                .count(),
            1
        );
    }
    engine.stop().await;
}

#[tokio::test]
async fn failed_generation_cleans_owned_probe_and_preserves_production() {
    let engine = start_wire_engine(Fault::Generation).await;
    let error = evaluate(&engine).await.unwrap_err();
    assert!(format!("{error:#}").contains("500"));
    {
        let state = engine.state.lock().unwrap();
        assert_eq!(state.production.as_deref(), Some("rev-production"));
        assert_eq!(state.probe_id, None);
        assert_owned_cleanup(&state);
    }
    engine.stop().await;
}

#[tokio::test]
async fn malformed_activation_handles_clean_requested_probe_only() {
    for fault in [Fault::MissingHandle, Fault::WrongHandle] {
        let engine = start_wire_engine(fault).await;
        let error = evaluate(&engine).await.unwrap_err();
        assert!(format!("{error:#}").contains("did not confirm"));
        {
            let state = engine.state.lock().unwrap();
            assert_eq!(state.production.as_deref(), Some("rev-production"));
            assert_eq!(state.probe_id, None);
            assert_owned_cleanup(&state);
        }
        engine.stop().await;
    }
}

#[tokio::test]
async fn cleanup_failure_is_not_hidden_or_retried_in_production_namespace() {
    let engine = start_wire_engine(Fault::Cleanup).await;
    let error = evaluate(&engine).await.unwrap_err();
    assert!(format!("{error:#}").contains("cleanup failed"));
    {
        let state = engine.state.lock().unwrap();
        assert_eq!(state.production.as_deref(), Some("rev-production"));
        assert!(state.probe_id.is_some());
        assert_owned_cleanup(&state);
    }
    engine.stop().await;
}

#[tokio::test]
async fn concurrent_production_promotion_is_not_restored_to_stale_revision() {
    let engine = start_wire_engine(Fault::ConcurrentPromotion).await;
    let _ = evaluate(&engine).await.unwrap();
    {
        let state = engine.state.lock().unwrap();
        assert_eq!(state.production.as_deref(), Some("rev-concurrent"));
        assert_eq!(state.probe_id, None);
        assert_owned_cleanup(&state);
    }
    engine.stop().await;
}
