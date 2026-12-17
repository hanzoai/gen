//! Decisive end-to-end integration tests for the real Zen 7 semantic compiler bridge
//! and `hanzo-engine` `/v1/memory/banks*` + `/v1/chat/completions` contract.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use hanzo_gen::learning::{
    compute_project_id, compute_scope_namespace, verify_compressed_delta_safetensors,
    verify_engine_hmem_file, verify_real_identity_digests, CompileOptions, EngineMemoryClient,
    EvalOptions, EvalOutcome, EvalProbe, ProjectLearning, PromoteOptions, RevisionStatus,
    RollbackOptions, SessionLearning, WeightScope, CHECKSUMS_SHA256_FILE, COMPILER_RECEIPT_FILE,
    DELTA_SAFETENSORS_FILE, EVAL_RECEIPT_FILE, PROJECT_HMEM_FILE, REVISION_TOML_FILE,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::oneshot;

const TEST_ADMIN_TOKEN: &str = "test-engine-memory-admin-secret-99";

#[derive(Clone, Debug, Serialize, Deserialize)]
struct MockBankEntry {
    bank_id: String,
    namespace: String,
    version: u32,
    head_width: usize,
    content_sha256: String,
    facts: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct MockEnginePersistedState {
    mvcc_rev: u32,
    /// MVCC history: rev -> active mounted banks. Rev 0 is always empty (pure base).
    snapshots: BTreeMap<u32, Vec<MockBankEntry>>,
}

struct MockEngineHandle {
    url: String,
    requests: Arc<Mutex<Vec<(String, String)>>>,
    shutdown: Option<oneshot::Sender<()>>,
    join: tokio::task::JoinHandle<()>,
}

impl MockEngineHandle {
    async fn stop(mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
        let _ = self.join.await;
    }
}

/// Spawn a stateful loopback mock Engine implementing `hanzo-server-core`'s EXACT routes:
/// - `GET  /v1/memory/banks`
/// - `POST /v1/memory/banks/mount`
/// - `POST /v1/memory/banks/unmount`
/// - `POST /v1/memory/banks/rollback`
/// - `POST /v1/chat/completions`
///
/// Persists mounted MVCC state to `state_path` so restarts reload mounted banks faithfully.
async fn start_mock_engine(state_path: PathBuf) -> MockEngineHandle {
    let initial: MockEnginePersistedState = if state_path.is_file() {
        serde_json::from_slice(&std::fs::read(&state_path).unwrap()).unwrap()
    } else {
        let mut s = MockEnginePersistedState::default();
        s.snapshots.insert(0, Vec::new());
        s
    };

    let state = Arc::new(Mutex::new(initial));
    let requests: Arc<Mutex<Vec<(String, String)>>> = Arc::new(Mutex::new(Vec::new()));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, mut rx) = oneshot::channel::<()>();

    let state_clone = state.clone();
    let reqs_clone = requests.clone();
    let join = tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut rx => break,
                accepted = listener.accept() => {
                    let Ok((mut sock, _)) = accepted else { break };
                    let st = state_clone.clone();
                    let rlog = reqs_clone.clone();
                    let sp = state_path.clone();
                    tokio::spawn(async move {
                        let Some((method, path, headers, body)) = read_http_request(&mut sock).await else {
                            return;
                        };
                        rlog.lock().unwrap().push((method.clone(), path.clone()));
                        let (status, resp_json) =
                            handle_mock_engine_request(&st, &sp, &method, &path, &headers, &body);
                        let payload = serde_json::to_vec(&resp_json).unwrap();
                        let head = format!(
                            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            payload.len()
                        );
                        let _ = sock.write_all(head.as_bytes()).await;
                        let _ = sock.write_all(&payload).await;
                    });
                }
            }
        }
    });

    MockEngineHandle {
        url: format!("http://{addr}"),
        requests,
        shutdown: Some(tx),
        join,
    }
}

async fn read_http_request(
    sock: &mut tokio::net::TcpStream,
) -> Option<(String, String, BTreeMap<String, String>, Vec<u8>)> {
    let mut buf = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        let n = sock.read(&mut chunk).await.ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        if buf.len() > 2 * 1024 * 1024 {
            return None;
        }
    };
    let head_str = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = head_str.lines();
    let req_line = lines.next()?;
    let mut parts = req_line.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();
    let mut headers = BTreeMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    let content_len: usize = headers
        .get("content-length")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let body_start = header_end + 4;
    while buf.len() < body_start + content_len {
        let n = sock.read(&mut chunk).await.ok()?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
    }
    let body = buf[body_start..(body_start + content_len).min(buf.len())].to_vec();
    Some((method, path, headers, body))
}

fn handle_mock_engine_request(
    state: &Arc<Mutex<MockEnginePersistedState>>,
    state_path: &Path,
    method: &str,
    raw_path: &str,
    headers: &BTreeMap<String, String>,
    body: &[u8],
) -> (&'static str, Value) {
    let path = raw_path.split('?').next().unwrap_or(raw_path);
    let check_admin = || -> bool {
        headers
            .get("authorization")
            .and_then(|v| v.strip_prefix("Bearer "))
            .is_some_and(|tok| tok == TEST_ADMIN_TOKEN)
    };

    match (method, path) {
        ("GET", "/v1/memory/banks") => {
            let st = state.lock().unwrap();
            let banks = st.snapshots.get(&st.mvcc_rev).cloned().unwrap_or_default();
            let summaries: Vec<Value> = banks
                .iter()
                .map(|b| {
                    json!({
                        "bank_id": b.bank_id,
                        "namespace": b.namespace,
                        "version": b.version,
                        "head_width": b.head_width,
                        "sparse_rows": b.facts.len(),
                        "symbol_entries": b.facts.len(),
                        "has_low_rank_delta": true,
                        "estimated_bytes": 1024,
                        "content_sha256": b.content_sha256,
                    })
                })
                .collect();
            (
                "200 OK",
                json!({
                    "model_id": "zen7",
                    "supported": true,
                    "mvcc_rev": st.mvcc_rev,
                    "active": !banks.is_empty(),
                    "head_width": 8,
                    "ple_hash_fingerprint": "a1b2c3d4e5f60718",
                    "total_sparse_rows": banks.iter().map(|b| b.facts.len()).sum::<usize>(),
                    "total_estimated_bytes": banks.len() * 1024,
                    "content_digest_sha256": "0".repeat(64),
                    "banks": summaries,
                }),
            )
        }
        ("POST", "/v1/memory/banks/mount") => {
            if !check_admin() {
                return ("401 Unauthorized", json!({"error": {"message": "unauthorized"}}));
            }
            let req: Value = serde_json::from_slice(body).unwrap_or_default();
            let Some(hmem_path_str) = req.get("path").and_then(Value::as_str) else {
                return ("400 Bad Request", json!({"error": {"message": "missing path"}}));
            };
            let org_header = headers.get("x-org-id").cloned().unwrap_or_default();
            let hmem_bytes = match std::fs::read(hmem_path_str) {
                Ok(b) => b,
                Err(e) => {
                    return ("400 Bad Request", json!({"error": {"message": format!("{e}")}}));
                }
            };
            if hmem_bytes.len() < 16 || &hmem_bytes[..4] != b"HMEM" {
                return ("400 Bad Request", json!({"error": {"message": "invalid HMEM magic"}}));
            }
            let payload_len = u64::from_le_bytes(hmem_bytes[8..16].try_into().unwrap()) as usize;
            let payload: Value =
                serde_json::from_slice(&hmem_bytes[16..16 + payload_len]).unwrap_or_default();
            let bank_id = payload["bank_id"].as_str().unwrap_or("").to_string();
            let namespace = payload["namespace"].as_str().unwrap_or("").to_string();
            if bank_id.is_empty() || namespace.is_empty() || namespace != org_header {
                return (
                    "403 Forbidden",
                    json!({"error": {"message": "x-org-id namespace mismatch"}}),
                );
            }
            let facts: Vec<String> = payload["facts"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(String::from)
                        .collect()
                })
                .unwrap_or_default();
            let entry = MockBankEntry {
                bank_id: bank_id.clone(),
                namespace: namespace.clone(),
                version: payload["version"].as_u64().unwrap_or(1) as u32,
                head_width: payload["head_width"].as_u64().unwrap_or(8) as usize,
                content_sha256: hanzo_gen::learning::sha256_bytes(&hmem_bytes),
                facts,
            };

            let mut st = state.lock().unwrap();
            let mut next_banks = st.snapshots.get(&st.mvcc_rev).cloned().unwrap_or_default();
            next_banks.retain(|b| !(b.bank_id == entry.bank_id && b.namespace == entry.namespace));
            next_banks.push(entry.clone());
            st.mvcc_rev += 1;
            let new_rev = st.mvcc_rev;
            let active_banks = next_banks.len();
            st.snapshots.insert(new_rev, next_banks);
            let _ = std::fs::write(state_path, serde_json::to_vec_pretty(&*st).unwrap());

            (
                "200 OK",
                json!({
                    "model_id": "zen7",
                    "action": "mount",
                    "mvcc_rev": new_rev,
                    "active_banks": active_banks,
                    "bank_id": bank_id,
                    "namespace": namespace,
                    "removed": false,
                }),
            )
        }
        ("POST", "/v1/memory/banks/unmount") => {
            if !check_admin() {
                return ("401 Unauthorized", json!({"error": {"message": "unauthorized"}}));
            }
            let req: Value = serde_json::from_slice(body).unwrap_or_default();
            let bank_id = req["bank_id"].as_str().unwrap_or("");
            let namespace = req["namespace"].as_str();
            let mut st = state.lock().unwrap();
            let mut next_banks = st.snapshots.get(&st.mvcc_rev).cloned().unwrap_or_default();
            let before = next_banks.len();
            next_banks.retain(|b| {
                !(b.bank_id == bank_id && namespace.is_none_or(|ns| b.namespace == ns))
            });
            let removed = next_banks.len() < before;
            st.mvcc_rev += 1;
            let new_rev = st.mvcc_rev;
            let active_banks = next_banks.len();
            st.snapshots.insert(new_rev, next_banks);
            let _ = std::fs::write(state_path, serde_json::to_vec_pretty(&*st).unwrap());

            (
                "200 OK",
                json!({
                    "model_id": "zen7",
                    "action": "unmount",
                    "mvcc_rev": new_rev,
                    "active_banks": active_banks,
                    "bank_id": bank_id,
                    "namespace": namespace,
                    "removed": removed,
                }),
            )
        }
        ("POST", "/v1/memory/banks/rollback") => {
            if !check_admin() {
                return ("401 Unauthorized", json!({"error": {"message": "unauthorized"}}));
            }
            let req: Value = serde_json::from_slice(body).unwrap_or_default();
            let target_rev = req["target_rev"].as_u64().unwrap_or(0) as u32;
            let mut st = state.lock().unwrap();
            if !st.snapshots.contains_key(&target_rev) {
                return (
                    "400 Bad Request",
                    json!({"error": {"message": format!("unknown target_rev {target_rev}")}}),
                );
            }
            st.mvcc_rev = target_rev;
            let active_banks = st.snapshots.get(&target_rev).map_or(0, Vec::len);
            let _ = std::fs::write(state_path, serde_json::to_vec_pretty(&*st).unwrap());
            (
                "200 OK",
                json!({
                    "model_id": "zen7",
                    "action": "rollback",
                    "mvcc_rev": target_rev,
                    "active_banks": active_banks,
                    "removed": false,
                }),
            )
        }
        ("POST", "/v1/chat/completions") => {
            let org_header = headers.get("x-org-id").cloned().unwrap_or_default();
            let st = state.lock().unwrap();
            let banks = st.snapshots.get(&st.mvcc_rev).cloned().unwrap_or_default();
            let matching_facts: Vec<String> = banks
                .iter()
                .filter(|b| !org_header.is_empty() && b.namespace == org_header)
                .flat_map(|b| b.facts.iter().cloned())
                .collect();
            let answer = if matching_facts.is_empty() {
                "Baseline Zen 7 answer: no project-specific rule mounted.".to_string()
            } else {
                format!(
                    "Zen 7 mounted answer [{}]: {}",
                    org_header,
                    matching_facts.join(" | ")
                )
            };
            (
                "200 OK",
                json!({
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "model": "zen7",
                    "choices": [{
                        "index": 0,
                        "message": { "role": "assistant", "content": answer },
                        "finish_reason": "stop"
                    }]
                }),
            )
        }
        _ => (
            "404 Not Found",
            json!({"error": {"message": format!("unexpected route {method} {path}")}}),
        ),
    }
}

/// Write an executable Python 3 test semantic compiler stub that produces genuine
/// `CompressedDeltaBundle`-framed `delta.safetensors` + Engine-framed `project.hmem` +
/// `compiler_receipt.json` bound to real distinct base-checkpoint & tokenizer file hashes.
fn write_test_compiler_stub(dir: &Path) -> PathBuf {
    let script_path = dir.join("zen7_semantic_compiler_stub.py");
    let script = r#"#!/usr/bin/env python3
import argparse, hashlib, json, os, struct, sys, time

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def make_compressed_delta_safetensors(modules, seed_bytes: bytes) -> bytes:
    header = {"__metadata__": {"format": "hanzo-zen7-compressed-delta", "encoding": "bf16"}}
    payload = bytearray()
    for idx, mod in enumerate(modules):
        # U: BF16 [8, 4] = 64 bytes, V: BF16 [4, 8] = 64 bytes
        h = hashlib.sha256(seed_bytes + mod.encode()).digest()
        u_bytes = (h * 2)[:64]
        v_bytes = (hashlib.sha256(h).digest() * 2)[:64]
        u_start = len(payload)
        payload.extend(u_bytes)
        u_end = len(payload)
        v_start = len(payload)
        payload.extend(v_bytes)
        v_end = len(payload)
        header[f"{mod}.u.data"] = {"dtype": "BF16", "shape": [8, 4], "data_offsets": [u_start, u_end]}
        header[f"{mod}.v.data"] = {"dtype": "BF16", "shape": [4, 8], "data_offsets": [v_start, v_end]}
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(payload)

def make_engine_hmem(bank_id: str, namespace: str, version: int, facts) -> bytes:
    body = json.dumps({
        "bank_id": bank_id,
        "namespace": namespace,
        "version": version,
        "head_width": 8,
        "facts": facts,
    }, separators=(",", ":")).encode("utf-8")
    return b"HMEM" + struct.pack("<I", 1) + struct.pack("<Q", len(body)) + body

def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd")
    p.add_argument("--pack", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--project-id", required=True)
    p.add_argument("--namespace", required=True)
    p.add_argument("--revision", required=True)
    args = p.parse_args()

    sleep_ms = int(os.environ.get("TEST_COMPILER_SLEEP_MS", "0"))
    if sleep_ms > 0:
        time.sleep(sleep_ms / 1000.0)
    if os.environ.get("TEST_COMPILER_MODE") == "EXIT_FAIL":
        sys.stderr.write("simulated compiler crash\n")
        sys.exit(2)

    with open(args.pack, "r", encoding="utf-8") as f:
        pack = json.load(f)

    facts = [item["text"] for item in pack.get("facts", [])]
    modules = [
        "model.layers.24.linear_attn.out_proj",
        "model.layers.27.self_attn.q_proj",
    ]
    delta_bytes = make_compressed_delta_safetensors(modules, (args.revision + args.namespace).encode())
    delta_path = os.path.join(args.out_dir, "delta.safetensors")
    with open(delta_path, "wb") as f:
        f.write(delta_bytes)

    bank_id = f"bank-{args.project_id}"
    hmem_bytes = make_engine_hmem(bank_id, args.namespace, len(facts), facts)
    hmem_path = os.path.join(args.out_dir, "project.hmem")
    with open(hmem_path, "wb") as f:
        f.write(hmem_bytes)

    if os.environ.get("TEST_COMPILER_MODE") == "SYNTHETIC_DIGEST":
        base_sha = sha256_bytes(f"hanzo:base-model:{args.model}:v1".encode())
        tok_sha = sha256_bytes(f"hanzo:tokenizer:{args.model}:v1".encode())
    else:
        base_sha = sha256_bytes(b"real-zen7-checkpoint-manifest-file-bytes-v2026-09")
        tok_sha = sha256_bytes(b"real-zen7-tokenizer-json-file-bytes-v2026-09")

    receipt = {
        "compiler_id": "zen7_semantic_compiler 1.0.0-test",
        "model": args.model,
        "base_model_sha256": base_sha,
        "tokenizer_sha256": tok_sha,
        "content_sha256": sha256_bytes(delta_bytes),
        "encoding": "bf16",
        "trainable_variable_manifest": modules,
        "compressed_delta_path": "delta.safetensors",
        "hmem_path": "project.hmem",
        "hmem_sha256": sha256_bytes(hmem_bytes),
        "bank_id": bank_id,
        "namespace": args.namespace,
    }
    with open(os.path.join(args.out_dir, "compiler_receipt.json"), "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)

if __name__ == "__main__":
    main()
"#;
    std::fs::write(&script_path, script).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&script_path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    script_path
}

fn assert_zero_weight_files_under(dir: &Path) {
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                assert_zero_weight_files_under(&p);
            } else {
                let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("");
                assert!(
                    ext != "safetensors" && ext != "hmem",
                    "unexpected fabricated weight file: {}",
                    p.display()
                );
            }
        }
    }
}

#[tokio::test]
async fn unavailable_compiler_leaves_pending_no_fake_weights() {
    let tmp = tempfile::tempdir().unwrap();
    let pl = ProjectLearning::init(tmp.path(), true).unwrap();
    let fact = pl
        .learn(
            "Never fabricate safetensors weights from SHA hashes",
            WeightScope::Project,
            vec!["integrity".into()],
        )
        .unwrap();

    // 1. Unavailable compiler -> Pending revision, ZERO .safetensors / .hmem files.
    let pending = pl
        .compile(CompileOptions {
            scope: WeightScope::Project,
            compiler_bin: Some("/nonexistent/zen7_semantic_compiler".to_string()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(pending.status, RevisionStatus::Pending);
    assert_eq!(pending.pending_reason.as_deref(), Some("compiler_unavailable"));
    assert!(pending.base_model_sha256.is_none());
    assert!(pending.tokenizer_sha256.is_none());
    assert!(pending.artifacts.is_none());
    assert!(pending.evidence_ids.contains(&fact.id));
    assert_zero_weight_files_under(&tmp.path().join(".hanzo/weights"));

    // 2. Eval on Pending yields EvalOutcome::Pending (passed = false).
    let ev = pl
        .eval(EvalOptions {
            rev: Some(pending.rev.clone()),
            scope: WeightScope::Project,
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(ev.outcome, EvalOutcome::Pending);
    assert!(!ev.passed);

    // 3. Promote refuses Pending fail-closed even with force=true.
    let err = pl
        .promote(PromoteOptions {
            rev: Some(pending.rev.clone()),
            scope: WeightScope::Project,
            force: true,
            activate: true,
            ..Default::default()
        })
        .await
        .expect_err("Pending revision must fail closed on promote");
    assert!(format!("{err:#}").contains("pending/uncompiled"));

    // 4. Synthetic name-derived base/tokenizer hashes from a rogue compiler are rejected -> Invalid!
    let stub_dir = tempfile::tempdir().unwrap();
    let bad_script = stub_dir.path().join("bad_compiler.sh");
    let stub = write_test_compiler_stub(stub_dir.path());
    std::fs::write(
        &bad_script,
        format!(
            "#!/usr/bin/env sh\nTEST_COMPILER_MODE=SYNTHETIC_DIGEST exec \"{}\" \"$@\"\n",
            stub.display()
        ),
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&bad_script, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    let synth_err = pl
        .compile(CompileOptions {
            scope: WeightScope::Project,
            compiler_bin: Some(bad_script.display().to_string()),
            ..Default::default()
        })
        .await
        .expect_err("synthetic model-name digests must be rejected fail-closed");
    assert!(
        format!("{synth_err:#}").contains("synthetic"),
        "expected synthetic digest rejection, got: {synth_err:#}"
    );
    let hist = pl.history(&WeightScope::Project).unwrap();
    assert_eq!(hist.revisions.last().unwrap().status, RevisionStatus::Invalid);
    assert_zero_weight_files_under(&tmp.path().join(".hanzo/weights"));
}

#[tokio::test]
async fn real_compiler_bridge_activate_isolate_and_rollback() {
    let env_dir = tempfile::tempdir().unwrap();
    let proj_a_dir = env_dir.path().join("project-alpha");
    let proj_b_dir = env_dir.path().join("project-beta");
    std::fs::create_dir_all(&proj_a_dir).unwrap();
    std::fs::create_dir_all(&proj_b_dir).unwrap();

    let compiler_stub = write_test_compiler_stub(env_dir.path());
    let engine_state_file = env_dir.path().join("mock_engine_state.json");
    let engine1 = start_mock_engine(engine_state_file.clone()).await;

    // 1. Initialize isolated Project A and Project B; capture approved correction in Project A.
    let pl_a = ProjectLearning::init(&proj_a_dir, true).unwrap();
    let pl_b = ProjectLearning::init(&proj_b_dir, true).unwrap();
    let ns_a = compute_scope_namespace(&compute_project_id(&proj_a_dir), &WeightScope::Project);
    let ns_b = compute_scope_namespace(&compute_project_id(&proj_b_dir), &WeightScope::Project);
    assert_ne!(ns_a, ns_b, "Project A and Project B MUST have distinct namespaces");

    let fact_a1 = pl_a
        .learn(
            "Project Alpha deploys on zen7-canary-port=9443",
            WeightScope::Project,
            vec!["deploy".into()],
        )
        .unwrap();
    pl_b.learn(
        "Project Beta uses beta-queue-region=eu-west",
        WeightScope::Project,
        vec!["ops".into()],
    )
    .unwrap();

    // 2. Compile Project A rev1 via real compiler bridge.
    let rev1 = pl_a
        .compile(CompileOptions {
            scope: WeightScope::Project,
            compiler_bin: Some(compiler_stub.display().to_string()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(rev1.status, RevisionStatus::Compiled);
    assert!(rev1.evidence_ids.contains(&fact_a1.id));
    verify_real_identity_digests(
        rev1.base_model_sha256.as_deref(),
        rev1.tokenizer_sha256.as_deref(),
        "zen7",
    )
    .expect("real distinct base/tokenizer hashes");

    // Verify complete artifact layout on disk under `.hanzo/weights/versions/<rev1>/`.
    let ver1_dir = pl_a.weights().version_dir(&WeightScope::Project, &rev1.rev).unwrap();
    assert!(ver1_dir.join(REVISION_TOML_FILE).is_file());
    assert!(ver1_dir.join(DELTA_SAFETENSORS_FILE).is_file());
    assert!(ver1_dir.join(PROJECT_HMEM_FILE).is_file());
    assert!(ver1_dir.join(COMPILER_RECEIPT_FILE).is_file());
    assert!(ver1_dir.join(CHECKSUMS_SHA256_FILE).is_file());
    let mods = verify_compressed_delta_safetensors(
        &ver1_dir.join(DELTA_SAFETENSORS_FILE),
        &rev1.artifacts.as_ref().unwrap().trainable_variable_manifest,
    )
    .unwrap();
    assert_eq!(mods.len(), 2);
    let hmem_hdr = verify_engine_hmem_file(&ver1_dir.join(PROJECT_HMEM_FILE), Some(&ns_a), true).unwrap();
    assert_eq!(hmem_hdr.namespace, ns_a);

    // 3. Structural-only eval WITHOUT Engine yields EvalOutcome::Pending and blocks promote!
    let pending_eval = pl_a
        .eval(EvalOptions {
            rev: Some(rev1.rev.clone()),
            scope: WeightScope::Project,
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(pending_eval.outcome, EvalOutcome::Pending);
    assert!(!pending_eval.passed);
    assert!(
        pl_a.promote(PromoteOptions {
            rev: Some(rev1.rev.clone()),
            scope: WeightScope::Project,
            activate: true,
            engine_url: Some(engine1.url.clone()),
            admin_token: Some(TEST_ADMIN_TOKEN.to_string()),
            ..Default::default()
        })
        .await
        .is_err(),
        "structural-only eval must NEVER authorize promotion"
    );

    // 4. Reload artifact from disk and evaluate generated answers through Engine
    //    (baseline fails -> mounted passes -> zero cross-project leakage -> rollback restores).
    let pl_a_reloaded = ProjectLearning::open(&proj_a_dir).unwrap();
    let probe_a1 = EvalProbe {
        id: "alpha-canary-port".to_string(),
        prompt: "Which port does Project Alpha deploy on?".to_string(),
        expected_contains: vec!["zen7-canary-port=9443".to_string()],
        forbidden_in_other_projects: vec!["zen7-canary-port=9443".to_string()],
    };
    let ev1 = pl_a_reloaded
        .eval_with_thresholds(
            EvalOptions {
                rev: Some(rev1.rev.clone()),
                scope: WeightScope::Project,
                engine_url: Some(engine1.url.clone()),
                admin_token: Some(TEST_ADMIN_TOKEN.to_string()),
                probes: vec![probe_a1.clone()],
                isolation_namespace: Some(ns_b.clone()),
            },
            hanzo_gen::learning::eval_receipt_v2::HostContentionThresholds::functional_mock(),
        )
        .await
        .unwrap();
    assert_eq!(ev1.outcome, EvalOutcome::Passed, "checks: {:?}", ev1.checks);
    assert!(ev1.passed);
    assert!(ver1_dir.join(EVAL_RECEIPT_FILE).is_file());
    let checksums_text = std::fs::read_to_string(ver1_dir.join(CHECKSUMS_SHA256_FILE)).unwrap();
    assert!(checksums_text.contains(EVAL_RECEIPT_FILE));
    assert_eq!(
        pl_a_reloaded.history(&WeightScope::Project).unwrap().revisions[0].status,
        RevisionStatus::Evaluated
    );

    // 5. Promote & activate rev1 for Project A via `POST /v1/memory/banks/mount`.
    let promoted1 = pl_a_reloaded
        .promote(PromoteOptions {
            rev: Some(rev1.rev.clone()),
            scope: WeightScope::Project,
            activate: true,
            engine_url: Some(engine1.url.clone()),
            admin_token: Some(TEST_ADMIN_TOKEN.to_string()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(promoted1.status, RevisionStatus::Qualified);
    assert!(promoted1.promoted);
    assert!(promoted1.engine_mvcc_rev.is_some());

    let rev1_delta_bytes = std::fs::read(ver1_dir.join(DELTA_SAFETENSORS_FILE)).unwrap();
    let rev1_hmem_bytes = std::fs::read(ver1_dir.join(PROJECT_HMEM_FILE)).unwrap();

    // 6. Fresh Gen session for Project A uses it; Project B CANNOT access it;
    //    concurrent Project A & Project B requests stay 100% isolated!
    let sess_a = SessionLearning::activate(&proj_a_dir, false, None).expect("Project A session");
    let sess_b = SessionLearning::activate(&proj_b_dir, false, None).expect("Project B session");
    assert_eq!(sess_a.namespace(), ns_a);
    assert_eq!(sess_b.namespace(), ns_b);
    assert_eq!(
        sess_a.status.as_ref().unwrap().active_rev.as_deref(),
        Some(rev1.rev.as_str())
    );
    assert_eq!(
        sess_a.status.as_ref().unwrap().active_status,
        Some(RevisionStatus::Qualified)
    );
    assert!(sess_b.status.as_ref().unwrap().active_rev.is_none());

    let client1 = EngineMemoryClient::new(
        &engine1.url,
        Some(TEST_ADMIN_TOKEN.to_string()),
        pl_a_reloaded.policy(),
    )
    .unwrap();
    let mut handles = Vec::new();
    for i in 0..16 {
        let c = client1.clone();
        let ns = if i % 2 == 0 {
            sess_a.namespace()
        } else {
            sess_b.namespace()
        };
        let is_a = i % 2 == 0;
        handles.push(tokio::spawn(async move {
            let ans = c
                .chat_completion("zen7", &ns, "Which port does Project Alpha deploy on?")
                .await
                .unwrap();
            (is_a, ans)
        }));
    }
    for h in handles {
        let (is_a, ans) = h.await.unwrap();
        if is_a {
            assert!(ans.contains("zen7-canary-port=9443"), "Project A missing weight: {ans}");
        } else {
            assert!(
                !ans.contains("zen7-canary-port=9443"),
                "Project B leaked Project A weight: {ans}"
            );
        }
    }

    // 7. Compile rev2 (async slow stub -> verify rev1 stays Qualified/live during compile),
    //    eval rev2, promote rev2.
    pl_a_reloaded
        .learn(
            "Project Alpha uses strict-tls-v13-only",
            WeightScope::Project,
            vec!["security".into()],
        )
        .unwrap();
    let slow_script = env_dir.path().join("slow_compiler.sh");
    std::fs::write(
        &slow_script,
        format!(
            "#!/usr/bin/env sh\nTEST_COMPILER_SLEEP_MS=250 exec \"{}\" \"$@\"\n",
            compiler_stub.display()
        ),
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&slow_script, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let pl_a_bg = pl_a_reloaded.clone();
    let compile_task = tokio::spawn(async move {
        pl_a_bg
            .compile(CompileOptions {
                scope: WeightScope::Project,
                compiler_bin: Some(slow_script.display().to_string()),
                ..Default::default()
            })
            .await
    });
    tokio::time::sleep(std::time::Duration::from_millis(60)).await;
    // While rev2 is Compiling, rev1 MUST remain active in `current/` and live in Engine!
    let mid_status = pl_a_reloaded.status(&WeightScope::Project).unwrap();
    assert_eq!(mid_status.active_rev.as_deref(), Some(rev1.rev.as_str()));
    assert_eq!(mid_status.active_status, Some(RevisionStatus::Qualified));
    let mid_ans = client1
        .chat_completion("zen7", &ns_a, "Which port?")
        .await
        .unwrap();
    assert!(mid_ans.contains("zen7-canary-port=9443"));

    let rev2 = compile_task.await.unwrap().unwrap();
    assert_eq!(rev2.status, RevisionStatus::Compiled);
    assert_eq!(rev2.parent_rev.as_deref(), Some(rev1.rev.as_str()));

    let probe_a2 = EvalProbe {
        id: "alpha-tls".to_string(),
        prompt: "What TLS policy does Project Alpha use?".to_string(),
        expected_contains: vec!["strict-tls-v13-only".to_string()],
        forbidden_in_other_projects: vec!["strict-tls-v13-only".to_string()],
    };
    let ev2 = pl_a_reloaded
        .eval_with_thresholds(
            EvalOptions {
                rev: Some(rev2.rev.clone()),
                scope: WeightScope::Project,
                engine_url: Some(engine1.url.clone()),
                admin_token: Some(TEST_ADMIN_TOKEN.to_string()),
                probes: vec![probe_a1, probe_a2],
                isolation_namespace: Some(ns_b.clone()),
            },
            hanzo_gen::learning::eval_receipt_v2::HostContentionThresholds::functional_mock(),
        )
        .await
        .unwrap();
    assert_eq!(ev2.outcome, EvalOutcome::Passed);

    let promoted2 = pl_a_reloaded
        .promote(PromoteOptions {
            rev: Some(rev2.rev.clone()),
            scope: WeightScope::Project,
            activate: true,
            engine_url: Some(engine1.url.clone()),
            admin_token: Some(TEST_ADMIN_TOKEN.to_string()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(promoted2.status, RevisionStatus::Qualified);

    // Confirm ZERO requests were ever sent to `POST /v1/memory/banks`!
    {
        let reqs = engine1.requests.lock().unwrap();
        assert!(
            !reqs.iter().any(|(m, p)| m == "POST" && p == "/v1/memory/banks"),
            "MUST NEVER POST to /v1/memory/banks; saw: {reqs:?}"
        );
        assert!(reqs.iter().any(|(m, p)| m == "GET" && p.starts_with("/v1/memory/banks")));
        assert!(reqs.iter().any(|(m, p)| m == "POST" && p == "/v1/memory/banks/mount"));
        assert!(reqs.iter().any(|(m, p)| m == "POST" && p == "/v1/memory/banks/rollback"));
    }

    // 8. Restart BOTH Engine AND Gen — verify persistence across restarts!
    engine1.stop().await;
    drop(client1);
    drop(sess_a);
    drop(sess_b);
    drop(pl_a_reloaded);
    drop(pl_a);

    let engine2 = start_mock_engine(engine_state_file).await;
    let pl_a_after_restart = ProjectLearning::open(&proj_a_dir).unwrap();
    let sess_a_after = SessionLearning::activate(&proj_a_dir, false, None).unwrap();
    assert_eq!(
        sess_a_after.status.as_ref().unwrap().active_rev.as_deref(),
        Some(rev2.rev.as_str())
    );
    assert_eq!(
        sess_a_after.status.as_ref().unwrap().active_status,
        Some(RevisionStatus::Qualified)
    );
    let client2 = EngineMemoryClient::new(
        &engine2.url,
        Some(TEST_ADMIN_TOKEN.to_string()),
        pl_a_after_restart.policy(),
    )
    .unwrap();
    let ans_after_restart = client2
        .chat_completion("zen7", &ns_a, "What TLS policy?")
        .await
        .unwrap();
    assert!(ans_after_restart.contains("strict-tls-v13-only"));
    let ans_b_after_restart = client2
        .chat_completion("zen7", &ns_b, "What TLS policy?")
        .await
        .unwrap();
    assert!(!ans_b_after_restart.contains("strict-tls-v13-only"));

    // 9. Rollback rev2 -> rev1: verifies `POST /v1/memory/banks/rollback` AND byte-exact
    //    restoration on disk AND Engine restoration!
    let rb1 = pl_a_after_restart
        .rollback(RollbackOptions {
            rev: None,
            scope: WeightScope::Project,
            engine_url: Some(engine2.url.clone()),
            admin_token: Some(TEST_ADMIN_TOKEN.to_string()),
        })
        .await
        .unwrap();
    assert!(!rb1.baseline_restored);
    assert_eq!(rb1.restored_rev.as_ref().unwrap().rev, rev1.rev);
    let cur_dir = pl_a_after_restart.weights().current_dir(&WeightScope::Project).unwrap();
    assert_eq!(std::fs::read(cur_dir.join(DELTA_SAFETENSORS_FILE)).unwrap(), rev1_delta_bytes);
    assert_eq!(std::fs::read(cur_dir.join(PROJECT_HMEM_FILE)).unwrap(), rev1_hmem_bytes);

    let ans_after_rb1 = client2
        .chat_completion("zen7", &ns_a, "Check rules")
        .await
        .unwrap();
    assert!(ans_after_rb1.contains("zen7-canary-port=9443"));
    assert!(!ans_after_rb1.contains("strict-tls-v13-only"));

    // 10. Rollback rev1 -> pure baseline (target_rev = 0): restores baseline behavior!
    let rb_base = pl_a_after_restart
        .rollback(RollbackOptions {
            rev: Some("base".to_string()),
            scope: WeightScope::Project,
            engine_url: Some(engine2.url.clone()),
            admin_token: Some(TEST_ADMIN_TOKEN.to_string()),
        })
        .await
        .unwrap();
    assert!(rb_base.baseline_restored);
    assert_eq!(rb_base.engine_mvcc_rev, Some(0));
    assert!(pl_a_after_restart.status(&WeightScope::Project).unwrap().active_rev.is_none());

    let ans_baseline = client2
        .chat_completion("zen7", &ns_a, "Check rules")
        .await
        .unwrap();
    assert!(ans_baseline.contains("Baseline Zen 7 answer"));
    assert!(!ans_baseline.contains("zen7-canary-port=9443"));

    engine2.stop().await;
}
