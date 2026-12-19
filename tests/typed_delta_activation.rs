//! End-to-end acceptance tests for Track 13:
//! Typed `CompressedDeltaBundle` runtime activation (`/v1/learning/{identity,activate,deactivate}`),
//! strict dense-adapter isolation (403 Forbidden on cross-project SKU invocation), exact
//! `delta_sha256` inference verification, rollback to prior revision & baseline (`resident_bytes = 0`),
//! and fresh Engine + Gen restart reactivation (`reactivate_current_revision`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use hanzo_gen::learning::{
    compute_project_id, save_project_config, sha256_bytes, verify_compressed_delta_safetensors,
    ArtifactKind, CompileOptions, EngineMemoryClient, EvalOptions, EvalOutcome, EvalProbe,
    ProjectLearning, PromoteOptions, ReactivateOptions, RevisionMetadata, RevisionStatus,
    RollbackOptions, SessionLearning, WeightScope, WeightsManifest, DELTA_SAFETENSORS_FILE,
    EVAL_RECEIPT_FILE, MANIFEST_TOML_FILE, PROJECT_HMEM_FILE, REVISION_TOML_FILE,
};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::oneshot;

static CONTENTION_ENV_GUARD: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

const TEST_ADMIN_TOKEN: &str = "track13-typed-delta-admin-secret";
const TEST_ORG_ID: &str = "acme-robotics";
const BASE_CHECKPOINT_SEED: &[u8] = b"real-zen7-checkpoint-manifest-file-bytes-v2026-12";
const TOKENIZER_SEED: &[u8] = b"real-zen7-tokenizer-json-file-bytes-v2026-12";

#[derive(Clone, Debug)]
struct ActiveDeltaSlot {
    org_id: String,
    project_id: String,
    revision: String,
    model_id: String,
    delta_sku: String,
    delta_sha256: String,
    learned_facts: Vec<String>,
}

#[derive(Default)]
struct TypedEngineState {
    corrupt_after_deactivate: bool,
    corrupt_next_reply: bool,
    base_model_sha256: String,
    tokenizer_sha256: String,
    active_by_tenant: BTreeMap<(String, String), ActiveDeltaSlot>,
    resident_bytes_by_tenant: BTreeMap<(String, String), u64>,
}

struct TypedMockEngine {
    url: String,
    state: Arc<Mutex<TypedEngineState>>,
    requests: Arc<Mutex<Vec<(String, String)>>>,
    shutdown: Option<oneshot::Sender<()>>,
    join: tokio::task::JoinHandle<()>,
}

impl TypedMockEngine {
    async fn stop(mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
        let _ = self.join.await;
    }

    fn resident_bytes(&self, org_id: &str, project_id: &str) -> u64 {
        let st = self.state.lock().unwrap();
        *st.resident_bytes_by_tenant
            .get(&(org_id.to_string(), project_id.to_string()))
            .unwrap_or(&0)
    }

    fn memory_bank_mount_calls(&self) -> usize {
        self.requests
            .lock()
            .unwrap()
            .iter()
            .filter(|(m, p)| m == "POST" && p == "/v1/memory/banks/mount")
            .count()
    }
}

async fn start_typed_mock_engine() -> TypedMockEngine {
    let initial = TypedEngineState {
        base_model_sha256: sha256_bytes(BASE_CHECKPOINT_SEED),
        tokenizer_sha256: sha256_bytes(TOKENIZER_SEED),
        ..Default::default()
    };
    let state = Arc::new(Mutex::new(initial));
    let requests: Arc<Mutex<Vec<(String, String)>>> = Arc::new(Mutex::new(Vec::new()));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, mut rx) = oneshot::channel::<()>();

    let (st_loop, req_loop) = (state.clone(), requests.clone());
    let join = tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut rx => break,
                accepted = listener.accept() => {
                    let Ok((mut sock, _)) = accepted else { break };
                    let (st, rlog) = (st_loop.clone(), req_loop.clone());
                    tokio::spawn(async move {
                        let Some((method, raw_path, headers, body)) = read_http_request(&mut sock).await else { return };
                        let path = raw_path.split('?').next().unwrap_or(&raw_path).to_string();
                        rlog.lock().unwrap().push((method.clone(), path.clone()));
                        let (status, extra_hdrs, resp_json) = handle_request(&st, &method, &path, &headers, &body);
                        let payload = serde_json::to_vec(&resp_json).unwrap();
                        let mut head = format!(
                            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n",
                            payload.len()
                        );
                        for (k, v) in extra_hdrs {
                            head.push_str(&format!("{k}: {v}\r\n"));
                        }
                        head.push_str("Connection: close\r\n\r\n");
                        let _ = sock.write_all(head.as_bytes()).await;
                        let _ = sock.write_all(&payload).await;
                    });
                }
            }
        }
    });

    TypedMockEngine {
        url: format!("http://{addr}"),
        state,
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
        if n == 0 { return None; }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") { break pos; }
        if buf.len() > 2 * 1024 * 1024 { return None; }
    };
    let head_str = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = head_str.lines();
    let mut parts = lines.next()?.split_whitespace();
    let (method, path) = (parts.next()?.to_string(), parts.next()?.to_string());
    let mut headers = BTreeMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    let content_len: usize = headers.get("content-length").and_then(|s| s.parse().ok()).unwrap_or(0);
    let body_start = header_end + 4;
    while buf.len() < body_start + content_len {
        let n = sock.read(&mut chunk).await.ok()?;
        if n == 0 { break; }
        buf.extend_from_slice(&chunk[..n]);
    }
    Some((method, path, headers, buf[body_start..(body_start + content_len).min(buf.len())].to_vec()))
}

fn extract_safetensors_learned_facts(path: &Path) -> Vec<String> {
    let Ok(bytes) = std::fs::read(path) else { return Vec::new() };
    if bytes.len() < 8 { return Vec::new(); }
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let Ok(header) = serde_json::from_slice::<Value>(&bytes[8..8 + header_len]) else { return Vec::new() };
    let raw = header.get("__metadata__").and_then(|m| m.get("learned_facts")).and_then(Value::as_str).unwrap_or("[]");
    serde_json::from_str::<Vec<String>>(raw).unwrap_or_default()
}

fn delta_reply(slot: &ActiveDeltaSlot) -> (&'static str, Vec<(String, String)>, Value) {
    let answer = format!(
        "Zen 7 dense-delta answer [{}]: {}",
        slot.delta_sha256,
        slot.learned_facts.join(" | ")
    );
    (
        "200 OK",
        vec![
            ("x-hanzo-delta-sha256".to_string(), slot.delta_sha256.clone()),
            ("x-hanzo-delta-sku".to_string(), slot.delta_sku.clone()),
        ],
        json!({
            "id": "chatcmpl-typed-delta",
            "object": "chat.completion",
            "model": slot.delta_sku,
            "choices": [{ "index": 0, "message": { "role": "assistant", "content": answer }, "finish_reason": "stop" }]
        }),
    )
}

fn handle_request(
    state: &Arc<Mutex<TypedEngineState>>,
    method: &str,
    path: &str,
    headers: &BTreeMap<String, String>,
    body: &[u8],
) -> (&'static str, Vec<(String, String)>, Value) {
    let is_admin = headers
        .get("authorization")
        .and_then(|v| v.strip_prefix("Bearer "))
        .is_some_and(|tok| tok == TEST_ADMIN_TOKEN);

    match (method, path) {
        // Matches `hanzo-server-core/src/memory_banks.rs:135`: strictly rejects non-.hmem!
        ("POST", "/v1/memory/banks/mount") => {
            if !is_admin {
                return ("401 Unauthorized", vec![], json!({"error": {"message": "unauthorized"}}));
            }
            let req: Value = serde_json::from_slice(body).unwrap_or_default();
            let p = req.get("path").and_then(Value::as_str).unwrap_or("");
            if Path::new(p).extension().and_then(|e| e.to_str()) != Some("hmem") {
                return (
                    "400 Bad Request",
                    vec![],
                    json!({"error": {"message": format!("refusing to mount '{p}': memory bank file must have .hmem extension")}}),
                );
            }
            ("200 OK", vec![], json!({"model_id": "zen7", "action": "mount", "mvcc_rev": 1, "active_banks": 1}))
        }
        ("GET", "/v1/learning/identity") => {
            let caller_org = headers.get("x-org-id").cloned();
            let st = state.lock().unwrap();
            let active_projects: Vec<Value> = st
                .active_by_tenant
                .values()
                .filter(|slot| caller_org.as_deref().is_none_or(|o| o == slot.org_id))
                .map(|slot| json!({
                    "org_id": slot.org_id,
                    "project_id": slot.project_id,
                    "revision": slot.revision,
                    "model_id": slot.model_id,
                    "delta_sku": slot.delta_sku,
                    "delta_sha256": slot.delta_sha256,
                }))
                .collect();
            ("200 OK", vec![], json!({
                "model_id": "zen7",
                "loaded_models": ["zen7"],
                "base_model_sha256": st.base_model_sha256,
                "tokenizer_sha256": st.tokenizer_sha256,
                "active_projects": active_projects,
            }))
        }
        ("POST", "/v1/learning/activate") => {
            if !is_admin {
                return ("401 Unauthorized", vec![], json!({"error": {"message": "unauthorized"}}));
            }
            let req: Value = serde_json::from_slice(body).unwrap_or_default();
            let org_id = req.get("org_id").and_then(Value::as_str)
                .or_else(|| headers.get("x-org-id").map(String::as_str))
                .unwrap_or("local").to_string();
            let project_id = req.get("project_id").and_then(Value::as_str).unwrap_or("").to_string();
            let revision = req.get("revision").and_then(Value::as_str).unwrap_or("").to_string();
            let req_base = req.get("base_model_sha256").or_else(|| req.get("expected_base_model_sha256")).and_then(Value::as_str).unwrap_or("");
            let req_tok = req.get("tokenizer_sha256").or_else(|| req.get("expected_tokenizer_sha256")).and_then(Value::as_str).unwrap_or("");
            let delta_path = req.get("delta_path").and_then(Value::as_str).unwrap_or("");
            let declared_sha = req.get("delta_sha256").and_then(Value::as_str).unwrap_or("");

            if project_id.is_empty() || revision.is_empty() || delta_path.is_empty() {
                return ("400 Bad Request", vec![], json!({"error": {"message": "missing project_id, revision, or delta_path"}}));
            }
            if Path::new(delta_path).extension().and_then(|e| e.to_str()) != Some("safetensors") {
                return ("400 Bad Request", vec![], json!({"error": {"message": "delta_path must have .safetensors extension"}}));
            }
            let mut st = state.lock().unwrap();
            if req_base != st.base_model_sha256 || req_tok != st.tokenizer_sha256 {
                return ("409 Conflict", vec![], json!({"error": {"message": "base_model_sha256 or tokenizer_sha256 mismatch"}}));
            }
            let p = Path::new(delta_path);
            let Ok(delta_bytes) = std::fs::read(p) else {
                return ("400 Bad Request", vec![], json!({"error": {"message": "unreadable delta_path"}}));
            };
            let actual_sha = sha256_bytes(&delta_bytes);
            if !declared_sha.is_empty() && actual_sha != declared_sha {
                return ("422 Unprocessable Entity", vec![], json!({"error": {"message": "delta_sha256 mismatch"}}));
            }
            if let Err(e) = verify_compressed_delta_safetensors(p, &[]) {
                return ("422 Unprocessable Entity", vec![], json!({"error": {"message": format!("invalid CompressedDeltaBundle: {e}")}}));
            }
            let delta_sku = format!("org:{org_id}:project:{project_id}:rev:{revision}");
            let resident_bytes = delta_bytes.len() as u64;
            let slot = ActiveDeltaSlot {
                org_id: org_id.clone(),
                project_id: project_id.clone(),
                revision: revision.clone(),
                model_id: "zen7".to_string(),
                delta_sku: delta_sku.clone(),
                delta_sha256: actual_sha.clone(),
                learned_facts: extract_safetensors_learned_facts(p),
            };
            st.active_by_tenant.insert((org_id.clone(), project_id.clone()), slot);
            st.resident_bytes_by_tenant.insert((org_id.clone(), project_id.clone()), resident_bytes);

            ("200 OK", vec![], json!({
                "activated": true,
                "org_id": org_id,
                "project_id": project_id,
                "revision": revision,
                "model_id": "zen7",
                "delta_sku": delta_sku,
                "delta_sha256": actual_sha,
                "verified_base_model_sha256": st.base_model_sha256,
                "verified_tokenizer_sha256": st.tokenizer_sha256,
                "resident_bytes": resident_bytes,
            }))
        }
        ("POST", "/v1/learning/deactivate") => {
            if !is_admin {
                return ("401 Unauthorized", vec![], json!({"error": {"message": "unauthorized"}}));
            }
            let req: Value = serde_json::from_slice(body).unwrap_or_default();
            let org_id = req.get("org_id").and_then(Value::as_str)
                .or_else(|| headers.get("x-org-id").map(String::as_str))
                .unwrap_or("local").to_string();
            let project_id = req.get("project_id").and_then(Value::as_str)
                .or_else(|| headers.get("x-project-id").map(String::as_str))
                .unwrap_or("").to_string();
            let mut st = state.lock().unwrap();
            st.corrupt_next_reply = std::mem::take(&mut st.corrupt_after_deactivate);
            let removed = st.active_by_tenant.remove(&(org_id.clone(), project_id.clone()));
            st.resident_bytes_by_tenant.insert((org_id.clone(), project_id.clone()), 0);
            ("200 OK", vec![], json!({
                "deactivated": true,
                "org_id": org_id,
                "project_id": project_id,
                "unmounted_bank": false,
                "unmounted_delta": removed.is_some(),
                "mvcc_rev": 0,
                "resident_bytes": 0,
            }))
        }
        ("POST", "/v1/chat/completions") => {
            let req: Value = serde_json::from_slice(body).unwrap_or_default();
            let requested_model = req.get("model").and_then(Value::as_str).unwrap_or("zen7");
            let caller_org = headers.get("x-org-id").cloned().unwrap_or_default();
            let caller_project = headers.get("x-project-id").cloned().unwrap_or_default();

            let mut st = state.lock().unwrap();
            if requested_model.starts_with("org:") && requested_model.contains(":project:") {
                let owner_match = st.active_by_tenant.values().find(|slot| {
                    slot.delta_sku == requested_model
                        && slot.org_id == caller_org
                        && slot.project_id == caller_project
                });
                return match owner_match {
                    Some(slot) => delta_reply(slot),
                    None => (
                        "403 Forbidden",
                        vec![],
                        json!({"error": {"message": format!("forbidden: caller cannot access delta_sku `{requested_model}`")}}),
                    ),
                };
            }
            if !caller_org.is_empty() && !caller_project.is_empty() {
                if let Some(slot) = st.active_by_tenant.get(&(caller_org, caller_project)) {
                    let mut reply = delta_reply(slot);
                    if std::mem::take(&mut st.corrupt_next_reply) {
                        // Keep the correct answer and corrupt only the serving receipt.
                        reply.1[0].1 = "ab".repeat(32);
                    }
                    return reply;
                }
            }
            ("200 OK", vec![], json!({
                "id": "chatcmpl-baseline",
                "object": "chat.completion",
                "model": "zen7",
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": "Baseline Zen 7 answer: no dense delta active." },
                    "finish_reason": "stop"
                }]
            }))
        }
        _ => ("404 Not Found", vec![], json!({"error": {"message": format!("unexpected route {method} {path}")}})),
    }
}

/// Write a Python 3 compiler stub that produces a pure INT8 `CompressedDeltaBundle`
/// (`delta.safetensors` ONLY — ZERO `.hmem` files!).
fn write_pure_delta_compiler_stub(dir: &Path) -> PathBuf {
    let script_path = dir.join("zen7_dense_int8_compiler.py");
    let script = r#"#!/usr/bin/env python3
import argparse, hashlib, json, os, struct

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def make_int8_compressed_delta_safetensors(modules, seed_bytes: bytes, facts) -> bytes:
    header = {
        "__metadata__": {
            "format": "hanzo-zen7-compressed-delta",
            "encoding": "int8",
            "learned_facts": json.dumps(facts, separators=(",", ":")),
        }
    }
    payload = bytearray()
    for mod in modules:
        h = hashlib.sha256(seed_bytes + mod.encode()).digest()
        u_q = h[:32]
        u_scale = struct.pack("<8f", *([0.05] * 8))
        v_q = hashlib.sha256(h).digest()[:32]
        v_scale = struct.pack("<4f", *([0.05] * 4))
        for name, dtype, shape, raw in [
            (f"{mod}.u.q", "I8", [8, 4], u_q),
            (f"{mod}.u.scale", "F32", [8], u_scale),
            (f"{mod}.v.q", "I8", [4, 8], v_q),
            (f"{mod}.v.scale", "F32", [4], v_scale),
        ]:
            start = len(payload)
            payload.extend(raw)
            header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(payload)]}
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(payload)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd")
    for flag in ["--pack", "--out-dir", "--model", "--project-id", "--namespace", "--revision"]:
        p.add_argument(flag, required=True)
    args = p.parse_args()
    with open(args.pack, "r", encoding="utf-8") as f:
        pack = json.load(f)
    facts = [item["text"] for item in pack.get("facts", [])]
    modules = ["model.layers.24.linear_attn.out_proj", "model.layers.27.self_attn.q_proj"]
    seed = (args.revision + "|" + args.project_id + "|" + "|".join(facts)).encode()
    delta_bytes = make_int8_compressed_delta_safetensors(modules, seed, facts)
    with open(os.path.join(args.out_dir, "delta.safetensors"), "wb") as f:
        f.write(delta_bytes)
    receipt = {
        "compiler_id": "zen7_dense_int8_compiler 2.0.0-test",
        "model": args.model,
        "artifact_kind": "compressed_delta_bundle",
        "base_model_sha256": sha256_bytes(b"real-zen7-checkpoint-manifest-file-bytes-v2026-12"),
        "tokenizer_sha256": sha256_bytes(b"real-zen7-tokenizer-json-file-bytes-v2026-12"),
        "content_sha256": sha256_bytes(delta_bytes),
        "encoding": "int8",
        "trainable_variable_manifest": modules,
        "compressed_delta_path": "delta.safetensors",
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

fn init_org_project(dir: &Path, org_id: &str) -> ProjectLearning {
    std::fs::create_dir_all(dir).unwrap();
    let pl = ProjectLearning::init(dir, true).unwrap().with_org_id(org_id);
    let mut cfg = pl.config().clone();
    cfg.learning.org_id = Some(org_id.to_string());
    save_project_config(dir, &cfg).unwrap();
    pl
}

#[test]
fn legacy_revision_and_manifest_deserialize_with_defaults() {
    let legacy_rev: RevisionMetadata = toml::from_str(
        r#"
rev = "rev-0001-deadbeef"
status = "compiled"
created_at = "2026-12-01T00:00:00Z"
model = "zen7"
project_id = "proj_0123456789abcdef"
namespace = "proj_0123456789abcdef"
git_rev = "abc123"
scope = "project"
compiler = "legacy_compiler"
"#,
    )
    .unwrap();
    assert_eq!(legacy_rev.artifact_kind, ArtifactKind::CompressedDeltaBundle);
    assert!(legacy_rev.delta_sku.is_none() && legacy_rev.delta_sha256.is_none());
    assert!(legacy_rev.org_id.is_none());

    let legacy_manifest: WeightsManifest = toml::from_str(
        r#"
schema_version = 2
project_id = "proj_0123456789abcdef"
model = "zen7"
scope = "project"
"#,
    )
    .unwrap();
    assert_eq!(legacy_manifest.project_id, "proj_0123456789abcdef");
    assert!(legacy_manifest.org_id.is_none() && legacy_manifest.artifact_kind.is_none());
    assert!(legacy_manifest.delta_sku.is_none() && legacy_manifest.delta_sha256.is_none());
}

#[tokio::test]
async fn typed_compressed_delta_activation_isolation_rollback_and_restart() {
    let env_dir = tempfile::tempdir().unwrap();
    let proj_a_dir = env_dir.path().join("project-alpha");
    let proj_b_dir = env_dir.path().join("project-beta");
    let compiler_stub = write_pure_delta_compiler_stub(env_dir.path());
    let engine1 = start_typed_mock_engine().await;

    let pl_a = init_org_project(&proj_a_dir, TEST_ORG_ID);
    let _pl_b = init_org_project(&proj_b_dir, TEST_ORG_ID);
    let (pid_a, pid_b) = (compute_project_id(&proj_a_dir), compute_project_id(&proj_b_dir));
    assert_ne!(pid_a, pid_b);

    pl_a.learn(
        "Project Alpha routes telemetry through delta-collector-port=9777",
        WeightScope::Project,
        vec!["telemetry".into()],
    )
    .unwrap();

    // 1. Pure CompressedDeltaBundle revision (NO `.hmem` file!) declares `CompressedDeltaBundle`.
    let rev1 = pl_a
        .compile(CompileOptions {
            scope: WeightScope::Project,
            compiler_bin: Some(compiler_stub.display().to_string()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(rev1.status, RevisionStatus::Compiled);
    assert_eq!(rev1.artifact_kind, ArtifactKind::CompressedDeltaBundle);
    assert_eq!(rev1.org_id.as_deref(), Some(TEST_ORG_ID));
    assert_eq!(rev1.project_id, pid_a);

    let ver1_dir = pl_a.weights().version_dir(&WeightScope::Project, &rev1.rev).unwrap();
    let rev1_delta_path = ver1_dir.join(DELTA_SAFETENSORS_FILE);
    assert!(rev1_delta_path.is_file());
    assert!(!ver1_dir.join(PROJECT_HMEM_FILE).exists(), "pure delta bundle must have no .hmem");
    let rev1_delta_sha = sha256_bytes(&std::fs::read(&rev1_delta_path).unwrap());
    assert_eq!(rev1.delta_sha256.as_deref(), Some(rev1_delta_sha.as_str()));

    // Verify client AND mock Engine `/v1/memory/banks/mount` reject `.safetensors` (400 Bad Request).
    let client1 = EngineMemoryClient::new(&engine1.url, Some(TEST_ADMIN_TOKEN.into()), pl_a.policy()).unwrap();
    assert!(client1.mount_bank(&rev1_delta_path, Some("zen7"), &pid_a).await.is_err());
    assert_eq!(engine1.memory_bank_mount_calls(), 0);
    let bad_mount = reqwest::Client::builder().no_proxy().build().unwrap()
        .post(format!("{}/v1/memory/banks/mount", engine1.url))
        .bearer_auth(TEST_ADMIN_TOKEN)
        .json(&json!({ "path": rev1_delta_path.display().to_string(), "model": "zen7" }))
        .send().await.unwrap();
    assert_eq!(bad_mount.status().as_u16(), 400);

    // Eval & promote rev1 strictly via `/v1/learning/*`.
    let _env_guard = CONTENTION_ENV_GUARD.lock().await;
    let probe1 = EvalProbe {
        id: "alpha-telemetry".to_string(),
        prompt: "Which telemetry port does Project Alpha use?".to_string(),
        expected_contains: vec!["delta-collector-port=9777".to_string()],
        forbidden_in_other_projects: vec!["delta-collector-port=9777".to_string()],
    };
    let ev1 = pl_a
        .eval_with_thresholds(
            EvalOptions {
                rev: Some(rev1.rev.clone()),
                scope: WeightScope::Project,
                engine_url: Some(engine1.url.clone()),
                admin_token: Some(TEST_ADMIN_TOKEN.into()),
                probes: vec![probe1.clone()],
                isolation_namespace: Some(pid_b.clone()),
            },
            hanzo_gen::learning::eval_receipt_v2::HostContentionThresholds::functional_mock(),
        )
        .await
        .unwrap();
    assert_eq!(ev1.outcome, EvalOutcome::Passed, "checks: {:?}", ev1.checks);
    assert!(ev1.engine_evaluated);
    assert_eq!(ev1.verified_delta_sha256.as_deref(), Some(rev1_delta_sha.as_str()));
    let rcpt1_json: Value = serde_json::from_slice(
        &std::fs::read(ver1_dir.join(EVAL_RECEIPT_FILE)).unwrap(),
    )
    .unwrap();
    assert_eq!(rcpt1_json["outcome"], "passed");
    assert!(rcpt1_json.get("decision").is_none());
    assert_eq!(rcpt1_json["example_overlap_count"], 0);
    assert_eq!(rcpt1_json["host_contention_invalidated"], false);
    assert_eq!(rcpt1_json["dev_recall_score"], 1.0);
    assert_eq!(rcpt1_json["train_corpus_sha256"].as_str().map(str::len), Some(64));
    let manifest1_json: Value = serde_json::from_slice(
        &std::fs::read(ver1_dir.join("eval_dataset_manifest.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(manifest1_json["classification"], "project_independent");
    assert_eq!(
        manifest1_json["disjoint_from_train_corpus_sha256"],
        rcpt1_json["train_corpus_sha256"]
    );

    let promoted1 = pl_a
        .promote(PromoteOptions {
            rev: Some(rev1.rev.clone()),
            scope: WeightScope::Project,
            activate: true,
            engine_url: Some(engine1.url.clone()),
            admin_token: Some(TEST_ADMIN_TOKEN.into()),
            ..Default::default()
        })
        .await
        .unwrap();
    let expected_sku1 = format!("org:{TEST_ORG_ID}:project:{pid_a}:rev:{}", rev1.rev);
    assert_eq!(promoted1.status, RevisionStatus::Qualified);
    assert_eq!(promoted1.delta_sku.as_deref(), Some(expected_sku1.as_str()));
    assert_eq!(promoted1.delta_sha256.as_deref(), Some(rev1_delta_sha.as_str()));
    assert!(engine1.resident_bytes(TEST_ORG_ID, &pid_a) > 0);
    assert_eq!(engine1.memory_bank_mount_calls(), 1, "only our explicit raw 400 probe hit /v1/memory/banks/mount");

    // Verify revision.toml & manifest.toml persist all typed fields.
    let saved_rev1: RevisionMetadata =
        toml::from_str(&std::fs::read_to_string(ver1_dir.join(REVISION_TOML_FILE)).unwrap()).unwrap();
    assert_eq!(saved_rev1.artifact_kind, ArtifactKind::CompressedDeltaBundle);
    assert_eq!(saved_rev1.delta_sku.as_deref(), Some(expected_sku1.as_str()));
    assert_eq!(saved_rev1.delta_sha256.as_deref(), Some(rev1_delta_sha.as_str()));
    assert_eq!(saved_rev1.org_id.as_deref(), Some(TEST_ORG_ID));

    let saved_manifest: WeightsManifest = toml::from_str(
        &std::fs::read_to_string(pl_a.weights().store_dir(&WeightScope::Project).unwrap().join(MANIFEST_TOML_FILE)).unwrap(),
    )
    .unwrap();
    assert_eq!(saved_manifest.artifact_kind, Some(ArtifactKind::CompressedDeltaBundle));
    assert_eq!(saved_manifest.delta_sku.as_deref(), Some(expected_sku1.as_str()));
    assert_eq!(saved_manifest.delta_sha256.as_deref(), Some(rev1_delta_sha.as_str()));
    assert_eq!(saved_manifest.org_id.as_deref(), Some(TEST_ORG_ID));

    // 2. Fresh Gen session for Project A verifies exact `x-hanzo-delta-sha256` & learned answer.
    let sess_a = SessionLearning::activate(&proj_a_dir, false, None).unwrap();
    let sess_b = SessionLearning::activate(&proj_b_dir, false, None).unwrap();
    let reply_a = sess_a
        .infer_verified(&engine1.url, Some(TEST_ADMIN_TOKEN.into()), "Which telemetry port?")
        .await
        .unwrap();
    assert_eq!(reply_a.delta_sha256.as_deref(), Some(rev1_delta_sha.as_str()));
    assert!(reply_a.content.contains("delta-collector-port=9777"));

    // 3. Project B CANNOT access Project A's dense delta bundle (normal headers OR direct SKU -> 403!).
    let reply_b = sess_b
        .infer_verified(&engine1.url, Some(TEST_ADMIN_TOKEN.into()), "Which telemetry port?")
        .await
        .unwrap();
    assert!(reply_b.delta_sha256.is_none());
    assert!(!reply_b.content.contains("delta-collector-port=9777"));

    let (status_direct, reply_direct, err_body) = client1
        .chat_completion_raw_status(&expected_sku1, Some(TEST_ORG_ID), Some(&pid_b), "Leak port")
        .await
        .unwrap();
    assert_eq!(status_direct, 403, "Project B direct SKU invocation must return 403 ({err_body})");
    assert!(reply_direct.is_none());

    // 4. Concurrent Project A (adapted) and Project B (baseline) requests stay isolated.
    let mut handles = Vec::new();
    for i in 0..16 {
        let (c, is_a) = (client1.clone(), i % 2 == 0);
        let pid = if is_a { pid_a.clone() } else { pid_b.clone() };
        handles.push(tokio::spawn(async move {
            let reply = c.chat_completion_scoped("zen7", Some(TEST_ORG_ID), Some(&pid), "Port?").await.unwrap();
            (is_a, reply)
        }));
    }
    for h in handles {
        let (is_a, reply) = h.await.unwrap();
        if is_a {
            assert_eq!(reply.delta_sha256.as_deref(), Some(rev1_delta_sha.as_str()));
            assert!(reply.content.contains("delta-collector-port=9777"));
        } else {
            assert!(reply.delta_sha256.is_none());
            assert!(!reply.content.contains("delta-collector-port=9777"));
        }
    }

    // 5. Compile, eval, promote rev2.
    pl_a.learn(
        "Project Alpha enforces mtls-cipher=chacha20-poly1305",
        WeightScope::Project,
        vec!["security".into()],
    )
    .unwrap();
    let rev2 = pl_a
        .compile(CompileOptions {
            scope: WeightScope::Project,
            compiler_bin: Some(compiler_stub.display().to_string()),
            ..Default::default()
        })
        .await
        .unwrap();
    let ver2_dir = pl_a.weights().version_dir(&WeightScope::Project, &rev2.rev).unwrap();
    let rev2_delta_sha = sha256_bytes(&std::fs::read(ver2_dir.join(DELTA_SAFETENSORS_FILE)).unwrap());
    assert_ne!(rev2_delta_sha, rev1_delta_sha);

    let probe2 = EvalProbe {
        id: "alpha-mtls".to_string(),
        prompt: "What mTLS cipher does Project Alpha enforce?".to_string(),
        expected_contains: vec!["mtls-cipher=chacha20-poly1305".to_string()],
        forbidden_in_other_projects: vec!["mtls-cipher=chacha20-poly1305".to_string()],
    };
    engine1.state.lock().unwrap().corrupt_after_deactivate = true;
    let corrupted = pl_a
        .eval_with_thresholds(
            EvalOptions {
                rev: Some(rev2.rev.clone()),
                scope: WeightScope::Project,
                engine_url: Some(engine1.url.clone()),
                admin_token: Some(TEST_ADMIN_TOKEN.into()),
                probes: vec![probe1.clone(), probe2.clone()],
                isolation_namespace: Some(pid_b.clone()),
            },
            hanzo_gen::learning::eval_receipt_v2::HostContentionThresholds::functional_mock(),
        )
        .await
        .unwrap();
    assert_ne!(corrupted.outcome, EvalOutcome::Passed);
    assert!(corrupted.checks.iter().any(|c| c.name == "rollback_restoration" && !c.passed));

    let ev2 = pl_a
        .eval_with_thresholds(
            EvalOptions {
                rev: Some(rev2.rev.clone()),
                scope: WeightScope::Project,
                engine_url: Some(engine1.url.clone()),
                admin_token: Some(TEST_ADMIN_TOKEN.into()),
                probes: vec![probe1, probe2],
                isolation_namespace: Some(pid_b.clone()),
            },
            hanzo_gen::learning::eval_receipt_v2::HostContentionThresholds::functional_mock(),
        )
        .await
        .unwrap();
    assert_eq!(ev2.outcome, EvalOutcome::Passed, "checks: {:?}", ev2.checks);
    let promoted2 = pl_a
        .promote(PromoteOptions {
            rev: Some(rev2.rev.clone()),
            scope: WeightScope::Project,
            activate: true,
            engine_url: Some(engine1.url.clone()),
            admin_token: Some(TEST_ADMIN_TOKEN.into()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(promoted2.delta_sha256.as_deref(), Some(rev2_delta_sha.as_str()));

    // 6. Simulated Engine + Gen restart: fresh Engine starts empty, fresh Gen session calls
    //    `reactivate_current_revision`, restoring rev2's exact `delta_sha256`!
    engine1.stop().await;
    drop((client1, sess_a, sess_b));
    let engine2 = start_typed_mock_engine().await;
    assert_eq!(engine2.resident_bytes(TEST_ORG_ID, &pid_a), 0);

    let mut fresh_sess = SessionLearning::activate(&proj_a_dir, false, None).unwrap();
    let reactivated = fresh_sess
        .reactivate_current_revision(Some(&engine2.url), Some(TEST_ADMIN_TOKEN.into()))
        .await
        .unwrap();
    assert!(reactivated.reactivated);
    assert_eq!(reactivated.rev.as_deref(), Some(rev2.rev.as_str()));
    assert_eq!(reactivated.delta_sha256.as_deref(), Some(rev2_delta_sha.as_str()));
    assert!(engine2.resident_bytes(TEST_ORG_ID, &pid_a) > 0);

    let reply_restarted = fresh_sess
        .infer_verified(&engine2.url, Some(TEST_ADMIN_TOKEN.into()), "Check config")
        .await
        .unwrap();
    assert_eq!(reply_restarted.delta_sha256.as_deref(), Some(rev2_delta_sha.as_str()));
    assert!(reply_restarted.content.contains("mtls-cipher=chacha20-poly1305"));

    let pl_a_reopened = ProjectLearning::open(&proj_a_dir).unwrap();
    let re_idemp = pl_a_reopened
        .reactivate_current_revision(ReactivateOptions {
            scope: WeightScope::Project,
            engine_url: Some(engine2.url.clone()),
            admin_token: Some(TEST_ADMIN_TOKEN.into()),
        })
        .await
        .unwrap();
    assert!(re_idemp.reactivated);

    // 5b. Rollback rev2 -> rev1 restores rev1's exact `delta_sha256`; rollback -> `base`
    //     deactivates SKU (`unmounted_delta == true`, `resident_bytes == 0`) & baseline answers!
    let rb1 = pl_a_reopened
        .rollback(RollbackOptions {
            rev: None,
            scope: WeightScope::Project,
            engine_url: Some(engine2.url.clone()),
            admin_token: Some(TEST_ADMIN_TOKEN.into()),
        })
        .await
        .unwrap();
    assert!(!rb1.baseline_restored);
    assert_eq!(rb1.restored_rev.as_ref().unwrap().rev, rev1.rev);
    assert_eq!(rb1.delta_sha256.as_deref(), Some(rev1_delta_sha.as_str()));

    let client2 = EngineMemoryClient::new(&engine2.url, Some(TEST_ADMIN_TOKEN.into()), pl_a_reopened.policy()).unwrap();
    let reply_rb1 = client2.chat_completion_scoped("zen7", Some(TEST_ORG_ID), Some(&pid_a), "Check").await.unwrap();
    assert_eq!(reply_rb1.delta_sha256.as_deref(), Some(rev1_delta_sha.as_str()));
    assert!(reply_rb1.content.contains("delta-collector-port=9777"));
    assert!(!reply_rb1.content.contains("mtls-cipher=chacha20-poly1305"));

    let rb_base = pl_a_reopened
        .rollback(RollbackOptions {
            rev: Some("base".to_string()),
            scope: WeightScope::Project,
            engine_url: Some(engine2.url.clone()),
            admin_token: Some(TEST_ADMIN_TOKEN.into()),
        })
        .await
        .unwrap();
    assert!(rb_base.baseline_restored && rb_base.unmounted_delta);
    assert!(rb_base.delta_sku.is_none() && rb_base.delta_sha256.is_none());
    assert_eq!(engine2.resident_bytes(TEST_ORG_ID, &pid_a), 0);

    let reply_base = client2.chat_completion_scoped("zen7", Some(TEST_ORG_ID), Some(&pid_a), "Check").await.unwrap();
    assert!(reply_base.delta_sha256.is_none());
    assert!(reply_base.content.contains("Baseline Zen 7 answer"));
    assert!(!reply_base.content.contains("delta-collector-port=9777"));
    assert_eq!(engine2.memory_bank_mount_calls(), 0, "ZERO /v1/memory/banks/mount calls for pure CompressedDeltaBundle");

    engine2.stop().await;
}

#[tokio::test]
async fn overlap_and_host_contention_fail_closed_and_block_promotion() {
    let tmp = tempfile::tempdir().unwrap();
    let proj_dir = tmp.path().join("project_gamma");
    let compiler_stub = write_pure_delta_compiler_stub(tmp.path());
    let engine = start_typed_mock_engine().await;

    let pl = init_org_project(&proj_dir, TEST_ORG_ID);
    pl.learn(
        "Project Gamma enforces strict-audit-port=7788",
        WeightScope::Project,
        vec!["audit".into()],
    )
    .unwrap();

    let rev = pl
        .compile(CompileOptions {
            scope: WeightScope::Project,
            compiler_bin: Some(compiler_stub.display().to_string()),
            ..Default::default()
        })
        .await
        .unwrap();
    let ver_dir = pl.weights().version_dir(&WeightScope::Project, &rev.rev).unwrap();

    // 1. Overlapping probe (normalized copy of training fact) MUST fail closed and block promote.
    let dup_probe = EvalProbe {
        id: "gamma-dup".into(),
        prompt: "  project gamma enforces   STRICT-AUDIT-PORT=7788 ".into(),
        expected_contains: vec!["strict-audit-port=7788".into()],
        forbidden_in_other_projects: vec!["strict-audit-port=7788".into()],
    };
    let ev_dup = pl
        .eval_with_thresholds(
            EvalOptions {
                rev: Some(rev.rev.clone()),
                scope: WeightScope::Project,
                engine_url: Some(engine.url.clone()),
                admin_token: Some(TEST_ADMIN_TOKEN.into()),
                probes: vec![dup_probe],
                isolation_namespace: Some("proj_other".into()),
            },
            hanzo_gen::learning::eval_receipt_v2::HostContentionThresholds::functional_mock(),
        )
        .await
        .unwrap();
    assert_eq!(ev_dup.outcome, EvalOutcome::Failed);
    assert!(!ev_dup.passed);
    let dup_rcpt: Value =
        serde_json::from_slice(&std::fs::read(ver_dir.join(EVAL_RECEIPT_FILE)).unwrap()).unwrap();
    assert_eq!(dup_rcpt["example_overlap_count"], 1);
    assert_eq!(dup_rcpt["eval_population"], "project_dev_overlap");
    let dup_manifest: Value =
        serde_json::from_slice(&std::fs::read(ver_dir.join("eval_dataset_manifest.json")).unwrap())
            .unwrap();
    assert_eq!(dup_manifest["classification"], "dev_only");
    assert!(dup_manifest.get("disjoint_from_train_corpus_sha256").is_none());
    assert!(pl
        .promote(PromoteOptions {
            rev: Some(rev.rev.clone()),
            scope: WeightScope::Project,
            activate: true,
            engine_url: Some(engine.url.clone()),
            admin_token: Some(TEST_ADMIN_TOKEN.into()),
            ..Default::default()
        })
        .await
        .is_err());

    // 2. Host contention MUST yield `EvalOutcome::InvalidMeasurement` (`passed = false`) and block promote.
    let _env_guard = CONTENTION_ENV_GUARD.lock().await;
    let disjoint_probe = EvalProbe {
        id: "gamma-disjoint".into(),
        prompt: "Which audit port is enforced by Project Gamma?".into(),
        expected_contains: vec!["strict-audit-port=7788".into()],
        forbidden_in_other_projects: vec!["strict-audit-port=7788".into()],
    };
    std::env::set_var("HANZO_EVAL_FORCE_CONTENTION", "1");
    let ev_contended = pl
        .eval(EvalOptions {
            rev: Some(rev.rev.clone()),
            scope: WeightScope::Project,
            engine_url: Some(engine.url.clone()),
            admin_token: Some(TEST_ADMIN_TOKEN.into()),
            probes: vec![disjoint_probe],
            isolation_namespace: Some("proj_other".into()),
        })
        .await;
    std::env::remove_var("HANZO_EVAL_FORCE_CONTENTION");
    let ev_contended = ev_contended.unwrap();
    assert_eq!(ev_contended.outcome, EvalOutcome::InvalidMeasurement);
    assert!(!ev_contended.passed);
    let cont_rcpt: Value =
        serde_json::from_slice(&std::fs::read(ver_dir.join(EVAL_RECEIPT_FILE)).unwrap()).unwrap();
    assert_eq!(cont_rcpt["outcome"], "invalid_measurement");
    assert!(cont_rcpt.get("decision").is_none());
    assert_eq!(cont_rcpt["host_contention_invalidated"], true);
    assert_eq!(cont_rcpt["example_overlap_count"], 0);
    assert!(pl
        .promote(PromoteOptions {
            rev: Some(rev.rev.clone()),
            scope: WeightScope::Project,
            activate: true,
            engine_url: Some(engine.url.clone()),
            admin_token: Some(TEST_ADMIN_TOKEN.into()),
            ..Default::default()
        })
        .await
        .is_err());

    engine.stop().await;
}
