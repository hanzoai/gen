//! Integration tests for Track B P0 convergence:
//! - Exact Engine #297 wire compatibility (`EngineActivateRequest`, `EngineDeactivateRequest`,
//!   `EngineIdentityResponse`, `eval_probe` + `x-hanzo-eval-probe-id`, `unmounted_hmem`).
//! - Native `SessionLearning::activate_and_restore` startup hook automatically restoring a
//!   qualified `CompressedDeltaBundle` revision and populating `verified_active_delta_sha256`.
//! - `startup_headers()` + `verify_served_response_headers(...)` wired into `infer_verified` and
//!   Gen's native minimal inference path (`run_native_minimal_turn`), failing closed on missing or
//!   mismatched `x-hanzo-delta-sha256`, unreachable Engine, or identity mismatch.
//! - `ProjectLearning::verify_live_engine` & `WeightsSubcommand::VerifyLive`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use hanzo_gen::embedded::minimal::{
    run_native_minimal_turn, MinimalPolicy, MinimalTurnParams,
};
use hanzo_gen::learning::{
    cli::{execute as execute_weights_cli, WeightsSubcommand},
    compute_project_id, save_project_config, sha256_bytes, verify_compressed_delta_safetensors,
    ArtifactKind, CompileOptions, EvalOptions, EvalOutcome, EvalProbe, ProjectLearning,
    PromoteOptions, RevisionStatus, SessionLearning, VerifyLiveOptions, WeightScope,
    DELTA_SAFETENSORS_FILE,
};
use hanzo_gen::backend::{Route, Routing};
use hanzo_gen::contract::HarnessProfile;
use hanzo_gen::Root;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::oneshot;

const ADMIN_TOKEN: &str = "p0-converge-engine-297-admin-secret";
const ORG_ID: &str = "hanzo-p0-org";
const BASE_SEED: &[u8] = b"zen7-p0-base-checkpoint-bytes-2026-12";
const TOK_SEED: &[u8] = b"zen7-p0-tokenizer-bytes-2026-12";

#[derive(Clone, Debug)]
struct Slot {
    org_id: String,
    project_id: String,
    revision: String,
    delta_sku: String,
    delta_sha256: String,
    learned_facts: Vec<String>,
}

#[derive(Clone, Debug)]
enum DigestOverride {
    Exact,
    Mismatch(String),
    Omit,
}

#[derive(Default)]
struct Engine297State {
    base_model_sha256: String,
    tokenizer_sha256: String,
    active_prod: BTreeMap<(String, String), Slot>,
    active_probes: BTreeMap<(String, String, String), Slot>,
    activate_payloads: Vec<(BTreeMap<String, String>, Value)>,
    deactivate_payloads: Vec<(BTreeMap<String, String>, Value)>,
    chat_headers: Vec<BTreeMap<String, String>>,
    digest_override: Option<DigestOverride>,
}

struct MockEngine297 {
    url: String,
    state: Arc<Mutex<Engine297State>>,
    shutdown: Option<oneshot::Sender<()>>,
    join: tokio::task::JoinHandle<()>,
}

impl MockEngine297 {
    async fn stop(mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
        let _ = self.join.await;
    }

    fn set_digest_override(&self, mode: DigestOverride) {
        self.state.lock().unwrap().digest_override = Some(mode);
    }

    fn set_base_sha(&self, sha: String) {
        self.state.lock().unwrap().base_model_sha256 = sha;
    }
}

async fn start_engine297(base_sha: String, tok_sha: String) -> MockEngine297 {
    let state = Arc::new(Mutex::new(Engine297State {
        base_model_sha256: base_sha,
        tokenizer_sha256: tok_sha,
        digest_override: Some(DigestOverride::Exact),
        ..Default::default()
    }));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, mut rx) = oneshot::channel::<()>();
    let st_loop = state.clone();
    let join = tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut rx => break,
                accepted = listener.accept() => {
                    let Ok((mut sock, _)) = accepted else { break };
                    let st = st_loop.clone();
                    tokio::spawn(async move {
                        let Some((method, raw_path, headers, body)) = read_http(&mut sock).await else { return };
                        let path = raw_path.split('?').next().unwrap_or(&raw_path).to_string();
                        let (status, extra_hdrs, resp) = handle(&st, &method, &path, &headers, &body);
                        let payload = serde_json::to_vec(&resp).unwrap();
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
    MockEngine297 {
        url: format!("http://{addr}"),
        state,
        shutdown: Some(tx),
        join,
    }
}

async fn read_http(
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
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = head.lines();
    let mut parts = lines.next()?.split_whitespace();
    let (method, path) = (parts.next()?.to_string(), parts.next()?.to_string());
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
    let start = header_end + 4;
    while buf.len() < start + content_len {
        let n = sock.read(&mut chunk).await.ok()?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
    }
    Some((
        method,
        path,
        headers,
        buf[start..(start + content_len).min(buf.len())].to_vec(),
    ))
}

fn extract_facts(path: &Path) -> Vec<String> {
    let Ok(bytes) = std::fs::read(path) else {
        return Vec::new();
    };
    if bytes.len() < 8 {
        return Vec::new();
    }
    let len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let Ok(hdr) = serde_json::from_slice::<Value>(&bytes[8..8 + len]) else {
        return Vec::new();
    };
    let raw = hdr
        .get("__metadata__")
        .and_then(|m| m.get("learned_facts"))
        .and_then(Value::as_str)
        .unwrap_or("[]");
    serde_json::from_str::<Vec<String>>(raw).unwrap_or_default()
}

fn reply_for_slot(
    slot: &Slot,
    override_mode: &Option<DigestOverride>,
) -> (&'static str, Vec<(String, String)>, Value) {
    let hdrs = match override_mode.as_ref().unwrap_or(&DigestOverride::Exact) {
        DigestOverride::Exact => vec![
            ("x-hanzo-delta-sha256".to_string(), slot.delta_sha256.clone()),
            ("x-hanzo-delta-sku".to_string(), slot.delta_sku.clone()),
        ],
        DigestOverride::Mismatch(bad) => vec![
            ("x-hanzo-delta-sha256".to_string(), bad.clone()),
            ("x-hanzo-delta-sku".to_string(), slot.delta_sku.clone()),
        ],
        DigestOverride::Omit => vec![("x-hanzo-delta-sku".to_string(), slot.delta_sku.clone())],
    };
    let content = format!(
        "Zen 7 Engine #297 adapted reply: {}",
        slot.learned_facts.join(" | ")
    );
    (
        "200 OK",
        hdrs,
        json!({
            "id": "chatcmpl-engine297",
            "object": "chat.completion",
            "model": slot.delta_sku,
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": content },
                "finish_reason": "stop"
            }]
        }),
    )
}

fn handle(
    state: &Arc<Mutex<Engine297State>>,
    method: &str,
    path: &str,
    headers: &BTreeMap<String, String>,
    body: &[u8],
) -> (&'static str, Vec<(String, String)>, Value) {
    let is_admin = headers
        .get("authorization")
        .and_then(|v| v.strip_prefix("Bearer "))
        .is_some_and(|tok| tok == ADMIN_TOKEN);

    match (method, path) {
        ("GET", "/v1/learning/identity") => {
            let st = state.lock().unwrap();
            let active_projects: Vec<Value> = st
                .active_prod
                .values()
                .map(|s| {
                    json!({
                        "project_id": s.project_id,
                        "org_id": s.org_id,
                        "namespace": format!("org/{}/project/{}", s.org_id, s.project_id),
                        "bank_id": "",
                        "revision": s.revision,
                        "model_id": "zen7",
                        "delta_sku": s.delta_sku,
                        "delta_sha256": s.delta_sha256,
                        "symbol_entries": 0,
                        "activated_at": "2026-12-15T00:00:00Z"
                    })
                })
                .collect();
            (
                "200 OK",
                vec![],
                json!({
                    "model_id": "zen7",
                    "loaded_models": ["zen7"],
                    "base_model_sha256": st.base_model_sha256,
                    "tokenizer_sha256": st.tokenizer_sha256,
                    "ple_supported": true,
                    "ple_head_width": 8,
                    "engine_version": "0.10.0-p0",
                    "active_projects": active_projects,
                }),
            )
        }
        ("POST", "/v1/learning/activate") => {
            if !is_admin {
                return ("401 Unauthorized", vec![], json!({"error": "unauthorized"}));
            }
            let req: Value = serde_json::from_slice(body).unwrap_or_default();
            let mut st = state.lock().unwrap();
            st.activate_payloads.push((headers.clone(), req.clone()));

            // Dense-only CompressedDeltaBundle MUST omit hmem_path!
            if req.get("hmem_path").is_some_and(|v| !v.is_null()) {
                return (
                    "400 Bad Request",
                    vec![],
                    json!({"error": "dense-only activate must omit hmem_path"}),
                );
            }
            let org_id = req["org_id"].as_str().unwrap_or("local").to_string();
            let project_id = req["project_id"].as_str().unwrap_or("").to_string();
            let revision = req["revision"].as_str().unwrap_or("").to_string();
            let mode = req["mode"].as_str().unwrap_or("activate");
            let delta_path = req["delta_path"].as_str().unwrap_or("");
            let expected_base = req["expected_base_model_sha256"].as_str().unwrap_or("");
            let expected_tok = req["expected_tokenizer_sha256"].as_str().unwrap_or("");
            if expected_base != st.base_model_sha256 || expected_tok != st.tokenizer_sha256 {
                return ("409 Conflict", vec![], json!({"error": "identity mismatch"}));
            }
            let p = Path::new(delta_path);
            let delta_bytes = std::fs::read(p).unwrap();
            let actual_sha = sha256_bytes(&delta_bytes);
            verify_compressed_delta_safetensors(p, &[]).unwrap();

            if mode == "eval_probe" {
                let probe_id = req["eval_probe_id"]
                    .as_str()
                    .unwrap_or("probe-generated")
                    .to_string();
                let delta_sku =
                    format!("eval:{probe_id}:org:{org_id}:project:{project_id}:rev:{revision}");
                let slot = Slot {
                    org_id: org_id.clone(),
                    project_id: project_id.clone(),
                    revision: revision.clone(),
                    delta_sku: delta_sku.clone(),
                    delta_sha256: actual_sha.clone(),
                    learned_facts: extract_facts(p),
                };
                st.active_probes
                    .insert((org_id.clone(), project_id.clone(), probe_id.clone()), slot);
                return (
                    "200 OK",
                    vec![],
                    json!({
                        "activated": true,
                        "mode": "eval_probe",
                        "org_id": org_id,
                        "project_id": project_id,
                        "revision": revision,
                        "model_id": "zen7",
                        "mvcc_rev": 1,
                        "delta_sku": delta_sku,
                        "delta_sha256": actual_sha,
                        "eval_probe_id": probe_id,
                        "verified_base_model_sha256": st.base_model_sha256,
                        "verified_tokenizer_sha256": st.tokenizer_sha256,
                        "server_receipt_verified": false
                    }),
                );
            }

            let delta_sku = format!("org:{org_id}:project:{project_id}:rev:{revision}");
            let slot = Slot {
                org_id: org_id.clone(),
                project_id: project_id.clone(),
                revision: revision.clone(),
                delta_sku: delta_sku.clone(),
                delta_sha256: actual_sha.clone(),
                learned_facts: extract_facts(p),
            };
            st.active_prod
                .insert((org_id.clone(), project_id.clone()), slot);
            (
                "200 OK",
                vec![],
                json!({
                    "activated": true,
                    "mode": "activate",
                    "org_id": org_id,
                    "project_id": project_id,
                    "revision": revision,
                    "model_id": "zen7",
                    "mvcc_rev": 2,
                    "delta_sku": delta_sku,
                    "delta_sha256": actual_sha,
                    "verified_base_model_sha256": st.base_model_sha256,
                    "verified_tokenizer_sha256": st.tokenizer_sha256,
                    "server_receipt_verified": true
                }),
            )
        }
        ("POST", "/v1/learning/deactivate") => {
            if !is_admin {
                return ("401 Unauthorized", vec![], json!({"error": "unauthorized"}));
            }
            let req: Value = serde_json::from_slice(body).unwrap_or_default();
            let mut st = state.lock().unwrap();
            st.deactivate_payloads.push((headers.clone(), req.clone()));
            let org_id = req["org_id"].as_str().unwrap_or("local").to_string();
            let project_id = req["project_id"].as_str().unwrap_or("").to_string();
            let removed = if let Some(pid) = req["eval_probe_id"].as_str() {
                st.active_probes
                    .remove(&(org_id.clone(), project_id.clone(), pid.to_string()))
            } else {
                st.active_prod.remove(&(org_id.clone(), project_id.clone()))
            };
            (
                "200 OK",
                vec![],
                json!({
                    "deactivated": true,
                    "org_id": org_id,
                    "project_id": project_id,
                    "unmounted_hmem": false,
                    "unmounted_bank": false,
                    "unmounted_delta": removed.is_some(),
                    "mvcc_rev": 0
                }),
            )
        }
        ("POST", "/v1/chat/completions") => {
            let req: Value = serde_json::from_slice(body).unwrap_or_default();
            let model = req["model"].as_str().unwrap_or("zen7");
            let org_id = headers.get("x-org-id").cloned().unwrap_or_default();
            let project_id = headers.get("x-project-id").cloned().unwrap_or_default();
            let probe_id = headers
                .get("x-hanzo-eval-probe-id")
                .or_else(|| headers.get("x-hanzo-eval-probe"))
                .cloned();
            let mut st = state.lock().unwrap();
            st.chat_headers.push(headers.clone());

            if model.contains(":project:") {
                return (
                    "403 Forbidden",
                    vec![],
                    json!({"error": "cross-project direct SKU blocked"}),
                );
            }
            if let Some(pid) = probe_id {
                if !is_admin {
                    return ("403 Forbidden", vec![], json!({"error": "eval_probe requires admin auth"}));
                }
                if let Some(slot) = st.active_probes.get(&(org_id, project_id, pid)) {
                    return reply_for_slot(slot, &st.digest_override);
                }
            } else if let Some(slot) = st.active_prod.get(&(org_id, project_id)) {
                return reply_for_slot(slot, &st.digest_override);
            }
            (
                "200 OK",
                vec![],
                json!({
                    "id": "chatcmpl-base",
                    "object": "chat.completion",
                    "model": "zen7",
                    "choices": [{
                        "index": 0,
                        "message": { "role": "assistant", "content": "Baseline answer." },
                        "finish_reason": "stop"
                    }]
                }),
            )
        }
        _ => ("404 Not Found", vec![], json!({"error": "not found"})),
    }
}

fn write_dense_compiler(dir: &Path) -> PathBuf {
    let script_path = dir.join("zen7_dense_p0_compiler.py");
    let script = r#"#!/usr/bin/env python3
import argparse, hashlib, json, os, struct

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def make_delta(modules, seed: bytes, facts) -> bytes:
    header = {
        "__metadata__": {
            "format": "hanzo-zen7-compressed-delta",
            "encoding": "int8",
            "learned_facts": json.dumps(facts, separators=(",", ":")),
        }
    }
    payload = bytearray()
    for mod in modules:
        h = hashlib.sha256(seed + mod.encode()).digest()
        for name, dtype, shape, raw in [
            (f"{mod}.u.q", "I8", [8, 4], h[:32]),
            (f"{mod}.u.scale", "F32", [8], struct.pack("<8f", *([0.05] * 8))),
            (f"{mod}.v.q", "I8", [4, 8], hashlib.sha256(h).digest()[:32]),
            (f"{mod}.v.scale", "F32", [4], struct.pack("<4f", *([0.05] * 4))),
        ]:
            start = len(payload)
            payload.extend(raw)
            header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(payload)]}
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(hb)) + hb + bytes(payload)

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
    delta_bytes = make_delta(modules, (args.revision + "|" + args.project_id).encode(), facts)
    with open(os.path.join(args.out_dir, "delta.safetensors"), "wb") as f:
        f.write(delta_bytes)
    receipt = {
        "compiler_id": "zen7_dense_p0_compiler 2.1.0",
        "model": args.model,
        "artifact_kind": "compressed_delta_bundle",
        "base_model_sha256": sha256_bytes(b"zen7-p0-base-checkpoint-bytes-2026-12"),
        "tokenizer_sha256": sha256_bytes(b"zen7-p0-tokenizer-bytes-2026-12"),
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

#[tokio::test]
async fn startup_auto_restore_engine297_wire_and_fail_closed_digest_verification() {
    let tmp = tempfile::tempdir().unwrap();
    let proj_dir = tmp.path().join("alpha-service");
    std::fs::create_dir_all(&proj_dir).unwrap();
    let compiler_bin = write_dense_compiler(tmp.path());

    let base_sha = sha256_bytes(BASE_SEED);
    let tok_sha = sha256_bytes(TOK_SEED);
    let engine1 = start_engine297(base_sha.clone(), tok_sha.clone()).await;

    let pl = ProjectLearning::init(&proj_dir, true)
        .unwrap()
        .with_org_id(ORG_ID);
    let mut cfg = pl.config().clone();
    cfg.learning.org_id = Some(ORG_ID.to_string());
    save_project_config(&proj_dir, &cfg).unwrap();
    let pid = compute_project_id(&proj_dir);

    let fact_text = "Alpha service telemetry pin is port=9444";
    pl.learn(fact_text, WeightScope::Project, vec!["telemetry".into()])
        .unwrap();

    // 1. Compile pure CompressedDeltaBundle, evaluate with isolated eval_probe_id, and promote.
    let rev = pl
        .compile(CompileOptions {
            scope: WeightScope::Project,
            compiler_bin: Some(compiler_bin.display().to_string()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(rev.artifact_kind, ArtifactKind::CompressedDeltaBundle);

    let probe = EvalProbe {
        id: "alpha-port".to_string(),
        prompt: "What port does Alpha service telemetry use?".to_string(),
        expected_contains: vec!["port=9444".to_string()],
        forbidden_in_other_projects: vec!["port=9444".to_string()],
    };
    let eval_rcpt = pl
        .eval_with_thresholds(
            EvalOptions {
                rev: Some(rev.rev.clone()),
                scope: WeightScope::Project,
                engine_url: Some(engine1.url.clone()),
                admin_token: Some(ADMIN_TOKEN.into()),
                probes: vec![probe],
                isolation_namespace: Some("proj_other_beta".to_string()),
            },
            hanzo_gen::learning::eval_receipt_v2::HostContentionThresholds::functional_mock(),
        )
        .await
        .unwrap();
    assert_eq!(eval_rcpt.outcome, EvalOutcome::Passed);

    let promoted = pl
        .promote(PromoteOptions {
            rev: Some(rev.rev.clone()),
            scope: WeightScope::Project,
            force: false,
            activate: true,
            engine_url: Some(engine1.url.clone()),
            admin_token: Some(ADMIN_TOKEN.into()),
        })
        .await
        .unwrap();
    assert_eq!(promoted.status, RevisionStatus::Qualified);
    let expected_delta_sha = sha256_bytes(
        &std::fs::read(
            pl.weights()
                .version_dir(&WeightScope::Project, &rev.rev)
                .unwrap()
                .join(DELTA_SAFETENSORS_FILE),
        )
        .unwrap(),
    );

    // Verify exact Engine #297 wire payloads sent during eval_probe + promote!
    {
        let st = engine1.state.lock().unwrap();
        assert_eq!(st.activate_payloads.len(), 2);
        let (eval_hdrs, eval_req) = &st.activate_payloads[0];
        assert_eq!(eval_req["mode"], "eval_probe");
        assert!(eval_req["eval_probe_id"].as_str().is_some_and(|s| s.starts_with("probe-")));
        assert!(eval_req.get("hmem_path").is_none(), "dense-only must omit hmem_path");
        assert!(eval_req["checksums_path"].as_str().is_some());
        assert_eq!(eval_req["expected_base_model_sha256"], base_sha);
        assert_eq!(eval_req["expected_tokenizer_sha256"], tok_sha);
        assert!(eval_hdrs.contains_key("x-hanzo-eval-probe-id"));

        let (_, act_req) = &st.activate_payloads[1];
        assert_eq!(act_req["mode"], "activate");
        assert!(act_req.get("eval_probe_id").is_none(), "activate must omit eval_probe_id");
        assert!(act_req.get("hmem_path").is_none(), "dense-only must omit hmem_path");
        assert!(act_req["eval_receipt_path"].as_str().is_some());
        assert!(act_req["checksums_path"].as_str().is_some());

        // Deactivate carried eval_probe_id and cleanly parsed unmounted_hmem + unmounted_delta.
        assert_eq!(st.deactivate_payloads.len(), 1);
        assert!(st.deactivate_payloads[0].1["eval_probe_id"].as_str().is_some());
    }
    engine1.stop().await;

    // 2. Fresh Engine #297 instance (empty memory) + native SessionLearning::activate_and_restore!
    let engine2 = start_engine297(base_sha.clone(), tok_sha.clone()).await;
    let sl = SessionLearning::activate_and_restore(
        &proj_dir,
        false,
        None,
        Some(&engine2.url),
        Some(ADMIN_TOKEN.into()),
    )
    .await
    .expect("SessionLearning active");

    assert!(sl.startup_restore_error.is_none());
    let restored = sl.startup_restore.as_ref().expect("startup_restore stored");
    assert!(restored.reactivated);
    assert_eq!(restored.rev.as_deref(), Some(rev.rev.as_str()));
    assert_eq!(restored.artifact_kind, Some(ArtifactKind::CompressedDeltaBundle));
    assert_eq!(
        sl.verified_active_delta_sha256.as_deref(),
        Some(expected_delta_sha.as_str())
    );
    let expected_sku = format!("org:{ORG_ID}:project:{pid}:rev:{}", rev.rev);
    assert_eq!(
        sl.verified_active_delta_sku.as_deref(),
        Some(expected_sku.as_str())
    );

    // Verify startup_headers() and apply_env() propagate exact authorized headers and env vars.
    let hdrs = sl.startup_headers();
    assert_eq!(hdrs.org_id, ORG_ID);
    assert_eq!(hdrs.project_id, pid);
    assert_eq!(
        hdrs.expected_delta_sha256.as_deref(),
        Some(expected_delta_sha.as_str())
    );
    assert_eq!(
        hdrs.active_delta_sku.as_deref(),
        Some(expected_sku.as_str())
    );
    assert_eq!(
        hdrs.http_headers(),
        vec![
            ("x-org-id".to_string(), ORG_ID.to_string()),
            ("x-project-id".to_string(), pid.clone()),
        ]
    );

    let mut cmd = tokio::process::Command::new("env");
    sl.apply_env(&proj_dir, &mut cmd);
    let env_map: BTreeMap<String, String> = cmd
        .as_std()
        .get_envs()
        .filter_map(|(k, v)| {
            Some((
                k.to_string_lossy().into_owned(),
                v?.to_string_lossy().into_owned(),
            ))
        })
        .collect();
    assert_eq!(env_map.get("HANZO_ORG_ID").map(String::as_str), Some(ORG_ID));
    assert_eq!(
        env_map.get("HANZO_PROJECT_ID").map(String::as_str),
        Some(pid.as_str())
    );
    assert_eq!(
        env_map.get("HANZO_ACTIVE_DELTA_SKU").map(String::as_str),
        Some(expected_sku.as_str())
    );
    assert_eq!(
        env_map
            .get("HANZO_EXPECTED_DELTA_SHA256")
            .map(String::as_str),
        Some(expected_delta_sha.as_str())
    );

    // 3. Verified inference succeeds with exact x-hanzo-delta-sha256 header.
    let reply = sl
        .infer_verified(&engine2.url, Some(ADMIN_TOKEN.into()), "Verify port")
        .await
        .unwrap();
    assert!(reply.content.contains("port=9444"));
    assert_eq!(
        reply.delta_sha256.as_deref(),
        Some(expected_delta_sha.as_str())
    );
    {
        let st = engine2.state.lock().unwrap();
        let last = st.chat_headers.last().unwrap();
        assert_eq!(last.get("x-org-id").map(String::as_str), Some(ORG_ID));
        assert_eq!(last.get("x-project-id").map(String::as_str), Some(pid.as_str()));
    }

    // Also test native minimal inference path (`run_native_minimal_turn`) with `learning: Some(&sl)`!
    let root_tmp = tempfile::tempdir().unwrap();
    let root = Root::at(root_tmp.path());
    let route = Route::Via(Routing::Gateway {
        api: engine2.url.clone(),
        token: ADMIN_TOKEN.to_string(),
        org: Some(ORG_ID.to_string()),
        model: "zen7".to_string(),
        small_fast_model: "zen7".to_string(),
        context_window: 1_000_000,
    });
    let ok_turn = run_native_minimal_turn(MinimalTurnParams {
        root: &root,
        cwd: &proj_dir,
        prompt: "What port does Alpha service telemetry use?",
        instructions: None,
        routing: &route,
        model: "zen7",
        effort: None,
        requested_profile: HarnessProfile::Minimal,
        resume_session_id: None,
        policy: MinimalPolicy::default(),
        cloud: None,
        cancel: None,
        learning: Some(&sl),
    })
    .await
    .unwrap();
    assert!(ok_turn.ok);
    assert!(ok_turn.text.as_deref().unwrap_or("").contains("port=9444"));

    // 4. FAIL CLOSED on mismatched x-hanzo-delta-sha256!
    let bad_sha = "f".repeat(64);
    assert!(sl
        .verify_served_response_headers([("x-hanzo-delta-sha256", bad_sha.as_str())])
        .is_err());
    engine2.set_digest_override(DigestOverride::Mismatch(bad_sha));
    assert!(sl
        .infer_verified(&engine2.url, Some(ADMIN_TOKEN.into()), "Verify mismatch")
        .await
        .is_err());
    assert!(run_native_minimal_turn(MinimalTurnParams {
        root: &root,
        cwd: &proj_dir,
        prompt: "Verify mismatch on native path",
        instructions: None,
        routing: &route,
        model: "zen7",
        effort: None,
        requested_profile: HarnessProfile::Minimal,
        resume_session_id: None,
        policy: MinimalPolicy::default(),
        cloud: None,
        cancel: None,
        learning: Some(&sl),
    })
    .await
    .is_err());

    // 5. FAIL CLOSED on missing x-hanzo-delta-sha256!
    assert!(sl
        .verify_served_response_headers(Vec::<(&str, &str)>::new())
        .is_err());
    engine2.set_digest_override(DigestOverride::Omit);
    assert!(sl
        .infer_verified(&engine2.url, Some(ADMIN_TOKEN.into()), "Verify missing")
        .await
        .is_err());
    assert!(run_native_minimal_turn(MinimalTurnParams {
        root: &root,
        cwd: &proj_dir,
        prompt: "Verify missing on native path",
        instructions: None,
        routing: &route,
        model: "zen7",
        effort: None,
        requested_profile: HarnessProfile::Minimal,
        resume_session_id: None,
        policy: MinimalPolicy::default(),
        cloud: None,
        cancel: None,
        learning: Some(&sl),
    })
    .await
    .is_err());

    // 6. ProjectLearning::verify_live_engine & WeightsSubcommand::VerifyLive succeed when Engine echoes exact digest!
    engine2.set_digest_override(DigestOverride::Exact);
    let report = pl
        .verify_live_engine(VerifyLiveOptions {
            scope: WeightScope::Project,
            engine_url: Some(engine2.url.clone()),
            admin_token: Some(ADMIN_TOKEN.into()),
            prompt: Some("Live verify port".to_string()),
        })
        .await
        .unwrap();
    assert!(report.digest_verified);
    assert_eq!(report.rev, rev.rev);
    assert_eq!(
        report.served_delta_sha256.as_deref(),
        Some(expected_delta_sha.as_str())
    );
    std::env::set_var("HANZO_MEMORY_ADMIN_TOKEN", ADMIN_TOKEN);
    let cli_out = execute_weights_cli(
        &proj_dir,
        WeightsSubcommand::VerifyLive {
            engine_url: Some(engine2.url.clone()),
            prompt: Some("CLI verify-live".to_string()),
            agent: None,
            scope: None,
            json: true,
        },
    )
    .await
    .unwrap();
    std::env::remove_var("HANZO_MEMORY_ADMIN_TOKEN");
    let parsed_cli: Value = serde_json::from_str(&cli_out).unwrap();
    assert_eq!(parsed_cli["digest_verified"], true);
    assert_eq!(parsed_cli["served_delta_sha256"], expected_delta_sha);

    // 7. FAIL CLOSED on Engine identity mismatch at startup: clears verified_active_delta_sha256 to None!
    engine2.set_base_sha("9".repeat(64));
    let sl_mismatch = SessionLearning::activate_and_restore(
        &proj_dir,
        false,
        None,
        Some(&engine2.url),
        Some(ADMIN_TOKEN.into()),
    )
    .await
    .unwrap();
    assert!(sl_mismatch.startup_restore.is_none());
    assert!(sl_mismatch.verified_active_delta_sha256.is_none());
    assert!(sl_mismatch.verified_active_delta_sku.is_none());
    assert!(sl_mismatch.startup_restore_error.is_some());
    assert!(sl_mismatch.startup_headers().expected_delta_sha256.is_none());

    // And fail closed on unreachable Engine!
    engine2.stop().await;
    let sl_down = SessionLearning::activate_and_restore(
        &proj_dir,
        false,
        None,
        Some("http://127.0.0.1:1"),
        Some(ADMIN_TOKEN.into()),
    )
    .await
    .unwrap();
    assert!(sl_down.startup_restore.is_none());
    assert!(sl_down.verified_active_delta_sha256.is_none());
    assert!(sl_down.startup_restore_error.is_some());
}
