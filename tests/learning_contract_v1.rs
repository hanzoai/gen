//! Paired contract tests for `hanzoai/gen` <-> `hanzoai/engine` `/v1/learning/*` security:
//! - v2 HMAC-SHA256 authenticated qualification receipts bound to exact artifact bytes & model/tokenizer SHA-256
//! - Immutable evaluation dataset manifest (`eval_dataset_manifest.json`) & example-lineage disjointness
//! - Rejection of renamed/duplicated training examples, wrong evaluator key, or admin-forged receipts
//! - Preservation of measurable `dev_recall_score` alongside independent release controls
//! - Trusted gateway auth (`x-hanzo-gateway-auth`, `x-hanzo-authorized-projects`) and isolated `EvalProbe` headers

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

use hanzo_gen::learning::{
    compute_example_lineage_sha256, example_content_sha256, issue_authenticated_eval_receipt,
    sha256_bytes, verify_authenticated_eval_receipt, EngineLearningActivateRequest,
    EngineMemoryClient, EvalDatasetManifest, LearningPolicy,
};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

type HeaderRecord = (String, Option<String>, Option<String>, Option<String>, Option<String>);

#[derive(Default)]
struct RecordedRequests {
    headers: Vec<HeaderRecord>,
}

async fn read_http_request(stream: &mut tokio::net::TcpStream) -> Option<(String, HashMap<String, String>, Vec<u8>)> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut tmp).await.ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end - 4]);
    let mut lines = head.lines();
    let req_line = lines.next()?.to_string();
    let path = req_line.split_whitespace().nth(1).unwrap_or("/").to_string();
    let mut headers = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    let content_len: usize = headers
        .get("content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    while buf.len() < header_end + content_len {
        let n = stream.read(&mut tmp).await.ok()?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
    }
    let body = buf[header_end..buf.len().min(header_end + content_len)].to_vec();
    Some((path, headers, body))
}

async fn write_json_response(stream: &mut tokio::net::TcpStream, status: u16, reason: &str, payload: &Value) {
    let body = serde_json::to_vec(payload).unwrap();
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes()).await;
    let _ = stream.write_all(&body).await;
    let _ = stream.shutdown().await;
}

async fn spawn_contract_server() -> (String, Arc<Mutex<RecordedRequests>>) {
    let recorded = Arc::new(Mutex::new(RecordedRequests::default()));
    let state = recorded.clone();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let rec = state.clone();
            tokio::spawn(async move {
                let Some((path, headers, raw_body)) = read_http_request(&mut stream).await else {
                    return;
                };
                let body: Value = serde_json::from_slice(&raw_body).unwrap_or(Value::Null);
                let hdr = |k: &str| headers.get(k).cloned();
                match path.as_str() {
                    "/v1/learning/activate" => {
                        rec.lock().unwrap().headers.push((
                            "activate".into(),
                            hdr("x-org-id"),
                            hdr("x-project-id"),
                            hdr("x-hanzo-gateway-auth"),
                            hdr("x-hanzo-authorized-projects"),
                        ));
                        let probe_id = body
                            .get("eval_probe_id")
                            .and_then(Value::as_str)
                            .map(str::to_string);
                        write_json_response(
                            &mut stream,
                            200,
                            "OK",
                            &json!({
                                "activated": true,
                                "project_id": body["project_id"],
                                "org_id": body["org_id"],
                                "namespace": "org/org-alpha/project/proj-a",
                                "bank_id": "project-proj-a",
                                "revision": body["revision"],
                                "model_id": "zen7",
                                "mvcc_rev": 1,
                                "eval_probe_id": probe_id,
                                "server_receipt_verified": probe_id.is_none(),
                                "verified_base_model_sha256": body["expected_base_model_sha256"],
                                "verified_tokenizer_sha256": body["expected_tokenizer_sha256"],
                            }),
                        )
                        .await;
                    }
                    "/v1/learning/deactivate" => {
                        rec.lock().unwrap().headers.push((
                            "deactivate".into(),
                            hdr("x-org-id"),
                            hdr("x-project-id"),
                            hdr("x-hanzo-gateway-auth"),
                            hdr("x-hanzo-authorized-projects"),
                        ));
                        if body.get("eval_probe_id").and_then(Value::as_str) == Some("probe-fail") {
                            write_json_response(
                                &mut stream,
                                502,
                                "Bad Gateway",
                                &json!({ "deactivated": false, "error": "unmount failed" }),
                            )
                            .await;
                        } else {
                            write_json_response(
                                &mut stream,
                                200,
                                "OK",
                                &json!({
                                    "deactivated": true,
                                    "project_id": body["project_id"],
                                    "org_id": body["org_id"],
                                    "unmounted_bank": true,
                                    "unmounted_delta": false,
                                    "mvcc_rev": 2
                                }),
                            )
                            .await;
                        }
                    }
                    "/v1/chat/completions" => {
                        let probe = hdr("x-hanzo-eval-probe");
                        rec.lock().unwrap().headers.push((
                            format!("chat:{}", probe.as_deref().unwrap_or("prod")),
                            hdr("x-org-id"),
                            hdr("x-project-id"),
                            hdr("x-hanzo-gateway-auth"),
                            hdr("x-hanzo-authorized-projects"),
                        ));
                        let reply = match probe.as_deref() {
                            Some("probe-cand") => "candidate-probe-answer",
                            _ => "production-active-answer",
                        };
                        write_json_response(
                            &mut stream,
                            200,
                            "OK",
                            &json!({
                                "model": "zen7",
                                "choices": [{ "message": { "role": "assistant", "content": reply } }]
                            }),
                        )
                        .await;
                    }
                    _ => {
                        write_json_response(&mut stream, 404, "Not Found", &json!({ "error": "not found" })).await;
                    }
                }
            });
        }
    });

    (format!("http://{addr}"), recorded)
}

#[test]
fn v2_receipt_rejects_forged_admin_signed_and_renamed_training_lineage() {
    let eval_key = "dedicated-eval-key";
    let admin_key = "separate-admin-key";
    let base_sha = "1".repeat(64);
    let tok_sha = "2".repeat(64);
    let hmem_sha = "3".repeat(64);
    let delta_sha = "4".repeat(64);

    let train_fact = "Project Alpha routes telemetry through port 9443";
    let train_corpus_sha = sha256_bytes(train_fact.as_bytes());
    let train_hashes: BTreeSet<String> = [example_content_sha256(train_fact)].into_iter().collect();

    let clean_eval_hashes = vec![
        example_content_sha256("Independent holdout prompt 1"),
        example_content_sha256("Independent holdout prompt 2"),
    ];
    let clean_lineage = compute_example_lineage_sha256(&clean_eval_hashes);
    let clean_manifest = EvalDatasetManifest {
        schema_version: 1,
        dataset_id: "independent-controls-v1".into(),
        classification: "project_independent".into(),
        example_sha256s: clean_eval_hashes,
        disjoint_from_train_corpus_sha256: Some(train_corpus_sha.clone()),
    };
    let clean_manifest_bytes = serde_json::to_vec(&clean_manifest).unwrap();
    let clean_manifest_sha = sha256_bytes(&clean_manifest_bytes);

    let authentic = issue_authenticated_eval_receipt(
        eval_key,
        "rev-0001",
        "proj-a",
        Some("org-alpha"),
        "org/org-alpha/project/proj-a",
        "zen7",
        &base_sha,
        &tok_sha,
        "hanzo-engine-1.7.110",
        &hmem_sha,
        Some(&delta_sha),
        "project_independent_controls",
        &clean_manifest_sha,
        &clean_lineage,
        Some(&train_corpus_sha),
        0,
        Some(0.95),
        "passed",
        true,
        true,
        false,
    );
    verify_authenticated_eval_receipt(
        &authentic,
        eval_key,
        Some(&clean_manifest),
        Some(&clean_manifest_bytes),
        &train_hashes,
    )
    .expect("authentic v2 receipt with disjoint lineage passes");

    let admin_forged = issue_authenticated_eval_receipt(
        admin_key,
        "rev-0001",
        "proj-a",
        Some("org-alpha"),
        "org/org-alpha/project/proj-a",
        "zen7",
        &base_sha,
        &tok_sha,
        "hanzo-engine-1.7.110",
        &hmem_sha,
        Some(&delta_sha),
        "project_independent_controls",
        &clean_manifest_sha,
        &clean_lineage,
        Some(&train_corpus_sha),
        0,
        Some(0.95),
        "passed",
        true,
        true,
        false,
    );
    assert!(verify_authenticated_eval_receipt(
        &admin_forged,
        eval_key,
        Some(&clean_manifest),
        Some(&clean_manifest_bytes),
        &train_hashes,
    )
    .is_err());

    let contaminated_manifest = EvalDatasetManifest {
        schema_version: 1,
        dataset_id: "benign-renamed-controls".into(),
        classification: "project_independent".into(),
        example_sha256s: vec![
            example_content_sha256("Independent holdout prompt 1"),
            example_content_sha256("  PROJECT ALPHA  routes telemetry through port 9443 "),
        ],
        disjoint_from_train_corpus_sha256: Some(train_corpus_sha.clone()),
    };
    let cont_bytes = serde_json::to_vec(&contaminated_manifest).unwrap();
    let cont_sha = sha256_bytes(&cont_bytes);
    let cont_lineage = compute_example_lineage_sha256(&contaminated_manifest.example_sha256s);
    let contaminated_receipt = issue_authenticated_eval_receipt(
        eval_key,
        "rev-0001",
        "proj-a",
        Some("org-alpha"),
        "org/org-alpha/project/proj-a",
        "zen7",
        &base_sha,
        &tok_sha,
        "hanzo-engine-1.7.110",
        &hmem_sha,
        Some(&delta_sha),
        "benign_renamed_controls",
        &cont_sha,
        &cont_lineage,
        Some(&train_corpus_sha),
        0,
        Some(1.0),
        "passed",
        true,
        true,
        false,
    );
    assert!(verify_authenticated_eval_receipt(
        &contaminated_receipt,
        eval_key,
        Some(&contaminated_manifest),
        Some(&cont_bytes),
        &train_hashes,
    )
    .is_err());
}

#[tokio::test]
async fn gateway_auth_and_isolated_eval_probe_contract() {
    let (url, recorded) = spawn_contract_server().await;
    let policy = LearningPolicy::default();
    let client = EngineMemoryClient::new(&url, Some("admin-test".into()), &policy)
        .unwrap()
        .with_gateway_secret(Some("gw-test".into()))
        .with_authorized_projects(vec!["proj-a".into()]);

    let base_sha = "1".repeat(64);
    let tok_sha = "2".repeat(64);
    let probe_req = EngineLearningActivateRequest {
        org_id: Some("org-alpha".into()),
        project_id: "proj-a".into(),
        revision: "rev-0002".into(),
        model: Some("zen7".into()),
        bank_path: None,
        hmem_path: None,
        delta_path: None,
        base_model_sha256: base_sha.clone(),
        tokenizer_sha256: tok_sha.clone(),
        expected_base_model_sha256: base_sha,
        expected_tokenizer_sha256: tok_sha,
        delta_sha256: None,
        eval_receipt_path: None,
        eval_manifest_path: None,
        checksums_path: None,
        artifact_kind: None,
        mode: Some("eval_probe".into()),
        eval_probe_id: Some("probe-cand".into()),
    };
    let resp = client.activate_learning(&probe_req).await.unwrap();
    assert_eq!(resp.eval_probe_id.as_deref(), Some("probe-cand"));
    assert!(!resp.server_receipt_verified);

    let prod_reply = client
        .chat_completion_scoped("zen7", Some("org-alpha"), Some("proj-a"), "hello")
        .await
        .unwrap();
    assert_eq!(prod_reply.content, "production-active-answer");

    let probe_reply = client
        .chat_completion_with_probe("zen7", Some("org-alpha"), Some("proj-a"), "probe-cand", "hello")
        .await
        .unwrap();
    assert_eq!(probe_reply.content, "candidate-probe-answer");

    let deact = client
        .deactivate_eval_probe(Some("org-alpha"), "proj-a", "probe-cand", Some("zen7"))
        .await
        .unwrap();
    assert!(deact.deactivated);
    assert!(client
        .deactivate_eval_probe(Some("org-alpha"), "proj-a", "probe-fail", Some("zen7"))
        .await
        .is_err());

    let seen = recorded.lock().unwrap();
    assert!(seen.headers.len() >= 4);
    for (_, org, proj, gw, allow) in &seen.headers {
        assert_eq!(org.as_deref(), Some("org-alpha"));
        assert_eq!(proj.as_deref(), Some("proj-a"));
        assert_eq!(gw.as_deref(), Some("gw-test"));
        assert_eq!(allow.as_deref(), Some("proj-a"));
    }
}
