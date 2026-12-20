use std::sync::{Arc, Mutex};

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use super::*;

#[derive(Debug, Clone)]
struct CapturedReq {
    path: String,
    authorization: Option<String>,
    org: Option<String>,
}

async fn start_mock_zoo_server(
    captured: Arc<Mutex<Vec<CapturedReq>>>,
) -> (String, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let mut buf = [0u8; 8192];
            let n = stream.read(&mut buf).await.unwrap_or(0);
            if n == 0 {
                continue;
            }
            let raw = String::from_utf8_lossy(&buf[..n]);
            let mut lines = raw.lines();
            let first = lines.next().unwrap_or("");
            let path = first.split_whitespace().nth(1).unwrap_or("/").to_string();
            let mut auth = None;
            let mut org = None;
            for line in lines {
                if line.is_empty() {
                    break;
                }
                if let Some((k, v)) = line.split_once(':') {
                    if k.eq_ignore_ascii_case("authorization") {
                        auth = Some(v.trim().to_string());
                    } else if k.eq_ignore_ascii_case("x-org-id") {
                        org = Some(v.trim().to_string());
                    }
                }
            }
            captured.lock().unwrap().push(CapturedReq {
                path: path.clone(),
                authorization: auth.clone(),
                org,
            });

            let (status, body) = match path.as_str() {
                "/v1/zoo/health" => (
                    "200 OK",
                    r#"{"status":"ok","ok":true,"service":"zoo","version":"1.0.0"}"#,
                ),
                "/v1/zoo/overview" => (
                    "200 OK",
                    r#"{"status":"ok","network":"zoo.network","models":12,"datasets":8,"runs":42,"memory_banks":5,"federated_nodes":9,"chain_id":200200}"#,
                ),
                "/v1/zoo/models" => (
                    "200 OK",
                    r#"{"models":[{"id":"zen7","family":"zen","visibility":"public","context_window":200000}],"total":1}"#,
                ),
                "/v1/zoo/models/zen7" => (
                    "200 OK",
                    r#"{"id":"zen7","name":"Zen 7","family":"zen","visibility":"public","license":"Apache-2.0","context_window":200000}"#,
                ),
                "/v1/zoo/models/private-model" => {
                    if auth.as_deref() == Some("Bearer pq-valid-token") {
                        (
                            "200 OK",
                            r#"{"id":"private-model","visibility":"private"}"#,
                        )
                    } else {
                        (
                            "403 Forbidden",
                            r#"{"error":{"message":"private visibility gate: valid grant required"}}"#,
                        )
                    }
                }
                "/v1/zoo/datasets" => (
                    "200 OK",
                    r#"{"datasets":[{"id":"zoo-bench","visibility":"public","records":1024}],"total":1}"#,
                ),
                "/v1/zoo/runs" => (
                    "200 OK",
                    r#"{"runs":[{"id":"run-1","model":"zen7","status":"completed"}],"total":1}"#,
                ),
                "/v1/zoo/federated" => (
                    "200 OK",
                    r#"{"status":"active","active_nodes":6,"rounds":[{"id":"round-7","status":"open","participants":6,"model":"zen7"}]}"#,
                ),
                "/v1/zoo/chain" => (
                    "200 OK",
                    r#"{"network":"zoo-mainnet","chain_id":200200,"block_height":123456,"synced":true}"#,
                ),
                "/v1/zoo/memory-banks" => (
                    "200 OK",
                    r#"{"memory_banks":[{"id":"bank-modern","kind":"mem","visibility":"public","entries":256},{"id":"bank-compat","kind":"hmem_episodic","visibility":"public","entries":512}],"total":2}"#,
                ),
                "/v1/zoo/commons" => (
                    "200 OK",
                    r#"{"network":"zoo.network","items":[{"id":"commons-mem-1","title":"Open Reasoning Mem","kind":"mem","license":"CC-BY-4.0","visibility":"public"}],"total":1}"#,
                ),
                "/v1/zoo/models/missing" => (
                    "404 Not Found",
                    r#"{"error":"model not found"}"#,
                ),
                "/v1/zoo/models/bad-json" => ("200 OK", "{not-json"),
                _ => ("404 Not Found", r#"{"error":"unknown route"}"#),
            };

            let resp = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes()).await;
            let _ = stream.shutdown().await;
        }
    });
    (format!("http://{addr}"), handle)
}

#[tokio::test]
async fn zoo_client_deserializes_all_endpoints_and_mem_compat() {
    let captured = Arc::new(Mutex::new(Vec::new()));
    let (base, _srv) = start_mock_zoo_server(Arc::clone(&captured)).await;
    let client = ZooClient::new(
        format!("{base}/v1/"),
        Some("pq-valid-token".into()),
        Some("zoo".into()),
    )
    .unwrap();
    assert_eq!(client.base_url(), base);

    let health = client.health().await.unwrap();
    assert_eq!(health.status, "ok");
    assert_eq!(health.ok, Some(true));

    let ov = client.overview().await.unwrap();
    assert_eq!(ov.network.as_deref(), Some("zoo.network"));
    assert_eq!(ov.models, Some(12));
    assert_eq!(ov.memory_banks, Some(5));
    assert_eq!(ov.chain_id, Some(200200));

    let models = client.models().await.unwrap();
    assert_eq!(models.models.len(), 1);
    assert_eq!(models.models[0].id, "zen7");

    let one = client.model("zen7").await.unwrap();
    assert_eq!(one.license.as_deref(), Some("Apache-2.0"));

    let ds = client.datasets().await.unwrap();
    assert_eq!(ds.datasets[0].records, Some(1024));

    let runs = client.runs().await.unwrap();
    assert_eq!(runs.runs[0].id, "run-1");

    let fed = client.federated().await.unwrap();
    assert_eq!(fed.active_nodes, Some(6));
    assert_eq!(fed.rounds[0].participants, Some(6));

    let chain = client.chain().await.unwrap();
    assert_eq!(chain.chain_id, Some(200200));
    assert_eq!(chain.block_height, Some(123456));
    assert_eq!(chain.synced, Some(true));

    // Both canonical `"mem"` and wire-compat `"hmem_episodic"` deserialize to MemBankKind::Mem.
    let banks = client.memory_banks().await.unwrap();
    assert_eq!(banks.banks.len(), 2);
    assert_eq!(banks.banks[0].kind, Some(MemBankKind::Mem));
    assert_eq!(banks.banks[1].kind, Some(MemBankKind::Mem));
    assert_eq!(banks.banks[1].kind.as_ref().unwrap().as_str(), "mem");

    let commons = client.commons().await.unwrap();
    assert_eq!(commons.items[0].id, "commons-mem-1");

    let reqs = captured.lock().unwrap();
    assert_eq!(reqs.len(), 10);
    assert!(reqs.iter().all(|r| r.path.starts_with("/v1/zoo/")));
    assert!(reqs
        .iter()
        .all(|r| r.authorization.as_deref() == Some("Bearer pq-valid-token")));
    assert!(reqs.iter().all(|r| r.org.as_deref() == Some("zoo")));
}

#[tokio::test]
async fn zoo_client_fails_closed_on_403_404_and_decode_errors() {
    let captured = Arc::new(Mutex::new(Vec::new()));
    let (base, _srv) = start_mock_zoo_server(captured).await;
    let unauth = ZooClient::new(&base, None, None).unwrap();

    let err_403 = unauth.model("private-model").await.unwrap_err();
    assert!(
        matches!(err_403, ZooError::Forbidden { ref endpoint, ref message }
            if endpoint == "/v1/zoo/models/private-model" && message.contains("private visibility gate")),
        "expected Forbidden error, got {err_403:?}"
    );

    let err_404 = unauth.model("missing").await.unwrap_err();
    assert!(matches!(err_404, ZooError::NotFound { .. }), "got {err_404:?}");

    let err_decode = unauth.model("bad-json").await.unwrap_err();
    assert!(matches!(err_decode, ZooError::Decode { .. }), "got {err_decode:?}");

    let err_empty = unauth.model("   ").await.unwrap_err();
    assert!(matches!(err_empty, ZooError::InvalidInput(_)), "got {err_empty:?}");
}
