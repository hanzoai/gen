//! HTTP and native ZAP endpoint resolution for the in-process Hanzo Gen engine.

use anyhow::{bail, Context, Result};
use std::time::Duration;

use crate::backend::{Route, Routing};
use crate::root::Root;
use crate::zap::{self, ZapAddr, ZapClient};

use super::shell::MinimalPolicy;

/// Build an HTTPS client that trusts Mozilla roots, OS native roots (via
/// `rustls-tls-native-roots`), Hanzo's local dev Root CA (`~/.hanzo/up/pki/ca.crt`),
/// and optional `HANZO_CA_BUNDLE` / `SSL_CERT_FILE` PEM bundles.
pub(crate) fn build_http_client(no_proxy: bool, timeout: Duration) -> Result<reqwest::Client> {
    let mut builder = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .read_timeout(timeout)
        .tcp_keepalive(Some(Duration::from_secs(30)))
        .pool_idle_timeout(Some(Duration::from_secs(60)))
        .http2_keep_alive_interval(Some(Duration::from_secs(30)))
        .http2_keep_alive_timeout(Duration::from_secs(10))
        .http2_keep_alive_while_idle(true)
        .user_agent(concat!("hanzo-gen/", env!("CARGO_PKG_VERSION")));
    if no_proxy {
        builder = builder.no_proxy().redirect(reqwest::redirect::Policy::none());
    }
    let mut ca_paths: Vec<std::path::PathBuf> = Vec::new();
    if let Some(ca) = crate::root::Root::user_pki_ca() {
        ca_paths.push(ca);
    }
    for env_key in ["HANZO_CA_BUNDLE", "SSL_CERT_FILE"] {
        if let Ok(p) = std::env::var(env_key) {
            let trimmed = p.trim();
            if !trimmed.is_empty() {
                ca_paths.push(std::path::PathBuf::from(trimmed));
            }
        }
    }
    for path in ca_paths {
        if let Ok(pem) = std::fs::read(&path) {
            if let Ok(certs) = reqwest::Certificate::from_pem_bundle(&pem) {
                for cert in certs {
                    builder = builder.add_root_certificate(cert);
                }
            }
        }
    }
    builder
        .build()
        .context("building HTTP client for native engine")
}

pub(super) enum InferenceTransport {
    Zap { client: ZapClient, target: String },
    Http { url: String },
}

pub(super) struct ResolvedEndpoint {
    pub(super) transport: InferenceTransport,
    pub(super) token: String,
    pub(super) org: Option<String>,
    pub(super) provider: String,
}

impl ResolvedEndpoint {
    pub(super) fn zap_client(&self) -> Option<&ZapClient> {
        match &self.transport {
            InferenceTransport::Zap { client, .. } => Some(client),
            InferenceTransport::Http { .. } => None,
        }
    }

    pub(super) fn describe(&self) -> String {
        match &self.transport {
            InferenceTransport::Zap { client, target } => format!("zap://{:?}{target}", client.addr()),
            InferenceTransport::Http { url } => url.clone(),
        }
    }

    pub(super) fn is_loopback_http(&self) -> bool {
        let InferenceTransport::Http { url } = &self.transport else {
            return false;
        };
        let Ok(parsed) = reqwest::Url::parse(url) else {
            return false;
        };
        let Some(host) = parsed.host_str() else {
            return false;
        };
        if host.eq_ignore_ascii_case("localhost") {
            return true;
        }
        host.trim_matches(['[', ']'])
            .parse::<std::net::IpAddr>()
            .map(|ip| ip.is_loopback())
            .unwrap_or(false)
    }
}

pub(super) fn resolve_endpoint(
    root: &Root,
    routing: &Route,
    policy: &MinimalPolicy,
) -> Result<ResolvedEndpoint> {
    match routing {
        Route::Via(Routing::Gateway {
            api, token, org, ..
        }) => {
            let trimmed = api.trim().trim_end_matches('/');
            if trimmed.is_empty() && policy.zap_addr.is_none() {
                bail!("native minimal harness failed closed: empty gateway API URL");
            }
            if let Some(zap_addr) = ZapAddr::discover(
                root,
                trimmed,
                policy.zap_addr.as_ref(),
                zap::env_zap_addr().as_deref(),
            )? {
                return Ok(ResolvedEndpoint {
                    transport: InferenceTransport::Zap {
                        client: ZapClient::new(zap_addr),
                        target: "/v1/chat/completions".to_string(),
                    },
                    token: token.clone(),
                    org: org.clone(),
                    provider: "hanzo-zap-minimal".to_string(),
                });
            }
            let url = if trimmed.ends_with("/v1") || trimmed.contains("/v1/") {
                format!("{trimmed}/chat/completions")
            } else {
                format!("{trimmed}/v1/chat/completions")
            };
            Ok(ResolvedEndpoint {
                transport: InferenceTransport::Http { url },
                token: token.clone(),
                org: org.clone(),
                provider: "hanzo-native-minimal".to_string(),
            })
        }
        // External third-party LLM provider APIs that do not speak ZAP stay strictly on HTTPS+JSON.
        Route::Via(Routing::OpenAI { key }) => {
            let base = policy
                .openai_base_url
                .as_deref()
                .unwrap_or("https://api.openai.com/v1")
                .trim_end_matches('/');
            Ok(ResolvedEndpoint {
                transport: InferenceTransport::Http {
                    url: format!("{base}/chat/completions"),
                },
                token: key.clone(),
                org: None,
                provider: "openai-native-minimal".to_string(),
            })
        }
        Route::Via(Routing::Anthropic { .. }) => {
            bail!(
                "native minimal harness failed closed: direct Anthropic route is not supported \
                 by the OpenAI-compatible native minimal engine (route through Hanzo gateway or OpenAI)"
            )
        }
        Route::FailClosed => {
            bail!(
                "native minimal harness failed closed: offline or missing credential for selected provider"
            )
        }
        Route::Inherit => {
            bail!(
                "native minimal harness failed closed: no authorized model route resolved \
                 (sign in with `hanzo auth login` or configure a local engine endpoint)"
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::store::{
        is_retryable_http_status, is_transient_zen_403, judge_response,
        send_http_with_backoff_headers,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn transient_zen_403_matches_only_reload_error_never_generic_forbidden() {
        assert!(!is_retryable_http_status(403));
        let zen_reload =
            r#"{"error":{"type":"zen_error","message":"The model could not serve this request"}}"#;
        assert!(is_transient_zen_403(403, zen_reload));
        assert!(judge_response(403, &[], zen_reload).transient);

        for non_retryable in [
            "Forbidden",
            r#"{"error":{"type":"forbidden","message":"Forbidden"}}"#,
            r#"{"error":{"type":"zen_error","message":"invalid api key"}}"#,
            r#"{"error":{"type":"auth_error","message":"The model could not serve this request"}}"#,
            r#"{"error":{"type":"auth_error","message":"zen_error could not serve this request"}}"#,
            r#"{"error":{"type":"zen_error","message":"could not serve this request"},"usage":{"total_tokens":5}}"#,
            r#"{"error":{"type":"zen_error","message":"could not serve this request"},"choices":[{}]}"#,
            r#"{"error":{"type":"zen_error","message":"could not serve this request"},"output":"partial"}"#,
            "zen_error could not serve this request",
        ] {
            assert!(!is_transient_zen_403(403, non_retryable), "{non_retryable}");
            assert!(
                !judge_response(403, &[], non_retryable).transient,
                "{non_retryable}"
            );
        }
        assert!(!is_transient_zen_403(401, zen_reload));
    }

    #[tokio::test]
    async fn send_http_retries_403_zen_error_but_fails_immediately_on_normal_403() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = Arc::clone(&hits);

        let srv = tokio::spawn(async move {
            let responses = [
                (
                    "403 Forbidden",
                    r#"{"error":{"type":"zen_error","message":"the model could not serve this request"}}"#,
                ),
                (
                    "200 OK",
                    r#"{"choices":[{"message":{"role":"assistant","content":"recovered"}}]}"#,
                ),
                (
                    "403 Forbidden",
                    r#"{"error":{"type":"forbidden","message":"Forbidden"}}"#,
                ),
            ];
            for (status, body) in responses {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = [0u8; 2048];
                let _ = stream.read(&mut buf).await;
                hits_srv.fetch_add(1, Ordering::SeqCst);
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes()).await;
            }
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let url = format!("http://{addr}/v1/chat/completions");

        // Transient 403 zen_error retries and recovers on attempt 2.
        let (code, text, _) = send_http_with_backoff_headers(
            &client,
            &url,
            "tok",
            None,
            &[],
            r#"{"model":"zen7"}"#,
            &[1, 1],
        )
        .await
        .unwrap();
        assert_eq!(code, 200);
        assert!(text.contains("recovered"));
        assert_eq!(hits.load(Ordering::SeqCst), 2);

        // Normal 403 Forbidden returns immediately on the first attempt without retry.
        let (code, text, _) = send_http_with_backoff_headers(
            &client,
            &url,
            "tok",
            None,
            &[],
            r#"{"model":"zen7"}"#,
            &[1, 1],
        )
        .await
        .unwrap();
        assert_eq!(code, 403);
        assert!(text.contains("Forbidden"));
        assert_eq!(hits.load(Ordering::SeqCst), 3);
        srv.abort();
    }
}
