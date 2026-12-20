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
    http_builder(no_proxy, timeout)
        .build()
        .context("building HTTP client for native engine")
}

// Share the CA bundle and proxy configuration. The Eval client additionally
// prohibits redirects so a 307/308 cannot replay a start request.
pub(super) fn http_builder(no_proxy: bool, timeout: Duration) -> reqwest::ClientBuilder {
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
