//! Pure-Rust cryptographic receipt uploader (`gen bench sync`).
//!
//! Replaces Python receipt upload scripts completely:
//! - Computes pure-Rust SHA-256 digests of benchmark artifacts & summary JSONs
//! - Resolves bearer token via `--token-cmd`, `HANZO_API_KEY`, or `<root>/.hanzo/link/token`
//!   (never hardcoding any secret!)
//! - Validates offline in `--dry-run` mode with deterministic receipt SHA-256
//! - Uploads to `POST /v1/research/artifacts` and `POST /v1/science/operations`
//!   with exponential backoff retries on transient HTTP 5xx / transport errors.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use base64::Engine as _;
use clap::Args;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::bench_suite::{sha256_file, sha256_hex};
use crate::embedded::minimal::transport::build_http_client;
use crate::exe;
use crate::Root;

/// Default Hanzo API base URL for research artifacts and science operations.
pub const DEFAULT_SCIENCE_BASE_URL: &str = "https://api.hanzo.ai";

/// CLI arguments for `gen bench sync`.
#[derive(Args, Debug, Clone)]
pub struct ScienceSyncArgs {
    /// Path to primary artifact file (e.g. benchmark JSONL or summary JSON)
    #[arg(long)]
    pub artifact: PathBuf,
    /// Optional companion summary JSON file
    #[arg(long)]
    pub summary: Option<PathBuf>,
    /// Unique experiment/run identifier
    #[arg(long)]
    pub run_id: String,
    /// Human-readable artifact/operation title
    #[arg(long)]
    pub title: Option<String>,
    /// Artifact kind tag (`snapshot`, `report`, `artifact`, `evidence`, `harness`, `manifest`, or `result`)
    #[arg(long, default_value = "evidence")]
    pub kind: String,
    /// Science operation kind (`design`, `execute`, `observe`, `score`, `aggregate`, `compare`, `infer`, `review`, `publish`)
    #[arg(long, default_value = "aggregate")]
    pub operation: String,

    /// Science study ID registered in Hanzo Science
    #[arg(long, default_value = "zen7-aa-index-v51")]
    pub study_id: String,
    /// Comma-separated or repeatable tags
    #[arg(long = "tag")]
    pub tags: Vec<String>,
    /// Target API base URL
    #[arg(
        long,
        env = "HANZO_API_BASE_URL",
        default_value = DEFAULT_SCIENCE_BASE_URL
    )]
    pub base_url: String,
    /// Shell command that prints the bearer token to stdout (optional)
    #[arg(long)]
    pub token_cmd: Option<String>,
    /// Optional explicit token file path (defaults to `~/.hanzo/link/token` via `Root`)
    #[arg(long)]
    pub token_file: Option<PathBuf>,
    /// Maximum retries on transient 5xx / transport errors
    #[arg(long, default_value_t = 3)]
    pub max_retries: usize,
    /// Base retry backoff in milliseconds (doubles each retry)
    #[arg(long, default_value_t = 250)]
    pub retry_backoff_ms: u64,
    /// HTTP request timeout in seconds
    #[arg(long, default_value_t = 30)]
    pub timeout_secs: u64,
    /// Validate payload schema & SHA-256 digests offline without making network calls
    #[arg(long, default_value_t = false)]
    pub dry_run: bool,
    /// Optional path to write the cryptographic receipt JSON
    #[arg(long)]
    pub out_receipt: Option<PathBuf>,
    /// Emit machine-readable JSON receipt to stdout
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub json: bool,
}

/// Resolved token metadata (secret value is never serialized!).
#[derive(Debug, Clone)]
pub struct ResolvedToken {
    pub value: Option<String>,
    pub source: String,
}

/// Cryptographic receipt emitted by `gen bench sync`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScienceSyncReceipt {
    pub schema: String,
    pub run_id: String,
    pub title: String,
    pub kind: String,
    pub operation: String,
    pub base_url: String,
    pub dry_run: bool,
    pub uploaded: bool,
    pub token_present: bool,
    pub token_source: String,
    pub artifact_name: String,
    pub artifact_bytes: u64,
    pub artifact_sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary_sha256: Option<String>,
    pub tags: Vec<String>,
    pub artifact_endpoint: String,
    pub operation_endpoint: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub remote_artifact_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub remote_operation_id: Option<String>,
    pub attempts_artifact: usize,
    pub attempts_operation: usize,
    pub receipt_sha256: String,
}

/// Resolve bearer token from `--token-cmd`, `HANZO_API_KEY`, `--token-file`, or `<root>/.hanzo/link/token`.
pub async fn resolve_bearer_token(
    token_cmd: Option<&str>,
    token_file: Option<&Path>,
    root: Option<&Root>,
) -> Result<ResolvedToken> {
    if let Some(cmd_str) = token_cmd.filter(|s| !s.trim().is_empty()) {
        let sh = exe::find("sh").unwrap_or_else(|| PathBuf::from("/bin/sh"));
        let out = exe::tokio_command(&sh)
            .arg("-c")
            .arg(cmd_str)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .output()
            .await
            .with_context(|| format!("running --token-cmd `{cmd_str}`"))?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr);
            bail!("--token-cmd failed ({:?}): {}", out.status.code(), err.trim());
        }
        let tok = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !tok.is_empty() {
            return Ok(ResolvedToken {
                value: Some(tok),
                source: "token_cmd".to_string(),
            });
        }
    }

    if let Ok(env_tok) = std::env::var("HANZO_API_KEY") {
        let tok = env_tok.trim().to_string();
        if !tok.is_empty() {
            return Ok(ResolvedToken {
                value: Some(tok),
                source: "env:HANZO_API_KEY".to_string(),
            });
        }
    }

    if let Some(explicit_file) = token_file {
        if explicit_file.is_file() {
            let tok = std::fs::read_to_string(explicit_file)
                .with_context(|| format!("reading token file {}", explicit_file.display()))?
                .trim()
                .to_string();
            if !tok.is_empty() {
                return Ok(ResolvedToken {
                    value: Some(tok),
                    source: "token_file".to_string(),
                });
            }
        }
    }

    if let Some(r) = root {
        let link_tok = r.hanzo().join("link").join("token");
        if link_tok.is_file() {
            let tok = std::fs::read_to_string(&link_tok)
                .with_context(|| format!("reading {}", link_tok.display()))?
                .trim()
                .to_string();
            if !tok.is_empty() {
                return Ok(ResolvedToken {
                    value: Some(tok),
                    source: "hanzo_link_token".to_string(),
                });
            }
        }
    }

    Ok(ResolvedToken {
        value: None,
        source: "none".to_string(),
    })
}

/// POST JSON with Bearer auth and exponential backoff retries on transient 5xx / transport errors.
async fn post_json_with_retry(
    client: &reqwest::Client,
    url: &str,
    bearer: &str,
    body: &Value,
    max_retries: usize,
    base_backoff_ms: u64,
) -> Result<(Value, usize)> {
    let mut attempts = 0usize;
    let total_tries = max_retries.saturating_add(1);
    let mut last_err = None;

    for attempt in 0..total_tries {
        attempts += 1;
        let resp = client
            .post(url)
            .bearer_auth(bearer)
            .json(body)
            .send()
            .await;

        match resp {
            Ok(r) => {
                let status = r.status();
                let text = r.text().await.unwrap_or_default();
                if status.is_success() {
                    let parsed = serde_json::from_str::<Value>(&text)
                        .unwrap_or_else(|_| json!({ "raw": text }));
                    return Ok((parsed, attempts));
                }
                if status.is_server_error() && attempt + 1 < total_tries {
                    last_err = Some(anyhow!("HTTP {} from {url}: {text}", status.as_u16()));
                } else {
                    bail!("HTTP {} from {url}: {text}", status.as_u16());
                }
            }
            Err(e) => {
                if attempt + 1 < total_tries {
                    last_err = Some(anyhow!("transport error posting {url}: {e}"));
                } else {
                    return Err(e).with_context(|| format!("posting {url}"));
                }
            }
        }

        let shift = (attempt as u32).min(6);
        let delay_ms = base_backoff_ms.saturating_mul(1u64 << shift);
        tokio::time::sleep(Duration::from_millis(delay_ms)).await;
    }

    Err(last_err.unwrap_or_else(|| anyhow!("failed posting {url} after {attempts} attempts")))
}

/// Build deterministic SHA-256 receipt over the canonical receipt fields (excluding volatile upload IDs).
#[allow(clippy::too_many_arguments)]
fn compute_receipt_sha256(
    run_id: &str,
    title: &str,
    kind: &str,
    operation: &str,
    artifact_name: &str,
    artifact_bytes: u64,
    artifact_sha256: &str,
    summary_sha256: Option<&str>,
    tags: &[String],
) -> String {
    let canonical = json!({
        "schema": "hanzo.gen.bench.science_sync.v1",
        "run_id": run_id,
        "title": title,
        "kind": kind,
        "operation": operation,
        "artifact_name": artifact_name,
        "artifact_bytes": artifact_bytes,
        "artifact_sha256": artifact_sha256,
        "summary_sha256": summary_sha256,
        "tags": tags,
    });
    let bytes = serde_json::to_vec(&canonical).unwrap_or_default();
    sha256_hex(&bytes)
}

/// Core receipt builder & uploader (testable directly against mock HTTP servers).
pub async fn execute_science_sync(
    args: &ScienceSyncArgs,
    root: Option<&Root>,
) -> Result<ScienceSyncReceipt> {
    if !args.artifact.is_file() {
        bail!("artifact file does not exist: {}", args.artifact.display());
    }
    let meta = std::fs::metadata(&args.artifact)
        .with_context(|| format!("stat artifact {}", args.artifact.display()))?;
    let artifact_bytes = meta.len();
    let artifact_sha256 = sha256_file(&args.artifact)?;
    let artifact_name = args
        .artifact
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact")
        .to_string();

    let (summary_sha256, summary_val) = if let Some(sum_path) = &args.summary {
        let sha = sha256_file(sum_path)?;
        let raw = std::fs::read_to_string(sum_path)
            .with_context(|| format!("reading summary {}", sum_path.display()))?;
        let val: Value = serde_json::from_str(&raw)
            .with_context(|| format!("parsing summary JSON {}", sum_path.display()))?;
        (Some(sha), Some(val))
    } else {
        (None, None)
    };

    let title = args
        .title
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| format!("{} ({})", args.run_id, args.kind));

    let base_url = args.base_url.trim().trim_end_matches('/').to_string();
    let artifact_endpoint = format!("{base_url}/v1/research/artifacts");
    let operation_endpoint = format!("{base_url}/v1/science/operations");

    let token = resolve_bearer_token(
        args.token_cmd.as_deref(),
        args.token_file.as_deref(),
        root,
    )
    .await?;

    let receipt_sha256 = compute_receipt_sha256(
        &args.run_id,
        &title,
        &args.kind,
        &args.operation,
        &artifact_name,
        artifact_bytes,
        &artifact_sha256,
        summary_sha256.as_deref(),
        &args.tags,
    );

    let raw_artifact_bytes = std::fs::read(&args.artifact)
        .with_context(|| format!("reading artifact {}", args.artifact.display()))?;
    let content_b64 = base64::engine::general_purpose::STANDARD.encode(&raw_artifact_bytes);
    let media_type = if artifact_name.ends_with(".jsonl") || artifact_name.ends_with(".ndjson") {
        "application/x-ndjson"
    } else if artifact_name.ends_with(".json") {
        "application/json"
    } else {
        "application/octet-stream"
    };

    let api_kind = match args.kind.as_str() {
        "snapshot" | "report" | "artifact" | "evidence" | "harness" | "manifest" | "result" => {
            args.kind.as_str()
        }
        _ => "result",
    };
    let artifact_payload = json!({
        "schema": "hanzo.research.artifact.v1",
        "run_id": args.run_id,
        "title": title,
        "kind": api_kind,
        "visibility": "private",
        "publishable": false,
        "media_type": media_type,
        "sha256": artifact_sha256,
        "content": content_b64,
        "artifact_name": artifact_name,
        "artifact_bytes": artifact_bytes,
        "artifact_sha256": artifact_sha256,
        "summary_sha256": summary_sha256,
        "summary": summary_val,
        "tags": args.tags,
        "receipt_sha256": receipt_sha256,
    });

    if args.dry_run {
        return Ok(ScienceSyncReceipt {
            schema: "hanzo.gen.bench.science_sync.v1".to_string(),
            run_id: args.run_id.clone(),
            title,
            kind: args.kind.clone(),
            operation: args.operation.clone(),
            base_url,
            dry_run: true,
            uploaded: false,
            token_present: token.value.is_some(),
            token_source: token.source,
            artifact_name,
            artifact_bytes,
            artifact_sha256,
            summary_sha256,
            tags: args.tags.clone(),
            artifact_endpoint,
            operation_endpoint,
            remote_artifact_id: None,
            remote_operation_id: None,
            attempts_artifact: 0,
            attempts_operation: 0,
            receipt_sha256,
        });
    }

    let bearer = token.value.ok_or_else(|| {
        anyhow!(
            "no bearer token available for live sync: pass --token-cmd, set HANZO_API_KEY, or sign in (`~/.hanzo/link/token`)"
        )
    })?;

    let client = build_http_client(false, Duration::from_secs(args.timeout_secs.max(1)))?;
    let (art_resp, attempts_artifact) = post_json_with_retry(
        &client,
        &artifact_endpoint,
        &bearer,
        &artifact_payload,
        args.max_retries,
        args.retry_backoff_ms,
    )
    .await?;

    let remote_artifact_id = art_resp
        .get("id")
        .or_else(|| art_resp.get("artifact_id"))
        .and_then(Value::as_str)
        .map(ToString::to_string);

    let op_kind = match args.operation.as_str() {
        "design" | "execute" | "observe" | "score" | "aggregate" | "compare" | "infer"
        | "review" | "publish" => args.operation.as_str(),
        _ => "aggregate",
    };
    let surface = match op_kind {
        "observe" => "/v1/o11y",
        "score" => "/v1/eval",
        "execute" => "/v1/workflow",
        _ => "/v1/research",
    };
    let upstream_ref = remote_artifact_id
        .as_deref()
        .map(|id| format!("/v1/research/artifacts/{id}"))
        .unwrap_or_else(|| format!("/v1/research/artifacts/sha256:{artifact_sha256}"));
    let op_summary = match summary_sha256.as_deref() {
        Some(sum_sha) => format!(
            "{title} (run_id={}, artifact_sha256={}, summary_sha256={sum_sha})",
            args.run_id, artifact_sha256
        ),
        None => format!(
            "{title} (run_id={}, artifact_sha256={})",
            args.run_id, artifact_sha256
        ),
    };
    let operation_payload = json!({
        "schema": "hanzo.science.operation.v1",
        "kind": op_kind,
        "surface": surface,
        "upstreamRef": upstream_ref,
        "status": "complete",
        "visibility": "private",
        "publishable": false,
        "runRef": {
            "runId": args.run_id,
            "studyId": args.study_id,
            "benchmarkId": api_kind,
        },
        "title": title,
        "artifact_id": remote_artifact_id,
        "artifact_sha256": artifact_sha256,
        "summary_sha256": summary_sha256,
        "receipt_sha256": receipt_sha256,
        "tags": args.tags,
        "summary": op_summary,
        "metadata": {
            "summary_json": summary_val,
        },
    });

    let (op_resp, attempts_operation) = post_json_with_retry(
        &client,
        &operation_endpoint,
        &bearer,
        &operation_payload,
        args.max_retries,
        args.retry_backoff_ms,
    )
    .await?;

    let remote_operation_id = op_resp
        .get("id")
        .or_else(|| op_resp.get("operation_id"))
        .and_then(Value::as_str)
        .map(ToString::to_string);

    Ok(ScienceSyncReceipt {
        schema: "hanzo.gen.bench.science_sync.v1".to_string(),
        run_id: args.run_id.clone(),
        title,
        kind: args.kind.clone(),
        operation: args.operation.clone(),
        base_url,
        dry_run: false,
        uploaded: true,
        token_present: true,
        token_source: token.source,
        artifact_name,
        artifact_bytes,
        artifact_sha256,
        summary_sha256,
        tags: args.tags.clone(),
        artifact_endpoint,
        operation_endpoint,
        remote_artifact_id,
        remote_operation_id,
        attempts_artifact,
        attempts_operation,
        receipt_sha256,
    })
}

/// Execute `gen bench sync` CLI subcommand.
pub async fn run_science_sync_cli(args: &ScienceSyncArgs, root: Option<&Root>) -> Result<()> {
    let receipt = execute_science_sync(args, root).await?;

    if let Some(out_path) = &args.out_receipt {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(out_path, serde_json::to_string_pretty(&receipt)?)
            .with_context(|| format!("writing receipt {}", out_path.display()))?;
    }

    if args.json {
        println!("{}", serde_json::to_string_pretty(&receipt)?);
    } else {
        println!(
            "sync {} ({}) | sha256={} receipt={}",
            receipt.run_id,
            if receipt.dry_run { "dry-run" } else { "uploaded" },
            receipt.artifact_sha256,
            receipt.receipt_sha256
        );
    }
    Ok(())
}
