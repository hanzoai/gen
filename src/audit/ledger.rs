//! The ledger as a verifier reads it: one snapshot, fetched once.

use anyhow::{bail, Context, Result};
use serde_json::Value;

use crate::embedded::minimal::eval::resolve_cloud_auth;

/// The names the snapshot is asked about: the receipt's hypothesis, benchmark and the select
/// receipts of its lineages.
fn query(receipt: &Value) -> Vec<(&'static str, String)> {
    let receipts: Vec<String> = receipt["arms"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|a| a["lineage"]["tried"].as_array().into_iter().flatten().filter_map(|t| t["select_receipt_sha256"].as_str().map(str::to_string)))
        .collect();
    vec![
        ("hypothesis_id", receipt["claim"]["hypothesis_id"].as_str().unwrap_or_default().to_string()),
        ("benchmark", receipt["benchmark"]["id"].as_str().unwrap_or_default().to_string()),
        ("receipts", receipts.join(",")),
    ]
}

/// `GET /v1/research/verify-input`: the snapshot, with a section only for what the ledger could answer.
pub async fn fetch(receipt: &Value, api: Option<&str>) -> Result<Value> {
    let (api, token, _) = resolve_cloud_auth(api, None, None).await?;
    let http = reqwest::Client::builder().timeout(std::time::Duration::from_secs(30)).build().context("building the ledger client")?;
    let url = format!("{api}/v1/research/verify-input");
    let resp = http.get(&url).query(&query(receipt)).bearer_auth(token).send().await.with_context(|| format!("GET {url}"))?;
    let status = resp.status();
    if !status.is_success() {
        bail!("GET {url} answered {status}");
    }
    resp.json().await.with_context(|| format!("GET {url} did not answer JSON"))
}

/// `GET /v1/research/receipts/<run id or sha256>`: a receipt the ledger holds.
pub async fn receipt(id: &str, api: Option<&str>) -> Result<Value> {
    let (api, token, _) = resolve_cloud_auth(api, None, None).await?;
    let http = reqwest::Client::builder().timeout(std::time::Duration::from_secs(30)).build().context("building the ledger client")?;
    let url = format!("{api}/v1/research/receipts/{}", id.trim_start_matches("sha256:"));
    let resp = http.get(&url).bearer_auth(token).send().await.with_context(|| format!("GET {url}"))?;
    let status = resp.status();
    if !status.is_success() {
        bail!("GET {url} answered {status}");
    }
    resp.json().await.with_context(|| format!("GET {url} did not answer JSON"))
}
