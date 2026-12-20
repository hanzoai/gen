//! The ledger as a verifier reads it: the cloud's own record, fetched once over the network as the
//! caller's own IAM principal. Nothing is read from a file the caller supplied.
//!
//! - the hypothesis: `GET /v1/research/hypotheses?id=` (its `registered_at` is the server's clock, its
//!   `proposer` is stamped from the authenticated caller, its `dataset_refs` hold the design's hash);
//! - the looks at the report items: `GET /v1/research/runs?benchmark=`, every run of the caller's org
//!   on that benchmark (a run's own `dataset_digest` is a label its writer chose, so it excludes none);
//! - a lineage's select receipts: `GET /v1/research/artifacts/<sha256>`, which the digest names.

use anyhow::{bail, Context, Result};
use serde_json::{json, Map, Value};

use crate::embedded::minimal::eval::resolve_cloud_auth;
use crate::receipt::hash::sha256;
use crate::receipt::{Origin, Snapshot};

/// More pages of runs than this is a benchmark whose looks cannot be counted here.
const MAX_PAGES: usize = 20;

struct Cloud {
    http: reqwest::Client,
    api: String,
    token: String,
}

impl Cloud {
    async fn get(&self, path: &str, query: &[(&str, &str)]) -> Result<reqwest::Response> {
        let url = format!("{}{path}", self.api);
        let resp = self.http.get(&url).query(query).bearer_auth(&self.token).send().await.with_context(|| format!("GET {url}"))?;
        if !resp.status().is_success() {
            bail!("GET {url} answered {}", resp.status());
        }
        Ok(resp)
    }

    async fn json(&self, path: &str, query: &[(&str, &str)]) -> Result<Value> {
        self.get(path, query).await?.json().await.with_context(|| format!("GET {path} did not answer JSON"))
    }

    /// The artifact a digest names, held to it.
    async fn artifact(&self, sha: &str) -> Result<Option<Value>> {
        let url = format!("{}/v1/research/artifacts/{sha}", self.api);
        let resp = self.http.get(&url).bearer_auth(&self.token).send().await.with_context(|| format!("GET {url}"))?;
        if resp.status() == reqwest::StatusCode::NOT_FOUND {
            return Ok(None);
        }
        if !resp.status().is_success() {
            bail!("GET {url} answered {}", resp.status());
        }
        let bytes = resp.bytes().await.with_context(|| format!("GET {url}"))?;
        if sha256(&bytes) != sha {
            bail!("GET {url} answered bytes that are not the digest they were asked by");
        }
        Ok(Some(serde_json::from_slice(&bytes).with_context(|| format!("{url} is not a receipt"))?))
    }
}

async fn cloud(api: Option<&str>) -> Result<(Cloud, Origin)> {
    let (api, token, _) = resolve_cloud_auth(api, None, None).await?;
    let http = reqwest::Client::builder().timeout(std::time::Duration::from_secs(30)).build().context("building the ledger client")?;
    let origin = if api.starts_with("https://") { Origin::Network(api.clone()) } else { Origin::Local(api.clone()) };
    Ok((Cloud { http, api, token }, origin))
}

async fn hypothesis(c: &Cloud, id: &str) -> Result<Value> {
    let found = c.json("/v1/research/hypotheses", &[("id", id)]).await?;
    let mut rows = Map::new();
    if let Some(h) = found["data"].as_array().into_iter().flatten().find(|h| h["hypothesis_id"] == id) {
        rows.insert(id.to_string(), json!({"registered_at": h["registered_at"], "proposer": h["proposer"], "dataset_refs": h["dataset_refs"]}));
    }
    Ok(Value::Object(rows))
}

async fn looks(c: &Cloud, receipt: &Value) -> Result<Value> {
    let bench = receipt["benchmark"]["id"].as_str().unwrap_or_default();
    let mut rows = Vec::new();
    let mut cursor = String::new();
    for _ in 0..MAX_PAGES {
        let q: Vec<(&str, &str)> = [("benchmark", bench), ("limit", "500")].into_iter().chain((!cursor.is_empty()).then_some(("cursor", cursor.as_str()))).collect();
        let page = c.json("/v1/research/runs", &q).await?;
        // Every run on the benchmark is a look at its items, whatever it says it read: partial and
        // unfinished runs, and this design's own earlier ones, count.
        rows.extend(page["data"].as_array().into_iter().flatten().map(|r| json!({"run": r["id"], "items": null})));
        cursor = page["next"].as_str().unwrap_or_default().to_string();
        if cursor.is_empty() {
            return Ok(json!({ bench: rows }));
        }
    }
    bail!("more than {MAX_PAGES} pages of runs on {bench}")
}

/// The select receipts the lineages of `receipt` cite, each fetched by its digest.
async fn select_receipts(c: &Cloud, receipt: &Value) -> Result<Value> {
    let mut rows = Map::new();
    for a in receipt["arms"].as_array().into_iter().flatten() {
        for t in a["lineage"]["tried"].as_array().into_iter().flatten() {
            if let Some(sha) = t["select_receipt_sha256"].as_str() {
                if let Some(r) = c.artifact(sha).await? {
                    rows.insert(sha.to_string(), r);
                }
            }
        }
    }
    Ok(Value::Object(rows))
}

/// The snapshot of everything the checks ask the ledger. A section the cloud could not answer is left
/// out, so its checks read unknown; the reasons come back beside it.
pub async fn fetch(receipt: &Value, api: Option<&str>) -> Result<(Snapshot, Vec<String>)> {
    let (c, origin) = cloud(api).await?;
    let mut data = Map::new();
    let mut notes = Vec::new();
    let sections = [
        ("hypotheses", hypothesis(&c, receipt["claim"]["hypothesis_id"].as_str().unwrap_or_default()).await),
        ("reports", looks(&c, receipt).await),
        ("receipts", select_receipts(&c, receipt).await),
    ];
    for (name, section) in sections {
        match section {
            Ok(v) => {
                data.insert(name.to_string(), v);
            }
            Err(e) => notes.push(format!("the ledger's {name} were not read ({e:#}): what they would show is unknown")),
        }
    }
    Ok((Snapshot { data: Value::Object(data), origin }, notes))
}

/// A receipt the cloud holds, by its digest.
pub async fn receipt(sha: &str, api: Option<&str>) -> Result<Value> {
    let (c, _) = cloud(api).await?;
    c.artifact(sha.trim_start_matches("sha256:")).await?.with_context(|| format!("the cloud holds no receipt {sha}"))
}
