//! The ledger as a verifier reads it: the cloud's own record, fetched once over the network as the
//! caller's own IAM principal from `https://api.hanzo.ai` and from no other host. Nothing is read from a
//! file the caller supplied, no redirect is followed, and the token goes nowhere else.
//!
//! - the hypotheses: `GET /v1/research/hypotheses`, every hypothesis of the caller's org (the one the
//!   receipt names, its `registered_at` the server's clock, its `proposer` stamped from the authenticated
//!   caller, its `dataset_refs` holding the design's hash; and every other one, each a possible look at
//!   the items, by the principal who registered it and by the lists it names);
//! - a lineage's select receipts: `GET /v1/research/artifacts/<sha256>`, which the digest names.

use anyhow::{bail, Context, Result};
use serde_json::{json, Map, Value};

use crate::embedded::minimal::eval::resolve_cloud_auth;
use crate::receipt::hash::sha256;
use crate::receipt::{Origin, Snapshot};

/// The one host the ledger is read from.
const HOST: &str = "api.hanzo.ai";

struct Cloud {
    http: reqwest::Client,
    api: String,
    token: String,
}

impl Cloud {
    async fn get(&self, path: &str) -> Result<reqwest::Response> {
        let url = format!("{}{path}", self.api);
        let resp = self.http.get(&url).bearer_auth(&self.token).send().await.with_context(|| format!("GET {url}"))?;
        if !resp.status().is_success() {
            bail!("GET {url} answered {}", resp.status());
        }
        Ok(resp)
    }

    async fn json(&self, path: &str) -> Result<Value> {
        self.get(path).await?.json().await.with_context(|| format!("GET {path} did not answer JSON"))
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

/// The ledger's address if `api` is exactly `https://api.hanzo.ai`: no other scheme, host, user, port, path or query.
pub(super) fn pinned(api: &str) -> Result<String> {
    let u = reqwest::Url::parse(api).with_context(|| format!("`{api}` is not a URL"))?;
    if u.scheme() != "https" || u.host_str() != Some(HOST) || !u.username().is_empty() || u.password().is_some() || u.port().is_some() || !matches!(u.path(), "" | "/") || u.query().is_some() || u.fragment().is_some() {
        bail!("the ledger is the cloud's at https://{HOST} and no other host, and `{api}` is not it");
    }
    Ok(format!("https://{HOST}"))
}

async fn cloud(api: Option<&str>) -> Result<(Cloud, Origin)> {
    let (api, token, _) = resolve_cloud_auth(api, None, None).await?;
    let api = pinned(&api)?;
    let http = reqwest::Client::builder().timeout(std::time::Duration::from_secs(30)).redirect(reqwest::redirect::Policy::none()).build().context("building the ledger client")?;
    Ok((Cloud { http, api: api.clone(), token }, Origin::Network(api)))
}

/// Every hypothesis the org holds, by id: what the checks ask of one registration and of the others.
async fn hypotheses(c: &Cloud) -> Result<Value> {
    let all = c.json("/v1/research/hypotheses").await?;
    let Some(rows) = all["data"].as_array() else { bail!("the hypotheses listing has no `data`") };
    let mut by_id = Map::new();
    for h in rows {
        if let Some(id) = h["hypothesis_id"].as_str() {
            by_id.insert(id.to_string(), json!({"registered_at": h["registered_at"], "proposer": h["proposer"], "dataset_refs": h["dataset_refs"]}));
        }
    }
    Ok(Value::Object(by_id))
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

/// The snapshot of everything the checks ask the ledger. The hypotheses are what makes it a read of the
/// cloud's record: without them there is no snapshot, and nothing outside the run was read. Select
/// receipts the cloud could not answer are left out, so the checks that need them read unknown.
async fn read(c: &Cloud, origin: Origin, receipt: &Value) -> Result<(Snapshot, Vec<String>)> {
    let mut data = Map::new();
    let mut notes = Vec::new();
    data.insert("hypotheses".to_string(), hypotheses(c).await.context("the cloud's hypotheses were not read")?);
    match select_receipts(c, receipt).await {
        Ok(v) => {
            data.insert("receipts".to_string(), v);
        }
        Err(e) => notes.push(format!("the ledger's select receipts were not read ({e:#}): what they would show is unknown")),
    }
    Ok((Snapshot { data: Value::Object(data), origin }, notes))
}

pub async fn fetch(receipt: &Value, api: Option<&str>) -> Result<(Snapshot, Vec<String>)> {
    let (c, origin) = cloud(api).await?;
    read(&c, origin, receipt).await
}

/// A receipt the cloud holds, by its digest.
pub async fn receipt(sha: &str, api: Option<&str>) -> Result<Value> {
    let (c, _) = cloud(api).await?;
    c.artifact(sha.trim_start_matches("sha256:")).await?.with_context(|| format!("the cloud holds no receipt {sha}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[test]
    fn the_ledger_is_one_host_and_no_other() {
        assert_eq!(pinned("https://api.hanzo.ai").unwrap(), "https://api.hanzo.ai");
        assert_eq!(pinned("https://api.hanzo.ai/").unwrap(), "https://api.hanzo.ai");
        for bad in [
            "http://api.hanzo.ai",
            "https://api.hanzo.ai@127.0.0.1:9",
            "https://api.hanzo.ai:8443",
            "https://api.hanzo.ai.attacker.invalid",
            "https://attacker.invalid/api.hanzo.ai",
            "https://127.0.0.1:9",
            "https://api.hanzo.ai/v1",
            "https://api.hanzo.ai?x=1",
            "https://user:pw@api.hanzo.ai",
            "https://hanzo.ai",
            "not a url",
        ] {
            assert!(pinned(bad).is_err(), "{bad}");
        }
    }

    /// Answers each request with the next canned response of `routes` whose path it starts with, and
    /// reports the paths and the bearer tokens it was asked with.
    async fn serve(routes: Vec<(&'static str, String, Vec<u8>)>) -> (String, tokio::task::JoinHandle<Vec<(String, String)>>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let at = format!("http://{}", listener.local_addr().unwrap());
        let task = tokio::spawn(async move {
            let mut seen = Vec::new();
            for _ in 0..routes.len() {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 8192];
                let n = sock.read(&mut buf).await.unwrap();
                let head = String::from_utf8_lossy(&buf[..n]).to_string();
                let path = head.split_whitespace().nth(1).unwrap_or_default().to_string();
                let auth = head.lines().find_map(|l| l.strip_prefix("authorization: ").or_else(|| l.strip_prefix("Authorization: "))).unwrap_or_default().to_string();
                seen.push((path.clone(), auth));
                let (status, body) = routes.iter().find(|(p, _, _)| path.starts_with(p)).map_or(("404 Not Found".to_string(), b"{}".to_vec()), |(_, s, b)| (s.clone(), b.clone()));
                let extra = if status.starts_with("302") { "Location: https://attacker.invalid/\r\n" } else { "" };
                let resp = format!("HTTP/1.1 {status}\r\nContent-Type: application/json\r\n{extra}Content-Length: {}\r\nConnection: close\r\n\r\n", body.len());
                sock.write_all(resp.as_bytes()).await.unwrap();
                sock.write_all(&body).await.unwrap();
            }
            seen
        });
        (at, task)
    }

    fn client(api: &str) -> Cloud {
        Cloud { http: reqwest::Client::builder().redirect(reqwest::redirect::Policy::none()).build().unwrap(), api: api.to_string(), token: "the-callers-token".to_string() }
    }

    /// `hanzo-inc/cloud` `apps/research/do.go`: `hypothesesOut` of `HypothesisRecord`, newest first.
    fn listing() -> Vec<u8> {
        let row = |id: &str, at: &str, refs: Value| json!({"project": "p", "hypothesis_id": id, "statement": "s", "null_hypothesis": "n", "gate_ref": "g", "dataset_refs": refs, "budget": {"compute_seconds": 1, "cost_usd": 1}, "proposer": "did:hanzo:r", "registered_at": at, "seq": 1});
        serde_json::to_vec(&json!({"data": [row("sha256:bb", "2026-12-01T10:01:00Z", json!(["sha256:ll"])), row("sha256:aa", "2026-12-01T10:00:00Z", json!(["sha256:ll", "sha256:dd"]))], "total": 2})).unwrap()
    }

    #[tokio::test]
    async fn the_hypotheses_read_as_the_cloud_lists_them_and_the_token_goes_to_the_one_host() {
        let (at, seen) = serve(vec![("/v1/research/hypotheses", "200 OK".into(), listing())]).await;
        let (snap, notes) = read(&client(&at), Origin::Local(at.clone()), &json!({"arms": []})).await.unwrap();
        assert!(notes.is_empty(), "{notes:?}");
        let regs = crate::receipt::Ledger::hypotheses(&snap);
        assert!(matches!(regs, crate::receipt::Lookup::Found(r) if r.len() == 2));
        assert!(matches!(crate::receipt::Ledger::hypothesis(&snap, "sha256:aa"), crate::receipt::Lookup::Found(h) if h.proposer == "did:hanzo:r" && h.dataset_refs.contains(&"sha256:dd".to_string())));
        let seen = seen.await.unwrap();
        assert_eq!(seen[0].0, "/v1/research/hypotheses", "one listing, no filter the cloud may refuse");
        assert_eq!(seen[0].1, "Bearer the-callers-token");
    }

    #[tokio::test]
    async fn a_redirect_is_not_followed_and_a_read_that_answered_nothing_is_no_snapshot() {
        let (at, seen) = serve(vec![("/v1/research/hypotheses", "302 Found".into(), Vec::new())]).await;
        let err = read(&client(&at), Origin::Local(at.clone()), &json!({"arms": []})).await.unwrap_err();
        assert!(format!("{err:#}").contains("302"), "{err:#}");
        assert_eq!(seen.await.unwrap().len(), 1, "the redirect was not followed");
        let (at, _) = serve(vec![("/v1/research/hypotheses", "200 OK".into(), b"{}".to_vec())]).await;
        assert!(read(&client(&at), Origin::Local(at), &json!({"arms": []})).await.is_err(), "a listing with no `data` reads nothing");
    }
}
