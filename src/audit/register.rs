//! `hanzo eval register <design.json> [--out <design.lock.json>] [--api <url>]`: register a design
//! before the run, so the hypothesis's id commits to it.
//!
//! `design.json` is the design a receipt carries as `claim.design`, with `role`, `statement`,
//! `null_hypothesis` and `gate_ref` in it. A report design that cannot reach its registered power on
//! its registered items is refused here, before any sample exists. The cloud holds the design in the
//! hypothesis (`POST /v1/science/hypotheses`) and answers its id and its own clock; the lock file
//! records both beside the design's hash.

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};

use crate::embedded::minimal::eval::resolve_cloud_auth;
use crate::receipt::hash::canon_sha256;
use crate::receipt::power::n_required;

fn text<'a>(design: &'a Value, key: &str) -> Result<&'a str, String> {
    design[key].as_str().filter(|s| !s.trim().is_empty()).ok_or_else(|| format!("the design has no `{key}`"))
}

/// Why a design may not be registered, or nothing.
pub fn check(design: &Value) -> Result<(), String> {
    for key in ["statement", "null_hypothesis", "gate_ref"] {
        text(design, key)?;
    }
    let role = text(design, "role")?;
    if !matches!(role, "report" | "select") {
        return Err(format!("the role `{role}` is not registered: only a report or select run has a design"));
    }
    if design["repeats"].as_u64().is_none_or(|r| r == 0 || r % 2 == 0) {
        return Err("repeats must be odd: an even number has no majority".to_string());
    }
    if role == "select" {
        return Ok(());
    }
    if design["contrasts"].as_array().is_none_or(Vec::is_empty) {
        return Err("a report design names no contrast".to_string());
    }
    let p = &design["power"];
    let (Some(delta), Some(d), Some(target)) = (p["delta_ppt"].as_u64(), p["discordance_ppm"].as_u64(), p["target_ppm"].as_u64()) else {
        return Err("a report design registers no power: delta_ppt, discordance_ppm and target_ppm".to_string());
    };
    let have = design["items"]["report"]["n"].as_u64().unwrap_or(0);
    match n_required(delta, d, target) {
        Some(need) if have >= need as u64 => Ok(()),
        Some(need) => Err(format!("the report design reaches its power at {need} paired items and registers {have}")),
        None => Err("the registered effect cannot be had at the registered discordance".to_string()),
    }
}

pub async fn run(args: &[String]) -> Result<()> {
    const USAGE: &str = "usage: hanzo eval register <design.json> [--out <design.lock.json>] [--api <url>]";
    let (mut path, mut out, mut api) = (None, None, None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--out" => out = Some(it.next().cloned().context("--out needs a value")?),
            "--api" => api = Some(it.next().cloned().context("--api needs a value")?),
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            flag if flag.starts_with('-') => bail!("unknown flag {flag}\n{USAGE}"),
            _ if path.is_none() => path = Some(a.clone()),
            _ => bail!("{USAGE}"),
        }
    }
    let Some(path) = path else { bail!("{USAGE}") };
    let design: Value = serde_json::from_slice(&std::fs::read(&path).with_context(|| format!("reading {path}"))?).with_context(|| format!("{path} is not JSON"))?;
    check(&design).map_err(anyhow::Error::msg)?;
    let design_hash = canon_sha256(&design);
    let refs: Vec<&str> = ["report", "select"].iter().filter_map(|s| design["items"][*s]["list_sha256"].as_str()).collect();
    let body = json!({
        "statement": design["statement"], "null_hypothesis": design["null_hypothesis"], "gate_ref": design["gate_ref"],
        "dataset_refs": refs, "design": design,
    });
    let (api, token, _) = resolve_cloud_auth(api.as_deref(), None, None).await?;
    let http = reqwest::Client::builder().timeout(std::time::Duration::from_secs(30)).build().context("building the registry client")?;
    let url = format!("{api}/v1/science/hypotheses");
    let resp = http.post(&url).bearer_auth(token).json(&body).send().await.with_context(|| format!("POST {url}"))?;
    let status = resp.status();
    if !status.is_success() {
        bail!("POST {url} answered {status}");
    }
    let answer: Value = resp.json().await.with_context(|| format!("POST {url} did not answer JSON"))?;
    let (Some(id), Some(registered_at)) = (answer["id"].as_str(), answer["registered_at"].as_str()) else { bail!("POST {url} answered no id and registered_at") };
    let lock = json!({"design": design, "design_hash": design_hash, "hypothesis_id": id, "registered_at": registered_at});
    let out = out.unwrap_or_else(|| std::path::Path::new(&path).with_file_name("design.lock.json").to_string_lossy().into_owned());
    std::fs::write(&out, serde_json::to_vec_pretty(&lock)?).with_context(|| format!("writing {out}"))?;
    println!("registered {id} at {registered_at}\ndesign {design_hash}\nlock {out}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn design(n: u64) -> Value {
        json!({
            "statement": "R1 beats R0", "null_hypothesis": "no difference", "gate_ref": "benchmark://ifbench@0123456789abcdef0123456789abcdef01234567", "role": "report",
            "repeats": 1, "contrasts": [{"treatment": "R1", "control": "R0"}], "items": {"report": {"list_sha256": "ab".repeat(32), "n": n}},
            "power": {"delta_ppt": 10, "discordance_ppm": 260000, "target_ppm": 800000},
        })
    }

    #[test]
    fn a_report_design_without_the_items_for_its_power_is_refused() {
        assert!(check(&design(215)).is_ok());
        let e = check(&design(100)).unwrap_err();
        assert!(e.contains("215"), "{e}");
    }

    #[test]
    fn a_design_without_power_or_with_an_even_repeat_count_is_refused() {
        let mut d = design(215);
        d["repeats"] = json!(2);
        assert!(check(&d).unwrap_err().contains("odd"));
        let mut d = design(215);
        d["power"] = Value::Null;
        assert!(check(&d).unwrap_err().contains("power"));
        let mut d = design(215);
        d["role"] = json!("smoke");
        assert!(check(&d).is_err());
    }
}
