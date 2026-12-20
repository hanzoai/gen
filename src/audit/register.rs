//! `hanzo eval register <design.json> [--out <design.lock.json>] [--api <url>]`: register a design
//! before the run, so the hypothesis's id commits to it.
//!
//! `design.json` is the design a receipt carries as `claim.design`, with `role`, `statement`,
//! `null_hypothesis` and `gate_ref` in it. A design the receipt schema would refuse, and a report design
//! that cannot reach its registered power on its registered items, is refused here, before any sample
//! exists. The cloud (`POST /v1/research/hypotheses`) records the hypothesis with the design's hash among
//! its `dataset_refs`, so the hypothesis id commits to the design, and answers its id, its own clock and
//! the principal it stamped; the lock file records them beside the design.

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};

use crate::embedded::minimal::eval::resolve_cloud_auth;
use crate::receipt::hash::canon_sha256;
use crate::receipt::power::n_required;
use crate::receipt::schema;

const SCHEMA: &str = include_str!("../../spec/schema/run-receipt.json");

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
    // The same schema the verifier holds a receipt's design to.
    let root: Value = serde_json::from_str(SCHEMA).map_err(|e| e.to_string())?;
    let against = |def: &str| schema::check(design, &json!({"$ref": format!("#/$defs/{def}"), "$defs": root["$defs"]}), "design");
    let mut bad = against("design");
    if role == "report" {
        bad.extend(against("design_report"));
    }
    if let Some(first) = bad.first() {
        return Err(format!("{first} ({} violations of the design schema)", bad.len()));
    }
    if design["repeats"].as_u64().is_none_or(|r| r % 2 == 0) {
        return Err("repeats must be odd: an even number has no majority".to_string());
    }
    if role == "select" {
        return Ok(());
    }
    let p = &design["power"];
    let (Some(delta), Some(d), Some(target)) = (p["delta_ppt"].as_u64(), p["discordance_ppm"].as_u64(), p["target_ppm"].as_u64()) else {
        return Err("a report design registers no power: delta_ppt, discordance_ppm and target_ppm".to_string());
    };
    if design["contrasts"].as_array().into_iter().flatten().any(|c| c["min_effect_ppt"].as_u64().is_none_or(|m| m < delta)) {
        return Err("a contrast registers a smaller effect than the one the design is powered for".to_string());
    }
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
    // The hypothesis id is the digest of what the cloud records: the design's hash is part of it.
    let committed = format!("sha256:{design_hash}");
    let refs: Vec<String> = ["report", "select"].iter().filter_map(|s| design["items"][*s]["list_sha256"].as_str()).map(|h| format!("sha256:{h}")).chain([committed.clone()]).collect();
    let body = json!({"statement": design["statement"], "null_hypothesis": design["null_hypothesis"], "gate_ref": design["gate_ref"], "dataset_refs": refs});
    let (api, token, _) = resolve_cloud_auth(api.as_deref(), None, None).await?;
    // The one host the ledger is read from is the one the token is sent to, and no redirect carries it on.
    let api = super::ledger::pinned(&api)?;
    let http = reqwest::Client::builder().timeout(std::time::Duration::from_secs(30)).redirect(reqwest::redirect::Policy::none()).build().context("building the registry client")?;
    let url = format!("{api}/v1/research/hypotheses");
    let resp = http.post(&url).bearer_auth(token).json(&body).send().await.with_context(|| format!("POST {url}"))?;
    let status = resp.status();
    if !status.is_success() {
        bail!("POST {url} answered {status}");
    }
    let answer: Value = resp.json().await.with_context(|| format!("POST {url} did not answer JSON"))?;
    let (Some(id), Some(registered_at)) = (answer["hypothesis_id"].as_str(), answer["registered_at"].as_str()) else { bail!("POST {url} answered no hypothesis_id and registered_at") };
    if !answer["dataset_refs"].as_array().into_iter().flatten().any(|r| r == committed.as_str()) {
        bail!("POST {url} did not keep the design's hash among the hypothesis's dataset_refs: the hypothesis would not commit to the design");
    }
    let lock = json!({"design": design, "design_hash": design_hash, "hypothesis_id": id, "registered_at": registered_at, "proposer": answer["proposer"]});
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
            "arms": [
                {"id": "R0", "role": "control", "config": {}, "treatment_paths": []},
                {"id": "R1", "role": "treatment", "config": {"p": 1}, "treatment_paths": ["/config/p"]},
            ],
            "repeats": 1, "contrasts": [{"treatment": "R1", "control": "R0", "alpha_ppm": 50000, "direction": "greater", "min_effect_ppt": 10}],
            "items": {"report": {"list_sha256": "ab".repeat(32), "n": n}},
            "power": {"delta_ppt": 10, "discordance_ppm": 260000, "target_ppm": 800000},
            "multiplicity": {"declared_m": 1}, "compute_matched": true,
            "engine": {"model_id": "zen7", "base_model_sha256": "cd".repeat(32), "tokenizer_sha256": "ef".repeat(32)},
            "benchmark": {"id": "ifbench", "grader": {"digest": "12".repeat(32), "kind": "program"}, "source": {"repo": "github.com/hanzoai/IFBench", "commit": "0123456789abcdef0123456789abcdef01234567"}},
        })
    }

    #[test]
    fn a_report_design_without_the_items_for_its_power_is_refused() {
        assert_eq!(check(&design(215)), Ok(()));
        let e = check(&design(100)).unwrap_err();
        assert!(e.contains("215"), "{e}");
    }

    #[test]
    fn a_design_the_schema_refuses_is_not_registered() {
        let mut d = design(215);
        d["repeats"] = json!(2);
        assert!(check(&d).unwrap_err().contains("odd"));
        for (path, value) in [("power", Value::Null), ("repeats", json!(true)), ("multiplicity", json!({"declared_m": "3"}))] {
            let mut d = design(215);
            d[path] = value;
            assert!(check(&d).unwrap_err().contains("schema"), "{path}");
        }
        let mut d = design(215);
        d["power"] = json!({"delta_ppt": 99, "discordance_ppm": 990000, "target_ppm": 999000});
        assert!(check(&d).unwrap_err().contains("schema"), "a claimed 99 point effect is not a power");
        let mut d = design(215);
        d["contrasts"][0]["min_effect_ppt"] = json!(5);
        assert!(check(&d).unwrap_err().contains("smaller effect"));
        let mut d = design(215);
        d["role"] = json!("smoke");
        assert!(check(&d).is_err());
    }
}
