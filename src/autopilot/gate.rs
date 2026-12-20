//! `hanzo autopilot gate`: whether a candidate's runs let it be put up for qualification.
//!
//! The gate judges nothing a receipt says about itself. Each receipt is held in the ledger by the
//! hash the server computes (`/v1/research/artifacts`), `hanzo eval verify`'s checks run on those
//! bytes with the ledger's own record of the registration, and `decide` reads only the verifier's
//! output and the receipts. Every decision, pass or refusal, is filed back to the ledger as
//! evidence. A pass may ask the server to qualify (`POST /v1/science/review`, action `qualify`);
//! the server checks again, the qualifier must not be the proposer, and only an org admin signed in
//! as themselves promotes. Nothing here promotes.
//!
//! - primary: the report run of the registered effect. Its verdict is `CONSISTENT` or `VERIFIED`
//!   and every contrast moves up.
//! - guards: the other benchmarks and the sealed held-out set. Each is a powered report run with
//!   every check passing; each contrast is `two_sided` and its 95% lower bound is no worse than
//!   minus its registered `min_effect_ppt`. At least one guard is sealed, and it shares no item with
//!   the primary run.
//! - all: one model, one control config, one treatment config, distinct runs, distinct benchmarks.

use std::collections::BTreeSet;

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};

use super::client::ResearchPlaneClient;
use crate::audit::ledger;
use crate::receipt::{report, verify, Inputs, Ledger, Snapshot};

/// The verdicts a primary run may carry. `CONSISTENT`: the harness's record recomputes and the
/// registration is the ledger's; `VERIFIED`: the A-Chain also holds every planned request.
pub const PROMOTABLE: [&str; 2] = ["CONSISTENT", "VERIFIED"];

/// One receipt and the verifier's report on it.
pub struct Judged {
    pub reference: String,
    pub receipt: Value,
    pub report: Value,
}

fn s(v: &Value) -> &str {
    v.as_str().unwrap_or("")
}

fn rows(v: &Value) -> &[Value] {
    v.as_array().map(Vec::as_slice).unwrap_or(&[])
}

fn arm_config<'a>(receipt: &'a Value, role: &str) -> Option<&'a Value> {
    rows(&receipt["claim"]["design"]["arms"]).iter().find(|a| s(&a["role"]) == role).map(|a| &a["config"])
}

fn items(receipt: &Value) -> BTreeSet<&str> {
    rows(&receipt["samples"]).iter().flat_map(|x| [s(&x["item_id"]), s(&x["item_input_sha256"])]).filter(|x| !x.is_empty()).collect()
}

/// Why the runs do not let the candidate go up, or nothing. `spec/fixtures/gate.json`.
pub fn decide(primary: &Judged, guards: &[Judged]) -> Vec<String> {
    let mut why = Vec::new();
    let name = |j: &Judged| format!("{} ({})", j.reference, s(&j.receipt["benchmark"]["id"]));
    let verdict = s(&primary.report["verdict"]);
    if !PROMOTABLE.contains(&verdict) {
        let first = rows(&primary.report["reasons"]).first().map(|r| format!(": {}", s(r))).unwrap_or_default();
        why.push(format!("primary {} is {verdict}{first}", name(primary)));
    }
    for c in rows(&primary.report["stats"]["contrasts"]) {
        if c["delta_ppt_milli"].as_i64().is_none_or(|d| d <= 0) {
            why.push(format!("primary {}: {} does not beat {}", name(primary), s(&c["treatment"]), s(&c["control"])));
        }
    }
    if guards.is_empty() {
        why.push("no guard run: the held-out set and the other benchmarks were not measured".to_string());
    }
    if !guards.iter().any(|g| g.receipt["benchmark"]["dataset"]["sealed"] == json!(true)) {
        why.push("no guard is a sealed held-out set".to_string());
    }
    let primary_items = items(&primary.receipt);
    for g in guards {
        for c in rows(&g.report["checks"]) {
            if !matches!(s(&c["state"]), "pass" | "skip") {
                why.push(format!("guard {}: check {} {} is {}", name(g), c["id"], s(&c["name"]), s(&c["state"])));
            }
        }
        for m in rows(&g.report["stats"]["smoke"]) {
            why.push(format!("guard {}: {}", name(g), s(m)));
        }
        let contrasts = rows(&g.receipt["claim"]["design"]["contrasts"]);
        for c in rows(&g.report["stats"]["contrasts"]) {
            let registered = contrasts.iter().find(|d| d["treatment"] == c["treatment"] && d["control"] == c["control"]);
            let Some(d) = registered.filter(|d| s(&d["direction"]) == "two_sided") else {
                why.push(format!("guard {}: {} vs {} is not a registered two_sided contrast", name(g), s(&c["treatment"]), s(&c["control"])));
                continue;
            };
            let margin = d["min_effect_ppt"].as_i64().unwrap_or(0) * 1000;
            let lo = c["lo_ppt_milli"].as_i64();
            if lo.is_none_or(|lo| lo < -margin) {
                let shown = lo.map_or("unknown".to_string(), |lo| (-lo / 1000).to_string());
                why.push(format!("guard {}: {} may regress by {shown} pp against {}, beyond the registered {} pp", name(g), s(&c["treatment"]), s(&c["control"]), margin / 1000));
            }
        }
        if g.receipt["benchmark"]["dataset"]["sealed"] == json!(true) && items(&g.receipt).intersection(&primary_items).next().is_some() {
            why.push(format!("held-out {} shares items with the primary run", name(g)));
        }
    }
    let all: Vec<&Judged> = std::iter::once(primary).chain(guards).collect();
    let mut seen = (BTreeSet::new(), BTreeSet::new());
    for j in all {
        let (new_run, new_bench) = (seen.0.insert(s(&j.receipt["run_id"])), seen.1.insert(s(&j.receipt["benchmark"]["id"])));
        if !new_run || !new_bench {
            why.push(format!("{} repeats a run or a benchmark already given", name(j)));
        }
        let model = &j.receipt["engine"]["base_model_sha256"];
        if model.is_null() || model != &primary.receipt["engine"]["base_model_sha256"] {
            why.push(format!("{} does not measure the primary run's model", name(j)));
        }
        for role in ["control", "treatment"] {
            if arm_config(&j.receipt, role).is_none() || arm_config(&j.receipt, role) != arm_config(&primary.receipt, role) {
                why.push(format!("{} does not measure the primary run's {role} arm", name(j)));
            }
        }
    }
    why
}

/// A receipt the ledger holds: one named by `sha256:` is read back from it; a file is filed first.
/// Either way it is judged by the hash the server gives the bytes.
async fn held(client: &ResearchPlaneClient, given: &str) -> Result<(String, Value)> {
    let (sha256, bytes) = match given.strip_prefix("sha256:") {
        Some(hex) => (hex.to_string(), client.get_artifact(hex).await?),
        None => {
            let bytes = std::fs::read(given).with_context(|| format!("reading {given}"))?;
            let run_id = serde_json::from_slice::<Value>(&bytes).ok().and_then(|r| r["run_id"].as_str().map(str::to_string)).unwrap_or_default();
            (client.upload_artifact(&run_id, &format!("receipt-{run_id}"), "result", "application/json", &bytes).await?.sha256, bytes)
        }
    };
    let receipt: Value = serde_json::from_slice(&bytes).with_context(|| format!("{given} is not a JSON receipt"))?;
    Ok((format!("sha256:{sha256}"), receipt))
}

async fn judge(client: &ResearchPlaneClient, api: Option<&str>, given: &str) -> Result<Judged> {
    let (reference, receipt) = held(client, given).await?;
    let snapshot = ledger::fetch(&receipt, api).await.map(Snapshot).map_err(|e| eprintln!("{reference}: the ledger was not read ({e:#}); checks that need it are unknown"));
    let inputs = Inputs { ledger: snapshot.as_ref().ok().map(|s| s as &dyn Ledger), chain: None };
    let (checks, v) = verify(&receipt, &inputs);
    Ok(Judged { reference, report: report(&checks, &v), receipt })
}

pub struct Args {
    pub candidate: String,
    pub study: String,
    pub primary: String,
    pub guards: Vec<String>,
    pub qualify: bool,
    pub api: Option<String>,
}

pub async fn run(a: Args) -> Result<()> {
    let client = ResearchPlaneClient::signed_in(a.api.as_deref()).await?;
    let primary = judge(&client, a.api.as_deref(), &a.primary).await?;
    let mut guards = Vec::new();
    for g in &a.guards {
        guards.push(judge(&client, a.api.as_deref(), g).await?);
    }
    let why = decide(&primary, &guards);
    let run = |j: &Judged| json!({"ref": j.reference, "run_id": j.receipt["run_id"], "benchmark": j.receipt["benchmark"]["id"], "verdict": j.report["verdict"], "stats": j.report["stats"]});
    let decision = json!({
        "schema": "hanzo-gate/v1", "candidate": a.candidate, "study": a.study, "passed": why.is_empty(), "reasons": why,
        "primary": run(&primary), "guards": guards.iter().map(run).collect::<Vec<_>>(),
    });
    let bytes = serde_json::to_vec_pretty(&decision)?;
    let filed = client.upload_artifact(s(&primary.receipt["run_id"]), &format!("gate-{}", a.candidate), "evidence", "application/json", &bytes).await?;
    println!("{}", String::from_utf8_lossy(&bytes));
    println!("decision sha256:{}", filed.sha256);
    if !why.is_empty() {
        bail!("refused: {}", why.join("; "));
    }
    if a.qualify {
        let benchmarks: Vec<&Value> = std::iter::once(&primary).chain(&guards).map(|j| &j.receipt["benchmark"]["id"]).collect();
        let answer = client.post_json("/v1/science/review", &json!({"study_id": a.study, "candidate_id": a.candidate, "expected_benchmarks": benchmarks, "action": "qualify"})).await?;
        println!("{}", serde_json::to_string_pretty(&answer)?);
        if answer["passed"] != json!(true) {
            bail!("the server did not qualify {}", a.candidate);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn judged(v: &Value) -> Judged {
        Judged { reference: s(&v["reference"]).to_string(), receipt: v["receipt"].clone(), report: v["report"].clone() }
    }

    #[test]
    fn every_gate_fixture_decides_as_the_spec_says() {
        let fx: Value = serde_json::from_str(include_str!("../../spec/fixtures/gate.json")).unwrap();
        let cases = rows(&fx["cases"]);
        assert!(cases.len() >= 16);
        for c in cases {
            let guards: Vec<Judged> = rows(&c["guards"]).iter().map(judged).collect();
            let got = decide(&judged(&c["primary"]), &guards);
            let want: Vec<String> = rows(&c["reasons"]).iter().map(|r| s(r).to_string()).collect();
            assert_eq!(got, want, "{}", s(&c["name"]));
        }
        assert!(rows(&cases[0]["reasons"]).is_empty(), "the first case is the one that passes");
    }
}
