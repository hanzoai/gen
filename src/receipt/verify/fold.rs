//! The verdict: invalid beats inconclusive beats smoke-only beats consistent beats verified. Only a
//! run that an outside source backs is VERIFIED: the A-Chain holds a receipt for every planned
//! request, the cloud's own record holds the registration, and the pinned grader run again gives every
//! sample's score, each read over the network.

use serde_json::{json, Value};

use super::{Check, Inputs, State};

/// The check that carries the statistics, the one that reads the A-Chain, and the one that runs the grader again.
const STATS: u8 = 10;
const CHAIN: u8 = 11;
const REGRADE: u8 = 12;

const CONSISTENT: &str = "Internally consistent, unattested: every hash recomputes and the statistics follow from the samples as the harness recorded them. Nothing outside the harness vouches that the model calls were made or when the run began.";
const VERIFIED: &str = "Verified against outside records: every planned request has one A-Chain receipt for the registered model, settled after the cloud registered the design, and the grader run again gives every sample's score, each read over the network. It does not hold against an A-Chain that settles wrong answers.";

#[derive(Debug, Clone)]
pub struct Verdict {
    /// `INVALID`, `INCONCLUSIVE`, `SMOKE-ONLY`, `CONSISTENT` or `VERIFIED`.
    pub verdict: String,
    pub codes: Vec<u8>,
    pub reasons: Vec<String>,
    pub stats: Value,
    /// What a consistent or verified verdict holds, and what it does not.
    pub scope: String,
    /// Why a consistent run is not verified.
    pub unattested: Vec<String>,
    /// Where each outside fact was read from.
    pub sources: Value,
}

impl Verdict {
    /// The exit code of `hanzo eval verify`: 0 only for VERIFIED.
    pub fn exit_code(&self) -> i32 {
        match self.verdict.as_str() {
            "INVALID" => 12,
            "INCONCLUSIVE" => 11,
            "SMOKE-ONLY" => 10,
            "CONSISTENT" => 9,
            _ => 0,
        }
    }
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default()
}

/// Why this run is not backed from outside, and where each outside fact came from.
fn attestation(checks: &[Check], inputs: &Inputs<'_>) -> (Vec<String>, Value) {
    let mut why = Vec::new();
    for id in [CHAIN, REGRADE] {
        if let Some(k) = checks.iter().find(|k| k.id == id).filter(|k| k.state != State::Pass) {
            why.extend(k.reasons.iter().map(|r| format!("{id} {}: {r}", k.name)));
        }
    }
    let source = |name: &str, origin: Option<&super::super::ledger::Origin>, why: &mut Vec<String>| match origin {
        None => json!({"kind": "none"}),
        Some(o) => {
            if !o.outside() {
                why.push(format!("the {name} was read from {}, which the caller supplied: not an outside source", o.at()));
            }
            o.to_json()
        }
    };
    let ledger = source("ledger", inputs.ledger.map(|l| l.origin()), &mut why);
    let chain = source("A-Chain", inputs.chain.map(|c| c.origin()), &mut why);
    let regrade = source("grader rerun", inputs.regrade.map(|g| g.origin()), &mut why);
    if inputs.ledger.is_none() {
        why.push("the cloud's record of the registration was not read".to_string());
    }
    (why, json!({"ledger": ledger, "chain": chain, "regrade": regrade}))
}

pub(super) fn verdict(checks: &[Check], inputs: &Inputs<'_>) -> Verdict {
    let of = |s: State| checks.iter().filter(|k| k.state == s).collect::<Vec<_>>();
    let stats = checks.iter().find(|k| k.id == STATS).map(|k| k.evidence.clone()).unwrap_or(Value::Null);
    let (unattested, sources) = attestation(checks, inputs);
    let reasons_of = |cs: &[&Check]| cs.iter().flat_map(|k| k.reasons.iter().map(move |r| format!("{} {}: {r}", k.id, k.name))).collect::<Vec<_>>();
    let out = |verdict: &str, codes: Vec<u8>, reasons: Vec<String>| {
        Verdict {
            verdict: verdict.to_string(),
            codes,
            reasons,
            stats: stats.clone(),
            scope: match verdict {
                "VERIFIED" => VERIFIED.to_string(),
                "CONSISTENT" => CONSISTENT.to_string(),
                _ => String::new(),
            },
            unattested: if verdict == "CONSISTENT" { unattested.clone() } else { Vec::new() },
            sources: sources.clone(),
        }
    };
    let failed = of(State::Fail);
    if !failed.is_empty() {
        return out("INVALID", failed.iter().map(|k| k.id).collect(), reasons_of(&failed));
    }
    let unknown = of(State::Unknown);
    if !unknown.is_empty() {
        return out("INCONCLUSIVE", unknown.iter().map(|k| k.id).collect(), reasons_of(&unknown));
    }
    let smoke = strings(&stats["smoke"]);
    if !smoke.is_empty() {
        return out("SMOKE-ONLY", vec![STATS], smoke);
    }
    if stats["significant"].as_bool() != Some(true) {
        let why = strings(&stats["not_significant"]);
        return out("INCONCLUSIVE", vec![STATS], if why.is_empty() { vec!["the claim has no contrast to decide it".to_string()] } else { why });
    }
    out(if unattested.is_empty() { "VERIFIED" } else { "CONSISTENT" }, Vec::new(), Vec::new())
}
