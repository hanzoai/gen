//! The verdict: invalid beats inconclusive beats smoke-only beats verified, and a verified run is at
//! L2 when the A-Chain backs every request, else L1.

use serde_json::Value;

use super::{Check, State};

/// The check that carries the statistics, and the one that decides the level.
const STATS: u8 = 10;
const CHAIN: u8 = 11;

const L1: &str = "L1 holds as far as the harness's own record goes: every hash recomputes, the engine named is the one probed, the run is the design registered before it started, and the statistics follow from the samples. Nothing but the harness vouches that the model calls were made.";
const L2: &str = "L2 holds against a cheating client or harness: every planned request has one A-Chain receipt for the registered model. It does not hold against an A-Chain that settles wrong answers.";

#[derive(Debug, Clone)]
pub struct Verdict {
    /// `INVALID`, `INCONCLUSIVE`, `SMOKE-ONLY` or `VERIFIED`.
    pub verdict: String,
    /// `L1` or `L2` for a verified run, empty for any other verdict.
    pub level: String,
    pub codes: Vec<u8>,
    pub reasons: Vec<String>,
    pub stats: Value,
    /// What the level holds against, and what it does not.
    pub scope: String,
    /// Why L2 was not reached, when it was not.
    pub l2: Vec<String>,
}

impl Verdict {
    /// The exit code of `hanzo eval verify`.
    pub fn exit_code(&self) -> i32 {
        match self.verdict.as_str() {
            "INVALID" => 12,
            "INCONCLUSIVE" => 11,
            "SMOKE-ONLY" => 10,
            _ => 0,
        }
    }
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default()
}

pub(super) fn verdict(checks: &[Check]) -> Verdict {
    let of = |s: State| checks.iter().filter(|k| k.state == s).collect::<Vec<_>>();
    let by = |id: u8| checks.iter().find(|k| k.id == id);
    let stats = by(STATS).map(|k| k.evidence.clone()).unwrap_or(Value::Null);
    let chain = by(CHAIN);
    let l2 = chain.map(|k| if k.state == State::Pass { Vec::new() } else { k.reasons.clone() }).unwrap_or_default();
    let (level, scope) = if chain.is_some_and(|k| k.state == State::Pass) { ("L2", L2) } else { ("L1", L1) };
    let reasons_of = |cs: &[&Check]| cs.iter().flat_map(|k| k.reasons.iter().map(move |r| format!("{} {}: {r}", k.id, k.name))).collect::<Vec<_>>();
    // A level and what it holds against are stated for a run that is verified, and for no other.
    let out = |verdict: &str, codes: Vec<u8>, reasons: Vec<String>| {
        let held = verdict.starts_with("VERIFIED");
        Verdict {
            verdict: verdict.to_string(),
            level: if held { level.to_string() } else { String::new() },
            codes,
            reasons,
            stats: stats.clone(),
            scope: if held { scope.to_string() } else { String::new() },
            l2: if held { l2.clone() } else { Vec::new() },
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
    out(&format!("VERIFIED@{level}"), Vec::new(), Vec::new())
}
