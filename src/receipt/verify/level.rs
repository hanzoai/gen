//! Check 11, the level above the harness's own record: every planned request has exactly one A-Chain
//! receipt for the registered model, its proof holds under a root the chain committed, and the
//! hardware attestation was valid when it settled. A receipt for a planned prompt beyond the first is
//! an attempt. What the chain does not show only keeps the level at L1; what it contradicts fails.

use std::collections::BTreeSet;

use serde_json::Value;

use super::super::chain::{proof_holds, receipt_hash, COMPLETED};
use super::super::ledger::Lookup;
use super::{list, num, st, Check, Ctx, Out};

fn hash32(v: &Value) -> Option<[u8; 32]> {
    let s = v.as_str()?.trim_start_matches("0x");
    if s.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(out)
}

pub(super) fn chain(c: &Ctx) -> Check {
    let mut o = Out::new(11, "chain receipts", "one A-Chain receipt per planned request for the registered model, proven under a committed root, hardware attested at settlement");
    let (plan, pin) = (list(&c.design["requests"]), &c.design["chain"]);
    if plan.is_empty() || !pin.is_object() {
        return o.skip("the design plans no requests on the A-Chain");
    }
    let Some(chain) = c.inp.chain else {
        return o.skip("no A-Chain reader: its receipts were not read");
    };
    let planned: BTreeSet<(&str, &str, u64)> = plan.iter().map(|p| (st(&p["arm"]), st(&p["item"]), num(&p["repeat"]))).collect();
    let ran: BTreeSet<(&str, &str, u64)> = c.samples.iter().filter(|s| c.side().is_none_or(|side| st(&s["split"]) == side)).map(|s| (st(&s["arm"]), st(&s["item_id"]), num(&s["repeat"]))).collect();
    if planned != ran || planned.len() != plan.len() {
        o.fail("the planned requests are not the samples that ran, one to one");
    }
    let (Some(model), Some(weight)) = (hash32(&pin["model_spec_hash"]), hash32(&pin["weight_hash"])) else {
        o.fail("the design pins no model spec hash and weight hash");
        return o.done_level();
    };
    match chain.weight_hash(&model) {
        Lookup::Found(w) if w == weight => {}
        Lookup::Found(_) => o.fail("the model registry's weight hash is not the registered one"),
        Lookup::Missing => o.fail("the model registry holds no such model"),
        Lookup::Unreachable => o.unknown("the model registry could not be read"),
    }
    for p in plan {
        let who = format!("{} item {} repeat {}", st(&p["arm"]), st(&p["item"]), num(&p["repeat"]));
        let Some(prompt) = hash32(&p["prompt_hash"]) else {
            o.fail(format!("{who}: the plan has no prompt hash"));
            continue;
        };
        let rows = match chain.receipts(&prompt) {
            Lookup::Found(rows) if !rows.is_empty() => rows,
            Lookup::Unreachable => {
                o.unknown(format!("{who}: the chain could not be read"));
                continue;
            }
            _ => {
                o.unknown(format!("{who}: the chain holds no receipt"));
                continue;
            }
        };
        if rows.len() > 1 {
            o.fail(format!("{who}: {} receipts for one planned request, the extra ones are attempts", rows.len()));
            continue;
        }
        let ex = &rows[0];
        if hash32(&ex.receipt["promptHash"]) != Some(prompt) {
            o.fail(format!("{who}: the receipt is for another prompt"));
        }
        if hash32(&ex.receipt["modelSpecHash"]) != Some(model) {
            o.fail(format!("{who}: the receipt is for another model than the registered one"));
        }
        if ex.receipt["status"].as_u64() != Some(COMPLETED.into()) {
            o.unknown(format!("{who}: the task did not settle to an output"));
        }
        match receipt_hash(&ex.receipt) {
            Some(h) if proof_holds(h, &ex.proof, ex.root) => {}
            _ => o.fail(format!("{who}: the receipt's proof does not hold under its root")),
        }
        match chain.root_committed(&ex.root) {
            Lookup::Found(true) => {}
            Lookup::Unreachable => o.unknown(format!("{who}: the chain's roots could not be read")),
            _ => o.fail(format!("{who}: the chain never committed the root the proof is under")),
        }
        match chain.attested_at(ex.receipt["settledAtHeight"].as_u64().unwrap_or(0)) {
            Lookup::Found(true) => {}
            Lookup::Found(false) => o.fail(format!("{who}: the hardware attestation was not valid when the task settled")),
            _ => o.unknown(format!("{who}: the hardware attestation at the settle height is not shown")),
        }
    }
    o.done_level()
}
