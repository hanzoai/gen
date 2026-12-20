//! Check 11, what the harness cannot say for itself: every planned request has exactly one A-Chain
//! receipt, and that receipt is bound to the request, not to a look-alike. The prompt hash is derived
//! from the request's registered nonce and the engine's digest of what it read (`hash::prompt_hash`),
//! the output hash from the completion and the engine's digest of what it wrote (`hash::output_hash`); the receipt is for the registered model, requested by the registrant,
//! settled after the cloud registered the design, and its proof holds under a root the chain
//! committed, with the hardware attested at settlement. What the chain does not show only keeps the
//! run unattested; what it contradicts fails.

use std::collections::BTreeSet;

use serde_json::Value;

use super::super::chain::{hash32, proof_holds, receipt_hash, COMPLETED, FAILED};
use super::super::hash::{output_hash, prompt_hash, unhex};
use super::super::ledger::Lookup;
use super::{epoch_ns, list, num, st, Check, Ctx, Out};

/// The 20 bytes of a bare lowercase hex address, or of the chain's `0x`-prefixed one.
fn address(v: &Value) -> Option<[u8; 20]> {
    let s = v.as_str()?;
    let s = s.strip_prefix("0x").unwrap_or(s);
    if s.len() != 40 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut out = [0u8; 20];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(out)
}

pub(super) fn chain(c: &Ctx) -> Check {
    let mut o = Out::new(11, "chain receipts", "one A-Chain receipt per planned request, bound to it by prompt, model, requester, output and time, proven under a committed root, hardware attested at settlement");
    let (plan, pin) = (list(&c.design["requests"]), &c.design["chain"]);
    if plan.is_empty() || !pin.is_object() {
        return o.skip("the design plans no requests on the A-Chain");
    }
    let Some(chain) = c.inp.chain else {
        return o.skip("no A-Chain reader: its receipts were not read");
    };
    let key = |p: &Value| (st(&p["arm"]).to_string(), st(&p["item"]).to_string(), num(&p["repeat"]));
    let planned: BTreeSet<(String, String, u64)> = plan.iter().map(key).collect();
    let ran: BTreeSet<(String, String, u64)> = c.samples.iter().filter(|s| c.side().is_none_or(|side| st(&s["split"]) == side)).map(|s| (st(&s["arm"]).to_string(), st(&s["item_id"]).to_string(), num(&s["repeat"]))).collect();
    if planned != ran || planned.len() != plan.len() {
        o.fail("the planned requests are not the samples that ran, one to one");
    }
    let sample_of = |p: &Value| {
        let (arm, item, repeat) = key(p);
        c.samples.iter().find(|s| st(&s["arm"]) == arm && st(&s["item_id"]) == item && num(&s["repeat"]) == repeat)
    };
    // What each request's prompt hash is, from its registered nonce and what the engine says it read.
    let derived: Vec<Option<String>> = plan
        .iter()
        .map(|p| {
            let s = sample_of(p)?;
            prompt_hash(st(&p["nonce"]), st(&s["run"]["prompt_sha256"]))
        })
        .collect();
    let prompts: BTreeSet<&String> = derived.iter().flatten().collect();
    let nonces: BTreeSet<&str> = plan.iter().map(|p| st(&p["nonce"])).collect();
    if prompts.len() != derived.iter().flatten().count() || nonces.len() != plan.len() {
        o.fail("two planned requests share a prompt hash or a nonce: one receipt could stand for both");
    }
    let (Some(model), Some(weight), Some(requester)) = (hash32(&pin["model_spec_hash"]), hash32(&pin["weight_hash"]), address(&pin["requester"])) else {
        o.fail("the design pins no model spec hash, weight hash and requester");
        return o.done_level();
    };
    // The cloud's record of who registered the design and when: the chain's receipts are held to it.
    let registered = match c.inp.ledger.map(|l| l.hypothesis(st(&c.r["claim"]["hypothesis_id"]))) {
        Some(Lookup::Found(h)) => {
            if h.proposer.is_empty() || h.proposer != st(&pin["registrant"]) {
                o.fail("the registrant the design names is not the principal the cloud stamped on the hypothesis");
            }
            let at = epoch_ns(&h.registered_at);
            if at.is_none() {
                o.unknown("the cloud's registration time is not RFC 3339");
            }
            at
        }
        Some(Lookup::Missing) => {
            o.fail("the cloud holds no such hypothesis");
            None
        }
        _ => {
            o.unknown("the cloud's record of the registration was not read: the order of registration and settlement is not shown");
            None
        }
    };
    match chain.weight_hash(&model) {
        Lookup::Found(w) if w == weight => {}
        Lookup::Found(_) => o.fail("the model registry's weight hash is not the registered one"),
        Lookup::Missing => o.fail("the model registry holds no such model"),
        Lookup::Unreachable => o.unknown("the model registry could not be read"),
    }
    for (p, derived) in plan.iter().zip(&derived) {
        let who = format!("{} item {} repeat {}", st(&p["arm"]), st(&p["item"]), num(&p["repeat"]));
        let Some(sample) = sample_of(p) else { continue };
        if num(&sample["calls"]["n"]) != 1 {
            o.fail(format!("{who}: the sample made {} model calls and the plan binds one request to it", num(&sample["calls"]["n"])));
        }
        let (Some(prompt), Some(expected_output)) = (
            derived.as_deref().and_then(unhex),
            output_hash(st(&sample["completion_sha256"]), st(&sample["run"]["output_sha256"])).as_deref().and_then(unhex),
        ) else {
            o.fail(format!("{who}: the sample holds no engine run record and no completion digest: its prompt and output hashes cannot be derived"));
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
        if address(&ex.receipt["requester"]) != Some(requester) {
            o.fail(format!("{who}: the receipt was requested by another account than the registrant's"));
        }
        let status = ex.receipt["status"].as_u64();
        let said_pass = st(&sample["outcome"]) == "pass";
        if status == Some(COMPLETED.into()) {
            // The chain settled one output; it must be the one the sample's completion and the engine's run give.
            if hash32(&ex.receipt["canonicalOutputHash"]) != Some(expected_output) {
                o.fail(format!("{who}: the chain settled another output than the sample's completion"));
            }
        } else if status == Some(FAILED.into()) {
            if said_pass {
                o.fail(format!("{who}: the chain failed this task and the sample says it passed"));
            }
        } else {
            o.unknown(format!("{who}: the task did not settle"));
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
        let height = ex.receipt["settledAtHeight"].as_u64().unwrap_or(0);
        match chain.attested_at(height) {
            Lookup::Found(true) => {}
            Lookup::Found(false) => o.fail(format!("{who}: the hardware attestation was not valid when the task settled")),
            _ => o.unknown(format!("{who}: the hardware attestation at the settle height is not shown")),
        }
        match (chain.block_time(height), registered) {
            (Lookup::Found(t), Some(reg)) => match epoch_ns(&t) {
                Some(at) if at > reg => {}
                Some(_) => o.fail(format!("{who}: the chain settled it before the cloud registered the design")),
                None => o.fail(format!("{who}: the block time is not RFC 3339")),
            },
            (Lookup::Found(_), None) => {}
            _ => o.unknown(format!("{who}: the chain's time at the settle height is not shown")),
        }
    }
    o.done_level()
}
