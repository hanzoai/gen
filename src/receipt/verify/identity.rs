//! Checks 1 to 6: the receipt is well formed, the engine was the pinned one, the run was registered
//! first, complete, parity held between arms, and errors and a busy host were not counted as results.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{json, Value};

use super::super::hash::{canon_sha256, float_at, genesis, receipt_hash, sample_link, sha256};
use super::super::ledger::Lookup;
use super::super::schema;
use super::{busy, epoch_ns, infra_shown, leaf_diffs, list, num, st, under, Check, Ctx, Item, Out};
use crate::embedded::minimal::eval::MAX_INFRA_PER_MILLE;

const SCHEMA: &str = include_str!("../../../spec/schema/run-receipt.json");

pub(super) fn is_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) && s.bytes().any(|b| b != b'0')
}

/// Every string under a key that ends `_sha256` or `_hash`, anywhere, is 64 lowercase hex and not all zero.
fn bad_digests(v: &Value, at: &str, out: &mut Vec<String>) {
    match v {
        Value::Object(m) => {
            for (k, x) in m {
                let here = format!("{at}.{k}");
                if (k.ends_with("_sha256") || k.ends_with("_hash")) && x.is_string() && !is_hex64(st(x)) {
                    out.push(format!("{here}: not 64 lowercase hex"));
                }
                bad_digests(x, &here, out);
            }
        }
        Value::Array(a) => a.iter().enumerate().for_each(|(i, x)| bad_digests(x, &format!("{at}[{i}]"), out)),
        _ => {}
    }
}

const RULE_1: &str = "validates against run-receipt.json, holds no float outside an arm's request and every digest is 64 lowercase hex; every hash and the sample chain recompute; it was made after its longest sample could have ended; a report run names its grader and benchmark commit";

/// Why this is not a run receipt: the schema, the digests and the floats. A receipt that is not one is
/// read by nothing else, so no other check ever reads a field of the wrong type.
pub(super) fn form(c: &Ctx) -> Vec<String> {
    let sch: Value = serde_json::from_str(SCHEMA).unwrap_or(Value::Null);
    let mut bad = schema::check(c.r, &sch, "$");
    bad_digests(c.r, "$", &mut bad);
    bad.extend(float_at(c.r, "$").map(|at| format!("{at}: a float in a hashed object")));
    bad
}

pub(super) fn malformed(why: Vec<String>) -> Check {
    let mut o = Out::new(1, "receipt", RULE_1);
    why.into_iter().for_each(|w| o.fail(w));
    o.done()
}

pub(super) fn receipt(c: &Ctx) -> Check {
    let mut o = Out::new(1, "receipt", RULE_1);
    if receipt_hash(c.r) != st(&c.r["chain"]["receipt_sha256"]) {
        o.fail("chain.receipt_sha256 is not the hash of the receipt");
    }
    if canon_sha256(&c.r["claim"]["design"]) != st(&c.r["claim"]["design_hash"]) {
        o.fail("claim.design_hash is not the hash of claim.design");
    }
    for a in c.arms() {
        if canon_sha256(&a["config"]) != st(&a["config_hash"]) {
            o.fail(format!("arm {}: config_hash is not the hash of its config", st(&a["id"])));
        }
    }
    chain(c, &mut o);
    let mut claimed: BTreeSet<&str> = BTreeSet::new();
    for s in c.samples {
        let (ids, n) = (list(&s["calls"]["request_ids"]), num(&s["calls"]["n"]));
        if ids.len() as u64 != n {
            o.fail(format!("sample {}: it counts {n} calls and names {} request ids", num(&s["seq"]), ids.len()));
        }
        if ids.iter().any(|id| !claimed.insert(st(id))) {
            o.fail(format!("sample {}: a request id is claimed by two samples", num(&s["seq"])));
        }
    }
    if c.r["benchmark"]["dataset"]["sealed"].as_bool() == Some(true) && c.samples.iter().any(|s| s["trainable"].as_bool() != Some(false)) {
        o.fail("a sample of a sealed set is trainable");
    }
    if c.role == "report" {
        let (g, src) = (&c.r["benchmark"]["grader"], &c.r["benchmark"]["source"]);
        if st(&g["id"]).is_empty() || g["digest"].is_null() {
            o.fail("a report run names no grader and no grader digest");
        }
        if src["commit"].is_null() {
            o.fail("a report run names no benchmark commit");
        }
    }
    // A receipt is written after the last of its samples: the window in which looks at the items are counted
    // ends no earlier than the run does.
    if let (Some(made), Some(start)) = (epoch_ns(st(&c.r["created_at"])), epoch_ns(st(&c.r["started_at"]))) {
        let longest = c.samples.iter().map(|s| num(&s["duration_ms"])).max().unwrap_or(0);
        if made < start + i128::from(longest) * 1_000_000 {
            o.fail("created_at is before started_at plus the longest sample: the receipt was made before its run could have ended");
        }
    }
    o.done()
}

/// The sample chain recomputes from the genesis, and the genesis from the design, checkpoint and binary.
fn chain(c: &Ctx, o: &mut Out) {
    let ch = &c.r["chain"];
    let Some(gen) = genesis(st(&c.r["claim"]["design_hash"]), st(&c.r["engine"]["base_model_sha256"]), st(&c.r["harness"]["binary_sha256"])) else {
        o.fail("the genesis cannot be computed: a digest is not 64 hex");
        return;
    };
    if gen != st(&ch["genesis_sha256"]) {
        o.fail("chain.genesis_sha256 is not the hash of the design, the checkpoint and the binary");
    }
    let mut prev = gen;
    for (i, s) in c.samples.iter().enumerate() {
        if st(&s["prev_sha256"]) != prev || sample_link(&prev, s).as_deref() != s["sample_sha256"].as_str() {
            o.fail(format!("the sample chain breaks at sample {i}: it was edited, dropped or reordered"));
            return;
        }
        prev = st(&s["sample_sha256"]).to_string();
    }
    if prev != st(&ch["samples_head_sha256"]) {
        o.fail("chain.samples_head_sha256 is not the last sample's hash");
    }
}

/// The same pin on one engine block: verified, local, its own model id, and its probes agree.
fn engine_block(o: &mut Out, who: &str, e: &Value) -> bool {
    let probes = list(&e["probes"]);
    if e["verified"].as_bool() != Some(true) {
        o.fail(format!("{who}: the engine was not verified against a checkpoint"));
    }
    if st(&e["url_class"]) == "gateway" {
        o.fail(format!("{who}: `{}` was reached through a gateway, which routes an alias to whatever model it chooses; the engine's own port is the only measured one", st(&e["model_id"])));
    } else if st(&e["url_class"]) == "mock" {
        o.fail(format!("{who}: the answers came from a mock; no model was measured"));
    } else if !matches!(st(&e["url_class"]), "loopback" | "lan") {
        o.fail(format!("{who}: url class `{}` is not the engine's own port", st(&e["url_class"])));
    }
    if probes.iter().any(|p| st(&p["model_id"]) != st(&e["model_id"])) {
        o.fail(format!("{who}: model id `{}` is not the id its probes report: an alias", st(&e["model_id"])));
    }
    let mut seen: BTreeSet<(String, String, String, String)> = BTreeSet::new();
    for p in probes {
        seen.insert((st(&p["model_id"]).into(), st(&p["base_model_sha256"]).into(), st(&p["tokenizer_sha256"]).into(), st(&p["engine_build"]).into()));
    }
    if seen.len() > 1 {
        o.fail(format!("{who}: the probes disagree: the engine drifted during the run"));
    }
    if let Some((_, base, tok, build)) = seen.iter().next() {
        if *base != st(&e["base_model_sha256"]) || *tok != st(&e["tokenizer_sha256"]) || *build != st(&e["engine_build"]) {
            o.fail(format!("{who}: the engine block is not what its probes report"));
        }
    }
    probes.len() >= 2
}

pub(super) fn engine(c: &Ctx) -> Check {
    let mut o = Out::new(2, "engine identity", "verified engine on its own port, own model id, 2+ probes agreeing; every sample of every arm, the control's too, was served the checkpoint its arm registered");
    let e = &c.r["engine"];
    let enough = engine_block(&mut o, "engine", e);
    let probe = list(&e["probes"]).first().cloned().unwrap_or(Value::Null);
    // The checkpoint a run registered: the engine's base, and for an arm that trained new weights those.
    let pin = &c.design["engine"];
    let base = if pin.is_object() { st(&pin["base_model_sha256"]) } else { st(&e["base_model_sha256"]) };
    // What served each arm, by identity.
    let mut served: BTreeMap<&str, BTreeMap<&str, (u64, u64)>> = BTreeMap::new();
    for s in c.samples {
        let by = served.entry(st(&s["arm"])).or_default().entry(st(&s["served_identity"])).or_default();
        by.0 += 1;
        by.1 += u64::from(st(&s["outcome"]) == "pass");
        if st(&s["engine_build"]) != st(&probe["engine_build"]) {
            o.fail(format!("sample {}: it was served by a build other than the engine's", num(&s["seq"])));
            break;
        }
    }
    for (arm, by) in &served {
        let Some(a) = c.arm(arm) else { continue };
        let want = a["config"]["weights"]["checkpoint_sha256"].as_str().unwrap_or(base);
        let other: u64 = by.iter().filter(|(id, _)| **id != want).map(|(_, n)| n.0).sum();
        if other > 0 {
            o.fail(format!("arm {arm}: {other} of its samples were served an identity other than the registered checkpoint ({} identities served it)", by.len()));
        }
    }
    let split: serde_json::Map<String, Value> = served.iter().map(|(arm, by)| ((*arm).to_string(), Value::Object(by.iter().map(|(id, (n, pass))| ((*id).to_string(), json!({"n": n, "pass": pass}))).collect()))).collect();
    o.ev("served_identity", Value::Object(split));
    if pin.is_object() && (st(&pin["base_model_sha256"]) != st(&e["base_model_sha256"]) || st(&pin["model_id"]) != st(&e["model_id"])) {
        o.fail("the engine is not the one the design pinned");
    }
    if !enough {
        o.unknown("fewer than 2 identity probes: the engine was not checked at the start and the end");
    }
    o.done()
}

pub(super) fn registration(c: &Ctx) -> Check {
    let mut o = Out::new(3, "pre-registration", "hypothesis exists, commits to this design and was registered before the run started; the run is the design");
    if c.role != "report" {
        return o.skip("only a report run is registered first");
    }
    let hid = st(&c.r["claim"]["hypothesis_id"]);
    if hid.is_empty() {
        o.fail("a report run names no hypothesis");
        return o.done();
    }
    // What the run is must be what was registered.
    let d = c.design;
    let ids = |v: &Value| -> BTreeSet<(String, String)> { list(v).iter().map(|a| (st(&a["id"]).to_string(), st(&a["role"]).to_string())).collect() };
    if ids(&d["arms"]) != ids(&c.r["arms"]) {
        o.fail("the arms of the run are not the arms of the design");
    }
    for a in list(&d["arms"]) {
        match c.arm(st(&a["id"])) {
            Some(arm) if arm["config"] == a["config"] => {}
            Some(_) => o.fail(format!("arm {}: its config is not the registered one", st(&a["id"]))),
            None => {}
        }
    }
    let (want, have) = (&d["benchmark"], &c.r["benchmark"]);
    if want["id"] != have["id"] || want["grader"]["digest"] != have["grader"]["digest"] || want["grader"]["kind"] != have["grader"]["kind"] || want["source"]["repo"] != have["source"]["repo"] || want["source"]["commit"] != have["source"]["commit"] {
        o.fail("the benchmark, grader, repo or commit the run names is not the registered one");
    }
    let rep = &c.r["benchmark"]["split"]["report"];
    if st(&rep["list_sha256"]) != st(&d["items"]["report"]["list_sha256"]) || num(&rep["n"]) != num(&d["items"]["report"]["n"]) {
        o.fail("the report list is not the registered one");
    }
    let repeats = c.samples.iter().map(|s| num(&s["repeat"]) + 1).max().unwrap_or(0);
    if repeats != num(&d["repeats"]) {
        o.fail(format!("{repeats} repeats were run, {} registered", num(&d["repeats"])));
    }
    if num(&d["repeats"]).is_multiple_of(2) {
        o.fail("an even number of repeats has no majority");
    }
    let Some(ledger) = c.inp.ledger else {
        o.unknown("no ledger: the order of registration and the start of the run is not known");
        return o.done();
    };
    match ledger.hypothesis(hid) {
        Lookup::Found(h) => {
            if !h.dataset_refs.contains(&format!("sha256:{}", st(&c.r["claim"]["design_hash"]))) || !h.dataset_refs.contains(&format!("sha256:{}", st(&d["items"]["report"]["list_sha256"]))) {
                o.fail("the ledger's hypothesis does not commit to this design and its report list");
            }
            match (epoch_ns(&h.registered_at), epoch_ns(st(&c.r["started_at"]))) {
                (Some(reg), Some(start)) => {
                    o.ev("registered_at_ns", json!(reg.to_string()));
                    o.ev("started_at_ns", json!(start.to_string()));
                    if reg >= start {
                        o.fail("the hypothesis was not registered before the run started");
                    }
                }
                _ => o.fail("a time of the order is not RFC 3339"),
            }
        }
        Lookup::Missing => o.fail("the ledger has no such hypothesis"),
        Lookup::Unreachable => o.unknown("the ledger could not be reached"),
    }
    o.done()
}

pub(super) fn completeness(c: &Ctx) -> Check {
    let mut o = Out::new(4, "completeness", "one sample per registered item and repeat in every arm, with the registered input hash");
    let (want_hash, want_n) = c.registered_list();
    let repeats = if c.design["repeats"].is_u64() { num(&c.design["repeats"]) } else { c.samples.iter().map(|s| num(&s["repeat"]) + 1).max().unwrap_or(1) };
    for a in c.arms() {
        let id = st(&a["id"]);
        let mut count: BTreeMap<(String, u64), usize> = BTreeMap::new();
        for s in c.arm_samples(id) {
            *count.entry((st(&s["item_id"]).to_string(), num(&s["repeat"]))).or_default() += 1;
        }
        let dup: Vec<&(String, u64)> = count.iter().filter(|(_, n)| **n > 1).map(|(k, _)| k).collect();
        if let Some((item, rep)) = dup.first() {
            o.fail(format!("arm {id}: item {item} repeat {rep} appears more than once"));
        }
        let items: BTreeSet<&String> = count.keys().map(|(i, _)| i).collect();
        for item in &items {
            let got = (0..repeats).filter(|r| count.contains_key(&((*item).clone(), *r))).count() as u64;
            if got != repeats {
                o.fail(format!("arm {id}: item {item} has {got} of {repeats} repeats"));
                break;
            }
        }
        if count.keys().any(|(_, r)| *r >= repeats) {
            o.fail(format!("arm {id}: a repeat beyond the registered {repeats}"));
        }
        let (hash, n) = c.arm_list(id);
        if n as u64 != want_n || hash != want_hash {
            o.fail(format!("arm {id}: its {n} items are not the registered list of {want_n} (an item dropped, added or changed)"));
        }
    }
    o.done()
}

fn ratio_ok(treated: u128, control: u128) -> bool {
    // treated / control within [0.8, 1.25]
    treated * 5 >= control * 4 && treated * 4 <= control * 5
}

pub(super) fn parity(c: &Ctx) -> Check {
    let mut o = Out::new(5, "arm parity", "per contrast: same items; config differs only on the treatment's declared paths; same limit rates and, when registered, matched compute");
    let e = &c.r["engine"];
    for a in c.arms() {
        let w = &a["config"]["weights"]["checkpoint_sha256"];
        if w.is_string() && st(w) != st(&e["base_model_sha256"]) && list(&c.design["arms"]).iter().all(|d| !list(&d["treatment_paths"]).iter().any(|p| under(st(p), "/config/weights"))) {
            o.fail(format!("arm {}: a different checkpoint than the engine's, and weights are not a declared treatment", st(&a["id"])));
        }
    }
    for ct in c.contrasts() {
        let (t, k) = (st(&ct["treatment"]), st(&ct["control"]));
        let (Some(ta), Some(ka)) = (c.arm(t), c.arm(k)) else {
            o.fail(format!("contrast {t} vs {k} names an arm the run does not have"));
            continue;
        };
        if c.arm_list(t) != c.arm_list(k) {
            o.fail(format!("{t} and {k} were not run on the same items"));
        }
        let design_arm = list(&c.design["arms"]).iter().find(|d| st(&d["id"]) == t);
        let paths: Vec<String> = design_arm.map(|d| list(&d["treatment_paths"]).iter().map(|p| st(p).to_string()).collect()).unwrap_or_default();
        let covered = |ptr: &str| paths.iter().any(|p| under(p, ptr));
        let mut diffs = Vec::new();
        leaf_diffs(&json!({"config": ta["config"]}), &json!({"config": ka["config"]}), "", &mut diffs);
        let stray: Vec<&String> = diffs.iter().filter(|d| !covered(d)).collect();
        if !stray.is_empty() {
            o.fail(format!("{t} differs from {k} outside the declared treatment: {}", stray.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")));
        }
        let passes = |a: &Value| a["config"]["passes"].as_u64().unwrap_or(1);
        if passes(ta) != passes(ka) && c.design["compute_matched"].as_bool() != Some(true) {
            o.fail(format!("{t} makes {} model calls per item and {k} makes {}, and the design has no equal-compute control", passes(ta), passes(ka)));
        }
        let rate = |arm: &str| -> (u64, u64) {
            let rows = c.arm_samples(arm);
            (rows.iter().filter(|s| !s["limit_hit"].is_null()).count() as u64, rows.len() as u64)
        };
        let ((a1, n1), (a2, n2)) = (rate(t), rate(k));
        if n1 > 0 && n2 > 0 && 20 * (a1 * n2).abs_diff(a2 * n1) > n1 * n2 {
            o.fail(format!("{t} and {k} hit a limit at rates more than 5 points apart"));
        }
        if c.design["compute_matched"].as_bool() == Some(true) {
            let total = |arm: &str| -> (u128, u128) { c.arm_samples(arm).iter().fold((0, 0), |(t, n), s| (t + u128::from(num(&s["tokens"]["in"])) + u128::from(num(&s["tokens"]["out"])), n + u128::from(num(&s["calls"]["n"])))) };
            let ((tt, tn), (kt, kn)) = (total(t), total(k));
            if !(ratio_ok(tt, kt) && ratio_ok(tn, kn)) {
                o.fail(format!("compute is not matched: {t} used {tt} tokens in {tn} calls, {k} {kt} in {kn}"));
            }
            o.ev(&format!("{t}_vs_{k}"), json!({"calls": [tn.to_string(), kn.to_string()], "tokens": [tt.to_string(), kt.to_string()]}));
        }
    }
    o.done()
}

pub(super) fn infra(c: &Ctx) -> Check {
    let mut o = Out::new(6, "infra errors", "infra errors the harness can show and busy-host samples together at most 5% per arm and per contrast; an infra error it cannot show is a fail; none counted as a fail otherwise; a program grader's verdict names a recorded, non-empty completion; a native score agrees with the outcome");
    let (empty, unrecorded) = (sha256(b""), sha256(super::super::emit::NOT_RECORDED));
    // A program is a pure function of the item input and the completion: a verdict on no completion is no verdict.
    let program = st(if c.design["benchmark"]["grader"].is_object() { &c.design["benchmark"]["grader"]["kind"] } else { &c.r["benchmark"]["grader"]["kind"] }) == "program";
    for a in c.arms() {
        let id = st(&a["id"]);
        let rows = c.arm_samples(id);
        // One cap for every sample left out of the statistics. Errors the harness counted but could not
        // tie to an item count as well.
        let shown = rows.iter().filter(|s| infra_shown(s)).count();
        let busy_only = rows.iter().filter(|s| busy(s) && !infra_shown(s)).count();
        let dropped = shown.max(a["infra_reported"].as_u64().unwrap_or(0) as usize) + busy_only;
        if dropped * 1000 > rows.len() * MAX_INFRA_PER_MILLE {
            o.fail(format!("arm {id}: {dropped} of {} samples were left out as infra errors or busy-host runs, more than 5% together", rows.len()));
        }
        let unshown = rows.iter().filter(|s| st(&s["outcome"]) == "infra_error" && !infra_shown(s)).count();
        if unshown > 0 {
            o.ev(&format!("{id}_infra_errors_without_evidence"), json!(unshown));
        }
        if rows.iter().any(|s| st(&s["host_contention"]["detail"]).is_empty()) {
            o.unknown(format!("arm {id}: a sample has no host measurement"));
        }
        for s in &rows {
            let item = st(&s["item_id"]);
            let (outcome, completion) = (st(&s["outcome"]), st(&s["completion_sha256"]));
            if program && matches!(outcome, "pass" | "fail") && (completion == empty || completion == unrecorded) {
                o.fail(format!("arm {id} item {item}: a program graded a completion that is empty or was not recorded, whatever the number of calls"));
            } else if outcome == "fail" && (num(&s["calls"]["n"]) == 0 || completion == empty) {
                o.fail(format!("arm {id} item {item}: a fail with no call or an empty answer is an infra error counted as a result"));
            } else if outcome == "pass" && !s["run"].is_null() && completion == empty {
                o.fail(format!("arm {id} item {item}: a pass whose one model call answered nothing"));
            }
            if let (Some(n), Some(sc)) = (s["native_score_micros"].as_u64(), s["score_micros"].as_u64()) {
                if n != sc {
                    o.fail(format!("arm {id} item {item}: the native score {n} is not the recorded score {sc}"));
                }
            }
        }
    }
    for ct in c.contrasts() {
        let (a, b) = (c.items(st(&ct["treatment"])), c.items(st(&ct["control"])));
        let pairs = a.keys().filter(|k| b.contains_key(*k)).count();
        let out = |v: &(Item, bool)| v.0 == Item::Infra || v.1;
        let dropped = a.iter().filter(|(k, v)| b.get(*k).is_some_and(|w| out(v) || out(w))).count();
        if dropped * 1000 > pairs * MAX_INFRA_PER_MILLE {
            o.fail(format!("contrast {} vs {}: {dropped} of {pairs} pairs lost to infra errors or a busy host", st(&ct["treatment"]), st(&ct["control"])));
        }
    }
    o.done()
}
