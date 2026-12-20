//! Checks 7 to 9, the rules of a recursive run: selection never read the report items; the
//! generation reported is the one the registered rule picks from a lineage that lists every
//! generation tried; the report items were not spent on another design.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{json, Value};

use super::super::ledger::{Hypothesis, Lookup};
use super::identity::is_hex64;
use super::{epoch_ns, list, num, st, Check, Ctx, Out};

/// The exclusion manifest the decontamination gate holds training to: the sealed benchmarks' items.
const EXCLUSION_MANIFEST: &str = "gpqa-exclusion-manifest-v1";

/// An arm that changes the weights the model answers with.
fn trains(arm: &Value) -> bool {
    arm["config"]["modifies_weights"].as_bool() == Some(true) || arm["config"]["weights"].is_object()
}

/// A run that trained names the weights it trained and the decontamination gate it passed: the gate's
/// receipt (13-gram and embedding match against the exclusion manifest) is cited, never assumed.
fn training(c: &Ctx, trainers: &[&Value], o: &mut Out) {
    if trainers.is_empty() {
        return;
    }
    for a in trainers {
        let w = st(&a["config"]["weights"]["checkpoint_sha256"]);
        if !is_hex64(w) || w == st(&c.r["engine"]["base_model_sha256"]) {
            o.fail(format!("arm {}: it trains, and records no digest of the weights it trained", st(&a["id"])));
        }
    }
    match &c.design["decontam"] {
        d if d.is_object() => {
            let methods: Vec<&str> = list(&d["methods"]).iter().map(st).collect();
            if st(&d["manifest"]) != EXCLUSION_MANIFEST || !["13gram", "embedding"].iter().all(|m| methods.contains(m)) {
                o.fail(format!("the decontamination gate cited is not a 13-gram and embedding match against {EXCLUSION_MANIFEST}"));
            }
        }
        _ => o.unknown("an arm trains and the design cites no decontamination gate receipt: leakage of sealed items into training is not excluded"),
    }
}

/// One item as the split sees it, from a sample row.
struct Row<'a> {
    id: &'a str,
    family: Option<&'a str>,
    digest: Option<&'a str>,
}

fn rows<'a>(c: &Ctx<'a>, split: &str) -> Vec<Row<'a>> {
    let mut seen: BTreeMap<&str, Row<'a>> = BTreeMap::new();
    for s in c.samples.iter().filter(|s| st(&s["split"]) == split) {
        seen.entry(st(&s["item_id"])).or_insert_with(|| Row {
            id: st(&s["item_id"]),
            family: s["family"].as_str().filter(|f| !f.trim().is_empty()),
            digest: s["norm_prompt_sha256"].as_str(),
        });
    }
    seen.into_values().collect()
}

pub(super) fn split(c: &Ctx) -> Check {
    let mut o = Out::new(7, "select/report split", "select and report share no item id, family or normalised prompt");
    let (sel, rep) = (rows(c, "select"), rows(c, "report"));
    if sel.is_empty() || rep.is_empty() {
        return o.skip("the receipt holds one side of the split");
    }
    for r in &rep {
        if sel.iter().any(|s| s.id == r.id) {
            o.fail(format!("item {} is on both sides of the split", r.id));
        }
        match r.family {
            Some(f) if sel.iter().any(|s| s.family == Some(f)) => o.fail(format!("item {}: its family `{f}` has items on the select side", r.id)),
            None => o.unknown(format!("item {} names no family", r.id)),
            _ => {}
        }
        match r.digest {
            Some(d) if sel.iter().any(|s| s.digest == Some(d)) => o.fail(format!("item {} repeats a select prompt, numbers aside", r.id)),
            None => o.unknown(format!("item {} has no normalised prompt digest", r.id)),
            _ => {}
        }
    }
    o.done()
}

pub(super) fn selection(c: &Ctx) -> Check {
    let mut o = Out::new(8, "selection", "every generation is listed; the one reported is the rule's pick on select scores read from select receipts of the select items; an arm that trains names its weights and the decontamination gate");
    let lineages: Vec<&Value> = c.arms().iter().filter(|a| a["lineage"].is_object()).collect();
    let rule = st(&c.design["selection_rule"]);
    let trainers: Vec<&Value> = c.arms().iter().filter(|a| trains(a)).collect();
    if lineages.is_empty() && rule.is_empty() && trainers.is_empty() {
        return o.skip("no lineage, no selection rule and no arm that trains");
    }
    training(c, &trainers, &mut o);
    let report_items: BTreeSet<&str> = c.samples.iter().filter(|s| st(&s["split"]) == "report").map(|s| st(&s["item_input_sha256"])).collect();
    let report_families: BTreeSet<&str> = c.samples.iter().filter(|s| st(&s["split"]) == "report").filter_map(|s| s["family"].as_str()).collect();
    for arm in lineages {
        let l = &arm["lineage"];
        let id = st(&arm["id"]);
        let tried = list(&l["tried"]);
        let gens: BTreeSet<u64> = tried.iter().map(|t| num(&t["generation"])).collect();
        let max = gens.iter().max().copied().unwrap_or(0);
        if gens.len() as u64 != max || !gens.contains(&num(&l["generation"])) || (1..=max).any(|g| !gens.contains(&g)) {
            o.unknown(format!("arm {id}: the lineage does not list every generation it tried"));
            continue;
        }
        let Some(final_entry) = tried.iter().find(|t| num(&t["generation"]) == num(&l["generation"])) else { continue };
        if st(&final_entry["config_hash"]) != st(&arm["config_hash"]) {
            o.fail(format!("arm {id}: the arm is not the generation its lineage names"));
        }
        let pick = match rule {
            "last_generation" => Some(max),
            "best_select_score" => tried
                .iter()
                .max_by(|a, b| {
                    let (ap, at, bp, bt) = (num(&a["select_passes"]), num(&a["select_total"]).max(1), num(&b["select_passes"]), num(&b["select_total"]).max(1));
                    (ap * bt).cmp(&(bp * at)).then(num(&b["generation"]).cmp(&num(&a["generation"])))
                })
                .map(|t| num(&t["generation"])),
            _ => None,
        };
        match pick {
            Some(g) if g != num(&l["generation"]) => o.fail(format!("arm {id}: generation {} was reported, the rule `{rule}` picks generation {g}", num(&l["generation"]))),
            Some(_) => {}
            None => o.unknown(format!("arm {id}: the design registers no selection rule this verifier reads")),
        }
        for law in list(&l["laws"]) {
            if list(&law["source_families"]).iter().any(|f| report_families.contains(st(f))) {
                o.fail(format!("arm {id}: a law was derived from a family that is on the report side"));
            }
        }
        for t in tried {
            let sha = st(&t["select_receipt_sha256"]);
            match c.inp.ledger.map(|l| l.receipt(sha)) {
                Some(Lookup::Found(rec)) => {
                    let rows = list(&rec["samples"]);
                    if st(&rec["claim"]["role"]) != "select" || rows.iter().any(|s| st(&s["split"]) != "select" || report_items.contains(st(&s["item_input_sha256"]))) {
                        o.fail(format!("arm {id}: generation {}'s select receipt is not a select run, or read report items", num(&t["generation"])));
                    }
                    let passes = rows.iter().filter(|s| st(&s["outcome"]) == "pass").count() as u64;
                    if passes != num(&t["select_passes"]) || rows.len() as u64 != num(&t["select_total"]) {
                        o.fail(format!("arm {id}: generation {}'s select score is not its receipt's", num(&t["generation"])));
                    }
                }
                _ => o.unknown(format!("arm {id}: generation {}'s select receipt could not be read", num(&t["generation"]))),
            }
        }
    }
    o.ev("rule", json!(rule));
    o.done()
}

pub(super) fn touches(c: &Ctx) -> Check {
    let mut o = Out::new(9, "touches and multiplicity", "every other hypothesis the registrant's account holds, and every other that names the report list, registered up to the run's end, is a look at the report items and is declared in the multiplicity");
    if c.role != "report" {
        return o.skip("only a report run spends the report items");
    }
    let Some(ledger) = c.inp.ledger else {
        o.unknown("no ledger: other looks at these items cannot be counted");
        return o.done();
    };
    // A look is a registration the cloud stamped, by its own clock and from the authenticated principal; a
    // label the registrant chose names none and hides none. Every other hypothesis of the principal who
    // registered this one is a look at what it was registered on, and so is every other that names the list.
    let own = st(&c.r["claim"]["hypothesis_id"]);
    let registrant = match ledger.hypothesis(own) {
        Lookup::Found(h) => Some(h.proposer).filter(|p| !p.is_empty()),
        Lookup::Missing => None,
        Lookup::Unreachable => {
            o.unknown("the ledger's record of this registration could not be read");
            return o.done();
        }
    };
    let list = format!("sha256:{}", c.registered_list().0);
    match ledger.hypotheses() {
        Lookup::Found(all) => {
            let made = epoch_ns(st(&c.r["created_at"]));
            let looks = |id: &str, h: &Hypothesis| id != own && (registrant.as_deref() == Some(h.proposer.as_str()) || h.dataset_refs.contains(&list));
            let prior = all.iter().filter(|(id, h)| looks(id, h) && made.is_none_or(|at| epoch_ns(&h.registered_at).is_none_or(|t| t <= at))).count() as u64;
            let (m, declared) = (1 + prior, c.design["multiplicity"]["declared_m"].as_u64().unwrap_or(1));
            o.ev("prior_looks", json!(prior));
            o.ev("m", json!(m));
            o.ev("declared_m", json!(declared));
            if declared < m {
                o.fail(format!("{prior} other hypotheses were registered by the registrant or on these report items and the design declares m = {declared}, not {m}"));
            }
        }
        Lookup::Missing => {}
        Lookup::Unreachable => o.unknown("the ledger's record of registrations could not be read"),
    }
    o.done()
}
