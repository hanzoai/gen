//! Check 10: the statistics recomputed from per-item outcomes, and what they may claim.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{json, Value};

use super::super::power::power_ppm;
use super::{list, num, st, Check, Ctx, Item, Out};
use crate::rsi::stats::{paired_mcnemar, wilson_ci_95, MIN_DISCORDANT_PAIRS, MIN_PAIRED_ITEMS};

/// A rate, rounded to whole parts per million.
fn ppm(x: f64) -> i64 {
    (x * 1e6).round() as i64
}

/// A p-value, rounded to whole parts per billion.
fn ppb(x: f64) -> i64 {
    (x * 1e9).round() as i64
}

/// A difference in percentage points, as thousandths of a point.
fn milli(x: f64) -> i64 {
    (x * 1000.0).round() as i64
}

fn near(a: i64, b: &Value) -> bool {
    b.as_i64().is_some_and(|b| (a - b).abs() <= 1)
}

/// The measured items of an arm: not an infra error, not on a busy host.
fn measured(c: &Ctx, arm: &str) -> BTreeMap<String, bool> {
    c.items(arm).into_iter().filter(|(_, (i, busy))| *i != Item::Infra && !busy).map(|(k, (i, _))| (k, i == Item::Pass)).collect()
}

pub(super) fn statistics(c: &Ctx) -> Check {
    let mut o = Out::new(10, "statistics", "recomputed from per-item outcomes: Wilson per arm, exact McNemar and Newcombe per contrast, Bonferroni over looks and contrasts; a method claim needs 5 lineages and a sign test");
    let claimed = &c.r["stats"];
    let mut arms_ev = Vec::new();
    for a in c.arms() {
        let id = st(&a["id"]);
        let m = measured(c, id);
        let passes = m.values().filter(|p| **p).count();
        let w = wilson_ci_95(passes, m.len());
        let row = json!({"arm": id, "passes": passes, "total": m.len(), "wilson_lo_ppm": ppm(w.lower), "wilson_hi_ppm": ppm(w.upper)});
        if claimed.is_object() {
            let want = list(&claimed["arms"]).iter().find(|r| st(&r["arm"]) == id);
            match want {
                Some(r) if num(&r["passes"]) == passes as u64 && num(&r["total"]) == m.len() as u64 && near(ppm(w.lower), &r["wilson_lo_ppm"]) && near(ppm(w.upper), &r["wilson_hi_ppm"]) => {}
                _ => o.fail(format!("arm {id}: the receipt's statistics are not what its samples give")),
            }
        }
        arms_ev.push(row);
    }
    let design_m = c.design["multiplicity"]["declared_m"].as_u64().unwrap_or(1).max(1);
    let n_contrasts = c.contrasts().len().max(1) as u64;
    let mut contrasts_ev = Vec::new();
    let mut smoke: Vec<String> = Vec::new();
    let mut significant = true;
    let mut why_not: Vec<String> = Vec::new();
    let mut deltas: Vec<i64> = Vec::new();
    for (i, ct) in c.contrasts().iter().enumerate() {
        let (t, k) = (st(&ct["treatment"]), st(&ct["control"]));
        let (a, b) = (measured(c, t), measured(c, k));
        let pairs: Vec<(bool, bool)> = b.iter().filter_map(|(item, base)| a.get(item).map(|cand| (*base, *cand))).collect();
        let r = paired_mcnemar(&pairs);
        let alpha_ppm = ct["alpha_ppm"].as_u64().unwrap_or(50_000);
        let alpha_adj_ppm = alpha_ppm / (design_m * n_contrasts);
        let p_ppb = ppb(r.exact_p_value);
        let discordant = r.baseline_only_b + r.candidate_only_c;
        let lo = milli(r.delta_pp_lower);
        let hi = milli(r.delta_pp_upper);
        let delta = milli(r.delta_pp);
        let row = json!({
            "treatment": t, "control": k, "n": pairs.len(), "n11": r.n11, "b": r.baseline_only_b, "c": r.candidate_only_c, "n00": r.n00,
            "p_ppb": p_ppb, "delta_ppt_milli": delta, "lo_ppt_milli": lo, "hi_ppt_milli": hi, "alpha_adj_ppm": alpha_adj_ppm,
        });
        if claimed.is_object() {
            match list(&claimed["contrasts"]).iter().find(|x| st(&x["treatment"]) == t && st(&x["control"]) == k) {
                Some(x) if num(&x["n"]) == pairs.len() as u64 && num(&x["n11"]) == r.n11 as u64 && num(&x["b"]) == r.baseline_only_b as u64 && num(&x["c"]) == r.candidate_only_c as u64 && num(&x["n00"]) == r.n00 as u64 && near(p_ppb, &x["p_ppb"]) && near(delta, &x["delta_ppt_milli"]) && near(lo, &x["lo_ppt_milli"]) && near(hi, &x["hi_ppt_milli"]) => {}
                _ => o.fail(format!("contrast {t} vs {k}: the receipt's statistics are not what its samples give")),
            }
        }
        if i == 0 {
            let k_items = pairs.len();
            if k_items < MIN_PAIRED_ITEMS {
                smoke.push(format!("{k_items} paired items, fewer than {MIN_PAIRED_ITEMS}"));
            }
            let pw = &c.design["power"];
            if pw.is_object() {
                let have = power_ppm(k_items, num(&pw["delta_ppt"]), num(&pw["discordance_ppm"]));
                if have < num(&pw["target_ppm"]) {
                    smoke.push(format!("power {have} ppm at {k_items} items is under the registered {} ppm", num(&pw["target_ppm"])));
                }
            } else {
                smoke.push("the design registers no power".to_string());
            }
        }
        let pw = &c.design["power"];
        if pw.is_object() && num(&ct["min_effect_ppt"]) < num(&pw["delta_ppt"]) {
            o.fail(format!("{t} vs {k}: the registered effect is smaller than the {} points the design is powered to detect", num(&pw["delta_ppt"])));
        }
        let greater = st(&ct["direction"]) != "two_sided";
        if (p_ppb as u64) / 1000 > alpha_adj_ppm || (greater && r.delta_pp <= 0.0) || (r.delta_pp.round() as i64) < num(&ct["min_effect_ppt"]) as i64 {
            significant = false;
            why_not.push(format!("{t} vs {k}: p {p_ppb} ppb is not under alpha {alpha_adj_ppm} ppm after {design_m} looks and {n_contrasts} contrasts, or the effect is not the registered one"));
        }
        if discordant < MIN_DISCORDANT_PAIRS {
            significant = false;
            why_not.push(format!("{t} vs {k}: {discordant} discordant pairs, fewer than {MIN_DISCORDANT_PAIRS}"));
        }
        if lo <= 0 && hi >= 0 {
            significant = false;
            why_not.push(format!("{t} vs {k}: the interval spans zero"));
        }
        deltas.push(delta);
        contrasts_ev.push(row);
    }
    if st(&c.design["claim_class"]) == "method" {
        let alpha_ppm = c.contrasts().first().and_then(|ct| ct["alpha_ppm"].as_u64()).unwrap_or(50_000) / design_m;
        method(c, &mut o, &deltas, alpha_ppm, &mut smoke, &mut significant, &mut why_not);
    }
    if c.contrasts().is_empty() {
        let limit = c.design["precision_ppt"].as_u64().unwrap_or(10) as i64 * 10_000;
        for r in &arms_ev {
            if (r["wilson_hi_ppm"].as_i64().unwrap_or(0) - r["wilson_lo_ppm"].as_i64().unwrap_or(0)) / 2 > limit {
                smoke.push(format!("arm {}: the interval is wider than the registered precision", st(&r["arm"])));
            }
        }
    }
    if c.role != "report" {
        smoke.push(format!("the run is a `{}` run", c.role));
    }
    o.ev("arms", Value::Array(arms_ev));
    o.ev("contrasts", Value::Array(contrasts_ev));
    o.ev("smoke", json!(smoke));
    o.ev("significant", json!(significant));
    o.ev("not_significant", json!(why_not));
    o.done()
}

/// Lineages a claim that the method works (not one harness) needs: with five the exact sign test
/// cannot go under 6.25%, so 5% needs six.
const MIN_LINEAGES: usize = 6;

/// `p` in parts per million of the exact two-sided sign test: `pos` of `n` non-zero deltas positive
/// under a fair coin. None above 100 lineages, where the binomial no longer fits 128 bits.
pub fn sign_test_ppm(pos: usize, n: usize) -> Option<u64> {
    if n > 100 {
        return None;
    }
    let (mut tail, mut choose) = (0u128, 1u128);
    for k in 0..=n {
        if k >= pos.max(n - pos) {
            tail += choose;
        }
        choose = choose * (n - k) as u128 / (k as u128 + 1);
    }
    Some((tail * 2 * 1_000_000 / (1u128 << n)).min(1_000_000) as u64)
}

/// A method claim: at least six independent lineages, each one's final generation against a control
/// of its own on the same report items, and an exact sign test over the lineages. Independent is
/// shown, not declared: every lineage has its own id and its own config, and every contrast its own
/// control with its own config, so no one noisy control or repeated run is counted more than once.
fn method(c: &Ctx, o: &mut Out, deltas: &[i64], alpha_ppm: u64, smoke: &mut Vec<String>, significant: &mut bool, why_not: &mut Vec<String>) {
    let arms: Vec<&Value> = c.arms().iter().filter(|a| a["lineage"].is_object()).collect();
    let lineages: BTreeSet<&str> = arms.iter().map(|a| st(&a["lineage"]["lineage_id"])).collect();
    let configs: BTreeSet<&str> = arms.iter().map(|a| st(&a["config_hash"])).collect();
    if lineages.len() != arms.len() || configs.len() != arms.len() {
        o.fail("two lineages are one: they share a lineage id or a config, so the sign test would count one run twice");
    }
    let controls: Vec<&str> = c.contrasts().iter().map(|ct| st(&ct["control"])).collect();
    let own: BTreeSet<&str> = controls.iter().copied().collect();
    let control_configs: BTreeSet<&str> = own.iter().filter_map(|id| c.arm(id)).map(|a| st(&a["config_hash"])).collect();
    if own.len() != controls.len() || control_configs.len() != own.len() {
        o.fail("lineages share a control or controls share a config: their deltas move together and are not independent");
    }
    if lineages.len() < MIN_LINEAGES {
        smoke.push(format!("a method claim needs {MIN_LINEAGES} independent lineages, the receipt has {}", lineages.len()));
    }
    let n = deltas.iter().filter(|d| **d != 0).count();
    let pos = deltas.iter().filter(|d| **d > 0).count();
    let Some(p) = sign_test_ppm(pos, n) else {
        o.unknown("more than 100 lineages: the sign test is not computed");
        return;
    };
    o.ev("sign_test", json!({"lineages": lineages.len(), "positive": pos, "n": n, "p_ppm": p}));
    why_not.clear();
    *significant = n > 0 && p <= alpha_ppm;
    if !*significant {
        why_not.push(format!("{pos} of {n} lineages beat the control: the sign test's p of {p} ppm is not under {alpha_ppm} ppm"));
    }
}
