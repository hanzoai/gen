//! Wilson, exact McNemar, comparison refusals, efficiency and attribution.

use std::collections::BTreeMap;
use std::str::FromStr;

use serde_json::Value;

use super::{close, fixture, num};
use crate::rsi::stats::{
    compare, compute_efficiency, compute_weight_vs_system_attribution, paired_mcnemar, wilson_ci_95, Pair,
    MIN_DISCORDANT_PAIRS, MIN_PAIRED_ITEMS,
};
use crate::rsi::AblationArm;

fn u(v: &Value) -> usize {
    v.as_u64().unwrap() as usize
}

#[test]
fn wilson_matches_the_fixture() {
    for c in fixture("stats")["wilson"].as_array().unwrap() {
        let ci = wilson_ci_95(u(&c["passes"]), u(&c["total"]));
        assert!(close(ci.rate, c["rate"].as_f64().unwrap()), "{c}");
        assert!(close(ci.lower, c["lower"].as_f64().unwrap()), "{c} lower {}", ci.lower);
        assert!(close(ci.upper, c["upper"].as_f64().unwrap()), "{c} upper {}", ci.upper);
    }
}

#[test]
fn mcnemar_matches_the_fixture() {
    for c in fixture("stats")["mcnemar"].as_array().unwrap() {
        let mut pairs = Vec::new();
        for (key, base, cand) in [("n11", true, true), ("baseline_only_b", true, false), ("candidate_only_c", false, true), ("n00", false, false)] {
            pairs.extend(std::iter::repeat_n((base, cand), u(&c[key])));
        }
        let m = paired_mcnemar(&pairs);
        assert_eq!((m.n11, m.baseline_only_b, m.candidate_only_c, m.n00), (u(&c["n11"]), u(&c["baseline_only_b"]), u(&c["candidate_only_c"]), u(&c["n00"])));
        assert!(close(m.chi2_corrected, c["chi2_corrected"].as_f64().unwrap()), "{c}");
        assert!(close(m.exact_p_value, c["exact_p_value"].as_f64().unwrap()), "{c} p {}", m.exact_p_value);
        assert!(close(m.delta_pp, c["delta_pp"].as_f64().unwrap()), "{c}");
        assert!(close(m.delta_pp_lower, c["delta_pp_lower"].as_f64().unwrap()), "{c} lower {}", m.delta_pp_lower);
        assert!(close(m.delta_pp_upper, c["delta_pp_upper"].as_f64().unwrap()), "{c} upper {}", m.delta_pp_upper);
    }
}

#[test]
fn efficiency_matches_the_fixture_and_never_turns_unknown_into_zero() {
    for c in fixture("stats")["efficiency"].as_array().unwrap() {
        let e = compute_efficiency(num(&c["arm_usd"]), num(&c["arm_kwh"]), num(&c["baseline_usd"]), num(&c["baseline_kwh"]), num(&c["delta_pp"]));
        assert_eq!(e.usd_per_pp.is_some(), !c["usd_per_pp"].is_null(), "{c}");
        assert_eq!(e.kwh_per_pp.is_some(), !c["kwh_per_pp"].is_null(), "{c}");
        if let (Some(got), Some(want)) = (e.usd_per_pp, num(&c["usd_per_pp"])) {
            assert!(close(got, want), "{c}");
        }
        if let (Some(got), Some(want)) = (e.kwh_per_pp, num(&c["kwh_per_pp"])) {
            assert!(close(got, want), "{c}");
        }
    }
}

#[test]
fn attribution_matches_the_fixture_and_is_unknown_when_an_arm_is_missing() {
    for c in fixture("stats")["attribution"].as_array().unwrap() {
        let rates: BTreeMap<AblationArm, f64> = c["rates"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (AblationArm::from_str(k).unwrap(), v.as_f64().unwrap()))
            .collect();
        let got = compute_weight_vs_system_attribution(&rates);
        match c["expect"].as_object() {
            None => assert!(got.is_none(), "{c}"),
            Some(want) => {
                let got = serde_json::to_value(got.expect("all six arms")).unwrap();
                for (k, v) in want {
                    assert!(close(got[k].as_f64().unwrap(), v.as_f64().unwrap()), "{k} in {c}");
                }
            }
        }
    }
}

#[test]
fn comparisons_that_cannot_be_labelled_are_refused_as_the_fixture_says() {
    let fx = fixture("stats");
    assert_eq!(MIN_PAIRED_ITEMS, u(&fx["min_paired_items"]));
    assert_eq!(MIN_DISCORDANT_PAIRS, u(&fx["min_discordant_pairs"]));
    for c in fx["compare"].as_array().unwrap() {
        let pairs: Vec<Pair> = c["pairs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| Pair { baseline: p["baseline"].as_bool().unwrap(), candidate: p["candidate"].as_bool().unwrap(), same_run: p["same_run"].as_bool().unwrap() })
            .collect();
        match (compare(&pairs), c["refused"].as_str()) {
            (Err(why), Some(code)) => assert_eq!(why.code(), code, "{}", c["name"]),
            (Ok(got), None) => {
                let (m, want) = (&got.mcnemar, &c["mcnemar"]);
                assert_eq!((m.baseline_only_b, m.candidate_only_c), (u(&want["baseline_only_b"]), u(&want["candidate_only_c"])), "{}", c["name"]);
                assert!(close(m.exact_p_value, want["exact_p_value"].as_f64().unwrap()), "{}", c["name"]);
                assert!(close(m.delta_pp_lower, want["delta_pp_lower"].as_f64().unwrap()), "{} lower {}", c["name"], m.delta_pp_lower);
                assert!(close(m.delta_pp_upper, want["delta_pp_upper"].as_f64().unwrap()), "{} upper {}", c["name"], m.delta_pp_upper);
                assert_eq!(got.inconclusive, c["inconclusive"].as_bool().unwrap(), "{}", c["name"]);
            }
            (got, want) => panic!("{}: got {:?}, fixture says {want:?}", c["name"], got.map(|m| m.mcnemar.exact_p_value)),
        }
    }
}

#[test]
fn power_and_the_items_a_design_needs_match_the_fixture() {
    use crate::receipt::power::{n_required, power_ppm};
    let f = &fixture("stats")["power"];
    for c in f["n_required"].as_array().unwrap() {
        let got = n_required(c["delta_ppt"].as_u64().unwrap(), c["d_ppm"].as_u64().unwrap(), c["target_ppm"].as_u64().unwrap());
        assert_eq!(got.map(|n| n as u64), c["n_required"].as_u64(), "{c}");
    }
    for c in f["power"].as_array().unwrap() {
        assert_eq!(power_ppm(u(&c["n"]), c["delta_ppt"].as_u64().unwrap(), c["d_ppm"].as_u64().unwrap()), c["power_ppm"].as_u64().unwrap(), "{c}");
    }
}

#[test]
fn the_sign_test_over_lineages_matches_the_fixture() {
    for c in fixture("stats")["sign_test"].as_array().unwrap() {
        assert_eq!(crate::receipt::verify::sign_test_ppm(u(&c["positive"]), u(&c["n"])), c["p_ppm"].as_u64(), "{c}");
    }
}
