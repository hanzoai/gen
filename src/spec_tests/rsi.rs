//! The selection/report split and RecursiveSI: vocabulary, sandbox, the run's receipt, analysis.

use std::str::FromStr;

use serde_json::Value;

use super::{close, fixture};
use crate::learning::engine_identity::pin;
use crate::learning::runtime::EngineLearningIdentity;
use crate::rsi::split::{assign, ensure_disjoint, normalise, Entry, Split};
use crate::receipt::emit::Reach;
use crate::receipt::{verify, Inputs, State};
use crate::rsi::{analyze_outcomes, AblationArm, ItemOutcome, RsiRunConfig, RsiTask, RsiTrack, SandboxIsolationPolicy};

#[test]
fn the_split_assigns_the_same_side_in_every_language() {
    for c in fixture("split")["assign"].as_array().unwrap() {
        let got = assign(c["item_id"].as_str().unwrap(), c["seed"].as_u64().unwrap(), c["report_per_mille"].as_u64().unwrap() as u32);
        assert_eq!(got.as_str(), c["expect"].as_str().unwrap(), "{c}");
    }
}

fn entries(v: &Value) -> Vec<Entry> {
    v.as_array().unwrap().iter().map(|e| Entry::new(e["id"].as_str().unwrap(), e["family"].as_str().unwrap(), e["prompt"].as_str().unwrap())).collect()
}

#[test]
fn prompts_are_normalised_as_the_fixture_says() {
    for c in fixture("split")["normalise"].as_array().unwrap() {
        assert_eq!(normalise(c["prompt"].as_str().unwrap()), c["normalised"].as_str().unwrap(), "{c}");
    }
}

#[test]
fn disjointness_matches_the_fixture() {
    for c in fixture("split")["disjoint"].as_array().unwrap() {
        let got = ensure_disjoint(&entries(&c["select"]), &entries(&c["report"]));
        assert_eq!(got.err().map(|e| e.code()), c["error"].as_str(), "{}", c["name"]);
    }
}

#[test]
fn the_vocabulary_matches_the_fixture() {
    let fx = fixture("rsi");
    let tracks: Vec<&str> = RsiTrack::ALL.iter().map(|t| t.as_str()).collect();
    let want: Vec<&str> = fx["tracks"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    assert_eq!(tracks, want);
    let arms = fx["arms"].as_array().unwrap();
    assert_eq!(AblationArm::ALL.len(), arms.len());
    for (arm, want) in AblationArm::ALL.iter().zip(arms) {
        assert_eq!(arm.as_str(), want["id"].as_str().unwrap());
        assert_eq!(arm.modifies_weights(), want["modifies_weights"].as_bool().unwrap(), "{want}");
        assert_eq!(arm.modifies_system_harness(), want["modifies_system_harness"].as_bool().unwrap(), "{want}");
    }
    for c in fx["parse_track"].as_array().unwrap() {
        assert_eq!(RsiTrack::from_str(c["raw"].as_str().unwrap()).ok().map(|t| t.as_str()), c["track"].as_str(), "{c}");
    }
    for c in fx["parse_arm"].as_array().unwrap() {
        assert_eq!(AblationArm::from_str(c["raw"].as_str().unwrap()).ok().map(|a| a.as_str()), c["arm"].as_str(), "{c}");
    }
}

#[test]
fn the_sandbox_and_the_checkpoint_pin_match_the_fixture() {
    let fx = fixture("rsi");
    for c in fx["sandbox"].as_array().unwrap() {
        let p = SandboxIsolationPolicy { runtime: c["runtime"].as_str().unwrap().into(), ..SandboxIsolationPolicy::default() };
        assert_eq!(p.validate().is_ok(), c["ok"].as_bool().unwrap(), "{c}");
    }
    let real = "ab".repeat(32);
    for c in fx["checkpoint"].as_array().unwrap() {
        let cfg = RsiRunConfig::full_matrix("r", "m", c["sha"].as_str().unwrap(), real.as_str());
        assert_eq!(cfg.validate().is_ok(), c["ok"].as_bool().unwrap(), "{c}");
    }
    for c in fx["harness"].as_array().unwrap() {
        let cfg = RsiRunConfig::full_matrix("r", "m", real.as_str(), c["sha"].as_str().unwrap());
        assert_eq!(cfg.validate().is_ok(), c["ok"].as_bool().unwrap(), "{c}");
    }
}

fn outcomes(v: &Value) -> Vec<ItemOutcome> {
    serde_json::from_value(v.clone()).unwrap()
}

/// One task per distinct item of `outcomes`: the fixtures name the items and nothing else.
fn tasks_of(outcomes: &[ItemOutcome]) -> Vec<RsiTask> {
    let mut seen = std::collections::BTreeSet::new();
    outcomes
        .iter()
        .filter(|o| seen.insert((o.track, o.item_id.clone())))
        .map(|o| RsiTask {
            item_id: o.item_id.clone(),
            track: o.track,
            family: format!("family of {}", o.item_id),
            prompt: format!("distinct task text number {} of {}", o.item_id, o.track),
            verifier_cmd: "true".into(),
            split: o.split,
            setup_files: Default::default(),
            verifier_files: Vec::new(),
            grader_files: Default::default(),
            sealed: false,
        })
        .collect()
}

fn analyse(cfg: &RsiRunConfig, outcomes: Vec<ItemOutcome>) -> anyhow::Result<crate::rsi::RecursiveSiReport> {
    analyze_outcomes(cfg, &tasks_of(&outcomes), outcomes, Reach::Mock, &[], "2026-12-01T00:00:00Z")
}

/// What is wrong with the schema or a hash of a receipt: check 1 of `hanzo eval verify`, empty when it holds.
fn receipt_flaws(receipt: &Value) -> Vec<String> {
    let (checks, _) = verify(receipt, &Inputs { ledger: None, chain: None, regrade: None });
    if checks[0].state == State::Pass { Vec::new() } else { checks[0].reasons.clone() }
}

#[test]
fn the_receipt_of_a_run_holds_and_every_tamper_breaks_it() {
    let a = &fixture("rsi")["analyze"];
    let report = analyse(&cfg_for(&strs(&a["tracks"]), &strs(&a["arms"])), outcomes(&a["outcomes"])).unwrap();
    assert_eq!(report.receipt["kind"], "rsi");
    assert_eq!(receipt_flaws(&report.receipt), Vec::<String>::new());
    for (what, at, to) in [("an outcome", "/samples/0/outcome", "fail"), ("a split", "/samples/0/split", "select"), ("an item", "/samples/1/item_id", "RSI-Code/other")] {
        let mut r = report.receipt.clone();
        *r.pointer_mut(at).unwrap() = to.into();
        assert!(!receipt_flaws(&r).is_empty(), "{what} was edited and the receipt still holds");
    }
}

fn cfg_for(tracks: &[&str], arms: &[&str]) -> RsiRunConfig {
    let mut cfg = RsiRunConfig::full_matrix("fixture", "m", "ab".repeat(32), "cd".repeat(32));
    cfg.tracks = tracks.iter().map(|t| RsiTrack::from_str(t).unwrap()).collect();
    cfg.arms = arms.iter().map(|a| AblationArm::from_str(a).unwrap()).collect();
    cfg
}

fn strs(v: &Value) -> Vec<&str> {
    v.as_array().unwrap().iter().map(|x| x.as_str().unwrap()).collect()
}

#[test]
fn the_analysis_matches_the_fixture() {
    let a = &fixture("rsi")["analyze"];
    let report = analyse(&cfg_for(&strs(&a["tracks"]), &strs(&a["arms"])), outcomes(&a["outcomes"])).unwrap();
    let want = a["expect"].as_array().unwrap();
    assert_eq!(report.summaries.len(), want.len());
    for (s, w) in report.summaries.iter().zip(want) {
        let at = format!("{} / {}", w["track"], w["arm"]);
        assert_eq!((s.track.as_str(), s.arm.as_str()), (w["track"].as_str().unwrap(), w["arm"].as_str().unwrap()));
        assert_eq!((s.wilson_95.passes as u64, s.wilson_95.total as u64), (w["passes"].as_u64().unwrap(), w["total"].as_u64().unwrap()), "{at}");
        assert!(close(s.wilson_95.lower, w["lower"].as_f64().unwrap()) && close(s.wilson_95.upper, w["upper"].as_f64().unwrap()), "{at}");
        assert_eq!(s.infra_errors as u64, w["infra_errors"].as_u64().unwrap(), "{at}");
        assert_eq!(s.contended as u64, w["contended"].as_u64().unwrap(), "{at}");
        assert_eq!(s.comparison_refused.as_deref(), w["comparison_refused"].as_str(), "{at}");
        assert_eq!(s.inconclusive, w["inconclusive"].as_bool().unwrap(), "{at}");
        assert_eq!(s.efficiency.delta_pp_vs_baseline, w["delta_pp_vs_baseline"].as_f64(), "{at}");
        match (&s.mcnemar_vs_baseline, w["b"].as_u64()) {
            (Some(m), Some(b)) => {
                assert_eq!((m.baseline_only_b as u64, m.candidate_only_c as u64), (b, w["c"].as_u64().unwrap()), "{at}");
                assert!(close(m.exact_p_value, w["exact_p_value"].as_f64().unwrap()) && close(m.delta_pp, w["delta_pp"].as_f64().unwrap()), "{at}");
                assert!(close(m.delta_pp_lower, w["delta_pp_lower"].as_f64().unwrap()) && close(m.delta_pp_upper, w["delta_pp_upper"].as_f64().unwrap()), "{at}");
            }
            (None, None) => {}
            (got, want) => panic!("{at}: {got:?} vs {want:?}"),
        }
        assert_eq!(s.efficiency.total_usd.is_some(), !w["total_usd"].is_null(), "{at}");
        assert_eq!(s.efficiency.usd_per_pp.is_some(), !w["usd_per_pp"].is_null(), "{at}");
    }
    assert_eq!(a["attribution"], "none");
    assert!(report.per_track_attribution.is_empty() && report.global_attribution.is_none(), "three arms of six: attribution is unknown");
    assert_eq!(receipt_flaws(&report.receipt), Vec::<String>::new());
}

#[test]
fn analyses_that_cannot_stand_are_refused() {
    for c in fixture("rsi")["analyze_refused"].as_array().unwrap() {
        let err = analyse(&cfg_for(&["RSI-Code"], &["frozen_baseline", "rag"]), outcomes(&c["outcomes"])).unwrap_err().to_string();
        let needle = match c["error"].as_str().unwrap() {
            "no_model_call" => "no model call behind it",
            "infra_rate" => "never reached the model",
            "contended_rate" => "contended or unmeasured host",
            "duplicate_outcome" => "more than one outcome",
            other => panic!("unknown refusal {other}"),
        };
        assert!(err.contains(needle), "{}: {err}", c["name"]);
    }
}

#[test]
fn the_engine_pin_matches_the_fixture() {
    for c in fixture("identity")["pin"].as_array().unwrap() {
        let identity: EngineLearningIdentity = serde_json::from_value(c["identity"].clone()).unwrap();
        let got = pin("http://engine", &identity, c["expected_sha256"].as_str().unwrap(), c["requested_model"].as_str());
        assert_eq!(got.is_ok(), c["ok"].as_bool().unwrap(), "{}: {:?}", c["name"], got.as_ref().err());
        if let Ok(v) = got {
            assert_eq!(Some(v.build.as_str()), c["build"].as_str(), "{}", c["name"]);
            assert_eq!(Some(v.base_model_sha256.as_str()), c["base_model_sha256"].as_str(), "{}", c["name"]);
        }
    }
}

#[test]
fn split_is_the_default_side_for_a_task_that_names_none() {
    assert_eq!(Split::default(), Split::Report);
}
