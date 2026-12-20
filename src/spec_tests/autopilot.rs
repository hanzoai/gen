//! The autopilot's cache key, surgical budget, watermark, decontamination and selection/report split, and the identity gate.

use serde_json::Value;

use super::{close, fixture};
use crate::autopilot::split::{assign, ensure_disjoint, normalise, Entry, Split};
use crate::autopilot::decontam::{verify_decontamination, DecontamDocument};
use crate::autopilot::engine::{watermark_regressed, AutopilotConfig};
use crate::autopilot::EvalCacheKey;
use crate::learning::verify_real_identity_digests;
use crate::wsp::guard::DeltaPatchPolicy;

#[test]
fn the_cache_key_matches_the_fixture() {
    let cases = fixture("autopilot")["cache_key"].as_array().unwrap().clone();
    for c in &cases {
        let key: EvalCacheKey = serde_json::from_value(c["key"].clone()).unwrap();
        assert_eq!(key.digest(), c["digest"].as_str().unwrap(), "{c}");
    }
}

#[test]
fn the_surgical_budget_and_watermark_match_the_fixture() {
    let fx = fixture("autopilot");
    for c in fx["config"].as_array().unwrap() {
        let cfg = AutopilotConfig {
            run_id: "r".into(),
            model_id: "m".into(),
            engine_commit: "e".into(),
            runtime_config_sha256: "c".into(),
            harness_sha256: "h".into(),
            seed: 1,
            max_iterations: 1,
            watermark_interval_k: c["watermark_interval_k"].as_u64().unwrap() as usize,
            policy: DeltaPatchPolicy {
                max_tensors: c["max_tensors"].as_u64().unwrap() as usize,
                max_rel_frob: c["max_rel_frob"].as_f64().unwrap(),
                max_calign_leak: c["max_calign_leak"].as_f64().unwrap(),
                lora_forbidden: c["lora_forbidden"].as_bool().unwrap(),
                ..DeltaPatchPolicy::default()
            },
        };
        assert_eq!(cfg.validate().is_ok(), c["ok"].as_bool().unwrap(), "{c}");
    }
    for c in fx["watermark"].as_array().unwrap() {
        assert_eq!(watermark_regressed(c["previous"].as_f64().unwrap(), c["observed"].as_f64().unwrap()), c["regressed"].as_bool().unwrap(), "{c}");
    }
}

fn docs(v: &serde_json::Value) -> Vec<DecontamDocument> {
    serde_json::from_value(v.clone()).unwrap()
}

#[test]
fn decontamination_matches_the_fixture() {
    for c in fixture("autopilot")["decontam"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let r = verify_decontamination(&docs(&c["dev"]), &docs(&c["reserved"]), c["ngram_size"].as_u64().unwrap() as usize, c["max_tfidf_cosine"].as_f64().unwrap());
        let w = &c["expect"];
        assert_eq!(r.clean, w["clean"].as_bool().unwrap(), "{name}");
        assert_eq!(r.ngram_size as u64, w["ngram_size"].as_u64().unwrap(), "{name}");
        assert_eq!(serde_json::to_value(&r.duplicate_ids).unwrap(), w["duplicate_ids"], "{name}");
        assert_eq!((r.lexical_hits as u64, r.semantic_hits as u64), (w["lexical_hits"].as_u64().unwrap(), w["semantic_hits"].as_u64().unwrap()), "{name}");
        assert!(close(r.max_observed_cosine, w["max_observed_cosine"].as_f64().unwrap()), "{name}: {}", r.max_observed_cosine);
        let want_hits = w["hits"].as_array().unwrap();
        assert_eq!(r.hits.len(), want_hits.len(), "{name}");
        for (h, wh) in r.hits.iter().zip(want_hits) {
            assert_eq!((h.dev_id.as_str(), h.reserved_id.as_str(), h.kind.as_str()), (wh["dev_id"].as_str().unwrap(), wh["reserved_id"].as_str().unwrap(), wh["kind"].as_str().unwrap()), "{name}");
            assert_eq!(h.lexical_13gram_matches as u64, wh["lexical_13gram_matches"].as_u64().unwrap(), "{name}");
            assert!(close(h.tfidf_cosine, wh["tfidf_cosine"].as_f64().unwrap()), "{name}");
        }
    }
}

#[test]
fn the_identity_gate_matches_the_fixture() {
    for c in fixture("identity")["cases"].as_array().unwrap() {
        let got = verify_real_identity_digests(c["base_model_sha256"].as_str(), c["tokenizer_sha256"].as_str(), c["model"].as_str().unwrap());
        assert_eq!(got.is_ok(), c["ok"].as_bool().unwrap(), "{}", c["name"]);
    }
}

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
fn split_is_the_default_side_for_a_task_that_names_none() {
    assert_eq!(Split::default(), Split::Report);
}
