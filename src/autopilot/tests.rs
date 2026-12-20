use std::collections::BTreeMap;
use std::sync::Mutex;

use anyhow::Result;
use serde_json::json;

use crate::wsp::guard::{AtomicRollbackStore, DeltaPatch, DeltaPatchPolicy, TensorDelta};
use crate::wsp::math::{sha256_hex_bytes, Matrix};

use super::*;

#[test]
fn seven_tuple_cache_invalidates_on_every_single_field() {
    let base = EvalCacheKey {
        checkpoint_sha256: "ckpt-a".into(),
        engine_commit: "eng-1".into(),
        runtime_config_sha256: "cfg-1".into(),
        harness_sha256: "harn-1".into(),
        prompt_digest: "prm-1".into(),
        seed: 42,
        item_id: "item-0".into(),
    };
    let mut cache = EvalCache::new();
    cache.insert(base.clone(), true, 1.0, "out-0".into());
    assert!(cache.get(&base).is_some());
    assert_eq!(cache.hits(), 1);

    let mutations = vec![
        EvalCacheKey { checkpoint_sha256: "ckpt-b".into(), ..base.clone() },
        EvalCacheKey { engine_commit: "eng-2".into(), ..base.clone() },
        EvalCacheKey { runtime_config_sha256: "cfg-2".into(), ..base.clone() },
        EvalCacheKey { harness_sha256: "harn-2".into(), ..base.clone() },
        EvalCacheKey { prompt_digest: "prm-2".into(), ..base.clone() },
        EvalCacheKey { seed: 43, ..base.clone() },
        EvalCacheKey { item_id: "item-1".into(), ..base.clone() },
    ];
    for mutated in mutations {
        assert_ne!(mutated.digest(), base.digest());
        assert!(cache.get(&mutated).is_none());
    }
    assert_eq!(cache.misses(), 7);

    // Verify JSONL roundtrip persistence.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("eval_cache.jsonl");
    cache.save_jsonl(&path).unwrap();
    let mut reloaded = EvalCache::load_jsonl(&path).unwrap();
    assert_eq!(reloaded.len(), 1);
    assert!(reloaded.get(&base).is_some());
}

#[test]
fn decontam_detects_lexical_13gram_semantic_tfidf_and_duplicate_ids() {
    let dev_clean = vec![
        DecontamDocument {
            id: "dev-1".into(),
            split: "T_dev".into(),
            text: "Implement a lock-free ring buffer in Rust with acquire release memory ordering semantics".into(),
        },
        DecontamDocument {
            id: "dev-2".into(),
            split: "T_dev".into(),
            text: "Derive the eigenvalues of a tridiagonal Toeplitz matrix using Chebyshev polynomials".into(),
        },
    ];
    let res_clean = vec![
        DecontamDocument {
            id: "res-1".into(),
            split: "P_reserved".into(),
            text: "Explain oceanic thermohaline circulation patterns driven by Antarctic salinity gradients".into(),
        },
        DecontamDocument {
            id: "res-2".into(),
            split: "P_reserved".into(),
            text: "Optimize greenhouse tomato irrigation schedules under Mediterranean summer humidity".into(),
        },
    ];
    let ok = verify_decontamination(&dev_clean, &res_clean, 13, 0.55);
    assert!(ok.clean, "clean splits failed decontam: {ok:?}");
    assert!(ok.max_observed_cosine < 0.55);

    // Lexical 13-gram verbatim leak.
    let shared_13 = "the quick brown fox jumps gracefully over the lazy sleeping hound near dusk";
    let dev_lex = vec![DecontamDocument {
        id: "dev-lex".into(),
        split: "T_dev".into(),
        text: format!("Alpha preface {shared_13} omega epilogue"),
    }];
    let res_lex = vec![DecontamDocument {
        id: "res-lex".into(),
        split: "P_reserved".into(),
        text: format!("Different intro {shared_13} completely distinct conclusion about astronomy"),
    }];
    let rep_lex = verify_decontamination(&dev_lex, &res_lex, 13, 0.99);
    assert!(!rep_lex.clean);
    assert!(rep_lex.lexical_hits >= 1);

    // Semantic TF-IDF cosine >= 0.55 paraphrase leak (no 13-gram match).
    let dev_sem = vec![DecontamDocument {
        id: "dev-sem".into(),
        split: "T_dev".into(),
        text: "quantum error correction surface code stabilizer syndrome decoding lattice".into(),
    }];
    let res_sem = vec![DecontamDocument {
        id: "res-sem".into(),
        split: "P_reserved".into(),
        text: "lattice syndrome decoding stabilizer surface code quantum error correction".into(),
    }];
    let rep_sem = verify_decontamination(&dev_sem, &res_sem, 13, 0.55);
    assert!(!rep_sem.clean);
    assert!(rep_sem.semantic_hits >= 1);
    assert!(rep_sem.max_observed_cosine >= 0.55);

    // Duplicate ID disjointness violation.
    let res_dup = vec![DecontamDocument {
        id: "dev-1".into(),
        split: "P_reserved".into(),
        text: "Completely unrelated botanical taxonomy question about alpine lichens".into(),
    }];
    let rep_dup = verify_decontamination(&dev_clean, &res_dup, 13, 0.55);
    assert!(!rep_dup.clean);
    assert_eq!(rep_dup.duplicate_ids, vec!["dev-1".to_string()]);
}

// Synthetic test harness for the 6-step surgical-1by1-autopilot-v1 state machine.
// Each dev item `item-i` passes iff weight entry `(0, i)` exceeds 0.0005.
// Control item `ctrl-0` passes iff weight entry `(1, 0)` stays >= 0.0.
struct SlotEvaluator;

impl DevEvaluator for SlotEvaluator {
    fn evaluate(&self, item: &DevItem, weights: &BTreeMap<String, Matrix>) -> Result<EvalResult> {
        let w = &weights["model.layers.8.mlp.down_proj.weight"];
        let passed = if let Some(idx_str) = item.item_id.strip_prefix("dev-") {
            let idx: usize = idx_str.parse()?;
            w.get(0, idx) > 0.0005
        } else if item.item_id == "ctrl-0" {
            w.get(1, 0) >= 0.0
        } else {
            true
        };
        let score = if passed { 1.0 } else { 0.0 };
        let digest = sha256_hex_bytes(format!("{}:{passed}", item.item_id).as_bytes());
        Ok(EvalResult {
            passed,
            score,
            output_digest: digest,
        })
    }
}

struct SlotProposer {
    sabotage_item: Option<String>,
}

impl PatchProposer for SlotProposer {
    fn propose(
        &self,
        step: usize,
        failing_item: &DevItem,
        weights: &BTreeMap<String, Matrix>,
    ) -> Result<Option<DeltaPatch>> {
        let w = &weights["model.layers.8.mlp.down_proj.weight"];
        let idx: usize = failing_item
            .item_id
            .strip_prefix("dev-")
            .unwrap()
            .parse()?;
        let mut delta = Matrix::zeros(w.rows, w.cols);
        delta.set(0, idx, 0.001);
        if self.sabotage_item.as_deref() == Some(failing_item.item_id.as_str()) {
            // Break negative control item `ctrl-0`.
            delta.set(1, 0, -0.002);
        }
        Ok(Some(DeltaPatch {
            patch_id: format!("patch-{step}-{}", failing_item.item_id),
            tensors: vec![TensorDelta {
                name: "model.layers.8.mlp.down_proj.weight".into(),
                delta,
                base: None,
                calign_leak: 1e-13,
            }],
        }))
    }
}

struct StaticReservedOracle {
    decision: GateDecision,
}

impl ReservedGateOracle for StaticReservedOracle {
    fn judge(
        &self,
        _baseline_sha256: &str,
        _candidate_sha256: &str,
        accepted_edits: usize,
    ) -> Result<ReservedGateVerdict> {
        Ok(ReservedGateVerdict {
            decision: self.decision,
            score_delta_pp: if self.decision == GateDecision::Submit {
                (accepted_edits as f64) * 1.5
            } else {
                -0.8
            },
            p_value: 0.012,
            reason: format!("opaque P_reserved verdict {:?}", self.decision),
        })
    }
}

fn make_base_store() -> AtomicRollbackStore {
    let mut m = Matrix::identity(16);
    // Keep row 0 entries at 0.0 so dev items start failing, row 1 col 0 at +0.001 so ctrl-0 passes.
    for c in 0..16 {
        m.set(0, c, 0.0);
    }
    m.set(1, 0, 0.001);
    let mut map = BTreeMap::new();
    map.insert("model.layers.8.mlp.down_proj.weight".to_string(), m);
    AtomicRollbackStore::new("rev-base", map)
}

fn make_cfg(run_id: &str) -> AutopilotConfig {
    AutopilotConfig {
        run_id: run_id.into(),
        model_id: "generic-transformer-7b".into(),
        engine_commit: "abc1234".into(),
        runtime_config_sha256: "rt-sha".into(),
        harness_sha256: "harn-sha".into(),
        seed: 7,
        max_iterations: 6,
        watermark_interval_k: 5,
        policy: DeltaPatchPolicy::default(),
    }
}

#[test]
fn autopilot_six_step_submit_watermark_and_negative_control_rollback() {
    let mut store = make_base_store();
    let mut cache = EvalCache::new();
    let dev_items: Vec<DevItem> = (0..6)
        .map(|i| DevItem::new(format!("dev-{i}"), format!("dev-family-{i}"), format!("prompt {i}")))
        .collect();
    let controls = vec![DevItem::new("ctrl-0", "ctrl-0", "control prompt 0")];
    let heldout = vec![DevItem::new("held-0", "held-0", "held-out prompt 0"), DevItem::new("held-1", "held-1", "held-out prompt 1")];
    let cfg = make_cfg("run-submit-1");

    // Sabotage dev-2 so it regresses ctrl-0 and triggers atomic rollback!
    let proposer = SlotProposer {
        sabotage_item: Some("dev-2".into()),
    };
    let oracle = StaticReservedOracle {
        decision: GateDecision::Submit,
    };

    let rep = run_surgical_autopilot(
        &cfg,
        &mut store,
        &mut cache,
        &dev_items,
        &controls,
        &heldout,
        &SlotEvaluator,
        &proposer,
        &oracle,
    )
    .unwrap();

    assert_eq!(rep.protocol, AUTOPILOT_PROTOCOL_VERSION);
    assert_eq!(rep.accepted_edits, 5);
    assert_eq!(rep.rejected_edits, 1);
    assert_eq!(rep.rollbacks, 1);
    assert_eq!(rep.watermarks.len(), 1, "K=5 watermark should fire once");
    assert!(!rep.watermarks[0].rolled_back);
    assert_eq!(rep.reserved_gate.decision, GateDecision::Submit);
    assert!(rep.final_selection_score > rep.baseline_selection_score);
    assert!(rep.negative_controls.iter().any(|nc| nc.regressed));
    assert!(rep.cache_hits > 0);
}

#[test]
fn autopilot_withdraw_rolls_back_to_baseline_and_labels_the_report_local() {
    let mut store = make_base_store();
    let baseline_sha = store.active_sha256();
    let mut cache = EvalCache::new();
    let dev_items = vec![
        DevItem::new("dev-0", "dev-0", "p0"),
        DevItem::new("dev-1", "dev-1", "p1"),
    ];
    let cfg = make_cfg("run-withdraw-1");
    let proposer = SlotProposer { sabotage_item: None };
    let oracle = StaticReservedOracle {
        decision: GateDecision::Withdraw,
    };

    let rep = run_surgical_autopilot(
        &cfg,
        &mut store,
        &mut cache,
        &dev_items,
        &[],
        &[DevItem::new("held-0", "held-0", "held-out prompt 0")],
        &SlotEvaluator,
        &proposer,
        &oracle,
    )
    .unwrap();

    assert_eq!(rep.reserved_gate.decision, GateDecision::Withdraw);
    assert_eq!(rep.final_sha256, baseline_sha, "WITHDRAW must roll back to baseline");
    assert_eq!(rep.label, crate::local::UNVERIFIED);
    let json = serde_json::to_value(&rep).unwrap();
    assert_eq!(json["label"], "local, unverified");
    assert!(json.get("evidence_refs").is_none(), "nothing is uploaded, so there is nothing to cite");
    assert!(json["reserved_gate"].get("evidence_refs").is_none());
}

#[test]
fn the_autopilot_schema_names_no_cloud_door_and_says_where_a_result_comes_from() {
    let schema = crate::autopilot::cli::autopilot_protocol_schema();
    let text = schema.to_string();
    for door in ["/v1/research", "expected-runs", "/v1/workflow", "artifacts"] {
        assert!(!text.contains(door), "schema still names {door}");
    }
    assert!(schema.get("control_plane_endpoints").is_none());
    assert_eq!(schema["filing"], "none");
    assert_eq!(schema["result_label"], "local, unverified");
    assert_eq!(schema["result"], "hanzo eval run (POST /v1/eval/runs)");
}

/// Counts how often each item is scored, so a test can see what the loop looked at.
struct Counting {
    inner: SlotEvaluator,
    seen: Mutex<BTreeMap<String, usize>>,
}

impl DevEvaluator for Counting {
    fn evaluate(&self, item: &DevItem, weights: &BTreeMap<String, Matrix>) -> Result<EvalResult> {
        *self.seen.lock().unwrap().entry(item.item_id.clone()).or_default() += 1;
        self.inner.evaluate(item, weights)
    }
}

#[test]
fn heldout_items_are_scored_twice_and_never_selected_on() {
    let mut store = make_base_store();
    let mut cache = EvalCache::new();
    let dev_items: Vec<DevItem> = (0..4).map(|i| DevItem::new(format!("dev-{i}"), format!("dev-family-{i}"), format!("prompt {i}"))).collect();
    let heldout = vec![DevItem::new("dev-9", "dev-9", "held-out prompt 9"), DevItem::new("dev-8", "dev-8", "held-out prompt 8")];
    let evaluator = Counting { inner: SlotEvaluator, seen: Mutex::new(BTreeMap::new()) };
    let oracle = StaticReservedOracle { decision: GateDecision::Submit };

    let rep = run_surgical_autopilot(
        &make_cfg("run-heldout-1"),
        &mut store,
        &mut cache,
        &dev_items,
        &[],
        &heldout,
        &evaluator,
        &SlotProposer { sabotage_item: None },
        &oracle,
    )
    .unwrap();

    assert_eq!(rep.accepted_edits, 4);
    let seen = evaluator.seen.lock().unwrap();
    for h in &heldout {
        assert_eq!(seen[&h.item_id], 2, "held-out `{}` is scored before the first edit and after the last, no more", h.item_id);
        assert!(rep.steps.iter().all(|s| s.target_item_id != h.item_id), "a held-out item was chosen as an edit target");
        assert!(rep.negative_controls.iter().all(|n| n.control_item_id != h.item_id));
    }
    assert!(rep.final_selection_score > rep.baseline_selection_score, "the loop improves what it chose on");
    assert_eq!(rep.final_heldout_score, rep.baseline_heldout_score, "and says nothing about held-out items it did not generalise to");
}

#[test]
fn overlapping_or_empty_heldout_is_refused_before_anything_runs() {
    let dev_items = vec![DevItem::new("dev-0", "dev-0", "prompt 0"), DevItem::new("dev-1", "dev-1", "prompt 1")];
    let controls = vec![DevItem::new("ctrl-0", "ctrl-0", "control prompt 0")];
    let oracle = StaticReservedOracle { decision: GateDecision::Submit };
    let cases: Vec<(&str, Vec<DevItem>)> = vec![
        ("report side is empty", vec![]),
        ("`dev-1` is on both", vec![DevItem::new("dev-1", "dev-1", "something new")]),
        ("`twin` is in a family that has items on the select side", vec![DevItem::new("twin", "dev-0", "a perturbed twin of prompt 0")]),
        ("`nameless` names no family", vec![DevItem::new("nameless", " ", "an item with no family")]),
        ("`late` repeats a select-side prompt", vec![DevItem::new("late", "late", "prompt 0")]),
        ("`copy` repeats a select-side prompt", vec![DevItem::new("copy", "copy", "control prompt 0")]),
    ];
    for (needle, heldout) in cases {
        let mut store = make_base_store();
        let before = store.active_sha256();
        let err = run_surgical_autopilot(
            &make_cfg("run-overlap-1"),
            &mut store,
            &mut EvalCache::new(),
            &dev_items,
            &controls,
            &heldout,
            &SlotEvaluator,
            &SlotProposer { sabotage_item: None },
            &oracle,
        )
        .unwrap_err();
        assert!(err.to_string().contains(needle), "{err} should contain {needle}");
        assert_eq!(store.active_sha256(), before);
    }
}

#[test]
fn a_prompt_digest_that_is_not_the_prompts_is_refused_and_a_renumbered_twin_is_a_twin() {
    let dev = vec![DevItem::new("dev-0", "fam-a", "Compute the sum of 12 and 7 and report it")];
    let oracle = StaticReservedOracle { decision: GateDecision::Submit };
    let refused = |heldout: Vec<DevItem>| {
        run_surgical_autopilot(
            &make_cfg("run-twin-1"),
            &mut make_base_store(),
            &mut EvalCache::new(),
            &dev,
            &[],
            &heldout,
            &SlotEvaluator,
            &SlotProposer { sabotage_item: None },
            &oracle,
        )
        .unwrap_err()
        .to_string()
    };
    // The file says another digest than the prompt's: refused, whatever it says.
    let mut forged = DevItem::new("held-0", "fam-b", "A different held-out question about tides");
    forged.prompt_digest = "f".repeat(64);
    assert!(refused(vec![forged]).contains("prompt_digest"));
    // Honest digests, the same template with other numbers and other spacing: the same prompt.
    let twin = DevItem::new("held-1", "fam-b", "compute the SUM of 31 and 9   and report it");
    assert!(refused(vec![twin]).contains("repeats a select-side prompt"));
}
