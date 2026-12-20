//! The cases of `spec/fixtures/verify.json`: what each mutation of a golden run is, and what the
//! verifier must answer. The answers are written here by hand from the rule each mutation breaks.

use serde_json::{json, Value};

use super::verify_world::{golden, golden_chain, golden_method, h, item, prompt_hash, World, LINEAGES};
use crate::receipt::hash::receipt_hash;
use crate::receipt::{report, verify, ChainSnapshot, Inputs, Snapshot};

fn set(on: &str, path: &str, value: Value) -> Value {
    json!({"on": on, "op": "set", "path": path, "value": value})
}

fn set_where(at: Value, path: &str, value: Value) -> Value {
    json!({"on": "samples", "op": "set", "where": at, "path": path, "value": value})
}

fn remove_where(at: Value) -> Value {
    json!({"on": "samples", "op": "remove", "where": at})
}

fn expect(verdict: &str, fails: &[u8], unknowns: &[u8]) -> Value {
    json!({"verdict": verdict, "fails": fails, "unknowns": unknowns})
}

struct Case(Value);

impl Case {
    fn new(name: &str, base: &str, patches: Vec<Value>, reseal: &str, want: Value) -> Self {
        Case(json!({"name": name, "base": base, "patches": patches, "reseal": reseal, "expect": want}))
    }
    fn without_ledger(mut self) -> Self {
        self.0["no_ledger"] = json!(true);
        self
    }
    fn without_chain(mut self) -> Self {
        self.0["no_chain"] = json!(true);
        self
    }
}

/// Both golden runs claim the statistics their samples give, as integers.
fn with_stats(mut w: World) -> World {
    let (checks, _) = verify(&w.receipt, &Inputs { ledger: None, chain: None });
    let checks: Vec<_> = checks.into_iter().filter(|c| c.id == 10).collect();
    let ev = checks.last().map(|c| c.evidence.clone()).unwrap_or(Value::Null);
    w.receipt["stats"] = json!({"arms": ev["arms"], "contrasts": ev["contrasts"]});
    w.receipt["chain"]["receipt_sha256"] = json!(receipt_hash(&w.receipt));
    w
}

fn world(w: &World) -> Value {
    json!({"receipt": w.receipt, "ledger": w.ledger, "chain": w.chain})
}

/// Arm `arm`'s report samples all fail, as an arm that never followed an instruction.
fn all_fail(arm: &str) -> Vec<Value> {
    let at = json!({"/arm": arm, "/split": "report"});
    vec![set_where(at.clone(), "/outcome", json!("fail")), set_where(at.clone(), "/score_micros", json!(0)), set_where(at, "/native_score_micros", json!(0))]
}

fn infra_on(arm: &str, items: std::ops::Range<usize>) -> Vec<Value> {
    let mut p = vec![set("receipt", "/stats", Value::Null)];
    for i in items {
        let at = json!({"/item_id": item(i), "/arm": arm});
        p.push(set_where(at.clone(), "/outcome", json!("infra_error")));
        p.push(set_where(at.clone(), "/score_micros", Value::Null));
        p.push(set_where(at.clone(), "/native_score_micros", Value::Null));
        p.push(set_where(at, "/infra", json!({"class": "engine", "detail_sha256": h("engine failed"), "detail": null})));
    }
    p
}

pub fn fixture() -> Value {
    let plain = with_stats(golden());
    let method = with_stats(golden_method());
    let chain = with_stats(golden_chain());
    let r00 = prompt_hash("R0", &item(0));
    let r1 = json!({"/arm": "R1", "/split": "report"});
    let first_lineage = json!({"/arm": "L1", "/split": "report"});
    let mut cases: Vec<Case> = vec![
        Case::new("golden", "plain", vec![], "", expect("VERIFIED@L1", &[], &[])),
        Case::new("golden_method", "method", vec![], "", expect("VERIFIED@L1", &[], &[])),
        Case::new("golden_chain", "chain", vec![], "", expect("VERIFIED@L2", &[], &[])),
        // the A-Chain
        Case::new("chain_unreadable", "chain", vec![], "", expect("VERIFIED@L1", &[], &[])).without_chain(),
        Case::new("chain_lacks_a_receipt", "chain", vec![json!({"on": "chain", "op": "delete", "path": format!("/receipts/{r00}")})], "", expect("VERIFIED@L1", &[], &[])),
        Case::new("chain_extra_attempt", "chain", vec![json!({"on": "chain", "op": "append", "path": format!("/receipts/{r00}"), "from": format!("/receipts/{r00}/0")})], "", expect("INVALID", &[11], &[])),
        Case::new("chain_other_model", "chain", vec![set("chain", &format!("/receipts/{r00}/0/receipt/modelSpecHash"), json!(format!("0x{}", h("another model"))))], "", expect("INVALID", &[11], &[])),
        Case::new("chain_weight_hash_differs", "chain", vec![set("chain", &format!("/weights/{}", h("model-spec")), json!(h("other weights")))], "", expect("INVALID", &[11], &[])),
        Case::new("chain_proof_edited", "chain", vec![set("chain", &format!("/receipts/{r00}/0/proof/siblings/0"), json!(format!("0x{}", h("a sibling"))))], "", expect("INVALID", &[11], &[])),
        Case::new("chain_root_not_committed", "chain", vec![set("chain", "/roots", json!([]))], "", expect("INVALID", &[11], &[])),
        Case::new("chain_not_attested", "chain", vec![set("chain", "/attested/100", json!(false))], "", expect("INVALID", &[11], &[])),
        Case::new("chain_plan_is_not_the_run", "chain", vec![json!({"on": "receipt", "op": "delete", "path": "/claim/design/requests/39"})], "all", expect("INVALID", &[11], &[])),
        // the audit's failures
        Case::new("alias_engine", "plain", vec![set("receipt", "/engine/model_id", json!("zen7/api.hanzo.ai")), set("receipt", "/engine/url_class", json!("gateway"))], "receipt", expect("INVALID", &[2], &[])),
        Case::new("mock_engine", "plain", vec![set("receipt", "/engine/url_class", json!("mock"))], "receipt", expect("INVALID", &[2], &[])),
        Case::new("drift_mid_run", "plain", vec![set("receipt", "/engine/probes/1/base_model_sha256", json!(h("another checkpoint")))], "receipt", expect("INVALID", &[2], &[])),
        Case::new("one_probe", "plain", vec![json!({"on": "receipt", "op": "delete", "path": "/engine/probes/1"})], "receipt", expect("INCONCLUSIVE", &[], &[2])),
        Case::new("no_hypothesis_report", "plain", vec![set("receipt", "/claim/hypothesis_id", Value::Null)], "all", expect("INVALID", &[1, 3], &[])),
        Case::new("hypothesis_after_start", "plain", vec![set("ledger", "/hypotheses/hyp-0001/registered_at", json!("2026-12-01T10:07:00Z"))], "", expect("INVALID", &[3], &[])),
        Case::new("hypothesis_of_another_design", "plain", vec![set("ledger", "/hypotheses/hyp-0001/design_hash", json!(h("another design")))], "", expect("INVALID", &[3], &[])),
        Case::new("infra_counted_as_fail", "plain", vec![set_where(json!({"/item_id": item(10), "/arm": "R0"}), "/calls", json!({"n": 0, "request_ids": []}))], "all", expect("INVALID", &[6], &[])),
        Case::new("infra_over_5pct", "plain", infra_on("R1", 0..3), "all", expect("INVALID", &[6], &[])),
        Case::new("busy_host_over_5pct", "plain", [vec![set("receipt", "/stats", Value::Null)], (0..3).map(|i| set_where(json!({"/item_id": item(i), "/arm": "R1"}), "/host_contention/invalidated", json!(true))).collect()].concat(), "all", expect("INVALID", &[6], &[])),
        Case::new("native_score_differs", "plain", vec![set_where(json!({"/item_id": item(2), "/arm": "R0"}), "/native_score_micros", json!(0))], "all", expect("INVALID", &[6], &[])),
        Case::new(
            "token_cap_differs", "plain",
            vec![set("receipt", "/claim/design/arms/1/config/output_limit/max_tokens", json!(2048)), set("receipt", "/arms/1/config/output_limit/max_tokens", json!(2048))],
            "all", expect("INVALID", &[5], &[]),
        ),
        Case::new(
            "treatment_leak", "plain",
            vec![set("receipt", "/claim/design/arms/1/config/sampling/temperature", json!("0.7")), set("receipt", "/arms/1/config/sampling/temperature", json!("0.7"))],
            "all", expect("INVALID", &[5], &[]),
        ),
        Case::new(
            "no_equal_compute_control", "plain",
            vec![
                set("receipt", "/claim/design/arms/1/config/passes", json!(2)),
                set("receipt", "/arms/1/config/passes", json!(2)),
                set("receipt", "/claim/design/arms/1/treatment_paths", json!(["/config/system_prompt_sha256", "/config/passes"])),
                set("receipt", "/claim/design/compute_matched", json!(false)),
            ],
            "all", expect("INVALID", &[5], &[]),
        ),
        Case::new("compute_unmatched", "plain", vec![set_where(r1.clone(), "/tokens/out", json!(128))], "all", expect("INVALID", &[5], &[])),
        // completeness
        Case::new("item_hash_changed", "plain", vec![set_where(json!({"/item_id": "item-05"}), "/item_input_sha256", json!(h("another input")))], "all", expect("INVALID", &[4], &[])),
        Case::new("item_dropped", "plain", vec![remove_where(json!({"/item_id": "item-19"})), set("receipt", "/stats", Value::Null)], "all", expect("INVALID", &[4], &[])),
        // the receipt itself
        Case::new("stats_edited", "plain", vec![set("receipt", "/stats/contrasts/0/p_ppb", json!(1))], "receipt", expect("INVALID", &[10], &[])),
        Case::new("sample_chain_broken", "plain", vec![set_where(json!({"/item_id": "item-05", "/arm": "R0"}), "/duration_ms", json!(2100))], "receipt", expect("INVALID", &[1], &[])),
        Case::new("receipt_edited", "plain", vec![set("receipt", "/created_at", json!("2026-12-02T10:30:00Z"))], "", expect("INVALID", &[1], &[])),
        Case::new("no_request_ids", "plain", vec![set_where(json!({"/item_id": "item-02", "/arm": "R0"}), "/calls/request_ids", json!([]))], "all", expect("INVALID", &[1], &[])),
        Case::new("request_id_claimed_twice", "plain", vec![set_where(json!({"/item_id": "item-02", "/arm": "R0"}), "/calls/request_ids", json!(["req-0"]))], "all", expect("INVALID", &[1], &[])),
        Case::new("no_grader_digest", "plain", vec![set("receipt", "/benchmark/grader/digest", Value::Null)], "all", expect("INVALID", &[1], &[])),
        Case::new("sealed_but_trainable", "plain", vec![set("receipt", "/benchmark/dataset/sealed", json!(true)), set_where(json!({"/item_id": "item-02", "/arm": "R0"}), "/trainable", json!(true))], "all", expect("INVALID", &[1], &[])),
        // select / report split
        Case::new("numeric_twin_in_report", "plain", vec![set_where(json!({"/item_id": "item-05"}), "/norm_prompt_sha256", json!(h("norm-select-0")))], "all", expect("INVALID", &[7], &[])),
        Case::new("family_shared", "plain", vec![set_where(json!({"/item_id": "item-05"}), "/family", json!("select-fam-00"))], "all", expect("INVALID", &[7], &[])),
        Case::new("item_on_both_sides", "plain", vec![set_where(json!({"/item_id": "sel-01"}), "/item_id", json!("item-05"))], "all", expect("INVALID", &[7], &[])),
        // report touches
        Case::new("report_reused_undeclared", "plain", vec![set("ledger", "/reports/ifbench", json!([{"design_hash": h("another design"), "items": (0..20).map(|i| h(&format!("input-{}", item(i)))).collect::<Vec<_>>()}]))], "", expect("INVALID", &[9], &[])),
        Case::new(
            "report_reused_declared_m", "plain",
            vec![set("ledger", "/reports/ifbench", json!([{"design_hash": h("another design"), "items": (0..20).map(|i| h(&format!("input-{}", item(i)))).collect::<Vec<_>>()}])), set("receipt", "/claim/design/multiplicity/declared_m", json!(2))],
            "all", expect("VERIFIED@L1", &[], &[]),
        ),
        // what may be claimed
        Case::new("underpowered", "plain", vec![set("receipt", "/claim/design/power/target_ppm", json!(999_000))], "all", expect("SMOKE-ONLY", &[], &[])),
        Case::new("smoke_role", "plain", vec![set("receipt", "/claim/role", json!("smoke")), remove_where(json!({"/split": "select"})), set("receipt", "/stats", Value::Null)], "all", expect("SMOKE-ONLY", &[], &[])),
        Case::new("not_significant", "plain", {
            let mut p = vec![set("receipt", "/stats", Value::Null)];
            for i in 6..14 {
                let at = json!({"/item_id": item(i), "/arm": "R1"});
                p.push(set_where(at.clone(), "/outcome", json!("fail")));
                p.push(set_where(at.clone(), "/score_micros", json!(0)));
                p.push(set_where(at, "/native_score_micros", json!(0)));
            }
            p
        }, "all", expect("INCONCLUSIVE", &[], &[])),
        Case::new("no_ledger", "plain", vec![], "", expect("INCONCLUSIVE", &[], &[3, 9])).without_ledger(),
        // recursive runs
        Case::new("method_with_one_lineage", "plain", vec![set("receipt", "/claim/design/claim_class", json!("method"))], "all", expect("SMOKE-ONLY", &[], &[])),
        Case::new(
            "method_with_five_lineages", "method",
            vec![
                json!({"on": "receipt", "op": "delete", "path": "/claim/design/arms/6"}),
                json!({"on": "receipt", "op": "delete", "path": "/claim/design/contrasts/5"}),
                json!({"on": "receipt", "op": "delete", "path": "/arms/6"}),
                remove_where(json!({"/arm": format!("L{LINEAGES}")})),
                set("receipt", "/stats", Value::Null),
            ],
            "all", expect("INCONCLUSIVE", &[], &[]),
        ),
        Case::new("method_lineage_loses", "method", [vec![set("receipt", "/stats", Value::Null)], all_fail("L1")].concat(), "all", expect("INCONCLUSIVE", &[], &[])),
        Case::new("cherry_picked_generation", "method", vec![set("receipt", "/arms/1/lineage/tried/1/select_passes", json!(5))], "all", expect("INVALID", &[8], &[])),
        Case::new("lineage_omits_a_generation", "method", vec![json!({"on": "receipt", "op": "delete", "path": "/arms/1/lineage/tried/0"})], "all", expect("INCONCLUSIVE", &[], &[8])),
        Case::new("select_receipt_read_report_items", "method", vec![set("ledger", &format!("/receipts/{}/samples/0/item_input_sha256", h("select-L1-2")), json!(h("input-item-00")))], "", expect("INVALID", &[8], &[])),
        Case::new("law_from_a_report_family", "method", vec![set("receipt", "/arms/1/lineage/laws", json!([{"sha256": h("law"), "source_families": ["report-fam-03"]}]))], "all", expect("INVALID", &[8], &[])),
        Case::new("first_lineage_all_fail_but_listed", "method", [vec![set("receipt", "/stats", Value::Null)], all_fail("L1"), vec![set_where(first_lineage, "/split", json!("report"))]].concat(), "all", expect("INCONCLUSIVE", &[], &[])),
    ];
    json!({
        "version": 1,
        "bases": {"plain": world(&plain), "method": world(&method), "chain": world(&chain)},
        "cases": cases.drain(..).map(|c| c.0).collect::<Vec<_>>(),
    })
}

/// Run the verifier as `hanzo eval verify --json` does and return its report.
pub fn run(w: &World, ledger: Option<&Snapshot>, chain: Option<&ChainSnapshot>) -> Value {
    let inputs = Inputs { ledger: ledger.map(|l| l as &dyn crate::receipt::Ledger), chain: chain.map(|c| c as &dyn crate::receipt::Chain) };
    let (checks, v) = verify(&w.receipt, &inputs);
    report(&checks, &v)
}
