//! The cases of `spec/fixtures/verify.json`: what each mutation of a golden run is, and what the
//! verifier must answer. The answers are written here by hand from the rule each mutation breaks.

use serde_json::{json, Value};

use super::verify_world::{golden, golden_chain, golden_chain_failed, golden_chain_judged, golden_method, h, item, request_prompt, World, LINEAGES};
use crate::receipt::hash::receipt_hash;
use crate::receipt::{report, verify, ChainSnapshot, Inputs, RegradeSnapshot, Snapshot};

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
    fn without_regrade(mut self) -> Self {
        self.0["no_regrade"] = json!(true);
        self
    }
    /// The named inputs were files the caller supplied, not read from the network.
    fn local(mut self, inputs: &[&str]) -> Self {
        self.0["local"] = json!(inputs);
        self
    }
}

/// Both golden runs claim the statistics their samples give, as integers.
fn with_stats(mut w: World) -> World {
    let (checks, _) = verify(&w.receipt, &Inputs { ledger: None, chain: None, regrade: None });
    let checks: Vec<_> = checks.into_iter().filter(|c| c.id == 10).collect();
    let ev = checks.last().map(|c| c.evidence.clone()).unwrap_or(Value::Null);
    w.receipt["stats"] = json!({"arms": ev["arms"], "contrasts": ev["contrasts"]});
    w.receipt["chain"]["receipt_sha256"] = json!(receipt_hash(&w.receipt));
    w
}

fn world(w: &World) -> Value {
    json!({"receipt": w.receipt, "ledger": w.ledger, "chain": w.chain, "regrade": w.regrade})
}

/// Arm `arm`'s report samples all fail, as an arm that never followed an instruction.
fn all_fail(arm: &str) -> Vec<Value> {
    let at = json!({"/arm": arm, "/split": "report"});
    vec![set_where(at.clone(), "/outcome", json!("fail")), set_where(at.clone(), "/score_micros", json!(0)), set_where(at, "/native_score_micros", json!(0))]
}

/// The samples of `arm` on these items end in an infra error. `shown` keeps the error text the harness
/// hashed; without it the sample made its call and the error is only a claim.
fn infra_on(arm: &str, items: std::ops::Range<usize>, shown: bool) -> Vec<Value> {
    let mut p = vec![set("receipt", "/stats", Value::Null)];
    for i in items {
        let at = json!({"/item_id": item(i), "/arm": arm});
        p.push(set_where(at.clone(), "/outcome", json!("infra_error")));
        p.push(set_where(at.clone(), "/score_micros", Value::Null));
        p.push(set_where(at.clone(), "/native_score_micros", Value::Null));
        p.push(set_where(at, "/infra", json!({"class": "engine", "detail_sha256": h("engine failed"), "detail": if shown { json!("engine failed") } else { Value::Null }})));
    }
    p
}

/// The samples of `arm` on item `i` read as a pass, as a forger writes one.
fn pass_on(arm: &str, i: usize) -> Vec<Value> {
    let at = json!({"/item_id": item(i), "/arm": arm});
    vec![set_where(at.clone(), "/outcome", json!("pass")), set_where(at.clone(), "/score_micros", json!(1_000_000)), set_where(at, "/native_score_micros", json!(1_000_000))]
}

fn busy_on(arm: &str, items: std::ops::Range<usize>) -> Vec<Value> {
    items.map(|i| set_where(json!({"/item_id": item(i), "/arm": arm}), "/host_contention/invalidated", json!(true))).collect()
}

/// Hypotheses the cloud registered on the report list `list` (a digest, or another list's), at `at`.
fn registered(k: usize, list: &str, at: &str) -> Value {
    set("ledger", &format!("/hypotheses/hyp-other-{k:02}"), json!({"dataset_refs": [format!("sha256:{}", h(&format!("design-{k}"))), format!("sha256:{list}")], "registered_at": at, "proposer": super::verify_world::REGISTRANT}))
}

fn registrations(n: usize, list: &str) -> Vec<Value> {
    (0..n).map(|k| registered(k, list, "2026-12-01T10:02:00Z")).collect()
}

/// Arm 1 of the plain run trains: its config holds the weights it trained, a declared treatment.
fn trains(weights: Value) -> Vec<Value> {
    let paths = json!(["/config/system_prompt_sha256", "/config/request_sha256", "/config/weights"]);
    vec![
        set("receipt", "/claim/design/arms/1/config/weights", weights.clone()),
        set("receipt", "/arms/1/config/weights", weights),
        set("receipt", "/claim/design/arms/1/treatment_paths", paths),
    ]
}

pub fn fixture() -> Value {
    let plain = with_stats(golden());
    let method = with_stats(golden_method());
    let served = golden_chain();
    let chain = with_stats(served.clone());
    let failed = with_stats(golden_chain_failed());
    let judged = with_stats(golden_chain_judged());
    let r00 = request_prompt(&served, "R0", 0);
    let account = crate::receipt::chain::hex(&[5u8; 20]);
    let r1 = json!({"/arm": "R1", "/split": "report"});
    let first_lineage = json!({"/arm": "L1", "/split": "report"});
    let list = plain.receipt["benchmark"]["items"]["list_sha256"].as_str().unwrap_or_default().to_string();
    // A request plan whose every entry carries one nonce: one receipt could stand for all of them.
    let one_nonce: Vec<Value> = (0..40).map(|k| set("receipt", &format!("/claim/design/requests/{k}/nonce"), json!(h("one nonce")))).collect();
    // What the rerun grader holds for one sample: its entry under the grader, the item input and the completion.
    let rerun = |arm: &str, i: usize, field: &str| format!("/graders/{}/{}/{}/{field}", h("grader"), h(&format!("input-{}", item(i))), h(&format!("answer {arm} {}", item(i))));
    let rerun_entry = |arm: &str, i: usize| rerun(arm, i, "").trim_end_matches('/').to_string();
    let trained = json!({"checkpoint_sha256": h("trained weights")});
    let gate = json!({"gate_receipt_sha256": h("decontam gate receipt"), "manifest": "gpqa-exclusion-manifest-v1", "methods": ["13gram", "embedding"]});
    let mut cases: Vec<Case> = vec![
        // what the harness alone can reach: consistent, never verified
        Case::new("golden", "plain", vec![], "", expect("CONSISTENT", &[], &[])),
        Case::new("golden_method", "method", vec![], "", expect("CONSISTENT", &[], &[])),
        // what outside records add: the A-Chain and the cloud, both read over the network
        Case::new("golden_chain", "chain", vec![], "", expect("VERIFIED", &[], &[])),
        Case::new("ledger_from_a_file", "chain", vec![], "", expect("CONSISTENT", &[], &[])).local(&["ledger"]),
        Case::new("chain_from_a_file", "chain", vec![], "", expect("CONSISTENT", &[], &[])).local(&["chain"]),
        Case::new("chain_unreadable", "chain", vec![], "", expect("CONSISTENT", &[], &[])).without_chain(),
        Case::new("chain_without_a_ledger", "chain", vec![], "", expect("INCONCLUSIVE", &[], &[3, 9])).without_ledger(),
        Case::new("chain_lacks_a_receipt", "chain", vec![json!({"on": "chain", "op": "delete", "path": format!("/receipts/{r00}")}), json!({"on": "chain", "op": "delete", "path": format!("/requesters/{account}/0")})], "", expect("CONSISTENT", &[], &[])),
        Case::new("chain_prompt_index_lacks_a_receipt_the_account_holds", "chain", vec![json!({"on": "chain", "op": "delete", "path": format!("/receipts/{r00}")})], "", expect("INVALID", &[11], &[])),
        Case::new("chain_account_unlisted", "chain", vec![json!({"on": "chain", "op": "delete", "path": "/requesters"})], "", expect("CONSISTENT", &[], &[])),
        Case::new("chain_account_settled_an_attempt_the_plan_lacks", "chain", vec![json!({"on": "chain", "op": "append", "path": format!("/requesters/{account}"), "from": format!("/requesters/{account}/0")}), set("chain", &format!("/requesters/{account}/40/receipt/intentId"), json!(format!("0x{}", h("a retry"))))], "", expect("INVALID", &[11], &[])),
        Case::new("chain_account_settled_an_attempt_for_another_model", "chain", vec![json!({"on": "chain", "op": "append", "path": format!("/requesters/{account}"), "from": format!("/requesters/{account}/0")}), set("chain", &format!("/requesters/{account}/40/receipt/intentId"), json!(format!("0x{}", h("a retry")))), set("chain", &format!("/requesters/{account}/40/receipt/modelSpecHash"), json!(format!("0x{}", h("another model"))))], "", expect("VERIFIED", &[], &[])),
        Case::new("chain_account_settled_after_the_receipt_was_made_is_outside_the_window", "chain", vec![json!({"on": "chain", "op": "append", "path": format!("/requesters/{account}"), "from": format!("/requesters/{account}/0")}), set("chain", &format!("/requesters/{account}/40/receipt/intentId"), json!(format!("0x{}", h("a retry")))), set("chain", &format!("/requesters/{account}/40/receipt/settledAtHeight"), json!(900)), set("chain", "/times/900", json!("2026-12-01T11:00:00Z"))], "", expect("VERIFIED", &[], &[])),
        Case::new("chain_every_receipt_is_for_a_prompt_the_registered_question_did_not_make", "chain", vec![set("chain", "/receipts", json!({}))], "", expect("INVALID", &[11], &[])),
        Case::new("chain_settled_after_the_receipt_was_made", "chain", vec![set("chain", "/times/100", json!("2026-12-01T10:31:00Z"))], "", expect("INVALID", &[11], &[])),
        Case::new("chain_completed_call_called_an_infra_error", "chain", infra_on("R1", 16..17, true), "all", expect("INVALID", &[11], &[])),
        Case::new("chain_block_times_unread", "chain", vec![json!({"on": "chain", "op": "delete", "path": "/times"})], "", expect("CONSISTENT", &[], &[])),
        Case::new("chain_extra_attempt", "chain", vec![json!({"on": "chain", "op": "append", "path": format!("/receipts/{r00}"), "from": format!("/receipts/{r00}/0")})], "", expect("INVALID", &[11], &[])),
        Case::new("chain_other_model", "chain", vec![set("chain", &format!("/receipts/{r00}/0/receipt/modelSpecHash"), json!(format!("0x{}", h("another model"))))], "", expect("INVALID", &[11], &[])),
        Case::new("chain_weight_hash_differs", "chain", vec![set("chain", &format!("/weights/{}", h("model-spec")), json!(h("other weights")))], "", expect("INVALID", &[11], &[])),
        Case::new("chain_proof_edited", "chain", vec![set("chain", &format!("/receipts/{r00}/0/proof/siblings/0"), json!(format!("0x{}", h("a sibling"))))], "", expect("INVALID", &[11], &[])),
        Case::new("chain_root_not_committed", "chain", vec![set("chain", "/roots", json!([]))], "", expect("INVALID", &[11], &[])),
        Case::new("chain_not_attested", "chain", vec![set("chain", "/attested/100", json!(false))], "", expect("INVALID", &[11], &[])),
        Case::new("chain_plan_is_not_the_run", "chain", vec![json!({"on": "receipt", "op": "delete", "path": "/claim/design/requests/39"})], "all", expect("INVALID", &[11], &[])),
        // the chain's numbers are read as the chain writes them, and as no other reader would
        Case::new("chain_fee_in_hex", "chain", vec![set("chain", &format!("/receipts/{r00}/0/receipt/feePaid"), json!("0x3e8"))], "", expect("VERIFIED", &[], &[])),
        Case::new("chain_fee_with_a_sign", "chain", vec![set("chain", &format!("/receipts/{r00}/0/receipt/feePaid"), json!("+1000"))], "", expect("INVALID", &[11], &[])),
        Case::new("chain_fee_with_two_prefixes", "chain", vec![set("chain", &format!("/receipts/{r00}/0/receipt/feePaid"), json!("0x0x3e8"))], "", expect("INVALID", &[11], &[])),
        Case::new("chain_status_is_a_boolean", "chain", vec![set("chain", &format!("/receipts/{r00}/0/receipt/status"), json!(true))], "", expect("INVALID", &[11], &[])),
        // each request bound to its own receipt
        Case::new("chain_one_nonce_for_every_request", "chain", one_nonce, "all", expect("INVALID", &[11], &[])),
        Case::new("chain_nonce_is_not_the_one_the_design_derives", "chain", vec![set("receipt", "/claim/design/requests/0/nonce", json!(h("a nonce the request was not made with")))], "all", expect("INVALID", &[11], &[])),
        Case::new("chain_nonces_of_another_design", "chain", vec![set("receipt", "/claim/design/multiplicity/declared_m", json!(2))], "all", expect("INVALID", &[11], &[])),
        Case::new("chain_output_is_not_the_completion", "chain", vec![set_where(json!({"/arm": "R0", "/item_id": item(0)}), "/completion_sha256", json!(h("another answer")))], "all", expect("INVALID", &[11], &[])),
        Case::new("chain_engine_output_differs", "chain", vec![set_where(json!({"/arm": "R0", "/item_id": item(0)}), "/run/output_ids_sha256", json!(h("other token ids")))], "all", expect("INVALID", &[11], &[])),
        Case::new("chain_engine_prompt_differs", "chain", vec![set_where(json!({"/arm": "R0", "/item_id": item(0)}), "/run/input_ids_sha256", json!(h("other token ids")))], "all", expect("INVALID", &[11], &[])),
        Case::new("chain_item_input_is_not_the_one_the_prompt_was_made_of", "chain", vec![set_where(json!({"/arm": "R0", "/item_id": item(0)}), "/item_input_sha256", json!(h("another question")))], "all", expect("INVALID", &[4, 5, 11], &[])),
        Case::new("chain_arm_request_config_is_not_the_one_the_prompt_was_made_under", "chain", vec![set("receipt", "/claim/design/arms/0/config/request_sha256", json!(h("another system prompt"))), set("receipt", "/arms/0/config/request_sha256", json!(h("another system prompt")))], "all", expect("INVALID", &[11], &[])),
        Case::new("chain_sample_has_no_engine_run_record", "chain", vec![set_where(json!({"/arm": "R0", "/item_id": item(0)}), "/run", Value::Null)], "all", expect("INVALID", &[11], &[])),
        Case::new("chain_completion_not_recorded", "chain", vec![set_where(json!({"/arm": "R0", "/item_id": item(0)}), "/completion_sha256", json!(h("not recorded")))], "all", expect("INVALID", &[11], &[])),
        Case::new("chain_task_failed_sample_passed", "failed", vec![], "", expect("INVALID", &[11], &[])),
        Case::new(
            "chain_task_failed_sample_failed", "failed",
            vec![set("receipt", "/stats", Value::Null), set_where(json!({"/arm": "R0", "/item_id": item(0)}), "/outcome", json!("fail")), set_where(json!({"/arm": "R0", "/item_id": item(0)}), "/score_micros", json!(0)), set_where(json!({"/arm": "R0", "/item_id": item(0)}), "/native_score_micros", json!(0)), set("regrade", &rerun("R0", 0, "score_micros"), json!(0))],
            "all", expect("VERIFIED", &[], &[]),
        ),
        Case::new("chain_requested_by_another_account", "chain", vec![set("receipt", "/claim/design/chain/requester", json!(format!("{:0>40}", "6")))], "all", expect("INVALID", &[11], &[])),
        Case::new("chain_registrant_is_not_the_proposer", "chain", vec![set("ledger", "/hypotheses/hyp-0001/proposer", json!("did:hanzo:someone-else"))], "", expect("INVALID", &[11], &[])),
        Case::new("chain_settled_before_registration", "chain", vec![set("chain", "/times/100", json!("2026-12-01T09:00:00Z"))], "", expect("INVALID", &[11], &[])),
        Case::new(
            "chain_registered_after_the_run_start_rewritten", "chain",
            vec![set("ledger", "/hypotheses/hyp-0001/registered_at", json!("2026-12-01T10:20:00Z")), set("receipt", "/started_at", json!("2026-12-01T10:20:01Z"))],
            "all", expect("INVALID", &[11], &[]),
        ),
        Case::new(
            "chain_sample_made_two_calls", "chain",
            vec![set_where(json!({"/arm": "R0", "/item_id": item(0)}), "/calls", json!({"n": 2, "request_ids": ["req-0", "req-0b"]}))],
            "all", expect("INVALID", &[11], &[]),
        ),
        // the grader run again: a program's verdict is reproduced, a judge's is not
        Case::new("regrade_from_a_file", "chain", vec![], "", expect("CONSISTENT", &[], &[])).local(&["regrade"]),
        Case::new("regrade_unread", "chain", vec![], "", expect("CONSISTENT", &[], &[])).without_regrade(),
        Case::new("regrade_unreachable", "chain", vec![json!({"on": "regrade", "op": "delete", "path": "/graders"})], "", expect("CONSISTENT", &[], &[])),
        Case::new("regrade_holds_no_run_of_a_sample", "chain", vec![json!({"on": "regrade", "op": "delete", "path": rerun_entry("R1", 3)})], "", expect("CONSISTENT", &[], &[])),
        Case::new("regrade_score_differs", "chain", vec![set("regrade", &rerun("R1", 3, "score_micros"), json!(0))], "", expect("INVALID", &[12], &[])),
        Case::new("regrade_output_differs", "chain", vec![set("regrade", &rerun("R1", 3, "out_sha256"), json!(h("another grader output")))], "", expect("INVALID", &[12], &[])),
        Case::new("regrade_failed_sample_passes", "chain", vec![set("regrade", &rerun("R0", 10, "score_micros"), json!(1_000_000))], "", expect("INVALID", &[12], &[])),
        Case::new("grader_is_a_judge", "judged", vec![], "", expect("CONSISTENT", &[], &[])),
        Case::new("plain_run_has_no_regrader", "plain", vec![], "", expect("CONSISTENT", &[], &[])).without_regrade(),
        // the audit's failures
        Case::new("alias_engine", "plain", vec![set("receipt", "/engine/model_id", json!("zen7/api.hanzo.ai")), set("receipt", "/engine/url_class", json!("gateway"))], "receipt", expect("INVALID", &[2], &[])),
        Case::new("mock_engine", "plain", vec![set("receipt", "/engine/url_class", json!("mock"))], "receipt", expect("INVALID", &[2], &[])),
        Case::new("drift_mid_run", "plain", vec![set("receipt", "/engine/probes/1/base_model_sha256", json!(h("another checkpoint")))], "receipt", expect("INVALID", &[2], &[])),
        Case::new("one_probe", "plain", vec![json!({"on": "receipt", "op": "delete", "path": "/engine/probes/1"})], "receipt", expect("INCONCLUSIVE", &[], &[2])),
        Case::new("no_hypothesis_report", "plain", vec![set("receipt", "/claim/hypothesis_id", Value::Null)], "all", expect("INVALID", &[1], &[])),
        Case::new("hypothesis_after_start", "plain", vec![set("ledger", "/hypotheses/hyp-0001/registered_at", json!("2026-12-01T10:07:00Z"))], "", expect("INVALID", &[3], &[])),
        Case::new("hypothesis_registered_after_start_rewritten", "plain", vec![set("ledger", "/hypotheses/hyp-0001/registered_at", json!("2026-12-01T10:07:00Z")), set("receipt", "/started_at", json!("2026-12-01T10:07:01Z"))], "all", expect("CONSISTENT", &[], &[])),
        Case::new("hypothesis_of_another_design", "plain", vec![set("ledger", "/hypotheses/hyp-0001/dataset_refs", json!([format!("sha256:{}", h("another design"))]))], "", expect("INVALID", &[3], &[])),
        Case::new("infra_counted_as_fail", "plain", vec![set_where(json!({"/item_id": item(10), "/arm": "R0"}), "/calls", json!({"n": 0, "request_ids": []}))], "all", expect("INVALID", &[6], &[])),
        // infra errors and a busy host leave samples out of the result: together, with evidence, under one cap
        Case::new("infra_over_5pct", "plain", infra_on("R1", 0..3, true), "all", expect("INVALID", &[6], &[])),
        Case::new("infra_and_busy_host_over_5pct_together", "plain", [infra_on("R1", 0..1, true), busy_on("R1", 1..2)].concat(), "all", expect("INVALID", &[6], &[])),
        Case::new("busy_host_over_5pct", "plain", [vec![set("receipt", "/stats", Value::Null)], busy_on("R1", 0..3)].concat(), "all", expect("INVALID", &[6], &[])),
        Case::new("infra_errors_counted_but_not_shown", "plain", vec![set("receipt", "/arms/1/infra_reported", json!(3))], "all", expect("INVALID", &[6], &[])),
        Case::new("infra_error_without_evidence_is_an_outcome", "plain", infra_on("R1", 17..18, false), "all", expect("CONSISTENT", &[], &[])),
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
                set("receipt", "/claim/design/arms/1/treatment_paths", json!(["/config/system_prompt_sha256", "/config/request_sha256", "/config/passes"])),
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
        Case::new("no_grader_digest", "plain", vec![set("receipt", "/benchmark/grader/digest", Value::Null)], "all", expect("INVALID", &[1, 3], &[])),
        Case::new("sealed_but_trainable", "plain", vec![set("receipt", "/benchmark/dataset/sealed", json!(true)), set_where(json!({"/item_id": "item-02", "/arm": "R0"}), "/trainable", json!(true))], "all", expect("INVALID", &[1], &[])),
        // a design is a schema: a field of the wrong type or range is no design, and nothing else reads it
        Case::new("design_without_power", "plain", vec![json!({"on": "receipt", "op": "delete", "path": "/claim/design/power"})], "all", expect("INVALID", &[1], &[])),
        Case::new("design_power_is_empty", "plain", vec![set("receipt", "/claim/design/power", json!({}))], "all", expect("INVALID", &[1], &[])),
        Case::new("design_power_claims_a_99_point_effect", "plain", vec![set("receipt", "/claim/design/power", json!({"delta_ppt": 99, "discordance_ppm": 990_000, "target_ppm": 999_000}))], "all", expect("INVALID", &[1], &[])),
        Case::new("design_repeats_is_true", "plain", vec![set("receipt", "/claim/design/repeats", json!(true))], "all", expect("INVALID", &[1], &[])),
        Case::new("design_alpha_is_null", "plain", vec![set("receipt", "/claim/design/contrasts/0/alpha_ppm", Value::Null)], "all", expect("INVALID", &[1], &[])),
        Case::new("design_alpha_is_a_quarter", "plain", vec![set("receipt", "/claim/design/contrasts/0/alpha_ppm", json!(250_000))], "all", expect("INVALID", &[1], &[])),
        Case::new("design_without_items", "plain", vec![json!({"on": "receipt", "op": "delete", "path": "/claim/design/items"})], "all", expect("INVALID", &[1], &[])),
        Case::new("design_declared_m_is_a_string", "plain", vec![set("receipt", "/claim/design/multiplicity/declared_m", json!("3"))], "all", expect("INVALID", &[1], &[])),
        Case::new("design_declared_m_is_zero", "plain", vec![set("receipt", "/claim/design/multiplicity/declared_m", json!(0))], "all", expect("INVALID", &[1], &[])),
        Case::new("design_effect_below_the_power_gate", "plain", vec![set("receipt", "/claim/design/contrasts/0/min_effect_ppt", json!(10))], "all", expect("INVALID", &[10], &[])),
        // select / report split
        Case::new("numeric_twin_in_report", "plain", vec![set_where(json!({"/item_id": "item-05"}), "/norm_prompt_sha256", json!(h("norm-select-0")))], "all", expect("INVALID", &[7], &[])),
        Case::new("family_shared", "plain", vec![set_where(json!({"/item_id": "item-05"}), "/family", json!("select-fam-00"))], "all", expect("INVALID", &[7], &[])),
        Case::new("item_on_both_sides", "plain", vec![set_where(json!({"/item_id": "sel-01"}), "/item_id", json!("item-05"))], "all", expect("INVALID", &[7], &[])),
        // report touches: every other hypothesis the cloud registered on the report list, up to this run, is a look
        Case::new("report_registered_twice", "plain", registrations(1, &list), "", expect("INVALID", &[9], &[])),
        Case::new("report_registered_nineteen_times", "plain", registrations(19, &list), "", expect("INVALID", &[9], &[])),
        Case::new("report_registered_on_another_list_is_no_look", "plain", registrations(1, &h("another list")), "", expect("CONSISTENT", &[], &[])),
        Case::new("report_registered_after_the_run_was_made_is_no_look", "plain", vec![registered(0, &list, "2026-12-02T10:00:00Z")], "", expect("CONSISTENT", &[], &[])),
        Case::new("report_registered_with_unreadable_time_is_a_look", "plain", vec![registered(0, &list, "yesterday")], "", expect("INVALID", &[9], &[])),
        Case::new("report_own_hypothesis_is_no_look", "plain", vec![], "", expect("CONSISTENT", &[], &[])),
        Case::new("report_run_id_cancels_no_look", "plain", [registrations(1, &list), vec![set("receipt", "/run_id", json!("hyp-other-00"))]].concat(), "all", expect("INVALID", &[9], &[])),
        Case::new("report_benchmark_rename_hides_no_look", "plain", [registrations(19, &list), vec![set("receipt", "/benchmark/id", json!("IFBench"))]].concat(), "all", expect("INVALID", &[3, 9], &[])),
        Case::new("report_registered_twenty_times_the_best_run", "chain", registrations(19, &list), "", expect("INVALID", &[9], &[])),
        Case::new("report_hypothesis_does_not_name_the_list", "plain", vec![set("ledger", "/hypotheses/hyp-0001/dataset_refs", json!([format!("sha256:{}", plain.receipt["claim"]["design_hash"].as_str().unwrap_or_default())]))], "", expect("INVALID", &[3], &[])),
        Case::new(
            "report_reused_declared_m", "plain",
            [registrations(1, &list), vec![set("receipt", "/claim/design/multiplicity/declared_m", json!(2))]].concat(),
            "all", expect("CONSISTENT", &[], &[]),
        ),
        // who served each arm: every treatment sample the registered checkpoint, a baseline one identity
        Case::new("treatment_sample_served_another_checkpoint", "plain", vec![set_where(json!({"/arm": "R1", "/item_id": item(3)}), "/served_identity", json!(h("a provider's model")))], "all", expect("INVALID", &[2], &[])),
        Case::new("baseline_served_by_a_third_party_consistently", "plain", vec![set_where(json!({"/arm": "R0"}), "/served_identity", json!(h("a provider's model")))], "all", expect("CONSISTENT", &[], &[])),
        Case::new("baseline_served_by_two_identities_is_mixed", "plain", vec![set_where(json!({"/arm": "R0", "/item_id": item(3)}), "/served_identity", json!(h("a provider's model")))], "all", expect("INCONCLUSIVE", &[], &[2])),
        // the red team's forged runs, each now caught
        Case::new("grader_swapped_for_a_lenient_one", "chain", vec![set("receipt", "/benchmark/grader/digest", json!(h("a grader that returns 1.0")))], "all", expect("INVALID", &[3], &[])),
        Case::new("grader_relabelled_a_judge_to_dodge_the_regrade", "plain", [vec![set("receipt", "/stats", Value::Null)], pass_on("R1", 19), vec![set("receipt", "/benchmark/grader/kind", json!("llm_judge"))]].concat(), "all", expect("INVALID", &[3], &[])),
        Case::new("benchmark_commit_is_not_the_registered_one", "plain", vec![set("receipt", "/benchmark/source/commit", json!("3333333333333333333333333333333333333333"))], "all", expect("INVALID", &[3], &[])),
        Case::new("forged_pass_with_an_empty_answer", "plain", [vec![set("receipt", "/stats", Value::Null)], pass_on("R1", 19), vec![set_where(json!({"/arm": "R1", "/item_id": item(19)}), "/completion_sha256", json!(h("")))]].concat(), "all", expect("INVALID", &[6], &[])),
        Case::new("token_sum_past_u64", "plain", vec![set_where(json!({"/arm": "R1", "/item_id": item(0)}), "/tokens/in", json!(u64::MAX))], "all", expect("INVALID", &[5], &[])),
        Case::new("token_count_past_u64_is_a_float", "plain", vec![set_where(json!({"/arm": "R1", "/item_id": item(0)}), "/tokens/in", serde_json::from_str::<Value>("18446744073709551616").unwrap_or(Value::Null))], "all", expect("INVALID", &[1], &[])),
        Case::new("negative_zero_repeat_is_a_float", "plain", vec![set_where(json!({"/arm": "R1", "/item_id": item(0)}), "/repeat", serde_json::from_str::<Value>("-0").unwrap_or(Value::Null))], "all", expect("INVALID", &[1], &[])),
        Case::new("chain_model_registry_entry_is_null", "chain", vec![set("chain", &format!("/weights/{}", h("model-spec")), Value::Null)], "", expect("CONSISTENT", &[], &[])),
        // a time is written one way: capital T, a real date, seconds under 60, one to nine fraction digits, Z or an offset under 24 hours
        Case::new("started_with_a_space", "plain", vec![set("receipt", "/started_at", json!("2026-12-01 10:05:30Z"))], "all", expect("INVALID", &[3], &[])),
        Case::new("started_in_a_leap_second", "plain", vec![set("receipt", "/started_at", json!("2026-12-01T10:05:60Z"))], "all", expect("INVALID", &[3], &[])),
        Case::new("started_in_year_zero", "plain", vec![set("receipt", "/started_at", json!("0000-01-01T00:00:00Z"))], "all", expect("INVALID", &[3], &[])),
        Case::new("started_with_ten_fraction_digits", "plain", vec![set("receipt", "/started_at", json!("2026-12-01T10:05:30.1234567891Z"))], "all", expect("INVALID", &[3], &[])),
        Case::new("started_with_an_offset_of_99_hours", "plain", vec![set("receipt", "/started_at", json!("2026-12-01T10:05:30+99:59"))], "all", expect("INVALID", &[3], &[])),
        Case::new("started_with_a_lowercase_t", "plain", vec![set("receipt", "/started_at", json!("2026-12-01t10:05:30Z"))], "all", expect("INVALID", &[3], &[])),
        Case::new("started_on_a_day_that_is_not", "plain", vec![set("receipt", "/started_at", json!("2026-02-29T10:05:30Z"))], "all", expect("INVALID", &[3], &[])),
        Case::new("started_with_nine_fraction_digits_and_an_offset", "plain", vec![set("receipt", "/started_at", json!("2026-12-01T12:05:30.123456789+02:00"))], "all", expect("CONSISTENT", &[], &[])),
        Case::new("registered_with_a_space", "plain", vec![set("ledger", "/hypotheses/hyp-0001/registered_at", json!("2026-12-01 10:00:00Z"))], "", expect("INVALID", &[3], &[])),
        Case::new("registered_at_an_offset_of_99_hours", "plain", vec![set("ledger", "/hypotheses/hyp-0001/registered_at", json!("2026-12-01T10:00:00+99:59"))], "", expect("INVALID", &[3], &[])),
        Case::new("registered_in_year_zero", "plain", vec![set("ledger", "/hypotheses/hyp-0001/registered_at", json!("0000-01-01T00:00:00Z"))], "", expect("INVALID", &[3], &[])),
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
        // an arm that trains: the weights it trained and the gate its data passed
        Case::new("trained_arm_without_a_weights_digest", "plain", vec![set("receipt", "/claim/design/arms/1/config/modifies_weights", json!(true)), set("receipt", "/arms/1/config/modifies_weights", json!(true)), set("receipt", "/claim/design/arms/1/treatment_paths", json!(["/config/system_prompt_sha256", "/config/request_sha256", "/config/modifies_weights"]))], "all", expect("INVALID", &[8], &[])),
        Case::new("trained_arm_without_a_decontamination_gate", "plain", [trains(trained.clone()), vec![set_where(json!({"/arm": "R1"}), "/served_identity", json!(h("trained weights")))]].concat(), "all", expect("INCONCLUSIVE", &[], &[8])),
        Case::new(
            "trained_arm_with_a_gate", "plain",
            [trains(trained.clone()), vec![set_where(json!({"/arm": "R1"}), "/served_identity", json!(h("trained weights"))), set("receipt", "/claim/design/decontam", gate.clone())]].concat(),
            "all", expect("CONSISTENT", &[], &[]),
        ),
        Case::new(
            "trained_arm_gate_is_another_manifest", "plain",
            [trains(trained.clone()), vec![set_where(json!({"/arm": "R1"}), "/served_identity", json!(h("trained weights"))), set("receipt", "/claim/design/decontam", json!({"gate_receipt_sha256": h("decontam gate receipt"), "manifest": "another-manifest", "methods": ["13gram", "embedding"]}))]].concat(),
            "all", expect("INVALID", &[8], &[]),
        ),
        Case::new(
            "trained_arm_samples_copy_the_base_checkpoint", "plain",
            [trains(trained), vec![set("receipt", "/claim/design/decontam", gate)]].concat(),
            "all", expect("INVALID", &[2], &[]),
        ),
        // recursive runs
        Case::new("method_with_one_lineage", "plain", vec![set("receipt", "/claim/design/claim_class", json!("method"))], "all", expect("SMOKE-ONLY", &[], &[])),
        Case::new(
            "method_with_five_lineages", "method",
            vec![
                json!({"on": "receipt", "op": "delete", "path": "/claim/design/arms/11"}),
                json!({"on": "receipt", "op": "delete", "path": "/claim/design/contrasts/5"}),
                json!({"on": "receipt", "op": "delete", "path": "/arms/11"}),
                remove_where(json!({"/arm": format!("L{LINEAGES}")})),
                set("receipt", "/stats", Value::Null),
            ],
            "all", expect("SMOKE-ONLY", &[], &[]),
        ),
        Case::new("method_lineages_share_an_id", "method", vec![set("receipt", "/arms/7/lineage/lineage_id", json!("lineage-1"))], "all", expect("INVALID", &[10], &[])),
        Case::new("method_lineages_share_a_control", "method", vec![set("receipt", "/claim/design/contrasts/1/control", json!("C1"))], "all", expect("INVALID", &[5, 10], &[])),
        Case::new("method_lineage_loses", "method", [vec![set("receipt", "/stats", Value::Null)], all_fail("L1")].concat(), "all", expect("INCONCLUSIVE", &[], &[])),
        Case::new("cherry_picked_generation", "method", vec![set("receipt", "/arms/6/lineage/tried/1/select_passes", json!(5))], "all", expect("INVALID", &[8], &[])),
        Case::new("lineage_omits_a_generation", "method", vec![json!({"on": "receipt", "op": "delete", "path": "/arms/6/lineage/tried/0"})], "all", expect("INCONCLUSIVE", &[], &[8])),
        Case::new("select_receipt_read_report_items", "method", vec![set("ledger", &format!("/receipts/{}/samples/0/item_input_sha256", h("select-L1-2")), json!(h("input-item-00")))], "", expect("INVALID", &[8], &[])),
        Case::new("law_from_a_report_family", "method", vec![set("receipt", "/arms/6/lineage/laws", json!([{"sha256": h("law"), "source_families": ["report-fam-03"]}]))], "all", expect("INVALID", &[8], &[])),
        Case::new("first_lineage_all_fail_but_listed", "method", [vec![set("receipt", "/stats", Value::Null)], all_fail("L1"), vec![set_where(first_lineage, "/split", json!("report"))]].concat(), "all", expect("INCONCLUSIVE", &[], &[])),
    ];
    json!({
        "version": 2,
        "bases": {"plain": world(&plain), "method": world(&method), "chain": world(&chain), "failed": world(&failed), "judged": world(&judged)},
        "cases": cases.drain(..).map(|c| c.0).collect::<Vec<_>>(),
    })
}

/// Run the verifier as `hanzo eval verify --json` does and return its report.
pub fn run(w: &World, ledger: Option<&Snapshot>, chain: Option<&ChainSnapshot>, regrade: Option<&RegradeSnapshot>) -> Value {
    let inputs = Inputs { ledger: ledger.map(|l| l as &dyn crate::receipt::Ledger), chain: chain.map(|c| c as &dyn crate::receipt::Chain), regrade: regrade.map(|g| g as &dyn crate::receipt::Regrader) };
    let (checks, v) = verify(&w.receipt, &inputs);
    report(&checks, &v)
}
