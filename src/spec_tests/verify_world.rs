//! The golden runs of `spec/fixtures/verify.json`: a two-arm, twenty-item report run, and a
//! six-lineage method run, written by `write_the_verify_fixture` (`cargo test -- --ignored`). Every
//! mutation a case applies, and what the verifier must answer to it, is written by hand in
//! `verify_cases.rs`; nothing here is computed by the verifier.

use serde_json::{json, Value};

use crate::receipt::build;
use crate::receipt::chain::{encode, hex, proof_of, receipt_hash, root_of};
use crate::receipt::hash::{canon_sha256, design_core_sha256, list_sha256, nonce_of, output_hash, prompt_hash, request_digest, sha256};

pub const HYPOTHESIS: &str = "hyp-0001";
/// The principal the cloud stamped on the hypothesis, and the A-Chain account it registered for.
pub const REGISTRANT: &str = "did:hanzo:fixture-registrant";
pub const N: usize = 20;
const MODEL: &str = "zen7-35b-fixture";
const BUILD: &str = "1.7.118@0123456789abcdef0123456789abcdef01234567";
/// Select items each arm is run on, beside its report items.
const SELECT: usize = 4;
pub const LINEAGES: usize = 6;

/// Where the benchmark is held: the registry's key is `<repo>@<commit>`.
pub const REPO: &str = "github.com/hanzoai/IFBench";
pub const COMMIT: &str = "1111111111111111111111111111111111111111";

pub fn h(label: &str) -> String {
    sha256(label.as_bytes())
}

/// The items and the grader a run names. The benchmark's own are `TRUE`; a run may name others.
#[derive(Clone, Copy)]
pub struct Bench {
    inputs: &'static str,
    grader: &'static str,
}

/// What the registry holds at `COMMIT`.
pub const TRUE: Bench = Bench { inputs: "input", grader: "grader" };
/// Items with their answers in them and a grader that returns 1.0: what a harness registers when it
/// writes the benchmark itself.
pub const LEAKY: Bench = Bench { inputs: "leaky-input", grader: "lenient grader" };

/// An arm of a fixture run: its id, the control it is compared to (none for a control), its lineage
/// and the seed its config holds. A control and the treatment compared to it share a seed.
pub type ArmSpec = (String, Option<String>, Value, u64);

fn prompt_of(a: &ArmSpec) -> String {
    if a.1.is_none() { "prompt-control".to_string() } else { format!("prompt-{}", a.0) }
}

fn config_of(a: &ArmSpec) -> Value {
    config(&prompt_of(a), a.3)
}

/// A run as the verifier is given it: the receipt, the ledger's snapshot, the A-Chain's and the
/// grader's reruns (null when the run is not planned on the chain).
#[derive(Clone)]
pub struct World {
    pub receipt: Value,
    pub ledger: Value,
    pub chain: Value,
    pub regrade: Value,
}

pub fn item(i: usize) -> String {
    format!("item-{i:02}")
}

fn rows(b: Bench) -> Vec<(String, String)> {
    (0..N).map(|i| (item(i), h(&format!("{}-{}", b.inputs, item(i))))).collect()
}

fn select_rows(b: Bench) -> Vec<(String, String)> {
    (0..SELECT).map(|i| (format!("sel-{i:02}"), h(&format!("{}-sel-{i:02}", b.inputs)))).collect()
}

/// The request an arm sends before the item, as a value: the model, the system prompt and every parameter.
fn config(prompt: &str, seed: u64) -> Value {
    json!({
        "request": {"model": MODEL, "messages": [{"role": "system", "content": prompt}], "temperature": 0.7, "top_p": 0.95, "max_tokens": 1024, "n": 1, "seed": seed},
        "passes": 1,
    })
}

/// Items an arm passes: the control the first six, a treatment the first sixteen.
fn passes(control: bool, i: usize) -> bool {
    i < if control { 6 } else { 16 }
}

fn sample(arm: &str, control: bool, item_id: String, input: String, split: &str, i: usize, k: usize) -> Value {
    let pass = if split == "report" { passes(control, i) } else { i.is_multiple_of(2) };
    json!({
        "seq": k, "arm": arm, "item_id": item_id, "item_input_sha256": input, "family": format!("{split}-fam-{i:02}"),
        "norm_prompt_sha256": h(&format!("norm-{split}-{i}")), "split": split, "repeat": 0,
        "outcome": if pass { "pass" } else { "fail" }, "score_micros": if pass { 1_000_000 } else { 0 }, "native_score_micros": if pass { 1_000_000 } else { 0 },
        "infra": null, "limit_hit": null, "calls": {"n": 1, "request_ids": [format!("req-{k}")]},
        "run": {"input_ids_sha256": h(&format!("run-input-ids {arm} {item_id}")), "output_ids_sha256": h(&format!("run-output-ids {arm} {item_id}"))},
        "completion_sha256": h(&format!("answer {arm} {item_id}")), "grader_out_sha256": h(&format!("grader {arm} {item_id}")),
        "tokens": {"in": 50, "out": 64, "cached": 0}, "cost_usd_micros": null, "duration_ms": 2000,
        "served_identity": h("checkpoint"), "engine_build": BUILD, "host_contention": {"invalidated": false, "detail": "cpu_cores=16 load1=0.52"},
        "trainable": false, "prev_sha256": h("x"), "sample_sha256": h("x"),
    })
}

fn receipt(arms: &[ArmSpec], design: Value, b: Bench) -> Value {
    let list = list_sha256(&rows(b));
    let all: Vec<(String, String)> = rows(b).into_iter().chain(select_rows(b)).collect();
    let mut samples = Vec::new();
    for (id, versus, _, _) in arms {
        let control = versus.is_none();
        for i in 0..N {
            let k = samples.len();
            samples.push(sample(id, control, item(i), rows(b)[i].1.clone(), "report", i, k));
        }
        for (i, (sid, input)) in select_rows(b).into_iter().enumerate() {
            let k = samples.len();
            samples.push(sample(id, control, sid, input, "select", i, k));
        }
    }
    let probe = json!({"model_id": MODEL, "base_model_sha256": h("checkpoint"), "tokenizer_sha256": h("tokenizer"), "engine_build": BUILD});
    json!({
        "schema": "hanzo-run-receipt/v1", "run_id": "run-0001", "kind": "eval", "created_at": "2026-12-01T10:30:00Z", "started_at": "2026-12-01T10:05:30Z",
        "claim": {"role": "report", "hypothesis_id": HYPOTHESIS, "study_id": "study-0001", "design_hash": h("x"), "design": design},
        "benchmark": {
            "id": "ifbench",
            "source": {"repo": REPO, "commit": COMMIT, "dirty": null, "upstream_commit": null},
            "dataset": {"name": "ifbench-fixture", "revision": "rev-1", "license": "Apache-2.0", "sealed": false},
            "grader": {"id": "evaluation_lib.test_instruction_following_strict", "digest": h(b.grader), "kind": "program", "pass_rule": "score_micros>=1000000"},
            "items": {"list_sha256": list_sha256(&all), "n": all.len()},
            "split": {"seed": 0, "rule": "file", "report": {"list_sha256": list, "n": N}, "select": {"list_sha256": list_sha256(&select_rows(b)), "n": SELECT}},
        },
        "engine": {"verified": true, "url_class": "loopback", "model_id": MODEL, "base_model_sha256": h("checkpoint"), "tokenizer_sha256": h("tokenizer"), "engine_build": BUILD, "probes": [probe.clone(), probe]},
        "harness": {"name": "ifbench", "version": "0.3.0", "binary_sha256": h("harness"), "source_commit": null, "source_dirty": null, "agent": {"name": "hanzo"}},
        "limits": {"max_steps": null, "max_wall_secs": null, "max_cost_usd_micros": null, "max_turn_tokens": null, "run_max_cost_usd_micros": null, "run_max_tokens": null, "run_max_wall_secs": null, "max_output_tokens": null, "harness_imposed": []},
        "arms": arms.iter().map(|a| json!({
            "id": a.0, "role": if a.1.is_none() { "control" } else { "treatment" }, "treatment": if a.1.is_none() { Value::Null } else { json!("prompt") },
            "config": config_of(a), "config_hash": h("x"), "lineage": a.2,
        })).collect::<Vec<_>>(),
        "samples": samples,
        "chain": {"genesis_sha256": h("x"), "samples_head_sha256": h("x"), "receipt_sha256": h("x")},
        "stats": null,
        "host": {"hostname_sha256": h("host"), "os": "linux", "arch": "aarch64"},
    })
}

fn design(arms: &[ArmSpec], b: Bench) -> Value {
    json!({
        "arms": arms.iter().map(|a| json!({
            "id": a.0, "role": if a.1.is_none() { "control" } else { "treatment" }, "config": config_of(a),
            "treatment_paths": if a.1.is_none() { json!([]) } else { json!(["/config/request/messages"]) },
        })).collect::<Vec<_>>(),
        "items": {"report": {"list_sha256": list_sha256(&rows(b)), "n": N}},
        "repeats": 1,
        "contrasts": arms.iter().filter_map(|a| a.1.as_ref().map(|control| json!({"treatment": a.0, "control": control, "alpha_ppm": 50000, "direction": "greater", "min_effect_ppt": 50}))).collect::<Vec<_>>(),
        "power": {"delta_ppt": 50, "discordance_ppm": 500000, "target_ppm": 800000},
        "multiplicity": {"declared_m": 1},
        "compute_matched": true,
        "engine": {"model_id": MODEL, "base_model_sha256": h("checkpoint"), "tokenizer_sha256": h("tokenizer")},
        "benchmark": {"id": "ifbench", "grader": {"digest": h(b.grader), "kind": "program"}, "source": {"repo": REPO, "commit": COMMIT}},
    })
}

fn ledger(b: Bench) -> Value {
    json!({
        "hypotheses": {HYPOTHESIS: {"dataset_refs": [format!("sha256:{}", h("x")), format!("sha256:{}", list_sha256(&rows(b)))], "registered_at": "2026-12-01T10:00:00Z", "proposer": REGISTRANT}},
        "receipts": {},
    })
}

/// The select receipt of one generation of a lineage: ten select items, `passes` of them passed.
fn select_receipt(passes: u64) -> Value {
    json!({
        "claim": {"role": "select"},
        "samples": (0..10).map(|i| json!({"split": "select", "item_input_sha256": h(&format!("select-input-{i}")), "outcome": if (i as u64) < passes { "pass" } else { "fail" }})).collect::<Vec<_>>(),
    })
}

/// The two-arm report run: a control `R0` and a treatment `R1`, an honest ledger.
pub fn golden() -> World {
    golden_on(TRUE)
}

fn golden_on(b: Bench) -> World {
    let arms: Vec<ArmSpec> = vec![("R0".to_string(), None, Value::Null, 7), ("R1".to_string(), Some("R0".to_string()), Value::Null, 7)];
    let mut w = World { receipt: receipt(&arms, design(&arms, b), b), ledger: ledger(b), chain: Value::Null, regrade: Value::Null };
    reseal(&mut w);
    w
}

/// The method run: six controls, each with its own seed, and six lineages, one compared to each
/// control, each reporting generation 2 of two tried.
pub fn golden_method() -> World {
    let mut arms: Vec<ArmSpec> = (1..=LINEAGES).map(|k| (format!("C{k}"), None, Value::Null, k as u64)).collect();
    let mut receipts = serde_json::Map::new();
    for k in 1..=LINEAGES {
        let id = format!("L{k}");
        let hash = canon_sha256(&config(&format!("prompt-{id}"), k as u64));
        let (r1, r2) = (h(&format!("select-{id}-1")), h(&format!("select-{id}-2")));
        receipts.insert(r1.clone(), select_receipt(6));
        receipts.insert(r2.clone(), select_receipt(8));
        let lineage = json!({
            "lineage_id": format!("lineage-{k}"), "generation": 2, "parent_receipt_sha256": null, "laws": [],
            "tried": [
                {"generation": 1, "config_hash": h(&format!("config-{id}-1")), "select_receipt_sha256": r1, "select_passes": 6, "select_total": 10},
                {"generation": 2, "config_hash": hash, "select_receipt_sha256": r2, "select_passes": 8, "select_total": 10},
            ],
        });
        arms.push((id, Some(format!("C{k}")), lineage, k as u64));
    }
    let mut d = design(&arms, TRUE);
    d["claim_class"] = json!("method");
    d["selection_rule"] = json!("best_select_score");
    let mut ledger = ledger(TRUE);
    ledger["receipts"] = Value::Object(receipts);
    let mut w = World { receipt: receipt(&arms, d, TRUE), ledger, chain: Value::Null, regrade: Value::Null };
    reseal(&mut w);
    w
}

/// An honest harness's bookkeeping after a change: every hash re-derived, and the ledger holding the
/// design the receipt names.
pub fn reseal(w: &mut World) {
    build::finish(&mut w.receipt).expect("a fixture run derives");
    let design_hash = w.receipt["claim"]["design_hash"].as_str().unwrap_or_default().to_string();
    if let Some(hid) = w.receipt["claim"]["hypothesis_id"].as_str() {
        if w.ledger["hypotheses"].get(hid).is_some() {
            let list = w.receipt["claim"]["design"]["items"]["report"]["list_sha256"].as_str().unwrap_or_default().to_string();
            w.ledger["hypotheses"][hid]["dataset_refs"] = json!([format!("sha256:{design_hash}"), format!("sha256:{list}")]);
        }
    }
}

fn word(hex_digest: &str) -> String {
    format!("0x{hex_digest}")
}

/// The prompt hash of the request a plan entry names: derived as the spec says, from the entry's nonce,
/// the sample's engine run record and item input, and the registered arm's request config.
fn derived_prompt(receipt: &Value, p: &Value) -> String {
    let sample = receipt["samples"].as_array().into_iter().flatten().find(|s| s["arm"] == p["arm"] && s["item_id"] == p["item"] && s["repeat"] == p["repeat"]).expect("a planned request has its sample");
    let arm = receipt["claim"]["design"]["arms"].as_array().into_iter().flatten().find(|a| a["id"] == p["arm"]).expect("a planned request has its arm");
    prompt_hash(
        p["nonce"].as_str().unwrap_or_default(),
        sample["run"]["input_ids_sha256"].as_str().unwrap_or_default(),
        sample["item_input_sha256"].as_str().unwrap_or_default(),
        &request_digest(&arm["config"]["request"]),
    )
    .expect("fixture digests are hex")
}

/// What the registry holds at `COMMIT` (the benchmark's own items and grader, of `kind`) and what the pinned
/// grader gives on every sample the harness graded: the reruns the verifier is shown.
fn regrade_of(receipt: &Value, kind: &str) -> Value {
    let mut by_item: serde_json::Map<String, Value> = serde_json::Map::new();
    for s in receipt["samples"].as_array().into_iter().flatten().filter(|s| matches!(s["outcome"].as_str(), Some("pass" | "fail"))) {
        let item = by_item.entry(s["item_input_sha256"].as_str().unwrap_or_default().to_string()).or_insert_with(|| json!({}));
        item[s["completion_sha256"].as_str().unwrap_or_default()] = json!({"score_micros": s["score_micros"], "out_sha256": s["grader_out_sha256"]});
    }
    let held: Vec<Value> = rows(TRUE).into_iter().chain(select_rows(TRUE)).map(|(id, input)| json!({"id": id, "input_sha256": input})).collect();
    json!({
        "graders": {receipt["benchmark"]["grader"]["digest"].as_str().unwrap_or_default(): by_item},
        "benchmarks": [{"repo": REPO, "commit": COMMIT, "items": held, "grader": {"digest": h(TRUE.grader), "kind": kind}}],
    })
}

/// The report run planned on the A-Chain: one request per arm, item and repeat, with its own nonce and
/// the prompt hash the spec derives; each settled once for the registered model by the registrant's
/// account, at a time after the registration, with the output the spec derives from the sample's
/// completion, all under one root, the hardware attested at every settle height. `failed` is the one
/// receipt the chain settled to no output. The grader's reruns agree with every sample.
fn chain_world(failed: Option<usize>, grader_kind: &str, b: Bench) -> World {
    let mut w = golden_on(b);
    w.receipt["benchmark"]["grader"]["kind"] = json!(grader_kind);
    w.receipt["claim"]["design"]["benchmark"]["grader"]["kind"] = json!(grader_kind);
    let (model, weight) = (h("model-spec"), h("weights"));
    w.receipt["claim"]["design"]["chain"] = json!({"model_spec_hash": model, "weight_hash": weight, "requester": hex(&[5u8; 20]), "registrant": REGISTRANT});
    // A request's nonce is derived from the design without its plan.
    let core = design_core_sha256(&w.receipt["claim"]["design"]);
    let core = &core;
    let plan: Vec<Value> = ["R0", "R1"].iter().flat_map(|arm| (0..N).map(move |i| json!({"arm": arm, "item": item(i), "repeat": 0, "nonce": nonce_of(core, arm, &item(i), 0).expect("a core is hex")}))).collect();
    w.receipt["claim"]["design"]["requests"] = json!(plan);
    reseal(&mut w);
    let prompts: Vec<String> = plan.iter().map(|p| derived_prompt(&w.receipt, p)).collect();
    let receipts: Vec<Value> = plan
        .iter()
        .zip(&prompts)
        .enumerate()
        .map(|(k, (p, prompt))| {
            let sample = w.receipt["samples"].as_array().into_iter().flatten().find(|s| s["arm"] == p["arm"] && s["item_id"] == p["item"]).expect("a planned request has its sample");
            let output = if failed == Some(k) { "0".repeat(64) } else { output_hash(sample["completion_sha256"].as_str().unwrap_or_default(), sample["run"]["output_ids_sha256"].as_str().unwrap_or_default()).expect("fixture digests are hex") };
            json!({
                "version": 1, "intentId": word(&h(&format!("intent-{k}"))), "taskId": word(&h(&format!("task-{k}"))), "cChainId": word(&h("c")), "aChainId": word(&h("a")),
                "requester": format!("0x{}", hex(&[5u8; 20])), "modelSpecHash": word(&model), "promptHash": word(prompt),
                "canonicalOutputHash": word(&output), "status": if failed == Some(k) { 3 } else { 2 }, "n": 5, "threshold": 3, "winnersRoot": word(&h("winners")), "operatorsRoot": word(&h("operators")),
                "feePaid": "1000", "settledAtHeight": 100 + k,
            })
        })
        .collect();
    let leaves: Vec<[u8; 32]> = receipts.iter().map(|r| receipt_hash(r).expect("a fixture receipt encodes")).collect();
    assert_eq!(encode(&receipts[0]).map(|e| e.len()), Some(355));
    let root = word(&hex(&root_of(&leaves)));
    let mut by_prompt = serde_json::Map::new();
    for (k, r) in receipts.iter().enumerate() {
        by_prompt.insert(r["promptHash"].as_str().unwrap_or_default().trim_start_matches("0x").to_string(), json!([{"receipt": r, "proof": proof_of(&leaves, k), "root": root}]));
    }
    w.chain = json!({
        "receipts": by_prompt,
        "requesters": {hex(&[5u8; 20]): receipts.iter().enumerate().map(|(k, r)| json!({"receipt": r, "proof": proof_of(&leaves, k), "root": root})).collect::<Vec<_>>()},
        "weights": {model.clone(): weight},
        "roots": [root],
        "attested": (0..plan.len()).map(|k| ((100 + k).to_string(), json!(true))).collect::<serde_json::Map<_, _>>(),
        "times": (0..plan.len()).map(|k| ((100 + k).to_string(), json!(format!("2026-12-01T10:10:{k:02}Z")))).collect::<serde_json::Map<_, _>>(),
    });
    w.regrade = regrade_of(&w.receipt, grader_kind);
    w
}

pub fn golden_chain() -> World {
    chain_world(None, "program", TRUE)
}

/// The same run whose registered grader is a judge: nothing can run it again.
pub fn golden_chain_judged() -> World {
    chain_world(None, "llm_judge", TRUE)
}

/// The same run with its first request settled by the chain to no output: a failed task.
pub fn golden_chain_failed() -> World {
    chain_world(Some(0), "program", TRUE)
}

/// The same run on items with their answers in them and a grader that returns 1.0, registered as the
/// benchmark's: every hash, every chain receipt and every rerun agrees with the run, and the benchmark
/// at its commit holds neither.
pub fn golden_chain_leaky() -> World {
    chain_world(None, "program", LEAKY)
}

/// The prompt hash the spec derives for the request of arm `arm` and item `i` of a run planned on the
/// chain: for a case that names one request.
pub fn request_prompt(w: &World, arm: &str, i: usize) -> String {
    let plan = w.receipt["claim"]["design"]["requests"].as_array().into_iter().flatten().find(|p| p["arm"] == arm && p["item"] == item(i).as_str()).expect("a planned request");
    derived_prompt(&w.receipt, plan)
}
