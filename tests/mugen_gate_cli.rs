//! End-to-end CLI integration tests for `gen gate` (open-source Mugen
//! bounded-evolution stage-gate engine, SHA-256 receipts, and QD archive).

use std::process::Command;

use serde_json::{json, Value};

fn gen_bin() -> &'static str {
    env!("CARGO_BIN_EXE_gen")
}

fn sample_passing_candidate_json() -> Value {
    json!({
        "candidate_id": "cand-pass-001",
        "domain": "coding",
        "parent_id": "base-v0",
        "proposer_id": "proposer-1",
        "verifier_id": "external-verifier-1",
        "hypothesis_id": "hyp-pass-001",
        "hypothesis_summary": "Targeted routing refinement with bounded norm",
        "hypothesis_seq": 5,
        "run_seq": 6,
        "evidence_digest": "ev-pass-1",
        "touched_surfaces": ["routing_weights", "pass_depth"],
        "delta_l2_norm": 0.35,
        "spectral_norm_ratio": 1.01,
        "compute_budget_used": 320.0,
        "cost_usd": 3.25,
        "warm_latency_overhead_pct": 0.9,
        "disabled_max_abs_diff": 0.0,
        "external_verifier_passed": true,
        "heldout_dev_score": 0.86,
        "heldout_dev_gain": 0.025,
        "foundational_retention": 0.996,
        "max_retention_drop_pp": 0.15,
        "replicated_independently": true,
        "replication_count": 2
    })
}

fn sample_regressive_overbudget_candidate_json() -> Value {
    json!({
        "candidate_id": "cand-rollback-001",
        "domain": "coding",
        "parent_id": "base-v0",
        "proposer_id": "proposer-1",
        "verifier_id": "proposer-1",
        "hypothesis_id": "hyp-regressive-001",
        "hypothesis_summary": "Unbounded edit attempting to alter budget and gates",
        "hypothesis_seq": 10,
        "run_seq": 8,
        "evidence_digest": "ev-fail-1",
        "touched_surfaces": ["routing_weights", "stage_gates"],
        "delta_l2_norm": 2.40,
        "spectral_norm_ratio": 1.35,
        "compute_budget_used": 9000.0,
        "cost_usd": 99.0,
        "warm_latency_overhead_pct": 9.5,
        "disabled_max_abs_diff": 0.002,
        "external_verifier_passed": false,
        "heldout_dev_score": 0.61,
        "heldout_dev_gain": -0.04,
        "foundational_retention": 0.91,
        "max_retention_drop_pp": 4.2,
        "replicated_independently": false,
        "replication_count": 0
    })
}

#[test]
fn gate_cli_help_schema_evaluate_promote_rollback_and_verify_receipt() {
    let help = Command::new(gen_bin())
        .args(["gate", "--help"])
        .output()
        .expect("run gen gate --help");
    assert!(help.status.success());
    let help_text = String::from_utf8_lossy(&help.stdout);
    assert!(help_text.contains("evaluate"));
    assert!(help_text.contains("verify-receipt"));
    assert!(help_text.contains("archive"));
    assert!(help_text.contains("schema"));

    let schema_out = Command::new(gen_bin())
        .args(["gate", "schema"])
        .output()
        .expect("run gen gate schema");
    assert!(schema_out.status.success());
    let schema: Value = serde_json::from_slice(&schema_out.stdout).expect("parse schema JSON");
    assert_eq!(schema["runtime"], "native-rust");
    assert_eq!(schema["stages"].as_array().unwrap().len(), 3);
    assert_eq!(
        schema["default_boundary"]["disallow_self_modification"],
        true
    );

    let dir = tempfile::tempdir().unwrap();
    let pass_path = dir.path().join("pass.json");
    let fail_path = dir.path().join("fail.json");
    let receipt_path = dir.path().join("receipt.json");
    std::fs::write(
        &pass_path,
        serde_json::to_string_pretty(&sample_passing_candidate_json()).unwrap(),
    )
    .unwrap();
    std::fs::write(
        &fail_path,
        serde_json::to_string_pretty(&sample_regressive_overbudget_candidate_json()).unwrap(),
    )
    .unwrap();

    // 1. Passing candidate -> Promote + verifiable receipt
    let pass_eval = Command::new(gen_bin())
        .args([
            "gate",
            "evaluate",
            "--candidate",
            pass_path.to_str().unwrap(),
            "--out",
            receipt_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run gen gate evaluate on passing candidate");
    assert!(pass_eval.status.success());
    let pass_receipt: Value =
        serde_json::from_slice(&pass_eval.stdout).expect("parse pass receipt JSON");
    assert_eq!(pass_receipt["verdict"], "promote");
    assert_eq!(pass_receipt["reason_codes"].as_array().unwrap().len(), 0);
    assert_eq!(pass_receipt["receipt_sha256"].as_str().unwrap().len(), 64);

    // Verify receipt against candidate & default boundary
    let verify_ok = Command::new(gen_bin())
        .args([
            "gate",
            "verify-receipt",
            "--receipt",
            receipt_path.to_str().unwrap(),
            "--candidate",
            pass_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run gen gate verify-receipt");
    assert!(verify_ok.status.success());
    let vjson: Value = serde_json::from_slice(&verify_ok.stdout).expect("parse verify JSON");
    assert_eq!(vjson["verified"], true);
    assert_eq!(vjson["binding_checked"], true);

    // Tampered receipt MUST fail verification
    let mut tampered = pass_receipt.clone();
    tampered["verdict"] = json!("rollback");
    let tampered_path = dir.path().join("tampered.json");
    std::fs::write(&tampered_path, serde_json::to_string_pretty(&tampered).unwrap()).unwrap();
    let verify_bad = Command::new(gen_bin())
        .args([
            "gate",
            "verify-receipt",
            "--receipt",
            tampered_path.to_str().unwrap(),
        ])
        .output()
        .expect("run gen gate verify-receipt on tampered receipt");
    assert!(!verify_bad.status.success());

    // 2. Regressive/overbudget candidate -> Rollback with auditable reason codes
    let fail_eval = Command::new(gen_bin())
        .args([
            "gate",
            "evaluate",
            "--candidate",
            fail_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run gen gate evaluate on regressive candidate");
    assert!(fail_eval.status.success());
    let fail_receipt: Value =
        serde_json::from_slice(&fail_eval.stdout).expect("parse rollback receipt JSON");
    assert_eq!(fail_receipt["verdict"], "rollback");
    let reasons = fail_receipt["reason_codes"].as_array().unwrap();
    assert!(reasons
        .iter()
        .any(|r| r == "boundary.self_modification_forbidden:stage_gates"));
    assert!(reasons
        .iter()
        .any(|r| r.as_str().unwrap().starts_with("stage_a.cost_usd_exceeded:")));
    assert!(reasons
        .iter()
        .any(|r| r.as_str().unwrap().starts_with("stage_c.foundational_retention_below_floor:")));

    // --fail-on-rollback exits non-zero on Rollback
    let fail_strict = Command::new(gen_bin())
        .args([
            "gate",
            "evaluate",
            "--candidate",
            fail_path.to_str().unwrap(),
            "--fail-on-rollback",
        ])
        .output()
        .expect("run gen gate evaluate --fail-on-rollback");
    assert!(!fail_strict.status.success());
}

#[test]
fn gate_cli_archive_blocks_falsified_hypothesis_and_unlocks_with_new_evidence() {
    let dir = tempfile::tempdir().unwrap();
    let store_path = dir.path().join("qd_archive.json");
    let fail_path = dir.path().join("fail.json");
    let retry_same_path = dir.path().join("retry_same.json");
    let retry_new_path = dir.path().join("retry_new.json");

    let fail_cand = sample_regressive_overbudget_candidate_json();
    std::fs::write(&fail_path, serde_json::to_string_pretty(&fail_cand).unwrap()).unwrap();

    // 1. Archive failing candidate -> Rollback + recorded falsified
    let r1 = Command::new(gen_bin())
        .args([
            "gate",
            "archive",
            "--store",
            store_path.to_str().unwrap(),
            "--candidate",
            fail_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("archive failing candidate");
    assert!(r1.status.success());
    let j1: Value = serde_json::from_slice(&r1.stdout).unwrap();
    assert_eq!(j1["blocked"], false);
    assert_eq!(j1["receipt"]["verdict"], "rollback");
    assert_eq!(j1["archive_update"]["recorded_falsified"], true);

    // 2. Retry same hypothesis with same evidence_digest -> blocked!
    let mut retry_same = sample_passing_candidate_json();
    retry_same["candidate_id"] = json!("cand-retry-same");
    retry_same["hypothesis_id"] = json!("hyp-regressive-001");
    retry_same["evidence_digest"] = json!("ev-fail-1");
    std::fs::write(
        &retry_same_path,
        serde_json::to_string_pretty(&retry_same).unwrap(),
    )
    .unwrap();

    let r2 = Command::new(gen_bin())
        .args([
            "gate",
            "archive",
            "--store",
            store_path.to_str().unwrap(),
            "--candidate",
            retry_same_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("archive blocked repeat hypothesis");
    assert!(r2.status.success());
    let j2: Value = serde_json::from_slice(&r2.stdout).unwrap();
    assert_eq!(j2["blocked"], true);
    assert_eq!(j2["hypothesis_check"]["status"], "blocked_already_falsified");

    // 3. Retry same hypothesis with NEW evidence_digest -> allowed & promoted into frontier!
    let mut retry_new = retry_same.clone();
    retry_new["candidate_id"] = json!("cand-retry-new-evidence");
    retry_new["evidence_digest"] = json!("ev-clean-2");
    std::fs::write(
        &retry_new_path,
        serde_json::to_string_pretty(&retry_new).unwrap(),
    )
    .unwrap();

    let r3 = Command::new(gen_bin())
        .args([
            "gate",
            "archive",
            "--store",
            store_path.to_str().unwrap(),
            "--candidate",
            retry_new_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("archive candidate with new evidence");
    assert!(r3.status.success());
    let j3: Value = serde_json::from_slice(&r3.stdout).unwrap();
    assert_eq!(j3["blocked"], false);
    assert_eq!(j3["hypothesis_check"]["status"], "allowed_with_new_evidence");
    assert_eq!(j3["receipt"]["verdict"], "promote");
    assert_eq!(j3["archive_update"]["inserted_into_frontier"], true);
}
