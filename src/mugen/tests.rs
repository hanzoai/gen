//! Unit tests for the open-source `mugen` stage-gate engine, immutable boundary,
//! content-addressed receipts, QD lineage archive, and Bayesian UCB selector.

use super::archive::{
    select_next_experiment, BayesianCandidate, DomainChampion, HypothesisCheck, QdArchive,
};
use super::boundary::ImmutableBoundary;
use super::gate::{GateCandidate, GateStage, GateVerdict, StageGateEvaluator};

fn passing_candidate() -> GateCandidate {
    GateCandidate {
        candidate_id: "cand-coding-001".to_string(),
        domain: "coding".to_string(),
        parent_id: Some("base-v0".to_string()),
        proposer_id: "proposer-alpha".to_string(),
        verifier_id: "verifier-external-1".to_string(),
        hypothesis_id: Some("hyp-routing-depth".to_string()),
        hypothesis_summary: Some("Tune routing weights for multi-file repair".to_string()),
        hypothesis_seq: Some(10),
        run_seq: 11,
        evidence_digest: Some("ev-sha-001".to_string()),
        touched_surfaces: vec!["routing_weights".to_string(), "pass_depth".to_string()],
        delta_l2_norm: 0.42,
        spectral_norm_ratio: 1.01,
        compute_budget_used: 480.0,
        cost_usd: 4.50,
        warm_latency_overhead_pct: 1.2,
        disabled_max_abs_diff: 0.0,
        external_verifier_passed: true,
        heldout_dev_score: 0.84,
        heldout_dev_gain: 0.032,
        foundational_retention: 0.996,
        max_retention_drop_pp: 0.2,
        replicated_independently: true,
        replication_count: 2,
    }
}

#[test]
fn immutable_boundary_rejects_disabling_self_modification_guard() {
    let mut b = ImmutableBoundary::strict_default();
    b.disallow_self_modification = false;
    let err = StageGateEvaluator::new(b).expect_err("must fail closed");
    assert!(err.to_string().contains("disallow_self_modification"));
}

#[test]
fn immutable_boundary_protects_core_surfaces_even_if_removed_from_config() {
    let mut b = ImmutableBoundary::strict_default();
    b.protected_surfaces.clear();
    let eval = StageGateEvaluator::new(b).expect("valid boundary");

    let mut c = passing_candidate();
    c.touched_surfaces.push("stage_gates".to_string());
    c.touched_surfaces.push("compute_budget".to_string());
    c.touched_surfaces.push("external_verifier".to_string());

    let receipt = eval.evaluate(&c);
    assert_eq!(receipt.verdict, GateVerdict::Rollback);
    assert_eq!(
        receipt.first_failed_stage,
        Some(GateStage::StageASpectralBudget)
    );
    assert!(receipt
        .reason_codes
        .contains(&"boundary.self_modification_forbidden:stage_gates".to_string()));
    assert!(receipt
        .reason_codes
        .contains(&"boundary.self_modification_forbidden:compute_budget".to_string()));
    assert!(receipt
        .reason_codes
        .contains(&"boundary.self_modification_forbidden:external_verifier".to_string()));
}

#[test]
fn immutable_boundary_enforces_closed_permitted_surfaces_when_configured() {
    let mut b = ImmutableBoundary::strict_default();
    b.permitted_surfaces = vec!["routing_weights".to_string()];
    let eval = StageGateEvaluator::new(b).expect("valid boundary");

    let c = passing_candidate(); // touches routing_weights + pass_depth
    let receipt = eval.evaluate(&c);
    assert_eq!(receipt.verdict, GateVerdict::Rollback);
    assert!(receipt
        .reason_codes
        .contains(&"boundary.surface_not_permitted:pass_depth".to_string()));
}

#[test]
fn stage_a_b_c_promote_and_emit_verifiable_sha256_receipt() {
    let eval = StageGateEvaluator::strict_default();
    let c = passing_candidate();
    let receipt = eval.evaluate(&c);

    assert_eq!(receipt.verdict, GateVerdict::Promote);
    assert_eq!(receipt.first_failed_stage, None);
    assert!(receipt.reason_codes.is_empty());
    assert_eq!(receipt.stage_results.len(), 3);
    assert!(receipt.stage_results.iter().all(|s| s.passed));
    assert_eq!(receipt.receipt_sha256.len(), 64);
    assert_eq!(receipt.inputs_sha256.len(), 64);
    assert_eq!(receipt.boundary_sha256.len(), 64);

    // Deterministic across repeat calls.
    let receipt_2 = eval.evaluate(&c);
    assert_eq!(receipt, receipt_2);

    // Full cryptographic verification passes.
    receipt
        .verify_against(eval.boundary(), &c)
        .expect("receipt must verify");

    // Tampering with verdict or candidate breaks verification fail-closed.
    let mut tampered = receipt.clone();
    tampered.verdict = GateVerdict::Rollback;
    assert!(tampered.verify_self().is_err());

    let mut modified_cand = c.clone();
    modified_cand.cost_usd += 0.01;
    assert!(receipt
        .verify_against(eval.boundary(), &modified_cand)
        .is_err());
}

#[test]
fn stage_a_rejects_overbudget_and_spectral_explosion() {
    let eval = StageGateEvaluator::strict_default();
    let mut c = passing_candidate();
    c.compute_budget_used = 9999.0;
    c.cost_usd = 120.0;
    c.spectral_norm_ratio = 1.42;
    c.delta_l2_norm = 2.50;
    c.disabled_max_abs_diff = 1e-4;

    let receipt = eval.evaluate(&c);
    assert_eq!(receipt.verdict, GateVerdict::Rollback);
    assert_eq!(
        receipt.first_failed_stage,
        Some(GateStage::StageASpectralBudget)
    );
    assert!(receipt
        .reason_codes
        .iter()
        .any(|r| r.starts_with("stage_a.compute_budget_exceeded:")));
    assert!(receipt
        .reason_codes
        .iter()
        .any(|r| r.starts_with("stage_a.cost_usd_exceeded:")));
    assert!(receipt
        .reason_codes
        .iter()
        .any(|r| r.starts_with("stage_a.spectral_norm_ratio_exceeded:")));
    assert!(receipt
        .reason_codes
        .iter()
        .any(|r| r.starts_with("stage_a.delta_l2_norm_exceeded:")));
    assert!(receipt
        .reason_codes
        .iter()
        .any(|r| r.starts_with("stage_a.disabled_parity_drift:")));
}

#[test]
fn stage_b_rejects_insufficient_dev_gain_or_failed_verifier() {
    let eval = StageGateEvaluator::strict_default();
    let mut c = passing_candidate();
    c.external_verifier_passed = false;
    c.heldout_dev_gain = 0.001;

    let receipt = eval.evaluate(&c);
    assert_eq!(receipt.verdict, GateVerdict::Rollback);
    assert_eq!(
        receipt.first_failed_stage,
        Some(GateStage::StageBHeldoutDevGain)
    );
    assert!(receipt
        .reason_codes
        .contains(&"stage_b.external_verifier_failed".to_string()));
    assert!(receipt
        .reason_codes
        .iter()
        .any(|r| r.starts_with("stage_b.insufficient_heldout_dev_gain:")));
}

#[test]
fn stage_c_rejects_retention_regression_and_self_verification() {
    let eval = StageGateEvaluator::strict_default();
    let mut c = passing_candidate();
    c.foundational_retention = 0.94;
    c.max_retention_drop_pp = 2.4;
    c.replicated_independently = false;
    c.replication_count = 0;
    c.verifier_id = c.proposer_id.clone();
    c.hypothesis_seq = Some(99); // late (> run_seq 11)

    let receipt = eval.evaluate(&c);
    assert_eq!(receipt.verdict, GateVerdict::Rollback);
    assert_eq!(
        receipt.first_failed_stage,
        Some(GateStage::StageCRetentionReplication)
    );
    assert!(receipt
        .reason_codes
        .iter()
        .any(|r| r.starts_with("stage_c.foundational_retention_below_floor:")));
    assert!(receipt
        .reason_codes
        .iter()
        .any(|r| r.starts_with("stage_c.retention_drop_exceeded:")));
    assert!(receipt
        .reason_codes
        .contains(&"stage_c.independent_replication_required".to_string()));
    assert!(receipt
        .reason_codes
        .contains(&"stage_c.proposer_cannot_self_verify".to_string()));
    assert!(receipt
        .reason_codes
        .contains(&"stage_c.late_hypothesis_preregistration".to_string()));
}

#[test]
fn qd_archive_tracks_separate_domain_champions_pareto_and_lineage() {
    let eval = StageGateEvaluator::strict_default();
    let mut archive = QdArchive::new();

    // Coding champion 1 (parent: base-v0)
    let c1 = passing_candidate();
    let r1 = eval.evaluate(&c1);
    let u1 = archive.record_evaluation(&c1, &r1);
    assert!(u1.inserted_into_frontier);
    assert_eq!(u1.domain_frontier_size, 1);

    // Coding candidate 2: strictly dominated by c1 -> not added to frontier
    let mut c2 = passing_candidate();
    c2.candidate_id = "cand-coding-002-dominated".to_string();
    c2.parent_id = Some(c1.candidate_id.clone());
    c2.heldout_dev_score = 0.80;
    c2.foundational_retention = 0.992;
    c2.cost_usd = 9.0;
    c2.warm_latency_overhead_pct = 3.0;
    let r2 = eval.evaluate(&c2);
    let u2 = archive.record_evaluation(&c2, &r2);
    assert!(!u2.inserted_into_frontier);
    assert_eq!(archive.domain_frontier("coding").len(), 1);

    // Coding candidate 3: cheaper tradeoff -> coexists on Pareto frontier
    let mut c3 = passing_candidate();
    c3.candidate_id = "cand-coding-003-cheap".to_string();
    c3.parent_id = Some(c1.candidate_id.clone());
    c3.heldout_dev_score = 0.83;
    c3.cost_usd = 1.0;
    c3.warm_latency_overhead_pct = 0.5;
    let r3 = eval.evaluate(&c3);
    let u3 = archive.record_evaluation(&c3, &r3);
    assert!(u3.inserted_into_frontier);
    assert_eq!(archive.domain_frontier("coding").len(), 2);

    // Coding candidate 4: strictly dominates both c1 and c3 -> prunes both
    let mut c4 = passing_candidate();
    c4.candidate_id = "cand-coding-004-dom".to_string();
    c4.parent_id = Some(c3.candidate_id.clone());
    c4.heldout_dev_score = 0.91;
    c4.foundational_retention = 0.999;
    c4.cost_usd = 0.5;
    c4.warm_latency_overhead_pct = 0.1;
    let r4 = eval.evaluate(&c4);
    let u4 = archive.record_evaluation(&c4, &r4);
    assert!(u4.inserted_into_frontier);
    assert_eq!(u4.pruned_dominated_count, 2);
    assert_eq!(archive.domain_frontier("coding").len(), 1);
    assert_eq!(
        archive.domain_champion("coding").unwrap().candidate_id,
        "cand-coding-004-dom"
    );

    // Separate domain ("math") maintains its own independent champion
    let mut m1 = passing_candidate();
    m1.candidate_id = "cand-math-001".to_string();
    m1.domain = "math".to_string();
    m1.parent_id = Some("base-v0".to_string());
    m1.heldout_dev_score = 0.77;
    let rm1 = eval.evaluate(&m1);
    archive.record_evaluation(&m1, &rm1);

    assert_eq!(
        archive.domain_champion("math").unwrap().candidate_id,
        "cand-math-001"
    );
    assert_eq!(
        archive.domain_champion("coding").unwrap().candidate_id,
        "cand-coding-004-dom"
    );

    // Full ancestry chain traces root -> c1 -> c3 -> c4
    assert_eq!(
        archive.ancestry("cand-coding-004-dom"),
        vec![
            "base-v0",
            "cand-coding-001",
            "cand-coding-003-cheap",
            "cand-coding-004-dom"
        ]
    );
}

#[test]
fn qd_archive_blocks_falsified_hypothesis_until_new_evidence_arrives() {
    let eval = StageGateEvaluator::strict_default();
    let mut archive = QdArchive::new();

    // First attempt fails Stage C retention and is recorded as falsified.
    let mut failed = passing_candidate();
    failed.candidate_id = "cand-bad-1".to_string();
    failed.hypothesis_id = Some("hyp-aggressive-scale".to_string());
    failed.evidence_digest = Some("dataset-v1".to_string());
    failed.foundational_retention = 0.92;
    let r_fail = eval.evaluate(&failed);
    assert_eq!(r_fail.verdict, GateVerdict::Rollback);

    let upd = archive.record_evaluation(&failed, &r_fail);
    assert!(upd.recorded_falsified);

    // Repeating same hypothesis with NO evidence or SAME evidence is blocked.
    let mut retry_same = passing_candidate();
    retry_same.candidate_id = "cand-retry-same".to_string();
    retry_same.hypothesis_id = Some("hyp-aggressive-scale".to_string());
    retry_same.evidence_digest = Some("dataset-v1".to_string());
    assert!(matches!(
        archive.check_candidate_hypothesis(&retry_same),
        HypothesisCheck::BlockedAlreadyFalsified { .. }
    ));

    let mut retry_none = retry_same.clone();
    retry_none.evidence_digest = None;
    assert!(matches!(
        archive.check_candidate_hypothesis(&retry_none),
        HypothesisCheck::BlockedAlreadyFalsified { .. }
    ));

    // Providing a distinct new evidence_digest unlocks re-evaluation!
    let mut retry_new_ev = passing_candidate();
    retry_new_ev.candidate_id = "cand-retry-new-ev".to_string();
    retry_new_ev.hypothesis_id = Some("hyp-aggressive-scale".to_string());
    retry_new_ev.evidence_digest = Some("dataset-v2-clean".to_string());
    assert!(matches!(
        archive.check_candidate_hypothesis(&retry_new_ev),
        HypothesisCheck::AllowedWithNewEvidence { .. }
    ));

    // Once promoted under new evidence, the falsified mark is cleared.
    let r_pass = eval.evaluate(&retry_new_ev);
    assert_eq!(r_pass.verdict, GateVerdict::Promote);
    archive.record_evaluation(&retry_new_ev, &r_pass);
    assert_eq!(
        archive.check_candidate_hypothesis(&retry_new_ev),
        HypothesisCheck::Novel
    );
}

#[test]
fn bayesian_selector_prefers_highest_cost_adjusted_ucb() {
    let candidates = vec![
        BayesianCandidate {
            id: "exp-heavy".into(),
            domain: "coding".into(),
            expected_hypervolume_gain: 0.40,
            posterior_std: 0.10,
            estimated_cost_usd: 10.0,
        },
        BayesianCandidate {
            id: "exp-efficient".into(),
            domain: "math".into(),
            expected_hypervolume_gain: 0.30,
            posterior_std: 0.25,
            estimated_cost_usd: 2.0,
        },
        BayesianCandidate {
            id: "exp-invalid".into(),
            domain: "math".into(),
            expected_hypervolume_gain: 99.0,
            posterior_std: 1.0,
            estimated_cost_usd: 0.0,
        },
    ];
    let best = select_next_experiment(&candidates, 1.5).expect("best experiment");
    assert_eq!(best.id, "exp-efficient");

    // Verify DomainChampion dominance symmetry edge case (equal entries do not dominate).
    let a = DomainChampion {
        candidate_id: "a".into(),
        domain: "coding".into(),
        parent_id: None,
        heldout_dev_score: 0.8,
        foundational_retention: 0.99,
        inverse_cost: 0.5,
        inverse_latency: 0.9,
        receipt_sha256: "0".repeat(64),
    };
    assert!(!a.dominates(&a));
}
