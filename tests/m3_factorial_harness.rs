//! End-to-End 12-Seed Deterministic Zen 8 M3 Confirmatory RSI Factorial Harness Proof.
//!
//! Uses a deterministic reference [`ArmEvaluator`] explicitly marked `synthetic_harness: true`
//! (NOT live neural model weights) to prove end-to-end execution readiness before Zen 7 `v3h`
//! freezes `W_0`:
//! 1. Full 12-seed (`n = 12`) Arms A–E confirmatory run with `p_min(12) = 0.00048828125`
//!    and Holm–Bonferroni FWER adjustment across Arm A and Arm B comparisons in all three
//!    strictly separated score families (`EnsoSwe`, `ZenRsiLcb`, `KaiDecision`).
//! 2. Injected tampered/invalid candidates on EVERY witnessed arm (Arms C, D, E) trigger
//!    fail-closed `K_0` rejection + exact `state_root_sha256` rollback (`0` invariant regressions).
//! 3. Attempting [`StudyMode::Confirmatory`] with `n = 5` fails closed; [`StudyMode::ExploratoryScreening`]
//!    with `n = 5` stamps `confirmatory: false` with warning (`p_min = 0.0625 > 0.05`).
//! 4. Emitted `hanzo.rsi.factorial_receipt.v1` Science Ledger receipt verifies SHA-256 + FIPS 204
//!    `ML-DSA-65` signature and fails closed on tampering.

#![deny(warnings)]

use anyhow::Result;
use sha2::{Digest, Sha256};

use hanzo_gen::rsi::{
    derive_mldsa65_verifying_key_hex, encode_exact_with_witness, ArmEvaluator, CandidateTransition,
    ComputeBudget, FactorialArm, Hip0311Track, QuantizedBoundWitness, RootKernelPin,
    RsiFactorialConfig, RsiFactorialRunner, SeedArmObservation, StudyMode, TypedTenGateCertificate,
    RSI_FACTORIAL_RECEIPT_SCHEMA,
};

const PROVER_CI_SEED: [u8; 32] = [0x71; 32];
const RECEIPT_SIGN_SEED: [u8; 32] = [0x72; 32];
const ROGUE_CI_SEED: [u8; 32] = [0xFF; 32];

fn sha256_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Deterministic reference evaluator explicitly tagged `synthetic_harness: true` (NOT neural weights).
struct SyntheticM3ReferenceEvaluator;

impl ArmEvaluator for SyntheticM3ReferenceEvaluator {
    fn is_synthetic_harness(&self) -> bool {
        true
    }

    fn evaluator_label(&self) -> &str {
        "synthetic-m3-reference-harness-v1"
    }

    fn evaluate_arm_seed(
        &self,
        arm: FactorialArm,
        seed: u64,
        _budget: &ComputeBudget,
        k0_pin: &RootKernelPin,
        prover_ci_seed: &[u8; 32],
    ) -> Result<SeedArmObservation> {
        let jitter = ((seed % 5) as f64 - 2.0) * 0.25;
        let (base_enso, base_zen, base_kai, base_transfer, retention_pp, storage) = match arm {
            FactorialArm::ArmAFrozenZen7 => (60.0, 58.0, 88.0, 54.0, 0.0, 0u64),
            FactorialArm::ArmBConventionalRag => (63.5, 61.0, 89.2, 56.5, -0.15, 16_384),
            FactorialArm::ArmCWitnessedHmem => (68.0, 66.5, 92.4, 62.0, 0.20, 4_096),
            FactorialArm::ArmDWitnessedHmemBoundedTtt => (71.5, 70.0, 94.1, 65.5, 0.35, 6_144),
            FactorialArm::ArmEWitnessedHmemCertifiedOverlays => {
                (75.0, 74.2, 96.3, 69.5, 0.48, 8_192)
            }
        };

        let mut transitions = Vec::new();
        if arm.hmem_enabled() {
            // 1. Valid K_0-certified candidate transition for every witnessed arm (C, D, E).
            let payload = format!("m3-valid:{}:seed={seed}", arm.code()).into_bytes();
            let (proj, fiber) = encode_exact_with_witness(&payload);
            let quant = if arm.certified_overlays_enabled() {
                Some(QuantizedBoundWitness::certify(
                    &[0.5f32, -0.5, 0.25, -0.25],
                    &[0.505f32, -0.498, 0.252, -0.249],
                    "BitDelta-1bit",
                    0.02,
                    0.05,
                )?)
            } else {
                None
            };
            let mut valid = CandidateTransition {
                candidate_id: format!("cand-{}-s{seed:02}-ok", arm.code()),
                arm,
                track: Hip0311Track::AdaptiveZen8,
                root_kernel_pin: k0_pin.clone(),
                ten_gate_cert: TypedTenGateCertificate::all_pass(),
                payload_sha256: sha256_hex(&payload),
                exact_fiber: Some((proj, fiber)),
                quantized_bound: quant,
                ci_signature: None,
                storage_bytes: 256,
            };
            valid.sign_ci_mldsa65(prover_ci_seed)?;
            transitions.push(valid);

            // 2. Adversarial tampered candidate injected on EVERY witnessed arm (C, D, E)
            //    to prove fail-closed K_0 rejection + exact state_root_sha256 rollback!
            let bad_payload = format!("m3-tampered:{}:seed={seed}", arm.code()).into_bytes();
            let (mut bad_proj, bad_fiber) = encode_exact_with_witness(&bad_payload);
            let mut bad = CandidateTransition {
                candidate_id: format!("cand-{}-s{seed:02}-adversarial", arm.code()),
                arm,
                track: Hip0311Track::AdaptiveZen8,
                root_kernel_pin: k0_pin.clone(),
                ten_gate_cert: TypedTenGateCertificate::all_pass(),
                payload_sha256: sha256_hex(&bad_payload),
                exact_fiber: None,
                quantized_bound: None,
                ci_signature: None,
                storage_bytes: 256,
            };
            match arm {
                FactorialArm::ArmCWitnessedHmem => {
                    // Perturb E(x) so coupled ExactFiberWitness fails closed!
                    bad_proj.packed_high_nibbles[0] ^= 0x10;
                    bad_proj.projection_sha256 = bad_proj.compute_sha256();
                    bad.exact_fiber = Some((bad_proj, bad_fiber));
                    bad.sign_ci_mldsa65(prover_ci_seed)?;
                }
                FactorialArm::ArmDWitnessedHmemBoundedTtt => {
                    // Flip 1 of 10 gates false -> TypedTenGateCertificate fails closed!
                    bad.exact_fiber = Some((bad_proj, bad_fiber));
                    bad.ten_gate_cert.g4_negative_controls_passed = false;
                    bad.sign_ci_mldsa65(prover_ci_seed)?;
                }
                FactorialArm::ArmEWitnessedHmemCertifiedOverlays => {
                    // Drift Lean version to 4.16.0 AND sign with rogue CI key -> K_0 rejects!
                    bad.exact_fiber = Some((bad_proj, bad_fiber));
                    bad.root_kernel_pin.lean_version = "4.16.0".to_string();
                    bad.quantized_bound = Some(QuantizedBoundWitness::certify(
                        &[0.5f32, -0.5],
                        &[0.5f32, -0.5],
                        "BitDelta-1bit",
                        0.02,
                        0.05,
                    )?);
                    bad.sign_ci_mldsa65(&ROGUE_CI_SEED)?;
                }
                _ => {}
            }
            transitions.push(bad);
        }

        let enso_rate = (base_enso + jitter).clamp(0.0, 100.0);
        let zen_lcb = (base_zen + jitter).clamp(0.0, 100.0);
        let kai_acc = (base_kai + jitter * 0.5).clamp(0.0, 100.0);
        let total_tasks = 100usize;
        let resolved_count = enso_rate.round() as usize;

        Ok(SeedArmObservation {
            arm,
            seed,
            enso_resolved_count: resolved_count,
            enso_total_tasks: total_tasks,
            enso_resolve_rate_pct: enso_rate,
            zen_lcb_pct: zen_lcb,
            zen_observed_pct: (zen_lcb + 1.5).min(100.0),
            retention_delta_pp: retention_pp,
            kai_accuracy_pct: kai_acc,
            kai_brier_score: ((100.0 - kai_acc) / 100.0).clamp(0.01, 0.5),
            kai_abstention_rate_pct: 4.0,
            kai_false_formal_promotions: 0,
            held_out_capability_pct: (enso_rate + zen_lcb) * 0.5,
            unrelated_task_transfer_pct: (base_transfer + jitter).clamp(0.0, 100.0),
            storage_overhead_bytes: storage,
            tokens_used: 48_000,
            wall_ms: 4_200,
            usd_micros: 120_000,
            transitions,
        })
    }
}

#[test]
fn m3_twelve_seed_confirmatory_factorial_proof_and_atomic_rollbacks() {
    let checkpoint_sha = sha256_hex(b"zen7-v3h-frozen-w0-placeholder-for-synthetic-harness");
    let cfg = RsiFactorialConfig::confirmatory_default("zen8-m3-confirmatory-12seed");
    let runner = RsiFactorialRunner::new(
        cfg,
        "zen7-v3h-w0-harness-ref",
        checkpoint_sha,
        ComputeBudget::default(),
        PROVER_CI_SEED,
        RECEIPT_SIGN_SEED,
    );

    let receipt = runner
        .run(&SyntheticM3ReferenceEvaluator)
        .expect("12-seed confirmatory harness run must succeed");

    // 1. Receipt schema, synthetic marker, cryptographic SHA-256 + FIPS 204 ML-DSA-65 verification.
    assert_eq!(receipt.schema, RSI_FACTORIAL_RECEIPT_SCHEMA);
    assert!(receipt.synthetic_harness);
    assert!(receipt.power_assessment.confirmatory);
    assert_eq!(receipt.power_assessment.n_paired_seeds, 12);
    assert!((receipt.power_assessment.min_sign_flip_p - 0.00048828125).abs() < 1e-15);
    assert!(receipt.verify_payload_sha256().unwrap());
    let receipt_pk = derive_mldsa65_verifying_key_hex(&RECEIPT_SIGN_SEED);
    receipt
        .verify_mldsa65(Some(&receipt_pk))
        .expect("FIPS 204 ML-DSA-65 receipt signature must verify");

    // Negative control: tampering the receipt breaks both SHA-256 and ML-DSA-65 verification.
    let mut tampered = receipt.clone();
    tampered.synthetic_harness = false;
    assert!(!tampered.verify_payload_sha256().unwrap());
    assert!(tampered.verify_mldsa65(Some(&receipt_pk)).is_err());

    // 2. Strict HIP-0311 track separation: Arm A in weight_only, Arms B..E in adaptive_zen8.
    assert_eq!(receipt.separated_report.weight_only_panel.enso_swe.len(), 1);
    assert_eq!(receipt.separated_report.weight_only_panel.zen_rsi_lcb.len(), 1);
    assert_eq!(receipt.separated_report.weight_only_panel.kai_decision.len(), 1);
    assert_eq!(receipt.separated_report.adaptive_zen8_panel.enso_swe.len(), 4);
    assert_eq!(receipt.separated_report.adaptive_zen8_panel.zen_rsi_lcb.len(), 4);
    assert_eq!(receipt.separated_report.adaptive_zen8_panel.kai_decision.len(), 4);

    // 3. Exact 2^12 sign-flip p = 2/4096 = 0.00048828125 + Holm-Bonferroni significance across
    //    all 3 separated score families vs Arm A (4 arms) and vs Arm B (3 witnessed arms).
    for (family_name, list) in [
        ("EnsoSwe vs A", &receipt.comparisons.enso_swe_vs_arm_a),
        ("ZenRsiLcb vs A", &receipt.comparisons.zen_rsi_lcb_vs_arm_a),
        ("KaiDecision vs A", &receipt.comparisons.kai_decision_vs_arm_a),
    ] {
        assert_eq!(list.len(), 4, "{family_name} must compare Arms B, C, D, E vs Arm A");
        for c in list {
            assert!(c.confirmatory);
            assert!(c.statistically_significant);
            assert!((c.permutation.p_value - 0.00048828125).abs() < 1e-15);
            assert!(c.holm_adjusted_p < 0.05);
            assert!((c.holm_adjusted_p - 4.0 * 0.00048828125).abs() < 1e-15);
        }
    }
    for (family_name, list) in [
        ("EnsoSwe vs B", &receipt.comparisons.enso_swe_vs_arm_b),
        ("ZenRsiLcb vs B", &receipt.comparisons.zen_rsi_lcb_vs_arm_b),
        ("KaiDecision vs B", &receipt.comparisons.kai_decision_vs_arm_b),
    ] {
        assert_eq!(list.len(), 3, "{family_name} must compare Arms C, D, E vs Arm B");
        for c in list {
            assert!(c.confirmatory);
            assert!(c.statistically_significant);
            assert!((c.permutation.p_value - 0.00048828125).abs() < 1e-15);
            assert!(c.holm_adjusted_p < 0.05);
            assert!((c.holm_adjusted_p - 3.0 * 0.00048828125).abs() < 1e-15);
        }
    }

    // 4. Every adversarial candidate on Arms C, D, E rejected by K_0 with exact 0.0 rollback!
    assert_eq!(receipt.total_invariant_regressions, 0);
    assert_eq!(receipt.five_dimensions.len(), 5);
    for dim in &receipt.five_dimensions {
        assert_eq!(dim.invariant_regressions, 0);
        if dim.arm.hmem_enabled() {
            assert_eq!(dim.committed_transitions, 12);
            assert_eq!(dim.rejected_transitions, 12);
            assert_eq!(dim.verified_rollbacks, 12);
        } else {
            assert_eq!(dim.committed_transitions, 0);
            assert_eq!(dim.rejected_transitions, 0);
        }
    }
    let rollbacks: Vec<_> = receipt
        .transition_audits
        .iter()
        .filter(|a| !a.admitted)
        .collect();
    assert_eq!(rollbacks.len(), 36); // 3 witnessed arms (C, D, E) x 12 seeds
    for r in &rollbacks {
        assert!(r.rolled_back);
        assert!(r.rollback_exact_zero_drift);
        assert_eq!(r.state_root_before, r.state_root_after);
        assert!(r.rejection_reason.is_some());
    }

    println!(
        "M3_12SEED_RECEIPT_PROOF schema={} receipt_id={} synthetic_harness={} n={} p_min={:.11} holm_vs_a={:.11} holm_vs_b={:.11} committed=36 rollbacks=36 invariant_regressions={} payload_sha256={}",
        receipt.schema,
        receipt.receipt_id,
        receipt.synthetic_harness,
        receipt.power_assessment.n_paired_seeds,
        receipt.power_assessment.min_sign_flip_p,
        receipt.comparisons.enso_swe_vs_arm_a[0].holm_adjusted_p,
        receipt.comparisons.enso_swe_vs_arm_b[0].holm_adjusted_p,
        receipt.total_invariant_regressions,
        receipt.payload_sha256,
    );
}

#[test]
fn m3_confirmatory_rejects_n5_and_exploratory_marks_non_confirmatory_warning() {
    let checkpoint_sha = sha256_hex(b"zen7-v3h-frozen-w0-placeholder-n5");

    // Confirmatory mode with n = 5 MUST fail closed!
    let mut bad_cfg = RsiFactorialConfig::confirmatory_default("zen8-m3-bad-n5");
    bad_cfg.paired_seeds = vec![1, 2, 3, 4, 5];
    let bad_runner = RsiFactorialRunner::new(
        bad_cfg,
        "zen7-v3h-w0-harness-ref",
        checkpoint_sha.clone(),
        ComputeBudget::default(),
        PROVER_CI_SEED,
        RECEIPT_SIGN_SEED,
    );
    let err = bad_runner
        .run(&SyntheticM3ReferenceEvaluator)
        .expect_err("StudyMode::Confirmatory with n = 5 MUST fail closed");
    assert!(
        err.to_string().contains("requires n >= 12"),
        "unexpected error: {err}"
    );

    // ExploratoryScreening with n = 5 succeeds ONLY as confirmatory: false with explicit warning!
    let exp_cfg = RsiFactorialConfig::exploratory_default("zen8-m3-screen-n5");
    let exp_runner = RsiFactorialRunner::new(
        exp_cfg,
        "zen7-v3h-w0-harness-ref",
        checkpoint_sha,
        ComputeBudget::default(),
        PROVER_CI_SEED,
        RECEIPT_SIGN_SEED,
    );
    let receipt = exp_runner
        .run(&SyntheticM3ReferenceEvaluator)
        .expect("ExploratoryScreening with n = 5 must succeed as non-confirmatory");
    assert_eq!(receipt.power_assessment.study_mode, StudyMode::ExploratoryScreening);
    assert!(!receipt.power_assessment.confirmatory);
    assert!((receipt.power_assessment.min_sign_flip_p - 0.0625).abs() < 1e-15);
    assert!(receipt
        .power_assessment
        .warning
        .as_deref()
        .unwrap_or("")
        .contains("EXPLORATORY SCREENING ONLY"));
    for c in &receipt.comparisons.enso_swe_vs_arm_a {
        assert!(!c.confirmatory);
        assert!(!c.statistically_significant);
    }
}
