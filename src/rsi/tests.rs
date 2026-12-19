use std::collections::BTreeMap;

use super::*;

#[test]
fn sandbox_policy_enforces_hanzo_vm_and_rejects_docker_runc_orbstack_colima() {
    for allowed in ["hanzo-vm", "hanzo-vm-microvm", "hanzo-vm-firecracker"] {
        let p = SandboxIsolationPolicy {
            runtime: allowed.into(),
            ..SandboxIsolationPolicy::default()
        };
        assert!(p.validate().is_ok(), "expected '{allowed}' to be accepted");
    }

    for forbidden in [
        "docker",
        "runc",
        "orbstack",
        "colima",
        "podman",
        "containerd",
        "lima",
        "none",
        "",
        "docker-desktop",
    ] {
        let p = SandboxIsolationPolicy {
            runtime: forbidden.into(),
            ..SandboxIsolationPolicy::default()
        };
        assert!(
            p.validate().is_err(),
            "expected '{forbidden}' to be rejected fail-closed"
        );
    }
}

#[test]
fn exact_paired_mcnemar_matches_analytical_binomial_p_values() {
    // 10 baseline fails -> candidate passes, 0 regressions: exact 2-sided p = 2 * 2^-10 = 1/512.
    let mut pairs = vec![(false, true); 10];
    pairs.extend(vec![(true, true); 5]);
    pairs.extend(vec![(false, false); 5]);
    let res = paired_mcnemar(&pairs);
    assert_eq!(res.baseline_only_b, 0);
    assert_eq!(res.candidate_only_c, 10);
    assert!((res.exact_p_value - (2.0 / 1024.0)).abs() < 1e-12);
    assert!((res.delta_pp - 50.0).abs() < 1e-9);
    // Continuity-corrected chi2 = (|0 - 10| - 1)^2 / 10 = 81 / 10 = 8.1
    assert!((res.chi2_corrected - 8.1).abs() < 1e-12);

    // Symmetric discordant pairs (b=5, c=5) => exact p = 1.0, delta_pp = 0.0.
    let mut tie_pairs = vec![(true, false); 5];
    tie_pairs.extend(vec![(false, true); 5]);
    let tie = paired_mcnemar(&tie_pairs);
    assert!((tie.exact_p_value - 1.0).abs() < 1e-12);
    assert!((tie.delta_pp).abs() < 1e-12);

    // Zero discordant pairs => exact p = 1.0.
    let zero = paired_mcnemar(&[(true, true), (false, false)]);
    assert!((zero.exact_p_value - 1.0).abs() < 1e-12);
}

#[test]
fn wilson_95_ci_and_efficiency_and_attribution_math() {
    let ci = wilson_ci_95(50, 100);
    assert!((ci.rate - 0.5).abs() < 1e-12);
    assert!((ci.lower - 0.403831).abs() < 1e-4);
    assert!((ci.upper - 0.596169).abs() < 1e-4);

    let ci_zero = wilson_ci_95(0, 20);
    assert_eq!(ci_zero.lower, 0.0);
    assert!(ci_zero.upper > 0.1 && ci_zero.upper < 0.2);

    let eff = compute_efficiency(2.50, 0.40, 1.00, 0.10, 15.0);
    assert!((eff.usd_per_pp.unwrap() - 0.10).abs() < 1e-12);
    assert!((eff.kwh_per_pp.unwrap() - 0.02).abs() < 1e-12);

    let no_gain = compute_efficiency(2.0, 0.5, 1.0, 0.1, 0.0);
    assert!(no_gain.usd_per_pp.is_none());
    assert!(no_gain.kwh_per_pp.is_none());

    let mut rates = BTreeMap::new();
    rates.insert(AblationArm::FrozenBaseline, 0.50);
    rates.insert(AblationArm::Rag, 0.55); // +5 pp
    rates.insert(AblationArm::PersistentMemory, 0.54); // +4 pp
    rates.insert(AblationArm::NeuralEdit, 0.65); // +15 pp
    rates.insert(AblationArm::HarnessEvolution, 0.56); // +6 pp
    rates.insert(AblationArm::UnrestrictedCombined, 0.85); // +35 pp (synergy +5 pp)

    let attr = compute_weight_vs_system_attribution(&rates);
    assert!((attr.total_gain_pp - 35.0).abs() < 1e-9);
    assert!((attr.weight_gain_pp - 15.0).abs() < 1e-9);
    assert!((attr.system_additive_gain_pp - 15.0).abs() < 1e-9);
    assert!((attr.interaction_synergy_pp - 5.0).abs() < 1e-9);
    assert!(
        ((attr.weight_share + attr.system_share + attr.interaction_share) - 1.0).abs() < 1e-12
    );
}

#[test]
fn full_six_by_six_matrix_run_and_anti_tamper_seal_verification() {
    let cfg = RsiRunConfig::full_matrix(
        "rsi-full-matrix-1",
        "generic-model-v1",
        "ckpt-sha-001",
        "harness-sha-001",
    );
    let tasks = smoke_tasks_for_tracks(&cfg.tracks);
    assert_eq!(cfg.tracks.len(), 6);
    assert_eq!(cfg.arms.len(), 6);

    // Reject forbidden docker runtime before running anything.
    let mut bad_cfg = cfg.clone();
    bad_cfg.sandbox.runtime = "docker".into();
    assert!(run_recursive_si(&bad_cfg, &tasks, &DryRunExecutor).is_err());

    // Run full 6x6 matrix under native hanzo-vm.
    let mut report = run_recursive_si(&cfg, &tasks, &DryRunExecutor).unwrap();
    assert_eq!(report.summaries.len(), 36);
    assert_eq!(report.per_track_attribution.len(), 6);
    assert!(report.verify_seal().is_ok());

    // Verify all 6 canonical tracks and 6 arms are present.
    for track in RsiTrack::ALL {
        assert!(report.per_track_attribution.contains_key(track.as_str()));
    }
    for arm in AblationArm::ALL {
        assert!(report.summaries.iter().any(|s| s.arm == arm));
    }

    // Tamper with a single item outcome bit -> AntiTamperSeal MUST fail!
    report.outcomes[0].passed = !report.outcomes[0].passed;
    assert!(report.verify_seal().is_err());
}
