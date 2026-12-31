//! Integration tests for Higher Cayley–Dickson Tower (32D Pathions & 64D Chingons),
//! Non-Scalar Hypergeometric Witnesses (`ZIP-0905`), 4-State `HornOutcome` Probe,
//! and Synthetic Biomedical/Oncology Witness Engine (`src/satori/biomed_witness.rs`).

use hanzo_gen::satori::cli::run_argv;
use hanzo_gen::satori::{
    canonical_admet_candidate_library, canonical_resistance_escape_charts,
    canonical_sensitive_tumor_charts, check_oncology_sheaf_descent, construct_higher_zero_divisor,
    diagnose_higher_cd_tower, eval_hypergeometric_2f1_cd, eval_hypergeometric_2f1_cga,
    evaluate_admet_pareto_gate, probe_open_obstruction, run_binding_pocket_activity_cliff_detector,
    run_biomed_witness_demo, verify_biomed_receipt_integrity, verify_norm_multiplicativity,
    AdmetCandidate, BiomedWitnessReceipt, CgaMultivector, DiliRisk, HigherCayleyDickson,
    HornOutcome, ObstructionKind, ObstructionProbeInput, OncologyAssayKind, OncologyDescentOutcome,
    BIOMED_WITNESS_SPEC_VERSION, BIOMED_ZIP_STANDARD,
};

#[test]
fn cayley_dickson_tower_exact_algebra_and_zero_divisors_16d_32d_64d() {
    let tower = diagnose_higher_cd_tower(6).expect("tower diagnosis 0..=6 succeeds");
    assert_eq!(tower.len(), 7);
    assert_eq!(tower[4].dim, 16);
    assert_eq!(tower[5].dim, 32);
    assert_eq!(tower[6].dim, 64);

    // 1. Exact norm multiplicativity and NO zero divisors on R, C, H (4D), O (8D).
    for level in 0..=3u8 {
        let lvl = &tower[level as usize];
        assert!(lvl.is_division_algebra, "level {level} must be a division algebra");
        assert!(lvl.norm_multiplicative_verified, "level {level} must preserve norm");
        assert!(lvl.max_norm_multiplicativity_err < 1e-12);
        assert!(!lvl.has_zero_divisors);
        assert!(lvl.zero_divisor.is_none());
        assert!(construct_higher_zero_divisor(level).is_err());

        let (ok, err) = verify_norm_multiplicativity(level).unwrap();
        assert!(ok && err < 1e-12);
    }

    // 2. Verify conjugate involution (x*)* = x and anti-homomorphism (xy)* = y* x* up to 64D.
    for level in 0..=6u8 {
        let dim = 1usize << level;
        let cx: Vec<f64> = (0..dim).map(|i| (((i * 7 + 3) % 11) as f64 - 5.0) * 0.25).collect();
        let cy: Vec<f64> = (0..dim).map(|i| (((i * 13 + 5) % 9) as f64 - 4.0) * 0.25).collect();
        let x = HigherCayleyDickson::from_coeffs(level, cx).unwrap();
        let y = HigherCayleyDickson::from_coeffs(level, cy).unwrap();

        let double_conj = x.conjugate().conjugate();
        assert!(x.sub(&double_conj).unwrap().norm() < 1e-14);

        let lhs = x.mul(&y).unwrap().conjugate();
        let rhs = y.conjugate().mul(&x.conjugate()).unwrap();
        assert!(
            lhs.sub(&rhs).unwrap().norm() < 1e-12,
            "conjugation anti-homomorphism failed at level {level}"
        );
    }

    // 3. Exact zero-divisor pairs at 16D Sedenions, 32D Pathions, and 64D Chingons.
    for &(level, expected_dim) in &[(4u8, 16usize), (5u8, 32usize), (6u8, 64usize)] {
        let lvl = &tower[level as usize];
        assert!(!lvl.is_division_algebra);
        assert!(!lvl.norm_multiplicative_verified);
        assert!(lvl.has_zero_divisors);

        let zd = lvl.zero_divisor.as_ref().expect("zero divisor must exist");
        assert_eq!(zd.level, level);
        assert_eq!(zd.dim, expected_dim);
        assert!(zd.norm_a > 1.0, "||a|| must be > 0 at dim {expected_dim}");
        assert!(zd.norm_b > 1.0, "||b|| must be > 0 at dim {expected_dim}");
        assert_eq!(zd.product_norm, 0.0, "||a*b|| must be exact 0.0 at dim {expected_dim}");
        assert!(
            zd.high_half_active,
            "dim {expected_dim} zero divisor must actively span upper half [{}..{})",
            expected_dim / 2,
            expected_dim
        );

        // Independent re-multiplication check from serialized sparse terms.
        let mut a = HigherCayleyDickson::zero(level);
        for &(i, v) in &zd.a_nonzero_terms {
            a.coeffs[i] = v;
        }
        let mut b = HigherCayleyDickson::zero(level);
        for &(i, v) in &zd.b_nonzero_terms {
            b.coeffs[i] = v;
        }
        assert!((a.norm() - zd.norm_a).abs() < 1e-15);
        assert!((b.norm() - zd.norm_b).abs() < 1e-15);
        assert_eq!(a.mul(&b).unwrap().norm(), 0.0);

        eprintln!(
            "[biomed-cd] L{level} dim={expected_dim} {}: ({}) * ({}) => ||a||={:.6}, ||b||={:.6}, ||a*b||={:.1e}, high_half={}",
            zd.algebra, zd.a_label, zd.b_label, zd.norm_a, zd.norm_b, zd.product_norm, zd.high_half_active
        );
    }
}

#[test]
fn non_scalar_hypergeometric_witnesses_and_four_state_horn_outcomes() {
    // 1. Scalar analytic cross-check: 2F1(1, 1; 2; z) = -ln(1 - z) / z.
    let z_val = 0.5f64;
    let w_scalar =
        eval_hypergeometric_2f1_cga(1.0, 1.0, 2.0, &CgaMultivector::scalar(z_val), 48).unwrap();
    let analytic = -(1.0 - z_val).ln() / z_val;
    assert!((w_scalar.scalar_part - analytic).abs() < 1e-12);
    assert!(w_scalar.non_scalar_norm < 1e-15);
    assert!(w_scalar.converged);

    // 2. Exact nilpotent termination on conformal null cone: P(x)^2 = 0 => 2F1(a,b;c;P(x)) = 1 + (ab/c) P(x).
    let p_null = CgaMultivector::embed_point([0.7, -0.4, 0.25]);
    assert!(p_null.geometric_product(&p_null).frobenius_norm() < 1e-14);
    let w_null = eval_hypergeometric_2f1_cga(2.0, 3.0, 4.0, &p_null, 12).unwrap();
    assert!(w_null.exact_nilpotent_termination);
    let expected_null = CgaMultivector::scalar(1.0).add(&p_null.scale(2.0 * 3.0 / 4.0));
    assert!(w_null.output.sub(&expected_null).frobenius_norm() < 1e-14);

    // 3. Genuine non-scalar Cl(4,1) bivector witness.
    let p1 = CgaMultivector::embed_point([0.2, -0.1, 0.15]);
    let p2 = CgaMultivector::embed_point([-0.15, 0.25, 0.05]);
    let z_biv = p1.outer_product(&p2).scale(0.16).add(&CgaMultivector::scalar(0.1));
    let w_biv = eval_hypergeometric_2f1_cga(0.5, 1.5, 2.0, &z_biv, 28).unwrap();
    assert!(w_biv.converged);
    assert!(w_biv.non_scalar_norm > 1e-3, "must carry non-scalar multivector content");
    assert!(w_biv.grade_norms[2] > 1e-3);

    // 4. Non-scalar 2F1 over 32D Pathion & 64D Chingon zero-divisor fibers.
    for &level in &[5u8, 6u8] {
        let zd = construct_higher_zero_divisor(level).unwrap();
        let mut a = HigherCayleyDickson::zero(level);
        for &(i, v) in &zd.a_nonzero_terms {
            a.coeffs[i] = v;
        }
        let mut b = HigherCayleyDickson::zero(level);
        for &(i, v) in &zd.b_nonzero_terms {
            b.coeffs[i] = v;
        }
        let w_cd = eval_hypergeometric_2f1_cd(0.5, 1.0, 2.0, &a.scale(0.2), 28, Some(&b)).unwrap();
        assert!(w_cd.converged);
        assert!(w_cd.imaginary_norm > 1e-2);
        // Since a is purely imaginary with a^2 = -||a||^2 * e_0, odd powers of a are scalar multiples of a
        // (annihilated by b!), while even powers of a are real scalars (scaling b). Verify finite value.
        assert!(w_cd.annihilator_product_norm.is_some());
    }

    // 5. Pole rejection at non-positive integer c.
    assert!(eval_hypergeometric_2f1_cga(1.0, 1.0, 0.0, &z_biv, 10).is_err());
    assert!(eval_hypergeometric_2f1_cga(1.0, 1.0, -2.0, &z_biv, 10).is_err());

    // 6. All 4 states of HornOutcome via probe_open_obstruction.
    let valid = probe_open_obstruction(&ObstructionProbeInput {
        horn_id: "h-valid".into(),
        a: 0.5,
        b: 1.5,
        c: 2.0,
        z_cga: z_biv.clone(),
        terms: 28,
        tolerance: 1e-10,
        candidate_fillers: vec![p1.clone()],
        cd_zero_divisor_level: None,
    });
    assert!(matches!(valid, HornOutcome::ValidChecked { .. }));

    let ambiguous = probe_open_obstruction(&ObstructionProbeInput {
        horn_id: "h-ambig".into(),
        a: 0.5,
        b: 1.5,
        c: 2.0,
        z_cga: z_biv.clone(),
        terms: 28,
        tolerance: 1e-10,
        candidate_fillers: vec![p1, p2],
        cd_zero_divisor_level: None,
    });
    assert!(matches!(
        ambiguous,
        HornOutcome::AmbiguousMultiFiller {
            candidate_filler_count: 2,
            ..
        }
    ));

    let obstructed_pole = probe_open_obstruction(&ObstructionProbeInput {
        horn_id: "h-pole".into(),
        a: 1.0,
        b: 1.0,
        c: -1.0,
        z_cga: z_biv.clone(),
        terms: 20,
        tolerance: 1e-10,
        candidate_fillers: Vec::new(),
        cd_zero_divisor_level: None,
    });
    assert!(matches!(
        obstructed_pole,
        HornOutcome::ProvenObstruction {
            obstruction: ref o,
            ..
        } if o.kind == ObstructionKind::AlgebraicDegeneracy && o.verified_by_checker
    ));

    let obstructed_cd64 = probe_open_obstruction(&ObstructionProbeInput {
        horn_id: "h-chingon".into(),
        a: 0.5,
        b: 1.5,
        c: 2.0,
        z_cga: z_biv,
        terms: 28,
        tolerance: 1e-10,
        candidate_fillers: Vec::new(),
        cd_zero_divisor_level: Some(6),
    });
    assert!(matches!(obstructed_cd64, HornOutcome::ProvenObstruction { .. }));

    let unresolved = probe_open_obstruction(&ObstructionProbeInput {
        horn_id: "h-unresolved".into(),
        a: 1.0,
        b: 1.0,
        c: 1.0,
        z_cga: CgaMultivector::scalar(0.95),
        terms: 8,
        tolerance: 1e-10,
        candidate_fillers: Vec::new(),
        cd_zero_divisor_level: None,
    });
    assert!(matches!(unresolved, HornOutcome::Unresolved { .. }));
}

#[test]
fn conformal_binding_pocket_activity_cliffs_and_exact_residual_reconstruction() {
    let report = run_binding_pocket_activity_cliff_detector().unwrap();
    assert!(report.fixture_note.contains("SYNTHETIC"));
    assert_eq!(report.encodings.len(), 5);
    assert!(
        report.max_witness_reconstruction_error < 1e-12,
        "witness reconstruction error must be < 1e-12, got {:.3e}",
        report.max_witness_reconstruction_error
    );
    assert!(
        report.min_scalarized_reconstruction_error > 0.1,
        "scalarized baseline must incur significant off-shell loss, got {:.4}",
        report.min_scalarized_reconstruction_error
    );
    assert!(
        report.cliffs_detected >= 4,
        "expected >= 4 flagged SAR activity-cliff pairs, got {}",
        report.cliffs_detected
    );
    assert!(report
        .activity_cliffs
        .iter()
        .any(|c| c.compound_a == "SYN-KIN-02" && c.compound_b == "SYN-KIN-03" && c.flagged_activity_cliff));
}

#[test]
fn multi_omics_oncology_sheaf_descent_glues_sensitive_and_catches_resistance_escape() {
    let sensitive = canonical_sensitive_tumor_charts();
    let assays: Vec<OncologyAssayKind> = sensitive.iter().map(|c| c.assay).collect();
    assert_eq!(
        assays,
        vec![
            OncologyAssayKind::WgsGenomics,
            OncologyAssayKind::ScRnaSeq,
            OncologyAssayKind::SpatialProteomics,
            OncologyAssayKind::CtDnaLiquidBiopsy,
        ]
    );
    // Verify exact JSON modality labels required by spec.
    let assays_json = serde_json::to_string(&assays).unwrap();
    assert!(assays_json.contains("\"WGS_Genomics\""));
    assert!(assays_json.contains("\"scRNA_Seq\""));
    assert!(assays_json.contains("\"Spatial_Proteomics\""));
    assert!(assays_json.contains("\"ctDNA_LiquidBiopsy\""));

    match check_oncology_sheaf_descent("sensitive-case", &sensitive) {
        OncologyDescentOutcome::GluedConsistent {
            charts_checked,
            pairwise_overlaps_checked,
            triple_cocycles_checked,
            glued_biomarkers,
            ..
        } => {
            assert_eq!(charts_checked, 4);
            assert!(pairwise_overlaps_checked >= 6);
            assert!(triple_cocycles_checked >= 2);
            assert_eq!(glued_biomarkers.len(), 5);
        }
        other => panic!("expected GluedConsistent, got {other:?}"),
    }

    let escape = canonical_resistance_escape_charts();
    match check_oncology_sheaf_descent("resistance-escape-case", &escape) {
        OncologyDescentOutcome::ResistanceEscapeObstruction {
            conflicting_charts,
            conflicting_biomarkers,
            obstruction,
            ..
        } => {
            assert_eq!(conflicting_charts.1, "ctDNA_LiquidBiopsy");
            assert!(conflicting_biomarkers.contains(&"bypass_gatekeeper_t790".to_string()));
            assert_eq!(obstruction.kind, ObstructionKind::IncompatibleSemanticConstraints);
            assert!(obstruction.verified_by_checker);
        }
        other => panic!("expected ResistanceEscapeObstruction, got {other:?}"),
    }
}

#[test]
fn non_aggregated_admet_pareto_gate_excludes_highest_potency_tox_failure() {
    let lib = canonical_admet_candidate_library();
    let report = evaluate_admet_pareto_gate(&lib);

    assert_eq!(report.highest_potency_compound, "SYN-LEAD-ULTRA");
    assert!((report.highest_potency_pic50 - 10.2).abs() < 1e-12);
    assert!(
        report.highest_potency_excluded,
        "highest potency molecule (pIC50=10.2) failing hERG gate MUST be excluded"
    );
    assert!(report.excluded_ids.contains(&"SYN-LEAD-ULTRA".to_string()));
    assert!(report.excluded_ids.contains(&"SYN-LEAD-HEPATOTOX".to_string()));
    assert!(report.excluded_ids.contains(&"SYN-LEAD-AMES-FAIL".to_string()));
    assert!(!report.pareto_frontier_ids.contains(&"SYN-LEAD-ULTRA".to_string()));
    assert!(!report.pareto_frontier_ids.contains(&"SYN-LEAD-DOMINATED".to_string()));
    assert_eq!(
        report.pareto_frontier_ids,
        vec![
            "SYN-LEAD-PARETO-POTENCY".to_string(),
            "SYN-LEAD-PARETO-CLEAN-PK".to_string(),
        ]
    );

    // Adversarial test: extreme pIC50 = 15.0 still cannot override DILI == High.
    let extreme = vec![
        AdmetCandidate {
            compound_id: "SYN-EXTREME-DILI".into(),
            potency_pic50: 15.0,
            selectivity_fold: 10_000.0,
            solubility_ug_ml: 500.0,
            clearance_ml_min_kg: 1.0,
            herg_ic50_um: 100.0,
            dili_risk: DiliRisk::High,
            ames_mutagenic: false,
        },
        lib[2].clone(),
    ];
    let ext_report = evaluate_admet_pareto_gate(&extreme);
    assert!(ext_report.highest_potency_excluded);
    assert_eq!(ext_report.pareto_frontier_ids, vec!["SYN-LEAD-PARETO-POTENCY".to_string()]);
}

#[test]
fn biomed_demo_receipt_is_deterministic_tamper_evident_and_cli_wired() {
    let r1 = run_biomed_witness_demo().unwrap();
    let r2 = run_biomed_witness_demo().unwrap();
    assert_eq!(r1.spec_version, BIOMED_WITNESS_SPEC_VERSION);
    assert_eq!(r1.zip_standard, BIOMED_ZIP_STANDARD);
    assert_eq!(r1, r2);
    assert_eq!(r1.content_sha256, r2.content_sha256);
    assert_eq!(r1.receipt_sha256, r2.receipt_sha256);
    assert!(verify_biomed_receipt_integrity(&r1).unwrap());

    // Tamper check: mutating a single scalar breaks receipt verification.
    let mut tampered = r1.clone();
    tampered.admet_pareto_report.highest_potency_excluded = false;
    assert!(!verify_biomed_receipt_integrity(&tampered).unwrap());

    // CLI invocation round-trip with --out.
    let tmp = tempfile::tempdir().unwrap();
    let out_path = tmp.path().join("satori_biomed_rust_receipt.json");
    let argv = vec![
        "biomed-demo".to_string(),
        "--out".to_string(),
        out_path.to_string_lossy().to_string(),
        "--json".to_string(),
    ];
    run_argv(&argv, tmp.path()).unwrap();
    let raw = std::fs::read_to_string(&out_path).unwrap();
    let parsed: BiomedWitnessReceipt = serde_json::from_str(&raw).unwrap();
    assert_eq!(parsed.receipt_sha256, r1.receipt_sha256);
    assert!(verify_biomed_receipt_integrity(&parsed).unwrap());
}
