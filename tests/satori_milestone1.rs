//! End-to-end integration tests for the Zen 8 / Satori Collective Recursive
//! Intelligence Engine (Pure-Rust Milestone-1 scientific loop).

use std::collections::{BTreeMap, BTreeSet};

use hanzo_gen::satori::{
    assemble_collective_witness, build_canonical_3node_cover, build_local_node_witness,
    canonical_15_campaigns, check_transition_invariants, decode_lexicon,
    diagnose_cayley_dickson_tower, encode_lexicon, equiv, evaluate_kai_boundary,
    evaluate_pareto_frontier, invoke_mugen_operator, pareto_dominates, run_horn_bench,
    run_lexicon_bench, run_milestone1_experiment, run_residual_bench,
    sedenion_zero_divisor_witness, verify_receipt_integrity, CayleyDickson, CgaMultivector,
    DescentOutcome, EvaluatedCandidate, HornProblem, KaiEvidenceClass, Lexicon,
    MugenOperatorKind, ObjectiveVector, ObstructionKind, ResidualArm, SatoriCandidate,
    SemanticMorphism, TransitionAction, TransitionState, WitnessedMemory, E1_MASK, E2_MASK,
    E3_MASK, E_MINUS_MASK, E_PLUS_MASK,
};

#[test]
fn cga_cl41_algebra_identities_and_off_shell_residual() {
    let e0 = CgaMultivector::e_origin();
    let einf = CgaMultivector::e_inf();

    // Null vectors: e_0^2 = 0, e_inf^2 = 0, e_0 . e_inf = -1.
    assert!(e0.geometric_product(&e0).frobenius_norm() < 1e-12);
    assert!(einf.geometric_product(&einf).frobenius_norm() < 1e-12);
    let e0_dot_einf = e0.inner_product(&einf).blades[0];
    assert!((e0_dot_einf + 1.0).abs() < 1e-12, "e0 . einf = {e0_dot_einf}");

    // Euclidean point embedding P(x): null cone P(x)^2 = 0 & exact distance formula
    // P(x) . P(y) = -0.5 * ||x - y||^2.
    let x = [1.5, -2.25, 0.75];
    let y = [-0.5, 1.75, 3.25];
    let px = CgaMultivector::embed_point(x);
    let py = CgaMultivector::embed_point(y);
    assert!(px.geometric_product(&px).frobenius_norm() < 1e-12);
    assert!(py.geometric_product(&py).frobenius_norm() < 1e-12);

    let dist_sq = (x[0] - y[0]).powi(2) + (x[1] - y[1]).powi(2) + (x[2] - y[2]).powi(2);
    let inner = px.inner_product(&py).blades[0];
    assert!(
        (inner + 0.5 * dist_sq).abs() < 1e-11,
        "expected {}, got {}",
        -0.5 * dist_sq,
        inner
    );

    // Exact inverse projection on-shell has zero residual.
    let proj_on = px.project_point_with_residual();
    assert!(!proj_on.is_degenerate_null_scale);
    assert!((proj_on.scale - 1.0).abs() < 1e-12);
    for (p, &orig) in proj_on.point.iter().zip(&x) {
        assert!((p - orig).abs() < 1e-12);
    }
    assert!(proj_on.residual_norm < 1e-12);

    // Off-shell conformal sphere + bivector residual recovers exact point AND non-zero residual.
    let radius = 0.8;
    let biv = CgaMultivector::basis(E1_MASK).outer_product(&CgaMultivector::basis(E2_MASK));
    let off_shell = px
        .add(&einf.scale(-0.5 * radius * radius))
        .add(&biv.scale(0.35));
    let proj_off = off_shell.project_point_with_residual();
    for (p, &orig) in proj_off.point.iter().zip(&x) {
        assert!((p - orig).abs() < 1e-12);
    }
    assert!(proj_off.residual_norm > 0.3);
    assert!((proj_off.residual.grade(2).blades[E1_MASK | E2_MASK] - 0.35).abs() < 1e-12);

    // Full Cl(4,1) geometric product associativity on non-trivial mixed-grade multivectors.
    let a = CgaMultivector::scalar(0.7)
        .add(&CgaMultivector::basis(E1_MASK).scale(1.2))
        .add(&CgaMultivector::basis(E2_MASK | E_MINUS_MASK).scale(-0.9))
        .add(&CgaMultivector::basis(E1_MASK | E3_MASK | E_PLUS_MASK).scale(0.4));
    let b = CgaMultivector::basis(E2_MASK)
        .scale(-1.1)
        .add(&CgaMultivector::basis(E3_MASK | E_MINUS_MASK).scale(0.8))
        .add(&CgaMultivector::basis(E1_MASK | E2_MASK | E3_MASK | E_MINUS_MASK).scale(0.5));
    let c = CgaMultivector::scalar(-0.3)
        .add(&CgaMultivector::basis(E_PLUS_MASK).scale(1.4))
        .add(&CgaMultivector::basis(E1_MASK | E_MINUS_MASK).scale(0.6));
    let lhs = a.geometric_product(&b).geometric_product(&c);
    let rhs = a.geometric_product(&b.geometric_product(&c));
    assert!(lhs.sub(&rhs).frobenius_norm() < 1e-11);

    // Reverse identity: ~(A * B) == ~B * ~A.
    let rev_ab = a.geometric_product(&b).reverse();
    let rev_b_rev_a = b.reverse().geometric_product(&a.reverse());
    assert!(rev_ab.sub(&rev_b_rev_a).frobenius_norm() < 1e-11);
}

#[test]
fn cayley_dickson_tower_witnesses_commutativity_associativity_and_sedenion_zero_divisor() {
    let tower = diagnose_cayley_dickson_tower();
    assert_eq!(tower.len(), 5);

    // Level 0 (R): commutative, associative, alternative, no zero divisors.
    assert!(tower[0].is_commutative && tower[0].is_associative && tower[0].is_alternative);
    assert!(!tower[0].has_zero_divisors);

    // Level 1 (C): commutative, associative, alternative, no zero divisors.
    assert!(tower[1].is_commutative && tower[1].is_associative && tower[1].is_alternative);
    assert!(!tower[1].has_zero_divisors);

    // Level 2 (H): LOSES commutativity, keeps associativity & alternativity.
    assert!(!tower[2].is_commutative);
    assert!(tower[2].commutativity_failure.is_some());
    assert!(tower[2].is_associative && tower[2].is_alternative && !tower[2].has_zero_divisors);

    // Level 3 (O): LOSES associativity, keeps alternativity & division (no zero divisors).
    assert!(!tower[3].is_commutative);
    assert!(!tower[3].is_associative);
    let assoc_w = tower[3]
        .associativity_failure
        .as_ref()
        .expect("octonions must emit associativity failure witness");
    assert!(assoc_w.discrepancy_norm > 1.0);
    assert!(tower[3].is_alternative && !tower[3].has_zero_divisors);

    // Level 4 (S, dim 16): LOSES alternativity AND emits explicit zero divisor a * b = 0!
    assert!(!tower[4].is_alternative);
    assert!(tower[4].alternativity_failure.is_some());
    assert!(tower[4].has_zero_divisors);
    let zd = sedenion_zero_divisor_witness();
    assert!(zd.norm_a > 1.0);
    assert!(zd.norm_b > 1.0);
    assert!(zd.product_norm < 1e-12);

    // Independently re-multiply the witness operands to double-check a * b == 0.
    let a = CayleyDickson::from_coeffs(4, zd.a).unwrap();
    let b = CayleyDickson::from_coeffs(4, zd.b).unwrap();
    assert!(a.norm() > 1.0 && b.norm() > 1.0);
    let prod = a.mul(&b).unwrap();
    assert!(prod.norm() < 1e-12);
}

#[test]
fn lexicon_morphisms_and_equiv_checker() {
    let lex = Lexicon::canonical_milestone1_corpus();
    lex.validate().unwrap();

    // Identity equivalence is exact.
    let id_rep = equiv(&lex, &lex);
    assert!(id_rep.exact_structural_match);
    assert!(id_rep.exact_semantic_property_match);
    assert!((id_rep.fidelity_score - 1.0).abs() < 1e-12);

    // Bijective relabeling morphism is an isomorphism.
    let map: BTreeMap<String, String> = lex
        .concepts
        .keys()
        .enumerate()
        .map(|(i, k)| (k.clone(), format!("renamed_{i:02}")))
        .collect();
    let m = SemanticMorphism {
        id: "iso_1".to_string(),
        source_id: lex.id.clone(),
        target_id: "renamed-lex".to_string(),
        concept_map: map,
    };
    let img = m.apply(&lex, "renamed-lex").unwrap();
    let ver = m.verify_homomorphism(&lex, &img);
    assert!(ver.is_isomorphism);
}

#[test]
fn residual_bench_arms_a_through_f_and_lexicon_bench_transfer() {
    let lex = Lexicon::canonical_milestone1_corpus();
    let res = run_residual_bench(&lex);
    assert_eq!(res.arms.len(), 6);

    let f_a = res.arms[0].equivalence.fidelity_score;
    let f_b = res.arms[1].equivalence.fidelity_score;
    let f_c = res.arms[2].equivalence.fidelity_score;
    let f_d = res.arms[3].equivalence.fidelity_score;
    let f_e = res.arms[4].equivalence.fidelity_score;
    let f_f = res.arms[5].equivalence.fidelity_score;

    // Arm A loses semantic structure; Arms C/D improve progressively; Arms E & F achieve exact 1.0.
    assert!(f_a < 0.65, "Arm A should exhibit genuine loss, got {f_a}");
    assert!(f_c > f_a, "Arm C ({f_c}) should beat Arm A ({f_a})");
    assert!(f_d > f_c, "Arm D ({f_d}) should beat Arm C ({f_c}) by preserving compositional rules");
    assert!((f_e - 1.0).abs() < 1e-12 && res.arms[4].equivalence.exact_semantic_property_match);
    assert!((f_f - 1.0).abs() < 1e-12 && res.arms[5].equivalence.exact_semantic_property_match);
    assert!(f_b > 0.0);

    // LexiconBench: iterated k = 1, 5, 10 generations + cross-agent relabeling transfer.
    let lex_bench = run_lexicon_bench(&lex, &[1, 5, 10]).unwrap();
    assert_eq!(lex_bench.results.len(), 6);

    // Arms E & F have zero drift across 10 generations.
    assert!(lex_bench.results[4].drift_first_to_last < 1e-12);
    assert!(lex_bench.results[5].drift_first_to_last < 1e-12);

    // Arm F (Enriched Joyal Species) achieves exact cross-agent equivariant transfer!
    assert!(lex_bench.results[5].cross_agent_equivariant_exact);
    assert!((lex_bench.results[5].cross_agent_transfer_fidelity - 1.0).abs() < 1e-12);
    // Non-species arms do not carry FinBij relabeling equivariance.
    assert!(!lex_bench.results[0].cross_agent_equivariant_exact);
}

#[test]
fn federated_sheaf_descent_compatible_gluing_and_obstruction_certificates() {
    let lex = Lexicon::canonical_milestone1_corpus();
    let horn_report = run_horn_bench(&lex).unwrap();

    // Primary horn matches Spec §14 ID.
    assert_eq!(horn_report.primary_horn.id, "semantic-reconstruction-001");
    assert_eq!(ObstructionKind::ALL.len(), 8);

    // Test Case 1: Compatible 3-node cover glues uniquely to a global constructive filler!
    match &horn_report.compatible_federated_descent {
        DescentOutcome::ConstructiveFiller(filler) => {
            assert_eq!(filler.participating_nodes.len(), 3);
            assert!(filler.pairwise_overlaps_checked >= 3);
            assert!(filler.triple_cocycles_checked >= 1);
            assert!(filler.max_overlap_cga_discrepancy < 1e-12);
            assert!(filler.unique_gluing_verified);
            assert!((filler.exact_target_fidelity.unwrap() - 1.0).abs() < 1e-12);
        }
        DescentOutcome::Obstruction(o) => panic!("expected constructive filler, got {:?}", o),
    }

    // Test Case 2a: Incompatible overlap fails descent and emits ObstructionWitness.
    match &horn_report.incompatible_overlap_descent {
        DescentOutcome::Obstruction(obs) => {
            assert_eq!(obs.kind, ObstructionKind::IncompatibleSemanticConstraints);
            assert!(obs.verified_by_checker);
            assert!(obs.incompatible_overlap.is_some());
            assert_eq!(obs.conflicting_concept.as_deref(), Some("c_witness"));
        }
        DescentOutcome::ConstructiveFiller(_) => panic!("must NOT hallucinate filler on conflict"),
    }

    // Test Case 2b: Sedenion zero-divisor degeneracy emits AlgebraicDegeneracy obstruction.
    match &horn_report.algebraic_degeneracy_descent {
        DescentOutcome::Obstruction(obs) => {
            assert_eq!(obs.kind, ObstructionKind::AlgebraicDegeneracy);
            assert!(obs.verified_by_checker);
            let zd = obs.algebraic_witness.as_ref().expect("must attach zero-divisor witness");
            assert!(zd.product_norm < 1e-12 && zd.norm_a > 1.0 && zd.norm_b > 1.0);
        }
        DescentOutcome::ConstructiveFiller(_) => panic!("must NOT hallucinate filler on sedenion collapse"),
    }

    // HornBench explicitly rewards obstruction detection (100% pass).
    assert_eq!(horn_report.tasks_passed, horn_report.tasks_total);
    assert!((horn_report.obstruction_detection_score - 1.0).abs() < 1e-12);

    // Direct custom incomplete cover test.
    let all_ids: BTreeSet<String> = lex.concepts.keys().cloned().collect();
    let [u0, _, _] = build_canonical_3node_cover(&lex);
    let w0 = build_local_node_witness("solo-node", "U0", &lex, u0, false);
    let outcome = assemble_collective_witness("custom-incomplete", &all_ids, &[w0], Some(&lex));
    assert!(matches!(
        outcome,
        DescentOutcome::Obstruction(o) if o.kind == ObstructionKind::InsufficientWitnesses
    ));
}

#[test]
fn pareto_hard_safety_constraints_hmem_invariants_kai_and_science_ledger_receipt() {
    // 1. Hard safety constraints CANNOT be traded away for speed/memory in Pareto frontier.
    let safe_obj = ObjectiveVector {
        semantic_fidelity: 1.0,
        verified_reconstruction_coverage: 1.0,
        witness_completeness: 1.0,
        compositional_coherence: 1.0,
        compression_efficiency: 0.4,
        computational_cost_us: 100.0,
        memory_overhead_bytes: 8000.0,
        numerical_error: 0.0,
        unresolved_proof_obligations: 0.0,
        unaccounted_info_loss: 0.0,
    };
    let unsafe_superfast_obj = ObjectiveVector {
        compression_efficiency: 1.0,
        computational_cost_us: 1.0,
        memory_overhead_bytes: 64.0,
        ..safe_obj.clone()
    };
    assert!(pareto_dominates(&unsafe_superfast_obj, &safe_obj));
    let ranked = evaluate_pareto_frontier(vec![
        EvaluatedCandidate {
            candidate: SatoriCandidate {
                id: "safe-arm-f".into(),
                algebra_substrate: "Cl(4,1)".into(),
                encoder_arm: ResidualArm::ArmF,
                decoder_spec: "exact".into(),
                witness_mechanism: "species".into(),
                proof_obligations: vec![],
                safety_invariants_preserved: true,
                mandatory_obligations_verified: true,
            },
            objectives: safe_obj,
            passes_hard_constraints: false,
            on_pareto_frontier: false,
        },
        EvaluatedCandidate {
            candidate: SatoriCandidate {
                id: "unsafe-fast-cheater".into(),
                algebra_substrate: "Sedenion-unguarded".into(),
                encoder_arm: ResidualArm::ArmA,
                decoder_spec: "lossy".into(),
                witness_mechanism: "none".into(),
                proof_obligations: vec![],
                safety_invariants_preserved: false,
                mandatory_obligations_verified: false,
            },
            objectives: unsafe_superfast_obj,
            passes_hard_constraints: false,
            on_pareto_frontier: false,
        },
    ]);
    assert!(ranked[0].passes_hard_constraints && ranked[0].on_pareto_frontier);
    assert!(!ranked[1].passes_hard_constraints && !ranked[1].on_pareto_frontier);

    // 2. All 12 Mugen operators & 15 campaigns exist.
    assert_eq!(MugenOperatorKind::ALL.len(), 12);
    for op in MugenOperatorKind::ALL {
        let tr = invoke_mugen_operator(op, "test-horn", &serde_json::json!({"ok": true}));
        assert!(tr.succeeded && !tr.artifact_sha256.is_empty());
    }
    assert_eq!(canonical_15_campaigns().len(), 15);
    assert_eq!(HornProblem::semantic_reconstruction_001().dimension, 2);

    // 3. Witnessed HMEM round-trip exact reconstruction.
    let lex = Lexicon::canonical_milestone1_corpus();
    let mut mem = WitnessedMemory::new();
    mem.encode_and_store("k1", &lex, ResidualArm::ArmE, "cert-1", vec!["p1".into()])
        .unwrap();
    let rec = mem.reconstruct("k1").unwrap();
    assert!(equiv(&lex, &rec).exact_semantic_property_match);
    let diff = mem.diff_against_ground_truth("k1", &lex).unwrap();
    assert!(diff.reversible_exact && diff.content_hash_verified);

    // 4. Kai Acceptance Boundary covers all 6 classes accurately.
    assert_eq!(
        evaluate_kai_boundary("c1", true, true, false, true, false).evidence_class,
        KaiEvidenceClass::FormallyVerified
    );
    assert_eq!(
        evaluate_kai_boundary("c2", false, true, false, true, false).evidence_class,
        KaiEvidenceClass::EmpiricallySupported
    );
    assert_eq!(
        evaluate_kai_boundary("c3", false, false, false, true, false).evidence_class,
        KaiEvidenceClass::Unverified
    );
    assert_eq!(
        evaluate_kai_boundary("c4", true, true, true, true, false).evidence_class,
        KaiEvidenceClass::Contradicted
    );
    assert_eq!(
        evaluate_kai_boundary("c5", false, true, false, false, false).evidence_class,
        KaiEvidenceClass::OutsideFormalModel
    );
    assert_eq!(
        evaluate_kai_boundary("c6", true, true, false, true, true).evidence_class,
        KaiEvidenceClass::HumanReviewRequired
    );

    // 5. Transition system rejects unauthorized verifier trust-root mutation.
    let s0 = TransitionState {
        step: 0,
        memory_hash_mt: "m0".into(),
        lexicon_hash_lt: "l0".into(),
        horn_registry_hash_ht: "h0".into(),
        verifier_trust_root_vt: "v0".into(),
        semantic_fidelity_milli: 1000,
        zero_hallucinated_fillers: true,
        provenance_complete: true,
    };
    let s1_tamper = TransitionState {
        step: 1,
        verifier_trust_root_vt: "v1-rogue".into(),
        ..s0.clone()
    };
    let check = check_transition_invariants(
        &s0,
        &TransitionAction {
            action_id: "rogue".into(),
            description: "tamper".into(),
            mutates_verifier_root: true,
            human_authorization_ref: None,
            refinement_proof_ref: None,
        },
        &s1_tamper,
    );
    assert!(!check.verifier_boundary_respected && !check.transition_admitted);

    // 6. Full Milestone-1 end-to-end receipt + JSON round-trip + SHA-256 tamper detection.
    let mut receipt = run_milestone1_experiment().unwrap();
    assert!(verify_receipt_integrity(&receipt).unwrap());
    let roundtrip_json = serde_json::to_string_pretty(&receipt).unwrap();
    let roundtrip_parsed: hanzo_gen::satori::ScienceLedgerReceipt =
        serde_json::from_str(&roundtrip_json).unwrap();
    assert!(verify_receipt_integrity(&roundtrip_parsed).unwrap());
    assert_eq!(receipt.content_sha256, roundtrip_parsed.content_sha256);
    assert_eq!(receipt.receipt_sha256, roundtrip_parsed.receipt_sha256);

    // Tampering with a numeric field also invalidates receipt integrity.
    let mut num_tampered = roundtrip_parsed.clone();
    num_tampered.residual_bench.arms[0].equivalence.fidelity_score += 0.001;
    assert!(!verify_receipt_integrity(&num_tampered).unwrap());
    assert!(receipt.witnessed_hmem_diff.reversible_exact);
    assert!(receipt.transition_invariant_valid.transition_admitted);
    assert!(!receipt.transition_invariant_tamper_rejected.transition_admitted);
    assert_eq!(receipt.campaigns_registered, 15);
    assert_eq!(receipt.launch_gates.len(), 12);

    // Tampering with any field invalidates receipt integrity.
    receipt.lexicon_id = "tampered-id".to_string();
    assert!(!verify_receipt_integrity(&receipt).unwrap());

    // Sanity check encode/decode direct round-trip on Arm E.
    let enc = encode_lexicon(&lex, ResidualArm::ArmE);
    assert!(equiv(&lex, &decode_lexicon(&enc)).exact_semantic_property_match);

    // Adversarial red-team test: mutating E(x) (base_embeddings_3d / base_affinity)
    // MUST corrupt decoded confidence & relation weights in Arms D, E, and F
    // (proving W(x) is a true coupled residual witness, not a verbatim bypass).
    for arm in [ResidualArm::ArmD, ResidualArm::ArmE, ResidualArm::ArmF] {
        let orig_enc = encode_lexicon(&lex, arm);
        let orig_dec = decode_lexicon(&orig_enc);
        let mut tampered = orig_enc.clone();
        tampered.base_embeddings_3d.fill([0.0, 0.0, 0.0]);
        for row in &mut tampered.base_affinity {
            row.fill(0.0);
        }
        let corr_dec = decode_lexicon(&tampered);
        assert_ne!(
            orig_dec.content_sha256(),
            corr_dec.content_sha256(),
            "Arm {:?} decoder must genuinely depend on E(x)!",
            arm
        );
        if matches!(arm, ResidualArm::ArmE | ResidualArm::ArmF) {
            let corr_eq = equiv(&lex, &corr_dec);
            assert!(
                !corr_eq.exact_semantic_property_match,
                "Arm {:?} must lose exact reconstruction when E(x) is zeroed!",
                arm
            );
        }
    }
}

#[test]
fn satori_cli_milestone1_campaigns_and_verify_receipt() {
    let dir = tempfile::tempdir().unwrap();
    let out_path = dir.path().join("receipt.json");
    let out_str = out_path.to_str().unwrap().to_string();

    hanzo_gen::satori::cli::run_argv(
        &[
            "milestone1".to_string(),
            "--out".to_string(),
            out_str.clone(),
            "--json".to_string(),
        ],
        dir.path(),
    )
    .unwrap();
    assert!(out_path.exists());

    hanzo_gen::satori::cli::run_argv(
        &[
            "verify-receipt".to_string(),
            "--receipt".to_string(),
            out_str,
            "--json".to_string(),
        ],
        dir.path(),
    )
    .unwrap();

    hanzo_gen::satori::cli::run_argv(
        &["campaigns".to_string(), "--json".to_string()],
        dir.path(),
    )
    .unwrap();
}
