//! Phase-2 integration & adversarial verification tests for the Zen 8 / Satori
//! Pure-Rust Engine:
//! 1. Static sparse $Cl(4,1)$ CGA Cayley tables (`< 1e-13` exact agreement) &
//!    Campaign 10 complexity scaling (`N = 16, 64, 256, 1024`).
//! 2. Categorical pushout knowledge editing ($L_1 \sqcup_{L_0} L_2$), universal
//!    property factorization, and adversarial conflict obstruction detection.
//! 3. Exact $\mathbb{F}_2$ Betti numbers ($\beta_0, \beta_1$) & open 2-horn
//!    ($\Lambda_1^2$) discovery with exact $\Delta\beta_1$ cross-validation.
//! 4. Hopf twisted-cocycle bundle obstruction (Campaign 05) & Witt split-signature
//!    isotropic null-vector diagnostics (Campaign 06).
//! 5. Heterogeneous $v_1/v_2/v_3$ network co-evolution via witness-preserving
//!    natural transformations $\widetilde{\eta}_{v_i \to v_j}$ (zero-loss
//!    $v_2 \leftrightarrow v_3$, FinBij naturality, preserved $E(x)$-coupling).
//! 6. 20-generation closed-loop EvolutionBench with Kai gating & CLI surface.

use std::collections::{BTreeMap, BTreeSet};

use hanzo_gen::satori::geometry::cga_blade_product;
use hanzo_gen::satori::{
    apply_horn_hypothesis, assemble_heterogeneous_federated_witness, check_cga_null_vector_witt,
    collaborative_cross_version_pushout, compute_betti_numbers, compute_lexicon_pushout,
    decode_versioned_envelope, diagnose_hopf_twisted_bundle, diagnose_witt_vector,
    discover_missing_links, encode_versioned_envelope, equiv, factor_through_pushout,
    inner_sparse, mul_sparse, natural_transform, outer_sparse, run_complexity_benchmark,
    run_evolution_bench, verify_evolution_receipt_integrity, verify_natural_transformation,
    verify_sparse_exact_agreement, CgaMultivector, ClaimKind, Concept, DescentOutcome,
    HeterogeneousNetwork, HornTopologicalEffect, Lexicon, ObstructionKind, Provenance,
    PushoutOutcome, RelationKind, ResidualArm, SemanticMorphism, SparseCgaMultivector,
    SubstrateVersion, TypedRelation, CAYLEY_TABLE, CGA_BLADES, E1_MASK,
};

fn test_prov(src: &str) -> Provenance {
    Provenance {
        source_id: src.to_string(),
        author: "phase2-test".to_string(),
        timestamp_utc: "2026-12-31T00:00:00Z".to_string(),
        claim_kind: ClaimKind::VerifiedTheorem,
        evidence_hash: None,
    }
}

fn make_simple_concept(id: &str, def: &str, domain: &str) -> (String, Concept) {
    (
        id.to_string(),
        Concept {
            id: id.to_string(),
            label: id.to_string(),
            definition: def.to_string(),
            domain: domain.to_string(),
            properties: [("kind".to_string(), domain.to_string())]
                .into_iter()
                .collect(),
            context_tags: ["test".to_string()].into_iter().collect(),
            provenance: test_prov(id),
            confidence: 0.95,
        },
    )
}

fn make_rel(src: &str, dst: &str, kind: RelationKind, weight: f64) -> TypedRelation {
    TypedRelation {
        source: src.to_string(),
        target: dst.to_string(),
        kind,
        weight,
        context_tags: BTreeSet::new(),
        provenance: test_prov(&format!("{src}->{dst}")),
    }
}

#[test]
fn sparse_cga_cayley_table_exact_agreement_and_complexity_scaling() {
    // 1. Verify all 32x32 = 1024 compile-time Cayley table entries match cga_blade_product exactly.
    assert_eq!(CAYLEY_TABLE.len(), CGA_BLADES);
    for (a, row) in CAYLEY_TABLE.iter().enumerate() {
        for (b, &(tbl_idx, tbl_sign)) in row.iter().enumerate() {
            let (dense_idx, dense_sign) = cga_blade_product(a, b);
            assert_eq!(tbl_idx as usize, dense_idx);
            assert_eq!(tbl_sign as f64, dense_sign);
        }
    }

    // 2. Verify < 1e-13 numerical agreement across 256 mixed-grade multivectors.
    let agreement = verify_sparse_exact_agreement(256);
    assert!(agreement.exact_within_1e13, "agreement failed: {agreement:?}");
    assert!(agreement.max_mul_error < 1e-13);
    assert!(agreement.max_outer_error < 1e-13);
    assert!(agreement.max_inner_error < 1e-13);

    // 3. Direct spot check on conformal point embedding & bivector outer product.
    let px = CgaMultivector::embed_point([1.25, -0.75, 2.5]);
    let py = CgaMultivector::embed_point([-1.0, 2.0, 0.5]);
    assert!(px.geometric_product(&py).sub(&mul_sparse(&px, &py)).frobenius_norm() < 1e-13);
    assert!(px.outer_product(&py).sub(&outer_sparse(&px, &py)).frobenius_norm() < 1e-13);
    assert!(px.inner_product(&py).sub(&inner_sparse(&px, &py)).frobenius_norm() < 1e-13);
    assert_eq!(SparseCgaMultivector::from_dense(&px).nnz(), 5);

    // 4. Campaign 10 complexity scaling benchmark across N = 16, 64, 256, 1024.
    let report = run_complexity_benchmark(&[16, 64, 256, 1024]);
    assert_eq!(report.points.len(), 4);
    assert!(report.agreement.exact_within_1e13);
    for pt in &report.points {
        assert!(pt.max_numerical_discrepancy < 1e-13);
        assert!(pt.sparse_mul_ops_per_sec > 0.0);
        assert_eq!(pt.beta_0, 1);
        assert!(pt.beta_1 > 0);
        assert!(pt.open_horns_found > 0);
    }
}

#[test]
fn categorical_pushout_universal_property_and_adversarial_conflict_detection() {
    let l0 = Lexicon::canonical_milestone1_corpus();

    // Branch 1: renames c_horn -> c_horn_v1 and adds new concept c_branch1 + relation.
    let mut f_map: BTreeMap<String, String> =
        l0.concepts.keys().map(|k| (k.clone(), k.clone())).collect();
    f_map.insert("c_horn".to_string(), "c_horn_v1".to_string());
    let f = SemanticMorphism {
        id: "f_edit".to_string(),
        source_id: l0.id.clone(),
        target_id: "l1_edit".to_string(),
        concept_map: f_map,
    };
    let mut l1 = f.apply(&l0, "l1_edit").unwrap();
    let (id1, c1) = make_simple_concept("c_pushout_alpha", "Alpha discovery", "semantics");
    l1.concepts.insert(id1, c1);
    l1.relations.push(make_rel(
        "c_horn_v1",
        "c_pushout_alpha",
        RelationKind::TransformsTo,
        0.91,
    ));
    l1.canonicalize();

    // Branch 2: keeps base names, updates c_cga property non-conflictingly, adds c_branch2.
    let g = SemanticMorphism::identity(&l0);
    let mut l2 = l0.clone();
    l2.id = "l2_edit".to_string();
    l2.concepts
        .get_mut("c_cga")
        .unwrap()
        .properties
        .insert("sparse_table".to_string(), "precomputed".to_string());
    let (id2, c2) = make_simple_concept("c_pushout_beta", "Beta discovery", "geometry");
    l2.concepts.insert(id2, c2);
    l2.relations.push(make_rel(
        "c_cga",
        "c_pushout_beta",
        RelationKind::ComposedOf,
        0.88,
    ));
    l2.canonicalize();

    // Compute canonical pushout L1 \sqcup_{L0} L2.
    let out = compute_lexicon_pushout(&l0, &l1, &f, &l2, &g, "l1_pushout_l2").unwrap();
    let res = match out {
        PushoutOutcome::Pushout(r) => r,
        PushoutOutcome::Obstruction(o) => panic!("expected valid pushout, got {o:?}"),
    };
    assert!(res.square_commutes);
    assert!(res.i1_verification.total_defined);
    assert!(res.i1_verification.preserves_relations);
    assert!(res.i1_verification.preserves_rules);
    assert!(res.i2_verification.total_defined);
    assert!(res.i2_verification.preserves_relations);
    assert!(res.i2_verification.preserves_rules);
    assert!(res.pushout_lexicon.concepts.contains_key("c_pushout_alpha"));
    assert!(res.pushout_lexicon.concepts.contains_key("c_pushout_beta"));
    assert_eq!(
        res.pushout_lexicon.concepts["c_cga"].properties["sparse_table"],
        "precomputed"
    );

    // Explicitly verify universal property: unique mediating morphism u: P -> T.
    let target_map: BTreeMap<String, String> = res
        .pushout_lexicon
        .concepts
        .keys()
        .map(|k| (k.clone(), format!("T_{k}")))
        .collect();
    let h1 = SemanticMorphism {
        id: "h1".into(),
        source_id: l1.id.clone(),
        target_id: "T".into(),
        concept_map: res
            .i1
            .concept_map
            .iter()
            .map(|(k, v)| (k.clone(), target_map[v].clone()))
            .collect(),
    };
    let h2 = SemanticMorphism {
        id: "h2".into(),
        source_id: l2.id.clone(),
        target_id: "T".into(),
        concept_map: res
            .i2
            .concept_map
            .iter()
            .map(|(k, v)| (k.clone(), target_map[v].clone()))
            .collect(),
    };
    let u = factor_through_pushout(&res, &h1, &h2, "T").unwrap();
    assert_eq!(res.i1.compose(&u).unwrap().concept_map, h1.concept_map);
    assert_eq!(res.i2.compose(&u).unwrap().concept_map, h2.concept_map);

    // Invalid cocone violating h1 o f == h2 o g MUST fail factorization!
    let mut bad_h2 = h2.clone();
    bad_h2
        .concept_map
        .insert("c_horn".to_string(), "T_WRONG".to_string());
    assert!(factor_through_pushout(&res, &h1, &bad_h2, "T").is_err());

    // Adversarial conflict 1: contradictory definitions on the same concept.
    let mut bad_l1 = l0.clone();
    bad_l1.id = "bad_l1".into();
    bad_l1.concepts.get_mut("c_cga").unwrap().definition = "Euclidean R^3 only".into();
    let mut bad_l2 = l0.clone();
    bad_l2.id = "bad_l2".into();
    bad_l2.concepts.get_mut("c_cga").unwrap().definition = "Split Cl(3,3) only".into();
    let id_m = SemanticMorphism::identity(&l0);
    let conflict_def =
        compute_lexicon_pushout(&l0, &bad_l1, &id_m, &bad_l2, &id_m, "conflict-def").unwrap();
    assert!(matches!(
        conflict_def,
        PushoutOutcome::Obstruction(o)
            if o.kind == ObstructionKind::IncompatibleSemanticConstraints
                && o.conflicting_concept.as_deref() == Some("c_cga")
                && o.verified_by_checker
    ));

    // Adversarial conflict 2: contradictory edge polarity (Subsumes vs Contradicts).
    let mut edge_l1 = l0.clone();
    edge_l1.id = "edge_l1".into();
    edge_l1
        .relations
        .push(make_rel("c_cga", "c_species", RelationKind::Subsumes, 0.9));
    let mut edge_l2 = l0.clone();
    edge_l2.id = "edge_l2".into();
    edge_l2
        .relations
        .push(make_rel("c_cga", "c_species", RelationKind::Contradicts, 0.9));
    let conflict_edge =
        compute_lexicon_pushout(&l0, &edge_l1, &id_m, &edge_l2, &id_m, "conflict-edge").unwrap();
    assert!(matches!(
        conflict_edge,
        PushoutOutcome::Obstruction(o)
            if o.kind == ObstructionKind::IncompatibleSemanticConstraints && o.verified_by_checker
    ));
}

#[test]
fn betti_numbers_exactness_and_open_2_horn_discovery_cycle_effects() {
    // 1. Disconnected forest: 2 components (A->B->C and D->E), 0 cycles.
    let forest = Lexicon {
        id: "forest".into(),
        version: 1,
        concepts: [
            make_simple_concept("A", "Node A", "topo"),
            make_simple_concept("B", "Node B", "topo"),
            make_simple_concept("C", "Node C", "topo"),
            make_simple_concept("D", "Node D", "topo"),
            make_simple_concept("E", "Node E", "topo"),
        ]
        .into_iter()
        .collect(),
        relations: vec![
            make_rel("A", "B", RelationKind::TransformsTo, 0.9),
            make_rel("B", "C", RelationKind::TransformsTo, 0.9),
            make_rel("D", "E", RelationKind::DependsOn, 0.8),
        ],
        rules: vec![],
        context_tags: BTreeSet::new(),
    };
    let b_forest = compute_betti_numbers(&forest);
    assert_eq!(b_forest.beta_0, 2);
    assert_eq!(b_forest.beta_1, 0);
    let h_forest = discover_missing_links(&forest);
    assert_eq!(h_forest.total_open_2_horns, 1);
    let hyp_ac = &h_forest.hypotheses[0];
    assert_eq!((hyp_ac.source.as_str(), hyp_ac.target.as_str()), ("A", "C"));
    assert_eq!(hyp_ac.beta_1_delta, 0);
    assert_eq!(hyp_ac.topological_effect, HornTopologicalEffect::PreservesBetti1);
    let filled_forest = apply_horn_hypothesis(&forest, hyp_ac, "tester", ClaimKind::VerifiedTheorem);
    assert_eq!(compute_betti_numbers(&filled_forest).beta_1, hyp_ac.beta_1_after);

    // 2. Pure 4-cycle A->B->C->D->A: beta_0 = 1, beta_1 = 1!
    //    Filling chord A->C closes TWO triangles {A,B,C} and {A,C,D}, reducing beta_1: 1 -> 0!
    let cycle4 = Lexicon {
        id: "cycle4".into(),
        version: 1,
        concepts: [
            make_simple_concept("A", "Node A", "topo"),
            make_simple_concept("B", "Node B", "topo"),
            make_simple_concept("C", "Node C", "topo"),
            make_simple_concept("D", "Node D", "topo"),
        ]
        .into_iter()
        .collect(),
        relations: vec![
            make_rel("A", "B", RelationKind::TransformsTo, 0.9),
            make_rel("B", "C", RelationKind::TransformsTo, 0.9),
            make_rel("C", "D", RelationKind::TransformsTo, 0.9),
            make_rel("D", "A", RelationKind::TransformsTo, 0.9),
        ],
        rules: vec![],
        context_tags: BTreeSet::new(),
    };
    let b_c4 = compute_betti_numbers(&cycle4);
    assert_eq!(b_c4.beta_0, 1);
    assert_eq!(b_c4.beta_1, 1);
    assert_eq!(b_c4.triangles, 0);

    let h_c4 = discover_missing_links(&cycle4);
    assert_eq!(h_c4.total_open_2_horns, 4);
    let chord_ac = h_c4
        .hypotheses
        .iter()
        .find(|h| h.source == "A" && h.target == "C")
        .expect("must discover chord A -> C");
    assert_eq!(chord_ac.beta_1_before, 1);
    assert_eq!(chord_ac.beta_1_after, 0);
    assert_eq!(chord_ac.beta_1_delta, -1);
    assert_eq!(chord_ac.topological_effect, HornTopologicalEffect::ReducesCycle);
    let filled_c4 = apply_horn_hypothesis(&cycle4, chord_ac, "tester", ClaimKind::VerifiedTheorem);
    let b_c4_after = compute_betti_numbers(&filled_c4);
    assert_eq!(b_c4_after.beta_1, 0);
    assert_eq!(b_c4_after.triangles, 2);

    // 3. Exhaustive cross-validation on canonical Milestone-1 corpus:
    //    every single hypothesis's fast F2 delta_beta1 MUST match full recomputation!
    let canon = Lexicon::canonical_milestone1_corpus();
    let h_canon = discover_missing_links(&canon);
    assert!(h_canon.total_open_2_horns > 0);
    for hyp in &h_canon.hypotheses {
        let filled = apply_horn_hypothesis(&canon, hyp, "verifier", ClaimKind::UnverifiedConjecture);
        let recomputed = compute_betti_numbers(&filled);
        assert_eq!(
            recomputed.beta_1, hyp.beta_1_after,
            "beta_1 mismatch on hypothesis {} -> {}",
            hyp.source, hyp.target
        );
    }
}

#[test]
fn hopf_twisted_bundle_obstruction_and_witt_split_signature_diagnostics() {
    // Campaign 05: Twisted bundle has local sections on U_+ and U_-, yet NO global section!
    let twisted = diagnose_hopf_twisted_bundle(true);
    assert!(twisted.local_section_exists_u_plus);
    assert!(twisted.local_section_exists_u_minus);
    assert_eq!(twisted.monodromy, -1);
    assert_eq!(twisted.global_sections_checked, 4);
    assert!(!twisted.global_section_exists);
    assert!(matches!(
        twisted.outcome,
        DescentOutcome::Obstruction(ref o)
            if o.kind == ObstructionKind::TopologicalObstruction && o.verified_by_checker
    ));

    // Untwisted trivial bundle admits global sections.
    let trivial = diagnose_hopf_twisted_bundle(false);
    assert_eq!(trivial.monodromy, 1);
    assert!(trivial.global_section_exists);
    assert!(matches!(trivial.outcome, DescentOutcome::ConstructiveFiller(_)));

    // Campaign 06: Witt isotropic null-vector detector on Cl(4,1) & Cl(3,3).
    let w_einf = check_cga_null_vector_witt(&CgaMultivector::e_inf()).unwrap();
    assert!(w_einf.is_nonzero && w_einf.is_isotropic_null);
    assert_eq!(w_einf.witt_index, 1);
    assert!(matches!(
        w_einf.obstruction,
        Some(ref o) if o.kind == ObstructionKind::AlgebraicDegeneracy && o.verified_by_checker
    ));

    let w_pt = check_cga_null_vector_witt(&CgaMultivector::embed_point([2.0, -1.0, 0.5])).unwrap();
    assert!(w_pt.is_nonzero && w_pt.is_isotropic_null);

    let w_e1 = check_cga_null_vector_witt(&CgaMultivector::basis(E1_MASK)).unwrap();
    assert!(w_e1.is_nonzero && !w_e1.is_isotropic_null);
    assert!((w_e1.quadratic_form_value - 1.0).abs() < 1e-12);
    assert!(w_e1.obstruction.is_none());

    // Split Cl(3,3): Witt index nu = 3, hyperbolic basis pairs satisfy Q(u)=Q(w)=0, B(u,w)=1.
    let w_split = diagnose_witt_vector(3, 3, &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]).unwrap();
    assert_eq!(w_split.witt_index, 3);
    assert!(w_split.is_isotropic_null);
    assert_eq!(w_split.hyperbolic_basis_pairs.len(), 3);
    for (u, w) in &w_split.hyperbolic_basis_pairs {
        let qu: f64 = u[..3].iter().map(|x| x * x).sum::<f64>()
            - u[3..].iter().map(|x| x * x).sum::<f64>();
        let qw: f64 = w[..3].iter().map(|x| x * x).sum::<f64>()
            - w[3..].iter().map(|x| x * x).sum::<f64>();
        let buw: f64 = u[..3].iter().zip(&w[..3]).map(|(a, b)| a * b).sum::<f64>()
            - u[3..].iter().zip(&w[3..]).map(|(a, b)| a * b).sum::<f64>();
        assert!(qu.abs() < 1e-12 && qw.abs() < 1e-12);
        assert!((buw - 1.0).abs() < 1e-12);
    }
}

#[test]
fn network_coevolution_natural_transformations_zero_loss_and_heterogeneous_descent() {
    let lex = Lexicon::canonical_milestone1_corpus();

    // 1. Exact zero-loss natural transformations v2 -> v3 and v3 -> v2,
    //    with FinBij naturality commutativity AND preserved E(x)-coupling!
    let nat_23 = verify_natural_transformation(
        &lex,
        SubstrateVersion::V2CgaStructuredFiber,
        SubstrateVersion::V3EnrichedJoyalSpecies,
    )
    .unwrap();
    assert!(nat_23.is_lossless_pair);
    assert!(nat_23.forward_exact && (nat_23.forward_fidelity - 1.0).abs() < 1e-12);
    assert!(nat_23.roundtrip_exact && (nat_23.roundtrip_fidelity - 1.0).abs() < 1e-12);
    assert!(nat_23.finbij_naturality_commutes);
    assert!(nat_23.ex_coupling_preserved_after_transform);

    let nat_32 = verify_natural_transformation(
        &lex,
        SubstrateVersion::V3EnrichedJoyalSpecies,
        SubstrateVersion::V2CgaStructuredFiber,
    )
    .unwrap();
    assert!(nat_32.is_lossless_pair);
    assert!(nat_32.forward_exact && (nat_32.forward_fidelity - 1.0).abs() < 1e-12);
    assert!(nat_32.roundtrip_exact && (nat_32.roundtrip_fidelity - 1.0).abs() < 1e-12);
    assert!(nat_32.finbij_naturality_commutes);
    assert!(nat_32.ex_coupling_preserved_after_transform);

    // 2. Legacy v1 <-> v2 is honestly marked lossy (never fakes exactness).
    let nat_12 = verify_natural_transformation(
        &lex,
        SubstrateVersion::V1EuclideanScalar,
        SubstrateVersion::V2CgaStructuredFiber,
    )
    .unwrap();
    assert!(!nat_12.is_lossless_pair);
    assert!(!nat_12.forward_exact);

    // 3. Live heterogeneous Hanzo/Zoo network exchange & rolling upgrade v2 -> v3.
    let mut net = HeterogeneousNetwork::canonical_hanzo_zoo_network(&lex).unwrap();
    let ex_rcpt = net
        .exchange_knowledge("zoo-beta-v3", "zoo-alpha-v2", &lex)
        .unwrap();
    assert!(ex_rcpt.is_lossless && ex_rcpt.exact_semantic_match);
    let up_rcpt = net
        .live_upgrade_node("zoo-alpha-v2", SubstrateVersion::V3EnrichedJoyalSpecies, &lex)
        .unwrap();
    assert!(up_rcpt.is_lossless && up_rcpt.exact_semantic_match);
    assert_eq!(
        net.nodes["zoo-alpha-v2"].version,
        SubstrateVersion::V3EnrichedJoyalSpecies
    );

    // 4. Collaborative cross-version pushout edit between v2 and v3 nodes.
    let mut l1 = lex.clone();
    l1.id = "edit-v2".into();
    let (id1, c1) = make_simple_concept("c_net_v2", "Added by v2 node", "geometry");
    l1.concepts.insert(id1, c1);
    l1.relations.push(make_rel("c_cga", "c_net_v2", RelationKind::TransformsTo, 0.9));
    let mut l2 = lex.clone();
    l2.id = "edit-v3".into();
    let (id2, c2) = make_simple_concept("c_net_v3", "Added by v3 node", "combinatorics");
    l2.concepts.insert(id2, c2);
    l2.relations.push(make_rel("c_species", "c_net_v3", RelationKind::Subsumes, 0.9));
    let id_m = SemanticMorphism::identity(&lex);
    let (po_out, in_r, out_r) =
        collaborative_cross_version_pushout(&lex, &l1, &id_m, &l2, &id_m, "net-po").unwrap();
    assert!(in_r.exact_semantic_match && out_r.exact_semantic_match);
    assert!(matches!(po_out, PushoutOutcome::Pushout(r) if r.square_commutes));

    // 5. Heterogeneous 3-node (v2, v3, v2) federated sheaf descent glues with 1.0 fidelity.
    let het = assemble_heterogeneous_federated_witness(&lex).unwrap();
    match het.descent {
        DescentOutcome::ConstructiveFiller(filler) => {
            assert!(filler.unique_gluing_verified);
            assert!((filler.exact_target_fidelity.unwrap() - 1.0).abs() < 1e-12);
        }
        DescentOutcome::Obstruction(o) => panic!("unexpected obstruction: {o:?}"),
    }

    // 6. Direct envelope multi-hop round-trip v3 -> v2 -> v3 preserves exact content.
    let e3 = encode_versioned_envelope(&lex, SubstrateVersion::V3EnrichedJoyalSpecies, "n3", 1).unwrap();
    let e2 = natural_transform(&e3, SubstrateVersion::V2CgaStructuredFiber, "n2").unwrap();
    let e3b = natural_transform(&e2, SubstrateVersion::V3EnrichedJoyalSpecies, "n3b").unwrap();
    assert_eq!(e3b.lineage.len(), 2);
    assert!(equiv(&lex, &decode_versioned_envelope(&e3b)).exact_semantic_property_match);
}

#[test]
fn evolution_bench_20_generations_and_cli_surface() {
    let report = run_evolution_bench(20).unwrap();
    assert_eq!(report.generations, 20);
    assert_eq!(report.snapshots.len(), 20);
    assert!(report.total_adversarial_conflicts_tested >= 5);
    assert_eq!(
        report.total_adversarial_conflicts_blocked,
        report.total_adversarial_conflicts_tested
    );

    // Receipt integrity passes before & after JSON round-trip and fails on tampering.
    assert!(verify_evolution_receipt_integrity(&report).unwrap());
    let json_str = serde_json::to_string_pretty(&report).unwrap();
    let parsed: hanzo_gen::satori::EvolutionBenchReport = serde_json::from_str(&json_str).unwrap();
    assert!(verify_evolution_receipt_integrity(&parsed).unwrap());
    let mut tampered = parsed.clone();
    tampered.arm_summaries[0].final_retention += 0.01;
    assert!(!verify_evolution_receipt_integrity(&tampered).unwrap());

    let find_arm = |arm: ResidualArm| {
        report
            .arm_summaries
            .iter()
            .find(|s| s.arm == arm)
            .expect("arm summary present")
    };
    let arm_a = find_arm(ResidualArm::ArmA);
    let arm_d = find_arm(ResidualArm::ArmD);
    let arm_e = find_arm(ResidualArm::ArmE);
    let arm_f = find_arm(ResidualArm::ArmF);

    // Arm A suffers real semantic drift; Arm D improves over Arm A; Arm E holds 1.0 locally
    // without cross-agent FinBij equivariance; Arm F holds 1.0 everywhere across all 20 gens!
    assert!(arm_a.final_retention < 0.70, "Arm A retention too high: {}", arm_a.final_retention);
    assert_eq!(arm_a.kai_admitted_generations, 0);
    assert!(arm_d.mean_retention > arm_a.mean_retention);
    assert_eq!(arm_d.ex_coupling_verified_generations, 20);

    assert!((arm_e.final_retention - 1.0).abs() < 1e-12);
    assert!(arm_e.max_semantic_drift < 1e-12);
    assert_eq!(arm_e.ex_coupling_verified_generations, 20);
    assert_eq!(arm_e.cross_agent_exact_generations, 0);

    assert!((arm_f.final_retention - 1.0).abs() < 1e-12);
    assert!(arm_f.max_semantic_drift < 1e-12);
    assert!((arm_f.beta_0_preservation_rate - 1.0).abs() < 1e-12);
    assert!((arm_f.beta_1_preservation_rate - 1.0).abs() < 1e-12);
    assert!((arm_f.mean_horn_discovery_precision - 1.0).abs() < 1e-12);
    assert_eq!(arm_f.cross_agent_exact_generations, 20);
    assert_eq!(arm_f.ex_coupling_verified_generations, 20);
    assert_eq!(arm_f.transition_admitted_generations, 20);
    assert_eq!(arm_f.kai_admitted_generations, 20);
    assert!((arm_f.mean_network_v2_v3_fidelity.unwrap() - 1.0).abs() < 1e-12);

    // Category & network coevolution summaries all verified.
    assert!(report.category_diagnostics.pushout_square_commutes);
    assert!(report.category_diagnostics.pushout_universal_factorization_verified);
    assert!(report.category_diagnostics.pushout_conflict_obstruction_verified);
    assert!(report.network_coevolution.v2_to_v3_naturality.forward_exact);
    assert!(report.network_coevolution.v3_to_v2_naturality.forward_exact);
    assert!(report.network_coevolution.cross_version_pushout_exact);
    assert!(report.network_coevolution.live_upgrade_v2_to_v3_exact);
    assert!((report.network_coevolution.heterogeneous_3node_descent_fidelity - 1.0).abs() < 1e-12);

    // CLI smoke test for `evolve` and `bench-complexity`.
    let dir = tempfile::tempdir().unwrap();
    let evo_out = dir.path().join("evo.json");
    hanzo_gen::satori::cli::run_argv(
        &[
            "evolve".into(),
            "--generations".into(),
            "3".into(),
            "--out".into(),
            evo_out.to_str().unwrap().into(),
            "--json".into(),
        ],
        dir.path(),
    )
    .unwrap();
    assert!(evo_out.exists());

    hanzo_gen::satori::cli::run_argv(
        &[
            "bench-complexity".into(),
            "--sizes".into(),
            "16,32".into(),
            "--json".into(),
        ],
        dir.path(),
    )
    .unwrap();
}
