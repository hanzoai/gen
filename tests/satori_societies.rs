//! Integration tests for Zen 8 / Satori Epistemic Societies & Sekai Conformal
//! World-Sim (`societies.rs`), ZIP-0903 External Contributor Workflow (`contribute.rs`),
//! and Pure-Rust Streaming Weight Fingerprint Extractor (`fingerprint.rs`).

use std::collections::{BTreeMap, BTreeSet};
use std::io::Cursor;

use hanzo_gen::satori::{
    bf16_to_f32, blind_unpack_packet, build_synthetic_gguf_bytes,
    build_synthetic_safetensors_bytes, csg_complement, csg_difference, csg_intersect,
    csg_smooth_union, csg_union, encode_bootstrap_packet, f16_to_f32, fingerprint_gguf_reader,
    fingerprint_model_preset, fingerprint_safetensors_reader, fingerprint_weight_file,
    inhabit_epistemic_adapter, list_open_horns, run_contributor_workflow,
    run_satori_societies_suite, run_world_sim_suite, union_lexicons_geometric,
    verify_contribution_receipt_integrity, verify_demorgan_duality, verify_fingerprint_sha256,
    verify_societies_receipt_integrity, AgentBreed, ArtificialSociety, ClaimKind, Concept,
    ConformalBall, CsgExpr, DescentOutcome, EpistemicAdapter, EpistemicFramework, EpistemicRule,
    FrozenBaseAgent, HornStatus, Lexicon, ObstructionKind, Provenance, RelationKind,
    TypedRelation, UnpackOutcome, SATORI_SOCIETIES_SPEC_VERSION, SEKAI_WORLD_SIM_SPEC_VERSION,
    WEIGHT_FINGERPRINT_SCHEMA, ZIP0903_CONTRIBUTION_SPEC_VERSION,
};

fn make_lex(id: &str, domain: &str, names: &[&str]) -> Lexicon {
    let prov = |src: &str| Provenance {
        source_id: src.to_string(),
        author: "societies-test".to_string(),
        timestamp_utc: "2026-12-31T00:00:00Z".to_string(),
        claim_kind: ClaimKind::VerifiedTheorem,
        evidence_hash: None,
    };
    let mut concepts = BTreeMap::new();
    for &n in names {
        concepts.insert(
            n.to_string(),
            Concept {
                id: n.to_string(),
                label: n.to_string(),
                definition: format!("Concept {n} in {domain}"),
                domain: domain.to_string(),
                properties: [("domain".into(), domain.into())].into_iter().collect(),
                context_tags: [domain.into()].into_iter().collect(),
                provenance: prov(n),
                confidence: 0.94,
            },
        );
    }
    let relations: Vec<TypedRelation> = names
        .windows(2)
        .map(|w| TypedRelation {
            source: w[0].to_string(),
            target: w[1].to_string(),
            kind: RelationKind::DependsOn,
            weight: 1.0,
            context_tags: BTreeSet::new(),
            provenance: prov("rel"),
        })
        .collect();
    let mut lex = Lexicon {
        id: id.to_string(),
        version: 1,
        concepts,
        relations,
        rules: Vec::new(),
        context_tags: [domain.into()].into_iter().collect(),
    };
    lex.canonicalize();
    lex
}

#[test]
fn sekai_conformal_csg_sdf_exact_identity_and_demorgan_duality() {
    let a = ConformalBall::new("alpha", [0.4, -0.3, 0.2], 0.8);
    let b = ConformalBall::new("beta", [-0.5, 0.6, -0.1], 0.9);

    assert!((a.cga_signed_sq_distance(a.center) - (-a.radius * a.radius)).abs() < 1e-12);
    assert!((a.signed_distance(a.center) - (-a.radius)).abs() < 1e-12);
    let surface_pt = [a.center[0] + a.radius, a.center[1], a.center[2]];
    assert!(a.cga_signed_sq_distance(surface_pt).abs() < 1e-12);
    assert!(a.signed_distance(surface_pt).abs() < 1e-12);
    let outside_pt = [a.center[0] + 2.0, a.center[1], a.center[2]];
    assert!((a.signed_distance(outside_pt) - (2.0 - a.radius)).abs() < 1e-12);

    let dm = verify_demorgan_duality(&a, &b, 0.3);
    assert!(dm.all_verified, "De Morgan check failed: {dm:?}");
    assert!(dm.max_cga_quadratic_identity_err < 1e-12);
    assert!(dm.max_demorgan_union_err < 1e-12);
    assert!(dm.max_demorgan_intersect_err < 1e-12);
    assert!(dm.max_difference_identity_err < 1e-12);
    assert!(dm.smooth_union_bounds_hold);

    let expr = CsgExpr::Difference(
        Box::new(CsgExpr::SmoothUnion {
            lhs: Box::new(CsgExpr::Ball(Box::new(a.clone()))),
            rhs: Box::new(CsgExpr::Ball(Box::new(b.clone()))),
            k: 0.25,
        }),
        Box::new(CsgExpr::Intersect(
            Box::new(CsgExpr::Ball(Box::new(a.clone()))),
            Box::new(CsgExpr::Ball(Box::new(b.clone()))),
        )),
    );
    let p = [0.1, 0.2, -0.05];
    let da = a.signed_distance(p);
    let db = b.signed_distance(p);
    let expected = csg_difference(csg_smooth_union(da, db, 0.25), csg_intersect(da, db));
    assert!((expr.eval_sdf(p) - expected).abs() < 1e-12);
    assert!((csg_complement(csg_union(da, db)) - csg_intersect(-da, -db)).abs() < 1e-12);

    let lex_a = make_lex("sekai_scene_a", "algebra", &["c_a1", "c_a2", "c_a3"]);
    let lex_b = make_lex("sekai_scene_b", "topology", &["c_b1", "c_b2", "c_b3"]);
    let (merged, report) = union_lexicons_geometric(&lex_a, &lex_b, 0.2).unwrap();
    assert_eq!(merged.concepts.len(), 6);
    assert_eq!(report.union_concept_count, 6);
    assert!(report.demorgan_check.all_verified);

    let ws = run_world_sim_suite().unwrap();
    assert_eq!(ws.spec_version, SEKAI_WORLD_SIM_SPEC_VERSION);
    assert!(ws.csg_lexicon_union.demorgan_check.all_verified);
}

#[test]
fn stratified_bootstrap_packet_unlock_and_fail_closed() {
    let lex = make_lex(
        "satori_glyph_test",
        "math",
        &["cga_null", "sheaf_cover", "horn_filler", "betti_loop", "witt_iso", "hopf_bundle"],
    );
    let packet = encode_bootstrap_packet(&lex).unwrap();
    assert_eq!(packet.tiers.len(), 4);
    assert!(packet.compression_ratio > 1.0);
    assert!(packet.concepts_per_token > 0.0);

    match blind_unpack_packet(&packet, 3, None) {
        UnpackOutcome::Unlocked {
            tiers_unlocked,
            reconstructed_concepts,
            reconstructed_relations,
            exact_concept_ids_recovered,
            ..
        } => {
            assert_eq!(tiers_unlocked, 4);
            assert_eq!(reconstructed_concepts, 6);
            assert_eq!(reconstructed_relations, 5);
            let expected_ids: Vec<String> = lex.concepts.keys().cloned().collect();
            assert_eq!(exact_concept_ids_recovered, expected_ids);
        }
        other => panic!("expected Unlocked, got {other:?}"),
    }

    match blind_unpack_packet(&packet, 3, Some("0,0,0,0")) {
        UnpackOutcome::LockedAtTier {
            failed_tier: 0,
            tiers_unlocked: 0,
            ..
        } => {}
        other => panic!("expected fail-closed at tier 0, got {other:?}"),
    }

    for halt_tier in 0..=2 {
        match blind_unpack_packet(&packet, halt_tier, None) {
            UnpackOutcome::LockedAtTier { failed_tier, .. } => {
                assert_eq!(failed_tier, halt_tier + 1);
            }
            other => panic!("expected LockedAtTier for halt_tier={halt_tier}, got {other:?}"),
        }
    }

    let mut tampered = packet.clone();
    tampered.tiers[2].auth_mac_hex = "000000000000000000000000".to_string();
    match blind_unpack_packet(&tampered, 3, None) {
        UnpackOutcome::LockedAtTier { failed_tier: 2, .. } => {}
        other => panic!("expected fail-closed at tampered tier 2, got {other:?}"),
    }
}

#[test]
fn epistemic_lora_non_mutating_and_4breed_superadditive_society() {
    let base = FrozenBaseAgent::new(
        "frozen-base-test",
        ["base_a".to_string(), "base_b".to_string()].into_iter().collect(),
    );
    let pre_sha = base.state_sha256.clone();
    let fw = EpistemicFramework {
        id: "fw-custom".into(),
        name: "Custom Lens".into(),
        breed: AgentBreed::Geometer,
        axioms: ["lens_ax".into()].into_iter().collect(),
        rules: vec![EpistemicRule {
            rule_id: "R1".into(),
            premises: vec!["lens_a".into(), "lens_ax".into()],
            conclusion: "lens_derived".into(),
            requires_cross_breed: false,
        }],
        refuted_claims: BTreeMap::new(),
    };
    let adapter = EpistemicAdapter {
        adapter_id: "lora-custom".into(),
        target_framework_id: "fw-custom".into(),
        breed: AgentBreed::Geometer,
        forward_map: [
            ("base_a".into(), "lens_a".into()),
            ("derived_c".into(), "lens_derived".into()),
        ]
        .into_iter()
        .collect(),
        backward_map: [
            ("lens_a".into(), "base_a".into()),
            ("lens_derived".into(), "derived_c".into()),
        ]
        .into_iter()
        .collect(),
        preserved_invariants: vec!["gf_identity".into()],
    };
    let res = inhabit_epistemic_adapter(&base, &adapter, &fw);
    assert!(res.roundtrip_gf_exact);
    assert!(res.base_state_unmutated);
    assert!(base.verify_unmutated(&pre_sha));
    assert!(res.newly_discovered_base_theorems.contains("derived_c"));

    let society = ArtificialSociety::canonical();
    let (lora_rep, soc_rep) = society.run_self_study();
    assert!(lora_rep.all_base_states_unmutated);
    assert!(lora_rep.all_roundtrips_valid);
    assert_eq!(soc_rep.breeds_active.len(), 4);
    assert!(soc_rep.superadditive_discovery_proven);
    assert!(soc_rep.collective_theory_size > soc_rep.union_of_individuals_size);
    assert!(soc_rep
        .superadditive_emergent_theorems
        .contains(&"satori_lossless_conformal_descent".to_string()));
    assert!(soc_rep
        .superadditive_emergent_theorems
        .contains(&"verified_recursive_self_improvement_theorem".to_string()));
    assert!(soc_rep
        .recursive_self_study_meta_theorems
        .contains(&"meta_theorem_collective_epistemic_completeness".to_string()));
    assert!(soc_rep.adversarial_claim_blocked_by_obstructionist);

    let receipt = run_satori_societies_suite().unwrap();
    assert_eq!(receipt.spec_version, SATORI_SOCIETIES_SPEC_VERSION);
    assert!(verify_societies_receipt_integrity(&receipt).unwrap());
    let mut tampered = receipt.clone();
    tampered.artificial_society_report.collective_theory_size += 1;
    assert!(!verify_societies_receipt_integrity(&tampered).unwrap());
}

#[test]
fn external_contributor_zip0903_workflow_filler_and_obstruction() {
    let open = list_open_horns();
    assert!(open.len() >= 3);

    // 1. Valid contribution: claim open horn -> attach partial witness -> verify sheaf descent -> ZIP-0903 receipt.
    let ok_receipt =
        run_contributor_workflow("zoo-researcher-alice", "semantic-reconstruction-001", 1, false)
            .unwrap();
    assert_eq!(ok_receipt.spec_version, ZIP0903_CONTRIBUTION_SPEC_VERSION);
    assert_eq!(ok_receipt.zip_proposal, "ZIP-0903");
    assert_eq!(ok_receipt.final_horn_status, HornStatus::FilledVerified);
    assert_eq!(ok_receipt.lifecycle_trace.len(), 3);
    assert!(ok_receipt.overlap_restrictions_verified >= 2);
    assert!(matches!(
        ok_receipt.descent_outcome,
        DescentOutcome::ConstructiveFiller(ref f) if f.unique_gluing_verified
    ));
    assert!(verify_contribution_receipt_integrity(&ok_receipt).unwrap());

    // 2. Adversarial overlap conflict -> verified obstruction receipt (fail-closed, zero hallucination).
    let obs_receipt =
        run_contributor_workflow("zoo-adversary-bob", "semantic-reconstruction-001", 1, true)
            .unwrap();
    assert_eq!(obs_receipt.final_horn_status, HornStatus::ObstructedVerified);
    assert!(matches!(
        obs_receipt.descent_outcome,
        DescentOutcome::Obstruction(ref o)
            if o.kind == ObstructionKind::IncompatibleSemanticConstraints && o.verified_by_checker
    ));
    assert!(verify_contribution_receipt_integrity(&obs_receipt).unwrap());
}

#[test]
fn streaming_safetensors_and_gguf_fingerprint_and_presets() {
    assert!((bf16_to_f32(0x3F80) - 1.0).abs() < 1e-6);
    assert!((bf16_to_f32(0xBF80) - (-1.0)).abs() < 1e-6);
    assert!((f16_to_f32(0x3C00) - 1.0).abs() < 1e-6);
    assert!((f16_to_f32(0xC000) - (-2.0)).abs() < 1e-6);

    let dir = tempfile::tempdir().unwrap();
    let st_path = dir.path().join("zen7_fixture.safetensors");
    let st_bytes = build_synthetic_safetensors_bytes(24, 0.044, 0.015, 1.0, "int-st").unwrap();
    std::fs::write(&st_path, &st_bytes).unwrap();
    let fp_disk = fingerprint_weight_file(&st_path).unwrap();
    let mut cur = Cursor::new(st_bytes);
    let fp_mem =
        fingerprint_safetensors_reader(&mut cur, "zen7_fixture.safetensors", "zen7_fixture")
            .unwrap();
    assert_eq!(fp_disk, fp_mem);
    assert_eq!(fp_disk.schema, WEIGHT_FINGERPRINT_SCHEMA);
    assert_eq!(fp_disk.format, "safetensors");
    assert_eq!(fp_disk.total_layers, 24);
    assert_eq!(fp_disk.cga_grades.len(), 6);
    assert_eq!(fp_disk.witness_gains.len(), 9);
    assert!(verify_fingerprint_sha256(&fp_disk).unwrap());
    let st_json = serde_json::to_string(&fp_disk).unwrap();
    assert!(st_json.len() < 2048, "compact safetensors JSON {} bytes >= 2048", st_json.len());

    let val: serde_json::Value = serde_json::from_str(&st_json).unwrap();
    assert_eq!(val["schema"], WEIGHT_FINGERPRINT_SCHEMA);
    assert_eq!(val["seed"].as_array().unwrap().len(), 2);
    assert_eq!(val["cgaGrades"].as_array().unwrap().len(), 6);
    assert!(val["seed_x0"].is_f64());
    assert!(val["seed_y0"].is_f64());
    assert!(val["base_flow_angle"].is_f64());
    assert!(val["julia_mix"].is_f64());
    assert!(val["degeneracy_score"].is_f64());
    assert!(val["residual_norm"].is_f64());
    assert_eq!(val["betti"].as_array().unwrap().len(), 2);
    assert_eq!(val["witness_gains"].as_array().unwrap().len(), 9);

    let gguf_path = dir.path().join("zen7_mini_fixture.gguf");
    let gguf_bytes = build_synthetic_gguf_bytes("zenlm/zen7-mini-fixture", 16);
    std::fs::write(&gguf_path, &gguf_bytes).unwrap();
    let g_disk = fingerprint_weight_file(&gguf_path).unwrap();
    let mut g_cur = Cursor::new(gguf_bytes);
    let g_mem = fingerprint_gguf_reader(&mut g_cur, "zen7_mini_fixture.gguf", "fallback").unwrap();
    assert_eq!(g_disk, g_mem);
    assert_eq!(g_disk.format, "gguf");
    assert_eq!(g_disk.model_id, "zenlm/zen7-mini-fixture");
    assert_eq!(g_disk.total_layers, 16);
    assert!(verify_fingerprint_sha256(&g_disk).unwrap());
    assert!(serde_json::to_string(&g_disk).unwrap().len() < 2048);

    let healthy = fingerprint_model_preset("zen7-35b-a3b").unwrap();
    let collapsed = fingerprint_model_preset("zen7-35b-a3b-ple-off").unwrap();
    assert!(verify_fingerprint_sha256(&healthy).unwrap());
    assert!(verify_fingerprint_sha256(&collapsed).unwrap());
    assert!(collapsed.degeneracy_score > healthy.degeneracy_score);
    assert!(serde_json::to_string(&healthy).unwrap().len() < 2048);
}

#[test]
fn cli_society_world_sim_fingerprint_and_contribute_end_to_end() {
    let dir = tempfile::tempdir().unwrap();
    let soc_out = dir.path().join("societies_receipt.json");
    let ws_out = dir.path().join("world_sim_receipt.json");
    let fp_out = dir.path().join("fp.json");
    let contrib_out = dir.path().join("zip0903_receipt.json");

    hanzo_gen::satori::cli::run_argv(
        &["society".into(), "--out".into(), soc_out.to_string_lossy().into()],
        dir.path(),
    )
    .unwrap();
    let parsed_soc: hanzo_gen::satori::SatoriSocietiesReceipt =
        serde_json::from_str(&std::fs::read_to_string(&soc_out).unwrap()).unwrap();
    assert!(verify_societies_receipt_integrity(&parsed_soc).unwrap());

    hanzo_gen::satori::cli::run_argv(
        &["world-sim".into(), "--out".into(), ws_out.to_string_lossy().into()],
        dir.path(),
    )
    .unwrap();
    let parsed_ws: hanzo_gen::satori::WorldSimReceipt =
        serde_json::from_str(&std::fs::read_to_string(&ws_out).unwrap()).unwrap();
    assert!(parsed_ws.csg_lexicon_union.demorgan_check.all_verified);

    hanzo_gen::satori::cli::run_argv(
        &[
            "fingerprint".into(),
            "--synthetic-demo".into(),
            "--out".into(),
            fp_out.to_string_lossy().into(),
        ],
        dir.path(),
    )
    .unwrap();
    let fp_raw = std::fs::read_to_string(&fp_out).unwrap();
    assert!(fp_raw.trim().len() < 2048);
    let parsed_fp: hanzo_gen::satori::WeightFingerprintV1 = serde_json::from_str(&fp_raw).unwrap();
    assert!(verify_fingerprint_sha256(&parsed_fp).unwrap());

    hanzo_gen::satori::cli::run_argv(
        &[
            "contribute".into(),
            "--contributor".into(),
            "zoo-node-ext-01".into(),
            "--horn".into(),
            "semantic-reconstruction-001".into(),
            "--patch".into(),
            "2".into(),
            "--out".into(),
            contrib_out.to_string_lossy().into(),
        ],
        dir.path(),
    )
    .unwrap();
    let parsed_contrib: hanzo_gen::satori::Zip0903ContributionReceipt =
        serde_json::from_str(&std::fs::read_to_string(&contrib_out).unwrap()).unwrap();
    assert!(verify_contribution_receipt_integrity(&parsed_contrib).unwrap());
    assert_eq!(parsed_contrib.final_horn_status, HornStatus::FilledVerified);
}
