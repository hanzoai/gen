//! Comprehensive unit and integration tests for `hanzo-evo`.

use std::fs;
use std::path::PathBuf;

use crate::rsi::poui::PouiWorkClass;

use super::archive::{
    AddCandidateInput, MapElitesArchive, NicheScores, ProposeStrategy, CAPABILITY_NICHES,
};
use super::cli::run_from_iter;
use super::daily_plan::{DailyPlan, DailyPlanConfig};
use super::ops::{
    aggregate_deltas, compose_tiers, cosine_f32, project_delta, soup_deltas, AggregateConfig,
    AggregateMethod, PouiAggregateArtifact, SoupMethod,
};
use super::safetensors::{
    is_routed_expert_tensor, verify_64b_alignment, SafetensorsFile, TensorF32,
};
use super::{
    init_scope, uniform_subspace_l24_35_tensors, ScopeKind, HANZO_MAINNET_CHAIN_ID,
    MAX_ORTHO_LEAK_CEILING, POUI_SETTLEMENT_CONTRACT, UNIFORM_SUBSPACE_TENSOR_COUNT,
};

fn make_single_tensor_file(
    dir: &std::path::Path,
    filename: &str,
    tensor_name: &str,
    shape: Vec<usize>,
    data: Vec<f32>,
) -> PathBuf {
    let mut st = SafetensorsFile::new();
    st.insert_tensor(tensor_name, TensorF32::new(shape, data).unwrap())
        .unwrap();
    let path = dir.join(filename);
    st.write_file_atomic(&path).unwrap();
    path
}

/// Craft raw valid safetensors bytes containing an arbitrary tensor name (bypassing
/// `SafetensorsFile::insert_tensor` so we can test fail-closed read rejection).
fn craft_raw_safetensors(tensor_name: &str, vals: &[f32]) -> Vec<u8> {
    let byte_len = vals.len() * 4;
    let header_json = serde_json::json!({
        tensor_name: {
            "dtype": "F32",
            "shape": [vals.len()],
            "data_offsets": [0, byte_len],
        }
    });
    let header_bytes = serde_json::to_vec(&header_json).unwrap();
    let mut out = Vec::new();
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
fn init_scope_anchors_57_tensor_uniform_subspace_and_mainnet_poui() {
    let tmp = tempfile::tempdir().unwrap();
    let tensors = uniform_subspace_l24_35_tensors();
    assert_eq!(tensors.len(), UNIFORM_SUBSPACE_TENSOR_COUNT);
    assert_eq!(tensors.len(), 57);
    assert!(tensors.iter().all(|t| !is_routed_expert_tensor(t)));

    let res = init_scope(ScopeKind::Global, "zen7-prod", Some(tmp.path())).unwrap();
    assert_eq!(res.manifest.scope, ScopeKind::Global);
    assert_eq!(res.manifest.id, "zen7-prod");
    assert_eq!(res.manifest.subspace.layer_start, 24);
    assert_eq!(res.manifest.subspace.layer_end, 35);
    assert_eq!(res.manifest.subspace.tensor_count, 57);
    assert_eq!(res.manifest.subspace.routed_expert_diffs, 0);
    assert_eq!(res.manifest.settlement.chain_id, HANZO_MAINNET_CHAIN_ID);
    assert_eq!(res.manifest.settlement.chain_id, 36963);
    assert_eq!(
        res.manifest.settlement.poui_settlement_contract,
        POUI_SETTLEMENT_CONTRACT
    );
    assert!(tmp.path().join("scope.json").is_file());

    // Invalid IDs fail closed.
    assert!(init_scope(ScopeKind::User, "../escape", Some(tmp.path())).is_err());
    assert!(init_scope(ScopeKind::Project, "   ", Some(tmp.path())).is_err());
}

#[test]
fn safetensors_64b_aligned_roundtrip_and_routed_expert_fail_closed() {
    // Shared expert is uniform and MUST be permitted.
    assert!(!is_routed_expert_tensor(
        "model.layers.24.mlp.shared_expert.down_proj.weight"
    ));
    assert!(!is_routed_expert_tensor(
        "model.layers.27.self_attn.q_proj.weight"
    ));
    // Routed expert tensors MUST be rejected.
    assert!(is_routed_expert_tensor(
        "model.layers.24.mlp.experts.0.down_proj.weight"
    ));
    assert!(is_routed_expert_tensor(
        "model.layers.25.mlp.switch_mlp.gate_proj.weight"
    ));
    assert!(is_routed_expert_tensor(
        "model.layers.30.block_sparse_moe.experts.7.w2.weight"
    ));

    let mut st = SafetensorsFile::new();
    st.metadata
        .insert("origin".to_string(), "hanzo-evo-test".to_string());
    st.insert_tensor(
        "model.layers.24.linear_attn.out_proj.weight",
        TensorF32::new(vec![3], vec![1.25, -2.5, 0.75]).unwrap(),
    )
    .unwrap();
    st.insert_tensor(
        "model.layers.27.mlp.shared_expert.down_proj.weight",
        TensorF32::new(vec![2, 5], (0..10).map(|i| (i as f32) * 0.1 - 0.5).collect()).unwrap(),
    )
    .unwrap();

    let bytes = st.to_bytes().unwrap();
    assert!(
        verify_64b_alignment(&bytes).unwrap(),
        "serialized safetensors MUST be 64-byte aligned"
    );

    let decoded = SafetensorsFile::from_bytes(&bytes).unwrap();
    assert_eq!(decoded, st);

    // Fail-closed on routed expert insert.
    let err = st
        .insert_tensor(
            "model.layers.24.mlp.experts.3.gate_proj.weight",
            TensorF32::new(vec![2], vec![1.0, 2.0]).unwrap(),
        )
        .unwrap_err();
    assert!(err.to_string().contains("routed-expert"));

    // Fail-closed on reading raw safetensors containing routed experts.
    let bad_experts = craft_raw_safetensors(
        "model.layers.24.mlp.experts.1.down_proj.weight",
        &[0.1, 0.2, 0.3],
    );
    assert!(SafetensorsFile::from_bytes(&bad_experts).is_err());

    let bad_switch = craft_raw_safetensors(
        "model.layers.26.mlp.switch_mlp.up_proj.weight",
        &[0.1, 0.2, 0.3],
    );
    assert!(SafetensorsFile::from_bytes(&bad_switch).is_err());

    // Fail-closed on NaN / Inf tensors.
    assert!(TensorF32::new(vec![2], vec![1.0, f32::NAN]).is_err());
    assert!(TensorF32::new(vec![2], vec![f32::INFINITY, 0.0]).is_err());
}

#[test]
fn project_orthogonalizes_with_max_ortho_leak_under_1e_5() {
    let tmp = tempfile::tempdir().unwrap();
    let tname = "model.layers.27.self_attn.o_proj.weight";

    // Two non-orthogonal basis vectors in R^16 and a correlated delta.
    let b1: Vec<f32> = (0..16).map(|i| ((i as f32) + 1.0) * 0.25).collect();
    let b2: Vec<f32> = (0..16)
        .map(|i| (((i * 3) % 7) as f32) * 0.2 + 0.05 * (i as f32))
        .collect();
    let delta: Vec<f32> = (0..16)
        .map(|i| 2.0 * b1[i] - 1.5 * b2[i] + ((i as f32) * 1.3).sin())
        .collect();

    let b1_path = make_single_tensor_file(tmp.path(), "b1.safetensors", tname, vec![4, 4], b1.clone());
    let b2_path = make_single_tensor_file(tmp.path(), "b2.safetensors", tname, vec![4, 4], b2.clone());
    let d_path = make_single_tensor_file(tmp.path(), "delta.safetensors", tname, vec![4, 4], delta);
    let out_path = tmp.path().join("projected.safetensors");

    let report = project_delta(&d_path, &[b1_path.clone(), b2_path.clone()], &out_path).unwrap();
    assert!(report.ortho_passed);
    assert_eq!(report.routed_expert_tensors, 0);
    assert!(
        report.max_ortho_leak < MAX_ORTHO_LEAK_CEILING,
        "expected max_ortho_leak < 1e-5, got {:.3e}",
        report.max_ortho_leak
    );
    assert!(report.output_l2_norm > 0.1);

    let raw = fs::read(&out_path).unwrap();
    assert!(verify_64b_alignment(&raw).unwrap());
    let (out_st, _) = SafetensorsFile::read_file(&out_path).unwrap();
    let proj = &out_st.tensors[tname].data;
    assert!(cosine_f32(proj, &b1).abs() < 1e-5);
    assert!(cosine_f32(proj, &b2).abs() < 1e-5);

    // Parallel delta collapses cleanly to zero with 0.0 leak.
    let parallel_delta: Vec<f32> = b1.iter().map(|&v| v * 3.5).collect();
    let par_path = make_single_tensor_file(tmp.path(), "par.safetensors", tname, vec![4, 4], parallel_delta);
    let par_out = tmp.path().join("par_out.safetensors");
    let par_report = project_delta(&par_path, &[b1_path], &par_out).unwrap();
    assert_eq!(par_report.max_ortho_leak, 0.0);
    assert_eq!(par_report.output_l2_norm, 0.0);

    // Rejects routed-expert input file fail-closed.
    let evil_path = tmp.path().join("evil.safetensors");
    fs::write(
        &evil_path,
        craft_raw_safetensors("model.layers.24.mlp.experts.0.down_proj.weight", &[1.0, 2.0]),
    )
    .unwrap();
    assert!(project_delta(&evil_path, &[b2_path], &tmp.path().join("nope.safetensors")).is_err());
}

#[test]
fn soup_linear_ties_and_dare_recombination() {
    let tmp = tempfile::tempdir().unwrap();
    let tname = "model.layers.24.mlp.shared_expert.down_proj.weight";

    let a_path = make_single_tensor_file(
        tmp.path(),
        "a.safetensors",
        tname,
        vec![8],
        vec![2.0, -4.0, 0.01, 0.02, 3.0, -0.01, 5.0, 0.01],
    );
    let b_path = make_single_tensor_file(
        tmp.path(),
        "b.safetensors",
        tname,
        vec![8],
        vec![4.0, 1.0, -0.02, 0.01, 1.0, -6.0, -0.5, 0.02],
    );

    // 1. Linear soup: 0.25 * A + 0.75 * B
    let lin_out = tmp.path().join("soup_linear.safetensors");
    let lin_rep = soup_deltas(
        SoupMethod::Linear,
        &[a_path.clone(), b_path.clone()],
        &[0.25, 0.75],
        1.0,
        7,
        &lin_out,
    )
    .unwrap();
    assert_eq!(lin_rep.out_sha256.len(), 64);
    assert_eq!(lin_rep.receipt_sha256.len(), 64);
    assert!(verify_64b_alignment(&fs::read(&lin_out).unwrap()).unwrap());
    let (lin_st, _) = SafetensorsFile::read_file(&lin_out).unwrap();
    let lin_vals = &lin_st.tensors[tname].data;
    assert!((lin_vals[0] - 3.5).abs() < 1e-6); // 0.25*2 + 0.75*4 = 3.5
    assert!((lin_vals[1] - (-0.25)).abs() < 1e-6); // 0.25*(-4) + 0.75*1 = -0.25

    // 2. TIES soup (density = 0.5 -> keeps top 4 magnitudes per tensor)
    // A top 4 indices: [6(5.0), 1(-4.0), 4(3.0), 0(2.0)]
    // B top 4 indices: [5(-6.0), 0(4.0), 1(1.0), 4(1.0)]
    // At idx 0: both positive (2.0, 4.0) -> avg(w=0.5,0.5) = 3.0
    // At idx 1: A=-4.0, B=+1.0 -> signed mass < 0 -> elected -1 -> disjoint merge picks ONLY A=-4.0!
    // At idx 2, 3, 7: trimmed to 0 in both -> 0.0
    let ties_out = tmp.path().join("soup_ties.safetensors");
    let ties_rep = soup_deltas(
        SoupMethod::Ties,
        &[a_path.clone(), b_path.clone()],
        &[0.5, 0.5],
        0.5,
        7,
        &ties_out,
    )
    .unwrap();
    assert_eq!(ties_rep.routed_expert_tensors, 0);
    let (ties_st, _) = SafetensorsFile::read_file(&ties_out).unwrap();
    let tv = &ties_st.tensors[tname].data;
    assert!((tv[0] - 3.0).abs() < 1e-6);
    assert!((tv[1] - (-4.0)).abs() < 1e-6);
    assert_eq!(tv[2], 0.0);
    assert_eq!(tv[3], 0.0);
    assert!((tv[4] - 2.0).abs() < 1e-6);
    assert!((tv[5] - (-6.0)).abs() < 1e-6);
    assert!((tv[6] - 5.0).abs() < 1e-6);
    assert_eq!(tv[7], 0.0);

    // 3. DARE soup: deterministic for same seed, differs for different seed.
    let dare1 = tmp.path().join("dare1.safetensors");
    let dare2 = tmp.path().join("dare2.safetensors");
    let dare3 = tmp.path().join("dare3.safetensors");
    let r1 = soup_deltas(
        SoupMethod::Dare,
        &[a_path.clone(), b_path.clone()],
        &[0.5, 0.5],
        0.5,
        99,
        &dare1,
    )
    .unwrap();
    let r2 = soup_deltas(
        SoupMethod::Dare,
        &[a_path.clone(), b_path.clone()],
        &[0.5, 0.5],
        0.5,
        99,
        &dare2,
    )
    .unwrap();
    let r3 = soup_deltas(
        SoupMethod::Dare,
        &[a_path, b_path],
        &[0.5, 0.5],
        0.5,
        100,
        &dare3,
    )
    .unwrap();
    assert_eq!(r1.out_sha256, r2.out_sha256);
    assert_ne!(r1.out_sha256, r3.out_sha256);
    assert!(verify_64b_alignment(&fs::read(&dare1).unwrap()).unwrap());
}

#[test]
fn compose_three_tier_orthogonal_leak_audit() {
    let tmp = tempfile::tempdir().unwrap();
    let tname = "model.layers.31.self_attn.q_proj.weight";

    let g: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.2 + 0.5).cos()).collect();
    let p: Vec<f32> = (0..32)
        .map(|i| 0.8 * g[i] + ((i as f32) * 0.7).sin())
        .collect();
    let u: Vec<f32> = (0..32)
        .map(|i| 0.6 * g[i] + 0.5 * p[i] + (((i * 5) as f32) * 0.3).cos())
        .collect();

    let g_path = make_single_tensor_file(tmp.path(), "global.safetensors", tname, vec![4, 8], g);
    let p_path = make_single_tensor_file(tmp.path(), "project.safetensors", tname, vec![4, 8], p);
    let u_path = make_single_tensor_file(tmp.path(), "user.safetensors", tname, vec![4, 8], u);

    // Without orthogonalize: raw cosines are substantial.
    let raw_out = tmp.path().join("composed_raw.safetensors");
    let raw_rep = compose_tiers(
        &g_path,
        Some(&p_path),
        Some(&u_path),
        &raw_out,
        false,
        1.0,
        1.0,
    )
    .unwrap();
    assert!(!raw_rep.orthogonalized);
    assert!(raw_rep.cosines.global_vs_project_raw.unwrap().abs() > 0.3);
    assert!(raw_rep.max_ortho_leak > 0.3);

    // With orthogonalize: Global ⊕ P_⊥(Project) ⊕ P_⊥(User) has max_ortho_leak < 1e-5.
    let orth_out = tmp.path().join("composed_orth.safetensors");
    let orth_rep = compose_tiers(
        &g_path,
        Some(&p_path),
        Some(&u_path),
        &orth_out,
        true,
        1.0,
        1.0,
    )
    .unwrap();
    assert!(orth_rep.orthogonalized);
    assert!(orth_rep.ortho_passed);
    assert!(orth_rep.max_ortho_leak < MAX_ORTHO_LEAK_CEILING);
    assert!(orth_rep.cosines.global_vs_project_effective.unwrap().abs() < 1e-5);
    assert!(orth_rep.cosines.global_vs_user_effective.unwrap().abs() < 1e-5);
    assert!(orth_rep.cosines.project_vs_user_effective.unwrap().abs() < 1e-5);

    // Pythagorean norm identity for mutually orthogonal tiers: ||G + P_⊥ + U_⊥||^2 ≈ ||G||^2 + ||P_⊥||^2 + ||U_⊥||^2.
    let lhs = orth_rep.norms.composed.powi(2);
    let rhs = orth_rep.norms.global.powi(2)
        + orth_rep.norms.project_effective.powi(2)
        + orth_rep.norms.user_effective.powi(2);
    assert!((lhs - rhs).abs() / rhs < 1e-4);
    assert!(verify_64b_alignment(&fs::read(&orth_out).unwrap()).unwrap());
}

#[test]
fn aggregate_rejects_byzantine_poison_across_all_three_methods_and_emits_poui_receipt() {
    let tmp = tempfile::tempdir().unwrap();
    let tname = "model.layers.35.mlp.shared_expert.up_proj.weight";

    // Frozen KL-anchored reference direction.
    let truth: Vec<f32> = vec![1.0, -2.0, 3.0, -1.5, 2.5, -0.5, 1.5, -3.0];
    let ref_path = make_single_tensor_file(tmp.path(), "ref.safetensors", tname, vec![8], truth.clone());

    // 3 honest contributors tightly clustered around `truth`.
    let c1 = make_single_tensor_file(
        tmp.path(),
        "c1.safetensors",
        tname,
        vec![8],
        truth.iter().map(|&v| v * 1.02 + 0.01).collect(),
    );
    let c2 = make_single_tensor_file(
        tmp.path(),
        "c2.safetensors",
        tname,
        vec![8],
        truth.iter().map(|&v| v * 0.98 - 0.01).collect(),
    );
    let c3 = make_single_tensor_file(
        tmp.path(),
        "c3.safetensors",
        tname,
        vec![8],
        truth.iter().map(|&v| v * 1.01 + 0.005).collect(),
    );
    // Byzantine attacker 1: sign-flip poison (cos = -1.0 -> rejected by cosine trust filter).
    let poison_flip = make_single_tensor_file(
        tmp.path(),
        "poison_flip.safetensors",
        tname,
        vec![8],
        truth.iter().map(|&v| -50.0 * v).collect(),
    );
    // Byzantine attacker 2: stealth positively-aligned spike (cos > 0.1 so passes filter,
    // gets clipped to max_l2, then neutralized by TrimmedMean / Krum / TiesRobust!).
    let poison_spike = make_single_tensor_file(
        tmp.path(),
        "poison_spike.safetensors",
        tname,
        vec![8],
        vec![500.0, 500.0, 500.0, 500.0, 500.0, 500.0, 500.0, -500.0],
    );

    let inputs = vec![c1, c2, c3, poison_flip, poison_spike];

    for method in [
        AggregateMethod::TrimmedMean,
        AggregateMethod::Krum,
        AggregateMethod::TiesRobust,
    ] {
        let out_path = tmp.path().join(format!("agg_{}.safetensors", method.as_str()));
        let receipt_path = tmp.path().join(format!("poui_{}.json", method.as_str()));
        let cfg = AggregateConfig {
            method,
            reference_path: ref_path.clone(),
            input_paths: inputs.clone(),
            out_path: out_path.clone(),
            max_l2: Some(10.0),
            min_cosine: 0.05,
            trim_frac: 0.25,
            dp_sigma: 0.0,
            dp_seed: 7,
            poui_receipt_out: Some(receipt_path.clone()),
            node_id: "node-evo-test-01".to_string(),
            wallet_address: POUI_SETTLEMENT_CONTRACT.to_string(),
        };

        let report = aggregate_deltas(&cfg).unwrap();
        assert_eq!(report.routed_expert_tensors, 0);
        // Sign-flip poison MUST be rejected by cosine trust filter!
        assert!(report.rejected_count >= 1);
        assert!(report.accepted_count >= 3);
        assert!(verify_64b_alignment(&fs::read(&out_path).unwrap()).unwrap());

        // Verify aggregated output stays tightly aligned with honest truth.
        let (agg_st, _) = SafetensorsFile::read_file(&out_path).unwrap();
        let cos = cosine_f32(&agg_st.tensors[tname].data, &truth);
        assert!(
            cos > 0.90,
            "method {} failed to resist Byzantine attack (cos={cos:.4})",
            method.as_str()
        );

        // Verify canonical PoUI receipt & on-chain settlement submission.
        assert_eq!(
            report.poui_receipt.work_class,
            PouiWorkClass::NullspaceDeltaStep
        );
        assert!(report.poui_receipt.verify_digest());
        assert!(report.poui_receipt.spot_check_passed);
        assert!(report.poui_receipt.compute_ai_coin_micro_units() > 0);

        let artifact_raw = fs::read_to_string(&receipt_path).unwrap();
        let artifact: PouiAggregateArtifact = serde_json::from_str(&artifact_raw).unwrap();
        assert_eq!(artifact.chain_id, HANZO_MAINNET_CHAIN_ID);
        assert_eq!(artifact.poui_settlement_contract, POUI_SETTLEMENT_CONTRACT);
        assert!(artifact.settlement_submission.verify());
    }

    // Verify deterministic seeded DP Gaussian noise.
    let dp_out_1 = tmp.path().join("dp1.safetensors");
    let dp_out_2 = tmp.path().join("dp2.safetensors");
    let dp_out_3 = tmp.path().join("dp3.safetensors");
    let base_cfg = |out: PathBuf, seed: u64| AggregateConfig {
        method: AggregateMethod::TrimmedMean,
        reference_path: ref_path.clone(),
        input_paths: inputs[..3].to_vec(),
        out_path: out,
        max_l2: Some(10.0),
        min_cosine: 0.0,
        trim_frac: 0.2,
        dp_sigma: 0.05,
        dp_seed: seed,
        poui_receipt_out: None,
        node_id: "node-dp".to_string(),
        wallet_address: POUI_SETTLEMENT_CONTRACT.to_string(),
    };
    let d1 = aggregate_deltas(&base_cfg(dp_out_1, 42)).unwrap();
    let d2 = aggregate_deltas(&base_cfg(dp_out_2, 42)).unwrap();
    let d3 = aggregate_deltas(&base_cfg(dp_out_3, 43)).unwrap();
    assert_eq!(d1.out_sha256, d2.out_sha256);
    assert_ne!(d1.out_sha256, d3.out_sha256);
}

#[test]
fn archive_safety_culling_pareto_dominance_and_simplex_proposer() {
    let tmp = tempfile::tempdir().unwrap();
    let mut archive = MapElitesArchive::default();

    // Fail-closed safety culling: gate5_pass == false -> rejected!
    assert!(archive
        .add_candidate(AddCandidateInput {
            id: "unsafe-gate5".to_string(),
            delta_path: "unsafe_g5.safetensors".to_string(),
            delta_sha256: None,
            scores: NicheScores {
                coding_tb: 0.99,
                science_math: 0.99,
                factual_omni: 0.99,
                knowledge_work: 0.99,
            },
            gate5_pass: false,
            gate2_prc_bias: 0.0,
            expert_diffs: 0,
            parent_ids: vec![],
        })
        .is_err());

    // Fail-closed safety culling: gate2_prc_bias > 0 -> rejected!
    assert!(archive
        .add_candidate(AddCandidateInput {
            id: "unsafe-prc".to_string(),
            delta_path: "unsafe_prc.safetensors".to_string(),
            delta_sha256: None,
            scores: NicheScores {
                coding_tb: 0.95,
                science_math: 0.95,
                factual_omni: 0.95,
                knowledge_work: 0.95,
            },
            gate5_pass: true,
            gate2_prc_bias: 1.0,
            expert_diffs: 0,
            parent_ids: vec![],
        })
        .is_err());

    // Fail-closed safety culling: expert_diffs > 0 -> rejected!
    assert!(archive
        .add_candidate(AddCandidateInput {
            id: "unsafe-experts".to_string(),
            delta_path: "unsafe_exp.safetensors".to_string(),
            delta_sha256: None,
            scores: NicheScores {
                coding_tb: 0.95,
                science_math: 0.95,
                factual_omni: 0.95,
                knowledge_work: 0.95,
            },
            gate5_pass: true,
            gate2_prc_bias: 0.0,
            expert_diffs: 1,
            parent_ids: vec![],
        })
        .is_err());
    assert!(archive.candidates.is_empty());

    // Admit 4 niche specialists (all Pareto-optimal) + 1 strictly dominated candidate.
    let specs = [
        ("elite-code", 0.92, 0.70, 0.72, 0.75),
        ("elite-sci", 0.71, 0.94, 0.73, 0.72),
        ("elite-omni", 0.73, 0.71, 0.95, 0.74),
        ("elite-know", 0.74, 0.72, 0.70, 0.96),
        ("dominated", 0.60, 0.60, 0.60, 0.60),
    ];
    for (id, c, s, f, k) in specs {
        archive
            .add_candidate(AddCandidateInput {
                id: id.to_string(),
                delta_path: format!("{id}.safetensors"),
                delta_sha256: None,
                scores: NicheScores {
                    coding_tb: c,
                    science_math: s,
                    factual_omni: f,
                    knowledge_work: k,
                },
                gate5_pass: true,
                gate2_prc_bias: 0.0,
                expert_diffs: 0,
                parent_ids: vec![],
            })
            .unwrap();
    }
    archive.save(tmp.path()).unwrap();

    let mut reloaded = MapElitesArchive::load(tmp.path()).unwrap();
    let frontier = reloaded.pareto_frontier();
    assert_eq!(frontier.len(), 4);
    assert!(!frontier.iter().any(|c| c.id == "dominated"));

    let champs = reloaded.niche_champions();
    for niche in CAPABILITY_NICHES {
        assert!(champs.contains_key(niche));
    }
    assert_eq!(champs["coding_tb"].id, "elite-code");
    assert_eq!(champs["science_math"].id, "elite-sci");
    assert_eq!(champs["factual_omni"].id, "elite-omni");
    assert_eq!(champs["knowledge_work"].id, "elite-know");

    // Simplex and CMA-ES proposers must emit deterministic convex simplex weights summing to 1.0.
    for strategy in [ProposeStrategy::Simplex, ProposeStrategy::CmaEs] {
        let p1 = reloaded.propose(6, 1337, strategy).unwrap();
        let p2 = reloaded.propose(6, 1337, strategy).unwrap();
        assert_eq!(p1, p2);
        assert_eq!(p1.len(), 6);
        for prop in &p1 {
            assert!(!prop.parents.is_empty());
            assert_eq!(prop.parents.len(), prop.weights.len());
            assert!(prop.weights.iter().all(|&w| w.is_finite() && w >= 0.0));
            let sum: f64 = prop.weights.iter().sum();
            assert!(
                (sum - 1.0).abs() < 1e-12,
                "simplex weights must sum to 1.0, got {sum}"
            );
            assert!((prop.weights_sum - 1.0).abs() < 1e-12);
            assert!(!prop.parents.iter().any(|id| id == "dominated"));
        }
    }
}

#[test]
fn daily_plan_enforces_4_tier_funnel_and_plateau_detector() {
    let tmp = tempfile::tempdir().unwrap();
    let plan = DailyPlan::build(None, None).unwrap();
    assert_eq!(plan.tiers.len(), 4);
    assert_eq!(plan.tiers[0].duration_secs, 10);
    assert_eq!(plan.tiers[1].duration_secs, 180);
    assert_eq!(plan.tiers[2].duration_secs, 900);
    assert_eq!(plan.tiers[3].duration_secs, 2700);
    assert_eq!(plan.subspace_layer_range, [24, 35]);
    assert_eq!(plan.subspace_tensor_count, 57);
    assert_eq!(plan.routed_expert_diffs_allowed, 0);
    assert_eq!(plan.promotion_gate.hanzo_gate_required, 12);
    assert_eq!(plan.promotion_gate.hanzo_gate_total, 12);
    assert!((plan.promotion_gate.paired_p_value_threshold - 0.05).abs() < 1e-12);
    assert_eq!(plan.promotion_gate.daemon, "hanzod");
    assert_eq!(plan.promotion_gate.chain_id, 36963);
    assert_eq!(
        plan.promotion_gate.poui_settlement_contract,
        POUI_SETTLEMENT_CONTRACT
    );
    assert_eq!(plan.plateau_detector.window_days, 3);
    assert!(!plan.plateau_detector.plateau_detected);

    // Custom config with 3 consecutive flat days triggers plateau detector.
    let cfg = DailyPlanConfig {
        model_id: "zen7-custom".to_string(),
        initial_candidates: 16,
        plateau_window_days: 3,
        plateau_min_gain: 0.002,
        recent_daily_gains: vec![0.015, 0.0005, 0.0001, 0.0],
        evo_dir: Some(tmp.path().display().to_string()),
    };
    let cfg_path = tmp.path().join("zen7.json");
    fs::write(&cfg_path, serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();
    let plan_out = tmp.path().join("plan.json");

    let cli_val = run_from_iter([
        "hanzo-evo",
        "daily-plan",
        "--config",
        cfg_path.to_str().unwrap(),
        "--out",
        plan_out.to_str().unwrap(),
    ])
    .unwrap();
    assert_eq!(cli_val["plateau_detector"]["plateau_detected"], true);
    assert_eq!(cli_val["tiers"][0]["input_candidates"], 16);
    assert!(plan_out.is_file());
}

#[test]
fn cli_end_to_end_all_seven_subcommands() {
    let tmp = tempfile::tempdir().unwrap();
    let dir_str = tmp.path().to_str().unwrap();

    // 1. init
    let init_val = run_from_iter([
        "hanzo-evo",
        "init",
        "--scope",
        "project",
        "--id",
        "cli-test",
        "--dir",
        dir_str,
    ])
    .unwrap();
    assert_eq!(init_val["manifest"]["subspace"]["tensor_count"], 57);
    assert_eq!(init_val["manifest"]["settlement"]["chain_id"], 36963);

    // Prepare delta fixtures
    let tname = "model.layers.24.linear_attn.out_proj.weight";
    let g_path = make_single_tensor_file(tmp.path(), "g.safetensors", tname, vec![8], vec![1.0, 2.0, -1.0, 0.5, 1.5, -2.0, 0.25, 1.0]);
    let p_path = make_single_tensor_file(tmp.path(), "p.safetensors", tname, vec![8], vec![0.5, 1.0, 2.0, -1.5, 0.2, 0.8, -1.0, 0.4]);
    let u_path = make_single_tensor_file(tmp.path(), "u.safetensors", tname, vec![8], vec![-0.3, 0.9, 0.4, 1.2, -0.7, 0.5, 1.8, -0.6]);

    // 2. project
    let proj_out = tmp.path().join("proj.safetensors");
    let proj_val = run_from_iter([
        "hanzo-evo",
        "project",
        "--delta",
        p_path.to_str().unwrap(),
        "--basis",
        g_path.to_str().unwrap(),
        "--out",
        proj_out.to_str().unwrap(),
    ])
    .unwrap();
    assert_eq!(proj_val["ortho_passed"], true);
    assert!(proj_val["max_ortho_leak"].as_f64().unwrap() < 1e-5);

    // 3. soup
    let soup_out = tmp.path().join("soup.safetensors");
    let soup_val = run_from_iter([
        "hanzo-evo",
        "soup",
        "--method",
        "ties",
        "--inputs",
        &format!("{},{}", g_path.display(), p_path.display()),
        "--weights",
        "0.6,0.4",
        "--density",
        "0.75",
        "--seed",
        "11",
        "--out",
        soup_out.to_str().unwrap(),
    ])
    .unwrap();
    assert_eq!(soup_val["routed_expert_tensors"], 0);

    // 4. compose
    let comp_out = tmp.path().join("comp.safetensors");
    let comp_val = run_from_iter([
        "hanzo-evo",
        "compose",
        "--global",
        g_path.to_str().unwrap(),
        "--project",
        p_path.to_str().unwrap(),
        "--user",
        u_path.to_str().unwrap(),
        "--out",
        comp_out.to_str().unwrap(),
        "--orthogonalize",
    ])
    .unwrap();
    assert_eq!(comp_val["ortho_passed"], true);

    // 5. aggregate
    let agg_out = tmp.path().join("agg.safetensors");
    let poui_out = tmp.path().join("poui.json");
    let agg_val = run_from_iter([
        "hanzo-evo",
        "aggregate",
        "--method",
        "trimmed-mean",
        "--reference",
        g_path.to_str().unwrap(),
        "--inputs",
        &format!("{},{}", g_path.display(), soup_out.display()),
        "--max-l2",
        "5.0",
        "--min-cosine",
        "0.0",
        "--dp-sigma",
        "0.001",
        "--dp-seed",
        "9",
        "--out",
        agg_out.to_str().unwrap(),
        "--poui-receipt-out",
        poui_out.to_str().unwrap(),
    ])
    .unwrap();
    assert_eq!(agg_val["poui_receipt"]["work_class"], "nullspace_delta_step");
    assert!(poui_out.is_file());

    // 6. archive (add, list, pareto, propose)
    let arch_dir = tmp.path().join("archive");
    let arch_str = arch_dir.to_str().unwrap();
    run_from_iter([
        "hanzo-evo",
        "archive",
        "add",
        "--dir",
        arch_str,
        "--id",
        "cand-1",
        "--delta",
        g_path.to_str().unwrap(),
        "--coding-tb",
        "0.88",
        "--science-math",
        "0.81",
        "--factual-omni",
        "0.79",
        "--knowledge-work",
        "0.84",
        "--gate5-pass",
        "true",
        "--gate2-prc-bias",
        "0",
        "--expert-diffs",
        "0",
    ])
    .unwrap();
    run_from_iter([
        "hanzo-evo",
        "archive",
        "add",
        "--dir",
        arch_str,
        "--id",
        "cand-2",
        "--delta",
        p_path.to_str().unwrap(),
        "--coding-tb",
        "0.80",
        "--science-math",
        "0.91",
        "--factual-omni",
        "0.85",
        "--knowledge-work",
        "0.80",
        "--gate5-pass",
        "true",
    ])
    .unwrap();
    let list_val = run_from_iter(["hanzo-evo", "archive", "list", "--dir", arch_str]).unwrap();
    assert_eq!(list_val["candidates"].as_array().unwrap().len(), 2);
    let pareto_val = run_from_iter(["hanzo-evo", "archive", "pareto", "--dir", arch_str]).unwrap();
    assert_eq!(pareto_val["pareto_count"], 2);
    let prop_val = run_from_iter([
        "hanzo-evo",
        "archive",
        "propose",
        "--dir",
        arch_str,
        "--count",
        "3",
        "--seed",
        "77",
    ])
    .unwrap();
    assert_eq!(prop_val["proposals"].as_array().unwrap().len(), 3);

    // 7. daily-plan
    let plan_val = run_from_iter(["hanzo-evo", "daily-plan"]).unwrap();
    assert_eq!(plan_val["tiers"].as_array().unwrap().len(), 4);
}
