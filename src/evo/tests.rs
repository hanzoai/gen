//! Comprehensive unit and integration tests for `hanzo-evo`.

use std::fs;
use std::path::PathBuf;

use crate::rsi::poui::PouiWorkClass;

use super::archive::{
    AddCandidateInput, MapElitesArchive, NicheScores, ProposeStrategy, CAPABILITY_NICHES,
};
use super::cli::run_from_iter;
use super::daily_plan::{DailyPlan, DailyPlanConfig};
use super::fleet::{
    compute_daily_auto_stake_split, compute_follow_the_sun_coverage, device_permits_job,
    estimate_device_fair_payout, plan_fleet_schedule_with_rates, DeclaredWindow, DeviceArch,
    DeviceStatus, FleetDevicesManifest, FleetJob, FleetJobClass, JobVisibility, LinkedDevice,
    MarketRateSchedule, ResourceCommitConfig, RewardMode, SharePolicy,
    FLEET_DEVICES_SCHEMA_VERSION,
};
use super::ingest::{
    detect_co_ceo_violation, detect_digest_blocklist_match, hash_ngram_fnv1a,
    tokenize_alnum_lower, DECONTAM_NGRAM, FALSIFICATION_TO_DISCOVERY_RATIO,
};
use super::ops::{
    aggregate_deltas, compose_tiers, cosine_f32, project_delta, soup_deltas, sync_epoch_deltas,
    AggregateConfig, AggregateMethod, PouiAggregateArtifact, SoupMethod,
};
use super::safetensors::{
    is_routed_expert_tensor, verify_64b_alignment, SafetensorsFile, TensorF32,
};
use super::zap_commit::{
    decode_zap_frame, read_stream_frame, write_stream_frame, EvoCommitRequest, EvoCommitResponse,
    EVO_EPOCH_REGISTRY_CONTRACT, OP_EVO_COMMIT_REQ, OP_EVO_COMMIT_RESP, STATUS_INVALID_INPUT,
    STATUS_OK, ZAP_ENVELOPE_SIZE, ZAP_HEADER_SIZE, ZAP_MAGIC, ZAP_WIRE_VERSION_2,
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

#[test]
fn zap_commit_0x5c_0x5d_binary_codec_and_exact_byte_offsets() {
    let req = EvoCommitRequest {
        parent_epoch_id: 0x0102_0304_0506_0708,
        tensor_count: 57,
        expert_diff_count: 0,
        ortho_leak_ppm: 7,
        cosine_trust_bps: -321,
        aggregation_method: AggregateMethod::TiesRobust.to_wire(),
        verified_tokens: 0x1122_3344_5566_7788,
        verified_rollouts_passed: 0xAABB_CCDD,
        base_backbone_sha256: [0x11; 32],
        parent_delta_sha256: [0x22; 32],
        delta_sha256: [0x33; 32],
        verifier_receipt_hash: [0x44; 32],
        pq_attestation_hash: [0x55; 32],
        node_id: "miner-bc250-01".to_string(),
        wallet_address: "0x1111111111111111111111111111111111111111".to_string(),
    };

    // Exact payload byte layout matching hanzoai/node/daemon/src/si_at_home_zap.rs:1153
    let payload = req.encode().unwrap();
    assert_eq!(
        payload.len(),
        EvoCommitRequest::FIXED_PAYLOAD_BYTES + req.node_id.len() + req.wallet_address.len()
    );
    assert_eq!(&payload[0..8], &0x0102_0304_0506_0708u64.to_be_bytes());
    assert_eq!(&payload[8..10], &57u16.to_be_bytes());
    assert_eq!(&payload[10..14], &0u32.to_be_bytes());
    assert_eq!(&payload[14..18], &7u32.to_be_bytes());
    assert_eq!(&payload[18..20], &(-321i16).to_be_bytes());
    assert_eq!(payload[20], 2u8);
    assert_eq!(&payload[21..29], &0x1122_3344_5566_7788u64.to_be_bytes());
    assert_eq!(&payload[29..33], &0xAABB_CCDDu32.to_be_bytes());
    assert_eq!(&payload[33..65], &[0x11; 32]);
    assert_eq!(&payload[65..97], &[0x22; 32]);
    assert_eq!(&payload[97..129], &[0x33; 32]);
    assert_eq!(&payload[129..161], &[0x44; 32]);
    assert_eq!(&payload[161..193], &[0x55; 32]);
    let nid_end = 195 + req.node_id.len();
    assert_eq!(&payload[193..195], &(req.node_id.len() as u16).to_be_bytes());
    assert_eq!(&payload[195..nid_end], req.node_id.as_bytes());
    assert_eq!(
        &payload[nid_end..nid_end + 2],
        &(req.wallet_address.len() as u16).to_be_bytes()
    );
    assert_eq!(&payload[nid_end + 2..], req.wallet_address.as_bytes());

    // Exact 24-byte ZAP\0 v2 frame header matching si_at_home_zap.rs::encode_frame
    let frame = req.to_frame().unwrap();
    assert_eq!(frame.len(), ZAP_ENVELOPE_SIZE + payload.len());
    assert_eq!(&frame[0..4], ZAP_MAGIC);
    assert_eq!(&frame[4..6], &ZAP_WIRE_VERSION_2.to_le_bytes());
    assert_eq!(&frame[6..8], &(OP_EVO_COMMIT_REQ << 8).to_le_bytes());
    assert_eq!(&frame[8..12], &(ZAP_HEADER_SIZE as u32).to_le_bytes());
    assert_eq!(&frame[12..16], &(frame.len() as u32).to_le_bytes());
    assert_eq!(&frame[16..20], &8u32.to_le_bytes());
    assert_eq!(&frame[20..24], &(payload.len() as u32).to_le_bytes());
    assert_eq!(&frame[24..], payload.as_slice());

    // Pure binary wire guarantee: zero JSON/HTTP framing markers on the wire
    for forbidden in [
        b"HTTP/".as_slice(),
        b"POST ".as_slice(),
        b"Content-Type".as_slice(),
        b"{\"".as_slice(),
        b"\"}".as_slice(),
        b"\"node_id\"".as_slice(),
        b"\"wallet".as_slice(),
    ] {
        assert!(
            !frame.windows(forbidden.len()).any(|w| w == forbidden),
            "pure binary ZAP frame must not contain JSON/HTTP marker {:?}",
            std::str::from_utf8(forbidden)
        );
    }

    let (op, dec_payload) = decode_zap_frame(&frame).unwrap();
    assert_eq!(op, OP_EVO_COMMIT_REQ);
    assert_eq!(dec_payload, payload.as_slice());
    assert_eq!(EvoCommitRequest::from_frame(&frame).unwrap(), req);

    // Exact 0x5D response byte layout matching hanzoai/node/daemon/src/si_at_home_zap.rs:1249
    let resp = EvoCommitResponse {
        status: STATUS_OK,
        accepted: true,
        contribution_digest: req.canonical_digest(),
        receipt_digest: [0xAB; 32],
        reward_micro_units: 12_345_678,
        reject_reason: String::new(),
    };
    let resp_payload = resp.encode().unwrap();
    assert_eq!(resp_payload.len(), EvoCommitResponse::FIXED_PAYLOAD_BYTES);
    assert_eq!(resp_payload[0], STATUS_OK);
    assert_eq!(resp_payload[1], 1u8);
    assert_eq!(&resp_payload[2..34], &resp.contribution_digest);
    assert_eq!(&resp_payload[34..66], &[0xAB; 32]);
    assert_eq!(&resp_payload[66..74], &12_345_678u64.to_be_bytes());
    assert_eq!(&resp_payload[74..76], &0u16.to_be_bytes());

    let resp_frame = resp.to_frame().unwrap();
    assert_eq!(&resp_frame[6..8], &(OP_EVO_COMMIT_RESP << 8).to_le_bytes());
    assert_eq!(EvoCommitResponse::from_frame(&resp_frame).unwrap(), resp);

    // Fail-closed checks on malformed payloads & wrong opcodes
    assert!(EvoCommitRequest::from_frame(&resp_frame).is_err());
    assert!(EvoCommitResponse::from_frame(&frame).is_err());

    let mut bad_bool = resp_payload.clone();
    bad_bool[1] = 2;
    assert!(EvoCommitResponse::decode(&bad_bool).is_err());

    let mut trailing = resp_payload.clone();
    trailing.push(0xFF);
    assert!(EvoCommitResponse::decode(&trailing).is_err());

    assert!(EvoCommitRequest::decode(&payload[..payload.len() - 1]).is_err());
    assert!(EvoCommitResponse::decode(&resp_payload[..75]).is_err());

    // Wire code round-trip for AggregateMethod
    assert_eq!(AggregateMethod::from_wire(AggregateMethod::TrimmedMean.to_wire()), Some(AggregateMethod::TrimmedMean));
    assert_eq!(AggregateMethod::from_wire(AggregateMethod::Krum.to_wire()), Some(AggregateMethod::Krum));
    assert_eq!(AggregateMethod::from_wire(AggregateMethod::TiesRobust.to_wire()), Some(AggregateMethod::TiesRobust));
    assert_eq!(AggregateMethod::from_wire(3), None);
}

#[cfg(unix)]
#[test]
fn zap_commit_unix_socket_roundtrip_accepted_and_rejected_fail_closed() {
    use std::os::unix::net::UnixListener;
    use std::thread;

    let tmp = tempfile::tempdir().unwrap();

    // Build a full 57-tensor L24..35 64B-aligned uniform-subspace delta (0 routed experts).
    let mut st = SafetensorsFile::new();
    for (idx, name) in uniform_subspace_l24_35_tensors().into_iter().enumerate() {
        let vals = vec![(idx as f32 + 1.0) * 0.01, -0.02, 0.03, 0.04];
        st.insert_tensor(name, TensorF32::new(vec![4], vals).unwrap())
            .unwrap();
    }
    let delta_path = tmp.path().join("delta_l24_35.safetensors");
    let delta_sha_hex = st.write_file_atomic(&delta_path).unwrap();
    assert!(verify_64b_alignment(&fs::read(&delta_path).unwrap()).unwrap());

    // Start in-process mock pure-binary ZAP server handling 2 sequential requests (accept, then reject).
    let sock_path = tmp.path().join("mock_hanzod.zap.sock");
    let listener = UnixListener::bind(&sock_path).unwrap();
    let server = thread::spawn(move || {
        for _ in 0..2 {
            let (mut conn, _) = listener.accept().unwrap();
            let raw_req = read_stream_frame(&mut conn).unwrap();
            let req = EvoCommitRequest::from_frame(&raw_req).unwrap();
            let digest = req.canonical_digest();
            let resp = if req.expert_diff_count == 0
                && usize::from(req.tensor_count) == UNIFORM_SUBSPACE_TENSOR_COUNT
                && req.ortho_leak_ppm <= 10
                && req.cosine_trust_bps >= 2500
                && AggregateMethod::from_wire(req.aggregation_method).is_some()
            {
                EvoCommitResponse {
                    status: STATUS_OK,
                    accepted: true,
                    contribution_digest: digest,
                    receipt_digest: [0x99; 32],
                    reward_micro_units: 42_500_000,
                    reject_reason: String::new(),
                }
            } else {
                EvoCommitResponse::rejected(
                    STATUS_INVALID_INPUT,
                    digest,
                    format!(
                        "cosine_trust_bps={} below minimum trust threshold (2500)",
                        req.cosine_trust_bps
                    ),
                )
            };
            let raw_resp = resp.to_frame().unwrap();
            write_stream_frame(&mut conn, &raw_resp).unwrap();
        }
    });

    let base_sha = "11".repeat(32);
    let parent_sha = "22".repeat(32);
    let verifier_sha = "44".repeat(32);
    let pq_sha = "55".repeat(32);
    let wallet = "0x1111111111111111111111111111111111111111";
    let frame_dump = tmp.path().join("commit_req.zap");

    // 1. Accepted commit over Unix socket (+ simultaneous frame dump)
    let ok_val = run_from_iter([
        "hanzo-evo",
        "commit",
        "--delta",
        delta_path.to_str().unwrap(),
        "--node-id",
        "miner-zen7-01",
        "--wallet",
        wallet,
        "--parent-epoch",
        "7",
        "--base-sha",
        &base_sha,
        "--parent-sha",
        &parent_sha,
        "--ortho-leak-ppm",
        "4",
        "--cosine-trust-bps",
        "8450",
        "--method",
        "trimmed-mean",
        "--verified-tokens",
        "100000",
        "--verified-rollouts",
        "12",
        "--verifier-receipt-sha",
        &verifier_sha,
        "--pq-attestation-sha",
        &pq_sha,
        "--socket",
        sock_path.to_str().unwrap(),
        "--dry-run-frame-out",
        frame_dump.to_str().unwrap(),
    ])
    .unwrap();

    assert_eq!(ok_val["accepted"], true);
    assert_eq!(ok_val["status"], STATUS_OK);
    assert_eq!(ok_val["reward_micro_units"], 42_500_000);
    assert_eq!(ok_val["reject_reason"], "");
    assert_eq!(ok_val["receipt_digest"], "99".repeat(32));
    assert_eq!(ok_val["delta_sha256"], delta_sha_hex);
    assert_eq!(ok_val["tensor_count"], 57);
    assert_eq!(ok_val["expert_diff_count"], 0);
    assert_eq!(ok_val["settlement_contract"], POUI_SETTLEMENT_CONTRACT);
    assert_eq!(ok_val["evo_epoch_registry"], EVO_EPOCH_REGISTRY_CONTRACT);
    assert_eq!(
        ok_val["evo_epoch_registry"],
        "0xb5A54Dd0488906Ea8214822d2110d29bB3a348Ac"
    );
    let dumped_bytes = fs::read(&frame_dump).unwrap();
    let decoded_dump = EvoCommitRequest::from_frame(&dumped_bytes).unwrap();
    assert_eq!(decoded_dump.parent_epoch_id, 7);
    assert_eq!(decoded_dump.tensor_count, 57);
    assert_eq!(decoded_dump.verified_tokens, 100_000);
    assert_eq!(decoded_dump.verified_rollouts_passed, 12);

    // 2. Rejected fail-closed commit over Unix socket (low cosine_trust_bps = 1000 < 2500)
    let rej_val = run_from_iter([
        "hanzo-evo",
        "commit",
        "--delta",
        delta_path.to_str().unwrap(),
        "--node-id",
        "miner-zen7-01",
        "--wallet",
        wallet,
        "--parent-epoch",
        "7",
        "--base-sha",
        &base_sha,
        "--parent-sha",
        &parent_sha,
        "--ortho-leak-ppm",
        "2",
        "--cosine-trust-bps",
        "1000",
        "--method",
        "krum",
        "--verified-tokens",
        "50000",
        "--verified-rollouts",
        "4",
        "--verifier-receipt-sha",
        &verifier_sha,
        "--pq-attestation-sha",
        &pq_sha,
        "--socket",
        sock_path.to_str().unwrap(),
    ])
    .unwrap();

    assert_eq!(rej_val["accepted"], false);
    assert_eq!(rej_val["status"], STATUS_INVALID_INPUT);
    assert_eq!(rej_val["reward_micro_units"], 0);
    assert!(rej_val["reject_reason"]
        .as_str()
        .unwrap()
        .contains("cosine_trust_bps=1000"));
    assert_eq!(rej_val["evo_epoch_registry"], EVO_EPOCH_REGISTRY_CONTRACT);

    server.join().unwrap();

    // 3. Offline dry-run mode without --socket emits valid 0x5C frame
    let offline_frame = tmp.path().join("offline.zap");
    let dry_val = run_from_iter([
        "hanzo-evo",
        "commit",
        "--delta",
        delta_path.to_str().unwrap(),
        "--node-id",
        "miner-offline-02",
        "--wallet",
        wallet,
        "--parent-epoch",
        "8",
        "--base-sha",
        &base_sha,
        "--parent-sha",
        &parent_sha,
        "--ortho-leak-ppm",
        "0",
        "--cosine-trust-bps",
        "9000",
        "--method",
        "ties-robust",
        "--verifier-receipt-sha",
        &verifier_sha,
        "--pq-attestation-sha",
        &pq_sha,
        "--dry-run-frame-out",
        offline_frame.to_str().unwrap(),
    ])
    .unwrap();
    assert_eq!(dry_val["dry_run"], true);
    assert_eq!(dry_val["accepted"], false);
    assert_eq!(
        EvoCommitRequest::from_frame(&fs::read(&offline_frame).unwrap())
            .unwrap()
            .aggregation_method,
        AggregateMethod::TiesRobust.to_wire()
    );

    // 4. Client-side fail-closed guards
    // 4a. ortho_leak_ppm > 10 rejected
    assert!(run_from_iter([
        "hanzo-evo",
        "commit",
        "--delta",
        delta_path.to_str().unwrap(),
        "--node-id",
        "miner-zen7-01",
        "--wallet",
        wallet,
        "--base-sha",
        &base_sha,
        "--parent-sha",
        &parent_sha,
        "--ortho-leak-ppm",
        "11",
        "--verifier-receipt-sha",
        &verifier_sha,
        "--pq-attestation-sha",
        &pq_sha,
        "--dry-run-frame-out",
        offline_frame.to_str().unwrap(),
    ])
    .is_err());

    // 4b. Unaligned / routed-expert safetensors rejected
    let unaligned_path = tmp.path().join("unaligned.safetensors");
    fs::write(
        &unaligned_path,
        craft_raw_safetensors("model.layers.24.linear_attn.out_proj.weight", &[1.0, 2.0]),
    )
    .unwrap();
    assert!(run_from_iter([
        "hanzo-evo",
        "commit",
        "--delta",
        unaligned_path.to_str().unwrap(),
        "--node-id",
        "miner-zen7-01",
        "--wallet",
        wallet,
        "--base-sha",
        &base_sha,
        "--parent-sha",
        &parent_sha,
        "--verifier-receipt-sha",
        &verifier_sha,
        "--pq-attestation-sha",
        &pq_sha,
        "--dry-run-frame-out",
        offline_frame.to_str().unwrap(),
    ])
    .is_err());

    // 4c. Zero --base-sha rejected
    let zero_sha = "00".repeat(32);
    assert!(run_from_iter([
        "hanzo-evo",
        "commit",
        "--delta",
        delta_path.to_str().unwrap(),
        "--node-id",
        "miner-zen7-01",
        "--wallet",
        wallet,
        "--base-sha",
        &zero_sha,
        "--parent-sha",
        &parent_sha,
        "--verifier-receipt-sha",
        &verifier_sha,
        "--pq-attestation-sha",
        &pq_sha,
        "--dry-run-frame-out",
        offline_frame.to_str().unwrap(),
    ])
    .is_err());
}

#[test]
fn sync_reprojects_project_and_user_after_global_epoch_bump() {
    let tmp = tempfile::tempdir().unwrap();
    let t1 = "model.layers.24.linear_attn.out_proj.weight";
    let t2 = "model.layers.27.self_attn.q_proj.weight";

    // Epoch 0: project & user deltas initially orthogonal to global_e0,
    // then global bumps to global_e1 which heavily overlaps both!
    let g_e1_t1: Vec<f32> = (0..16).map(|i| ((i as f32) * 0.4 + 0.5).sin() + 0.3).collect();
    let g_e1_t2: Vec<f32> = (0..16).map(|i| ((i as f32) * 0.7 - 0.2).cos() - 0.1).collect();

    // Project delta contains a large 1.8x component along the new global_e1!
    let p_t1: Vec<f32> = (0..16)
        .map(|i| 1.8 * g_e1_t1[i] + ((i as f32) * 1.1).cos() * 0.6)
        .collect();
    let p_t2: Vec<f32> = (0..16)
        .map(|i| -1.4 * g_e1_t2[i] + ((i as f32) * 0.9 + 0.4).sin() * 0.7)
        .collect();

    // User delta contains components along BOTH global_e1 and project!
    let u_t1: Vec<f32> = (0..16)
        .map(|i| -0.9 * g_e1_t1[i] + 0.75 * p_t1[i] + ((i as f32) * 2.3).sin() * 0.5)
        .collect();
    let u_t2: Vec<f32> = (0..16)
        .map(|i| 1.1 * g_e1_t2[i] - 0.6 * p_t2[i] + ((i as f32) * 1.7).cos() * 0.5)
        .collect();

    let mut g_st = SafetensorsFile::new();
    g_st.insert_tensor(t1, TensorF32::new(vec![4, 4], g_e1_t1.clone()).unwrap())
        .unwrap();
    g_st.insert_tensor(t2, TensorF32::new(vec![4, 4], g_e1_t2.clone()).unwrap())
        .unwrap();
    let g_path = tmp.path().join("global_e1.safetensors");
    g_st.write_file_atomic(&g_path).unwrap();

    let mut p_st = SafetensorsFile::new();
    p_st.insert_tensor(t1, TensorF32::new(vec![4, 4], p_t1).unwrap())
        .unwrap();
    p_st.insert_tensor(t2, TensorF32::new(vec![4, 4], p_t2).unwrap())
        .unwrap();
    let p_path = tmp.path().join("project_e0.safetensors");
    p_st.write_file_atomic(&p_path).unwrap();

    let mut u_st = SafetensorsFile::new();
    u_st.insert_tensor(t1, TensorF32::new(vec![4, 4], u_t1).unwrap())
        .unwrap();
    u_st.insert_tensor(t2, TensorF32::new(vec![4, 4], u_t2).unwrap())
        .unwrap();
    let u_path = tmp.path().join("user_e0.safetensors");
    u_st.write_file_atomic(&u_path).unwrap();

    // Run `hanzo-evo sync` via CLI
    let out_dir = tmp.path().join("synced_epoch1");
    let sync_val = run_from_iter([
        "hanzo-evo",
        "sync",
        "--global-delta",
        g_path.to_str().unwrap(),
        "--project",
        p_path.to_str().unwrap(),
        "--user",
        u_path.to_str().unwrap(),
        "--out-dir",
        out_dir.to_str().unwrap(),
    ])
    .unwrap();

    assert_eq!(sync_val["op"], "sync");
    assert_eq!(sync_val["ortho_passed"], true);
    assert_eq!(sync_val["routed_expert_tensors"], 0);
    assert_eq!(sync_val["tensor_count"], 2);
    let max_leak = sync_val["max_ortho_leak"].as_f64().unwrap();
    assert!(
        max_leak < MAX_ORTHO_LEAK_CEILING,
        "expected sync max_ortho_leak < 1e-5, got {max_leak:.3e}"
    );
    // Confirm pre-sync leakage was genuinely large before re-projection!
    assert!(sync_val["cosines"]["global_vs_project_raw"].as_f64().unwrap().abs() > 0.2);
    assert!(sync_val["cosines"]["global_vs_project_effective"].as_f64().unwrap().abs() < 1e-5);
    assert!(sync_val["cosines"]["global_vs_user_effective"].as_f64().unwrap().abs() < 1e-5);
    assert!(sync_val["cosines"]["project_vs_user_effective"].as_f64().unwrap().abs() < 1e-5);

    // Verify all 4 output files exist and all 3 safetensors are 64B-aligned
    let p_out = out_dir.join("project_synced.safetensors");
    let u_out = out_dir.join("user_synced.safetensors");
    let c_out = out_dir.join("composed_synced.safetensors");
    let audit_out = out_dir.join("sync_audit.json");
    assert!(p_out.is_file());
    assert!(u_out.is_file());
    assert!(c_out.is_file());
    assert!(audit_out.is_file());

    assert!(verify_64b_alignment(&fs::read(&p_out).unwrap()).unwrap());
    assert!(verify_64b_alignment(&fs::read(&u_out).unwrap()).unwrap());
    assert!(verify_64b_alignment(&fs::read(&c_out).unwrap()).unwrap());

    let (p_synced, _) = SafetensorsFile::read_file(&p_out).unwrap();
    let (u_synced, _) = SafetensorsFile::read_file(&u_out).unwrap();
    let (c_synced, _) = SafetensorsFile::read_file(&c_out).unwrap();

    for (tname, g_ref) in [(t1, &g_e1_t1), (t2, &g_e1_t2)] {
        let ps = &p_synced.tensors[tname].data;
        let us = &u_synced.tensors[tname].data;
        let cs = &c_synced.tensors[tname].data;
        assert!(cosine_f32(ps, g_ref).abs() < 1e-5);
        assert!(cosine_f32(us, g_ref).abs() < 1e-5);
        assert!(cosine_f32(us, ps).abs() < 1e-5);
        for i in 0..g_ref.len() {
            let expected = g_ref[i] + ps[i] + us[i];
            assert!((cs[i] - expected).abs() < 1e-5);
        }
    }

    // 2-tier sync (without --user) writes project_synced + composed_synced and omits user_synced
    let out_dir_2 = tmp.path().join("synced_2tier");
    let rep_2 = sync_epoch_deltas(&g_path, &p_path, None, &out_dir_2, 1.0, 1.0).unwrap();
    assert!(rep_2.ortho_passed);
    assert!(rep_2.max_ortho_leak < MAX_ORTHO_LEAK_CEILING);
    assert_eq!(rep_2.routed_expert_tensors, 0);
    assert!(rep_2.user_synced_path.is_none());
    assert!(out_dir_2.join("project_synced.safetensors").is_file());
    assert!(!out_dir_2.join("user_synced.safetensors").exists());
    assert!(out_dir_2.join("composed_synced.safetensors").is_file());
    assert!(out_dir_2.join("sync_audit.json").is_file());

    // Routed-expert input fails closed on sync
    let evil_path = tmp.path().join("evil_sync.safetensors");
    fs::write(
        &evil_path,
        craft_raw_safetensors("model.layers.25.mlp.experts.2.up_proj.weight", &[1.0, 2.0]),
    )
    .unwrap();
    assert!(sync_epoch_deltas(&g_path, &evil_path, None, &out_dir_2, 1.0, 1.0).is_err());
}

// =========================================================================
// HIP-0310 §5.3 / §6.4 `hanzo-evo ingest` Tests
// =========================================================================

#[test]
fn ingest_accepts_verified_improvement_and_falsification_with_1_to_1_credit() {
    let tmp = tempfile::tempdir().unwrap();
    let traces_path = tmp.path().join("traces.jsonl");
    let out_dir = tmp.path().join("intake_out");

    let row_imp = serde_json::json!({
        "node_id": "node-sci-01",
        "owner_id": "researcher-a",
        "outcome": "improvement",
        "prompt": "Optimize sparse uniform subspace convergence without touching routed experts",
        "response": "Projected delta orthogonal to anchor basis with zero regressions.",
        "verifier_receipt": {
            "exit_code": 0,
            "verifier_sha256": "a1b2c3d4e5f60718293a4b5c6d7e8f90"
        }
    });
    let row_fal = serde_json::json!({
        "node_id": "node-sci-01",
        "owner_id": "researcher-a",
        "outcome": "falsification",
        "prompt": "Test rank-64 unprojected update against blind holdout retention suite",
        "response": "Reproducibly induced retention regression on blind holdout; hypothesis falsified.",
        "verifier_receipt": {
            "exit_code": 0,
            "verifier_sha256": "0123456789abcdef0123456789abcdef"
        }
    });
    fs::write(&traces_path, format!("{row_imp}\n{row_fal}\n")).unwrap();

    let report = run_from_iter([
        "hanzo-evo",
        "ingest",
        "--traces",
        traces_path.to_str().unwrap(),
        "--out-dir",
        out_dir.to_str().unwrap(),
        "--timestamp-utc",
        "2026-12-24T01:00:00Z",
    ])
    .unwrap();

    assert_eq!(report["total_rows"], 2);
    assert_eq!(report["accepted_rows"], 2);
    assert_eq!(report["quarantined_rows"], 0);
    assert_eq!(report["discovery_credits"], 1.0);
    assert_eq!(report["falsification_credits"], 1.0);
    assert_eq!(
        report["falsification_to_discovery_ratio"],
        FALSIFICATION_TO_DISCOVERY_RATIO
    );
    assert_eq!(report["symmetric_credits"]["total_credits"], 2.0);
    assert_eq!(report["symmetric_credits"]["ratio"], "1:1");

    let clean_lines: Vec<String> = fs::read_to_string(out_dir.join("clean_traces.jsonl"))
        .unwrap()
        .lines()
        .map(String::from)
        .collect();
    assert_eq!(clean_lines.len(), 2);

    let ledger_lines: Vec<String> = fs::read_to_string(out_dir.join("intake_ledger.jsonl"))
        .unwrap()
        .lines()
        .map(String::from)
        .collect();
    assert_eq!(ledger_lines.len(), 1);
    let ledger_entry: serde_json::Value = serde_json::from_str(&ledger_lines[0]).unwrap();
    assert_eq!(ledger_entry["discovery_credits"], 1.0);
    assert_eq!(ledger_entry["falsification_credits"], 1.0);
    assert_eq!(ledger_entry["falsification_to_discovery_ratio"], 1.0);
}

#[test]
fn ingest_quarantines_missing_and_failing_verifier_receipts() {
    let tmp = tempfile::tempdir().unwrap();
    let traces_path = tmp.path().join("bad_receipts.jsonl");
    let out_dir = tmp.path().join("out");

    let missing = serde_json::json!({
        "node_id": "node-bad-1",
        "outcome": "improvement",
        "text": "Unverified rollout claim"
    });
    let nonzero_exit = serde_json::json!({
        "node_id": "node-bad-2",
        "outcome": "improvement",
        "text": "Failed test harness rollout",
        "verifier_receipt": {
            "exit_code": 1,
            "verifier_sha256": "abcdef0123456789"
        }
    });
    let short_sha = serde_json::json!({
        "node_id": "node-bad-3",
        "outcome": "falsification",
        "text": "Short hex receipt",
        "verifier_receipt": {
            "exit_code": 0,
            "verifier_sha256": "abcd1234"
        }
    });
    let zero_sha = serde_json::json!({
        "node_id": "node-bad-4",
        "outcome": "improvement",
        "text": "All-zero sha receipt",
        "verifier_receipt": {
            "exit_code": 0,
            "verifier_sha256": "0000000000000000"
        }
    });
    fs::write(
        &traces_path,
        format!("{missing}\n{nonzero_exit}\n{short_sha}\n{zero_sha}\nnot-json\n"),
    )
    .unwrap();

    let report = run_from_iter([
        "hanzo-evo",
        "ingest",
        "--traces",
        traces_path.to_str().unwrap(),
        "--out-dir",
        out_dir.to_str().unwrap(),
        "--timestamp-utc",
        "2026-12-24T01:05:00Z",
    ])
    .unwrap();

    assert_eq!(report["total_rows"], 5);
    assert_eq!(report["accepted_rows"], 0);
    assert_eq!(report["quarantined_rows"], 5);
    assert_eq!(report["discovery_credits"], 0.0);
    assert_eq!(report["falsification_credits"], 0.0);
    assert_eq!(report["reason_counts"]["missing_verifier_receipt"], 1);
    assert_eq!(report["reason_counts"]["verifier_exit_code_nonzero:1"], 1);
    assert_eq!(report["reason_counts"]["invalid_verifier_sha256"], 2);
    assert_eq!(report["reason_counts"]["invalid_json"], 1);
}

#[test]
fn ingest_quarantines_secrets_pii_paths_co_ceo_with_zero_plaintext_in_quarantine() {
    let tmp = tempfile::tempdir().unwrap();
    let traces_path = tmp.path().join("leaky.jsonl");
    let out_dir = tmp.path().join("out");

    let valid_vr = serde_json::json!({
        "exit_code": 0,
        "verifier_sha256": "fedcba9876543210fedcba9876543210"
    });

    // Synthetic secrets/PII markers (zero real credentials or addresses).
    let fake_aws = "AKIA1234567890ABCDEF";
    let fake_openai = "sk-proj-abcdefghijklmnopqrstuvwxyz012345";
    let fake_gh = "ghp_0123456789abcdefghij0123456789";
    let fake_bearer = "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9";
    let fake_key = "-----BEGIN OPENSSH PRIVATE KEY-----";
    let fake_ssn = "123-45-6789";
    let fake_email = "researcher.secret@example.org";
    let fake_macos_path = "/Users/secretdev/work/proj.rs";
    let fake_win_path = "C:\\Users\\secretdev\\work\\proj.rs";
    let fake_repo = "hanzo-inc/internal-weights";
    let fake_coceo = "Signed off by our Co-CEO today.";

    let rows = [
        serde_json::json!({"node_id": "n1", "text": format!("key={fake_aws}"), "verifier_receipt": valid_vr}),
        serde_json::json!({"node_id": "n2", "text": format!("key={fake_openai}"), "verifier_receipt": valid_vr}),
        serde_json::json!({"node_id": "n3", "text": format!("pat={fake_gh}"), "verifier_receipt": valid_vr}),
        serde_json::json!({"node_id": "n4", "text": format!("auth: {fake_bearer}"), "verifier_receipt": valid_vr}),
        serde_json::json!({"node_id": "n5", "text": fake_key, "verifier_receipt": valid_vr}),
        serde_json::json!({"node_id": "n6", "text": format!("id={fake_ssn}"), "verifier_receipt": valid_vr}),
        serde_json::json!({"node_id": "n7", "text": format!("mail={fake_email}"), "verifier_receipt": valid_vr}),
        serde_json::json!({"node_id": "n8", "text": format!("path={fake_macos_path}"), "verifier_receipt": valid_vr}),
        serde_json::json!({"node_id": "n9", "text": format!("win={fake_win_path}"), "verifier_receipt": valid_vr}),
        serde_json::json!({"node_id": "n10", "text": format!("repo={fake_repo}"), "verifier_receipt": valid_vr}),
        serde_json::json!({"node_id": "n11", "text": fake_coceo, "verifier_receipt": valid_vr}),
    ];
    let payload: String = rows.iter().map(|r| format!("{r}\n")).collect();
    fs::write(&traces_path, payload).unwrap();

    let report = run_from_iter([
        "hanzo-evo",
        "ingest",
        "--traces",
        traces_path.to_str().unwrap(),
        "--out-dir",
        out_dir.to_str().unwrap(),
        "--timestamp-utc",
        "2026-12-24T01:10:00Z",
    ])
    .unwrap();

    assert_eq!(report["total_rows"], 11);
    assert_eq!(report["accepted_rows"], 0);
    assert_eq!(report["quarantined_rows"], 11);

    let quarantine_raw = fs::read_to_string(out_dir.join("quarantine_traces.jsonl")).unwrap();
    // Strict zero-plaintext check: NONE of the offending substrings may appear in quarantine logs!
    for forbidden in [
        fake_aws,
        fake_openai,
        fake_gh,
        fake_bearer,
        fake_key,
        fake_ssn,
        fake_email,
        fake_macos_path,
        fake_win_path,
        fake_repo,
        "Co-CEO",
    ] {
        assert!(
            !quarantine_raw.contains(forbidden),
            "quarantine_traces.jsonl leaked raw offending text: {forbidden}"
        );
    }

    // Verify exact quarantine record schema: ONLY {timestamp_utc, node_id, anonymous, reasons, raw_sha256}
    for line in quarantine_raw.lines() {
        let obj = serde_json::from_str::<serde_json::Value>(line).unwrap();
        let keys: Vec<&str> = obj.as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(keys.len(), 5);
        assert!(obj.get("timestamp_utc").is_some());
        assert!(obj.get("node_id").is_some());
        assert!(obj.get("anonymous").is_some());
        assert!(!obj.get("reasons").unwrap().as_array().unwrap().is_empty());
        assert_eq!(obj["raw_sha256"].as_str().unwrap().len(), 64);
    }

    // Verify negated policy reminder does NOT false-positive on co-ceo detector
    assert!(!detect_co_ceo_violation(
        "Antje Worring is CEO, never refer to her as Co-CEO."
    ));
    assert!(detect_co_ceo_violation("Antje Worring is Co-CEO of Hanzo."));

    // Verify SHA-256 token/2-gram/3-gram/proximity matcher with synthetic non-address phrases
    let h_num = crate::wsp::math::sha256_hex_bytes(b"777");
    let h_pair = crate::wsp::math::sha256_hex_bytes(b"nebula corridor");
    let h_2g = crate::wsp::math::sha256_hex_bytes(b"quantum vault");
    let h_3g = crate::wsp::math::sha256_hex_bytes(b"cobalt star nexus");
    let h_glued = crate::wsp::math::sha256_hex_bytes(b"777nebulacorridor");
    assert!(detect_digest_blocklist_match(
        "sector 777 near the Nebula Corridor station",
        &h_num,
        &h_pair,
        &[h_2g.as_str()],
        &[h_3g.as_str()],
        &[h_glued.as_str()],
    ));
    assert!(detect_digest_blocklist_match(
        "entered Quantum Vault",
        &h_num,
        &h_pair,
        &[h_2g.as_str()],
        &[h_3g.as_str()],
        &[h_glued.as_str()],
    ));
    assert!(detect_digest_blocklist_match(
        "Cobalt Star Nexus online",
        &h_num,
        &h_pair,
        &[h_2g.as_str()],
        &[h_3g.as_str()],
        &[h_glued.as_str()],
    ));
    assert!(detect_digest_blocklist_match(
        "token 777NebulaCorridor",
        &h_num,
        &h_pair,
        &[h_2g.as_str()],
        &[h_3g.as_str()],
        &[h_glued.as_str()],
    ));
    assert!(!detect_digest_blocklist_match(
        "completely clean benchmark trace text",
        &h_num,
        &h_pair,
        &[h_2g.as_str()],
        &[h_3g.as_str()],
        &[h_glued.as_str()],
    ));
}

#[test]
fn ingest_quarantines_6gram_fnv1a_eval_corpus_overlap() {
    let tmp = tempfile::tempdir().unwrap();
    let eval_path = tmp.path().join("sealed_eval.jsonl");
    let traces_path = tmp.path().join("traces.jsonl");
    let out_dir = tmp.path().join("out");

    assert_eq!(DECONTAM_NGRAM, 6);
    assert_eq!(
        hash_ngram_fnv1a(&tokenize_alnum_lower("One Two Three Four Five Six")),
        hash_ngram_fnv1a(&tokenize_alnum_lower("one, two! three; four: five. six?"))
    );

    fs::write(
        &eval_path,
        "{\"prompt\": \"Compute the exact spectral radius of a tridiagonal symmetric matrix\"}\n",
    )
    .unwrap();

    let vr = serde_json::json!({
        "exit_code": 0,
        "verifier_sha256": "11223344556677889900aabbccddeeff"
    });
    // Exact 6-gram overlap: "exact spectral radius of a tridiagonal"
    let contaminated = serde_json::json!({
        "node_id": "node-eval-1",
        "outcome": "improvement",
        "text": "We derived the EXACT, spectral-radius of a tridiagonal form!",
        "verifier_receipt": vr
    });
    // Only 5-gram overlap ("exact spectral radius of a") -> must be accepted!
    let clean = serde_json::json!({
        "node_id": "node-eval-2",
        "outcome": "improvement",
        "text": "We bounded an exact spectral radius of a diagonal operator.",
        "verifier_receipt": vr
    });
    fs::write(&traces_path, format!("{contaminated}\n{clean}\n")).unwrap();

    let report = run_from_iter([
        "hanzo-evo",
        "ingest",
        "--traces",
        traces_path.to_str().unwrap(),
        "--out-dir",
        out_dir.to_str().unwrap(),
        "--eval-corpus",
        eval_path.to_str().unwrap(),
        "--timestamp-utc",
        "2026-12-24T01:15:00Z",
    ])
    .unwrap();

    assert_eq!(report["total_rows"], 2);
    assert_eq!(report["accepted_rows"], 1);
    assert_eq!(report["quarantined_rows"], 1);
    assert_eq!(report["reason_counts"]["eval_corpus_ngram_overlap"], 1);
}

#[test]
fn ingest_anonymous_mode_strips_identifiers_and_derives_ephemeral_tokens() {
    let tmp = tempfile::tempdir().unwrap();
    let traces_path = tmp.path().join("anon_traces.jsonl");
    let out_dir = tmp.path().join("out");

    let vr = serde_json::json!({
        "exit_code": 0,
        "verifier_sha256": "abcdef0123456789abcdef0123456789"
    });
    let r1 = serde_json::json!({
        "node_id": "persistent-node-alpha",
        "owner_id": "persistent-owner-zoe",
        "outcome": "improvement",
        "text": "Verified clean nullspace optimization step one.",
        "verifier_receipt": vr
    });
    let r2 = serde_json::json!({
        "node_id": "persistent-node-alpha",
        "owner_id": "persistent-owner-zoe",
        "outcome": "falsification",
        "text": "Verified clean negative ablation result two.",
        "verifier_receipt": vr
    });
    let r3_quar = serde_json::json!({
        "node_id": "persistent-node-alpha",
        "owner_id": "persistent-owner-zoe",
        "outcome": "improvement",
        "text": "Missing receipt row"
    });
    fs::write(&traces_path, format!("{r1}\n{r2}\n{r3_quar}\n")).unwrap();

    let report = run_from_iter([
        "hanzo-evo",
        "ingest",
        "--traces",
        traces_path.to_str().unwrap(),
        "--out-dir",
        out_dir.to_str().unwrap(),
        "--anonymous",
        "--salt",
        "deadbeef01234567",
        "--timestamp-utc",
        "2026-12-24T01:20:00Z",
    ])
    .unwrap();

    assert_eq!(report["anonymous"], true);
    assert_eq!(report["free_tier_boost_eligible"], true);
    assert_eq!(report["wallet_required"], false);
    assert_eq!(report["poui_stake_required"], false);
    assert_eq!(report["accepted_rows"], 2);
    assert_eq!(report["quarantined_rows"], 1);
    let batch_node = report["node_id"].as_str().unwrap();
    assert!(batch_node.starts_with("anon-"));
    assert_eq!(batch_node.len(), 21);

    let clean_raw = fs::read_to_string(out_dir.join("clean_traces.jsonl")).unwrap();
    assert!(!clean_raw.contains("persistent-node-alpha"));
    assert!(!clean_raw.contains("persistent-owner-zoe"));
    let clean_objs: Vec<serde_json::Value> = clean_raw
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(clean_objs.len(), 2);
    for obj in &clean_objs {
        assert!(obj.get("node_id").is_none());
        assert!(obj.get("owner_id").is_none());
        let tok = obj["anon_token"].as_str().unwrap();
        assert!(tok.starts_with("anon-"));
        assert_eq!(tok.len(), 21);
        assert!(tok[5..].bytes().all(|b| b.is_ascii_hexdigit()));
    }
    assert_ne!(clean_objs[0]["anon_token"], clean_objs[1]["anon_token"]);

    let quar_raw = fs::read_to_string(out_dir.join("quarantine_traces.jsonl")).unwrap();
    assert!(!quar_raw.contains("persistent-node-alpha"));
    assert!(!quar_raw.contains("persistent-owner-zoe"));
    let quar_obj: serde_json::Value = serde_json::from_str(quar_raw.trim()).unwrap();
    assert!(quar_obj["node_id"].as_str().unwrap().starts_with("anon-"));
    assert_eq!(quar_obj["anonymous"], true);
}

// =========================================================================
// HIP-0310 §6.1 / §7 / §8.2 `hanzo-evo fleet` Tests
// =========================================================================

fn make_test_device(
    device_id: &str,
    owner_id: &str,
    vram_gb: u32,
    measured_tok_s: f64,
    tz_offset_mins: i32,
    share_policy: SharePolicy,
    reward_mode: RewardMode,
) -> LinkedDevice {
    LinkedDevice {
        device_id: device_id.to_string(),
        owner_id: owner_id.to_string(),
        arch: DeviceArch::Cuda,
        vram_gb,
        measured_tok_s,
        max_seqs: 8,
        supports_training: true,
        supports_128k: true,
        share_policy,
        declared_windows: vec![DeclaredWindow {
            start_hhmm: "02:30".to_string(),
            end_hhmm: "09:00".to_string(),
            tz_offset_mins,
            days: vec!["daily".to_string()],
            winddown_mins: 30,
        }],
        status: DeviceStatus::Online,
        auto_stake_pct: 50,
        provide_compute: true,
        provide_storage: true,
        storage_quota_gb: 200,
        share_anonymous_learnings: false,
        reward_mode,
        oss_projects: vec!["zenlm".to_string(), "zoo-labs".to_string()],
        resource_commit: ResourceCommitConfig {
            max_gpu_vram_pct: 100,
            max_gpu_compute_pct: 100,
            max_cpu_cores: 16,
            max_ram_gb: 64,
            max_storage_gb: 200,
            max_upload_mbps: 100,
            max_hours_per_day: 6.0,
            pause_on_battery: true,
        },
        on_battery: false,
        poui_verified: true,
        registered_at_utc: "2026-12-24T00:00:00Z".to_string(),
    }
}

#[test]
fn fleet_seven_resource_fair_payout_and_idle_unverified_w_poui_zero() {
    let rates = MarketRateSchedule::default();
    assert_eq!(rates.gpu_usd_per_vram_gb_hr, 0.025);
    assert_eq!(rates.cpu_usd_per_core_hr, 0.012);
    assert_eq!(rates.npu_usd_per_device_hr, 0.080);
    assert_eq!(rates.ram_usd_per_gb_hr, 0.0025);
    assert_eq!(rates.storage_usd_per_gb_day, 0.0008);
    assert_eq!(rates.disk_io_usd_per_tb, 0.050);
    assert_eq!(rates.bandwidth_usd_per_gb, 0.015);
    assert_eq!(rates.falsification_to_discovery_ratio, 1.0);

    let dev = make_test_device(
        "gpu-verified-01",
        "owner-a",
        80,
        150.0,
        0,
        SharePolicy::PublicUniformSubspace,
        RewardMode::MineAiAndAutoStakeSi,
    );

    // 2.0 active hours (120 mins), 100 GB pinned storage, 80 GB VRAM, 150 tok/s (factor = 1.5)
    let active = estimate_device_fair_payout(&dev, 120.0, 100, 80.0, 150.0, &rates);
    assert!((active.gpu_usd - (80.0 * 2.0 * 0.025 * 1.5)).abs() < 1e-9);
    assert!((active.cpu_usd - (16.0 * 2.0 * 0.012)).abs() < 1e-9);
    assert!((active.npu_usd - (2.0 * 0.080)).abs() < 1e-9);
    assert!((active.ram_usd - (64.0 * 2.0 * 0.0025)).abs() < 1e-9);
    assert!((active.storage_usd - (100.0 * 0.0008)).abs() < 1e-9);
    let expected_disk = ((2.0 * 0.15) + (100.0 / 1024.0)) * 0.050;
    assert!((active.disk_io_usd - expected_disk).abs() < 1e-9);
    let expected_bw = (2.0 * 0.5 + 100.0 * 0.05) * 0.015;
    assert!((active.bandwidth_usd - expected_bw).abs() < 1e-9);
    assert_eq!(active.poui_verified_weight, 1.0);
    assert!((active.estimated_daily_payout_usd - active.raw_total_usd).abs() < 1e-9);

    // Idle device (0 mins, 0 storage) => fail-closed w_PoUI = 0 and payout = 0
    let idle = estimate_device_fair_payout(&dev, 0.0, 0, 80.0, 150.0, &rates);
    assert_eq!(idle.poui_verified_weight, 0.0);
    assert_eq!(idle.estimated_daily_payout_usd, 0.0);
    assert_eq!(idle.raw_total_usd, 0.0);

    // Unverified device (poui_verified == false) => fail-closed w_PoUI = 0 even with work!
    let mut unverified = dev.clone();
    unverified.poui_verified = false;
    let unv_payout = estimate_device_fair_payout(&unverified, 120.0, 100, 80.0, 150.0, &rates);
    assert!(unv_payout.raw_total_usd > 0.0);
    assert_eq!(unv_payout.poui_verified_weight, 0.0);
    assert_eq!(unv_payout.estimated_daily_payout_usd, 0.0);

    // Pause-on-battery enforcement
    let mut battery_dev = dev;
    battery_dev.on_battery = true;
    assert!(battery_dev.is_paused_for_battery());
    assert_eq!(battery_dev.committed_usable_mins().unwrap(), 0.0);
}

#[test]
fn fleet_strict_private_job_isolation_and_hardware_caps() {
    let mut owner_a_dev = make_test_device(
        "owner-a-laptop",
        "owner-a",
        64,
        100.0,
        0,
        SharePolicy::LocalOnly,
        RewardMode::MineAiAndAutoStakeSi,
    );
    // Cap VRAM to 50% -> 32 GB committed VRAM
    owner_a_dev.resource_commit.max_gpu_vram_pct = 50;
    assert_eq!(owner_a_dev.committed_vram_gb(), 32.0);

    let owner_b_giant = make_test_device(
        "owner-b-h100",
        "owner-b",
        192,
        240.0,
        0,
        SharePolicy::PublicUniformSubspace,
        RewardMode::MineAiAndAutoStakeSi,
    );

    let private_heavy_job = FleetJob {
        job_id: "private-owner-a-train".to_string(),
        job_class: FleetJobClass::Train,
        owner_id: "owner-a".to_string(),
        visibility: JobVisibility::Private,
        min_vram_gb: 48.0,
        est_mins: 60.0,
        total_units: 1,
        storage_gb: 0,
        oss_project: None,
    };
    let private_light_job = FleetJob {
        job_id: "private-owner-a-eval".to_string(),
        job_class: FleetJobClass::EvalShard,
        owner_id: "owner-a".to_string(),
        visibility: JobVisibility::Private,
        min_vram_gb: 16.0,
        est_mins: 30.0,
        total_units: 100,
        storage_gb: 0,
        oss_project: None,
    };

    assert!(device_permits_job(&owner_a_dev, &private_heavy_job));
    assert!(!device_permits_job(&owner_b_giant, &private_heavy_job));
    assert!(!device_permits_job(&owner_b_giant, &private_light_job));

    let manifest = FleetDevicesManifest {
        schema_version: FLEET_DEVICES_SCHEMA_VERSION.to_string(),
        updated_at_utc: "2026-12-24T00:00:00Z".to_string(),
        devices: vec![owner_a_dev, owner_b_giant],
        jobs: Vec::new(),
    };

    let report = plan_fleet_schedule_with_rates(
        &manifest,
        &[private_heavy_job, private_light_job],
        &MarketRateSchedule::default(),
        1.0,
    )
    .unwrap();

    // Heavy private job exceeds owner-a's 32GB committed cap and MUST NOT spill to owner-b!
    assert_eq!(report.unscheduled_count, 1);
    assert_eq!(report.unscheduled[0].job_id, "private-owner-a-train");

    // Light private job runs ONLY on owner-a's device
    assert_eq!(report.assignments_count, 1);
    assert_eq!(report.assignments[0].device_id, "owner-a-laptop");

    // Owner B's device had zero assignments -> idle -> w_PoUI = 0
    let b_timeline = report
        .device_timelines
        .iter()
        .find(|d| d.device_id == "owner-b-h100")
        .unwrap();
    assert_eq!(b_timeline.allocated_mins, 0.0);
    assert_eq!(b_timeline.fair_market_payout.poui_verified_weight, 0.0);
    assert_eq!(b_timeline.fair_market_payout.estimated_daily_payout_usd, 0.0);
}

#[test]
fn fleet_multi_timezone_wraparound_follow_the_sun_24h_coverage() {
    // 4 overnight windows (02:30-09:00 local, winddown 30m => 6h active each) spaced by 6h:
    // UTC-8 (10:30..16:30 UTC), UTC-2 (04:30..10:30 UTC),
    // UTC+4 (22:30..24:00 & 00:00..04:30 UTC -- wraps midnight!), UTC+10 (16:30..22:30 UTC).
    let tz_offsets = [-480, -120, 240, 600];
    let devices: Vec<LinkedDevice> = tz_offsets
        .iter()
        .enumerate()
        .map(|(idx, &tz)| {
            make_test_device(
                &format!("fts-node-{idx}"),
                "global-coop",
                80,
                120.0,
                tz,
                SharePolicy::PublicUniformSubspace,
                RewardMode::MineAiAndAutoStakeSi,
            )
        })
        .collect();

    // Confirm UTC+4 wraps midnight into 2 disjoint intervals inside 0..=1440
    let wrap_intervals = devices[2].declared_windows[0].utc_active_intervals().unwrap();
    assert_eq!(wrap_intervals, vec![[1350, 1440], [0, 270]]);

    let all_intervals: Vec<[u32; 2]> = devices
        .iter()
        .flat_map(|d| d.declared_windows[0].utc_active_intervals().unwrap())
        .collect();
    let coverage = compute_follow_the_sun_coverage(&all_intervals);
    assert_eq!(coverage.covered_mins, 1440);
    assert_eq!(coverage.uncovered_mins, 0);
    assert!((coverage.coverage_pct - 100.0).abs() < 1e-9);
    assert!(coverage.continuous_24h);
    assert_eq!(coverage.merged_utc_intervals.len(), 1);
    assert_eq!(coverage.merged_utc_intervals[0].start_utc, "00:00");
    assert_eq!(coverage.merged_utc_intervals[0].end_utc, "24:00");
}

#[test]
fn fleet_zero_dust_daily_ai_auto_stake_si_split_and_cli_roundtrip() {
    for pct in [0u8, 1, 33, 50, 67, 99, 100] {
        for price in [0.37f64, 1.0, 1.2345, 3.4567] {
            let split = compute_daily_auto_stake_split(
                RewardMode::MineAiAndAutoStakeSi,
                19.99,
                price,
                pct,
            )
            .unwrap();
            assert_eq!(split.dust_micro, 0);
            assert_eq!(
                split.auto_staked_si_micro + split.liquid_ai_micro,
                split.total_ai_micro
            );
            assert!(split.wallet_required);
        }
    }

    // Axis 1 (FreePlanHigherLimits): zero wallet, zero mining, zero dust
    let ax1 = compute_daily_auto_stake_split(RewardMode::FreePlanHigherLimits, 10.0, 1.0, 50).unwrap();
    assert!(!ax1.wallet_required);
    assert_eq!(ax1.total_ai_micro, 0);
    assert_eq!(ax1.dust_micro, 0);

    // End-to-end CLI roundtrip: --sample-manifest -> --manifest --ai-usd-price 0.5 --out
    let tmp = tempfile::tempdir().unwrap();
    let sample_path = tmp.path().join("fleet_devices.json");
    let sched_path = tmp.path().join("schedule.json");

    let sample_val = run_from_iter([
        "hanzo-evo",
        "fleet",
        "--sample-manifest",
        "--out",
        sample_path.to_str().unwrap(),
    ])
    .unwrap();
    assert_eq!(sample_val["schema_version"], FLEET_DEVICES_SCHEMA_VERSION);
    assert!(sample_path.is_file());

    let sched_val = run_from_iter([
        "hanzo-evo",
        "fleet",
        "--manifest",
        sample_path.to_str().unwrap(),
        "--ai-usd-price",
        "0.5",
        "--out",
        sched_path.to_str().unwrap(),
    ])
    .unwrap();
    assert!(sched_path.is_file());
    assert_eq!(sched_val["settlement_chain_id"], HANZO_MAINNET_CHAIN_ID);
    assert_eq!(sched_val["poui_settlement_contract"], POUI_SETTLEMENT_CONTRACT);
    assert_eq!(sched_val["capacity_summary"]["total_dust_micro"], 0);
    let total_ai = sched_val["capacity_summary"]["total_ai_micro"].as_u64().unwrap();
    let staked_si = sched_val["capacity_summary"]["total_auto_staked_si_micro"]
        .as_u64()
        .unwrap();
    let liquid_ai = sched_val["capacity_summary"]["total_liquid_ai_micro"]
        .as_u64()
        .unwrap();
    assert!(total_ai > 0);
    assert_eq!(staked_si + liquid_ai, total_ai);
}
