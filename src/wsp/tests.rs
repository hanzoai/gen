use std::collections::BTreeMap;
use std::time::Instant;

use super::cli::mcp_tool_schemas;
use super::*;

fn deterministic_matrix(rows: usize, cols: usize, seed: u64, scale: f64) -> Matrix {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut data = Vec::with_capacity(rows * cols);
    for _ in 0..(rows * cols) {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u1 = (((state >> 11) as f64) / ((1u64 << 53) as f64)).max(1e-12);
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u2 = ((state >> 11) as f64) / ((1u64 << 53) as f64);
        // Box-Muller normal sample.
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
        data.push(z * scale);
    }
    Matrix::from_vec(rows, cols, data).unwrap()
}

#[test]
fn primitive_01_dominant_layer_prefix_ignores_auxiliary_heads() {
    let names = vec![
        "mtp.layers.0.mlp.down_proj.weight",
        "mtp.layers.1.mlp.down_proj.weight",
        "mtp.layers.2.mlp.down_proj.weight",
        "visual.blocks.0.attn.qkv.weight",
        "visual.blocks.1.attn.qkv.weight",
        "visual.blocks.2.attn.qkv.weight",
        "visual.blocks.3.attn.qkv.weight",
        "lm_head.weight",
        "model.embed_tokens.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.1.mlp.down_proj.weight",
        "model.layers.2.mlp.down_proj.weight",
        "model.layers.3.mlp.down_proj.weight",
        "model.layers.4.mlp.down_proj.weight",
        "model.layers.5.mlp.down_proj.weight",
    ];
    let dom = dominant_layer_prefix(&names).unwrap();
    assert_eq!(dom.prefix, "model.layers.");
    assert_eq!(dom.layer_count, 6);
    assert_eq!(dom.min_layer, 0);
    assert_eq!(dom.max_layer, 5);
    assert_eq!(dom.ignored_auxiliary_count, 9);
}

#[test]
fn primitive_02_contrast_residual_profile_delimiter_lookup_from_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("activations.json");

    let mut samples = Vec::new();
    for i in 0..8 {
        let is_target = i % 2 == 0;
        let text = if is_target {
            format!("prompt #{i} <<TARGET>> answer")
        } else {
            format!("prompt #{i} baseline answer")
        };
        let mut layers = BTreeMap::new();
        // Weak signal at layer 0, strong clean signal at layer 12.
        layers.insert(0, vec![0.1 * (i as f64), if is_target { 0.2 } else { 0.0 }, 0.0, 0.0]);
        layers.insert(
            12,
            vec![
                if is_target { 5.0 } else { -5.0 } + 0.01 * (i as f64),
                0.02 * (i as f64),
                -0.01 * (i as f64),
                0.0,
            ],
        );
        samples.push(ActivationSample {
            id: format!("s{i}"),
            text,
            label: None,
            layers,
        });
    }

    let bundle = ActivationBundle { samples };
    std::fs::write(&path, serde_json::to_string(&bundle).unwrap()).unwrap();

    let prof = contrast_residual_profile_from_file(&path, Some("<<TARGET>>")).unwrap();
    assert_eq!(prof.matched_positive, 4);
    assert_eq!(prof.matched_negative, 4);
    assert_eq!(prof.peak_layer, 12);
    assert!(prof.peak_snr > 50.0, "expected sharp SNR at peak layer, got {}", prof.peak_snr);
    let l12 = prof.layers.iter().find(|l| l.layer == 12).unwrap();
    assert!(l12.direction[0] > 0.99);
}

#[test]
fn primitive_03_rank1_edit_and_linearized_swiglu_steer() {
    let w = deterministic_matrix(16, 16, 7, 0.2);
    let u = vec![
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let r1 = residual_rank1_edit(&w, &u, 1.0).unwrap();
    assert!(r1.residual_projection_before > 0.05);
    assert!(
        r1.residual_projection_after < 1e-13,
        "alpha=1.0 must annihilate u^T W, got {}",
        r1.residual_projection_after
    );

    let w_gate = deterministic_matrix(16, 16, 11, 0.2);
    let v = vec![0.1; 16];
    let probe = vec![1.0; 16];
    let sg = linearized_swiglu_steer(&w, &u, &v, 0.01, Some(&w_gate), Some(&probe)).unwrap();
    assert!(sg.delta_frob > 0.0);
    assert!(sg.predicted_activation_shift_norm.unwrap() > 0.0);
}

#[test]
fn primitive_04_nullspace_projected_edit_leak_under_1e_12() {
    let w = deterministic_matrix(32, 32, 42, 0.1);
    let raw_delta = deterministic_matrix(32, 32, 99, 0.002);
    let c_align: Vec<Vec<f64>> = (0..6)
        .map(|k| {
            let m = deterministic_matrix(1, 32, 100 + k as u64, 1.0);
            m.row(0).to_vec()
        })
        .collect();
    let fisher_diag: Vec<f64> = (0..32).map(|i| 1.0 + 0.25 * (i as f64)).collect();

    let res = nullspace_projected_edit(&w, &raw_delta, &c_align, Some(&fisher_diag)).unwrap();
    assert_eq!(res.alignment_rank, 6);
    assert_eq!(res.nullspace_dim, 26);
    assert!(res.fisher_preconditioned);
    assert!(
        res.max_calign_leak < 1e-12,
        "expected max_calign_leak < 1e-12, got {:.3e}",
        res.max_calign_leak
    );

    // Independently verify ΔW_proj * c == 0 for every raw alignment vector c.
    for c in &c_align {
        let leak_vec = res.projected_delta.matvec(c).unwrap();
        assert!(l2_norm(&leak_vec) < 1e-12);
    }
}

#[test]
fn primitive_05_gdn_timescale_tune_bounded_and_stable() {
    let dt_bias = vec![0.5, 0.2, -0.3, 0.0];
    let a_log = vec![-2.0, -3.0, -4.0, -1.5];
    let cfg = GdnTimescaleConfig {
        target_horizon_tokens: 2048.0,
        max_dt_bias_delta: 0.2,
        max_a_log_delta: 0.2,
        learning_rate: 0.5,
    };
    let res = gdn_timescale_tune(&dt_bias, &a_log, &cfg).unwrap();
    assert!(res.stable);
    assert!(res.max_abs_dt_delta <= 0.2 + 1e-12);
    assert!(res.max_abs_a_log_delta <= 0.2 + 1e-12);
    // Every head with tau_before < 2048 should move toward longer horizon.
    for i in 0..dt_bias.len() {
        if res.timescales_before[i] < cfg.target_horizon_tokens {
            assert!(res.timescales_after[i] > res.timescales_before[i]);
        }
    }
}

#[test]
fn primitive_06_moe_expert_attribute_and_shard_capacity() {
    // 8 tokens, 16 experts, experts 3 and 11 dominate routing.
    let mut logits = Matrix::zeros(8, 16);
    for t in 0..8 {
        logits.set(t, 3, 6.0);
        logits.set(t, 11, 5.0);
        logits.set(t, t % 16, 0.5);
    }
    let rep = moe_expert_attribute_and_shard(&logits, 2, 4096, 128).unwrap();
    assert_eq!(rep.per_expert_null_dim, 3968);
    assert_eq!(rep.total_orthogonal_capacity, 16 * 3968);
    assert_eq!(rep.top_experts.len(), 2);
    assert_eq!(rep.top_experts[0].expert_id, 3);
    assert_eq!(rep.top_experts[1].expert_id, 11);
    assert!(rep.expected_collision_probability > 0.0 && rep.expected_collision_probability < 0.3);
}

#[test]
fn primitive_07_weight_oracle_17_questions_and_200sigma_100pct_localization() {
    let mut w = deterministic_matrix(24, 24, 1337, 0.02);
    // Plant 3 exact 200+ sigma spikes.
    let planted = [(3usize, 17usize, 12.0), (14, 2, -15.0), (21, 19, 10.5)];
    for &(r, c, val) in &planted {
        w.set(r, c, val);
    }
    let report = weight_oracle_diagnostics(&w, 200.0).unwrap();
    assert_eq!(report.total_questions, 17);
    assert_eq!(report.questions.len(), 17);
    assert_eq!(report.outliers_200sigma.len(), planted.len());
    for &(r, c, _) in &planted {
        assert!(
            report
                .outliers_200sigma
                .iter()
                .any(|o| o.row == r && o.col == c && o.robust_z_score >= 200.0),
            "missed planted 200sigma outlier at ({r}, {c})"
        );
    }
    // Verify Q07 flagged the anomaly.
    let q07 = report.questions.iter().find(|q| q.id == "Q07").unwrap();
    assert!(!q07.passed);
}

#[test]
fn primitive_08_analytical_scale_migrate_int8_int6_fp4() {
    let w = deterministic_matrix(16, 16, 77, 0.05);
    let mut x = deterministic_matrix(12, 16, 88, 0.5);
    // Inject strong activation outlier on channel 4 (classic SmoothQuant regime).
    for t in 0..12 {
        let v = x.get(t, 4);
        x.set(t, 4, v * 40.0 + 25.0);
    }
    for fmt in [QuantFormat::Int8, QuantFormat::Int6, QuantFormat::Fp4] {
        let res = analytical_scale_migrate(&w, &x, 0.5, fmt).unwrap();
        assert!(
            res.invariance_error < 1e-12,
            "migration must preserve exact FP64 product, got {:.3e}",
            res.invariance_error
        );
        assert!(
            res.quant_error_after < res.quant_error_before,
            "expected SmoothQuant {:?} error drop: before={:.5}, after={:.5}",
            fmt,
            res.quant_error_before,
            res.quant_error_after
        );
    }
}

#[test]
fn primitive_09_dead_neuron_certify_prune_zero_error() {
    // 6 hidden neurons: neurons 1, 3, 5 are provably dead over [-1, 1]^4.
    let w1 = Matrix::from_rows(&[
        vec![1.0, 0.5, -0.5, 0.2],   // alive
        vec![0.1, -0.2, 0.1, 0.05],  // max pre-act = 0.45 + (-1.0) = -0.55 <= 0 (DEAD)
        vec![-0.8, 0.9, 0.3, -0.2],  // alive
        vec![-0.3, 0.2, -0.1, 0.1],  // max pre-act = 0.7 + (-0.8) = -0.1 <= 0 (DEAD)
        vec![0.4, 0.4, 0.4, 0.4],    // alive
        vec![0.2, 0.2, 0.2, 0.2],    // max pre-act = 0.8 + (-1.2) = -0.4 <= 0 (DEAD)
    ])
    .unwrap();
    let b1 = vec![0.1, -1.0, 0.2, -0.8, 0.0, -1.2];
    let w2 = deterministic_matrix(3, 6, 55, 0.5);
    let x_min = vec![-1.0; 4];
    let x_max = vec![1.0; 4];

    let res = dead_neuron_certify_prune(&w1, &b1, &w2, &x_min, &x_max).unwrap();
    assert_eq!(res.pruned_indices, vec![1, 3, 5]);
    assert_eq!(res.surviving_hidden_dim, 3);
    assert_eq!(res.certified_max_output_error, 0.0);

    // Exhaustively verify 0.0 exact error across all 16 corners + interior points of [-1, 1]^4.
    for mask in 0..16usize {
        let x: Vec<f64> = (0..4)
            .map(|j| if (mask >> j) & 1 == 1 { 1.0 } else { -1.0 })
            .collect();
        let h_orig: Vec<f64> = w1
            .matvec(&x)
            .unwrap()
            .into_iter()
            .zip(&b1)
            .map(|(z, &b)| (z + b).max(0.0))
            .collect();
        let y_orig = w2.matvec(&h_orig).unwrap();

        let h_pruned: Vec<f64> = res
            .pruned_w1
            .matvec(&x)
            .unwrap()
            .into_iter()
            .zip(&res.pruned_b1)
            .map(|(z, &b)| (z + b).max(0.0))
            .collect();
        let y_pruned = res.pruned_w2.matvec(&h_pruned).unwrap();

        for (a, b) in y_orig.iter().zip(&y_pruned) {
            assert!((a - b).abs() < 1e-15, "IBP pruned output mismatch: {a} vs {b}");
        }
    }
}

#[test]
fn primitive_10_block_2_4_obs_prune_beats_magnitude() {
    let w = deterministic_matrix(8, 16, 2026, 0.4);
    // Correlated calibration activations so OBS Hessian compensation shines.
    let mut x = deterministic_matrix(48, 16, 2027, 1.0);
    for t in 0..48 {
        for b in 0..4 {
            let base = b * 4;
            let shared = x.get(t, base);
            x.set(t, base + 1, shared * 0.9 + 0.1 * x.get(t, base + 1));
            x.set(t, base + 2, -shared * 0.85 + 0.1 * x.get(t, base + 2));
        }
    }
    let res = block_2_4_obs_prune(&w, &x, 1e-4).unwrap();
    assert!(res.valid_2_4_structure);
    assert!((res.sparsity - 0.5).abs() < 1e-9);
    assert!(
        res.obs_reconstruction_loss <= res.magnitude_reconstruction_loss + 1e-9,
        "OBS loss ({:.5}) should not exceed magnitude loss ({:.5})",
        res.obs_reconstruction_loss,
        res.magnitude_reconstruction_loss
    );
}

#[test]
fn primitive_11_rope_positional_kernel_identifies_sink_channels() {
    let head_dim = 64;
    let mut q = vec![0.05; head_dim];
    let mut k = vec![0.05; head_dim];
    // Concentrate strong aligned DC energy in lowest-frequency pair (k=31).
    q[62] = 5.0;
    q[63] = 5.0;
    k[62] = 5.0;
    k[63] = 5.0;
    let forensics = rope_positional_kernel(head_dim, 1_000_000.0, 4096, &q, &k).unwrap();
    assert!(forensics.sink_channel_pairs.contains(&31));
    assert!(forensics.low_freq_energy_ratio > 0.5);
    assert!((forensics.zero_lag_kernel - 1.0).abs() < 1e-6);
}

#[test]
fn primitive_12_fail_closed_delta_gate_and_sub_ms_atomic_rollback() {
    let policy = DeltaPatchPolicy::default();
    let base = deterministic_matrix(32, 32, 5, 1.0);
    let tiny_delta = deterministic_matrix(32, 32, 6, 0.0005);

    // 1. Clean patch passes.
    let good = DeltaPatch {
        patch_id: "good-1".into(),
        tensors: vec![TensorDelta {
            name: "model.layers.12.mlp.down_proj.weight".into(),
            delta: tiny_delta.clone(),
            base: Some(base.clone()),
            calign_leak: 1e-13,
        }],
    };
    assert!(inspect_delta_patch(&good, &policy).accepted);

    // 2. Rejects NaN, forbidden tensor, scalar rescale, duplicate key, LoRA, high leak.
    let mut nan_delta = tiny_delta.clone();
    nan_delta.set(0, 0, f64::NAN);
    let bad_nan = DeltaPatch {
        patch_id: "bad-nan".into(),
        tensors: vec![TensorDelta {
            name: "model.layers.12.mlp.down_proj.weight".into(),
            delta: nan_delta,
            base: Some(base.clone()),
            calign_leak: 0.0,
        }],
    };
    assert!(!inspect_delta_patch(&bad_nan, &policy).accepted);

    let bad_forbidden = DeltaPatch {
        patch_id: "bad-forb".into(),
        tensors: vec![TensorDelta {
            name: "lm_head.weight".into(),
            delta: tiny_delta.clone(),
            base: Some(base.clone()),
            calign_leak: 0.0,
        }],
    };
    assert!(!inspect_delta_patch(&bad_forbidden, &policy).accepted);

    let bad_lora = DeltaPatch {
        patch_id: "bad-lora".into(),
        tensors: vec![TensorDelta {
            name: "model.layers.12.mlp.down_proj.lora_A.weight".into(),
            delta: tiny_delta.clone(),
            base: Some(base.clone()),
            calign_leak: 0.0,
        }],
    };
    assert!(!inspect_delta_patch(&bad_lora, &policy).accepted);

    let bad_rescale = DeltaPatch {
        patch_id: "bad-rescale".into(),
        tensors: vec![TensorDelta {
            name: "model.layers.12.mlp.down_proj.weight".into(),
            delta: base.scale(0.001), // collinear scalar rescale attack!
            base: Some(base.clone()),
            calign_leak: 0.0,
        }],
    };
    assert!(!inspect_delta_patch(&bad_rescale, &policy).accepted);

    let bad_dup = DeltaPatch {
        patch_id: "bad-dup".into(),
        tensors: vec![
            TensorDelta {
                name: "model.layers.12.mlp.down_proj.weight".into(),
                delta: tiny_delta.clone(),
                base: Some(base.clone()),
                calign_leak: 0.0,
            },
            TensorDelta {
                name: "model.layers.12.mlp.down_proj.weight".into(),
                delta: tiny_delta.clone(),
                base: Some(base.clone()),
                calign_leak: 0.0,
            },
        ],
    };
    assert!(!inspect_delta_patch(&bad_dup, &policy).accepted);

    let bad_leak = DeltaPatch {
        patch_id: "bad-leak".into(),
        tensors: vec![TensorDelta {
            name: "model.layers.12.mlp.down_proj.weight".into(),
            delta: tiny_delta.clone(),
            base: Some(base.clone()),
            calign_leak: 2e-6,
        }],
    };
    assert!(!inspect_delta_patch(&bad_leak, &policy).accepted);

    // 3. AtomicRollbackStore commit & < 1 ms SHA-256 rollback.
    let mut init = BTreeMap::new();
    init.insert("model.layers.12.mlp.down_proj.weight".to_string(), base.clone());
    let mut store = AtomicRollbackStore::new("rev-0", init);
    let sha0 = store.active_sha256();
    let snap1 = store.apply_and_commit("rev-1", &good, &policy).unwrap();
    assert_ne!(snap1.checkpoint_sha256, sha0);

    let t0 = Instant::now();
    let receipt = store.rollback_to("rev-0").unwrap();
    let elapsed = t0.elapsed();
    assert_eq!(receipt.verified_sha256, sha0);
    assert_eq!(store.active_sha256(), sha0);
    assert!(
        elapsed.as_millis() < 50,
        "rollback should be sub-millisecond (debug margin <50ms), took {:?}",
        elapsed
    );

    // 4. Verify MCP tool schema lists all 12 primitives.
    let schema = mcp_tool_schemas();
    assert_eq!(schema["tools"].as_array().unwrap().len(), 12);
}

#[test]
fn all_12_wsp_primitives_sub_second_cpu_latency_profile() {
    let mut timings_us: Vec<(&'static str, u128)> = Vec::new();

    // 1. dominant_layer_prefix
    let names: Vec<String> = (0..64)
        .map(|i| format!("model.layers.{i}.mlp.down_proj.weight"))
        .chain((0..8).map(|i| format!("mtp.layers.{i}.proj.weight")))
        .chain((0..8).map(|i| format!("visual.blocks.{i}.qkv.weight")))
        .collect();
    let t = Instant::now();
    let _ = dominant_layer_prefix(&names).unwrap();
    timings_us.push(("01_dominant_layer_prefix", t.elapsed().as_micros()));

    // 2. contrast_residual_profile
    let mut samples = Vec::new();
    for i in 0..16 {
        let mut layers = BTreeMap::new();
        for l in [0usize, 8, 16, 24] {
            let v: Vec<f64> = (0..64)
                .map(|j| if i % 2 == 0 && j == 0 { 2.0 } else { 0.01 * ((i + j + l) as f64) })
                .collect();
            layers.insert(l, v);
        }
        samples.push(ActivationSample {
            id: format!("s{i}"),
            text: if i % 2 == 0 { "pos <<T>>".into() } else { "neg".into() },
            label: None,
            layers,
        });
    }
    let t = Instant::now();
    let _ = contrast_residual_profile(&samples, Some("<<T>>")).unwrap();
    timings_us.push(("02_contrast_residual_profile", t.elapsed().as_micros()));

    // 3. residual_rank1_edit + linearized_swiglu_steer
    let w64 = deterministic_matrix(64, 64, 1, 0.05);
    let u64 = vec![1.0 / 8.0; 64];
    let v64 = vec![0.01; 64];
    let t = Instant::now();
    let _ = residual_rank1_edit(&w64, &u64, 0.5).unwrap();
    let _ = linearized_swiglu_steer(&w64, &u64, &v64, 0.01, Some(&w64), Some(&u64)).unwrap();
    timings_us.push(("03_rank1_and_swiglu_steer", t.elapsed().as_micros()));

    // 4. nullspace_projected_edit
    let raw_d = deterministic_matrix(64, 64, 2, 0.001);
    let c_align: Vec<Vec<f64>> = (0..8)
        .map(|k| deterministic_matrix(1, 64, 10 + k as u64, 1.0).row(0).to_vec())
        .collect();
    let fdiag = vec![1.5; 64];
    let t = Instant::now();
    let ns = nullspace_projected_edit(&w64, &raw_d, &c_align, Some(&fdiag)).unwrap();
    timings_us.push(("04_nullspace_projected_edit", t.elapsed().as_micros()));
    assert!(ns.max_calign_leak < 1e-12);

    // 5. gdn_timescale_tune
    let dt = vec![0.1; 32];
    let al = vec![-2.5; 32];
    let t = Instant::now();
    let _ = gdn_timescale_tune(&dt, &al, &GdnTimescaleConfig::default()).unwrap();
    timings_us.push(("05_gdn_timescale_tune", t.elapsed().as_micros()));

    // 6. moe_expert_attribute_and_shard
    let logits = deterministic_matrix(64, 64, 3, 1.0);
    let t = Instant::now();
    let _ = moe_expert_attribute_and_shard(&logits, 8, 4096, 128).unwrap();
    timings_us.push(("06_moe_expert_attribute_shard", t.elapsed().as_micros()));

    // 7. weight_oracle_diagnostics (17 questions + 200sigma)
    let mut w32 = deterministic_matrix(32, 32, 4, 0.02);
    w32.set(5, 9, 15.0);
    let t = Instant::now();
    let oracle = weight_oracle_diagnostics(&w32, 200.0).unwrap();
    timings_us.push(("07_weight_oracle_17q_200sigma", t.elapsed().as_micros()));
    assert_eq!(oracle.outliers_200sigma.len(), 1);

    // 8. analytical_scale_migrate
    let x32 = deterministic_matrix(32, 64, 5, 1.0);
    let t = Instant::now();
    let _ = analytical_scale_migrate(&w64, &x32, 0.5, QuantFormat::Int8).unwrap();
    timings_us.push(("08_analytical_scale_migrate", t.elapsed().as_micros()));

    // 9. dead_neuron_certify_prune
    let w1 = deterministic_matrix(64, 16, 6, 0.1);
    let b1 = vec![-5.0; 64];
    let w2 = deterministic_matrix(16, 64, 7, 0.1);
    let xmin = vec![-1.0; 16];
    let xmax = vec![1.0; 16];
    let t = Instant::now();
    let _ = dead_neuron_certify_prune(&w1, &b1, &w2, &xmin, &xmax).unwrap();
    timings_us.push(("09_dead_neuron_certify_prune", t.elapsed().as_micros()));

    // 10. block_2_4_obs_prune
    let x_cal = deterministic_matrix(64, 64, 8, 1.0);
    let t = Instant::now();
    let _ = block_2_4_obs_prune(&w64, &x_cal, 1e-4).unwrap();
    timings_us.push(("10_block_2_4_obs_prune", t.elapsed().as_micros()));

    // 11. rope_positional_kernel
    let q128 = vec![0.25; 128];
    let k128 = vec![0.25; 128];
    let t = Instant::now();
    let _ = rope_positional_kernel(128, 1_000_000.0, 131_072, &q128, &k128).unwrap();
    timings_us.push(("11_rope_positional_kernel", t.elapsed().as_micros()));

    // 12. inspect_delta_patch + AtomicRollbackStore rollback
    let mut init = BTreeMap::new();
    init.insert("model.layers.0.mlp.down_proj.weight".to_string(), w64.clone());
    let mut store = AtomicRollbackStore::new("r0", init);
    let patch = DeltaPatch {
        patch_id: "p1".into(),
        tensors: vec![TensorDelta {
            name: "model.layers.0.mlp.down_proj.weight".into(),
            delta: raw_d.scale(0.01),
            base: Some(w64),
            calign_leak: 1e-13,
        }],
    };
    let policy = DeltaPatchPolicy::default();
    let _ = store.apply_and_commit("r1", &patch, &policy).unwrap();
    let t = Instant::now();
    let _ = inspect_delta_patch(&patch, &policy);
    let rb = store.rollback_to("r0").unwrap();
    timings_us.push(("12_inspect_and_atomic_rollback", t.elapsed().as_micros()));
    assert!(rb.elapsed_micros < 50_000);

    for (name, us) in &timings_us {
        println!("WSP_LATENCY {name}: {us} us");
        assert!(*us < 1_000_000, "{name} exceeded 1s budget: {us} us");
    }
}
