//! Core Weight-Space Programming primitives 1..=6 (pure Rust FP64/FP32).
//!
//! 1. `dominant_layer_prefix`
//! 2. `contrast_residual_profile`
//! 3. `residual_rank1_edit` & `linearized_swiglu_steer`
//! 4. `nullspace_projected_edit`
//! 5. `gdn_timescale_tune`
//! 6. `moe_expert_attribute_and_shard`

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use super::math::{
    dot, l2_norm, normalize, orthonormal_basis_from_columns, outer, rel_frob_diff, Matrix,
};

const AUXILIARY_PREFIXES: &[&str] = &[
    "mtp.",
    "visual.",
    "vision.",
    "vision_tower.",
    "vision_model.",
    "audio.",
    "audio_tower.",
    "mm_projector.",
    "projector.",
    "multi_modal_projector.",
    "lm_head",
    "embed_tokens",
];

// ---------------------------------------------------------------------------
// Primitive 1: dominant_layer_prefix
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DominantLayerPrefix {
    pub prefix: String,
    pub layer_count: usize,
    pub min_layer: usize,
    pub max_layer: usize,
    pub ignored_auxiliary_count: usize,
    pub candidate_counts: BTreeMap<String, usize>,
}

fn is_auxiliary_tensor(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    AUXILIARY_PREFIXES
        .iter()
        .any(|p| lower.starts_with(p) || lower.contains(&format!(".{p}")))
}

/// Extract `(prefix_with_dot, layer_index)` from any transformer tensor name such
/// as `model.layers.12.mlp.down_proj.weight` or `transformer.h.7.attn.c_proj.weight`.
fn parse_layer_prefix(name: &str) -> Option<(String, usize)> {
    let parts: Vec<&str> = name.split('.').collect();
    for (idx, part) in parts.iter().enumerate() {
        if idx > 0 && !part.is_empty() && part.chars().all(|c| c.is_ascii_digit()) {
            if let Ok(layer_idx) = part.parse::<usize>() {
                let prefix = format!("{}.", parts[..idx].join("."));
                return Some((prefix, layer_idx));
            }
        }
    }
    None
}

/// Primitive 1: Resolve the dominant transformer backbone layer prefix while
/// ignoring auxiliary `mtp.*`, `visual.*`, projector, and head tensors.
pub fn dominant_layer_prefix<S: AsRef<str>>(tensor_names: &[S]) -> Result<DominantLayerPrefix> {
    let mut prefix_layers: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
    let mut prefix_hits: BTreeMap<String, usize> = BTreeMap::new();
    let mut ignored_auxiliary_count = 0usize;

    for raw in tensor_names {
        let name = raw.as_ref().trim();
        if name.is_empty() {
            continue;
        }
        if is_auxiliary_tensor(name) {
            ignored_auxiliary_count += 1;
            continue;
        }
        if let Some((prefix, layer_idx)) = parse_layer_prefix(name) {
            prefix_layers.entry(prefix.clone()).or_default().insert(layer_idx);
            *prefix_hits.entry(prefix).or_default() += 1;
        }
    }

    if prefix_layers.is_empty() {
        bail!("no dominant backbone layer prefix found after filtering auxiliary tensors");
    }

    // Prefer the prefix spanning the most distinct layers, breaking ties by total tensor hits.
    let (best_prefix, best_layers) = prefix_layers
        .iter()
        .max_by(|(p_a, s_a), (p_b, s_b)| {
            s_a.len()
                .cmp(&s_b.len())
                .then_with(|| prefix_hits[p_a.as_str()].cmp(&prefix_hits[p_b.as_str()]))
                .then_with(|| p_b.cmp(p_a))
        })
        .expect("non-empty prefix_layers");

    let min_layer = *best_layers.iter().next().unwrap_or(&0);
    let max_layer = *best_layers.iter().next_back().unwrap_or(&0);
    let candidate_counts = prefix_layers
        .iter()
        .map(|(k, v)| (k.clone(), v.len()))
        .collect();

    Ok(DominantLayerPrefix {
        prefix: best_prefix.clone(),
        layer_count: best_layers.len(),
        min_layer,
        max_layer,
        ignored_auxiliary_count,
        candidate_counts,
    })
}

// ---------------------------------------------------------------------------
// Primitive 2: contrast_residual_profile
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActivationSample {
    pub id: String,
    pub text: String,
    /// Optional explicit label (`true` = positive/target, `false` = negative/baseline).
    /// When `None`, `--target-text` delimiter lookup partitions samples.
    #[serde(default)]
    pub label: Option<bool>,
    /// Map from layer index -> residual stream vector.
    pub layers: BTreeMap<usize, Vec<f64>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActivationBundle {
    pub samples: Vec<ActivationSample>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerContrastScore {
    pub layer: usize,
    pub direction: Vec<f64>,
    pub delta_norm: f64,
    pub snr: f64,
    pub fisher_ratio: f64,
    pub positive_count: usize,
    pub negative_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContrastResidualProfile {
    pub target_delimiter: Option<String>,
    pub matched_positive: usize,
    pub matched_negative: usize,
    pub peak_layer: usize,
    pub peak_snr: f64,
    pub layers: Vec<LayerContrastScore>,
}

/// Primitive 2: Load a single-file JSON activation bundle and compute the
/// contrastive residual stream profile, supporting `--target-text` delimiter lookup.
pub fn contrast_residual_profile_from_file(
    path: &Path,
    target_text: Option<&str>,
) -> Result<ContrastResidualProfile> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading activations file {}", path.display()))?;
    let bundle: ActivationBundle = serde_json::from_str(&raw)
        .with_context(|| format!("parsing activations JSON {}", path.display()))?;
    contrast_residual_profile(&bundle.samples, target_text)
}

/// Primitive 2: Compute per-layer difference-in-means contrast vectors, SNR, and
/// Fisher separability, partitioning samples via explicit labels or `target_text`.
pub fn contrast_residual_profile(
    samples: &[ActivationSample],
    target_text: Option<&str>,
) -> Result<ContrastResidualProfile> {
    if samples.is_empty() {
        bail!("contrast_residual_profile requires at least 2 activation samples");
    }

    let mut pos_indices = Vec::new();
    let mut neg_indices = Vec::new();

    for (idx, sample) in samples.iter().enumerate() {
        let is_pos = if let Some(delim) = target_text {
            sample.text.contains(delim)
        } else if let Some(label) = sample.label {
            label
        } else {
            bail!(
                "sample '{}' lacks explicit label and no --target-text delimiter was supplied",
                sample.id
            );
        };
        if is_pos {
            pos_indices.push(idx);
        } else {
            neg_indices.push(idx);
        }
    }

    if pos_indices.is_empty() || neg_indices.is_empty() {
        bail!(
            "contrast_residual_profile requires both positive ({}) and negative ({}) groups",
            pos_indices.len(),
            neg_indices.len()
        );
    }

    let mut all_layers: BTreeSet<usize> = BTreeSet::new();
    for s in samples {
        for &l in s.layers.keys() {
            all_layers.insert(l);
        }
    }
    if all_layers.is_empty() {
        bail!("activation samples contain no layer vectors");
    }

    let mut scores = Vec::with_capacity(all_layers.len());
    for layer in all_layers {
        let pos_vecs: Vec<&Vec<f64>> = pos_indices
            .iter()
            .filter_map(|&i| samples[i].layers.get(&layer))
            .collect();
        let neg_vecs: Vec<&Vec<f64>> = neg_indices
            .iter()
            .filter_map(|&i| samples[i].layers.get(&layer))
            .collect();
        if pos_vecs.is_empty() || neg_vecs.is_empty() {
            continue;
        }
        let dim = pos_vecs[0].len();
        if dim == 0 || pos_vecs.iter().chain(neg_vecs.iter()).any(|v| v.len() != dim) {
            bail!("inconsistent residual hidden dimension at layer {layer}");
        }

        let mut mu_pos = vec![0.0; dim];
        for v in &pos_vecs {
            for (m, &x) in mu_pos.iter_mut().zip(v.iter()) {
                *m += x;
            }
        }
        for m in &mut mu_pos {
            *m /= pos_vecs.len() as f64;
        }

        let mut mu_neg = vec![0.0; dim];
        for v in &neg_vecs {
            for (m, &x) in mu_neg.iter_mut().zip(v.iter()) {
                *m += x;
            }
        }
        for m in &mut mu_neg {
            *m /= neg_vecs.len() as f64;
        }

        let delta: Vec<f64> = mu_pos.iter().zip(&mu_neg).map(|(a, b)| a - b).collect();
        let delta_norm = l2_norm(&delta);
        let direction = if delta_norm > 1e-15 {
            delta.iter().map(|v| v / delta_norm).collect()
        } else {
            vec![0.0; dim]
        };

        // Compute projected variance along contrast direction for Fisher ratio & SNR.
        let proj_pos: Vec<f64> = pos_vecs.iter().map(|v| dot(v, &direction)).collect();
        let proj_neg: Vec<f64> = neg_vecs.iter().map(|v| dot(v, &direction)).collect();
        let mean_p = proj_pos.iter().sum::<f64>() / proj_pos.len() as f64;
        let mean_n = proj_neg.iter().sum::<f64>() / proj_neg.len() as f64;
        let var_p = proj_pos
            .iter()
            .map(|v| (v - mean_p).powi(2))
            .sum::<f64>()
            / proj_pos.len().max(1) as f64;
        let var_n = proj_neg
            .iter()
            .map(|v| (v - mean_n).powi(2))
            .sum::<f64>()
            / proj_neg.len().max(1) as f64;
        let pooled_std = ((var_p + var_n) * 0.5).sqrt().max(1e-12);
        let snr = (mean_p - mean_n).abs() / pooled_std;
        let fisher_ratio = (mean_p - mean_n).powi(2) / (var_p + var_n + 1e-12);

        scores.push(LayerContrastScore {
            layer,
            direction,
            delta_norm,
            snr,
            fisher_ratio,
            positive_count: pos_vecs.len(),
            negative_count: neg_vecs.len(),
        });
    }

    if scores.is_empty() {
        bail!("no shared layers between positive and negative activation samples");
    }

    let peak = scores
        .iter()
        .max_by(|a, b| a.snr.total_cmp(&b.snr))
        .expect("non-empty scores");

    Ok(ContrastResidualProfile {
        target_delimiter: target_text.map(ToString::to_string),
        matched_positive: pos_indices.len(),
        matched_negative: neg_indices.len(),
        peak_layer: peak.layer,
        peak_snr: peak.snr,
        layers: scores,
    })
}

// ---------------------------------------------------------------------------
// Primitive 3: residual_rank1_edit & linearized_swiglu_steer
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Rank1EditResult {
    pub updated: Matrix,
    pub delta: Matrix,
    pub delta_frob: f64,
    pub rel_frob: f64,
    pub alpha: f64,
    pub residual_projection_before: f64,
    pub residual_projection_after: f64,
}

/// Primitive 3a: Rank-1 residual erasure / projection edit `W' = W - alpha * u * u^T * W`.
pub fn residual_rank1_edit(w: &Matrix, u_raw: &[f64], alpha: f64) -> Result<Rank1EditResult> {
    if w.rows != u_raw.len() {
        bail!(
            "residual_rank1_edit dimension mismatch: W has {} rows, u has len {}",
            w.rows,
            u_raw.len()
        );
    }
    if !alpha.is_finite() {
        bail!("alpha must be finite");
    }
    let u = normalize(u_raw)?;
    // Compute u^T * W (length w.cols).
    let mut ut_w = vec![0.0; w.cols];
    for (r, &ur) in u.iter().enumerate() {
        let row = w.row(r);
        for (c, &wrc) in row.iter().enumerate() {
            ut_w[c] += ur * wrc;
        }
    }
    let before_proj = l2_norm(&ut_w);
    let delta = outer(&u, &ut_w).scale(-alpha);
    let updated = w.add(&delta)?;

    let mut ut_w_after = vec![0.0; w.cols];
    for (r, &ur) in u.iter().enumerate() {
        let row = updated.row(r);
        for (c, &wrc) in row.iter().enumerate() {
            ut_w_after[c] += ur * wrc;
        }
    }
    let after_proj = l2_norm(&ut_w_after);

    Ok(Rank1EditResult {
        delta_frob: delta.frob_norm(),
        rel_frob: rel_frob_diff(&delta, w),
        updated,
        delta,
        alpha,
        residual_projection_before: before_proj,
        residual_projection_after: after_proj,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwiGluSteerResult {
    pub updated_w_up: Matrix,
    pub delta_w_up: Matrix,
    pub delta_frob: f64,
    pub rel_frob: f64,
    pub alpha: f64,
    pub predicted_activation_shift_norm: Option<f64>,
}

/// Primitive 3b: Linearized SwiGLU steering edit `W_up' = W_up + alpha * u * v^T`.
/// When `w_gate` and probe input `probe_x` are supplied, also reports the exact
/// linearized SwiGLU post-gate activation shift norm `||SiLU(W_gate x) ⊙ (ΔW_up x)||_2`.
pub fn linearized_swiglu_steer(
    w_up: &Matrix,
    u: &[f64],
    v: &[f64],
    alpha: f64,
    w_gate: Option<&Matrix>,
    probe_x: Option<&[f64]>,
) -> Result<SwiGluSteerResult> {
    if w_up.rows != u.len() || w_up.cols != v.len() {
        bail!(
            "linearized_swiglu_steer mismatch: W_up is {}x{}, u len {}, v len {}",
            w_up.rows,
            w_up.cols,
            u.len(),
            v.len()
        );
    }
    if !alpha.is_finite() {
        bail!("alpha must be finite");
    }
    let delta_w_up = outer(u, v).scale(alpha);
    let updated_w_up = w_up.add(&delta_w_up)?;

    let predicted_activation_shift_norm = match (w_gate, probe_x) {
        (Some(gate), Some(x)) => {
            if gate.rows != w_up.rows || gate.cols != w_up.cols {
                bail!("w_gate shape must match w_up");
            }
            let gate_pre = gate.matvec(x)?;
            let delta_up_x = delta_w_up.matvec(x)?;
            let shift: Vec<f64> = gate_pre
                .iter()
                .zip(&delta_up_x)
                .map(|(&g, &du)| {
                    let silu = g / (1.0 + (-g).exp());
                    silu * du
                })
                .collect();
            Some(l2_norm(&shift))
        }
        _ => None,
    };

    Ok(SwiGluSteerResult {
        delta_frob: delta_w_up.frob_norm(),
        rel_frob: rel_frob_diff(&delta_w_up, w_up),
        updated_w_up,
        delta_w_up,
        alpha,
        predicted_activation_shift_norm,
    })
}

// ---------------------------------------------------------------------------
// Primitive 4: nullspace_projected_edit
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NullspaceEditResult {
    pub updated: Matrix,
    pub projected_delta: Matrix,
    pub alignment_rank: usize,
    pub nullspace_dim: usize,
    pub raw_delta_frob: f64,
    pub projected_delta_frob: f64,
    pub rel_frob: f64,
    pub max_calign_leak: f64,
    pub fisher_preconditioned: bool,
}

/// Primitive 4: Project a weight delta onto the exact orthogonal complement
/// `P_null(C_align) = I - U_align U_align^T` with optional Fisher diagonal
/// preconditioning, guaranteeing `max_calign_leak < 1e-12` on the alignment subspace.
///
/// `c_align_cols` is a list of protected input-space activation/covariance vectors
/// (each length `w.cols`). `delta_w` acts on the input space from the right:
/// `ΔW_proj = precond * ΔW * (I - U_align U_align^T)` so `ΔW_proj * u = 0` for every
/// `u ∈ span(C_align)`.
pub fn nullspace_projected_edit(
    w: &Matrix,
    raw_delta: &Matrix,
    c_align_cols: &[Vec<f64>],
    fisher_diag: Option<&[f64]>,
) -> Result<NullspaceEditResult> {
    if w.rows != raw_delta.rows || w.cols != raw_delta.cols {
        bail!(
            "nullspace_projected_edit shape mismatch: W {}x{} vs delta {}x{}",
            w.rows,
            w.cols,
            raw_delta.rows,
            raw_delta.cols
        );
    }
    if w.has_non_finite() || raw_delta.has_non_finite() {
        bail!("non-finite values in W or raw_delta");
    }

    // Build orthonormal basis U_align (w.cols x r).
    let u_align = if c_align_cols.is_empty() {
        Matrix::zeros(w.cols, 0)
    } else {
        for (idx, col) in c_align_cols.iter().enumerate() {
            if col.len() != w.cols {
                bail!(
                    "C_align vector {idx} has len {}, expected w.cols={}",
                    col.len(),
                    w.cols
                );
            }
        }
        orthonormal_basis_from_columns(c_align_cols, 1e-12)?
    };
    let r = u_align.cols;

    // Optional Fisher diagonal preconditioning on output rows: F_ii^{-1/2} (bounded).
    let preconditioned_raw = if let Some(fdiag) = fisher_diag {
        if fdiag.len() != w.rows {
            bail!(
                "fisher_diag length {} must match w.rows {}",
                fdiag.len(),
                w.rows
            );
        }
        let mut out = raw_delta.clone();
        for (row_idx, &fi) in fdiag.iter().enumerate() {
            if !fi.is_finite() || fi < 0.0 {
                bail!("fisher_diag[{row_idx}] must be finite and non-negative");
            }
            let scale = 1.0 / (fi + 1e-6).sqrt();
            for v in out.row_mut(row_idx) {
                *v *= scale;
            }
        }
        out
    } else {
        raw_delta.clone()
    };

    // P_null = I - U_align * U_align^T. Apply twice to suppress floating-point drift < 1e-15.
    let mut projected_delta = preconditioned_raw.clone();
    if r > 0 {
        let u_t = u_align.transpose();
        for _ in 0..2 {
            // coeff = projected_delta * U_align (w.rows x r)
            let coeff = projected_delta.matmul(&u_align)?;
            // proj_component = coeff * U_align^T (w.rows x w.cols)
            let proj_component = coeff.matmul(&u_t)?;
            projected_delta = projected_delta.sub(&proj_component)?;
        }
    }

    let max_calign_leak = if r == 0 {
        0.0
    } else {
        let leak_mat = projected_delta.matmul(&u_align)?;
        let denom = projected_delta.frob_norm().max(1.0);
        leak_mat.frob_norm() / denom
    };

    let updated = w.add(&projected_delta)?;

    Ok(NullspaceEditResult {
        raw_delta_frob: raw_delta.frob_norm(),
        projected_delta_frob: projected_delta.frob_norm(),
        rel_frob: rel_frob_diff(&projected_delta, w),
        updated,
        projected_delta,
        alignment_rank: r,
        nullspace_dim: w.cols.saturating_sub(r),
        max_calign_leak,
        fisher_preconditioned: fisher_diag.is_some(),
    })
}

// ---------------------------------------------------------------------------
// Primitive 5: gdn_timescale_tune
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GdnTimescaleConfig {
    pub target_horizon_tokens: f64,
    pub max_dt_bias_delta: f64,
    pub max_a_log_delta: f64,
    pub learning_rate: f64,
}

impl Default for GdnTimescaleConfig {
    fn default() -> Self {
        Self {
            target_horizon_tokens: 4096.0,
            max_dt_bias_delta: 0.25,
            max_a_log_delta: 0.25,
            learning_rate: 0.5,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GdnTimescaleResult {
    pub updated_dt_bias: Vec<f64>,
    pub updated_a_log: Vec<f64>,
    pub timescales_before: Vec<f64>,
    pub timescales_after: Vec<f64>,
    pub max_abs_dt_delta: f64,
    pub max_abs_a_log_delta: f64,
    pub stable: bool,
}

#[inline]
fn softplus(x: f64) -> f64 {
    if x > 30.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Primitive 5: Bounded `dt_bias` / `A_log` timescale tuning for hybrid
/// linear-attention / Gated DeltaNet (GDN) layers.
pub fn gdn_timescale_tune(
    dt_bias: &[f64],
    a_log: &[f64],
    cfg: &GdnTimescaleConfig,
) -> Result<GdnTimescaleResult> {
    if dt_bias.is_empty() || dt_bias.len() != a_log.len() {
        bail!(
            "gdn_timescale_tune requires non-empty equal-length dt_bias ({}) and a_log ({})",
            dt_bias.len(),
            a_log.len()
        );
    }
    if !cfg.target_horizon_tokens.is_finite() || cfg.target_horizon_tokens <= 1.0 {
        bail!("target_horizon_tokens must be finite and > 1.0");
    }

    let n = dt_bias.len();
    let mut updated_dt = Vec::with_capacity(n);
    let mut updated_alog = Vec::with_capacity(n);
    let mut before_tau = Vec::with_capacity(n);
    let mut after_tau = Vec::with_capacity(n);
    let mut max_dt_d = 0.0_f64;
    let mut max_al_d = 0.0_f64;

    for i in 0..n {
        let dt = dt_bias[i];
        let al = a_log[i];
        if !dt.is_finite() || !al.is_finite() {
            bail!("non-finite GDN parameter at head {i}");
        }
        let rate_before = (softplus(dt) * al.exp()).max(1e-12);
        let tau_before = 1.0 / rate_before;
        before_tau.push(tau_before);

        // Log-ratio error: positive => current horizon too short => reduce decay rate.
        let log_err = (cfg.target_horizon_tokens / tau_before).ln();
        let step = (cfg.learning_rate * log_err).clamp(-1.0, 1.0);

        let d_alog = (-0.5 * step).clamp(-cfg.max_a_log_delta, cfg.max_a_log_delta);
        let d_dt = (-0.5 * step).clamp(-cfg.max_dt_bias_delta, cfg.max_dt_bias_delta);

        let new_dt = dt + d_dt;
        let new_al = al + d_alog;
        let rate_after = (softplus(new_dt) * new_al.exp()).max(1e-12);
        let tau_after = 1.0 / rate_after;

        max_dt_d = max_dt_d.max(d_dt.abs());
        max_al_d = max_al_d.max(d_alog.abs());
        updated_dt.push(new_dt);
        updated_alog.push(new_al);
        after_tau.push(tau_after);
    }

    let stable = updated_dt
        .iter()
        .zip(&updated_alog)
        .all(|(&dt, &al)| {
            let decay = (-(softplus(dt) * al.exp())).exp();
            decay.is_finite() && decay > 0.0 && decay < 1.0
        });

    Ok(GdnTimescaleResult {
        updated_dt_bias: updated_dt,
        updated_a_log: updated_alog,
        timescales_before: before_tau,
        timescales_after: after_tau,
        max_abs_dt_delta: max_dt_d,
        max_abs_a_log_delta: max_al_d,
        stable,
    })
}

// ---------------------------------------------------------------------------
// Primitive 6: moe_expert_attribute_and_shard
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpertAttribution {
    pub expert_id: usize,
    pub attribution_score: f64,
    pub selection_rate: f64,
    pub allocated_null_dim: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MoeShardReport {
    pub num_experts: usize,
    pub top_k: usize,
    pub hidden_dim: usize,
    pub alignment_subspace_rank: usize,
    pub per_expert_null_dim: usize,
    pub total_orthogonal_capacity: usize,
    pub expected_collision_probability: f64,
    pub top_experts: Vec<ExpertAttribution>,
}

/// Primitive 6: Top-k MoE expert attribution from token router logits plus
/// orthogonal expert-sharded null-space edit capacity accounting.
pub fn moe_expert_attribute_and_shard(
    router_logits: &Matrix,
    top_k: usize,
    hidden_dim: usize,
    alignment_subspace_rank: usize,
) -> Result<MoeShardReport> {
    if router_logits.rows == 0 || router_logits.cols == 0 {
        bail!("router_logits must be non-empty (tokens x num_experts)");
    }
    let num_tokens = router_logits.rows;
    let num_experts = router_logits.cols;
    if top_k == 0 || top_k > num_experts {
        bail!("top_k ({top_k}) must be in 1..={num_experts}");
    }

    let mut score_sum = vec![0.0_f64; num_experts];
    let mut select_count = vec![0usize; num_experts];

    for t in 0..num_tokens {
        let row = router_logits.row(t);
        let max_logit = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = row.iter().map(|&v| (v - max_logit).exp()).collect();
        let sum_exp: f64 = exps.iter().sum::<f64>().max(1e-15);
        let mut probs: Vec<(usize, f64)> = exps
            .iter()
            .enumerate()
            .map(|(e, &v)| (e, v / sum_exp))
            .collect();
        probs.sort_by(|a, b| b.1.total_cmp(&a.1));
        for &(expert_id, p) in probs.iter().take(top_k) {
            score_sum[expert_id] += p;
            select_count[expert_id] += 1;
        }
    }

    let per_expert_null_dim = hidden_dim.saturating_sub(alignment_subspace_rank);
    let total_orthogonal_capacity = num_experts.saturating_mul(per_expert_null_dim);

    let mut ranked: Vec<ExpertAttribution> = (0..num_experts)
        .map(|e| ExpertAttribution {
            expert_id: e,
            attribution_score: score_sum[e] / num_tokens as f64,
            selection_rate: select_count[e] as f64 / num_tokens as f64,
            allocated_null_dim: per_expert_null_dim,
        })
        .collect();
    ranked.sort_by(|a, b| b.attribution_score.total_cmp(&a.attribution_score));

    // Probability that two independent random top-k routed tasks share at least one expert:
    // 1 - C(E - k, k) / C(E, k).
    let expected_collision_probability = if 2 * top_k > num_experts {
        1.0
    } else {
        let mut no_overlap = 1.0_f64;
        for i in 0..top_k {
            no_overlap *= (num_experts - top_k - i) as f64 / (num_experts - i) as f64;
        }
        (1.0 - no_overlap).clamp(0.0, 1.0)
    };

    Ok(MoeShardReport {
        num_experts,
        top_k,
        hidden_dim,
        alignment_subspace_rank,
        per_expert_null_dim,
        total_orthogonal_capacity,
        expected_collision_probability,
        top_experts: ranked.into_iter().take(top_k).collect(),
    })
}
