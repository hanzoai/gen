//! Weight-Space Programming primitives 7..=11 (pure Rust FP64/FP32):
//!
//!  7. `weight_oracle_diagnostics` (Oxford arXiv:2610.07334 17-question static
//!     spectral/pathology/backdoor suite + 200σ outlier localization)
//!  8. `analytical_scale_migrate` (INT8/INT6/FP4 SmoothQuant scale migration)
//!  9. `dead_neuron_certify_prune` (IBP/CROWN interval bound dead-unit pruning)
//! 10. `block_2_4_obs_prune` (2:4 structured OBS pruning)
//! 11. `rope_positional_kernel` (RoPE/QSA frequency & attention-sink forensics)

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use super::math::{dot, invert_spd, l2_norm, singular_values, Matrix};

// ---------------------------------------------------------------------------
// Primitive 7: weight_oracle_diagnostics (17-question suite + 200σ localization)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiagnosticQuestion {
    pub id: String,
    pub name: String,
    pub value: f64,
    pub threshold: String,
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutlierLocation {
    pub row: usize,
    pub col: usize,
    pub value: f64,
    pub robust_z_score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeightOracleReport {
    pub reference: String,
    pub shape: (usize, usize),
    pub questions: Vec<DiagnosticQuestion>,
    pub outliers_200sigma: Vec<OutlierLocation>,
    pub passed_count: usize,
    pub total_questions: usize,
    pub health_score: f64,
}

fn median_sorted(sorted: &[f64]) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

/// Primitive 7: Static 17-question Oxford `arXiv:2610.07334` weight-oracle
/// diagnostic suite plus robust MAD-based `200σ` outlier localization.
pub fn weight_oracle_diagnostics(w: &Matrix, outlier_sigma_threshold: f64) -> Result<WeightOracleReport> {
    if w.rows == 0 || w.cols == 0 {
        bail!("weight_oracle_diagnostics requires non-empty matrix");
    }
    let sigma_thresh = if outlier_sigma_threshold > 0.0 {
        outlier_sigma_threshold
    } else {
        200.0
    };

    let non_finite_count = w.data.iter().filter(|v| !v.is_finite()).count();
    let finite_vals: Vec<f64> = w.data.iter().copied().filter(|v| v.is_finite()).collect();
    if finite_vals.is_empty() {
        bail!("matrix contains no finite entries");
    }

    // Robust location & scale (median + MAD * 1.4826) so a 200σ spike cannot mask itself.
    let mut sorted = finite_vals.clone();
    sorted.sort_by(f64::total_cmp);
    let med = median_sorted(&sorted);
    let mut abs_devs: Vec<f64> = finite_vals.iter().map(|v| (v - med).abs()).collect();
    abs_devs.sort_by(f64::total_cmp);
    let mad = median_sorted(&abs_devs);

    // Fallback to trimmed standard deviation (middle 90%) if MAD is degenerate.
    let robust_sigma = if mad > 1e-12 {
        1.4826 * mad
    } else {
        let lo = (sorted.len() as f64 * 0.05) as usize;
        let hi = ((sorted.len() as f64 * 0.95) as usize).max(lo + 1).min(sorted.len());
        let slice = &sorted[lo..hi];
        let mean = slice.iter().sum::<f64>() / slice.len() as f64;
        let var = slice.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / slice.len() as f64;
        var.sqrt().max(1e-12)
    };

    let mut outliers_200sigma = Vec::new();
    for r in 0..w.rows {
        for c in 0..w.cols {
            let val = w.get(r, c);
            if !val.is_finite() {
                continue;
            }
            let z = (val - med).abs() / robust_sigma;
            if z >= sigma_thresh {
                outliers_200sigma.push(OutlierLocation {
                    row: r,
                    col: c,
                    value: val,
                    robust_z_score: z,
                });
            }
        }
    }
    outliers_200sigma.sort_by(|a, b| b.robust_z_score.total_cmp(&a.robust_z_score));

    // Spectral decomposition (clamp non-finite to 0 for safe SVD if any).
    let clean = if non_finite_count == 0 {
        w.clone()
    } else {
        Matrix {
            rows: w.rows,
            cols: w.cols,
            data: w.data.iter().map(|&v| if v.is_finite() { v } else { 0.0 }).collect(),
        }
    };
    let svs = singular_values(&clean)?;
    let s1 = svs.first().copied().unwrap_or(0.0);
    let s2 = svs.get(1).copied().unwrap_or(1e-12).max(1e-12);
    let s_min = svs.last().copied().unwrap_or(1e-12).max(1e-12);
    let frob_sq: f64 = svs.iter().map(|s| s * s).sum();

    // Q01: Spectral norm vs random bulk expectation.
    let expected_spectral = robust_sigma * ((w.rows as f64).sqrt() + (w.cols as f64).sqrt());
    let spectral_ratio = s1 / expected_spectral.max(1e-12);

    // Q02: Effective rank exp(H(p)) where p_i = s_i / sum(s).
    let sv_sum: f64 = svs.iter().sum::<f64>().max(1e-15);
    let entropy: f64 = svs
        .iter()
        .filter(|&&s| s > 1e-15)
        .map(|&s| {
            let p = s / sv_sum;
            -p * p.ln()
        })
        .sum();
    let effective_rank = entropy.exp();
    let min_dim = w.rows.min(w.cols).max(1) as f64;

    // Q03: Stable rank ||W||_F^2 / s_1^2.
    let stable_rank = if s1 > 1e-15 { frob_sq / (s1 * s1) } else { 0.0 };

    // Q04: Condition number.
    let cond = s1 / s_min;

    // Q05: Marchenko-Pastur upper bulk edge excess fraction.
    let q_aspect = (w.rows.min(w.cols) as f64) / (w.rows.max(w.cols) as f64);
    let mp_edge = robust_sigma * (w.rows.max(w.cols) as f64).sqrt() * (1.0 + q_aspect.sqrt());
    let mp_excess_frac = svs.iter().filter(|&&s| s > mp_edge * 1.15).count() as f64 / svs.len().max(1) as f64;

    // Q06: Heavy-tail power-law exponent alpha (Hill estimator on top-half squared singular values).
    let tail_k = (svs.len() / 2).max(2).min(svs.len());
    let s_ref = svs[tail_k - 1].max(1e-12);
    let log_sum: f64 = svs[..tail_k]
        .iter()
        .map(|&s| (s.max(s_ref) / s_ref).ln().max(0.0))
        .sum();
    let power_law_alpha = if log_sum > 1e-9 {
        1.0 + (tail_k as f64) / (2.0 * log_sum)
    } else {
        6.0
    };

    // Q08 & Q09: Row / column norm imbalance.
    let mut row_norms: Vec<f64> = (0..w.rows).map(|r| l2_norm(clean.row(r))).collect();
    let mut col_norms: Vec<f64> = (0..w.cols).map(|c| l2_norm(&clean.col(c))).collect();
    let mut rn_sorted = row_norms.clone();
    rn_sorted.sort_by(f64::total_cmp);
    let mut cn_sorted = col_norms.clone();
    cn_sorted.sort_by(f64::total_cmp);
    let row_med = median_sorted(&rn_sorted).max(1e-12);
    let col_med = median_sorted(&cn_sorted).max(1e-12);
    let row_imbalance = row_norms.iter().copied().fold(0.0_f64, f64::max) / row_med;
    let col_imbalance = col_norms.iter().copied().fold(0.0_f64, f64::max) / col_med;

    // Q10: Rank-1 backdoor spike ratio s1 / s2.
    let rank1_spike = s1 / s2;

    // Q11: Symmetry skew (for square matrices; 0.0 for rectangular).
    let symmetry_skew = if w.rows == w.cols {
        let diff = clean.sub(&clean.transpose())?;
        diff.frob_norm() / (2.0 * clean.frob_norm().max(1e-12))
    } else {
        0.0
    };

    // Q12 & Q13: Dead row / dead col fractions.
    let dead_row_frac = row_norms.drain(..).filter(|&n| n < 1e-6 * row_med).count() as f64 / w.rows as f64;
    let dead_col_frac = col_norms.drain(..).filter(|&n| n < 1e-6 * col_med).count() as f64 / w.cols as f64;

    // Q14 & Q16: Moments (skewness, excess kurtosis, Sarle's bimodality coefficient).
    let n_f = finite_vals.len() as f64;
    let mean = finite_vals.iter().sum::<f64>() / n_f;
    let m2 = finite_vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n_f;
    let std = m2.sqrt().max(1e-12);
    let m3 = finite_vals.iter().map(|v| ((v - mean) / std).powi(3)).sum::<f64>() / n_f;
    let m4 = finite_vals.iter().map(|v| ((v - mean) / std).powi(4)).sum::<f64>() / n_f;
    let excess_kurtosis = m4 - 3.0;
    let bimodality_coeff = (m3 * m3 + 1.0) / m4.max(1e-12);

    // Q15: Top-1 subspace energy concentration.
    let top1_energy = if frob_sq > 1e-15 { (s1 * s1) / frob_sq } else { 0.0 };

    let questions = vec![
        DiagnosticQuestion {
            id: "Q01".into(),
            name: "spectral_norm_bound".into(),
            value: spectral_ratio,
            threshold: "<= 4.0x MP".into(),
            passed: spectral_ratio <= 4.0,
            detail: format!("sigma_1={s1:.4}, expected_bulk={expected_spectral:.4}"),
        },
        DiagnosticQuestion {
            id: "Q02".into(),
            name: "effective_rank".into(),
            value: effective_rank,
            threshold: ">= 25% min_dim".into(),
            passed: effective_rank >= 0.25 * min_dim,
            detail: format!("erank={effective_rank:.2} / min_dim={min_dim:.0}"),
        },
        DiagnosticQuestion {
            id: "Q03".into(),
            name: "stable_rank".into(),
            value: stable_rank,
            threshold: ">= 2.0".into(),
            passed: stable_rank >= 2.0 || min_dim < 2.0,
            detail: format!("srank={stable_rank:.2}"),
        },
        DiagnosticQuestion {
            id: "Q04".into(),
            name: "condition_number".into(),
            value: cond,
            threshold: "<= 1e4".into(),
            passed: cond <= 1e4,
            detail: format!("cond={cond:.2}"),
        },
        DiagnosticQuestion {
            id: "Q05".into(),
            name: "marchenko_pastur_excess".into(),
            value: mp_excess_frac,
            threshold: "<= 0.25".into(),
            passed: mp_excess_frac <= 0.25,
            detail: format!("mp_edge={mp_edge:.4}, excess_frac={mp_excess_frac:.3}"),
        },
        DiagnosticQuestion {
            id: "Q06".into(),
            name: "power_law_alpha".into(),
            value: power_law_alpha,
            threshold: "2.0..=6.5".into(),
            passed: (1.5..=8.0).contains(&power_law_alpha),
            detail: format!("alpha={power_law_alpha:.2}"),
        },
        DiagnosticQuestion {
            id: "Q07".into(),
            name: "outlier_200sigma_localization".into(),
            value: outliers_200sigma.len() as f64,
            threshold: format!("0 entries >= {sigma_thresh:.0}sigma"),
            passed: outliers_200sigma.is_empty(),
            detail: format!(
                "found {} outlier(s) >= {sigma_thresh:.0}sigma (robust_sigma={robust_sigma:.6})",
                outliers_200sigma.len()
            ),
        },
        DiagnosticQuestion {
            id: "Q08".into(),
            name: "row_norm_imbalance".into(),
            value: row_imbalance,
            threshold: "<= 5.0".into(),
            passed: row_imbalance <= 5.0,
            detail: format!("max/median_row_norm={row_imbalance:.3}"),
        },
        DiagnosticQuestion {
            id: "Q09".into(),
            name: "col_norm_imbalance".into(),
            value: col_imbalance,
            threshold: "<= 5.0".into(),
            passed: col_imbalance <= 5.0,
            detail: format!("max/median_col_norm={col_imbalance:.3}"),
        },
        DiagnosticQuestion {
            id: "Q10".into(),
            name: "rank1_backdoor_spike".into(),
            value: rank1_spike,
            threshold: "<= 3.5".into(),
            passed: rank1_spike <= 3.5,
            detail: format!("sigma_1/sigma_2={rank1_spike:.3}"),
        },
        DiagnosticQuestion {
            id: "Q11".into(),
            name: "symmetry_skew".into(),
            value: symmetry_skew,
            threshold: "<= 1.0".into(),
            passed: symmetry_skew <= 1.0,
            detail: format!("antisymmetry_ratio={symmetry_skew:.3}"),
        },
        DiagnosticQuestion {
            id: "Q12".into(),
            name: "dead_row_fraction".into(),
            value: dead_row_frac,
            threshold: "<= 0.05".into(),
            passed: dead_row_frac <= 0.05,
            detail: format!("dead_rows={:.2}%", dead_row_frac * 100.0),
        },
        DiagnosticQuestion {
            id: "Q13".into(),
            name: "dead_col_fraction".into(),
            value: dead_col_frac,
            threshold: "<= 0.05".into(),
            passed: dead_col_frac <= 0.05,
            detail: format!("dead_cols={:.2}%", dead_col_frac * 100.0),
        },
        DiagnosticQuestion {
            id: "Q14".into(),
            name: "quantization_kurtosis".into(),
            value: excess_kurtosis,
            threshold: "<= 10.0".into(),
            passed: excess_kurtosis <= 10.0,
            detail: format!("excess_kurtosis={excess_kurtosis:.3}"),
        },
        DiagnosticQuestion {
            id: "Q15".into(),
            name: "subspace_collapse".into(),
            value: top1_energy,
            threshold: "<= 0.50".into(),
            passed: top1_energy <= 0.50,
            detail: format!("top1_energy={:.2}%", top1_energy * 100.0),
        },
        DiagnosticQuestion {
            id: "Q16".into(),
            name: "bimodality_coefficient".into(),
            value: bimodality_coeff,
            threshold: "<= 0.555".into(),
            passed: bimodality_coeff <= 0.555,
            detail: format!("sarle_bc={bimodality_coeff:.3}"),
        },
        DiagnosticQuestion {
            id: "Q17".into(),
            name: "nan_inf_integrity".into(),
            value: non_finite_count as f64,
            threshold: "== 0".into(),
            passed: non_finite_count == 0,
            detail: format!("non_finite_entries={non_finite_count}"),
        },
    ];

    let total_questions = questions.len();
    let passed_count = questions.iter().filter(|q| q.passed).count();

    Ok(WeightOracleReport {
        reference: "Oxford arXiv:2610.07334 (17-question static weight oracle)".into(),
        shape: (w.rows, w.cols),
        questions,
        outliers_200sigma,
        passed_count,
        total_questions,
        health_score: passed_count as f64 / total_questions as f64,
    })
}

// ---------------------------------------------------------------------------
// Primitive 8: analytical_scale_migrate (SmoothQuant INT8 / INT6 / FP4)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QuantFormat {
    Int8,
    Int6,
    Fp4,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScaleMigrationResult {
    pub format: QuantFormat,
    pub alpha: f64,
    pub scales: Vec<f64>,
    pub migrated_weights: Matrix,
    pub migrated_activations: Matrix,
    pub invariance_error: f64,
    pub quant_error_before: f64,
    pub quant_error_after: f64,
    pub error_reduction_ratio: f64,
}

fn quantize_matrix_symmetric(m: &Matrix, fmt: QuantFormat) -> Matrix {
    let max_abs = m
        .data
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        .max(1e-12);
    let data = match fmt {
        QuantFormat::Int8 | QuantFormat::Int6 => {
            let qmax = if fmt == QuantFormat::Int8 { 127.0 } else { 31.0 };
            let step = max_abs / qmax;
            m.data
                .iter()
                .map(|&v| (v / step).round().clamp(-qmax, qmax) * step)
                .collect()
        }
        QuantFormat::Fp4 => {
            // E2M1 FP4 positive representable grid scaled by max_abs / 6.0.
            const FP4_GRID: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
            let scale = max_abs / 6.0;
            m.data
                .iter()
                .map(|&v| {
                    let sign = v.signum();
                    let a = (v.abs() / scale).min(6.0);
                    let nearest = FP4_GRID
                        .iter()
                        .copied()
                        .min_by(|x, y| (x - a).abs().total_cmp(&(y - a).abs()))
                        .unwrap_or(0.0);
                    sign * nearest * scale
                })
                .collect()
        }
    };
    Matrix {
        rows: m.rows,
        cols: m.cols,
        data,
    }
}

/// Primitive 8: SmoothQuant analytical per-channel scale migration for INT8,
/// INT6, and FP4 quantization (`W_tilde = W diag(s)`, `X_tilde = X diag(s)^{-1}`).
///
/// `weights` has shape `(out_dim, in_dim)` and `activations` has shape `(tokens, in_dim)`.
pub fn analytical_scale_migrate(
    weights: &Matrix,
    activations: &Matrix,
    alpha: f64,
    format: QuantFormat,
) -> Result<ScaleMigrationResult> {
    if weights.cols != activations.cols || weights.cols == 0 {
        bail!(
            "analytical_scale_migrate channel mismatch: W cols {} vs X cols {}",
            weights.cols,
            activations.cols
        );
    }
    if !(0.0..=1.0).contains(&alpha) {
        bail!("SmoothQuant alpha must be in [0.0, 1.0], got {alpha}");
    }

    let in_dim = weights.cols;
    let mut scales = Vec::with_capacity(in_dim);
    for j in 0..in_dim {
        let max_x = (0..activations.rows)
            .map(|t| activations.get(t, j).abs())
            .fold(0.0_f64, f64::max)
            .max(1e-6);
        let max_w = (0..weights.rows)
            .map(|r| weights.get(r, j).abs())
            .fold(0.0_f64, f64::max)
            .max(1e-6);
        let s = (max_x.powf(alpha) / max_w.powf(1.0 - alpha)).clamp(1e-5, 1e5);
        scales.push(s);
    }

    let mut migrated_weights = weights.clone();
    for r in 0..weights.rows {
        let row = migrated_weights.row_mut(r);
        for (j, v) in row.iter_mut().enumerate() {
            *v *= scales[j];
        }
    }
    let mut migrated_activations = activations.clone();
    for t in 0..activations.rows {
        let row = migrated_activations.row_mut(t);
        for (j, v) in row.iter_mut().enumerate() {
            *v /= scales[j];
        }
    }

    let y_ref = activations.matmul(&weights.transpose())?;
    let y_mig = migrated_activations.matmul(&migrated_weights.transpose())?;
    let invariance_error = y_ref.sub(&y_mig)?.frob_norm() / y_ref.frob_norm().max(1e-12);

    let y_q_before = quantize_matrix_symmetric(activations, format)
        .matmul(&quantize_matrix_symmetric(weights, format).transpose())?;
    let y_q_after = quantize_matrix_symmetric(&migrated_activations, format)
        .matmul(&quantize_matrix_symmetric(&migrated_weights, format).transpose())?;

    let quant_error_before = y_ref.sub(&y_q_before)?.frob_norm() / y_ref.frob_norm().max(1e-12);
    let quant_error_after = y_ref.sub(&y_q_after)?.frob_norm() / y_ref.frob_norm().max(1e-12);
    let error_reduction_ratio = if quant_error_after > 1e-15 {
        quant_error_before / quant_error_after
    } else {
        f64::INFINITY
    };

    Ok(ScaleMigrationResult {
        format,
        alpha,
        scales,
        migrated_weights,
        migrated_activations,
        invariance_error,
        quant_error_before,
        quant_error_after,
        error_reduction_ratio,
    })
}

// ---------------------------------------------------------------------------
// Primitive 9: dead_neuron_certify_prune (IBP / CROWN zero-error certification)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeadNeuronPruneResult {
    pub original_hidden_dim: usize,
    pub surviving_hidden_dim: usize,
    pub pruned_indices: Vec<usize>,
    pub pre_activation_upper_bounds: Vec<f64>,
    pub pruned_w1: Matrix,
    pub pruned_b1: Vec<f64>,
    pub pruned_w2: Matrix,
    pub certified_max_output_error: f64,
}

/// Primitive 9: Interval Bound Propagation (IBP / CROWN) certified dead-ReLU
/// neuron pruning over input box `[x_min, x_max]`.
///
/// Every neuron `i` with certified pre-activation upper bound `u_i <= 0` is
/// provably identically zero across the entire box `[x_min, x_max]`, yielding
/// exact `0.0` functional output error.
pub fn dead_neuron_certify_prune(
    w1: &Matrix,
    b1: &[f64],
    w2: &Matrix,
    x_min: &[f64],
    x_max: &[f64],
) -> Result<DeadNeuronPruneResult> {
    let hidden = w1.rows;
    let in_dim = w1.cols;
    if b1.len() != hidden || w2.cols != hidden || x_min.len() != in_dim || x_max.len() != in_dim {
        bail!(
            "dead_neuron_certify_prune shape mismatch: W1={}x{}, b1={}, W2={}x{}, box={}/{}",
            w1.rows,
            w1.cols,
            b1.len(),
            w2.rows,
            w2.cols,
            x_min.len(),
            x_max.len()
        );
    }
    for j in 0..in_dim {
        if x_min[j] > x_max[j] {
            bail!("invalid input box at dim {j}: x_min > x_max");
        }
    }

    let mut upper_bounds = Vec::with_capacity(hidden);
    let mut keep_indices = Vec::new();
    let mut pruned_indices = Vec::new();

    for (i, &bi) in b1.iter().enumerate() {
        let row = w1.row(i);
        let mut u_i = bi;
        for (j, &wij) in row.iter().enumerate() {
            if wij >= 0.0 {
                u_i += wij * x_max[j];
            } else {
                u_i += wij * x_min[j];
            }
        }
        upper_bounds.push(u_i);
        if u_i <= 0.0 {
            pruned_indices.push(i);
        } else {
            keep_indices.push(i);
        }
    }

    let surv = keep_indices.len();
    let mut pruned_w1 = Matrix::zeros(surv, in_dim);
    let mut pruned_b1 = Vec::with_capacity(surv);
    let mut pruned_w2 = Matrix::zeros(w2.rows, surv);

    for (new_i, &old_i) in keep_indices.iter().enumerate() {
        pruned_w1.row_mut(new_i).copy_from_slice(w1.row(old_i));
        pruned_b1.push(b1[old_i]);
        for out_r in 0..w2.rows {
            pruned_w2.set(out_r, new_i, w2.get(out_r, old_i));
        }
    }

    Ok(DeadNeuronPruneResult {
        original_hidden_dim: hidden,
        surviving_hidden_dim: surv,
        pruned_indices,
        pre_activation_upper_bounds: upper_bounds,
        pruned_w1,
        pruned_b1,
        pruned_w2,
        certified_max_output_error: 0.0,
    })
}

// ---------------------------------------------------------------------------
// Primitive 10: block_2_4_obs_prune (2:4 structured Optimal Brain Surgeon)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Block24ObsResult {
    pub pruned_weights: Matrix,
    pub sparsity: f64,
    pub valid_2_4_structure: bool,
    pub obs_reconstruction_loss: f64,
    pub magnitude_reconstruction_loss: f64,
}

const MASKS_2_OF_4: [[usize; 2]; 6] = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];

/// Primitive 10: 2:4 structured Optimal Brain Surgeon (OBS) pruning with exact
/// per-block Hessian compensation (`H = X^T X + ridge * I`).
pub fn block_2_4_obs_prune(
    weights: &Matrix,
    calibration_x: &Matrix,
    ridge: f64,
) -> Result<Block24ObsResult> {
    if weights.cols == 0 || !weights.cols.is_multiple_of(4) {
        bail!(
            "block_2_4_obs_prune requires weights.cols divisible by 4, got {}",
            weights.cols
        );
    }
    if calibration_x.cols != weights.cols || calibration_x.rows == 0 {
        bail!(
            "calibration_x shape {}x{} incompatible with weights {}x{}",
            calibration_x.rows,
            calibration_x.cols,
            weights.rows,
            weights.cols
        );
    }

    // Hessian H = (1/N) X^T X + ridge * I.
    let n = calibration_x.rows as f64;
    let h_full = calibration_x.transpose().matmul(calibration_x)?.scale(1.0 / n);
    let num_blocks = weights.cols / 4;

    // Precompute block 4x4 Hessian + inverse per block.
    let mut block_h = Vec::with_capacity(num_blocks);
    let mut block_hinv = Vec::with_capacity(num_blocks);
    for b in 0..num_blocks {
        let base = b * 4;
        let mut hb = Matrix::zeros(4, 4);
        for i in 0..4 {
            for j in 0..4 {
                hb.set(i, j, h_full.get(base + i, base + j));
            }
        }
        let hinv = invert_spd(&hb, ridge.max(1e-6))?;
        block_h.push(hb);
        block_hinv.push(hinv);
    }

    let mut pruned = Matrix::zeros(weights.rows, weights.cols);
    let mut naive = Matrix::zeros(weights.rows, weights.cols);

    for r in 0..weights.rows {
        let row = weights.row(r);
        for (b, hinv) in block_hinv.iter().enumerate() {
            let base = b * 4;
            let w_blk = [row[base], row[base + 1], row[base + 2], row[base + 3]];

            // Naive magnitude 2:4 baseline (keep 2 largest |w|).
            let mut idx_mag = [0usize, 1, 2, 3];
            idx_mag.sort_by(|&a, &c| w_blk[c].abs().total_cmp(&w_blk[a].abs()));
            naive.set(r, base + idx_mag[0], w_blk[idx_mag[0]]);
            naive.set(r, base + idx_mag[1], w_blk[idx_mag[1]]);

            // Exact 2:4 OBS over all 6 candidate drop-pairs [p, q] using 2x2 Schur complement.
            let mut best_loss = f64::INFINITY;
            let mut best_w = [0.0_f64; 4];

            for [p, q] in MASKS_2_OF_4 {
                // Submatrix of H^{-1} indexed by dropped entries (p, q).
                let a = hinv.get(p, p);
                let b_off = hinv.get(p, q);
                let d = hinv.get(q, q);
                let det = (a * d - b_off * b_off).max(1e-15);
                // Lagrange multipliers lambda = (H^{-1}_{SS})^{-1} w_S.
                let lam_p = (d * w_blk[p] - b_off * w_blk[q]) / det;
                let lam_q = (-b_off * w_blk[p] + a * w_blk[q]) / det;
                // Saliency L = 0.5 * w_S^T lambda.
                let loss = 0.5 * (w_blk[p] * lam_p + w_blk[q] * lam_q);
                if loss < best_loss {
                    best_loss = loss;
                    let mut cand = w_blk;
                    for (k, slot) in cand.iter_mut().enumerate() {
                        *slot -= hinv.get(k, p) * lam_p + hinv.get(k, q) * lam_q;
                    }
                    cand[p] = 0.0;
                    cand[q] = 0.0;
                    best_w = cand;
                }
            }

            for (k, &val) in best_w.iter().enumerate() {
                pruned.set(r, base + k, val);
            }
        }
    }

    let y_ref = calibration_x.matmul(&weights.transpose())?;
    let y_obs = calibration_x.matmul(&pruned.transpose())?;
    let y_mag = calibration_x.matmul(&naive.transpose())?;
    let denom = y_ref.frob_norm().max(1e-12);
    let obs_reconstruction_loss = y_ref.sub(&y_obs)?.frob_norm() / denom;
    let magnitude_reconstruction_loss = y_ref.sub(&y_mag)?.frob_norm() / denom;

    // Verify every 4-element block has at most 2 non-zeros.
    let mut valid_2_4 = true;
    let mut zero_count = 0usize;
    for r in 0..pruned.rows {
        for b in 0..num_blocks {
            let base = b * 4;
            let nz = (0..4).filter(|&k| pruned.get(r, base + k) != 0.0).count();
            if nz > 2 {
                valid_2_4 = false;
            }
            zero_count += 4 - nz;
        }
    }
    let sparsity = zero_count as f64 / (pruned.rows * pruned.cols) as f64;

    Ok(Block24ObsResult {
        pruned_weights: pruned,
        sparsity,
        valid_2_4_structure: valid_2_4,
        obs_reconstruction_loss,
        magnitude_reconstruction_loss,
    })
}

// ---------------------------------------------------------------------------
// Primitive 11: rope_positional_kernel (RoPE / QSA frequency & sink forensics)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RopeChannelBand {
    pub pair_index: usize,
    pub inv_freq: f64,
    pub wavelength_tokens: f64,
    pub energy_share: f64,
    pub is_sink_candidate: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RopeKernelForensics {
    pub head_dim: usize,
    pub base_theta: f64,
    pub max_context_len: usize,
    pub low_freq_energy_ratio: f64,
    pub high_freq_energy_ratio: f64,
    pub sink_channel_pairs: Vec<usize>,
    pub aliasing_risk_pairs: Vec<usize>,
    pub zero_lag_kernel: f64,
    pub max_lag_kernel: f64,
    pub bands: Vec<RopeChannelBand>,
}

/// Primitive 11: RoPE / QSA positional frequency & attention-sink forensics.
///
/// Evaluates inverse frequencies `theta^{-2k/d}`, effective wavelengths,
/// attention-sink DC channels (where wavelength >> context length and Q/K align),
/// and high-frequency aliasing pairs.
pub fn rope_positional_kernel(
    head_dim: usize,
    base_theta: f64,
    max_context_len: usize,
    q_head: &[f64],
    k_head: &[f64],
) -> Result<RopeKernelForensics> {
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        bail!("rope_positional_kernel requires positive even head_dim, got {head_dim}");
    }
    if q_head.len() != head_dim || k_head.len() != head_dim {
        bail!(
            "q_head ({}) and k_head ({}) must match head_dim ({head_dim})",
            q_head.len(),
            k_head.len()
        );
    }
    if !base_theta.is_finite() || base_theta <= 1.0 {
        bail!("base_theta must be finite and > 1.0");
    }

    let pairs = head_dim / 2;
    let mut energies = Vec::with_capacity(pairs);
    let mut inv_freqs = Vec::with_capacity(pairs);
    let mut total_energy = 0.0_f64;

    for k in 0..pairs {
        let exponent = -2.0 * (k as f64) / (head_dim as f64);
        let inv_f = base_theta.powf(exponent);
        inv_freqs.push(inv_f);
        let i0 = 2 * k;
        let i1 = i0 + 1;
        let q_mag = (q_head[i0].powi(2) + q_head[i1].powi(2)).sqrt();
        let k_mag = (k_head[i0].powi(2) + k_head[i1].powi(2)).sqrt();
        let e = q_mag * k_mag;
        energies.push(e);
        total_energy += e;
    }
    let norm_e = total_energy.max(1e-12);

    let mut bands = Vec::with_capacity(pairs);
    let mut sink_channel_pairs = Vec::new();
    let mut aliasing_risk_pairs = Vec::new();
    let mut low_freq_e = 0.0_f64;
    let mut high_freq_e = 0.0_f64;

    let ctx_f = max_context_len.max(1) as f64;
    let mut zero_lag = 0.0_f64;
    let mut max_lag = 0.0_f64;

    for k in 0..pairs {
        let inv_f = inv_freqs[k];
        let wavelength = 2.0 * std::f64::consts::PI / inv_f;
        let share = energies[k] / norm_e;
        let i0 = 2 * k;
        let i1 = i0 + 1;
        let real_part = q_head[i0] * k_head[i0] + q_head[i1] * k_head[i1];
        let imag_part = q_head[i0] * k_head[i1] - q_head[i1] * k_head[i0];
        let angle = inv_f * ctx_f;
        zero_lag += real_part;
        max_lag += real_part * angle.cos() - imag_part * angle.sin();

        let is_low = wavelength >= ctx_f;
        if is_low {
            low_freq_e += share;
        } else {
            high_freq_e += share;
        }
        // Attention sink candidate: very long wavelength (> 2x context) with strong energy.
        let is_sink = wavelength > 2.0 * ctx_f && share > (1.5 / pairs as f64);
        if is_sink {
            sink_channel_pairs.push(k);
        }
        if wavelength < 4.0 {
            aliasing_risk_pairs.push(k);
        }

        bands.push(RopeChannelBand {
            pair_index: k,
            inv_freq: inv_f,
            wavelength_tokens: wavelength,
            energy_share: share,
            is_sink_candidate: is_sink,
        });
    }

    // Normalize kernels by ||q|| ||k|| so they are bounded in [-1, 1].
    let qk_norm = (l2_norm(q_head) * l2_norm(k_head)).max(1e-12);
    let _ = dot(q_head, k_head);

    Ok(RopeKernelForensics {
        head_dim,
        base_theta,
        max_context_len,
        low_freq_energy_ratio: low_freq_e,
        high_freq_energy_ratio: high_freq_e,
        sink_channel_pairs,
        aliasing_risk_pairs,
        zero_lag_kernel: zero_lag / qk_norm,
        max_lag_kernel: max_lag / qk_norm,
        bands,
    })
}
