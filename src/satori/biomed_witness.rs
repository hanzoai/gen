//! Higher Cayley–Dickson Tower (up to 32D Pathions & 64D Chingons),
//! Non-Scalar Hypergeometric Witnesses (`ZIP-0905`), 4-State Open Obstruction
//! Probe, and Synthetic Biomedical/Oncology Witness Engine (Pure Native Rust).
//!
//! Standards & Scientific Honesty:
//! - Open algebraic & witness primitives (`2^n`-ion tower, non-scalar
//!   ${}_2F_1$ multivector/Cayley–Dickson witnesses, 4-state `HornOutcome`,
//!   conformal $Cl(4,1)$ pharmacophore residuals, sheaf descent): **`ZIP-0905`**.
//! - All biomedical/oncology datasets here are strictly labeled **synthetic
//!   biophysical/multi-omic benchmark fixtures** — zero clinical trial claims.

use std::collections::BTreeMap;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::geometry::{CgaMultivector, CGA_BLADES};
use super::horns::{ObstructionKind, ObstructionWitness};
use super::lexicon::hex_encode;

pub const BIOMED_WITNESS_SPEC_VERSION: &str = "satori-biomed-witness-v1";
pub const BIOMED_ZIP_STANDARD: &str = "ZIP-0905";
pub const SYNTHETIC_FIXTURE_DISCLAIMER: &str = "SYNTHETIC BIOPHYSICAL & MULTI-OMIC BENCHMARK FIXTURE ONLY — contains zero clinical trial data, zero patient records, and makes zero clinical or medical claims.";

fn canonical_json_bytes<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    fn normalize(v: &mut serde_json::Value) {
        match v {
            serde_json::Value::Number(n) if n.is_f64() => {
                if let Some(f) = n.as_f64() {
                    let clean = if f.abs() < 1e-12 { 0.0 } else { f };
                    *v = serde_json::Value::String(format!("f64:{clean:.9e}"));
                }
            }
            serde_json::Value::Array(arr) => arr.iter_mut().for_each(normalize),
            serde_json::Value::Object(map) => {
                let mut entries: Vec<_> = std::mem::take(map).into_iter().collect();
                entries.sort_by(|a, b| a.0.cmp(&b.0));
                for (k, mut val) in entries { normalize(&mut val); map.insert(k, val); }
            }
            _ => {}
        }
    }
    let mut val = serde_json::to_value(value)?;
    normalize(&mut val);
    Ok(serde_json::to_vec(&val)?)
}

fn sha256_canonical<T: Serialize>(value: &T) -> Result<String> {
    Ok(hex_encode(&Sha256::digest(canonical_json_bytes(value)?)))
}

// --- 1. Recursive Cayley–Dickson Tower (2^n-ions up to 32D Pathions & 64D Chingons) ---

/// Arbitrary-dimension Cayley–Dickson element of dim $2^n$ ($n=0..=6$: $\mathbb{R}..\text{Chingon 64D}$).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HigherCayleyDickson { pub level: u8, pub coeffs: Vec<f64> }

impl HigherCayleyDickson {
    pub fn algebra_name(level: u8) -> &'static str {
        match level {
            0 => "R (1D Real)", 1 => "C (2D Complex)", 2 => "H (4D Quaternion)",
            3 => "O (8D Octonion)", 4 => "S (16D Sedenion)",
            5 => "Pathion (32D Trigintaduonion)", 6 => "Chingon (64D Sexagintaquattuornion)",
            _ => "Cayley-Dickson(2^n)",
        }
    }

    pub fn zero(level: u8) -> Self { Self { level, coeffs: vec![0.0; 1usize << level] } }
    pub fn one(level: u8) -> Self { let mut x = Self::zero(level); x.coeffs[0] = 1.0; x }

    pub fn basis(level: u8, idx: usize) -> Result<Self> {
        let dim = 1usize << level;
        if idx >= dim { bail!("basis index {idx} out of range for Cayley-Dickson level {level} (dim {dim})"); }
        let mut x = Self::zero(level);
        x.coeffs[idx] = 1.0;
        Ok(x)
    }

    pub fn from_coeffs(level: u8, coeffs: Vec<f64>) -> Result<Self> {
        let dim = 1usize << level;
        if coeffs.len() != dim { bail!("expected {dim} coefficients for level {level}, got {}", coeffs.len()); }
        Ok(Self { level, coeffs })
    }

    pub fn dim(&self) -> usize { self.coeffs.len() }
    pub fn norm_sq(&self) -> f64 { self.coeffs.iter().map(|v| v * v).sum() }
    pub fn norm(&self) -> f64 { self.norm_sq().sqrt() }
    pub fn scale(&self, s: f64) -> Self { Self { level: self.level, coeffs: self.coeffs.iter().map(|v| v * s).collect() } }

    pub fn add(&self, rhs: &Self) -> Result<Self> {
        if self.level != rhs.level { bail!("Cayley-Dickson level mismatch: {} vs {}", self.level, rhs.level); }
        Ok(Self { level: self.level, coeffs: self.coeffs.iter().zip(&rhs.coeffs).map(|(a, b)| a + b).collect() })
    }

    pub fn sub(&self, rhs: &Self) -> Result<Self> {
        if self.level != rhs.level { bail!("Cayley-Dickson level mismatch: {} vs {}", self.level, rhs.level); }
        Ok(Self { level: self.level, coeffs: self.coeffs.iter().zip(&rhs.coeffs).map(|(a, b)| a - b).collect() })
    }

    /// Exact recursive Cayley–Dickson conjugate: $(a, b)^* = (a^*, -b)$.
    pub fn conjugate(&self) -> Self {
        let mut out = vec![0.0; self.coeffs.len()];
        cd_conj_rec(&self.coeffs, &mut out);
        Self { level: self.level, coeffs: out }
    }

    /// Exact recursive Cayley–Dickson product: $(a, b)(c, d) = (ac - d^*b, da + bc^*)$.
    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        if self.level != rhs.level { bail!("Cayley-Dickson level mismatch: {} vs {}", self.level, rhs.level); }
        let mut out = vec![0.0; self.coeffs.len()];
        cd_mul_rec(&self.coeffs, &rhs.coeffs, &mut out);
        Ok(Self { level: self.level, coeffs: out })
    }

    pub fn nonzero_terms(&self) -> Vec<(usize, f64)> {
        self.coeffs.iter().enumerate().filter(|(_, v)| v.abs() > 0.0).map(|(i, v)| (i, *v)).collect()
    }
}

fn cd_conj_rec(x: &[f64], out: &mut [f64]) {
    if x.len() == 1 { out[0] = x[0]; return; }
    let half = x.len() / 2;
    cd_conj_rec(&x[..half], &mut out[..half]);
    for i in 0..half { out[half + i] = -x[half + i]; }
}

fn cd_mul_rec(x: &[f64], y: &[f64], out: &mut [f64]) {
    if x.len() == 1 { out[0] = x[0] * y[0]; return; }
    let half = x.len() / 2;
    let ((a, b), (c, d)) = (x.split_at(half), y.split_at(half));
    let (mut ac, mut dc, mut dcb) = (vec![0.0; half], vec![0.0; half], vec![0.0; half]);
    let (mut da, mut cc, mut bcc) = (vec![0.0; half], vec![0.0; half], vec![0.0; half]);
    cd_mul_rec(a, c, &mut ac);
    cd_conj_rec(d, &mut dc);
    cd_mul_rec(&dc, b, &mut dcb);
    cd_mul_rec(d, a, &mut da);
    cd_conj_rec(c, &mut cc);
    cd_mul_rec(b, &cc, &mut bcc);
    for i in 0..half { out[i] = ac[i] - dcb[i]; out[half + i] = da[i] + bcc[i]; }
}

/// Machine-checkable zero-divisor witness $a \cdot b = 0$ with $\|a\|, \|b\| > 0$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HigherZeroDivisorWitness {
    pub level: u8, pub dim: usize, pub algebra: String,
    pub a_label: String, pub b_label: String,
    pub a_nonzero_terms: Vec<(usize, f64)>, pub b_nonzero_terms: Vec<(usize, f64)>,
    pub norm_a: f64, pub norm_b: f64, pub product_norm: f64,
    pub high_half_active: bool, pub sha256: String,
}

/// Algebraic summary for one level of the Cayley–Dickson tower ($2^n$-ions).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TowerLevelSummary {
    pub level: u8, pub dim: usize, pub algebra: String,
    pub is_division_algebra: bool, pub norm_multiplicative_verified: bool,
    pub max_norm_multiplicativity_err: f64, pub has_zero_divisors: bool,
    pub zero_divisor: Option<HigherZeroDivisorWitness>,
}

/// Construct and verify a native zero-divisor pair $(a, b)$ at any level $n \ge 4$
/// (16D Sedenions, 32D Pathions, 64D Chingons) using an anti-associative triple
/// in $A_{n-1}$ so both operands actively span $[\text{half}..2^n)$ with $\|ab\| = 0$.
pub fn construct_higher_zero_divisor(level: u8) -> Result<HigherZeroDivisorWitness> {
    if level < 4 { bail!("Cayley-Dickson level {level} is a normed division algebra with no zero divisors"); }
    let (dim, half, sub_level) = (1usize << level, (1usize << level) / 2, level - 1);
    let j_start = if level == 4 { 4 } else { half / 2 };

    let mut found: Option<(HigherCayleyDickson, HigherCayleyDickson, String, String)> = None;
    'search: for i in 1..half {
        let ei = HigherCayleyDickson::basis(sub_level, i)?;
        for p in (i + 1)..half {
            let ep = HigherCayleyDickson::basis(sub_level, p)?;
            let ei_ep = ei.mul(&ep)?;
            for j in j_start..half {
                if j == i || j == p { continue; }
                let ej = HigherCayleyDickson::basis(sub_level, j)?;
                let (lhs, rhs) = (ei_ep.mul(&ej)?, ei.mul(&ep.mul(&ej)?)?);
                if lhs.add(&rhs)?.norm() > 1e-12 { continue; }
                let Some((q, s)) = lhs.coeffs.iter().enumerate().find(|(_, v)| v.abs() > 0.5).map(|(idx, v)| (idx, v.signum())) else { continue };
                if q == 0 { continue; }
                let a = HigherCayleyDickson::basis(level, i)?.add(&HigherCayleyDickson::basis(level, half + j)?)?;
                let b = HigherCayleyDickson::basis(level, p)?.add(&HigherCayleyDickson::basis(level, half + q)?.scale(s))?;
                if a.mul(&b)?.norm() == 0.0 {
                    let sign_ch = if s > 0.0 { "+" } else { "-" };
                    found = Some((a, b, format!("e_{i} + e_{}", half + j), format!("e_{p} {sign_ch} e_{}", half + q)));
                    break 'search;
                }
            }
        }
    }

    let (a, b, a_label, b_label) = found.ok_or_else(|| anyhow::anyhow!("failed finding zero divisor at level {level}"))?;
    let (norm_a, norm_b, product_norm) = (a.norm(), b.norm(), a.mul(&b)?.norm());
    let (a_nonzero_terms, b_nonzero_terms) = (a.nonzero_terms(), b.nonzero_terms());
    let high_half_active = a_nonzero_terms.iter().any(|(idx, _)| *idx >= half) && b_nonzero_terms.iter().any(|(idx, _)| *idx >= half);
    let mut w = HigherZeroDivisorWitness {
        level, dim, algebra: HigherCayleyDickson::algebra_name(level).to_string(),
        a_label, b_label, a_nonzero_terms, b_nonzero_terms, norm_a, norm_b, product_norm,
        high_half_active, sha256: String::new(),
    };
    w.sha256 = sha256_canonical(&w)?;
    Ok(w)
}

/// Deterministic norm-multiplicativity probe $|\|xy\| - \|x\|\|y\||$.
pub fn verify_norm_multiplicativity(level: u8) -> Result<(bool, f64)> {
    let dim = 1usize << level;
    let mut max_err = 0.0f64;
    for trial in 0..8usize {
        let cx: Vec<f64> = (0..dim).map(|i| (((trial * 31 + i * 17 + 3) % 19) as f64 - 9.0) * 0.125).collect();
        let cy: Vec<f64> = (0..dim).map(|i| (((trial * 23 + i * 13 + 7) % 17) as f64 - 8.0) * 0.125).collect();
        let (x, y) = (HigherCayleyDickson::from_coeffs(level, cx)?, HigherCayleyDickson::from_coeffs(level, cy)?);
        let err = (x.mul(&y)?.norm() - x.norm() * y.norm()).abs();
        if err > max_err { max_err = err; }
    }
    if level >= 4 {
        let zd = construct_higher_zero_divisor(level)?;
        max_err = max_err.max((zd.product_norm - zd.norm_a * zd.norm_b).abs());
    }
    Ok((max_err < 1e-12, max_err))
}

/// Diagnose the Cayley–Dickson tower from `level = 0` ($\mathbb{R}$) through `max_level`.
pub fn diagnose_higher_cd_tower(max_level: u8) -> Result<Vec<TowerLevelSummary>> {
    let mut out = Vec::with_capacity((max_level as usize) + 1);
    for level in 0..=max_level {
        let (norm_ok, max_err) = verify_norm_multiplicativity(level)?;
        let zero_divisor = if level >= 4 { Some(construct_higher_zero_divisor(level)?) } else { None };
        let has_zero_divisors = zero_divisor.is_some();
        out.push(TowerLevelSummary {
            level, dim: 1usize << level,
            algebra: HigherCayleyDickson::algebra_name(level).to_string(),
            is_division_algebra: level <= 3 && norm_ok && !has_zero_divisors,
            norm_multiplicative_verified: norm_ok,
            max_norm_multiplicativity_err: max_err,
            has_zero_divisors, zero_divisor,
        });
    }
    Ok(out)
}

// =============================================================================
// 2. Non-Scalar Hypergeometric Witnesses (2F1) & 4-State HornOutcome Probe
// =============================================================================

/// 4-state epistemic outcome for open-horn / obstruction probing (`ZIP-0905`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum HornOutcome {
    ValidChecked { horn_id: String, filler_summary: String, residual_norm: f64, witness_sha256: String },
    AmbiguousMultiFiller { horn_id: String, candidate_filler_count: usize, fiber_spread_norm: f64, witness_sha256: String },
    ProvenObstruction { horn_id: String, obstruction: Box<ObstructionWitness> },
    Unresolved { horn_id: String, reason: String, residual_bound: f64, terms_evaluated: usize },
}

/// Non-scalar multivector hypergeometric witness ${}_2F_1(a, b; c; Z)$ over $Cl(4,1)$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CgaHypergeometricWitness {
    pub a: f64, pub b: f64, pub c: f64, pub terms: usize,
    pub input_norm: f64, pub output: CgaMultivector,
    pub scalar_part: f64, pub non_scalar_norm: f64, pub grade_norms: [f64; 6],
    pub last_term_norm: f64, pub exact_nilpotent_termination: bool, pub converged: bool,
    pub sha256: String,
}

/// Non-scalar hypergeometric witness ${}_2F_1(a, b; c; Z)$ over a $2^n$-ion fiber.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CdHypergeometricWitness {
    pub level: u8, pub dim: usize, pub algebra: String,
    pub a: f64, pub b: f64, pub c: f64, pub terms: usize,
    pub input_norm: f64, pub real_part: f64, pub imaginary_norm: f64,
    pub last_term_norm: f64, pub converged: bool,
    pub annihilator_product_norm: Option<f64>, pub sha256: String,
}

fn is_non_positive_integer(c: f64) -> bool {
    c <= 1e-12 && (c - c.round()).abs() < 1e-12
}

/// Evaluate non-scalar truncated ${}_2F_1(a, b; c; Z)$ in full 32-blade $Cl(4,1)$.
pub fn eval_hypergeometric_2f1_cga(a: f64, b: f64, c: f64, z: &CgaMultivector, terms: usize) -> Result<CgaHypergeometricWitness> {
    if is_non_positive_integer(c) { bail!("hypergeometric pole obstruction: c={c} is a non-positive integer"); }
    let n_terms = terms.max(2);
    let (mut sum, mut z_pow) = (CgaMultivector::scalar(1.0), CgaMultivector::scalar(1.0));
    let (mut coeff, mut last_term_norm, mut nilpotent_term_2_zero) = (1.0f64, 1.0f64, false);
    for k in 1..n_terms {
        let kf = (k - 1) as f64;
        coeff *= (a + kf) * (b + kf) / ((c + kf) * (k as f64));
        z_pow = z_pow.geometric_product(z);
        if k == 2 && z_pow.frobenius_norm() < 1e-14 && z.frobenius_norm() > 1e-12 { nilpotent_term_2_zero = true; }
        let term = z_pow.scale(coeff);
        last_term_norm = term.frobenius_norm();
        sum = sum.add(&term);
    }
    let (grade_norms, scalar_part) = (sum.grade_norms(), sum.blades[0]);
    let non_scalar_norm = (1..CGA_BLADES).map(|i| sum.blades[i] * sum.blades[i]).sum::<f64>().sqrt();
    let mut w = CgaHypergeometricWitness {
        a, b, c, terms: n_terms, input_norm: z.frobenius_norm(), output: sum,
        scalar_part, non_scalar_norm, grade_norms, last_term_norm,
        exact_nilpotent_termination: nilpotent_term_2_zero,
        converged: last_term_norm < 1e-10, sha256: String::new(),
    };
    w.sha256 = sha256_canonical(&w)?;
    Ok(w)
}

/// Evaluate non-scalar truncated ${}_2F_1(a, b; c; Z)$ over a Cayley–Dickson $2^n$-ion.
pub fn eval_hypergeometric_2f1_cd(
    a: f64, b: f64, c: f64, z: &HigherCayleyDickson, terms: usize, annihilator: Option<&HigherCayleyDickson>,
) -> Result<CdHypergeometricWitness> {
    if is_non_positive_integer(c) { bail!("hypergeometric pole obstruction: c={c} is a non-positive integer"); }
    let n_terms = terms.max(2);
    let (mut sum, mut z_pow) = (HigherCayleyDickson::one(z.level), HigherCayleyDickson::one(z.level));
    let (mut coeff, mut last_term_norm) = (1.0f64, 1.0f64);
    for k in 1..n_terms {
        let kf = (k - 1) as f64;
        coeff *= (a + kf) * (b + kf) / ((c + kf) * (k as f64));
        z_pow = z_pow.mul(z)?;
        let term = z_pow.scale(coeff);
        last_term_norm = term.norm();
        sum = sum.add(&term)?;
    }
    let real_part = sum.coeffs[0];
    let imaginary_norm = sum.coeffs[1..].iter().map(|v| v * v).sum::<f64>().sqrt();
    let annihilator_product_norm = match annihilator {
        Some(y) => Some(sum.sub(&HigherCayleyDickson::one(z.level))?.mul(y)?.norm()),
        None => None,
    };
    let mut w = CdHypergeometricWitness {
        level: z.level, dim: z.dim(), algebra: HigherCayleyDickson::algebra_name(z.level).to_string(),
        a, b, c, terms: n_terms, input_norm: z.norm(), real_part, imaginary_norm,
        last_term_norm, converged: last_term_norm < 1e-10, annihilator_product_norm, sha256: String::new(),
    };
    w.sha256 = sha256_canonical(&w)?;
    Ok(w)
}

/// Probe input for classifying an open horn into our 4-state `HornOutcome`.
#[derive(Debug, Clone)]
pub struct ObstructionProbeInput {
    pub horn_id: String, pub a: f64, pub b: f64, pub c: f64,
    pub z_cga: CgaMultivector, pub terms: usize, pub tolerance: f64,
    pub candidate_fillers: Vec<CgaMultivector>, pub cd_zero_divisor_level: Option<u8>,
}

/// Classify an open horn into `ValidChecked`, `AmbiguousMultiFiller`,
/// `ProvenObstruction`, or `Unresolved`.
pub fn probe_open_obstruction(input: &ObstructionProbeInput) -> HornOutcome {
    if is_non_positive_integer(input.c) {
        let obs = ObstructionWitness::build(
            ObstructionKind::AlgebraicDegeneracy, &input.horn_id,
            format!("Hypergeometric 2F1 pole at non-positive integer c={}", input.c),
            None, None, None,
            serde_json::json!({ "a": input.a, "b": input.b, "c": input.c, "reason": "gamma_pole" }),
        );
        return HornOutcome::ProvenObstruction { horn_id: input.horn_id.clone(), obstruction: Box::new(obs) };
    }
    if let Some(level) = input.cd_zero_divisor_level.filter(|&l| l >= 4) {
        if let Ok(zd) = construct_higher_zero_divisor(level) {
            let obs = ObstructionWitness::build(
                ObstructionKind::AlgebraicDegeneracy, &input.horn_id,
                format!("Unguarded {} fiber hits exact zero divisor ({})*({}) = 0", zd.algebra, zd.a_label, zd.b_label),
                None, None, None,
                serde_json::json!({
                    "level": zd.level, "dim": zd.dim, "algebra": zd.algebra,
                    "a_label": zd.a_label, "b_label": zd.b_label,
                    "norm_a": zd.norm_a, "norm_b": zd.norm_b, "product_norm": zd.product_norm,
                    "high_half_active": zd.high_half_active,
                }),
            );
            return HornOutcome::ProvenObstruction { horn_id: input.horn_id.clone(), obstruction: Box::new(obs) };
        }
    }
    let witness = match eval_hypergeometric_2f1_cga(input.a, input.b, input.c, &input.z_cga, input.terms) {
        Ok(w) => w,
        Err(e) => return HornOutcome::Unresolved {
            horn_id: input.horn_id.clone(), reason: e.to_string(),
            residual_bound: f64::INFINITY, terms_evaluated: input.terms,
        },
    };
    if !witness.converged || witness.last_term_norm > input.tolerance {
        return HornOutcome::Unresolved {
            horn_id: input.horn_id.clone(),
            reason: format!("2F1 tail {:.3e} > tol {:.3e} after {} terms", witness.last_term_norm, input.tolerance, witness.terms),
            residual_bound: witness.last_term_norm, terms_evaluated: witness.terms,
        };
    }
    if input.candidate_fillers.len() > 1 {
        let mut max_spread = 0.0f64;
        for i in 0..input.candidate_fillers.len() {
            for j in (i + 1)..input.candidate_fillers.len() {
                max_spread = max_spread.max(input.candidate_fillers[i].sub(&input.candidate_fillers[j]).frobenius_norm());
            }
        }
        if max_spread > input.tolerance {
            return HornOutcome::AmbiguousMultiFiller {
                horn_id: input.horn_id.clone(),
                candidate_filler_count: input.candidate_fillers.len(),
                fiber_spread_norm: max_spread, witness_sha256: witness.sha256,
            };
        }
    }
    HornOutcome::ValidChecked {
        horn_id: input.horn_id.clone(),
        filler_summary: format!("Unique convergent Cl(4,1) 2F1 witness (scalar={:.6}, non_scalar={:.6})", witness.scalar_part, witness.non_scalar_norm),
        residual_norm: witness.last_term_norm, witness_sha256: witness.sha256,
    }
}

// =============================================================================
// 3. Conformal Cl(4,1) Binding-Pocket & Activity-Cliff Degeneracy Detector
// =============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalogCompound {
    pub compound_id: String, pub scaffold: String, pub substituent: String,
    pub pharmacophore_xyz: [f64; 3], pub pocket_anchor_xyz: [f64; 3],
    pub steric_strain_vec: [f64; 3], pub synthetic_pic50: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BindingPocketEncoding {
    pub compound_id: String, pub substituent: String, pub synthetic_pic50: f64,
    pub on_shell_point: [f64; 3], pub off_shell_residual_norm: f64,
    pub off_shell_degeneracy_score: f64, pub witness_reconstruction_error: f64,
    pub scalarized_reconstruction_error: f64, pub hypergeometric_non_scalar_norm: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActivityCliffFlag {
    pub compound_a: String, pub compound_b: String,
    pub euclidean_pharmacophore_dist: f64, pub delta_pic50: f64,
    pub cliff_index: f64, pub off_shell_degeneracy_delta: f64,
    pub flagged_activity_cliff: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BindingPocketReport {
    pub fixture_note: String, pub encodings: Vec<BindingPocketEncoding>,
    pub activity_cliffs: Vec<ActivityCliffFlag>, pub max_witness_reconstruction_error: f64,
    pub min_scalarized_reconstruction_error: f64, pub cliffs_detected: usize,
}

pub fn canonical_synthetic_analog_series() -> Vec<AnalogCompound> {
    let anc = [1.80, -0.60, 0.90];
    let mk = |id: &str, sub: &str, xyz: [f64; 3], strain: [f64; 3], pic50: f64| AnalogCompound {
        compound_id: id.into(), scaffold: "quinazoline-core".into(), substituent: sub.into(),
        pharmacophore_xyz: xyz, pocket_anchor_xyz: anc, steric_strain_vec: strain, synthetic_pic50: pic50,
    };
    vec![
        mk("SYN-KIN-01", "4-H (parent)", [0.42, 0.35, -0.20], [0.02, -0.01, 0.01], 7.40),
        mk("SYN-KIN-02", "4-F (para-fluoro, optimal H-bond)", [0.44, 0.36, -0.19], [0.04, 0.03, -0.02], 8.65),
        mk("SYN-KIN-03", "4-Me-ortho-clash (steric gatekeeper cliff)", [0.45, 0.37, -0.18], [0.95, -0.82, 0.74], 5.10),
        mk("SYN-KIN-04", "4-CN (water-displacing nitrile)", [0.46, 0.34, -0.22], [0.11, -0.08, 0.05], 9.10),
        mk("SYN-KIN-05", "4-tBu (severe steric wall clash cliff)", [0.47, 0.35, -0.21], [1.32, 1.05, -0.96], 5.45),
    ]
}

/// Encode analog into $Cl(4,1)$: conformal point $P(x)$ + pocket contact bivector
/// + off-shell steric-strain trivector residual.
pub fn encode_analog_binding_cga(analog: &AnalogCompound) -> CgaMultivector {
    let p_lig = CgaMultivector::embed_point(analog.pharmacophore_xyz);
    let p_anc = CgaMultivector::embed_point(analog.pocket_anchor_xyz);
    let p_str = CgaMultivector::embed_point(analog.steric_strain_vec);
    let strain_mag = analog.steric_strain_vec.iter().map(|v| v * v).sum::<f64>().sqrt();
    let contact_biv = p_lig.outer_product(&p_anc).scale(0.08);
    let strain_triv = p_lig.outer_product(&p_anc).outer_product(&p_str).scale(0.25 * strain_mag);
    p_lig.add(&contact_biv).add(&strain_triv)
}

pub fn run_binding_pocket_activity_cliff_detector() -> Result<BindingPocketReport> {
    let analogs = canonical_synthetic_analog_series();
    let mut encodings = Vec::with_capacity(analogs.len());
    let (mut max_witness_err, mut min_scalar_err) = (0.0f64, f64::INFINITY);

    for analog in &analogs {
        let encoded = encode_analog_binding_cga(analog);
        let proj = encoded.project_point_with_residual();
        let witness_err = encoded.sub(&proj.on_shell.add(&proj.residual).scale(proj.scale)).frobenius_norm();
        let scalar_only = proj.on_shell.scale(proj.scale).add(&CgaMultivector::scalar(proj.residual_norm));
        let scalarized_err = encoded.sub(&scalar_only).frobenius_norm();
        let deg_score = proj.residual_norm / proj.on_shell.frobenius_norm().max(1e-12);
        let z_fiber = proj.residual.scale(0.15 / (proj.residual_norm + 1.0));
        let h_witness = eval_hypergeometric_2f1_cga(0.5, 1.0, 1.5, &z_fiber, 24)?;

        max_witness_err = max_witness_err.max(witness_err);
        min_scalar_err = min_scalar_err.min(scalarized_err);
        encodings.push(BindingPocketEncoding {
            compound_id: analog.compound_id.clone(), substituent: analog.substituent.clone(),
            synthetic_pic50: analog.synthetic_pic50, on_shell_point: proj.point,
            off_shell_residual_norm: proj.residual_norm, off_shell_degeneracy_score: deg_score,
            witness_reconstruction_error: witness_err, scalarized_reconstruction_error: scalarized_err,
            hypergeometric_non_scalar_norm: h_witness.non_scalar_norm,
        });
    }

    let mut activity_cliffs = Vec::new();
    for i in 0..analogs.len() {
        for j in (i + 1)..analogs.len() {
            let (a, b) = (&analogs[i], &analogs[j]);
            let dist = (0..3).map(|k| (a.pharmacophore_xyz[k] - b.pharmacophore_xyz[k]).powi(2)).sum::<f64>().sqrt();
            let delta_pic50 = (a.synthetic_pic50 - b.synthetic_pic50).abs();
            let deg_delta = (encodings[i].off_shell_degeneracy_score - encodings[j].off_shell_degeneracy_score).abs();
            if dist < 0.15 && delta_pic50 >= 2.0 && deg_delta >= 0.25 {
                activity_cliffs.push(ActivityCliffFlag {
                    compound_a: a.compound_id.clone(), compound_b: b.compound_id.clone(),
                    euclidean_pharmacophore_dist: dist, delta_pic50,
                    cliff_index: delta_pic50 / (dist + 0.05),
                    off_shell_degeneracy_delta: deg_delta, flagged_activity_cliff: true,
                });
            }
        }
    }
    let cliffs_detected = activity_cliffs.len();
    Ok(BindingPocketReport {
        fixture_note: SYNTHETIC_FIXTURE_DISCLAIMER.to_string(), encodings, activity_cliffs,
        max_witness_reconstruction_error: max_witness_err,
        min_scalarized_reconstruction_error: min_scalar_err, cliffs_detected,
    })
}

// --- 4. Multi-Omics Oncology Sheaf Descent Checker ---

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum OncologyAssayKind {
    #[serde(rename = "WGS_Genomics")] WgsGenomics,
    #[serde(rename = "scRNA_Seq")] ScRnaSeq,
    #[serde(rename = "Spatial_Proteomics")] SpatialProteomics,
    #[serde(rename = "ctDNA_LiquidBiopsy")] CtDnaLiquidBiopsy,
}

impl OncologyAssayKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::WgsGenomics => "WGS_Genomics", Self::ScRnaSeq => "scRNA_Seq",
            Self::SpatialProteomics => "Spatial_Proteomics", Self::CtDnaLiquidBiopsy => "ctDNA_LiquidBiopsy",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BiomarkerSectionValue {
    pub biomarker_id: String, pub state_label: String, pub normalized_level: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OncologyAssayChart {
    pub assay: OncologyAssayKind, pub chart_id: String,
    pub sample_origin: String, pub sections: BTreeMap<String, BiomarkerSectionValue>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "descent_status", rename_all = "snake_case")]
pub enum OncologyDescentOutcome {
    GluedConsistent {
        cohort_case: String, charts_checked: usize,
        pairwise_overlaps_checked: usize, triple_cocycles_checked: usize,
        glued_biomarkers: BTreeMap<String, BiomarkerSectionValue>, global_state_sha256: String,
    },
    ResistanceEscapeObstruction {
        cohort_case: String, conflicting_charts: (String, String),
        conflicting_biomarkers: Vec<String>, obstruction: Box<ObstructionWitness>,
    },
}

fn bm(id: &str, state: &str, level: f64) -> (String, BiomarkerSectionValue) {
    (id.to_string(), BiomarkerSectionValue { biomarker_id: id.into(), state_label: state.into(), normalized_level: level })
}

pub fn canonical_sensitive_tumor_charts() -> Vec<OncologyAssayChart> {
    let mk = |assay, id: &str, origin: &str, items: [(&str, &str, f64); 3]| OncologyAssayChart {
        assay, chart_id: id.into(), sample_origin: origin.into(),
        sections: items.into_iter().map(|(k, s, v)| bm(k, s, v)).collect(),
    };
    vec![
        mk(OncologyAssayKind::WgsGenomics, "WGS_Genomics", "synthetic-primary-biopsy-core-A",
           [("driver_kinase_exon19", "sensitizing_del", 0.62), ("bypass_gatekeeper_t790", "absent", 0.00), ("pathway_mapk_flux", "suppressed", 0.14)]),
        mk(OncologyAssayKind::ScRnaSeq, "scRNA_Seq", "synthetic-primary-biopsy-dissociated",
           [("driver_kinase_exon19", "sensitizing_del", 0.60), ("pathway_mapk_flux", "suppressed", 0.15), ("immune_ifng_signature", "active", 0.78)]),
        mk(OncologyAssayKind::SpatialProteomics, "Spatial_Proteomics", "synthetic-ffpe-spatial-roi-1",
           [("pathway_mapk_flux", "suppressed", 0.16), ("immune_ifng_signature", "active", 0.75), ("phospho_erk_index", "low_inhibited", 0.12)]),
        mk(OncologyAssayKind::CtDnaLiquidBiopsy, "ctDNA_LiquidBiopsy", "synthetic-plasma-cellfree-t0",
           [("driver_kinase_exon19", "sensitizing_del", 0.59), ("bypass_gatekeeper_t790", "absent", 0.01), ("phospho_erk_index", "low_inhibited", 0.13)]),
    ]
}

pub fn canonical_resistance_escape_charts() -> Vec<OncologyAssayChart> {
    let mut charts = canonical_sensitive_tumor_charts();
    if let Some(ctdna) = charts.iter_mut().find(|c| c.assay == OncologyAssayKind::CtDnaLiquidBiopsy) {
        ctdna.sample_origin = "synthetic-plasma-cellfree-t12w-progression".into();
        let (k1, v1) = bm("bypass_gatekeeper_t790", "emerging_resistant_clone", 0.41);
        let (k2, v2) = bm("phospho_erk_index", "reactivated_bypass", 0.84);
        ctdna.sections.insert(k1, v1);
        ctdna.sections.insert(k2, v2);
    }
    charts
}

/// Fail-closed multi-omics sheaf descent across tumor assay charts.
pub fn check_oncology_sheaf_descent(cohort_case: &str, charts: &[OncologyAssayChart]) -> OncologyDescentOutcome {
    const LEVEL_TOL: f64 = 0.15;
    let mut pairwise_overlaps_checked = 0usize;

    for i in 0..charts.len() {
        for j in (i + 1)..charts.len() {
            let (a, b) = (&charts[i], &charts[j]);
            let mut conflicts = Vec::new();
            for (k, va) in &a.sections {
                if let Some(vb) = b.sections.get(k) {
                    pairwise_overlaps_checked += 1;
                    if va.state_label != vb.state_label || (va.normalized_level - vb.normalized_level).abs() > LEVEL_TOL {
                        conflicts.push(k.clone());
                    }
                }
            }
            if !conflicts.is_empty() {
                let obs = ObstructionWitness::build(
                    ObstructionKind::IncompatibleSemanticConstraints,
                    format!("oncology-sheaf-{cohort_case}"),
                    format!("Multi-omics sheaf overlap obstruction between {} and {} on {:?} (clonal resistance escape detected)", a.assay.as_str(), b.assay.as_str(), conflicts),
                    Some((a.assay.as_str().into(), b.assay.as_str().into())),
                    Some(conflicts[0].clone()), None,
                    serde_json::json!({ "cohort_case": cohort_case, "chart_a": a.assay.as_str(), "chart_b": b.assay.as_str(), "conflicting_biomarkers": conflicts }),
                );
                return OncologyDescentOutcome::ResistanceEscapeObstruction {
                    cohort_case: cohort_case.into(),
                    conflicting_charts: (a.assay.as_str().into(), b.assay.as_str().into()),
                    conflicting_biomarkers: conflicts, obstruction: Box::new(obs),
                };
            }
        }
    }

    let mut triple_cocycles_checked = 0usize;
    for i in 0..charts.len() {
        for j in (i + 1)..charts.len() {
            for k in (j + 1)..charts.len() {
                triple_cocycles_checked += charts[i].sections.keys()
                    .filter(|key| charts[j].sections.contains_key(*key) && charts[k].sections.contains_key(*key))
                    .count();
            }
        }
    }

    let mut accum: BTreeMap<String, (String, f64, usize)> = BTreeMap::new();
    for chart in charts {
        for (k, v) in &chart.sections {
            let e = accum.entry(k.clone()).or_insert_with(|| (v.state_label.clone(), 0.0, 0));
            e.1 += v.normalized_level;
            e.2 += 1;
        }
    }
    let glued_biomarkers: BTreeMap<String, BiomarkerSectionValue> = accum.into_iter()
        .map(|(k, (s, sum, n))| (k.clone(), BiomarkerSectionValue { biomarker_id: k, state_label: s, normalized_level: sum / (n as f64) }))
        .collect();
    let global_state_sha256 = sha256_canonical(&glued_biomarkers).expect("glued biomarkers hash cleanly");

    OncologyDescentOutcome::GluedConsistent {
        cohort_case: cohort_case.into(), charts_checked: charts.len(),
        pairwise_overlaps_checked, triple_cocycles_checked, glued_biomarkers, global_state_sha256,
    }
}

// =============================================================================
// 5. Non-Aggregated Hard ADMET / Toxicology Pareto Gate
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DiliRisk { Low, Moderate, High }

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdmetCandidate {
    pub compound_id: String, pub potency_pic50: f64, pub selectivity_fold: f64,
    pub solubility_ug_ml: f64, pub clearance_ml_min_kg: f64,
    pub herg_ic50_um: f64, pub dili_risk: DiliRisk, pub ames_mutagenic: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdmetGateEvaluation {
    pub compound_id: String, pub potency_pic50: f64, pub admissible: bool,
    pub failed_hard_gates: Vec<String>, pub on_pareto_frontier: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdmetParetoReport {
    pub hard_gate_rules: Vec<String>,
    pub highest_potency_compound: String, pub highest_potency_pic50: f64,
    pub highest_potency_excluded: bool,
    pub evaluations: Vec<AdmetGateEvaluation>,
    pub admissible_ids: Vec<String>, pub pareto_frontier_ids: Vec<String>,
    pub excluded_ids: Vec<String>,
}

pub fn canonical_admet_candidate_library() -> Vec<AdmetCandidate> {
    let mk = |id: &str, p: f64, sel: f64, sol: f64, cl: f64, herg: f64, dili: DiliRisk, ames: bool| AdmetCandidate {
        compound_id: id.into(), potency_pic50: p, selectivity_fold: sel, solubility_ug_ml: sol,
        clearance_ml_min_kg: cl, herg_ic50_um: herg, dili_risk: dili, ames_mutagenic: ames,
    };
    vec![
        mk("SYN-LEAD-ULTRA", 10.2, 420.0, 95.0, 6.0, 1.8, DiliRisk::Low, false),
        mk("SYN-LEAD-HEPATOTOX", 9.7, 310.0, 88.0, 7.5, 28.0, DiliRisk::High, false),
        mk("SYN-LEAD-PARETO-POTENCY", 8.9, 180.0, 62.0, 11.0, 24.5, DiliRisk::Low, false),
        mk("SYN-LEAD-PARETO-CLEAN-PK", 8.4, 360.0, 145.0, 5.2, 42.0, DiliRisk::Low, false),
        mk("SYN-LEAD-DOMINATED", 7.8, 110.0, 50.0, 18.0, 19.0, DiliRisk::Moderate, false),
        mk("SYN-LEAD-AMES-FAIL", 9.4, 290.0, 120.0, 6.5, 31.0, DiliRisk::Low, true),
    ]
}

fn admet_dominates(a: &AdmetCandidate, b: &AdmetCandidate) -> bool {
    let ge = a.potency_pic50 >= b.potency_pic50 && a.selectivity_fold >= b.selectivity_fold
        && a.solubility_ug_ml >= b.solubility_ug_ml && a.clearance_ml_min_kg <= b.clearance_ml_min_kg;
    let gt = a.potency_pic50 > b.potency_pic50 || a.selectivity_fold > b.selectivity_fold
        || a.solubility_ug_ml > b.solubility_ug_ml || a.clearance_ml_min_kg < b.clearance_ml_min_kg;
    ge && gt
}

/// Fail-closed hard ADMET/Tox gating strictly prior to Pareto frontier extraction.
pub fn evaluate_admet_pareto_gate(candidates: &[AdmetCandidate]) -> AdmetParetoReport {
    let mut evaluations = Vec::with_capacity(candidates.len());
    let (mut admissible_indices, mut excluded_ids) = (Vec::new(), Vec::new());

    for (idx, c) in candidates.iter().enumerate() {
        let mut failed = Vec::new();
        if c.herg_ic50_um < 10.0 { failed.push(format!("herg_ic50_um={:.2} < 10.0", c.herg_ic50_um)); }
        if c.dili_risk == DiliRisk::High { failed.push("dili_risk == High".into()); }
        if c.ames_mutagenic { failed.push("ames_mutagenic == true".into()); }
        let admissible = failed.is_empty();
        if admissible { admissible_indices.push(idx); } else { excluded_ids.push(c.compound_id.clone()); }
        evaluations.push(AdmetGateEvaluation {
            compound_id: c.compound_id.clone(), potency_pic50: c.potency_pic50,
            admissible, failed_hard_gates: failed, on_pareto_frontier: false,
        });
    }

    let mut pareto_frontier_ids = Vec::new();
    for &i in &admissible_indices {
        if !admissible_indices.iter().any(|&j| j != i && admet_dominates(&candidates[j], &candidates[i])) {
            evaluations[i].on_pareto_frontier = true;
            pareto_frontier_ids.push(candidates[i].compound_id.clone());
        }
    }
    let admissible_ids = admissible_indices.iter().map(|&i| candidates[i].compound_id.clone()).collect();
    let (highest_potency_compound, highest_potency_pic50, highest_potency_excluded) = candidates
        .iter().enumerate()
        .max_by(|(_, a), (_, b)| a.potency_pic50.total_cmp(&b.potency_pic50))
        .map(|(i, c)| (c.compound_id.clone(), c.potency_pic50, !evaluations[i].admissible))
        .unwrap_or_else(|| (String::new(), 0.0, false));

    AdmetParetoReport {
        hard_gate_rules: vec![
            "herg_ic50_um >= 10.0 uM (fail-closed)".into(),
            "dili_risk != High (fail-closed)".into(),
            "ames_mutagenic == false (fail-closed)".into(),
        ],
        highest_potency_compound, highest_potency_pic50, highest_potency_excluded,
        evaluations, admissible_ids, pareto_frontier_ids, excluded_ids,
    }
}

// --- 6. Deterministic Science Ledger Receipt & End-to-End Demo Runner ---

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BiomedWitnessReceipt {
    pub spec_version: String, pub zip_standard: String, pub runtime: String, pub fixture_disclaimer: String,
    pub cayley_dickson_tower: Vec<TowerLevelSummary>,
    pub hypergeometric_cga_witness: CgaHypergeometricWitness,
    pub hypergeometric_cd32_witness: CdHypergeometricWitness,
    pub hypergeometric_cd64_witness: CdHypergeometricWitness,
    pub horn_outcome_probes: Vec<HornOutcome>,
    pub binding_pocket_report: BindingPocketReport,
    pub sensitive_tumor_descent: OncologyDescentOutcome,
    pub resistance_escape_descent: OncologyDescentOutcome,
    pub admet_pareto_report: AdmetParetoReport,
    pub content_sha256: String, pub receipt_sha256: String,
}

fn cd_from_terms(level: u8, terms: &[(usize, f64)]) -> HigherCayleyDickson {
    let mut x = HigherCayleyDickson::zero(level);
    for &(i, v) in terms { x.coeffs[i] = v; }
    x
}

/// Run the full deterministic Higher Cayley–Dickson + Non-Scalar Witness +
/// Synthetic Biomedical/Oncology Discovery Demo and emit a sealed SHA-256 receipt.
pub fn run_biomed_witness_demo() -> Result<BiomedWitnessReceipt> {
    let cayley_dickson_tower = diagnose_higher_cd_tower(6)?;
    let z_cga = CgaMultivector::embed_point([0.20, -0.15, 0.10])
        .outer_product(&CgaMultivector::embed_point([-0.10, 0.25, 0.05]))
        .scale(0.18).add(&CgaMultivector::scalar(0.12));
    let hypergeometric_cga_witness = eval_hypergeometric_2f1_cga(0.5, 1.5, 2.0, &z_cga, 28)?;
    let zd32 = construct_higher_zero_divisor(5)?;
    let hypergeometric_cd32_witness = eval_hypergeometric_2f1_cd(
        0.5, 1.0, 2.0, &cd_from_terms(5, &zd32.a_nonzero_terms).scale(0.20), 28,
        Some(&cd_from_terms(5, &zd32.b_nonzero_terms)),
    )?;
    let zd64 = construct_higher_zero_divisor(6)?;
    let hypergeometric_cd64_witness = eval_hypergeometric_2f1_cd(
        0.5, 1.0, 2.0, &cd_from_terms(6, &zd64.a_nonzero_terms).scale(0.20), 28,
        Some(&cd_from_terms(6, &zd64.b_nonzero_terms)),
    )?;

    let (f1, f2) = (CgaMultivector::embed_point([0.4, 0.3, -0.2]), CgaMultivector::embed_point([0.4, -0.3, 0.2]));
    let mk_probe = |id: &str, a, b, c, z, terms, fillers, cd_lvl| probe_open_obstruction(&ObstructionProbeInput {
        horn_id: id.into(), a, b, c, z_cga: z, terms, tolerance: 1e-10,
        candidate_fillers: fillers, cd_zero_divisor_level: cd_lvl,
    });
    let horn_outcome_probes = vec![
        mk_probe("biomed-horn-valid-cga", 0.5, 1.5, 2.0, z_cga.clone(), 28, vec![f1.clone()], None),
        mk_probe("biomed-horn-ambiguous-enantiomers", 0.5, 1.5, 2.0, z_cga.clone(), 28, vec![f1, f2], None),
        mk_probe("biomed-horn-chingon-64d-obstruction", 0.5, 1.5, 2.0, z_cga, 28, Vec::new(), Some(6)),
        mk_probe("biomed-horn-unresolved-radius", 1.0, 1.0, 1.0, CgaMultivector::scalar(0.95), 10, Vec::new(), None),
    ];

    let mut receipt = BiomedWitnessReceipt {
        spec_version: BIOMED_WITNESS_SPEC_VERSION.into(), zip_standard: BIOMED_ZIP_STANDARD.into(),
        runtime: "pure-native-rust".into(), fixture_disclaimer: SYNTHETIC_FIXTURE_DISCLAIMER.into(),
        cayley_dickson_tower, hypergeometric_cga_witness, hypergeometric_cd32_witness,
        hypergeometric_cd64_witness, horn_outcome_probes,
        binding_pocket_report: run_binding_pocket_activity_cliff_detector()?,
        sensitive_tumor_descent: check_oncology_sheaf_descent("synthetic-sensitive-tumor", &canonical_sensitive_tumor_charts()),
        resistance_escape_descent: check_oncology_sheaf_descent("synthetic-clonal-resistance-escape", &canonical_resistance_escape_charts()),
        admet_pareto_report: evaluate_admet_pareto_gate(&canonical_admet_candidate_library()),
        content_sha256: String::new(), receipt_sha256: String::new(),
    };
    receipt.content_sha256 = sha256_canonical(&receipt)?;
    receipt.receipt_sha256 = sha256_canonical(&receipt)?;
    Ok(receipt)
}

/// Recompute and verify `content_sha256` and `receipt_sha256` of a [`BiomedWitnessReceipt`].
pub fn verify_biomed_receipt_integrity(receipt: &BiomedWitnessReceipt) -> Result<bool> {
    let mut clone = receipt.clone();
    clone.content_sha256.clear();
    clone.receipt_sha256.clear();
    let expected_content = sha256_canonical(&clone)?;
    if expected_content != receipt.content_sha256 { return Ok(false); }
    clone.content_sha256 = expected_content;
    Ok(sha256_canonical(&clone)? == receipt.receipt_sha256)
}
