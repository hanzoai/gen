//! Geometric Universe ($\mathcal{G}_0..\mathcal{G}_n$):
//! - Conformal Geometric Algebra $Cl(4,1)$ (`CgaMultivector`, 32-component full
//!   geometric product, grade projections $0..5$, reverse, inner/outer products,
//!   Euclidean point embedding $P(x) = x + \frac{1}{2}\|x\|^2 e_\infty + e_0$,
//!   and exact inverse projection with off-shell residual).
//! - Cayley–Dickson Construction Tower ($\mathbb{R}, \mathbb{C}, \mathbb{H},
//!   \mathbb{O}, \mathbb{S}$) with machine-checkable witnesses for commutativity
//!   loss ($\mathbb{H}$), associativity failure ($\mathbb{O}$), alternativity
//!   failure ($\mathbb{S}$), and explicit sedenion zero-divisor obstruction
//!   $a \cdot b = 0$ with $\|a\| > 0, \|b\| > 0$.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

/// Bit indices of the 5 basis vectors of $Cl(4,1)$:
/// - bit 0: $e_1$ ($+1$)
/// - bit 1: $e_2$ ($+1$)
/// - bit 2: $e_3$ ($+1$)
/// - bit 3: $e_+$ ($+1$)
/// - bit 4: $e_-$ ($-1$)
pub const E1_MASK: usize = 1 << 0;
pub const E2_MASK: usize = 1 << 1;
pub const E3_MASK: usize = 1 << 2;
pub const E_PLUS_MASK: usize = 1 << 3;
pub const E_MINUS_MASK: usize = 1 << 4;

/// Number of basis blades in $Cl(4,1) = 2^5 = 32$.
pub const CGA_BLADES: usize = 32;

/// Nine mandatory algebraic documentation properties required by Spec §3 for
/// every candidate geometric substrate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AlgebraMetadata {
    pub name: String,
    pub dimension: usize,
    pub admissible_objects_and_morphisms: String,
    pub composition_and_identity_laws: String,
    pub invertibility_conditions: String,
    pub associativity_status: String,
    pub zero_divisors_and_degeneracies: String,
    pub metric_and_topology: String,
    pub representation_capacity: String,
    pub computational_complexity: String,
    pub numerical_stability: String,
}

/// 32-component multivector in Conformal Geometric Algebra $Cl(4,1)$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CgaMultivector {
    pub blades: [f64; CGA_BLADES],
}

/// Exact inverse projection of a conformal multivector onto the Euclidean
/// point shell together with its full off-shell multivector residual.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CgaPointProjection {
    pub point: [f64; 3],
    pub scale: f64,
    pub on_shell: CgaMultivector,
    pub residual: CgaMultivector,
    pub residual_norm: f64,
    pub is_degenerate_null_scale: bool,
}

/// Compute the basis-blade product $e_a e_b = \text{sign} \cdot e_{a \oplus b}$
/// in $Cl(4,1)$ where $e_1^2=e_2^2=e_3^2=e_+^2=+1$ and $e_-^2=-1$.
#[inline]
pub fn cga_blade_product(a: usize, b: usize) -> (usize, f64) {
    let mut swaps = 0u32;
    for i in 0..5 {
        if (a & (1 << i)) != 0 {
            let lower_mask = (1usize << i) - 1;
            swaps += (b & lower_mask).count_ones();
        }
    }
    let mut sign = if swaps.is_multiple_of(2) { 1.0 } else { -1.0 };
    if (a & b & E_MINUS_MASK) != 0 {
        sign = -sign;
    }
    (a ^ b, sign)
}

impl Default for CgaMultivector {
    fn default() -> Self {
        Self::zero()
    }
}

impl CgaMultivector {
    pub const fn zero() -> Self {
        Self {
            blades: [0.0; CGA_BLADES],
        }
    }

    pub fn scalar(s: f64) -> Self {
        let mut mv = Self::zero();
        mv.blades[0] = s;
        mv
    }

    pub fn basis(mask: usize) -> Self {
        let mut mv = Self::zero();
        mv.blades[mask & 31] = 1.0;
        mv
    }

    /// Null vector at infinity $e_\infty = e_- + e_+$ satisfying $e_\infty^2 = 0$.
    pub fn e_inf() -> Self {
        let mut mv = Self::zero();
        mv.blades[E_MINUS_MASK] = 1.0;
        mv.blades[E_PLUS_MASK] = 1.0;
        mv
    }

    /// Null origin vector $e_0 = \frac{1}{2}(e_- - e_+)$ satisfying $e_0^2 = 0$
    /// and $e_0 \cdot e_\infty = -1$.
    pub fn e_origin() -> Self {
        let mut mv = Self::zero();
        mv.blades[E_MINUS_MASK] = 0.5;
        mv.blades[E_PLUS_MASK] = -0.5;
        mv
    }

    /// Canonical Euclidean point embedding into the conformal null cone:
    /// $P(x) = x_1 e_1 + x_2 e_2 + x_3 e_3 + \frac{1}{2}\|x\|^2 e_\infty + e_0$.
    pub fn embed_point(x: [f64; 3]) -> Self {
        let norm_sq = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
        let mut mv = Self::zero();
        mv.blades[E1_MASK] = x[0];
        mv.blades[E2_MASK] = x[1];
        mv.blades[E3_MASK] = x[2];
        let half_sq = 0.5 * norm_sq;
        // half_sq * (e_- + e_+) + 0.5 * (e_- - e_+)
        mv.blades[E_MINUS_MASK] = half_sq + 0.5;
        mv.blades[E_PLUS_MASK] = half_sq - 0.5;
        mv
    }

    /// Exact inverse projection to $\mathbb{R}^3$ plus the full off-shell
    /// residual multivector $R = X_{\text{norm}} - P(x)$.
    pub fn project_point_with_residual(&self) -> CgaPointProjection {
        // For X = alpha * (x + 0.5||x||^2 e_inf + e_0) + R_off,
        // X . e_inf = (X_minus * (-1) + X_plus * (+1)) = X_plus - X_minus = -alpha
        let dot_e_inf = self.blades[E_PLUS_MASK] - self.blades[E_MINUS_MASK];
        let scale = -dot_e_inf;
        if scale.abs() < 1e-12 {
            let point = [self.blades[E1_MASK], self.blades[E2_MASK], self.blades[E3_MASK]];
            let on_shell = Self::embed_point(point);
            let residual = self.sub(&on_shell);
            let residual_norm = residual.frobenius_norm();
            return CgaPointProjection {
                point,
                scale,
                on_shell,
                residual,
                residual_norm,
                is_degenerate_null_scale: true,
            };
        }
        let normalized = self.scale(1.0 / scale);
        let point = [
            normalized.blades[E1_MASK],
            normalized.blades[E2_MASK],
            normalized.blades[E3_MASK],
        ];
        let on_shell = Self::embed_point(point);
        let residual = normalized.sub(&on_shell);
        let residual_norm = residual.frobenius_norm();
        CgaPointProjection {
            point,
            scale,
            on_shell,
            residual,
            residual_norm,
            is_degenerate_null_scale: false,
        }
    }

    pub fn add(&self, rhs: &Self) -> Self {
        let mut out = Self::zero();
        for i in 0..CGA_BLADES {
            out.blades[i] = self.blades[i] + rhs.blades[i];
        }
        out
    }

    pub fn sub(&self, rhs: &Self) -> Self {
        let mut out = Self::zero();
        for i in 0..CGA_BLADES {
            out.blades[i] = self.blades[i] - rhs.blades[i];
        }
        out
    }

    pub fn scale(&self, s: f64) -> Self {
        let mut out = Self::zero();
        for i in 0..CGA_BLADES {
            out.blades[i] = self.blades[i] * s;
        }
        out
    }

    /// Full $Cl(4,1)$ geometric product $AB$.
    pub fn geometric_product(&self, rhs: &Self) -> Self {
        let mut out = Self::zero();
        for a in 0..CGA_BLADES {
            let ca = self.blades[a];
            if ca == 0.0 {
                continue;
            }
            for b in 0..CGA_BLADES {
                let cb = rhs.blades[b];
                if cb == 0.0 {
                    continue;
                }
                let (idx, sign) = cga_blade_product(a, b);
                out.blades[idx] += sign * ca * cb;
            }
        }
        out
    }

    /// Grade projection $\langle A \rangle_k$ for $k \in 0..=5$.
    pub fn grade(&self, k: u32) -> Self {
        let mut out = Self::zero();
        for i in 0..CGA_BLADES {
            if i.count_ones() == k {
                out.blades[i] = self.blades[i];
            }
        }
        out
    }

    /// Reverse $\widetilde{A}$ multiplying grade-$k$ blades by $(-1)^{k(k-1)/2}$.
    pub fn reverse(&self) -> Self {
        let mut out = Self::zero();
        for i in 0..CGA_BLADES {
            let k = i.count_ones();
            let sign = if ((k * k.saturating_sub(1)) / 2).is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            out.blades[i] = sign * self.blades[i];
        }
        out
    }

    /// Outer (wedge) product $A \wedge B$: retains only disjoint basis blades
    /// where $(a \ \& \ b) = 0$.
    pub fn outer_product(&self, rhs: &Self) -> Self {
        let mut out = Self::zero();
        for a in 0..CGA_BLADES {
            let ca = self.blades[a];
            if ca == 0.0 {
                continue;
            }
            for b in 0..CGA_BLADES {
                if (a & b) != 0 {
                    continue;
                }
                let cb = rhs.blades[b];
                if cb == 0.0 {
                    continue;
                }
                let (idx, sign) = cga_blade_product(a, b);
                out.blades[idx] += sign * ca * cb;
            }
        }
        out
    }

    /// Left-contraction inner product $A \rfloor B$: retains terms of grade
    /// $\text{grade}(b) - \text{grade}(a)$ when $a \subseteq b$.
    pub fn inner_product(&self, rhs: &Self) -> Self {
        let mut out = Self::zero();
        for a in 0..CGA_BLADES {
            let ca = self.blades[a];
            if ca == 0.0 {
                continue;
            }
            for b in 0..CGA_BLADES {
                if (a & b) != a {
                    continue;
                }
                let cb = rhs.blades[b];
                if cb == 0.0 {
                    continue;
                }
                let (idx, sign) = cga_blade_product(a, b);
                out.blades[idx] += sign * ca * cb;
            }
        }
        out
    }

    /// Scalar inner product $\langle A \widetilde{B} \rangle_0$.
    pub fn scalar_product(&self, rhs: &Self) -> f64 {
        self.geometric_product(&rhs.reverse()).blades[0]
    }

    /// Euclidean coefficient Frobenius norm $\sqrt{\sum_i a_i^2}$ over all 32 blades.
    pub fn frobenius_norm(&self) -> f64 {
        self.blades.iter().map(|v| v * v).sum::<f64>().sqrt()
    }

    /// Per-grade norms for grades 0..=5.
    pub fn grade_norms(&self) -> [f64; 6] {
        let mut sums = [0.0f64; 6];
        for i in 0..CGA_BLADES {
            let g = i.count_ones() as usize;
            sums[g] += self.blades[i] * self.blades[i];
        }
        for s in &mut sums {
            *s = s.sqrt();
        }
        sums
    }

    /// Documented algebraic metadata for $Cl(4,1)$ per Spec §3.
    pub fn algebra_metadata() -> AlgebraMetadata {
        AlgebraMetadata {
            name: "Conformal Geometric Algebra Cl(4,1)".to_string(),
            dimension: 32,
            admissible_objects_and_morphisms:
                "32D multivectors (grades 0..5); conformal versors/rotors via sandwich product V X V^{-1}".to_string(),
            composition_and_identity_laws:
                "Associative unital algebra with multiplicative identity 1 (blade 0)".to_string(),
            invertibility_conditions:
                "Non-null versors (V * ~V != 0) are invertible; null blades (e_0, e_inf, conformal points P(x)) satisfy X^2 = 0 and are non-invertible".to_string(),
            associativity_status:
                "Strictly associative for all 32D multivectors; non-commutative for distinct basis vectors".to_string(),
            zero_divisors_and_degeneracies:
                "Contains nilpotent null cone (P(x)^2 = 0) and idempotent zero divisors (1 +/- e_1)(1 -/+ e_1) = 0; null scale -(X . e_inf) = 0 marks points at infinity".to_string(),
            metric_and_topology:
                "Minkowski signature (4,1) quadratic form + Euclidean Frobenius metric on R^32 coefficient space".to_string(),
            representation_capacity:
                "Encodes points, point-pairs, circles, spheres, planes, flats, and higher-grade off-shell residuals simultaneously".to_string(),
            computational_complexity:
                "O(32^2) = 1024 scalar multiplications per dense geometric product; O(32) for addition/grade projection".to_string(),
            numerical_stability:
                "Double-precision f64 stable near unit conformal scale; requires scale re-normalization when |X . e_inf| << 1".to_string(),
        }
    }
}

/// Element of the Cayley–Dickson algebra at level $k$ (dimension $2^k$):
/// - level 0 (dim 1): $\mathbb{R}$
/// - level 1 (dim 2): $\mathbb{C}$
/// - level 2 (dim 4): $\mathbb{H}$ (quaternions)
/// - level 3 (dim 8): $\mathbb{O}$ (octonions)
/// - level 4 (dim 16): $\mathbb{S}$ (sedenions)
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CayleyDickson {
    pub level: u8,
    pub coeffs: Vec<f64>,
}

impl CayleyDickson {
    pub fn zero(level: u8) -> Self {
        Self {
            level,
            coeffs: vec![0.0; 1usize << level],
        }
    }

    pub fn basis(level: u8, idx: usize) -> Result<Self> {
        let dim = 1usize << level;
        if idx >= dim {
            bail!("basis index {idx} out of range for Cayley-Dickson dim {dim}");
        }
        let mut coeffs = vec![0.0; dim];
        coeffs[idx] = 1.0;
        Ok(Self { level, coeffs })
    }

    pub fn from_coeffs(level: u8, coeffs: Vec<f64>) -> Result<Self> {
        let dim = 1usize << level;
        if coeffs.len() != dim {
            bail!("expected {dim} coefficients for level {level}, got {}", coeffs.len());
        }
        Ok(Self { level, coeffs })
    }

    pub fn dim(&self) -> usize {
        self.coeffs.len()
    }

    pub fn algebra_name(level: u8) -> &'static str {
        match level {
            0 => "R (Real)",
            1 => "C (Complex)",
            2 => "H (Quaternion)",
            3 => "O (Octonion)",
            4 => "S (Sedenion)",
            _ => "Cayley-Dickson(2^k)",
        }
    }

    pub fn add(&self, rhs: &Self) -> Result<Self> {
        if self.level != rhs.level {
            bail!("level mismatch: {} vs {}", self.level, rhs.level);
        }
        Ok(Self {
            level: self.level,
            coeffs: self
                .coeffs
                .iter()
                .zip(&rhs.coeffs)
                .map(|(a, b)| a + b)
                .collect(),
        })
    }

    pub fn sub(&self, rhs: &Self) -> Result<Self> {
        if self.level != rhs.level {
            bail!("level mismatch: {} vs {}", self.level, rhs.level);
        }
        Ok(Self {
            level: self.level,
            coeffs: self
                .coeffs
                .iter()
                .zip(&rhs.coeffs)
                .map(|(a, b)| a - b)
                .collect(),
        })
    }

    pub fn norm_sq(&self) -> f64 {
        self.coeffs.iter().map(|v| v * v).sum()
    }

    pub fn norm(&self) -> f64 {
        self.norm_sq().sqrt()
    }

    /// Recursive Cayley–Dickson conjugate: $\overline{(a, b)} = (\bar{a}, -b)$.
    pub fn conjugate(&self) -> Self {
        let mut out = vec![0.0; self.coeffs.len()];
        cd_conj(&self.coeffs, &mut out);
        Self {
            level: self.level,
            coeffs: out,
        }
    }

    /// Recursive Cayley–Dickson product:
    /// $(a, b) \cdot (c, d) = (a c - \bar{d} b,\; d a + b \bar{c})$.
    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        if self.level != rhs.level {
            bail!("level mismatch: {} vs {}", self.level, rhs.level);
        }
        let mut out = vec![0.0; self.coeffs.len()];
        cd_mul(&self.coeffs, &rhs.coeffs, &mut out);
        Ok(Self {
            level: self.level,
            coeffs: out,
        })
    }
}

fn cd_conj(x: &[f64], out: &mut [f64]) {
    if x.len() == 1 {
        out[0] = x[0];
        return;
    }
    let half = x.len() / 2;
    cd_conj(&x[..half], &mut out[..half]);
    for i in 0..half {
        out[half + i] = -x[half + i];
    }
}

fn cd_mul(x: &[f64], y: &[f64], out: &mut [f64]) {
    if x.len() == 1 {
        out[0] = x[0] * y[0];
        return;
    }
    let half = x.len() / 2;
    let (a, b) = x.split_at(half);
    let (c, d) = y.split_at(half);

    let mut ac = vec![0.0; half];
    let mut d_bar = vec![0.0; half];
    let mut d_bar_b = vec![0.0; half];
    let mut da = vec![0.0; half];
    let mut c_bar = vec![0.0; half];
    let mut b_c_bar = vec![0.0; half];

    cd_mul(a, c, &mut ac);
    cd_conj(d, &mut d_bar);
    cd_mul(&d_bar, b, &mut d_bar_b);
    cd_mul(d, a, &mut da);
    cd_conj(c, &mut c_bar);
    cd_mul(b, &c_bar, &mut b_c_bar);

    for i in 0..half {
        out[i] = ac[i] - d_bar_b[i];
        out[half + i] = da[i] + b_c_bar[i];
    }
}

/// Machine-checkable witness of a failed algebraic law in a Cayley–Dickson level.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlgebraicFailureWitness {
    pub property: String,
    pub level: u8,
    pub algebra: String,
    pub lhs_label: String,
    pub rhs_label: String,
    pub operands: Vec<Vec<f64>>,
    pub discrepancy_norm: f64,
}

/// Explicit zero-divisor obstruction witness $a \cdot b = 0$ with
/// $\|a\| > 0$ and $\|b\| > 0$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ZeroDivisorWitness {
    pub level: u8,
    pub algebra: String,
    pub a_label: String,
    pub b_label: String,
    pub a: Vec<f64>,
    pub b: Vec<f64>,
    pub norm_a: f64,
    pub norm_b: f64,
    pub product_norm: f64,
}

/// Full algebraic diagnostic profile for one Cayley–Dickson level.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CayleyDicksonLevelReport {
    pub level: u8,
    pub dim: usize,
    pub algebra: String,
    pub is_commutative: bool,
    pub is_associative: bool,
    pub is_alternative: bool,
    pub has_zero_divisors: bool,
    pub commutativity_failure: Option<AlgebraicFailureWitness>,
    pub associativity_failure: Option<AlgebraicFailureWitness>,
    pub alternativity_failure: Option<AlgebraicFailureWitness>,
    pub zero_divisor_witness: Option<ZeroDivisorWitness>,
    pub metadata: AlgebraMetadata,
}

/// Run exact algebraic law verification and witness search across the
/// Cayley–Dickson tower $\mathbb{R} \to \mathbb{C} \to \mathbb{H} \to \mathbb{O} \to \mathbb{S}$.
pub fn diagnose_cayley_dickson_tower() -> Vec<CayleyDicksonLevelReport> {
    (0u8..=4u8).map(diagnose_cayley_dickson_level).collect()
}

/// Diagnose a single Cayley–Dickson level $k \in 0..=4$ by testing basis
/// generators and explicit combinations, emitting concrete failure witnesses.
pub fn diagnose_cayley_dickson_level(level: u8) -> CayleyDicksonLevelReport {
    let dim = 1usize << level;
    let algebra = CayleyDickson::algebra_name(level).to_string();
    let basis: Vec<CayleyDickson> = (0..dim)
        .map(|i| CayleyDickson::basis(level, i).expect("valid basis index"))
        .collect();

    // 1. Commutativity check over basis elements.
    let mut commutativity_failure = None;
    'comm: for i in 0..dim {
        for j in (i + 1)..dim {
            let ab = basis[i].mul(&basis[j]).expect("same level");
            let ba = basis[j].mul(&basis[i]).expect("same level");
            let diff = ab.sub(&ba).expect("same level").norm();
            if diff > 1e-9 {
                commutativity_failure = Some(AlgebraicFailureWitness {
                    property: "commutativity".to_string(),
                    level,
                    algebra: algebra.clone(),
                    lhs_label: format!("e_{i} * e_{j}"),
                    rhs_label: format!("e_{j} * e_{i}"),
                    operands: vec![basis[i].coeffs.clone(), basis[j].coeffs.clone()],
                    discrepancy_norm: diff,
                });
                break 'comm;
            }
        }
    }

    // 2. Associativity check over basis triples.
    let mut associativity_failure = None;
    'assoc: for i in 1..dim {
        for j in (i + 1)..dim {
            for k in (j + 1)..dim {
                let lhs = basis[i]
                    .mul(&basis[j])
                    .expect("same level")
                    .mul(&basis[k])
                    .expect("same level");
                let rhs = basis[i]
                    .mul(&basis[j].mul(&basis[k]).expect("same level"))
                    .expect("same level");
                let diff = lhs.sub(&rhs).expect("same level").norm();
                if diff > 1e-9 {
                    associativity_failure = Some(AlgebraicFailureWitness {
                        property: "associativity".to_string(),
                        level,
                        algebra: algebra.clone(),
                        lhs_label: format!("(e_{i} * e_{j}) * e_{k}"),
                        rhs_label: format!("e_{i} * (e_{j} * e_{k})"),
                        operands: vec![
                            basis[i].coeffs.clone(),
                            basis[j].coeffs.clone(),
                            basis[k].coeffs.clone(),
                        ],
                        discrepancy_norm: diff,
                    });
                    break 'assoc;
                }
            }
        }
    }

    // 3. Left alternativity check: (a * a) * b == a * (a * b) on sums of 2 basis elements.
    let mut alternativity_failure = None;
    if dim >= 4 {
        'alt: for i in 1..dim {
            for j in (i + 1)..dim {
                let a = basis[i].add(&basis[j]).expect("same level");
                let aa = a.mul(&a).expect("same level");
                for (k, b) in basis.iter().enumerate().skip(1) {
                    let lhs = aa.mul(b).expect("same level");
                    let rhs = a.mul(&a.mul(b).expect("same level")).expect("same level");
                    let diff = lhs.sub(&rhs).expect("same level").norm();
                    if diff > 1e-9 {
                        alternativity_failure = Some(AlgebraicFailureWitness {
                            property: "left_alternativity".to_string(),
                            level,
                            algebra: algebra.clone(),
                            lhs_label: format!("((e_{i}+e_{j})^2) * e_{k}"),
                            rhs_label: format!("(e_{i}+e_{j}) * ((e_{i}+e_{j}) * e_{k})"),
                            operands: vec![a.coeffs.clone(), b.coeffs.clone()],
                            discrepancy_norm: diff,
                        });
                        break 'alt;
                    }
                }
            }
        }
    }

    // 4. Zero-divisor witness search over 2-term basis combinations
    //    (e_i + e_j) * (e_p +/- e_q) = 0 with ||a|| = ||b|| = sqrt(2).
    let zero_divisor_witness = if level >= 4 {
        find_sedenion_zero_divisor(level, &basis)
    } else {
        None
    };

    let metadata = cayley_dickson_metadata(level, dim);

    CayleyDicksonLevelReport {
        level,
        dim,
        algebra,
        is_commutative: commutativity_failure.is_none(),
        is_associative: associativity_failure.is_none(),
        is_alternative: alternativity_failure.is_none(),
        has_zero_divisors: zero_divisor_witness.is_some(),
        commutativity_failure,
        associativity_failure,
        alternativity_failure,
        zero_divisor_witness,
        metadata,
    }
}

/// Deterministic canonical zero-divisor witness in sedenions ($\mathbb{S}$, dim 16).
pub fn sedenion_zero_divisor_witness() -> ZeroDivisorWitness {
    let report = diagnose_cayley_dickson_level(4);
    report
        .zero_divisor_witness
        .expect("sedenions (dim 16) provably contain zero divisors")
}

fn find_sedenion_zero_divisor(level: u8, basis: &[CayleyDickson]) -> Option<ZeroDivisorWitness> {
    let dim = basis.len();
    let half = dim / 2;
    let algebra = CayleyDickson::algebra_name(level).to_string();
    // Standard sedenion zero divisors pair a low-half imaginary unit e_i (1..half)
    // with a high-half unit e_j (half+1..dim).
    for i in 1..half {
        for j in (half + 1)..dim {
            let a = basis[i].add(&basis[j]).expect("same level");
            for p in 1..half {
                if p == i {
                    continue;
                }
                for q in (half + 1)..dim {
                    if q == j {
                        continue;
                    }
                    for &sign in &[1.0, -1.0] {
                        let b = if sign > 0.0 {
                            basis[p].add(&basis[q]).expect("same level")
                        } else {
                            basis[p].sub(&basis[q]).expect("same level")
                        };
                        let prod = a.mul(&b).expect("same level");
                        let prod_norm = prod.norm();
                        if prod_norm < 1e-12 {
                            let op = if sign > 0.0 { "+" } else { "-" };
                            let norm_a = a.norm();
                            let norm_b = b.norm();
                            return Some(ZeroDivisorWitness {
                                level,
                                algebra,
                                a_label: format!("e_{i} + e_{j}"),
                                b_label: format!("e_{p} {op} e_{q}"),
                                a: a.coeffs,
                                b: b.coeffs,
                                norm_a,
                                norm_b,
                                product_norm: prod_norm,
                            });
                        }
                    }
                }
            }
        }
    }
    None
}

fn cayley_dickson_metadata(level: u8, dim: usize) -> AlgebraMetadata {
    let (assoc, zd, inv) = match level {
        0 => (
            "Commutative and associative ordered field",
            "None (integral domain / field)",
            "Every nonzero element x has inverse 1/x",
        ),
        1 => (
            "Commutative and associative field; loses total ordering",
            "None (field)",
            "Every nonzero z has inverse conj(z)/|z|^2",
        ),
        2 => (
            "Associative division ring; LOSES commutativity (e_1*e_2 != e_2*e_1)",
            "None (division ring)",
            "Every nonzero q has inverse conj(q)/|q|^2",
        ),
        3 => (
            "Alternative division algebra; LOSES associativity ((e_1*e_2)*e_4 != e_1*(e_2*e_4))",
            "None (normed division algebra, ||xy|| = ||x|| ||y||)",
            "Every nonzero o has inverse conj(o)/|o|^2",
        ),
        _ => (
            "Power-associative ONLY; LOSES alternativity and associativity",
            "EXPLICIT ZERO DIVISORS (a != 0, b != 0, a*b = 0); norm is NOT multiplicative",
            "Left/right inverses fail on zero-divisor subspace; unguarded division is unsound",
        ),
    };
    AlgebraMetadata {
        name: format!("Cayley-Dickson Level {level}: {}", CayleyDickson::algebra_name(level)),
        dimension: dim,
        admissible_objects_and_morphisms: format!(
            "Vectors in R^{dim} with recursive doubling product (a,b)(c,d) = (ac - d*b, da + bc*)"
        ),
        composition_and_identity_laws:
            "Unital algebra with identity e_0 = (1, 0, ..., 0); composition obeys strictly weaker laws at each doubling"
                .to_string(),
        invertibility_conditions: inv.to_string(),
        associativity_status: assoc.to_string(),
        zero_divisors_and_degeneracies: zd.to_string(),
        metric_and_topology: format!("Euclidean L2 norm on R^{dim}"),
        representation_capacity: format!("{dim} real degrees of freedom"),
        computational_complexity: format!(
            "O(dim^2) = {} scalar ops per product via recursive doubling",
            dim * dim
        ),
        numerical_stability:
            "Exact for integer basis witnesses; caution required near sedenion zero-divisor cone"
                .to_string(),
    }
}
