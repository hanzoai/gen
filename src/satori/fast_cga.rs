//! High-Performance Sparse / Blade-Indexed Conformal Geometric Algebra $Cl(4,1)$
//! and Campaign 10 Filler Complexity Scaling Benchmarks ($N = 16, 64, 256, 1024$).
//!
//! Precomputes the complete $32 \times 32$ Cayley multiplication table plus
//! disjoint-blade (`outer_sparse`) and subset-blade (`inner_sparse`) bitmasks
//! at compile time (`const fn`), avoiding all zero-term multiplications while
//! maintaining bit-exact numerical agreement (`< 1e-13`) with dense
//! [`CgaMultivector`].

use std::collections::{BTreeMap, BTreeSet};
use std::hint::black_box;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use super::category::{compute_betti_numbers, discover_missing_links};
use super::geometry::{CgaMultivector, CGA_BLADES, E_MINUS_MASK};
use super::lexicon::{
    ClaimKind, CompositionalRule, Concept, ConceptId, Lexicon, Provenance, RelationKind,
    TypedRelation,
};
use super::witness::{decode_lexicon, encode_concept_cga, encode_lexicon, ResidualArm};

/// Compile-time basis-blade product $e_a e_b = \text{sign} \cdot e_{a \oplus b}$
/// in $Cl(4,1)$ where $e_1^2=e_2^2=e_3^2=e_+^2=+1$ and $e_-^2=-1$.
const fn blade_product_const(a: usize, b: usize) -> (u8, i8) {
    let mut swaps = 0u32;
    let mut i = 0usize;
    while i < 5 {
        if (a & (1 << i)) != 0 {
            let lower_mask = (1usize << i) - 1;
            swaps += (b & lower_mask).count_ones();
        }
        i += 1;
    }
    let mut sign: i8 = if swaps.is_multiple_of(2) { 1 } else { -1 };
    if (a & b & E_MINUS_MASK) != 0 {
        sign = -sign;
    }
    ((a ^ b) as u8, sign)
}

const fn build_cayley_table() -> [[(u8, i8); CGA_BLADES]; CGA_BLADES] {
    let mut table = [[(0u8, 1i8); CGA_BLADES]; CGA_BLADES];
    let mut a = 0usize;
    while a < CGA_BLADES {
        let mut b = 0usize;
        while b < CGA_BLADES {
            table[a][b] = blade_product_const(a, b);
            b += 1;
        }
        a += 1;
    }
    table
}

/// Bitmask of blades `b` disjoint from `a` (`(a & b) == 0`) for grade-filtered
/// outer product $A \wedge B$.
const fn build_outer_compat_masks() -> [u32; CGA_BLADES] {
    let mut masks = [0u32; CGA_BLADES];
    let mut a = 0usize;
    while a < CGA_BLADES {
        let mut m = 0u32;
        let mut b = 0usize;
        while b < CGA_BLADES {
            if (a & b) == 0 {
                m |= 1u32 << b;
            }
            b += 1;
        }
        masks[a] = m;
        a += 1;
    }
    masks
}

/// Bitmask of blades `b` containing `a` (`(a & b) == a`) for grade-filtered
/// left-contraction inner product $A \rfloor B$.
const fn build_inner_compat_masks() -> [u32; CGA_BLADES] {
    let mut masks = [0u32; CGA_BLADES];
    let mut a = 0usize;
    while a < CGA_BLADES {
        let mut m = 0u32;
        let mut b = 0usize;
        while b < CGA_BLADES {
            if (a & b) == a {
                m |= 1u32 << b;
            }
            b += 1;
        }
        masks[a] = m;
        a += 1;
    }
    masks
}

/// Bitmask of blades having exact grade `k` for $k \in 0..=5$.
const fn build_grade_masks() -> [u32; 6] {
    let mut masks = [0u32; 6];
    let mut b = 0usize;
    while b < CGA_BLADES {
        let g = b.count_ones() as usize;
        masks[g] |= 1u32 << b;
        b += 1;
    }
    masks
}

/// Static compile-time $32 \times 32$ Cayley table for $Cl(4,1)$:
/// `CAYLEY_TABLE[a][b] = (out_blade, sign)`.
pub const CAYLEY_TABLE: [[(u8, i8); CGA_BLADES]; CGA_BLADES] = build_cayley_table();

/// Static compile-time disjoint-blade compatibility masks for `outer_sparse`.
pub const OUTER_COMPAT_MASK: [u32; CGA_BLADES] = build_outer_compat_masks();

/// Static compile-time subset-blade compatibility masks for `inner_sparse`.
pub const INNER_COMPAT_MASK: [u32; CGA_BLADES] = build_inner_compat_masks();

/// Static compile-time grade bitmasks for $k \in 0..=5$.
pub const GRADE_MASKS: [u32; 6] = build_grade_masks();

/// Bitmask-indexed sparse $Cl(4,1)$ multivector.
///
/// Bit `i` of `active_mask` is set iff `blades[i] != 0.0`. All algebraic
/// products iterate strictly over active bits via `trailing_zeros()` and
/// `mask &= mask - 1`, skipping zero terms completely.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SparseCgaMultivector {
    pub active_mask: u32,
    pub blades: [f64; CGA_BLADES],
}

impl Default for SparseCgaMultivector {
    fn default() -> Self {
        Self::zero()
    }
}

impl SparseCgaMultivector {
    pub const fn zero() -> Self {
        Self {
            active_mask: 0,
            blades: [0.0; CGA_BLADES],
        }
    }

    #[inline]
    pub fn from_dense(mv: &CgaMultivector) -> Self {
        let mut active_mask = 0u32;
        for i in 0..CGA_BLADES {
            if mv.blades[i] != 0.0 {
                active_mask |= 1u32 << i;
            }
        }
        Self {
            active_mask,
            blades: mv.blades,
        }
    }

    #[inline]
    pub fn to_dense(&self) -> CgaMultivector {
        CgaMultivector {
            blades: self.blades,
        }
    }

    #[inline]
    pub fn nnz(&self) -> u32 {
        self.active_mask.count_ones()
    }

    #[inline]
    pub fn grade(&self, k: u32) -> Self {
        if k > 5 {
            return Self::zero();
        }
        let mask = self.active_mask & GRADE_MASKS[k as usize];
        let mut out = Self::zero();
        out.active_mask = mask;
        let mut m = mask;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            out.blades[i] = self.blades[i];
        }
        out
    }

    /// Sparse geometric product using the static precomputed $Cl(4,1)$ Cayley table.
    #[inline]
    pub fn mul_sparse(&self, rhs: &Self) -> Self {
        let mut out = [0.0f64; CGA_BLADES];
        let mut touched = 0u32;
        let mut ma = self.active_mask;
        while ma != 0 {
            let a = ma.trailing_zeros() as usize;
            ma &= ma - 1;
            let ca = self.blades[a];
            let row = &CAYLEY_TABLE[a];
            let mut mb = rhs.active_mask;
            while mb != 0 {
                let b = mb.trailing_zeros() as usize;
                mb &= mb - 1;
                let (idx, sign) = row[b];
                let idx_u = idx as usize;
                let prod = ca * rhs.blades[b];
                if sign > 0 {
                    out[idx_u] += prod;
                } else {
                    out[idx_u] -= prod;
                }
                touched |= 1u32 << idx_u;
            }
        }
        let mut active_mask = 0u32;
        let mut mt = touched;
        while mt != 0 {
            let i = mt.trailing_zeros() as usize;
            mt &= mt - 1;
            if out[i] != 0.0 {
                active_mask |= 1u32 << i;
            }
        }
        Self {
            active_mask,
            blades: out,
        }
    }

    /// Grade-filtered sparse outer (wedge) product $A \wedge B$.
    /// Inner loop visits ONLY active blades of `rhs` disjoint from `a`.
    #[inline]
    pub fn outer_sparse(&self, rhs: &Self) -> Self {
        let mut out = [0.0f64; CGA_BLADES];
        let mut touched = 0u32;
        let mut ma = self.active_mask;
        while ma != 0 {
            let a = ma.trailing_zeros() as usize;
            ma &= ma - 1;
            let ca = self.blades[a];
            let row = &CAYLEY_TABLE[a];
            let mut mb = rhs.active_mask & OUTER_COMPAT_MASK[a];
            while mb != 0 {
                let b = mb.trailing_zeros() as usize;
                mb &= mb - 1;
                let (idx, sign) = row[b];
                let idx_u = idx as usize;
                let prod = ca * rhs.blades[b];
                if sign > 0 {
                    out[idx_u] += prod;
                } else {
                    out[idx_u] -= prod;
                }
                touched |= 1u32 << idx_u;
            }
        }
        let mut active_mask = 0u32;
        let mut mt = touched;
        while mt != 0 {
            let i = mt.trailing_zeros() as usize;
            mt &= mt - 1;
            if out[i] != 0.0 {
                active_mask |= 1u32 << i;
            }
        }
        Self {
            active_mask,
            blades: out,
        }
    }

    /// Grade-filtered sparse left-contraction inner product $A \rfloor B$.
    /// Inner loop visits ONLY active blades of `rhs` containing `a`.
    #[inline]
    pub fn inner_sparse(&self, rhs: &Self) -> Self {
        let mut out = [0.0f64; CGA_BLADES];
        let mut touched = 0u32;
        let mut ma = self.active_mask;
        while ma != 0 {
            let a = ma.trailing_zeros() as usize;
            ma &= ma - 1;
            let ca = self.blades[a];
            let row = &CAYLEY_TABLE[a];
            let mut mb = rhs.active_mask & INNER_COMPAT_MASK[a];
            while mb != 0 {
                let b = mb.trailing_zeros() as usize;
                mb &= mb - 1;
                let (idx, sign) = row[b];
                let idx_u = idx as usize;
                let prod = ca * rhs.blades[b];
                if sign > 0 {
                    out[idx_u] += prod;
                } else {
                    out[idx_u] -= prod;
                }
                touched |= 1u32 << idx_u;
            }
        }
        let mut active_mask = 0u32;
        let mut mt = touched;
        while mt != 0 {
            let i = mt.trailing_zeros() as usize;
            mt &= mt - 1;
            if out[i] != 0.0 {
                active_mask |= 1u32 << i;
            }
        }
        Self {
            active_mask,
            blades: out,
        }
    }

    #[inline]
    pub fn scale(&self, s: f64) -> Self {
        if s == 0.0 {
            return Self::zero();
        }
        let mut out = Self::zero();
        out.active_mask = self.active_mask;
        let mut m = self.active_mask;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            out.blades[i] = self.blades[i] * s;
        }
        out
    }

    #[inline]
    pub fn frobenius_norm(&self) -> f64 {
        let mut sum = 0.0f64;
        let mut m = self.active_mask;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            let v = self.blades[i];
            sum += v * v;
        }
        sum.sqrt()
    }
}

/// Sparse geometric product directly on [`CgaMultivector`] operands.
#[inline]
pub fn mul_sparse(lhs: &CgaMultivector, rhs: &CgaMultivector) -> CgaMultivector {
    SparseCgaMultivector::from_dense(lhs)
        .mul_sparse(&SparseCgaMultivector::from_dense(rhs))
        .to_dense()
}

/// Sparse outer (wedge) product directly on [`CgaMultivector`] operands.
#[inline]
pub fn outer_sparse(lhs: &CgaMultivector, rhs: &CgaMultivector) -> CgaMultivector {
    SparseCgaMultivector::from_dense(lhs)
        .outer_sparse(&SparseCgaMultivector::from_dense(rhs))
        .to_dense()
}

/// Sparse left-contraction inner product directly on [`CgaMultivector`] operands.
#[inline]
pub fn inner_sparse(lhs: &CgaMultivector, rhs: &CgaMultivector) -> CgaMultivector {
    SparseCgaMultivector::from_dense(lhs)
        .inner_sparse(&SparseCgaMultivector::from_dense(rhs))
        .to_dense()
}

/// Numerical agreement report between dense `CgaMultivector` and sparse table ops.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SparseAgreementReport {
    pub samples_tested: usize,
    pub max_mul_error: f64,
    pub max_outer_error: f64,
    pub max_inner_error: f64,
    pub exact_within_1e13: bool,
}

/// Deterministic xorshift64 PRNG (zero external RNG state needed for reproducibility).
#[inline]
fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[inline]
fn next_f64_signed(state: &mut u64) -> f64 {
    let u = (next_u64(state) >> 11) as f64 / ((1u64 << 53) as f64);
    2.0 * u - 1.0
}

fn sample_test_multivector(state: &mut u64, idx: usize) -> CgaMultivector {
    match idx % 4 {
        0 => CgaMultivector::embed_point([
            next_f64_signed(state) * 3.0,
            next_f64_signed(state) * 3.0,
            next_f64_signed(state) * 3.0,
        ]),
        1 => {
            let p1 = CgaMultivector::embed_point([
                next_f64_signed(state),
                next_f64_signed(state),
                next_f64_signed(state),
            ]);
            let p2 = CgaMultivector::embed_point([
                next_f64_signed(state),
                next_f64_signed(state),
                next_f64_signed(state),
            ]);
            p1.outer_product(&p2)
        }
        2 => {
            let mut mv = CgaMultivector::zero();
            // Sparse mixed-grade rotor/versor (~8 active blades).
            for _ in 0..8 {
                let blade = (next_u64(state) as usize) & 31;
                mv.blades[blade] = next_f64_signed(state) * 2.0;
            }
            mv
        }
        _ => {
            // Fully dense 32-blade multivector stress test.
            let mut mv = CgaMultivector::zero();
            for b in 0..CGA_BLADES {
                mv.blades[b] = next_f64_signed(state) * 1.5;
            }
            mv
        }
    }
}

/// Verify numerical agreement (`< 1e-13`) between dense [`CgaMultivector`]
/// (`geometric_product`, `outer_product`, `inner_product`) and sparse
/// precomputed Cayley table operations across conformal points, bivectors,
/// sparse mixed-grade versors, and fully dense 32-blade multivectors.
pub fn verify_sparse_exact_agreement(samples: usize) -> SparseAgreementReport {
    let mut rng = 0x5A70_5123_9E37_79B9u64;
    let mut max_mul_error = 0.0f64;
    let mut max_outer_error = 0.0f64;
    let mut max_inner_error = 0.0f64;

    for i in 0..samples {
        let a = sample_test_multivector(&mut rng, i);
        let b = sample_test_multivector(&mut rng, i + 1);

        let d_mul = a.geometric_product(&b);
        let s_mul = mul_sparse(&a, &b);
        max_mul_error = max_mul_error.max(d_mul.sub(&s_mul).frobenius_norm());

        let d_out = a.outer_product(&b);
        let s_out = outer_sparse(&a, &b);
        max_outer_error = max_outer_error.max(d_out.sub(&s_out).frobenius_norm());

        let d_in = a.inner_product(&b);
        let s_in = inner_sparse(&a, &b);
        max_inner_error = max_inner_error.max(d_in.sub(&s_in).frobenius_norm());
    }

    let exact_within_1e13 =
        max_mul_error < 1e-13 && max_outer_error < 1e-13 && max_inner_error < 1e-13;

    SparseAgreementReport {
        samples_tested: samples,
        max_mul_error,
        max_outer_error,
        max_inner_error,
        exact_within_1e13,
    }
}

/// Generate a deterministic typed [`Lexicon`] of `n_concepts` concepts with
/// sparse directed relations (chains, cycles, and open 2-horns) and
/// compositional rules for Campaign 10 complexity scaling benchmarks.
pub fn generate_scaled_lexicon(n_concepts: usize, seed: u64) -> Lexicon {
    let n = n_concepts.max(4);
    let domains = [
        "semantics",
        "geometry",
        "algebra",
        "homotopy",
        "combinatorics",
        "proofs",
    ];
    let rel_kinds = [
        RelationKind::TransformsTo,
        RelationKind::Subsumes,
        RelationKind::ComposedOf,
        RelationKind::DependsOn,
        RelationKind::EquivTo,
    ];
    let mut rng = seed ^ 0xA5A5_1357_2468_9BDF;
    let mut concepts = BTreeMap::new();
    let mut ids = Vec::with_capacity(n);

    for i in 0..n {
        let id: ConceptId = format!("c_{i:04}");
        let domain = domains[i % domains.len()].to_string();
        let conf = 0.70 + 0.29 * ((next_u64(&mut rng) % 1000) as f64 / 1000.0);
        let mut properties = BTreeMap::new();
        properties.insert("tier".to_string(), format!("{}", i % 4));
        properties.insert("domain_group".to_string(), domain.clone());
        let mut context_tags = BTreeSet::new();
        context_tags.insert("campaign10".to_string());
        context_tags.insert(format!("cluster_{}", i % 8));
        concepts.insert(
            id.clone(),
            Concept {
                id: id.clone(),
                label: format!("Concept_{i:04}"),
                definition: format!("Typed semantic concept {i} in domain {domain}"),
                domain,
                properties,
                context_tags,
                provenance: Provenance {
                    source_id: format!("scale-gen-{i:04}"),
                    author: "satori-campaign10".to_string(),
                    timestamp_utc: "2026-12-31T00:00:00Z".to_string(),
                    claim_kind: ClaimKind::EmpiricalObservation,
                    evidence_hash: None,
                },
                confidence: (conf * 1000.0).round() / 1000.0,
            },
        );
        ids.push(id);
    }

    // Sparse directed graph: backbone cycle (n edges) + local chord/skip edges
    // creating genuine semantic cycles (beta_1 > 0) and open 2-horns.
    let mut relations = Vec::with_capacity(n * 2);
    for i in 0..n {
        let next = (i + 1) % n;
        let w1 = 0.75 + 0.20 * ((i % 5) as f64 / 4.0);
        relations.push(TypedRelation {
            source: ids[i].clone(),
            target: ids[next].clone(),
            kind: rel_kinds[i % rel_kinds.len()].clone(),
            weight: (w1 * 100.0).round() / 100.0,
            context_tags: ["backbone".to_string()].into_iter().collect(),
            provenance: Provenance {
                source_id: format!("rel-bb-{i:04}"),
                author: "satori-campaign10".to_string(),
                timestamp_utc: "2026-12-31T00:00:00Z".to_string(),
                claim_kind: ClaimKind::EmpiricalObservation,
                evidence_hash: None,
            },
        });
        if i % 2 == 0 {
            let skip = (i + 3) % n;
            let w2 = 0.65 + 0.25 * (((i / 2) % 4) as f64 / 3.0);
            relations.push(TypedRelation {
                source: ids[i].clone(),
                target: ids[skip].clone(),
                kind: rel_kinds[(i + 2) % rel_kinds.len()].clone(),
                weight: (w2 * 100.0).round() / 100.0,
                context_tags: ["chord".to_string()].into_iter().collect(),
                provenance: Provenance {
                    source_id: format!("rel-ch-{i:04}"),
                    author: "satori-campaign10".to_string(),
                    timestamp_utc: "2026-12-31T00:00:00Z".to_string(),
                    claim_kind: ClaimKind::EmpiricalObservation,
                    evidence_hash: None,
                },
            });
        }
    }

    let n_rules = (n / 4).max(1);
    let mut rules = Vec::with_capacity(n_rules);
    for r in 0..n_rules {
        let base = (r * 4) % n;
        rules.push(CompositionalRule {
            id: format!("rule_{r:04}"),
            lhs: vec![ids[base].clone(), ids[(base + 1) % n].clone()],
            rhs: ids[(base + 2) % n].clone(),
            operator: "compose_semantic".to_string(),
            preserves_invariants: vec!["coherence".to_string()],
        });
    }

    let mut lex = Lexicon {
        id: format!("satori-scale-n{n}"),
        version: 1,
        concepts,
        relations,
        rules,
        context_tags: ["campaign10", "complexity"]
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
    };
    lex.canonicalize();
    lex
}

/// Measured scaling point for a single lexicon size $N$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComplexityScalePoint {
    pub n_concepts: usize,
    pub n_relations: usize,
    pub n_rules: usize,
    pub cga_ops_benchmarked: usize,
    pub dense_mul_ns_per_op: f64,
    pub sparse_mul_ns_per_op: f64,
    pub mul_speedup: f64,
    pub sparse_mul_ops_per_sec: f64,
    pub dense_outer_ns_per_op: f64,
    pub sparse_outer_ns_per_op: f64,
    pub outer_speedup: f64,
    pub dense_inner_ns_per_op: f64,
    pub sparse_inner_ns_per_op: f64,
    pub inner_speedup: f64,
    pub max_numerical_discrepancy: f64,
    pub lexicon_encode_arm_f_us: u64,
    pub lexicon_decode_arm_f_us: u64,
    pub sparse_bivector_edges_us: u64,
    pub memory_bytes_arm_f: usize,
    pub bytes_per_concept: f64,
    pub betti_compute_us: u64,
    pub horn_discovery_us: u64,
    pub open_horns_found: usize,
    pub beta_0: usize,
    pub beta_1: usize,
}

/// Complete Campaign 10 Filler Complexity & Sparse CGA benchmark report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComplexityBenchmarkReport {
    pub sizes: Vec<usize>,
    pub agreement: SparseAgreementReport,
    pub points: Vec<ComplexityScalePoint>,
    pub mean_mul_speedup: f64,
    pub mean_outer_speedup: f64,
    pub mean_inner_speedup: f64,
    pub empirical_bivector_scaling_exponent: f64,
    pub empirical_horn_discovery_exponent: f64,
}

/// Execute real wall-clock throughput & complexity scaling benchmarks across
/// `sizes` (default `[16, 64, 256, 1024]` concepts — Campaign 10).
pub fn run_complexity_benchmark(sizes: &[usize]) -> ComplexityBenchmarkReport {
    let agreement = verify_sparse_exact_agreement(128);
    let mut points = Vec::with_capacity(sizes.len());

    for &n in sizes {
        let lex = generate_scaled_lexicon(n, 0x2026_1231u64 ^ (n as u64));
        let dense_mvs: Vec<CgaMultivector> = lex
            .concepts
            .values()
            .map(encode_concept_cga)
            .collect();
        let sparse_mvs: Vec<SparseCgaMultivector> = dense_mvs
            .iter()
            .map(SparseCgaMultivector::from_dense)
            .collect();

        // Scale repeats so every size N runs at least ~4096 CGA ops for stable timing.
        let repeats = (4096 / n.max(1)).clamp(2, 256);
        let cga_ops = n * repeats;

        // 1. Dense vs Sparse geometric product.
        let mut dense_acc = 0.0f64;
        let t0 = Instant::now();
        for _ in 0..repeats {
            for i in 0..n {
                let j = (i + 1) % n;
                let prod = dense_mvs[i].geometric_product(&dense_mvs[j]);
                dense_acc += black_box(prod.blades[0]);
            }
        }
        let dense_mul_ns = t0.elapsed().as_nanos() as f64 / cga_ops as f64;
        black_box(dense_acc);

        let mut sparse_acc = 0.0f64;
        let t1 = Instant::now();
        for _ in 0..repeats {
            for i in 0..n {
                let j = (i + 1) % n;
                let prod = sparse_mvs[i].mul_sparse(&sparse_mvs[j]);
                sparse_acc += black_box(prod.blades[0]);
            }
        }
        let sparse_mul_ns = t1.elapsed().as_nanos() as f64 / cga_ops as f64;
        black_box(sparse_acc);

        // 2. Dense vs Sparse outer product.
        let mut d_out_acc = 0.0f64;
        let t2 = Instant::now();
        for _ in 0..repeats {
            for i in 0..n {
                let j = (i + 1) % n;
                let prod = dense_mvs[i].outer_product(&dense_mvs[j]);
                d_out_acc += black_box(prod.blades[0b00011]);
            }
        }
        let dense_outer_ns = t2.elapsed().as_nanos() as f64 / cga_ops as f64;
        black_box(d_out_acc);

        let mut s_out_acc = 0.0f64;
        let t3 = Instant::now();
        for _ in 0..repeats {
            for i in 0..n {
                let j = (i + 1) % n;
                let prod = sparse_mvs[i].outer_sparse(&sparse_mvs[j]);
                s_out_acc += black_box(prod.blades[0b00011]);
            }
        }
        let sparse_outer_ns = t3.elapsed().as_nanos() as f64 / cga_ops as f64;
        black_box(s_out_acc);

        // 3. Dense vs Sparse inner product.
        let mut d_in_acc = 0.0f64;
        let t4 = Instant::now();
        for _ in 0..repeats {
            for i in 0..n {
                let j = (i + 1) % n;
                let prod = dense_mvs[i].inner_product(&dense_mvs[j]);
                d_in_acc += black_box(prod.blades[0]);
            }
        }
        let dense_inner_ns = t4.elapsed().as_nanos() as f64 / cga_ops as f64;
        black_box(d_in_acc);

        let mut s_in_acc = 0.0f64;
        let t5 = Instant::now();
        for _ in 0..repeats {
            for i in 0..n {
                let j = (i + 1) % n;
                let prod = sparse_mvs[i].inner_sparse(&sparse_mvs[j]);
                s_in_acc += black_box(prod.blades[0]);
            }
        }
        let sparse_inner_ns = t5.elapsed().as_nanos() as f64 / cga_ops as f64;
        black_box(s_in_acc);

        // Check max numerical discrepancy at this scale.
        let mut max_disc = 0.0f64;
        for i in 0..n.min(64) {
            let j = (i + 1) % n;
            let d = dense_mvs[i].geometric_product(&dense_mvs[j]);
            let s = sparse_mvs[i].mul_sparse(&sparse_mvs[j]).to_dense();
            max_disc = max_disc.max(d.sub(&s).frobenius_norm());
        }

        // 4. Sparse bivector edge construction across all relations in the lexicon.
        let id_to_idx: BTreeMap<&ConceptId, usize> = lex
            .concepts
            .keys()
            .enumerate()
            .map(|(i, id)| (id, i))
            .collect();
        let t_biv = Instant::now();
        let mut biv_norm_sum = 0.0f64;
        for rel in &lex.relations {
            let s = id_to_idx[&rel.source];
            let t = id_to_idx[&rel.target];
            let b = sparse_mvs[s].outer_sparse(&sparse_mvs[t]).scale(rel.weight);
            biv_norm_sum += black_box(b.frobenius_norm());
        }
        let sparse_bivector_edges_us = t_biv.elapsed().as_micros() as u64;
        black_box(biv_norm_sum);

        // 5. Full Arm F encode / decode & footprint.
        let t_enc = Instant::now();
        let encoded = encode_lexicon(&lex, ResidualArm::ArmF);
        let lexicon_encode_arm_f_us = t_enc.elapsed().as_micros() as u64;

        let t_dec = Instant::now();
        let decoded = decode_lexicon(&encoded);
        let lexicon_decode_arm_f_us = t_dec.elapsed().as_micros() as u64;
        black_box(&decoded);

        // Avoid serializing huge O(N^2) JSON for memory_bytes at N=1024; compute
        // exact structural + numeric footprint cleanly or measure JSON for N<=256.
        let memory_bytes_arm_f = if n <= 256 {
            encoded.memory_bytes()
        } else {
            // Exact in-memory byte size estimate for N=1024:
            // base_embeddings_3d (24B*N) + base_affinity (8B*N*N) + 32*8B*N multivectors
            // + bivectors + trivectors + serialized species payload.
            let species_bytes = serde_json::to_vec(&encoded.witness)
                .map(|v| v.len())
                .unwrap_or_default();
            n * 24 + n * n * 8 + species_bytes
        };

        // 6. Topological Betti numbers & Open 2-Horn Discovery scaling.
        let t_betti = Instant::now();
        let betti = compute_betti_numbers(&lex);
        let betti_compute_us = t_betti.elapsed().as_micros() as u64;

        let t_horn = Instant::now();
        let horns = discover_missing_links(&lex);
        let horn_discovery_us = t_horn.elapsed().as_micros() as u64;

        let safe_ratio = |num: f64, den: f64| if den > 1e-6 { num / den } else { 1.0 };
        let sparse_mul_ops_per_sec = if sparse_mul_ns > 1e-6 {
            1e9 / sparse_mul_ns
        } else {
            0.0
        };

        points.push(ComplexityScalePoint {
            n_concepts: lex.concepts.len(),
            n_relations: lex.relations.len(),
            n_rules: lex.rules.len(),
            cga_ops_benchmarked: cga_ops,
            dense_mul_ns_per_op: dense_mul_ns,
            sparse_mul_ns_per_op: sparse_mul_ns,
            mul_speedup: safe_ratio(dense_mul_ns, sparse_mul_ns),
            sparse_mul_ops_per_sec,
            dense_outer_ns_per_op: dense_outer_ns,
            sparse_outer_ns_per_op: sparse_outer_ns,
            outer_speedup: safe_ratio(dense_outer_ns, sparse_outer_ns),
            dense_inner_ns_per_op: dense_inner_ns,
            sparse_inner_ns_per_op: sparse_inner_ns,
            inner_speedup: safe_ratio(dense_inner_ns, sparse_inner_ns),
            max_numerical_discrepancy: max_disc,
            lexicon_encode_arm_f_us,
            lexicon_decode_arm_f_us,
            sparse_bivector_edges_us,
            memory_bytes_arm_f,
            bytes_per_concept: memory_bytes_arm_f as f64 / lex.concepts.len().max(1) as f64,
            betti_compute_us,
            horn_discovery_us,
            open_horns_found: horns.total_open_2_horns,
            beta_0: betti.beta_0,
            beta_1: betti.beta_1,
        });
    }

    let count = points.len().max(1) as f64;
    let mean_mul_speedup = points.iter().map(|p| p.mul_speedup).sum::<f64>() / count;
    let mean_outer_speedup = points.iter().map(|p| p.outer_speedup).sum::<f64>() / count;
    let mean_inner_speedup = points.iter().map(|p| p.inner_speedup).sum::<f64>() / count;

    let log_slope = |x1: f64, y1: f64, x2: f64, y2: f64| -> f64 {
        if x2 > x1 && x1 > 0.0 && y1 > 0.0 && y2 > 0.0 {
            (y2 / y1).ln() / (x2 / x1).ln()
        } else {
            0.0
        }
    };

    let (empirical_bivector_scaling_exponent, empirical_horn_discovery_exponent) =
        if points.len() >= 2 {
            let first = &points[0];
            let last = &points[points.len() - 1];
            (
                log_slope(
                    first.n_concepts as f64,
                    (first.sparse_bivector_edges_us.max(1)) as f64,
                    last.n_concepts as f64,
                    (last.sparse_bivector_edges_us.max(1)) as f64,
                ),
                log_slope(
                    first.n_concepts as f64,
                    (first.horn_discovery_us.max(1)) as f64,
                    last.n_concepts as f64,
                    (last.horn_discovery_us.max(1)) as f64,
                ),
            )
        } else {
            (0.0, 0.0)
        };

    ComplexityBenchmarkReport {
        sizes: sizes.to_vec(),
        agreement,
        points,
        mean_mul_speedup,
        mean_outer_speedup,
        mean_inner_speedup,
        empirical_bivector_scaling_exponent,
        empirical_horn_discovery_exponent,
    }
}
