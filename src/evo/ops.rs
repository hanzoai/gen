//! Pure-Rust evolutionary weight-space operators:
//! - `project`: streaming Modified Gram-Schmidt orthogonal projection (`max_ortho_leak < 1e-5`)
//! - `soup`: Linear, TIES, and DARE weight-space recombination with SHA-256 receipts
//! - `compose`: 3-tier `Global ⊕ P_⊥(Project) ⊕ P_⊥(User)` composition with full cosine/norm/ortho-leak audit
//! - `aggregate`: Byzantine-robust federated aggregation (`trimmed-mean`, `krum`, `ties-robust`)
//!   with cosine trust filter, per-contributor L2 clip, optional seeded DP Gaussian noise,
//!   and canonical `PouiWorkReceipt` (`NullspaceDeltaStep`) emission.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::rsi::poui::{
    PouiSettlementSubmission, PouiWorkClass, PouiWorkReceipt, HANZO_MAINNET_CHAIN_ID,
};
use crate::wsp::math::hex_encode;

use super::safetensors::{
    sum_sq_f32, worker_threads, write_bytes_atomic, SafetensorsFile, TensorF32,
};
use super::{SplitMix64, MAX_ORTHO_LEAK_CEILING, POUI_SETTLEMENT_CONTRACT};

/// Minimum total elements across tensors before spawning parallel tensor workers.
const PARALLEL_ELEM_THRESHOLD: usize = 65_536;

// ---------------------------------------------------------------------------
// Shared linear-algebra helpers (8-way unrolled FP64 accumulators)
// ---------------------------------------------------------------------------

#[inline]
fn f32_to_f64_vec(src: &[f32]) -> Vec<f64> {
    src.iter().map(|&v| f64::from(v)).collect()
}

#[inline]
fn f64_to_f32_vec(src: &[f64]) -> Vec<f32> {
    src.iter().map(|&v| v as f32).collect()
}

/// 8-way unrolled FP64 dot product.
#[inline]
fn dot_f64_fast(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let mut s4 = 0.0f64;
    let mut s5 = 0.0f64;
    let mut s6 = 0.0f64;
    let mut s7 = 0.0f64;
    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    for (x, y) in ac.iter().zip(bc.iter()) {
        s0 += x[0] * y[0];
        s1 += x[1] * y[1];
        s2 += x[2] * y[2];
        s3 += x[3] * y[3];
        s4 += x[4] * y[4];
        s5 += x[5] * y[5];
        s6 += x[6] * y[6];
        s7 += x[7] * y[7];
    }
    let mut tail = 0.0f64;
    for (&x, &y) in ar.iter().zip(br.iter()) {
        tail += x * y;
    }
    ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) + tail
}

/// 8-way unrolled FP64 sum of squares.
#[inline]
fn sum_sq_f64_fast(a: &[f64]) -> f64 {
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let mut s4 = 0.0f64;
    let mut s5 = 0.0f64;
    let mut s6 = 0.0f64;
    let mut s7 = 0.0f64;
    let (chunks, rem) = a.as_chunks::<8>();
    for c in chunks {
        s0 += c[0] * c[0];
        s1 += c[1] * c[1];
        s2 += c[2] * c[2];
        s3 += c[3] * c[3];
        s4 += c[4] * c[4];
        s5 += c[5] * c[5];
        s6 += c[6] * c[6];
        s7 += c[7] * c[7];
    }
    let mut tail = 0.0f64;
    for &x in rem {
        tail += x * x;
    }
    ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) + tail
}

/// 8-way unrolled FP64 L2 norm.
#[inline]
fn l2_norm_f64_fast(a: &[f64]) -> f64 {
    sum_sq_f64_fast(a).sqrt()
}

/// 8-way unrolled fused `(dot(a, b), sum(a^2), sum(b^2))` in FP64 over two FP32 slices.
#[inline]
fn dot_aa_bb_f32_fast(a: &[f32], b: &[f32]) -> (f64, f64, f64) {
    debug_assert_eq!(a.len(), b.len());
    let mut ab0 = 0.0f64;
    let mut ab1 = 0.0f64;
    let mut ab2 = 0.0f64;
    let mut ab3 = 0.0f64;
    let mut ab4 = 0.0f64;
    let mut ab5 = 0.0f64;
    let mut ab6 = 0.0f64;
    let mut ab7 = 0.0f64;

    let mut aa0 = 0.0f64;
    let mut aa1 = 0.0f64;
    let mut aa2 = 0.0f64;
    let mut aa3 = 0.0f64;
    let mut aa4 = 0.0f64;
    let mut aa5 = 0.0f64;
    let mut aa6 = 0.0f64;
    let mut aa7 = 0.0f64;

    let mut bb0 = 0.0f64;
    let mut bb1 = 0.0f64;
    let mut bb2 = 0.0f64;
    let mut bb3 = 0.0f64;
    let mut bb4 = 0.0f64;
    let mut bb5 = 0.0f64;
    let mut bb6 = 0.0f64;
    let mut bb7 = 0.0f64;

    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    for (xc, yc) in ac.iter().zip(bc.iter()) {
        let x0 = f64::from(xc[0]);
        let y0 = f64::from(yc[0]);
        ab0 += x0 * y0;
        aa0 += x0 * x0;
        bb0 += y0 * y0;

        let x1 = f64::from(xc[1]);
        let y1 = f64::from(yc[1]);
        ab1 += x1 * y1;
        aa1 += x1 * x1;
        bb1 += y1 * y1;

        let x2 = f64::from(xc[2]);
        let y2 = f64::from(yc[2]);
        ab2 += x2 * y2;
        aa2 += x2 * x2;
        bb2 += y2 * y2;

        let x3 = f64::from(xc[3]);
        let y3 = f64::from(yc[3]);
        ab3 += x3 * y3;
        aa3 += x3 * x3;
        bb3 += y3 * y3;

        let x4 = f64::from(xc[4]);
        let y4 = f64::from(yc[4]);
        ab4 += x4 * y4;
        aa4 += x4 * x4;
        bb4 += y4 * y4;

        let x5 = f64::from(xc[5]);
        let y5 = f64::from(yc[5]);
        ab5 += x5 * y5;
        aa5 += x5 * x5;
        bb5 += y5 * y5;

        let x6 = f64::from(xc[6]);
        let y6 = f64::from(yc[6]);
        ab6 += x6 * y6;
        aa6 += x6 * x6;
        bb6 += y6 * y6;

        let x7 = f64::from(xc[7]);
        let y7 = f64::from(yc[7]);
        ab7 += x7 * y7;
        aa7 += x7 * x7;
        bb7 += y7 * y7;
    }

    let mut ab_t = 0.0f64;
    let mut aa_t = 0.0f64;
    let mut bb_t = 0.0f64;
    for (&x, &y) in ar.iter().zip(br.iter()) {
        let xd = f64::from(x);
        let yd = f64::from(y);
        ab_t += xd * yd;
        aa_t += xd * xd;
        bb_t += yd * yd;
    }

    let ab = ((ab0 + ab1) + (ab2 + ab3)) + ((ab4 + ab5) + (ab6 + ab7)) + ab_t;
    let aa = ((aa0 + aa1) + (aa2 + aa3)) + ((aa4 + aa5) + (aa6 + aa7)) + aa_t;
    let bb = ((bb0 + bb1) + (bb2 + bb3)) + ((bb4 + bb5) + (bb6 + bb7)) + bb_t;
    (ab, aa, bb)
}

/// 8-way unrolled FP64 dot product over two FP32 slices.
#[inline]
fn dot_f32_fast(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let mut s4 = 0.0f64;
    let mut s5 = 0.0f64;
    let mut s6 = 0.0f64;
    let mut s7 = 0.0f64;
    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    for (x, y) in ac.iter().zip(bc.iter()) {
        s0 += f64::from(x[0]) * f64::from(y[0]);
        s1 += f64::from(x[1]) * f64::from(y[1]);
        s2 += f64::from(x[2]) * f64::from(y[2]);
        s3 += f64::from(x[3]) * f64::from(y[3]);
        s4 += f64::from(x[4]) * f64::from(y[4]);
        s5 += f64::from(x[5]) * f64::from(y[5]);
        s6 += f64::from(x[6]) * f64::from(y[6]);
        s7 += f64::from(x[7]) * f64::from(y[7]);
    }
    let mut tail = 0.0f64;
    for (&x, &y) in ar.iter().zip(br.iter()) {
        tail += f64::from(x) * f64::from(y);
    }
    ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) + tail
}

/// 8-way unrolled FP64 squared L2 distance between two FP32 slices.
#[inline]
fn dist2_f32_fast(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let mut s4 = 0.0f64;
    let mut s5 = 0.0f64;
    let mut s6 = 0.0f64;
    let mut s7 = 0.0f64;
    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    for (x, y) in ac.iter().zip(bc.iter()) {
        let d0 = f64::from(x[0]) - f64::from(y[0]);
        s0 += d0 * d0;
        let d1 = f64::from(x[1]) - f64::from(y[1]);
        s1 += d1 * d1;
        let d2 = f64::from(x[2]) - f64::from(y[2]);
        s2 += d2 * d2;
        let d3 = f64::from(x[3]) - f64::from(y[3]);
        s3 += d3 * d3;
        let d4 = f64::from(x[4]) - f64::from(y[4]);
        s4 += d4 * d4;
        let d5 = f64::from(x[5]) - f64::from(y[5]);
        s5 += d5 * d5;
        let d6 = f64::from(x[6]) - f64::from(y[6]);
        s6 += d6 * d6;
        let d7 = f64::from(x[7]) - f64::from(y[7]);
        s7 += d7 * d7;
    }
    let mut tail = 0.0f64;
    for (&x, &y) in ar.iter().zip(br.iter()) {
        let d = f64::from(x) - f64::from(y);
        tail += d * d;
    }
    ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) + tail
}

#[inline]
fn finalize_cosine(ab: f64, aa: f64, bb: f64) -> f64 {
    let denom = aa.sqrt() * bb.sqrt();
    if denom <= 1e-15 {
        0.0
    } else {
        (ab / denom).clamp(-1.0, 1.0)
    }
}

/// Cosine similarity between two equal-length FP64 vectors; returns `0.0` if either norm is zero.
pub fn cosine_f64(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let na = l2_norm_f64_fast(a);
    let nb = l2_norm_f64_fast(b);
    if na <= 1e-15 || nb <= 1e-15 {
        return 0.0;
    }
    (dot_f64_fast(a, b) / (na * nb)).clamp(-1.0, 1.0)
}

/// Cosine similarity between two FP32 slices accumulated in FP64.
pub fn cosine_f32(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let (ab, aa, bb) = dot_aa_bb_f32_fast(a, b);
    finalize_cosine(ab, aa, bb)
}

/// Parallel multi-file `.safetensors` loader bounded to prevent thread oversubscription.
fn read_safetensors_parallel(paths: &[&Path]) -> Result<Vec<(SafetensorsFile, String)>> {
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    if paths.len() == 1 {
        return Ok(vec![SafetensorsFile::read_file(paths[0])?]);
    }
    let avail = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    let per_file = (avail / paths.len()).max(1);
    let results: Vec<Result<(SafetensorsFile, String)>> = std::thread::scope(|s| {
        let handles: Vec<_> = paths
            .iter()
            .map(|&p| s.spawn(move || SafetensorsFile::read_file_with_threads(p, Some(per_file))))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("parallel file read worker panicked"))
            .collect()
    });
    let mut out = Vec::with_capacity(results.len());
    for r in results {
        out.push(r?);
    }
    Ok(out)
}

/// Two-pass Modified Gram-Schmidt orthonormalization of owned FP64 vectors (zero extra clone).
fn orthonormalize_mgs_owned(vectors: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(vectors.len());
    for mut v in vectors {
        for _ in 0..2 {
            for u in &basis {
                let coeff = dot_f64_fast(&v, u);
                for (vi, &ui) in v.iter_mut().zip(u.iter()) {
                    *vi -= coeff * ui;
                }
            }
        }
        let n = l2_norm_f64_fast(&v);
        if n > 1e-12 && n.is_finite() {
            let inv_n = 1.0 / n;
            for vi in &mut v {
                *vi *= inv_n;
            }
            basis.push(v);
        }
    }
    basis
}

/// Specialized fast two-pass FP64 Gram-Schmidt projection onto the orthogonal complement of a
/// single FP32 basis vector: avoids allocating a `Vec<f64>` copy of the basis and fuses norms/leak.
fn project_vector_orthogonal_single(delta_f32: &[f32], basis_f32: &[f32]) -> (Vec<f32>, f64) {
    let n = delta_f32.len();
    let (dot_db, orig_sq, b_sq) = dot_aa_bb_f32_fast(delta_f32, basis_f32);
    let b_norm = b_sq.sqrt();
    if b_norm <= 1e-12 || !b_norm.is_finite() {
        return (delta_f32.to_vec(), 0.0);
    }
    let orig_norm = orig_sq.sqrt();
    if orig_norm <= 1e-15 {
        return (vec![0.0f32; n], 0.0);
    }

    // Pass 1: v = d - (dot(d, b) / ||b||^2) * b, accumulating dot(v, b) in the same pass.
    let scale1 = dot_db / b_sq;
    let mut v = Vec::with_capacity(n);
    let mut dot_vb = 0.0f64;
    for (&d, &b) in delta_f32.iter().zip(basis_f32.iter()) {
        let bf = f64::from(b);
        let val = f64::from(d) - scale1 * bf;
        v.push(val);
        dot_vb += val * bf;
    }

    // Pass 2: re-orthogonalize, quantize to f32, and compute proj_sq + leak in one fused pass.
    let scale2 = dot_vb / b_sq;
    let mut out_f32 = Vec::with_capacity(n);
    let mut proj_sq = 0.0f64;
    let mut out_sq = 0.0f64;
    let mut out_b_dot = 0.0f64;
    for (&vi, &b) in v.iter().zip(basis_f32.iter()) {
        let bf = f64::from(b);
        let v2 = vi - scale2 * bf;
        proj_sq += v2 * v2;
        let q = v2 as f32;
        let qf = f64::from(q);
        out_f32.push(q);
        out_sq += qf * qf;
        out_b_dot += qf * bf;
    }

    let proj_norm = proj_sq.sqrt();
    if proj_norm <= orig_norm * 1e-6 || proj_norm <= 1e-12 {
        return (vec![0.0f32; n], 0.0);
    }

    let leak = finalize_cosine(out_b_dot, out_sq, b_sq).abs();
    (out_f32, leak)
}

/// Project `delta_f32` onto the orthogonal complement of `basis_vecs` using two-pass
/// FP64 Modified Gram-Schmidt, returning `(projected_f32, max_ortho_leak_against_basis)`.
fn project_vector_orthogonal(delta_f32: &[f32], basis_vecs: &[&[f32]]) -> (Vec<f32>, f64) {
    if basis_vecs.is_empty() {
        return (delta_f32.to_vec(), 0.0);
    }
    if basis_vecs.len() == 1 {
        return project_vector_orthogonal_single(delta_f32, basis_vecs[0]);
    }
    let basis_f64: Vec<Vec<f64>> = basis_vecs.iter().map(|b| f32_to_f64_vec(b)).collect();
    let ortho = orthonormalize_mgs_owned(basis_f64);
    if ortho.is_empty() {
        return (delta_f32.to_vec(), 0.0);
    }

    let mut v = f32_to_f64_vec(delta_f32);
    let orig_norm = l2_norm_f64_fast(&v);
    if orig_norm <= 1e-15 {
        return (vec![0.0f32; delta_f32.len()], 0.0);
    }

    for _ in 0..2 {
        for u in &ortho {
            let coeff = dot_f64_fast(&v, u);
            for (vi, &ui) in v.iter_mut().zip(u.iter()) {
                *vi -= coeff * ui;
            }
        }
    }

    let proj_norm = l2_norm_f64_fast(&v);
    if proj_norm <= orig_norm * 1e-6 || proj_norm <= 1e-12 {
        return (vec![0.0f32; delta_f32.len()], 0.0);
    }

    let out_f32 = f64_to_f32_vec(&v);
    let out_sq = sum_sq_f32(&out_f32);
    let mut max_leak = 0.0f64;
    for b in basis_vecs {
        let (ab, _, bb) = dot_aa_bb_f32_fast(&out_f32, b);
        let leak = finalize_cosine(ab, out_sq, bb).abs();
        if leak > max_leak {
            max_leak = leak;
        }
    }
    (out_f32, max_leak)
}

/// Global flattened cosine similarity across all common tensors of two `SafetensorsFile`s.
fn global_cosine_safetensors(a: &SafetensorsFile, b: &SafetensorsFile) -> Result<f64> {
    let mut pairs: Vec<(&[f32], &[f32])> = Vec::with_capacity(a.tensors.len());
    let mut total_elems = 0usize;
    for (name, ta) in &a.tensors {
        if let Some(tb) = b.tensors.get(name) {
            if ta.shape != tb.shape {
                bail!(
                    "tensor '{name}' shape mismatch: {:?} vs {:?}",
                    ta.shape,
                    tb.shape
                );
            }
            total_elems += ta.data.len();
            pairs.push((ta.data.as_slice(), tb.data.as_slice()));
        }
    }
    if pairs.is_empty() {
        bail!("no common tensors found between compared safetensors files");
    }
    let threads = if total_elems >= PARALLEL_ELEM_THRESHOLD {
        worker_threads(pairs.len())
    } else {
        1
    };
    let (ab, aa, bb) = if threads <= 1 {
        let mut ab = 0.0f64;
        let mut aa = 0.0f64;
        let mut bb = 0.0f64;
        for (x, y) in pairs {
            let (p_ab, p_aa, p_bb) = dot_aa_bb_f32_fast(x, y);
            ab += p_ab;
            aa += p_aa;
            bb += p_bb;
        }
        (ab, aa, bb)
    } else {
        let chunk_size = pairs.len().div_ceil(threads);
        let partials: Vec<(f64, f64, f64)> = std::thread::scope(|s| {
            let handles: Vec<_> = pairs
                .chunks(chunk_size)
                .map(|chunk| {
                    s.spawn(move || {
                        let mut ab = 0.0f64;
                        let mut aa = 0.0f64;
                        let mut bb = 0.0f64;
                        for &(x, y) in chunk {
                            let (p_ab, p_aa, p_bb) = dot_aa_bb_f32_fast(x, y);
                            ab += p_ab;
                            aa += p_aa;
                            bb += p_bb;
                        }
                        (ab, aa, bb)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("global_cosine worker panicked"))
                .collect()
        });
        partials
            .into_iter()
            .fold((0.0, 0.0, 0.0), |(ab, aa, bb), (p_ab, p_aa, p_bb)| {
                (ab + p_ab, aa + p_aa, bb + p_bb)
            })
    };
    Ok(finalize_cosine(ab, aa, bb))
}

/// Collect unified `(tensor_name -> shape)` map across multiple safetensors files, verifying
/// matching shapes wherever a tensor appears more than once.
fn unified_tensor_shapes(files: &[&SafetensorsFile]) -> Result<BTreeMap<String, Vec<usize>>> {
    let mut shapes: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for f in files {
        for (name, t) in &f.tensors {
            if let Some(existing) = shapes.get(name) {
                if existing != &t.shape {
                    bail!(
                        "tensor '{name}' shape mismatch across inputs: {:?} vs {:?}",
                        existing,
                        t.shape
                    );
                }
            } else {
                shapes.insert(name.clone(), t.shape.clone());
            }
        }
    }
    if shapes.is_empty() {
        bail!("input safetensors files contain zero tensors");
    }
    Ok(shapes)
}

// ---------------------------------------------------------------------------
// 1. `project` — Streaming Gram-Schmidt Orthogonal Projection
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectReport {
    pub op: String,
    pub delta_path: String,
    pub delta_sha256: String,
    pub basis_count: usize,
    pub basis_sha256s: Vec<String>,
    pub out_path: String,
    pub out_sha256: String,
    pub tensor_count: usize,
    pub routed_expert_tensors: usize,
    pub input_l2_norm: f64,
    pub output_l2_norm: f64,
    pub retained_energy_ratio: f64,
    pub max_ortho_leak: f64,
    pub ortho_leak_ceiling: f64,
    pub ortho_passed: bool,
}

/// Project `delta_path` orthogonal to all `basis_paths` via streaming Modified Gram-Schmidt.
/// Fail-closed on routed-expert tensors, non-finite values, shape mismatches, or `max_ortho_leak >= 1e-5`.
pub fn project_delta(
    delta_path: &Path,
    basis_paths: &[PathBuf],
    out_path: &Path,
) -> Result<ProjectReport> {
    if basis_paths.is_empty() {
        bail!("project requires at least one --basis .safetensors file");
    }

    let mut all_paths: Vec<&Path> = Vec::with_capacity(1 + basis_paths.len());
    all_paths.push(delta_path);
    for bp in basis_paths {
        all_paths.push(bp.as_path());
    }
    let mut loaded = read_safetensors_parallel(&all_paths)?;
    let (delta, delta_sha256) = loaded.remove(0);
    let mut basis_files = Vec::with_capacity(loaded.len());
    let mut basis_sha256s = Vec::with_capacity(loaded.len());
    for (bf, sha) in loaded {
        basis_files.push(bf);
        basis_sha256s.push(sha);
    }

    // Validate shapes and prepare per-tensor tasks in deterministic BTreeMap order.
    let mut tasks: Vec<(&String, &TensorF32, Vec<&[f32]>)> =
        Vec::with_capacity(delta.tensors.len());
    let mut total_elems = 0usize;
    for (name, tensor) in &delta.tensors {
        let mut basis_slices: Vec<&[f32]> = Vec::with_capacity(basis_files.len());
        for bf in &basis_files {
            if let Some(bt) = bf.tensors.get(name) {
                if bt.shape != tensor.shape {
                    bail!(
                        "basis tensor '{name}' shape mismatch: delta {:?} vs basis {:?}",
                        tensor.shape,
                        bt.shape
                    );
                }
                basis_slices.push(bt.data.as_slice());
            }
        }
        total_elems += tensor.data.len();
        tasks.push((name, tensor, basis_slices));
    }

    let threads = if total_elems >= PARALLEL_ELEM_THRESHOLD {
        worker_threads(tasks.len())
    } else {
        1
    };

    type ProjectChunkItem = (String, TensorF32, f64, f64, f64);

    let process_one = |name: &String,
                       tensor: &TensorF32,
                       basis_slices: &[&[f32]]|
     -> Result<ProjectChunkItem> {
        let in_sq = sum_sq_f32(&tensor.data);
        let (proj_data, leak) = project_vector_orthogonal(&tensor.data, basis_slices);
        let out_sq = sum_sq_f32(&proj_data);
        let out_tensor = TensorF32::new(tensor.shape.clone(), proj_data)?;
        Ok((name.clone(), out_tensor, leak, in_sq, out_sq))
    };

    let mut projected = SafetensorsFile::new();
    let mut max_ortho_leak = 0.0f64;
    let mut input_sq_sum = 0.0f64;
    let mut output_sq_sum = 0.0f64;

    if threads <= 1 {
        for (name, tensor, basis_slices) in &tasks {
            let (t_name, t_out, leak, in_sq, out_sq) = process_one(name, tensor, basis_slices)?;
            if leak > max_ortho_leak {
                max_ortho_leak = leak;
            }
            input_sq_sum += in_sq;
            output_sq_sum += out_sq;
            projected.insert_tensor(t_name, t_out)?;
        }
    } else {
        let chunk_size = tasks.len().div_ceil(threads);
        let chunk_results: Vec<Result<Vec<ProjectChunkItem>>> = std::thread::scope(|s| {
            let handles: Vec<_> = tasks
                .chunks(chunk_size)
                .map(|chunk| {
                    s.spawn(move || {
                        let mut local = Vec::with_capacity(chunk.len());
                        for (name, tensor, basis_slices) in chunk {
                            local.push(process_one(name, tensor, basis_slices)?);
                        }
                        Ok(local)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("project worker panicked"))
                .collect()
        });
        for chunk_res in chunk_results {
            for (t_name, t_out, leak, in_sq, out_sq) in chunk_res? {
                if leak > max_ortho_leak {
                    max_ortho_leak = leak;
                }
                input_sq_sum += in_sq;
                output_sq_sum += out_sq;
                projected.insert_tensor(t_name, t_out)?;
            }
        }
    }

    if !max_ortho_leak.is_finite() || max_ortho_leak >= MAX_ORTHO_LEAK_CEILING {
        bail!(
            "fail-closed: orthogonal projection leak {:.3e} exceeded ceiling {:.3e}",
            max_ortho_leak,
            MAX_ORTHO_LEAK_CEILING
        );
    }

    projected
        .metadata
        .insert("hanzo_evo_op".to_string(), "project".to_string());
    projected.metadata.insert(
        "hanzo_evo_max_ortho_leak".to_string(),
        format!("{max_ortho_leak:.6e}"),
    );
    projected
        .metadata
        .insert("hanzo_evo_routed_expert_tensors".to_string(), "0".to_string());

    let out_sha256 = projected.write_file_atomic(out_path)?;
    let input_l2_norm = input_sq_sum.sqrt();
    let output_l2_norm = output_sq_sum.sqrt();
    let retained_energy_ratio = if input_l2_norm > 1e-15 {
        (output_l2_norm * output_l2_norm) / (input_l2_norm * input_l2_norm)
    } else {
        0.0
    };

    Ok(ProjectReport {
        op: "project".to_string(),
        delta_path: delta_path.display().to_string(),
        delta_sha256,
        basis_count: basis_files.len(),
        basis_sha256s,
        out_path: out_path.display().to_string(),
        out_sha256,
        tensor_count: projected.tensors.len(),
        routed_expert_tensors: 0,
        input_l2_norm,
        output_l2_norm,
        retained_energy_ratio,
        max_ortho_leak,
        ortho_leak_ceiling: MAX_ORTHO_LEAK_CEILING,
        ortho_passed: true,
    })
}

// ---------------------------------------------------------------------------
// 2. `soup` — Weight-Space Recombination (Linear, TIES, DARE)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum SoupMethod {
    Linear,
    Ties,
    Dare,
}

impl SoupMethod {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Ties => "ties",
            Self::Dare => "dare",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SoupReport {
    pub op: String,
    pub method: SoupMethod,
    pub inputs: Vec<String>,
    pub input_sha256s: Vec<String>,
    pub weights: Vec<f64>,
    pub density: f64,
    pub seed: u64,
    pub out_path: String,
    pub out_sha256: String,
    pub receipt_sha256: String,
    pub tensor_count: usize,
    pub routed_expert_tensors: usize,
    pub output_l2_norm: f64,
}

/// Trim a slice to keep only the top `density` fraction of entries by absolute value.
/// Uses O(N) integer `select_nth_unstable` over IEEE-754 magnitude bits (`v.to_bits() & 0x7fff_ffff`),
/// which preserves exact total order for all finite `f32` values while eliminating `f32::total_cmp`
/// callback overhead and preserving bit-identical threshold & tie-breaking.
fn trim_top_density_f32(data: &[f32], density: f64, scratch_bits: &mut Vec<u32>) -> Vec<f32> {
    let n = data.len();
    if n == 0 {
        return Vec::new();
    }
    if density >= 1.0 {
        return data.to_vec();
    }
    let keep = ((n as f64) * density).ceil().clamp(1.0, n as f64) as usize;
    scratch_bits.clear();
    scratch_bits.extend(data.iter().map(|&v| v.to_bits() & 0x7fff_ffff));
    let (_, pivot_bits, _) = scratch_bits.select_nth_unstable(n - keep);
    let thresh_bits = *pivot_bits;
    let threshold = f64::from(f32::from_bits(thresh_bits));

    let mut kept = 0usize;
    let mut out = vec![0.0f32; n];
    for (dst, &v) in out.iter_mut().zip(data.iter()) {
        if (v.to_bits() & 0x7fff_ffff) > thresh_bits {
            *dst = v;
            kept += 1;
        }
    }
    // Fill ties at exact threshold deterministically in index order up to `keep`.
    if kept < keep {
        for (dst, &v) in out.iter_mut().zip(data.iter()) {
            if kept >= keep {
                break;
            }
            let d = f64::from(v);
            if *dst == 0.0 && d != 0.0 && (d.abs() - threshold).abs() <= 1e-15 {
                *dst = v;
                kept += 1;
            }
        }
    }
    out
}

/// Recombine multiple `.safetensors` deltas via `linear`, `ties`, or `dare` soup.
pub fn soup_deltas(
    method: SoupMethod,
    input_paths: &[PathBuf],
    weights: &[f64],
    density: f64,
    seed: u64,
    out_path: &Path,
) -> Result<SoupReport> {
    if input_paths.is_empty() {
        bail!("soup requires at least one input .safetensors file");
    }
    if weights.len() != input_paths.len() {
        bail!(
            "weights count ({}) must match inputs count ({})",
            weights.len(),
            input_paths.len()
        );
    }
    if weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
        bail!("all soup weights must be finite and >= 0.0");
    }
    let weight_sum: f64 = weights.iter().sum();
    if weight_sum <= 0.0 {
        bail!("sum of soup weights must be > 0.0");
    }
    if !density.is_finite() || density <= 0.0 || density > 1.0 {
        bail!("density must be finite and in (0.0, 1.0], got {density}");
    }

    let path_refs: Vec<&Path> = input_paths.iter().map(PathBuf::as_path).collect();
    let loaded_pairs = read_safetensors_parallel(&path_refs)?;
    let mut loaded = Vec::with_capacity(loaded_pairs.len());
    let mut input_sha256s = Vec::with_capacity(loaded_pairs.len());
    for (st, sha) in loaded_pairs {
        loaded.push(st);
        input_sha256s.push(sha);
    }

    let refs: Vec<&SafetensorsFile> = loaded.iter().collect();
    let shapes = unified_tensor_shapes(&refs)?;

    // Build per-tensor task descriptors in deterministic BTreeMap order, including exact
    // SplitMix64 jump offsets for bit-identical parallel DARE execution.
    let mut tasks: Vec<(&String, &Vec<usize>, usize, u64)> = Vec::with_capacity(shapes.len());
    let mut total_elems = 0usize;
    let mut rng_offset = 0u64;
    for (name, shape) in &shapes {
        let numel: usize = shape.iter().product();
        tasks.push((name, shape, numel, rng_offset));
        total_elems += numel;
        if method == SoupMethod::Dare {
            let present = loaded
                .iter()
                .filter(|st| st.tensors.contains_key(name))
                .count() as u64;
            rng_offset = rng_offset.wrapping_add(present.wrapping_mul(numel as u64));
        }
    }

    let threads = if total_elems >= PARALLEL_ELEM_THRESHOLD {
        worker_threads(tasks.len())
    } else {
        1
    };

    let base_rng = SplitMix64::new(seed);
    let process_chunk = |chunk: &[(&String, &Vec<usize>, usize, u64)]| -> Result<Vec<(String, TensorF32, f64)>> {
        let mut local = Vec::with_capacity(chunk.len());
        let mut scratch_mags: Vec<u32> = Vec::new();
        for &(name, shape, numel, step_offset) in chunk {
            let out_f32: Vec<f32> = match method {
                SoupMethod::Linear => {
                    let active: Vec<(&[f32], f64)> = loaded
                        .iter()
                        .zip(weights.iter())
                        .filter_map(|(st, &w)| {
                            st.tensors.get(name).map(|t| (t.data.as_slice(), w))
                        })
                        .collect();
                    let mut out = vec![0.0f32; numel];
                    if active.len() == 4 {
                        let (s0, w0) = active[0];
                        let (s1, w1) = active[1];
                        let (s2, w2) = active[2];
                        let (s3, w3) = active[3];
                        for i in 0..numel {
                            out[i] = (((w0 * f64::from(s0[i]) + w1 * f64::from(s1[i]))
                                + w2 * f64::from(s2[i]))
                                + w3 * f64::from(s3[i])) as f32;
                        }
                    } else if active.len() == 3 {
                        let (s0, w0) = active[0];
                        let (s1, w1) = active[1];
                        let (s2, w2) = active[2];
                        for i in 0..numel {
                            out[i] = (w0 * f64::from(s0[i])
                                + w1 * f64::from(s1[i])
                                + w2 * f64::from(s2[i])) as f32;
                        }
                    } else if active.len() == 2 {
                        let (s0, w0) = active[0];
                        let (s1, w1) = active[1];
                        for i in 0..numel {
                            out[i] = (w0 * f64::from(s0[i]) + w1 * f64::from(s1[i])) as f32;
                        }
                    } else if active.len() == 1 {
                        let (s0, w0) = active[0];
                        for i in 0..numel {
                            out[i] = (w0 * f64::from(s0[i])) as f32;
                        }
                    } else {
                        let mut acc = vec![0.0f64; numel];
                        for (slice, w) in active {
                            for (a, &val) in acc.iter_mut().zip(slice.iter()) {
                                *a += w * f64::from(val);
                            }
                        }
                        for (dst, &a) in out.iter_mut().zip(acc.iter()) {
                            *dst = a as f32;
                        }
                    }
                    out
                }
                SoupMethod::Ties => {
                    let mut trimmed: Vec<Vec<f32>> = Vec::with_capacity(loaded.len());
                    for st in &loaded {
                        match st.tensors.get(name) {
                            Some(t) => {
                                trimmed.push(trim_top_density_f32(&t.data, density, &mut scratch_mags))
                            }
                            None => trimmed.push(vec![0.0f32; numel]),
                        }
                    }
                    let mut out = vec![0.0f32; numel];
                    let m = trimmed.len();
                    for (i, slot) in out.iter_mut().enumerate() {
                        let mut signed_mass = 0.0f64;
                        for k in 0..m {
                            signed_mass += weights[k] * f64::from(trimmed[k][i]);
                        }
                        let elected = if signed_mass > 0.0 {
                            1.0f64
                        } else if signed_mass < 0.0 {
                            -1.0f64
                        } else {
                            continue;
                        };
                        let mut num = 0.0f64;
                        let mut den = 0.0f64;
                        for k in 0..m {
                            let v = f64::from(trimmed[k][i]);
                            if v * elected > 0.0 {
                                let w = weights[k];
                                num += w * v;
                                den += w;
                            }
                        }
                        if den > 0.0 {
                            *slot = (num / den) as f32;
                        }
                    }
                    out
                }
                SoupMethod::Dare => {
                    let inv_p = 1.0 / density;
                    let mut rng = base_rng.jump(step_offset);
                    let mut acc = vec![0.0f64; numel];
                    for (st, &w) in loaded.iter().zip(weights.iter()) {
                        if let Some(t) = st.tensors.get(name) {
                            let scale = w * inv_p;
                            for (a, &val) in acc.iter_mut().zip(t.data.iter()) {
                                if rng.next_f64_open() <= density {
                                    *a += scale * f64::from(val);
                                }
                            }
                        }
                    }
                    f64_to_f32_vec(&acc)
                }
            };
            let out_sq = sum_sq_f32(&out_f32);
            let tensor = TensorF32::new(shape.clone(), out_f32)?;
            local.push((name.clone(), tensor, out_sq));
        }
        Ok(local)
    };

    let mut merged = SafetensorsFile::new();
    let mut output_sq_sum = 0.0f64;
    if threads <= 1 {
        for (name, tensor, sq) in process_chunk(&tasks)? {
            output_sq_sum += sq;
            merged.insert_tensor(name, tensor)?;
        }
    } else {
        let chunk_size = tasks.len().div_ceil(threads);
        let chunk_results: Vec<Result<Vec<(String, TensorF32, f64)>>> = std::thread::scope(|s| {
            let handles: Vec<_> = tasks
                .chunks(chunk_size)
                .map(|chunk| s.spawn(move || process_chunk(chunk)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("soup worker panicked"))
                .collect()
        });
        for res in chunk_results {
            for (name, tensor, sq) in res? {
                output_sq_sum += sq;
                merged.insert_tensor(name, tensor)?;
            }
        }
    }

    merged
        .metadata
        .insert("hanzo_evo_op".to_string(), "soup".to_string());
    merged
        .metadata
        .insert("hanzo_evo_method".to_string(), method.as_str().to_string());
    merged
        .metadata
        .insert("hanzo_evo_routed_expert_tensors".to_string(), "0".to_string());

    let out_sha256 = merged.write_file_atomic(out_path)?;
    let output_l2_norm = output_sq_sum.sqrt();

    let mut receipt_hasher = Sha256::new();
    receipt_hasher.update(b"hanzo:evo:soup:receipt:v1\0");
    receipt_hasher.update(method.as_str().as_bytes());
    receipt_hasher.update(b"\0");
    for (sha, &w) in input_sha256s.iter().zip(weights.iter()) {
        receipt_hasher.update(sha.as_bytes());
        receipt_hasher.update(w.to_bits().to_be_bytes());
    }
    receipt_hasher.update(density.to_bits().to_be_bytes());
    receipt_hasher.update(seed.to_be_bytes());
    receipt_hasher.update(out_sha256.as_bytes());
    let receipt_sha256 = hex_encode(&receipt_hasher.finalize());

    Ok(SoupReport {
        op: "soup".to_string(),
        method,
        inputs: input_paths.iter().map(|p| p.display().to_string()).collect(),
        input_sha256s,
        weights: weights.to_vec(),
        density,
        seed,
        out_path: out_path.display().to_string(),
        out_sha256,
        receipt_sha256,
        tensor_count: merged.tensors.len(),
        routed_expert_tensors: 0,
        output_l2_norm,
    })
}

// ---------------------------------------------------------------------------
// 3. `compose` — 3-tier Global ⊕ P_⊥(Project) ⊕ P_⊥(User)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComposeNormAudit {
    pub global: f64,
    pub project_raw: f64,
    pub project_effective: f64,
    pub user_raw: f64,
    pub user_effective: f64,
    pub composed: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComposeCosineAudit {
    pub global_vs_project_raw: Option<f64>,
    pub global_vs_project_effective: Option<f64>,
    pub global_vs_user_raw: Option<f64>,
    pub global_vs_user_effective: Option<f64>,
    pub project_vs_user_raw: Option<f64>,
    pub project_vs_user_effective: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComposeReport {
    pub op: String,
    pub orthogonalized: bool,
    pub project_scale: f64,
    pub user_scale: f64,
    pub out_path: String,
    pub out_sha256: String,
    pub tensor_count: usize,
    pub routed_expert_tensors: usize,
    pub norms: ComposeNormAudit,
    pub cosines: ComposeCosineAudit,
    pub max_ortho_leak: f64,
    pub ortho_leak_ceiling: f64,
    pub ortho_passed: bool,
}

/// Per-tensor audit accumulators computed in a single L2-cache-hot worker pass,
/// eliminating all 12 redundant post-loop full-RAM scans in `compose` and `sync`.
#[derive(Default, Clone, Copy)]
struct TierPartialMetrics {
    max_ortho_leak: f64,
    // Global L2 norm squared (only over tensors present in each file)
    g_sq: f64,
    p_raw_sq: f64,
    p_eff_sq: f64,
    u_raw_sq: f64,
    u_eff_sq: f64,
    comp_sq: f64,
    // Pairwise cosine accumulators: (ab, aa, bb, common_count)
    gp_raw: (f64, f64, f64, usize),
    gp_eff: (f64, f64, f64, usize),
    gu_raw: (f64, f64, f64, usize),
    gu_eff: (f64, f64, f64, usize),
    pu_raw: (f64, f64, f64, usize),
    pu_eff: (f64, f64, f64, usize),
}

impl TierPartialMetrics {
    #[inline]
    fn merge(&mut self, o: &Self) {
        if o.max_ortho_leak > self.max_ortho_leak {
            self.max_ortho_leak = o.max_ortho_leak;
        }
        self.g_sq += o.g_sq;
        self.p_raw_sq += o.p_raw_sq;
        self.p_eff_sq += o.p_eff_sq;
        self.u_raw_sq += o.u_raw_sq;
        self.u_eff_sq += o.u_eff_sq;
        self.comp_sq += o.comp_sq;

        self.gp_raw.0 += o.gp_raw.0;
        self.gp_raw.1 += o.gp_raw.1;
        self.gp_raw.2 += o.gp_raw.2;
        self.gp_raw.3 += o.gp_raw.3;

        self.gp_eff.0 += o.gp_eff.0;
        self.gp_eff.1 += o.gp_eff.1;
        self.gp_eff.2 += o.gp_eff.2;
        self.gp_eff.3 += o.gp_eff.3;

        self.gu_raw.0 += o.gu_raw.0;
        self.gu_raw.1 += o.gu_raw.1;
        self.gu_raw.2 += o.gu_raw.2;
        self.gu_raw.3 += o.gu_raw.3;

        self.gu_eff.0 += o.gu_eff.0;
        self.gu_eff.1 += o.gu_eff.1;
        self.gu_eff.2 += o.gu_eff.2;
        self.gu_eff.3 += o.gu_eff.3;

        self.pu_raw.0 += o.pu_raw.0;
        self.pu_raw.1 += o.pu_raw.1;
        self.pu_raw.2 += o.pu_raw.2;
        self.pu_raw.3 += o.pu_raw.3;

        self.pu_eff.0 += o.pu_eff.0;
        self.pu_eff.1 += o.pu_eff.1;
        self.pu_eff.2 += o.pu_eff.2;
        self.pu_eff.3 += o.pu_eff.3;
    }
}

struct TierTensorOutput {
    name: String,
    p_eff: Option<TensorF32>,
    u_eff: Option<TensorF32>,
    composed: TensorF32,
    metrics: TierPartialMetrics,
}

#[allow(clippy::too_many_arguments)]
fn compute_tier_tensor(
    name: &str,
    shape: &[usize],
    numel: usize,
    global: &SafetensorsFile,
    project: Option<&SafetensorsFile>,
    user: Option<&SafetensorsFile>,
    orthogonalize: bool,
    project_scale: f64,
    user_scale: f64,
    retain_tier_tensors: bool,
) -> Result<TierTensorOutput> {
    let mut m = TierPartialMetrics::default();

    let g_opt = global.tensors.get(name).map(|t| t.data.as_slice());
    let g_owned: Cow<'_, [f32]> = match g_opt {
        Some(s) => Cow::Borrowed(s),
        None => Cow::Owned(vec![0.0f32; numel]),
    };
    let g_slice: &[f32] = &g_owned;
    let g_sq = if g_opt.is_some() {
        sum_sq_f32(g_slice)
    } else {
        0.0
    };
    m.g_sq = g_sq;

    let p_opt = project.and_then(|pf| pf.tensors.get(name).map(|t| t.data.as_slice()));
    let p_raw_sq = match p_opt {
        Some(s) => sum_sq_f32(s),
        None => 0.0,
    };
    m.p_raw_sq = p_raw_sq;

    let u_opt = user.and_then(|uf| uf.tensors.get(name).map(|t| t.data.as_slice()));
    let u_raw_sq = match u_opt {
        Some(s) => sum_sq_f32(s),
        None => 0.0,
    };
    m.u_raw_sq = u_raw_sq;

    // Raw pairwise cosines (only over common tensors, matching `global_cosine_safetensors`).
    if let (Some(gs), Some(ps)) = (g_opt, p_opt) {
        let ab = dot_f32_fast(gs, ps);
        m.gp_raw = (ab, g_sq, p_raw_sq, 1);
    }
    if let (Some(gs), Some(us)) = (g_opt, u_opt) {
        let ab = dot_f32_fast(gs, us);
        m.gu_raw = (ab, g_sq, u_raw_sq, 1);
    }
    if let (Some(ps), Some(us)) = (p_opt, u_opt) {
        let ab = dot_f32_fast(ps, us);
        m.pu_raw = (ab, p_raw_sq, u_raw_sq, 1);
    }

    // Tier 2: Project effective
    let p_eff_vec: Option<Vec<f32>> = if project.is_some() {
        let p_raw_owned: Cow<'_, [f32]> = match p_opt {
            Some(s) => Cow::Borrowed(s),
            None => Cow::Owned(vec![0.0f32; numel]),
        };
        let p_raw_slice: &[f32] = &p_raw_owned;
        let p_base: Cow<'_, [f32]> = if orthogonalize {
            let (p_orth, leak) = project_vector_orthogonal(p_raw_slice, &[g_slice]);
            if leak > m.max_ortho_leak {
                m.max_ortho_leak = leak;
            }
            Cow::Owned(p_orth)
        } else {
            let leak = if g_opt.is_some() && p_opt.is_some() {
                finalize_cosine(m.gp_raw.0, g_sq, p_raw_sq).abs()
            } else {
                cosine_f32(p_raw_slice, g_slice).abs()
            };
            if leak > m.max_ortho_leak {
                m.max_ortho_leak = leak;
            }
            p_raw_owned
        };
        let scaled: Vec<f32> = if (project_scale - 1.0).abs() > 0.0 {
            let s: Vec<f32> = p_base
                .iter()
                .map(|&v| (f64::from(v) * project_scale) as f32)
                .collect();
            if orthogonalize {
                let leak = cosine_f32(&s, g_slice).abs();
                if leak > m.max_ortho_leak {
                    m.max_ortho_leak = leak;
                }
            }
            s
        } else {
            p_base.into_owned()
        };
        let pe_sq = sum_sq_f32(&scaled);
        m.p_eff_sq = pe_sq;
        if let Some(gs) = g_opt {
            let ab = dot_f32_fast(gs, &scaled);
            m.gp_eff = (ab, g_sq, pe_sq, 1);
        }
        Some(scaled)
    } else {
        None
    };

    // Tier 3: User effective
    let u_eff_vec: Option<Vec<f32>> = if user.is_some() {
        let u_raw_owned: Cow<'_, [f32]> = match u_opt {
            Some(s) => Cow::Borrowed(s),
            None => Cow::Owned(vec![0.0f32; numel]),
        };
        let u_raw_slice: &[f32] = &u_raw_owned;
        let mut basis: Vec<&[f32]> = Vec::with_capacity(2);
        basis.push(g_slice);
        if let Some(ref pe) = p_eff_vec {
            basis.push(pe.as_slice());
        }
        let u_base: Cow<'_, [f32]> = if orthogonalize {
            let (u_orth, leak) = project_vector_orthogonal(u_raw_slice, &basis);
            if leak > m.max_ortho_leak {
                m.max_ortho_leak = leak;
            }
            Cow::Owned(u_orth)
        } else {
            for b in &basis {
                let leak = cosine_f32(u_raw_slice, b).abs();
                if leak > m.max_ortho_leak {
                    m.max_ortho_leak = leak;
                }
            }
            u_raw_owned
        };
        let scaled: Vec<f32> = if (user_scale - 1.0).abs() > 0.0 {
            let s: Vec<f32> = u_base
                .iter()
                .map(|&v| (f64::from(v) * user_scale) as f32)
                .collect();
            if orthogonalize {
                for b in &basis {
                    let leak = cosine_f32(&s, b).abs();
                    if leak > m.max_ortho_leak {
                        m.max_ortho_leak = leak;
                    }
                }
            }
            s
        } else {
            u_base.into_owned()
        };
        let ue_sq = sum_sq_f32(&scaled);
        m.u_eff_sq = ue_sq;
        if let Some(gs) = g_opt {
            let ab = dot_f32_fast(gs, &scaled);
            m.gu_eff = (ab, g_sq, ue_sq, 1);
        }
        if let Some(ref pe) = p_eff_vec {
            let ab = dot_f32_fast(pe, &scaled);
            m.pu_eff = (ab, m.p_eff_sq, ue_sq, 1);
        }
        Some(scaled)
    } else {
        None
    };

    // Fused composition: Δ_global + P_⊥(Δ_project) + P_⊥(Δ_user) directly into Vec<f32>
    let mut composed_vec = Vec::with_capacity(numel);
    match (&p_eff_vec, &u_eff_vec) {
        (Some(pe), Some(ue)) => {
            for i in 0..numel {
                composed_vec.push(
                    (f64::from(g_slice[i]) + f64::from(pe[i]) + f64::from(ue[i])) as f32,
                );
            }
        }
        (Some(pe), None) => {
            for i in 0..numel {
                composed_vec.push((f64::from(g_slice[i]) + f64::from(pe[i])) as f32);
            }
        }
        (None, Some(ue)) => {
            for i in 0..numel {
                composed_vec.push((f64::from(g_slice[i]) + f64::from(ue[i])) as f32);
            }
        }
        (None, None) => {
            composed_vec.extend_from_slice(g_slice);
        }
    }
    m.comp_sq = sum_sq_f32(&composed_vec);

    let p_eff_tensor = if retain_tier_tensors {
        match p_eff_vec {
            Some(v) => Some(TensorF32::new(shape.to_vec(), v)?),
            None => None,
        }
    } else {
        if let Some(ref v) = p_eff_vec {
            // Still verify finiteness fail-closed even when not persisting tier tensor.
            if let Some((idx, val)) = super::safetensors::find_non_finite_f32(v) {
                bail!("tensor '{name}' project_effective contains non-finite value {val} at index {idx}");
            }
        }
        None
    };
    let u_eff_tensor = if retain_tier_tensors {
        match u_eff_vec {
            Some(v) => Some(TensorF32::new(shape.to_vec(), v)?),
            None => None,
        }
    } else {
        if let Some(ref v) = u_eff_vec {
            if let Some((idx, val)) = super::safetensors::find_non_finite_f32(v) {
                bail!("tensor '{name}' user_effective contains non-finite value {val} at index {idx}");
            }
        }
        None
    };

    let composed = TensorF32::new(shape.to_vec(), composed_vec)?;
    Ok(TierTensorOutput {
        name: name.to_string(),
        p_eff: p_eff_tensor,
        u_eff: u_eff_tensor,
        composed,
        metrics: m,
    })
}

fn finish_pair_cosine(acc: (f64, f64, f64, usize)) -> Result<f64> {
    if acc.3 == 0 {
        bail!("no common tensors found between compared safetensors files");
    }
    Ok(finalize_cosine(acc.0, acc.1, acc.2))
}

/// Compose 3-tier `Global ⊕ P_⊥(Project) ⊕ P_⊥(User)` with full cosine/norm/ortho-leak audit.
pub fn compose_tiers(
    global_path: &Path,
    project_path: Option<&Path>,
    user_path: Option<&Path>,
    out_path: &Path,
    orthogonalize: bool,
    project_scale: f64,
    user_scale: f64,
) -> Result<ComposeReport> {
    if !project_scale.is_finite() || !user_scale.is_finite() {
        bail!("project_scale and user_scale must be finite");
    }

    let mut read_paths: Vec<&Path> = vec![global_path];
    if let Some(p) = project_path {
        read_paths.push(p);
    }
    if let Some(u) = user_path {
        read_paths.push(u);
    }
    let mut loaded = read_safetensors_parallel(&read_paths)?;
    let (global, _) = loaded.remove(0);
    let project = if project_path.is_some() {
        Some(loaded.remove(0).0)
    } else {
        None
    };
    let user = if user_path.is_some() {
        Some(loaded.remove(0).0)
    } else {
        None
    };

    let mut all_refs = vec![&global];
    if let Some(ref p) = project {
        all_refs.push(p);
    }
    if let Some(ref u) = user {
        all_refs.push(u);
    }
    let shapes = unified_tensor_shapes(&all_refs)?;

    let tasks: Vec<(&String, &Vec<usize>, usize)> = shapes
        .iter()
        .map(|(n, s)| (n, s, s.iter().product()))
        .collect();
    let total_elems: usize = tasks.iter().map(|t| t.2).sum();
    let threads = if total_elems >= PARALLEL_ELEM_THRESHOLD {
        worker_threads(tasks.len())
    } else {
        1
    };

    let mut composed_file = SafetensorsFile::new();
    let mut agg = TierPartialMetrics::default();

    let run_chunk = |chunk: &[(&String, &Vec<usize>, usize)]| -> Result<Vec<TierTensorOutput>> {
        let mut local = Vec::with_capacity(chunk.len());
        for &(name, shape, numel) in chunk {
            local.push(compute_tier_tensor(
                name,
                shape,
                numel,
                &global,
                project.as_ref(),
                user.as_ref(),
                orthogonalize,
                project_scale,
                user_scale,
                false,
            )?);
        }
        Ok(local)
    };

    if threads <= 1 {
        for item in run_chunk(&tasks)? {
            agg.merge(&item.metrics);
            composed_file.insert_tensor(item.name, item.composed)?;
        }
    } else {
        let chunk_size = tasks.len().div_ceil(threads);
        let chunk_results: Vec<Result<Vec<TierTensorOutput>>> = std::thread::scope(|s| {
            let handles: Vec<_> = tasks
                .chunks(chunk_size)
                .map(|chunk| s.spawn(move || run_chunk(chunk)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("compose worker panicked"))
                .collect()
        });
        for chunk_res in chunk_results {
            for item in chunk_res? {
                agg.merge(&item.metrics);
                composed_file.insert_tensor(item.name, item.composed)?;
            }
        }
    }

    let max_ortho_leak = agg.max_ortho_leak;
    if orthogonalize && (!max_ortho_leak.is_finite() || max_ortho_leak >= MAX_ORTHO_LEAK_CEILING) {
        bail!(
            "fail-closed: 3-tier compose ortho leak {:.3e} exceeded ceiling {:.3e}",
            max_ortho_leak,
            MAX_ORTHO_LEAK_CEILING
        );
    }

    composed_file
        .metadata
        .insert("hanzo_evo_op".to_string(), "compose".to_string());
    composed_file.metadata.insert(
        "hanzo_evo_orthogonalized".to_string(),
        orthogonalize.to_string(),
    );
    composed_file.metadata.insert(
        "hanzo_evo_max_ortho_leak".to_string(),
        format!("{max_ortho_leak:.6e}"),
    );

    let out_sha256 = composed_file.write_file_atomic(out_path)?;

    let global_vs_project_raw = if project.is_some() {
        Some(finish_pair_cosine(agg.gp_raw)?)
    } else {
        None
    };
    let global_vs_project_effective = if project.is_some() {
        Some(finish_pair_cosine(agg.gp_eff)?)
    } else {
        None
    };
    let global_vs_user_raw = if user.is_some() {
        Some(finish_pair_cosine(agg.gu_raw)?)
    } else {
        None
    };
    let global_vs_user_effective = if user.is_some() {
        Some(finish_pair_cosine(agg.gu_eff)?)
    } else {
        None
    };
    let project_vs_user_raw = if project.is_some() && user.is_some() {
        Some(finish_pair_cosine(agg.pu_raw)?)
    } else {
        None
    };
    let project_vs_user_effective = if project.is_some() && user.is_some() {
        Some(finish_pair_cosine(agg.pu_eff)?)
    } else {
        None
    };

    let ortho_passed = max_ortho_leak < MAX_ORTHO_LEAK_CEILING;

    Ok(ComposeReport {
        op: "compose".to_string(),
        orthogonalized: orthogonalize,
        project_scale,
        user_scale,
        out_path: out_path.display().to_string(),
        out_sha256,
        tensor_count: composed_file.tensors.len(),
        routed_expert_tensors: 0,
        norms: ComposeNormAudit {
            global: agg.g_sq.sqrt(),
            project_raw: agg.p_raw_sq.sqrt(),
            project_effective: agg.p_eff_sq.sqrt(),
            user_raw: agg.u_raw_sq.sqrt(),
            user_effective: agg.u_eff_sq.sqrt(),
            composed: agg.comp_sq.sqrt(),
        },
        cosines: ComposeCosineAudit {
            global_vs_project_raw,
            global_vs_project_effective,
            global_vs_user_raw,
            global_vs_user_effective,
            project_vs_user_raw,
            project_vs_user_effective,
        },
        max_ortho_leak,
        ortho_leak_ceiling: MAX_ORTHO_LEAK_CEILING,
        ortho_passed,
    })
}

// ---------------------------------------------------------------------------
// 4. `aggregate` — Byzantine-Robust Federated Aggregation + PoUI Receipt
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum AggregateMethod {
    TrimmedMean,
    Krum,
    TiesRobust,
}

impl AggregateMethod {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TrimmedMean => "trimmed-mean",
            Self::Krum => "krum",
            Self::TiesRobust => "ties-robust",
        }
    }

    /// Canonical pure-binary ZAP wire code (`0..=2`), matching
    /// `hanzoai/node/daemon/src/evo_mining.rs::AggregationMethod::to_wire`.
    pub const fn to_wire(self) -> u8 {
        match self {
            Self::TrimmedMean => 0,
            Self::Krum => 1,
            Self::TiesRobust => 2,
        }
    }

    /// Decode from canonical pure-binary ZAP wire code (`0..=2`).
    pub const fn from_wire(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::TrimmedMean),
            1 => Some(Self::Krum),
            2 => Some(Self::TiesRobust),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContributorAudit {
    pub path: String,
    pub sha256: String,
    pub cosine_to_reference: f64,
    pub raw_l2_norm: f64,
    pub clipped_l2_norm: f64,
    pub clipped: bool,
    pub accepted: bool,
    pub reject_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AggregateConfig {
    pub method: AggregateMethod,
    pub reference_path: PathBuf,
    pub input_paths: Vec<PathBuf>,
    pub out_path: PathBuf,
    pub max_l2: Option<f64>,
    pub min_cosine: f64,
    pub trim_frac: f64,
    pub dp_sigma: f64,
    pub dp_seed: u64,
    pub poui_receipt_out: Option<PathBuf>,
    pub node_id: String,
    pub wallet_address: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PouiAggregateArtifact {
    pub schema_version: String,
    pub chain_id: u64,
    pub poui_settlement_contract: String,
    pub receipt: PouiWorkReceipt,
    pub settlement_submission: PouiSettlementSubmission,
    pub solidity_calldata: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AggregateReport {
    pub op: String,
    pub method: AggregateMethod,
    pub reference_path: String,
    pub reference_sha256: String,
    pub out_path: String,
    pub out_sha256: String,
    pub accepted_count: usize,
    pub rejected_count: usize,
    pub krum_selected_index: Option<usize>,
    pub dp_sigma: f64,
    pub dp_seed: u64,
    pub tensor_count: usize,
    pub routed_expert_tensors: usize,
    pub output_l2_norm: f64,
    pub contributors: Vec<ContributorAudit>,
    pub poui_receipt: PouiWorkReceipt,
    pub poui_receipt_path: Option<String>,
}

/// Fast trimmed mean over validated finite FP32 values (accumulates sum in FP64).
///
/// Uses an O(m) zero-swap two-index `(min_idx, max_idx)` exclusion fast path for the
/// canonical single-outlier trim (`k == 1`, e.g., `m = 3..=5, trim_frac = 0.2`),
/// immune to catastrophic cancellation from huge Byzantine outliers or `±Inf`;
/// insertion sort for small `m <= 24`; and O(m) `select_nth_unstable_by` partitioning
/// for larger contributor counts (`m > 24`).
#[inline]
pub(super) fn trimmed_mean_f32_slice(vals: &mut [f32], trim_frac: f64) -> f32 {
    let m = vals.len();
    if m == 0 {
        return 0.0;
    }
    if m < 3 || trim_frac <= 0.0 {
        let mut sum = 0.0f64;
        for &v in vals.iter() {
            sum += f64::from(v);
        }
        return (sum / (m as f64)) as f32;
    }
    let k = ((trim_frac * (m as f64)).ceil() as usize).min((m - 1) / 2);
    if k == 0 {
        let mut sum = 0.0f64;
        for &v in vals.iter() {
            sum += f64::from(v);
        }
        return (sum / (m as f64)) as f32;
    }
    if k == 1 {
        let mut min_idx = 0usize;
        let mut max_idx = 0usize;
        for i in 1..m {
            if vals[i].total_cmp(&vals[min_idx]) == std::cmp::Ordering::Less {
                min_idx = i;
            }
            if vals[i].total_cmp(&vals[max_idx]) == std::cmp::Ordering::Greater {
                max_idx = i;
            }
        }
        if min_idx == max_idx {
            max_idx = 1;
        }
        let mut sum = 0.0f64;
        for (i, &v) in vals.iter().enumerate() {
            if i != min_idx && i != max_idx {
                sum += f64::from(v);
            }
        }
        return (sum / ((m - 2) as f64)) as f32;
    }
    if m <= 24 {
        for i in 1..m {
            let key = vals[i];
            let mut j = i;
            while j > 0 && vals[j - 1] > key {
                vals[j] = vals[j - 1];
                j -= 1;
            }
            vals[j] = key;
        }
    } else {
        vals.select_nth_unstable_by(k, f32::total_cmp);
        let tail = &mut vals[k..];
        tail.select_nth_unstable_by(m - 2 * k - 1, f32::total_cmp);
    }
    let kept = &vals[k..m - k];
    let mut sum = 0.0f64;
    for &v in kept {
        sum += f64::from(v);
    }
    (sum / (kept.len() as f64)) as f32
}

/// Byzantine-robust federated aggregation with cosine trust filter, L2 clip,
/// optional seeded DP Gaussian noise, and canonical `PouiWorkReceipt` emission.
pub fn aggregate_deltas(cfg: &AggregateConfig) -> Result<AggregateReport> {
    if cfg.input_paths.is_empty() {
        bail!("aggregate requires at least one contributor input");
    }
    if !cfg.min_cosine.is_finite() || !(-1.0..=1.0).contains(&cfg.min_cosine) {
        bail!(
            "min_cosine must be finite and in [-1.0, 1.0], got {}",
            cfg.min_cosine
        );
    }
    if let Some(max_l2) = cfg.max_l2 {
        if !max_l2.is_finite() || max_l2 <= 0.0 {
            bail!("max_l2 must be finite and > 0.0, got {max_l2}");
        }
    }
    if !cfg.trim_frac.is_finite() || !(0.0..=0.49).contains(&cfg.trim_frac) {
        bail!("trim_frac must be in [0.0, 0.49], got {}", cfg.trim_frac);
    }
    if !cfg.dp_sigma.is_finite() || cfg.dp_sigma < 0.0 {
        bail!("dp_sigma must be finite and >= 0.0, got {}", cfg.dp_sigma);
    }

    // Load reference + all contributors in parallel.
    let mut all_paths: Vec<&Path> = Vec::with_capacity(1 + cfg.input_paths.len());
    all_paths.push(cfg.reference_path.as_path());
    for p in &cfg.input_paths {
        all_paths.push(p.as_path());
    }
    let mut loaded_all = read_safetensors_parallel(&all_paths)?;
    let (reference, reference_sha256) = loaded_all.remove(0);
    let ref_shapes: BTreeMap<String, Vec<usize>> = reference
        .tensors
        .iter()
        .map(|(k, v)| (k.clone(), v.shape.clone()))
        .collect();
    if ref_shapes.is_empty() {
        bail!("reference safetensors file contains zero tensors");
    }

    // Stage 1 & 2: Validate shape compatibility, compute cosine + L2 norm in one fused pass,
    // trust-filter, and L2-clip — all contributors in parallel.
    let eval_one_contributor = |path: &Path,
                                mut st: SafetensorsFile,
                                sha: String|
     -> Result<(ContributorAudit, Option<(SafetensorsFile, String)>)> {
        let mut ab = 0.0f64;
        let mut common_aa = 0.0f64;
        let mut common_bb = 0.0f64;
        let mut extra_aa = 0.0f64;
        let mut common = 0usize;
        for (name, tensor) in &st.tensors {
            if let Some(ref_t) = reference.tensors.get(name) {
                if tensor.shape != ref_t.shape {
                    bail!(
                        "contributor '{}' tensor '{name}' shape mismatch: {:?} vs reference {:?}",
                        path.display(),
                        tensor.shape,
                        ref_t.shape
                    );
                }
                common += 1;
                let (p_ab, p_aa, p_bb) = dot_aa_bb_f32_fast(&tensor.data, &ref_t.data);
                ab += p_ab;
                common_aa += p_aa;
                common_bb += p_bb;
            } else {
                extra_aa += sum_sq_f32(&tensor.data);
            }
        }
        if common == 0 {
            bail!("no common tensors found between compared safetensors files");
        }
        let cos = finalize_cosine(ab, common_aa, common_bb);
        let raw_norm = (common_aa + extra_aa).sqrt();
        if cos < cfg.min_cosine {
            let audit = ContributorAudit {
                path: path.display().to_string(),
                sha256: sha,
                cosine_to_reference: cos,
                raw_l2_norm: raw_norm,
                clipped_l2_norm: 0.0,
                clipped: false,
                accepted: false,
                reject_reason: Some(format!(
                    "cosine_below_threshold ({cos:.6} < {:.6})",
                    cfg.min_cosine
                )),
            };
            return Ok((audit, None));
        }

        let (clipped, clipped_norm) = if let Some(max_l2) = cfg.max_l2 {
            if raw_norm > max_l2 && raw_norm > 1e-15 {
                let scale = max_l2 / raw_norm;
                let mut new_sq = 0.0f64;
                for tensor in st.tensors.values_mut() {
                    for v in &mut tensor.data {
                        let nv = (f64::from(*v) * scale) as f32;
                        *v = nv;
                        let d = f64::from(nv);
                        new_sq += d * d;
                    }
                }
                (true, new_sq.sqrt())
            } else {
                (false, raw_norm)
            }
        } else {
            (false, raw_norm)
        };

        let audit = ContributorAudit {
            path: path.display().to_string(),
            sha256: sha.clone(),
            cosine_to_reference: cos,
            raw_l2_norm: raw_norm,
            clipped_l2_norm: clipped_norm,
            clipped,
            accepted: true,
            reject_reason: None,
        };
        Ok((audit, Some((st, sha))))
    };

    type Stage1Outcome = Result<(ContributorAudit, Option<(SafetensorsFile, String)>)>;
    let stage1_results: Vec<Stage1Outcome> =
        if loaded_all.len() <= 1 {
            loaded_all
                .into_iter()
                .zip(cfg.input_paths.iter())
                .map(|((st, sha), path)| eval_one_contributor(path, st, sha))
                .collect()
        } else {
            std::thread::scope(|s| {
                let handles: Vec<_> = loaded_all
                    .into_iter()
                    .zip(cfg.input_paths.iter())
                    .map(|((st, sha), path)| {
                        s.spawn(move || eval_one_contributor(path, st, sha))
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("aggregate stage1 worker panicked"))
                    .collect()
            })
        };

    let mut contributors = Vec::with_capacity(cfg.input_paths.len());
    let mut accepted_files: Vec<(SafetensorsFile, String)> = Vec::new();
    for res in stage1_results {
        let (audit, accepted) = res?;
        contributors.push(audit);
        if let Some(pair) = accepted {
            accepted_files.push(pair);
        }
    }

    if accepted_files.is_empty() {
        bail!(
            "fail-closed: zero contributors survived cosine trust filter (min_cosine = {:.4})",
            cfg.min_cosine
        );
    }

    // Build unified tensor name set across reference and accepted contributors.
    let mut all_names: BTreeSet<String> = ref_shapes.keys().cloned().collect();
    for (st, _) in &accepted_files {
        for name in st.tensors.keys() {
            all_names.insert(name.clone());
        }
    }
    let mut tensor_shapes = ref_shapes;
    for (st, _) in &accepted_files {
        for (name, t) in &st.tensors {
            tensor_shapes
                .entry(name.clone())
                .or_insert_with(|| t.shape.clone());
        }
    }

    let ordered_tasks: Vec<(&String, &Vec<usize>, usize)> = all_names
        .iter()
        .map(|name| {
            let shape = &tensor_shapes[name];
            let numel: usize = shape.iter().product();
            (name, shape, numel)
        })
        .collect();
    let total_elems: usize = ordered_tasks.iter().map(|t| t.2).sum();
    let threads = if total_elems >= PARALLEL_ELEM_THRESHOLD {
        worker_threads(ordered_tasks.len())
    } else {
        1
    };

    let m = accepted_files.len();
    let mut krum_selected_index: Option<usize> = None;
    let mut aggregated = SafetensorsFile::new();
    let mut output_sq_sum: Option<f64> = None;

    match cfg.method {
        AggregateMethod::Krum => {
            let selected = if m == 1 {
                0
            } else if m == 2 {
                let c0 = global_cosine_safetensors(&accepted_files[0].0, &reference)?;
                let c1 = global_cosine_safetensors(&accepted_files[1].0, &reference)?;
                usize::from(c1 > c0)
            } else {
                let f_est = ((m - 1) / 3).max(1);
                let nb = m.saturating_sub(f_est).saturating_sub(2).max(1);
                let num_pairs = m * (m - 1) / 2;

                let compute_krum_chunk = |chunk: &[(&String, &Vec<usize>, usize)]| -> Vec<f64> {
                    let mut local_pairs = vec![0.0f64; num_pairs];
                    let mut slices: Vec<Option<&[f32]>> = Vec::with_capacity(m);
                    for &(name, _, _) in chunk {
                        slices.clear();
                        for (st, _) in &accepted_files {
                            slices.push(st.tensors.get(name).map(|t| t.data.as_slice()));
                        }
                        let mut p_idx = 0usize;
                        for i in 0..m {
                            for j in (i + 1)..m {
                                let d2 = match (slices[i], slices[j]) {
                                    (Some(a), Some(b)) => dist2_f32_fast(a, b),
                                    (Some(a), None) => sum_sq_f32(a),
                                    (None, Some(b)) => sum_sq_f32(b),
                                    (None, None) => 0.0,
                                };
                                local_pairs[p_idx] += d2;
                                p_idx += 1;
                            }
                        }
                    }
                    local_pairs
                };

                let total_pairs = if threads <= 1 {
                    compute_krum_chunk(&ordered_tasks)
                } else {
                    let chunk_size = ordered_tasks.len().div_ceil(threads);
                    let partials: Vec<Vec<f64>> = std::thread::scope(|s| {
                        let handles: Vec<_> = ordered_tasks
                            .chunks(chunk_size)
                            .map(|chunk| s.spawn(move || compute_krum_chunk(chunk)))
                            .collect();
                        handles
                            .into_iter()
                            .map(|h| h.join().expect("krum worker panicked"))
                            .collect()
                    });
                    let mut acc = vec![0.0f64; num_pairs];
                    for part in partials {
                        for (a, &v) in acc.iter_mut().zip(part.iter()) {
                            *a += v;
                        }
                    }
                    acc
                };

                let mut dist2 = vec![vec![0.0f64; m]; m];
                let mut p_idx = 0usize;
                for i in 0..m {
                    for (j, &d2) in total_pairs[p_idx..p_idx + (m - i - 1)]
                        .iter()
                        .enumerate()
                    {
                        let col = i + 1 + j;
                        dist2[i][col] = d2;
                        dist2[col][i] = d2;
                    }
                    p_idx += m - i - 1;
                }

                let mut best_idx = 0usize;
                let mut best_score = f64::INFINITY;
                for (i, row) in dist2.iter().enumerate() {
                    let mut others: Vec<f64> = row
                        .iter()
                        .enumerate()
                        .filter_map(|(j, &d)| (j != i).then_some(d))
                        .collect();
                    others.sort_by(f64::total_cmp);
                    let score: f64 = others.iter().take(nb).sum();
                    if score < best_score {
                        best_score = score;
                        best_idx = i;
                    }
                }
                best_idx
            };
            krum_selected_index = Some(selected);
            // Move tensors directly out of the selected contributor instead of cloning 60 MB.
            let mut selected_tensors = std::mem::take(&mut accepted_files[selected].0.tensors);
            for (name, shape, numel) in &ordered_tasks {
                if let Some(tensor) = selected_tensors.remove(*name) {
                    aggregated.insert_tensor((*name).clone(), tensor)?;
                } else {
                    aggregated.insert_tensor(
                        (*name).clone(),
                        TensorF32::new((*shape).clone(), vec![0.0f32; *numel])?,
                    )?;
                }
            }
        }
        AggregateMethod::TrimmedMean => {
            let trim_frac = cfg.trim_frac;
            let run_tm_chunk =
                |chunk: &[(&String, &Vec<usize>, usize)]| -> Result<Vec<(String, TensorF32, f64)>> {
                    let mut local = Vec::with_capacity(chunk.len());
                    let mut scratch = vec![0.0f32; m];
                    let mut present_slices: Vec<&[f32]> = Vec::with_capacity(m);
                    let mut opt_slices: Vec<Option<&[f32]>> = Vec::with_capacity(m);

                    for &(name, shape, numel) in chunk {
                        present_slices.clear();
                        opt_slices.clear();
                        for (st, _) in &accepted_files {
                            match st.tensors.get(name) {
                                Some(t) => {
                                    present_slices.push(t.data.as_slice());
                                    opt_slices.push(Some(t.data.as_slice()));
                                }
                                None => opt_slices.push(None),
                            }
                        }
                        let mut out = vec![0.0f32; numel];
                        if present_slices.len() == m {
                            if m <= 32 {
                                let mut stack_buf = [0.0f32; 32];
                                let buf = &mut stack_buf[..m];
                                for (idx, slot) in out.iter_mut().enumerate() {
                                    for k in 0..m {
                                        buf[k] = present_slices[k][idx];
                                    }
                                    *slot = trimmed_mean_f32_slice(buf, trim_frac);
                                }
                            } else {
                                for (idx, slot) in out.iter_mut().enumerate() {
                                    for k in 0..m {
                                        scratch[k] = present_slices[k][idx];
                                    }
                                    *slot = trimmed_mean_f32_slice(&mut scratch, trim_frac);
                                }
                            }
                        } else {
                            for (idx, slot) in out.iter_mut().enumerate() {
                                for k in 0..m {
                                    scratch[k] = opt_slices[k].map_or(0.0, |s| s[idx]);
                                }
                                *slot = trimmed_mean_f32_slice(&mut scratch, trim_frac);
                            }
                        }
                        let sq = sum_sq_f32(&out);
                        local.push((name.clone(), TensorF32::new(shape.clone(), out)?, sq));
                    }
                    Ok(local)
                };

            let mut sq_sum = 0.0f64;
            if threads <= 1 {
                for (name, tensor, sq) in run_tm_chunk(&ordered_tasks)? {
                    sq_sum += sq;
                    aggregated.insert_tensor(name, tensor)?;
                }
            } else {
                let chunk_size = ordered_tasks.len().div_ceil(threads);
                let chunk_results: Vec<Result<Vec<(String, TensorF32, f64)>>> =
                    std::thread::scope(|s| {
                        let handles: Vec<_> = ordered_tasks
                            .chunks(chunk_size)
                            .map(|chunk| s.spawn(move || run_tm_chunk(chunk)))
                            .collect();
                        handles
                            .into_iter()
                            .map(|h| h.join().expect("trimmed-mean worker panicked"))
                            .collect()
                    });
                for res in chunk_results {
                    for (name, tensor, sq) in res? {
                        sq_sum += sq;
                        aggregated.insert_tensor(name, tensor)?;
                    }
                }
            }
            output_sq_sum = Some(sq_sum);
        }
        AggregateMethod::TiesRobust => {
            let density = 0.8f64;
            let trim_frac = cfg.trim_frac;
            let run_ties_chunk =
                |chunk: &[(&String, &Vec<usize>, usize)]| -> Result<Vec<(String, TensorF32, f64)>> {
                    let mut local = Vec::with_capacity(chunk.len());
                    let mut scratch_bits: Vec<u32> = Vec::new();
                    let mut aligned: Vec<f32> = Vec::with_capacity(m);

                    for &(name, shape, numel) in chunk {
                        let mut trimmed: Vec<Vec<f32>> = Vec::with_capacity(m);
                        for (st, _) in &accepted_files {
                            match st.tensors.get(name) {
                                Some(t) => trimmed.push(trim_top_density_f32(
                                    &t.data,
                                    density,
                                    &mut scratch_bits,
                                )),
                                None => trimmed.push(vec![0.0f32; numel]),
                            }
                        }
                        let mut out = vec![0.0f32; numel];
                        for (idx, slot) in out.iter_mut().enumerate() {
                            let mut pos_votes = 0usize;
                            let mut neg_votes = 0usize;
                            let mut signed_sum = 0.0f64;
                            for tv in &trimmed {
                                let vf = tv[idx];
                                if vf > 0.0 {
                                    pos_votes += 1;
                                    signed_sum += f64::from(vf);
                                } else if vf < 0.0 {
                                    neg_votes += 1;
                                    signed_sum += f64::from(vf);
                                }
                            }
                            let (elected_pos, winning_votes) = match pos_votes.cmp(&neg_votes) {
                                std::cmp::Ordering::Greater => (true, pos_votes),
                                std::cmp::Ordering::Less => (false, neg_votes),
                                std::cmp::Ordering::Equal => {
                                    if signed_sum > 0.0 {
                                        (true, pos_votes)
                                    } else if signed_sum < 0.0 {
                                        (false, neg_votes)
                                    } else {
                                        *slot = 0.0;
                                        continue;
                                    }
                                }
                            };
                            if m >= 3 && winning_votes * 2 <= m {
                                *slot = 0.0;
                                continue;
                            }
                            aligned.clear();
                            if elected_pos {
                                for tv in &trimmed {
                                    let vf = tv[idx];
                                    if vf > 0.0 {
                                        aligned.push(vf);
                                    }
                                }
                            } else {
                                for tv in &trimmed {
                                    let vf = tv[idx];
                                    if vf < 0.0 {
                                        aligned.push(vf);
                                    }
                                }
                            }
                            *slot = trimmed_mean_f32_slice(&mut aligned, trim_frac);
                        }
                        let sq = sum_sq_f32(&out);
                        local.push((name.clone(), TensorF32::new(shape.clone(), out)?, sq));
                    }
                    Ok(local)
                };

            let mut sq_sum = 0.0f64;
            if threads <= 1 {
                for (name, tensor, sq) in run_ties_chunk(&ordered_tasks)? {
                    sq_sum += sq;
                    aggregated.insert_tensor(name, tensor)?;
                }
            } else {
                let chunk_size = ordered_tasks.len().div_ceil(threads);
                let chunk_results: Vec<Result<Vec<(String, TensorF32, f64)>>> =
                    std::thread::scope(|s| {
                        let handles: Vec<_> = ordered_tasks
                            .chunks(chunk_size)
                            .map(|chunk| s.spawn(move || run_ties_chunk(chunk)))
                            .collect();
                        handles
                            .into_iter()
                            .map(|h| h.join().expect("ties-robust worker panicked"))
                            .collect()
                    });
                for res in chunk_results {
                    for (name, tensor, sq) in res? {
                        sq_sum += sq;
                        aggregated.insert_tensor(name, tensor)?;
                    }
                }
            }
            output_sq_sum = Some(sq_sum);
        }
    }

    // Stage 4: Optional seeded DP Gaussian noise (parallelized with O(1) SplitMix64 jump for bit-exact parity).
    if cfg.dp_sigma > 0.0 {
        let base_rng = SplitMix64::new(cfg.dp_seed);
        let sigma = cfg.dp_sigma;
        let mut dp_items: Vec<(&mut TensorF32, u64)> = Vec::with_capacity(aggregated.tensors.len());
        let mut elem_offset = 0u64;
        for tensor in aggregated.tensors.values_mut() {
            let n = tensor.data.len() as u64;
            dp_items.push((tensor, elem_offset.wrapping_mul(2)));
            elem_offset = elem_offset.wrapping_add(n);
        }
        let dp_threads = if elem_offset as usize >= PARALLEL_ELEM_THRESHOLD {
            worker_threads(dp_items.len())
        } else {
            1
        };
        if dp_threads <= 1 {
            let mut sq_sum = 0.0f64;
            for (tensor, step_off) in dp_items {
                let mut rng = base_rng.jump(step_off);
                for v in &mut tensor.data {
                    let noise = rng.next_standard_normal() * sigma;
                    *v = (f64::from(*v) + noise) as f32;
                }
                sq_sum += sum_sq_f32(&tensor.data);
            }
            output_sq_sum = Some(sq_sum);
        } else {
            let chunk_size = dp_items.len().div_ceil(dp_threads);
            let partials: Vec<f64> = std::thread::scope(|s| {
                let handles: Vec<_> = dp_items
                    .chunks_mut(chunk_size)
                    .map(|chunk| {
                        s.spawn(move || {
                            let mut acc = 0.0f64;
                            for (tensor, step_off) in chunk {
                                let mut rng = base_rng.jump(*step_off);
                                for v in &mut tensor.data {
                                    let noise = rng.next_standard_normal() * sigma;
                                    *v = (f64::from(*v) + noise) as f32;
                                }
                                acc += sum_sq_f32(&tensor.data);
                            }
                            acc
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("dp noise worker panicked"))
                    .collect()
            });
            output_sq_sum = Some(partials.into_iter().sum());
        }
    }

    aggregated
        .metadata
        .insert("hanzo_evo_op".to_string(), "aggregate".to_string());
    aggregated.metadata.insert(
        "hanzo_evo_method".to_string(),
        cfg.method.as_str().to_string(),
    );
    aggregated.metadata.insert(
        "hanzo_evo_accepted_contributors".to_string(),
        accepted_files.len().to_string(),
    );
    aggregated
        .metadata
        .insert("hanzo_evo_routed_expert_tensors".to_string(), "0".to_string());

    let out_sha256 = aggregated.write_file_atomic(&cfg.out_path)?;
    let output_l2_norm = match output_sq_sum {
        Some(sq) => sq.sqrt(),
        None => aggregated.total_l2_norm(),
    };

    // Stage 5: Canonical `PouiWorkReceipt` (`NullspaceDeltaStep`) emission.
    let mut input_hasher = Sha256::new();
    input_hasher.update(b"hanzo:evo:aggregate:input:v1\0");
    input_hasher.update(cfg.method.as_str().as_bytes());
    input_hasher.update(b"\0");
    input_hasher.update(reference_sha256.as_bytes());
    let mut accepted_shas: Vec<&str> = accepted_files.iter().map(|(_, s)| s.as_str()).collect();
    accepted_shas.sort_unstable();
    for sha in accepted_shas {
        input_hasher.update(sha.as_bytes());
    }
    let input_digest = hex_encode(&input_hasher.finalize());

    let mut seed_hasher = Sha256::new();
    seed_hasher.update(b"hanzo:evo:aggregate:spot-seed:v1\0");
    seed_hasher.update(input_digest.as_bytes());
    seed_hasher.update(out_sha256.as_bytes());
    let spot_check_seed = hex_encode(&seed_hasher.finalize());

    let verified_tokens = (aggregated.total_params() as u64).max(1);
    let verified_rollouts_passed = accepted_files.len().min(u32::MAX as usize) as u32;

    let poui_receipt = PouiWorkReceipt::new_sealed(
        &cfg.node_id,
        &cfg.wallet_address,
        PouiWorkClass::NullspaceDeltaStep,
        &reference_sha256,
        input_digest,
        &out_sha256,
        verified_tokens,
        verified_rollouts_passed,
        spot_check_seed,
        true,
    )
    .map_err(|e| anyhow!("failed to seal PouiWorkReceipt: {e}"))?;

    if !poui_receipt.verify_digest() {
        bail!("internal error: freshly sealed PouiWorkReceipt failed verify_digest");
    }

    let mut pq_hasher = Sha256::new();
    pq_hasher.update(b"hanzo:evo:poui:pq-attestation:v1\0");
    pq_hasher.update(poui_receipt.receipt_digest.as_bytes());
    let pq_attestation_hash = hex_encode(&pq_hasher.finalize());

    let settlement_submission =
        PouiSettlementSubmission::for_mainnet(poui_receipt.clone(), pq_attestation_hash)?;

    let poui_receipt_path = if let Some(ref receipt_path) = cfg.poui_receipt_out {
        let artifact = PouiAggregateArtifact {
            schema_version: "hanzo.evo.poui_aggregate_receipt.v1".to_string(),
            chain_id: HANZO_MAINNET_CHAIN_ID,
            poui_settlement_contract: POUI_SETTLEMENT_CONTRACT.to_string(),
            receipt: poui_receipt.clone(),
            solidity_calldata: settlement_submission.to_solidity_calldata_json(),
            settlement_submission,
        };
        let bytes = serde_json::to_vec_pretty(&artifact)?;
        write_bytes_atomic(receipt_path, &bytes)?;
        Some(receipt_path.display().to_string())
    } else {
        None
    };

    let rejected_count = contributors.iter().filter(|c| !c.accepted).count();
    let accepted_count = accepted_files.len();

    Ok(AggregateReport {
        op: "aggregate".to_string(),
        method: cfg.method,
        reference_path: cfg.reference_path.display().to_string(),
        reference_sha256,
        out_path: cfg.out_path.display().to_string(),
        out_sha256,
        accepted_count,
        rejected_count,
        krum_selected_index,
        dp_sigma: cfg.dp_sigma,
        dp_seed: cfg.dp_seed,
        tensor_count: aggregated.tensors.len(),
        routed_expert_tensors: 0,
        output_l2_norm,
        contributors,
        poui_receipt,
        poui_receipt_path,
    })
}

// ---------------------------------------------------------------------------
// 5. `sync` — Automatic Δ_global Epoch Bump Re-Projection & 3-Tier Audit
// ---------------------------------------------------------------------------

/// Canonical JSON audit emitted by `hanzo-evo sync` after re-projecting local tiers
/// (`Δ_project`, optional `Δ_user`) strictly orthogonal to a new `Δ_global` epoch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyncReport {
    pub op: String,
    pub global_delta_path: String,
    pub global_delta_sha256: String,
    pub project_in_path: String,
    pub project_in_sha256: String,
    pub user_in_path: Option<String>,
    pub user_in_sha256: Option<String>,
    pub out_dir: String,
    pub project_synced_path: String,
    pub project_synced_sha256: String,
    pub user_synced_path: Option<String>,
    pub user_synced_sha256: Option<String>,
    pub composed_synced_path: String,
    pub composed_synced_sha256: String,
    pub audit_json_path: String,
    pub project_scale: f64,
    pub user_scale: f64,
    pub tensor_count: usize,
    pub routed_expert_tensors: usize,
    pub norms: ComposeNormAudit,
    pub cosines: ComposeCosineAudit,
    pub max_ortho_leak: f64,
    pub ortho_leak_ppm: u32,
    pub ortho_leak_ceiling: f64,
    pub ortho_passed: bool,
}

/// Automatically re-project `Δ_project` strictly orthogonal to a new `Δ_global` epoch
/// (`P_⊥^{global}(Δ_project)`) and optional `Δ_user` strictly orthogonal to
/// `span(Δ_global, P_⊥(Δ_project))`, atomically writing 64B-aligned
/// `project_synced.safetensors`, optional `user_synced.safetensors`,
/// `composed_synced.safetensors`, and `sync_audit.json` into `out_dir`.
///
/// Fail-closed on routed-expert tensors, non-finite values, shape mismatches, or
/// `max_ortho_leak >= 1e-5`.
pub fn sync_epoch_deltas(
    global_delta_path: &Path,
    project_path: &Path,
    user_path: Option<&Path>,
    out_dir: &Path,
    project_scale: f64,
    user_scale: f64,
) -> Result<SyncReport> {
    if !project_scale.is_finite() || !user_scale.is_finite() {
        bail!("project_scale and user_scale must be finite");
    }

    let mut read_paths: Vec<&Path> = vec![global_delta_path, project_path];
    if let Some(u) = user_path {
        read_paths.push(u);
    }
    let mut loaded = read_safetensors_parallel(&read_paths)?;
    let (global, global_delta_sha256) = loaded.remove(0);
    let (project, project_in_sha256) = loaded.remove(0);
    let (user, user_in_sha256) = if user_path.is_some() {
        let (st, sha) = loaded.remove(0);
        (Some(st), Some(sha))
    } else {
        (None, None)
    };

    let mut all_refs = vec![&global, &project];
    if let Some(ref u) = user {
        all_refs.push(u);
    }
    let shapes = unified_tensor_shapes(&all_refs)?;

    let tasks: Vec<(&String, &Vec<usize>, usize)> = shapes
        .iter()
        .map(|(n, s)| (n, s, s.iter().product()))
        .collect();
    let total_elems: usize = tasks.iter().map(|t| t.2).sum();
    let threads = if total_elems >= PARALLEL_ELEM_THRESHOLD {
        worker_threads(tasks.len())
    } else {
        1
    };

    let mut project_synced = SafetensorsFile::new();
    let mut user_synced = SafetensorsFile::new();
    let mut composed_synced = SafetensorsFile::new();
    let mut agg = TierPartialMetrics::default();

    let run_chunk = |chunk: &[(&String, &Vec<usize>, usize)]| -> Result<Vec<TierTensorOutput>> {
        let mut local = Vec::with_capacity(chunk.len());
        for &(name, shape, numel) in chunk {
            local.push(compute_tier_tensor(
                name,
                shape,
                numel,
                &global,
                Some(&project),
                user.as_ref(),
                true,
                project_scale,
                user_scale,
                true,
            )?);
        }
        Ok(local)
    };

    if threads <= 1 {
        for item in run_chunk(&tasks)? {
            agg.merge(&item.metrics);
            if let Some(pt) = item.p_eff {
                project_synced.insert_tensor(item.name.clone(), pt)?;
            }
            if let Some(ut) = item.u_eff {
                user_synced.insert_tensor(item.name.clone(), ut)?;
            }
            composed_synced.insert_tensor(item.name, item.composed)?;
        }
    } else {
        let chunk_size = tasks.len().div_ceil(threads);
        let chunk_results: Vec<Result<Vec<TierTensorOutput>>> = std::thread::scope(|s| {
            let handles: Vec<_> = tasks
                .chunks(chunk_size)
                .map(|chunk| s.spawn(move || run_chunk(chunk)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("sync worker panicked"))
                .collect()
        });
        for chunk_res in chunk_results {
            for item in chunk_res? {
                agg.merge(&item.metrics);
                if let Some(pt) = item.p_eff {
                    project_synced.insert_tensor(item.name.clone(), pt)?;
                }
                if let Some(ut) = item.u_eff {
                    user_synced.insert_tensor(item.name.clone(), ut)?;
                }
                composed_synced.insert_tensor(item.name, item.composed)?;
            }
        }
    }

    let mut max_ortho_leak = agg.max_ortho_leak;
    let global_vs_project_raw = Some(finish_pair_cosine(agg.gp_raw)?);
    let global_vs_project_effective = Some(finish_pair_cosine(agg.gp_eff)?);
    if let Some(c) = global_vs_project_effective {
        max_ortho_leak = max_ortho_leak.max(c.abs());
    }
    let global_vs_user_raw = if user.is_some() {
        Some(finish_pair_cosine(agg.gu_raw)?)
    } else {
        None
    };
    let global_vs_user_effective = if user.is_some() {
        let c = finish_pair_cosine(agg.gu_eff)?;
        max_ortho_leak = max_ortho_leak.max(c.abs());
        Some(c)
    } else {
        None
    };
    let project_vs_user_raw = if user.is_some() {
        Some(finish_pair_cosine(agg.pu_raw)?)
    } else {
        None
    };
    let project_vs_user_effective = if user.is_some() {
        let c = finish_pair_cosine(agg.pu_eff)?;
        max_ortho_leak = max_ortho_leak.max(c.abs());
        Some(c)
    } else {
        None
    };

    if !max_ortho_leak.is_finite() || max_ortho_leak >= MAX_ORTHO_LEAK_CEILING {
        bail!(
            "fail-closed: epoch sync orthogonal leak {:.3e} exceeded ceiling {:.3e}",
            max_ortho_leak,
            MAX_ORTHO_LEAK_CEILING
        );
    }

    let leak_str = format!("{max_ortho_leak:.6e}");
    for (st, tier) in [
        (&mut project_synced, "project_synced"),
        (&mut composed_synced, "composed_synced"),
    ] {
        st.metadata
            .insert("hanzo_evo_op".to_string(), "sync".to_string());
        st.metadata
            .insert("hanzo_evo_tier".to_string(), tier.to_string());
        st.metadata.insert(
            "hanzo_evo_global_delta_sha256".to_string(),
            global_delta_sha256.clone(),
        );
        st.metadata
            .insert("hanzo_evo_max_ortho_leak".to_string(), leak_str.clone());
        st.metadata
            .insert("hanzo_evo_routed_expert_tensors".to_string(), "0".to_string());
    }

    let has_user = user.is_some();
    if has_user {
        user_synced
            .metadata
            .insert("hanzo_evo_op".to_string(), "sync".to_string());
        user_synced
            .metadata
            .insert("hanzo_evo_tier".to_string(), "user_synced".to_string());
        user_synced.metadata.insert(
            "hanzo_evo_global_delta_sha256".to_string(),
            global_delta_sha256.clone(),
        );
        user_synced
            .metadata
            .insert("hanzo_evo_max_ortho_leak".to_string(), leak_str);
        user_synced
            .metadata
            .insert("hanzo_evo_routed_expert_tensors".to_string(), "0".to_string());
    }

    let project_synced_file = out_dir.join("project_synced.safetensors");
    let user_synced_file = out_dir.join("user_synced.safetensors");
    let composed_synced_file = out_dir.join("composed_synced.safetensors");

    // Ensure out_dir exists before concurrent writes.
    std::fs::create_dir_all(out_dir)?;

    // Write all 2-3 output `.safetensors` files in parallel.
    let (project_synced_sha256, user_synced_sha256, composed_synced_sha256) =
        std::thread::scope(|s| -> Result<(String, Option<String>, String)> {
            let h_proj = s.spawn(|| project_synced.write_file_atomic(&project_synced_file));
            let h_user = if has_user {
                Some(s.spawn(|| user_synced.write_file_atomic(&user_synced_file)))
            } else {
                None
            };
            let h_comp = s.spawn(|| composed_synced.write_file_atomic(&composed_synced_file));

            let p_sha = h_proj.join().expect("sync project write panicked")?;
            let u_sha = match h_user {
                Some(h) => Some(h.join().expect("sync user write panicked")?),
                None => None,
            };
            let c_sha = h_comp.join().expect("sync composed write panicked")?;
            Ok((p_sha, u_sha, c_sha))
        })?;

    let user_synced_path = if has_user {
        Some(user_synced_file.display().to_string())
    } else {
        None
    };

    let audit_json_file = out_dir.join("sync_audit.json");
    let ortho_leak_ppm = (max_ortho_leak * 1_000_000.0)
        .round()
        .clamp(0.0, f64::from(u32::MAX)) as u32;

    let report = SyncReport {
        op: "sync".to_string(),
        global_delta_path: global_delta_path.display().to_string(),
        global_delta_sha256,
        project_in_path: project_path.display().to_string(),
        project_in_sha256,
        user_in_path: user_path.map(|p| p.display().to_string()),
        user_in_sha256,
        out_dir: out_dir.display().to_string(),
        project_synced_path: project_synced_file.display().to_string(),
        project_synced_sha256,
        user_synced_path,
        user_synced_sha256,
        composed_synced_path: composed_synced_file.display().to_string(),
        composed_synced_sha256,
        audit_json_path: audit_json_file.display().to_string(),
        project_scale,
        user_scale,
        tensor_count: composed_synced.tensors.len(),
        routed_expert_tensors: 0,
        norms: ComposeNormAudit {
            global: agg.g_sq.sqrt(),
            project_raw: agg.p_raw_sq.sqrt(),
            project_effective: agg.p_eff_sq.sqrt(),
            user_raw: agg.u_raw_sq.sqrt(),
            user_effective: agg.u_eff_sq.sqrt(),
            composed: agg.comp_sq.sqrt(),
        },
        cosines: ComposeCosineAudit {
            global_vs_project_raw,
            global_vs_project_effective,
            global_vs_user_raw,
            global_vs_user_effective,
            project_vs_user_raw,
            project_vs_user_effective,
        },
        max_ortho_leak,
        ortho_leak_ppm,
        ortho_leak_ceiling: MAX_ORTHO_LEAK_CEILING,
        ortho_passed: true,
    };

    let audit_bytes = serde_json::to_vec_pretty(&report)?;
    write_bytes_atomic(&audit_json_file, &audit_bytes)?;

    Ok(report)
}
