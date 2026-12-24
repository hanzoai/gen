//! Pure-Rust evolutionary weight-space operators:
//! - `project`: streaming Modified Gram-Schmidt orthogonal projection (`max_ortho_leak < 1e-5`)
//! - `soup`: Linear, TIES, and DARE weight-space recombination with SHA-256 receipts
//! - `compose`: 3-tier `Global ⊕ P_⊥(Project) ⊕ P_⊥(User)` composition with full cosine/norm/ortho-leak audit
//! - `aggregate`: Byzantine-robust federated aggregation (`trimmed-mean`, `krum`, `ties-robust`)
//!   with cosine trust filter, per-contributor L2 clip, optional seeded DP Gaussian noise,
//!   and canonical `PouiWorkReceipt` (`NullspaceDeltaStep`) emission.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::rsi::poui::{
    PouiSettlementSubmission, PouiWorkClass, PouiWorkReceipt, HANZO_MAINNET_CHAIN_ID,
};
use crate::wsp::math::{dot, hex_encode, l2_norm};

use super::safetensors::{write_bytes_atomic, SafetensorsFile, TensorF32};
use super::{SplitMix64, MAX_ORTHO_LEAK_CEILING, POUI_SETTLEMENT_CONTRACT};

// ---------------------------------------------------------------------------
// Shared linear-algebra helpers (FP64)
// ---------------------------------------------------------------------------

fn f32_to_f64_vec(src: &[f32]) -> Vec<f64> {
    src.iter().map(|&v| f64::from(v)).collect()
}

fn f64_to_f32_vec(src: &[f64]) -> Vec<f32> {
    src.iter().map(|&v| v as f32).collect()
}

/// Cosine similarity between two equal-length FP64 vectors; returns `0.0` if either norm is zero.
pub fn cosine_f64(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let na = l2_norm(a);
    let nb = l2_norm(b);
    if na <= 1e-15 || nb <= 1e-15 {
        return 0.0;
    }
    (dot(a, b) / (na * nb)).clamp(-1.0, 1.0)
}

/// Cosine similarity between two FP32 slices accumulated in FP64.
pub fn cosine_f32(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut ab = 0.0f64;
    let mut aa = 0.0f64;
    let mut bb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xd = f64::from(x);
        let yd = f64::from(y);
        ab += xd * yd;
        aa += xd * xd;
        bb += yd * yd;
    }
    let denom = aa.sqrt() * bb.sqrt();
    if denom <= 1e-15 {
        0.0
    } else {
        (ab / denom).clamp(-1.0, 1.0)
    }
}

/// Two-pass Modified Gram-Schmidt orthonormalization of a list of FP64 vectors.
fn orthonormalize_mgs(vectors: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(vectors.len());
    for raw in vectors {
        let mut v = raw.clone();
        // Two passes of MGS for numerical stability even on nearly collinear bases.
        for _ in 0..2 {
            for u in &basis {
                let coeff = dot(&v, u);
                for (vi, &ui) in v.iter_mut().zip(u.iter()) {
                    *vi -= coeff * ui;
                }
            }
        }
        let n = l2_norm(&v);
        if n > 1e-12 && n.is_finite() {
            for vi in &mut v {
                *vi /= n;
            }
            basis.push(v);
        }
    }
    basis
}

/// Project `delta_f32` onto the orthogonal complement of `basis_vecs` using two-pass
/// FP64 Modified Gram-Schmidt, returning `(projected_f32, max_ortho_leak_against_basis)`.
fn project_vector_orthogonal(delta_f32: &[f32], basis_vecs: &[&[f32]]) -> (Vec<f32>, f64) {
    if basis_vecs.is_empty() {
        return (delta_f32.to_vec(), 0.0);
    }
    let basis_f64: Vec<Vec<f64>> = basis_vecs.iter().map(|b| f32_to_f64_vec(b)).collect();
    let ortho = orthonormalize_mgs(&basis_f64);
    if ortho.is_empty() {
        return (delta_f32.to_vec(), 0.0);
    }

    let mut v = f32_to_f64_vec(delta_f32);
    let orig_norm = l2_norm(&v);
    if orig_norm <= 1e-15 {
        return (vec![0.0f32; delta_f32.len()], 0.0);
    }

    for _ in 0..2 {
        for u in &ortho {
            let coeff = dot(&v, u);
            for (vi, &ui) in v.iter_mut().zip(u.iter()) {
                *vi -= coeff * ui;
            }
        }
    }

    let proj_norm = l2_norm(&v);
    // If the entire delta lay inside the basis span, collapse floating-point dust to exact zero.
    if proj_norm <= orig_norm * 1e-6 || proj_norm <= 1e-12 {
        return (vec![0.0f32; delta_f32.len()], 0.0);
    }

    let out_f32 = f64_to_f32_vec(&v);
    let mut max_leak = 0.0f64;
    for b in basis_vecs {
        let leak = cosine_f32(&out_f32, b).abs();
        if leak > max_leak {
            max_leak = leak;
        }
    }
    (out_f32, max_leak)
}

/// Global flattened cosine similarity across all common tensors of two `SafetensorsFile`s.
fn global_cosine_safetensors(a: &SafetensorsFile, b: &SafetensorsFile) -> Result<f64> {
    let mut ab = 0.0f64;
    let mut aa = 0.0f64;
    let mut bb = 0.0f64;
    let mut common = 0usize;
    for (name, ta) in &a.tensors {
        if let Some(tb) = b.tensors.get(name) {
            if ta.shape != tb.shape {
                bail!(
                    "tensor '{name}' shape mismatch: {:?} vs {:?}",
                    ta.shape,
                    tb.shape
                );
            }
            common += 1;
            for (&x, &y) in ta.data.iter().zip(tb.data.iter()) {
                let xd = f64::from(x);
                let yd = f64::from(y);
                ab += xd * yd;
                aa += xd * xd;
                bb += yd * yd;
            }
        }
    }
    if common == 0 {
        bail!("no common tensors found between compared safetensors files");
    }
    let denom = aa.sqrt() * bb.sqrt();
    if denom <= 1e-15 {
        Ok(0.0)
    } else {
        Ok((ab / denom).clamp(-1.0, 1.0))
    }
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
    let (delta, delta_sha256) = SafetensorsFile::read_file(delta_path)?;
    let mut basis_files = Vec::with_capacity(basis_paths.len());
    let mut basis_sha256s = Vec::with_capacity(basis_paths.len());
    for bp in basis_paths {
        let (bf, sha) = SafetensorsFile::read_file(bp)?;
        basis_files.push(bf);
        basis_sha256s.push(sha);
    }

    let input_l2_norm = delta.total_l2_norm();
    let mut projected = SafetensorsFile::new();
    let mut max_ortho_leak = 0.0f64;

    for (name, tensor) in &delta.tensors {
        let mut basis_slices: Vec<&[f32]> = Vec::new();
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
        let (proj_data, leak) = project_vector_orthogonal(&tensor.data, &basis_slices);
        if leak > max_ortho_leak {
            max_ortho_leak = leak;
        }
        projected.insert_tensor(name.clone(), TensorF32::new(tensor.shape.clone(), proj_data)?)?;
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
    let output_l2_norm = projected.total_l2_norm();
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
fn trim_top_density(data: &[f32], density: f64) -> Vec<f64> {
    let n = data.len();
    if n == 0 {
        return Vec::new();
    }
    if density >= 1.0 {
        return f32_to_f64_vec(data);
    }
    let keep = ((n as f64) * density).ceil().clamp(1.0, n as f64) as usize;
    let mut mags: Vec<f64> = data.iter().map(|&v| f64::from(v).abs()).collect();
    mags.sort_by(|a, b| b.total_cmp(a));
    let threshold = mags[keep - 1];
    let mut kept = 0usize;
    let mut out = vec![0.0f64; n];
    for (i, &v) in data.iter().enumerate() {
        let d = f64::from(v);
        if d.abs() > threshold {
            out[i] = d;
            kept += 1;
        }
    }
    // Fill ties at exact threshold deterministically in index order up to `keep`.
    if kept < keep {
        for (i, &v) in data.iter().enumerate() {
            if kept >= keep {
                break;
            }
            let d = f64::from(v);
            if out[i] == 0.0 && d != 0.0 && (d.abs() - threshold).abs() <= 1e-15 {
                out[i] = d;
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

    let mut loaded = Vec::with_capacity(input_paths.len());
    let mut input_sha256s = Vec::with_capacity(input_paths.len());
    for p in input_paths {
        let (st, sha) = SafetensorsFile::read_file(p)?;
        loaded.push(st);
        input_sha256s.push(sha);
    }

    let refs: Vec<&SafetensorsFile> = loaded.iter().collect();
    let shapes = unified_tensor_shapes(&refs)?;
    let mut rng = SplitMix64::new(seed);
    let mut merged = SafetensorsFile::new();

    for (name, shape) in &shapes {
        let numel: usize = shape.iter().product();
        let mut out = vec![0.0f64; numel];

        match method {
            SoupMethod::Linear => {
                for (st, &w) in loaded.iter().zip(weights.iter()) {
                    if let Some(t) = st.tensors.get(name) {
                        for (acc, &val) in out.iter_mut().zip(t.data.iter()) {
                            *acc += w * f64::from(val);
                        }
                    }
                }
            }
            SoupMethod::Ties => {
                let mut trimmed: Vec<Vec<f64>> = Vec::with_capacity(loaded.len());
                for st in &loaded {
                    match st.tensors.get(name) {
                        Some(t) => trimmed.push(trim_top_density(&t.data, density)),
                        None => trimmed.push(vec![0.0f64; numel]),
                    }
                }
                for i in 0..numel {
                    let mut signed_mass = 0.0f64;
                    for (k, &w) in weights.iter().enumerate() {
                        signed_mass += w * trimmed[k][i];
                    }
                    let elected = if signed_mass > 0.0 {
                        1.0
                    } else if signed_mass < 0.0 {
                        -1.0
                    } else {
                        0.0
                    };
                    if elected == 0.0 {
                        continue;
                    }
                    let mut num = 0.0f64;
                    let mut den = 0.0f64;
                    for (k, &w) in weights.iter().enumerate() {
                        let v = trimmed[k][i];
                        if v * elected > 0.0 {
                            num += w * v;
                            den += w;
                        }
                    }
                    if den > 0.0 {
                        out[i] = num / den;
                    }
                }
            }
            SoupMethod::Dare => {
                let inv_p = 1.0 / density;
                for (st, &w) in loaded.iter().zip(weights.iter()) {
                    if let Some(t) = st.tensors.get(name) {
                        for (acc, &val) in out.iter_mut().zip(t.data.iter()) {
                            if rng.next_f64_open() <= density {
                                *acc += w * f64::from(val) * inv_p;
                            }
                        }
                    }
                }
            }
        }

        merged.insert_tensor(name.clone(), TensorF32::new(shape.clone(), f64_to_f32_vec(&out))?)?;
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
    let output_l2_norm = merged.total_l2_norm();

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
    let (global, _) = SafetensorsFile::read_file(global_path)?;
    let project = match project_path {
        Some(p) => Some(SafetensorsFile::read_file(p)?.0),
        None => None,
    };
    let user = match user_path {
        Some(u) => Some(SafetensorsFile::read_file(u)?.0),
        None => None,
    };

    let mut all_refs = vec![&global];
    if let Some(ref p) = project {
        all_refs.push(p);
    }
    if let Some(ref u) = user {
        all_refs.push(u);
    }
    let shapes = unified_tensor_shapes(&all_refs)?;

    let mut proj_eff_file = SafetensorsFile::new();
    let mut user_eff_file = SafetensorsFile::new();
    let mut composed_file = SafetensorsFile::new();
    let mut max_ortho_leak = 0.0f64;

    for (name, shape) in &shapes {
        let numel: usize = shape.iter().product();
        let g_vec: Vec<f32> = global
            .tensors
            .get(name)
            .map(|t| t.data.clone())
            .unwrap_or_else(|| vec![0.0f32; numel]);

        // Project tier: P_⊥(Project) against Global
        let p_eff_vec: Option<Vec<f32>> = match &project {
            Some(pf) => {
                let p_raw = pf
                    .tensors
                    .get(name)
                    .map(|t| t.data.clone())
                    .unwrap_or_else(|| vec![0.0f32; numel]);
                let p_base = if orthogonalize {
                    let (p_orth, leak) = project_vector_orthogonal(&p_raw, &[g_vec.as_slice()]);
                    if leak > max_ortho_leak {
                        max_ortho_leak = leak;
                    }
                    p_orth
                } else {
                    let leak = cosine_f32(&p_raw, &g_vec).abs();
                    if leak > max_ortho_leak {
                        max_ortho_leak = leak;
                    }
                    p_raw
                };
                let scaled: Vec<f32> = p_base
                    .iter()
                    .map(|&v| (f64::from(v) * project_scale) as f32)
                    .collect();
                if orthogonalize {
                    let leak = cosine_f32(&scaled, &g_vec).abs();
                    if leak > max_ortho_leak {
                        max_ortho_leak = leak;
                    }
                }
                proj_eff_file
                    .insert_tensor(name.clone(), TensorF32::new(shape.clone(), scaled.clone())?)?;
                Some(scaled)
            }
            None => None,
        };

        // User tier: P_⊥(User) against span(Global, Project_eff)
        let u_eff_vec: Option<Vec<f32>> = match &user {
            Some(uf) => {
                let u_raw = uf
                    .tensors
                    .get(name)
                    .map(|t| t.data.clone())
                    .unwrap_or_else(|| vec![0.0f32; numel]);
                let mut basis: Vec<&[f32]> = vec![g_vec.as_slice()];
                if let Some(ref pe) = p_eff_vec {
                    basis.push(pe.as_slice());
                }
                let u_base = if orthogonalize {
                    let (u_orth, leak) = project_vector_orthogonal(&u_raw, &basis);
                    if leak > max_ortho_leak {
                        max_ortho_leak = leak;
                    }
                    u_orth
                } else {
                    for b in &basis {
                        let leak = cosine_f32(&u_raw, b).abs();
                        if leak > max_ortho_leak {
                            max_ortho_leak = leak;
                        }
                    }
                    u_raw
                };
                let scaled: Vec<f32> = u_base
                    .iter()
                    .map(|&v| (f64::from(v) * user_scale) as f32)
                    .collect();
                if orthogonalize {
                    for b in &basis {
                        let leak = cosine_f32(&scaled, b).abs();
                        if leak > max_ortho_leak {
                            max_ortho_leak = leak;
                        }
                    }
                }
                user_eff_file
                    .insert_tensor(name.clone(), TensorF32::new(shape.clone(), scaled.clone())?)?;
                Some(scaled)
            }
            None => None,
        };

        let mut sum = vec![0.0f64; numel];
        for (acc, &v) in sum.iter_mut().zip(g_vec.iter()) {
            *acc += f64::from(v);
        }
        if let Some(ref pe) = p_eff_vec {
            for (acc, &v) in sum.iter_mut().zip(pe.iter()) {
                *acc += f64::from(v);
            }
        }
        if let Some(ref ue) = u_eff_vec {
            for (acc, &v) in sum.iter_mut().zip(ue.iter()) {
                *acc += f64::from(v);
            }
        }
        composed_file
            .insert_tensor(name.clone(), TensorF32::new(shape.clone(), f64_to_f32_vec(&sum))?)?;
    }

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

    let global_vs_project_raw = match &project {
        Some(p) => Some(global_cosine_safetensors(&global, p)?),
        None => None,
    };
    let global_vs_project_effective = if project.is_some() {
        Some(global_cosine_safetensors(&global, &proj_eff_file)?)
    } else {
        None
    };
    let global_vs_user_raw = match &user {
        Some(u) => Some(global_cosine_safetensors(&global, u)?),
        None => None,
    };
    let global_vs_user_effective = if user.is_some() {
        Some(global_cosine_safetensors(&global, &user_eff_file)?)
    } else {
        None
    };
    let project_vs_user_raw = match (&project, &user) {
        (Some(p), Some(u)) => Some(global_cosine_safetensors(p, u)?),
        _ => None,
    };
    let project_vs_user_effective = if project.is_some() && user.is_some() {
        Some(global_cosine_safetensors(&proj_eff_file, &user_eff_file)?)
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
            global: global.total_l2_norm(),
            project_raw: project.as_ref().map_or(0.0, SafetensorsFile::total_l2_norm),
            project_effective: proj_eff_file.total_l2_norm(),
            user_raw: user.as_ref().map_or(0.0, SafetensorsFile::total_l2_norm),
            user_effective: user_eff_file.total_l2_norm(),
            composed: composed_file.total_l2_norm(),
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

fn trimmed_mean_slice(vals: &mut [f64], trim_frac: f64) -> f64 {
    let m = vals.len();
    if m == 0 {
        return 0.0;
    }
    vals.sort_by(f64::total_cmp);
    if m < 3 || trim_frac <= 0.0 {
        return vals.iter().sum::<f64>() / (m as f64);
    }
    let k = ((trim_frac * (m as f64)).ceil() as usize).min((m - 1) / 2);
    let kept = &vals[k..m - k];
    kept.iter().sum::<f64>() / (kept.len() as f64)
}

/// Byzantine-robust federated aggregation with cosine trust filter, L2 clip,
/// optional seeded DP Gaussian noise, and canonical `PouiWorkReceipt` emission.
pub fn aggregate_deltas(cfg: &AggregateConfig) -> Result<AggregateReport> {
    if cfg.input_paths.is_empty() {
        bail!("aggregate requires at least one contributor input");
    }
    if !cfg.min_cosine.is_finite() || !(-1.0..=1.0).contains(&cfg.min_cosine) {
        bail!("min_cosine must be finite and in [-1.0, 1.0], got {}", cfg.min_cosine);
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

    let (reference, reference_sha256) = SafetensorsFile::read_file(&cfg.reference_path)?;
    let ref_shapes: BTreeMap<String, Vec<usize>> = reference
        .tensors
        .iter()
        .map(|(k, v)| (k.clone(), v.shape.clone()))
        .collect();
    if ref_shapes.is_empty() {
        bail!("reference safetensors file contains zero tensors");
    }

    // Stage 1 & 2: Load, validate, cosine trust-filter against frozen reference, and L2-clip.
    let mut contributors = Vec::with_capacity(cfg.input_paths.len());
    let mut accepted_files: Vec<(SafetensorsFile, String)> = Vec::new();

    for path in &cfg.input_paths {
        let (mut st, sha) = SafetensorsFile::read_file(path)?;
        // Verify shape compatibility with reference
        for (name, tensor) in &st.tensors {
            if let Some(ref_shape) = ref_shapes.get(name) {
                if &tensor.shape != ref_shape {
                    bail!(
                        "contributor '{}' tensor '{name}' shape mismatch: {:?} vs reference {:?}",
                        path.display(),
                        tensor.shape,
                        ref_shape
                    );
                }
            }
        }
        let cos = global_cosine_safetensors(&st, &reference)?;
        let raw_norm = st.total_l2_norm();
        if cos < cfg.min_cosine {
            contributors.push(ContributorAudit {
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
            });
            continue;
        }

        let (clipped, clipped_norm) = if let Some(max_l2) = cfg.max_l2 {
            if raw_norm > max_l2 && raw_norm > 1e-15 {
                let scale = max_l2 / raw_norm;
                for tensor in st.tensors.values_mut() {
                    for v in &mut tensor.data {
                        *v = (f64::from(*v) * scale) as f32;
                    }
                }
                (true, st.total_l2_norm())
            } else {
                (false, raw_norm)
            }
        } else {
            (false, raw_norm)
        };

        contributors.push(ContributorAudit {
            path: path.display().to_string(),
            sha256: sha.clone(),
            cosine_to_reference: cos,
            raw_l2_norm: raw_norm,
            clipped_l2_norm: clipped_norm,
            clipped,
            accepted: true,
            reject_reason: None,
        });
        accepted_files.push((st, sha));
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
            tensor_shapes.entry(name.clone()).or_insert_with(|| t.shape.clone());
        }
    }

    // Flatten accepted contributors in deterministic tensor order for Krum distances.
    let m = accepted_files.len();
    let mut krum_selected_index: Option<usize> = None;

    let mut aggregated = SafetensorsFile::new();
    match cfg.method {
        AggregateMethod::Krum => {
            let selected = if m == 1 {
                0
            } else if m == 2 {
                // Pick closer-to-reference contributor when only 2 survive.
                let c0 = global_cosine_safetensors(&accepted_files[0].0, &reference)?;
                let c1 = global_cosine_safetensors(&accepted_files[1].0, &reference)?;
                usize::from(c1 > c0)
            } else {
                // Standard Krum: sum of smallest `nb = max(1, m - f - 2)` squared distances,
                // where f = max(1, (m - 1) / 3).
                let f_est = ((m - 1) / 3).max(1);
                let nb = m.saturating_sub(f_est).saturating_sub(2).max(1);
                let mut dist2 = vec![vec![0.0f64; m]; m];
                for name in &all_names {
                    let numel: usize = tensor_shapes[name].iter().product();
                    for i in 0..m {
                        for j in (i + 1)..m {
                            let ti = accepted_files[i].0.tensors.get(name);
                            let tj = accepted_files[j].0.tensors.get(name);
                            let mut d2 = 0.0f64;
                            for idx in 0..numel {
                                let vi = ti.map_or(0.0, |t| f64::from(t.data[idx]));
                                let vj = tj.map_or(0.0, |t| f64::from(t.data[idx]));
                                let diff = vi - vj;
                                d2 += diff * diff;
                            }
                            dist2[i][j] += d2;
                            dist2[j][i] += d2;
                        }
                    }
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
            for name in &all_names {
                let shape = tensor_shapes[name].clone();
                let numel: usize = shape.iter().product();
                let data = accepted_files[selected]
                    .0
                    .tensors
                    .get(name)
                    .map(|t| t.data.clone())
                    .unwrap_or_else(|| vec![0.0f32; numel]);
                aggregated.insert_tensor(name.clone(), TensorF32::new(shape, data)?)?;
            }
        }
        AggregateMethod::TrimmedMean => {
            let mut buf = vec![0.0f64; m];
            for name in &all_names {
                let shape = tensor_shapes[name].clone();
                let numel: usize = shape.iter().product();
                let mut out = vec![0.0f32; numel];
                for (idx, slot) in out.iter_mut().enumerate() {
                    for (k, (st, _)) in accepted_files.iter().enumerate() {
                        buf[k] = st
                            .tensors
                            .get(name)
                            .map_or(0.0, |t| f64::from(t.data[idx]));
                    }
                    *slot = trimmed_mean_slice(&mut buf, cfg.trim_frac) as f32;
                }
                aggregated.insert_tensor(name.clone(), TensorF32::new(shape, out)?)?;
            }
        }
        AggregateMethod::TiesRobust => {
            // Trim bottom 20% low-magnitude noise per contributor, then enforce strict
            // Byzantine majority quorum on sign election so a minority attacker cannot
            // inject signal into coordinates the honest majority trimmed to zero.
            let density = 0.8f64;
            for name in &all_names {
                let shape = tensor_shapes[name].clone();
                let numel: usize = shape.iter().product();
                let mut trimmed: Vec<Vec<f64>> = Vec::with_capacity(m);
                for (st, _) in &accepted_files {
                    match st.tensors.get(name) {
                        Some(t) => trimmed.push(trim_top_density(&t.data, density)),
                        None => trimmed.push(vec![0.0f64; numel]),
                    }
                }
                let mut out = vec![0.0f32; numel];
                let mut aligned = Vec::with_capacity(m);
                for (idx, slot) in out.iter_mut().enumerate() {
                    let mut pos_votes = 0usize;
                    let mut neg_votes = 0usize;
                    let mut signed_sum = 0.0f64;
                    for tv in &trimmed {
                        let v = tv[idx];
                        if v > 0.0 {
                            pos_votes += 1;
                            signed_sum += v;
                        } else if v < 0.0 {
                            neg_votes += 1;
                            signed_sum += v;
                        }
                    }
                    let (elected, winning_votes) = match pos_votes.cmp(&neg_votes) {
                        std::cmp::Ordering::Greater => (1.0, pos_votes),
                        std::cmp::Ordering::Less => (-1.0, neg_votes),
                        std::cmp::Ordering::Equal => {
                            if signed_sum > 0.0 {
                                (1.0, pos_votes)
                            } else if signed_sum < 0.0 {
                                (-1.0, neg_votes)
                            } else {
                                (0.0, 0)
                            }
                        }
                    };
                    // Strict Byzantine majority quorum when m >= 3 prevents minority injection.
                    if elected == 0.0 || (m >= 3 && winning_votes * 2 <= m) {
                        *slot = 0.0;
                        continue;
                    }
                    aligned.clear();
                    for tv in &trimmed {
                        let v = tv[idx];
                        if v * elected > 0.0 {
                            aligned.push(v);
                        }
                    }
                    *slot = trimmed_mean_slice(&mut aligned, cfg.trim_frac) as f32;
                }
                aggregated.insert_tensor(name.clone(), TensorF32::new(shape, out)?)?;
            }
        }
    }

    // Stage 4: Optional seeded DP Gaussian noise.
    if cfg.dp_sigma > 0.0 {
        let mut rng = SplitMix64::new(cfg.dp_seed);
        for tensor in aggregated.tensors.values_mut() {
            for v in &mut tensor.data {
                let noise = rng.next_standard_normal() * cfg.dp_sigma;
                *v = (f64::from(*v) + noise) as f32;
            }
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
    let output_l2_norm = aggregated.total_l2_norm();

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

    let (global, global_delta_sha256) = SafetensorsFile::read_file(global_delta_path)?;
    let (project, project_in_sha256) = SafetensorsFile::read_file(project_path)?;
    let (user, user_in_sha256) = match user_path {
        Some(u) => {
            let (st, sha) = SafetensorsFile::read_file(u)?;
            (Some(st), Some(sha))
        }
        None => (None, None),
    };

    let mut all_refs = vec![&global, &project];
    if let Some(ref u) = user {
        all_refs.push(u);
    }
    let shapes = unified_tensor_shapes(&all_refs)?;

    let mut project_synced = SafetensorsFile::new();
    let mut user_synced = SafetensorsFile::new();
    let mut composed_synced = SafetensorsFile::new();
    let mut max_ortho_leak = 0.0f64;

    for (name, shape) in &shapes {
        let numel: usize = shape.iter().product();
        let g_vec: Vec<f32> = global
            .tensors
            .get(name)
            .map(|t| t.data.clone())
            .unwrap_or_else(|| vec![0.0f32; numel]);
        let p_raw: Vec<f32> = project
            .tensors
            .get(name)
            .map(|t| t.data.clone())
            .unwrap_or_else(|| vec![0.0f32; numel]);

        // Tier 2: P_⊥^{global}(Δ_project)
        let (p_orth, leak_p) = project_vector_orthogonal(&p_raw, &[g_vec.as_slice()]);
        max_ortho_leak = max_ortho_leak.max(leak_p);
        let p_eff: Vec<f32> = if (project_scale - 1.0).abs() > 0.0 {
            let scaled: Vec<f32> = p_orth
                .iter()
                .map(|&v| (f64::from(v) * project_scale) as f32)
                .collect();
            max_ortho_leak = max_ortho_leak.max(cosine_f32(&scaled, &g_vec).abs());
            scaled
        } else {
            p_orth
        };
        project_synced.insert_tensor(name.clone(), TensorF32::new(shape.clone(), p_eff.clone())?)?;

        // Optional Tier 3: P_⊥^{span(global, P_⊥(project))}(Δ_user)
        let u_eff_opt: Option<Vec<f32>> = match &user {
            Some(uf) => {
                let u_raw: Vec<f32> = uf
                    .tensors
                    .get(name)
                    .map(|t| t.data.clone())
                    .unwrap_or_else(|| vec![0.0f32; numel]);
                let basis: [&[f32]; 2] = [g_vec.as_slice(), p_eff.as_slice()];
                let (u_orth, leak_u) = project_vector_orthogonal(&u_raw, &basis);
                max_ortho_leak = max_ortho_leak.max(leak_u);
                let u_eff: Vec<f32> = if (user_scale - 1.0).abs() > 0.0 {
                    let scaled: Vec<f32> = u_orth
                        .iter()
                        .map(|&v| (f64::from(v) * user_scale) as f32)
                        .collect();
                    for b in &basis {
                        max_ortho_leak = max_ortho_leak.max(cosine_f32(&scaled, b).abs());
                    }
                    scaled
                } else {
                    u_orth
                };
                user_synced
                    .insert_tensor(name.clone(), TensorF32::new(shape.clone(), u_eff.clone())?)?;
                Some(u_eff)
            }
            None => None,
        };

        // Composed effective delta: Δ_global + P_⊥(Δ_project) + P_⊥(Δ_user)
        let mut sum = vec![0.0f64; numel];
        for (acc, &v) in sum.iter_mut().zip(g_vec.iter()) {
            *acc += f64::from(v);
        }
        for (acc, &v) in sum.iter_mut().zip(p_eff.iter()) {
            *acc += f64::from(v);
        }
        if let Some(ref ue) = u_eff_opt {
            for (acc, &v) in sum.iter_mut().zip(ue.iter()) {
                *acc += f64::from(v);
            }
        }
        composed_synced.insert_tensor(
            name.clone(),
            TensorF32::new(shape.clone(), f64_to_f32_vec(&sum))?,
        )?;
    }

    // Compute global flattened cosines before & after re-projection.
    let global_vs_project_raw = Some(global_cosine_safetensors(&global, &project)?);
    let global_vs_project_effective = Some(global_cosine_safetensors(&global, &project_synced)?);
    if let Some(c) = global_vs_project_effective {
        max_ortho_leak = max_ortho_leak.max(c.abs());
    }
    let global_vs_user_raw = match &user {
        Some(u) => Some(global_cosine_safetensors(&global, u)?),
        None => None,
    };
    let global_vs_user_effective = if user.is_some() {
        let c = global_cosine_safetensors(&global, &user_synced)?;
        max_ortho_leak = max_ortho_leak.max(c.abs());
        Some(c)
    } else {
        None
    };
    let project_vs_user_raw = match &user {
        Some(u) => Some(global_cosine_safetensors(&project, u)?),
        None => None,
    };
    let project_vs_user_effective = if user.is_some() {
        let c = global_cosine_safetensors(&project_synced, &user_synced)?;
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

    let project_synced_file = out_dir.join("project_synced.safetensors");
    let project_synced_sha256 = project_synced.write_file_atomic(&project_synced_file)?;

    let (user_synced_path, user_synced_sha256) = if user.is_some() {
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
        let p = out_dir.join("user_synced.safetensors");
        let sha = user_synced.write_file_atomic(&p)?;
        (Some(p.display().to_string()), Some(sha))
    } else {
        (None, None)
    };

    let composed_synced_file = out_dir.join("composed_synced.safetensors");
    let composed_synced_sha256 = composed_synced.write_file_atomic(&composed_synced_file)?;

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
            global: global.total_l2_norm(),
            project_raw: project.total_l2_norm(),
            project_effective: project_synced.total_l2_norm(),
            user_raw: user.as_ref().map_or(0.0, SafetensorsFile::total_l2_norm),
            user_effective: user_synced.total_l2_norm(),
            composed: composed_synced.total_l2_norm(),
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
