//! Weight-Space Programming primitive 12:
//! `inspect_delta_patch` (fail-closed safety gate) + `AtomicRollbackStore`
//! (`< 1 ms` SHA-256 verified atomic rollback).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::math::{dot, hex_encode, rel_frob_diff, Matrix};

const DEFAULT_FORBIDDEN_SUBSTRINGS: &[&str] = &[
    "embed_tokens",
    "wte",
    "wpe",
    "lm_head",
    "layernorm",
    "layer_norm",
    "rms_norm",
    "input_layernorm",
    "post_attention_layernorm",
    "mtp.",
    "visual.",
    "vision_tower.",
    "vision_model.",
];

const LORA_FORBIDDEN_SUBSTRINGS: &[&str] = &[
    "lora_a",
    "lora_b",
    "lora_down",
    "lora_up",
    "adapter_model",
    ".lora.",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeltaPatchPolicy {
    pub max_tensors: usize,
    pub max_rel_frob: f64,
    pub max_calign_leak: f64,
    pub lora_forbidden: bool,
    pub reject_scalar_rescale: bool,
    /// Cosine alignment threshold above which `delta` proportional to `base` is
    /// classified as a stealth scalar-rescale attack.
    pub scalar_rescale_cos_threshold: f64,
    /// Minimum relative norm above which scalar rescale detection triggers.
    pub scalar_rescale_min_rel_frob: f64,
    pub forbidden_substrings: Vec<String>,
}

impl Default for DeltaPatchPolicy {
    fn default() -> Self {
        Self {
            max_tensors: 2,
            max_rel_frob: 0.0035, // 0.35%
            max_calign_leak: 1e-6,
            lora_forbidden: true,
            reject_scalar_rescale: true,
            scalar_rescale_cos_threshold: 0.999,
            scalar_rescale_min_rel_frob: 1e-5,
            forbidden_substrings: DEFAULT_FORBIDDEN_SUBSTRINGS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorDelta {
    pub name: String,
    pub delta: Matrix,
    /// Optional reference base tensor for exact relative-Frobenius and scalar-rescale checks.
    #[serde(default)]
    pub base: Option<Matrix>,
    /// Reported alignment null-space leak (must be `< policy.max_calign_leak`).
    pub calign_leak: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeltaPatch {
    pub patch_id: String,
    pub tensors: Vec<TensorDelta>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeltaInspectionReport {
    pub patch_id: String,
    pub accepted: bool,
    pub tensor_count: usize,
    pub max_observed_rel_frob: f64,
    pub max_observed_calign_leak: f64,
    pub violations: Vec<String>,
}

fn is_scalar_rescale(delta: &Matrix, base: &Matrix, cos_thresh: f64) -> bool {
    if delta.rows != base.rows || delta.cols != base.cols || delta.data.len() < 4 {
        return false;
    }
    let d_norm = delta.frob_norm();
    let b_norm = base.frob_norm();
    if d_norm <= 1e-15 || b_norm <= 1e-15 {
        return false;
    }
    let cos = (dot(&delta.data, &base.data) / (d_norm * b_norm)).abs();
    cos >= cos_thresh
}

/// Primitive 12a: Fail-closed delta-patch safety inspector.
///
/// Rejects: empty patches, NaN/Inf, duplicate keys, forbidden tensors, LoRA keys
/// (when `lora_forbidden`), scalar-rescale attacks, tensor-budget exceedance,
/// relative-Frobenius budget exceedance, and `calign_leak >= max_calign_leak`.
pub fn inspect_delta_patch(
    patch: &DeltaPatch,
    policy: &DeltaPatchPolicy,
) -> DeltaInspectionReport {
    let mut violations = Vec::new();
    let mut seen = BTreeSet::new();
    let mut max_rel_frob = 0.0_f64;
    let mut max_leak = 0.0_f64;

    if patch.tensors.is_empty() {
        violations.push("delta patch contains zero tensors (fail-closed)".into());
    }
    if patch.tensors.len() > policy.max_tensors {
        violations.push(format!(
            "tensor count {} exceeds max_tensors budget {}",
            patch.tensors.len(),
            policy.max_tensors
        ));
    }

    for td in &patch.tensors {
        let lower = td.name.to_ascii_lowercase();
        if td.name.trim().is_empty() {
            violations.push("tensor name must be non-empty".into());
        }
        if !seen.insert(td.name.clone()) {
            violations.push(format!("duplicate tensor key '{}'", td.name));
        }

        if policy
            .forbidden_substrings
            .iter()
            .any(|f| lower.contains(&f.to_ascii_lowercase()))
        {
            violations.push(format!("forbidden tensor target '{}'", td.name));
        }

        if policy.lora_forbidden
            && LORA_FORBIDDEN_SUBSTRINGS.iter().any(|l| lower.contains(l))
        {
            violations.push(format!(
                "LoRA adapter tensor '{}' forbidden by policy (lora_forbidden=true)",
                td.name
            ));
        }

        if td.delta.has_non_finite() {
            violations.push(format!("non-finite (NaN/Inf) entries in delta '{}'", td.name));
        }
        if !td.calign_leak.is_finite() || td.calign_leak < 0.0 {
            violations.push(format!("invalid calign_leak on '{}'", td.name));
        } else {
            max_leak = max_leak.max(td.calign_leak);
            if td.calign_leak >= policy.max_calign_leak {
                violations.push(format!(
                    "tensor '{}' calign_leak {:.3e} >= max_calign_leak {:.3e}",
                    td.name, td.calign_leak, policy.max_calign_leak
                ));
            }
        }

        if let Some(base) = &td.base {
            if base.has_non_finite() {
                violations.push(format!("non-finite entries in base tensor '{}'", td.name));
            } else if base.rows != td.delta.rows || base.cols != td.delta.cols {
                violations.push(format!(
                    "shape mismatch on '{}': base {}x{} vs delta {}x{}",
                    td.name, base.rows, base.cols, td.delta.rows, td.delta.cols
                ));
            } else {
                let rf = rel_frob_diff(&td.delta, base);
                max_rel_frob = max_rel_frob.max(rf);
                if rf > policy.max_rel_frob {
                    violations.push(format!(
                        "tensor '{}' rel_frob {:.6} exceeds max_rel_frob {:.6}",
                        td.name, rf, policy.max_rel_frob
                    ));
                }
                if policy.reject_scalar_rescale
                    && rf >= policy.scalar_rescale_min_rel_frob
                    && is_scalar_rescale(&td.delta, base, policy.scalar_rescale_cos_threshold)
                {
                    violations.push(format!(
                        "scalar-rescale attack detected on '{}' (delta collinear with base)",
                        td.name
                    ));
                }
            }
        }
    }

    DeltaInspectionReport {
        patch_id: patch.patch_id.clone(),
        accepted: violations.is_empty(),
        tensor_count: patch.tensors.len(),
        max_observed_rel_frob: max_rel_frob,
        max_observed_calign_leak: max_leak,
        violations,
    }
}

// ---------------------------------------------------------------------------
// Primitive 12b: AtomicRollbackStore (< 1 ms SHA-256 verified rollback)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RevisionSnapshot {
    pub revision_id: String,
    pub parent_revision: Option<String>,
    pub checkpoint_sha256: String,
    pub tensor_hashes: BTreeMap<String, String>,
    pub tensors: BTreeMap<String, Matrix>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RollbackReceipt {
    pub restored_revision: String,
    pub verified_sha256: String,
    pub tensor_count: usize,
    pub elapsed_micros: u128,
}

/// Canonical SHA-256 over a sorted map of named tensors.
pub fn compute_checkpoint_sha256(tensors: &BTreeMap<String, Matrix>) -> String {
    let mut hasher = Sha256::new();
    for (name, mat) in tensors {
        hasher.update((name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hasher.update(mat.sha256_hex().as_bytes());
    }
    hex_encode(&hasher.finalize())
}

/// Primitive 12b: Atomic SHA-256 snapshot and `< 1 ms` rollback store for
/// live weight-space edits, with optional disk mirror.
#[derive(Debug, Clone)]
pub struct AtomicRollbackStore {
    active_revision: String,
    active_tensors: BTreeMap<String, Matrix>,
    revisions: BTreeMap<String, RevisionSnapshot>,
    persist_dir: Option<PathBuf>,
}

impl AtomicRollbackStore {
    pub fn new(initial_revision: impl Into<String>, initial_tensors: BTreeMap<String, Matrix>) -> Self {
        let rev_id = initial_revision.into();
        let snap = Self::build_snapshot(rev_id.clone(), None, &initial_tensors);
        let mut revisions = BTreeMap::new();
        revisions.insert(rev_id.clone(), snap);
        Self {
            active_revision: rev_id,
            active_tensors: initial_tensors,
            revisions,
            persist_dir: None,
        }
    }

    pub fn with_persist_dir(mut self, dir: impl AsRef<Path>) -> Result<Self> {
        let path = dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&path)
            .with_context(|| format!("creating rollback dir {}", path.display()))?;
        self.persist_dir = Some(path);
        let active_snap = self.revisions[&self.active_revision].clone();
        self.persist_snapshot(&active_snap)?;
        Ok(self)
    }

    fn build_snapshot(
        revision_id: String,
        parent_revision: Option<String>,
        tensors: &BTreeMap<String, Matrix>,
    ) -> RevisionSnapshot {
        let tensor_hashes = tensors
            .iter()
            .map(|(k, m)| (k.clone(), m.sha256_hex()))
            .collect();
        let checkpoint_sha256 = compute_checkpoint_sha256(tensors);
        RevisionSnapshot {
            revision_id,
            parent_revision,
            checkpoint_sha256,
            tensor_hashes,
            tensors: tensors.clone(),
        }
    }

    fn persist_snapshot(&self, snap: &RevisionSnapshot) -> Result<()> {
        let Some(dir) = &self.persist_dir else {
            return Ok(());
        };
        let target = dir.join(format!("{}.json", snap.revision_id));
        let tmp = dir.join(format!(".{}.json.tmp", snap.revision_id));
        let payload = serde_json::to_vec_pretty(snap)?;
        std::fs::write(&tmp, &payload)?;
        std::fs::rename(&tmp, &target)?;
        Ok(())
    }

    pub fn active_revision(&self) -> &str {
        &self.active_revision
    }

    pub fn active_sha256(&self) -> String {
        compute_checkpoint_sha256(&self.active_tensors)
    }

    pub fn active_tensors(&self) -> &BTreeMap<String, Matrix> {
        &self.active_tensors
    }

    pub fn snapshot(&self, revision_id: &str) -> Option<&RevisionSnapshot> {
        self.revisions.get(revision_id)
    }

    /// Inspect `patch` fail-closed against `policy`, apply it atomically, and
    /// commit a SHA-256 verified revision.
    pub fn apply_and_commit(
        &mut self,
        new_revision: impl Into<String>,
        patch: &DeltaPatch,
        policy: &DeltaPatchPolicy,
    ) -> Result<RevisionSnapshot> {
        let rev_id = new_revision.into();
        if self.revisions.contains_key(&rev_id) {
            bail!("revision '{rev_id}' already exists in AtomicRollbackStore");
        }
        // Populate missing base tensors from current active state so policy checks are exact.
        let mut hydrated = patch.clone();
        for td in &mut hydrated.tensors {
            if td.base.is_none() {
                if let Some(cur) = self.active_tensors.get(&td.name) {
                    td.base = Some(cur.clone());
                }
            }
        }
        let report = inspect_delta_patch(&hydrated, policy);
        if !report.accepted {
            bail!(
                "delta patch '{}' rejected by fail-closed gate: {}",
                patch.patch_id,
                report.violations.join("; ")
            );
        }

        let mut next = self.active_tensors.clone();
        for td in &hydrated.tensors {
            let cur = next
                .get(&td.name)
                .ok_or_else(|| anyhow::anyhow!("target tensor '{}' not found in store", td.name))?;
            let updated = cur.add(&td.delta)?;
            next.insert(td.name.clone(), updated);
        }

        let snap = Self::build_snapshot(rev_id.clone(), Some(self.active_revision.clone()), &next);
        self.persist_snapshot(&snap)?;
        self.active_tensors = next;
        self.active_revision = rev_id.clone();
        self.revisions.insert(rev_id, snap.clone());
        Ok(snap)
    }

    /// Roll back atomically to `target_revision` and verify SHA-256 integrity.
    pub fn rollback_to(&mut self, target_revision: &str) -> Result<RollbackReceipt> {
        let t0 = Instant::now();
        let snap = self
            .revisions
            .get(target_revision)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("unknown rollback revision '{target_revision}'"))?;

        let recomputed = compute_checkpoint_sha256(&snap.tensors);
        if recomputed != snap.checkpoint_sha256 {
            bail!(
                "snapshot integrity failure for '{target_revision}': expected {}, computed {recomputed}",
                snap.checkpoint_sha256
            );
        }
        for (name, expected_hash) in &snap.tensor_hashes {
            let mat = snap
                .tensors
                .get(name)
                .ok_or_else(|| anyhow::anyhow!("missing tensor '{name}' in snapshot"))?;
            let actual = mat.sha256_hex();
            if &actual != expected_hash {
                bail!("tensor '{name}' hash mismatch during rollback");
            }
        }

        self.active_tensors = snap.tensors;
        self.active_revision = snap.revision_id.clone();
        let elapsed_micros = t0.elapsed().as_micros();

        Ok(RollbackReceipt {
            restored_revision: snap.revision_id,
            verified_sha256: recomputed,
            tensor_count: self.active_tensors.len(),
            elapsed_micros,
        })
    }

    /// Load a previously persisted snapshot from disk and verify its SHA-256.
    pub fn load_snapshot_from_disk(path: &Path) -> Result<RevisionSnapshot> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading snapshot {}", path.display()))?;
        let snap: RevisionSnapshot = serde_json::from_str(&raw)?;
        let actual = compute_checkpoint_sha256(&snap.tensors);
        if actual != snap.checkpoint_sha256 {
            bail!(
                "disk snapshot SHA-256 mismatch: expected {}, got {actual}",
                snap.checkpoint_sha256
            );
        }
        Ok(snap)
    }
}
