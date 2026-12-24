//! Pure-Rust, zero-env-var uniform-subspace evolutionary delta engine (`hanzo-evo`).
//!
//! Anchored to the 57-tensor L24..35 uniform subspace (`0` routed expert diffs)
//! and Hanzo L1 Mainnet (`chain_id = 36963`) `PouiSettlement`
//! (`0xc591B82e48bFeCC1c649925FCD11ae90018fd66F`).

pub mod archive;
pub mod cli;
pub mod daily_plan;
pub mod fleet;
pub mod ingest;
pub mod ops;
pub mod safetensors;
pub mod zap_commit;
#[cfg(test)]
mod tests;

use std::fmt;
use std::path::{Path, PathBuf};

use anyhow::{bail, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::rsi::poui::HANZO_MAINNET_CHAIN_ID as POUI_MAINNET_CHAIN_ID;
use crate::wsp::math::hex_encode;
use safetensors::{is_routed_expert_tensor, write_bytes_atomic};

/// Canonical Hanzo L1 Mainnet chain ID (`36963`).
pub const HANZO_MAINNET_CHAIN_ID: u64 = POUI_MAINNET_CHAIN_ID;

/// Canonical Hanzo L1 Mainnet `PouiSettlement` contract address.
pub const POUI_SETTLEMENT_CONTRACT: &str = "0xc591B82e48bFeCC1c649925FCD11ae90018fd66F";

/// First layer index of the canonical uniform evolution subspace (inclusive).
pub const UNIFORM_SUBSPACE_LAYER_START: usize = 24;

/// Last layer index of the canonical uniform evolution subspace (inclusive).
pub const UNIFORM_SUBSPACE_LAYER_END: usize = 35;

/// Exact tensor count of the canonical L24..35 uniform subspace (9 GDN × 4 + 3 Full-Attn × 7 = 57).
pub const UNIFORM_SUBSPACE_TENSOR_COUNT: usize = 57;

/// Strict upper bound on orthogonal projection leakage after FP32 quantization.
pub const MAX_ORTHO_LEAK_CEILING: f64 = 1e-5;

/// Schema version for `scope.json`.
pub const SCOPE_MANIFEST_SCHEMA_VERSION: &str = "hanzo.evo.scope.v1";

/// Deterministic SplitMix64 PRNG — pure Rust, zero external RNG version drift.
#[derive(Debug, Clone, Copy)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Advance the PRNG state by `steps` calls to [`Self::next_u64`] in O(1) time.
    #[inline]
    pub const fn jump(&self, steps: u64) -> Self {
        Self {
            state: self
                .state
                .wrapping_add(steps.wrapping_mul(0x9e37_79b9_7f4a_7c15)),
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform `f64` strictly in `(0.0, 1.0)`.
    #[inline]
    pub fn next_f64_open(&mut self) -> f64 {
        // 53 bits of precision in [1, 2^53) / 2^53
        let bits = (self.next_u64() >> 11) | 1;
        (bits as f64) / ((1u64 << 53) as f64)
    }

    /// Standard normal `N(0, 1)` sample via deterministic Box-Muller transform.
    pub fn next_standard_normal(&mut self) -> f64 {
        let u1 = self.next_f64_open().max(1e-15);
        let u2 = self.next_f64_open();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// Build the canonical 57-tensor L24..35 uniform subspace list (`0` routed expert tensors).
///
/// Follows the Zen 7 3:1 GDN / Full-Attention hybrid layout across layers 24..=35:
/// - 9 GDN layers (`layer % 4 != 3`: 24,25,26, 28,29,30, 32,33,34) × 4 tensors = 36 tensors
/// - 3 Full-Attention layers (`layer % 4 == 3`: 27, 31, 35) × 7 tensors = 21 tensors
/// - Total = 57 uniform tensors, 0 routed expert tensors.
pub fn uniform_subspace_l24_35_tensors() -> Vec<String> {
    let mut tensors = Vec::with_capacity(UNIFORM_SUBSPACE_TENSOR_COUNT);
    for layer in UNIFORM_SUBSPACE_LAYER_START..=UNIFORM_SUBSPACE_LAYER_END {
        if layer % 4 == 3 {
            tensors.push(format!("model.layers.{layer}.self_attn.q_proj.weight"));
            tensors.push(format!("model.layers.{layer}.self_attn.k_proj.weight"));
            tensors.push(format!("model.layers.{layer}.self_attn.v_proj.weight"));
            tensors.push(format!("model.layers.{layer}.self_attn.o_proj.weight"));
        } else {
            tensors.push(format!("model.layers.{layer}.linear_attn.out_proj.weight"));
        }
        tensors.push(format!(
            "model.layers.{layer}.mlp.shared_expert.gate_proj.weight"
        ));
        tensors.push(format!(
            "model.layers.{layer}.mlp.shared_expert.up_proj.weight"
        ));
        tensors.push(format!(
            "model.layers.{layer}.mlp.shared_expert.down_proj.weight"
        ));
    }
    debug_assert_eq!(tensors.len(), UNIFORM_SUBSPACE_TENSOR_COUNT);
    debug_assert!(tensors.iter().all(|t| !is_routed_expert_tensor(t)));
    tensors
}

/// Compute canonical SHA-256 over the sorted 57-tensor L24..35 uniform subspace.
pub fn uniform_subspace_sha256(tensors: &[String]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"hanzo:evo:uniform-subspace:l24-35:v1\0");
    for name in tensors {
        hasher.update((name.len() as u32).to_be_bytes());
        hasher.update(name.as_bytes());
    }
    hex_encode(&hasher.finalize())
}

/// Hierarchical scope tier for evolutionary deltas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum ScopeKind {
    Global,
    Project,
    User,
}

impl ScopeKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Global => "global",
            Self::Project => "project",
            Self::User => "user",
        }
    }
}

impl fmt::Display for ScopeKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Subspace anchor metadata embedded in `scope.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UniformSubspaceAnchor {
    pub name: String,
    pub layer_start: usize,
    pub layer_end: usize,
    pub tensor_count: usize,
    pub routed_expert_diffs: usize,
    pub subspace_sha256: String,
    pub tensors: Vec<String>,
}

/// Hanzo Mainnet PoUI settlement anchor metadata embedded in `scope.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SettlementAnchor {
    pub network: String,
    pub chain_id: u64,
    pub poui_settlement_contract: String,
    pub work_class: String,
}

/// Persisted `scope.json` manifest created by `hanzo-evo init`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScopeManifest {
    pub schema_version: String,
    pub scope: ScopeKind,
    pub id: String,
    pub created_at_utc: String,
    pub subspace: UniformSubspaceAnchor,
    pub settlement: SettlementAnchor,
    pub manifest_sha256: String,
}

impl ScopeManifest {
    /// Construct a sealed scope manifest for `(scope, id)`.
    pub fn build(scope: ScopeKind, id: impl Into<String>) -> Result<Self> {
        let id = id.into();
        let trimmed = id.trim();
        if trimmed.is_empty()
            || trimmed.len() > 128
            || !trimmed
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
        {
            bail!("scope id must be 1..=128 ASCII chars of [A-Za-z0-9._-], got '{id}'");
        }
        let tensors = uniform_subspace_l24_35_tensors();
        let subspace_sha256 = uniform_subspace_sha256(&tensors);
        let created_at_utc = Utc::now().to_rfc3339();

        let mut hasher = Sha256::new();
        hasher.update(b"hanzo:evo:scope-manifest:v1\0");
        hasher.update(scope.as_str().as_bytes());
        hasher.update(b"\0");
        hasher.update(trimmed.as_bytes());
        hasher.update(b"\0");
        hasher.update(subspace_sha256.as_bytes());
        hasher.update(b"\0");
        hasher.update(HANZO_MAINNET_CHAIN_ID.to_be_bytes());
        hasher.update(POUI_SETTLEMENT_CONTRACT.as_bytes());
        let manifest_sha256 = hex_encode(&hasher.finalize());

        Ok(Self {
            schema_version: SCOPE_MANIFEST_SCHEMA_VERSION.to_string(),
            scope,
            id: trimmed.to_string(),
            created_at_utc,
            subspace: UniformSubspaceAnchor {
                name: "zen7-l24-35-uniform-57".to_string(),
                layer_start: UNIFORM_SUBSPACE_LAYER_START,
                layer_end: UNIFORM_SUBSPACE_LAYER_END,
                tensor_count: tensors.len(),
                routed_expert_diffs: 0,
                subspace_sha256,
                tensors,
            },
            settlement: SettlementAnchor {
                network: "hanzo-mainnet".to_string(),
                chain_id: HANZO_MAINNET_CHAIN_ID,
                poui_settlement_contract: POUI_SETTLEMENT_CONTRACT.to_string(),
                work_class: crate::rsi::poui::PouiWorkClass::NullspaceDeltaStep
                    .as_str()
                    .to_string(),
            },
            manifest_sha256,
        })
    }
}

/// Output summary returned by [`init_scope`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InitScopeResult {
    pub scope_json_path: String,
    pub manifest: ScopeManifest,
}

/// Initialize a scope directory and atomically write `scope.json`.
pub fn init_scope(scope: ScopeKind, id: &str, dir: Option<&Path>) -> Result<InitScopeResult> {
    let manifest = ScopeManifest::build(scope, id)?;
    let target_dir: PathBuf = match dir {
        Some(d) => d.to_path_buf(),
        None => std::env::current_dir()?,
    };
    let scope_path = target_dir.join("scope.json");
    let json_bytes = serde_json::to_vec_pretty(&manifest)?;
    write_bytes_atomic(&scope_path, &json_bytes)?;
    Ok(InitScopeResult {
        scope_json_path: scope_path.display().to_string(),
        manifest,
    })
}
