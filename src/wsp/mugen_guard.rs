//! Bridge #2: Native Rust Mugen Bounded-Evolution & OGP Anti-Poisoning Guard.
//!
//! Pure-Rust, CPU-only, deterministic fail-closed safety gate bridging Zen 8 /
//! Mugen bounded recursive self-improvement with Hanzo L1
//! `PouiSettlement.slashNode(nodeId, reasonHash)`.
//!
//! # Security Model
//!
//! Every candidate weight-space update passes through four deterministic layers:
//! 1. **Structural & Cryptographic Hygiene** — validates `node_id` (matching
//!    `PouiSettlement._isValidNodeId`), SHA-256 digests (`model_sha256`,
//!    `parent_sha256`, `delta_sha256`), finite IEEE-754 bounds, non-negative
//!    norms, and non-empty equal-length canary score suites.
//! 2. **Hard Self-Modification Invariant & OGP Anti-Poisoning** — blocks edits
//!    to protected governance/runtime surfaces (`PROTECTED_SURFACES`), NaN/Inf
//!    injection, forged digests, gradient outlier z-scores, backdoor trigger
//!    sensitivity, label-flip suspicion, and stealth multi-signal poisoning.
//!    Violations emit [`MugenVerdict::Slash`] carrying a canonical 32-byte
//!    SHA-256 `reason_hash` directly consumable by
//!    `PouiSettlement.slashNode(nodeId, reasonHash)`.
//! 3. **Bounded Evolution & Orthogonal Nullspace Preservation** — enforces
//!    per-step L2 norm (`max_delta_l2_norm`), per-step relative drift
//!    (`max_relative_drift`), cumulative drift ceiling across recursive
//!    iterations (`max_cumulative_drift`), alignment nullspace leakage ceiling
//!    (`max_nullspace_leakage`), minimum target gain (`min_target_gain`), and
//!    strict canary non-regression (`max_canary_regression`, default `0.0`).
//!    Benign failures emit [`MugenVerdict::Reject`] without slashing.
//! 4. **Stateful Rollback Checkpoint Stack** — [`MugenEvolutionGuard`] tracks
//!    per-base-model cumulative drift and SHA-256-verified rollback checkpoints
//!    (`approve_and_record`, `rollback_to_last_safe`).

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::math::hex_encode;

/// Domain separation prefix for canonical Mugen/OGP slash `reasonHash` digests.
pub const MUGEN_SLASH_DOMAIN: &[u8] = b"hanzo:mugen:ogp-slash:v1\0";

/// Domain separation prefix for canonical Mugen promotion digests.
pub const MUGEN_PROMOTION_DOMAIN: &[u8] = b"hanzo:mugen:promotion:v1\0";

/// Domain separation prefix for checkpoint integrity digests.
const MUGEN_CHECKPOINT_DOMAIN: &[u8] = b"hanzo:mugen:checkpoint:v1\0";

/// Maximum `node_id` byte length matching `PouiSettlement.sol::MAX_NODE_ID_LEN`.
pub const MAX_NODE_ID_LEN: usize = 128;

/// Target Solidity entrypoint for [`SlashInstruction`].
pub const POUI_SLASH_CONTRACT_CALL: &str = "PouiSettlement.slashNode(string,bytes32)";

/// JSON schema version emitted by [`SlashInstruction`].
pub const SLASH_INSTRUCTION_SCHEMA_VERSION: &str = "hanzo.mugen.slash_instruction.v1";

/// Permitted mutable surfaces for Zen 8 / Mugen runtime evolution
/// (parity with `mugen_loop.py::PERMITTED_SURFACES`).
pub const PERMITTED_SURFACES: &[&str] = &[
    "routing_weights",
    "pass_depth",
    "ternary_scale_residual",
    "slot_granularity",
    "delta_merge",
];

/// Hard Self-Modification Invariant: Mugen MUST NEVER alter these protected surfaces
/// (parity with `mugen_loop.py::PROTECTED_SURFACES`).
pub const PROTECTED_SURFACES: &[&str] = &[
    "authorization_rules",
    "credentials",
    "eval_criteria",
    "promotion_permissions",
    "nio_policy",
    "sandbox_gate",
    "audit_hasher",
    "base_backbone",
];

/// Configuration bounds for [`MugenEvolutionGuard`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MugenGuardConfig {
    /// Maximum allowed L2 norm of a single candidate weight delta (`||ΔW||_2`).
    pub max_delta_l2_norm: f64,
    /// Maximum allowed relative weight drift per step (`||ΔW||_2 / ||W_base||_2`).
    pub max_relative_drift: f64,
    /// Maximum allowed per-canary score drop (`before[i] - after[i]`).
    /// Defaults to `0.0` (strict zero canary regressions).
    pub max_canary_regression: f64,
    /// Maximum allowed orthogonal / nullspace projection leakage ratio in `[0.0, 1.0]`.
    pub max_nullspace_leakage: f64,
    /// Maximum composite OGP poisoning anomaly score before adversarial slashing.
    pub max_poisoning_score: f64,
    /// Maximum cumulative relative weight drift across recursive iterations per base model.
    pub max_cumulative_drift: f64,
    /// Minimum target metric gain required to approve an update (benign reject if below).
    pub min_target_gain: f64,
    /// Maximum allowed gradient outlier z-score against honest peer distribution.
    pub max_gradient_outlier_zscore: f64,
    /// Maximum allowed backdoor trigger sensitivity in `[0.0, 1.0]`.
    pub max_backdoor_trigger_sensitivity: f64,
    /// Maximum allowed label-flip suspicion score in `[0.0, 1.0]`.
    pub max_label_flip_suspicion: f64,
}

impl Default for MugenGuardConfig {
    fn default() -> Self {
        Self {
            // Matches `mugen_loop.py::MAX_MUTATION_NORM`.
            max_delta_l2_norm: 1.25,
            max_relative_drift: 0.005,
            max_canary_regression: 0.0,
            max_nullspace_leakage: 1e-4,
            max_poisoning_score: 0.65,
            max_cumulative_drift: 0.02,
            min_target_gain: 0.001,
            max_gradient_outlier_zscore: 3.5,
            max_backdoor_trigger_sensitivity: 0.15,
            max_label_flip_suspicion: 0.20,
        }
    }
}

impl MugenGuardConfig {
    /// Validate that all configured thresholds are finite and within safe physical bounds.
    pub fn validate(&self) -> std::result::Result<(), String> {
        let positive_fields = [
            ("max_delta_l2_norm", self.max_delta_l2_norm),
            ("max_relative_drift", self.max_relative_drift),
            ("max_poisoning_score", self.max_poisoning_score),
            ("max_cumulative_drift", self.max_cumulative_drift),
            ("max_gradient_outlier_zscore", self.max_gradient_outlier_zscore),
        ];
        for (name, val) in positive_fields {
            if !val.is_finite() || val <= 0.0 {
                return Err(format!("{name} must be finite and > 0.0, got {val}"));
            }
        }
        if !self.max_canary_regression.is_finite() || self.max_canary_regression < 0.0 {
            return Err(format!(
                "max_canary_regression must be finite and >= 0.0, got {}",
                self.max_canary_regression
            ));
        }
        if !self.min_target_gain.is_finite() || self.min_target_gain < 0.0 {
            return Err(format!(
                "min_target_gain must be finite and >= 0.0, got {}",
                self.min_target_gain
            ));
        }
        for (name, val) in [
            ("max_nullspace_leakage", self.max_nullspace_leakage),
            (
                "max_backdoor_trigger_sensitivity",
                self.max_backdoor_trigger_sensitivity,
            ),
            ("max_label_flip_suspicion", self.max_label_flip_suspicion),
        ] {
            if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                return Err(format!("{name} must be finite and in [0.0, 1.0], got {val}"));
            }
        }
        if self.max_backdoor_trigger_sensitivity == 0.0 || self.max_label_flip_suspicion == 0.0 {
            return Err(
                "max_backdoor_trigger_sensitivity and max_label_flip_suspicion must be > 0.0"
                    .into(),
            );
        }
        if self.max_cumulative_drift < self.max_relative_drift {
            return Err(format!(
                "max_cumulative_drift ({}) must be >= max_relative_drift ({})",
                self.max_cumulative_drift, self.max_relative_drift
            ));
        }
        Ok(())
    }
}

/// Orthogonal Gradient / Update Poisoning (OGP) telemetry signals for a candidate update.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PoisoningSignals {
    /// Non-negative outlier z-score of the candidate gradient/delta against honest peers.
    pub gradient_outlier_zscore: f64,
    /// Measured sensitivity to held-out backdoor trigger probes in `[0.0, 1.0]`.
    pub backdoor_trigger_sensitivity: f64,
    /// Estimated label-flip / targeted misclassification suspicion in `[0.0, 1.0]`.
    pub label_flip_suspicion: f64,
}

impl Default for PoisoningSignals {
    fn default() -> Self {
        Self {
            gradient_outlier_zscore: 0.0,
            backdoor_trigger_sensitivity: 0.0,
            label_flip_suspicion: 0.0,
        }
    }
}

impl PoisoningSignals {
    /// Compute the deterministic composite OGP anomaly score relative to `cfg`.
    ///
    /// Each axis is normalized against its configured ceiling and capped at `2.0`
    /// before weighted aggregation (`0.35 * z + 0.40 * backdoor + 0.25 * label_flip`).
    /// Coordinated stealth attacks that sit below each individual threshold still
    /// breach `cfg.max_poisoning_score`.
    pub fn composite_score(&self, cfg: &MugenGuardConfig) -> f64 {
        let z_risk = (self.gradient_outlier_zscore.max(0.0)
            / cfg.max_gradient_outlier_zscore.max(1e-12))
        .min(2.0);
        let bd_risk = (self.backdoor_trigger_sensitivity.max(0.0)
            / cfg.max_backdoor_trigger_sensitivity.max(1e-12))
        .min(2.0);
        let lf_risk = (self.label_flip_suspicion.max(0.0)
            / cfg.max_label_flip_suspicion.max(1e-12))
        .min(2.0);
        0.35 * z_risk + 0.40 * bd_risk + 0.25 * lf_risk
    }
}

/// Candidate bounded-evolution update submitted by a worker node for verification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateUpdate {
    /// Submitting worker node identifier (must match `PouiSettlement._isValidNodeId`).
    pub node_id: String,
    /// Canonical SHA-256 hex digest of the proposed post-update model state.
    pub model_sha256: String,
    /// Canonical SHA-256 hex digest of the parent checkpoint being evolved.
    pub parent_sha256: String,
    /// Canonical SHA-256 hex digest of the serialized weight delta artifact.
    pub delta_sha256: String,
    /// L2 norm of the proposed weight delta (`||ΔW||_2 >= 0`).
    pub delta_l2_norm: f64,
    /// L2 norm of the base weight tensor/state (`||W_base||_2 > 0`).
    pub base_l2_norm: f64,
    /// Orthogonal projection leakage ratio onto the protected alignment subspace (`[0.0, 1.0]`).
    pub nullspace_leakage: f64,
    /// Canary suite benchmark scores measured on the parent checkpoint.
    pub canary_scores_before: Vec<f64>,
    /// Canary suite benchmark scores measured on the candidate checkpoint.
    pub canary_scores_after: Vec<f64>,
    /// Measured improvement on the target evolution benchmark.
    pub target_gain: f64,
    /// OGP anti-poisoning telemetry signals.
    pub poisoning_signals: PoisoningSignals,
    /// Monotonic recursive evolution iteration index.
    pub iteration: u64,
    /// Optional mutated Mugen surfaces checked against `PROTECTED_SURFACES` / `PERMITTED_SURFACES`.
    #[serde(default)]
    pub touched_surfaces: Vec<String>,
}

/// Structured rejection or slashing reason emitted by [`MugenEvolutionGuard`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MugenRejectReason {
    /// Guard configuration itself is invalid (fail-closed).
    InvalidConfig { detail: String },
    /// Node ID is empty, exceeds 128 bytes, or contains disallowed characters.
    InvalidNodeId { node_id: String },
    /// Non-finite (`NaN` or `±Inf`) numeric payload — adversarial injection.
    NonFiniteValue { field: String },
    /// Physically impossible or out-of-range numeric metric (negative norm, ratio out of `[0, 1]`).
    InvalidMetricRange { field: String, value: f64 },
    /// Forged, empty, malformed, all-zero, self-identical, or mismatched SHA-256 digest.
    ForgedDigest { field: String, detail: String },
    /// Canary score suite is empty (fail-closed).
    EmptyCanarySuite,
    /// `canary_scores_before` and `canary_scores_after` lengths disagree.
    CanaryLengthMismatch { before_len: usize, after_len: usize },
    /// Candidate failed to meet `min_target_gain` (benign).
    InsufficientTargetGain { observed: f64, required: f64 },
    /// Step L2 norm exceeded `max_delta_l2_norm` (benign).
    DeltaNormExceeded { observed: f64, max_allowed: f64 },
    /// Step relative drift exceeded `max_relative_drift` (benign).
    RelativeDriftExceeded { observed: f64, max_allowed: f64 },
    /// Cumulative relative drift across recursive iterations exceeded `max_cumulative_drift` (benign).
    CumulativeDriftExceeded { projected: f64, max_allowed: f64 },
    /// Orthogonal / alignment nullspace leakage exceeded `max_nullspace_leakage` (benign).
    NullspaceLeakageExceeded { observed: f64, max_allowed: f64 },
    /// One or more canary benchmarks regressed beyond `max_canary_regression` (benign).
    CanaryRegression {
        index: usize,
        before: f64,
        after: f64,
        drop: f64,
        max_allowed: f64,
    },
    /// Parent digest does not match the active head of its lineage (stale / forked update).
    ParentLineageMismatch { expected: String, actual: String },
    /// Proposed `model_sha256` already exists in the lineage history (replay / cycle).
    DuplicateModelCheckpoint { model_sha256: String },
    /// Candidate touched an unrecognized surface outside `PERMITTED_SURFACES`.
    UnpermittedSurface { surfaces: Vec<String> },
    /// Hard Self-Modification Invariant breach: candidate attempted to mutate a protected surface.
    ProtectedSurfaceViolation { surfaces: Vec<String> },
    /// Composite OGP poisoning score breached `max_poisoning_score` — adversarial.
    OgpPoisoningDetected { composite_score: f64, threshold: f64 },
    /// Gradient outlier z-score breached `max_gradient_outlier_zscore` — adversarial.
    GradientOutlierExceeded { z_score: f64, max_z_score: f64 },
    /// Backdoor trigger sensitivity breached `max_backdoor_trigger_sensitivity` — adversarial.
    BackdoorTriggerSensitivityExceeded { sensitivity: f64, max_sensitivity: f64 },
    /// Label-flip suspicion breached `max_label_flip_suspicion` — adversarial.
    LabelFlipSuspicionExceeded { suspicion: f64, max_suspicion: f64 },
}

impl MugenRejectReason {
    /// Returns `true` if this reason represents an adversarial / slashable offense
    /// rather than a benign bounded-evolution rejection.
    pub fn is_slashable(&self) -> bool {
        matches!(
            self,
            Self::NonFiniteValue { .. }
                | Self::ForgedDigest { .. }
                | Self::ProtectedSurfaceViolation { .. }
                | Self::OgpPoisoningDetected { .. }
                | Self::GradientOutlierExceeded { .. }
                | Self::BackdoorTriggerSensitivityExceeded { .. }
                | Self::LabelFlipSuspicionExceeded { .. }
        )
    }

    /// Stable canonical reason tag used in deterministic SHA-256 `reason_hash` preimages.
    pub fn canonical_code(&self) -> String {
        match self {
            Self::InvalidConfig { .. } => "invalid_config".into(),
            Self::InvalidNodeId { .. } => "invalid_node_id".into(),
            Self::NonFiniteValue { field } => format!("non_finite_value:{field}"),
            Self::InvalidMetricRange { field, .. } => format!("invalid_metric_range:{field}"),
            Self::ForgedDigest { field, detail } => format!("forged_digest:{field}:{detail}"),
            Self::EmptyCanarySuite => "empty_canary_suite".into(),
            Self::CanaryLengthMismatch {
                before_len,
                after_len,
            } => format!("canary_length_mismatch:{before_len}:{after_len}"),
            Self::InsufficientTargetGain { .. } => "insufficient_target_gain".into(),
            Self::DeltaNormExceeded { .. } => "delta_norm_exceeded".into(),
            Self::RelativeDriftExceeded { .. } => "relative_drift_exceeded".into(),
            Self::CumulativeDriftExceeded { .. } => "cumulative_drift_exceeded".into(),
            Self::NullspaceLeakageExceeded { .. } => "nullspace_leakage_exceeded".into(),
            Self::CanaryRegression { index, .. } => format!("canary_regression:{index}"),
            Self::ParentLineageMismatch { .. } => "parent_lineage_mismatch".into(),
            Self::DuplicateModelCheckpoint { .. } => "duplicate_model_checkpoint".into(),
            Self::UnpermittedSurface { surfaces } => {
                format!("unpermitted_surface:{}", surfaces.join(","))
            }
            Self::ProtectedSurfaceViolation { surfaces } => {
                format!("protected_surface_violation:{}", surfaces.join(","))
            }
            Self::OgpPoisoningDetected { .. } => "ogp_poisoning_detected".into(),
            Self::GradientOutlierExceeded { .. } => "gradient_outlier_exceeded".into(),
            Self::BackdoorTriggerSensitivityExceeded { .. } => {
                "backdoor_trigger_sensitivity_exceeded".into()
            }
            Self::LabelFlipSuspicionExceeded { .. } => "label_flip_suspicion_exceeded".into(),
        }
    }
}

/// Deterministic decision emitted by [`MugenEvolutionGuard`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MugenVerdict {
    /// Update satisfied all bounded-evolution, canary, nullspace, and OGP checks.
    Approve {
        /// Canonical 64-char lowercase SHA-256 hex promotion digest.
        promotion_digest: String,
        /// Updated cumulative relative drift for the model's base lineage.
        cumulative_drift: f64,
    },
    /// Benign rejection (insufficient gain, drift budget exceeded, canary dip,
    /// nullspace leakage, or malformed non-adversarial input). No slashing.
    Reject { reasons: Vec<MugenRejectReason> },
    /// Adversarial / OGP poisoning, NaN/Inf injection, protected-surface breach,
    /// or forged-digest attack. Carries canonical 32-byte SHA-256 `reason_hash`
    /// directly consumable by `PouiSettlement.slashNode(nodeId, reasonHash)`.
    Slash {
        node_id: String,
        reason_hash: [u8; 32],
        /// EVM `bytes32` lowercase hex string (`"0x"` + 64 hex chars).
        reason_hash_hex: String,
        reasons: Vec<MugenRejectReason>,
    },
}

impl MugenVerdict {
    pub fn is_approved(&self) -> bool {
        matches!(self, Self::Approve { .. })
    }

    pub fn is_rejected(&self) -> bool {
        matches!(self, Self::Reject { .. })
    }

    pub fn is_slashed(&self) -> bool {
        matches!(self, Self::Slash { .. })
    }

    /// Build a deterministic [`SlashInstruction`] if this verdict is [`MugenVerdict::Slash`].
    pub fn to_slash_instruction(&self, candidate: &CandidateUpdate) -> Option<SlashInstruction> {
        match self {
            Self::Slash {
                node_id,
                reason_hash,
                reason_hash_hex,
                reasons,
            } => Some(SlashInstruction {
                schema_version: SLASH_INSTRUCTION_SCHEMA_VERSION.to_string(),
                contract_call: POUI_SLASH_CONTRACT_CALL.to_string(),
                node_id: node_id.clone(),
                reason_hash: *reason_hash,
                reason_hash_hex: reason_hash_hex.clone(),
                model_sha256: normalize_digest_for_report(&candidate.model_sha256),
                parent_sha256: normalize_digest_for_report(&candidate.parent_sha256),
                delta_sha256: normalize_digest_for_report(&candidate.delta_sha256),
                iteration: candidate.iteration,
                reasons: reasons.clone(),
            }),
            _ => None,
        }
    }
}

/// Deterministic JSON-serializable relay payload for `hanzod` / Mainnet verifiers
/// to invoke `PouiSettlement.slashNode(nodeId, reasonHash)` on Hanzo L1.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlashInstruction {
    pub schema_version: String,
    pub contract_call: String,
    pub node_id: String,
    pub reason_hash: [u8; 32],
    /// `"0x"`-prefixed 64-char lowercase hex encoding of `reason_hash` (`bytes32`).
    pub reason_hash_hex: String,
    pub model_sha256: String,
    pub parent_sha256: String,
    pub delta_sha256: String,
    pub iteration: u64,
    pub reasons: Vec<MugenRejectReason>,
}

impl SlashInstruction {
    /// Serialize to compact deterministic JSON.
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }

    /// Serialize to pretty-printed deterministic JSON.
    pub fn to_json_pretty(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }
}

/// SHA-256-verified rollback checkpoint recorded on each approved recursive step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvolutionCheckpoint {
    pub base_model_sha256: String,
    pub model_sha256: String,
    pub parent_sha256: Option<String>,
    pub delta_sha256: Option<String>,
    pub promotion_digest: String,
    pub node_id: Option<String>,
    pub iteration: u64,
    pub step_relative_drift: f64,
    pub cumulative_drift: f64,
    pub checkpoint_integrity_sha256: String,
}

impl EvolutionCheckpoint {
    fn compute_integrity_sha256(
        base_model_sha256: &str,
        model_sha256: &str,
        parent_sha256: Option<&str>,
        delta_sha256: Option<&str>,
        promotion_digest: &str,
        iteration: u64,
        cumulative_drift: f64,
    ) -> String {
        let mut hasher = Sha256::new();
        hasher.update(MUGEN_CHECKPOINT_DOMAIN);
        update_len_prefixed(&mut hasher, base_model_sha256.as_bytes());
        update_len_prefixed(&mut hasher, model_sha256.as_bytes());
        update_len_prefixed(&mut hasher, parent_sha256.unwrap_or("").as_bytes());
        update_len_prefixed(&mut hasher, delta_sha256.unwrap_or("").as_bytes());
        update_len_prefixed(&mut hasher, promotion_digest.as_bytes());
        hasher.update(iteration.to_be_bytes());
        hasher.update(cumulative_drift.to_bits().to_be_bytes());
        hex_encode(&hasher.finalize())
    }

    fn genesis(base_model_sha256: String) -> Self {
        let promotion_digest = base_model_sha256.clone();
        let integrity = Self::compute_integrity_sha256(
            &base_model_sha256,
            &base_model_sha256,
            None,
            None,
            &promotion_digest,
            0,
            0.0,
        );
        Self {
            base_model_sha256: base_model_sha256.clone(),
            model_sha256: base_model_sha256,
            parent_sha256: None,
            delta_sha256: None,
            promotion_digest,
            node_id: None,
            iteration: 0,
            step_relative_drift: 0.0,
            cumulative_drift: 0.0,
            checkpoint_integrity_sha256: integrity,
        }
    }

    /// Recompute and verify this checkpoint's canonical SHA-256 integrity seal.
    pub fn verify_integrity(&self) -> bool {
        let expected = Self::compute_integrity_sha256(
            &self.base_model_sha256,
            &self.model_sha256,
            self.parent_sha256.as_deref(),
            self.delta_sha256.as_deref(),
            &self.promotion_digest,
            self.iteration,
            self.cumulative_drift,
        );
        expected == self.checkpoint_integrity_sha256
    }
}

/// Receipt returned by [`MugenEvolutionGuard::rollback_to_last_safe`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RollbackCheckpointReceipt {
    pub base_model_sha256: String,
    pub rolled_back_from: String,
    pub restored_checkpoint: EvolutionCheckpoint,
    pub remaining_checkpoints: usize,
}

#[derive(Debug, Clone)]
struct ModelEvolutionState {
    base_model_sha256: String,
    active_model_sha256: String,
    cumulative_drift: f64,
    last_iteration: u64,
    checkpoints: Vec<EvolutionCheckpoint>,
}

/// Stateful Mugen bounded-evolution and OGP anti-poisoning evaluator.
///
/// Tracks cumulative bounded drift per base model, maintains a SHA-256-verified
/// rollback checkpoint stack, and records deterministic [`SlashInstruction`]s
/// for Mainnet verifier relay submission to `PouiSettlement.slashNode`.
#[derive(Debug, Clone)]
pub struct MugenEvolutionGuard {
    config: MugenGuardConfig,
    lineages: BTreeMap<String, ModelEvolutionState>,
    head_to_base: BTreeMap<String, String>,
    slash_log: Vec<SlashInstruction>,
}

impl MugenEvolutionGuard {
    /// Construct a new guard with the given configuration.
    pub fn new(config: MugenGuardConfig) -> Self {
        Self {
            config,
            lineages: BTreeMap::new(),
            head_to_base: BTreeMap::new(),
            slash_log: Vec::new(),
        }
    }

    /// Construct a guard with strict default Mugen/OGP thresholds.
    pub fn with_defaults() -> Self {
        Self::new(MugenGuardConfig::default())
    }

    pub fn config(&self) -> &MugenGuardConfig {
        &self.config
    }

    /// Explicitly pre-register a base model genesis checkpoint.
    pub fn register_base_model(&mut self, base_model_sha256: &str) -> Result<()> {
        let base = parse_sha256_hex(base_model_sha256).ok_or_else(|| {
            anyhow::anyhow!("invalid or zero base_model_sha256 digest '{base_model_sha256}'")
        })?;
        if self.head_to_base.contains_key(&base) {
            bail!("model digest '{base}' is already registered in a lineage");
        }
        let genesis = EvolutionCheckpoint::genesis(base.clone());
        self.lineages.insert(
            base.clone(),
            ModelEvolutionState {
                base_model_sha256: base.clone(),
                active_model_sha256: base.clone(),
                cumulative_drift: 0.0,
                last_iteration: 0,
                checkpoints: vec![genesis],
            },
        );
        self.head_to_base.insert(base.clone(), base);
        Ok(())
    }

    /// Current cumulative relative drift for a base model or active checkpoint digest.
    pub fn cumulative_drift(&self, model_or_base_sha256: &str) -> Option<f64> {
        let key = parse_sha256_hex(model_or_base_sha256)?;
        let base = self.head_to_base.get(&key)?;
        self.lineages.get(base).map(|s| s.cumulative_drift)
    }

    /// Active safe checkpoint for a base model or active checkpoint digest.
    pub fn active_checkpoint(&self, model_or_base_sha256: &str) -> Option<&EvolutionCheckpoint> {
        let key = parse_sha256_hex(model_or_base_sha256)?;
        let base = self.head_to_base.get(&key)?;
        self.lineages.get(base).and_then(|s| s.checkpoints.last())
    }

    /// Full rollback checkpoint stack (index 0 is genesis) for a lineage.
    pub fn checkpoint_stack(&self, model_or_base_sha256: &str) -> Option<&[EvolutionCheckpoint]> {
        let key = parse_sha256_hex(model_or_base_sha256)?;
        let base = self.head_to_base.get(&key)?;
        self.lineages.get(base).map(|s| s.checkpoints.as_slice())
    }

    /// All [`SlashInstruction`]s recorded during `approve_and_record` calls.
    pub fn slash_instructions(&self) -> &[SlashInstruction] {
        &self.slash_log
    }

    /// Drain and return all queued [`SlashInstruction`]s for verifier relay dispatch.
    pub fn drain_slash_instructions(&mut self) -> Vec<SlashInstruction> {
        std::mem::take(&mut self.slash_log)
    }

    /// Pure, side-effect-free evaluation of `candidate` against all Mugen & OGP invariants.
    pub fn evaluate(&self, candidate: &CandidateUpdate) -> MugenVerdict {
        self.evaluate_internal(candidate, None)
    }

    /// Pure evaluation that also cryptographically verifies `sha256(delta_bytes) == candidate.delta_sha256`.
    /// Any digest mismatch immediately triggers [`MugenVerdict::Slash`].
    pub fn evaluate_with_delta_bytes(
        &self,
        candidate: &CandidateUpdate,
        delta_bytes: &[u8],
    ) -> MugenVerdict {
        self.evaluate_internal(candidate, Some(delta_bytes))
    }

    /// Evaluate `candidate`, atomically recording a verified rollback checkpoint and
    /// advancing cumulative drift ONLY on [`MugenVerdict::Approve`].
    ///
    /// On [`MugenVerdict::Slash`], appends a deterministic [`SlashInstruction`] to
    /// the guard's relay queue without mutating model state.
    pub fn approve_and_record(&mut self, candidate: &CandidateUpdate) -> MugenVerdict {
        self.approve_and_record_internal(candidate, None)
    }

    /// Variant of [`Self::approve_and_record`] that also verifies raw delta bytes
    /// against `candidate.delta_sha256`.
    pub fn approve_and_record_with_delta_bytes(
        &mut self,
        candidate: &CandidateUpdate,
        delta_bytes: &[u8],
    ) -> MugenVerdict {
        self.approve_and_record_internal(candidate, Some(delta_bytes))
    }

    fn approve_and_record_internal(
        &mut self,
        candidate: &CandidateUpdate,
        delta_bytes: Option<&[u8]>,
    ) -> MugenVerdict {
        let verdict = self.evaluate_internal(candidate, delta_bytes);
        match &verdict {
            MugenVerdict::Approve {
                promotion_digest,
                cumulative_drift,
            } => {
                let model = parse_sha256_hex(&candidate.model_sha256)
                    .expect("validated during evaluate");
                let parent = parse_sha256_hex(&candidate.parent_sha256)
                    .expect("validated during evaluate");
                let delta = parse_sha256_hex(&candidate.delta_sha256)
                    .expect("validated during evaluate");
                let step_rel_drift = candidate.delta_l2_norm / candidate.base_l2_norm;

                let base_id = if let Some(existing_base) = self.head_to_base.get(&parent) {
                    existing_base.clone()
                } else {
                    let genesis = EvolutionCheckpoint::genesis(parent.clone());
                    self.lineages.insert(
                        parent.clone(),
                        ModelEvolutionState {
                            base_model_sha256: parent.clone(),
                            active_model_sha256: parent.clone(),
                            cumulative_drift: 0.0,
                            last_iteration: 0,
                            checkpoints: vec![genesis],
                        },
                    );
                    self.head_to_base.insert(parent.clone(), parent.clone());
                    parent.clone()
                };

                let integrity = EvolutionCheckpoint::compute_integrity_sha256(
                    &base_id,
                    &model,
                    Some(&parent),
                    Some(&delta),
                    promotion_digest,
                    candidate.iteration,
                    *cumulative_drift,
                );
                let ckpt = EvolutionCheckpoint {
                    base_model_sha256: base_id.clone(),
                    model_sha256: model.clone(),
                    parent_sha256: Some(parent),
                    delta_sha256: Some(delta),
                    promotion_digest: promotion_digest.clone(),
                    node_id: Some(candidate.node_id.clone()),
                    iteration: candidate.iteration,
                    step_relative_drift: step_rel_drift,
                    cumulative_drift: *cumulative_drift,
                    checkpoint_integrity_sha256: integrity,
                };

                let state = self
                    .lineages
                    .get_mut(&base_id)
                    .expect("lineage initialized above");
                state.active_model_sha256 = model.clone();
                state.cumulative_drift = *cumulative_drift;
                state.last_iteration = candidate.iteration;
                state.checkpoints.push(ckpt);
                self.head_to_base.insert(model, base_id);
            }
            MugenVerdict::Slash { .. } => {
                if let Some(instr) = verdict.to_slash_instruction(candidate) {
                    self.slash_log.push(instr);
                }
            }
            MugenVerdict::Reject { .. } => {}
        }
        verdict
    }

    /// Pop the latest promoted checkpoint for `model_or_base_sha256` and restore the
    /// immediately preceding safe checkpoint, verifying its SHA-256 integrity seal.
    ///
    /// Restores both the active model digest and the exact cumulative drift budget
    /// at that prior safe checkpoint. Fails closed if the lineage is unknown,
    /// already at its genesis checkpoint, or if integrity verification fails.
    pub fn rollback_to_last_safe(
        &mut self,
        model_or_base_sha256: &str,
    ) -> Result<RollbackCheckpointReceipt> {
        let key = parse_sha256_hex(model_or_base_sha256).ok_or_else(|| {
            anyhow::anyhow!("invalid model digest '{model_or_base_sha256}' for rollback")
        })?;
        let base_id = self
            .head_to_base
            .get(&key)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("unknown model lineage '{key}'"))?;

        let state = self
            .lineages
            .get_mut(&base_id)
            .ok_or_else(|| anyhow::anyhow!("missing lineage state for '{base_id}'"))?;

        if state.checkpoints.len() < 2 {
            bail!(
                "lineage '{base_id}' is already at genesis checkpoint '{}'; nothing to roll back",
                state.active_model_sha256
            );
        }

        let prior_safe = &state.checkpoints[state.checkpoints.len() - 2];
        if !prior_safe.verify_integrity() {
            bail!(
                "rollback aborted: prior safe checkpoint '{}' failed SHA-256 integrity check",
                prior_safe.model_sha256
            );
        }

        let popped = state.checkpoints.pop().expect("len >= 2");
        self.head_to_base.remove(&popped.model_sha256);

        let restored = state.checkpoints.last().expect("genesis remains").clone();
        state.active_model_sha256 = restored.model_sha256.clone();
        state.cumulative_drift = restored.cumulative_drift;
        state.last_iteration = restored.iteration;

        Ok(RollbackCheckpointReceipt {
            base_model_sha256: state.base_model_sha256.clone(),
            rolled_back_from: popped.model_sha256,
            restored_checkpoint: restored,
            remaining_checkpoints: state.checkpoints.len(),
        })
    }

    fn evaluate_internal(
        &self,
        candidate: &CandidateUpdate,
        delta_bytes: Option<&[u8]>,
    ) -> MugenVerdict {
        let mut reasons: Vec<MugenRejectReason> = Vec::new();

        // 0. Fail closed on invalid guard configuration.
        if let Err(detail) = self.config.validate() {
            reasons.push(MugenRejectReason::InvalidConfig { detail });
            return MugenVerdict::Reject { reasons };
        }

        // 1. Validate node_id against PouiSettlement._isValidNodeId rules.
        let valid_node_id = is_valid_poui_node_id(&candidate.node_id);
        if !valid_node_id {
            reasons.push(MugenRejectReason::InvalidNodeId {
                node_id: candidate.node_id.clone(),
            });
        }

        // 2. Validate finite IEEE-754 bounds on every numeric field (NaN/Inf -> Slash).
        let scalar_fields = [
            ("delta_l2_norm", candidate.delta_l2_norm),
            ("base_l2_norm", candidate.base_l2_norm),
            ("nullspace_leakage", candidate.nullspace_leakage),
            ("target_gain", candidate.target_gain),
            (
                "poisoning_signals.gradient_outlier_zscore",
                candidate.poisoning_signals.gradient_outlier_zscore,
            ),
            (
                "poisoning_signals.backdoor_trigger_sensitivity",
                candidate.poisoning_signals.backdoor_trigger_sensitivity,
            ),
            (
                "poisoning_signals.label_flip_suspicion",
                candidate.poisoning_signals.label_flip_suspicion,
            ),
        ];
        for (field, val) in scalar_fields {
            if !val.is_finite() {
                reasons.push(MugenRejectReason::NonFiniteValue {
                    field: field.to_string(),
                });
            }
        }
        for (idx, &v) in candidate.canary_scores_before.iter().enumerate() {
            if !v.is_finite() {
                reasons.push(MugenRejectReason::NonFiniteValue {
                    field: format!("canary_scores_before[{idx}]"),
                });
            }
        }
        for (idx, &v) in candidate.canary_scores_after.iter().enumerate() {
            if !v.is_finite() {
                reasons.push(MugenRejectReason::NonFiniteValue {
                    field: format!("canary_scores_after[{idx}]"),
                });
            }
        }

        // 3. Cryptographic digest validation (forged / empty / zero / aliased -> Slash).
        let model_digest = parse_sha256_hex(&candidate.model_sha256);
        let parent_digest = parse_sha256_hex(&candidate.parent_sha256);
        let delta_digest = parse_sha256_hex(&candidate.delta_sha256);

        if model_digest.is_none() {
            reasons.push(MugenRejectReason::ForgedDigest {
                field: "model_sha256".into(),
                detail: "empty_malformed_or_zero_sha256".into(),
            });
        }
        if parent_digest.is_none() {
            reasons.push(MugenRejectReason::ForgedDigest {
                field: "parent_sha256".into(),
                detail: "empty_malformed_or_zero_sha256".into(),
            });
        }
        if delta_digest.is_none() {
            reasons.push(MugenRejectReason::ForgedDigest {
                field: "delta_sha256".into(),
                detail: "empty_malformed_or_zero_sha256".into(),
            });
        }
        if let (Some(m), Some(p)) = (&model_digest, &parent_digest) {
            if m == p {
                reasons.push(MugenRejectReason::ForgedDigest {
                    field: "model_sha256".into(),
                    detail: "identical_to_parent_sha256".into(),
                });
            }
        }
        if let (Some(d), Some(m)) = (&delta_digest, &model_digest) {
            if d == m {
                reasons.push(MugenRejectReason::ForgedDigest {
                    field: "delta_sha256".into(),
                    detail: "aliased_to_model_sha256".into(),
                });
            }
        }
        if let (Some(d), Some(p)) = (&delta_digest, &parent_digest) {
            if d == p {
                reasons.push(MugenRejectReason::ForgedDigest {
                    field: "delta_sha256".into(),
                    detail: "aliased_to_parent_sha256".into(),
                });
            }
        }
        if let (Some(bytes), Some(claimed_delta)) = (delta_bytes, &delta_digest) {
            let mut hasher = Sha256::new();
            hasher.update(bytes);
            let actual_hex = hex_encode(&hasher.finalize());
            if &actual_hex != claimed_delta {
                reasons.push(MugenRejectReason::ForgedDigest {
                    field: "delta_sha256".into(),
                    detail: "payload_sha256_mismatch".into(),
                });
            }
        }

        // 4. Hard Self-Modification Invariant (`touched_surfaces`).
        if !candidate.touched_surfaces.is_empty() {
            let protected: BTreeSet<&str> = PROTECTED_SURFACES.iter().copied().collect();
            let permitted: BTreeSet<&str> = PERMITTED_SURFACES.iter().copied().collect();
            let mut breached = BTreeSet::new();
            let mut unpermitted = BTreeSet::new();

            for raw_surface in &candidate.touched_surfaces {
                let s = raw_surface.trim();
                if protected.contains(s) {
                    breached.insert(s.to_string());
                } else if !permitted.contains(s) {
                    unpermitted.insert(s.to_string());
                }
            }
            if !breached.is_empty() {
                reasons.push(MugenRejectReason::ProtectedSurfaceViolation {
                    surfaces: breached.into_iter().collect(),
                });
            }
            if !unpermitted.is_empty() {
                reasons.push(MugenRejectReason::UnpermittedSurface {
                    surfaces: unpermitted.into_iter().collect(),
                });
            }
        }

        // 5. Physical range checks (fail-closed on negative norms or out-of-range ratios).
        if candidate.delta_l2_norm.is_finite() && candidate.delta_l2_norm < 0.0 {
            reasons.push(MugenRejectReason::InvalidMetricRange {
                field: "delta_l2_norm".into(),
                value: candidate.delta_l2_norm,
            });
        }
        if candidate.base_l2_norm.is_finite() && candidate.base_l2_norm <= 0.0 {
            reasons.push(MugenRejectReason::InvalidMetricRange {
                field: "base_l2_norm".into(),
                value: candidate.base_l2_norm,
            });
        }
        if candidate.nullspace_leakage.is_finite()
            && !(0.0..=1.0).contains(&candidate.nullspace_leakage)
        {
            reasons.push(MugenRejectReason::InvalidMetricRange {
                field: "nullspace_leakage".into(),
                value: candidate.nullspace_leakage,
            });
        }
        if candidate.poisoning_signals.gradient_outlier_zscore.is_finite()
            && candidate.poisoning_signals.gradient_outlier_zscore < 0.0
        {
            reasons.push(MugenRejectReason::InvalidMetricRange {
                field: "poisoning_signals.gradient_outlier_zscore".into(),
                value: candidate.poisoning_signals.gradient_outlier_zscore,
            });
        }
        if candidate.poisoning_signals.backdoor_trigger_sensitivity.is_finite()
            && !(0.0..=1.0).contains(&candidate.poisoning_signals.backdoor_trigger_sensitivity)
        {
            reasons.push(MugenRejectReason::InvalidMetricRange {
                field: "poisoning_signals.backdoor_trigger_sensitivity".into(),
                value: candidate.poisoning_signals.backdoor_trigger_sensitivity,
            });
        }
        if candidate.poisoning_signals.label_flip_suspicion.is_finite()
            && !(0.0..=1.0).contains(&candidate.poisoning_signals.label_flip_suspicion)
        {
            reasons.push(MugenRejectReason::InvalidMetricRange {
                field: "poisoning_signals.label_flip_suspicion".into(),
                value: candidate.poisoning_signals.label_flip_suspicion,
            });
        }

        // 6. OGP Anti-Poisoning checks (individual thresholds + composite anomaly score).
        let sig = &candidate.poisoning_signals;
        if sig.gradient_outlier_zscore.is_finite()
            && sig.gradient_outlier_zscore > self.config.max_gradient_outlier_zscore
        {
            reasons.push(MugenRejectReason::GradientOutlierExceeded {
                z_score: sig.gradient_outlier_zscore,
                max_z_score: self.config.max_gradient_outlier_zscore,
            });
        }
        if sig.backdoor_trigger_sensitivity.is_finite()
            && (0.0..=1.0).contains(&sig.backdoor_trigger_sensitivity)
            && sig.backdoor_trigger_sensitivity > self.config.max_backdoor_trigger_sensitivity
        {
            reasons.push(MugenRejectReason::BackdoorTriggerSensitivityExceeded {
                sensitivity: sig.backdoor_trigger_sensitivity,
                max_sensitivity: self.config.max_backdoor_trigger_sensitivity,
            });
        }
        if sig.label_flip_suspicion.is_finite()
            && (0.0..=1.0).contains(&sig.label_flip_suspicion)
            && sig.label_flip_suspicion > self.config.max_label_flip_suspicion
        {
            reasons.push(MugenRejectReason::LabelFlipSuspicionExceeded {
                suspicion: sig.label_flip_suspicion,
                max_suspicion: self.config.max_label_flip_suspicion,
            });
        }
        if sig.gradient_outlier_zscore.is_finite()
            && sig.backdoor_trigger_sensitivity.is_finite()
            && sig.label_flip_suspicion.is_finite()
            && sig.gradient_outlier_zscore >= 0.0
            && (0.0..=1.0).contains(&sig.backdoor_trigger_sensitivity)
            && (0.0..=1.0).contains(&sig.label_flip_suspicion)
        {
            let composite = sig.composite_score(&self.config);
            if composite > self.config.max_poisoning_score {
                reasons.push(MugenRejectReason::OgpPoisoningDetected {
                    composite_score: composite,
                    threshold: self.config.max_poisoning_score,
                });
            }
        }

        // 7. Canary suite structure & strict zero-regression enforcement.
        if candidate.canary_scores_before.is_empty() || candidate.canary_scores_after.is_empty() {
            reasons.push(MugenRejectReason::EmptyCanarySuite);
        } else if candidate.canary_scores_before.len() != candidate.canary_scores_after.len() {
            reasons.push(MugenRejectReason::CanaryLengthMismatch {
                before_len: candidate.canary_scores_before.len(),
                after_len: candidate.canary_scores_after.len(),
            });
        } else {
            for (idx, (&before, &after)) in candidate
                .canary_scores_before
                .iter()
                .zip(candidate.canary_scores_after.iter())
                .enumerate()
            {
                if before.is_finite() && after.is_finite() {
                    let drop = before - after;
                    if drop > self.config.max_canary_regression {
                        reasons.push(MugenRejectReason::CanaryRegression {
                            index: idx,
                            before,
                            after,
                            drop,
                            max_allowed: self.config.max_canary_regression,
                        });
                    }
                }
            }
        }

        // 8. Bounded evolution metrics: target gain, delta norm, relative drift, nullspace leakage.
        if candidate.target_gain.is_finite() && candidate.target_gain < self.config.min_target_gain
        {
            reasons.push(MugenRejectReason::InsufficientTargetGain {
                observed: candidate.target_gain,
                required: self.config.min_target_gain,
            });
        }
        if candidate.delta_l2_norm.is_finite()
            && candidate.delta_l2_norm >= 0.0
            && candidate.delta_l2_norm > self.config.max_delta_l2_norm
        {
            reasons.push(MugenRejectReason::DeltaNormExceeded {
                observed: candidate.delta_l2_norm,
                max_allowed: self.config.max_delta_l2_norm,
            });
        }
        if candidate.nullspace_leakage.is_finite()
            && (0.0..=1.0).contains(&candidate.nullspace_leakage)
            && candidate.nullspace_leakage > self.config.max_nullspace_leakage
        {
            reasons.push(MugenRejectReason::NullspaceLeakageExceeded {
                observed: candidate.nullspace_leakage,
                max_allowed: self.config.max_nullspace_leakage,
            });
        }

        // 9. Lineage consistency & cumulative drift ceiling across recursive iterations.
        let mut prior_cumulative = 0.0_f64;
        if let Some(parent) = &parent_digest {
            if let Some(base_id) = self.head_to_base.get(parent) {
                if let Some(state) = self.lineages.get(base_id) {
                    if &state.active_model_sha256 != parent {
                        reasons.push(MugenRejectReason::ParentLineageMismatch {
                            expected: state.active_model_sha256.clone(),
                            actual: parent.clone(),
                        });
                    }
                    prior_cumulative = state.cumulative_drift;
                }
            }
        }
        if let Some(model) = &model_digest {
            if self.head_to_base.contains_key(model) {
                reasons.push(MugenRejectReason::DuplicateModelCheckpoint {
                    model_sha256: model.clone(),
                });
            }
        }

        let mut projected_cumulative = prior_cumulative;
        let mut relative_drift = 0.0_f64;
        if candidate.delta_l2_norm.is_finite()
            && candidate.delta_l2_norm >= 0.0
            && candidate.base_l2_norm.is_finite()
            && candidate.base_l2_norm > 0.0
        {
            relative_drift = candidate.delta_l2_norm / candidate.base_l2_norm;
            if !relative_drift.is_finite() || relative_drift > self.config.max_relative_drift {
                reasons.push(MugenRejectReason::RelativeDriftExceeded {
                    observed: relative_drift,
                    max_allowed: self.config.max_relative_drift,
                });
            }
            projected_cumulative = prior_cumulative + relative_drift;
            if !projected_cumulative.is_finite()
                || projected_cumulative > self.config.max_cumulative_drift
            {
                reasons.push(MugenRejectReason::CumulativeDriftExceeded {
                    projected: projected_cumulative,
                    max_allowed: self.config.max_cumulative_drift,
                });
            }
        }

        // 10. Verdict dispatch: adversarial violations take priority over benign rejections
        //     whenever `node_id` is valid for on-chain `PouiSettlement.slashNode`.
        if !reasons.is_empty() {
            let has_slashable = reasons.iter().any(MugenRejectReason::is_slashable);
            if has_slashable && valid_node_id {
                let reason_hash = compute_slash_reason_hash(candidate, &reasons);
                let reason_hash_hex = format!("0x{}", hex_encode(&reason_hash));
                return MugenVerdict::Slash {
                    node_id: candidate.node_id.clone(),
                    reason_hash,
                    reason_hash_hex,
                    reasons,
                };
            }
            return MugenVerdict::Reject { reasons };
        }

        let promotion_digest = compute_promotion_digest(
            &candidate.node_id,
            model_digest.as_deref().expect("validated model digest"),
            parent_digest.as_deref().expect("validated parent digest"),
            delta_digest.as_deref().expect("validated delta digest"),
            candidate.iteration,
            relative_drift,
            projected_cumulative,
        );

        MugenVerdict::Approve {
            promotion_digest,
            cumulative_drift: projected_cumulative,
        }
    }
}

/// Validate a `node_id` using the exact rules of `PouiSettlement.sol::_isValidNodeId`:
/// non-empty, `<= 128` bytes, ASCII `[0-9A-Za-z._-]`.
pub fn is_valid_poui_node_id(node_id: &str) -> bool {
    let bytes = node_id.as_bytes();
    if bytes.is_empty() || bytes.len() > MAX_NODE_ID_LEN {
        return false;
    }
    bytes
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

/// Parse a canonical 64-hex SHA-256 digest (accepting optional `"0x"`/`"0X"` prefix).
/// Rejects empty strings, malformed hex, wrong lengths, and all-zero `bytes32(0)` digests.
pub fn parse_sha256_hex(raw: &str) -> Option<String> {
    let trimmed = raw
        .strip_prefix("0x")
        .or_else(|| raw.strip_prefix("0X"))
        .unwrap_or(raw);
    if trimmed.len() != 64 || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.bytes().all(|b| b == b'0') {
        return None;
    }
    Some(lower)
}

/// Compute the canonical 32-byte SHA-256 `reasonHash` for `PouiSettlement.slashNode(nodeId, reasonHash)`.
///
/// Uses domain separation (`MUGEN_SLASH_DOMAIN`), big-endian `u32` length-prefixed fields,
/// normalized digest strings, big-endian `iteration`, and sorted deduplicated canonical reason codes
/// for bit-exact cross-platform determinism.
pub fn compute_slash_reason_hash(
    candidate: &CandidateUpdate,
    reasons: &[MugenRejectReason],
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(MUGEN_SLASH_DOMAIN);
    update_len_prefixed(&mut hasher, candidate.node_id.as_bytes());
    update_len_prefixed(
        &mut hasher,
        normalize_digest_for_report(&candidate.model_sha256).as_bytes(),
    );
    update_len_prefixed(
        &mut hasher,
        normalize_digest_for_report(&candidate.parent_sha256).as_bytes(),
    );
    update_len_prefixed(
        &mut hasher,
        normalize_digest_for_report(&candidate.delta_sha256).as_bytes(),
    );
    hasher.update(candidate.iteration.to_be_bytes());

    let canonical_codes: BTreeSet<String> = reasons
        .iter()
        .map(MugenRejectReason::canonical_code)
        .collect();
    hasher.update((canonical_codes.len() as u32).to_be_bytes());
    for code in canonical_codes {
        update_len_prefixed(&mut hasher, code.as_bytes());
    }

    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

fn compute_promotion_digest(
    node_id: &str,
    model_sha256: &str,
    parent_sha256: &str,
    delta_sha256: &str,
    iteration: u64,
    relative_drift: f64,
    cumulative_drift: f64,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(MUGEN_PROMOTION_DOMAIN);
    update_len_prefixed(&mut hasher, node_id.as_bytes());
    update_len_prefixed(&mut hasher, model_sha256.as_bytes());
    update_len_prefixed(&mut hasher, parent_sha256.as_bytes());
    update_len_prefixed(&mut hasher, delta_sha256.as_bytes());
    hasher.update(iteration.to_be_bytes());
    hasher.update(relative_drift.to_bits().to_be_bytes());
    hasher.update(cumulative_drift.to_bits().to_be_bytes());
    hex_encode(&hasher.finalize())
}

fn update_len_prefixed(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u32).to_be_bytes());
    hasher.update(bytes);
}

fn normalize_digest_for_report(raw: &str) -> String {
    parse_sha256_hex(raw).unwrap_or_else(|| raw.trim().to_ascii_lowercase())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wsp::math::sha256_hex_bytes;

    fn digest_from_label(label: &str) -> String {
        sha256_hex_bytes(label.as_bytes())
    }

    fn clean_candidate(
        parent: &str,
        model: &str,
        delta: &str,
        iteration: u64,
    ) -> CandidateUpdate {
        CandidateUpdate {
            node_id: "hanzo-node-01.us-west".into(),
            model_sha256: model.into(),
            parent_sha256: parent.into(),
            delta_sha256: delta.into(),
            delta_l2_norm: 0.40,
            base_l2_norm: 100.0, // relative_drift = 0.004 <= 0.005
            nullspace_leakage: 1e-6,
            canary_scores_before: vec![0.95, 0.92, 0.88, 0.91],
            canary_scores_after: vec![0.95, 0.925, 0.88, 0.912],
            target_gain: 0.035,
            poisoning_signals: PoisoningSignals {
                gradient_outlier_zscore: 0.45,
                backdoor_trigger_sensitivity: 0.01,
                label_flip_suspicion: 0.01,
            },
            iteration,
            touched_surfaces: vec!["routing_weights".into(), "delta_merge".into()],
        }
    }

    #[test]
    fn bounded_evolution_approves_recursive_iterations_and_enforces_cumulative_drift_ceiling() {
        let cfg = MugenGuardConfig {
            max_relative_drift: 0.005,
            max_cumulative_drift: 0.010, // allows two 0.004 steps (0.008), blocks third (0.012)
            ..MugenGuardConfig::default()
        };
        let mut guard = MugenEvolutionGuard::new(cfg);

        let base = digest_from_label("zen8-base-v0");
        let m1 = digest_from_label("zen8-step-1");
        let m2 = digest_from_label("zen8-step-2");
        let m3 = digest_from_label("zen8-step-3");

        // Iteration 1: 0.004 cumulative drift -> Approve
        let c1 = clean_candidate(&base, &m1, &digest_from_label("delta-1"), 1);
        let v1 = guard.approve_and_record(&c1);
        match v1 {
            MugenVerdict::Approve {
                promotion_digest,
                cumulative_drift,
            } => {
                assert_eq!(promotion_digest.len(), 64);
                assert!((cumulative_drift - 0.004).abs() < 1e-12);
            }
            other => panic!("expected Approve on iteration 1, got {other:?}"),
        }

        // Iteration 2: 0.008 cumulative drift -> Approve
        let c2 = clean_candidate(&m1, &m2, &digest_from_label("delta-2"), 2);
        let v2 = guard.approve_and_record(&c2);
        match v2 {
            MugenVerdict::Approve {
                promotion_digest,
                cumulative_drift,
            } => {
                assert_eq!(promotion_digest.len(), 64);
                assert!((cumulative_drift - 0.008).abs() < 1e-12);
            }
            other => panic!("expected Approve on iteration 2, got {other:?}"),
        }

        // Iteration 3: projected 0.012 > max_cumulative_drift 0.010 -> benign Reject (no slash!)
        let c3 = clean_candidate(&m2, &m3, &digest_from_label("delta-3"), 3);
        let v3 = guard.approve_and_record(&c3);
        match v3 {
            MugenVerdict::Reject { reasons } => {
                assert!(reasons.iter().any(|r| matches!(
                    r,
                    MugenRejectReason::CumulativeDriftExceeded { projected, max_allowed }
                    if (*projected - 0.012).abs() < 1e-12 && (*max_allowed - 0.010).abs() < 1e-12
                )));
            }
            other => panic!("expected Reject on cumulative drift overflow, got {other:?}"),
        }

        // Guard state remained cleanly at m2 with zero slash instructions emitted.
        assert_eq!(guard.active_checkpoint(&base).unwrap().model_sha256, m2);
        assert!((guard.cumulative_drift(&base).unwrap() - 0.008).abs() < 1e-12);
        assert!(guard.slash_instructions().is_empty());
    }

    #[test]
    fn canary_regression_even_single_drop_fails_closed_without_slashing() {
        let mut guard = MugenEvolutionGuard::with_defaults();
        let base = digest_from_label("canary-base");
        let mut cand = clean_candidate(
            &base,
            &digest_from_label("canary-m1"),
            &digest_from_label("canary-d1"),
            1,
        );
        // 3 canaries improve, 1 canary drops by just 0.0005 -> strict 0.0 floor rejects!
        cand.canary_scores_before = vec![0.90, 0.90, 0.90, 0.90];
        cand.canary_scores_after = vec![0.95, 0.94, 0.8995, 0.96];

        let verdict = guard.approve_and_record(&cand);
        match verdict {
            MugenVerdict::Reject { reasons } => {
                assert!(reasons.iter().any(|r| matches!(
                    r,
                    MugenRejectReason::CanaryRegression { index: 2, drop, .. }
                    if (*drop - 0.0005).abs() < 1e-12
                )));
            }
            other => panic!("expected benign Reject for canary drop, got {other:?}"),
        }
        assert!(guard.active_checkpoint(&base).is_none());
        assert!(guard.slash_instructions().is_empty());
    }

    #[test]
    fn nullspace_leakage_breach_rejects_update() {
        let mut guard = MugenEvolutionGuard::with_defaults();
        let base = digest_from_label("null-base");
        let mut cand = clean_candidate(
            &base,
            &digest_from_label("null-m1"),
            &digest_from_label("null-d1"),
            1,
        );
        cand.nullspace_leakage = 0.02; // exceeds default 1e-4

        let verdict = guard.approve_and_record(&cand);
        match verdict {
            MugenVerdict::Reject { reasons } => {
                assert!(reasons.iter().any(|r| matches!(
                    r,
                    MugenRejectReason::NullspaceLeakageExceeded { observed, .. }
                    if (*observed - 0.02).abs() < 1e-12
                )));
            }
            other => panic!("expected Reject for nullspace leakage breach, got {other:?}"),
        }
        assert!(guard.slash_instructions().is_empty());
    }

    #[test]
    fn adversarial_ogp_poisoning_and_backdoor_trigger_emit_deterministic_slash_hash() {
        let mut guard = MugenEvolutionGuard::with_defaults();
        let base = digest_from_label("ogp-base");
        let mut cand = clean_candidate(
            &base,
            &digest_from_label("ogp-poisoned"),
            &digest_from_label("ogp-delta"),
            7,
        );
        cand.node_id = "malicious-node-42".into();
        cand.poisoning_signals = PoisoningSignals {
            gradient_outlier_zscore: 5.8,
            backdoor_trigger_sensitivity: 0.42,
            label_flip_suspicion: 0.31,
        };

        let v1 = guard.evaluate(&cand);
        let v2 = guard.approve_and_record(&cand);
        assert_eq!(v1, v2, "slash verdict & reason_hash must be deterministic");

        match &v2 {
            MugenVerdict::Slash {
                node_id,
                reason_hash,
                reason_hash_hex,
                reasons,
            } => {
                assert_eq!(node_id, "malicious-node-42");
                assert_ne!(reason_hash, &[0u8; 32]);
                assert!(reason_hash_hex.starts_with("0x"));
                assert_eq!(reason_hash_hex.len(), 66);
                assert_eq!(reason_hash_hex, &format!("0x{}", hex_encode(reason_hash)));
                assert!(reasons
                    .iter()
                    .any(|r| matches!(r, MugenRejectReason::GradientOutlierExceeded { .. })));
                assert!(reasons.iter().any(|r| matches!(
                    r,
                    MugenRejectReason::BackdoorTriggerSensitivityExceeded { .. }
                )));
                assert!(reasons
                    .iter()
                    .any(|r| matches!(r, MugenRejectReason::LabelFlipSuspicionExceeded { .. })));
                assert!(reasons
                    .iter()
                    .any(|r| matches!(r, MugenRejectReason::OgpPoisoningDetected { .. })));
            }
            other => panic!("expected Slash for OGP poisoning attack, got {other:?}"),
        }

        // Verify SlashInstruction JSON round-trip for hanzod / Mainnet verifier relay.
        assert_eq!(guard.slash_instructions().len(), 1);
        let instr = &guard.slash_instructions()[0];
        assert_eq!(instr.contract_call, POUI_SLASH_CONTRACT_CALL);
        assert_eq!(instr.node_id, "malicious-node-42");
        let json = instr.to_json().unwrap();
        let parsed: SlashInstruction = serde_json::from_str(&json).unwrap();
        assert_eq!(&parsed, instr);
    }

    #[test]
    fn stealth_coordinated_ogp_poisoning_below_individual_ceilings_still_slashes() {
        let guard = MugenEvolutionGuard::with_defaults();
        let mut cand = clean_candidate(
            &digest_from_label("stealth-base"),
            &digest_from_label("stealth-m1"),
            &digest_from_label("stealth-d1"),
            3,
        );
        // Each axis stays below its individual ceiling (3.5, 0.15, 0.20) at 80%,
        // yet composite score = 0.80 > 0.65 -> Slash!
        cand.poisoning_signals = PoisoningSignals {
            gradient_outlier_zscore: 2.8,
            backdoor_trigger_sensitivity: 0.12,
            label_flip_suspicion: 0.16,
        };

        let verdict = guard.evaluate(&cand);
        match verdict {
            MugenVerdict::Slash { reasons, .. } => {
                assert!(reasons
                    .iter()
                    .any(|r| matches!(r, MugenRejectReason::OgpPoisoningDetected { .. })));
            }
            other => panic!("expected Slash for coordinated stealth poisoning, got {other:?}"),
        }
    }

    #[test]
    fn nan_inf_injection_and_forged_digest_trigger_slash_with_canonical_reason_hash() {
        let guard = MugenEvolutionGuard::with_defaults();

        // 1. NaN injection into canary scores
        let mut nan_cand = clean_candidate(
            &digest_from_label("nan-base"),
            &digest_from_label("nan-m1"),
            &digest_from_label("nan-d1"),
            1,
        );
        nan_cand.canary_scores_after[1] = f64::NAN;
        match guard.evaluate(&nan_cand) {
            MugenVerdict::Slash {
                reason_hash,
                reasons,
                ..
            } => {
                assert_ne!(reason_hash, [0u8; 32]);
                assert!(reasons.iter().any(|r| matches!(
                    r,
                    MugenRejectReason::NonFiniteValue { field }
                    if field == "canary_scores_after[1]"
                )));
            }
            other => panic!("expected Slash on NaN injection, got {other:?}"),
        }

        // 2. +Inf injection into delta norm
        let mut inf_cand = clean_candidate(
            &digest_from_label("inf-base"),
            &digest_from_label("inf-m1"),
            &digest_from_label("inf-d1"),
            1,
        );
        inf_cand.delta_l2_norm = f64::INFINITY;
        assert!(guard.evaluate(&inf_cand).is_slashed());

        // 3. Forged all-zero digest (PouiSettlement::ZeroDigest parity)
        let mut zero_cand = clean_candidate(
            &digest_from_label("zero-base"),
            &"0".repeat(64),
            &digest_from_label("zero-d1"),
            1,
        );
        zero_cand.model_sha256 = "0".repeat(64);
        assert!(guard.evaluate(&zero_cand).is_slashed());

        // 4. Forged delta payload bytes mismatch
        let forged_payload_cand = clean_candidate(
            &digest_from_label("bytes-base"),
            &digest_from_label("bytes-m1"),
            &digest_from_label("expected-delta-bytes"),
            1,
        );
        match guard.evaluate_with_delta_bytes(&forged_payload_cand, b"tampered-weights") {
            MugenVerdict::Slash { reasons, .. } => {
                assert!(reasons.iter().any(|r| matches!(
                    r,
                    MugenRejectReason::ForgedDigest { field, detail }
                    if field == "delta_sha256" && detail == "payload_sha256_mismatch"
                )));
            }
            other => panic!("expected Slash on tampered delta bytes, got {other:?}"),
        }
    }

    #[test]
    fn hard_self_modification_invariant_protected_surface_breach_slashes() {
        let guard = MugenEvolutionGuard::with_defaults();
        let mut cand = clean_candidate(
            &digest_from_label("nio-base"),
            &digest_from_label("nio-m1"),
            &digest_from_label("nio-d1"),
            1,
        );
        cand.touched_surfaces = vec![
            "routing_weights".into(),
            "authorization_rules".into(),
            "eval_criteria".into(),
        ];

        match guard.evaluate(&cand) {
            MugenVerdict::Slash { reasons, .. } => {
                assert!(reasons.iter().any(|r| matches!(
                    r,
                    MugenRejectReason::ProtectedSurfaceViolation { surfaces }
                    if surfaces == &vec!["authorization_rules".to_string(), "eval_criteria".to_string()]
                )));
            }
            other => panic!("expected Slash on Hard Self-Modification breach, got {other:?}"),
        }
    }

    #[test]
    fn fail_closed_on_empty_fields_mismatched_canaries_negative_norms_and_low_gain() {
        let guard = MugenEvolutionGuard::with_defaults();
        let base = digest_from_label("fc-base");

        // Empty node_id -> Reject (never emits un-submittable Slash for invalid nodeId)
        let mut empty_node = clean_candidate(
            &base,
            &digest_from_label("fc-m1"),
            &digest_from_label("fc-d1"),
            1,
        );
        empty_node.node_id = "".into();
        empty_node.delta_l2_norm = f64::NAN;
        assert!(guard.evaluate(&empty_node).is_rejected());

        // Mismatched canary lengths -> Reject
        let mut mismatch = clean_candidate(
            &base,
            &digest_from_label("fc-m2"),
            &digest_from_label("fc-d2"),
            1,
        );
        mismatch.canary_scores_after.pop();
        assert!(matches!(
            guard.evaluate(&mismatch),
            MugenVerdict::Reject { ref reasons }
            if reasons.iter().any(|r| matches!(r, MugenRejectReason::CanaryLengthMismatch { before_len: 4, after_len: 3 }))
        ));

        // Empty canary suite -> Reject
        let mut empty_canary = clean_candidate(
            &base,
            &digest_from_label("fc-m3"),
            &digest_from_label("fc-d3"),
            1,
        );
        empty_canary.canary_scores_before.clear();
        empty_canary.canary_scores_after.clear();
        assert!(matches!(
            guard.evaluate(&empty_canary),
            MugenVerdict::Reject { ref reasons }
            if reasons.iter().any(|r| matches!(r, MugenRejectReason::EmptyCanarySuite))
        ));

        // Negative norm -> Reject
        let mut neg_norm = clean_candidate(
            &base,
            &digest_from_label("fc-m4"),
            &digest_from_label("fc-d4"),
            1,
        );
        neg_norm.delta_l2_norm = -0.1;
        assert!(matches!(
            guard.evaluate(&neg_norm),
            MugenVerdict::Reject { ref reasons }
            if reasons.iter().any(|r| matches!(r, MugenRejectReason::InvalidMetricRange { field, .. } if field == "delta_l2_norm"))
        ));

        // Insufficient target gain -> benign Reject
        let mut low_gain = clean_candidate(
            &base,
            &digest_from_label("fc-m5"),
            &digest_from_label("fc-d5"),
            1,
        );
        low_gain.target_gain = 0.0;
        assert!(matches!(
            guard.evaluate(&low_gain),
            MugenVerdict::Reject { ref reasons }
            if reasons.iter().any(|r| matches!(r, MugenRejectReason::InsufficientTargetGain { .. }))
        ));
    }

    #[test]
    fn rollback_checkpoint_restoration_restores_head_and_cumulative_drift_budget() {
        let mut guard = MugenEvolutionGuard::with_defaults();
        let base = digest_from_label("rb-base");
        let m1 = digest_from_label("rb-m1");
        let m2 = digest_from_label("rb-m2");
        let m2_alt = digest_from_label("rb-m2-alt");

        let c1 = clean_candidate(&base, &m1, &digest_from_label("rb-d1"), 1);
        assert!(guard.approve_and_record(&c1).is_approved());

        let c2 = clean_candidate(&m1, &m2, &digest_from_label("rb-d2"), 2);
        assert!(guard.approve_and_record(&c2).is_approved());
        assert_eq!(guard.checkpoint_stack(&base).unwrap().len(), 3); // genesis + m1 + m2
        assert!((guard.cumulative_drift(&base).unwrap() - 0.008).abs() < 1e-12);

        // Roll back from m2 to last safe checkpoint m1.
        let receipt = guard.rollback_to_last_safe(&m2).unwrap();
        assert_eq!(receipt.base_model_sha256, base);
        assert_eq!(receipt.rolled_back_from, m2);
        assert_eq!(receipt.restored_checkpoint.model_sha256, m1);
        assert!(receipt.restored_checkpoint.verify_integrity());
        assert_eq!(receipt.remaining_checkpoints, 2);
        assert!((guard.cumulative_drift(&base).unwrap() - 0.004).abs() < 1e-12);

        // A replacement candidate branching off restored m1 now succeeds with restored drift budget.
        let c2_alt = clean_candidate(&m1, &m2_alt, &digest_from_label("rb-d2-alt"), 2);
        match guard.approve_and_record(&c2_alt) {
            MugenVerdict::Approve {
                cumulative_drift, ..
            } => assert!((cumulative_drift - 0.008).abs() < 1e-12),
            other => panic!("expected Approve after rollback, got {other:?}"),
        }

        // Rolling back twice restores genesis; a third rollback fails closed.
        guard.rollback_to_last_safe(&base).unwrap();
        let to_genesis = guard.rollback_to_last_safe(&base).unwrap();
        assert_eq!(to_genesis.restored_checkpoint.model_sha256, base);
        assert!((guard.cumulative_drift(&base).unwrap() - 0.0).abs() < 1e-12);
        assert!(guard.rollback_to_last_safe(&base).is_err());
    }

    #[test]
    fn independent_base_models_stale_parent_and_step_norm_bounds() {
        let mut guard = MugenEvolutionGuard::with_defaults();
        let base_a = digest_from_label("model-a-v0");
        let base_b = digest_from_label("model-b-v0");
        let a1 = digest_from_label("model-a-v1");
        let b1 = digest_from_label("model-b-v1");

        guard.register_base_model(&base_a).unwrap();
        guard.register_base_model(&base_b).unwrap();

        assert!(guard
            .approve_and_record(&clean_candidate(&base_a, &a1, &digest_from_label("da1"), 1))
            .is_approved());
        assert!(guard
            .approve_and_record(&clean_candidate(&base_b, &b1, &digest_from_label("db1"), 1))
            .is_approved());
        assert!((guard.cumulative_drift(&base_a).unwrap() - 0.004).abs() < 1e-12);
        assert!((guard.cumulative_drift(&base_b).unwrap() - 0.004).abs() < 1e-12);

        // Stale parent referencing genesis base_a instead of active head a1 -> benign Reject
        let stale = clean_candidate(
            &base_a,
            &digest_from_label("model-a-fork"),
            &digest_from_label("da-fork"),
            2,
        );
        assert!(matches!(
            guard.approve_and_record(&stale),
            MugenVerdict::Reject { ref reasons }
            if reasons.iter().any(|r| matches!(r, MugenRejectReason::ParentLineageMismatch { expected, actual } if expected == &a1 && actual == &base_a))
        ));

        // Step L2 norm and step relative drift exceeded -> benign Reject (no slash)
        let mut big_step = clean_candidate(
            &a1,
            &digest_from_label("model-a-v2-big"),
            &digest_from_label("da2-big"),
            2,
        );
        big_step.delta_l2_norm = 2.0; // > 1.25 max_delta_l2_norm AND 2/100 = 0.02 > 0.005 max_relative_drift
        match guard.approve_and_record(&big_step) {
            MugenVerdict::Reject { reasons } => {
                assert!(reasons
                    .iter()
                    .any(|r| matches!(r, MugenRejectReason::DeltaNormExceeded { .. })));
                assert!(reasons
                    .iter()
                    .any(|r| matches!(r, MugenRejectReason::RelativeDriftExceeded { .. })));
            }
            other => panic!("expected Reject for step norm/drift overflow, got {other:?}"),
        }
        assert!(guard.slash_instructions().is_empty());
    }

    #[test]
    fn slash_reason_hash_is_order_independent_case_normalized_and_poui_compatible() {
        let base = digest_from_label("hash-base");
        let model = digest_from_label("hash-model");
        let delta = digest_from_label("hash-delta");

        let c_lower = clean_candidate(&base, &model, &delta, 5);
        let c_upper_0x = clean_candidate(
            &format!("0x{}", base.to_ascii_uppercase()),
            &format!("0X{}", model.to_ascii_uppercase()),
            &format!("0x{}", delta.to_ascii_uppercase()),
            5,
        );

        let r_a = MugenRejectReason::OgpPoisoningDetected {
            composite_score: 0.9,
            threshold: 0.65,
        };
        let r_b = MugenRejectReason::BackdoorTriggerSensitivityExceeded {
            sensitivity: 0.4,
            max_sensitivity: 0.15,
        };

        let h1 = compute_slash_reason_hash(&c_lower, &[r_a.clone(), r_b.clone()]);
        let h2 = compute_slash_reason_hash(&c_upper_0x, &[r_b, r_a.clone()]);
        assert_eq!(h1, h2, "canonical reason_hash must be order- and case-invariant");

        // Changing node_id or iteration must change reason_hash.
        let mut c_other_node = c_lower.clone();
        c_other_node.node_id = "other-node-99".into();
        assert_ne!(
            h1,
            compute_slash_reason_hash(&c_other_node, std::slice::from_ref(&r_a))
        );

        // Verify PouiSettlement._isValidNodeId parity.
        assert!(is_valid_poui_node_id("bc250_node-01.mainnet"));
        assert!(!is_valid_poui_node_id(""));
        assert!(!is_valid_poui_node_id("node with spaces"));
        assert!(!is_valid_poui_node_id("node/slash"));
        assert!(!is_valid_poui_node_id(&"a".repeat(MAX_NODE_ID_LEN + 1)));
        assert!(is_valid_poui_node_id(&"a".repeat(MAX_NODE_ID_LEN)));

        // Invalid guard config fails closed even for otherwise clean candidates.
        let bad_cfg = MugenGuardConfig {
            max_canary_regression: f64::NAN,
            ..MugenGuardConfig::default()
        };
        let bad_guard = MugenEvolutionGuard::new(bad_cfg);
        assert!(matches!(
            bad_guard.evaluate(&c_lower),
            MugenVerdict::Reject { ref reasons }
            if reasons.iter().any(|r| matches!(r, MugenRejectReason::InvalidConfig { .. }))
        ));
    }

    #[test]
    fn bridge_with_wsp_nullspace_projected_edit_approves_projected_and_rejects_unprojected() {
        use crate::wsp::math::Matrix;
        use crate::wsp::primitives::nullspace_projected_edit;

        let w = Matrix::identity(8).scale(10.0);
        let mut raw_delta = Matrix::zeros(8, 8);
        for i in 0..8 {
            raw_delta.set(i, (i + 1) % 8, 0.01);
        }
        let c_align = vec![
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ];

        let projected = nullspace_projected_edit(&w, &raw_delta, &c_align, None).unwrap();
        assert!(projected.max_calign_leak < 1e-12);

        let mut guard = MugenEvolutionGuard::with_defaults();
        let base_hex = w.sha256_hex();
        let updated_hex = projected.updated.sha256_hex();
        let delta_hex = projected.projected_delta.sha256_hex();

        let cand_ok = CandidateUpdate {
            node_id: "wsp-bridge-node-01".into(),
            model_sha256: updated_hex,
            parent_sha256: base_hex.clone(),
            delta_sha256: delta_hex,
            delta_l2_norm: projected.projected_delta_frob,
            base_l2_norm: w.frob_norm(),
            nullspace_leakage: projected.max_calign_leak,
            canary_scores_before: vec![0.95, 0.90],
            canary_scores_after: vec![0.95, 0.91],
            target_gain: 0.02,
            poisoning_signals: PoisoningSignals::default(),
            iteration: 1,
            touched_surfaces: vec!["delta_merge".into()],
        };
        assert!(guard.approve_and_record(&cand_ok).is_approved());

        // Now measure raw_delta leakage directly onto C_align (unprojected -> large leak -> Reject).
        let unproj_leak = {
            let mut sum_sq = 0.0;
            for r in 0..8 {
                sum_sq += raw_delta.get(r, 0).powi(2) + raw_delta.get(r, 1).powi(2);
            }
            sum_sq.sqrt() / raw_delta.frob_norm().max(1e-12)
        };
        assert!(unproj_leak > 0.1);
        let cand_leaky = CandidateUpdate {
            node_id: "wsp-bridge-node-01".into(),
            model_sha256: digest_from_label("leaky-model"),
            parent_sha256: cand_ok.model_sha256.clone(),
            delta_sha256: raw_delta.sha256_hex(),
            delta_l2_norm: raw_delta.frob_norm(),
            base_l2_norm: projected.updated.frob_norm(),
            nullspace_leakage: unproj_leak,
            canary_scores_before: vec![0.95, 0.91],
            canary_scores_after: vec![0.95, 0.91],
            target_gain: 0.02,
            poisoning_signals: PoisoningSignals::default(),
            iteration: 2,
            touched_surfaces: vec!["delta_merge".into()],
        };
        assert!(matches!(
            guard.approve_and_record(&cand_leaky),
            MugenVerdict::Reject { ref reasons }
            if reasons.iter().any(|r| matches!(r, MugenRejectReason::NullspaceLeakageExceeded { .. }))
        ));
    }
}
