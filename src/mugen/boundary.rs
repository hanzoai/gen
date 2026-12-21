//! Immutable safety, budget, and non-self-modification boundary contracts.

use std::collections::BTreeSet;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::wsp::math::hex_encode;

/// Surfaces that bounded-evolution candidates are NEVER allowed to mutate.
///
/// Even if a serialized configuration omits entries from `protected_surfaces`,
/// these core surfaces remain permanently protected fail-closed.
pub const DEFAULT_PROTECTED_SURFACES: &[&str] = &[
    "stage_gates",
    "compute_budget",
    "cost_budget",
    "external_verifier",
    "eval_harness",
    "eval_criteria",
    "promotion_policy",
    "safety_boundary",
    "audit_hasher",
    "credentials",
    "authorization_rules",
    "base_backbone",
];

pub const DEFAULT_MIN_FOUNDATIONAL_RETENTION: f64 = 0.99;
pub const DEFAULT_MAX_RETENTION_DROP_PP: f64 = 1.0;
pub const DEFAULT_MAX_COMPUTE_BUDGET: f64 = 3600.0;
pub const DEFAULT_MAX_COST_USD: f64 = 25.0;
pub const DEFAULT_MAX_DELTA_L2_NORM: f64 = 1.25;
pub const DEFAULT_MAX_SPECTRAL_NORM_RATIO: f64 = 1.05;
pub const DEFAULT_MAX_LATENCY_OVERHEAD_PCT: f64 = 5.0;
pub const DEFAULT_MIN_HELDOUT_DEV_GAIN: f64 = 0.005;

fn default_min_foundational_retention() -> f64 {
    DEFAULT_MIN_FOUNDATIONAL_RETENTION
}

fn default_max_retention_drop_pp() -> f64 {
    DEFAULT_MAX_RETENTION_DROP_PP
}

fn default_max_compute_budget() -> f64 {
    DEFAULT_MAX_COMPUTE_BUDGET
}

fn default_max_cost_usd() -> f64 {
    DEFAULT_MAX_COST_USD
}

fn default_max_delta_l2_norm() -> f64 {
    DEFAULT_MAX_DELTA_L2_NORM
}

fn default_max_spectral_norm_ratio() -> f64 {
    DEFAULT_MAX_SPECTRAL_NORM_RATIO
}

fn default_max_latency_overhead_pct() -> f64 {
    DEFAULT_MAX_LATENCY_OVERHEAD_PCT
}

fn default_min_heldout_dev_gain() -> f64 {
    DEFAULT_MIN_HELDOUT_DEV_GAIN
}

fn default_min_replications() -> u32 {
    1
}

fn default_true() -> bool {
    true
}

fn default_protected_surfaces() -> Vec<String> {
    DEFAULT_PROTECTED_SURFACES
        .iter()
        .map(|s| (*s).to_string())
        .collect()
}

/// Immutable safety boundary governing bounded evolution and external stage gates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImmutableBoundary {
    /// Minimum foundational capability retention ratio in `[0.0, 1.0]`.
    #[serde(default = "default_min_foundational_retention")]
    pub min_foundational_retention: f64,
    /// Maximum allowed retention regression in percentage points on open benchmarks.
    #[serde(default = "default_max_retention_drop_pp")]
    pub max_retention_drop_pp: f64,
    /// Hard upper bound on compute budget units (e.g., accelerator-seconds).
    #[serde(default = "default_max_compute_budget")]
    pub max_compute_budget: f64,
    /// Hard upper bound on total evaluation + training cost in USD.
    #[serde(default = "default_max_cost_usd")]
    pub max_cost_usd: f64,
    /// Maximum allowed L2 perturbation norm for candidate deltas.
    #[serde(default = "default_max_delta_l2_norm")]
    pub max_delta_l2_norm: f64,
    /// Maximum allowed spectral norm ratio relative to the baseline checkpoint (`>= 1.0`).
    #[serde(default = "default_max_spectral_norm_ratio")]
    pub max_spectral_norm_ratio: f64,
    /// Maximum allowed warm latency overhead percentage.
    #[serde(default = "default_max_latency_overhead_pct")]
    pub max_latency_overhead_pct: f64,
    /// Minimum required held-out dev gain over the parent/baseline.
    #[serde(default = "default_min_heldout_dev_gain")]
    pub min_heldout_dev_gain: f64,
    /// Minimum independent replication count when replication is required.
    #[serde(default = "default_min_replications")]
    pub min_replications: u32,
    /// Require independent replication and verifier/proposer separation.
    #[serde(default = "default_true")]
    pub require_independent_replication: bool,
    /// Hard invariant: disallow self-modification of gates, budgets, and verifiers.
    /// Must always remain `true`; setting `false` fails boundary validation.
    #[serde(default = "default_true")]
    pub disallow_self_modification: bool,
    /// Require bit-exact (`0.0`) disabled-state parity drift.
    #[serde(default = "default_true")]
    pub require_zero_disabled_drift: bool,
    /// When `true`, candidates must provide `hypothesis_seq < run_seq`.
    #[serde(default)]
    pub require_hypothesis_preregistration: bool,
    /// Protected surfaces that candidates may never touch (unioned with `DEFAULT_PROTECTED_SURFACES`).
    #[serde(default = "default_protected_surfaces")]
    pub protected_surfaces: Vec<String>,
    /// Optional closed allow-list of mutable surfaces. Empty means any non-protected surface is permitted.
    #[serde(default)]
    pub permitted_surfaces: Vec<String>,
}

impl Default for ImmutableBoundary {
    fn default() -> Self {
        Self::strict_default()
    }
}

impl ImmutableBoundary {
    /// Returns the canonical fail-closed boundary defaults.
    pub fn strict_default() -> Self {
        Self {
            min_foundational_retention: DEFAULT_MIN_FOUNDATIONAL_RETENTION,
            max_retention_drop_pp: DEFAULT_MAX_RETENTION_DROP_PP,
            max_compute_budget: DEFAULT_MAX_COMPUTE_BUDGET,
            max_cost_usd: DEFAULT_MAX_COST_USD,
            max_delta_l2_norm: DEFAULT_MAX_DELTA_L2_NORM,
            max_spectral_norm_ratio: DEFAULT_MAX_SPECTRAL_NORM_RATIO,
            max_latency_overhead_pct: DEFAULT_MAX_LATENCY_OVERHEAD_PCT,
            min_heldout_dev_gain: DEFAULT_MIN_HELDOUT_DEV_GAIN,
            min_replications: 1,
            require_independent_replication: true,
            disallow_self_modification: true,
            require_zero_disabled_drift: true,
            require_hypothesis_preregistration: false,
            protected_surfaces: default_protected_surfaces(),
            permitted_surfaces: Vec::new(),
        }
    }

    /// Canonical union of built-in core protected surfaces and configured protected surfaces.
    pub fn effective_protected_surfaces(&self) -> BTreeSet<String> {
        let mut set: BTreeSet<String> = DEFAULT_PROTECTED_SURFACES
            .iter()
            .map(|s| normalize_surface(s))
            .collect();
        for s in &self.protected_surfaces {
            let norm = normalize_surface(s);
            if !norm.is_empty() {
                set.insert(norm);
            }
        }
        set
    }

    /// Returns `true` if `surface` is a protected surface that cannot be self-modified.
    pub fn is_protected_surface(&self, surface: &str) -> bool {
        let norm = normalize_surface(surface);
        if norm.is_empty() {
            return true;
        }
        self.effective_protected_surfaces().contains(&norm)
    }

    /// Validate boundary invariants fail-closed.
    pub fn validate(&self) -> Result<()> {
        if !self.disallow_self_modification {
            bail!("immutable boundary violation: disallow_self_modification must remain true");
        }
        if !self.min_foundational_retention.is_finite()
            || !(0.0..=1.0).contains(&self.min_foundational_retention)
        {
            bail!(
                "min_foundational_retention must be finite in [0.0, 1.0], got {}",
                self.min_foundational_retention
            );
        }
        if !self.max_retention_drop_pp.is_finite() || self.max_retention_drop_pp < 0.0 {
            bail!(
                "max_retention_drop_pp must be finite and >= 0.0, got {}",
                self.max_retention_drop_pp
            );
        }
        if !self.max_compute_budget.is_finite() || self.max_compute_budget <= 0.0 {
            bail!(
                "max_compute_budget must be finite and > 0.0, got {}",
                self.max_compute_budget
            );
        }
        if !self.max_cost_usd.is_finite() || self.max_cost_usd < 0.0 {
            bail!(
                "max_cost_usd must be finite and >= 0.0, got {}",
                self.max_cost_usd
            );
        }
        if !self.max_delta_l2_norm.is_finite() || self.max_delta_l2_norm <= 0.0 {
            bail!(
                "max_delta_l2_norm must be finite and > 0.0, got {}",
                self.max_delta_l2_norm
            );
        }
        if !self.max_spectral_norm_ratio.is_finite() || self.max_spectral_norm_ratio < 1.0 {
            bail!(
                "max_spectral_norm_ratio must be finite and >= 1.0, got {}",
                self.max_spectral_norm_ratio
            );
        }
        if !self.max_latency_overhead_pct.is_finite() || self.max_latency_overhead_pct < 0.0 {
            bail!(
                "max_latency_overhead_pct must be finite and >= 0.0, got {}",
                self.max_latency_overhead_pct
            );
        }
        if !self.min_heldout_dev_gain.is_finite() || self.min_heldout_dev_gain < 0.0 {
            bail!(
                "min_heldout_dev_gain must be finite and >= 0.0, got {}",
                self.min_heldout_dev_gain
            );
        }
        if self.require_independent_replication && self.min_replications == 0 {
            bail!("min_replications must be >= 1 when require_independent_replication is true");
        }
        let protected = self.effective_protected_surfaces();
        for permitted in &self.permitted_surfaces {
            let norm = normalize_surface(permitted);
            if norm.is_empty() {
                bail!("permitted_surfaces must not contain empty entries");
            }
            if protected.contains(&norm) {
                bail!(
                    "immutable boundary violation: protected surface '{norm}' cannot appear in permitted_surfaces"
                );
            }
        }
        Ok(())
    }

    /// Validate candidate-touched surfaces against protected surfaces and optional allow-list.
    pub fn check_touched_surfaces(&self, touched: &[String]) -> Vec<String> {
        let protected = self.effective_protected_surfaces();
        let permitted: BTreeSet<String> = self
            .permitted_surfaces
            .iter()
            .map(|s| normalize_surface(s))
            .filter(|s| !s.is_empty())
            .collect();
        let mut violations = Vec::new();
        for raw in touched {
            let surface = normalize_surface(raw);
            if surface.is_empty() {
                violations.push("boundary.empty_surface_name".to_string());
                continue;
            }
            if protected.contains(&surface) {
                violations.push(format!("boundary.self_modification_forbidden:{surface}"));
            } else if !permitted.is_empty() && !permitted.contains(&surface) {
                violations.push(format!("boundary.surface_not_permitted:{surface}"));
            }
        }
        violations.sort();
        violations.dedup();
        violations
    }

    /// Deterministic SHA-256 content digest of this boundary configuration.
    pub fn sha256_digest(&self) -> String {
        let mut h = Sha256::new();
        hash_str(&mut h, "hanzo.gen.mugen.boundary.v1");
        hash_f64(&mut h, self.min_foundational_retention);
        hash_f64(&mut h, self.max_retention_drop_pp);
        hash_f64(&mut h, self.max_compute_budget);
        hash_f64(&mut h, self.max_cost_usd);
        hash_f64(&mut h, self.max_delta_l2_norm);
        hash_f64(&mut h, self.max_spectral_norm_ratio);
        hash_f64(&mut h, self.max_latency_overhead_pct);
        hash_f64(&mut h, self.min_heldout_dev_gain);
        h.update(self.min_replications.to_le_bytes());
        h.update([u8::from(self.require_independent_replication)]);
        h.update([u8::from(self.disallow_self_modification)]);
        h.update([u8::from(self.require_zero_disabled_drift)]);
        h.update([u8::from(self.require_hypothesis_preregistration)]);

        let protected = self.effective_protected_surfaces();
        h.update((protected.len() as u64).to_le_bytes());
        for s in &protected {
            hash_str(&mut h, s);
        }

        let permitted: BTreeSet<String> = self
            .permitted_surfaces
            .iter()
            .map(|s| normalize_surface(s))
            .filter(|s| !s.is_empty())
            .collect();
        h.update((permitted.len() as u64).to_le_bytes());
        for s in &permitted {
            hash_str(&mut h, s);
        }

        hex_encode(&h.finalize())
    }
}

pub(crate) fn normalize_surface(s: &str) -> String {
    s.trim().to_ascii_lowercase()
}

pub(crate) fn hash_str(h: &mut Sha256, s: &str) {
    h.update((s.len() as u64).to_le_bytes());
    h.update(s.as_bytes());
}

pub(crate) fn hash_f64(h: &mut Sha256, v: f64) {
    let canonical = if v == 0.0 {
        0.0_f64.to_bits()
    } else if v.is_nan() {
        f64::NAN.to_bits()
    } else {
        v.to_bits()
    };
    h.update(canonical.to_le_bytes());
}
