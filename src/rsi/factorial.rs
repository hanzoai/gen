//! Confirmatory RSI Factorial Benchmark Configuration, HIP-0311 Track Separation,
//! and Strict Score-Family Isolation (Zen 8 M2 — Audit §8).
//!
//! Fixes three structural rigor issues in RSI benchmarking:
//! 1. **Statistical power (`StudyMode`)**:
//!    - [`StudyMode::ExploratoryScreening`] permits `n >= 5` paired seeds, ALWAYS stamps
//!      `confirmatory: false`, and emits an explicit statistical-power warning (`p_min = 0.0625 > 0.05` at `n = 5`).
//!    - [`StudyMode::Confirmatory`] strictly enforces `n >= 12` paired seeds so exact two-sided
//!      sign-flip permutation achieves `p_min = 2 / 2^n <= 0.00048828125`, supporting
//!      Holm-Bonferroni step-down correction across up to 64 planned comparisons at `alpha = 0.05`.
//!      Rejects `n < 12` fail-closed.
//! 2. **Strict HIP-0311 track separation (`weight_only` vs `adaptive_zen8`)** across the 5 canonical
//!    factorial arms:
//!    - Arm A: Frozen Zen 7 (`weight_only`: `HMEM=OFF, PLE=OFF, TTT=OFF`)
//!    - Arm B: Conventional RAG (`adaptive_zen8`)
//!    - Arm C: Witnessed HMEM (`adaptive_zen8`)
//!    - Arm D: Witnessed HMEM + bounded TTT (`adaptive_zen8`)
//!    - Arm E: Witnessed HMEM + certified overlays (`adaptive_zen8`)
//! 3. **Strict score-family separation**:
//!    - [`EnsoSweScore`] (SWE task resolution),
//!    - [`ZenRsiLcbScore`] (RSI lower-confidence-bound & retention), and
//!    - [`KaiDecisionScore`] (decision calibration, abstention, zero false formal promotions)
//!    are kept in distinct typed structs and NEVER conflated into a single composite scalar.

use std::collections::BTreeSet;
use std::fmt;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use super::stats::{
    holm_bonferroni_adjust, min_two_sided_sign_flip_p, paired_sign_flip_from_scores,
    SignFlipPermutationResult, MAX_HOLM_COMPARISONS_AT_N12, MIN_CONFIRMATORY_SEEDS,
    MIN_EXPLORATORY_SEEDS,
};

/// Canonical schema identifier for separated RSI factorial reports.
pub const RSI_FACTORIAL_REPORT_SCHEMA: &str = "hanzo.rsi.factorial_report.v1";

/// Explicit study design mode separating exploratory screening from confirmatory evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StudyMode {
    /// Exploratory screening (`n >= 5` paired seeds). Always marked `confirmatory: false`
    /// with an explicit power warning — NEVER eligible for confirmatory superiority claims.
    ExploratoryScreening,
    /// Confirmatory study (`n >= 12` paired seeds required; `p_min <= 2/4096 = 0.00048828125`).
    /// Supports Holm-Bonferroni FWER control across up to 64 comparisons at `alpha = 0.05`.
    Confirmatory,
}

/// HIP-0311 execution track strictly separating frozen-weight from adaptive Zen 8 runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Hip0311Track {
    /// `HMEM=OFF, PLE=OFF, TTT=OFF` (frozen checkpoint weights only).
    WeightOnly,
    /// `HMEM=ON, PLE=ON, TTT=ON` (adaptive Zen 8 runtime / witnessed overlays).
    AdaptiveZen8,
}

impl Hip0311Track {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::WeightOnly => "weight_only",
            Self::AdaptiveZen8 => "adaptive_zen8",
        }
    }
}

impl fmt::Display for Hip0311Track {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Canonical 5-arm Zen 8 RSI factorial ablation ladder with fixed HIP-0311 track bindings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FactorialArm {
    /// Arm A: Frozen Zen 7 (`weight_only`: `HMEM=OFF, PLE=OFF, TTT=OFF`).
    ArmAFrozenZen7,
    /// Arm B: Conventional RAG (`adaptive_zen8` retrieval baseline, unwitnessed).
    ArmBConventionalRag,
    /// Arm C: Witnessed HMEM (`adaptive_zen8`: `HMEM=ON, PLE=ON, TTT=OFF`).
    ArmCWitnessedHmem,
    /// Arm D: Witnessed HMEM + bounded TTT (`adaptive_zen8`: `HMEM=ON, PLE=ON, TTT=ON`).
    ArmDWitnessedHmemBoundedTtt,
    /// Arm E: Witnessed HMEM + certified overlays (`adaptive_zen8`: `HMEM=ON, PLE=ON, TTT=ON + BitDelta/PLEWIT01`).
    ArmEWitnessedHmemCertifiedOverlays,
}

impl FactorialArm {
    pub const ALL: [Self; 5] = [
        Self::ArmAFrozenZen7,
        Self::ArmBConventionalRag,
        Self::ArmCWitnessedHmem,
        Self::ArmDWitnessedHmemBoundedTtt,
        Self::ArmEWitnessedHmemCertifiedOverlays,
    ];

    pub fn code(self) -> &'static str {
        match self {
            Self::ArmAFrozenZen7 => "A",
            Self::ArmBConventionalRag => "B",
            Self::ArmCWitnessedHmem => "C",
            Self::ArmDWitnessedHmemBoundedTtt => "D",
            Self::ArmEWitnessedHmemCertifiedOverlays => "E",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::ArmAFrozenZen7 => "Frozen Zen 7",
            Self::ArmBConventionalRag => "Conventional RAG",
            Self::ArmCWitnessedHmem => "Witnessed HMEM",
            Self::ArmDWitnessedHmemBoundedTtt => "Witnessed HMEM + Bounded TTT",
            Self::ArmEWitnessedHmemCertifiedOverlays => "Witnessed HMEM + Certified Overlays",
        }
    }

    /// Canonical HIP-0311 track for this arm (fail-closed; never rebindable).
    pub fn hip0311_track(self) -> Hip0311Track {
        match self {
            Self::ArmAFrozenZen7 => Hip0311Track::WeightOnly,
            Self::ArmBConventionalRag
            | Self::ArmCWitnessedHmem
            | Self::ArmDWitnessedHmemBoundedTtt
            | Self::ArmEWitnessedHmemCertifiedOverlays => Hip0311Track::AdaptiveZen8,
        }
    }

    pub fn hmem_enabled(self) -> bool {
        matches!(
            self,
            Self::ArmCWitnessedHmem
                | Self::ArmDWitnessedHmemBoundedTtt
                | Self::ArmEWitnessedHmemCertifiedOverlays
        )
    }

    pub fn ple_enabled(self) -> bool {
        self.hmem_enabled()
    }

    pub fn ttt_enabled(self) -> bool {
        matches!(
            self,
            Self::ArmDWitnessedHmemBoundedTtt | Self::ArmEWitnessedHmemCertifiedOverlays
        )
    }

    pub fn certified_overlays_enabled(self) -> bool {
        matches!(self, Self::ArmEWitnessedHmemCertifiedOverlays)
    }
}

/// Power and validity assessment emitted by [`RsiFactorialConfig::validate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FactorialPowerAssessment {
    pub study_mode: StudyMode,
    /// Strictly `false` for `ExploratoryScreening`, `true` ONLY for validated `Confirmatory` (`n >= 12`).
    pub confirmatory: bool,
    pub n_paired_seeds: usize,
    pub planned_comparisons: usize,
    pub alpha: f64,
    /// Exact minimum achievable two-sided sign-flip permutation p-value (`2 / 2^n`).
    pub min_sign_flip_p: f64,
    /// Minimum achievable Holm-Bonferroni adjusted p-value (`min(1.0, planned_comparisons * p_min)`).
    pub min_holm_adjusted_p: f64,
    /// Non-empty warning whenever `study_mode == ExploratoryScreening`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warning: Option<String>,
}

/// Configuration for a paired multi-seed RSI factorial evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RsiFactorialConfig {
    pub study_id: String,
    pub study_mode: StudyMode,
    /// Distinct deterministic PRNG seeds shared identically across every evaluated arm.
    pub paired_seeds: Vec<u64>,
    /// Subset (or all 5) of canonical [`FactorialArm`]s evaluated in this study.
    pub arms: Vec<FactorialArm>,
    /// Total number of planned pairwise hypothesis tests subject to Holm-Bonferroni correction.
    pub planned_comparisons: usize,
    /// Family-wise error rate threshold (default `0.05`).
    pub alpha: f64,
    /// HIP-0311 mandatory DFlash pairing control (`no_dflash = true` required).
    pub no_dflash: bool,
}

impl RsiFactorialConfig {
    /// Builds a confirmatory `n = 12` 5-arm factorial configuration supporting up to 64
    /// Holm-Bonferroni corrected comparisons at `alpha = 0.05`.
    pub fn confirmatory_default(study_id: impl Into<String>) -> Self {
        Self {
            study_id: study_id.into(),
            study_mode: StudyMode::Confirmatory,
            paired_seeds: (1..=MIN_CONFIRMATORY_SEEDS as u64).collect(),
            arms: FactorialArm::ALL.to_vec(),
            planned_comparisons: MAX_HOLM_COMPARISONS_AT_N12,
            alpha: 0.05,
            no_dflash: true,
        }
    }

    /// Builds an exploratory screening configuration (`n = 5`, always `confirmatory: false`).
    pub fn exploratory_default(study_id: impl Into<String>) -> Self {
        Self {
            study_id: study_id.into(),
            study_mode: StudyMode::ExploratoryScreening,
            paired_seeds: (1..=MIN_EXPLORATORY_SEEDS as u64).collect(),
            arms: FactorialArm::ALL.to_vec(),
            planned_comparisons: 4,
            alpha: 0.05,
            no_dflash: true,
        }
    }

    /// Fail-closed validation enforcing statistical power, seed uniqueness, and HIP-0311 pairing.
    pub fn validate(&self) -> Result<FactorialPowerAssessment> {
        if self.study_id.trim().is_empty() {
            bail!("RsiFactorialConfig requires a non-empty study_id");
        }
        if !self.no_dflash {
            bail!(
                "HIP-0311 violation: RsiFactorialConfig requires `no_dflash = true` for paired comparisons"
            );
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 || self.alpha >= 1.0 {
            bail!("invalid alpha {} (must be finite in (0, 1))", self.alpha);
        }
        if self.planned_comparisons == 0 {
            bail!("planned_comparisons must be >= 1");
        }
        if self.arms.is_empty() {
            bail!("RsiFactorialConfig requires at least one FactorialArm");
        }
        let unique_arms: BTreeSet<FactorialArm> = self.arms.iter().copied().collect();
        if unique_arms.len() != self.arms.len() {
            bail!("duplicate FactorialArm entries are forbidden");
        }
        let unique_seeds: BTreeSet<u64> = self.paired_seeds.iter().copied().collect();
        if unique_seeds.len() != self.paired_seeds.len() {
            bail!("duplicate paired_seeds are forbidden (cannot artificially inflate n)");
        }

        let n = self.paired_seeds.len();
        let min_p = min_two_sided_sign_flip_p(n);
        let min_holm_p = (min_p * self.planned_comparisons as f64).min(1.0);

        match self.study_mode {
            StudyMode::ExploratoryScreening => {
                if n < MIN_EXPLORATORY_SEEDS {
                    bail!(
                        "ExploratoryScreening requires at least {MIN_EXPLORATORY_SEEDS} paired seeds, got {n}"
                    );
                }
                let warning = format!(
                    "EXPLORATORY SCREENING ONLY (confirmatory=false, n={n}, p_min={min_p:.6}, min_holm_p={min_holm_p:.6}): insufficient for confirmatory Holm-Bonferroni significance; use StudyMode::Confirmatory with n >= {MIN_CONFIRMATORY_SEEDS} paired seeds."
                );
                Ok(FactorialPowerAssessment {
                    study_mode: self.study_mode,
                    confirmatory: false,
                    n_paired_seeds: n,
                    planned_comparisons: self.planned_comparisons,
                    alpha: self.alpha,
                    min_sign_flip_p: min_p,
                    min_holm_adjusted_p: min_holm_p,
                    warning: Some(warning),
                })
            }
            StudyMode::Confirmatory => {
                if n < MIN_CONFIRMATORY_SEEDS {
                    bail!(
                        "Confirmatory study REJECTED: requires n >= {MIN_CONFIRMATORY_SEEDS} paired seeds (p_min <= 2/4096 = 0.00048828125 for Holm-Bonferroni up to {MAX_HOLM_COMPARISONS_AT_N12} comparisons), got n = {n} (p_min = {min_p:.6})"
                    );
                }
                if min_holm_p >= self.alpha {
                    bail!(
                        "Confirmatory study underpowered for {} planned comparisons at alpha={} with n={n} (min_holm_adjusted_p={min_holm_p:.6} >= {}); increase paired_seeds or reduce planned_comparisons",
                        self.planned_comparisons,
                        self.alpha,
                        self.alpha
                    );
                }
                Ok(FactorialPowerAssessment {
                    study_mode: self.study_mode,
                    confirmatory: true,
                    n_paired_seeds: n,
                    planned_comparisons: self.planned_comparisons,
                    alpha: self.alpha,
                    min_sign_flip_p: min_p,
                    min_holm_adjusted_p: min_holm_p,
                    warning: None,
                })
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Strict Score Separation: Enso SWE vs Zen RSI-LCB vs Kai Decision
// ---------------------------------------------------------------------------

/// Distinct typed score family 1: Enso SWE software engineering resolution metrics.
/// NEVER conflated with Zen RSI-LCB or Kai decision calibration scores.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnsoSweScore {
    pub arm: FactorialArm,
    pub track: Hip0311Track,
    pub resolved_count: usize,
    pub total_tasks: usize,
    pub resolve_rate_pct: f64,
    /// Per-seed resolve rates (length MUST equal `config.paired_seeds.len()`).
    pub per_seed_rates_pct: Vec<f64>,
}

/// Distinct typed score family 2: Zen RSI lower-confidence-bound & retention metrics.
/// NEVER conflated with Enso SWE or Kai decision scores.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ZenRsiLcbScore {
    pub arm: FactorialArm,
    pub track: Hip0311Track,
    pub lcb_score_pct: f64,
    pub observed_score_pct: f64,
    pub retention_delta_pp: f64,
    /// Per-seed RSI-LCB scores (length MUST equal `config.paired_seeds.len()`).
    pub per_seed_lcb_pct: Vec<f64>,
}

/// Distinct typed score family 3: Kai epistemic decision & abstention calibration metrics.
/// NEVER conflated with Enso SWE or Zen RSI-LCB scores.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KaiDecisionScore {
    pub arm: FactorialArm,
    pub track: Hip0311Track,
    pub brier_score: f64,
    pub abstention_rate_pct: f64,
    /// Must remain `0` (neural plausibility must never promote to `FormallyVerified`).
    pub false_formal_promotions: usize,
    /// Per-seed calibrated decision accuracy (length MUST equal `config.paired_seeds.len()`).
    pub per_seed_accuracy_pct: Vec<f64>,
}

/// Score family identifier for separated statistical comparisons.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScoreFamily {
    EnsoSwe,
    ZenRsiLcb,
    KaiDecision,
}

/// One HIP-0311 track-isolated panel holding the three strictly separated score families.
///
/// Contains NO composite scalar blending Enso SWE, Zen RSI-LCB, and Kai Decision scores.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeparatedTrackPanel {
    pub track: Hip0311Track,
    pub enso_swe: Vec<EnsoSweScore>,
    pub zen_rsi_lcb: Vec<ZenRsiLcbScore>,
    pub kai_decision: Vec<KaiDecisionScore>,
}

impl SeparatedTrackPanel {
    pub fn empty(track: Hip0311Track) -> Self {
        Self {
            track,
            enso_swe: Vec::new(),
            zen_rsi_lcb: Vec::new(),
            kai_decision: Vec::new(),
        }
    }

    /// Validates strict HIP-0311 track purity and seed cardinality for every score entry.
    pub fn validate(&self, expected_seeds: usize) -> Result<()> {
        for s in &self.enso_swe {
            validate_track_binding(s.arm, s.track, self.track)?;
            validate_seed_vec("EnsoSweScore", &s.per_seed_rates_pct, expected_seeds)?;
            if !s.resolve_rate_pct.is_finite() || !(0.0..=100.0).contains(&s.resolve_rate_pct) {
                bail!("invalid EnsoSweScore resolve_rate_pct: {}", s.resolve_rate_pct);
            }
        }
        for s in &self.zen_rsi_lcb {
            validate_track_binding(s.arm, s.track, self.track)?;
            validate_seed_vec("ZenRsiLcbScore", &s.per_seed_lcb_pct, expected_seeds)?;
            if !s.lcb_score_pct.is_finite()
                || !s.observed_score_pct.is_finite()
                || !s.retention_delta_pp.is_finite()
            {
                bail!("non-finite ZenRsiLcbScore field");
            }
        }
        for s in &self.kai_decision {
            validate_track_binding(s.arm, s.track, self.track)?;
            validate_seed_vec("KaiDecisionScore", &s.per_seed_accuracy_pct, expected_seeds)?;
            if !s.brier_score.is_finite()
                || !(0.0..=1.0).contains(&s.brier_score)
                || !s.abstention_rate_pct.is_finite()
                || !(0.0..=100.0).contains(&s.abstention_rate_pct)
            {
                bail!("invalid KaiDecisionScore metric bounds");
            }
        }
        Ok(())
    }
}

fn validate_track_binding(
    arm: FactorialArm,
    declared_track: Hip0311Track,
    panel_track: Hip0311Track,
) -> Result<()> {
    let canonical = arm.hip0311_track();
    if declared_track != canonical {
        bail!(
            "HIP-0311 track mismatch: arm {} ({}) belongs strictly to track `{canonical}`, not `{declared_track}`",
            arm.code(),
            arm.label()
        );
    }
    if declared_track != panel_track {
        bail!(
            "HIP-0311 stitched-panel violation: arm {} ({declared_track}) cannot be placed in `{panel_track}` panel",
            arm.code()
        );
    }
    Ok(())
}

fn validate_seed_vec(kind: &str, values: &[f64], expected_seeds: usize) -> Result<()> {
    if values.len() != expected_seeds {
        bail!(
            "{kind} has {} per-seed values, expected {} paired seeds",
            values.len(),
            expected_seeds
        );
    }
    if values.iter().any(|v| !v.is_finite()) {
        bail!("{kind} contains non-finite per-seed score");
    }
    Ok(())
}

/// Complete HIP-0311 track-separated and score-family-separated RSI factorial report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeparatedFactorialBenchReport {
    pub schema: String,
    pub config: RsiFactorialConfig,
    pub power_assessment: FactorialPowerAssessment,
    /// Strictly `weight_only` (`HMEM=OFF, PLE=OFF, TTT=OFF`) panel (Arm A).
    pub weight_only_panel: SeparatedTrackPanel,
    /// Strictly `adaptive_zen8` (`HMEM/PLE/TTT/overlays`) panel (Arms B–E).
    pub adaptive_zen8_panel: SeparatedTrackPanel,
}

impl SeparatedFactorialBenchReport {
    /// Constructs and validates a separated report, failing closed on power or track violations.
    pub fn build(
        config: RsiFactorialConfig,
        weight_only_panel: SeparatedTrackPanel,
        adaptive_zen8_panel: SeparatedTrackPanel,
    ) -> Result<Self> {
        let power_assessment = config.validate()?;
        if weight_only_panel.track != Hip0311Track::WeightOnly {
            bail!("weight_only_panel must have track WeightOnly");
        }
        if adaptive_zen8_panel.track != Hip0311Track::AdaptiveZen8 {
            bail!("adaptive_zen8_panel must have track AdaptiveZen8");
        }
        let n = config.paired_seeds.len();
        weight_only_panel.validate(n)?;
        adaptive_zen8_panel.validate(n)?;

        Ok(Self {
            schema: RSI_FACTORIAL_REPORT_SCHEMA.to_string(),
            config,
            power_assessment,
            weight_only_panel,
            adaptive_zen8_panel,
        })
    }
}

/// Result of one Holm-Bonferroni corrected paired sign-flip comparison within a single score family.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FactorialComparisonResult {
    pub score_family: ScoreFamily,
    pub baseline_arm: FactorialArm,
    pub candidate_arm: FactorialArm,
    pub permutation: SignFlipPermutationResult,
    pub holm_adjusted_p: f64,
    pub confirmatory: bool,
    pub statistically_significant: bool,
}

/// Evaluates paired seed comparisons within a SINGLE score family (never pooling Enso SWE,
/// Zen RSI-LCB, and Kai Decision into one score) and applies Holm-Bonferroni step-down FWER control.
pub fn evaluate_factorial_comparisons(
    config: &RsiFactorialConfig,
    score_family: ScoreFamily,
    comparisons: &[(FactorialArm, &[f64], FactorialArm, &[f64])],
) -> Result<Vec<FactorialComparisonResult>> {
    let power = config.validate()?;
    if comparisons.len() > config.planned_comparisons {
        bail!(
            "submitted {} comparisons exceeding pre-registered planned_comparisons ({})",
            comparisons.len(),
            config.planned_comparisons
        );
    }

    let mut perms = Vec::with_capacity(comparisons.len());
    let mut raw_ps = Vec::with_capacity(comparisons.len());
    for &(base_arm, base_scores, cand_arm, cand_scores) in comparisons {
        if base_scores.len() != config.paired_seeds.len()
            || cand_scores.len() != config.paired_seeds.len()
        {
            bail!(
                "comparison {} vs {} seed length mismatch against config ({})",
                base_arm.code(),
                cand_arm.code(),
                config.paired_seeds.len()
            );
        }
        let perm = paired_sign_flip_from_scores(base_scores, cand_scores)?;
        raw_ps.push(perm.p_value);
        perms.push((base_arm, cand_arm, perm));
    }

    let holm_ps = holm_bonferroni_adjust(&raw_ps)?;
    let mut out = Vec::with_capacity(perms.len());
    for ((base_arm, cand_arm, perm), holm_p) in perms.into_iter().zip(holm_ps) {
        let statistically_significant = power.confirmatory && holm_p < config.alpha;
        out.push(FactorialComparisonResult {
            score_family,
            baseline_arm: base_arm,
            candidate_arm: cand_arm,
            permutation: perm,
            holm_adjusted_p: holm_p,
            confirmatory: power.confirmatory,
            statistically_significant,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confirmatory_mode_rejects_n_less_than_12_and_accepts_n12_with_64_comparisons() {
        for n in [1usize, 5, 8, 11] {
            let mut cfg = RsiFactorialConfig::confirmatory_default("study-underpowered");
            cfg.paired_seeds = (1..=n as u64).collect();
            let err = cfg.validate().unwrap_err();
            assert!(
                err.to_string().contains("requires n >= 12"),
                "expected n >= 12 rejection for n={n}, got: {err}"
            );
        }

        let cfg12 = RsiFactorialConfig::confirmatory_default("study-n12-64cmp");
        let assessment = cfg12.validate().expect("n=12 with 64 comparisons must pass");
        assert!(assessment.confirmatory);
        assert!(assessment.warning.is_none());
        assert_eq!(assessment.n_paired_seeds, 12);
        assert!((assessment.min_sign_flip_p - (2.0 / 4096.0)).abs() < 1e-15);
        assert!(assessment.min_sign_flip_p <= 0.00048828125);
        assert!((assessment.min_holm_adjusted_p - 0.03125).abs() < 1e-15);
        assert!(assessment.min_holm_adjusted_p < 0.05);

        // Even at n=12, 103 comparisons exceeds alpha=0.05 (103 * 2/4096 = 0.05029 >= 0.05) -> rejected!
        let mut too_many = cfg12;
        too_many.planned_comparisons = 103;
        assert!(too_many.validate().is_err());
    }

    #[test]
    fn exploratory_screening_allows_n5_marks_non_confirmatory_with_warning() {
        let cfg = RsiFactorialConfig::exploratory_default("study-screen-n5");
        let assessment = cfg.validate().expect("n=5 exploratory screening must validate");
        assert!(!assessment.confirmatory);
        assert_eq!(assessment.n_paired_seeds, 5);
        assert!((assessment.min_sign_flip_p - 0.0625).abs() < 1e-15);
        assert!(assessment
            .warning
            .as_deref()
            .unwrap_or("")
            .contains("EXPLORATORY SCREENING ONLY"));

        // n < 5 rejected even in exploratory mode.
        let mut too_small = cfg;
        too_small.paired_seeds = vec![1, 2, 3, 4];
        assert!(too_small.validate().is_err());
    }

    #[test]
    fn enforces_hip0311_track_separation_and_score_family_separation() {
        // Verify canonical 5-arm track assignments.
        assert_eq!(
            FactorialArm::ArmAFrozenZen7.hip0311_track(),
            Hip0311Track::WeightOnly
        );
        assert!(!FactorialArm::ArmAFrozenZen7.hmem_enabled());
        assert!(!FactorialArm::ArmAFrozenZen7.ple_enabled());
        assert!(!FactorialArm::ArmAFrozenZen7.ttt_enabled());

        for arm in [
            FactorialArm::ArmBConventionalRag,
            FactorialArm::ArmCWitnessedHmem,
            FactorialArm::ArmDWitnessedHmemBoundedTtt,
            FactorialArm::ArmEWitnessedHmemCertifiedOverlays,
        ] {
            assert_eq!(arm.hip0311_track(), Hip0311Track::AdaptiveZen8);
        }
        assert!(!FactorialArm::ArmBConventionalRag.hmem_enabled());
        assert!(FactorialArm::ArmCWitnessedHmem.hmem_enabled());
        assert!(!FactorialArm::ArmCWitnessedHmem.ttt_enabled());
        assert!(FactorialArm::ArmDWitnessedHmemBoundedTtt.ttt_enabled());
        assert!(!FactorialArm::ArmDWitnessedHmemBoundedTtt.certified_overlays_enabled());
        assert!(FactorialArm::ArmEWitnessedHmemCertifiedOverlays.certified_overlays_enabled());

        let cfg = RsiFactorialConfig::confirmatory_default("study-separated");
        let n = 12;

        // Valid separated panels pass.
        let mut wo = SeparatedTrackPanel::empty(Hip0311Track::WeightOnly);
        wo.enso_swe.push(EnsoSweScore {
            arm: FactorialArm::ArmAFrozenZen7,
            track: Hip0311Track::WeightOnly,
            resolved_count: 60,
            total_tasks: 100,
            resolve_rate_pct: 60.0,
            per_seed_rates_pct: vec![60.0; n],
        });
        wo.zen_rsi_lcb.push(ZenRsiLcbScore {
            arm: FactorialArm::ArmAFrozenZen7,
            track: Hip0311Track::WeightOnly,
            lcb_score_pct: 58.0,
            observed_score_pct: 61.0,
            retention_delta_pp: 0.0,
            per_seed_lcb_pct: vec![58.0; n],
        });
        wo.kai_decision.push(KaiDecisionScore {
            arm: FactorialArm::ArmAFrozenZen7,
            track: Hip0311Track::WeightOnly,
            brier_score: 0.09,
            abstention_rate_pct: 6.0,
            false_formal_promotions: 0,
            per_seed_accuracy_pct: vec![91.0; n],
        });

        let mut ad = SeparatedTrackPanel::empty(Hip0311Track::AdaptiveZen8);
        ad.enso_swe.push(EnsoSweScore {
            arm: FactorialArm::ArmEWitnessedHmemCertifiedOverlays,
            track: Hip0311Track::AdaptiveZen8,
            resolved_count: 72,
            total_tasks: 100,
            resolve_rate_pct: 72.0,
            per_seed_rates_pct: (0..n).map(|i| 70.0 + (i as f64) * 0.3).collect(),
        });

        let report = SeparatedFactorialBenchReport::build(cfg.clone(), wo.clone(), ad.clone())
            .expect("valid separated panels must succeed");
        assert!(report.power_assessment.confirmatory);
        assert_eq!(report.schema, RSI_FACTORIAL_REPORT_SCHEMA);

        // Evaluate confirmatory comparison on EnsoSwe separately -> reaches Holm-adjusted significance!
        let cmp = evaluate_factorial_comparisons(
            &cfg,
            ScoreFamily::EnsoSwe,
            &[(
                FactorialArm::ArmAFrozenZen7,
                &report.weight_only_panel.enso_swe[0].per_seed_rates_pct,
                FactorialArm::ArmEWitnessedHmemCertifiedOverlays,
                &report.adaptive_zen8_panel.enso_swe[0].per_seed_rates_pct,
            )],
        )
        .unwrap();
        assert_eq!(cmp.len(), 1);
        assert!(cmp[0].confirmatory);
        assert!(cmp[0].statistically_significant);
        assert!((cmp[0].permutation.p_value - 2.0 / 4096.0).abs() < 1e-15);

        // Stitched panel violation: placing Arm E (AdaptiveZen8) inside WeightOnly panel fails closed!
        let mut stitched_wo = wo;
        stitched_wo.enso_swe.push(EnsoSweScore {
            arm: FactorialArm::ArmEWitnessedHmemCertifiedOverlays,
            track: Hip0311Track::AdaptiveZen8,
            resolved_count: 72,
            total_tasks: 100,
            resolve_rate_pct: 72.0,
            per_seed_rates_pct: vec![72.0; n],
        });
        assert!(SeparatedFactorialBenchReport::build(cfg, stitched_wo, ad).is_err());
    }
}
