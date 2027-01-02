//! Zen 8 M3 `RsiFactorialRunner` — Execution-Ready 5-Arm Confirmatory RSI Harness.
//!
//! Executes Arms A–E (`FrozenZen7`, `ConventionalRag`, `WitnessedHmem`, `WitnessedHmemTtt`,
//! `WitnessedHmemCertifiedOverlays`) across `n >= 12` paired seeds in [`StudyMode::Confirmatory`]
//! (or `n >= 5` explicitly flagged [`StudyMode::ExploratoryScreening`]), enforcing:
//! - `no_dflash = true` and strict HIP-0311 `weight_only` vs `adaptive_zen8` separation,
//! - matched compute budgets identically across all 5 arms,
//! - real `K_0` atomic commit/rollback via [`WitnessedStateStore`] on Arms C–E,
//! - strictly separate **Enso SWE**, **Zen RSI-LCB**, and **Kai Decision** scorecards,
//! - exact `2^n` paired sign-flip permutation p-values + Holm–Bonferroni FWER adjustment
//!   for every arm vs Arm A (`FrozenZen7`) and every witnessed arm vs Arm B (`ConventionalRag`),
//! - all 5 required evaluation dimensions (held-out capability, retention/non-regression,
//!   unrelated-task transfer, verification latency/storage overhead, `0` invariant regressions),
//! - canonical SHA-256 + FIPS 204 `ML-DSA-65` signed Science Ledger receipt
//!   (`hanzo.rsi.factorial_receipt.v1`).

use std::collections::BTreeMap;
use std::time::Instant;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use super::factorial::{
    evaluate_factorial_comparisons, EnsoSweScore, FactorialArm, FactorialComparisonResult,
    FactorialPowerAssessment, Hip0311Track, KaiDecisionScore, RsiFactorialConfig, ScoreFamily,
    SeparatedFactorialBenchReport, SeparatedTrackPanel, ZenRsiLcbScore,
};
use super::witness_arms::{
    derive_mldsa65_verifying_key_hex, sha256_hex, sign_mldsa65_envelope, verify_mldsa65_envelope,
    CandidateTransition, MlDsa65Envelope, RootKernelPin, TransitionAuditRecord,
    WitnessedStateStore, MLDSA65_RSI_RECEIPT_DOMAIN,
};

/// Canonical Science Ledger receipt schema emitted by [`RsiFactorialRunner`].
pub const RSI_FACTORIAL_RECEIPT_SCHEMA: &str = "hanzo.rsi.factorial_receipt.v1";

/// Matched compute budget enforced identically across all 5 arms per seed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComputeBudget {
    pub max_tokens_per_seed: u64,
    pub max_wall_ms_per_seed: u64,
    pub max_usd_micros_per_seed: u64,
}

impl Default for ComputeBudget {
    fn default() -> Self {
        Self {
            max_tokens_per_seed: 250_000,
            max_wall_ms_per_seed: 120_000,
            max_usd_micros_per_seed: 5_000_000,
        }
    }
}

/// Measured outputs from evaluating one `(arm, seed)` cell under matched [`ComputeBudget`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeedArmObservation {
    pub arm: FactorialArm,
    pub seed: u64,
    // Score family 1: Enso SWE (never conflated)
    pub enso_resolved_count: usize,
    pub enso_total_tasks: usize,
    pub enso_resolve_rate_pct: f64,
    // Score family 2: Zen RSI-LCB (never conflated)
    pub zen_lcb_pct: f64,
    pub zen_observed_pct: f64,
    pub retention_delta_pp: f64,
    // Score family 3: Kai Decision (never conflated)
    pub kai_accuracy_pct: f64,
    pub kai_brier_score: f64,
    pub kai_abstention_rate_pct: f64,
    pub kai_false_formal_promotions: usize,
    // Five required dimensions
    pub held_out_capability_pct: f64,
    pub unrelated_task_transfer_pct: f64,
    pub storage_overhead_bytes: u64,
    // Matched compute telemetry
    pub tokens_used: u64,
    pub wall_ms: u64,
    pub usd_micros: u64,
    // Candidate state transitions checked atomically by K_0 (Arms C, D, E)
    pub transitions: Vec<CandidateTransition>,
}

/// Pluggable evaluator invoked by [`RsiFactorialRunner`] for each `(arm, seed)` cell.
///
/// Implementations using deterministic fixtures MUST return `is_synthetic_harness() == true`
/// so Science Ledger receipts never mislabel harness proofs as live neural weight runs.
pub trait ArmEvaluator: Send + Sync {
    fn is_synthetic_harness(&self) -> bool;
    fn evaluator_label(&self) -> &str;
    fn evaluate_arm_seed(
        &self,
        arm: FactorialArm,
        seed: u64,
        budget: &ComputeBudget,
        k0_pin: &RootKernelPin,
        prover_ci_seed: &[u8; 32],
    ) -> Result<SeedArmObservation>;
}

/// Five-dimension summary for one arm across all `n` paired seeds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArmFiveDimensionSummary {
    pub arm: FactorialArm,
    pub arm_code: String,
    pub track: Hip0311Track,
    /// Dimension 1: Mean held-out capability score (%).
    pub held_out_capability_mean_pct: f64,
    /// Dimension 2: Worst-case retention delta across all seeds (percentage points).
    pub min_retention_delta_pp: f64,
    /// Dimension 3: Mean unrelated-task transfer score (%).
    pub unrelated_task_transfer_mean_pct: f64,
    /// Dimension 4a: Mean K_0 cryptographic & witness verification latency (microseconds).
    pub mean_verification_latency_us: f64,
    /// Dimension 4b: Mean storage overhead (bytes).
    pub mean_storage_overhead_bytes: f64,
    /// Dimension 5: Atomic K_0 transition & zero-regression invariant counters.
    pub committed_transitions: usize,
    pub rejected_transitions: usize,
    pub verified_rollbacks: usize,
    pub invariant_regressions: usize,
    pub final_state_root_sha256: String,
    pub total_tokens_used: u64,
    pub total_wall_ms: u64,
    pub total_usd_micros: u64,
}

/// Separate pairwise Holm-Bonferroni comparison tables (vs Arm A and vs Arm B) per score family.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoreFamilyComparisons {
    pub enso_swe_vs_arm_a: Vec<FactorialComparisonResult>,
    pub zen_rsi_lcb_vs_arm_a: Vec<FactorialComparisonResult>,
    pub kai_decision_vs_arm_a: Vec<FactorialComparisonResult>,
    pub enso_swe_vs_arm_b: Vec<FactorialComparisonResult>,
    pub zen_rsi_lcb_vs_arm_b: Vec<FactorialComparisonResult>,
    pub kai_decision_vs_arm_b: Vec<FactorialComparisonResult>,
}

/// Canonical Science Ledger receipt (`hanzo.rsi.factorial_receipt.v1`) emitted by [`RsiFactorialRunner`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RsiFactorialReceipt {
    pub schema: String,
    pub receipt_id: String,
    pub evaluator_label: String,
    /// Explicitly `true` for deterministic reference harness proofs; `false` ONLY for real neural runs.
    pub synthetic_harness: bool,
    pub checkpoint_id: String,
    pub checkpoint_sha256: String,
    pub root_kernel_pin: RootKernelPin,
    pub compute_budget: ComputeBudget,
    pub power_assessment: FactorialPowerAssessment,
    pub separated_report: SeparatedFactorialBenchReport,
    pub five_dimensions: Vec<ArmFiveDimensionSummary>,
    pub comparisons: ScoreFamilyComparisons,
    pub transition_audits: Vec<TransitionAuditRecord>,
    pub total_invariant_regressions: usize,
    pub payload_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mldsa65_signature: Option<MlDsa65Envelope>,
}

impl RsiFactorialReceipt {
    /// Computes deterministic SHA-256 over the canonical receipt payload (excluding digest & signature).
    pub fn compute_payload_sha256(&self) -> Result<String> {
        let mut stripped = self.clone();
        stripped.payload_sha256.clear();
        stripped.mldsa65_signature = None;
        let bytes = serde_json::to_vec(&stripped)?;
        Ok(sha256_hex(&bytes))
    }

    /// Verifies that `payload_sha256` matches the receipt body.
    pub fn verify_payload_sha256(&self) -> Result<bool> {
        Ok(self.payload_sha256 == self.compute_payload_sha256()?)
    }

    /// Verifies the attached FIPS 204 `ML-DSA-65` signature over `payload_sha256`.
    pub fn verify_mldsa65(&self, expected_pubkey_hex: Option<&str>) -> Result<()> {
        if !self.verify_payload_sha256()? {
            bail!("RsiFactorialReceipt payload_sha256 mismatch (tampered receipt)");
        }
        let env = self
            .mldsa65_signature
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("RsiFactorialReceipt missing ML-DSA-65 signature"))?;
        verify_mldsa65_envelope(
            env,
            MLDSA65_RSI_RECEIPT_DOMAIN,
            self.payload_sha256.as_bytes(),
            expected_pubkey_hex,
        )
    }
}

/// Execution-ready 5-arm paired factorial RSI runner with strict HIP-0311, `K_0`, and power enforcement.
pub struct RsiFactorialRunner {
    pub config: RsiFactorialConfig,
    pub checkpoint_id: String,
    pub checkpoint_sha256: String,
    pub compute_budget: ComputeBudget,
    pub root_kernel_pin: RootKernelPin,
    pub prover_ci_seed: [u8; 32],
    pub receipt_signing_seed: [u8; 32],
}

impl RsiFactorialRunner {
    pub fn new(
        config: RsiFactorialConfig,
        checkpoint_id: impl Into<String>,
        checkpoint_sha256: impl Into<String>,
        compute_budget: ComputeBudget,
        prover_ci_seed: [u8; 32],
        receipt_signing_seed: [u8; 32],
    ) -> Self {
        Self {
            config,
            checkpoint_id: checkpoint_id.into(),
            checkpoint_sha256: checkpoint_sha256.into(),
            compute_budget,
            root_kernel_pin: RootKernelPin::canonical(),
            prover_ci_seed,
            receipt_signing_seed,
        }
    }

    /// Executes all configured arms across all paired seeds, enforces matched compute & `K_0`
    /// atomic state transitions, computes exact `2^n` sign-flip + Holm–Bonferroni comparisons,
    /// and emits a signed `hanzo.rsi.factorial_receipt.v1` Science Ledger receipt.
    pub fn run<E: ArmEvaluator>(&self, evaluator: &E) -> Result<RsiFactorialReceipt> {
        let power_assessment = self.config.validate()?;
        if !crate::learning::format::is_valid_sha256_hex(&self.checkpoint_sha256)
            || self.checkpoint_sha256.bytes().all(|b| b == b'0')
        {
            bail!(
                "invalid checkpoint_sha256 `{}` (must be real non-zero 64-hex SHA-256)",
                self.checkpoint_sha256
            );
        }

        let ci_pubkey_hex = derive_mldsa65_verifying_key_hex(&self.prover_ci_seed);
        let mut weight_only_panel = SeparatedTrackPanel::empty(Hip0311Track::WeightOnly);
        let mut adaptive_zen8_panel = SeparatedTrackPanel::empty(Hip0311Track::AdaptiveZen8);
        let mut five_dimensions = Vec::with_capacity(self.config.arms.len());
        let mut all_audits = Vec::new();
        let mut per_arm_enso: BTreeMap<FactorialArm, Vec<f64>> = BTreeMap::new();
        let mut per_arm_zen: BTreeMap<FactorialArm, Vec<f64>> = BTreeMap::new();
        let mut per_arm_kai: BTreeMap<FactorialArm, Vec<f64>> = BTreeMap::new();

        for &arm in &self.config.arms {
            let track = arm.hip0311_track();
            let mut store = WitnessedStateStore::new(
                &format!("{}:{}", self.config.study_id, arm.code()),
                self.root_kernel_pin.clone(),
                ci_pubkey_hex.clone(),
            );

            let n = self.config.paired_seeds.len();
            let mut enso_rates = Vec::with_capacity(n);
            let mut zen_lcbs = Vec::with_capacity(n);
            let mut kai_accs = Vec::with_capacity(n);
            let mut total_enso_resolved = 0usize;
            let mut total_enso_tasks = 0usize;
            let mut zen_obs_sum = 0.0_f64;
            let mut retention_sum = 0.0_f64;
            let mut min_retention_delta = f64::INFINITY;
            let mut kai_brier_sum = 0.0_f64;
            let mut kai_abstain_sum = 0.0_f64;
            let mut kai_false_formal_total = 0usize;
            let mut held_out_sum = 0.0_f64;
            let mut transfer_sum = 0.0_f64;
            let mut storage_sum = 0u64;
            let mut verify_us_sum = 0u64;
            let mut total_tokens = 0u64;
            let mut total_wall_ms = 0u64;
            let mut total_usd_micros = 0u64;
            let mut committed = 0usize;

            for &seed in &self.config.paired_seeds {
                let obs = evaluator.evaluate_arm_seed(
                    arm,
                    seed,
                    &self.compute_budget,
                    &self.root_kernel_pin,
                    &self.prover_ci_seed,
                )?;
                if obs.arm != arm || obs.seed != seed {
                    bail!(
                        "evaluator returned mismatched (arm={}, seed={}) for expected ({}, {})",
                        obs.arm.code(),
                        obs.seed,
                        arm.code(),
                        seed
                    );
                }
                // Enforce matched compute budget fail-closed.
                if obs.tokens_used > self.compute_budget.max_tokens_per_seed
                    || obs.wall_ms > self.compute_budget.max_wall_ms_per_seed
                    || obs.usd_micros > self.compute_budget.max_usd_micros_per_seed
                {
                    bail!(
                        "arm {} seed {seed} exceeded matched ComputeBudget (tokens={}/{}, wall_ms={}/{}, usd_micros={}/{})",
                        arm.code(),
                        obs.tokens_used,
                        self.compute_budget.max_tokens_per_seed,
                        obs.wall_ms,
                        self.compute_budget.max_wall_ms_per_seed,
                        obs.usd_micros,
                        self.compute_budget.max_usd_micros_per_seed,
                    );
                }
                if obs.kai_false_formal_promotions > 0 {
                    bail!(
                        "arm {} seed {seed} recorded {} false formal promotions (Kai boundary violation)",
                        arm.code(),
                        obs.kai_false_formal_promotions
                    );
                }

                // Execute real K_0 verification + atomic commit/rollback for every candidate transition.
                let t0 = Instant::now();
                for cand in &obs.transitions {
                    let rec = store.apply_transition_atomic(cand);
                    if rec.admitted {
                        committed += 1;
                    }
                    all_audits.push(rec);
                }
                verify_us_sum += t0.elapsed().as_micros() as u64;

                enso_rates.push(obs.enso_resolve_rate_pct);
                zen_lcbs.push(obs.zen_lcb_pct);
                kai_accs.push(obs.kai_accuracy_pct);
                total_enso_resolved += obs.enso_resolved_count;
                total_enso_tasks += obs.enso_total_tasks;
                zen_obs_sum += obs.zen_observed_pct;
                retention_sum += obs.retention_delta_pp;
                min_retention_delta = min_retention_delta.min(obs.retention_delta_pp);
                kai_brier_sum += obs.kai_brier_score;
                kai_abstain_sum += obs.kai_abstention_rate_pct;
                kai_false_formal_total += obs.kai_false_formal_promotions;
                held_out_sum += obs.held_out_capability_pct;
                transfer_sum += obs.unrelated_task_transfer_pct;
                storage_sum += obs.storage_overhead_bytes;
                total_tokens += obs.tokens_used;
                total_wall_ms += obs.wall_ms;
                total_usd_micros += obs.usd_micros;
            }

            let nf = n as f64;
            let enso_mean = enso_rates.iter().sum::<f64>() / nf;
            let zen_lcb_mean = zen_lcbs.iter().sum::<f64>() / nf;
            let enso_score = EnsoSweScore {
                arm,
                track,
                resolved_count: total_enso_resolved,
                total_tasks: total_enso_tasks,
                resolve_rate_pct: enso_mean,
                per_seed_rates_pct: enso_rates.clone(),
            };
            let zen_score = ZenRsiLcbScore {
                arm,
                track,
                lcb_score_pct: zen_lcb_mean,
                observed_score_pct: zen_obs_sum / nf,
                retention_delta_pp: retention_sum / nf,
                per_seed_lcb_pct: zen_lcbs.clone(),
            };
            let kai_score = KaiDecisionScore {
                arm,
                track,
                brier_score: kai_brier_sum / nf,
                abstention_rate_pct: kai_abstain_sum / nf,
                false_formal_promotions: kai_false_formal_total,
                per_seed_accuracy_pct: kai_accs.clone(),
            };

            let target_panel = match track {
                Hip0311Track::WeightOnly => &mut weight_only_panel,
                Hip0311Track::AdaptiveZen8 => &mut adaptive_zen8_panel,
            };
            target_panel.enso_swe.push(enso_score);
            target_panel.zen_rsi_lcb.push(zen_score);
            target_panel.kai_decision.push(kai_score);

            per_arm_enso.insert(arm, enso_rates);
            per_arm_zen.insert(arm, zen_lcbs);
            per_arm_kai.insert(arm, kai_accs);

            five_dimensions.push(ArmFiveDimensionSummary {
                arm,
                arm_code: arm.code().to_string(),
                track,
                held_out_capability_mean_pct: held_out_sum / nf,
                min_retention_delta_pp: if min_retention_delta.is_finite() {
                    min_retention_delta
                } else {
                    0.0
                },
                unrelated_task_transfer_mean_pct: transfer_sum / nf,
                mean_verification_latency_us: verify_us_sum as f64 / nf,
                mean_storage_overhead_bytes: storage_sum as f64 / nf,
                committed_transitions: committed,
                rejected_transitions: store.rejected_transitions,
                verified_rollbacks: store.verified_rollbacks,
                invariant_regressions: store.invariant_regressions,
                final_state_root_sha256: store.state_root_sha256,
                total_tokens_used: total_tokens,
                total_wall_ms,
                total_usd_micros,
            });
        }

        let separated_report = SeparatedFactorialBenchReport::build(
            self.config.clone(),
            weight_only_panel,
            adaptive_zen8_panel,
        )?;

        let comparisons = build_comparisons(
            &self.config,
            &per_arm_enso,
            &per_arm_zen,
            &per_arm_kai,
        )?;

        let total_invariant_regressions = five_dimensions
            .iter()
            .map(|d| d.invariant_regressions)
            .sum();

        let receipt_id = format!(
            "sci:rsi:factorial:{}:{}",
            self.config.study_id,
            &self.checkpoint_sha256[..12]
        );
        let mut receipt = RsiFactorialReceipt {
            schema: RSI_FACTORIAL_RECEIPT_SCHEMA.to_string(),
            receipt_id,
            evaluator_label: evaluator.evaluator_label().to_string(),
            synthetic_harness: evaluator.is_synthetic_harness(),
            checkpoint_id: self.checkpoint_id.clone(),
            checkpoint_sha256: self.checkpoint_sha256.clone(),
            root_kernel_pin: self.root_kernel_pin.clone(),
            compute_budget: self.compute_budget,
            power_assessment,
            separated_report,
            five_dimensions,
            comparisons,
            transition_audits: all_audits,
            total_invariant_regressions,
            payload_sha256: String::new(),
            mldsa65_signature: None,
        };
        receipt.payload_sha256 = receipt.compute_payload_sha256()?;
        receipt.mldsa65_signature = Some(sign_mldsa65_envelope(
            MLDSA65_RSI_RECEIPT_DOMAIN,
            receipt.payload_sha256.as_bytes(),
            &self.receipt_signing_seed,
        )?);
        Ok(receipt)
    }
}

fn build_family_vs_baseline(
    config: &RsiFactorialConfig,
    family: ScoreFamily,
    scores: &BTreeMap<FactorialArm, Vec<f64>>,
    baseline: FactorialArm,
    candidates: &[FactorialArm],
) -> Result<Vec<FactorialComparisonResult>> {
    let Some(base_vec) = scores.get(&baseline) else {
        return Ok(Vec::new());
    };
    let mut pairs = Vec::new();
    for &cand in candidates {
        if cand != baseline {
            if let Some(cand_vec) = scores.get(&cand) {
                pairs.push((baseline, base_vec.as_slice(), cand, cand_vec.as_slice()));
            }
        }
    }
    if pairs.is_empty() {
        return Ok(Vec::new());
    }
    evaluate_factorial_comparisons(config, family, &pairs)
}

fn build_comparisons(
    config: &RsiFactorialConfig,
    enso: &BTreeMap<FactorialArm, Vec<f64>>,
    zen: &BTreeMap<FactorialArm, Vec<f64>>,
    kai: &BTreeMap<FactorialArm, Vec<f64>>,
) -> Result<ScoreFamilyComparisons> {
    let vs_a_arms = [
        FactorialArm::ArmBConventionalRag,
        FactorialArm::ArmCWitnessedHmem,
        FactorialArm::ArmDWitnessedHmemBoundedTtt,
        FactorialArm::ArmEWitnessedHmemCertifiedOverlays,
    ];
    let vs_b_arms = [
        FactorialArm::ArmCWitnessedHmem,
        FactorialArm::ArmDWitnessedHmemBoundedTtt,
        FactorialArm::ArmEWitnessedHmemCertifiedOverlays,
    ];
    Ok(ScoreFamilyComparisons {
        enso_swe_vs_arm_a: build_family_vs_baseline(
            config,
            ScoreFamily::EnsoSwe,
            enso,
            FactorialArm::ArmAFrozenZen7,
            &vs_a_arms,
        )?,
        zen_rsi_lcb_vs_arm_a: build_family_vs_baseline(
            config,
            ScoreFamily::ZenRsiLcb,
            zen,
            FactorialArm::ArmAFrozenZen7,
            &vs_a_arms,
        )?,
        kai_decision_vs_arm_a: build_family_vs_baseline(
            config,
            ScoreFamily::KaiDecision,
            kai,
            FactorialArm::ArmAFrozenZen7,
            &vs_a_arms,
        )?,
        enso_swe_vs_arm_b: build_family_vs_baseline(
            config,
            ScoreFamily::EnsoSwe,
            enso,
            FactorialArm::ArmBConventionalRag,
            &vs_b_arms,
        )?,
        zen_rsi_lcb_vs_arm_b: build_family_vs_baseline(
            config,
            ScoreFamily::ZenRsiLcb,
            zen,
            FactorialArm::ArmBConventionalRag,
            &vs_b_arms,
        )?,
        kai_decision_vs_arm_b: build_family_vs_baseline(
            config,
            ScoreFamily::KaiDecision,
            kai,
            FactorialArm::ArmBConventionalRag,
            &vs_b_arms,
        )?,
    })
}
