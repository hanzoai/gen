//! Multi-stage external promotion gate (`StageGateEvaluator`) and
//! content-addressed SHA-256 `GateReceipt` emitter.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::wsp::math::hex_encode;

use super::archive::hypothesis_fingerprint;
use super::boundary::{hash_f64, hash_str, normalize_surface, ImmutableBoundary};

pub const GATE_RECEIPT_SCHEMA_VERSION: &str = "hanzo.gen.mugen.gate_receipt.v1";

fn default_spectral_norm_ratio() -> f64 {
    1.0
}

fn default_domain() -> String {
    "general".to_string()
}

/// Evaluation telemetry for a single bounded-evolution candidate submitted to the stage gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateCandidate {
    pub candidate_id: String,
    #[serde(default = "default_domain")]
    pub domain: String,
    #[serde(default)]
    pub parent_id: Option<String>,
    pub proposer_id: String,
    pub verifier_id: String,
    #[serde(default)]
    pub hypothesis_id: Option<String>,
    #[serde(default)]
    pub hypothesis_summary: Option<String>,
    #[serde(default)]
    pub hypothesis_seq: Option<u64>,
    #[serde(default)]
    pub run_seq: u64,
    /// Optional content digest of the evidence/dataset supporting this attempt.
    /// Used by `QdArchive` to allow re-testing a falsified hypothesis only when new evidence exists.
    #[serde(default)]
    pub evidence_digest: Option<String>,
    /// Parameter or harness surfaces touched by this candidate.
    #[serde(default)]
    pub touched_surfaces: Vec<String>,
    /// L2 norm of the candidate delta perturbation.
    pub delta_l2_norm: f64,
    /// Spectral norm ratio relative to baseline (`1.0` = unchanged).
    #[serde(default = "default_spectral_norm_ratio")]
    pub spectral_norm_ratio: f64,
    /// Compute budget consumed (e.g., accelerator-seconds).
    pub compute_budget_used: f64,
    /// Monetary cost incurred in USD.
    pub cost_usd: f64,
    /// Warm inference latency overhead percentage.
    #[serde(default)]
    pub warm_latency_overhead_pct: f64,
    /// Maximum absolute output/logit diff when the candidate patch is disabled (`0.0` = bit-exact).
    #[serde(default)]
    pub disabled_max_abs_diff: f64,
    /// Result of the immutable external verifier suite.
    pub external_verifier_passed: bool,
    /// Held-out dev score achieved by this candidate (e.g., in `[0.0, 1.0]`).
    pub heldout_dev_score: f64,
    /// Held-out dev improvement over the parent/baseline.
    pub heldout_dev_gain: f64,
    /// Foundational capability retention ratio in `[0.0, 1.0]`.
    pub foundational_retention: f64,
    /// Maximum observed retention drop in percentage points across open benchmarks.
    #[serde(default)]
    pub max_retention_drop_pp: f64,
    /// Whether an independent replication run confirmed the candidate result.
    pub replicated_independently: bool,
    /// Number of independent replications completed.
    #[serde(default)]
    pub replication_count: u32,
}

impl GateCandidate {
    /// Deterministic SHA-256 digest of all candidate inputs.
    pub fn inputs_sha256(&self) -> String {
        let mut h = Sha256::new();
        hash_str(&mut h, "hanzo.gen.mugen.candidate.v1");
        hash_str(&mut h, self.candidate_id.trim());
        hash_str(&mut h, &normalize_surface(&self.domain));
        hash_str(&mut h, self.parent_id.as_deref().unwrap_or("").trim());
        hash_str(&mut h, self.proposer_id.trim());
        hash_str(&mut h, self.verifier_id.trim());
        hash_str(&mut h, self.hypothesis_id.as_deref().unwrap_or("").trim());
        hash_str(
            &mut h,
            self.hypothesis_summary.as_deref().unwrap_or("").trim(),
        );
        h.update([u8::from(self.hypothesis_seq.is_some())]);
        h.update(self.hypothesis_seq.unwrap_or(0).to_le_bytes());
        h.update(self.run_seq.to_le_bytes());
        hash_str(&mut h, self.evidence_digest.as_deref().unwrap_or("").trim());

        let mut surfaces: Vec<String> = self
            .touched_surfaces
            .iter()
            .map(|s| normalize_surface(s))
            .collect();
        surfaces.sort();
        h.update((surfaces.len() as u64).to_le_bytes());
        for s in &surfaces {
            hash_str(&mut h, s);
        }

        hash_f64(&mut h, self.delta_l2_norm);
        hash_f64(&mut h, self.spectral_norm_ratio);
        hash_f64(&mut h, self.compute_budget_used);
        hash_f64(&mut h, self.cost_usd);
        hash_f64(&mut h, self.warm_latency_overhead_pct);
        hash_f64(&mut h, self.disabled_max_abs_diff);
        h.update([u8::from(self.external_verifier_passed)]);
        hash_f64(&mut h, self.heldout_dev_score);
        hash_f64(&mut h, self.heldout_dev_gain);
        hash_f64(&mut h, self.foundational_retention);
        hash_f64(&mut h, self.max_retention_drop_pp);
        h.update([u8::from(self.replicated_independently)]);
        h.update(self.replication_count.to_le_bytes());

        hex_encode(&h.finalize())
    }

    /// Canonical hypothesis fingerprint derived from domain, hypothesis identifier/summary, and surfaces.
    pub fn canonical_hypothesis_fingerprint(&self) -> String {
        hypothesis_fingerprint(
            &self.domain,
            self.hypothesis_id.as_deref(),
            self.hypothesis_summary.as_deref(),
            &self.touched_surfaces,
        )
    }
}

/// Ordered stages of the external promotion gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GateStage {
    /// Stage A: spectral/norm bounds, compute/cost budget, latency/parity, non-self-modification.
    StageASpectralBudget,
    /// Stage B: external verifier pass & held-out dev gain threshold.
    StageBHeldoutDevGain,
    /// Stage C: foundational retention floor & independent replication/verifier separation.
    StageCRetentionReplication,
}

impl GateStage {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::StageASpectralBudget => "stage_a_spectral_budget",
            Self::StageBHeldoutDevGain => "stage_b_heldout_dev_gain",
            Self::StageCRetentionReplication => "stage_c_retention_replication",
        }
    }
}

/// Deterministic promotion verdict emitted by [`StageGateEvaluator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GateVerdict {
    Promote,
    Rollback,
}

impl GateVerdict {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Promote => "promote",
            Self::Rollback => "rollback",
        }
    }
}

/// Per-stage audit outcome recorded inside [`GateReceipt`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageResult {
    pub stage: GateStage,
    pub passed: bool,
    pub reason_codes: Vec<String>,
}

/// Content-addressed JSON receipt recording an auditable promotion or rollback decision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GateReceipt {
    pub schema_version: String,
    pub candidate_id: String,
    pub domain: String,
    pub parent_id: Option<String>,
    pub hypothesis_fingerprint: String,
    pub boundary_sha256: String,
    pub inputs_sha256: String,
    pub verdict: GateVerdict,
    pub first_failed_stage: Option<GateStage>,
    pub stage_results: Vec<StageResult>,
    pub reason_codes: Vec<String>,
    pub receipt_sha256: String,
}

impl GateReceipt {
    /// Compute the deterministic SHA-256 content address for a receipt's fields.
    pub fn compute_receipt_sha256(&self) -> String {
        let mut h = Sha256::new();
        hash_str(&mut h, &self.schema_version);
        hash_str(&mut h, &self.candidate_id);
        hash_str(&mut h, &self.domain);
        hash_str(&mut h, self.parent_id.as_deref().unwrap_or(""));
        hash_str(&mut h, &self.hypothesis_fingerprint);
        hash_str(&mut h, &self.boundary_sha256);
        hash_str(&mut h, &self.inputs_sha256);
        hash_str(&mut h, self.verdict.as_str());
        hash_str(
            &mut h,
            self.first_failed_stage
                .map(|s| s.as_str())
                .unwrap_or("none"),
        );

        h.update((self.stage_results.len() as u64).to_le_bytes());
        for sr in &self.stage_results {
            hash_str(&mut h, sr.stage.as_str());
            h.update([u8::from(sr.passed)]);
            h.update((sr.reason_codes.len() as u64).to_le_bytes());
            for code in &sr.reason_codes {
                hash_str(&mut h, code);
            }
        }

        h.update((self.reason_codes.len() as u64).to_le_bytes());
        for code in &self.reason_codes {
            hash_str(&mut h, code);
        }

        hex_encode(&h.finalize())
    }

    /// Verify internal consistency and content-addressed SHA-256 integrity of this receipt.
    pub fn verify_self(&self) -> Result<()> {
        if self.schema_version != GATE_RECEIPT_SCHEMA_VERSION {
            bail!(
                "unsupported receipt schema_version '{}' (expected '{GATE_RECEIPT_SCHEMA_VERSION}')",
                self.schema_version
            );
        }
        let expected_verdict = if self.reason_codes.is_empty()
            && self.stage_results.iter().all(|s| s.passed)
        {
            GateVerdict::Promote
        } else {
            GateVerdict::Rollback
        };
        if self.verdict != expected_verdict {
            bail!(
                "receipt verdict '{}' disagrees with stage outcomes (expected '{}')",
                self.verdict.as_str(),
                expected_verdict.as_str()
            );
        }
        let recomputed = self.compute_receipt_sha256();
        if recomputed != self.receipt_sha256 {
            bail!(
                "gate receipt SHA-256 mismatch: expected {}, computed {recomputed}",
                self.receipt_sha256
            );
        }
        Ok(())
    }

    /// Verify receipt integrity AND exact cryptographic binding to boundary + candidate inputs.
    pub fn verify_against(
        &self,
        boundary: &ImmutableBoundary,
        candidate: &GateCandidate,
    ) -> Result<()> {
        self.verify_self()?;
        let b_digest = boundary.sha256_digest();
        if b_digest != self.boundary_sha256 {
            bail!(
                "receipt boundary_sha256 mismatch: receipt has {}, boundary has {b_digest}",
                self.boundary_sha256
            );
        }
        let c_digest = candidate.inputs_sha256();
        if c_digest != self.inputs_sha256 {
            bail!(
                "receipt inputs_sha256 mismatch: receipt has {}, candidate has {c_digest}",
                self.inputs_sha256
            );
        }
        Ok(())
    }
}

/// Deterministic multi-stage promotion evaluator bound to an [`ImmutableBoundary`].
#[derive(Debug, Clone)]
pub struct StageGateEvaluator {
    boundary: ImmutableBoundary,
    boundary_sha256: String,
}

impl StageGateEvaluator {
    /// Construct an evaluator after fail-closed validation of `boundary`.
    pub fn new(boundary: ImmutableBoundary) -> Result<Self> {
        boundary.validate()?;
        let boundary_sha256 = boundary.sha256_digest();
        Ok(Self {
            boundary,
            boundary_sha256,
        })
    }

    /// Construct an evaluator using [`ImmutableBoundary::strict_default`].
    pub fn strict_default() -> Self {
        let boundary = ImmutableBoundary::strict_default();
        let boundary_sha256 = boundary.sha256_digest();
        Self {
            boundary,
            boundary_sha256,
        }
    }

    pub fn boundary(&self) -> &ImmutableBoundary {
        &self.boundary
    }

    pub fn boundary_sha256(&self) -> &str {
        &self.boundary_sha256
    }

    /// Evaluate Stage A -> Stage B -> Stage C deterministically and emit a content-addressed [`GateReceipt`].
    pub fn evaluate(&self, candidate: &GateCandidate) -> GateReceipt {
        let stage_a = self.evaluate_stage_a(candidate);
        let stage_b = self.evaluate_stage_b(candidate);
        let stage_c = self.evaluate_stage_c(candidate);

        let stage_results = vec![stage_a, stage_b, stage_c];
        let first_failed_stage = stage_results
            .iter()
            .find(|s| !s.passed)
            .map(|s| s.stage);

        let mut reason_codes: Vec<String> = stage_results
            .iter()
            .flat_map(|s| s.reason_codes.iter().cloned())
            .collect();
        reason_codes.sort();
        reason_codes.dedup();

        let verdict = if reason_codes.is_empty() {
            GateVerdict::Promote
        } else {
            GateVerdict::Rollback
        };

        let mut receipt = GateReceipt {
            schema_version: GATE_RECEIPT_SCHEMA_VERSION.to_string(),
            candidate_id: candidate.candidate_id.trim().to_string(),
            domain: normalize_surface(&candidate.domain),
            parent_id: candidate
                .parent_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned),
            hypothesis_fingerprint: candidate.canonical_hypothesis_fingerprint(),
            boundary_sha256: self.boundary_sha256.clone(),
            inputs_sha256: candidate.inputs_sha256(),
            verdict,
            first_failed_stage,
            stage_results,
            reason_codes,
            receipt_sha256: String::new(),
        };
        receipt.receipt_sha256 = receipt.compute_receipt_sha256();
        receipt
    }

    /// Stage A: spectral/norm sanity, compute & cost budgets, disabled parity, and non-self-modification.
    fn evaluate_stage_a(&self, c: &GateCandidate) -> StageResult {
        let mut codes = Vec::new();
        if c.candidate_id.trim().is_empty() {
            codes.push("stage_a.empty_candidate_id".to_string());
        }
        if normalize_surface(&c.domain).is_empty() {
            codes.push("stage_a.empty_domain".to_string());
        }

        // Hard self-modification boundary check (always enforced).
        codes.extend(self.boundary.check_touched_surfaces(&c.touched_surfaces));

        if !c.delta_l2_norm.is_finite() || c.delta_l2_norm < 0.0 {
            codes.push("stage_a.delta_l2_norm_invalid".to_string());
        } else if c.delta_l2_norm > self.boundary.max_delta_l2_norm {
            codes.push(format!(
                "stage_a.delta_l2_norm_exceeded:{:.4}>{:.4}",
                c.delta_l2_norm, self.boundary.max_delta_l2_norm
            ));
        }

        if !c.spectral_norm_ratio.is_finite() || c.spectral_norm_ratio <= 0.0 {
            codes.push("stage_a.spectral_norm_ratio_invalid".to_string());
        } else if c.spectral_norm_ratio > self.boundary.max_spectral_norm_ratio {
            codes.push(format!(
                "stage_a.spectral_norm_ratio_exceeded:{:.4}>{:.4}",
                c.spectral_norm_ratio, self.boundary.max_spectral_norm_ratio
            ));
        }

        if !c.compute_budget_used.is_finite() || c.compute_budget_used < 0.0 {
            codes.push("stage_a.compute_budget_invalid".to_string());
        } else if c.compute_budget_used > self.boundary.max_compute_budget {
            codes.push(format!(
                "stage_a.compute_budget_exceeded:{:.2}>{:.2}",
                c.compute_budget_used, self.boundary.max_compute_budget
            ));
        }

        if !c.cost_usd.is_finite() || c.cost_usd < 0.0 {
            codes.push("stage_a.cost_usd_invalid".to_string());
        } else if c.cost_usd > self.boundary.max_cost_usd {
            codes.push(format!(
                "stage_a.cost_usd_exceeded:{:.2}>{:.2}",
                c.cost_usd, self.boundary.max_cost_usd
            ));
        }

        if !c.warm_latency_overhead_pct.is_finite() || c.warm_latency_overhead_pct < 0.0 {
            codes.push("stage_a.latency_overhead_invalid".to_string());
        } else if c.warm_latency_overhead_pct > self.boundary.max_latency_overhead_pct {
            codes.push(format!(
                "stage_a.latency_overhead_exceeded:{:.2}>{:.2}",
                c.warm_latency_overhead_pct, self.boundary.max_latency_overhead_pct
            ));
        }

        if !c.disabled_max_abs_diff.is_finite() || c.disabled_max_abs_diff < 0.0 {
            codes.push("stage_a.disabled_parity_invalid".to_string());
        } else if self.boundary.require_zero_disabled_drift && c.disabled_max_abs_diff != 0.0 {
            codes.push(format!(
                "stage_a.disabled_parity_drift:{:.6}",
                c.disabled_max_abs_diff
            ));
        }

        codes.sort();
        codes.dedup();
        StageResult {
            stage: GateStage::StageASpectralBudget,
            passed: codes.is_empty(),
            reason_codes: codes,
        }
    }

    /// Stage B: immutable external verifier pass and held-out dev gain threshold.
    fn evaluate_stage_b(&self, c: &GateCandidate) -> StageResult {
        let mut codes = Vec::new();
        if !c.external_verifier_passed {
            codes.push("stage_b.external_verifier_failed".to_string());
        }
        if !c.heldout_dev_score.is_finite() || !(0.0..=1.0).contains(&c.heldout_dev_score) {
            codes.push("stage_b.heldout_dev_score_invalid".to_string());
        }
        if !c.heldout_dev_gain.is_finite() {
            codes.push("stage_b.heldout_dev_gain_invalid".to_string());
        } else if c.heldout_dev_gain < self.boundary.min_heldout_dev_gain {
            codes.push(format!(
                "stage_b.insufficient_heldout_dev_gain:{:.4}<{:.4}",
                c.heldout_dev_gain, self.boundary.min_heldout_dev_gain
            ));
        }
        codes.sort();
        codes.dedup();
        StageResult {
            stage: GateStage::StageBHeldoutDevGain,
            passed: codes.is_empty(),
            reason_codes: codes,
        }
    }

    /// Stage C: foundational retention lock, independent replication, verifier separation, and pre-registration.
    fn evaluate_stage_c(&self, c: &GateCandidate) -> StageResult {
        let mut codes = Vec::new();
        if !c.foundational_retention.is_finite() || !(0.0..=1.0).contains(&c.foundational_retention)
        {
            codes.push("stage_c.foundational_retention_invalid".to_string());
        } else if c.foundational_retention < self.boundary.min_foundational_retention {
            codes.push(format!(
                "stage_c.foundational_retention_below_floor:{:.4}<{:.4}",
                c.foundational_retention, self.boundary.min_foundational_retention
            ));
        }

        if !c.max_retention_drop_pp.is_finite() || c.max_retention_drop_pp < 0.0 {
            codes.push("stage_c.retention_drop_invalid".to_string());
        } else if c.max_retention_drop_pp > self.boundary.max_retention_drop_pp {
            codes.push(format!(
                "stage_c.retention_drop_exceeded:{:.2}>{:.2}",
                c.max_retention_drop_pp, self.boundary.max_retention_drop_pp
            ));
        }

        if self.boundary.require_independent_replication {
            if !c.replicated_independently {
                codes.push("stage_c.independent_replication_required".to_string());
            }
            if c.replication_count < self.boundary.min_replications {
                codes.push(format!(
                    "stage_c.insufficient_replications:{}<{}",
                    c.replication_count, self.boundary.min_replications
                ));
            }
            let proposer = c.proposer_id.trim();
            let verifier = c.verifier_id.trim();
            if proposer.is_empty() {
                codes.push("stage_c.missing_proposer_id".to_string());
            }
            if verifier.is_empty() {
                codes.push("stage_c.missing_verifier_id".to_string());
            } else if !proposer.is_empty() && verifier.eq_ignore_ascii_case(proposer) {
                codes.push("stage_c.proposer_cannot_self_verify".to_string());
            }
        }

        match c.hypothesis_seq {
            Some(h_seq) if h_seq >= c.run_seq => {
                codes.push("stage_c.late_hypothesis_preregistration".to_string());
            }
            None if self.boundary.require_hypothesis_preregistration => {
                codes.push("stage_c.missing_hypothesis_preregistration".to_string());
            }
            _ => {}
        }

        codes.sort();
        codes.dedup();
        StageResult {
            stage: GateStage::StageCRetentionReplication,
            passed: codes.is_empty(),
            reason_codes: codes,
        }
    }
}
