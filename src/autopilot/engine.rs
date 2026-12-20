//! Canonical 6-step `surgical-1by1-autopilot-v1` engine in native Rust.
//!
//! 1. Select 1 proven failing `T_dev` item at a time (7-tuple cached).
//! 2. Propose minimal edit & enforce fail-closed WSP budget (`max_tensors <= 2`,
//!    `max_rel_frob <= 0.35%`, `max_calign_leak < 1e-6`, `lora_forbidden`).
//! 3. Shadow-apply in `AtomicRollbackStore`, verify target item + negative controls.
//! 4. Commit or atomically roll back on miss / negative-control regression.
//! 5. Every `K = 5` accepted edits, run full `T_dev` watermark check (rollback on drop).
//! 6. Submit sealed digest to unreadable `P_reserved` gate (`SUBMIT` / `WITHDRAW`).
//!
//! `T_dev` and the negative controls are the SELECTION side: they pick the item,
//! accept or roll back the edit, and drive the watermark. The held-out items are
//! the REPORT side: scored once before the loop and once after, never looked at in
//! it, and disjoint from the selection side by id and by prompt. The selection
//! scores are in-sample and say so; the held-out scores are the result.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::wsp::guard::{
    inspect_delta_patch, AtomicRollbackStore, DeltaPatch, DeltaPatchPolicy,
};
use crate::wsp::math::{sha256_hex_bytes, Matrix};

use crate::rsi::split::{ensure_disjoint, Entry};

use super::cache::{EvalCache, EvalCacheKey};
use super::client::{
    EvidenceRef, ExpectedRunRegistration, GpuActivityDispatch, ResearchPlaneClient,
};

pub const AUTOPILOT_PROTOCOL_VERSION: &str = "surgical-1by1-autopilot-v1";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutopilotConfig {
    pub run_id: String,
    pub model_id: String,
    pub engine_commit: String,
    pub runtime_config_sha256: String,
    pub harness_sha256: String,
    pub seed: u64,
    pub max_iterations: usize,
    pub watermark_interval_k: usize,
    pub policy: DeltaPatchPolicy,
}

impl AutopilotConfig {
    pub fn validate(&self) -> Result<()> {
        if self.policy.max_tensors == 0 || self.policy.max_tensors > 2 {
            bail!(
                "surgical-1by1-autopilot-v1 requires max_tensors in 1..=2, got {}",
                self.policy.max_tensors
            );
        }
        if self.policy.max_rel_frob <= 0.0 || self.policy.max_rel_frob > 0.0035 + 1e-12 {
            bail!(
                "surgical-1by1-autopilot-v1 requires max_rel_frob <= 0.0035 (0.35%), got {}",
                self.policy.max_rel_frob
            );
        }
        if self.policy.max_calign_leak <= 0.0 || self.policy.max_calign_leak > 1e-6 + 1e-15 {
            bail!(
                "surgical-1by1-autopilot-v1 requires max_calign_leak <= 1e-6, got {:.3e}",
                self.policy.max_calign_leak
            );
        }
        if !self.policy.lora_forbidden {
            bail!("surgical-1by1-autopilot-v1 mandates lora_forbidden=true");
        }
        if self.watermark_interval_k == 0 {
            bail!("watermark_interval_k must be >= 1");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DevItem {
    pub item_id: String,
    /// Items built from one template or law (parameter-perturbed twins) share a
    /// family; a family is never split across the selection and held-out sides.
    pub family: String,
    pub prompt: String,
    pub prompt_digest: String,
}

impl DevItem {
    pub fn new(item_id: impl Into<String>, family: impl Into<String>, prompt: impl Into<String>) -> Self {
        let prompt_str = prompt.into();
        let prompt_digest = sha256_hex_bytes(prompt_str.as_bytes());
        Self {
            item_id: item_id.into(),
            family: family.into(),
            prompt: prompt_str,
            prompt_digest,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalResult {
    pub passed: bool,
    pub score: f64,
    pub output_digest: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NegativeControlRecord {
    pub step: usize,
    pub target_item_id: String,
    pub control_item_id: String,
    pub passed_before: bool,
    pub passed_after: bool,
    pub regressed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WatermarkCheck {
    pub accepted_edits_so_far: usize,
    pub revision_id: String,
    pub previous_watermark_score: f64,
    pub observed_score: f64,
    pub rolled_back: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum GateDecision {
    Submit,
    Withdraw,
}

/// Opaque verdict returned by the unreadable `P_reserved` evaluator.
/// The autopilot engine NEVER inspects `P_reserved` prompts or gold answers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReservedGateVerdict {
    pub decision: GateDecision,
    pub score_delta_pp: f64,
    pub p_value: f64,
    pub reason: String,
    pub evidence_refs: Vec<EvidenceRef>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepTrace {
    pub step: usize,
    pub target_item_id: String,
    pub patch_id: String,
    pub outcome: String,
    pub revision_after: String,
    pub rolled_back: bool,
    pub rollback_micros: Option<u128>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutopilotReport {
    pub protocol: String,
    pub run_id: String,
    pub baseline_revision: String,
    pub baseline_sha256: String,
    pub final_revision: String,
    pub final_sha256: String,
    /// In-sample: `T_dev` is what the loop chose on. Not a result.
    pub baseline_selection_score: f64,
    /// In-sample: `T_dev` is what the loop chose on. Not a result.
    pub final_selection_score: f64,
    /// Held-out items scored before the first edit.
    pub baseline_heldout_score: f64,
    /// Held-out items scored after the last edit (after a WITHDRAW rollback, if any).
    pub final_heldout_score: f64,
    pub accepted_edits: usize,
    pub rejected_edits: usize,
    pub rollbacks: usize,
    pub cache_hits: usize,
    pub cache_misses: usize,
    pub steps: Vec<StepTrace>,
    pub negative_controls: Vec<NegativeControlRecord>,
    pub watermarks: Vec<WatermarkCheck>,
    pub reserved_gate: ReservedGateVerdict,
    pub evidence_refs: Vec<EvidenceRef>,
}

/// Evaluates `T_dev` and negative-control items against the live weight map.
pub trait DevEvaluator: Send + Sync {
    fn evaluate(&self, item: &DevItem, weights: &BTreeMap<String, Matrix>) -> Result<EvalResult>;
}

/// Proposes a surgical weight-space delta patch for one failing `T_dev` item.
pub trait PatchProposer: Send + Sync {
    fn propose(
        &self,
        step: usize,
        failing_item: &DevItem,
        weights: &BTreeMap<String, Matrix>,
    ) -> Result<Option<DeltaPatch>>;
}

/// Opaque oracle for unreadable `P_reserved`. Receives ONLY sealed digests.
pub trait ReservedGateOracle: Send + Sync {
    fn judge(
        &self,
        baseline_sha256: &str,
        candidate_sha256: &str,
        accepted_edits: usize,
    ) -> Result<ReservedGateVerdict>;
}

/// Execute the canonical 6-step `surgical-1by1-autopilot-v1` loop.
#[allow(clippy::too_many_arguments)]
pub async fn run_surgical_autopilot(
    cfg: &AutopilotConfig,
    store: &mut AtomicRollbackStore,
    cache: &mut EvalCache,
    dev_items: &[DevItem],
    negative_control_items: &[DevItem],
    heldout_items: &[DevItem],
    evaluator: &dyn DevEvaluator,
    proposer: &dyn PatchProposer,
    reserved_oracle: &dyn ReservedGateOracle,
    research_client: Option<&ResearchPlaneClient>,
) -> Result<AutopilotReport> {
    cfg.validate()?;
    if dev_items.is_empty() {
        bail!("dev_items (T_dev) must be non-empty");
    }
    // The prompt digest in an item is read from a file; it is never trusted. Both the split and
    // the cache key are built from the prompt itself.
    for item in dev_items.iter().chain(negative_control_items).chain(heldout_items) {
        if item.prompt_digest != sha256_hex_bytes(item.prompt.as_bytes()) {
            bail!("item `{}` carries a prompt_digest that is not the digest of its prompt; refusing to run", item.item_id);
        }
    }
    let entry = |i: &DevItem| Entry::new(i.item_id.as_str(), i.family.as_str(), &i.prompt);
    let selection: Vec<Entry> = dev_items.iter().chain(negative_control_items).map(entry).collect();
    let reported: Vec<Entry> = heldout_items.iter().map(entry).collect();
    ensure_disjoint(&selection, &reported)?;

    let baseline_revision = store.active_revision().to_string();
    let baseline_sha256 = store.active_sha256();
    let mut evidence_refs: Vec<EvidenceRef> = Vec::new();

    // Optional control-plane pre-registration + fair-share GPU activity dispatch.
    if let Some(client) = research_client {
        client
            .register_expected_run(&ExpectedRunRegistration {
                run_id: cfg.run_id.clone(),
                protocol: AUTOPILOT_PROTOCOL_VERSION.to_string(),
                model_id: cfg.model_id.clone(),
                checkpoint_sha256: baseline_sha256.clone(),
                harness_sha256: cfg.harness_sha256.clone(),
                max_tensors: cfg.policy.max_tensors,
                max_rel_frob: cfg.policy.max_rel_frob,
                max_calign_leak: cfg.policy.max_calign_leak,
                watermark_interval_k: cfg.watermark_interval_k,
            })
            .await?;
        client
            .dispatch_gpu_activity(GpuActivityDispatch {
                run_id: cfg.run_id.clone(),
                activity_type: AUTOPILOT_PROTOCOL_VERSION.to_string(),
                priority: "background".to_string(),
                when_idle_only: true,
                payload: json!({
                    "baseline_sha256": baseline_sha256,
                    "dev_items": dev_items.len(),
                    "watermark_interval_k": cfg.watermark_interval_k,
                }),
            })
            .await?;
    }

    // Evaluate baseline T_dev score & negative control baselines (7-tuple cached).
    let (baseline_selection_score, mut failing_queue) =
        evaluate_full_split(cfg, store, cache, dev_items, evaluator)?;
    let (baseline_heldout_score, _) =
        evaluate_full_split(cfg, store, cache, heldout_items, evaluator)?;
    let mut control_baselines: BTreeMap<String, bool> = BTreeMap::new();
    for ctrl in negative_control_items {
        let res = eval_cached(cfg, store, cache, ctrl, evaluator)?;
        control_baselines.insert(ctrl.item_id.clone(), res.passed);
    }

    let mut watermark_revision = baseline_revision.clone();
    let mut watermark_score = baseline_selection_score;
    let mut accepted_edits = 0usize;
    let mut rejected_edits = 0usize;
    let mut rollbacks = 0usize;
    let mut steps = Vec::new();
    let mut negative_controls = Vec::new();
    let mut watermarks = Vec::new();
    let mut rejected_at_sha: BTreeSet<(String, String)> = BTreeSet::new();

    for step in 1..=cfg.max_iterations {
        // Step 1: Select 1 proven failing T_dev item not yet rejected at this checkpoint.
        let cur_sha = store.active_sha256();
        let mut selected = None;
        while let Some(cand) = failing_queue.pop() {
            if !rejected_at_sha.contains(&(cur_sha.clone(), cand.item_id.clone())) {
                selected = Some(cand);
                break;
            }
        }
        let Some(target) = selected else {
            break;
        };
        let pre_check = eval_cached(cfg, store, cache, &target, evaluator)?;
        if pre_check.passed {
            continue;
        }

        // Step 2: Propose minimal edit & inspect fail-closed.
        let Some(patch) = proposer.propose(step, &target, store.active_tensors())? else {
            rejected_edits += 1;
            steps.push(StepTrace {
                step,
                target_item_id: target.item_id.clone(),
                patch_id: format!("step-{step}-none"),
                outcome: "no_candidate_patch".into(),
                revision_after: store.active_revision().to_string(),
                rolled_back: false,
                rollback_micros: None,
            });
            continue;
        };

        let mut hydrated = patch.clone();
        for td in &mut hydrated.tensors {
            if td.base.is_none() {
                if let Some(cur) = store.active_tensors().get(&td.name) {
                    td.base = Some(cur.clone());
                }
            }
        }
        let insp = inspect_delta_patch(&hydrated, &cfg.policy);
        if !insp.accepted {
            rejected_edits += 1;
            steps.push(StepTrace {
                step,
                target_item_id: target.item_id.clone(),
                patch_id: patch.patch_id.clone(),
                outcome: format!("rejected_by_gate: {}", insp.violations.join("; ")),
                revision_after: store.active_revision().to_string(),
                rolled_back: false,
                rollback_micros: None,
            });
            continue;
        }

        // Step 3: Shadow-apply into AtomicRollbackStore and verify target + negative controls.
        let pre_rev = store.active_revision().to_string();
        let cand_rev = format!("rev-step-{step}");
        store.apply_and_commit(cand_rev.clone(), &hydrated, &cfg.policy)?;

        let post_target = eval_cached(cfg, store, cache, &target, evaluator)?;
        let mut ctrl_regressed = false;
        for ctrl in negative_control_items {
            let post_ctrl = eval_cached(cfg, store, cache, ctrl, evaluator)?;
            let was_pass = *control_baselines.get(&ctrl.item_id).unwrap_or(&false);
            let regressed = was_pass && !post_ctrl.passed;
            if regressed {
                ctrl_regressed = true;
            }
            negative_controls.push(NegativeControlRecord {
                step,
                target_item_id: target.item_id.clone(),
                control_item_id: ctrl.item_id.clone(),
                passed_before: was_pass,
                passed_after: post_ctrl.passed,
                regressed,
            });
        }

        // Step 4: Commit or atomic rollback.
        if !post_target.passed || ctrl_regressed {
            let rb = store.rollback_to(&pre_rev)?;
            rollbacks += 1;
            rejected_edits += 1;
            rejected_at_sha.insert((store.active_sha256(), target.item_id.clone()));
            let reason = if ctrl_regressed {
                "rolled_back_negative_control_regression"
            } else {
                "rolled_back_target_still_failing"
            };
            steps.push(StepTrace {
                step,
                target_item_id: target.item_id.clone(),
                patch_id: patch.patch_id,
                outcome: reason.into(),
                revision_after: store.active_revision().to_string(),
                rolled_back: true,
                rollback_micros: Some(rb.elapsed_micros),
            });
            continue;
        }

        accepted_edits += 1;
        steps.push(StepTrace {
            step,
            target_item_id: target.item_id.clone(),
            patch_id: patch.patch_id,
            outcome: "accepted".into(),
            revision_after: cand_rev.clone(),
            rolled_back: false,
            rollback_micros: None,
        });

        // Step 5: Periodic K=5 full T_dev watermark check.
        if accepted_edits.is_multiple_of(cfg.watermark_interval_k) {
            let (full_score, remaining_fails) =
                evaluate_full_split(cfg, store, cache, dev_items, evaluator)?;
            let regressed = watermark_regressed(watermark_score, full_score);
            if regressed {
                store.rollback_to(&watermark_revision)?;
                rollbacks += 1;
            } else {
                watermark_score = full_score;
                watermark_revision = store.active_revision().to_string();
                failing_queue = remaining_fails;
            }
            watermarks.push(WatermarkCheck {
                accepted_edits_so_far: accepted_edits,
                revision_id: store.active_revision().to_string(),
                previous_watermark_score: watermark_score,
                observed_score: full_score,
                rolled_back: regressed,
            });
        }
    }

    // Step 6: Unreadable P_reserved gate (SUBMIT / WITHDRAW).
    let candidate_sha = store.active_sha256();
    let reserved_gate = reserved_oracle.judge(&baseline_sha256, &candidate_sha, accepted_edits)?;
    evidence_refs.extend(reserved_gate.evidence_refs.clone());

    if reserved_gate.decision == GateDecision::Withdraw
        && store.active_revision() != baseline_revision
    {
        store.rollback_to(&baseline_revision)?;
        rollbacks += 1;
    }

    let (final_selection_score, _) = evaluate_full_split(cfg, store, cache, dev_items, evaluator)?;
    let (final_heldout_score, _) = evaluate_full_split(cfg, store, cache, heldout_items, evaluator)?;
    let mut report = AutopilotReport {
        protocol: AUTOPILOT_PROTOCOL_VERSION.to_string(),
        run_id: cfg.run_id.clone(),
        baseline_revision,
        baseline_sha256,
        final_revision: store.active_revision().to_string(),
        final_sha256: store.active_sha256(),
        baseline_selection_score,
        final_selection_score,
        baseline_heldout_score,
        final_heldout_score,
        accepted_edits,
        rejected_edits,
        rollbacks,
        cache_hits: cache.hits(),
        cache_misses: cache.misses(),
        steps,
        negative_controls,
        watermarks,
        reserved_gate,
        evidence_refs,
    };

    if let Some(client) = research_client {
        let bytes = serde_json::to_vec_pretty(&report)?;
        let ev = client
            .upload_artifact(
                &cfg.run_id,
                "surgical_autopilot_report.json",
                "report",
                "application/json",
                &bytes,
            )
            .await?;
        report.evidence_refs.push(ev);
    }

    Ok(report)
}

/// Whether a periodic watermark check lost ground: the full-split score fell
/// below the last watermark by more than rounding. `spec/fixtures/autopilot.json`.
pub fn watermark_regressed(previous: f64, observed: f64) -> bool {
    observed + 1e-12 < previous
}

fn eval_cached(
    cfg: &AutopilotConfig,
    store: &AtomicRollbackStore,
    cache: &mut EvalCache,
    item: &DevItem,
    evaluator: &dyn DevEvaluator,
) -> Result<EvalResult> {
    let key = EvalCacheKey {
        checkpoint_sha256: store.active_sha256(),
        engine_commit: cfg.engine_commit.clone(),
        runtime_config_sha256: cfg.runtime_config_sha256.clone(),
        harness_sha256: cfg.harness_sha256.clone(),
        prompt_digest: item.prompt_digest.clone(),
        seed: cfg.seed,
        item_id: item.item_id.clone(),
    };
    if let Some(hit) = cache.get(&key) {
        return Ok(EvalResult {
            passed: hit.passed,
            score: hit.score,
            output_digest: hit.output_digest.clone(),
        });
    }
    let res = evaluator.evaluate(item, store.active_tensors())?;
    cache.insert(key, res.passed, res.score, res.output_digest.clone());
    Ok(res)
}

fn evaluate_full_split(
    cfg: &AutopilotConfig,
    store: &AtomicRollbackStore,
    cache: &mut EvalCache,
    dev_items: &[DevItem],
    evaluator: &dyn DevEvaluator,
) -> Result<(f64, Vec<DevItem>)> {
    let mut passed = 0usize;
    let mut failing = Vec::new();
    for item in dev_items {
        let res = eval_cached(cfg, store, cache, item, evaluator)?;
        if res.passed {
            passed += 1;
        } else {
            failing.push(item.clone());
        }
    }
    // Reverse so `.pop()` processes items in original order.
    failing.reverse();
    let score = passed as f64 / dev_items.len().max(1) as f64;
    Ok((score, failing))
}
