//! Model-agnostic native Rust `RecursiveSI v1` runner across all 6 tracks and
//! all 6 ablation arms, enforcing native `hanzo-vm` sandbox isolation and
//! emitting cryptographically sealed reports (`AntiTamperSeal`).

use std::collections::BTreeMap;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use crate::wsp::math::sha256_hex_bytes;

use super::poui::{
    from_rsi_report_outcome, PouiEmitterIdentity, PouiSettlementSubmission, PouiWorkReceipt,
};
use super::spec::{
    AblationArm, AntiTamperSeal, ItemOutcome, RsiTrack, SandboxIsolationPolicy,
    RECURSIVE_SI_SPEC_VERSION,
};
use super::stats::{
    compute_efficiency, compute_weight_vs_system_attribution, paired_mcnemar, wilson_ci_95,
    EfficiencyMetrics, McNemarResult, WeightVsSystemAttribution, WilsonCi95,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RsiTask {
    pub item_id: String,
    pub track: RsiTrack,
    pub prompt: String,
    pub verifier_cmd: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RsiRunConfig {
    pub run_id: String,
    pub model_id: String,
    pub checkpoint_sha256: String,
    pub harness_sha256: String,
    pub tracks: Vec<RsiTrack>,
    pub arms: Vec<AblationArm>,
    pub sandbox: SandboxIsolationPolicy,
}

impl RsiRunConfig {
    pub fn full_matrix(
        run_id: impl Into<String>,
        model_id: impl Into<String>,
        checkpoint_sha256: impl Into<String>,
        harness_sha256: impl Into<String>,
    ) -> Self {
        Self {
            run_id: run_id.into(),
            model_id: model_id.into(),
            checkpoint_sha256: checkpoint_sha256.into(),
            harness_sha256: harness_sha256.into(),
            tracks: RsiTrack::ALL.to_vec(),
            arms: AblationArm::ALL.to_vec(),
            sandbox: SandboxIsolationPolicy::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackArmSummary {
    pub track: RsiTrack,
    pub arm: AblationArm,
    pub wilson_95: WilsonCi95,
    pub mcnemar_vs_baseline: Option<McNemarResult>,
    pub efficiency: EfficiencyMetrics,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecursiveSiReport {
    pub spec_version: String,
    pub run_id: String,
    pub model_id: String,
    pub sandbox: SandboxIsolationPolicy,
    pub summaries: Vec<TrackArmSummary>,
    pub per_track_attribution: BTreeMap<String, WeightVsSystemAttribution>,
    pub global_attribution: WeightVsSystemAttribution,
    pub outcomes: Vec<ItemOutcome>,
    pub seal: AntiTamperSeal,
}

impl RecursiveSiReport {
    pub fn verify_seal(&self) -> Result<()> {
        self.sandbox.validate()?;
        self.seal.verify(&self.outcomes)
    }

    /// Emit content-addressed [`PouiWorkReceipt`]s for every outcome in this sealed report.
    ///
    /// Fail-closed: verifies [`AntiTamperSeal`] and `hanzo-vm` sandbox isolation before
    /// emitting any receipt. Failed task outcomes emit audit receipts with
    /// `spot_check_passed = false` (reward = `0`).
    pub fn emit_poui_receipts(
        &self,
        identity: &PouiEmitterIdentity,
        tokens_per_outcome: u64,
    ) -> Result<Vec<PouiWorkReceipt>> {
        self.verify_seal()?;
        self.outcomes
            .iter()
            .map(|o| from_rsi_report_outcome(identity, self, o, tokens_per_outcome))
            .collect()
    }

    /// Emit settleable on-chain [`PouiSettlementSubmission`] payloads for every passing,
    /// rewardable outcome in this sealed report (`spot_check_passed == true` and
    /// `reward_micro_units > 0`).
    pub fn emit_poui_submissions(
        &self,
        identity: &PouiEmitterIdentity,
        tokens_per_outcome: u64,
        pq_attestation_hash: &str,
    ) -> Result<Vec<PouiSettlementSubmission>> {
        let receipts = self.emit_poui_receipts(identity, tokens_per_outcome)?;
        let mut submissions = Vec::new();
        for receipt in receipts {
            if receipt.spot_check_passed && receipt.compute_ai_coin_micro_units() > 0 {
                submissions.push(PouiSettlementSubmission::new(
                    receipt,
                    pq_attestation_hash,
                    Some(identity.chain_id),
                    identity.evm_recipient.clone(),
                )?);
            }
        }
        Ok(submissions)
    }
}

/// Pluggable task executor for the native `gen` agentic loop inside `hanzo-vm`.
pub trait RsiTaskExecutor: Send + Sync {
    fn execute_task(
        &self,
        cfg: &RsiRunConfig,
        task: &RsiTask,
        arm: AblationArm,
    ) -> Result<ItemOutcome>;
}

/// Native `gen` harness executor binding `RecursiveSI v1` tasks to the
/// in-process `gen` agentic loop contract and enforcing `hanzo-vm` isolation
/// before every task execution.
pub struct GenHarnessExecutor<F>
where
    F: Fn(&RsiRunConfig, &RsiTask, AblationArm) -> Result<ItemOutcome> + Send + Sync,
{
    callback: F,
}

impl<F> GenHarnessExecutor<F>
where
    F: Fn(&RsiRunConfig, &RsiTask, AblationArm) -> Result<ItemOutcome> + Send + Sync,
{
    pub fn new(callback: F) -> Self {
        Self { callback }
    }
}

impl<F> RsiTaskExecutor for GenHarnessExecutor<F>
where
    F: Fn(&RsiRunConfig, &RsiTask, AblationArm) -> Result<ItemOutcome> + Send + Sync,
{
    fn execute_task(
        &self,
        cfg: &RsiRunConfig,
        task: &RsiTask,
        arm: AblationArm,
    ) -> Result<ItemOutcome> {
        cfg.sandbox.validate()?;
        (self.callback)(cfg, task, arm)
    }
}

/// Run the model-agnostic `RecursiveSI v1` evaluation matrix, compute paired
/// McNemar p-values, Wilson 95% CIs, `$/pp`, `kWh/pp`, weight-vs-system
/// attribution, and seal the report with `AntiTamperSeal`.
pub fn run_recursive_si(
    cfg: &RsiRunConfig,
    tasks: &[RsiTask],
    executor: &dyn RsiTaskExecutor,
) -> Result<RecursiveSiReport> {
    // Fail-closed: refuse docker/runc/orbstack/colima before executing a single task.
    cfg.sandbox.validate()?;
    if cfg.tracks.is_empty() || cfg.arms.is_empty() {
        bail!("RsiRunConfig requires at least one track and one ablation arm");
    }

    let mut outcomes = Vec::new();
    for &track in &cfg.tracks {
        let track_tasks: Vec<&RsiTask> = tasks.iter().filter(|t| t.track == track).collect();
        if track_tasks.is_empty() {
            continue;
        }
        for &arm in &cfg.arms {
            for task in &track_tasks {
                let mut outcome = executor.execute_task(cfg, task, arm)?;
                outcome.track = track;
                outcome.arm = arm;
                outcome.item_id = task.item_id.clone();
                outcomes.push(outcome);
            }
        }
    }

    analyze_outcomes(cfg, outcomes)
}

/// Run the `RecursiveSI v1` evaluation matrix and immediately emit verified
/// [`PouiWorkReceipt`]s for all outcomes once the report's [`AntiTamperSeal`] is sealed.
pub fn run_recursive_si_with_poui(
    cfg: &RsiRunConfig,
    tasks: &[RsiTask],
    executor: &dyn RsiTaskExecutor,
    identity: &PouiEmitterIdentity,
    tokens_per_outcome: u64,
) -> Result<(RecursiveSiReport, Vec<PouiWorkReceipt>)> {
    let report = run_recursive_si(cfg, tasks, executor)?;
    let receipts = report.emit_poui_receipts(identity, tokens_per_outcome)?;
    Ok((report, receipts))
}

/// Analyze a set of raw `ItemOutcome` records into a fully sealed `RecursiveSiReport`.
pub fn analyze_outcomes(
    cfg: &RsiRunConfig,
    outcomes: Vec<ItemOutcome>,
) -> Result<RecursiveSiReport> {
    cfg.sandbox.validate()?;

    // Index outcomes by (track, arm) -> map(item_id -> outcome).
    let mut by_track_arm: BTreeMap<(RsiTrack, AblationArm), BTreeMap<String, &ItemOutcome>> =
        BTreeMap::new();
    for o in &outcomes {
        by_track_arm
            .entry((o.track, o.arm))
            .or_default()
            .insert(o.item_id.clone(), o);
    }

    let mut summaries = Vec::new();
    let mut per_track_attribution = BTreeMap::new();
    let mut global_pass_totals: BTreeMap<AblationArm, (usize, usize)> = BTreeMap::new();

    for &track in &cfg.tracks {
        let baseline_map = by_track_arm.get(&(track, AblationArm::FrozenBaseline));
        let (base_usd, base_kwh) = baseline_map
            .map(|m| sum_usd_kwh(m.values().copied()))
            .unwrap_or((0.0, 0.0));

        let mut track_arm_rates: BTreeMap<AblationArm, f64> = BTreeMap::new();

        for &arm in &cfg.arms {
            let Some(arm_map) = by_track_arm.get(&(track, arm)) else {
                continue;
            };
            let total = arm_map.len();
            let passes = arm_map.values().filter(|o| o.passed).count();
            let wilson = wilson_ci_95(passes, total);
            track_arm_rates.insert(arm, wilson.rate);

            let entry = global_pass_totals.entry(arm).or_insert((0, 0));
            entry.0 += passes;
            entry.1 += total;

            let mcnemar = if arm != AblationArm::FrozenBaseline {
                baseline_map.map(|bmap| {
                    let pairs: Vec<(bool, bool)> = arm_map
                        .iter()
                        .filter_map(|(id, cand)| {
                            bmap.get(id).map(|base| (base.passed, cand.passed))
                        })
                        .collect();
                    paired_mcnemar(&pairs)
                })
            } else {
                None
            };

            let (arm_usd, arm_kwh) = sum_usd_kwh(arm_map.values().copied());
            let delta_pp = mcnemar.as_ref().map(|m| m.delta_pp).unwrap_or(0.0);
            let efficiency = compute_efficiency(arm_usd, arm_kwh, base_usd, base_kwh, delta_pp);

            summaries.push(TrackArmSummary {
                track,
                arm,
                wilson_95: wilson,
                mcnemar_vs_baseline: mcnemar,
                efficiency,
            });
        }

        if !track_arm_rates.is_empty() {
            per_track_attribution.insert(
                track.as_str().to_string(),
                compute_weight_vs_system_attribution(&track_arm_rates),
            );
        }
    }

    let global_rates: BTreeMap<AblationArm, f64> = global_pass_totals
        .into_iter()
        .map(|(arm, (p, n))| (arm, if n > 0 { p as f64 / n as f64 } else { 0.0 }))
        .collect();
    let global_attribution = compute_weight_vs_system_attribution(&global_rates);

    let seal = AntiTamperSeal::seal(
        &cfg.run_id,
        &cfg.model_id,
        &cfg.checkpoint_sha256,
        &cfg.harness_sha256,
        &cfg.sandbox.runtime,
        &outcomes,
    );

    Ok(RecursiveSiReport {
        spec_version: RECURSIVE_SI_SPEC_VERSION.to_string(),
        run_id: cfg.run_id.clone(),
        model_id: cfg.model_id.clone(),
        sandbox: cfg.sandbox.clone(),
        summaries,
        per_track_attribution,
        global_attribution,
        outcomes,
        seal,
    })
}

fn sum_usd_kwh<'a>(iter: impl Iterator<Item = &'a ItemOutcome>) -> (f64, f64) {
    let mut usd_micros = 0u64;
    let mut wh_micros = 0u64;
    for o in iter {
        usd_micros = usd_micros.saturating_add(o.usd_cost_micros);
        wh_micros = wh_micros.saturating_add(o.watt_hours_micros);
    }
    let total_usd = (usd_micros as f64) / 1_000_000.0;
    // watt-hours -> kilowatt-hours
    let total_kwh = (wh_micros as f64) / 1_000_000_000.0;
    (total_usd, total_kwh)
}

/// Deterministic dry-run smoke tasks (2 tasks per track across all 6 tracks)
/// for CLI validation without invoking any external GPU or model endpoint.
pub fn smoke_tasks_for_tracks(tracks: &[RsiTrack]) -> Vec<RsiTask> {
    let mut tasks = Vec::new();
    for &track in tracks {
        for idx in 0..4 {
            tasks.push(RsiTask {
                item_id: format!("{}-{idx:02}", track.as_str().to_ascii_lowercase()),
                track,
                prompt: format!("Model-agnostic verification task {idx} on {}", track.as_str()),
                verifier_cmd: "verify".into(),
            });
        }
    }
    tasks
}

/// Deterministic dry-run executor for offline harness & statistics verification.
pub struct DryRunExecutor;

impl RsiTaskExecutor for DryRunExecutor {
    fn execute_task(
        &self,
        cfg: &RsiRunConfig,
        task: &RsiTask,
        arm: AblationArm,
    ) -> Result<ItemOutcome> {
        cfg.sandbox.validate()?;
        let digest = sha256_hex_bytes(
            format!("{}:{}:{}", task.item_id, arm.as_str(), cfg.model_id).as_bytes(),
        );
        let bucket = u8::from_str_radix(&digest[0..2], 16).unwrap_or(0);
        let threshold = match arm {
            AblationArm::FrozenBaseline => 128,
            AblationArm::Rag => 150,
            AblationArm::PersistentMemory => 160,
            AblationArm::NeuralEdit => 190,
            AblationArm::HarnessEvolution => 170,
            AblationArm::UnrestrictedCombined => 220,
        };
        let passed = bucket < threshold;
        let usd_cost_micros = match arm {
            AblationArm::FrozenBaseline => 10_000,
            AblationArm::Rag => 14_000,
            AblationArm::PersistentMemory => 13_000,
            AblationArm::NeuralEdit => 12_000,
            AblationArm::HarnessEvolution => 16_000,
            AblationArm::UnrestrictedCombined => 20_000,
        };
        let watt_hours_micros = usd_cost_micros * 50;
        Ok(ItemOutcome {
            item_id: task.item_id.clone(),
            track: task.track,
            arm,
            passed,
            usd_cost_micros,
            watt_hours_micros,
            output_digest: digest,
        })
    }
}
