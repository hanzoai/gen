//! Model-agnostic native Rust `RecursiveSI v1` runner across all 6 tracks and
//! all 6 ablation arms, enforcing native `hanzo-vm` sandbox isolation and
//! emitting cryptographically sealed reports (`AntiTamperSeal`).

use std::collections::BTreeMap;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use crate::embedded::minimal::budget::{RunBudget, RunCaps};
use crate::policy::{is_empty_opt, InferencePolicy};

use super::poui::{
    from_rsi_report_outcome, PouiEmitterIdentity, PouiSettlementSubmission, PouiWorkReceipt,
};
use super::spec::{
    AblationArm, AntiTamperSeal, ItemOutcome, RsiTrack, SandboxIsolationPolicy,
    RECURSIVE_SI_SPEC_VERSION,
};
use super::split::{ensure_disjoint, Entry, Split};
use super::stats::{
    compare, compute_efficiency, compute_weight_vs_system_attribution, wilson_ci_95,
    EfficiencyMetrics, McNemarResult, Pair, WeightVsSystemAttribution, WilsonCi95,
};

/// Highest share of a run's reported items that may be infra errors, in thousandths.
pub const MAX_INFRA_PER_MILLE: usize = 50;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RsiTask {
    pub item_id: String,
    pub track: RsiTrack,
    /// Items built from one template or law (parameter-perturbed twins) share a
    /// family. A family is on one side of the split, never both.
    pub family: String,
    pub prompt: String,
    pub verifier_cmd: String,
    /// `Select` tasks are for choosing on (the executor may tune on them); only
    /// `Report` tasks reach the statistics. Disjointness is checked before any task runs.
    #[serde(default)]
    pub split: Split,
    /// Files the verifier needs in the workspace, by path: written before the model runs.
    #[serde(default)]
    pub setup_files: BTreeMap<String, String>,
    /// Setup files that are the verifier's own: put back from this text, outside the workspace the
    /// model writes in, before the verifier runs. The model cannot overwrite what grades it.
    #[serde(default)]
    pub verifier_files: Vec<String>,
    /// Files written into the copy that is graded and nowhere else: the grader and what it knows.
    #[serde(default)]
    pub grader_files: BTreeMap<String, String>,
    /// Test-set content: the report is private and not trainable. A task is sealed unless it says `false`.
    #[serde(default = "sealed_unless_said_otherwise")]
    pub sealed: bool,
}

fn sealed_unless_said_otherwise() -> bool {
    true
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
    /// Most model rounds one task may take. `None` is no limit.
    #[serde(default)]
    pub max_steps: Option<u32>,
    /// Spend, token and wall-clock limits for the whole run. `None` is no limit.
    #[serde(default)]
    pub caps: RunCaps,
    /// Optional inference policy knobs forwarded to the engine and recorded on the report.
    #[serde(default, skip_serializing_if = "is_empty_opt")]
    pub inference_policy: Option<InferencePolicy>,
}

impl RsiRunConfig {
    /// Fail closed before any work: a real sandbox, something to run, and a checkpoint
    /// that is a real SHA-256 (not a placeholder, which would seal an unattested run).
    pub fn validate(&self) -> Result<()> {
        self.sandbox.validate()?;
        if self.tracks.is_empty() || self.arms.is_empty() {
            bail!("RsiRunConfig requires at least one track and one ablation arm");
        }
        for (what, sha) in [("checkpoint_sha256", &self.checkpoint_sha256), ("harness_sha256", &self.harness_sha256)] {
            if !crate::learning::format::is_valid_sha256_hex(sha) || sha.bytes().all(|b| b == b'0') {
                bail!("{what} `{sha}` is not a real 64-hex SHA-256");
            }
        }
        if let Some(pol) = &self.inference_policy {
            pol.validate()?;
        }
        Ok(())
    }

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
            max_steps: None,
            caps: RunCaps::default(),
            inference_policy: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackArmSummary {
    pub track: RsiTrack,
    pub arm: AblationArm,
    pub wilson_95: WilsonCi95,
    /// `None` when there is no comparison at all; `comparison_refused` says why. When it is there it is
    /// the arms' own counts, p and interval, and `inconclusive` says whether they decide anything.
    pub mcnemar_vs_baseline: Option<McNemarResult>,
    pub comparison_refused: Option<String>,
    /// Too few pairs disagreed to decide: the arm is out of the attribution and has no cost per point.
    pub inconclusive: bool,
    /// Reported items the model never answered; not in the Wilson interval or the comparison.
    pub infra_errors: usize,
    /// Reported items that ran on a busy or unmeasured host; not in the interval or the comparison either.
    pub contended: usize,
    pub efficiency: EfficiencyMetrics,
}

/// What a run was limited to, as its report states it. `None` is no limit.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct RsiLimits {
    pub max_steps: Option<u32>,
    pub run_max_cost_usd: Option<f64>,
    pub run_max_tokens: Option<u64>,
    pub run_max_wall_secs: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecursiveSiReport {
    pub spec_version: String,
    pub run_id: String,
    pub model_id: String,
    pub sandbox: SandboxIsolationPolicy,
    /// A task of the run is test-set content: this report is private and never trainable.
    pub sealed: bool,
    /// The limits the run was held to. `None` is no limit.
    #[serde(default)]
    pub limits: RsiLimits,
    /// Active inference policy knobs used for this run; omitted when default/empty.
    #[serde(default, skip_serializing_if = "is_empty_opt")]
    pub inference_policy: Option<InferencePolicy>,
    pub summaries: Vec<TrackArmSummary>,
    pub per_track_attribution: BTreeMap<String, WeightVsSystemAttribution>,
    pub global_attribution: Option<WeightVsSystemAttribution>,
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
    // Fail-closed: refuse docker/runc/orbstack/colima, and an unattested checkpoint, before executing a single task.
    cfg.validate()?;
    let mut seen = std::collections::BTreeSet::new();
    if let Some(t) = tasks.iter().find(|t| !seen.insert(t.item_id.as_str())) {
        bail!("item id `{}` is used by more than one task; an outcome is looked up by id, so one would replace the other", t.item_id);
    }
    let sealed = tasks.iter().any(|t| t.sealed);
    let mut budget = RunBudget::new(cfg.caps);

    let mut outcomes = Vec::new();
    for &track in &cfg.tracks {
        let track_tasks: Vec<&RsiTask> = tasks.iter().filter(|t| t.track == track).collect();
        if track_tasks.is_empty() {
            continue;
        }
        let entries = |side: Split| -> Vec<Entry> {
            track_tasks
                .iter()
                .filter(|t| t.split == side)
                .map(|t| Entry::new(t.item_id.as_str(), t.family.as_str(), &t.prompt))
                .collect()
        };
        ensure_disjoint(&entries(Split::Select), &entries(Split::Report))
            .map_err(|e| anyhow::anyhow!("track {track}: {e}"))?;
        for &arm in &cfg.arms {
            for task in &track_tasks {
                budget.check()?;
                let mut outcome = executor.execute_task(cfg, task, arm)?;
                budget.charge(outcome.usd_cost_micros.map(|u| u as f64 / 1_000_000.0), outcome.tokens);
                outcome.trainable &= !sealed;
                outcome.track = track;
                outcome.arm = arm;
                outcome.split = task.split;
                outcome.item_id = task.item_id.clone();
                outcomes.push(outcome);
            }
        }
    }

    let mut report = analyze_outcomes(cfg, outcomes)?;
    report.sealed = sealed;
    Ok(report)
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
///
/// - Every scored outcome must carry the model call behind it; one that does not is refused.
/// - Statistics read `Report` outcomes only; `Select` outcomes are sealed with the
///   rest but never counted, so nothing reported was chosen on.
/// - Infra errors are counted, never scored; more than [`MAX_INFRA_PER_MILLE`] of the
///   reported items refuses the run.
/// - A comparison that is refused (see [`compare`]) is not labelled, and keeps its arm out of attribution.
pub fn analyze_outcomes(
    cfg: &RsiRunConfig,
    outcomes: Vec<ItemOutcome>,
) -> Result<RecursiveSiReport> {
    cfg.validate()?;
    let mut seen = std::collections::BTreeSet::new();
    for o in &outcomes {
        o.check_evidence()?;
        if !seen.insert((o.track, o.arm, o.item_id.as_str())) {
            bail!("item `{}` has more than one outcome for {} / {}; refusing to pick one", o.item_id, o.track, o.arm);
        }
    }
    let reported = outcomes.iter().filter(|o| o.split == Split::Report).count();
    let infra = outcomes.iter().filter(|o| o.split == Split::Report && o.infra()).count();
    let contended = outcomes
        .iter()
        .filter(|o| o.split == Split::Report && !o.infra() && o.host_contention.invalidated)
        .count();
    if infra * 1000 > reported * MAX_INFRA_PER_MILLE {
        bail!(
            "{infra} of {reported} reported items never reached the model (infra errors, more than {}%); refusing to report a run that did not measure it",
            MAX_INFRA_PER_MILLE / 10
        );
    }
    if contended * 1000 > reported * MAX_INFRA_PER_MILLE {
        bail!(
            "{contended} of {reported} reported items ran on a contended or unmeasured host (more than {}%); refusing to report a run that was not measured on a quiet host",
            MAX_INFRA_PER_MILLE / 10
        );
    }

    // Index scored report outcomes by (track, arm) -> map(item_id -> outcome).
    let mut by_track_arm: BTreeMap<(RsiTrack, AblationArm), BTreeMap<String, &ItemOutcome>> =
        BTreeMap::new();
    let mut infra_by_cell: BTreeMap<(RsiTrack, AblationArm), usize> = BTreeMap::new();
    let mut contended_by_cell: BTreeMap<(RsiTrack, AblationArm), usize> = BTreeMap::new();
    for o in outcomes.iter().filter(|o| o.split == Split::Report) {
        if o.scored() {
            by_track_arm.entry((o.track, o.arm)).or_default().insert(o.item_id.clone(), o);
        } else if o.infra() {
            *infra_by_cell.entry((o.track, o.arm)).or_default() += 1;
        } else {
            *contended_by_cell.entry((o.track, o.arm)).or_default() += 1;
        }
    }

    let mut summaries = Vec::new();
    let mut per_track_attribution = BTreeMap::new();
    let mut global_pass_totals: BTreeMap<AblationArm, (usize, usize)> = BTreeMap::new();
    let mut unlabelled_arms: Vec<AblationArm> = Vec::new();

    for &track in &cfg.tracks {
        let baseline_map = by_track_arm.get(&(track, AblationArm::FrozenBaseline));
        let (base_usd, base_kwh) = baseline_map
            .map(|m| sum_usd_kwh(m.values().copied()))
            .unwrap_or((None, None));

        let mut track_arm_rates: BTreeMap<AblationArm, f64> = BTreeMap::new();

        for &arm in &cfg.arms {
            let infra_errors = infra_by_cell.get(&(track, arm)).copied().unwrap_or(0);
            let contended = contended_by_cell.get(&(track, arm)).copied().unwrap_or(0);
            let Some(arm_map) = by_track_arm.get(&(track, arm)) else {
                continue;
            };
            let total = arm_map.len();
            let passes = arm_map.values().filter(|o| o.passed).count();
            let wilson = wilson_ci_95(passes, total);

            let (comparison, comparison_refused) = if arm == AblationArm::FrozenBaseline {
                (None, None)
            } else {
                let pairs: Vec<Pair> = arm_map
                    .iter()
                    .filter_map(|(id, cand)| {
                        baseline_map.and_then(|b| b.get(id)).map(|base| Pair {
                            baseline: base.passed,
                            candidate: cand.passed,
                            same_run: base.request_ids.iter().any(|id| cand.request_ids.contains(id)),
                        })
                    })
                    .collect();
                match compare(&pairs) {
                    Ok(c) => (Some(c), None),
                    Err(why) => (None, Some(why.code().to_string())),
                }
            };
            let inconclusive = comparison.as_ref().is_some_and(|c| c.inconclusive);
            let labelled = arm == AblationArm::FrozenBaseline || comparison.as_ref().is_some_and(|c| !c.inconclusive);
            if labelled {
                track_arm_rates.insert(arm, wilson.rate);
                let entry = global_pass_totals.entry(arm).or_insert((0, 0));
                entry.0 += passes;
                entry.1 += total;
            } else {
                unlabelled_arms.push(arm);
            }

            let (arm_usd, arm_kwh) = sum_usd_kwh(arm_map.values().copied());
            // Unknown is not zero: with no decided comparison there is no difference to price.
            let delta_pp = comparison.as_ref().filter(|c| !c.inconclusive).map(|c| c.mcnemar.delta_pp);
            let efficiency = compute_efficiency(arm_usd, arm_kwh, base_usd, base_kwh, delta_pp);

            summaries.push(TrackArmSummary {
                track,
                arm,
                wilson_95: wilson,
                mcnemar_vs_baseline: comparison.map(|c| c.mcnemar),
                comparison_refused,
                inconclusive,
                infra_errors,
                contended,
                efficiency,
            });
        }

        if let Some(attribution) = compute_weight_vs_system_attribution(&track_arm_rates) {
            per_track_attribution.insert(track.as_str().to_string(), attribution);
        }
    }

    let global_rates: BTreeMap<AblationArm, f64> = global_pass_totals
        .into_iter()
        .filter(|(arm, (_, n))| *n > 0 && !unlabelled_arms.contains(arm))
        .map(|(arm, (p, n))| (arm, p as f64 / n as f64))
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
        sealed: false,
        limits: RsiLimits {
            max_steps: cfg.max_steps,
            run_max_cost_usd: cfg.caps.max_cost_usd,
            run_max_tokens: cfg.caps.max_tokens,
            run_max_wall_secs: cfg.caps.max_wall_secs,
        },
        inference_policy: cfg.inference_policy.filter(|p| !p.is_empty()),
        summaries,
        per_track_attribution,
        global_attribution,
        outcomes,
        seal,
    })
}

/// Total USD and kWh of a cell; `None` when any item in it reported no cost.
fn sum_usd_kwh<'a>(iter: impl Iterator<Item = &'a ItemOutcome>) -> (Option<f64>, Option<f64>) {
    let mut usd_micros = Some(0u64);
    let mut wh_micros = Some(0u64);
    for o in iter {
        usd_micros = usd_micros.zip(o.usd_cost_micros).map(|(a, b)| a.saturating_add(b));
        wh_micros = wh_micros.zip(o.watt_hours_micros).map(|(a, b)| a.saturating_add(b));
    }
    (
        usd_micros.map(|n| n as f64 / 1_000_000.0),
        // watt-hours -> kilowatt-hours
        wh_micros.map(|n| n as f64 / 1_000_000_000.0),
    )
}
