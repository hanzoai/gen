//! Model-agnostic native Rust `RecursiveSI v1` runner across all 6 tracks and
//! all 6 ablation arms, enforcing native `hanzo-vm` sandbox isolation and
//! emitting cryptographically sealed reports (`AntiTamperSeal`).

use std::collections::BTreeMap;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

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
    /// Fail closed before any work: a real sandbox, something to run, and a checkpoint
    /// that is a real SHA-256 (not a placeholder, which would seal an unattested run).
    pub fn validate(&self) -> Result<()> {
        self.sandbox.validate()?;
        if self.tracks.is_empty() || self.arms.is_empty() {
            bail!("RsiRunConfig requires at least one track and one ablation arm");
        }
        if !crate::learning::format::is_valid_sha256_hex(&self.checkpoint_sha256)
            || self.checkpoint_sha256.bytes().all(|b| b == b'0')
        {
            bail!("checkpoint_sha256 `{}` is not a real 64-hex SHA-256", self.checkpoint_sha256);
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
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackArmSummary {
    pub track: RsiTrack,
    pub arm: AblationArm,
    pub wilson_95: WilsonCi95,
    /// `None` when there is no labelled comparison; `comparison_refused` says why.
    pub mcnemar_vs_baseline: Option<McNemarResult>,
    pub comparison_refused: Option<String>,
    /// Reported items the model never answered; not in the Wilson interval or the comparison.
    pub infra_errors: usize,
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
    pub global_attribution: Option<WeightVsSystemAttribution>,
    pub outcomes: Vec<ItemOutcome>,
    pub seal: AntiTamperSeal,
}

impl RecursiveSiReport {
    pub fn verify_seal(&self) -> Result<()> {
        self.sandbox.validate()?;
        self.seal.verify(&self.outcomes)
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
                let mut outcome = executor.execute_task(cfg, task, arm)?;
                outcome.track = track;
                outcome.arm = arm;
                outcome.split = task.split;
                outcome.item_id = task.item_id.clone();
                outcomes.push(outcome);
            }
        }
    }

    analyze_outcomes(cfg, outcomes)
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
    for o in &outcomes {
        o.check_evidence()?;
    }
    let reported = outcomes.iter().filter(|o| o.split == Split::Report).count();
    let infra = outcomes.iter().filter(|o| o.split == Split::Report && !o.scored()).count();
    if infra * 1000 > reported * MAX_INFRA_PER_MILLE {
        bail!(
            "{infra} of {reported} reported items never reached the model (infra errors, more than {}%); refusing to report a run that did not measure it",
            MAX_INFRA_PER_MILLE / 10
        );
    }

    // Index scored report outcomes by (track, arm) -> map(item_id -> outcome).
    let mut by_track_arm: BTreeMap<(RsiTrack, AblationArm), BTreeMap<String, &ItemOutcome>> =
        BTreeMap::new();
    let mut infra_by_cell: BTreeMap<(RsiTrack, AblationArm), usize> = BTreeMap::new();
    for o in outcomes.iter().filter(|o| o.split == Split::Report) {
        if o.scored() {
            by_track_arm.entry((o.track, o.arm)).or_default().insert(o.item_id.clone(), o);
        } else {
            *infra_by_cell.entry((o.track, o.arm)).or_default() += 1;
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
            let Some(arm_map) = by_track_arm.get(&(track, arm)) else {
                continue;
            };
            let total = arm_map.len();
            let passes = arm_map.values().filter(|o| o.passed).count();
            let wilson = wilson_ci_95(passes, total);

            let (mcnemar, comparison_refused) = if arm == AblationArm::FrozenBaseline {
                (None, None)
            } else {
                let pairs: Vec<Pair> = arm_map
                    .iter()
                    .filter_map(|(id, cand)| {
                        baseline_map.and_then(|b| b.get(id)).map(|base| Pair {
                            baseline: base.passed,
                            candidate: cand.passed,
                            same_run: base.request_ids == cand.request_ids,
                        })
                    })
                    .collect();
                match compare(&pairs) {
                    Ok(m) => (Some(m), None),
                    Err(why) => (None, Some(why.code().to_string())),
                }
            };
            let labelled = arm == AblationArm::FrozenBaseline || mcnemar.is_some();
            if labelled {
                track_arm_rates.insert(arm, wilson.rate);
                let entry = global_pass_totals.entry(arm).or_insert((0, 0));
                entry.0 += passes;
                entry.1 += total;
            } else {
                unlabelled_arms.push(arm);
            }

            let (arm_usd, arm_kwh) = sum_usd_kwh(arm_map.values().copied());
            let delta_pp = mcnemar.as_ref().map(|m| m.delta_pp).unwrap_or(0.0);
            let efficiency = compute_efficiency(arm_usd, arm_kwh, base_usd, base_kwh, delta_pp);

            summaries.push(TrackArmSummary {
                track,
                arm,
                wilson_95: wilson,
                mcnemar_vs_baseline: mcnemar,
                comparison_refused,
                infra_errors,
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
