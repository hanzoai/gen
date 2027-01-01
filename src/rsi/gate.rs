//! Fail-closed per-domain / per-track non-regression gates for `RecursiveSI v1`.
//!
//! Aggregate intelligence gains MUST NEVER conceal specialist domain regressions
//! (e.g., an aggregate +4.0pp gain concealing a -6.5pp drop in Engineering Design).
//!
//! Guarantees:
//! - Rejects invalid thresholds (`NaN`, infinite, or `< 0.0`) fail-closed.
//! - Rejects empty incumbent track sets and non-finite or out-of-range (`< 0.0` or `> 100.0`)
//!   scores fail-closed.
//! - Rejects any candidate missing a track/domain present in the incumbent fail-closed.
//! - Rejects any candidate where ANY single track regresses by more than `max_track_loss_pp`
//!   (`delta_pp < -max_track_loss_pp`), even when the aggregate score increases.
//! - Optionally extracts exact paired item-level regressions (`item_id` and `family_id` only,
//!   grouped by track/domain) with zero raw private prompt text ever stored or emitted.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use super::runner::RecursiveSiReport;
use super::spec::AblationArm;
use super::split::Split;

/// Schema version tag emitted on serialized [`NonRegressionVerdict`] documents.
pub const NON_REGRESSION_GATE_SCHEMA: &str = "rsi-non-regression-gate-v1";

/// Default maximum permitted score loss on any single track/domain (in percentage points).
pub const DEFAULT_MAX_TRACK_LOSS_PP: f64 = 2.0;

/// Fail-closed configuration for per-domain / per-track non-regression gating.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NonRegressionGate {
    /// Maximum permitted regression on any individual track/domain, in percentage points.
    /// Must be finite and `>= 0.0` (defaults to [`DEFAULT_MAX_TRACK_LOSS_PP`] = `2.0`).
    pub max_track_loss_pp: f64,
}

impl Default for NonRegressionGate {
    fn default() -> Self {
        Self {
            max_track_loss_pp: DEFAULT_MAX_TRACK_LOSS_PP,
        }
    }
}

impl NonRegressionGate {
    pub fn new(max_track_loss_pp: f64) -> Result<Self> {
        let gate = Self { max_track_loss_pp };
        gate.validate()?;
        Ok(gate)
    }

    /// Fail-closed validation of `max_track_loss_pp` (must be finite and `>= 0.0`).
    pub fn validate(&self) -> Result<()> {
        if !self.max_track_loss_pp.is_finite() || self.max_track_loss_pp < 0.0 {
            bail!(
                "invalid max_track_loss_pp: must be finite and >= 0.0, got {}",
                self.max_track_loss_pp
            );
        }
        Ok(())
    }

    /// Evaluate `candidate` against `incumbent` under this non-regression gate.
    pub fn evaluate(
        &self,
        incumbent: &DomainScoreReport,
        candidate: &DomainScoreReport,
    ) -> NonRegressionVerdict {
        compare_reports(incumbent, candidate, *self)
    }
}

/// Machine-readable refusal reason when [`NonRegressionVerdict::passed`] is `false`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GateRefusalReason {
    /// `max_track_loss_pp` was NaN, infinite, or negative.
    InvalidThreshold,
    /// Incumbent report has no tracks/domains to gate against.
    EmptyIncumbentTracks,
    /// Incumbent or candidate report contains a non-finite, out-of-range (`< 0.0` or `> 100.0`),
    /// empty-key, or duplicate-normalized track/aggregate score.
    InvalidScore,
    /// Candidate report is missing one or more tracks/domains present in incumbent.
    MissingCandidateTracks,
    /// One or more tracks/domains regressed beyond `max_track_loss_pp` (`delta_pp < -max_track_loss_pp`).
    TrackRegression,
    /// Paired item-level outcomes contained malformed, duplicate, or conflicting metadata.
    InvalidItemOutcomes,
}

impl GateRefusalReason {
    pub fn code(self) -> &'static str {
        match self {
            Self::InvalidThreshold => "invalid_threshold",
            Self::EmptyIncumbentTracks => "empty_incumbent_tracks",
            Self::InvalidScore => "invalid_score",
            Self::MissingCandidateTracks => "missing_candidate_tracks",
            Self::TrackRegression => "track_regression",
            Self::InvalidItemOutcomes => "invalid_item_outcomes",
        }
    }
}

/// Minimal item-level pass/fail record used for paired regression extraction.
///
/// Intentionally stores IDs and pass status ONLY — raw private prompt text is
/// neither represented nor deserialized here, so it can never leak into verdicts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ItemOutcomeRef {
    #[serde(alias = "id")]
    pub item_id: String,
    #[serde(
        default,
        alias = "family",
        alias = "sei_family_id",
        skip_serializing_if = "Option::is_none"
    )]
    pub family_id: Option<String>,
    #[serde(alias = "domain", alias = "sei_domain")]
    pub track: String,
    pub passed: bool,
}

/// Per-track / per-domain score report (percentage points `0.0..=100.0`) with
/// optional item-level pass/fail outcomes for paired regression extraction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DomainScoreReport {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    /// Optional explicit aggregate RSI score in percentage points (`0.0..=100.0`).
    /// When omitted, computed as the unweighted mean of `tracks`.
    #[serde(
        default,
        alias = "rsi_score",
        alias = "overall_pct",
        skip_serializing_if = "Option::is_none"
    )]
    pub aggregate_pct: Option<f64>,
    /// Per-track or per-domain scores in percentage points (`0.0..=100.0`).
    #[serde(alias = "domains", alias = "track_scores", alias = "domain_scores")]
    pub tracks: BTreeMap<String, f64>,
    /// Optional item-level pass/fail outcomes (IDs and booleans only; never prompt text).
    #[serde(default, alias = "outcomes", skip_serializing_if = "Vec::is_empty")]
    pub items: Vec<ItemOutcomeRef>,
}

impl DomainScoreReport {
    /// Extract a fail-closed [`DomainScoreReport`] from a cryptographically sealed
    /// [`RecursiveSiReport`].
    ///
    /// Verifies the report's `hanzo-vm` sandbox policy and [`AntiTamperSeal`] first.
    /// When `arm` is `Some(target)`, filters to that ablation arm and keys tracks by
    /// `track.as_str()`. When `arm` is `None` and the report contains a single arm,
    /// keys tracks by `track.as_str()`; if multiple arms are present, keys each cell
    /// by `"{track}:{arm}"` so no arm regression can be masked.
    pub fn from_recursive_si_report(
        report: &RecursiveSiReport,
        arm: Option<AblationArm>,
    ) -> Result<Self> {
        report.verify_seal()?;

        let filtered_summaries: Vec<_> = report
            .summaries
            .iter()
            .filter(|s| arm.is_none_or(|a| s.arm == a))
            .collect();
        if filtered_summaries.is_empty() {
            match arm {
                Some(a) => bail!(
                    "report `{}` has no summaries for ablation arm `{}`",
                    report.run_id,
                    a.as_str()
                ),
                None => bail!("report `{}` has no track summaries", report.run_id),
            }
        }

        let distinct_arms: BTreeSet<AblationArm> =
            filtered_summaries.iter().map(|s| s.arm).collect();
        let multi_arm = arm.is_none() && distinct_arms.len() > 1;
        let track_key = |track: &str, a: AblationArm| -> String {
            if multi_arm {
                format!("{track}:{}", a.as_str())
            } else {
                track.to_string()
            }
        };

        let mut tracks = BTreeMap::new();
        for s in &filtered_summaries {
            if s.wilson_95.total == 0 {
                bail!(
                    "report `{}` summary for {} / {} has total == 0 (unmeasured track cannot be scored)",
                    report.run_id,
                    s.track.as_str(),
                    s.arm.as_str()
                );
            }
            let rate = s.wilson_95.rate;
            if !rate.is_finite() || !(0.0..=1.0).contains(&rate) {
                bail!(
                    "report `{}` summary for {} / {} has invalid rate: {rate}",
                    report.run_id,
                    s.track.as_str(),
                    s.arm.as_str()
                );
            }
            let key = track_key(s.track.as_str(), s.arm);
            if tracks.insert(key.clone(), rate * 100.0).is_some() {
                bail!(
                    "report `{}` has duplicate summary for track key `{key}`",
                    report.run_id
                );
            }
        }

        let items: Vec<ItemOutcomeRef> = report
            .outcomes
            .iter()
            .filter(|o| o.split == Split::Report && o.scored() && arm.is_none_or(|a| o.arm == a))
            .map(|o| ItemOutcomeRef {
                item_id: o.item_id.clone(),
                family_id: None,
                track: track_key(o.track.as_str(), o.arm),
                passed: o.passed,
            })
            .collect();

        let aggregate_pct = mean_pct(tracks.values().copied());

        Ok(Self {
            run_id: Some(report.run_id.clone()),
            model_id: Some(report.model_id.clone()),
            aggregate_pct,
            tracks,
            items,
        })
    }
}

/// Score delta for a single track/domain (`candidate_pct - incumbent_pct`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackDelta {
    pub track: String,
    pub incumbent_pct: f64,
    pub candidate_pct: f64,
    /// `candidate_pct - incumbent_pct` in percentage points.
    pub delta_pp: f64,
    /// `true` iff `delta_pp < -max_track_loss_pp`.
    pub regressed: bool,
}

/// One paired item where incumbent passed and candidate failed (IDs only, zero prompt text).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct RegressedItem {
    pub item_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family_id: Option<String>,
}

/// Paired item-level regression breakdown for one track/domain (IDs and counts only).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrackItemRegressions {
    pub track: String,
    pub paired_items: usize,
    /// Incumbent passed, candidate failed (`b`).
    pub regressed_count: usize,
    /// Incumbent failed, candidate passed (`c`).
    pub improved_count: usize,
    /// Both passed (`n11`).
    pub both_passed_count: usize,
    /// Both failed (`n00`).
    pub both_failed_count: usize,
    /// Exact items where incumbent passed and candidate failed (sorted; IDs only).
    pub regressed_items: Vec<RegressedItem>,
    /// Distinct sorted `family_id`s containing at least one regressed item.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub regressed_families: Vec<String>,
}

/// Paired item-level regression summary grouped by track/domain (IDs and counts only).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ItemRegressionSummary {
    pub total_paired_items: usize,
    pub total_regressed_items: usize,
    pub total_improved_items: usize,
    pub unpaired_incumbent_items: usize,
    pub unpaired_candidate_items: usize,
    pub by_track: BTreeMap<String, TrackItemRegressions>,
}

/// Complete, fail-closed result of comparing an incumbent vs candidate report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NonRegressionVerdict {
    pub schema_version: String,
    /// `true` iff every gate check passed; `false` on any threshold, score, missing-track,
    /// per-track regression, or item-integrity failure.
    pub passed: bool,
    /// Configured `max_track_loss_pp` (`None` when the configured threshold was non-finite).
    pub max_track_loss_pp: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub incumbent_run_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_run_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub incumbent_model_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_model_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub incumbent_aggregate_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_aggregate_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aggregate_delta_pp: Option<f64>,
    /// Worst (minimum) per-track delta (`candidate_pct - incumbent_pct`) across compared tracks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_delta_pp: Option<f64>,
    /// Track/domain that experienced `min_delta_pp`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_track: Option<String>,
    /// Machine-readable refusal reason when `passed == false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refusal_reason: Option<GateRefusalReason>,
    /// Stable snake_case refusal code matching `refusal_reason` when `passed == false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refusal_code: Option<String>,
    /// Human-readable diagnostic explanation when `passed == false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refusal_detail: Option<String>,
    /// Per-track deltas for every track present in both incumbent and candidate.
    pub track_deltas: Vec<TrackDelta>,
    /// Every track where `delta_pp < -max_track_loss_pp`.
    pub regressed_tracks: Vec<TrackDelta>,
    /// Tracks present in incumbent that were missing from candidate.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing_tracks: Vec<String>,
    /// Extra tracks present in candidate but absent in incumbent (informational).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_candidate_tracks: Vec<String>,
    /// Optional paired item-level regression extraction (IDs and counts only; zero prompt text).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item_regressions: Option<ItemRegressionSummary>,
}

impl NonRegressionVerdict {
    /// Convert a failed verdict into an `Err` for fail-closed `?` propagation / non-zero exit.
    pub fn require_passed(&self) -> Result<()> {
        if self.passed {
            return Ok(());
        }
        let code = self.refusal_code.as_deref().unwrap_or("gate_failed");
        let detail = self
            .refusal_detail
            .as_deref()
            .unwrap_or("non-regression gate failed");
        bail!("non-regression gate failed ({code}): {detail}");
    }

    fn failed_early(
        incumbent: &DomainScoreReport,
        candidate: &DomainScoreReport,
        max_track_loss_pp: Option<f64>,
        reason: GateRefusalReason,
        detail: String,
    ) -> Self {
        Self {
            schema_version: NON_REGRESSION_GATE_SCHEMA.to_string(),
            passed: false,
            max_track_loss_pp,
            incumbent_run_id: incumbent.run_id.clone(),
            candidate_run_id: candidate.run_id.clone(),
            incumbent_model_id: incumbent.model_id.clone(),
            candidate_model_id: candidate.model_id.clone(),
            incumbent_aggregate_pct: None,
            candidate_aggregate_pct: None,
            aggregate_delta_pp: None,
            min_delta_pp: None,
            worst_track: None,
            refusal_reason: Some(reason),
            refusal_code: Some(reason.code().to_string()),
            refusal_detail: Some(detail),
            track_deltas: Vec::new(),
            regressed_tracks: Vec::new(),
            missing_tracks: Vec::new(),
            extra_candidate_tracks: Vec::new(),
            item_regressions: None,
        }
    }
}

/// Fail-closed per-domain / per-track comparison between `incumbent` and `candidate`.
///
/// Always fails closed (`passed == false` with a machine-readable `refusal_reason`) if:
/// - `gate.max_track_loss_pp` is NaN, infinite, or `< 0.0`
/// - `incumbent.tracks` is empty
/// - either report contains any non-finite, out-of-range (`< 0.0` or `> 100.0`), empty-key,
///   or colliding track/aggregate score
/// - `candidate` is missing ANY track present in `incumbent`
/// - ANY single track regresses by more than `gate.max_track_loss_pp` (`delta_pp < -max_track_loss_pp`),
///   EVEN IF the overall aggregate score increased
/// - both reports supply item outcomes that contain malformed/duplicate/conflicting item metadata
pub fn compare_reports(
    incumbent: &DomainScoreReport,
    candidate: &DomainScoreReport,
    gate: NonRegressionGate,
) -> NonRegressionVerdict {
    if !gate.max_track_loss_pp.is_finite() || gate.max_track_loss_pp < 0.0 {
        let recorded = gate.max_track_loss_pp.is_finite().then_some(gate.max_track_loss_pp);
        return NonRegressionVerdict::failed_early(
            incumbent,
            candidate,
            recorded,
            GateRefusalReason::InvalidThreshold,
            format!(
                "max_track_loss_pp must be finite and >= 0.0, got {}",
                gate.max_track_loss_pp
            ),
        );
    }

    if incumbent.tracks.is_empty() {
        return NonRegressionVerdict::failed_early(
            incumbent,
            candidate,
            Some(gate.max_track_loss_pp),
            GateRefusalReason::EmptyIncumbentTracks,
            "incumbent report has zero tracks/domains to gate against".to_string(),
        );
    }

    let inc_tracks = match normalize_and_validate_tracks("incumbent", &incumbent.tracks) {
        Ok(m) => m,
        Err(detail) => {
            return NonRegressionVerdict::failed_early(
                incumbent,
                candidate,
                Some(gate.max_track_loss_pp),
                GateRefusalReason::InvalidScore,
                detail,
            );
        }
    };
    let cand_tracks = match normalize_and_validate_tracks("candidate", &candidate.tracks) {
        Ok(m) => m,
        Err(detail) => {
            return NonRegressionVerdict::failed_early(
                incumbent,
                candidate,
                Some(gate.max_track_loss_pp),
                GateRefusalReason::InvalidScore,
                detail,
            );
        }
    };

    if let Some(agg) = incumbent.aggregate_pct {
        if !is_valid_pct(agg) {
            return NonRegressionVerdict::failed_early(
                incumbent,
                candidate,
                Some(gate.max_track_loss_pp),
                GateRefusalReason::InvalidScore,
                format!("incumbent aggregate_pct must be finite and in 0.0..=100.0, got {agg}"),
            );
        }
    }
    if let Some(agg) = candidate.aggregate_pct {
        if !is_valid_pct(agg) {
            return NonRegressionVerdict::failed_early(
                incumbent,
                candidate,
                Some(gate.max_track_loss_pp),
                GateRefusalReason::InvalidScore,
                format!("candidate aggregate_pct must be finite and in 0.0..=100.0, got {agg}"),
            );
        }
    }

    let inc_agg = incumbent
        .aggregate_pct
        .or_else(|| mean_pct(inc_tracks.values().copied()));
    let cand_agg = candidate
        .aggregate_pct
        .or_else(|| mean_pct(cand_tracks.values().copied()));
    let aggregate_delta_pp = inc_agg.zip(cand_agg).map(|(i, c)| c - i);

    let mut track_deltas = Vec::with_capacity(inc_tracks.len());
    let mut regressed_tracks = Vec::new();
    let mut missing_tracks = Vec::new();
    let mut min_delta_pp: Option<f64> = None;
    let mut worst_track: Option<String> = None;

    for (track, &inc_pct) in &inc_tracks {
        match cand_tracks.get(track) {
            Some(&cand_pct) => {
                let delta_pp = cand_pct - inc_pct;
                let regressed = delta_pp < -gate.max_track_loss_pp;
                if min_delta_pp.is_none_or(|cur| delta_pp < cur) {
                    min_delta_pp = Some(delta_pp);
                    worst_track = Some(track.clone());
                }
                let td = TrackDelta {
                    track: track.clone(),
                    incumbent_pct: inc_pct,
                    candidate_pct: cand_pct,
                    delta_pp,
                    regressed,
                };
                if regressed {
                    regressed_tracks.push(td.clone());
                }
                track_deltas.push(td);
            }
            None => {
                missing_tracks.push(track.clone());
            }
        }
    }

    let extra_candidate_tracks: Vec<String> = cand_tracks
        .keys()
        .filter(|t| !inc_tracks.contains_key(*t))
        .cloned()
        .collect();

    let (item_regressions, item_error) =
        if !incumbent.items.is_empty() && !candidate.items.is_empty() {
            match extract_item_regressions(&incumbent.items, &candidate.items) {
                Ok(summary) => (Some(summary), None),
                Err(err) => (None, Some(err.to_string())),
            }
        } else {
            (None, None)
        };

    let (passed, refusal_reason, refusal_detail) = if !missing_tracks.is_empty() {
        let mut msg = format!(
            "candidate is missing {} track(s) present in incumbent: {}",
            missing_tracks.len(),
            missing_tracks.join(", ")
        );
        if !regressed_tracks.is_empty() {
            let names: Vec<String> = regressed_tracks
                .iter()
                .map(|r| format!("{} ({:+.2}pp)", r.track, r.delta_pp))
                .collect();
            msg.push_str(&format!("; additionally regressed: {}", names.join(", ")));
        }
        (false, Some(GateRefusalReason::MissingCandidateTracks), Some(msg))
    } else if let Some(err_msg) = item_error {
        (
            false,
            Some(GateRefusalReason::InvalidItemOutcomes),
            Some(err_msg),
        )
    } else if !regressed_tracks.is_empty() {
        let listed: Vec<String> = regressed_tracks
            .iter()
            .map(|r| format!("{} ({:+.2}pp)", r.track, r.delta_pp))
            .collect();
        let agg_note = match aggregate_delta_pp {
            Some(d) => format!("; aggregate delta {:+.2}pp cannot conceal per-track regression", d),
            None => String::new(),
        };
        let msg = format!(
            "{} track(s) regressed beyond -{:.2}pp threshold: {}{}",
            regressed_tracks.len(),
            gate.max_track_loss_pp,
            listed.join(", "),
            agg_note
        );
        (false, Some(GateRefusalReason::TrackRegression), Some(msg))
    } else {
        (true, None, None)
    };

    NonRegressionVerdict {
        schema_version: NON_REGRESSION_GATE_SCHEMA.to_string(),
        passed,
        max_track_loss_pp: Some(gate.max_track_loss_pp),
        incumbent_run_id: incumbent.run_id.clone(),
        candidate_run_id: candidate.run_id.clone(),
        incumbent_model_id: incumbent.model_id.clone(),
        candidate_model_id: candidate.model_id.clone(),
        incumbent_aggregate_pct: inc_agg,
        candidate_aggregate_pct: cand_agg,
        aggregate_delta_pp,
        min_delta_pp,
        worst_track,
        refusal_reason,
        refusal_code: refusal_reason.map(|r| r.code().to_string()),
        refusal_detail,
        track_deltas,
        regressed_tracks,
        missing_tracks,
        extra_candidate_tracks,
        item_regressions,
    }
}

/// Verify and compare two cryptographically sealed [`RecursiveSiReport`]s under `gate`.
pub fn compare_rsi_reports(
    incumbent: &RecursiveSiReport,
    candidate: &RecursiveSiReport,
    arm: Option<AblationArm>,
    gate: NonRegressionGate,
) -> Result<NonRegressionVerdict> {
    let inc = DomainScoreReport::from_recursive_si_report(incumbent, arm)?;
    let cand = DomainScoreReport::from_recursive_si_report(candidate, arm)?;
    Ok(compare_reports(&inc, &cand, gate))
}

/// Extract exact paired item-level regressions (incumbent passed, candidate failed),
/// grouped by track/domain.
///
/// Emits `item_id`s, `family_id`s, and counts ONLY — never raw private prompt text.
/// Fails closed on empty/whitespace item or track IDs, duplicate `(track, item_id)`
/// entries within either side, or conflicting `family_id` metadata for the same item.
pub fn extract_item_regressions(
    incumbent_items: &[ItemOutcomeRef],
    candidate_items: &[ItemOutcomeRef],
) -> Result<ItemRegressionSummary> {
    let inc_map = index_items("incumbent", incumbent_items)?;
    let cand_map = index_items("candidate", candidate_items)?;

    let mut by_track: BTreeMap<String, TrackItemRegressions> = BTreeMap::new();
    let mut regressed_family_sets: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut total_paired_items = 0usize;
    let mut total_regressed_items = 0usize;
    let mut total_improved_items = 0usize;
    let mut unpaired_incumbent_items = 0usize;

    for ((track, item_id), (inc_passed, inc_fam)) in &inc_map {
        let Some(&(cand_passed, ref cand_fam)) = cand_map.get(&(track.clone(), item_id.clone()))
        else {
            unpaired_incumbent_items += 1;
            continue;
        };

        let family_id = match (inc_fam, cand_fam) {
            (Some(a), Some(b)) if a != b => {
                bail!(
                    "item `{item_id}` in track `{track}` has conflicting family_id between incumbent (`{a}`) and candidate (`{b}`)"
                );
            }
            (Some(a), _) => Some(a.clone()),
            (None, Some(b)) => Some(b.clone()),
            (None, None) => None,
        };

        total_paired_items += 1;
        let entry = by_track
            .entry(track.clone())
            .or_insert_with(|| TrackItemRegressions {
                track: track.clone(),
                paired_items: 0,
                regressed_count: 0,
                improved_count: 0,
                both_passed_count: 0,
                both_failed_count: 0,
                regressed_items: Vec::new(),
                regressed_families: Vec::new(),
            });
        entry.paired_items += 1;

        match (*inc_passed, cand_passed) {
            (true, false) => {
                total_regressed_items += 1;
                entry.regressed_count += 1;
                if let Some(ref fam) = family_id {
                    regressed_family_sets
                        .entry(track.clone())
                        .or_default()
                        .insert(fam.clone());
                }
                entry.regressed_items.push(RegressedItem {
                    item_id: item_id.clone(),
                    family_id,
                });
            }
            (false, true) => {
                total_improved_items += 1;
                entry.improved_count += 1;
            }
            (true, true) => entry.both_passed_count += 1,
            (false, false) => entry.both_failed_count += 1,
        }
    }

    let unpaired_candidate_items = cand_map
        .keys()
        .filter(|k| !inc_map.contains_key(*k))
        .count();

    for (track, summary) in &mut by_track {
        summary.regressed_items.sort();
        if let Some(fams) = regressed_family_sets.remove(track) {
            summary.regressed_families = fams.into_iter().collect();
        }
    }

    Ok(ItemRegressionSummary {
        total_paired_items,
        total_regressed_items,
        total_improved_items,
        unpaired_incumbent_items,
        unpaired_candidate_items,
        by_track,
    })
}

fn is_valid_pct(v: f64) -> bool {
    v.is_finite() && (0.0..=100.0).contains(&v)
}

fn mean_pct(iter: impl Iterator<Item = f64>) -> Option<f64> {
    let mut sum = 0.0;
    let mut count = 0usize;
    for v in iter {
        sum += v;
        count += 1;
    }
    (count > 0).then(|| sum / count as f64)
}

fn normalize_and_validate_tracks(
    side: &str,
    raw: &BTreeMap<String, f64>,
) -> std::result::Result<BTreeMap<String, f64>, String> {
    let mut out = BTreeMap::new();
    for (name, &score) in raw {
        let key = name.trim();
        if key.is_empty() {
            return Err(format!("{side} report contains an empty track/domain name"));
        }
        if !is_valid_pct(score) {
            return Err(format!(
                "{side} track `{key}` has non-finite or out-of-range score (expected 0.0..=100.0, got {score})"
            ));
        }
        if out.insert(key.to_string(), score).is_some() {
            return Err(format!(
                "{side} report contains duplicate track/domain `{key}` after trimming whitespace"
            ));
        }
    }
    Ok(out)
}

type IndexedItems = BTreeMap<(String, String), (bool, Option<String>)>;

fn index_items(side: &str, items: &[ItemOutcomeRef]) -> Result<IndexedItems> {
    let mut out = BTreeMap::new();
    for item in items {
        let track = item.track.trim();
        if track.is_empty() {
            bail!("{side} item outcome has empty track/domain name");
        }
        let item_id = item.item_id.trim();
        if item_id.is_empty() {
            bail!("{side} item outcome in track `{track}` has empty item_id");
        }
        let family_id = item
            .family_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        let key = (track.to_string(), item_id.to_string());
        if out.insert(key, (item.passed, family_id)).is_some() {
            bail!("{side} report has duplicate item outcome for `{item_id}` in track `{track}`");
        }
    }
    Ok(out)
}
