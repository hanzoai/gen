//! Fail-closed per-domain / per-track non-regression gates for `RecursiveSI v1`.
//!
//! Aggregate intelligence gains MUST NEVER conceal specialist domain regressions
//! (e.g., an aggregate +4.0pp gain concealing a -6.5pp drop in Engineering Design).
//!
//! Guarantees:
//! - Rejects invalid thresholds (`NaN`, infinite, `< 0.0`, or `-0.0`) fail-closed.
//! - Uses IEEE-754 boundary tolerance ([`BOUNDARY_EPS_PP`] = `1e-9` pp) so exact boundary
//!   deltas like `63.4 - 65.4` or `6/50 - 7/50` do not spuriously trip the gate, and
//!   normalizes `-0.0` scores/deltas to `+0.0`.
//! - Rejects empty incumbent track sets, foreign schemas, and non-finite or out-of-range
//!   (`< 0.0` or `> 100.0`) scores fail-closed.
//! - For sealed [`RecursiveSiReport`]s, verifies `hanzo-vm` sandbox + [`AntiTamperSeal`],
//!   cross-checks top-level metadata against `seal.*`, checks outcome evidence, and
//!   recomputes per-`(arm, track)` scores directly from sealed `outcomes` so tampered
//!   unsealed `summaries` can NEVER bypass the gate.
//! - Unconditionally qualifies track keys by `"{arm}:{track}"` when `arm` is `None` so
//!   single-arm reports from different arms can NEVER be silently compared.
//! - Rejects any candidate missing a track/domain present in the incumbent fail-closed.
//! - Rejects any candidate where ANY single track regresses by more than `max_track_loss_pp`
//!   (`delta_pp < -(max_track_loss_pp + BOUNDARY_EPS_PP)`), even when the aggregate rises.
//! - Optionally extracts exact paired item-level regressions (`item_id` and `family_id` only,
//!   grouped by track/domain) with strict global item uniqueness, cross-track move refusal,
//!   omitted-item refusal, unknown-field denial, and zero raw private prompt text.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use super::runner::RecursiveSiReport;
use super::spec::{AblationArm, RsiTrack};
use super::split::Split;

/// Schema version tag emitted on serialized [`NonRegressionVerdict`] documents.
pub const NON_REGRESSION_GATE_SCHEMA: &str = "rsi-non-regression-gate-v1";

/// Canonical optional schema version accepted on [`DomainScoreReport`] documents.
pub const DOMAIN_SCORE_REPORT_SCHEMA: &str = "hanzo-rsi-domain-score-report/v1";

/// Default maximum permitted score loss on any single track/domain (in percentage points).
pub const DEFAULT_MAX_TRACK_LOSS_PP: f64 = 2.0;

/// Small IEEE-754 floating-point boundary epsilon (in percentage points) to avoid false
/// regressions on exact boundary arithmetic such as `63.4 - 65.4 = -2.000000000000007`.
pub const BOUNDARY_EPS_PP: f64 = 1e-9;

/// Fail-closed configuration for per-domain / per-track non-regression gating.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NonRegressionGate {
    /// Maximum permitted regression on any individual track/domain, in percentage points.
    /// Must be finite and non-negative (`>= +0.0`, rejecting `-0.0`; defaults to `2.0`).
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

    /// Fail-closed validation of `max_track_loss_pp` (must be finite and `>= +0.0`; rejects `-0.0`).
    pub fn validate(&self) -> Result<()> {
        if !self.max_track_loss_pp.is_finite()
            || self.max_track_loss_pp < 0.0
            || self.max_track_loss_pp.is_sign_negative()
        {
            bail!(
                "invalid max_track_loss_pp: must be finite and >= +0.0 (negative zero rejected), got {}",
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
    /// `max_track_loss_pp` was NaN, infinite, negative, or `-0.0`.
    InvalidThreshold,
    /// Incumbent or candidate declared an unrecognized foreign `schema_version`.
    InvalidSchema,
    /// Incumbent report has no tracks/domains to gate against.
    EmptyIncumbentTracks,
    /// Incumbent or candidate report contains a non-finite, out-of-range (`< 0.0` or `> 100.0`),
    /// empty-key, or duplicate-normalized track/aggregate score.
    InvalidScore,
    /// Candidate report is missing one or more tracks/domains present in incumbent.
    MissingCandidateTracks,
    /// One or more tracks/domains regressed beyond `max_track_loss_pp`.
    TrackRegression,
    /// Paired item-level outcomes contained malformed, duplicate, moved, omitted, or conflicting metadata.
    InvalidItemOutcomes,
}

impl GateRefusalReason {
    pub fn code(self) -> &'static str {
        match self {
            Self::InvalidThreshold => "invalid_threshold",
            Self::InvalidSchema => "invalid_schema",
            Self::EmptyIncumbentTracks => "empty_incumbent_tracks",
            Self::InvalidScore => "invalid_score",
            Self::MissingCandidateTracks => "missing_candidate_tracks",
            Self::TrackRegression => "track_regression",
            Self::InvalidItemOutcomes => "invalid_item_outcomes",
        }
    }
}

/// Explicit pass/fail status accepted on [`ItemOutcomeRef`].
/// Any non-pass/fail status (`"infra_error"`, `"timeout"`, `"abstain"`, etc.) fails closed at parse time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ItemOutcomeStatus {
    #[serde(alias = "passed")]
    Pass,
    #[serde(alias = "failed")]
    Fail,
}

/// Minimal item-level pass/fail record used for paired regression extraction.
///
/// Intentionally denies unknown fields (`#[serde(deny_unknown_fields)]`) so raw private
/// prompt text and non-pass/fail metadata (`infra_error`, `host_contention`, `split`)
/// are rejected fail-closed and can never leak into verdicts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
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
    /// Optional explicit outcome status (`"pass"` / `"fail"`). When present, MUST agree with `passed`.
    #[serde(
        default,
        alias = "outcome",
        skip_serializing_if = "Option::is_none"
    )]
    pub status: Option<ItemOutcomeStatus>,
}

impl ItemOutcomeRef {
    pub fn new(
        item_id: impl Into<String>,
        family_id: Option<String>,
        track: impl Into<String>,
        passed: bool,
    ) -> Self {
        Self {
            item_id: item_id.into(),
            family_id,
            track: track.into(),
            passed,
            status: None,
        }
    }
}

/// Per-track / per-domain score report (percentage points `0.0..=100.0`) with
/// optional item-level pass/fail outcomes for paired regression extraction.
///
/// Denies unknown fields (`#[serde(deny_unknown_fields)]`) and validates optional
/// `schema_version` (`None` or [`DOMAIN_SCORE_REPORT_SCHEMA`]) so foreign schemas
/// (e.g., `0.0..=1.0` fraction reports) cannot be silently misparsed as percentages.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DomainScoreReport {
    /// Optional schema version; when present, MUST equal [`DOMAIN_SCORE_REPORT_SCHEMA`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema_version: Option<String>,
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub items: Vec<ItemOutcomeRef>,
}

impl DomainScoreReport {
    /// Validate optional `schema_version` (`None` or exact [`DOMAIN_SCORE_REPORT_SCHEMA`]).
    pub fn validate_schema(&self) -> Result<()> {
        if let Some(ref sv) = self.schema_version {
            if sv.trim() != DOMAIN_SCORE_REPORT_SCHEMA {
                bail!(
                    "unsupported DomainScoreReport schema_version `{sv}` (expected `{DOMAIN_SCORE_REPORT_SCHEMA}`)"
                );
            }
        }
        Ok(())
    }

    /// Extract a fail-closed [`DomainScoreReport`] from a cryptographically sealed
    /// [`RecursiveSiReport`].
    ///
    /// Security invariants enforced fail-closed:
    /// 1. Verifies `hanzo-vm` sandbox isolation and [`AntiTamperSeal`].
    /// 2. Cross-checks top-level `spec_version`, `run_id`, `model_id`, and `sandbox.runtime`
    ///    against `report.seal.*`.
    /// 3. Calls `check_evidence()` on every sealed outcome and rejects empty/duplicate
    ///    `(arm, track, item_id)` entries and duplicate `item_id` within any arm.
    /// 4. Recomputes per-`(arm, track)` `(passes, total, rate)` DIRECTLY from sealed
    ///    `report.outcomes` (`Split::Report && o.scored()`) and refuses any discrepancy with
    ///    `report.summaries` (tampered rates, mismatched counts, missing or extra summaries).
    /// 5. When `arm` is `None`, ALWAYS qualifies track keys by `"{arm}:{track}"` so single-arm
    ///    reports from different arms can NEVER be silently compared. When `arm` is `Some(target)`,
    ///    filters strictly to `target` and keys tracks by `track.as_str()`.
    pub fn from_recursive_si_report(
        report: &RecursiveSiReport,
        arm: Option<AblationArm>,
    ) -> Result<Self> {
        report.verify_seal()?;

        if report.spec_version != report.seal.spec_version {
            bail!(
                "report `{}` top-level spec_version `{}` disagrees with sealed `{}`",
                report.run_id,
                report.spec_version,
                report.seal.spec_version
            );
        }
        if report.run_id != report.seal.run_id {
            bail!(
                "report top-level run_id `{}` disagrees with sealed `{}`",
                report.run_id,
                report.seal.run_id
            );
        }
        if report.model_id != report.seal.model_id {
            bail!(
                "report `{}` top-level model_id `{}` disagrees with sealed `{}`",
                report.run_id,
                report.model_id,
                report.seal.model_id
            );
        }
        if report.sandbox.runtime != report.seal.sandbox_runtime {
            bail!(
                "report `{}` top-level sandbox.runtime `{}` disagrees with sealed `{}`",
                report.run_id,
                report.sandbox.runtime,
                report.seal.sandbox_runtime
            );
        }

        // Validate evidence and uniqueness across all sealed outcomes.
        let mut seen_all: BTreeSet<(AblationArm, RsiTrack, String)> = BTreeSet::new();
        let mut seen_per_arm: BTreeSet<(AblationArm, String)> = BTreeSet::new();
        for o in &report.outcomes {
            o.check_evidence()?;
            let id = o.item_id.trim();
            if id.is_empty() {
                bail!(
                    "report `{}` contains a sealed outcome with empty item_id",
                    report.run_id
                );
            }
            if !seen_all.insert((o.arm, o.track, id.to_string())) {
                bail!(
                    "report `{}` has duplicate sealed outcome for item `{id}` in {} / {}",
                    report.run_id,
                    o.track.as_str(),
                    o.arm.as_str()
                );
            }
            if !seen_per_arm.insert((o.arm, id.to_string())) {
                bail!(
                    "report `{}` reuses item_id `{id}` across multiple tracks in arm `{}`",
                    report.run_id,
                    o.arm.as_str()
                );
            }
        }

        // Recompute authoritative (passes, total) directly from sealed Report scored outcomes.
        let mut recomputed: BTreeMap<(AblationArm, RsiTrack), (usize, usize)> = BTreeMap::new();
        for o in &report.outcomes {
            if o.split != Split::Report || !o.scored() {
                continue;
            }
            if arm.is_some_and(|a| o.arm != a) {
                continue;
            }
            let entry = recomputed.entry((o.arm, o.track)).or_insert((0, 0));
            if o.passed {
                entry.0 += 1;
            }
            entry.1 += 1;
        }
        if recomputed.is_empty() {
            match arm {
                Some(a) => bail!(
                    "report `{}` has no scored Report outcomes for ablation arm `{}`",
                    report.run_id,
                    a.as_str()
                ),
                None => bail!(
                    "report `{}` has no scored Report outcomes",
                    report.run_id
                ),
            }
        }

        // Cross-check unsealed `report.summaries` against sealed recomputed counts and rates.
        let filtered_summaries: Vec<_> = report
            .summaries
            .iter()
            .filter(|s| arm.is_none_or(|a| s.arm == a))
            .collect();
        let mut seen_summaries: BTreeSet<(AblationArm, RsiTrack)> = BTreeSet::new();
        for s in &filtered_summaries {
            let cell = (s.arm, s.track);
            if !seen_summaries.insert(cell) {
                bail!(
                    "report `{}` has duplicate summary for {} / {}",
                    report.run_id,
                    s.arm.as_str(),
                    s.track.as_str()
                );
            }
            if s.wilson_95.total == 0 {
                bail!(
                    "report `{}` summary for {} / {} has total == 0 (unmeasured track cannot be scored)",
                    report.run_id,
                    s.arm.as_str(),
                    s.track.as_str()
                );
            }
            let Some(&(passes, total)) = recomputed.get(&cell) else {
                bail!(
                    "report `{}` summary for {} / {} has no matching sealed Report outcomes",
                    report.run_id,
                    s.arm.as_str(),
                    s.track.as_str()
                );
            };
            if s.wilson_95.passes != passes || s.wilson_95.total != total {
                bail!(
                    "report `{}` summary for {} / {} disagrees with sealed outcomes: summary has {}/{}, sealed outcomes have {}/{}",
                    report.run_id,
                    s.arm.as_str(),
                    s.track.as_str(),
                    s.wilson_95.passes,
                    s.wilson_95.total,
                    passes,
                    total
                );
            }
            let expected_rate = passes as f64 / total as f64;
            if !s.wilson_95.rate.is_finite()
                || !(0.0..=1.0).contains(&s.wilson_95.rate)
                || (s.wilson_95.rate - expected_rate).abs() > 1e-9
            {
                bail!(
                    "report `{}` summary for {} / {} has tampered rate {} (sealed outcomes recompute {:.12})",
                    report.run_id,
                    s.arm.as_str(),
                    s.track.as_str(),
                    s.wilson_95.rate,
                    expected_rate
                );
            }
        }
        for &(a, t) in recomputed.keys() {
            if !seen_summaries.contains(&(a, t)) {
                bail!(
                    "report `{}` is missing summary for sealed outcomes cell {} / {}",
                    report.run_id,
                    a.as_str(),
                    t.as_str()
                );
            }
        }

        // Unconditionally qualify by `arm:track` when `arm` is `None` so single-arm reports
        // from different arms can NEVER be silently compared as bare track names.
        let track_key = |a: AblationArm, t: RsiTrack| -> String {
            match arm {
                Some(_) => t.as_str().to_string(),
                None => format!("{}:{}", a.as_str(), t.as_str()),
            }
        };
        let item_key = |a: AblationArm, id: &str| -> String {
            match arm {
                Some(_) => id.trim().to_string(),
                None => format!("{}:{}", a.as_str(), id.trim()),
            }
        };

        let mut tracks = BTreeMap::new();
        for (&(a, t), &(passes, total)) in &recomputed {
            let pct = normalize_zero((passes as f64 / total as f64) * 100.0);
            tracks.insert(track_key(a, t), pct);
        }

        let items: Vec<ItemOutcomeRef> = report
            .outcomes
            .iter()
            .filter(|o| o.split == Split::Report && o.scored() && arm.is_none_or(|a| o.arm == a))
            .map(|o| {
                ItemOutcomeRef::new(
                    item_key(o.arm, &o.item_id),
                    None,
                    track_key(o.arm, o.track),
                    o.passed,
                )
            })
            .collect();

        let aggregate_pct = mean_pct(tracks.values().copied());

        Ok(Self {
            schema_version: Some(DOMAIN_SCORE_REPORT_SCHEMA.to_string()),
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
    /// `candidate_pct - incumbent_pct` in percentage points (with `-0.0` normalized to `+0.0`).
    pub delta_pp: f64,
    /// `true` iff `delta_pp < -(max_track_loss_pp + BOUNDARY_EPS_PP)`.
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
    /// `true` iff every gate check passed; `false` on any threshold, schema, score,
    /// missing-track, per-track regression, or item-integrity failure.
    pub passed: bool,
    /// Configured `max_track_loss_pp` (`None` when non-finite or `-0.0`).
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
    /// Every track where `delta_pp < -(max_track_loss_pp + BOUNDARY_EPS_PP)`.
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
/// - `gate.max_track_loss_pp` is NaN, infinite, `< 0.0`, or `-0.0`
/// - either report declares a foreign `schema_version`
/// - `incumbent.tracks` is empty
/// - either report contains any non-finite, out-of-range (`< 0.0` or `> 100.0`), empty-key,
///   or colliding track/aggregate score
/// - `candidate` is missing ANY track present in `incumbent`
/// - ANY single track regresses by more than `gate.max_track_loss_pp`
///   (`delta_pp < -(max_track_loss_pp + BOUNDARY_EPS_PP)`), EVEN IF the aggregate score increased
/// - item outcomes are one-sided (provided on only one report), omit incumbent items, move
///   an item across tracks, duplicate an `item_id`, or carry conflicting metadata
pub fn compare_reports(
    incumbent: &DomainScoreReport,
    candidate: &DomainScoreReport,
    gate: NonRegressionGate,
) -> NonRegressionVerdict {
    if !gate.max_track_loss_pp.is_finite()
        || gate.max_track_loss_pp < 0.0
        || gate.max_track_loss_pp.is_sign_negative()
    {
        let recorded = (gate.max_track_loss_pp.is_finite() && gate.max_track_loss_pp != 0.0)
            .then_some(gate.max_track_loss_pp);
        return NonRegressionVerdict::failed_early(
            incumbent,
            candidate,
            recorded,
            GateRefusalReason::InvalidThreshold,
            format!(
                "max_track_loss_pp must be finite and >= +0.0 (negative zero rejected), got {}",
                gate.max_track_loss_pp
            ),
        );
    }
    let threshold = normalize_zero(gate.max_track_loss_pp);

    if let Err(err) = incumbent.validate_schema() {
        return NonRegressionVerdict::failed_early(
            incumbent,
            candidate,
            Some(threshold),
            GateRefusalReason::InvalidSchema,
            format!("incumbent: {err}"),
        );
    }
    if let Err(err) = candidate.validate_schema() {
        return NonRegressionVerdict::failed_early(
            incumbent,
            candidate,
            Some(threshold),
            GateRefusalReason::InvalidSchema,
            format!("candidate: {err}"),
        );
    }

    if incumbent.tracks.is_empty() {
        return NonRegressionVerdict::failed_early(
            incumbent,
            candidate,
            Some(threshold),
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
                Some(threshold),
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
                Some(threshold),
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
                Some(threshold),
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
                Some(threshold),
                GateRefusalReason::InvalidScore,
                format!("candidate aggregate_pct must be finite and in 0.0..=100.0, got {agg}"),
            );
        }
    }

    let inc_agg = incumbent
        .aggregate_pct
        .map(normalize_zero)
        .or_else(|| mean_pct(inc_tracks.values().copied()));
    let cand_agg = candidate
        .aggregate_pct
        .map(normalize_zero)
        .or_else(|| mean_pct(cand_tracks.values().copied()));
    let aggregate_delta_pp = inc_agg.zip(cand_agg).map(|(i, c)| normalize_zero(c - i));

    let mut track_deltas = Vec::with_capacity(inc_tracks.len());
    let mut regressed_tracks = Vec::new();
    let mut missing_tracks = Vec::new();
    let mut min_delta_pp: Option<f64> = None;
    let mut worst_track: Option<String> = None;

    for (track, &inc_pct) in &inc_tracks {
        match cand_tracks.get(track) {
            Some(&cand_pct) => {
                let delta_pp = normalize_zero(cand_pct - inc_pct);
                let regressed = delta_pp < -(threshold + BOUNDARY_EPS_PP);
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

    let (item_regressions, item_error) = match (incumbent.items.is_empty(), candidate.items.is_empty()) {
        (true, true) => (None, None),
        (false, true) => (
            None,
            Some(format!(
                "incumbent supplied {} item outcome(s), but candidate omitted all items (one-sided item omission refused)",
                incumbent.items.len()
            )),
        ),
        (true, false) => (
            None,
            Some(format!(
                "candidate supplied {} item outcome(s), but incumbent omitted all items (one-sided item omission refused)",
                candidate.items.len()
            )),
        ),
        (false, false) => match extract_item_regressions(&incumbent.items, &candidate.items) {
            Ok(summary) => (Some(summary), None),
            Err(err) => (None, Some(err.to_string())),
        },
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
            threshold,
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
        max_track_loss_pp: Some(threshold),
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
/// Fails closed on:
/// - one-sided empty item lists
/// - empty/whitespace `item_id` or `track`
/// - duplicate trimmed `item_id` anywhere within a report (including across tracks)
/// - conflicting `status` vs `passed` on an item
/// - cross-track moved `item_id` between incumbent and candidate
/// - incumbent items omitted from candidate
/// - conflicting `family_id` metadata for the same item
pub fn extract_item_regressions(
    incumbent_items: &[ItemOutcomeRef],
    candidate_items: &[ItemOutcomeRef],
) -> Result<ItemRegressionSummary> {
    if !incumbent_items.is_empty() && candidate_items.is_empty() {
        bail!(
            "incumbent supplied {} item outcome(s), but candidate omitted all items",
            incumbent_items.len()
        );
    }
    if incumbent_items.is_empty() && !candidate_items.is_empty() {
        bail!(
            "candidate supplied {} item outcome(s), but incumbent omitted all items",
            candidate_items.len()
        );
    }

    let inc_map = index_items("incumbent", incumbent_items)?;
    let cand_map = index_items("candidate", candidate_items)?;

    let mut by_track: BTreeMap<String, TrackItemRegressions> = BTreeMap::new();
    let mut regressed_family_sets: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut missing_item_ids: Vec<String> = Vec::new();
    let mut total_paired_items = 0usize;
    let mut total_regressed_items = 0usize;
    let mut total_improved_items = 0usize;

    for (item_id, (inc_track, inc_passed, inc_fam)) in &inc_map {
        let Some((cand_track, cand_passed, cand_fam)) = cand_map.get(item_id) else {
            missing_item_ids.push(item_id.clone());
            continue;
        };

        if inc_track != cand_track {
            bail!(
                "item `{item_id}` moved tracks between incumbent (`{inc_track}`) and candidate (`{cand_track}`); refusing cross-track relabelling"
            );
        }

        let family_id = match (inc_fam, cand_fam) {
            (Some(a), Some(b)) if a != b => {
                bail!(
                    "item `{item_id}` in track `{inc_track}` has conflicting family_id between incumbent (`{a}`) and candidate (`{b}`)"
                );
            }
            (Some(a), _) => Some(a.clone()),
            (None, Some(b)) => Some(b.clone()),
            (None, None) => None,
        };

        total_paired_items += 1;
        let entry = by_track
            .entry(inc_track.clone())
            .or_insert_with(|| TrackItemRegressions {
                track: inc_track.clone(),
                paired_items: 0,
                regressed_count: 0,
                improved_count: 0,
                both_passed_count: 0,
                both_failed_count: 0,
                regressed_items: Vec::new(),
                regressed_families: Vec::new(),
            });
        entry.paired_items += 1;

        match (*inc_passed, *cand_passed) {
            (true, false) => {
                total_regressed_items += 1;
                entry.regressed_count += 1;
                if let Some(ref fam) = family_id {
                    regressed_family_sets
                        .entry(inc_track.clone())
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

    if !missing_item_ids.is_empty() {
        missing_item_ids.sort();
        bail!(
            "candidate omitted {} item outcome(s) present in incumbent: {}",
            missing_item_ids.len(),
            missing_item_ids.join(", ")
        );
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
        unpaired_incumbent_items: 0,
        unpaired_candidate_items,
        by_track,
    })
}

fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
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
    (count > 0).then(|| normalize_zero(sum / count as f64))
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
        if out.insert(key.to_string(), normalize_zero(score)).is_some() {
            return Err(format!(
                "{side} report contains duplicate track/domain `{key}` after trimming whitespace"
            ));
        }
    }
    Ok(out)
}

/// Global item index keyed by trimmed `item_id` -> `(trimmed_track, passed, trimmed_family_id)`.
type IndexedItems = BTreeMap<String, (String, bool, Option<String>)>;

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
        if let Some(status) = item.status {
            let status_passed = matches!(status, ItemOutcomeStatus::Pass);
            if status_passed != item.passed {
                bail!(
                    "{side} item `{item_id}` in track `{track}` has conflicting passed={} and status={status:?}",
                    item.passed
                );
            }
        }
        let family_id = item
            .family_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        if let Some((prev_track, _, _)) =
            out.insert(item_id.to_string(), (track.to_string(), item.passed, family_id))
        {
            bail!(
                "{side} report has duplicate item_id `{item_id}` (first in track `{prev_track}`, again in track `{track}`; item IDs must be globally unique)"
            );
        }
    }
    Ok(out)
}
