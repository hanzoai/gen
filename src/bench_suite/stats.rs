//! Pure-Rust scientific statistics engine for benchmark evaluation.
//!
//! Provides exact, dependency-free statistical primitives:
//! - Exact Wilson score confidence intervals (`wilson_ci`)
//! - Exact two-sided paired McNemar binomial test (`mcnemar_exact`)
//! - Deterministic SplitMix64/XorShift64 paired bootstrap confidence intervals (`bootstrap_paired_ci`)
//! - Paired JSONL benchmark comparison (`compare_benchmark_jsonls`)

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::Args;
use serde::{Deserialize, Serialize};

pub(super) mod journals;
mod staging;

#[cfg(test)]
mod tests;

/// Standard normal 97.5th percentile quantile for two-sided 95% confidence intervals.
pub const Z_95: f64 = 1.959_963_984_540_054;

/// Wilson score binomial confidence interval.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WilsonCi {
    pub passed: usize,
    pub total: usize,
    pub rate: f64,
    pub lower: f64,
    pub upper: f64,
    pub z: f64,
}

/// Exact two-sided paired McNemar test outcome.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McNemarResult {
    pub new_only: usize,
    pub old_only: usize,
    pub discordant: usize,
    pub p_value: f64,
    pub significant_05: bool,
    pub significant_01: bool,
}

/// Deterministic bootstrap confidence interval over paired continuous deltas.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BootstrapCi {
    pub n: usize,
    pub resamples: usize,
    pub seed: u64,
    pub observed_mean: f64,
    pub lower_95: f64,
    pub upper_95: f64,
    pub std_err: f64,
}

fn deserialize_opt_id<'de, D>(deserializer: D) -> std::result::Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let val = Option::<serde_json::Value>::deserialize(deserializer)?;
    Ok(match val {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(s)) if s.trim().is_empty() => None,
        Some(serde_json::Value::String(s)) => Some(s.trim().to_owned()),
        Some(serde_json::Value::Number(n)) if n.is_i64() || n.is_u64() => Some(n.to_string()),
        _ => {
            return Err(serde::de::Error::custom(
                "expected string or integer task ID",
            ))
        }
    })
}

/// Minimal per-task record extracted from benchmark JSONL files for paired comparison.
#[derive(Debug, Clone, Deserialize)]
struct BenchOutcomeRowRaw {
    #[serde(default, deserialize_with = "deserialize_opt_id")]
    id: Option<String>,
    #[serde(default, deserialize_with = "deserialize_opt_id")]
    task_id: Option<String>,
    #[serde(default, deserialize_with = "deserialize_opt_id")]
    question_id: Option<String>,
    task_sha256: Option<String>,
    staged_evaluation_sha256: Option<String>,
    grading_event_sha256: Option<String>,
    declared_request_sha256: Option<String>,
    dataset_sha256: Option<String>,
    document_set_sha256: Option<String>,
    #[serde(alias = "pass", alias = "solved", alias = "correct")]
    passed: bool,
    #[serde(default)]
    dry_run: bool,
    outcome: Option<String>,
    private_total: Option<usize>,
    status: Option<String>,
    winning_branch: Option<String>,
    score_kind: Option<String>,
    extract_method: Option<String>,
    finish_reason: Option<String>,
    kai_gate_reason: Option<String>,
    arm: Option<String>,
    reward_source: Option<String>,
    verifier_exit_code: Option<i32>,
    strict_follow_all: Option<bool>,
    repair_rounds: Option<usize>,
    verdict: Option<String>,
    abstained: Option<bool>,
    tool_leak: Option<bool>,
    error: Option<String>,
    #[serde(default)]
    timed_out: bool,
    #[serde(default)]
    partial: bool,
    track: Option<DeclaredTrack>,
    suite: Option<String>,
    #[serde(default)]
    total_tokens: Option<f64>,
    #[serde(default)]
    prompt_tokens: Option<f64>,
    #[serde(default)]
    completion_tokens: Option<f64>,
    #[serde(default)]
    wall_ms: Option<f64>,
    #[serde(default)]
    wall_s: Option<f64>,
    #[serde(default)]
    score: Option<f64>,
}

impl BenchOutcomeRowRaw {
    fn generation_failed(&self) -> bool {
        [self.outcome.as_deref(), self.status.as_deref()]
            .into_iter()
            .any(|value| matches!(value, Some("gen_error" | "gen_timeout")))
    }

    fn has_error(&self) -> bool {
        self.error.as_deref().is_some_and(|s| !s.trim().is_empty())
    }

    fn supports_pass(&self) -> bool {
        // CodingBench never scores partial tests or a missing grade as a pass.
        if self.partial
            || self.generation_failed()
            || matches!(
                self.outcome.as_deref(),
                Some("ungradable_functional" | "no_private_tests")
            )
        {
            return false;
        }
        if self.timed_out {
            // Terminal-Bench still grades committed work after the agent deadline.
            // A numeric reward can override the exit code in grade_task_in_vm.
            return !self.has_error()
                && matches!(self.suite.as_deref(), Some("science" | "tb41" | "custom"))
                && self.score.is_some_and(|score| score >= 1.0 - 1e-9)
                && matches!(
                    (self.reward_source.as_deref(), self.verifier_exit_code),
                    (Some("reward.txt" | "reward.json"), Some(_)) | (Some("exit_code"), Some(0))
                );
        }
        if !self.has_error() {
            return true;
        }
        // IFBench can retain the best graded answer when a later repair fails.
        let repaired = self.strict_follow_all == Some(true)
            && self.repair_rounds.is_some_and(|rounds| rounds > 0);
        // LCR grades the retained final answer independently of a recovery error.
        let answered = self.question_id.is_some()
            && self.verdict.as_deref() == Some("ANSWERED")
            && self.abstained == Some(false)
            && self.tool_leak == Some(false)
            && self.score_kind.as_deref().is_some_and(|s| !s.is_empty());
        repaired || answered
    }
}

#[derive(Debug, Clone)]
struct BenchOutcomeRow {
    source_line: usize,
    grading: Option<staging::Grade>,
    private_total: Option<usize>,
    question_id: Option<String>,
    task_sha256: Option<String>,
    document_set_sha256: Option<String>,
    passed: bool,
    reported_error: bool,
    partial: bool,
    total_tokens: Option<f64>,
    wall_ms: Option<f64>,
    score: Option<f64>,
}

/// Source declarations only. A missing track never implies a particular runtime mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeclaredTrack {
    WeightOnly,
    AdaptiveZen8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JournalCoverage {
    pub jsonl_sha256: String,
    /// A missing digest means this legacy journal cannot establish dataset identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset_sha256: Option<String>,
    pub input_tasks: usize,
    pub unmatched_tasks: usize,
    pub matched_reported_errors: usize,
    pub matched_reported_partial: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairCoverage {
    pub declared_track: Option<DeclaredTrack>,
    /// Shared tasks with the same declared content digest in both journals.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_task_digests: Option<usize>,
    /// Verdict rates use shared_tasks. Continuous metrics use only complete pairs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric_pairs: Option<MetricPairs>,
    pub candidate: JournalCoverage,
    pub baseline: JournalCoverage,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricPairs {
    pub total_tokens: usize,
    pub wall_ms: usize,
    pub score: usize,
}

/// Full paired statistical comparison between two benchmark JSONL files.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedComparison {
    pub shared_tasks: usize,
    /// Omit only when reserializing a pre-coverage summary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coverage: Option<PairCoverage>,
    pub candidate_passed: usize,
    pub baseline_passed: usize,
    pub both_pass: usize,
    pub both_fail: usize,
    pub new_only: usize,
    pub old_only: usize,
    pub delta_rate: f64,
    pub delta_pp: f64,
    pub candidate_wilson_95: WilsonCi,
    pub baseline_wilson_95: WilsonCi,
    pub mcnemar: McNemarResult,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token_delta_bootstrap_95: Option<BootstrapCi>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wall_ms_delta_bootstrap_95: Option<BootstrapCi>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score_delta_bootstrap_95: Option<BootstrapCi>,
}

/// Exact Wilson score confidence interval for `k` successes out of `n` trials.
pub fn wilson_ci(k: usize, n: usize, z: f64) -> WilsonCi {
    if n == 0 {
        return WilsonCi {
            passed: 0,
            total: 0,
            rate: 0.0,
            lower: 0.0,
            upper: 0.0,
            z,
        };
    }
    let clamped_k = k.min(n);
    let nf = n as f64;
    let p = clamped_k as f64 / nf;
    let z2 = z * z;
    let denom = 1.0 + z2 / nf;
    let center = (p + z2 / (2.0 * nf)) / denom;
    let variance_term = (p * (1.0 - p) / nf) + (z2 / (4.0 * nf * nf));
    let margin = (z * variance_term.max(0.0).sqrt()) / denom;
    WilsonCi {
        passed: clamped_k,
        total: n,
        rate: p,
        lower: (center - margin).clamp(0.0, 1.0),
        upper: (center + margin).clamp(0.0, 1.0),
        z,
    }
}

/// Lanczos approximation to `ln(Gamma(z))` (accurate to ~15 significant digits for `z > 0`).
pub fn ln_gamma(z: f64) -> f64 {
    const G: f64 = 7.0;
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];

    if z < 0.5 {
        return std::f64::consts::PI.ln()
            - (std::f64::consts::PI * z).sin().ln()
            - ln_gamma(1.0 - z);
    }

    let z_minus = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z_minus + i as f64);
    }
    let t = z_minus + G + 0.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z_minus + 0.5) * t.ln() - t + x.ln()
}

/// Log-PMF of `Binomial(n, 0.5)` at `k`: `ln(C(n, k)) - n * ln(2)`.
#[inline]
fn ln_binom_half_pmf(n: usize, k: usize) -> f64 {
    let nf = n as f64;
    let kf = k as f64;
    ln_gamma(nf + 1.0) - ln_gamma(kf + 1.0) - ln_gamma(nf - kf + 1.0) - nf * std::f64::consts::LN_2
}

/// Exact two-sided paired McNemar test p-value via exact Binomial(`new_only + old_only`, 0.5)
/// lower-tail summation in log space.
pub fn mcnemar_exact(new_only: usize, old_only: usize) -> McNemarResult {
    let n = new_only.saturating_add(old_only);
    let p_value = if n == 0 {
        1.0
    } else {
        let k = new_only.min(old_only);
        if 2 * k == n {
            1.0
        } else {
            // Compute log(sum_{i=0..=k} pmf(n, i)) stably via log-sum-exp.
            let mut log_terms = Vec::with_capacity(k + 1);
            let mut max_log = f64::NEG_INFINITY;
            for i in 0..=k {
                let lp = ln_binom_half_pmf(n, i);
                if lp > max_log {
                    max_log = lp;
                }
                log_terms.push(lp);
            }
            let sum_exp: f64 = log_terms.iter().map(|&lp| (lp - max_log).exp()).sum();
            let one_sided = (max_log + sum_exp.ln()).exp();
            (2.0 * one_sided).clamp(0.0, 1.0)
        }
    };
    McNemarResult {
        new_only,
        old_only,
        discordant: n,
        p_value,
        significant_05: p_value < 0.05,
        significant_01: p_value < 0.01,
    }
}

/// Deterministic PRNG seeded with SplitMix64 and stepped via XorShift64*.
#[derive(Debug, Clone)]
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    pub fn new(seed: u64) -> Self {
        // Run one SplitMix64 mixing round so seed=0 still produces a non-zero state.
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let state = z ^ (z >> 31);
        Self {
            state: if state == 0 {
                0xA076_1D64_78BD_642F
            } else {
                state
            },
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    pub fn gen_index(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }
}

/// Linear-interpolated quantile over a sorted non-empty slice.
fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Deterministic 95% percentile bootstrap CI over paired continuous deltas (`new_i - old_i`).
pub fn bootstrap_paired_delta_ci(deltas: &[f64], resamples: usize, seed: u64) -> BootstrapCi {
    let n = deltas.len();
    if n == 0 || resamples == 0 {
        return BootstrapCi {
            n,
            resamples,
            seed,
            observed_mean: 0.0,
            lower_95: 0.0,
            upper_95: 0.0,
            std_err: 0.0,
        };
    }
    let nf = n as f64;
    let observed_mean = deltas.iter().sum::<f64>() / nf;
    let mut rng = DeterministicRng::new(seed);
    let mut boot_means = Vec::with_capacity(resamples);
    for _ in 0..resamples {
        let mut sum = 0.0;
        for _ in 0..n {
            sum += deltas[rng.gen_index(n)];
        }
        boot_means.push(sum / nf);
    }
    let mean_boot = boot_means.iter().sum::<f64>() / resamples as f64;
    let var_boot = boot_means
        .iter()
        .map(|&m| (m - mean_boot).powi(2))
        .sum::<f64>()
        / (resamples.saturating_sub(1).max(1) as f64);
    boot_means.sort_by(|a, b| a.total_cmp(b));
    BootstrapCi {
        n,
        resamples,
        seed,
        observed_mean,
        lower_95: quantile_sorted(&boot_means, 0.025),
        upper_95: quantile_sorted(&boot_means, 0.975),
        std_err: var_boot.sqrt(),
    }
}

/// Deterministic 95% paired bootstrap CI for `new_vals[i] - old_vals[i]`.
pub fn bootstrap_paired_ci(
    new_vals: &[f64],
    old_vals: &[f64],
    resamples: usize,
    seed: u64,
) -> Result<BootstrapCi> {
    if new_vals.len() != old_vals.len() {
        bail!(
            "paired bootstrap length mismatch: new={} vs old={}",
            new_vals.len(),
            old_vals.len()
        );
    }
    let deltas: Vec<f64> = new_vals
        .iter()
        .zip(old_vals.iter())
        .map(|(a, b)| a - b)
        .collect();
    Ok(bootstrap_paired_delta_ci(&deltas, resamples, seed))
}

struct Journal {
    rows: BTreeMap<String, BenchOutcomeRow>,
    suite: Option<String>,
    track: Option<DeclaredTrack>,
    coverage: JournalCoverage,
}

impl JournalCoverage {
    fn record_match(&mut self, row: &BenchOutcomeRow) {
        self.unmatched_tasks -= 1;
        self.matched_reported_errors += usize::from(row.reported_error);
        self.matched_reported_partial += usize::from(row.partial);
    }
}

fn load_outcome_map(path: &Path) -> Result<Journal> {
    read_journal(path, false)
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit())
}

fn read_journal(path: &Path, planning: bool) -> Result<Journal> {
    let body = std::fs::read_to_string(path).context("reading comparison JSONL")?;
    let mut rows = BTreeMap::new();
    let mut suite = None;
    let mut track = None;
    let mut dataset = None;
    for (idx, line) in body.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let n = idx + 1;
        // Never echo a task ID, answer, or underlying serde value to the console.
        let raw: BenchOutcomeRowRaw = serde_json::from_str(trimmed).map_err(|e| {
            anyhow::anyhow!(
                "invalid comparison row at line {n}, column {} (requires an explicit boolean verdict)",
                e.column()
            )
        })?;
        // Older exports may keep a native planning marker without the boolean.
        let markers = [
            raw.outcome.as_deref(),
            raw.status.as_deref(),
            raw.winning_branch.as_deref(),
            raw.score_kind.as_deref(),
            raw.extract_method.as_deref(),
            raw.finish_reason.as_deref(),
            raw.kai_gate_reason.as_deref(),
            raw.reward_source.as_deref(),
        ];
        let planned = raw.dry_run || markers.contains(&Some("dry_run"));
        if planning && (!planned || raw.passed) {
            bail!("cannot resume measured rows in a dry run at line {n}");
        }
        if !planning && planned {
            bail!("dry run cannot supply comparison evidence at line {n}");
        }
        if raw.kai_gate_reason.is_some()
            || matches!(
                raw.arm.as_deref(),
                Some("raw_closed_book" | "kai_calibrated_abstention")
            )
        {
            let verdict = raw
                .verdict
                .as_deref()
                .and_then(super::omniscience::OmniscienceVerdict::parse_str);
            if !verdict.is_some_and(|v| v.agrees(raw.passed, raw.score, raw.abstained, planned)) {
                bail!("missing or inconsistent Omniscience grading evidence at line {n}");
            }
        }
        if [
            raw.task_sha256.as_deref(),
            raw.dataset_sha256.as_deref(),
            raw.document_set_sha256.as_deref(),
        ]
        .into_iter()
        .flatten()
        .any(|hash| !valid_sha256(hash))
        {
            bail!("invalid input SHA-256 at line {n}");
        }
        let input = raw.dataset_sha256.as_deref().map(str::to_ascii_lowercase);
        if rows.is_empty() || (planning && dataset.is_none()) {
            dataset = input;
        } else if (!planning || input.is_some()) && dataset != input {
            bail!("mixed or incomplete dataset identity at line {n}");
        }
        if raw.passed && !raw.supports_pass() {
            bail!("pass conflicts with execution or grading evidence at line {n}");
        }
        if raw.passed
            && raw.dataset_sha256.is_some()
            && (raw.private_total.is_some() || raw.outcome.is_some())
        {
            let coding: super::lcb::CodingBenchRecord = serde_json::from_str(trimmed)
                .map_err(|_| anyhow::anyhow!("incomplete coding evidence at line {n}"))?;
            if !coding.complete_pass(coding.private_total) {
                bail!("inconsistent coding pass at line {n}");
            }
        }
        if !planning
            && !staging::terminal(raw.suite.as_deref())
            && (raw.staged_evaluation_sha256.is_some()
                || raw.grading_event_sha256.is_some()
                || (raw.task_sha256.is_some() && raw.reward_source.is_some()))
        {
            bail!("unqualified Terminal-Bench suite for grading evidence at line {n}");
        }
        let grading = staging::Grade::observed(&raw);

        let reported_error = raw.timed_out || raw.has_error() || raw.generation_failed();
        if rows.is_empty() {
            track = raw.track;
            suite = raw.suite;
        } else if track != raw.track || suite != raw.suite {
            bail!("inconsistent comparison track or suite at line {n}");
        }
        // Omniscience and LCR have a distinct question ID beneath the task ID.
        if matches!((&raw.id, &raw.task_id), (Some(a), Some(b)) if a != b) {
            bail!("conflicting id and task_id at line {n}");
        }
        let id = raw
            .id
            .or(raw.task_id)
            .or_else(|| raw.question_id.clone())
            .with_context(|| format!("missing id/task_id/question_id at line {n}"))?;
        let std::collections::btree_map::Entry::Vacant(entry) = rows.entry(id) else {
            bail!("duplicate comparison task at line {n}");
        };
        let total_tokens = raw
            .total_tokens
            .or(match (raw.prompt_tokens, raw.completion_tokens) {
                (Some(p), Some(c)) => Some(p + c),
                _ => None,
            });
        let wall_ms = raw.wall_ms.or_else(|| raw.wall_s.map(|s| s * 1000.0));
        if [
            total_tokens,
            raw.prompt_tokens,
            raw.completion_tokens,
            wall_ms,
            raw.wall_s,
        ]
        .into_iter()
        .flatten()
        .any(|x| !x.is_finite() || x < 0.0)
        {
            bail!("invalid token count or duration at line {n}");
        }
        entry.insert(BenchOutcomeRow {
            source_line: idx,
            grading,
            private_total: raw.private_total,
            question_id: raw.question_id,
            task_sha256: raw.task_sha256.map(|hash| hash.to_ascii_lowercase()),
            document_set_sha256: raw
                .document_set_sha256
                .map(|hash| hash.to_ascii_lowercase()),
            passed: raw.passed,
            reported_error,
            partial: raw.partial,
            total_tokens,
            wall_ms,
            score: raw.score,
        });
    }
    if rows.is_empty() {
        bail!("comparison journal contains no outcome rows");
    }
    let coverage = JournalCoverage {
        jsonl_sha256: super::sha256_hex(body.as_bytes()),
        dataset_sha256: dataset,
        input_tasks: rows.len(),
        unmatched_tasks: rows.len(),
        matched_reported_errors: 0,
        matched_reported_partial: 0,
    };
    Ok(Journal {
        rows,
        suite,
        track,
        coverage,
    })
}

/// Planning and resume checks can validate paths but cannot supply paired evidence.
pub(super) fn compare_if_requested(
    candidate: Option<&Path>,
    baseline: Option<&Path>,
    dry_run: bool,
) -> Result<Option<PairedComparison>> {
    let Some(base) = baseline else {
        return Ok(None);
    };
    if dry_run {
        eprintln!("baseline comparison skipped for dry run");
        return Ok(None);
    }
    let cand = candidate.context("baseline comparison requires a candidate JSONL")?;
    // The suite already holds an exclusive reservation on its output.
    compare_reserved(cand, base, 2000, 42).map(Some)
}

fn measured_ci(deltas: &[f64], resamples: usize, seed: u64) -> Result<Option<BootstrapCi>> {
    if deltas.is_empty() {
        return Ok(None);
    }
    let ci = bootstrap_paired_delta_ci(deltas, resamples, seed);
    if ![ci.observed_mean, ci.lower_95, ci.upper_95, ci.std_err]
        .into_iter()
        .all(f64::is_finite)
    {
        bail!("paired metric exceeds the supported numeric range");
    }
    Ok(Some(ci))
}

/// Compare two benchmark result JSONL files on their shared task IDs.
pub fn compare_benchmark_jsonls(
    candidate_path: &Path,
    baseline_path: &Path,
    resamples: usize,
    seed: u64,
) -> Result<PairedComparison> {
    let _inputs = journals::comparison_inputs(candidate_path, baseline_path)?;
    compare_reserved(candidate_path, baseline_path, resamples, seed)
}

fn compare_reserved(
    candidate_path: &Path,
    baseline_path: &Path,
    resamples: usize,
    seed: u64,
) -> Result<PairedComparison> {
    if resamples < 2 {
        bail!("paired bootstrap requires at least two resamples");
    }
    let mut cand = load_outcome_map(candidate_path).context("invalid candidate journal")?;
    let mut base = load_outcome_map(baseline_path).context("invalid baseline journal")?;
    if cand.track != base.track {
        bail!("comparison requires matching declared tracks");
    }
    if cand.suite != base.suite {
        bail!("comparison requires matching benchmark suites");
    }
    if cand.coverage.dataset_sha256 != base.coverage.dataset_sha256 {
        bail!("comparison requires matching dataset digests when declared");
    }

    let mut both_pass = 0usize;
    let mut both_fail = 0usize;
    let mut new_only = 0usize;
    let mut old_only = 0usize;
    let mut token_deltas = Vec::new();
    let mut wall_deltas = Vec::new();
    let mut score_deltas = Vec::new();
    let mut matched_task_digests = 0;

    for (id, c_row) in &cand.rows {
        let Some(b_row) = base.rows.get(id) else {
            continue;
        };
        // A question used as the primary key is not extra pairing evidence.
        if c_row.question_id.as_ref().filter(|q| *q != id)
            != b_row.question_id.as_ref().filter(|q| *q != id)
        {
            bail!("shared task has conflicting or incomplete question identity");
        }
        if c_row.task_sha256 != b_row.task_sha256 {
            bail!("shared task has conflicting or incomplete task digest");
        }
        if c_row.document_set_sha256 != b_row.document_set_sha256 {
            bail!("shared task has conflicting or incomplete document set digest");
        }
        staging::check_pair(
            cand.suite.as_deref(),
            c_row.grading.as_ref(),
            b_row.grading.as_ref(),
        )?;
        matched_task_digests += usize::from(c_row.task_sha256.is_some());
        cand.coverage.record_match(c_row);
        base.coverage.record_match(b_row);
        match (c_row.passed, b_row.passed) {
            (true, true) => both_pass += 1,
            (false, false) => both_fail += 1,
            (true, false) => new_only += 1,
            (false, true) => old_only += 1,
        }
        if let (Some(ct), Some(bt)) = (c_row.total_tokens, b_row.total_tokens) {
            token_deltas.push(ct - bt);
        }
        if let (Some(cw), Some(bw)) = (c_row.wall_ms, b_row.wall_ms) {
            wall_deltas.push(cw - bw);
        }
        if let (Some(cs), Some(bs)) = (c_row.score, b_row.score) {
            score_deltas.push(cs - bs);
        }
    }

    let shared_tasks = both_pass + both_fail + new_only + old_only;
    if shared_tasks == 0 {
        bail!("no shared tasks between comparison journals");
    }
    let candidate_passed = both_pass + new_only;
    let baseline_passed = both_pass + old_only;
    let candidate_wilson_95 = wilson_ci(candidate_passed, shared_tasks, Z_95);
    let baseline_wilson_95 = wilson_ci(baseline_passed, shared_tasks, Z_95);
    let delta_rate = candidate_wilson_95.rate - baseline_wilson_95.rate;

    Ok(PairedComparison {
        shared_tasks,
        coverage: Some(PairCoverage {
            declared_track: cand.track,
            matched_task_digests: Some(matched_task_digests),
            metric_pairs: Some(MetricPairs {
                total_tokens: token_deltas.len(),
                wall_ms: wall_deltas.len(),
                score: score_deltas.len(),
            }),
            candidate: cand.coverage,
            baseline: base.coverage,
        }),
        candidate_passed,
        baseline_passed,
        both_pass,
        both_fail,
        new_only,
        old_only,
        delta_rate,
        delta_pp: delta_rate * 100.0,
        candidate_wilson_95,
        baseline_wilson_95,
        mcnemar: mcnemar_exact(new_only, old_only),
        token_delta_bootstrap_95: measured_ci(&token_deltas, resamples, seed)?,
        wall_ms_delta_bootstrap_95: measured_ci(&wall_deltas, resamples, seed)?,
        score_delta_bootstrap_95: measured_ci(&score_deltas, resamples, seed)?,
    })
}

/// CLI arguments for `gen bench stats`.
#[derive(Args, Debug, Clone)]
pub struct StatsArgs {
    /// Scored candidate JSONL with unique task IDs and boolean verdicts (requires `--baseline-jsonl`)
    #[arg(long)]
    pub candidate_jsonl: Option<PathBuf>,
    /// Baseline JSONL file for paired comparison (requires `--candidate-jsonl`)
    #[arg(long)]
    pub baseline_jsonl: Option<PathBuf>,
    /// Direct Wilson CI numerator (passed count)
    #[arg(long)]
    pub passed: Option<usize>,
    /// Direct Wilson CI denominator (total count)
    #[arg(long)]
    pub total: Option<usize>,
    /// Direct McNemar discordant count: candidate passed, baseline failed
    #[arg(long)]
    pub new_only: Option<usize>,
    /// Direct McNemar discordant count: baseline passed, candidate failed
    #[arg(long)]
    pub old_only: Option<usize>,
    /// Z-score quantile for Wilson CI (default 1.959964 for 95% CI)
    #[arg(long, default_value_t = Z_95)]
    pub z: f64,
    /// Number of bootstrap resamples for continuous paired deltas (minimum two)
    #[arg(long, default_value_t = 2000)]
    pub resamples: usize,
    /// Deterministic PRNG seed for bootstrap resampling
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Emit machine-readable JSON (default true)
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub json: bool,
}

/// Execute `gen bench stats`.
pub fn run_stats_cli(args: &StatsArgs) -> Result<()> {
    let modes = [
        args.candidate_jsonl.is_some() || args.baseline_jsonl.is_some(),
        args.new_only.is_some() || args.old_only.is_some(),
        args.passed.is_some() || args.total.is_some(),
    ];
    if modes.iter().filter(|&&used| used).count() > 1 {
        bail!("choose one statistics input mode");
    }
    let payload = if let (Some(cand), Some(base)) = (&args.candidate_jsonl, &args.baseline_jsonl) {
        let cmp = compare_benchmark_jsonls(cand, base, args.resamples, args.seed)?;
        serde_json::to_value(cmp)?
    } else if let (Some(new_only), Some(old_only)) = (args.new_only, args.old_only) {
        new_only
            .checked_add(old_only)
            .context("discordant count overflow")?;
        let mc = mcnemar_exact(new_only, old_only);
        serde_json::to_value(mc)?
    } else if let (Some(passed), Some(total)) = (args.passed, args.total) {
        if total == 0 || passed > total || args.z <= 0.0 || !(args.z * args.z).is_finite() {
            bail!("Wilson input requires passed <= total, positive total and a finite positive Z quantile");
        }
        let w = wilson_ci(passed, total, args.z);
        if !w.lower.is_finite() || !w.upper.is_finite() {
            bail!("Wilson interval exceeds the supported numeric range");
        }
        serde_json::to_value(w)?
    } else {
        bail!(
            "specify either (--candidate-jsonl & --baseline-jsonl), (--new-only & --old-only), or (--passed & --total)"
        );
    };

    if args.json {
        println!("{}", serde_json::to_string_pretty(&payload)?);
    } else {
        println!("{payload}");
    }
    Ok(())
}
