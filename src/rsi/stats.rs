//! Statistical & efficiency engine for `RecursiveSI v1`:
//! - Exact paired McNemar two-sided binomial p-value + continuity-corrected chi2
//! - Exact Wilson score 95% confidence interval
//! - `$/pp` and `kWh/pp` efficiency metrics
//! - Weight-vs-System attribution decomposition

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::spec::AblationArm;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WilsonCi95 {
    pub passes: usize,
    pub total: usize,
    pub rate: f64,
    pub lower: f64,
    pub upper: f64,
}

/// Exact Wilson score 95% confidence interval (`z = 1.959963984540054`).
/// With no items nothing is known: the interval is the whole of `[0, 1]`, not a point at zero.
pub fn wilson_ci_95(passes: usize, total: usize) -> WilsonCi95 {
    if total == 0 {
        return WilsonCi95 {
            passes: 0,
            total: 0,
            rate: 0.0,
            lower: 0.0,
            upper: 1.0,
        };
    }
    const Z: f64 = 1.959963984540054;
    let z2 = Z * Z;
    let n = total as f64;
    let p = (passes.min(total) as f64) / n;
    let denom = 1.0 + z2 / n;
    let center = (p + z2 / (2.0 * n)) / denom;
    let half = (Z / denom) * ((p * (1.0 - p) / n) + (z2 / (4.0 * n * n))).sqrt();
    WilsonCi95 {
        passes,
        total,
        rate: p,
        lower: (center - half).clamp(0.0, 1.0),
        upper: (center + half).clamp(0.0, 1.0),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McNemarResult {
    /// Both baseline and candidate passed.
    pub n11: usize,
    /// Baseline passed, candidate failed (`b`).
    pub baseline_only_b: usize,
    /// Baseline failed, candidate passed (`c`).
    pub candidate_only_c: usize,
    /// Both failed.
    pub n00: usize,
    /// Continuity-corrected McNemar chi-squared statistic.
    pub chi2_corrected: f64,
    /// Exact two-sided binomial p-value on discordant pairs `b + c`.
    pub exact_p_value: f64,
    /// Percentage-point gain `(candidate_rate - baseline_rate) * 100`.
    pub delta_pp: f64,
    /// 95% interval on that difference, in percentage points: Newcombe's hybrid score interval for
    /// paired proportions. It has width when no pair disagrees, which a Wald interval would not.
    pub delta_pp_lower: f64,
    pub delta_pp_upper: f64,
}

/// Newcombe (1998, method 10) 95% interval for `p_cand - p_base` over `n` pairs, as fractions, where
/// `n11` pairs passed under both, `b` under the baseline only and `c` under the candidate only.
fn paired_difference_ci(n11: usize, b: usize, c: usize, n00: usize) -> (f64, f64) {
    let n = n11 + b + c + n00;
    if n == 0 {
        return (-1.0, 1.0);
    }
    let nf = n as f64;
    let (p_base, p_cand) = ((n11 + b) as f64 / nf, (n11 + c) as f64 / nf);
    let (base, cand) = (wilson_ci_95(n11 + b, n), wilson_ci_95(n11 + c, n));
    // Newcombe's corrected phi. The products are taken in f64: over 130,000 pairs they pass u64.
    let (a, bf, cf, d) = (n11 as f64, b as f64, c as f64, n00 as f64);
    let margins = (a + bf) * (cf + d) * (a + cf) * (bf + d);
    let phi = if margins > 0.0 {
        // The continuity correction takes n/2 off a positive ad - bc, and a product that does not
        // pass n/2 counts as none: a table with no disagreement keeps a width.
        let prod = a * d - bf * cf;
        let corrected = if prod > nf / 2.0 {
            prod - nf / 2.0
        } else if prod >= 0.0 {
            0.0
        } else {
            prod
        };
        corrected / margins.sqrt()
    } else {
        0.0
    };
    let diff = p_cand - p_base;
    let lower_gap = ((p_cand - cand.lower).powi(2) + (base.upper - p_base).powi(2)
        - 2.0 * phi * (p_cand - cand.lower) * (base.upper - p_base))
        .max(0.0);
    let upper_gap = ((cand.upper - p_cand).powi(2) + (p_base - base.lower).powi(2)
        - 2.0 * phi * (cand.upper - p_cand) * (p_base - base.lower))
        .max(0.0);
    ((diff - lower_gap.sqrt()).max(-1.0), (diff + upper_gap.sqrt()).min(1.0))
}

fn log_factorial(n: usize) -> f64 {
    if n <= 1 {
        return 0.0;
    }
    // Exact sum for modest n (up to 10k), Stirling approximation beyond.
    if n <= 10_000 {
        (2..=n).map(|k| (k as f64).ln()).sum()
    } else {
        let nf = n as f64;
        nf * nf.ln() - nf + 0.5 * (2.0 * std::f64::consts::PI * nf).ln() + 1.0 / (12.0 * nf)
    }
}

fn exact_two_sided_binomial_p(k_small: usize, n: usize) -> f64 {
    if n == 0 {
        return 1.0;
    }
    let log_n_fact = log_factorial(n);
    let log_half_n = -(n as f64) * std::f64::consts::LN_2;
    let mut tail = 0.0_f64;
    for k in 0..=k_small {
        let log_comb = log_n_fact - log_factorial(k) - log_factorial(n - k);
        tail += (log_comb + log_half_n).exp();
    }
    (2.0 * tail).min(1.0)
}

/// Exact two-sided McNemar p-value for the discordant pair counts `(b, c)`.
pub fn exact_mcnemar_p(b: u64, c: u64) -> f64 {
    exact_two_sided_binomial_p(b.min(c) as usize, (b + c) as usize)
}

/// Exact paired McNemar test over `(baseline_pass, candidate_pass)` item pairs.
pub fn paired_mcnemar(pairs: &[(bool, bool)]) -> McNemarResult {
    let mut n11 = 0usize;
    let mut b = 0usize;
    let mut c = 0usize;
    let mut n00 = 0usize;

    for &(base_ok, cand_ok) in pairs {
        match (base_ok, cand_ok) {
            (true, true) => n11 += 1,
            (true, false) => b += 1,
            (false, true) => c += 1,
            (false, false) => n00 += 1,
        }
    }

    let n_disc = b + c;
    let chi2_corrected = if n_disc == 0 {
        0.0
    } else {
        let diff = (b as f64 - c as f64).abs();
        let adj = (diff - 1.0).max(0.0);
        (adj * adj) / (n_disc as f64)
    };
    let exact_p_value = exact_two_sided_binomial_p(b.min(c), n_disc);

    let total = pairs.len().max(1) as f64;
    let base_rate = (n11 + b) as f64 / total;
    let cand_rate = (n11 + c) as f64 / total;
    let delta_pp = (cand_rate - base_rate) * 100.0;
    let (lower, upper) = paired_difference_ci(n11, b, c, n00);

    McNemarResult {
        n11,
        baseline_only_b: b,
        candidate_only_c: c,
        n00,
        chi2_corrected,
        exact_p_value,
        delta_pp,
        delta_pp_lower: lower * 100.0,
        delta_pp_upper: upper * 100.0,
    }
}

/// Fewest paired items for which an arm comparison is labelled. Below this an
/// exact McNemar cannot reach alpha 0.05 two-sided unless almost every discordant pair agrees.
pub const MIN_PAIRED_ITEMS: usize = 20;

/// Fewest discordant pairs (one arm passed, the other failed) for which a comparison can say anything.
/// With fewer than six, an exact two-sided McNemar cannot reach 0.05 whatever they say, and a
/// comparison where the arms all but agree is most often one arm read twice. Such a comparison is
/// reported as inconclusive, with its counts, its p and its interval: it is not hidden.
pub const MIN_DISCORDANT_PAIRS: usize = 6;

/// One item scored under the baseline and under a candidate. `same_run` is true
/// when the two rows share a model call (a request id in common), so the pair is a run compared to itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pair {
    pub baseline: bool,
    pub candidate: bool,
    pub same_run: bool,
}

/// Why a comparison cannot be made at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Refusal {
    SelfPaired,
    TooFewItems,
    BaselineZero,
}

impl Refusal {
    pub fn code(self) -> &'static str {
        match self {
            Refusal::SelfPaired => "self_paired",
            Refusal::TooFewItems => "too_few_items",
            Refusal::BaselineZero => "baseline_zero",
        }
    }
}

/// A paired comparison that was made. It is `inconclusive` when fewer than [`MIN_DISCORDANT_PAIRS`]
/// pairs disagree: the counts, p and interval are the arms' own, and they decide nothing.
#[derive(Debug, Clone)]
pub struct Comparison {
    pub mcnemar: McNemarResult,
    pub inconclusive: bool,
}

/// Paired comparison, or the reason there is none. Any pair that is one run read twice, fewer than
/// [`MIN_PAIRED_ITEMS`] items, and a baseline that passes nothing (the arm is then compared against a
/// floor, not a model) are refused, in that order. Too few discordant pairs is reported, not refused.
pub fn compare(pairs: &[Pair]) -> Result<Comparison, Refusal> {
    if pairs.iter().any(|p| p.same_run) {
        return Err(Refusal::SelfPaired);
    }
    if pairs.len() < MIN_PAIRED_ITEMS {
        return Err(Refusal::TooFewItems);
    }
    if !pairs.iter().any(|p| p.baseline) {
        return Err(Refusal::BaselineZero);
    }
    let plain: Vec<(bool, bool)> = pairs.iter().map(|p| (p.baseline, p.candidate)).collect();
    let mcnemar = paired_mcnemar(&plain);
    let inconclusive = mcnemar.baseline_only_b + mcnemar.candidate_only_c < MIN_DISCORDANT_PAIRS;
    Ok(Comparison { mcnemar, inconclusive })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EfficiencyMetrics {
    /// `None` is unknown: some item in the cell reported no cost.
    pub total_usd: Option<f64>,
    pub total_kwh: Option<f64>,
    /// `None` is unknown: no labelled comparison against the baseline.
    pub delta_pp_vs_baseline: Option<f64>,
    /// Incremental USD spent per percentage point gained (`None` if `delta_pp <= 0` or a cost is unknown).
    pub usd_per_pp: Option<f64>,
    /// Incremental kWh consumed per percentage point gained (`None` if `delta_pp <= 0` or a cost is unknown).
    pub kwh_per_pp: Option<f64>,
}

pub fn compute_efficiency(
    arm_usd: Option<f64>,
    arm_kwh: Option<f64>,
    baseline_usd: Option<f64>,
    baseline_kwh: Option<f64>,
    delta_pp: Option<f64>,
) -> EfficiencyMetrics {
    let per_pp = |arm: Option<f64>, base: Option<f64>| match (arm, base, delta_pp) {
        (Some(a), Some(b), Some(d)) if d > 1e-9 => Some((a - b).max(0.0) / d),
        _ => None,
    };
    EfficiencyMetrics {
        total_usd: arm_usd,
        total_kwh: arm_kwh,
        delta_pp_vs_baseline: delta_pp,
        usd_per_pp: per_pp(arm_usd, baseline_usd),
        kwh_per_pp: per_pp(arm_kwh, baseline_kwh),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeightVsSystemAttribution {
    pub baseline_rate_pp: f64,
    pub combined_rate_pp: f64,
    pub total_gain_pp: f64,
    pub weight_gain_pp: f64,
    pub rag_gain_pp: f64,
    pub persistent_memory_gain_pp: f64,
    pub harness_evolution_gain_pp: f64,
    pub system_best_single_gain_pp: f64,
    pub system_additive_gain_pp: f64,
    pub interaction_synergy_pp: f64,
    /// Fraction of total gain attributable to weight-space edits (`neural_edit`).
    pub weight_share: f64,
    /// Fraction of total gain attributable to non-weight system components.
    pub system_share: f64,
    /// Residual interaction/synergy share.
    pub interaction_share: f64,
}

/// Decompose `unrestricted_combined` improvement over `frozen_baseline` into
/// weight-space (`neural_edit`), system (`rag`, `persistent_memory`,
/// `harness_evolution`), and interaction synergy.
///
/// `None` unless every arm has a rate: a missing arm is unknown, and reading it
/// as 0% would invent a gain or a loss.
pub fn compute_weight_vs_system_attribution(
    arm_rates_0_to_1: &BTreeMap<AblationArm, f64>,
) -> Option<WeightVsSystemAttribution> {
    if AblationArm::ALL.iter().any(|a| !arm_rates_0_to_1.contains_key(a)) {
        return None;
    }
    let pct = |arm: AblationArm| arm_rates_0_to_1[&arm] * 100.0;
    let base = pct(AblationArm::FrozenBaseline);
    let comb = pct(AblationArm::UnrestrictedCombined);
    let w_gain = pct(AblationArm::NeuralEdit) - base;
    let rag_gain = pct(AblationArm::Rag) - base;
    let mem_gain = pct(AblationArm::PersistentMemory) - base;
    let harn_gain = pct(AblationArm::HarnessEvolution) - base;

    let total_gain = comb - base;
    let sys_best = rag_gain.max(mem_gain).max(harn_gain);
    let sys_add = rag_gain + mem_gain + harn_gain;
    let interaction = total_gain - w_gain - sys_add;

    let (weight_share, system_share, interaction_share) = if total_gain.abs() > 1e-9 {
        (
            w_gain / total_gain,
            sys_add / total_gain,
            interaction / total_gain,
        )
    } else {
        (0.0, 0.0, 0.0)
    };

    Some(WeightVsSystemAttribution {
        baseline_rate_pp: base,
        combined_rate_pp: comb,
        total_gain_pp: total_gain,
        weight_gain_pp: w_gain,
        rag_gain_pp: rag_gain,
        persistent_memory_gain_pp: mem_gain,
        harness_evolution_gain_pp: harn_gain,
        system_best_single_gain_pp: sys_best,
        system_additive_gain_pp: sys_add,
        interaction_synergy_pp: interaction,
        weight_share,
        system_share,
        interaction_share,
    })
}
