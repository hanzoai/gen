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

    McNemarResult {
        n11,
        baseline_only_b: b,
        candidate_only_c: c,
        n00,
        chi2_corrected,
        exact_p_value,
        delta_pp,
    }
}

/// Fewest paired items for which an arm comparison is labelled. Below this an
/// exact McNemar cannot reach alpha 0.05 two-sided unless almost every discordant pair agrees.
pub const MIN_PAIRED_ITEMS: usize = 20;

/// Fewest discordant pairs (one arm passed, the other failed) for which a comparison is labelled.
/// With fewer than six, an exact two-sided McNemar cannot reach 0.05 whatever they say, and a
/// comparison where the arms all but agree is most often one arm read twice.
pub const MIN_DISCORDANT_PAIRS: usize = 6;

/// One item scored under the baseline and under a candidate. `same_run` is true
/// when the two rows share a model call (a request id in common), so the pair is a run compared to itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pair {
    pub baseline: bool,
    pub candidate: bool,
    pub same_run: bool,
}

/// Why a comparison is not labelled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Refusal {
    SelfPaired,
    TooFewItems,
    BaselineZero,
    TooFewDiscordant,
}

impl Refusal {
    pub fn code(self) -> &'static str {
        match self {
            Refusal::SelfPaired => "self_paired",
            Refusal::TooFewItems => "too_few_items",
            Refusal::BaselineZero => "baseline_zero",
            Refusal::TooFewDiscordant => "too_few_discordant",
        }
    }
}

/// Labelled paired comparison, or the reason there is none. Any pair that is one run read twice,
/// fewer than [`MIN_PAIRED_ITEMS`] items, a baseline that passes nothing (the arm is then compared
/// against a floor, not a model), and fewer than [`MIN_DISCORDANT_PAIRS`] discordant pairs are all
/// refused, in that order.
pub fn compare(pairs: &[Pair]) -> Result<McNemarResult, Refusal> {
    if pairs.iter().any(|p| p.same_run) {
        return Err(Refusal::SelfPaired);
    }
    if pairs.len() < MIN_PAIRED_ITEMS {
        return Err(Refusal::TooFewItems);
    }
    if !pairs.iter().any(|p| p.baseline) {
        return Err(Refusal::BaselineZero);
    }
    if pairs.iter().filter(|p| p.baseline != p.candidate).count() < MIN_DISCORDANT_PAIRS {
        return Err(Refusal::TooFewDiscordant);
    }
    let plain: Vec<(bool, bool)> = pairs.iter().map(|p| (p.baseline, p.candidate)).collect();
    Ok(paired_mcnemar(&plain))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EfficiencyMetrics {
    /// `None` is unknown: some item in the cell reported no cost.
    pub total_usd: Option<f64>,
    pub total_kwh: Option<f64>,
    pub delta_pp_vs_baseline: f64,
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
    delta_pp: f64,
) -> EfficiencyMetrics {
    let gain = delta_pp > 1e-9;
    let per_pp = |arm: Option<f64>, base: Option<f64>| match (arm, base) {
        (Some(a), Some(b)) if gain => Some((a - b).max(0.0) / delta_pp),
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
