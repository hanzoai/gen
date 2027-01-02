//! Statistical & efficiency engine for `RecursiveSI v1`:
//! - Exact paired McNemar two-sided binomial p-value + continuity-corrected chi2
//! - Exact Wilson score 95% confidence interval
//! - `$/pp` and `kWh/pp` efficiency metrics
//! - Weight-vs-System attribution decomposition

use std::collections::BTreeMap;

use anyhow::{bail, Result};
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

// ---------------------------------------------------------------------------
// Exact paired sign-flip permutation test & Holm-Bonferroni step-down adjuster
// ---------------------------------------------------------------------------

/// Minimum paired seeds for exploratory screening (`p_min = 2 / 2^5 = 0.0625 > 0.05`).
pub const MIN_EXPLORATORY_SEEDS: usize = 5;

/// Minimum paired seeds for confirmatory RSI factorial studies (`p_min = 2 / 2^12 = 0.00048828125`).
pub const MIN_CONFIRMATORY_SEEDS: usize = 12;

/// Maximum simultaneous Holm-Bonferroni comparisons supported at `n = 12` and `alpha = 0.05`
/// (`64 * 2 / 4096 = 0.03125 < 0.05`).
pub const MAX_HOLM_COMPARISONS_AT_N12: usize = 64;

/// Maximum `n` for full exact `2^n` Gray-code enumeration (`2^20 = 1,048,576` sign assignments).
const EXACT_SIGN_FLIP_MAX_N: usize = 20;

/// Deterministic Monte Carlo permutation budget when `n > EXACT_SIGN_FLIP_MAX_N`.
const MC_SIGN_FLIP_PERMUTATIONS: u64 = 100_000;

/// Minimum achievable exact two-sided sign-flip permutation p-value for `n` paired seeds:
/// `p_min(n) = 2 / 2^n = 2^{-(n-1)}`.
pub fn min_two_sided_sign_flip_p(n: usize) -> f64 {
    if n == 0 {
        return 1.0;
    }
    if n == 1 {
        return 1.0;
    }
    if n > 1022 {
        return 0.0;
    }
    (-((n - 1) as f64)).exp2().min(1.0)
}

/// Output of an exact (for `n <= 20`) or deterministic Monte Carlo (for `n > 20`)
/// two-sided paired sign-flip permutation test.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignFlipPermutationResult {
    pub n_pairs: usize,
    pub mean_diff: f64,
    pub exact: bool,
    pub permutations_evaluated: u64,
    pub extreme_count: u64,
    pub p_value: f64,
    pub min_achievable_p: f64,
}

/// Exact two-sided paired sign-flip permutation test over paired seed differences `d_i = cand_i - base_i`.
///
/// For `n <= 20`, enumerates all `2^n` sign assignments `s in {-1, +1}^n` using Gray-code
/// updates in `O(2^n)` time with IEEE-754 tie tolerance (`1e-12 * max(1, |T_obs|)`).
/// Fails closed on empty or non-finite inputs.
pub fn exact_paired_sign_flip_permutation(diffs: &[f64]) -> Result<SignFlipPermutationResult> {
    let n = diffs.len();
    if n == 0 {
        bail!("paired sign-flip permutation test requires at least 1 paired difference");
    }
    if diffs.iter().any(|d| !d.is_finite()) {
        bail!("paired sign-flip permutation test received non-finite difference");
    }

    let obs_sum: f64 = diffs.iter().sum();
    let mean_diff = obs_sum / (n as f64);
    let abs_obs = obs_sum.abs();
    let eps = 1e-12 * abs_obs.max(1.0);
    let threshold = abs_obs - eps;
    let min_p = min_two_sided_sign_flip_p(n);

    if n <= EXACT_SIGN_FLIP_MAX_N {
        let total: u64 = 1u64 << n;
        let mut extreme: u64 = 0;

        // Enumerate all 2^n sign vectors via Gray code so each step flips exactly one sign.
        // Start at mask = 0 -> all signs = +1, sum = obs_sum.
        let mut running_sum = obs_sum;
        let mut prev_gray: u64 = 0;
        let mut signs = vec![1.0_f64; n];

        if running_sum.abs() >= threshold {
            extreme += 1;
        }
        for step in 1..total {
            let gray = step ^ (step >> 1);
            let changed_bit = (gray ^ prev_gray).trailing_zeros() as usize;
            prev_gray = gray;
            // Flip sign at `changed_bit` (+1 -> -1 subtracts 2*d; -1 -> +1 adds 2*d).
            let new_sign = -signs[changed_bit];
            signs[changed_bit] = new_sign;
            running_sum += 2.0 * new_sign * diffs[changed_bit];
            if running_sum.abs() >= threshold {
                extreme += 1;
            }
        }

        let p_value = ((extreme as f64) / (total as f64)).clamp(0.0, 1.0);
        return Ok(SignFlipPermutationResult {
            n_pairs: n,
            mean_diff,
            exact: true,
            permutations_evaluated: total,
            extreme_count: extreme,
            p_value,
            min_achievable_p: min_p,
        });
    }

    // Deterministic SplitMix64 Monte Carlo sign-flip permutation for n > 20.
    let mut state: u64 = 0x5A70_21E8_9B4C_13D7 ^ (n as u64);
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    let mut extreme: u64 = 0;
    for _ in 0..MC_SIGN_FLIP_PERMUTATIONS {
        let mut sum = 0.0_f64;
        let mut bits: u64 = 0;
        for (i, &d) in diffs.iter().enumerate() {
            if i % 64 == 0 {
                bits = next_u64();
            }
            if ((bits >> (i % 64)) & 1) == 1 {
                sum += d;
            } else {
                sum -= d;
            }
        }
        if sum.abs() >= threshold {
            extreme += 1;
        }
    }
    let p_value = ((extreme + 1) as f64 / (MC_SIGN_FLIP_PERMUTATIONS + 1) as f64).clamp(0.0, 1.0);
    Ok(SignFlipPermutationResult {
        n_pairs: n,
        mean_diff,
        exact: false,
        permutations_evaluated: MC_SIGN_FLIP_PERMUTATIONS,
        extreme_count: extreme,
        p_value,
        min_achievable_p: min_p,
    })
}

/// Convenience wrapper computing [`exact_paired_sign_flip_permutation`] from paired
/// `(baseline[i], candidate[i])` seed scores (`diff_i = candidate[i] - baseline[i]`).
pub fn paired_sign_flip_from_scores(
    baseline: &[f64],
    candidate: &[f64],
) -> Result<SignFlipPermutationResult> {
    if baseline.len() != candidate.len() {
        bail!(
            "paired sign-flip test requires equal seed counts (baseline={}, candidate={})",
            baseline.len(),
            candidate.len()
        );
    }
    let diffs: Vec<f64> = baseline
        .iter()
        .zip(candidate.iter())
        .map(|(&b, &c)| c - b)
        .collect();
    exact_paired_sign_flip_permutation(&diffs)
}

/// Holm-Bonferroni step-down family-wise error rate (FWER) adjusted p-values.
///
/// Sorts raw p-values ascending `p_(0) <= p_(1) <= ... <= p_(m-1)`, enforces monotonic
/// step-down adjustment `p_adj_(k) = min(1.0, max(p_adj_(k-1), (m - k) * p_(k)))`,
/// and returns adjusted p-values in the original input order.
/// Fails closed if any raw p-value is non-finite or outside `[0.0, 1.0]`.
pub fn holm_bonferroni_adjust(raw_p_values: &[f64]) -> Result<Vec<f64>> {
    let m = raw_p_values.len();
    if m == 0 {
        return Ok(Vec::new());
    }
    for (idx, &p) in raw_p_values.iter().enumerate() {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            bail!("invalid raw p-value at index {idx}: {p} (must be finite in [0.0, 1.0])");
        }
    }

    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| {
        raw_p_values[a]
            .total_cmp(&raw_p_values[b])
            .then_with(|| a.cmp(&b))
    });

    let mut adjusted = vec![0.0_f64; m];
    let mut running_max = 0.0_f64;
    for (rank, &orig_idx) in order.iter().enumerate() {
        let factor = (m - rank) as f64;
        let scaled = (raw_p_values[orig_idx] * factor).min(1.0);
        running_max = running_max.max(scaled);
        adjusted[orig_idx] = running_max;
    }
    Ok(adjusted)
}

#[cfg(test)]
mod sign_flip_and_holm_tests {
    use super::*;

    #[test]
    fn exact_sign_flip_math_n5_and_n12() {
        // n = 5 strictly positive paired differences -> p_min = 2 / 32 = 0.0625 (cannot clear alpha = 0.05!)
        let d5 = [1.2, 0.8, 1.5, 0.9, 1.1];
        let r5 = exact_paired_sign_flip_permutation(&d5).unwrap();
        assert!(r5.exact);
        assert_eq!(r5.n_pairs, 5);
        assert_eq!(r5.permutations_evaluated, 32);
        assert_eq!(r5.extreme_count, 2);
        assert!((r5.p_value - 0.0625).abs() < 1e-15);
        assert!((r5.min_achievable_p - 0.0625).abs() < 1e-15);
        assert!(r5.p_value > 0.05);

        // n = 12 strictly positive paired differences -> p_min = 2 / 4096 = 0.00048828125!
        let d12 = [1.0, 1.1, 0.9, 1.2, 1.05, 0.95, 1.3, 0.85, 1.15, 1.02, 0.98, 1.07];
        let r12 = exact_paired_sign_flip_permutation(&d12).unwrap();
        assert!(r12.exact);
        assert_eq!(r12.n_pairs, 12);
        assert_eq!(r12.permutations_evaluated, 4096);
        assert_eq!(r12.extreme_count, 2);
        let expected_p12 = 2.0 / 4096.0;
        assert!((r12.p_value - expected_p12).abs() < 1e-15);
        assert!((r12.min_achievable_p - 0.00048828125).abs() < 1e-15);
        assert!(r12.p_value <= 0.00048828125);
    }

    #[test]
    fn exact_sign_flip_zero_diff_is_p_one() {
        let zeros = [0.0; 12];
        let r = exact_paired_sign_flip_permutation(&zeros).unwrap();
        assert_eq!(r.extreme_count, 4096);
        assert!((r.p_value - 1.0).abs() < 1e-15);
    }

    #[test]
    fn holm_bonferroni_step_down_and_64_comparisons_at_n12() {
        // Classic 4-comparison textbook example:
        // raw: [0.01, 0.04, 0.03, 0.005]
        // sorted: 0.005 (x4=0.02), 0.01 (x3=0.03), 0.03 (x2=0.06), 0.04 (x1=0.04 -> max(0.06, 0.04)=0.06)
        let adj = holm_bonferroni_adjust(&[0.01, 0.04, 0.03, 0.005]).unwrap();
        assert!((adj[3] - 0.02).abs() < 1e-15);
        assert!((adj[0] - 0.03).abs() < 1e-15);
        assert!((adj[2] - 0.06).abs() < 1e-15);
        assert!((adj[1] - 0.06).abs() < 1e-15);

        // At n = 12, p_min = 2 / 4096 = 0.00048828125 supports Holm-Bonferroni across 64 comparisons!
        let p_n12 = min_two_sided_sign_flip_p(12);
        let raw_64 = vec![p_n12; 64];
        let adj_64 = holm_bonferroni_adjust(&raw_64).unwrap();
        assert!((adj_64[0] - 64.0 * p_n12).abs() < 1e-15);
        assert!((adj_64[0] - 0.03125).abs() < 1e-15);
        assert!(adj_64[0] < 0.05);

        // Invalid p-values fail closed.
        assert!(holm_bonferroni_adjust(&[f64::NAN]).is_err());
        assert!(holm_bonferroni_adjust(&[-0.01]).is_err());
        assert!(holm_bonferroni_adjust(&[1.01]).is_err());
    }
}
