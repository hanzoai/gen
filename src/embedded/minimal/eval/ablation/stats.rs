//! Exact statistical & Pareto frontier primitives for pre-registered tooling ablations.
//!
//! - Exact Wilson 95% score CI (delegating to `hanzo_rsi::eval_tool::wilson_ci`)
//! - Exact two-sided McNemar binomial p-value (delegating to `hanzo_rsi::eval_tool::exact_mcnemar_p_value`)
//! - Step-down Holm-Bonferroni family-wise error correction across arms
//! - Exact two-sided paired Wilcoxon signed-rank test via doubled-rank DP (exact with ties up to n<=100)
//! - 3D Pareto frontier (`pass@1` ↑, `tokens/solved` ↓, `wall_s/solved` ↓)
//! - Exact promotion decision rule

use serde::{Deserialize, Serialize};

use super::super::super::rsi::eval_tool::{exact_mcnemar_p_value, wilson_ci};

/// Two-sided 95% z-score (`Phi^-1(0.975)`).
pub const Z_95: f64 = 1.959_963_984_540_054;
/// Maximum permitted infra error rate (`5%`).
pub const MAX_INFRA_ERROR_RATE: f64 = 0.05;
/// Significance threshold for accuracy-lift promotion.
pub const ALPHA_PROMOTE: f64 = 0.05;
/// Maximum permitted token or latency regression (`+15%`) under accuracy-lift promotion.
pub const MAX_REGRESSION_PCT: f64 = 15.0;
/// Minimum accuracy delta (`-1pp`) for non-inferior efficiency-win promotion.
pub const NON_INFERIOR_DELTA: f64 = -0.01;
/// Minimum token or latency reduction (`-10%`) for efficiency-win promotion.
pub const MIN_EFFICIENCY_CUT_PCT: f64 = -10.0;

const EPS: f64 = 1e-12;

/// Exact 95% Wilson score interval `(lower, upper)` for `passed / total`.
pub fn wilson_ci_95(passed: usize, total: usize) -> [f64; 2] {
    if total == 0 {
        return [0.0, 0.0];
    }
    match wilson_ci(passed as u64, total as u64, Z_95) {
        Ok((lo, hi)) => [round6(lo), round6(hi)],
        Err(_) => [0.0, 0.0],
    }
}

/// Exact two-sided McNemar binomial p-value for discordant pair counts `(b, c)`.
pub fn exact_mcnemar_p(b: u64, c: u64) -> f64 {
    exact_mcnemar_p_value(b, c)
}

/// Step-down Holm-Bonferroni FWER-adjusted p-values preserving original arm order.
pub fn holm_bonferroni(raw_p: &[f64]) -> Vec<f64> {
    let m = raw_p.len();
    if m == 0 {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&i, &j| {
        raw_p[i]
            .clamp(0.0, 1.0)
            .total_cmp(&raw_p[j].clamp(0.0, 1.0))
    });
    let mut adjusted = vec![1.0_f64; m];
    let mut running_max = 0.0_f64;
    for (rank, &idx) in order.iter().enumerate() {
        let mult = (m - rank) as f64;
        let scaled = (raw_p[idx].clamp(0.0, 1.0) * mult).min(1.0);
        running_max = running_max.max(scaled);
        adjusted[idx] = running_max;
    }
    adjusted
}

/// Result of an exact two-sided paired Wilcoxon signed-rank test (`candidate - baseline`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WilcoxonResult {
    pub n_paired: usize,
    pub n_nonzero: usize,
    pub w_plus: f64,
    pub w_minus: f64,
    pub w_stat: f64,
    pub p_value: f64,
    pub exact: bool,
    pub median_delta: f64,
}

/// Exact two-sided paired Wilcoxon signed-rank test on `candidate[i] - baseline[i]`.
///
/// Uses exact probability DP over integer doubled average ranks (`2 * r_i`) for `n <= 100`
/// (exact even in the presence of ties, overflow-free), and tie-corrected normal
/// approximation with continuity correction for `n > 100`.
pub fn exact_wilcoxon_signed_rank(baseline: &[f64], candidate: &[f64]) -> WilcoxonResult {
    let n_paired = baseline.len().min(candidate.len());
    let mut all_deltas = Vec::with_capacity(n_paired);
    let mut nonzero: Vec<(f64, f64)> = Vec::new(); // (abs_delta, signed_delta)
    for (&b, &c) in baseline.iter().zip(candidate.iter()) {
        let d = c - b;
        all_deltas.push(d);
        if d.is_finite() && d.abs() > EPS {
            nonzero.push((d.abs(), d));
        }
    }
    let median_delta = median_f64(&all_deltas);
    let n = nonzero.len();
    if n == 0 {
        return WilcoxonResult {
            n_paired,
            n_nonzero: 0,
            w_plus: 0.0,
            w_minus: 0.0,
            w_stat: 0.0,
            p_value: 1.0,
            exact: true,
            median_delta,
        };
    }

    nonzero.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut doubled_ranks: Vec<usize> = Vec::with_capacity(n);
    let mut tie_sizes: Vec<usize> = Vec::new();
    let mut doubled_w_plus: usize = 0;
    let mut doubled_w_minus: usize = 0;

    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && (nonzero[j].0 - nonzero[i].0).abs() <= EPS {
            j += 1;
        }
        // 1-indexed ranks for group [i..j) are (i+1)..=j; sum of endpoints = (i+1) + j = doubled avg rank.
        let doubled_avg = (i + 1) + j;
        tie_sizes.push(j - i);
        for &(_, signed) in &nonzero[i..j] {
            doubled_ranks.push(doubled_avg);
            if signed > 0.0 {
                doubled_w_plus += doubled_avg;
            } else {
                doubled_w_minus += doubled_avg;
            }
        }
        i = j;
    }

    let w_plus = doubled_w_plus as f64 / 2.0;
    let w_minus = doubled_w_minus as f64 / 2.0;
    let w_stat = w_plus.min(w_minus);
    let target = doubled_w_plus.min(doubled_w_minus);

    if n <= 100 {
        let max_sum = n * (n + 1);
        let mut dp = vec![0.0_f64; max_sum + 1];
        dp[0] = 1.0;
        for &w in &doubled_ranks {
            for s in (0..=max_sum).rev() {
                let without = 0.5 * dp[s];
                let with = if s >= w { 0.5 * dp[s - w] } else { 0.0 };
                dp[s] = without + with;
            }
        }
        let one_tail: f64 = dp[..=target.min(max_sum)].iter().sum();
        let p_value = (2.0 * one_tail).clamp(0.0, 1.0);
        WilcoxonResult {
            n_paired,
            n_nonzero: n,
            w_plus,
            w_minus,
            w_stat,
            p_value,
            exact: true,
            median_delta,
        }
    } else {
        let nf = n as f64;
        let mu = nf * (nf + 1.0) / 4.0;
        let tie_corr: f64 = tie_sizes
            .iter()
            .map(|&t| {
                let tf = t as f64;
                (tf * tf * tf - tf) / 48.0
            })
            .sum();
        let var = nf * (nf + 1.0) * (2.0 * nf + 1.0) / 24.0 - tie_corr;
        let p_value = if var <= 0.0 {
            1.0
        } else {
            let z = ((w_plus - mu).abs() - 0.5).max(0.0) / var.sqrt();
            erfc_approx(z / std::f64::consts::SQRT_2).clamp(0.0, 1.0)
        };
        WilcoxonResult {
            n_paired,
            n_nonzero: n,
            w_plus,
            w_minus,
            w_stat,
            p_value,
            exact: false,
            median_delta,
        }
    }
}

/// Abramowitz & Stegun 7.1.26 complementary error function approximation (max error 1.5e-7).
fn erfc_approx(x: f64) -> f64 {
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let r = poly * (-ax * ax).exp();
    if x >= 0.0 {
        r
    } else {
        2.0 - r
    }
}

/// Exact median of finite values (`0.0` when empty).
pub fn median_f64(values: &[f64]) -> f64 {
    let mut vals: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(f64::total_cmp);
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        vals[mid]
    } else {
        0.5 * (vals[mid - 1] + vals[mid])
    }
}

/// 3D objective point for Pareto frontier analysis (`pass_at_1` ↑, `tokens_per_solved` ↓, `wall_s_per_solved` ↓).
#[derive(Debug, Clone, Copy)]
pub struct ParetoPoint {
    pub pass_at_1: f64,
    pub tokens_per_solved: Option<f64>,
    pub wall_s_per_solved: Option<f64>,
}

fn le_cost(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => x <= y + EPS,
        (Some(_), None) => true,
        (None, None) => true,
        (None, Some(_)) => false,
    }
}

fn lt_cost(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => x < y - EPS,
        (Some(_), None) => true,
        (None, _) => false,
    }
}

/// True iff `a` strictly Pareto-dominates `b` in `(pass@1 ↑, tokens/solved ↓, wall_s/solved ↓)`.
pub fn dominates_3d(a: ParetoPoint, b: ParetoPoint) -> bool {
    let ge_pass = a.pass_at_1 >= b.pass_at_1 - EPS;
    let le_tok = le_cost(a.tokens_per_solved, b.tokens_per_solved);
    let le_wall = le_cost(a.wall_s_per_solved, b.wall_s_per_solved);
    let strict = a.pass_at_1 > b.pass_at_1 + EPS
        || lt_cost(a.tokens_per_solved, b.tokens_per_solved)
        || lt_cost(a.wall_s_per_solved, b.wall_s_per_solved);
    ge_pass && le_tok && le_wall && strict
}

/// Returns a boolean mask where `mask[i] == true` iff point `i` is non-dominated on the 3D Pareto frontier.
pub fn pareto_frontier_3d(points: &[ParetoPoint]) -> Vec<bool> {
    (0..points.len())
        .map(|i| {
            !(0..points.len()).any(|j| j != i && dominates_3d(points[j], points[i]))
        })
        .collect()
}

/// Promotion decision produced by the pre-registered ablation gate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PromotionDecision {
    pub promoted: bool,
    pub rule: String,
    pub reason: String,
}

/// Compute percentage delta `(candidate - baseline) / baseline * 100.0` for cost metrics.
pub fn relative_cost_delta_pct(baseline: Option<f64>, candidate: Option<f64>) -> Option<f64> {
    match (baseline, candidate) {
        (Some(b), Some(c)) if b > EPS => Some(((c - b) / b) * 100.0),
        (None, Some(_)) => Some(-100.0),
        (Some(_), None) => Some(f64::INFINITY),
        _ => None,
    }
}

/// Apply the exact pre-registered promotion rule:
/// - **Accuracy lift**: `pass_at_1_delta > 0` AND `mcnemar_p_holm < 0.05` without `> 15%` token or latency regression.
/// - **Efficiency win**: non-inferior `pass_at_1_delta >= -0.01` (`Δ >= -1pp`) with `>= 10%` token or latency cut.
/// - Refused whenever `infra_error_rate > 5%`.
pub fn evaluate_promotion(
    pass_at_1_delta: f64,
    mcnemar_p_holm: f64,
    tokens_delta_pct: Option<f64>,
    wall_s_delta_pct: Option<f64>,
    infra_error_rate: f64,
) -> PromotionDecision {
    if infra_error_rate > MAX_INFRA_ERROR_RATE + EPS {
        return PromotionDecision {
            promoted: false,
            rule: "rejected".to_string(),
            reason: format!(
                "infra_error_rate {:.2}% exceeds 5% cap",
                infra_error_rate * 100.0
            ),
        };
    }

    let tok_no_regress = tokens_delta_pct.is_some_and(|d| d <= MAX_REGRESSION_PCT + EPS);
    let wall_no_regress = wall_s_delta_pct.is_some_and(|d| d <= MAX_REGRESSION_PCT + EPS);
    if pass_at_1_delta > EPS && mcnemar_p_holm < ALPHA_PROMOTE && tok_no_regress && wall_no_regress {
        return PromotionDecision {
            promoted: true,
            rule: "accuracy_lift".to_string(),
            reason: format!(
                "Δpass@1={:+.2}pp (Holm p={mcnemar_p_holm:.4} < 0.05) with no >15% token/latency regression",
                pass_at_1_delta * 100.0
            ),
        };
    }

    let non_inferior = pass_at_1_delta >= NON_INFERIOR_DELTA - EPS;
    let tok_cut = tokens_delta_pct.is_some_and(|d| d <= MIN_EFFICIENCY_CUT_PCT + EPS);
    let wall_cut = wall_s_delta_pct.is_some_and(|d| d <= MIN_EFFICIENCY_CUT_PCT + EPS);
    if non_inferior && (tok_cut || wall_cut) {
        return PromotionDecision {
            promoted: true,
            rule: "efficiency_win".to_string(),
            reason: format!(
                "non-inferior Δpass@1={:+.2}pp (>= -1pp) with >=10% token/latency reduction",
                pass_at_1_delta * 100.0
            ),
        };
    }

    PromotionDecision {
        promoted: false,
        rule: "not_promoted".to_string(),
        reason: format!(
            "Δpass@1={:+.2}pp, Holm p={mcnemar_p_holm:.4}, Δtok={}%, Δwall={}%",
            pass_at_1_delta * 100.0,
            tokens_delta_pct
                .map(|v| format!("{v:+.1}"))
                .unwrap_or_else(|| "n/a".into()),
            wall_s_delta_pct
                .map(|v| format!("{v:+.1}"))
                .unwrap_or_else(|| "n/a".into()),
        ),
    }
}

pub fn round6(v: f64) -> f64 {
    (v * 1_000_000.0).round() / 1_000_000.0
}
