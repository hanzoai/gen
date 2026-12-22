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
        Some(serde_json::Value::String(s)) => Some(s),
        Some(serde_json::Value::Number(n)) => Some(n.to_string()),
        Some(other) => Some(other.to_string()),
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
    #[serde(default, alias = "pass", alias = "solved", alias = "correct")]
    passed: bool,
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

#[derive(Debug, Clone)]
struct BenchOutcomeRow {
    passed: bool,
    total_tokens: Option<f64>,
    wall_ms: Option<f64>,
    score: Option<f64>,
}

/// Full paired statistical comparison between two benchmark JSONL files.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedComparison {
    pub shared_tasks: usize,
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
    ln_gamma(nf + 1.0)
        - ln_gamma(kf + 1.0)
        - ln_gamma(nf - kf + 1.0)
        - nf * std::f64::consts::LN_2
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

fn load_outcome_map(path: &Path) -> Result<BTreeMap<String, BenchOutcomeRow>> {
    let body = std::fs::read_to_string(path)
        .with_context(|| format!("reading JSONL {}", path.display()))?;
    let mut map = BTreeMap::new();
    for (idx, line) in body.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let raw: BenchOutcomeRowRaw = serde_json::from_str(trimmed)
            .with_context(|| format!("parsing {} line {}", path.display(), idx + 1))?;
        let id = raw
            .id
            .or(raw.task_id)
            .or(raw.question_id)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "missing id/task_id/question_id in {} line {}",
                    path.display(),
                    idx + 1
                )
            })?;
        let total_tokens = raw.total_tokens.or_else(|| match (raw.prompt_tokens, raw.completion_tokens) {
            (Some(p), Some(c)) => Some(p + c),
            _ => None,
        });
        let wall_ms = raw.wall_ms.or_else(|| raw.wall_s.map(|s| s * 1000.0));
        let row = BenchOutcomeRow {
            passed: raw.passed,
            total_tokens,
            wall_ms,
            score: raw.score,
        };
        map.insert(id, row);
    }
    Ok(map)
}

/// Compare two benchmark result JSONL files on their shared task IDs.
pub fn compare_benchmark_jsonls(
    candidate_path: &Path,
    baseline_path: &Path,
    resamples: usize,
    seed: u64,
) -> Result<PairedComparison> {
    let cand = load_outcome_map(candidate_path)?;
    let base = load_outcome_map(baseline_path)?;

    let mut both_pass = 0usize;
    let mut both_fail = 0usize;
    let mut new_only = 0usize;
    let mut old_only = 0usize;
    let mut token_deltas = Vec::new();
    let mut wall_deltas = Vec::new();
    let mut score_deltas = Vec::new();

    for (id, c_row) in &cand {
        let Some(b_row) = base.get(id) else {
            continue;
        };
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
    let candidate_passed = both_pass + new_only;
    let baseline_passed = both_pass + old_only;
    let candidate_wilson_95 = wilson_ci(candidate_passed, shared_tasks, Z_95);
    let baseline_wilson_95 = wilson_ci(baseline_passed, shared_tasks, Z_95);
    let delta_rate = candidate_wilson_95.rate - baseline_wilson_95.rate;

    Ok(PairedComparison {
        shared_tasks,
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
        token_delta_bootstrap_95: (!token_deltas.is_empty())
            .then(|| bootstrap_paired_delta_ci(&token_deltas, resamples, seed)),
        wall_ms_delta_bootstrap_95: (!wall_deltas.is_empty())
            .then(|| bootstrap_paired_delta_ci(&wall_deltas, resamples, seed)),
        score_delta_bootstrap_95: (!score_deltas.is_empty())
            .then(|| bootstrap_paired_delta_ci(&score_deltas, resamples, seed)),
    })
}

/// CLI arguments for `gen bench stats`.
#[derive(Args, Debug, Clone)]
pub struct StatsArgs {
    /// Candidate JSONL file for paired comparison (requires `--baseline-jsonl`)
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
    /// Number of bootstrap resamples for continuous paired deltas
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
    let payload = if let (Some(cand), Some(base)) = (&args.candidate_jsonl, &args.baseline_jsonl) {
        let cmp = compare_benchmark_jsonls(cand, base, args.resamples, args.seed)?;
        serde_json::to_value(cmp)?
    } else if let (Some(new_only), Some(old_only)) = (args.new_only, args.old_only) {
        let mc = mcnemar_exact(new_only, old_only);
        serde_json::to_value(mc)?
    } else if let (Some(passed), Some(total)) = (args.passed, args.total) {
        let w = wilson_ci(passed, total, args.z);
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
