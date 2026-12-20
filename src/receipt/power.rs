//! Exact McNemar power and the items a design needs (spec section 7).
//!
//! Discordant pairs `m` ~ Bin(n, d); each is baseline-only with probability `b / d`; the exact
//! two-sided test at alpha 0.05 rejects when the smaller side is at most `kcrit(m)`. Power is
//! computed on the registered effect and the registered discordance, never the observed ones.
//! The required `n` must hold for the next ten sizes too: an exact test is saw-toothed.

const ALPHA_HALF: f64 = 0.025;

/// `ln(i!)` for `i` in `0..=n`, by cumulative sums so both languages round the same way.
fn log_factorials(n: usize) -> Vec<f64> {
    let mut t = vec![0.0f64; n + 1];
    for i in 1..=n {
        t[i] = t[i - 1] + (i as f64).ln();
    }
    t
}

fn pmf(lf: &[f64], k: usize, n: usize, p: f64) -> f64 {
    if p <= 0.0 {
        return if k == 0 { 1.0 } else { 0.0 };
    }
    if p >= 1.0 {
        return if k == n { 1.0 } else { 0.0 };
    }
    (lf[n] - lf[k] - lf[n - k] + k as f64 * p.ln() + (n - k) as f64 * (1.0 - p).ln()).exp()
}

/// The largest `k` with `2 * P(Bin(m, 1/2) <= k) <= 0.05`, or -1.
fn kcrit(lf: &[f64], m: usize) -> i64 {
    let mut cum = 0.0;
    let mut k = -1i64;
    for i in 0..=m {
        cum += pmf(lf, i, m, 0.5);
        if cum <= ALPHA_HALF {
            k = i as i64;
        } else {
            break;
        }
    }
    k
}

/// Power at `n` paired items of the exact two-sided McNemar test, `delta_ppt` points of effect
/// and `d_ppm` discordant pairs per million; in parts per million.
pub fn power_ppm(n: usize, delta_ppt: u64, d_ppm: u64) -> u64 {
    let d = d_ppm as f64 / 1e6;
    let delta = delta_ppt as f64 / 100.0;
    let b = (d - delta) / 2.0;
    if n == 0 || d <= 0.0 || b < 0.0 {
        return 0;
    }
    let q = b / d;
    let lf = log_factorials(n);
    let mu = n as f64 * d;
    let sd = (n as f64 * d * (1.0 - d)).sqrt() + 1.0;
    let lo = (mu - 6.0 * sd).max(0.0) as usize;
    let hi = ((mu + 6.0 * sd) as usize + 1).min(n);
    let mut total = 0.0;
    for m in lo..=hi {
        let k = kcrit(&lf, m);
        if k < 0 {
            continue;
        }
        let k = k as usize;
        let tail: f64 = (0..=k).map(|x| pmf(&lf, x, m, q)).sum::<f64>() + (m - k..=m).map(|x| pmf(&lf, x, m, q)).sum::<f64>();
        total += pmf(&lf, m, n, d) * tail;
    }
    (total * 1e6).floor().min(1e6) as u64
}

/// The inverse of the standard normal CDF (Acklam), good to about 1e-9: it only starts a search.
fn probit(p: f64) -> f64 {
    const A: [f64; 6] = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.38357751867269e2, -3.066479806614716e1, 2.506628277459239];
    const B: [f64; 5] = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
    const C: [f64; 6] = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
    const D: [f64; 4] = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
    if p < 0.02425 {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5]) / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= 1.0 - 0.02425 {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        -probit(1.0 - p)
    }
}

/// The fewest paired items for which power holds at that size and the ten after it; `None` when
/// the effect cannot be had at that discordance (or needs more than 5000 items).
pub fn n_required(delta_ppt: u64, d_ppm: u64, target_ppm: u64) -> Option<usize> {
    let d = d_ppm as f64 / 1e6;
    let delta = delta_ppt as f64 / 100.0;
    if delta <= 0.0 || d < delta || target_ppm == 0 || target_ppm >= 1_000_000 {
        return None;
    }
    let z = 1.959963984540054;
    let zb = probit(target_ppm as f64 / 1e6);
    let n0 = ((z * d.sqrt() + zb * (d - delta * delta).max(1e-9).sqrt()) / delta).powi(2);
    let start = ((0.5 * n0) as usize).max(10);
    let mut run = 0usize;
    for n in start..=5000 {
        if power_ppm(n, delta_ppt, d_ppm) >= target_ppm {
            run += 1;
            if run == 11 {
                return Some(n - 10);
            }
        } else {
            run = 0;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_of_the_spec_is_reproduced_within_three_percent() {
        // baseline 50%, +10 ppt, phi 0.5: d = 0.26, 211 items; baseline 35%, +10, phi 0.3: d = 0.34, 283.
        for (delta, d, want) in [(10u64, 260_000u64, 211usize), (10, 340_000, 283), (20, 240_000, 48), (5, 250_000, 821)] {
            let n = n_required(delta, d, 800_000).unwrap();
            assert!((n as f64 - want as f64).abs() / want as f64 <= 0.03, "{delta} {d}: {n} vs {want}");
        }
    }

    #[test]
    fn power_rises_with_n_and_an_infeasible_effect_has_no_n() {
        assert!(power_ppm(40, 10, 260_000) < power_ppm(400, 10, 260_000));
        assert!(n_required(30, 200_000, 800_000).is_none());
    }
}
