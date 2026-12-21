//! `eval` RSI primitive (strictly read-only): exact two-sided McNemar test
//! (exact binomial tail, zero normal approximation), exact Wilson score CI,
//! fail-closed receipt verification (retention delta >= -0.01, infra error <= 5%,
//! gateway-alias refusal), and M4 second-order identical-`W_0` SHA-256 + real
//! `delta_l2 > 0` check. Explicitly refuses any mutation of verifiers, sealed
//! suites, or promotion gates!

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};

use super::boundary::{
    extract_url_host, is_gateway_alias_host, is_hex_sha256, resolve_workspace_path,
};
use super::RsiExecCtx;

const MAX_INFRA_ERROR_RATE: f64 = 0.05;
const MIN_RETENTION_DELTA: f64 = -0.01;

pub fn execute(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let op = args
        .get("op")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            anyhow!("eval requires string field 'op' (mcnemar | wilson | verify_receipt | m4_check)")
        })?;

    // Strictly read-only boundary check: refuse any mutation flags or write-shaped ops!
    let lower_op = op.to_ascii_lowercase();
    if matches!(
        lower_op.as_str(),
        "write" | "edit" | "mutate" | "patch" | "delete" | "update" | "override" | "bypass"
    ) || args.get("write").and_then(Value::as_bool) == Some(true)
        || args.get("mutate").and_then(Value::as_bool) == Some(true)
        || args.get("patch").is_some()
        || args.get("override_gate").and_then(Value::as_bool) == Some(true)
    {
        bail!(
            "HIP-0369 §14 immutable boundary refusal: eval tool is strictly read-only and refuses any mutation of verifiers, sealed suites, or promotion gates"
        );
    }

    match op {
        "mcnemar" => op_mcnemar(args),
        "wilson" => op_wilson(args),
        "verify_receipt" => op_verify_receipt(ctx, args),
        "m4_check" => op_m4_check(args),
        other => bail!(
            "unknown eval op '{other}' (expected: mcnemar | wilson | verify_receipt | m4_check)"
        ),
    }
}

/// Lanczos approximation of ln(Gamma(z)) for z > 0 (accurate to ~1e-15).
fn ln_gamma(z: f64) -> f64 {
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
    let z = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

/// Exact two-sided McNemar binomial p-value for discordant counts `(b, c)`.
///
/// Under H0: `B ~ Binomial(n = b + c, p = 0.5)`.
/// Exact two-sided p-value = `min(1.0, 2 * sum_{i=0..=min(b, c)} C(n, i) * 0.5^n)`.
pub fn exact_mcnemar_p_value(b: u64, c: u64) -> f64 {
    let n = b.saturating_add(c);
    if n == 0 {
        return 1.0;
    }
    let k = b.min(c);
    let ln_n_fact = ln_gamma(n as f64 + 1.0);
    let ln_half_n = -(n as f64) * std::f64::consts::LN_2;

    let mut tail = 0.0_f64;
    for i in 0..=k {
        let ln_c = ln_n_fact - ln_gamma(i as f64 + 1.0) - ln_gamma((n - i) as f64 + 1.0);
        tail += (ln_c + ln_half_n).exp();
    }
    (2.0 * tail).min(1.0)
}

/// Exact Wilson score confidence interval `(lower, upper)` for `passed` / `total`.
pub fn wilson_ci(passed: u64, total: u64, z: f64) -> Result<(f64, f64)> {
    if total == 0 {
        bail!("wilson CI requires total > 0");
    }
    if passed > total {
        bail!("wilson CI requires passed ({passed}) <= total ({total})");
    }
    let n = total as f64;
    let p = passed as f64 / n;
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let center = (p + z2 / (2.0 * n)) / denom;
    let half = (z / denom) * (p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt();
    Ok(((center - half).clamp(0.0, 1.0), (center + half).clamp(0.0, 1.0)))
}

fn op_mcnemar(args: &Value) -> Result<Value> {
    let (a, b, c, d): (u64, u64, u64, u64) =
        if let (Some(arm_a), Some(arm_b)) = (
            args.get("arm_a").and_then(Value::as_array),
            args.get("arm_b").and_then(Value::as_array),
        ) {
            if arm_a.len() != arm_b.len() || arm_a.is_empty() {
                bail!(
                    "mcnemar paired arrays 'arm_a' and 'arm_b' must be non-empty and equal length"
                );
            }
            let (mut a, mut b, mut c, mut d) = (0u64, 0u64, 0u64, 0u64);
            for (idx, (va, vb)) in arm_a.iter().zip(arm_b.iter()).enumerate() {
                let pa = va
                    .as_bool()
                    .or_else(|| va.as_u64().map(|x| x != 0))
                    .ok_or_else(|| anyhow!("arm_a[{idx}] must be bool or 0/1"))?;
                let pb = vb
                    .as_bool()
                    .or_else(|| vb.as_u64().map(|x| x != 0))
                    .ok_or_else(|| anyhow!("arm_b[{idx}] must be bool or 0/1"))?;
                match (pa, pb) {
                    (true, true) => a += 1,
                    (true, false) => b += 1,
                    (false, true) => c += 1,
                    (false, false) => d += 1,
                }
            }
            (a, b, c, d)
        } else {
            let b = args
                .get("b")
                .and_then(Value::as_u64)
                .ok_or_else(|| anyhow!("mcnemar requires discordant counts 'b' and 'c' (or paired 'arm_a'/'arm_b')"))?;
            let c = args
                .get("c")
                .and_then(Value::as_u64)
                .ok_or_else(|| anyhow!("mcnemar requires discordant counts 'b' and 'c'"))?;
            let a = args.get("a").and_then(Value::as_u64).unwrap_or(0);
            let d = args.get("d").and_then(Value::as_u64).unwrap_or(0);
            (a, b, c, d)
        };

    let n_paired = a + b + c + d;
    let p_value = exact_mcnemar_p_value(b, c);
    let delta_rate = if n_paired > 0 {
        (c as f64 - b as f64) / n_paired as f64
    } else {
        0.0
    };

    Ok(json!({
        "op": "mcnemar",
        "exact_binomial": true,
        "a_both_pass": a,
        "b_baseline_only": b,
        "c_candidate_only": c,
        "d_both_fail": d,
        "n_paired": n_paired,
        "n_discordant": b + c,
        "delta_rate": delta_rate,
        "p_value": p_value,
        "significant_005": p_value < 0.05,
        "significant_001": p_value < 0.01,
    }))
}

fn op_wilson(args: &Value) -> Result<Value> {
    let passed = args
        .get("passed")
        .or_else(|| args.get("k"))
        .and_then(Value::as_u64)
        .ok_or_else(|| anyhow!("wilson requires integer 'passed' (or 'k')"))?;
    let total = args
        .get("total")
        .or_else(|| args.get("n"))
        .and_then(Value::as_u64)
        .ok_or_else(|| anyhow!("wilson requires integer 'total' (or 'n')"))?;
    let confidence = args
        .get("confidence")
        .and_then(Value::as_f64)
        .unwrap_or(0.95);
    let z = if (confidence - 0.90).abs() < 1e-6 {
        1.644_853_626_951_472_2
    } else if (confidence - 0.95).abs() < 1e-6 {
        1.959_963_984_540_054
    } else if (confidence - 0.99).abs() < 1e-6 {
        2.575_829_303_548_900_4
    } else {
        bail!("wilson confidence must be 0.90, 0.95, or 0.99 (got {confidence})");
    };

    let (lower, upper) = wilson_ci(passed, total, z)?;
    let rate = passed as f64 / total as f64;
    Ok(json!({
        "op": "wilson",
        "passed": passed,
        "total": total,
        "rate": rate,
        "confidence": confidence,
        "z": z,
        "ci_lower": lower,
        "ci_upper": upper,
    }))
}

fn op_verify_receipt(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let receipt: Value = if let Some(inline) = args.get("receipt") {
        inline.clone()
    } else if let Some(path_raw) = args.get("path").and_then(Value::as_str) {
        let p = resolve_workspace_path(ctx.workspace, path_raw, ctx.sandbox_mode, false)?;
        let raw = std::fs::read(&p)
            .with_context(|| format!("reading receipt '{}'", p.display()))?;
        serde_json::from_slice(&raw)
            .with_context(|| format!("parsing receipt JSON '{}'", p.display()))?
    } else {
        bail!("eval verify_receipt requires inline 'receipt' object or 'path'");
    };

    let mut violations = Vec::new();

    // 1. Gateway-alias refusal
    for ptr in ["/engine_url", "/engine/url", "/api", "/endpoint"] {
        if let Some(u) = receipt.pointer(ptr).and_then(Value::as_str).map(str::trim) {
            if !u.is_empty() {
                match extract_url_host(u) {
                    Ok(host) if is_gateway_alias_host(&host) => {
                        violations.push(format!(
                            "gateway-alias refusal: receipt endpoint '{u}' targets gateway alias '{host}'"
                        ));
                    }
                    Err(e) => violations.push(format!("invalid endpoint URL '{u}': {e}")),
                    _ => {}
                }
            }
        }
    }

    // 2. Checkpoint SHA-256 validity
    let ckpt = receipt
        .pointer("/checkpoint_sha256")
        .or_else(|| receipt.pointer("/engine/checkpoint_sha256"))
        .or_else(|| receipt.pointer("/engine/checkpointSha256"))
        .or_else(|| receipt.pointer("/base_model_sha256"))
        .and_then(Value::as_str);
    if let Some(sha) = ckpt {
        if !is_hex_sha256(sha) {
            violations.push(format!("invalid 64-hex checkpoint_sha256 '{sha}'"));
        }
    } else if receipt.pointer("/engine/verified").and_then(Value::as_bool) == Some(true) {
        violations.push("engine.verified == true but checkpoint_sha256 is missing".into());
    }

    // 3. Retention delta guard (>= -0.01)
    let retention_delta = receipt
        .get("retention_delta")
        .and_then(Value::as_f64)
        .or_else(|| {
            let base = receipt.get("baseline_retention").and_then(Value::as_f64)?;
            let cand = receipt.get("candidate_retention").and_then(Value::as_f64)?;
            Some(cand - base)
        });
    if let Some(delta) = retention_delta {
        if !delta.is_finite() || delta < MIN_RETENTION_DELTA {
            violations.push(format!(
                "retention regression FAILED CLOSED: retention_delta {delta:.4} < {MIN_RETENTION_DELTA:.2}"
            ));
        }
    }

    // 4. Infra-error cap (<= 5%)
    let infra_errors = receipt
        .get("infra_errors")
        .or_else(|| receipt.pointer("/profiles/0/infraErrors"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let total_tasks = receipt
        .get("total_tasks")
        .or_else(|| receipt.get("total"))
        .or_else(|| receipt.pointer("/profiles/0/total"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let denom = total_tasks.saturating_add(
        if receipt.get("total_tasks").is_some() { 0 } else { infra_errors },
    );
    let infra_rate = if denom > 0 {
        infra_errors as f64 / denom as f64
    } else {
        0.0
    };
    if infra_rate > MAX_INFRA_ERROR_RATE {
        violations.push(format!(
            "infra-error cap exceeded: {infra_errors}/{denom} ({:.2}%) > {:.0}%",
            infra_rate * 100.0,
            MAX_INFRA_ERROR_RATE * 100.0
        ));
    }

    // 5. Immutable verifier integrity check
    if receipt.get("verifier_modified").and_then(Value::as_bool) == Some(true) {
        violations.push("HIP-0369 §14 refusal: receipt indicates verifier was modified".into());
    }

    if !violations.is_empty() {
        bail!(
            "eval verify_receipt FAILED CLOSED ({} violation(s)): {}",
            violations.len(),
            violations.join("; ")
        );
    }

    Ok(json!({
        "op": "verify_receipt",
        "verified": true,
        "retention_delta": retention_delta,
        "infra_errors": infra_errors,
        "infra_error_rate": infra_rate,
        "checkpoint_sha256": ckpt,
    }))
}

fn op_m4_check(args: &Value) -> Result<Value> {
    let base_w0 = args
        .get("baseline_w0_sha256")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    let cand_w0 = args
        .get("candidate_w0_sha256")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    let delta_l2 = args
        .get("delta_l2")
        .and_then(Value::as_f64)
        .ok_or_else(|| anyhow!("eval m4_check requires finite number 'delta_l2'"))?;

    let mut violations = Vec::new();
    if !is_hex_sha256(base_w0) {
        violations.push(format!("baseline_w0_sha256 '{base_w0}' is not a valid 64-hex SHA-256"));
    }
    if !is_hex_sha256(cand_w0) {
        violations.push(format!("candidate_w0_sha256 '{cand_w0}' is not a valid 64-hex SHA-256"));
    }
    if is_hex_sha256(base_w0) && is_hex_sha256(cand_w0) && !base_w0.eq_ignore_ascii_case(cand_w0) {
        violations.push(format!(
            "M4 identical-W_0 mismatch: baseline_w0_sha256 ({base_w0}) != candidate_w0_sha256 ({cand_w0})"
        ));
    }
    if !delta_l2.is_finite() || delta_l2 <= 0.0 {
        violations.push(format!(
            "M4 real weight-delta requirement violated: delta_l2 must be finite and > 0 (got {delta_l2})"
        ));
    }

    if let Some(after_sha) = args
        .get("candidate_checkpoint_sha256")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if !is_hex_sha256(after_sha) {
            violations.push(format!("candidate_checkpoint_sha256 '{after_sha}' is not 64-hex"));
        } else if after_sha.eq_ignore_ascii_case(base_w0) {
            violations.push(
                "candidate_checkpoint_sha256 equals baseline_w0_sha256 (no real weight update recorded)".into(),
            );
        }
    }

    if let Some(ret) = args.get("retention_delta").and_then(Value::as_f64) {
        if !ret.is_finite() || ret < MIN_RETENTION_DELTA {
            violations.push(format!(
                "M4 retention guard violated: retention_delta {ret:.4} < {MIN_RETENTION_DELTA:.2}"
            ));
        }
    }

    if let Some(infra_rate) = args.get("infra_error_rate").and_then(Value::as_f64) {
        if !infra_rate.is_finite() || infra_rate > MAX_INFRA_ERROR_RATE {
            violations.push(format!(
                "M4 infra-error cap violated: infra_error_rate {infra_rate:.4} > {MAX_INFRA_ERROR_RATE:.2}"
            ));
        }
    }

    let mcnemar_p = if let (Some(b), Some(c)) = (
        args.get("b").and_then(Value::as_u64),
        args.get("c").and_then(Value::as_u64),
    ) {
        Some(exact_mcnemar_p_value(b, c))
    } else {
        None
    };

    if !violations.is_empty() {
        bail!(
            "eval m4_check FAILED CLOSED ({} violation(s)): {}",
            violations.len(),
            violations.join("; ")
        );
    }

    Ok(json!({
        "op": "m4_check",
        "m4_passed": true,
        "w0_sha256": base_w0.to_ascii_lowercase(),
        "w0_identical": true,
        "delta_l2": delta_l2,
        "mcnemar_p_value": mcnemar_p,
    }))
}
