//! `quant` RSI primitive: exact BF16-vs-quantized numerical parity analysis
//! (SNR dB, max abs error, MSE, RMSE, cosine similarity, Forward KL divergence)
//! and local checkpoint quantization format & shard SHA-256 auditing.

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::collections::BTreeSet;

use super::boundary::{resolve_workspace_path, sha256_file};
use super::RsiExecCtx;

pub fn execute(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let op = args
        .get("op")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("quant requires string field 'op' (parity_check | format_audit)"))?;

    match op {
        "parity_check" => op_parity_check(args),
        "format_audit" => op_format_audit(ctx, args),
        other => bail!("unknown quant op '{other}' (expected: parity_check | format_audit)"),
    }
}

fn parse_rows(val: &Value, label: &str) -> Result<Vec<Vec<f64>>> {
    let arr = val
        .as_array()
        .ok_or_else(|| anyhow!("{label} must be a numeric array"))?;
    if arr.is_empty() {
        bail!("{label} must be non-empty");
    }
    if arr[0].is_array() {
        let cols = arr[0].as_array().map_or(0, Vec::len);
        if cols == 0 {
            bail!("{label} rows must be non-empty");
        }
        let mut out = Vec::with_capacity(arr.len());
        for (i, rv) in arr.iter().enumerate() {
            let r = rv
                .as_array()
                .ok_or_else(|| anyhow!("{label}[{i}] must be an array"))?;
            if r.len() != cols {
                bail!("{label}[{i}] has length {}, expected {cols}", r.len());
            }
            let mut row = Vec::with_capacity(cols);
            for (j, x) in r.iter().enumerate() {
                let f = x
                    .as_f64()
                    .ok_or_else(|| anyhow!("{label}[{i}][{j}] must be numeric"))?;
                if !f.is_finite() {
                    bail!("{label}[{i}][{j}] is NaN or Inf");
                }
                row.push(f);
            }
            out.push(row);
        }
        Ok(out)
    } else {
        let mut row = Vec::with_capacity(arr.len());
        for (j, x) in arr.iter().enumerate() {
            let f = x
                .as_f64()
                .ok_or_else(|| anyhow!("{label}[{j}] must be numeric"))?;
            if !f.is_finite() {
                bail!("{label}[{j}] is NaN or Inf");
            }
            row.push(f);
        }
        Ok(vec![row])
    }
}

/// Numerically stable log-softmax over a logit row.
fn log_softmax(row: &[f64]) -> Vec<f64> {
    let max_v = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum_exp: f64 = row.iter().map(|&x| (x - max_v).exp()).sum();
    let log_z = max_v + sum_exp.ln();
    row.iter().map(|&x| x - log_z).collect()
}

/// Exact Forward KL(softmax(ref) || softmax(quant)) for a single logit row.
fn row_forward_kl(ref_row: &[f64], q_row: &[f64]) -> f64 {
    let lp = log_softmax(ref_row);
    let lq = log_softmax(q_row);
    let mut kl = 0.0;
    for (&log_p, &log_q) in lp.iter().zip(lq.iter()) {
        let p = log_p.exp();
        if p > 0.0 {
            kl += p * (log_p - log_q);
        }
    }
    kl.max(0.0)
}

fn op_parity_check(args: &Value) -> Result<Value> {
    let ref_val = args
        .get("reference")
        .or_else(|| args.get("bf16"))
        .ok_or_else(|| anyhow!("quant parity_check requires numeric array 'reference'"))?;
    let q_val = args
        .get("quantized")
        .or_else(|| args.get("candidate"))
        .ok_or_else(|| anyhow!("quant parity_check requires numeric array 'quantized'"))?;

    let ref_rows = parse_rows(ref_val, "reference")?;
    let q_rows = parse_rows(q_val, "quantized")?;
    if ref_rows.len() != q_rows.len() || ref_rows[0].len() != q_rows[0].len() {
        bail!(
            "quant parity_check shape mismatch: reference is {}x{}, quantized is {}x{}",
            ref_rows.len(),
            ref_rows[0].len(),
            q_rows.len(),
            q_rows[0].len()
        );
    }

    let mut n: usize = 0;
    let mut err_sq_sum = 0.0;
    let mut sig_sq_sum = 0.0;
    let mut q_sq_sum = 0.0;
    let mut dot = 0.0;
    let mut max_abs_err = 0.0_f64;

    for (rr, qr) in ref_rows.iter().zip(q_rows.iter()) {
        for (&r, &q) in rr.iter().zip(qr.iter()) {
            let diff = r - q;
            let abs_e = diff.abs();
            if abs_e > max_abs_err {
                max_abs_err = abs_e;
            }
            err_sq_sum += diff * diff;
            sig_sq_sum += r * r;
            q_sq_sum += q * q;
            dot += r * q;
            n += 1;
        }
    }

    let mse = err_sq_sum / n as f64;
    let rmse = mse.sqrt();
    let signal_power = sig_sq_sum / n as f64;
    let snr_db = if mse == 0.0 {
        f64::INFINITY
    } else if signal_power == 0.0 {
        0.0
    } else {
        10.0 * (signal_power / mse).log10()
    };
    let cosine_similarity = if sig_sq_sum > 0.0 && q_sq_sum > 0.0 {
        (dot / (sig_sq_sum.sqrt() * q_sq_sum.sqrt())).clamp(-1.0, 1.0)
    } else if mse == 0.0 {
        1.0
    } else {
        0.0
    };

    let kl_sum: f64 = ref_rows
        .iter()
        .zip(q_rows.iter())
        .map(|(rr, qr)| row_forward_kl(rr, qr))
        .sum();
    let forward_kl = kl_sum / ref_rows.len() as f64;

    let format = args
        .get("format")
        .and_then(Value::as_str)
        .unwrap_or("unknown");

    let mut violations = Vec::new();
    if let Some(min_snr) = args.get("min_snr_db").and_then(Value::as_f64) {
        if snr_db < min_snr {
            violations.push(format!("snr_db {snr_db:.4} < min_snr_db {min_snr:.4}"));
        }
    }
    if let Some(max_kl) = args.get("max_kl").and_then(Value::as_f64) {
        if forward_kl > max_kl {
            violations.push(format!("forward_kl {forward_kl:.6e} > max_kl {max_kl:.6e}"));
        }
    }
    if let Some(max_err) = args.get("max_abs_err").and_then(Value::as_f64) {
        if max_abs_err > max_err {
            violations.push(format!("max_abs_err {max_abs_err:.6e} > max_abs_err_limit {max_err:.6e}"));
        }
    }

    if !violations.is_empty() {
        bail!(
            "quant parity_check FAILED CLOSED ({format}): {}",
            violations.join("; ")
        );
    }

    Ok(json!({
        "op": "parity_check",
        "passed": true,
        "format": format,
        "shape": [ref_rows.len(), ref_rows[0].len()],
        "elements": n,
        "mse": mse,
        "rmse": rmse,
        "max_abs_err": max_abs_err,
        "snr_db": if snr_db.is_finite() { json!(snr_db) } else { json!(999.0) },
        "exact_match": mse == 0.0,
        "cosine_similarity": cosine_similarity,
        "forward_kl": forward_kl,
    }))
}

fn detect_quant_format(
    config: Option<&Value>,
    hf_quant: Option<&Value>,
    filenames: &[String],
) -> String {
    if filenames.iter().any(|f| f.ends_with(".gguf")) {
        return "GGUF".to_string();
    }
    if let Some(hq) = hf_quant {
        let s = hq.to_string().to_ascii_lowercase();
        if s.contains("nvfp4") || s.contains("fp4") {
            return "NVFP4".to_string();
        }
        if s.contains("ternary") || s.contains("bitnet") || s.contains("1.58") {
            return "Ternary".to_string();
        }
        if s.contains("fp8") {
            return "FP8".to_string();
        }
    }
    if let Some(cfg) = config {
        if let Some(q) = cfg.get("quantization").or_else(|| cfg.get("quantization_config")) {
            let bits = q.get("bits").and_then(Value::as_u64);
            let method = q
                .get("quant_method")
                .or_else(|| q.get("mode"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            if method.contains("nvfp4") || method.contains("fp4") {
                return "NVFP4".to_string();
            }
            if method.contains("mlx") || cfg.get("quantization").is_some() {
                return match bits {
                    Some(4) => "MLX4".to_string(),
                    Some(8) => "MLX8".to_string(),
                    Some(b) => format!("MLX{b}"),
                    None => "MLX".to_string(),
                };
            }
            if method.contains("ternary") || bits == Some(2) {
                return "Ternary".to_string();
            }
            if let Some(b) = bits {
                return format!("INT{b}");
            }
        }
        if let Some(dtype) = cfg.get("torch_dtype").and_then(Value::as_str) {
            return dtype.to_ascii_uppercase();
        }
    }
    "UNKNOWN".to_string()
}

fn op_format_audit(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let raw_path = args
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("quant format_audit requires string 'path' (model directory)"))?;
    let dir = resolve_workspace_path(ctx.workspace, raw_path, ctx.sandbox_mode, false)?;
    if !dir.is_dir() {
        bail!("quant format_audit path '{}' is not a directory", dir.display());
    }

    let mut entries: Vec<_> = std::fs::read_dir(&dir)
        .with_context(|| format!("reading model dir '{}'", dir.display()))?
        .filter_map(std::result::Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    entries.sort();

    let filenames: Vec<String> = entries
        .iter()
        .filter_map(|p| p.file_name().and_then(|n| n.to_str()).map(str::to_string))
        .collect();

    let mut config_json: Option<Value> = None;
    let mut hf_quant_json: Option<Value> = None;
    let mut index_json: Option<Value> = None;
    let mut audited_files = Vec::new();
    let mut shard_shas = Vec::new();

    for path in &entries {
        let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        match fname {
            "config.json" => {
                let raw = std::fs::read(path)?;
                config_json = Some(
                    serde_json::from_slice(&raw)
                        .with_context(|| format!("parsing '{}'", path.display()))?,
                );
                let (sha, bytes) = sha256_file(path)?;
                audited_files.push(json!({ "file": fname, "sha256": sha, "bytes": bytes }));
            }
            "hf_quant_config.json" | "quantize_config.json" => {
                let raw = std::fs::read(path)?;
                hf_quant_json = Some(
                    serde_json::from_slice(&raw)
                        .with_context(|| format!("parsing '{}'", path.display()))?,
                );
                let (sha, bytes) = sha256_file(path)?;
                audited_files.push(json!({ "file": fname, "sha256": sha, "bytes": bytes }));
            }
            "model.safetensors.index.json" => {
                let raw = std::fs::read(path)?;
                index_json = Some(
                    serde_json::from_slice(&raw)
                        .with_context(|| format!("parsing '{}'", path.display()))?,
                );
                let (sha, bytes) = sha256_file(path)?;
                audited_files.push(json!({ "file": fname, "sha256": sha, "bytes": bytes }));
            }
            _ if fname.ends_with(".safetensors") || fname.ends_with(".gguf") => {
                let (sha, bytes) = sha256_file(path)?;
                shard_shas.push(json!({ "file": fname, "sha256": sha, "bytes": bytes }));
            }
            _ => {}
        }
    }

    if audited_files.is_empty() && shard_shas.is_empty() {
        bail!(
            "quant format_audit FAILED CLOSED: no config/quant/shard artifacts found in '{}'",
            dir.display()
        );
    }

    let mut missing_shards = Vec::new();
    if let Some(idx) = &index_json {
        if let Some(wmap) = idx.get("weight_map").and_then(Value::as_object) {
            let referenced: BTreeSet<&str> = wmap.values().filter_map(Value::as_str).collect();
            for shard in referenced {
                if !dir.join(shard).is_file() {
                    missing_shards.push(shard.to_string());
                }
            }
        }
    }
    if !missing_shards.is_empty() {
        bail!(
            "quant format_audit FAILED CLOSED: model.safetensors.index.json references missing shard(s): {}",
            missing_shards.join(", ")
        );
    }

    let detected_format = detect_quant_format(config_json.as_ref(), hf_quant_json.as_ref(), &filenames);

    Ok(json!({
        "op": "format_audit",
        "passed": true,
        "detected_format": detected_format,
        "has_config": config_json.is_some(),
        "has_quant_config": hf_quant_json.is_some(),
        "has_index": index_json.is_some(),
        "config_files": audited_files,
        "shard_count": shard_shas.len(),
        "shards": shard_shas,
    }))
}
