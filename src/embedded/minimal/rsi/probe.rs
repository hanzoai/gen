//! `probe` RSI primitive: engine-direct HTTP `/v1/learning/identity` & `/v1/models`
//! verification (refusing gateway aliases), local safetensors/checkpoint SHA-256
//! digesting, and pure-Rust numerical activation/matrix spectrum & collapse analysis.

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::time::Duration;

use super::boundary::{
    assert_engine_direct_url, is_hex_sha256, resolve_workspace_path, sha256_file,
};
use super::RsiExecCtx;

pub async fn execute(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let op = args
        .get("op")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            anyhow!("probe requires string field 'op' (identity | models | checkpoint_sha | spectrum)")
        })?;

    match op {
        "identity" => op_identity(args).await,
        "models" => op_models(args).await,
        "checkpoint_sha" => op_checkpoint_sha(ctx, args),
        "spectrum" => op_spectrum(args),
        other => bail!(
            "unknown probe op '{other}' (expected: identity | models | checkpoint_sha | spectrum)"
        ),
    }
}

fn direct_http_client() -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(15))
        .build()
        .context("building engine-direct HTTP client")
}

async fn op_identity(args: &Value) -> Result<Value> {
    let raw_url = args
        .get("engine_url")
        .or_else(|| args.get("url"))
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("probe identity requires string 'engine_url'"))?;
    let base = assert_engine_direct_url(raw_url)?;
    let endpoint = format!("{base}/v1/learning/identity");

    let client = direct_http_client()?;
    let mut req = client.get(&endpoint);
    if let Some(tok) = args.get("token").and_then(Value::as_str).filter(|s| !s.trim().is_empty()) {
        req = req.bearer_auth(tok.trim());
    }
    let resp = req
        .send()
        .await
        .with_context(|| format!("GET {endpoint}"))?;
    let status = resp.status();
    let body = resp.text().await.context("reading identity response")?;
    if !status.is_success() {
        bail!("engine identity probe failed with HTTP {status}: {}", body.trim());
    }
    let parsed: Value = serde_json::from_str(&body)
        .with_context(|| format!("parsing JSON from {endpoint}"))?;

    let base_sha = parsed
        .get("base_model_sha256")
        .or_else(|| parsed.get("checkpoint_sha256"))
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    if !is_hex_sha256(base_sha) {
        bail!(
            "engine identity probe FAILED CLOSED: invalid or missing 64-hex base_model_sha256 ('{base_sha}')"
        );
    }

    let engine_build = parsed
        .get("engine_build")
        .or_else(|| parsed.get("build"))
        .or_else(|| parsed.get("version"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("engine identity probe FAILED CLOSED: missing non-empty engine_build"))?;

    if let Some(expected) = args
        .get("expected_sha256")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if !is_hex_sha256(expected) {
            bail!("expected_sha256 '{expected}' is not a valid 64-hex SHA-256");
        }
        if !base_sha.eq_ignore_ascii_case(expected) {
            bail!(
                "engine checkpoint mismatch FAILED CLOSED: expected {expected}, engine reports {base_sha}"
            );
        }
    }

    Ok(json!({
        "op": "identity",
        "verified": true,
        "engine_url": base,
        "base_model_sha256": base_sha.to_ascii_lowercase(),
        "engine_build": engine_build,
        "model_id": parsed.get("model_id").or_else(|| parsed.get("model")).cloned().unwrap_or(Value::Null),
    }))
}

async fn op_models(args: &Value) -> Result<Value> {
    let raw_url = args
        .get("engine_url")
        .or_else(|| args.get("url"))
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("probe models requires string 'engine_url'"))?;
    let base = assert_engine_direct_url(raw_url)?;
    let endpoint = format!("{base}/v1/models");

    let client = direct_http_client()?;
    let mut req = client.get(&endpoint);
    if let Some(tok) = args.get("token").and_then(Value::as_str).filter(|s| !s.trim().is_empty()) {
        req = req.bearer_auth(tok.trim());
    }
    let resp = req
        .send()
        .await
        .with_context(|| format!("GET {endpoint}"))?;
    let status = resp.status();
    let body = resp.text().await.context("reading /v1/models response")?;
    if !status.is_success() {
        bail!("engine /v1/models probe failed with HTTP {status}: {}", body.trim());
    }
    let parsed: Value = serde_json::from_str(&body)
        .with_context(|| format!("parsing JSON from {endpoint}"))?;
    let ids: Vec<String> = parsed
        .get("data")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|m| m.get("id").and_then(Value::as_str).map(str::to_string))
                .collect()
        })
        .unwrap_or_default();

    Ok(json!({
        "op": "models",
        "engine_url": base,
        "count": ids.len(),
        "models": ids,
    }))
}

/// Read the JSON header of a `.safetensors` file (8-byte LE header length + UTF-8 JSON)
/// or hash the whole file when <= 16 MiB, producing a deterministic file fingerprint.
fn safetensors_fingerprint(path: &Path) -> Result<(String, u64, &'static str)> {
    use std::io::Read as _;
    let meta = std::fs::metadata(path)
        .with_context(|| format!("stat '{}'", path.display()))?;
    let size = meta.len();
    const FULL_HASH_CAP: u64 = 16 * 1024 * 1024;
    if size <= FULL_HASH_CAP {
        let (sha, n) = sha256_file(path)?;
        return Ok((sha, n, "full_sha256"));
    }
    let mut f = std::fs::File::open(path)?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)
        .with_context(|| format!("reading safetensors header length '{}'", path.display()))?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > 64 * 1024 * 1024 {
        bail!("invalid safetensors header length {header_len} in '{}'", path.display());
    }
    let mut header = vec![0u8; header_len as usize];
    f.read_exact(&mut header)
        .with_context(|| format!("reading safetensors header '{}'", path.display()))?;
    let mut h = Sha256::new();
    h.update(size.to_le_bytes());
    h.update(len_buf);
    h.update(&header);
    let digest = h.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    Ok((out, size, "header_and_size_sha256"))
}

fn op_checkpoint_sha(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let raw_path = args
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("probe checkpoint_sha requires string 'path'"))?;
    let dir = resolve_workspace_path(ctx.workspace, raw_path, ctx.sandbox_mode, false)?;
    if !dir.is_dir() {
        bail!("checkpoint path '{}' is not a directory", dir.display());
    }

    let mut entries: Vec<_> = std::fs::read_dir(&dir)
        .with_context(|| format!("reading checkpoint dir '{}'", dir.display()))?
        .filter_map(std::result::Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    entries.sort();

    let mut manifest_hasher = Sha256::new();
    let mut artifacts = Vec::new();

    for path in entries {
        let fname = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("");
        let is_artifact = matches!(
            fname,
            "config.json"
                | "model.safetensors.index.json"
                | "hf_quant_config.json"
                | "quantize_config.json"
                | "generation_config.json"
                | "tokenizer_config.json"
        ) || fname.ends_with(".safetensors")
            || fname.ends_with(".gguf");
        if !is_artifact {
            continue;
        }
        let (sha, bytes, mode) = if fname.ends_with(".safetensors") {
            safetensors_fingerprint(&path)?
        } else {
            let (s, b) = sha256_file(&path)?;
            (s, b, "full_sha256")
        };
        manifest_hasher.update(fname.as_bytes());
        manifest_hasher.update(b":");
        manifest_hasher.update(bytes.to_string().as_bytes());
        manifest_hasher.update(b":");
        manifest_hasher.update(sha.as_bytes());
        manifest_hasher.update(b"\n");
        artifacts.push(json!({
            "file": fname,
            "bytes": bytes,
            "sha256": sha,
            "mode": mode,
        }));
    }

    if artifacts.is_empty() {
        bail!(
            "probe checkpoint_sha FAILED CLOSED: no checkpoint files (config.json / *.safetensors / *.gguf) found in '{}'",
            dir.display()
        );
    }

    let digest = manifest_hasher.finalize();
    let mut checkpoint_sha256 = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut checkpoint_sha256, "{b:02x}");
    }

    Ok(json!({
        "op": "checkpoint_sha",
        "checkpoint_sha256": checkpoint_sha256,
        "artifact_count": artifacts.len(),
        "artifacts": artifacts,
    }))
}

fn parse_f64_slice(arr: &[Value], label: &str) -> Result<Vec<f64>> {
    let mut out = Vec::with_capacity(arr.len());
    for (idx, v) in arr.iter().enumerate() {
        let x = v
            .as_f64()
            .ok_or_else(|| anyhow!("{label}[{idx}] must be a finite number"))?;
        if !x.is_finite() {
            bail!("numerical instability detected: {label}[{idx}] is NaN or Inf");
        }
        out.push(x);
    }
    Ok(out)
}

/// Estimate top singular value of matrix `rows` (m x n) via deterministic power iteration on A^T A.
fn spectral_norm_power_iter(rows: &[Vec<f64>]) -> f64 {
    let m = rows.len();
    let n = rows.first().map_or(0, Vec::len);
    if m == 0 || n == 0 {
        return 0.0;
    }
    let mut v: Vec<f64> = (0..n).map(|i| 1.0 + ((i % 7) as f64) * 0.03125).collect();
    let norm0 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm0 == 0.0 {
        return 0.0;
    }
    for x in &mut v {
        *x /= norm0;
    }
    let mut sigma = 0.0;
    for _ in 0..48 {
        // u = A v (len m)
        let mut u = vec![0.0; m];
        for (i, row) in rows.iter().enumerate() {
            let mut s = 0.0;
            for (j, &a) in row.iter().enumerate() {
                s += a * v[j];
            }
            u[i] = s;
        }
        let u_norm = u.iter().map(|x| x * x).sum::<f64>().sqrt();
        if u_norm == 0.0 {
            return 0.0;
        }
        sigma = u_norm;
        // w = A^T u (len n)
        let mut w = vec![0.0; n];
        for (i, row) in rows.iter().enumerate() {
            let ui = u[i] / u_norm;
            for (j, &a) in row.iter().enumerate() {
                w[j] += a * ui;
            }
        }
        let w_norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
        if w_norm == 0.0 {
            return sigma;
        }
        for (dst, &val) in v.iter_mut().zip(w.iter()) {
            *dst = val / w_norm;
        }
    }
    sigma
}

fn op_spectrum(args: &Value) -> Result<Value> {
    let dead_eps = args.get("dead_eps").and_then(Value::as_f64).unwrap_or(1e-8);
    let collapse_entropy_ratio = args
        .get("min_entropy_ratio")
        .and_then(Value::as_f64)
        .unwrap_or(0.5);

    let (rows, flat): (Vec<Vec<f64>>, Vec<f64>) = if let Some(mat) =
        args.get("matrix").or_else(|| args.get("activations")).and_then(Value::as_array)
    {
        if mat.is_empty() {
            bail!("probe spectrum matrix/activations must be non-empty");
        }
        if mat[0].is_array() {
            let mut r = Vec::with_capacity(mat.len());
            let mut f = Vec::new();
            let cols = mat[0].as_array().map_or(0, Vec::len);
            if cols == 0 {
                bail!("probe spectrum matrix rows must be non-empty");
            }
            for (i, row_val) in mat.iter().enumerate() {
                let row_arr = row_val
                    .as_array()
                    .ok_or_else(|| anyhow!("matrix row {i} must be an array"))?;
                if row_arr.len() != cols {
                    bail!("matrix row {i} has length {}, expected {cols}", row_arr.len());
                }
                let parsed = parse_f64_slice(row_arr, &format!("matrix[{i}]"))?;
                f.extend_from_slice(&parsed);
                r.push(parsed);
            }
            (r, f)
        } else {
            let parsed = parse_f64_slice(mat, "activations")?;
            (vec![parsed.clone()], parsed)
        }
    } else if let Some(vals) = args
        .get("values")
        .or_else(|| args.get("expert_counts"))
        .and_then(Value::as_array)
    {
        if vals.is_empty() {
            bail!("probe spectrum values/expert_counts must be non-empty");
        }
        let parsed = parse_f64_slice(vals, "values")?;
        (vec![parsed.clone()], parsed)
    } else {
        bail!("probe spectrum requires numeric array 'matrix', 'activations', 'values', or 'expert_counts'");
    };

    let n = flat.len() as f64;
    let sum: f64 = flat.iter().sum();
    let mean = sum / n;
    let var = flat.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
    let l2_sq: f64 = flat.iter().map(|x| x * x).sum();
    let l2_norm = l2_sq.sqrt();
    let min_val = flat.iter().copied().fold(f64::INFINITY, f64::min);
    let max_val = flat.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    // Stable rank = ||A||_F^2 / ||A||_2^2 and cosine similarity between consecutive rows.
    let spectral_norm = spectral_norm_power_iter(&rows);
    let stable_rank = if spectral_norm > 0.0 {
        l2_sq / (spectral_norm * spectral_norm)
    } else {
        0.0
    };

    let mut mean_adjacent_cosine: Option<f64> = None;
    if rows.len() >= 2 {
        let mut cos_sum = 0.0;
        let mut cos_cnt = 0usize;
        for pair in rows.windows(2) {
            let na = pair[0].iter().map(|x| x * x).sum::<f64>().sqrt();
            let nb = pair[1].iter().map(|x| x * x).sum::<f64>().sqrt();
            if na > 0.0 && nb > 0.0 {
                let dot: f64 = pair[0].iter().zip(pair[1].iter()).map(|(a, b)| a * b).sum();
                cos_sum += dot / (na * nb);
                cos_cnt += 1;
            }
        }
        if cos_cnt > 0 {
            mean_adjacent_cosine = Some(cos_sum / cos_cnt as f64);
        }
    }

    // Dead-expert & utilization entropy analysis (row energies if 2D, else element magnitudes).
    let energies: Vec<f64> = if let Some(ec) = args.get("expert_counts").and_then(Value::as_array) {
        parse_f64_slice(ec, "expert_counts")?
            .into_iter()
            .map(f64::abs)
            .collect()
    } else if rows.len() > 1 {
        rows.iter()
            .map(|r| r.iter().map(|x| x * x).sum::<f64>().sqrt())
            .collect()
    } else {
        flat.iter().map(|x| x.abs()).collect()
    };

    let total_units = energies.len();
    let dead_units = energies.iter().filter(|&&e| e <= dead_eps).count();
    let energy_sum: f64 = energies.iter().sum();
    let entropy_ratio = if total_units <= 1 || energy_sum <= 0.0 {
        if energy_sum <= 0.0 { 0.0 } else { 1.0 }
    } else {
        let mut h = 0.0;
        for &e in &energies {
            if e > 0.0 {
                let p = e / energy_sum;
                h -= p * p.ln();
            }
        }
        h / (total_units as f64).ln()
    };
    let collapse_detected =
        l2_norm <= dead_eps || dead_units > 0 || (total_units > 1 && entropy_ratio < collapse_entropy_ratio);

    Ok(json!({
        "op": "spectrum",
        "shape": [rows.len(), rows[0].len()],
        "elements": flat.len(),
        "l2_norm": l2_norm,
        "spectral_norm": spectral_norm,
        "stable_rank": stable_rank,
        "mean": mean,
        "variance": var,
        "std_dev": var.sqrt(),
        "min": min_val,
        "max": max_val,
        "mean_adjacent_cosine": mean_adjacent_cosine,
        "total_units": total_units,
        "dead_units": dead_units,
        "entropy_ratio": entropy_ratio,
        "collapse_detected": collapse_detected,
    }))
}
