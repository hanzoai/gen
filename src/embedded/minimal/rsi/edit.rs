//! `edit` RSI primitive: content-addressed SHA-256 MVCC snapshots & atomic rollback,
//! frozen-tensor SHA-256 verification (`shared_expert`, `ple`, `embed_tokens`, `lm_head`),
//! and pure-Rust linear-algebra null-space drift verification (`||P_null * delta||` and
//! preserved-subspace drift `< 1e-12`, refusing zero-delta fake edits).

use anyhow::{anyhow, bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::boundary::{
    assert_mutable_path, atomic_write_bytes, is_hex_sha256, resolve_workspace_path, sha256_bytes,
    sha256_file,
};
use super::RsiExecCtx;

/// Canonical frozen tensor names guarded during weight-space edits.
pub const CANONICAL_FROZEN_TENSORS: &[&str] = &["shared_expert", "ple", "embed_tokens", "lm_head"];

/// Absolute hard ceiling on preserved-subspace drift (fail-closed even if caller asks looser).
const HARD_MAX_PRESERVED_DRIFT: f64 = 1e-10;
const DEFAULT_MAX_PRESERVED_DRIFT: f64 = 1e-12;
const MIN_REAL_DELTA_L2: f64 = 1e-15;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SnapshotFileEntry {
    rel_path: String,
    sha256: String,
    bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SnapshotManifest {
    snapshot_id: String,
    created_at: String,
    files: Vec<SnapshotFileEntry>,
}

pub fn execute(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let op = args
        .get("op")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            anyhow!("edit requires string field 'op' (snapshot | rollback | nullspace_check | freeze_verify)")
        })?;

    match op {
        "snapshot" => op_snapshot(ctx, args),
        "rollback" => op_rollback(ctx, args),
        "nullspace_check" => op_nullspace_check(args),
        "freeze_verify" => op_freeze_verify(ctx, args),
        other => bail!(
            "unknown edit op '{other}' (expected: snapshot | rollback | nullspace_check | freeze_verify)"
        ),
    }
}

fn snapshots_root(workspace: &Path) -> PathBuf {
    workspace.join(".hanzo/rsi/snapshots")
}

fn blobs_root(workspace: &Path) -> PathBuf {
    workspace.join(".hanzo/rsi/blobs")
}

fn op_snapshot(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let raw_paths: Vec<String> = if let Some(arr) = args.get("paths").and_then(Value::as_array) {
        arr.iter()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect()
    } else if let Some(single) = args.get("path").and_then(Value::as_str) {
        vec![single.to_string()]
    } else {
        bail!("edit snapshot requires 'path' or 'paths' array");
    };
    if raw_paths.is_empty() {
        bail!("edit snapshot requires at least one path");
    }

    let ws_canon = std::fs::canonicalize(ctx.workspace).unwrap_or_else(|_| ctx.workspace.to_path_buf());
    let blobs = blobs_root(ctx.workspace);
    std::fs::create_dir_all(&blobs)?;

    let mut entries = Vec::new();
    let mut id_seed = Vec::new();

    for raw in &raw_paths {
        // Must be mutable (cannot snapshot immutable verifier/audit targets for editing).
        let resolved = resolve_workspace_path(ctx.workspace, raw, ctx.sandbox_mode, true)?;
        if !resolved.is_file() {
            bail!("edit snapshot target '{}' must be an existing file", raw);
        }
        let data = std::fs::read(&resolved)
            .with_context(|| format!("reading snapshot target '{}'", resolved.display()))?;
        let sha = sha256_bytes(&data);
        let blob_path = blobs.join(&sha);
        if !blob_path.exists() {
            atomic_write_bytes(&blob_path, &data)?;
        }
        let canon_file = std::fs::canonicalize(&resolved).unwrap_or(resolved);
        let rel_path = canon_file
            .strip_prefix(&ws_canon)
            .unwrap_or(&canon_file)
            .to_string_lossy()
            .into_owned();
        id_seed.extend_from_slice(rel_path.as_bytes());
        id_seed.push(b':');
        id_seed.extend_from_slice(sha.as_bytes());
        id_seed.push(b'\n');
        entries.push(SnapshotFileEntry {
            rel_path,
            sha256: sha,
            bytes: data.len() as u64,
        });
    }

    let snapshot_id = args
        .get("snapshot_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("snap_{}", &sha256_bytes(&id_seed)[..16]));
    if snapshot_id.contains('/') || snapshot_id.contains('\\') || snapshot_id.contains("..") {
        bail!("invalid snapshot_id '{snapshot_id}'");
    }

    let manifest = SnapshotManifest {
        snapshot_id: snapshot_id.clone(),
        created_at: Utc::now().to_rfc3339(),
        files: entries,
    };
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)?;
    let manifest_sha256 = sha256_bytes(&manifest_bytes);
    let manifest_path = snapshots_root(ctx.workspace).join(format!("{snapshot_id}.json"));
    atomic_write_bytes(&manifest_path, &manifest_bytes)?;

    Ok(json!({
        "op": "snapshot",
        "snapshot_id": snapshot_id,
        "manifest_sha256": manifest_sha256,
        "file_count": manifest.files.len(),
        "files": manifest.files,
    }))
}

fn op_rollback(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let snapshot_id = args
        .get("snapshot_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("edit rollback requires string 'snapshot_id'"))?;
    if snapshot_id.contains('/') || snapshot_id.contains('\\') || snapshot_id.contains("..") {
        bail!("invalid snapshot_id '{snapshot_id}'");
    }

    let manifest_path = snapshots_root(ctx.workspace).join(format!("{snapshot_id}.json"));
    if !manifest_path.is_file() {
        bail!("snapshot '{snapshot_id}' not found");
    }
    let manifest: SnapshotManifest = serde_json::from_slice(
        &std::fs::read(&manifest_path)
            .with_context(|| format!("reading snapshot manifest '{}'", manifest_path.display()))?,
    )?;

    let blobs = blobs_root(ctx.workspace);
    // Pre-verify EVERY blob SHA-256 and immutable safety boundary before mutating any file.
    let mut staged: Vec<(PathBuf, String, Vec<u8>)> = Vec::with_capacity(manifest.files.len());
    for entry in &manifest.files {
        let target = resolve_workspace_path(ctx.workspace, &entry.rel_path, ctx.sandbox_mode, true)?;
        assert_mutable_path(&entry.rel_path, &target)?;
        let blob_path = blobs.join(&entry.sha256);
        let data = std::fs::read(&blob_path).with_context(|| {
            format!(
                "missing content-addressed blob '{}' for '{}'",
                entry.sha256, entry.rel_path
            )
        })?;
        let actual_sha = sha256_bytes(&data);
        if actual_sha != entry.sha256 {
            bail!(
                "edit rollback FAILED CLOSED: blob integrity mismatch for '{}' (expected {}, actual {})",
                entry.rel_path,
                entry.sha256,
                actual_sha
            );
        }
        staged.push((target, entry.sha256.clone(), data));
    }

    let mut restored = Vec::new();
    for (target, expected_sha, data) in staged {
        atomic_write_bytes(&target, &data)?;
        let (post_sha, post_bytes) = sha256_file(&target)?;
        if post_sha != expected_sha {
            bail!(
                "edit rollback post-write verification failed for '{}'",
                target.display()
            );
        }
        restored.push(json!({
            "path": target.strip_prefix(ctx.workspace).unwrap_or(&target).display().to_string(),
            "sha256": post_sha,
            "bytes": post_bytes,
        }));
    }

    Ok(json!({
        "op": "rollback",
        "snapshot_id": snapshot_id,
        "restored_count": restored.len(),
        "bit_exact": true,
        "restored": restored,
    }))
}

fn op_freeze_verify(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let baseline = args
        .get("baseline")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            anyhow!("edit freeze_verify requires object 'baseline' mapping frozen tensor name -> 64-hex sha256")
        })?;
    if baseline.is_empty() {
        bail!("edit freeze_verify baseline must be non-empty");
    }

    let mut actual_map: BTreeMap<String, String> = BTreeMap::new();
    if let Some(paths_obj) = args.get("paths").and_then(Value::as_object) {
        for (name, pval) in paths_obj {
            let raw = pval
                .as_str()
                .ok_or_else(|| anyhow!("paths['{name}'] must be a path string"))?;
            let resolved = resolve_workspace_path(ctx.workspace, raw, ctx.sandbox_mode, false)?;
            let (sha, _) = sha256_file(&resolved)?;
            actual_map.insert(name.clone(), sha);
        }
    }
    if let Some(after_obj) = args.get("after").and_then(Value::as_object) {
        for (name, sval) in after_obj {
            let sha = sval
                .as_str()
                .ok_or_else(|| anyhow!("after['{name}'] must be a 64-hex sha256 string"))?;
            actual_map.insert(name.clone(), sha.trim().to_ascii_lowercase());
        }
    }

    let require_canonical = args
        .get("require_canonical")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let mut violations = Vec::new();
    let mut checked = Vec::new();

    if require_canonical {
        for canon in CANONICAL_FROZEN_TENSORS {
            if !baseline.contains_key(*canon) {
                violations.push(format!("missing required canonical frozen tensor '{canon}'"));
            }
        }
    }

    for (name, expected_val) in baseline {
        let expected_sha = expected_val
            .as_str()
            .map(str::trim)
            .unwrap_or("");
        if !is_hex_sha256(expected_sha) {
            violations.push(format!("frozen tensor '{name}' baseline sha256 is invalid"));
            continue;
        }
        let Some(actual_sha) = actual_map.get(name) else {
            violations.push(format!("frozen tensor '{name}' missing from 'paths'/'after'"));
            continue;
        };
        if !is_hex_sha256(actual_sha) {
            violations.push(format!("frozen tensor '{name}' actual sha256 is invalid"));
            continue;
        }
        if !actual_sha.eq_ignore_ascii_case(expected_sha) {
            violations.push(format!(
                "FROZEN TENSOR DRIFT on '{name}': expected {expected_sha}, actual {actual_sha}"
            ));
            continue;
        }
        checked.push(json!({
            "tensor": name,
            "sha256": actual_sha.to_ascii_lowercase(),
            "frozen_intact": true,
        }));
    }

    if !violations.is_empty() {
        bail!(
            "edit freeze_verify FAILED CLOSED ({} violation(s)): {}",
            violations.len(),
            violations.join("; ")
        );
    }

    Ok(json!({
        "op": "freeze_verify",
        "frozen_intact": true,
        "canonical_tensors": CANONICAL_FROZEN_TENSORS,
        "checked_count": checked.len(),
        "checked": checked,
    }))
}

fn parse_matrix_2d(val: &Value, label: &str) -> Result<Vec<Vec<f64>>> {
    let arr = val
        .as_array()
        .ok_or_else(|| anyhow!("{label} must be an array"))?;
    if arr.is_empty() {
        bail!("{label} must be non-empty");
    }
    if arr[0].is_array() {
        let cols = arr[0].as_array().map_or(0, Vec::len);
        if cols == 0 {
            bail!("{label} rows must be non-empty");
        }
        let mut out = Vec::with_capacity(arr.len());
        for (i, r) in arr.iter().enumerate() {
            let r_arr = r
                .as_array()
                .ok_or_else(|| anyhow!("{label}[{i}] must be a numeric array"))?;
            if r_arr.len() != cols {
                bail!("{label}[{i}] has length {}, expected {cols}", r_arr.len());
            }
            let mut row = Vec::with_capacity(cols);
            for (j, x) in r_arr.iter().enumerate() {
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

/// Modified Gram-Schmidt orthonormalization of rows of `basis` (k x d).
fn orthonormalize_rows(basis: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let mut q: Vec<Vec<f64>> = Vec::new();
    for row in basis {
        let mut v = row.clone();
        for u in &q {
            let dot: f64 = v.iter().zip(u.iter()).map(|(a, b)| a * b).sum();
            for (vi, &ui) in v.iter_mut().zip(u.iter()) {
                *vi -= dot * ui;
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-14 {
            for vi in &mut v {
                *vi /= norm;
            }
            q.push(v);
        }
    }
    q
}

fn op_nullspace_check(args: &Value) -> Result<Value> {
    let delta_val = args
        .get("delta")
        .ok_or_else(|| anyhow!("edit nullspace_check requires numeric vector/matrix 'delta'"))?;
    let delta = parse_matrix_2d(delta_val, "delta")?;
    let d = delta[0].len();

    let delta_l2 = delta
        .iter()
        .flat_map(|r| r.iter())
        .map(|x| x * x)
        .sum::<f64>()
        .sqrt();
    if !delta_l2.is_finite() || delta_l2 <= MIN_REAL_DELTA_L2 {
        bail!(
            "edit nullspace_check FAILED CLOSED: zero-delta fake edit rejected (delta_l2={delta_l2:.3e})"
        );
    }

    let req_max_drift = args
        .get("max_drift")
        .and_then(Value::as_f64)
        .unwrap_or(DEFAULT_MAX_PRESERVED_DRIFT);
    if !req_max_drift.is_finite() || req_max_drift <= 0.0 || req_max_drift >= HARD_MAX_PRESERVED_DRIFT {
        bail!(
            "edit nullspace_check FAILED CLOSED: max_drift ({req_max_drift:.3e}) must be in (0, 1e-10)"
        );
    }

    let (nullspace_norm, preserved_drift, mode) = if let Some(proj_val) = args.get("projector") {
        let p = parse_matrix_2d(proj_val, "projector")?;
        if p.len() != d || p[0].len() != d {
            bail!(
                "projector shape {}x{} does not match delta dimension {d}",
                p.len(),
                p[0].len()
            );
        }
        // For each row x of delta: y_null = P x, y_drift = x - P x = (I - P) x
        let mut null_sq = 0.0;
        let mut drift_sq = 0.0;
        for row in &delta {
            for i in 0..d {
                let mut py = 0.0;
                for j in 0..d {
                    py += p[i][j] * row[j];
                }
                null_sq += py * py;
                let dr = row[i] - py;
                drift_sq += dr * dr;
            }
        }
        (null_sq.sqrt(), drift_sq.sqrt(), "explicit_projector")
    } else if let Some(basis_val) = args.get("preserved_basis").or_else(|| args.get("basis")) {
        let basis = parse_matrix_2d(basis_val, "preserved_basis")?;
        if basis[0].len() != d {
            bail!(
                "preserved_basis width {} does not match delta dimension {d}",
                basis[0].len()
            );
        }
        let q = orthonormalize_rows(&basis);
        // Preserved projection of each row x onto span(Q): proj_pres = sum_k <q_k, x> q_k
        // Nullspace component: x_null = x - proj_pres
        let mut null_sq = 0.0;
        let mut drift_sq = 0.0;
        for row in &delta {
            let mut pres = vec![0.0; d];
            for u in &q {
                let coeff: f64 = u.iter().zip(row.iter()).map(|(a, b)| a * b).sum();
                for (pi, &ui) in pres.iter_mut().zip(u.iter()) {
                    *pi += coeff * ui;
                }
            }
            for i in 0..d {
                drift_sq += pres[i] * pres[i];
                let n_comp = row[i] - pres[i];
                null_sq += n_comp * n_comp;
            }
        }
        (null_sq.sqrt(), drift_sq.sqrt(), "orthonormal_preserved_basis")
    } else {
        bail!("edit nullspace_check requires either 'preserved_basis' (k x d) or 'projector' (d x d)");
    };

    let relative_drift = preserved_drift / delta_l2;
    if preserved_drift >= req_max_drift || preserved_drift >= HARD_MAX_PRESERVED_DRIFT {
        bail!(
            "edit nullspace_check FAILED CLOSED: preserved-subspace drift {preserved_drift:.3e} >= limit {req_max_drift:.3e} (relative={relative_drift:.3e}, delta_l2={delta_l2:.3e})"
        );
    }

    Ok(json!({
        "op": "nullspace_check",
        "passed": true,
        "mode": mode,
        "delta_l2": delta_l2,
        "nullspace_norm": nullspace_norm,
        "preserved_drift": preserved_drift,
        "relative_drift": relative_drift,
        "max_drift": req_max_drift,
    }))
}
