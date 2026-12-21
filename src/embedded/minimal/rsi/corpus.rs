//! `corpus` RSI primitive: JSONL corpus inspection, SHA-256 `cert -> manifest -> partition`
//! chain verification, SPDX license bucket auditing, and fail-closed exact 13-gram
//! decontamination scanning against sealed benchmarks.

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

use super::boundary::{
    hashed_ngrams, is_hex_sha256, resolve_workspace_path, sha256_bytes, sha256_file,
};
use super::RsiExecCtx;

/// Canonical permissive / training-allowed SPDX license identifiers.
const DEFAULT_ALLOWED_SPDX: &[&str] = &[
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "CC0-1.0",
    "CC-BY-4.0",
    "CC-BY-SA-4.0",
    "Unlicense",
    "0BSD",
    "Zlib",
    "BSL-1.0",
    "MPL-2.0",
    "PostgreSQL",
    "Python-2.0",
];

pub fn execute(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let op = args
        .get("op")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("corpus requires string field 'op' (inspect | verify_manifest | decontam)"))?;

    match op {
        "inspect" => op_inspect(ctx, args),
        "verify_manifest" => op_verify_manifest(ctx, args),
        "decontam" => op_decontam(ctx, args),
        other => bail!("unknown corpus op '{other}' (expected: inspect | verify_manifest | decontam)"),
    }
}

fn collect_files(target: &Path, exts: &[&str]) -> Result<Vec<PathBuf>> {
    if target.is_file() {
        return Ok(vec![target.to_path_buf()]);
    }
    if !target.is_dir() {
        bail!("path '{}' does not exist", target.display());
    }
    let mut out = Vec::new();
    let mut stack = vec![target.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let mut entries: Vec<_> = std::fs::read_dir(&dir)
            .with_context(|| format!("reading directory '{}'", dir.display()))?
            .filter_map(std::result::Result::ok)
            .collect();
        entries.sort_by_key(|e| e.path());
        for entry in entries {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if exts.is_empty()
                || p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| exts.iter().any(|want| e.eq_ignore_ascii_case(want)))
            {
                out.push(p);
            }
        }
    }
    out.sort();
    Ok(out)
}

fn extract_spdx(val: &Value) -> Option<String> {
    for ptr in ["/spdx", "/license", "/meta/spdx", "/meta/license", "/metadata/license"] {
        if let Some(s) = val.pointer(ptr).and_then(Value::as_str).map(str::trim) {
            if !s.is_empty() {
                return Some(s.to_string());
            }
        }
    }
    None
}

fn extract_text_fields(val: &Value) -> String {
    if let Some(s) = val.as_str() {
        return s.to_string();
    }
    let mut buf = Vec::new();
    for key in ["text", "content", "prompt", "question", "completion", "response", "input", "output"] {
        if let Some(s) = val.get(key).and_then(Value::as_str) {
            buf.push(s.to_string());
        }
    }
    if let Some(msgs) = val.get("messages").and_then(Value::as_array) {
        for m in msgs {
            if let Some(s) = m.get("content").and_then(Value::as_str) {
                buf.push(s.to_string());
            }
        }
    }
    if buf.is_empty() {
        val.to_string()
    } else {
        buf.join("\n")
    }
}

fn allowed_spdx_set(args: &Value) -> HashSet<String> {
    if let Some(arr) = args.get("allowed_spdx").and_then(Value::as_array) {
        let custom: HashSet<String> = arr
            .iter()
            .filter_map(Value::as_str)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if !custom.is_empty() {
            return custom;
        }
    }
    DEFAULT_ALLOWED_SPDX.iter().map(|s| (*s).to_string()).collect()
}

fn op_inspect(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let raw_path = args
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("corpus inspect requires string 'path'"))?;
    let resolved = resolve_workspace_path(ctx.workspace, raw_path, ctx.sandbox_mode, false)?;
    let files = collect_files(&resolved, &["jsonl", "json", "txt"])?;
    if files.is_empty() {
        bail!("corpus inspect found no files under '{}'", resolved.display());
    }
    let allowed = allowed_spdx_set(args);
    let mut spdx_buckets: BTreeMap<String, u64> = BTreeMap::new();
    let mut disallowed_spdx: BTreeMap<String, u64> = BTreeMap::new();
    let mut partitions = Vec::new();
    let mut total_records: u64 = 0;
    let mut total_bytes: u64 = 0;
    let mut parse_errors: u64 = 0;

    for f in &files {
        let (sha, bytes) = sha256_file(f)?;
        total_bytes += bytes;
        let raw = std::fs::read_to_string(f)
            .with_context(|| format!("reading corpus partition '{}'", f.display()))?;
        let mut records: u64 = 0;
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            records += 1;
            match serde_json::from_str::<Value>(trimmed) {
                Ok(v) => {
                    let lic = extract_spdx(&v).unwrap_or_else(|| "UNSPECIFIED".to_string());
                    *spdx_buckets.entry(lic.clone()).or_insert(0) += 1;
                    if lic != "UNSPECIFIED" && !allowed.contains(&lic) {
                        *disallowed_spdx.entry(lic).or_insert(0) += 1;
                    }
                }
                Err(_) => {
                    parse_errors += 1;
                }
            }
        }
        total_records += records;
        let rel = f
            .strip_prefix(ctx.workspace)
            .unwrap_or(f)
            .display()
            .to_string();
        partitions.push(json!({
            "path": rel,
            "sha256": sha,
            "bytes": bytes,
            "records": records,
        }));
    }

    Ok(json!({
        "op": "inspect",
        "partition_count": partitions.len(),
        "total_records": total_records,
        "total_bytes": total_bytes,
        "parse_errors": parse_errors,
        "spdx_buckets": spdx_buckets,
        "disallowed_spdx": disallowed_spdx,
        "spdx_clean": disallowed_spdx.is_empty(),
        "partitions": partitions,
    }))
}

fn op_verify_manifest(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let manifest_raw_path = args
        .get("manifest_path")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("corpus verify_manifest requires string 'manifest_path'"))?;
    let manifest_path =
        resolve_workspace_path(ctx.workspace, manifest_raw_path, ctx.sandbox_mode, false)?;
    let manifest_bytes = std::fs::read(&manifest_path)
        .with_context(|| format!("reading manifest '{}'", manifest_path.display()))?;
    let manifest_sha256 = sha256_bytes(&manifest_bytes);
    let manifest: Value = serde_json::from_slice(&manifest_bytes)
        .with_context(|| format!("parsing manifest JSON '{}'", manifest_path.display()))?;

    let mut violations: Vec<String> = Vec::new();
    let mut cert_verified = false;
    let mut cert_sha256: Option<String> = None;

    if let Some(cert_raw) = args.get("cert_path").and_then(Value::as_str) {
        let cert_path = resolve_workspace_path(ctx.workspace, cert_raw, ctx.sandbox_mode, false)?;
        let cert_bytes = std::fs::read(&cert_path)
            .with_context(|| format!("reading cert '{}'", cert_path.display()))?;
        cert_sha256 = Some(sha256_bytes(&cert_bytes));
        let cert: Value = serde_json::from_slice(&cert_bytes)
            .with_context(|| format!("parsing cert JSON '{}'", cert_path.display()))?;
        let expected_manifest_sha = cert
            .get("manifest_sha256")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("");
        if !is_hex_sha256(expected_manifest_sha) {
            violations.push("cert.manifest_sha256 is missing or not a valid 64-hex SHA-256".into());
        } else if !expected_manifest_sha.eq_ignore_ascii_case(&manifest_sha256) {
            violations.push(format!(
                "cert->manifest SHA-256 mismatch: cert expects {expected_manifest_sha}, actual manifest is {manifest_sha256}"
            ));
        } else {
            cert_verified = true;
        }
    }

    let allowed = allowed_spdx_set(args);
    let base_dir = manifest_path.parent().unwrap_or(ctx.workspace);
    let partitions = manifest
        .get("partitions")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("manifest missing 'partitions' array"))?;
    if partitions.is_empty() {
        violations.push("manifest 'partitions' array is empty".into());
    }

    let mut verified_partitions = Vec::new();
    for (idx, part) in partitions.iter().enumerate() {
        let rel = part
            .get("path")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow!("manifest partition[{idx}] missing 'path'"))?;
        let expected_sha = part
            .get("sha256")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("");
        if !is_hex_sha256(expected_sha) {
            violations.push(format!(
                "partition[{idx}] '{rel}' has invalid sha256 '{expected_sha}'"
            ));
            continue;
        }
        if let Some(spdx) = part.get("spdx").or_else(|| part.get("license")).and_then(Value::as_str) {
            if !allowed.contains(spdx.trim()) {
                violations.push(format!(
                    "partition[{idx}] '{rel}' has disallowed SPDX license '{spdx}'"
                ));
            }
        }

        // Resolve relative to manifest directory or workspace root, confined to workspace.
        let joined_rel = if base_dir.join(rel).exists() {
            base_dir
                .join(rel)
                .strip_prefix(ctx.workspace)
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|_| rel.to_string())
        } else {
            rel.to_string()
        };
        let part_path = match resolve_workspace_path(ctx.workspace, &joined_rel, ctx.sandbox_mode, false) {
            Ok(p) => p,
            Err(e) => {
                violations.push(format!("partition[{idx}] '{rel}' path violation: {e}"));
                continue;
            }
        };
        if !part_path.is_file() {
            violations.push(format!("partition[{idx}] '{rel}' missing on disk"));
            continue;
        }
        let (actual_sha, actual_bytes) = sha256_file(&part_path)?;
        if !actual_sha.eq_ignore_ascii_case(expected_sha) {
            violations.push(format!(
                "manifest->partition SHA-256 mismatch for '{rel}': manifest expects {expected_sha}, actual is {actual_sha}"
            ));
            continue;
        }
        if let Some(exp_bytes) = part.get("bytes").and_then(Value::as_u64) {
            if exp_bytes != actual_bytes {
                violations.push(format!(
                    "partition '{rel}' byte length mismatch: expected {exp_bytes}, actual {actual_bytes}"
                ));
                continue;
            }
        }
        verified_partitions.push(json!({
            "path": rel,
            "sha256": actual_sha,
            "bytes": actual_bytes,
            "verified": true,
        }));
    }

    if !violations.is_empty() {
        bail!(
            "corpus verify_manifest FAILED CLOSED ({} violation(s)): {}",
            violations.len(),
            violations.join("; ")
        );
    }

    Ok(json!({
        "op": "verify_manifest",
        "chain_verified": true,
        "cert_verified": cert_verified,
        "cert_sha256": cert_sha256,
        "manifest_sha256": manifest_sha256,
        "partition_count": verified_partitions.len(),
        "partitions": verified_partitions,
    }))
}

fn op_decontam(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let ngram_n = args.get("ngram_n").and_then(Value::as_u64).unwrap_or(13) as usize;
    if ngram_n < 5 || ngram_n > 64 {
        bail!("decontam ngram_n must be in 5..=64 (canonical default: 13)");
    }

    let mut sealed_index: HashSet<String> = HashSet::new();
    let mut sealed_sources: usize = 0;

    if let Some(sealed_paths) = args.get("sealed_paths").and_then(Value::as_array) {
        for p in sealed_paths.iter().filter_map(Value::as_str) {
            let resolved = resolve_workspace_path(ctx.workspace, p, ctx.sandbox_mode, false)?;
            for file in collect_files(&resolved, &["jsonl", "json", "txt"])? {
                let raw = std::fs::read_to_string(&file)
                    .with_context(|| format!("reading sealed benchmark '{}'", file.display()))?;
                for line in raw.lines() {
                    let t = line.trim();
                    if t.is_empty() {
                        continue;
                    }
                    let text = serde_json::from_str::<Value>(t)
                        .map(|v| extract_text_fields(&v))
                        .unwrap_or_else(|_| t.to_string());
                    for h in hashed_ngrams(&text, ngram_n) {
                        sealed_index.insert(h);
                    }
                }
                sealed_sources += 1;
            }
        }
    }
    if let Some(sealed_dir) = args.get("sealed_path").and_then(Value::as_str) {
        let resolved = resolve_workspace_path(ctx.workspace, sealed_dir, ctx.sandbox_mode, false)?;
        for file in collect_files(&resolved, &["jsonl", "json", "txt"])? {
            let raw = std::fs::read_to_string(&file)
                .with_context(|| format!("reading sealed benchmark '{}'", file.display()))?;
            for line in raw.lines() {
                let t = line.trim();
                if t.is_empty() {
                    continue;
                }
                let text = serde_json::from_str::<Value>(t)
                    .map(|v| extract_text_fields(&v))
                    .unwrap_or_else(|_| t.to_string());
                for h in hashed_ngrams(&text, ngram_n) {
                    sealed_index.insert(h);
                }
            }
            sealed_sources += 1;
        }
    }
    if let Some(inline) = args.get("sealed_texts").and_then(Value::as_array) {
        for s in inline.iter().filter_map(Value::as_str) {
            for h in hashed_ngrams(s, ngram_n) {
                sealed_index.insert(h);
            }
            sealed_sources += 1;
        }
    }

    if sealed_index.is_empty() {
        bail!(
            "corpus decontam requires at least one sealed benchmark source (sealed_path / sealed_paths / sealed_texts) with >= {ngram_n} word tokens"
        );
    }

    let candidate_raw = args
        .get("path")
        .or_else(|| args.get("candidate_path"))
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("corpus decontam requires string 'path' (candidate JSONL/dir)"))?;
    let candidate_resolved =
        resolve_workspace_path(ctx.workspace, candidate_raw, ctx.sandbox_mode, false)?;
    let candidate_files = collect_files(&candidate_resolved, &["jsonl", "json", "txt"])?;
    if candidate_files.is_empty() {
        bail!("corpus decontam found no candidate files under '{}'", candidate_resolved.display());
    }

    let mut records_scanned: u64 = 0;
    let mut overlap_records: u64 = 0;
    let mut overlap_ngrams: u64 = 0;
    let mut hits: Vec<Value> = Vec::new();

    for file in &candidate_files {
        let rel = file
            .strip_prefix(ctx.workspace)
            .unwrap_or(file)
            .display()
            .to_string();
        let raw = std::fs::read_to_string(file)
            .with_context(|| format!("reading candidate corpus '{}'", file.display()))?;
        for (line_idx, line) in raw.lines().enumerate() {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            records_scanned += 1;
            let text = serde_json::from_str::<Value>(t)
                .map(|v| extract_text_fields(&v))
                .unwrap_or_else(|_| t.to_string());
            let mut matched_hashes = Vec::new();
            for h in hashed_ngrams(&text, ngram_n) {
                if sealed_index.contains(&h) {
                    overlap_ngrams += 1;
                    if matched_hashes.len() < 4 {
                        matched_hashes.push(h);
                    }
                }
            }
            if !matched_hashes.is_empty() {
                overlap_records += 1;
                if hits.len() < 20 {
                    hits.push(json!({
                        "file": rel,
                        "line": line_idx + 1,
                        "matched_ngram_sha256_prefix": matched_hashes
                            .iter()
                            .map(|h| &h[..16])
                            .collect::<Vec<_>>(),
                    }));
                }
            }
        }
    }

    if overlap_ngrams > 0 {
        bail!(
            "corpus decontam FAILED CLOSED: detected {overlap_ngrams} exact {ngram_n}-gram overlap(s) across {overlap_records} record(s) (first hits: {})",
            serde_json::to_string(&hits).unwrap_or_default()
        );
    }

    Ok(json!({
        "op": "decontam",
        "clean": true,
        "ngram_n": ngram_n,
        "sealed_sources": sealed_sources,
        "sealed_ngram_count": sealed_index.len(),
        "records_scanned": records_scanned,
        "overlap_records": 0,
        "overlap_ngrams": 0,
    }))
}
