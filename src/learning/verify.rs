//! Binary artifact framing & cryptographic identity verifiers for `CompressedDeltaBundle`
//! `.safetensors` files and Engine `.hmem` banks.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use sha2::{Digest, Sha256};

use super::format::{
    EngineHmemHeader, HMEM_FORMAT_VERSION, HMEM_MAGIC, MAX_HMEM_PAYLOAD_BYTES,
};
use super::redact::contains_secret;

/// Compute lowercase hex SHA-256 of raw bytes.
pub fn sha256_bytes(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Validate a 64-character hex SHA-256 string (and reject all-zero placeholder digests).
pub fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64
        && s.bytes().all(|b| b.is_ascii_hexdigit())
        && !s.bytes().all(|b| b == b'0')
}

/// Reject synthetic name-derived placeholder hashes (e.g. `sha256("hanzo:base-model:zen7:v1")`
/// or `sha256("zen7")`). Learned weights MUST bind to real checkpoint & tokenizer file digests.
pub fn is_synthetic_model_digest(digest: &str, model: &str) -> bool {
    let lower = digest.to_ascii_lowercase();
    let synthetic_inputs = [
        format!("hanzo:base-model:{model}:v1"),
        format!("hanzo:tokenizer:{model}:v1"),
        format!("base-model:{model}"),
        format!("tokenizer:{model}"),
        model.to_string(),
        format!("{model}:base"),
        format!("{model}:tokenizer"),
    ];
    synthetic_inputs
        .iter()
        .any(|s| sha256_bytes(s.as_bytes()) == lower)
}

/// Fail-closed check ensuring verified base-model and tokenizer digests are real, distinct
/// 64-hex SHA-256 values and NEVER name-derived placeholders.
pub fn verify_real_identity_digests(
    base_model_sha256: Option<&str>,
    tokenizer_sha256: Option<&str>,
    model: &str,
) -> Result<()> {
    let base = base_model_sha256.ok_or_else(|| {
        anyhow!("missing verified base_model_sha256 — refusing learned-weight compatibility check")
    })?;
    let tok = tokenizer_sha256.ok_or_else(|| {
        anyhow!("missing verified tokenizer_sha256 — refusing learned-weight compatibility check")
    })?;
    if !is_valid_sha256_hex(base) || is_synthetic_model_digest(base, model) {
        bail!("base_model_sha256 `{base}` is invalid or synthetic (model-name derived)");
    }
    if !is_valid_sha256_hex(tok) || is_synthetic_model_digest(tok, model) {
        bail!("tokenizer_sha256 `{tok}` is invalid or synthetic (model-name derived)");
    }
    if base.eq_ignore_ascii_case(tok) {
        bail!("base_model_sha256 and tokenizer_sha256 must be distinct verified file digests");
    }
    Ok(())
}

/// Verify an Engine-compatible `.hmem` binary bank (`HMEM` + u32 version=1 + u64 len + JSON)
/// and optionally confirm its `namespace` and secret hygiene.
pub fn verify_engine_hmem_file(
    path: &Path,
    expected_namespace: Option<&str>,
    enforce_secret_hygiene: bool,
) -> Result<EngineHmemHeader> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    if bytes.len() < 16 {
        bail!(
            "invalid .hmem file (too short: {} bytes): {}",
            bytes.len(),
            path.display()
        );
    }
    if &bytes[..4] != HMEM_MAGIC {
        bail!("invalid .hmem magic header in {}", path.display());
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if version != HMEM_FORMAT_VERSION {
        bail!(
            "unsupported .hmem format version {version} in {} (expected {HMEM_FORMAT_VERSION})",
            path.display()
        );
    }
    let declared_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    if declared_len == 0 || declared_len > MAX_HMEM_PAYLOAD_BYTES {
        bail!(
            "invalid .hmem declared payload length {declared_len} in {}",
            path.display()
        );
    }
    if 16usize.saturating_add(declared_len) > bytes.len() {
        bail!(
            ".hmem declared payload length {declared_len} exceeds file length {} in {}",
            bytes.len(),
            path.display()
        );
    }
    let payload_slice = &bytes[16..16 + declared_len];
    if enforce_secret_hygiene {
        let text = std::str::from_utf8(payload_slice).with_context(|| {
            format!(".hmem payload is not valid UTF-8 JSON in {}", path.display())
        })?;
        if contains_secret(text) {
            bail!(
                "secret pattern detected inside compiled .hmem bank {}",
                path.display()
            );
        }
    }
    let header: EngineHmemHeader = serde_json::from_slice(payload_slice)
        .with_context(|| format!("parsing Engine .hmem JSON payload in {}", path.display()))?;
    if header.bank_id.trim().is_empty() {
        bail!(".hmem bank_id must be non-empty in {}", path.display());
    }
    if header.namespace.trim().is_empty() {
        bail!(".hmem namespace must be non-empty in {}", path.display());
    }
    if let Some(expected_ns) = expected_namespace {
        if header.namespace != expected_ns {
            bail!(
                ".hmem namespace mismatch in {}: expected `{expected_ns}`, got `{}`",
                path.display(),
                header.namespace
            );
        }
    }
    Ok(header)
}

/// Strictly verify a `CompressedDeltaBundle` `.safetensors` file matching
/// `hanzo-quant/src/compressed_delta.rs`:
/// - valid `[u64 LE header_len][JSON header][payload]` framing and tensor byte offsets
/// - every module carries paired `<module>.u.{data,q}` + `<module>.v.{data,q}` 2D factors
///   with matching rank `r > 0` (and `.scale` tensors for quantized `.q` encodings)
/// - if `expected_manifest` is non-empty, confirms exact module set parity with the
///   compiler's `trainable_variable_manifest`
pub fn verify_compressed_delta_safetensors(
    path: &Path,
    expected_manifest: &[String],
) -> Result<Vec<String>> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    if bytes.len() < 8 {
        bail!("safetensors file too short: {}", path.display());
    }
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    if header_len == 0 || 8usize.saturating_add(header_len) > bytes.len() {
        bail!("invalid safetensors header length in {}", path.display());
    }
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + header_len])
        .with_context(|| format!("invalid safetensors JSON header in {}", path.display()))?;
    let obj = header
        .as_object()
        .ok_or_else(|| anyhow!("safetensors header must be a JSON object"))?;

    let data_len = bytes.len() - (8 + header_len);
    let mut tensors: BTreeMap<&str, (String, Vec<usize>)> = BTreeMap::new();
    for (key, val) in obj {
        if key == "__metadata__" {
            continue;
        }
        let offsets = val
            .get("data_offsets")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| anyhow!("tensor `{key}` missing data_offsets"))?;
        if offsets.len() != 2 {
            bail!("tensor `{key}` invalid data_offsets");
        }
        let start = offsets[0].as_u64().unwrap_or(u64::MAX) as usize;
        let end = offsets[1].as_u64().unwrap_or(u64::MAX) as usize;
        if start > end || end > data_len {
            bail!("tensor `{key}` offsets [{start}, {end}] exceed payload length {data_len}");
        }
        let dtype = val
            .get("dtype")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| anyhow!("tensor `{key}` missing dtype"))?
            .to_string();
        let shape: Vec<usize> = val
            .get("shape")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| anyhow!("tensor `{key}` missing shape"))?
            .iter()
            .map(|d| {
                d.as_u64()
                    .map(|n| n as usize)
                    .ok_or_else(|| anyhow!("tensor `{key}` non-integer shape dim"))
            })
            .collect::<Result<Vec<_>>>()?;
        tensors.insert(key.as_str(), (dtype, shape));
    }

    let mut modules: BTreeSet<String> = BTreeSet::new();
    for key in tensors.keys() {
        if let Some(prefix) = key
            .strip_suffix(".u.data")
            .or_else(|| key.strip_suffix(".u.q"))
        {
            modules.insert(prefix.to_string());
        }
    }
    if modules.is_empty() {
        bail!(
            "CompressedDeltaBundle {} contains no `<module>.u.data` or `<module>.u.q` tensors",
            path.display()
        );
    }

    for module in &modules {
        let u_data_key = format!("{module}.u.data");
        let v_data_key = format!("{module}.v.data");
        let u_q_key = format!("{module}.u.q");
        let v_q_key = format!("{module}.v.q");
        let u_scale_key = format!("{module}.u.scale");
        let v_scale_key = format!("{module}.v.scale");

        let (u_shape, v_shape) = if let (Some((_, us)), Some((_, vs))) = (
            tensors.get(u_data_key.as_str()),
            tensors.get(v_data_key.as_str()),
        ) {
            (us, vs)
        } else if let (Some((_, us)), Some((_, vs))) = (
            tensors.get(u_q_key.as_str()),
            tensors.get(v_q_key.as_str()),
        ) {
            if !tensors.contains_key(u_scale_key.as_str())
                || !tensors.contains_key(v_scale_key.as_str())
            {
                bail!("quantized CompressedDeltaBundle module `{module}` missing .u.scale/.v.scale");
            }
            (us, vs)
        } else {
            bail!(
                "CompressedDeltaBundle module `{module}` missing paired U/V factor tensors in {}",
                path.display()
            );
        };

        if u_shape.len() != 2 || v_shape.len() != 2 {
            bail!(
                "CompressedDeltaBundle module `{module}` must have 2D U and V shapes, got U={u_shape:?} V={v_shape:?}"
            );
        }
        let rank_u = u_shape[1];
        let rank_v = v_shape[0];
        if rank_u == 0 || rank_u != rank_v {
            bail!(
                "CompressedDeltaBundle module `{module}` rank mismatch: U={u_shape:?}, V={v_shape:?}"
            );
        }
    }

    let found: Vec<String> = modules
        .into_iter()
        .map(|m| m.strip_suffix(".delta").unwrap_or(&m).to_string())
        .collect();
    if !expected_manifest.is_empty() {
        let expected_set: BTreeSet<&str> = expected_manifest
            .iter()
            .map(|s| s.strip_suffix(".delta").unwrap_or(s.as_str()))
            .collect();
        let found_set: BTreeSet<&str> = found.iter().map(String::as_str).collect();
        if expected_set != found_set {
            bail!(
                "CompressedDeltaBundle trainable_variable_manifest mismatch: manifest={expected_set:?}, safetensors={found_set:?}"
            );
        }
    }
    Ok(found)
}
