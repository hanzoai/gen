//! Pure-Rust 64-byte-aligned `.safetensors` FP32 reader & writer with fail-closed
//! routed-expert rejection and finite-value verification.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::wsp::math::sha256_hex_bytes;

/// Mandatory byte alignment for header end and tensor payload offsets.
pub const SAFETENSORS_ALIGN: usize = 64;

/// Maximum permitted JSON header length (64 MiB) to guard against malformed inputs.
const MAX_HEADER_BYTES: usize = 64 * 1024 * 1024;

/// Single FP32 tensor stored in row-major order.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorF32 {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl TensorF32 {
    /// Construct a validated FP32 tensor, verifying shape matches data length and
    /// every element is finite.
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Result<Self> {
        let expected = checked_numel(&shape)?;
        if expected != data.len() {
            bail!(
                "tensor shape {:?} expects {} elements, got {}",
                shape,
                expected,
                data.len()
            );
        }
        if let Some((idx, val)) = data.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            bail!("tensor contains non-finite FP32 value {val} at index {idx}");
        }
        Ok(Self { shape, data })
    }

    /// Construct a zero-initialized FP32 tensor with the given shape.
    pub fn zeros(shape: Vec<usize>) -> Result<Self> {
        let n = checked_numel(&shape)?;
        Ok(Self {
            shape,
            data: vec![0.0f32; n],
        })
    }

    pub fn numel(&self) -> usize {
        self.data.len()
    }

    pub fn l2_norm_f64(&self) -> f64 {
        self.data
            .iter()
            .map(|&v| {
                let d = f64::from(v);
                d * d
            })
            .sum::<f64>()
            .sqrt()
    }
}

/// Decoded `.safetensors` file in deterministic `BTreeMap` tensor order.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SafetensorsFile {
    pub metadata: BTreeMap<String, String>,
    pub tensors: BTreeMap<String, TensorF32>,
}

#[derive(Debug, Serialize, Deserialize)]
struct HeaderTensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// Returns `true` if `name` refers to a routed MoE expert tensor that MUST NEVER
/// be mutated by uniform-subspace delta evolution.
///
/// Note: shared expert tensors (e.g. `model.layers.24.mlp.shared_expert.down_proj.weight`
/// or `mlp.shared_experts.*`) are uniform across all tokens and are permitted.
pub fn is_routed_expert_tensor(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if lower.contains("switch_mlp") || lower.contains("routed_expert") {
        return true;
    }
    if lower.contains(".mlp.experts.")
        || lower.starts_with("mlp.experts.")
        || lower.contains(".moe.experts.")
        || lower.contains("block_sparse_moe.experts")
        || lower.contains(".experts.")
        || lower.starts_with("experts.")
    {
        return true;
    }
    false
}

/// Fail-closed check ensuring zero routed-expert tensors appear in `tensors`.
pub fn validate_no_routed_experts<'a, I>(names: I) -> Result<()>
where
    I: IntoIterator<Item = &'a str>,
{
    let offenders: Vec<&str> = names
        .into_iter()
        .filter(|name| is_routed_expert_tensor(name))
        .collect();
    if !offenders.is_empty() {
        bail!(
            "fail-closed: routed-expert tensors are forbidden in uniform-subspace deltas ({} rejected: {})",
            offenders.len(),
            offenders.join(", ")
        );
    }
    Ok(())
}

/// Round `n` up to the next multiple of 64.
#[inline]
pub const fn align_up_64(n: usize) -> usize {
    (n + (SAFETENSORS_ALIGN - 1)) & !(SAFETENSORS_ALIGN - 1)
}

fn checked_numel(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |acc, &dim| {
        acc.checked_mul(dim)
            .ok_or_else(|| anyhow!("tensor shape {:?} overflows usize", shape))
    })
}

/// Convert IEEE-754 binary16 (FP16) bits to `f32` in pure Rust.
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16
        let mut f = frac;
        let mut e: i32 = -14;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        let mant = (f & 0x03ff) << 13;
        let exp32 = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | exp32 | mant);
    }
    if exp == 0x1f {
        // Inf or NaN
        return f32::from_bits(sign | 0x7f80_0000 | (frac << 13));
    }
    let exp32 = (exp + (127 - 15)) << 23;
    let mant = frac << 13;
    f32::from_bits(sign | exp32 | mant)
}

/// Convert bfloat16 bits to `f32` in pure Rust.
#[inline]
fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

impl SafetensorsFile {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert_tensor(&mut self, name: impl Into<String>, tensor: TensorF32) -> Result<()> {
        let name = name.into();
        if is_routed_expert_tensor(&name) {
            bail!("fail-closed: refusing to insert routed-expert tensor '{name}'");
        }
        self.tensors.insert(name, tensor);
        Ok(())
    }

    /// Validate all invariants (zero routed-expert tensors, all finite values, matching shapes).
    pub fn validate(&self) -> Result<()> {
        validate_no_routed_experts(self.tensors.keys().map(String::as_str))?;
        for (name, tensor) in &self.tensors {
            let expected = checked_numel(&tensor.shape)?;
            if expected != tensor.data.len() {
                bail!(
                    "tensor '{name}' shape {:?} expects {} elements, got {}",
                    tensor.shape,
                    expected,
                    tensor.data.len()
                );
            }
            if let Some((idx, val)) = tensor.data.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                bail!("tensor '{name}' contains non-finite value {val} at index {idx}");
            }
        }
        Ok(())
    }

    /// Global L2 norm across all tensors (computed in FP64).
    pub fn total_l2_norm(&self) -> f64 {
        self.tensors
            .values()
            .flat_map(|t| t.data.iter())
            .map(|&v| {
                let d = f64::from(v);
                d * d
            })
            .sum::<f64>()
            .sqrt()
    }

    /// Total scalar parameter count across all tensors.
    pub fn total_params(&self) -> usize {
        self.tensors.values().map(TensorF32::numel).sum()
    }

    /// Serialize into a spec-compliant, 64-byte-aligned FP32 `.safetensors` byte buffer.
    ///
    /// Guarantees:
    /// - `(8 + header_len) % 64 == 0`
    /// - Every tensor's `data_offsets[0] % 64 == 0` (so file offset `8 + header_len + begin` is 64B-aligned)
    /// - Total file byte length `% 64 == 0`
    /// - Zero routed-expert tensors and zero non-finite values (fail-closed)
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        self.validate()?;

        let mut header_map = serde_json::Map::new();
        if !self.metadata.is_empty() {
            let mut meta_obj = serde_json::Map::new();
            for (k, v) in &self.metadata {
                meta_obj.insert(k.clone(), serde_json::Value::String(v.clone()));
            }
            header_map.insert(
                "__metadata__".to_string(),
                serde_json::Value::Object(meta_obj),
            );
        }

        let mut layout: Vec<(&String, &TensorF32, usize, usize)> =
            Vec::with_capacity(self.tensors.len());
        let mut cursor = 0usize;
        for (name, tensor) in &self.tensors {
            let begin = align_up_64(cursor);
            let byte_len = tensor
                .data
                .len()
                .checked_mul(4)
                .ok_or_else(|| anyhow!("tensor '{name}' byte length overflow"))?;
            let end = begin
                .checked_add(byte_len)
                .ok_or_else(|| anyhow!("safetensors data section overflow"))?;
            cursor = align_up_64(end);
            let entry = HeaderTensorEntry {
                dtype: "F32".to_string(),
                shape: tensor.shape.clone(),
                data_offsets: [begin, end],
            };
            header_map.insert(name.clone(), serde_json::to_value(entry)?);
            layout.push((name, tensor, begin, end));
        }

        let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))?;
        let total_prefix = 8usize + header_bytes.len();
        let aligned_prefix = align_up_64(total_prefix);
        let pad = aligned_prefix - total_prefix;
        if pad > 0 {
            header_bytes.resize(header_bytes.len() + pad, b' ');
        }

        let header_len = header_bytes.len() as u64;
        let data_len = align_up_64(cursor);
        let mut out = Vec::with_capacity(8 + header_bytes.len() + data_len);
        out.extend_from_slice(&header_len.to_le_bytes());
        out.extend_from_slice(&header_bytes);

        let data_start = out.len();
        debug_assert_eq!(data_start % SAFETENSORS_ALIGN, 0);
        out.resize(data_start + data_len, 0u8);

        for (_name, tensor, begin, end) in layout {
            debug_assert_eq!(begin % SAFETENSORS_ALIGN, 0);
            let dst = &mut out[data_start + begin..data_start + end];
            let (slots, _) = dst.as_chunks_mut::<4>();
            for (slot, &val) in slots.iter_mut().zip(tensor.data.iter()) {
                *slot = val.to_le_bytes();
            }
        }

        debug_assert_eq!(out.len() % SAFETENSORS_ALIGN, 0);
        Ok(out)
    }

    /// Parse a `.safetensors` byte slice with fail-closed routed-expert & finiteness checks.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let parsed = Self::from_bytes_unchecked_names(bytes)?;
        parsed.validate()?;
        Ok(parsed)
    }

    /// Low-level parser that still checks framing/bounds/finiteness; separated so
    /// tests can construct adversarial fixtures while public callers use [`Self::from_bytes`].
    fn from_bytes_unchecked_names(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 8 {
            bail!(
                "safetensors buffer too short ({} bytes, need at least 8)",
                bytes.len()
            );
        }
        let header_len = u64::from_le_bytes(
            bytes[0..8]
                .try_into()
                .map_err(|_| anyhow!("failed to decode safetensors header length"))?,
        ) as usize;
        if header_len == 0 || header_len > MAX_HEADER_BYTES {
            bail!("invalid safetensors header length: {header_len}");
        }
        let data_start = 8usize
            .checked_add(header_len)
            .ok_or_else(|| anyhow!("safetensors header length overflow"))?;
        if data_start > bytes.len() {
            bail!(
                "safetensors header length {} exceeds file size {}",
                header_len,
                bytes.len()
            );
        }
        let header_str = std::str::from_utf8(&bytes[8..data_start])
            .context("safetensors header is not valid UTF-8")?;
        let header_val: serde_json::Value =
            serde_json::from_str(header_str).context("safetensors header is not valid JSON")?;
        let obj = header_val
            .as_object()
            .ok_or_else(|| anyhow!("safetensors header root must be a JSON object"))?;

        let data_buf = &bytes[data_start..];
        let mut metadata = BTreeMap::new();
        let mut tensors = BTreeMap::new();
        let mut ranges: Vec<(usize, usize, String)> = Vec::new();

        for (key, val) in obj {
            if key == "__metadata__" {
                if let Some(m) = val.as_object() {
                    for (mk, mv) in m {
                        if let Some(s) = mv.as_str() {
                            metadata.insert(mk.clone(), s.to_string());
                        }
                    }
                }
                continue;
            }
            let entry: HeaderTensorEntry = serde_json::from_value(val.clone())
                .with_context(|| format!("invalid safetensors entry for tensor '{key}'"))?;
            let [begin, end] = entry.data_offsets;
            if begin > end || end > data_buf.len() {
                bail!(
                    "tensor '{key}' has out-of-bounds offsets [{begin}, {end}] (data_len={})",
                    data_buf.len()
                );
            }
            let numel = checked_numel(&entry.shape)?;
            let slice = &data_buf[begin..end];
            let data = decode_tensor_f32(key, &entry.dtype, numel, slice)?;
            let tensor = TensorF32::new(entry.shape, data)
                .with_context(|| format!("invalid tensor '{key}'"))?;
            ranges.push((begin, end, key.clone()));
            tensors.insert(key.clone(), tensor);
        }

        // Verify no overlapping non-empty tensor payloads.
        ranges.sort_by_key(|(b, e, _)| (*b, *e));
        for pair in ranges.windows(2) {
            if pair[0].1 > pair[1].0 {
                bail!(
                    "overlapping safetensors data offsets between '{}' and '{}'",
                    pair[0].2,
                    pair[1].2
                );
            }
        }

        Ok(Self { metadata, tensors })
    }

    /// Read and validate a `.safetensors` file from disk, returning `(file, file_sha256)`.
    pub fn read_file(path: &Path) -> Result<(Self, String)> {
        let bytes = fs::read(path)
            .with_context(|| format!("failed to read safetensors file '{}'", path.display()))?;
        let digest = sha256_hex_bytes(&bytes);
        let st = Self::from_bytes(&bytes)
            .with_context(|| format!("failed to parse safetensors file '{}'", path.display()))?;
        Ok((st, digest))
    }

    /// Atomically write this `.safetensors` file with 64-byte alignment and return its SHA-256 hex digest.
    pub fn write_file_atomic(&self, path: &Path) -> Result<String> {
        let bytes = self.to_bytes()?;
        let digest = sha256_hex_bytes(&bytes);
        write_bytes_atomic(path, &bytes)?;
        Ok(digest)
    }
}

fn decode_tensor_f32(name: &str, dtype: &str, numel: usize, slice: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        "F32" => {
            let expected = numel.checked_mul(4).ok_or_else(|| anyhow!("byte len overflow"))?;
            if slice.len() != expected {
                bail!(
                    "tensor '{name}' (F32) byte length mismatch: expected {expected}, got {}",
                    slice.len()
                );
            }
            let mut out = Vec::with_capacity(numel);
            for &chunk in slice.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(chunk));
            }
            Ok(out)
        }
        "F16" => {
            let expected = numel.checked_mul(2).ok_or_else(|| anyhow!("byte len overflow"))?;
            if slice.len() != expected {
                bail!(
                    "tensor '{name}' (F16) byte length mismatch: expected {expected}, got {}",
                    slice.len()
                );
            }
            let mut out = Vec::with_capacity(numel);
            for &chunk in slice.as_chunks::<2>().0 {
                out.push(f16_bits_to_f32(u16::from_le_bytes(chunk)));
            }
            Ok(out)
        }
        "BF16" => {
            let expected = numel.checked_mul(2).ok_or_else(|| anyhow!("byte len overflow"))?;
            if slice.len() != expected {
                bail!(
                    "tensor '{name}' (BF16) byte length mismatch: expected {expected}, got {}",
                    slice.len()
                );
            }
            let mut out = Vec::with_capacity(numel);
            for &chunk in slice.as_chunks::<2>().0 {
                out.push(bf16_bits_to_f32(u16::from_le_bytes(chunk)));
            }
            Ok(out)
        }
        "F64" => {
            let expected = numel.checked_mul(8).ok_or_else(|| anyhow!("byte len overflow"))?;
            if slice.len() != expected {
                bail!(
                    "tensor '{name}' (F64) byte length mismatch: expected {expected}, got {}",
                    slice.len()
                );
            }
            let mut out = Vec::with_capacity(numel);
            for &chunk in slice.as_chunks::<8>().0 {
                let v = f64::from_le_bytes(chunk);
                out.push(v as f32);
            }
            Ok(out)
        }
        other => bail!("unsupported safetensors dtype '{other}' on tensor '{name}'"),
    }
}

/// Verify that a raw `.safetensors` byte buffer obeys 64-byte alignment on header end,
/// every tensor payload start offset, and total buffer length.
pub fn verify_64b_alignment(bytes: &[u8]) -> Result<bool> {
    if bytes.len() < 8 || !bytes.len().is_multiple_of(SAFETENSORS_ALIGN) {
        return Ok(false);
    }
    let header_len = u64::from_le_bytes(
        bytes[0..8]
            .try_into()
            .map_err(|_| anyhow!("header length decode failed"))?,
    ) as usize;
    let data_start = 8usize + header_len;
    if data_start > bytes.len() || !data_start.is_multiple_of(SAFETENSORS_ALIGN) {
        return Ok(false);
    }
    let header_str = std::str::from_utf8(&bytes[8..data_start])?;
    let header_val: serde_json::Value = serde_json::from_str(header_str)?;
    let obj = header_val
        .as_object()
        .ok_or_else(|| anyhow!("header root must be object"))?;
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        let entry: HeaderTensorEntry = serde_json::from_value(v.clone())?;
        if !entry.data_offsets[0].is_multiple_of(SAFETENSORS_ALIGN) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Atomically write bytes to `path` via a sibling temporary file + rename.
pub fn write_bytes_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create directory '{}'", parent.display()))?;
        }
    }
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| anyhow!("invalid output file path '{}'", path.display()))?;
    let pid = std::process::id();
    let hash_prefix = &sha256_hex_bytes(bytes)[..12];
    let tmp_name = format!(".{file_name}.tmp.{pid}.{hash_prefix}");
    let tmp_path = path.with_file_name(tmp_name);
    fs::write(&tmp_path, bytes)
        .with_context(|| format!("failed to write temp file '{}'", tmp_path.display()))?;
    fs::rename(&tmp_path, path).with_context(|| {
        let _ = fs::remove_file(&tmp_path);
        format!(
            "failed to atomically rename '{}' -> '{}'",
            tmp_path.display(),
            path.display()
        )
    })?;
    Ok(())
}
