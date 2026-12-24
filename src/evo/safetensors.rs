//! Pure-Rust 64-byte-aligned `.safetensors` FP32 reader & writer with fail-closed
//! routed-expert rejection and finite-value verification.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::wsp::math::hex_encode;

/// Mandatory byte alignment for header end and tensor payload offsets.
pub const SAFETENSORS_ALIGN: usize = 64;

/// Maximum permitted JSON header length (64 MiB) to guard against malformed inputs.
const MAX_HEADER_BYTES: usize = 64 * 1024 * 1024;

/// Minimum total payload bytes before spawning worker threads for encode/decode/norm.
const PARALLEL_BYTE_THRESHOLD: usize = 262_144;

/// Process-local monotonic counter for unique atomic temporary filenames (zero extra hashing).
static TMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Compute bounded worker count from OS parallelism (pure `std`, zero env vars).
#[inline]
pub(crate) fn worker_threads(work_items: usize) -> usize {
    if work_items <= 1 {
        return 1;
    }
    let avail = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    avail.min(work_items).max(1)
}

/// Hardware-accelerated SHA-256 digest (32 raw bytes) using existing `ring` dependency.
#[inline]
pub(crate) fn sha256_bytes_32(bytes: &[u8]) -> [u8; 32] {
    let digest = ring::digest::digest(&ring::digest::SHA256, bytes);
    let mut out = [0u8; 32];
    out.copy_from_slice(digest.as_ref());
    out
}

/// Hardware-accelerated SHA-256 hex digest (64 lowercase ASCII hex chars).
#[inline]
pub(crate) fn fast_sha256_hex(bytes: &[u8]) -> String {
    hex_encode(&sha256_bytes_32(bytes))
}

/// 8-way unrolled FP64 sum of squares over an FP32 slice.
#[inline]
pub(crate) fn sum_sq_f32(data: &[f32]) -> f64 {
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let mut s4 = 0.0f64;
    let mut s5 = 0.0f64;
    let mut s6 = 0.0f64;
    let mut s7 = 0.0f64;
    let (chunks, rem) = data.as_chunks::<8>();
    for c in chunks {
        let x0 = f64::from(c[0]);
        s0 += x0 * x0;
        let x1 = f64::from(c[1]);
        s1 += x1 * x1;
        let x2 = f64::from(c[2]);
        s2 += x2 * x2;
        let x3 = f64::from(c[3]);
        s3 += x3 * x3;
        let x4 = f64::from(c[4]);
        s4 += x4 * x4;
        let x5 = f64::from(c[5]);
        s5 += x5 * x5;
        let x6 = f64::from(c[6]);
        s6 += x6 * x6;
        let x7 = f64::from(c[7]);
        s7 += x7 * x7;
    }
    let mut tail = 0.0f64;
    for &v in rem {
        let x = f64::from(v);
        tail += x * x;
    }
    ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) + tail
}

/// 8-way unrolled IEEE-754 finiteness scan (safe, auto-vectorized bitmask check).
#[inline]
pub(crate) fn find_non_finite_f32(data: &[f32]) -> Option<(usize, f32)> {
    const EXP_MASK: u32 = 0x7f80_0000;
    let (chunks, rem) = data.as_chunks::<8>();
    for (ci, c) in chunks.iter().enumerate() {
        let bad = ((c[0].to_bits() & EXP_MASK) == EXP_MASK)
            | ((c[1].to_bits() & EXP_MASK) == EXP_MASK)
            | ((c[2].to_bits() & EXP_MASK) == EXP_MASK)
            | ((c[3].to_bits() & EXP_MASK) == EXP_MASK)
            | ((c[4].to_bits() & EXP_MASK) == EXP_MASK)
            | ((c[5].to_bits() & EXP_MASK) == EXP_MASK)
            | ((c[6].to_bits() & EXP_MASK) == EXP_MASK)
            | ((c[7].to_bits() & EXP_MASK) == EXP_MASK);
        if bad {
            for (j, &v) in c.iter().enumerate() {
                if !v.is_finite() {
                    return Some((ci * 8 + j, v));
                }
            }
        }
    }
    let base = chunks.len() * 8;
    for (j, &v) in rem.iter().enumerate() {
        if !v.is_finite() {
            return Some((base + j, v));
        }
    }
    None
}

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
        if let Some((idx, val)) = find_non_finite_f32(&data) {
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
        sum_sq_f32(&self.data).sqrt()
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
        let items: Vec<(&String, &TensorF32)> = self.tensors.iter().collect();
        let total_bytes: usize = items.iter().map(|(_, t)| t.data.len().saturating_mul(4)).sum();
        let threads = if total_bytes >= PARALLEL_BYTE_THRESHOLD {
            worker_threads(items.len())
        } else {
            1
        };
        if threads <= 1 {
            for (name, tensor) in items {
                validate_single_tensor(name, tensor)?;
            }
            return Ok(());
        }
        let chunk_size = items.len().div_ceil(threads);
        let results: Vec<Result<()>> = std::thread::scope(|s| {
            let handles: Vec<_> = items
                .chunks(chunk_size)
                .map(|chunk| {
                    s.spawn(move || {
                        for &(name, tensor) in chunk {
                            validate_single_tensor(name, tensor)?;
                        }
                        Ok(())
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("validate worker panicked"))
                .collect()
        });
        for r in results {
            r?;
        }
        Ok(())
    }

    /// Global L2 norm across all tensors (computed in FP64 with 8-way unrolled parallel workers).
    pub fn total_l2_norm(&self) -> f64 {
        let tensors: Vec<&TensorF32> = self.tensors.values().collect();
        if tensors.is_empty() {
            return 0.0;
        }
        let total_elems: usize = tensors.iter().map(|t| t.data.len()).sum();
        let threads = if total_elems >= 65_536 {
            worker_threads(tensors.len())
        } else {
            1
        };
        if threads <= 1 {
            let mut sum = 0.0f64;
            for t in tensors {
                sum += sum_sq_f32(&t.data);
            }
            return sum.sqrt();
        }
        let chunk_size = tensors.len().div_ceil(threads);
        let partials: Vec<f64> = std::thread::scope(|s| {
            let handles: Vec<_> = tensors
                .chunks(chunk_size)
                .map(|chunk| {
                    s.spawn(move || {
                        let mut acc = 0.0f64;
                        for t in chunk {
                            acc += sum_sq_f32(&t.data);
                        }
                        acc
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("l2_norm worker panicked"))
                .collect()
        });
        partials.into_iter().sum::<f64>().sqrt()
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
        validate_no_routed_experts(self.tensors.keys().map(String::as_str))?;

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

        type TensorLayoutEntry<'a> = (&'a str, &'a TensorF32, usize, usize);
        let mut layout: Vec<TensorLayoutEntry<'_>> =
            Vec::with_capacity(self.tensors.len());
        let mut cursor = 0usize;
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
            layout.push((name.as_str(), tensor, begin, end));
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
        let data_start = 8 + header_bytes.len();
        debug_assert_eq!(data_start % SAFETENSORS_ALIGN, 0);

        // `vec![0u8; n]` uses `alloc_zeroed` (`calloc` / lazy zero pages), avoiding a
        // single-threaded full-buffer memset before parallel workers populate payloads.
        let mut out = vec![0u8; data_start + data_len];
        out[0..8].copy_from_slice(&header_len.to_le_bytes());
        out[8..data_start].copy_from_slice(&header_bytes);

        let data_section = &mut out[data_start..];
        let threads = if data_len >= PARALLEL_BYTE_THRESHOLD {
            worker_threads(layout.len())
        } else {
            1
        };

        if threads <= 1 {
            for (name, tensor, begin, end) in layout {
                debug_assert_eq!(begin % SAFETENSORS_ALIGN, 0);
                encode_and_validate_tensor_le(name, tensor, &mut data_section[begin..end])?;
            }
        } else {
            // Partition `data_section` into disjoint mutable chunks grouped by tensor batches.
            let chunk_size = layout.len().div_ceil(threads);
            let mut work_groups: Vec<(&[TensorLayoutEntry<'_>], usize, &mut [u8])> =
                Vec::with_capacity(threads);
            let mut rest = data_section;
            let mut base_offset = 0usize;
            for group in layout.chunks(chunk_size) {
                let group_end = group.last().map_or(base_offset, |(_, _, _, end)| *end);
                let take = group_end - base_offset;
                let (head, tail) = rest.split_at_mut(take);
                work_groups.push((group, base_offset, head));
                rest = tail;
                base_offset = group_end;
            }

            let results: Vec<Result<()>> = std::thread::scope(|s| {
                let handles: Vec<_> = work_groups
                    .into_iter()
                    .map(|(group, base, slice)| {
                        s.spawn(move || {
                            for &(name, tensor, begin, end) in group {
                                debug_assert_eq!(begin % SAFETENSORS_ALIGN, 0);
                                let rel_b = begin - base;
                                let rel_e = end - base;
                                encode_and_validate_tensor_le(
                                    name,
                                    tensor,
                                    &mut slice[rel_b..rel_e],
                                )?;
                            }
                            Ok(())
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("to_bytes worker panicked"))
                    .collect()
            });
            for r in results {
                r?;
            }
        }

        debug_assert_eq!(out.len() % SAFETENSORS_ALIGN, 0);
        Ok(out)
    }

    /// Parse a `.safetensors` byte slice with fail-closed routed-expert & finiteness checks.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_bytes_with_threads(bytes, None)
    }

    /// Parse a `.safetensors` byte slice with an optional cap on internal decode worker threads.
    pub(crate) fn from_bytes_with_threads(
        bytes: &[u8],
        max_threads: Option<usize>,
    ) -> Result<Self> {
        let parsed = Self::from_bytes_unchecked_names(bytes, max_threads)?;
        // Framing, shape, overlap, and finiteness were already verified during decode;
        // enforce fail-closed routed-expert check in identical error order.
        validate_no_routed_experts(parsed.tensors.keys().map(String::as_str))?;
        Ok(parsed)
    }

    /// Low-level parser that still checks framing/bounds/finiteness; separated so
    /// tests can construct adversarial fixtures while public callers use [`Self::from_bytes`].
    fn from_bytes_unchecked_names(bytes: &[u8], max_threads: Option<usize>) -> Result<Self> {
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
        let mut specs: Vec<(String, HeaderTensorEntry, usize)> = Vec::with_capacity(obj.len());
        let mut ranges: Vec<(usize, usize, String)> = Vec::with_capacity(obj.len());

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
            ranges.push((begin, end, key.clone()));
            specs.push((key.clone(), entry, numel));
        }

        // Verify no overlapping non-empty tensor payloads before decoding.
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

        let mut threads = if data_buf.len() >= PARALLEL_BYTE_THRESHOLD {
            worker_threads(specs.len())
        } else {
            1
        };
        if let Some(cap) = max_threads {
            threads = threads.min(cap.max(1));
        }

        let mut tensors = BTreeMap::new();
        if threads <= 1 {
            for (key, entry, numel) in specs {
                let [begin, end] = entry.data_offsets;
                let data = decode_tensor_f32(&key, &entry.dtype, numel, &data_buf[begin..end])?;
                let tensor = TensorF32::new(entry.shape, data)
                    .with_context(|| format!("invalid tensor '{key}'"))?;
                tensors.insert(key, tensor);
            }
        } else {
            let chunk_size = specs.len().div_ceil(threads);
            let decoded_chunks: Vec<Result<Vec<(String, TensorF32)>>> = std::thread::scope(|s| {
                let handles: Vec<_> = specs
                    .chunks(chunk_size)
                    .map(|chunk| {
                        s.spawn(move || {
                            let mut local = Vec::with_capacity(chunk.len());
                            for (key, entry, numel) in chunk {
                                let [begin, end] = entry.data_offsets;
                                let data = decode_tensor_f32(
                                    key,
                                    &entry.dtype,
                                    *numel,
                                    &data_buf[begin..end],
                                )?;
                                let tensor = TensorF32::new(entry.shape.clone(), data)
                                    .with_context(|| format!("invalid tensor '{key}'"))?;
                                local.push((key.clone(), tensor));
                            }
                            Ok(local)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("from_bytes decode worker panicked"))
                    .collect()
            });
            for chunk_res in decoded_chunks {
                for (key, tensor) in chunk_res? {
                    tensors.insert(key, tensor);
                }
            }
        }

        Ok(Self { metadata, tensors })
    }

    /// Read and validate a `.safetensors` file from disk, returning `(file, file_sha256)`.
    /// Overlaps hardware SHA-256 hashing with parallel tensor decoding.
    pub fn read_file(path: &Path) -> Result<(Self, String)> {
        Self::read_file_with_threads(path, None)
    }

    /// Read and validate a `.safetensors` file with an optional cap on internal decode threads
    /// (used when callers already load many files concurrently to avoid oversubscription).
    pub(crate) fn read_file_with_threads(
        path: &Path,
        max_decode_threads: Option<usize>,
    ) -> Result<(Self, String)> {
        let bytes = fs::read(path)
            .with_context(|| format!("failed to read safetensors file '{}'", path.display()))?;
        if bytes.len() >= PARALLEL_BYTE_THRESHOLD {
            let (st_res, digest) = std::thread::scope(|s| {
                let hash_handle = s.spawn(|| fast_sha256_hex(&bytes));
                let st_res = Self::from_bytes_with_threads(&bytes, max_decode_threads);
                let digest = hash_handle.join().expect("read_file sha256 worker panicked");
                (st_res, digest)
            });
            let st = st_res
                .with_context(|| format!("failed to parse safetensors file '{}'", path.display()))?;
            Ok((st, digest))
        } else {
            let digest = fast_sha256_hex(&bytes);
            let st = Self::from_bytes_with_threads(&bytes, max_decode_threads)
                .with_context(|| format!("failed to parse safetensors file '{}'", path.display()))?;
            Ok((st, digest))
        }
    }

    /// Atomically write this `.safetensors` file with 64-byte alignment and return its SHA-256 hex digest.
    /// Overlaps hardware SHA-256 hashing with temporary file write before atomic rename.
    pub fn write_file_atomic(&self, path: &Path) -> Result<String> {
        let bytes = self.to_bytes()?;
        if bytes.len() >= PARALLEL_BYTE_THRESHOLD {
            let tmp_path = prepare_atomic_tmp_path(path)?;
            let (write_res, digest) = std::thread::scope(|s| {
                let hash_handle = s.spawn(|| fast_sha256_hex(&bytes));
                let write_res = fs::write(&tmp_path, &bytes).with_context(|| {
                    format!("failed to write temp file '{}'", tmp_path.display())
                });
                let digest = hash_handle
                    .join()
                    .expect("write_file_atomic sha256 worker panicked");
                (write_res, digest)
            });
            if let Err(e) = write_res {
                let _ = fs::remove_file(&tmp_path);
                return Err(e);
            }
            fs::rename(&tmp_path, path).with_context(|| {
                let _ = fs::remove_file(&tmp_path);
                format!(
                    "failed to atomically rename '{}' -> '{}'",
                    tmp_path.display(),
                    path.display()
                )
            })?;
            Ok(digest)
        } else {
            let digest = fast_sha256_hex(&bytes);
            write_bytes_atomic(path, &bytes)?;
            Ok(digest)
        }
    }
}

fn validate_single_tensor(name: &str, tensor: &TensorF32) -> Result<()> {
    let expected = checked_numel(&tensor.shape)?;
    if expected != tensor.data.len() {
        bail!(
            "tensor '{name}' shape {:?} expects {} elements, got {}",
            tensor.shape,
            expected,
            tensor.data.len()
        );
    }
    if let Some((idx, val)) = find_non_finite_f32(&tensor.data) {
        bail!("tensor '{name}' contains non-finite value {val} at index {idx}");
    }
    Ok(())
}

#[inline]
fn encode_and_validate_tensor_le(name: &str, tensor: &TensorF32, dst: &mut [u8]) -> Result<()> {
    if let Some((idx, val)) = find_non_finite_f32(&tensor.data) {
        bail!("tensor '{name}' contains non-finite value {val} at index {idx}");
    }
    let (slots, _) = dst.as_chunks_mut::<4>();
    for (slot, &val) in slots.iter_mut().zip(tensor.data.iter()) {
        *slot = val.to_le_bytes();
    }
    Ok(())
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
            let (chunks, _) = slice.as_chunks::<4>();
            let out: Vec<f32> = chunks.iter().map(|&c| f32::from_le_bytes(c)).collect();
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
            let (chunks, _) = slice.as_chunks::<2>();
            let out: Vec<f32> = chunks
                .iter()
                .map(|&c| f16_bits_to_f32(u16::from_le_bytes(c)))
                .collect();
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
            let (chunks, _) = slice.as_chunks::<2>();
            let out: Vec<f32> = chunks
                .iter()
                .map(|&c| bf16_bits_to_f32(u16::from_le_bytes(c)))
                .collect();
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
            let (chunks, _) = slice.as_chunks::<8>();
            let out: Vec<f32> = chunks
                .iter()
                .map(|&c| f64::from_le_bytes(c) as f32)
                .collect();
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

fn prepare_atomic_tmp_path(path: &Path) -> Result<std::path::PathBuf> {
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
    let seq = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(".{file_name}.tmp.{pid}.{seq}");
    Ok(path.with_file_name(tmp_name))
}

/// Atomically write bytes to `path` via a sibling temporary file + rename.
pub fn write_bytes_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp_path = prepare_atomic_tmp_path(path)?;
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
