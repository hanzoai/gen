//! Pure-Rust Streaming Weight Fingerprint Extractor (`gen satori fingerprint`).
//!
//! Streams `.safetensors` (8-byte LE JSON header + strided BF16/F16/F32 weight
//! slices) and `.gguf` (magic `GGUF` v2/v3 header + metadata + tensor info +
//! strided weight/block slices) directly via `Read + Seek` in bounded O(KB) RAM
//! — zero external crates, zero multi-GB full-file loads.
//! Emits the deterministic `<2 KB` **`hanzo.satori.weight_fingerprint.v1`** JSON
//! directly consumable by WebGL2 `SatoriWitnessExplorer`.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::geometry::CgaMultivector;
use super::lexicon::hex_encode;

pub const WEIGHT_FINGERPRINT_SCHEMA: &str = "hanzo.satori.weight_fingerprint.v1";
const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;
const MAX_SAMPLED_TENSORS: usize = 64;
const SAMPLES_PER_TENSOR: usize = 192;
const MAX_REPORTED_LAYERS: usize = 8;

/// Compact per-layer statistical & conformal telemetry entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerFingerprint {
    pub layer: usize,
    pub tensors: usize,
    pub rms: f64,
    pub kurtosis: f64,
    pub degeneracy: f64,
    pub grade_energy: f64,
}

/// Deterministic `<2 KB` `hanzo.satori.weight_fingerprint.v1` JSON payload
/// consumable by WebGL2 `SatoriWitnessExplorer`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeightFingerprintV1 {
    pub schema: String,
    pub format: String,
    pub source: String,
    #[serde(rename = "modelId")]
    pub model_id: String,
    pub total_layers: usize,
    #[serde(rename = "totalLayers")]
    pub total_layers_compat: usize,
    pub tensor_count: usize,
    pub total_params_est: u64,
    pub sampled_values: usize,
    pub seed_x0: f64,
    pub seed_y0: f64,
    pub base_flow_angle: f64,
    pub julia_mix: f64,
    pub cga_grades: [f64; 6],
    pub degeneracy_score: f64,
    pub residual_norm: f64,
    pub betti: [usize; 2],
    pub witness_gains: [f64; 9],
    pub seed: [f64; 2],
    #[serde(rename = "cgaGrades")]
    pub cga_grades_compat: [f64; 6],
    #[serde(rename = "juliaMix")]
    pub julia_mix_compat: f64,
    pub degeneracy: f64,
    #[serde(rename = "flowAngle")]
    pub flow_angle_compat: f64,
    pub layers: Vec<LayerFingerprint>,
    pub sha256: String,
}

#[derive(Debug, Default, Clone)]
struct RunningStats {
    tensors: usize,
    n: usize,
    sum: f64,
    sum2: f64,
    sum3: f64,
    sum4: f64,
    sum_abs: f64,
    near_zero: usize,
    non_finite: usize,
}

impl RunningStats {
    fn push(&mut self, v: f64) {
        if !v.is_finite() {
            self.non_finite += 1;
            return;
        }
        self.n += 1;
        let a = v.abs();
        if a < 1e-6 {
            self.near_zero += 1;
        }
        let v2 = v * v;
        self.sum += v;
        self.sum2 += v2;
        self.sum3 += v2 * v;
        self.sum4 += v2 * v2;
        self.sum_abs += a;
    }

    fn merge(&mut self, src: &Self) {
        self.n += src.n;
        self.sum += src.sum;
        self.sum2 += src.sum2;
        self.sum3 += src.sum3;
        self.sum4 += src.sum4;
        self.sum_abs += src.sum_abs;
        self.near_zero += src.near_zero;
        self.non_finite += src.non_finite;
    }

    fn mean(&self) -> f64 {
        if self.n == 0 { 0.0 } else { self.sum / self.n as f64 }
    }

    fn rms(&self) -> f64 {
        if self.n == 0 { 0.0 } else { (self.sum2 / self.n as f64).sqrt() }
    }

    fn kurtosis(&self) -> f64 {
        if self.n < 4 {
            return 3.0;
        }
        let m = self.mean();
        let n = self.n as f64;
        let e2 = self.sum2 / n;
        let var = (e2 - m * m).max(0.0);
        if var < 1e-18 {
            return 12.0;
        }
        let (e3, e4) = (self.sum3 / n, self.sum4 / n);
        let mu4 = (e4 - 4.0 * m * e3 + 6.0 * m * m * e2 - 3.0 * m.powi(4)).max(0.0);
        (mu4 / (var * var)).clamp(1.0, 40.0)
    }

    fn zero_frac(&self) -> f64 {
        if self.n == 0 { 1.0 } else { self.near_zero as f64 / self.n as f64 }
    }

    fn l1_l2_ratio(&self) -> f64 {
        let r = self.rms();
        if self.n == 0 || r < 1e-12 {
            0.0
        } else {
            ((self.sum_abs / self.n as f64) / r).clamp(0.0, 1.0)
        }
    }

    fn degeneracy(&self) -> f64 {
        let kurt_pen = ((self.kurtosis() - 3.0).abs() / 20.0).clamp(0.0, 0.55);
        let zero_pen = (self.zero_frac() * 0.45).clamp(0.0, 0.45);
        let nan_pen = if self.non_finite > 0 { 0.35 } else { 0.0 };
        (kurt_pen + zero_pen + nan_pen).clamp(0.0, 1.0)
    }
}

#[inline]
fn round4(v: f64) -> f64 {
    if v.is_finite() { (v * 10_000.0).round() / 10_000.0 } else { 0.0 }
}

/// Convert IEEE 754 BF16 bit pattern to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Convert IEEE 754 F16 (binary16) bit pattern to `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let (mut f, mut e) = (frac, -14i32);
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | ((f & 0x03FF) << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
}

fn infer_layer_index(name: &str) -> Option<usize> {
    let tokens: Vec<&str> = name.split(['.', '_', '/']).collect();
    for (i, &tok) in tokens.iter().enumerate() {
        if matches!(tok, "layers" | "layer" | "blk" | "block" | "blocks" | "h") {
            if let Some(idx) = tokens.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                return Some(idx);
            }
        }
    }
    None
}

fn read_u32_le<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_le<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_string<R: Read>(r: &mut R) -> Result<String> {
    let len = read_u64_le(r)?;
    if len > 1024 * 1024 {
        bail!("GGUF string exceeds 1 MiB safety limit: {len}");
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).context("invalid UTF-8 in GGUF string")
}

fn skip_gguf_value<R: Read + Seek>(r: &mut R, vtype: u32) -> Result<Option<String>> {
    match vtype {
        0 | 1 | 7 => { r.seek(SeekFrom::Current(1))?; Ok(None) }
        2 | 3 => { r.seek(SeekFrom::Current(2))?; Ok(None) }
        4..=6 => Ok(Some(read_u32_le(r)?.to_string())),
        10..=12 => Ok(Some(read_u64_le(r)?.to_string())),
        8 => Ok(Some(read_gguf_string(r)?)),
        9 => {
            let (elem_type, count) = (read_u32_le(r)?, read_u64_le(r)?);
            let fixed_sz: Option<u64> = match elem_type {
                0 | 1 | 7 => Some(1),
                2 | 3 => Some(2),
                4..=6 => Some(4),
                10..=12 => Some(8),
                _ => None,
            };
            if let Some(sz) = fixed_sz {
                let skip = count.checked_mul(sz).ok_or_else(|| anyhow::anyhow!("GGUF array overflow"))?;
                r.seek(SeekFrom::Current(skip as i64))?;
            } else {
                for _ in 0..count {
                    skip_gguf_value(r, elem_type)?;
                }
            }
            Ok(None)
        }
        other => bail!("unsupported GGUF metadata value type {other}"),
    }
}

fn sample_numeric_slice<R: Read + Seek>(
    r: &mut R,
    abs_start: u64,
    byte_len: u64,
    elem_bytes: u64,
    decode_elem: fn(&[u8]) -> f64,
    stats: &mut RunningStats,
) -> Result<()> {
    if elem_bytes == 0 || byte_len < elem_bytes {
        return Ok(());
    }
    let total_elems = byte_len / elem_bytes;
    let take = (total_elems as usize).min(SAMPLES_PER_TENSOR);
    let stride = (total_elems / take as u64).max(1);
    let mut buf = [0u8; 8];
    for i in 0..take {
        r.seek(SeekFrom::Start(abs_start + (i as u64) * stride * elem_bytes))?;
        r.read_exact(&mut buf[..elem_bytes as usize])?;
        stats.push(decode_elem(&buf[..elem_bytes as usize]));
    }
    Ok(())
}

fn decode_bf16(b: &[u8]) -> f64 { bf16_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64 }
fn decode_f16(b: &[u8]) -> f64 { f16_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64 }
fn decode_f32(b: &[u8]) -> f64 { f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64 }
fn decode_f64(b: &[u8]) -> f64 { f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) }
fn decode_i8(b: &[u8]) -> f64 { (b[0] as i8) as f64 / 127.0 }

fn sample_gguf_q8_0<R: Read + Seek>(r: &mut R, abs_start: u64, total_elems: u64, stats: &mut RunningStats) -> Result<()> {
    let n_blocks = total_elems / 32;
    if n_blocks == 0 {
        return Ok(());
    }
    let blocks = (n_blocks as usize).min(6);
    let stride = (n_blocks / blocks as u64).max(1);
    let mut blk = [0u8; 34];
    for b in 0..blocks {
        r.seek(SeekFrom::Start(abs_start + (b as u64) * stride * 34))?;
        if r.read_exact(&mut blk).is_err() {
            break;
        }
        let scale = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
        for &q in &blk[2..] {
            stats.push(scale * (q as i8) as f64);
        }
    }
    Ok(())
}

/// Stream-parse a `.safetensors` reader (`Read + Seek`) and emit `<2 KB` [`WeightFingerprintV1`].
pub fn fingerprint_safetensors_reader<R: Read + Seek>(
    reader: &mut R,
    source_name: &str,
    model_id: &str,
) -> Result<WeightFingerprintV1> {
    reader.seek(SeekFrom::Start(0))?;
    let header_len = read_u64_le(reader)?;
    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        bail!("invalid safetensors header_len: {header_len}");
    }
    let mut hdr_bytes = vec![0u8; header_len as usize];
    reader.read_exact(&mut hdr_bytes)?;
    let hdr_val: serde_json::Value = serde_json::from_slice(&hdr_bytes).context("invalid safetensors JSON")?;
    let obj = hdr_val.as_object().ok_or_else(|| anyhow::anyhow!("safetensors header must be JSON object"))?;

    let data_base = 8u64 + header_len;
    let mut entries: Vec<(String, String, u64, u64)> = Vec::new();
    let mut total_params_est = 0u64;
    for (name, meta) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype = meta.get("dtype").and_then(|v| v.as_str()).unwrap_or("F32").to_string();
        let elems: u64 = meta.get("shape").and_then(|v| v.as_array()).map(|a| {
            a.iter().filter_map(|x| x.as_u64()).fold(1u64, |acc, b| acc.saturating_mul(b))
        }).unwrap_or(0);
        total_params_est = total_params_est.saturating_add(elems);
        let offsets = meta.get("data_offsets").and_then(|v| v.as_array())
            .filter(|a| a.len() == 2)
            .ok_or_else(|| anyhow::anyhow!("tensor '{name}' invalid data_offsets"))?;
        let (start, end) = (offsets[0].as_u64().unwrap_or(0), offsets[1].as_u64().unwrap_or(0));
        entries.push((name.clone(), dtype, start, end.saturating_sub(start)));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let tensor_count = entries.len();
    let step = (tensor_count / MAX_SAMPLED_TENSORS).max(1);
    let mut per_layer: BTreeMap<usize, RunningStats> = BTreeMap::new();
    let mut global = RunningStats::default();
    let mut max_layer = 0usize;

    for (idx, (name, dtype, rel_start, byte_len)) in entries.iter().enumerate() {
        let layer = infer_layer_index(name).unwrap_or(0);
        max_layer = max_layer.max(layer);
        let entry = per_layer.entry(layer).or_default();
        entry.tensors += 1;
        global.tensors += 1;
        if idx % step != 0 || *byte_len == 0 {
            continue;
        }
        let abs = data_base + *rel_start;
        let mut local = RunningStats::default();
        match dtype.as_str() {
            "BF16" => sample_numeric_slice(reader, abs, *byte_len, 2, decode_bf16, &mut local)?,
            "F16" => sample_numeric_slice(reader, abs, *byte_len, 2, decode_f16, &mut local)?,
            "F32" => sample_numeric_slice(reader, abs, *byte_len, 4, decode_f32, &mut local)?,
            "F64" => sample_numeric_slice(reader, abs, *byte_len, 8, decode_f64, &mut local)?,
            _ => sample_numeric_slice(reader, abs, *byte_len, 1, decode_i8, &mut local)?,
        }
        entry.merge(&local);
        global.merge(&local);
    }

    finalize_fingerprint("safetensors", source_name, model_id, max_layer + 1, tensor_count, total_params_est, &global, &per_layer)
}

/// Stream-parse a `.gguf` v2/v3 reader (`Read + Seek`) and emit `<2 KB` [`WeightFingerprintV1`].
pub fn fingerprint_gguf_reader<R: Read + Seek>(
    reader: &mut R,
    source_name: &str,
    model_id_hint: &str,
) -> Result<WeightFingerprintV1> {
    reader.seek(SeekFrom::Start(0))?;
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        bail!("not a GGUF file (bad magic {:?})", magic);
    }
    let version = read_u32_le(reader)?;
    if !(2..=3).contains(&version) {
        bail!("unsupported GGUF version {version} (expected 2 or 3)");
    }
    let tensor_count = read_u64_le(reader)? as usize;
    let kv_count = read_u64_le(reader)?;
    let (mut alignment, mut model_id, mut meta_layers) = (32u64, model_id_hint.to_string(), None);

    for _ in 0..kv_count {
        let key = read_gguf_string(reader)?;
        let vtype = read_u32_le(reader)?;
        let val = skip_gguf_value(reader, vtype)?;
        if key == "general.alignment" {
            if let Some(a) = val.and_then(|s| s.parse::<u64>().ok()) {
                alignment = a.max(1);
            }
        } else if key == "general.name" {
            if let Some(n) = val.filter(|s| !s.trim().is_empty()) {
                model_id = n;
            }
        } else if key.ends_with(".block_count") {
            meta_layers = val.and_then(|s| s.parse::<usize>().ok());
        }
    }

    let mut tensors = Vec::with_capacity(tensor_count.min(4096));
    let mut total_params_est = 0u64;
    for _ in 0..tensor_count {
        let name = read_gguf_string(reader)?;
        let n_dims = read_u32_le(reader)?;
        let mut elems = 1u64;
        for _ in 0..n_dims {
            elems = elems.saturating_mul(read_u64_le(reader)?);
        }
        let ggml_type = read_u32_le(reader)?;
        let rel_offset = read_u64_le(reader)?;
        total_params_est = total_params_est.saturating_add(elems);
        tensors.push((name, elems, ggml_type, rel_offset));
    }

    let data_base = reader.stream_position()?.div_ceil(alignment) * alignment;
    let step = (tensors.len() / MAX_SAMPLED_TENSORS).max(1);
    let mut per_layer: BTreeMap<usize, RunningStats> = BTreeMap::new();
    let mut global = RunningStats::default();
    let mut max_layer = 0usize;

    for (idx, (name, elems, ggml_type, rel_offset)) in tensors.iter().enumerate() {
        let layer = infer_layer_index(name).unwrap_or(0);
        max_layer = max_layer.max(layer);
        let entry = per_layer.entry(layer).or_default();
        entry.tensors += 1;
        global.tensors += 1;
        if idx % step != 0 || *elems == 0 {
            continue;
        }
        let abs = data_base + *rel_offset;
        let mut local = RunningStats::default();
        match *ggml_type {
            0 => sample_numeric_slice(reader, abs, elems * 4, 4, decode_f32, &mut local)?,
            1 => sample_numeric_slice(reader, abs, elems * 2, 2, decode_f16, &mut local)?,
            30 => sample_numeric_slice(reader, abs, elems * 2, 2, decode_bf16, &mut local)?,
            8 => sample_gguf_q8_0(reader, abs, *elems, &mut local)?,
            _ => {
                let _ = sample_numeric_slice(reader, abs, (*elems / 2).max(16), 1, decode_i8, &mut local);
            }
        }
        entry.merge(&local);
        global.merge(&local);
    }

    let total_layers = meta_layers.unwrap_or(max_layer + 1).max(1);
    finalize_fingerprint("gguf", source_name, &model_id, total_layers, tensor_count, total_params_est, &global, &per_layer)
}

#[allow(clippy::too_many_arguments)]
fn finalize_fingerprint(
    format: &str,
    source: &str,
    model_id: &str,
    total_layers: usize,
    tensor_count: usize,
    total_params_est: u64,
    global: &RunningStats,
    per_layer: &BTreeMap<usize, RunningStats>,
) -> Result<WeightFingerprintV1> {
    let (rms, kurt, l1l2, mean, zf) =
        (global.rms(), global.kurtosis(), global.l1_l2_ratio(), global.mean(), global.zero_frac());

    let mut mv = CgaMultivector::embed_point([
        (rms * 4.0).clamp(-2.0, 2.0),
        ((kurt - 3.0) * 0.25).clamp(-2.0, 2.0),
        (l1l2 * 2.0 - 1.0).clamp(-2.0, 2.0),
    ]);
    mv.blades[0] = (1.0 - zf).clamp(0.1, 1.0);
    mv.blades[0b00011] = (rms * l1l2 * 2.5).clamp(0.05, 1.5);
    mv.blades[0b00110] = (mean.abs() * 4.0 + 0.15).clamp(0.05, 1.2);
    mv.blades[0b00111] = ((kurt / 6.0) * 0.6).clamp(0.05, 1.2);
    mv.blades[0b01111] = (zf * 0.8 + 0.12).clamp(0.05, 1.0);
    mv.blades[0b11111] = ((rms + zf) * 0.35 + 0.08).clamp(0.04, 0.9);

    let residual_norm = round4(mv.project_point_with_residual().residual_norm);
    let raw_gn = mv.grade_norms();
    let max_gn = raw_gn.iter().copied().fold(1e-9f64, f64::max);
    let mut cga_grades = [0.0f64; 6];
    for i in 0..6 {
        cga_grades[i] = round4((raw_gn[i] / max_gn).clamp(0.05, 1.0));
    }

    let degeneracy_score = round4((global.degeneracy() + (residual_norm * 0.05).min(0.18)).clamp(0.0, 1.0));
    let seed_x0 = round4((-0.18 + (mean * 0.35) - (degeneracy_score * 0.09)).clamp(-0.34, -0.05));
    let seed_y0 = round4((((l1l2 - 0.78) * 0.45) + (rms - 0.12) * 0.18).clamp(-0.18, 0.18));
    let base_flow_angle = round4(((kurt - 3.0) * 0.19 + mean * 1.4).clamp(-std::f64::consts::PI, std::f64::consts::PI));
    let julia_mix = round4((0.94 - degeneracy_score * 0.16).clamp(0.76, 0.97));

    let keys: Vec<usize> = per_layer.keys().copied().collect();
    let chosen: Vec<usize> = if keys.len() <= MAX_REPORTED_LAYERS {
        keys
    } else {
        (0..MAX_REPORTED_LAYERS)
            .map(|i| keys[(i * (keys.len() - 1)) / (MAX_REPORTED_LAYERS - 1)])
            .collect()
    };
    let layers: Vec<LayerFingerprint> = chosen
        .into_iter()
        .map(|l| {
            let st = &per_layer[&l];
            let (l_rms, l_deg) = (st.rms(), st.degeneracy());
            LayerFingerprint {
                layer: l,
                tensors: st.tensors,
                rms: round4(l_rms),
                kurtosis: round4(st.kurtosis()),
                degeneracy: round4(l_deg),
                grade_energy: round4((l_rms * 3.2 + (1.0 - l_deg) * 0.45).clamp(0.05, 1.0)),
            }
        })
        .collect();

    let v = layers.len().max(1);
    let (mut adj, mut edges) = (vec![Vec::<usize>::new(); v], 0usize);
    for i in 0..v {
        for j in (i + 1)..v {
            if (layers[i].rms - layers[j].rms).abs() < 0.08 && (layers[i].kurtosis - layers[j].kurtosis).abs() < 1.5 {
                adj[i].push(j);
                adj[j].push(i);
                edges += 1;
            }
        }
    }
    let (mut visited, mut beta_0) = (vec![false; v], 0usize);
    for s in 0..v {
        if visited[s] { continue; }
        beta_0 += 1;
        let mut stack = vec![s];
        visited[s] = true;
        while let Some(u) = stack.pop() {
            for &w in &adj[u] {
                if !visited[w] { visited[w] = true; stack.push(w); }
            }
        }
    }
    let beta_1 = edges + beta_0 - v;

    let witness_gains = [
        cga_grades[0], cga_grades[1], cga_grades[2], cga_grades[3], cga_grades[4], cga_grades[5],
        round4((1.0 - degeneracy_score).clamp(0.05, 1.0)),
        round4(l1l2.clamp(0.05, 1.0)),
        round4((1.0 / (1.0 + residual_norm)).clamp(0.05, 1.0)),
    ];

    let mut fp = WeightFingerprintV1 {
        schema: WEIGHT_FINGERPRINT_SCHEMA.into(),
        format: format.into(),
        source: source.into(),
        model_id: model_id.into(),
        total_layers,
        total_layers_compat: total_layers,
        tensor_count,
        total_params_est,
        sampled_values: global.n,
        seed_x0,
        seed_y0,
        base_flow_angle,
        julia_mix,
        cga_grades,
        degeneracy_score,
        residual_norm,
        betti: [beta_0, beta_1],
        witness_gains,
        seed: [seed_x0, seed_y0],
        cga_grades_compat: cga_grades,
        julia_mix_compat: julia_mix,
        degeneracy: degeneracy_score,
        flow_angle_compat: base_flow_angle,
        layers,
        sha256: String::new(),
    };
    fp.sha256 = hex_encode(&Sha256::digest(serde_json::to_vec(&fp)?));
    Ok(fp)
}

/// Inspect a `.safetensors` or `.gguf` file on disk using streaming `Read + Seek`.
pub fn fingerprint_weight_file(path: &Path) -> Result<WeightFingerprintV1> {
    let mut file = File::open(path).with_context(|| format!("failed opening {}", path.display()))?;
    let source = path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| path.display().to_string());
    let model_id = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "custom/model".into());
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic)?;
    file.seek(SeekFrom::Start(0))?;
    if &magic == b"GGUF" {
        fingerprint_gguf_reader(&mut file, &source, &model_id)
    } else {
        fingerprint_safetensors_reader(&mut file, &source, &model_id)
    }
}

/// Verify deterministic `sha256` integrity of a [`WeightFingerprintV1`] payload.
pub fn verify_fingerprint_sha256(fp: &WeightFingerprintV1) -> Result<bool> {
    let mut check = fp.clone();
    check.sha256.clear();
    Ok(hex_encode(&Sha256::digest(serde_json::to_vec(&check)?)) == fp.sha256)
}

/// Generate a reproducible synthetic weight-stream fixture for a named Zen/Hanzo preset.
pub fn fingerprint_model_preset(preset: &str) -> Result<WeightFingerprintV1> {
    let (model_id, n_layers, base_std, zero_rate, outlier_scale) = match preset {
        "zen7-35b-a3b" | "zen7" => ("zenlm/zen7-35b-a3b", 40, 0.042f32, 0.01f32, 1.0f32),
        "zen7-35b-a3b-coder" | "zen7-coder" => ("zenlm/zen7-35b-a3b-coder", 40, 0.048, 0.015, 1.15),
        "zen7-35b-a3b-cyber" | "zen7-cyber" => ("zenlm/zen7-35b-a3b-cyber", 40, 0.052, 0.02, 1.25),
        "zen7-35b-a3b-ple-off" => ("zenlm/zen7-35b-a3b-ple-off", 40, 0.031, 0.48, 6.5),
        "zen6-9b" => ("zenlm/zen6-9b", 36, 0.046, 0.012, 1.05),
        "zen6-9b-ptq1-qat" => ("zenlm/zen6-9b-ptq1-qat", 36, 0.055, 0.31, 1.1),
        "zen8-satori" | "zen8" => ("zenlm/zen8-satori", 48, 0.044, 0.008, 0.95),
        other => bail!("unknown preset '{other}'"),
    };
    let bytes = build_synthetic_safetensors_bytes(n_layers, base_std, zero_rate, outlier_scale, preset)?;
    let mut fp = fingerprint_safetensors_reader(&mut Cursor::new(bytes), &format!("preset:{preset}"), model_id)?;
    fp.format = "synthetic_safetensors_preset".into();
    fp.sha256.clear();
    fp.sha256 = hex_encode(&Sha256::digest(serde_json::to_vec(&fp)?));
    Ok(fp)
}

/// Build a valid in-memory `.safetensors` binary fixture (for presets & tests).
pub fn build_synthetic_safetensors_bytes(
    n_layers: usize,
    base_std: f32,
    zero_rate: f32,
    outlier_scale: f32,
    seed_tag: &str,
) -> Result<Vec<u8>> {
    let (mut header, mut data_buf) = (serde_json::Map::new(), Vec::new());
    let d = Sha256::digest(seed_tag.as_bytes());
    let mut state = u64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]]);
    let mut next_f32 = || -> f32 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((state >> 32) as u32) as f32 / (u32::MAX as f32)) * 2.0 - 1.0
    };
    for l in 0..n_layers {
        let start = data_buf.len();
        for i in 0..64usize {
            let u = next_f32();
            let mut val = if u.abs() < zero_rate { 0.0f32 } else { u * base_std };
            if i == 0 && outlier_scale > 1.5 {
                val *= outlier_scale;
            }
            data_buf.extend_from_slice(&((val.to_bits() >> 16) as u16).to_le_bytes());
        }
        let end = data_buf.len();
        header.insert(
            format!("model.layers.{l}.mlp.down_proj.weight"),
            serde_json::json!({ "dtype": "BF16", "shape": [8, 8], "data_offsets": [start, end] }),
        );
    }
    let hdr_json = serde_json::to_vec(&serde_json::Value::Object(header))?;
    let mut out = Vec::with_capacity(8 + hdr_json.len() + data_buf.len());
    out.extend_from_slice(&(hdr_json.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr_json);
    out.extend_from_slice(&data_buf);
    Ok(out)
}

/// Build a valid in-memory `.gguf` v3 binary fixture (for tests).
pub fn build_synthetic_gguf_bytes(model_name: &str, n_layers: usize) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(n_layers as u64).to_le_bytes());
    out.extend_from_slice(&2u64.to_le_bytes());
    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    push_str(&mut out, "general.name");
    out.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut out, model_name);
    push_str(&mut out, "zen.block_count");
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&(n_layers as u32).to_le_bytes());

    let elems = 32u64;
    for l in 0..n_layers {
        push_str(&mut out, &format!("blk.{l}.ffn_down.weight"));
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&4u64.to_le_bytes());
        out.extend_from_slice(&8u64.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&((l as u64) * elems * 4).to_le_bytes());
    }
    while out.len() % 32 != 0 {
        out.push(0);
    }
    for l in 0..n_layers {
        for i in 0..elems {
            let v = (((l * 31 + i as usize * 17) % 101) as f32 / 50.0 - 1.0) * 0.05;
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_safetensors_and_gguf_fixtures_under_2kb() {
        let st_bytes = build_synthetic_safetensors_bytes(12, 0.045, 0.02, 1.0, "unit-st").unwrap();
        let st_fp = fingerprint_safetensors_reader(&mut Cursor::new(st_bytes), "unit.safetensors", "zenlm/unit-st").unwrap();
        assert_eq!(st_fp.schema, WEIGHT_FINGERPRINT_SCHEMA);
        assert_eq!(st_fp.total_layers, 12);
        assert!(verify_fingerprint_sha256(&st_fp).unwrap());
        assert!(serde_json::to_string(&st_fp).unwrap().len() < 2048);

        let gguf_bytes = build_synthetic_gguf_bytes("zenlm/unit-gguf", 10);
        let gguf_fp = fingerprint_gguf_reader(&mut Cursor::new(gguf_bytes), "unit.gguf", "fallback").unwrap();
        assert_eq!(gguf_fp.schema, WEIGHT_FINGERPRINT_SCHEMA);
        assert_eq!(gguf_fp.model_id, "zenlm/unit-gguf");
        assert_eq!(gguf_fp.total_layers, 10);
        assert!(verify_fingerprint_sha256(&gguf_fp).unwrap());
        assert!(serde_json::to_string(&gguf_fp).unwrap().len() < 2048);
    }
}
