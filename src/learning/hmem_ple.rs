//! Quantized sparse row deltas (`F32`/`Int8`/`Int4`) and Zen 7 PLE n-gram hashing
//! matching `hanzo-engine/src/memory/mod.rs` and `hanzo-engine/src/models/ngram.rs`.

use std::fmt;
use std::str::FromStr;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

const FNV1A_64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Storage precision for sparse N-gram row deltas `ΔE_j(k)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum RowQuant {
    F32,
    #[default]
    Int8,
    Int4,
}

impl RowQuant {
    #[inline]
    pub const fn expected_payload_len(self, width: usize) -> usize {
        match self {
            Self::F32 => width.saturating_mul(4),
            Self::Int8 => width,
            Self::Int4 => width.div_ceil(2),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::Int8 => "Int8",
            Self::Int4 => "Int4",
        }
    }

    pub(crate) const fn tag(self) -> u8 {
        match self {
            Self::F32 => 0,
            Self::Int8 => 1,
            Self::Int4 => 2,
        }
    }
}

impl fmt::Display for RowQuant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for RowQuant {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" | "float32" => Ok(Self::F32),
            "int8" | "i8" | "q8" => Ok(Self::Int8),
            "int4" | "i4" | "q4" => Ok(Self::Int4),
            other => bail!("unsupported RowQuant `{other}`; expected `f32`, `int8`, or `int4`"),
        }
    }
}

/// One quantized sparse row delta `ΔE_j(k)` of width `head_width`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuantizedDeltaRow {
    pub quant: RowQuant,
    pub width: usize,
    pub scale: f32,
    pub payload: Vec<u8>,
}

impl QuantizedDeltaRow {
    pub fn encode(vals: &[f32], quant: RowQuant) -> Self {
        let width = vals.len();
        match quant {
            RowQuant::F32 => {
                let mut payload = Vec::with_capacity(width * 4);
                for &v in vals {
                    payload.extend_from_slice(&v.to_le_bytes());
                }
                Self {
                    quant,
                    width,
                    scale: 1.0,
                    payload,
                }
            }
            RowQuant::Int8 => {
                let max_abs = vals.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
                let scale = if max_abs > 1e-12 {
                    max_abs / 127.0
                } else {
                    1.0
                };
                let payload = vals
                    .iter()
                    .map(|&v| (v / scale).round().clamp(-127.0, 127.0) as i8 as u8)
                    .collect();
                Self {
                    quant,
                    width,
                    scale,
                    payload,
                }
            }
            RowQuant::Int4 => {
                let max_abs = vals.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
                let scale = if max_abs > 1e-12 { max_abs / 7.0 } else { 1.0 };
                let mut payload = vec![0u8; width.div_ceil(2)];
                for (i, &v) in vals.iter().enumerate() {
                    let q = ((v / scale).round().clamp(-7.0, 7.0) as i8 + 8) as u8;
                    if i % 2 == 0 {
                        payload[i / 2] |= q & 0x0F;
                    } else {
                        payload[i / 2] |= (q & 0x0F) << 4;
                    }
                }
                Self {
                    quant,
                    width,
                    scale,
                    payload,
                }
            }
        }
    }

    pub fn validate(&self, expected_width: usize) -> Result<()> {
        anyhow::ensure!(
            self.width == expected_width,
            "QuantizedDeltaRow width {} != bank head_width {expected_width}",
            self.width
        );
        anyhow::ensure!(
            self.scale.is_finite(),
            "QuantizedDeltaRow has non-finite scale {}",
            self.scale
        );
        let expected_bytes = self.quant.expected_payload_len(self.width);
        anyhow::ensure!(
            self.payload.len() == expected_bytes,
            "QuantizedDeltaRow {:?} payload len {} != expected {expected_bytes}",
            self.quant,
            self.payload.len()
        );
        if self.quant == RowQuant::F32 {
            for &c in self.payload.as_chunks::<4>().0 {
                if !f32::from_le_bytes(c).is_finite() {
                    bail!("QuantizedDeltaRow F32 payload contains non-finite value");
                }
            }
        }
        Ok(())
    }

    pub fn accumulate_into(&self, dst: &mut [f32], gain: f32) {
        if gain == 0.0 {
            return;
        }
        let n = self.width.min(dst.len());
        match self.quant {
            RowQuant::F32 => {
                for (i, slot) in dst.iter_mut().enumerate().take(n) {
                    let off = i * 4;
                    let v = f32::from_le_bytes([
                        self.payload[off],
                        self.payload[off + 1],
                        self.payload[off + 2],
                        self.payload[off + 3],
                    ]);
                    *slot += gain * v;
                }
            }
            RowQuant::Int8 => {
                let gs = gain * self.scale;
                for (i, slot) in dst.iter_mut().enumerate().take(n) {
                    *slot += gs * (self.payload[i] as i8 as f32);
                }
            }
            RowQuant::Int4 => {
                let gs = gain * self.scale;
                for (i, slot) in dst.iter_mut().enumerate().take(n) {
                    let byte = self.payload[i / 2];
                    let nib = if i % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                    *slot += gs * ((nib as i32 - 8) as f32);
                }
            }
        }
    }

    pub fn decode(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.width];
        self.accumulate_into(&mut out, 1.0);
        out
    }
}

/// Exact Zen 7 PLE n-gram hash table configuration (`ple.*` GGUF metadata).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PleHashConfig {
    pub eos_token_id: u32,
    pub heads_per_ngram: usize,
    pub layer_multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
}

impl PleHashConfig {
    pub fn zen7_default() -> Self {
        const VOCAB: u64 = 248_320;
        const SEED: u64 = 42;
        const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
        const M1: u64 = 0xBF58_476D_1CE4_E5B9;
        const M2: u64 = 0x94D0_49BB_1331_11EB;
        let splitmix64 = |mut v: u64| -> u64 {
            v = v.wrapping_add(GAMMA);
            v = (v ^ (v >> 30)).wrapping_mul(M1);
            v = (v ^ (v >> 27)).wrapping_mul(M2);
            v ^ (v >> 31)
        };
        let half = (((1u64 << 63) - 1) / VOCAB / 2).max(1);
        let layer_multipliers = (0..3)
            .map(|i| {
                2 * (splitmix64(SEED.wrapping_add(GAMMA.wrapping_mul((i + 1) as u64))) % half) + 1
            })
            .collect();
        let head_vocab_sizes = vec![
            131_071, 131_101, 131_111, 131_113, 131_129, 131_143, 131_149, 131_171, 262_139,
            262_147, 262_151, 262_153, 262_187, 262_193, 262_217, 262_231,
        ];
        let mut head_offsets = Vec::with_capacity(head_vocab_sizes.len());
        let mut acc = 0u64;
        for &sz in &head_vocab_sizes {
            head_offsets.push(acc);
            acc += sz;
        }
        Self {
            eos_token_id: 248_044,
            heads_per_ngram: 8,
            layer_multipliers,
            head_offsets,
            head_vocab_sizes,
        }
    }

    pub fn validate(&self) -> Result<()> {
        let order = self.layer_multipliers.len();
        let expected_heads = order.saturating_sub(1).saturating_mul(self.heads_per_ngram);
        let end = self
            .head_offsets
            .iter()
            .zip(&self.head_vocab_sizes)
            .try_fold(0u64, |at, (&o, &s)| (o == at && s > 0).then_some(at + s));
        anyhow::ensure!(
            order >= 2
                && self.heads_per_ngram > 0
                && self.head_vocab_sizes.len() == expected_heads
                && self.head_offsets.len() == expected_heads
                && end.is_some_and(|e| e <= u64::from(u32::MAX)),
            "inconsistent PleHashConfig: order={order}, heads_per_ngram={}, offsets={}, sizes={}",
            self.heads_per_ngram,
            self.head_offsets.len(),
            self.head_vocab_sizes.len()
        );
        Ok(())
    }

    #[inline]
    pub fn num_heads(&self) -> usize {
        self.head_vocab_sizes.len()
    }
}

impl Default for PleHashConfig {
    fn default() -> Self {
        Self::zen7_default()
    }
}

/// Bit-identical port of `hanzo-engine/src/models/ngram.rs::Hash::rows`.
pub fn ple_hash_rows(cfg: &PleHashConfig, prior: &[u32], chunk: &[u32]) -> Result<Vec<u32>> {
    cfg.validate()?;
    let order = cfg.layer_multipliers.len();
    let span = order - 1;
    let mut seq = vec![cfg.eos_token_id; span.saturating_sub(prior.len())];
    seq.extend_from_slice(&prior[prior.len().saturating_sub(span)..]);
    seq.extend_from_slice(chunk);

    let mut rows = Vec::with_capacity(chunk.len() * cfg.head_vocab_sizes.len());
    for t in span..seq.len() {
        let mut mixed = u64::from(seq[t]).wrapping_mul(cfg.layer_multipliers[0]);
        let mut cut = false;
        for n in 2..=order {
            let back = seq[t + 1 - n];
            let tok = if cut { cfg.eos_token_id } else { back };
            mixed ^= u64::from(tok).wrapping_mul(cfg.layer_multipliers[n - 1]);
            cut |= back == cfg.eos_token_id;
            for h in (n - 2) * cfg.heads_per_ngram..(n - 1) * cfg.heads_per_ngram {
                rows.push(((mixed % cfg.head_vocab_sizes[h]) + cfg.head_offsets[h]) as u32);
            }
        }
    }
    Ok(rows)
}

/// Fast-path signature for the last token of `chunk` with empty `prior`.
/// Caller must have already validated `cfg` and ensured `out.len() == cfg.num_heads()`.
pub(crate) fn ple_hash_last_sig_unchecked(cfg: &PleHashConfig, chunk: &[u32], out: &mut [u32]) {
    let order = cfg.layer_multipliers.len();
    let last = chunk.len() - 1;
    let mut mixed = u64::from(chunk[last]).wrapping_mul(cfg.layer_multipliers[0]);
    let mut cut = false;
    for n in 2..=order {
        let back = if chunk.len() >= n {
            chunk[chunk.len() - n]
        } else {
            cfg.eos_token_id
        };
        let tok = if cut { cfg.eos_token_id } else { back };
        mixed ^= u64::from(tok).wrapping_mul(cfg.layer_multipliers[n - 1]);
        cut |= back == cfg.eos_token_id;
        let start = (n - 2) * cfg.heads_per_ngram;
        let end = (n - 1) * cfg.heads_per_ngram;
        for ((slot, &vocab_sz), &offset) in out[start..end]
            .iter_mut()
            .zip(&cfg.head_vocab_sizes[start..end])
            .zip(&cfg.head_offsets[start..end])
        {
            *slot = ((mixed % vocab_sz) + offset) as u32;
        }
    }
}

/// Exact 64-bit FNV-1a fingerprint matching `hanzo-engine/src/models/ngram.rs::hash_fingerprint`.
pub fn ple_hash_fingerprint(cfg: &PleHashConfig) -> String {
    let mut h = FNV1A_64_OFFSET;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(FNV1A_64_PRIME);
        }
    };
    mix(&cfg.eos_token_id.to_le_bytes());
    mix(&(cfg.heads_per_ngram as u64).to_le_bytes());
    for &m in &cfg.layer_multipliers {
        mix(&m.to_le_bytes());
    }
    for &o in &cfg.head_offsets {
        mix(&o.to_le_bytes());
    }
    for &s in &cfg.head_vocab_sizes {
        mix(&s.to_le_bytes());
    }
    format!("{h:016x}")
}

/// Derive a concise 3-token concept cue for PLE n-gram hashing.
pub fn derive_cue_from_text(text: &str) -> String {
    const STOP: &[&str] = &[
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "what",
        "which",
        "when",
        "where",
        "find",
        "calculate",
        "determine",
        "given",
        "using",
        "value",
        "following",
        "correct",
        "answer",
        "option",
        "problem",
        "system",
        "state",
    ];
    let mut words = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            let tok = std::mem::take(&mut cur);
            if tok.len() > 2 && !STOP.contains(&tok.as_str()) {
                words.push(tok);
                if words.len() == 3 {
                    break;
                }
            }
        }
    }
    if words.len() < 3 && cur.len() > 2 && !STOP.contains(&cur.as_str()) {
        words.push(cur);
    }
    if words.is_empty() {
        text.split_whitespace()
            .take(3)
            .collect::<Vec<_>>()
            .join(" ")
    } else {
        words.join(" ")
    }
}

#[inline]
fn fnv_cue_lower(s: &str) -> u32 {
    let mut h = FNV1A_64_OFFSET;
    for b in s.bytes() {
        h ^= u64::from(b.to_ascii_lowercase());
        h = h.wrapping_mul(FNV1A_64_PRIME);
    }
    ((h % 247_999) + 1) as u32
}

#[inline]
fn fnv_cue_raw(s: &str) -> u32 {
    let mut h = FNV1A_64_OFFSET;
    for &b in s.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV1A_64_PRIME);
    }
    ((h % 247_999) + 1) as u32
}

/// Zero-allocation helper populating `out` with deterministic cue token IDs.
pub(crate) fn tokenize_cue_into(cue: &str, out: &mut Vec<u32>) {
    out.clear();
    for p in cue.split_whitespace() {
        out.push(fnv_cue_lower(p));
    }
    if out.is_empty() && !cue.is_empty() {
        out.push(fnv_cue_raw(cue));
    }
}

/// Deterministic subword tokenization of a cue string into non-zero token IDs in `[1, 248_000)`.
pub fn tokenize_cue_deterministic(cue: &str) -> Vec<u32> {
    let mut ids = Vec::with_capacity(4);
    tokenize_cue_into(cue, &mut ids);
    ids
}
