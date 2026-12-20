//! Additive-homomorphic BFV (Ring-LWE) encryption for blind Hanzo Gen eval cohorts.
//!
//! Uses the exact Lux FHE `PN11QP54` ring parameters (`N = 2048`,
//! `Q = 0x3FFFFFFFFED001`, 54-bit NTT-friendly prime with `Q ≡ 1 mod 4096`)
//! and plaintext modulus `T = 2^24 = 16_777_216` (`Δ = floor(Q / T)`).
//!
//! Security & properties:
//! - Public-key RLWE encryption (clients hold only the cohort public key).
//! - IND-CPA randomized (fresh ternary ephemeral secret `u` and CBD noise `e1, e2`).
//! - Exact additive homomorphism: `Enc(m1) + Enc(m2) = Enc(m1 + m2 mod T)` without
//!   any secret key; supports thousands of homomorphic additions with zero error.
//! - Compact bounded binary serialization (`LUXBFV1\0` header + 7 bytes/coeff).

use anyhow::{bail, Context, Result};
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use rand::rngs::OsRng;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::Path;

use super::EvalReceipt;

/// Ring degree `N = 2048` (Lux `PN11QP54` `LogN = 11`).
pub const BFV_LOG_N: u8 = 11;
pub const BFV_N: usize = 1 << (BFV_LOG_N as usize);

/// Lux `PN11QP54` 54-bit NTT-friendly prime modulus (`Q ≡ 1 mod 4096`).
pub const BFV_Q: u64 = 0x3FFFFFFFFED001;

/// Plaintext modulus `T = 2^24 = 16_777_216` (scaling `Δ = floor(Q / T) ≈ 1.07e9`).
pub const BFV_LOG_T: u8 = 24;
pub const BFV_T: u64 = 1 << (BFV_LOG_T as usize);
pub const BFV_DELTA: u64 = BFV_Q / BFV_T;

/// Primitive `2N = 4096`-th root of unity mod `Q` (`PSI^2048 ≡ Q - 1 mod Q`).
const BFV_PSI: u64 = 0x67C241A1D4731;
const BFV_PSI_INV: u64 = 0x55E77CA0B5DF3;
const BFV_N_INV: u64 = 0x3FF7FFFFFED027;

const WIRE_MAGIC: &[u8; 8] = b"LUXBFV1\0";
const WIRE_HEADER_LEN: usize = 16;
const KIND_PUBLIC_KEY: u8 = 1;
const KIND_SECRET_KEY: u8 = 2;
const KIND_CIPHERTEXT: u8 = 3;
const COEFF_BYTES: usize = 7;

pub const BFV_SCHEME_ID: &str = "bfv-additive-rlwe";
pub const BFV_PARAMS_NAME: &str = "PN11QP54";
pub const BLIND_COHORT_SCHEMA_VERSION: &str = "hanzo-gen-fhe-cohort/v1";

pub const SLOT_SCHEMA: &[&str] = &[
    "run_count",
    "live_runs",
    "minimal_verified",
    "minimal_passed",
    "minimal_total",
    "minimal_pass_rate_bps",
    "structured_passed",
    "structured_total",
    "structured_pass_rate_bps",
    "schema_reduction_bps",
    "total_tokens_l0",
    "total_tokens_l1",
    "total_tokens_l2",
    "total_tokens_l3",
    "duration_ms_l0",
    "duration_ms_l1",
    "duration_ms_l2",
    "duration_ms_l3",
];

// ---------------------------------------------------------------------------
// Modular & negacyclic NTT arithmetic over R_Q = Z_Q[X] / (X^2048 + 1)
// ---------------------------------------------------------------------------

#[inline]
fn add_mod(a: u64, b: u64) -> u64 {
    let s = a + b;
    if s >= BFV_Q { s - BFV_Q } else { s }
}

#[inline]
fn sub_mod(a: u64, b: u64) -> u64 {
    if a >= b { a - b } else { a + BFV_Q - b }
}

#[inline]
fn neg_mod(a: u64) -> u64 {
    if a == 0 { 0 } else { BFV_Q - a }
}

#[inline]
fn mul_mod(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % (BFV_Q as u128)) as u64
}

fn pow_mod(mut base: u64, mut exp: u64) -> u64 {
    let mut acc = 1u64;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = mul_mod(acc, base);
        }
        base = mul_mod(base, base);
        exp >>= 1;
    }
    acc
}

fn bit_reverse_permute(a: &mut [u64; BFV_N]) {
    let mut j = 0usize;
    for i in 1..BFV_N {
        let mut bit = BFV_N >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            a.swap(i, j);
        }
    }
}

fn cyclic_ntt(a: &mut [u64; BFV_N], omega_root: u64) {
    bit_reverse_permute(a);
    let mut len = 2usize;
    while len <= BFV_N {
        let half = len >> 1;
        let w_len = pow_mod(omega_root, (BFV_N / len) as u64);
        let mut i = 0usize;
        while i < BFV_N {
            let mut w = 1u64;
            for j in 0..half {
                let u = a[i + j];
                let v = mul_mod(a[i + j + half], w);
                a[i + j] = add_mod(u, v);
                a[i + j + half] = sub_mod(u, v);
                w = mul_mod(w, w_len);
            }
            i += len;
        }
        len <<= 1;
    }
}

fn forward_negacyclic_ntt(poly: &[u64; BFV_N]) -> [u64; BFV_N] {
    let mut out = *poly;
    let mut psi_p = 1u64;
    for c in out.iter_mut() {
        *c = mul_mod(*c, psi_p);
        psi_p = mul_mod(psi_p, BFV_PSI);
    }
    let omega = mul_mod(BFV_PSI, BFV_PSI);
    cyclic_ntt(&mut out, omega);
    out
}

fn inverse_negacyclic_ntt(ntt: &[u64; BFV_N]) -> [u64; BFV_N] {
    let mut out = *ntt;
    let omega_inv = mul_mod(BFV_PSI_INV, BFV_PSI_INV);
    cyclic_ntt(&mut out, omega_inv);
    let mut psi_inv_p = 1u64;
    for c in out.iter_mut() {
        *c = mul_mod(mul_mod(*c, BFV_N_INV), psi_inv_p);
        psi_inv_p = mul_mod(psi_inv_p, BFV_PSI_INV);
    }
    out
}

/// Exact polynomial multiplication in `R_Q = Z_Q[X] / (X^2048 + 1)` via NTT.
pub(crate) fn poly_mul_ntt(a: &[u64; BFV_N], b: &[u64; BFV_N]) -> [u64; BFV_N] {
    let fa = forward_negacyclic_ntt(a);
    let fb = forward_negacyclic_ntt(b);
    let mut fc = [0u64; BFV_N];
    for i in 0..BFV_N {
        fc[i] = mul_mod(fa[i], fb[i]);
    }
    inverse_negacyclic_ntt(&fc)
}

fn sample_uniform_poly() -> [u64; BFV_N] {
    // Rejection sample uniform values in [0, Q) using 54-bit masks (< 0.001% reject rate).
    const MASK54: u64 = (1u64 << 54) - 1;
    let mut out = [0u64; BFV_N];
    for c in out.iter_mut() {
        loop {
            let v = OsRng.next_u64() & MASK54;
            if v < BFV_Q {
                *c = v;
                break;
            }
        }
    }
    out
}

/// Sample ternary polynomial with coefficients in `{0, 1, Q - 1}`.
fn sample_ternary_poly() -> [u64; BFV_N] {
    let mut out = [0u64; BFV_N];
    for c in out.iter_mut() {
        // Rejection sample uniform in {0, 1, 2} from a random byte.
        let r = loop {
            let b = (OsRng.next_u32() & 0xFF) as u8;
            if b < 252 {
                break b % 3;
            }
        };
        *c = match r {
            0 => 0,
            1 => 1,
            _ => BFV_Q - 1,
        };
    }
    out
}

/// Centered binomial error distribution `CBD(η = 16)` (variance 8, `σ ≈ 2.83`).
fn sample_cbd_error_poly() -> [u64; BFV_N] {
    let mut out = [0u64; BFV_N];
    for c in out.iter_mut() {
        let r = OsRng.next_u32();
        let a = (r & 0xFFFF).count_ones() as i32;
        let b = (r >> 16).count_ones() as i32;
        let diff = a - b;
        *c = if diff >= 0 {
            diff as u64
        } else {
            BFV_Q - ((-diff) as u64)
        };
    }
    out
}

// ---------------------------------------------------------------------------
// Keys, Ciphertext, and bounded compact serialization
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct BfvPublicKey {
    pk0: Box<[u64; BFV_N]>,
    pk1: Box<[u64; BFV_N]>,
}

#[derive(Debug, Clone)]
pub struct BfvSecretKey {
    s: Box<[u64; BFV_N]>,
}

#[derive(Debug, Clone)]
pub struct BfvKeyPair {
    pub public_key: BfvPublicKey,
    pub secret_key: BfvSecretKey,
}

#[derive(Debug, Clone)]
pub struct BfvCiphertext {
    c0: Box<[u64; BFV_N]>,
    c1: Box<[u64; BFV_N]>,
}

fn write_header(out: &mut Vec<u8>, kind: u8) {
    out.extend_from_slice(WIRE_MAGIC);
    out.push(kind);
    out.push(BFV_LOG_N);
    out.push(BFV_LOG_T);
    out.push(0); // reserved
    out.extend_from_slice(&0u32.to_le_bytes());
}

fn check_header(bytes: &[u8], expected_kind: u8, expected_len: usize) -> Result<()> {
    if bytes.len() != expected_len {
        bail!(
            "invalid LUXBFV frame length: expected {expected_len} bytes, got {}",
            bytes.len()
        );
    }
    if &bytes[0..8] != WIRE_MAGIC {
        bail!("invalid LUXBFV frame magic");
    }
    if bytes[8] != expected_kind {
        bail!(
            "unexpected LUXBFV frame kind {} (expected {expected_kind})",
            bytes[8]
        );
    }
    if bytes[9] != BFV_LOG_N || bytes[10] != BFV_LOG_T {
        bail!(
            "unsupported LUXBFV parameters logN={} logT={} (expected logN={BFV_LOG_N} logT={BFV_LOG_T})",
            bytes[9],
            bytes[10]
        );
    }
    Ok(())
}

fn encode_poly_7b(poly: &[u64; BFV_N], out: &mut Vec<u8>) {
    for &c in poly.iter() {
        let le = c.to_le_bytes();
        out.extend_from_slice(&le[..COEFF_BYTES]);
    }
}

fn decode_poly_7b(slice: &[u8]) -> Result<Box<[u64; BFV_N]>> {
    if slice.len() != BFV_N * COEFF_BYTES {
        bail!("truncated LUXBFV polynomial");
    }
    let mut poly = Box::new([0u64; BFV_N]);
    for (i, chunk) in slice.as_chunks::<COEFF_BYTES>().0.iter().enumerate() {
        let mut le = [0u8; 8];
        le[..COEFF_BYTES].copy_from_slice(chunk);
        let v = u64::from_le_bytes(le);
        if v >= BFV_Q {
            bail!("LUXBFV coefficient out of range (>= Q) at index {i}");
        }
        poly[i] = v;
    }
    Ok(poly)
}

impl BfvKeyPair {
    /// Generate a fresh `PN11QP54` BFV key pair using `OsRng`.
    pub fn generate() -> Self {
        let s = sample_ternary_poly();
        let a = sample_uniform_poly();
        let e = sample_cbd_error_poly();
        let a_s = poly_mul_ntt(&a, &s);
        let mut pk0 = Box::new([0u64; BFV_N]);
        for i in 0..BFV_N {
            pk0[i] = neg_mod(add_mod(a_s[i], e[i]));
        }
        Self {
            public_key: BfvPublicKey {
                pk0,
                pk1: Box::new(a),
            },
            secret_key: BfvSecretKey { s: Box::new(s) },
        }
    }
}

impl BfvPublicKey {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(WIRE_HEADER_LEN + 2 * BFV_N * COEFF_BYTES);
        write_header(&mut out, KIND_PUBLIC_KEY);
        encode_poly_7b(&self.pk0, &mut out);
        encode_poly_7b(&self.pk1, &mut out);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let expected = WIRE_HEADER_LEN + 2 * BFV_N * COEFF_BYTES;
        check_header(bytes, KIND_PUBLIC_KEY, expected)?;
        let mid = WIRE_HEADER_LEN + BFV_N * COEFF_BYTES;
        let pk0 = decode_poly_7b(&bytes[WIRE_HEADER_LEN..mid])?;
        let pk1 = decode_poly_7b(&bytes[mid..])?;
        Ok(Self { pk0, pk1 })
    }

    pub fn encode_base64(&self) -> String {
        B64.encode(self.to_bytes())
    }

    pub fn decode_base64(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        let b64 = if trimmed.starts_with('{') {
            let v: serde_json::Value =
                serde_json::from_str(trimmed).context("parsing JSON cohort public key")?;
            v.get("pubkey")
                .or_else(|| v.get("publicKey"))
                .or_else(|| v.get("public_key"))
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| anyhow::anyhow!("JSON cohort key missing `pubkey` string field"))?
                .trim()
                .to_string()
        } else {
            trimmed
                .strip_prefix("lux-bfv-pk-v1:")
                .unwrap_or(trimmed)
                .trim()
                .to_string()
        };
        let bytes = B64
            .decode(b64.as_bytes())
            .context("decoding base64 BFV cohort public key")?;
        Self::from_bytes(&bytes)
    }

    /// Load a cohort public key from either a file path on disk or an inline base64/JSON string.
    pub fn load_from_spec(spec: &str) -> Result<Self> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            bail!("empty FHE cohort public key specification");
        }
        let path = Path::new(trimmed);
        if path.is_file() {
            let content = std::fs::read_to_string(path)
                .with_context(|| format!("reading FHE cohort pubkey file {}", path.display()))?;
            return Self::decode_base64(&content);
        }
        Self::decode_base64(trimmed)
    }

    /// Deterministic 16-hex-char SHA-256 fingerprint identifying this cohort public key.
    pub fn fingerprint(&self) -> String {
        let digest = Sha256::digest(self.to_bytes());
        digest.iter().take(8).map(|b| format!("{b:02x}")).collect()
    }

    /// Encrypt up to `BFV_N` integer slots (each in `[0, BFV_T)`) under this public key.
    pub fn encrypt_slots(&self, slots: &[u64]) -> Result<BfvCiphertext> {
        if slots.len() > BFV_N {
            bail!("slot vector length {} exceeds ring degree {BFV_N}", slots.len());
        }
        for (i, &val) in slots.iter().enumerate() {
            if val >= BFV_T {
                bail!("slot {i} value {val} exceeds plaintext modulus {BFV_T}");
            }
        }
        let u = sample_ternary_poly();
        let e1 = sample_cbd_error_poly();
        let e2 = sample_cbd_error_poly();

        let pk0_u = poly_mul_ntt(&self.pk0, &u);
        let pk1_u = poly_mul_ntt(&self.pk1, &u);

        let mut c0 = Box::new([0u64; BFV_N]);
        let mut c1 = Box::new([0u64; BFV_N]);
        for i in 0..BFV_N {
            let m_scaled = if i < slots.len() {
                mul_mod(BFV_DELTA, slots[i])
            } else {
                0
            };
            c0[i] = add_mod(add_mod(pk0_u[i], e1[i]), m_scaled);
            c1[i] = add_mod(pk1_u[i], e2[i]);
        }
        Ok(BfvCiphertext { c0, c1 })
    }
}

impl BfvSecretKey {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(WIRE_HEADER_LEN + BFV_N);
        write_header(&mut out, KIND_SECRET_KEY);
        for &c in self.s.iter() {
            let tag = match c {
                0 => 0u8,
                1 => 1u8,
                x if x == BFV_Q - 1 => 2u8,
                _ => 0u8,
            };
            out.push(tag);
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let expected = WIRE_HEADER_LEN + BFV_N;
        check_header(bytes, KIND_SECRET_KEY, expected)?;
        let mut s = Box::new([0u64; BFV_N]);
        for (i, &tag) in bytes[WIRE_HEADER_LEN..].iter().enumerate() {
            s[i] = match tag {
                0 => 0,
                1 => 1,
                2 => BFV_Q - 1,
                other => bail!("invalid ternary secret key tag {other} at index {i}"),
            };
        }
        Ok(Self { s })
    }

    pub fn encode_base64(&self) -> String {
        B64.encode(self.to_bytes())
    }

    pub fn decode_base64(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        let b64 = trimmed.strip_prefix("lux-bfv-sk-v1:").unwrap_or(trimmed).trim();
        let bytes = B64
            .decode(b64.as_bytes())
            .context("decoding base64 BFV secret key")?;
        Self::from_bytes(&bytes)
    }

    /// Decrypt the first `slot_count` plaintext slots from a BFV ciphertext.
    pub fn decrypt_slots(&self, ct: &BfvCiphertext, slot_count: usize) -> Result<Vec<u64>> {
        if slot_count > BFV_N {
            bail!("requested {slot_count} slots exceeds ring degree {BFV_N}");
        }
        let c1_s = poly_mul_ntt(&ct.c1, &self.s);
        let q128 = BFV_Q as u128;
        let t128 = BFV_T as u128;
        let half_q = q128 / 2;
        let mut out = Vec::with_capacity(slot_count);
        for (c0_i, c1_s_i) in ct.c0.iter().zip(c1_s.iter()).take(slot_count) {
            let v = add_mod(*c0_i, *c1_s_i) as u128;
            let rounded = ((v * t128 + half_q) / q128) % t128;
            out.push(rounded as u64);
        }
        Ok(out)
    }
}

impl BfvCiphertext {
    /// Homomorphic addition `self + other` in `R_Q^2` without requiring any secret key.
    pub fn add(&self, other: &Self) -> Self {
        let mut c0 = Box::new([0u64; BFV_N]);
        let mut c1 = Box::new([0u64; BFV_N]);
        for i in 0..BFV_N {
            c0[i] = add_mod(self.c0[i], other.c0[i]);
            c1[i] = add_mod(self.c1[i], other.c1[i]);
        }
        Self { c0, c1 }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(WIRE_HEADER_LEN + 2 * BFV_N * COEFF_BYTES);
        write_header(&mut out, KIND_CIPHERTEXT);
        encode_poly_7b(&self.c0, &mut out);
        encode_poly_7b(&self.c1, &mut out);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let expected = WIRE_HEADER_LEN + 2 * BFV_N * COEFF_BYTES;
        check_header(bytes, KIND_CIPHERTEXT, expected)?;
        let mid = WIRE_HEADER_LEN + BFV_N * COEFF_BYTES;
        let c0 = decode_poly_7b(&bytes[WIRE_HEADER_LEN..mid])?;
        let c1 = decode_poly_7b(&bytes[mid..])?;
        Ok(Self { c0, c1 })
    }

    pub fn encode_base64(&self) -> String {
        B64.encode(self.to_bytes())
    }

    pub fn decode_base64(raw: &str) -> Result<Self> {
        let bytes = B64
            .decode(raw.trim().as_bytes())
            .context("decoding base64 BFV ciphertext")?;
        Self::from_bytes(&bytes)
    }
}

// ---------------------------------------------------------------------------
// Hanzo Gen Cohort Metric Packing & Blind Envelope
// ---------------------------------------------------------------------------

/// Aggregatable Hanzo Gen metrics packed into BFV plaintext slots.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GenCohortMetrics {
    pub run_count: u64,
    pub live_runs: u64,
    pub minimal_verified: u64,
    pub minimal_passed: u64,
    pub minimal_total: u64,
    pub minimal_pass_rate_bps: u64,
    pub structured_passed: u64,
    pub structured_total: u64,
    pub structured_pass_rate_bps: u64,
    pub schema_reduction_bps: u64,
    pub total_tokens: u64,
    pub duration_ms: u64,
}

fn split_12bit_limbs(v: u64) -> [u64; 4] {
    [
        v & 0xFFF,
        (v >> 12) & 0xFFF,
        (v >> 24) & 0xFFF,
        (v >> 36) & 0xFFF,
    ]
}

fn recombine_12bit_limbs(limbs: &[u64]) -> u64 {
    limbs[0]
        .saturating_add(limbs[1] << 12)
        .saturating_add(limbs[2] << 24)
        .saturating_add(limbs[3] << 36)
}

impl GenCohortMetrics {
    pub fn from_receipt(receipt: &EvalReceipt) -> Self {
        let minimal = receipt.profiles.iter().find(|p| p.profile == "minimal");
        let structured = receipt.profiles.iter().find(|p| p.profile == "structured");
        let total_tokens: u64 = receipt
            .profiles
            .iter()
            .map(|p| p.total_input_tokens + p.total_output_tokens)
            .sum();
        let duration_ms: u64 = receipt.profiles.iter().map(|p| p.duration_ms).sum();

        let to_bps = |pct: f64| -> u64 { (pct.clamp(0.0, 100.0) * 100.0).round() as u64 };

        Self {
            run_count: 1,
            live_runs: u64::from(receipt.live_model_evaluated),
            minimal_verified: u64::from(minimal.is_some_and(|p| p.verified_minimal)),
            minimal_passed: minimal.map(|p| p.passed as u64).unwrap_or(0),
            minimal_total: minimal.map(|p| p.total as u64).unwrap_or(0),
            minimal_pass_rate_bps: minimal.map(|p| to_bps(p.pass_rate)).unwrap_or(0),
            structured_passed: structured.map(|p| p.passed as u64).unwrap_or(0),
            structured_total: structured.map(|p| p.total as u64).unwrap_or(0),
            structured_pass_rate_bps: structured.map(|p| to_bps(p.pass_rate)).unwrap_or(0),
            schema_reduction_bps: minimal
                .map(|p| to_bps(p.schema_byte_reduction_pct))
                .unwrap_or(0),
            total_tokens,
            duration_ms,
        }
    }

    pub fn to_slots(&self) -> Vec<u64> {
        let tok = split_12bit_limbs(self.total_tokens);
        let dur = split_12bit_limbs(self.duration_ms);
        vec![
            self.run_count,
            self.live_runs,
            self.minimal_verified,
            self.minimal_passed,
            self.minimal_total,
            self.minimal_pass_rate_bps,
            self.structured_passed,
            self.structured_total,
            self.structured_pass_rate_bps,
            self.schema_reduction_bps,
            tok[0],
            tok[1],
            tok[2],
            tok[3],
            dur[0],
            dur[1],
            dur[2],
            dur[3],
        ]
    }

    pub fn from_slots(slots: &[u64]) -> Result<Self> {
        if slots.len() < SLOT_SCHEMA.len() {
            bail!(
                "expected at least {} cohort slots, got {}",
                SLOT_SCHEMA.len(),
                slots.len()
            );
        }
        Ok(Self {
            run_count: slots[0],
            live_runs: slots[1],
            minimal_verified: slots[2],
            minimal_passed: slots[3],
            minimal_total: slots[4],
            minimal_pass_rate_bps: slots[5],
            structured_passed: slots[6],
            structured_total: slots[7],
            structured_pass_rate_bps: slots[8],
            schema_reduction_bps: slots[9],
            total_tokens: recombine_12bit_limbs(&slots[10..14]),
            duration_ms: recombine_12bit_limbs(&slots[14..18]),
        })
    }
}

/// Wire-ready blind cohort submission envelope (zero plaintext eval scores or host identity).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GenBlindCohortEnvelope {
    pub schema_version: String,
    pub scheme: String,
    pub params: String,
    pub ring_degree: usize,
    pub ciphertext_modulus: String,
    pub plaintext_modulus: u64,
    pub pubkey_fingerprint: String,
    pub suite: String,
    pub model_id: String,
    pub slot_schema: Vec<String>,
    pub ciphertext: String,
    pub ciphertext_bytes: usize,
}

/// Encrypt a Hanzo Gen receipt into a blind additive-homomorphic cohort envelope.
pub fn encrypt_receipt_blind_cohort(
    receipt: &EvalReceipt,
    pk: &BfvPublicKey,
) -> Result<GenBlindCohortEnvelope> {
    let metrics = GenCohortMetrics::from_receipt(receipt);
    let ct = pk.encrypt_slots(&metrics.to_slots())?;
    let raw = ct.to_bytes();
    Ok(GenBlindCohortEnvelope {
        schema_version: BLIND_COHORT_SCHEMA_VERSION.to_string(),
        scheme: BFV_SCHEME_ID.to_string(),
        params: BFV_PARAMS_NAME.to_string(),
        ring_degree: BFV_N,
        ciphertext_modulus: format!("0x{BFV_Q:X}"),
        plaintext_modulus: BFV_T,
        pubkey_fingerprint: pk.fingerprint(),
        suite: receipt.suite.clone(),
        model_id: receipt.model_id.clone(),
        slot_schema: SLOT_SCHEMA.iter().map(|s| (*s).to_string()).collect(),
        ciphertext: B64.encode(&raw),
        ciphertext_bytes: raw.len(),
    })
}

/// Homomorphically aggregate one or more blind cohort envelopes without the secret key.
pub fn homomorphic_sum_envelopes(
    envelopes: &[GenBlindCohortEnvelope],
) -> Result<GenBlindCohortEnvelope> {
    let first = envelopes
        .first()
        .ok_or_else(|| anyhow::anyhow!("cannot aggregate an empty cohort"))?;
    let mut acc = BfvCiphertext::decode_base64(&first.ciphertext)?;
    for env in &envelopes[1..] {
        if env.pubkey_fingerprint != first.pubkey_fingerprint {
            bail!(
                "cohort pubkey fingerprint mismatch: {} != {}",
                env.pubkey_fingerprint,
                first.pubkey_fingerprint
            );
        }
        if env.scheme != first.scheme || env.params != first.params {
            bail!(
                "cohort scheme/params mismatch: {}/{} != {}/{}",
                env.scheme,
                env.params,
                first.scheme,
                first.params
            );
        }
        let ct = BfvCiphertext::decode_base64(&env.ciphertext)?;
        acc = acc.add(&ct);
    }
    let raw = acc.to_bytes();
    let mut out = first.clone();
    out.ciphertext = B64.encode(&raw);
    out.ciphertext_bytes = raw.len();
    Ok(out)
}

/// Decrypt a single or homomorphically summed blind cohort envelope with the cohort secret key.
pub fn decrypt_cohort_envelope(
    env: &GenBlindCohortEnvelope,
    sk: &BfvSecretKey,
) -> Result<GenCohortMetrics> {
    let ct = BfvCiphertext::decode_base64(&env.ciphertext)?;
    let slots = sk.decrypt_slots(&ct, SLOT_SCHEMA.len())?;
    GenCohortMetrics::from_slots(&slots)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedded::minimal::eval::{EvalEngine, EvalProfileResult};

    #[allow(clippy::too_many_arguments)]
    fn sample_receipt(
        run_id: &str,
        live: bool,
        min_passed: usize,
        min_total: usize,
        min_tokens: u64,
        min_dur: u64,
        struct_passed: usize,
        struct_total: usize,
    ) -> EvalReceipt {
        let min_rate = ((min_passed as f64 / min_total as f64) * 10_000.0).round() / 100.0;
        let str_rate = ((struct_passed as f64 / struct_total as f64) * 10_000.0).round() / 100.0;
        EvalReceipt {
            schema_version: "hanzo-gen-eval/v2".to_string(),
            run_id: run_id.to_string(),
            generated_at: "2026-12-06T00:00:00Z".to_string(),
            suite: "core".to_string(),
            profile_mode: "both".to_string(),
            live_model_evaluated: live,
            model_id: "enso".to_string(),
            source: "cli".to_string(),
            harness_version: "0.2.2".to_string(),
            os: "macos".to_string(),
            arch: "aarch64".to_string(),
            node_fingerprint: "deadbeef1234".to_string(),
            system_prompt_words: 120,
            sealed: false,
            trainable: true,
            engine: EvalEngine { verified: false, checkpoint_sha256: None, engine_build: None },
            confined: false,
            limits: Default::default(),
            inference_policy: None,
            profiles: vec![
                EvalProfileResult {
                    profile: "minimal".to_string(),
                    verified_minimal: true,
                    verification_status: "verified".to_string(),
                    effective_tool_count: 1,
                    tool_schema_bytes: 280,
                    schema_byte_reduction_pct: 82.5,
                    passed: min_passed,
                    total: min_total,
                    pass_rate: min_rate,
                    infra_errors: 0,
                    contended: 0,
                    total_steps: 0,
                    total_tool_calls: 10,
                    total_input_tokens: min_tokens,
                    total_output_tokens: 450,
                    total_cached_tokens: 100,
                    duration_ms: min_dur,
                    policy_violations_blocked: 1,
                    unauthorized_actions: 0,
                    tasks: vec![],
                },
                EvalProfileResult {
                    profile: "structured".to_string(),
                    verified_minimal: false,
                    verification_status: "reference".to_string(),
                    effective_tool_count: 6,
                    tool_schema_bytes: 1600,
                    schema_byte_reduction_pct: 0.0,
                    passed: struct_passed,
                    total: struct_total,
                    pass_rate: str_rate,
                    infra_errors: 0,
                    contended: 0,
                    total_steps: 0,
                    total_tool_calls: 12,
                    total_input_tokens: min_tokens + 2000,
                    total_output_tokens: 500,
                    total_cached_tokens: 100,
                    duration_ms: min_dur + 300,
                    policy_violations_blocked: 0,
                    unauthorized_actions: 0,
                    tasks: vec![],
                },
            ],
            cloud: None,
        }
    }

    #[test]
    fn ntt_matches_schoolbook_negacyclic_mul() {
        let mut a = [0u64; BFV_N];
        let mut b = [0u64; BFV_N];
        for i in 0..32 {
            a[i] = (i as u64 * 1_000_003 + 17) % BFV_Q;
            a[BFV_N - 1 - i] = (i as u64 * 999_983 + 42) % BFV_Q;
            b[i] = (i as u64 * 7_919 + 5) % BFV_Q;
            b[BFV_N - 1 - i] = (BFV_Q - 1 - i as u64 * 31) % BFV_Q;
        }
        let ntt_prod = poly_mul_ntt(&a, &b);

        let mut expected = [0u64; BFV_N];
        for i in 0..BFV_N {
            if a[i] == 0 {
                continue;
            }
            for j in 0..BFV_N {
                if b[j] == 0 {
                    continue;
                }
                let prod = mul_mod(a[i], b[j]);
                if i + j < BFV_N {
                    expected[i + j] = add_mod(expected[i + j], prod);
                } else {
                    expected[i + j - BFV_N] = sub_mod(expected[i + j - BFV_N], prod);
                }
            }
        }
        assert_eq!(ntt_prod, expected);
    }

    #[test]
    fn bfv_encrypt_homomorphic_sum_decrypt_roundtrip() {
        let kp = BfvKeyPair::generate();
        let receipts = [
            sample_receipt("r1", true, 6, 6, 12_345, 4_200, 5, 6),
            sample_receipt("r2", true, 5, 6, 250_000, 18_500, 4, 6),
            sample_receipt("r3", false, 4, 6, 1_500_000, 95_123, 6, 6),
            sample_receipt("r4", true, 6, 6, 88_000, 7_654, 6, 6),
            sample_receipt("r5", true, 3, 6, 4_200_000, 310_000, 2, 6),
        ];

        // IND-CPA check: encrypting the exact same receipt twice yields distinct ciphertexts.
        let env_a = encrypt_receipt_blind_cohort(&receipts[0], &kp.public_key).unwrap();
        let env_b = encrypt_receipt_blind_cohort(&receipts[0], &kp.public_key).unwrap();
        assert_ne!(env_a.ciphertext, env_b.ciphertext);

        // Zero plaintext leak check on serialized envelope.
        let wire = serde_json::to_string(&env_a).unwrap();
        assert!(!wire.contains("deadbeef1234"), "node fingerprint leaked");
        assert!(!wire.contains("12345"), "token count leaked");
        assert!(!wire.contains("passRate"), "pass rate field leaked");

        // Encrypt all 5 receipts and homomorphically sum them WITHOUT the secret key.
        let envelopes: Vec<_> = receipts
            .iter()
            .map(|r| encrypt_receipt_blind_cohort(r, &kp.public_key).unwrap())
            .collect();
        let summed = homomorphic_sum_envelopes(&envelopes).unwrap();
        let decrypted = decrypt_cohort_envelope(&summed, &kp.secret_key).unwrap();

        let expected: Vec<_> = receipts
            .iter()
            .map(GenCohortMetrics::from_receipt)
            .collect();
        assert_eq!(decrypted.run_count, 5);
        assert_eq!(decrypted.live_runs, 4);
        assert_eq!(decrypted.minimal_verified, 5);
        assert_eq!(
            decrypted.minimal_passed,
            expected.iter().map(|m| m.minimal_passed).sum::<u64>()
        );
        assert_eq!(
            decrypted.minimal_total,
            expected.iter().map(|m| m.minimal_total).sum::<u64>()
        );
        assert_eq!(
            decrypted.minimal_pass_rate_bps,
            expected.iter().map(|m| m.minimal_pass_rate_bps).sum::<u64>()
        );
        assert_eq!(
            decrypted.structured_passed,
            expected.iter().map(|m| m.structured_passed).sum::<u64>()
        );
        assert_eq!(
            decrypted.structured_total,
            expected.iter().map(|m| m.structured_total).sum::<u64>()
        );
        assert_eq!(
            decrypted.structured_pass_rate_bps,
            expected
                .iter()
                .map(|m| m.structured_pass_rate_bps)
                .sum::<u64>()
        );
        assert_eq!(
            decrypted.schema_reduction_bps,
            expected.iter().map(|m| m.schema_reduction_bps).sum::<u64>()
        );
        assert_eq!(
            decrypted.total_tokens,
            expected.iter().map(|m| m.total_tokens).sum::<u64>()
        );
        assert_eq!(
            decrypted.duration_ms,
            expected.iter().map(|m| m.duration_ms).sum::<u64>()
        );
    }

    #[test]
    fn bfv_key_serialization_file_load_and_key_isolation() {
        let kp1 = BfvKeyPair::generate();
        let kp2 = BfvKeyPair::generate();

        let tmp = tempfile::tempdir().unwrap();
        let pk_path = tmp.path().join("cohort.pk");
        std::fs::write(&pk_path, format!("lux-bfv-pk-v1:{}\n", kp1.public_key.encode_base64()))
            .unwrap();

        let loaded_pk = BfvPublicKey::load_from_spec(&pk_path.display().to_string()).unwrap();
        assert_eq!(loaded_pk.fingerprint(), kp1.public_key.fingerprint());

        let loaded_sk = BfvSecretKey::decode_base64(&kp1.secret_key.encode_base64()).unwrap();
        let r = sample_receipt("iso", true, 6, 6, 50_000, 1_234, 5, 6);
        let env1 = encrypt_receipt_blind_cohort(&r, &loaded_pk).unwrap();
        let env2 = encrypt_receipt_blind_cohort(&r, &kp2.public_key).unwrap();

        let err = homomorphic_sum_envelopes(&[env1.clone(), env2]).unwrap_err();
        assert!(err.to_string().contains("fingerprint mismatch"), "{err}");

        let ok = decrypt_cohort_envelope(&env1, &loaded_sk).unwrap();
        assert_eq!(ok, GenCohortMetrics::from_receipt(&r));
        let wrong = decrypt_cohort_envelope(&env1, &kp2.secret_key).unwrap();
        assert_ne!(wrong, ok);

        assert!(BfvCiphertext::from_bytes(b"corrupt").is_err());
    }
}
