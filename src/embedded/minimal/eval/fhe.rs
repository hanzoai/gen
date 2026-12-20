//! Additive-homomorphic BFV (Ring-LWE) encryption: keys, slots and ciphertext sums.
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
use sha2::{Digest, Sha256};
use std::path::Path;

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

#[cfg(test)]
mod tests {
    use super::*;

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
        let rows: [[u64; 4]; 3] = [[6, 6, 12_345, 4_200], [5, 6, 250_000, 18_500], [4, 6, 1_500_000, 95_123]];

        // IND-CPA check: encrypting the same slots twice yields distinct ciphertexts.
        let a = kp.public_key.encrypt_slots(&rows[0]).unwrap();
        let b = kp.public_key.encrypt_slots(&rows[0]).unwrap();
        assert_ne!(a.to_bytes(), b.to_bytes());

        // Sum without the secret key, then decrypt the sum.
        let mut acc = kp.public_key.encrypt_slots(&rows[0]).unwrap();
        for row in &rows[1..] {
            acc = acc.add(&kp.public_key.encrypt_slots(row).unwrap());
        }
        let slots = kp.secret_key.decrypt_slots(&acc, 4).unwrap();
        for i in 0..4 {
            assert_eq!(slots[i], rows.iter().map(|r| r[i]).sum::<u64>(), "slot {i}");
        }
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
        let ct = loaded_pk.encrypt_slots(&[7, 11, 13]).unwrap();
        assert_eq!(loaded_sk.decrypt_slots(&ct, 3).unwrap(), vec![7, 11, 13]);
        assert_ne!(kp2.secret_key.decrypt_slots(&ct, 3).unwrap(), vec![7, 11, 13]);

        assert!(BfvCiphertext::from_bytes(b"corrupt").is_err());
    }
}
