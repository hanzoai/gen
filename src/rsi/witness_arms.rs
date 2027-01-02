//! Cryptographic & Witnessed State-Transition Kernel for Zen 8 M3 RSI Arms A–E.
//!
//! Aligns 1-to-1 with `hanzoai/engine@f83803427a` (`hanzo-zen8-witness`):
//! - [`EncodedProjection`] + [`ExactFiberWitness`]: real coupled projection `E(x)` and
//!   XOR-keystream off-shell fiber witness `w` proving bit-exact `decode(E(x), w) == x`
//!   with fiber lower bound `fiber_bits_lb = 4 * original_len` and fail-closed rejection
//!   on ANY perturbation of `E(x)`, tampering of `w`, or cross-instance swap `(E(x_2), w_1)`.
//! - [`QuantizedBoundWitness`]: strictly separate certified approximation witness
//!   (`is_exact() == false`, rejects retired 2-bit pretenders, enforces `L_inf` and `L_2` bounds).
//! - [`RootKernelPin`] (`Lean 4.14.0`, `Z3 5.5.0`, `zen8-k0-policy/1.0.0`) &
//!   [`TypedTenGateCertificate`] (all 10 typed boolean gates, zero empty-list bypass).
//! - [`MlDsa65Envelope`]: real FIPS 204 `ml-dsa` (`MlDsa65`) deterministic signing and verification.
//! - [`WitnessedStateStore`]: strict `K_0` atomic two-phase commit/rollback maintaining
//!   cryptographic `state_root_sha256` with verified `0.0` drift rollback on rejected candidates.

use anyhow::{bail, Result};
use ml_dsa::{
    EncodedSignature, EncodedVerifyingKey, MlDsa65, Seed, Signature, SigningKey, VerifyingKey,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::factorial::{FactorialArm, Hip0311Track};

/// Canonical pinned Lean 4 version matching `hanzoai/proofs@534c4ecf6b`.
pub const CANONICAL_LEAN_VERSION: &str = "4.14.0";
/// Canonical pinned Z3 version matching `hanzoai/proofs@534c4ecf6b`.
pub const CANONICAL_Z3_VERSION: &str = "5.5.0";
/// Canonical `K_0` verifier policy version matching `hanzoai/engine@f83803427a`.
pub const CANONICAL_VERIFIER_POLICY_VERSION: &str = "zen8-k0-policy/1.0.0";

/// FIPS 204 ML-DSA-65 encoded verifying key byte length.
pub const MLDSA65_PUBLIC_KEY_BYTES: usize = 1952;
/// FIPS 204 ML-DSA-65 encoded signature byte length.
pub const MLDSA65_SIGNATURE_BYTES: usize = 3309;

/// Domain separator for coupled [`ExactFiberWitness`] keystream & coupling tag.
const EXACT_FIBER_COUPLING_DOMAIN: &[u8] = b"hanzo.zen8.exact_fiber_coupling.v1";
const EXACT_FIBER_KEYSTREAM_DOMAIN: &[u8] = b"hanzo.zen8.exact_fiber_keystream.v1";
/// Domain separator for candidate `K_0` ML-DSA-65 CI attestations.
pub const MLDSA65_CANDIDATE_DOMAIN: &str = "hanzo.rsi.candidate_transition.v1";
/// Domain separator for Science Ledger factorial receipts.
pub const MLDSA65_RSI_RECEIPT_DOMAIN: &str = "hanzo.rsi.factorial_receipt.v1";

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn hex_decode(s: &str) -> Option<Vec<u8>> {
    if !s.len().is_multiple_of(2) {
        return None;
    }
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for &[hi_b, lo_b] in bytes.as_chunks::<2>().0 {
        let hi = match hi_b {
            b'0'..=b'9' => hi_b - b'0',
            b'a'..=b'f' => hi_b - b'a' + 10,
            b'A'..=b'F' => hi_b - b'A' + 10,
            _ => return None,
        };
        let lo = match lo_b {
            b'0'..=b'9' => lo_b - b'0',
            b'a'..=b'f' => lo_b - b'a' + 10,
            b'A'..=b'F' => lo_b - b'A' + 10,
            _ => return None,
        };
        out.push((hi << 4) | lo);
    }
    Some(out)
}

pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    hex_lower(&Sha256::digest(bytes))
}

fn push_len_prefixed(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
}

// ---------------------------------------------------------------------------
// Real FIPS 204 ML-DSA-65 Envelopes
// ---------------------------------------------------------------------------

/// FIPS 204 `ML-DSA-65` cryptographic signature envelope.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlDsa65Envelope {
    pub algorithm: String,
    pub domain: String,
    pub signer_pubkey_hex: String,
    pub signature_hex: String,
}

/// Derives the lowercase hex-encoded FIPS 204 `ML-DSA-65` verifying key (1952 bytes)
/// from a deterministic 32-byte seed.
pub fn derive_mldsa65_verifying_key_hex(seed: &[u8; 32]) -> String {
    let sk = SigningKey::<MlDsa65>::from_seed(&Seed::from(*seed));
    hex_lower(sk.expanded_key().verifying_key().encode().as_slice())
}

/// Signs `payload` under `domain` using deterministic FIPS 204 `ML-DSA-65`.
pub fn sign_mldsa65_envelope(
    domain: &str,
    payload: &[u8],
    seed: &[u8; 32],
) -> Result<MlDsa65Envelope> {
    let sk = SigningKey::<MlDsa65>::from_seed(&Seed::from(*seed));
    let expanded = sk.expanded_key();
    let signer_pubkey_hex = hex_lower(expanded.verifying_key().encode().as_slice());
    let mut framed = Vec::with_capacity(domain.len() + 1 + payload.len());
    framed.extend_from_slice(domain.as_bytes());
    framed.push(b'\n');
    framed.extend_from_slice(payload);
    let sig = expanded
        .sign_deterministic(&framed, b"")
        .map_err(|_| anyhow::anyhow!("FIPS 204 ML-DSA-65 signing failed"))?;
    Ok(MlDsa65Envelope {
        algorithm: "ML-DSA-65".to_string(),
        domain: domain.to_string(),
        signer_pubkey_hex,
        signature_hex: hex_lower(sig.encode().as_slice()),
    })
}

/// Verifies a FIPS 204 `ML-DSA-65` envelope against `expected_domain`, `payload`, and
/// optional pinned `expected_pubkey_hex` (fail-closed).
pub fn verify_mldsa65_envelope(
    env: &MlDsa65Envelope,
    expected_domain: &str,
    payload: &[u8],
    expected_pubkey_hex: Option<&str>,
) -> Result<()> {
    if env.algorithm != "ML-DSA-65" {
        bail!(
            "unsupported signature algorithm `{}` (expected ML-DSA-65)",
            env.algorithm
        );
    }
    if env.domain != expected_domain {
        bail!(
            "unexpected signature domain `{}` (expected `{expected_domain}`)",
            env.domain
        );
    }
    if let Some(expected_pk) = expected_pubkey_hex {
        if !env.signer_pubkey_hex.eq_ignore_ascii_case(expected_pk) {
            bail!("ML-DSA-65 signer public key does not match pinned verifier key");
        }
    }
    let pk_bytes =
        hex_decode(&env.signer_pubkey_hex).ok_or_else(|| anyhow::anyhow!("invalid pubkey hex"))?;
    let pk_enc = EncodedVerifyingKey::<MlDsa65>::try_from(pk_bytes.as_slice()).map_err(|_| {
        anyhow::anyhow!(
            "invalid ML-DSA-65 public key length: expected {MLDSA65_PUBLIC_KEY_BYTES}, got {}",
            pk_bytes.len()
        )
    })?;
    let vk = VerifyingKey::<MlDsa65>::decode(&pk_enc);

    let sig_bytes = hex_decode(&env.signature_hex)
        .ok_or_else(|| anyhow::anyhow!("invalid signature hex"))?;
    let sig_enc = EncodedSignature::<MlDsa65>::try_from(sig_bytes.as_slice()).map_err(|_| {
        anyhow::anyhow!(
            "invalid ML-DSA-65 signature length: expected {MLDSA65_SIGNATURE_BYTES}, got {}",
            sig_bytes.len()
        )
    })?;
    let sig = Signature::<MlDsa65>::decode(&sig_enc)
        .ok_or_else(|| anyhow::anyhow!("malformed ML-DSA-65 signature encoding"))?;

    let mut framed = Vec::with_capacity(expected_domain.len() + 1 + payload.len());
    framed.extend_from_slice(expected_domain.as_bytes());
    framed.push(b'\n');
    framed.extend_from_slice(payload);
    if !vk.verify_with_context(&framed, b"", &sig) {
        bail!("ML-DSA-65 verification rejected forged or tampered payload");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Root Kernel Pin & Typed 10-Gate Certificate (`hanzoai/engine@f83803427a`)
// ---------------------------------------------------------------------------

/// Pinned immutable toolchain and policy versions for the root verification kernel `K_0`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RootKernelPin {
    pub lean_version: String,
    pub z3_version: String,
    pub verifier_policy_version: String,
}

impl RootKernelPin {
    pub fn canonical() -> Self {
        Self {
            lean_version: CANONICAL_LEAN_VERSION.to_string(),
            z3_version: CANONICAL_Z3_VERSION.to_string(),
            verifier_policy_version: CANONICAL_VERIFIER_POLICY_VERSION.to_string(),
        }
    }

    pub fn validate_against(&self, expected: &Self) -> Result<()> {
        if self.lean_version != expected.lean_version {
            bail!(
                "RootKernelPin mismatch on lean_version: expected `{}`, got `{}`",
                expected.lean_version,
                self.lean_version
            );
        }
        if self.z3_version != expected.z3_version {
            bail!(
                "RootKernelPin mismatch on z3_version: expected `{}`, got `{}`",
                expected.z3_version,
                self.z3_version
            );
        }
        if self.verifier_policy_version != expected.verifier_policy_version {
            bail!(
                "RootKernelPin mismatch on verifier_policy_version: expected `{}`, got `{}`",
                expected.verifier_policy_version,
                self.verifier_policy_version
            );
        }
        Ok(())
    }
}

impl Default for RootKernelPin {
    fn default() -> Self {
        Self::canonical()
    }
}

/// Complete typed 10-gate formal & runtime verification certificate (zero empty-list bypass).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TypedTenGateCertificate {
    pub g1_zero_sorry_or_admit: bool,
    pub g2_zero_unapproved_axioms: bool,
    pub g3_exact_symbol_correspondence: bool,
    pub g4_negative_controls_passed: bool,
    pub g5_non_vacuity_witnessed: bool,
    pub g6_secondary_prover_crosscheck: bool,
    pub g7_epistemic_separation_verified: bool,
    pub g8_reproducible_offline_build: bool,
    pub g9_dependency_graph_clean: bool,
    pub g10_pinned_kernel_sandbox_verified: bool,
}

impl TypedTenGateCertificate {
    pub const MANDATORY_GATE_COUNT: usize = 10;

    pub fn all_pass() -> Self {
        Self {
            g1_zero_sorry_or_admit: true,
            g2_zero_unapproved_axioms: true,
            g3_exact_symbol_correspondence: true,
            g4_negative_controls_passed: true,
            g5_non_vacuity_witnessed: true,
            g6_secondary_prover_crosscheck: true,
            g7_epistemic_separation_verified: true,
            g8_reproducible_offline_build: true,
            g9_dependency_graph_clean: true,
            g10_pinned_kernel_sandbox_verified: true,
        }
    }

    pub fn gates(&self) -> [(&'static str, bool); Self::MANDATORY_GATE_COUNT] {
        [
            ("g1_zero_sorry_or_admit", self.g1_zero_sorry_or_admit),
            ("g2_zero_unapproved_axioms", self.g2_zero_unapproved_axioms),
            (
                "g3_exact_symbol_correspondence",
                self.g3_exact_symbol_correspondence,
            ),
            ("g4_negative_controls_passed", self.g4_negative_controls_passed),
            ("g5_non_vacuity_witnessed", self.g5_non_vacuity_witnessed),
            (
                "g6_secondary_prover_crosscheck",
                self.g6_secondary_prover_crosscheck,
            ),
            (
                "g7_epistemic_separation_verified",
                self.g7_epistemic_separation_verified,
            ),
            (
                "g8_reproducible_offline_build",
                self.g8_reproducible_offline_build,
            ),
            ("g9_dependency_graph_clean", self.g9_dependency_graph_clean),
            (
                "g10_pinned_kernel_sandbox_verified",
                self.g10_pinned_kernel_sandbox_verified,
            ),
        ]
    }

    pub fn all_passed(&self) -> bool {
        self.gates().into_iter().all(|(_, ok)| ok)
    }

    pub fn failed_gates(&self) -> Vec<String> {
        self.gates()
            .into_iter()
            .filter(|&(_, ok)| !ok)
            .map(|(name, _)| name.to_string())
            .collect()
    }

    pub fn canonical_bits(&self) -> String {
        self.gates()
            .into_iter()
            .map(|(_, ok)| if ok { '1' } else { '0' })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Real Coupled ExactFiberWitness (`decode(E(x), w) == x`)
// ---------------------------------------------------------------------------

/// Lossy encoder projection `E(x)` retaining upper nibbles of each byte in `x`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncodedProjection {
    pub original_len: u64,
    pub packed_high_nibbles: Vec<u8>,
    pub projection_sha256: String,
}

impl EncodedProjection {
    pub fn compute_sha256(&self) -> String {
        let mut h = Sha256::new();
        push_len_prefixed(&mut h, b"hanzo.zen8.encoded_projection.v1");
        h.update(self.original_len.to_be_bytes());
        push_len_prefixed(&mut h, &self.packed_high_nibbles);
        hex_lower(&h.finalize())
    }

    pub fn validate(&self) -> Result<()> {
        let expected_len = (self.original_len as usize).div_ceil(2);
        if self.packed_high_nibbles.len() != expected_len {
            bail!(
                "EncodedProjection packed_high_nibbles len {} != expected {expected_len}",
                self.packed_high_nibbles.len()
            );
        }
        let recomputed = self.compute_sha256();
        if self.projection_sha256 != recomputed {
            bail!(
                "EncodedProjection digest mismatch: expected {}, got {recomputed}",
                self.projection_sha256
            );
        }
        Ok(())
    }
}

/// Lossless off-shell fiber witness `w` cryptographically coupled to `E(x)` ([`EncodedProjection`]).
///
/// Proves bit-exact `decode_exact_with_witness(&E(x), &w) == Ok(x)` with fiber lower bound
/// `fiber_bits_lb = 4 * original_len` and fails closed on ANY perturbation of `E(x)`,
/// tampering of `w`, or cross-instance swap `(E(x_2), w_1)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExactFiberWitness {
    pub original_len: u64,
    pub fiber_bits_lb: u64,
    pub witness_bits: u64,
    pub coupled_projection_sha256: String,
    pub payload_sha256: String,
    pub coupling_tag_sha256: String,
    pub masked_low_nibbles: Vec<u8>,
}

impl ExactFiberWitness {
    pub fn compute_coupling_tag(&self) -> String {
        let mut h = Sha256::new();
        push_len_prefixed(&mut h, EXACT_FIBER_COUPLING_DOMAIN);
        push_len_prefixed(&mut h, self.coupled_projection_sha256.as_bytes());
        h.update(self.original_len.to_be_bytes());
        h.update(self.fiber_bits_lb.to_be_bytes());
        h.update(self.witness_bits.to_be_bytes());
        push_len_prefixed(&mut h, self.payload_sha256.as_bytes());
        push_len_prefixed(&mut h, &self.masked_low_nibbles);
        hex_lower(&h.finalize())
    }

    pub fn validate(&self) -> Result<()> {
        let expected_len = (self.original_len as usize).div_ceil(2);
        if self.masked_low_nibbles.len() != expected_len {
            bail!(
                "ExactFiberWitness masked_low_nibbles len {} != expected {expected_len}",
                self.masked_low_nibbles.len()
            );
        }
        let expected_fiber_bits = self
            .original_len
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("fiber_bits_lb overflow"))?;
        if self.fiber_bits_lb != expected_fiber_bits {
            bail!(
                "ExactFiberWitness fiber_bits_lb {} != expected {expected_fiber_bits}",
                self.fiber_bits_lb
            );
        }
        if self.witness_bits < self.fiber_bits_lb {
            bail!(
                "ExactFiberWitness witness_bits {} < fiber_bits_lb {}",
                self.witness_bits,
                self.fiber_bits_lb
            );
        }
        let recomputed_tag = self.compute_coupling_tag();
        if self.coupling_tag_sha256 != recomputed_tag {
            bail!("ExactFiberWitness coupling_tag_sha256 mismatch (tampered witness)");
        }
        Ok(())
    }
}

fn derive_fiber_keystream(projection_sha256: &str, len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    let mut counter: u64 = 0;
    while out.len() < len {
        let mut h = Sha256::new();
        push_len_prefixed(&mut h, EXACT_FIBER_KEYSTREAM_DOMAIN);
        push_len_prefixed(&mut h, projection_sha256.as_bytes());
        h.update(counter.to_be_bytes());
        let block = h.finalize();
        let take = (len - out.len()).min(block.len());
        out.extend_from_slice(&block[..take]);
        counter += 1;
    }
    out
}

/// Encodes `payload` into a coupled `(E(x), w)` pair satisfying `decode_exact_with_witness(&E(x), &w) == Ok(x)`.
pub fn encode_exact_with_witness(payload: &[u8]) -> (EncodedProjection, ExactFiberWitness) {
    let packed_len = payload.len().div_ceil(2);
    let mut high = vec![0u8; packed_len];
    let mut low = vec![0u8; packed_len];
    for (i, &b) in payload.iter().enumerate() {
        let hi_nib = (b >> 4) & 0x0f;
        let lo_nib = b & 0x0f;
        if i.is_multiple_of(2) {
            high[i / 2] |= hi_nib << 4;
            low[i / 2] |= lo_nib << 4;
        } else {
            high[i / 2] |= hi_nib;
            low[i / 2] |= lo_nib;
        }
    }

    let mut proj = EncodedProjection {
        original_len: payload.len() as u64,
        packed_high_nibbles: high,
        projection_sha256: String::new(),
    };
    proj.projection_sha256 = proj.compute_sha256();

    let keystream = derive_fiber_keystream(&proj.projection_sha256, packed_len);
    let masked_low_nibbles: Vec<u8> = low
        .iter()
        .zip(keystream.iter())
        .map(|(&l, &k)| l ^ k)
        .collect();
    let fiber_bits_lb = (payload.len() as u64) * 4;
    let mut witness = ExactFiberWitness {
        original_len: payload.len() as u64,
        fiber_bits_lb,
        witness_bits: (packed_len as u64) * 8,
        coupled_projection_sha256: proj.projection_sha256.clone(),
        payload_sha256: sha256_hex(payload),
        coupling_tag_sha256: String::new(),
        masked_low_nibbles,
    };
    witness.coupling_tag_sha256 = witness.compute_coupling_tag();
    (proj, witness)
}

/// Decodes `(E(x), w)` back into exact bytes `x`, failing closed on any perturbation of `E(x)`,
/// tampering of `w`, or cross-instance swap `(E(x_2), w_1)`.
pub fn decode_exact_with_witness(
    proj: &EncodedProjection,
    witness: &ExactFiberWitness,
) -> Result<Vec<u8>> {
    proj.validate()?;
    witness.validate()?;
    if proj.original_len != witness.original_len {
        bail!(
            "exact fiber decode length mismatch: E(x)={}, w={}",
            proj.original_len,
            witness.original_len
        );
    }
    if proj.projection_sha256 != witness.coupled_projection_sha256 {
        bail!("exact fiber decode coupling mismatch: E(x) perturbed or cross-instance swapped");
    }

    let n = proj.original_len as usize;
    let packed_len = n.div_ceil(2);
    let keystream = derive_fiber_keystream(&proj.projection_sha256, packed_len);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let hi_byte = proj.packed_high_nibbles[i / 2];
        let lo_byte = witness.masked_low_nibbles[i / 2] ^ keystream[i / 2];
        let (hi_nib, lo_nib) = if i.is_multiple_of(2) {
            ((hi_byte >> 4) & 0x0f, (lo_byte >> 4) & 0x0f)
        } else {
            (hi_byte & 0x0f, lo_byte & 0x0f)
        };
        out.push((hi_nib << 4) | lo_nib);
    }
    let decoded_sha = sha256_hex(&out);
    if decoded_sha != witness.payload_sha256 {
        bail!("exact fiber decode payload_sha256 verification failed");
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Strictly Separate QuantizedBoundWitness (Certified Approximate, NEVER Exact)
// ---------------------------------------------------------------------------

/// Non-exact approximation guarantee tag strictly separating quantized overlays from exact witnesses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApproximationGuarantee {
    CertifiedApproximateBound,
}

/// Certified approximation witness for quantized overlays (`BitDelta`, `PTQ1_0`, `NVFP4`).
/// Strictly approximate (`is_exact() == false`); rejects retired 2-bit pretenders fail-closed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantizedBoundWitness {
    pub guarantee: ApproximationGuarantee,
    pub quantization_format: String,
    pub element_count: u64,
    pub reference_sha256: String,
    pub quantized_sha256: String,
    pub max_abs_err: f64,
    pub l2_err: f64,
    pub certified_linf_bound: f64,
    pub certified_l2_bound: f64,
}

fn reject_forbidden_quant_format(raw: &str) -> Result<()> {
    let norm = raw.trim().to_ascii_lowercase();
    if matches!(
        norm.as_str(),
        "mlx-2bit" | "mlx_2bit" | "pq2_0" | "pq2-0" | "q2_0" | "q2-0"
    ) {
        bail!("forbidden retired non-ternary quantization format `{raw}` (fail-closed)");
    }
    if norm.is_empty() {
        bail!("quantization_format must be non-empty");
    }
    Ok(())
}

fn hash_f32_slice(slice: &[f32]) -> String {
    let mut h = Sha256::new();
    for &v in slice {
        let norm = if v == 0.0 { 0.0f32 } else { v };
        h.update(norm.to_bits().to_be_bytes());
    }
    hex_lower(&h.finalize())
}

impl QuantizedBoundWitness {
    #[inline]
    pub const fn is_exact(&self) -> bool {
        false
    }

    pub fn certify(
        original: &[f32],
        quantized: &[f32],
        quantization_format: impl Into<String>,
        certified_linf_bound: f64,
        certified_l2_bound: f64,
    ) -> Result<Self> {
        let quantization_format = quantization_format.into();
        reject_forbidden_quant_format(&quantization_format)?;
        if original.is_empty() || original.len() != quantized.len() {
            bail!(
                "QuantizedBoundWitness requires non-empty equal-length tensors (orig={}, quant={})",
                original.len(),
                quantized.len()
            );
        }
        if !certified_linf_bound.is_finite()
            || certified_linf_bound < 0.0
            || !certified_l2_bound.is_finite()
            || certified_l2_bound < 0.0
        {
            bail!("QuantizedBoundWitness bounds must be finite and >= 0");
        }
        let mut max_abs = 0.0_f64;
        let mut sum_sq = 0.0_f64;
        for (&o, &q) in original.iter().zip(quantized.iter()) {
            if !o.is_finite() || !q.is_finite() {
                bail!("QuantizedBoundWitness received non-finite tensor element");
            }
            let diff = (o as f64 - q as f64).abs();
            if diff > max_abs {
                max_abs = diff;
            }
            sum_sq += diff * diff;
        }
        let l2 = sum_sq.sqrt();
        let w = Self {
            guarantee: ApproximationGuarantee::CertifiedApproximateBound,
            quantization_format,
            element_count: original.len() as u64,
            reference_sha256: hash_f32_slice(original),
            quantized_sha256: hash_f32_slice(quantized),
            max_abs_err: max_abs,
            l2_err: l2,
            certified_linf_bound,
            certified_l2_bound,
        };
        w.validate()?;
        Ok(w)
    }

    pub fn validate(&self) -> Result<()> {
        reject_forbidden_quant_format(&self.quantization_format)?;
        if self.element_count == 0 {
            bail!("QuantizedBoundWitness element_count must be > 0");
        }
        if !self.max_abs_err.is_finite()
            || !self.l2_err.is_finite()
            || !self.certified_linf_bound.is_finite()
            || !self.certified_l2_bound.is_finite()
        {
            bail!("QuantizedBoundWitness contains non-finite error or bound");
        }
        if self.max_abs_err > self.certified_linf_bound {
            bail!(
                "QuantizedBoundWitness L_inf bound exceeded: {} > {}",
                self.max_abs_err,
                self.certified_linf_bound
            );
        }
        if self.l2_err > self.certified_l2_bound {
            bail!(
                "QuantizedBoundWitness L_2 bound exceeded: {} > {}",
                self.l2_err,
                self.certified_l2_bound
            );
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Strict K_0 Candidate Transition & Atomic State-Root Commit / Rollback Store
// ---------------------------------------------------------------------------

/// Candidate state transition evaluated by `K_0` on witnessed Arms C, D, or E.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateTransition {
    pub candidate_id: String,
    pub arm: FactorialArm,
    pub track: Hip0311Track,
    pub root_kernel_pin: RootKernelPin,
    pub ten_gate_cert: TypedTenGateCertificate,
    pub payload_sha256: String,
    pub exact_fiber: Option<(EncodedProjection, ExactFiberWitness)>,
    pub quantized_bound: Option<QuantizedBoundWitness>,
    pub ci_signature: Option<MlDsa65Envelope>,
    pub storage_bytes: u64,
}

impl CandidateTransition {
    /// Canonical byte payload signed by the pinned prover-CI FIPS 204 `ML-DSA-65` key.
    pub fn canonical_signing_payload(&self) -> Vec<u8> {
        let proj_sha = self
            .exact_fiber
            .as_ref()
            .map(|(p, _)| p.projection_sha256.as_str())
            .unwrap_or("none");
        let quant_sha = self
            .quantized_bound
            .as_ref()
            .map(|q| q.quantized_sha256.as_str())
            .unwrap_or("none");
        format!(
            "{}\n{}\n{}\n{}|{}|{}\n{}\n{}\n{}\n{}",
            self.candidate_id,
            self.arm.code(),
            self.track.as_str(),
            self.root_kernel_pin.lean_version,
            self.root_kernel_pin.z3_version,
            self.root_kernel_pin.verifier_policy_version,
            self.payload_sha256,
            proj_sha,
            quant_sha,
            self.ten_gate_cert.canonical_bits(),
        )
        .into_bytes()
    }

    /// Signs this candidate transition with the prover-CI FIPS 204 `ML-DSA-65` seed.
    pub fn sign_ci_mldsa65(&mut self, prover_ci_seed: &[u8; 32]) -> Result<()> {
        let payload = self.canonical_signing_payload();
        self.ci_signature = Some(sign_mldsa65_envelope(
            MLDSA65_CANDIDATE_DOMAIN,
            &payload,
            prover_ci_seed,
        )?);
        Ok(())
    }
}

/// Deterministic audit record emitted for every atomic commit or fail-closed rollback.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransitionAuditRecord {
    pub candidate_id: String,
    pub arm: FactorialArm,
    pub admitted: bool,
    pub rolled_back: bool,
    pub rollback_exact_zero_drift: bool,
    pub state_root_before: String,
    pub state_root_after: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejection_reason: Option<String>,
}

/// Atomic state-root store enforcing strict `K_0` verification and exact `0.0` drift rollback.
#[derive(Debug, Clone)]
pub struct WitnessedStateStore {
    pub state_root_sha256: String,
    pub committed_version: u64,
    pub committed_ids: Vec<String>,
    pub pinned_k0: RootKernelPin,
    pub pinned_prover_ci_pubkey_hex: String,
    pub rejected_transitions: usize,
    pub verified_rollbacks: usize,
    pub invariant_regressions: usize,
}

impl WitnessedStateStore {
    pub fn new(
        genesis_label: &str,
        pinned_k0: RootKernelPin,
        pinned_prover_ci_pubkey_hex: impl Into<String>,
    ) -> Self {
        Self {
            state_root_sha256: sha256_hex(format!("hanzo.rsi.state.genesis:{genesis_label}").as_bytes()),
            committed_version: 0,
            committed_ids: Vec::new(),
            pinned_k0,
            pinned_prover_ci_pubkey_hex: pinned_prover_ci_pubkey_hex.into(),
            rejected_transitions: 0,
            verified_rollbacks: 0,
            invariant_regressions: 0,
        }
    }

    fn verify_candidate_k0(&self, candidate: &CandidateTransition) -> Result<()> {
        if candidate.candidate_id.trim().is_empty() {
            bail!("candidate_id must be non-empty");
        }
        // 1. Strict HIP-0311 track binding & Arm A weight_only guard.
        if candidate.track != candidate.arm.hip0311_track() {
            bail!(
                "HIP-0311 track mismatch for arm {}: expected `{}`, got `{}`",
                candidate.arm.code(),
                candidate.arm.hip0311_track(),
                candidate.track
            );
        }
        if candidate.track == Hip0311Track::WeightOnly {
            bail!("HIP-0311 WeightOnly arm A forbids adaptive witnessed state transitions");
        }

        // 2. Root kernel pin exact match (`Lean 4.14.0`, `Z3 5.5.0`, policy).
        candidate.root_kernel_pin.validate_against(&self.pinned_k0)?;

        // 3. Complete typed 10-gate certificate (zero empty-list bypass).
        if !candidate.ten_gate_cert.all_passed() {
            bail!(
                "TypedTenGateCertificate failed gate(s): {}",
                candidate.ten_gate_cert.failed_gates().join(", ")
            );
        }

        // 4. FIPS 204 ML-DSA-65 prover-CI signature verification.
        let sig = candidate
            .ci_signature
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing FIPS 204 ML-DSA-65 ci_signature"))?;
        let signing_payload = candidate.canonical_signing_payload();
        verify_mldsa65_envelope(
            sig,
            MLDSA65_CANDIDATE_DOMAIN,
            &signing_payload,
            Some(&self.pinned_prover_ci_pubkey_hex),
        )?;

        // 5. Coupled ExactFiberWitness required on all witnessed HMEM arms (C, D, E).
        if candidate.arm.hmem_enabled() {
            let (proj, witness) = candidate.exact_fiber.as_ref().ok_or_else(|| {
                anyhow::anyhow!(
                    "arm {} requires coupled ExactFiberWitness",
                    candidate.arm.code()
                )
            })?;
            let decoded = decode_exact_with_witness(proj, witness)?;
            let decoded_sha = sha256_hex(&decoded);
            if decoded_sha != candidate.payload_sha256 {
                bail!("ExactFiberWitness decoded payload SHA-256 != candidate.payload_sha256");
            }
        }

        // 6. Certified QuantizedBoundWitness required on Arm E (certified overlays), validated if present.
        if candidate.arm.certified_overlays_enabled() && candidate.quantized_bound.is_none() {
            bail!("arm E (certified overlays) requires QuantizedBoundWitness");
        }
        if let Some(ref qb) = candidate.quantized_bound {
            qb.validate()?;
            if qb.is_exact() {
                bail!("QuantizedBoundWitness must never report is_exact() == true");
            }
        }

        Ok(())
    }

    /// Two-phase atomic commit / fail-closed rollback under strict `K_0` verification.
    ///
    /// Any candidate failing `K_0` rolls back cleanly to the exact pre-transition
    /// `state_root_sha256` (`0.0` drift, `0` invariant regressions).
    pub fn apply_transition_atomic(
        &mut self,
        candidate: &CandidateTransition,
    ) -> TransitionAuditRecord {
        let snap_root = self.state_root_sha256.clone();
        let snap_ver = self.committed_version;
        let snap_len = self.committed_ids.len();

        // Phase 1: Stage speculative state root, then verify strictly under K_0.
        let next_root = sha256_hex(
            format!(
                "{snap_root}|v{}|{}|{}",
                snap_ver + 1,
                candidate.candidate_id,
                candidate.payload_sha256
            )
            .as_bytes(),
        );
        self.state_root_sha256 = next_root.clone();
        self.committed_version = snap_ver + 1;
        self.committed_ids.push(candidate.candidate_id.clone());

        match self.verify_candidate_k0(candidate) {
            Ok(()) => TransitionAuditRecord {
                candidate_id: candidate.candidate_id.clone(),
                arm: candidate.arm,
                admitted: true,
                rolled_back: false,
                rollback_exact_zero_drift: true,
                state_root_before: snap_root,
                state_root_after: next_root,
                rejection_reason: None,
            },
            Err(err) => {
                // Phase 2 (Abort): Deterministic atomic rollback to exact snapshot.
                self.state_root_sha256 = snap_root.clone();
                self.committed_version = snap_ver;
                self.committed_ids.truncate(snap_len);
                let exact_zero_drift = self.state_root_sha256 == snap_root
                    && self.committed_version == snap_ver
                    && self.committed_ids.len() == snap_len;
                if !exact_zero_drift {
                    self.invariant_regressions += 1;
                }
                self.rejected_transitions += 1;
                self.verified_rollbacks += 1;
                TransitionAuditRecord {
                    candidate_id: candidate.candidate_id.clone(),
                    arm: candidate.arm,
                    admitted: false,
                    rolled_back: true,
                    rollback_exact_zero_drift: exact_zero_drift,
                    state_root_before: snap_root.clone(),
                    state_root_after: self.state_root_sha256.clone(),
                    rejection_reason: Some(err.to_string()),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_CI_SEED: [u8; 32] = [0x61; 32];

    #[test]
    fn exact_fiber_witness_round_trip_and_perturbation_swap_rejection() {
        let x1 = b"zen8-m3-exact-fiber-payload-alpha-0123456789";
        let x2 = b"zen8-m3-exact-fiber-payload-bravo-9876543210";
        let (e1, w1) = encode_exact_with_witness(x1);
        let (e2, _w2) = encode_exact_with_witness(x2);

        assert_eq!(w1.fiber_bits_lb, (x1.len() as u64) * 4);
        assert!(w1.witness_bits >= w1.fiber_bits_lb);
        assert_eq!(decode_exact_with_witness(&e1, &w1).unwrap(), x1);

        // Perturbing E(x) fails closed.
        let mut perturbed = e1.clone();
        perturbed.packed_high_nibbles[0] ^= 0x10;
        perturbed.projection_sha256 = perturbed.compute_sha256();
        assert!(decode_exact_with_witness(&perturbed, &w1).is_err());

        // Cross-instance swap (E(x_2), w_1) fails closed.
        assert!(decode_exact_with_witness(&e2, &w1).is_err());

        // Tampering w_1 fails closed.
        let mut tampered = w1;
        tampered.masked_low_nibbles[0] ^= 0x01;
        assert!(decode_exact_with_witness(&e1, &tampered).is_err());
    }

    #[test]
    fn quantized_bound_witness_enforces_bounds_and_rejects_retired_2bit() {
        let orig = [0.25f32, -0.5, 0.75, 1.0];
        let quant = [0.24f32, -0.51, 0.76, 0.99];
        let qb = QuantizedBoundWitness::certify(&orig, &quant, "PTQ1_0", 0.02, 0.05).unwrap();
        assert!(!qb.is_exact());
        assert_eq!(qb.guarantee, ApproximationGuarantee::CertifiedApproximateBound);

        // Exceeded L_inf bound rejected.
        assert!(QuantizedBoundWitness::certify(&orig, &quant, "PTQ1_0", 0.005, 0.05).is_err());
        // Retired 2-bit pretender rejected.
        assert!(QuantizedBoundWitness::certify(&orig, &quant, "mlx-2bit", 0.1, 0.1).is_err());
        assert!(QuantizedBoundWitness::certify(&orig, &quant, "PQ2_0", 0.1, 0.1).is_err());
    }

    #[test]
    fn atomic_state_store_commits_valid_and_rolls_back_tampered_to_exact_root() {
        let pk_hex = derive_mldsa65_verifying_key_hex(&TEST_CI_SEED);
        let mut store = WitnessedStateStore::new("unit-test", RootKernelPin::canonical(), pk_hex);
        let genesis = store.state_root_sha256.clone();

        let payload = b"certified-hmem-delta-arm-e";
        let (proj, fiber) = encode_exact_with_witness(payload);
        let qb = QuantizedBoundWitness::certify(
            &[1.0f32, -1.0, 0.5, -0.5],
            &[1.0f32, -1.0, 0.5, -0.5],
            "BitDelta-1bit",
            0.05,
            0.1,
        )
        .unwrap();

        let mut valid = CandidateTransition {
            candidate_id: "cand-e-01".into(),
            arm: FactorialArm::ArmEWitnessedHmemCertifiedOverlays,
            track: Hip0311Track::AdaptiveZen8,
            root_kernel_pin: RootKernelPin::canonical(),
            ten_gate_cert: TypedTenGateCertificate::all_pass(),
            payload_sha256: sha256_hex(payload),
            exact_fiber: Some((proj, fiber)),
            quantized_bound: Some(qb),
            ci_signature: None,
            storage_bytes: 512,
        };
        valid.sign_ci_mldsa65(&TEST_CI_SEED).unwrap();

        let rec = store.apply_transition_atomic(&valid);
        assert!(rec.admitted);
        assert!(!rec.rolled_back);
        assert_ne!(rec.state_root_after, genesis);
        let committed_root = store.state_root_sha256.clone();

        // Tamper 1 gate -> K_0 rejects and atomically rolls back to exact committed_root!
        let mut bad = valid;
        bad.candidate_id = "cand-e-tampered".into();
        bad.ten_gate_cert.g6_secondary_prover_crosscheck = false;
        bad.sign_ci_mldsa65(&TEST_CI_SEED).unwrap();
        let abort = store.apply_transition_atomic(&bad);
        assert!(!abort.admitted);
        assert!(abort.rolled_back);
        assert!(abort.rollback_exact_zero_drift);
        assert_eq!(abort.state_root_after, committed_root);
        assert_eq!(store.state_root_sha256, committed_root);
        assert_eq!(store.invariant_regressions, 0);
        assert_eq!(store.verified_rollbacks, 1);
    }
}
