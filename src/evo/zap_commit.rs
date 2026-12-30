//! Pure-binary ZAP v2 (`0x5C` / `0x5D`) uniform-subspace delta commitment codec and
//! blocking Unix domain socket client for `hanzo-evo commit` ↔ `hanzod.zap.sock`.
//!
//! Zero JSON, zero HTTP, zero environment variable reads, and zero async runtime overhead
//! on the wire — byte-for-byte identical to `hanzoai/node/daemon/src/si_at_home_zap.rs`.
//!
//! # Wire Envelope (24-byte `ZAP\0` v2 header + pure binary payload)
//! - `[0..4]`  : `b"ZAP\0"` magic
//! - `[4..6]`  : `u16 LE = 2` (ZAP wire version 2)
//! - `[6..8]`  : `u16 LE = (op << 8)` (`0x5C` request / `0x5D` response)
//! - `[8..12]` : `u32 LE = 16` (root offset)
//! - `[12..16]`: `u32 LE = 24 + payload.len()` (total frame size)
//! - `[16..20]`: `u32 LE = if payload.is_empty() { 0 } else { 8 }` (payload relative offset)
//! - `[20..24]`: `u32 LE = payload.len()` (payload byte length)
//! - `[24..]`  : pure binary payload (big-endian integers, raw `[u8; 32]` digests,
//!   `u16 BE` length-prefixed UTF-8 strings)
//!
//! Stream framing over Unix domain socket: `[u32 BE frame_len][frame]`.

#![deny(warnings)]

use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::rsi::poui::{validate_node_id, validate_wallet_address};
use crate::rsi::zap_wire::{decode_zap_raw, encode_zap_raw, parse_hex_digest32};
use crate::wsp::math::hex_encode;

use super::ops::AggregateMethod;
use super::safetensors::{
    sha256_bytes_32, verify_64b_alignment, write_bytes_atomic, SafetensorsFile,
};
use super::{HANZO_MAINNET_CHAIN_ID, POUI_SETTLEMENT_CONTRACT};

/// Canonical 4-byte ZAP wire magic.
pub const ZAP_MAGIC: &[u8; 4] = b"ZAP\0";
/// ZAP wire version 2.
pub const ZAP_WIRE_VERSION_2: u16 = 2;
/// Fixed ZAP frame header size in bytes (root offset).
pub const ZAP_HEADER_SIZE: usize = 16;
/// Fixed root payload descriptor slot size (`[u32 LE rel_off][u32 LE len]`).
pub const ZAP_ROOT_SLOT_SIZE: usize = 8;
/// Minimum valid binary ZAP v2 envelope size (`16 + 8 = 24` bytes).
pub const ZAP_ENVELOPE_SIZE: usize = ZAP_HEADER_SIZE + ZAP_ROOT_SLOT_SIZE;
/// Maximum allowed stream frame size (64 MiB, matching `hanzod` `ZAP_MAX_FRAME_SIZE`).
pub const ZAP_MAX_FRAME_SIZE: u32 = 64 << 20;

/// Pure-binary ZAP v2 opcode for uniform-subspace delta commit request (`0x5C`).
pub const OP_EVO_COMMIT_REQ: u16 = 0x5C;
/// Pure-binary ZAP v2 opcode for uniform-subspace delta commit response (`0x5D`).
pub const OP_EVO_COMMIT_RESP: u16 = 0x5D;

/// Binary status codes matching `hanzoai/node/daemon/src/si_at_home_zap.rs`.
pub const STATUS_OK: u8 = 0;
pub const STATUS_INVALID_INPUT: u8 = 1;
pub const STATUS_SLASHED: u8 = 2;
pub const STATUS_DUPLICATE_REPLAY: u8 = 3;
pub const STATUS_SPOT_CHECK_FAILED: u8 = 4;
pub const STATUS_WALLET_MISMATCH: u8 = 5;
pub const STATUS_ZERO_REWARD: u8 = 6;
pub const STATUS_UNAVAILABLE: u8 = 7;
pub const STATUS_MALFORMED: u8 = 8;

/// Maximum permitted orthogonal projection leakage in parts-per-million (`10 ppm = 1e-5`).
pub const MAX_ORTHO_LEAK_PPM: u32 = 10;

/// Default minimum cosine similarity trust threshold in basis points (`2500 bps = 0.25`).
pub const DEFAULT_MIN_COSINE_TRUST_BPS: i16 = 2500;

/// Canonical Hanzo L1 Mainnet `EvoEpochRegistry` contract address.
pub const EVO_EPOCH_REGISTRY_CONTRACT: &str = "0xb5A54Dd0488906Ea8214822d2110d29bB3a348Ac";

/// Domain separation prefix matching `hanzoai/node/daemon/src/evo_mining.rs::EVO_CONTRIBUTION_DOMAIN`.
pub const EVO_CONTRIBUTION_DOMAIN: &[u8] = b"hanzo:evo:subspace-contribution:v1\0";

/// Default read/write timeout for blocking Unix socket ZAP exchanges.
pub const DEFAULT_ZAP_IO_TIMEOUT: Duration = Duration::from_secs(30);

/// Human-readable label for a binary ZAP status code.
pub const fn status_label(status: u8) -> &'static str {
    match status {
        STATUS_OK => "ok",
        STATUS_INVALID_INPUT => "invalid_input",
        STATUS_SLASHED => "slashed",
        STATUS_DUPLICATE_REPLAY => "duplicate_replay",
        STATUS_SPOT_CHECK_FAILED => "spot_check_failed",
        STATUS_WALLET_MISMATCH => "wallet_mismatch",
        STATUS_ZERO_REWARD => "zero_reward",
        STATUS_UNAVAILABLE => "unavailable",
        STATUS_MALFORMED => "malformed",
        _ => "unknown",
    }
}

/// Encode `(op, payload)` into the exact 24-byte `ZAP\0` v2 binary envelope
/// matching `hanzoai/node/daemon/src/si_at_home_zap.rs::encode_frame` byte-for-byte.
pub fn encode_zap_frame(op: u16, payload: &[u8]) -> Result<Vec<u8>> {
    encode_zap_raw(op, payload)
}

/// Decode and validate a 24-byte `ZAP\0` v2 binary envelope, returning `(op, payload_slice)`.
pub fn decode_zap_frame(raw: &[u8]) -> Result<(u16, &[u8])> {
    decode_zap_raw(raw)
}

// ---------------------------------------------------------------------------
// Big-endian binary reader/writer primitives
// ---------------------------------------------------------------------------

struct BinReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize, field: &'static str) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| anyhow!("ZAP payload offset overflow reading '{field}'"))?;
        if end > self.buf.len() {
            bail!(
                "truncated ZAP payload reading '{field}': need {n} bytes at offset {}, len={}",
                self.pos,
                self.buf.len()
            );
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self, field: &'static str) -> Result<u8> {
        Ok(self.take(1, field)?[0])
    }

    fn read_u16_be(&mut self, field: &'static str) -> Result<u16> {
        let b = self.take(2, field)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    fn read_i16_be(&mut self, field: &'static str) -> Result<i16> {
        let b = self.take(2, field)?;
        Ok(i16::from_be_bytes([b[0], b[1]]))
    }

    fn read_u32_be(&mut self, field: &'static str) -> Result<u32> {
        let b = self.take(4, field)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64_be(&mut self, field: &'static str) -> Result<u64> {
        let b = self.take(8, field)?;
        Ok(u64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_bytes32(&mut self, field: &'static str) -> Result<[u8; 32]> {
        let b = self.take(32, field)?;
        b.try_into()
            .map_err(|_| anyhow!("failed to copy 32-byte digest for '{field}'"))
    }

    fn read_str(&mut self, field: &'static str) -> Result<String> {
        let len = usize::from(self.read_u16_be(field)?);
        let bytes = self.take(len, field)?;
        std::str::from_utf8(bytes)
            .with_context(|| format!("invalid UTF-8 in ZAP field '{field}'"))
            .map(str::to_owned)
    }

    fn ensure_exhausted(&self, msg: &'static str) -> Result<()> {
        if self.pos != self.buf.len() {
            bail!(
                "trailing {} byte(s) in {msg} payload (consumed {}, total {})",
                self.buf.len() - self.pos,
                self.pos,
                self.buf.len()
            );
        }
        Ok(())
    }
}

fn push_str_be(out: &mut Vec<u8>, s: &str, field: &'static str) -> Result<()> {
    let len = u16::try_from(s.len())
        .map_err(|_| anyhow!("ZAP field '{field}' length {} exceeds u16::MAX", s.len()))?;
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

// ---------------------------------------------------------------------------
// Canonical commitment digest (bit-identical to hanzod evo_mining.rs)
// ---------------------------------------------------------------------------

/// Compute the canonical domain-separated SHA-256 contribution commitment digest,
/// matching `hanzoai/node/daemon/src/evo_mining.rs::canonical_commitment_digest` byte-for-byte.
#[allow(clippy::too_many_arguments)]
pub fn canonical_commitment_digest(
    node_id: &str,
    wallet_address: &str,
    parent_epoch_id: u64,
    base_backbone_sha256: &[u8; 32],
    parent_delta_sha256: &[u8; 32],
    delta_sha256: &[u8; 32],
    tensor_count: usize,
    expert_diff_count: u32,
    ortho_leak_ppm: u32,
    verifier_receipt_hash: &[u8; 32],
    pq_attestation_hash: &[u8; 32],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(EVO_CONTRIBUTION_DOMAIN);
    h.update((node_id.len() as u32).to_be_bytes());
    h.update(node_id.as_bytes());
    h.update((wallet_address.len() as u32).to_be_bytes());
    h.update(wallet_address.as_bytes());
    h.update(parent_epoch_id.to_be_bytes());
    h.update(base_backbone_sha256);
    h.update(parent_delta_sha256);
    h.update(delta_sha256);
    h.update((tensor_count as u64).to_be_bytes());
    h.update(expert_diff_count.to_be_bytes());
    h.update(ortho_leak_ppm.to_be_bytes());
    h.update(verifier_receipt_hash);
    h.update(pq_attestation_hash);
    h.finalize().into()
}

// ---------------------------------------------------------------------------
// 0x5C (`OP_EVO_COMMIT_REQ`) & 0x5D (`OP_EVO_COMMIT_RESP`) wire structs
// ---------------------------------------------------------------------------

/// `0x5C` (`OP_EVO_COMMIT_REQ`) pure-binary uniform-subspace delta commitment request.
///
/// Payload layout (197 fixed bytes + `node_id.len()` + `wallet_address.len()`), matching
/// `hanzoai/node/daemon/src/si_at_home_zap.rs:1153` byte-for-byte:
/// - `[0..8]`     `parent_epoch_id: u64 BE`
/// - `[8..10]`    `tensor_count: u16 BE`
/// - `[10..14]`   `expert_diff_count: u32 BE`
/// - `[14..18]`   `ortho_leak_ppm: u32 BE`
/// - `[18..20]`   `cosine_trust_bps: i16 BE`
/// - `[20..21]`   `aggregation_method: u8` (`0`=TrimmedMean, `1`=Krum, `2`=TiesRobust)
/// - `[21..29]`   `verified_tokens: u64 BE`
/// - `[29..33]`   `verified_rollouts_passed: u32 BE`
/// - `[33..65]`   `base_backbone_sha256: [u8; 32]`
/// - `[65..97]`   `parent_delta_sha256: [u8; 32]`
/// - `[97..129]`  `delta_sha256: [u8; 32]`
/// - `[129..161]` `verifier_receipt_hash: [u8; 32]`
/// - `[161..193]` `pq_attestation_hash: [u8; 32]`
/// - `[193..]`    `u16 BE len + node_id`, `u16 BE len + wallet_address`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvoCommitRequest {
    pub parent_epoch_id: u64,
    pub tensor_count: u16,
    pub expert_diff_count: u32,
    pub ortho_leak_ppm: u32,
    pub cosine_trust_bps: i16,
    pub aggregation_method: u8,
    pub verified_tokens: u64,
    pub verified_rollouts_passed: u32,
    pub base_backbone_sha256: [u8; 32],
    pub parent_delta_sha256: [u8; 32],
    pub delta_sha256: [u8; 32],
    pub verifier_receipt_hash: [u8; 32],
    pub pq_attestation_hash: [u8; 32],
    pub node_id: String,
    pub wallet_address: String,
}

impl EvoCommitRequest {
    /// Fixed byte size excluding variable-length `node_id` and `wallet_address` bytes
    /// (includes the two `u16 BE` length prefixes).
    pub const FIXED_PAYLOAD_BYTES: usize = 197;

    /// Encode into the pure-binary `0x5C` payload bytes.
    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(
            Self::FIXED_PAYLOAD_BYTES + self.node_id.len() + self.wallet_address.len(),
        );
        out.extend_from_slice(&self.parent_epoch_id.to_be_bytes());
        out.extend_from_slice(&self.tensor_count.to_be_bytes());
        out.extend_from_slice(&self.expert_diff_count.to_be_bytes());
        out.extend_from_slice(&self.ortho_leak_ppm.to_be_bytes());
        out.extend_from_slice(&self.cosine_trust_bps.to_be_bytes());
        out.push(self.aggregation_method);
        out.extend_from_slice(&self.verified_tokens.to_be_bytes());
        out.extend_from_slice(&self.verified_rollouts_passed.to_be_bytes());
        out.extend_from_slice(&self.base_backbone_sha256);
        out.extend_from_slice(&self.parent_delta_sha256);
        out.extend_from_slice(&self.delta_sha256);
        out.extend_from_slice(&self.verifier_receipt_hash);
        out.extend_from_slice(&self.pq_attestation_hash);
        push_str_be(&mut out, &self.node_id, "node_id")?;
        push_str_be(&mut out, &self.wallet_address, "wallet_address")?;
        Ok(out)
    }

    /// Decode a pure-binary `0x5C` payload, failing closed on truncation, invalid UTF-8,
    /// or trailing bytes.
    pub fn decode(payload: &[u8]) -> Result<Self> {
        let mut r = BinReader::new(payload);
        let parent_epoch_id = r.read_u64_be("parent_epoch_id")?;
        let tensor_count = r.read_u16_be("tensor_count")?;
        let expert_diff_count = r.read_u32_be("expert_diff_count")?;
        let ortho_leak_ppm = r.read_u32_be("ortho_leak_ppm")?;
        let cosine_trust_bps = r.read_i16_be("cosine_trust_bps")?;
        let aggregation_method = r.read_u8("aggregation_method")?;
        let verified_tokens = r.read_u64_be("verified_tokens")?;
        let verified_rollouts_passed = r.read_u32_be("verified_rollouts_passed")?;
        let base_backbone_sha256 = r.read_bytes32("base_backbone_sha256")?;
        let parent_delta_sha256 = r.read_bytes32("parent_delta_sha256")?;
        let delta_sha256 = r.read_bytes32("delta_sha256")?;
        let verifier_receipt_hash = r.read_bytes32("verifier_receipt_hash")?;
        let pq_attestation_hash = r.read_bytes32("pq_attestation_hash")?;
        let node_id = r.read_str("node_id")?;
        let wallet_address = r.read_str("wallet_address")?;
        r.ensure_exhausted("EvoCommitRequest")?;
        Ok(Self {
            parent_epoch_id,
            tensor_count,
            expert_diff_count,
            ortho_leak_ppm,
            cosine_trust_bps,
            aggregation_method,
            verified_tokens,
            verified_rollouts_passed,
            base_backbone_sha256,
            parent_delta_sha256,
            delta_sha256,
            verifier_receipt_hash,
            pq_attestation_hash,
            node_id,
            wallet_address,
        })
    }

    /// Wrap this request inside a 24-byte `ZAP\0` v2 frame with opcode `0x5C`.
    pub fn to_frame(&self) -> Result<Vec<u8>> {
        encode_zap_frame(OP_EVO_COMMIT_REQ, &self.encode()?)
    }

    /// Decode and verify opcode `0x5C` from a complete `ZAP\0` v2 binary frame.
    pub fn from_frame(frame: &[u8]) -> Result<Self> {
        let (op, payload) = decode_zap_frame(frame)?;
        if op != OP_EVO_COMMIT_REQ {
            bail!(
                "unexpected ZAP opcode 0x{op:02X} for EvoCommitRequest (expected 0x{OP_EVO_COMMIT_REQ:02X})"
            );
        }
        Self::decode(payload)
    }

    /// Canonical SHA-256 commitment digest matching `hanzod` `evo_mining::canonical_commitment_digest`.
    pub fn canonical_digest(&self) -> [u8; 32] {
        canonical_commitment_digest(
            &self.node_id,
            &self.wallet_address,
            self.parent_epoch_id,
            &self.base_backbone_sha256,
            &self.parent_delta_sha256,
            &self.delta_sha256,
            usize::from(self.tensor_count),
            self.expert_diff_count,
            self.ortho_leak_ppm,
            &self.verifier_receipt_hash,
            &self.pq_attestation_hash,
        )
    }
}

/// `0x5D` (`OP_EVO_COMMIT_RESP`) pure-binary uniform-subspace delta commitment response.
///
/// Payload layout (76 fixed bytes + `reject_reason.len()`), matching
/// `hanzoai/node/daemon/src/si_at_home_zap.rs:1249` byte-for-byte:
/// - `[0..1]`   `status: u8`
/// - `[1..2]`   `accepted: u8` (`0` or `1`)
/// - `[2..34]`  `contribution_digest: [u8; 32]`
/// - `[34..66]` `receipt_digest: [u8; 32]`
/// - `[66..74]` `reward_micro_units: u64 BE`
/// - `[74..]`   `u16 BE len + reject_reason`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvoCommitResponse {
    pub status: u8,
    pub accepted: bool,
    pub contribution_digest: [u8; 32],
    pub receipt_digest: [u8; 32],
    pub reward_micro_units: u64,
    pub reject_reason: String,
}

impl EvoCommitResponse {
    /// Fixed byte size excluding variable-length `reject_reason` bytes
    /// (includes the `u16 BE` length prefix).
    pub const FIXED_PAYLOAD_BYTES: usize = 76;

    /// Construct a fail-closed error response.
    pub fn error(status: u8, reject_reason: impl Into<String>) -> Self {
        Self {
            status,
            accepted: false,
            contribution_digest: [0u8; 32],
            receipt_digest: [0u8; 32],
            reward_micro_units: 0,
            reject_reason: reject_reason.into(),
        }
    }

    /// Construct a fail-closed rejected commitment response carrying the contribution digest.
    pub fn rejected(
        status: u8,
        contribution_digest: [u8; 32],
        reject_reason: impl Into<String>,
    ) -> Self {
        Self {
            status,
            accepted: false,
            contribution_digest,
            receipt_digest: [0u8; 32],
            reward_micro_units: 0,
            reject_reason: reject_reason.into(),
        }
    }

    /// Encode into the pure-binary `0x5D` payload bytes.
    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(Self::FIXED_PAYLOAD_BYTES + self.reject_reason.len());
        out.push(self.status);
        out.push(u8::from(self.accepted));
        out.extend_from_slice(&self.contribution_digest);
        out.extend_from_slice(&self.receipt_digest);
        out.extend_from_slice(&self.reward_micro_units.to_be_bytes());
        push_str_be(&mut out, &self.reject_reason, "reject_reason")?;
        Ok(out)
    }

    /// Decode a pure-binary `0x5D` payload, failing closed on invalid boolean byte (`> 1`),
    /// truncation, invalid UTF-8, or trailing bytes.
    pub fn decode(payload: &[u8]) -> Result<Self> {
        let mut r = BinReader::new(payload);
        let status = r.read_u8("status")?;
        let accepted_raw = r.read_u8("accepted")?;
        if accepted_raw > 1 {
            bail!("invalid EvoCommitResponse accepted byte {accepted_raw} (expected 0 or 1)");
        }
        let contribution_digest = r.read_bytes32("contribution_digest")?;
        let receipt_digest = r.read_bytes32("receipt_digest")?;
        let reward_micro_units = r.read_u64_be("reward_micro_units")?;
        let reject_reason = r.read_str("reject_reason")?;
        r.ensure_exhausted("EvoCommitResponse")?;
        Ok(Self {
            status,
            accepted: accepted_raw == 1,
            contribution_digest,
            receipt_digest,
            reward_micro_units,
            reject_reason,
        })
    }

    /// Wrap this response inside a 24-byte `ZAP\0` v2 frame with opcode `0x5D`.
    pub fn to_frame(&self) -> Result<Vec<u8>> {
        encode_zap_frame(OP_EVO_COMMIT_RESP, &self.encode()?)
    }

    /// Decode and verify opcode `0x5D` from a complete `ZAP\0` v2 binary frame.
    pub fn from_frame(frame: &[u8]) -> Result<Self> {
        let (op, payload) = decode_zap_frame(frame)?;
        if op != OP_EVO_COMMIT_RESP {
            bail!(
                "unexpected ZAP opcode 0x{op:02X} for EvoCommitResponse (expected 0x{OP_EVO_COMMIT_RESP:02X})"
            );
        }
        Self::decode(payload)
    }
}

// ---------------------------------------------------------------------------
// Blocking Unix Domain Socket transport (`[u32 BE frame_len][frame]`)
// ---------------------------------------------------------------------------

/// Write a `[u32 BE frame_len][frame]` pure-binary ZAP frame to a synchronous stream.
pub fn write_stream_frame<W: Write>(w: &mut W, frame: &[u8]) -> io::Result<()> {
    if frame.len() < ZAP_ENVELOPE_SIZE || frame.len() > ZAP_MAX_FRAME_SIZE as usize {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "ZAP frame length {} outside [{ZAP_ENVELOPE_SIZE}..={ZAP_MAX_FRAME_SIZE}]",
                frame.len()
            ),
        ));
    }
    let len = u32::try_from(frame.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "ZAP frame length overflow"))?;
    w.write_all(&len.to_be_bytes())?;
    w.write_all(frame)?;
    w.flush()
}

/// Read a `[u32 BE frame_len][frame]` pure-binary ZAP frame from a synchronous stream.
pub fn read_stream_frame<R: Read>(r: &mut R) -> io::Result<Vec<u8>> {
    let mut prefix = [0u8; 4];
    r.read_exact(&mut prefix)?;
    let frame_len = u32::from_be_bytes(prefix);
    if (frame_len as usize) < ZAP_ENVELOPE_SIZE || frame_len > ZAP_MAX_FRAME_SIZE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "invalid ZAP binary frame length {frame_len} (allowed {ZAP_ENVELOPE_SIZE}..={ZAP_MAX_FRAME_SIZE})"
            ),
        ));
    }
    let mut buf = vec![0u8; frame_len as usize];
    r.read_exact(&mut buf)?;
    Ok(buf)
}

/// Exchange a single pure-binary ZAP v2 request frame for a response frame over a Unix
/// domain socket with the default read/write timeout ([`DEFAULT_ZAP_IO_TIMEOUT`]).
pub fn exchange_zap_frame(socket_path: &Path, frame: &[u8]) -> Result<Vec<u8>> {
    exchange_zap_frame_with_timeout(socket_path, frame, DEFAULT_ZAP_IO_TIMEOUT)
}

/// Exchange a single pure-binary ZAP v2 request frame for a response frame over a Unix
/// domain socket with an explicit read/write timeout.
#[cfg(unix)]
pub fn exchange_zap_frame_with_timeout(
    socket_path: &Path,
    frame: &[u8],
    timeout: Duration,
) -> Result<Vec<u8>> {
    use std::os::unix::net::UnixStream;

    if frame.len() < ZAP_ENVELOPE_SIZE || frame.len() > ZAP_MAX_FRAME_SIZE as usize {
        bail!(
            "ZAP frame length {} outside [{ZAP_ENVELOPE_SIZE}..={ZAP_MAX_FRAME_SIZE}]",
            frame.len()
        );
    }
    let mut stream = UnixStream::connect(socket_path).with_context(|| {
        format!(
            "failed to connect to ZAP Unix socket '{}'",
            socket_path.display()
        )
    })?;
    stream
        .set_read_timeout(Some(timeout))
        .context("failed to set ZAP Unix socket read timeout")?;
    stream
        .set_write_timeout(Some(timeout))
        .context("failed to set ZAP Unix socket write timeout")?;

    write_stream_frame(&mut stream, frame).with_context(|| {
        format!(
            "failed to write ZAP frame ({} bytes) to '{}'",
            frame.len(),
            socket_path.display()
        )
    })?;
    let resp = read_stream_frame(&mut stream).with_context(|| {
        format!(
            "failed to read ZAP response frame from '{}'",
            socket_path.display()
        )
    })?;
    Ok(resp)
}

#[cfg(not(unix))]
pub fn exchange_zap_frame_with_timeout(
    socket_path: &Path,
    _frame: &[u8],
    _timeout: Duration,
) -> Result<Vec<u8>> {
    bail!(
        "Unix domain socket ZAP transport is unsupported on this platform (socket '{}')",
        socket_path.display()
    )
}

// ---------------------------------------------------------------------------
// High-level `hanzo-evo commit` execution
// ---------------------------------------------------------------------------

/// Configuration for `hanzo-evo commit`.
#[derive(Debug, Clone)]
pub struct EvoCommitConfig {
    pub delta_path: PathBuf,
    pub node_id: String,
    pub wallet: String,
    pub parent_epoch: u64,
    pub base_sha: String,
    pub parent_sha: String,
    pub ortho_leak_ppm: u32,
    pub cosine_trust_bps: i16,
    pub method: AggregateMethod,
    pub verified_tokens: Option<u64>,
    pub verified_rollouts: u32,
    pub verifier_receipt_sha: String,
    pub pq_attestation_sha: String,
    pub socket: Option<PathBuf>,
    pub dry_run_frame_out: Option<PathBuf>,
}

/// Canonical JSON summary emitted by `hanzo-evo commit`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvoCommitReport {
    pub op: String,
    pub dry_run: bool,
    pub accepted: bool,
    pub status: u8,
    pub status_label: String,
    pub contribution_digest: String,
    pub receipt_digest: String,
    pub reward_micro_units: u64,
    pub reject_reason: String,
    pub delta_path: String,
    pub delta_sha256: String,
    pub tensor_count: u16,
    pub expert_diff_count: u32,
    pub parent_epoch_id: u64,
    pub ortho_leak_ppm: u32,
    pub cosine_trust_bps: i16,
    pub aggregation_method: AggregateMethod,
    pub verified_tokens: u64,
    pub verified_rollouts_passed: u32,
    pub frame_bytes: usize,
    pub frame_sha256: String,
    pub dry_run_frame_path: Option<String>,
    pub socket_path: Option<String>,
    pub chain_id: u64,
    pub settlement_contract: String,
    pub evo_epoch_registry: String,
}

fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    sha256_bytes_32(bytes)
}

/// Validate delta & commit parameters, encode pure-binary ZAP `0x5C` frame, optionally write
/// raw frame to `--dry-run-frame-out`, and/or exchange `0x5C -> 0x5D` over `--socket`.
pub fn commit_delta(cfg: &EvoCommitConfig) -> Result<EvoCommitReport> {
    if cfg.socket.is_none() && cfg.dry_run_frame_out.is_none() {
        bail!("commit requires --socket <path> and/or --dry-run-frame-out <path>");
    }

    // 1. Validate identity & numeric bounds (fail-closed).
    validate_node_id(&cfg.node_id)
        .map_err(|e| anyhow!("invalid --node-id '{}': {e}", cfg.node_id))?;
    validate_wallet_address(&cfg.wallet)
        .map_err(|e| anyhow!("invalid --wallet '{}': {e}", cfg.wallet))?;
    if cfg.ortho_leak_ppm > MAX_ORTHO_LEAK_PPM {
        bail!(
            "fail-closed: --ortho-leak-ppm {} exceeds maximum allowed ({MAX_ORTHO_LEAK_PPM})",
            cfg.ortho_leak_ppm
        );
    }
    if !(-10_000..=10_000).contains(&cfg.cosine_trust_bps) {
        bail!(
            "fail-closed: --cosine-trust-bps {} outside valid range [-10000, 10000]",
            cfg.cosine_trust_bps
        );
    }

    // 2. Parse & validate all 32-byte SHA-256 hex digests.
    let base_backbone_sha256 = parse_hex_digest32(&cfg.base_sha, "base-sha")?;
    if base_backbone_sha256 == [0u8; 32] {
        bail!("fail-closed: --base-sha must be non-zero");
    }
    let parent_delta_sha256 = parse_hex_digest32(&cfg.parent_sha, "parent-sha")?;
    if parent_delta_sha256 == [0u8; 32] {
        bail!("fail-closed: --parent-sha must be non-zero");
    }
    let verifier_receipt_hash =
        parse_hex_digest32(&cfg.verifier_receipt_sha, "verifier-receipt-sha")?;
    let pq_attestation_hash = parse_hex_digest32(&cfg.pq_attestation_sha, "pq-attestation-sha")?;

    // 3. Read & strictly verify delta `.safetensors` (64B aligned, 0 routed experts, finite FP32).
    let raw_delta = fs::read(&cfg.delta_path).with_context(|| {
        format!(
            "failed to read delta safetensors file '{}'",
            cfg.delta_path.display()
        )
    })?;
    if !verify_64b_alignment(&raw_delta).with_context(|| {
        format!(
            "failed to verify 64-byte alignment of '{}'",
            cfg.delta_path.display()
        )
    })? {
        bail!(
            "fail-closed: delta '{}' is not 64-byte aligned",
            cfg.delta_path.display()
        );
    }
    let (st, delta_sha256) = if raw_delta.len() >= 262_144 {
        let (st_res, digest) = std::thread::scope(|s| {
            let hash_handle = s.spawn(|| sha256_bytes(&raw_delta));
            let st_res = SafetensorsFile::from_bytes(&raw_delta);
            let digest = hash_handle
                .join()
                .expect("commit_delta sha256 worker panicked");
            (st_res, digest)
        });
        let st = st_res.with_context(|| {
            format!(
                "fail-closed: delta '{}' failed safetensors/routed-expert/finiteness validation",
                cfg.delta_path.display()
            )
        })?;
        (st, digest)
    } else {
        let st = SafetensorsFile::from_bytes(&raw_delta).with_context(|| {
            format!(
                "fail-closed: delta '{}' failed safetensors/routed-expert/finiteness validation",
                cfg.delta_path.display()
            )
        })?;
        (st, sha256_bytes(&raw_delta))
    };
    if st.tensors.is_empty() {
        bail!(
            "fail-closed: delta '{}' contains zero tensors",
            cfg.delta_path.display()
        );
    }
    let tensor_count = u16::try_from(st.tensors.len()).map_err(|_| {
        anyhow!(
            "delta tensor count {} exceeds u16::MAX",
            st.tensors.len()
        )
    })?;
    let verified_tokens = cfg
        .verified_tokens
        .unwrap_or_else(|| (st.total_params() as u64).max(1));

    // 4. Construct pure-binary 0x5C request and encode 24B ZAP\0 v2 frame.
    let req = EvoCommitRequest {
        parent_epoch_id: cfg.parent_epoch,
        tensor_count,
        expert_diff_count: 0,
        ortho_leak_ppm: cfg.ortho_leak_ppm,
        cosine_trust_bps: cfg.cosine_trust_bps,
        aggregation_method: cfg.method.to_wire(),
        verified_tokens,
        verified_rollouts_passed: cfg.verified_rollouts,
        base_backbone_sha256,
        parent_delta_sha256,
        delta_sha256,
        verifier_receipt_hash,
        pq_attestation_hash,
        node_id: cfg.node_id.clone(),
        wallet_address: cfg.wallet.clone(),
    };
    let req_frame = req.to_frame()?;
    let frame_sha256 = hex_encode(&sha256_bytes(&req_frame));
    let expected_contribution_digest = req.canonical_digest();

    let dry_run_frame_path = if let Some(ref out_path) = cfg.dry_run_frame_out {
        write_bytes_atomic(out_path, &req_frame)?;
        Some(out_path.display().to_string())
    } else {
        None
    };

    // 5. Exchange 0x5C -> 0x5D over Unix socket if configured; otherwise return dry-run report.
    if let Some(ref socket_path) = cfg.socket {
        let resp_frame = exchange_zap_frame(socket_path, &req_frame)?;
        let resp = EvoCommitResponse::from_frame(&resp_frame)?;
        if resp.accepted && resp.status != STATUS_OK {
            bail!(
                "fail-closed: inconsistent 0x5D response (accepted=true with non-zero status={})",
                resp.status
            );
        }
        Ok(EvoCommitReport {
            op: "commit".to_string(),
            dry_run: false,
            accepted: resp.accepted,
            status: resp.status,
            status_label: status_label(resp.status).to_string(),
            contribution_digest: hex_encode(&resp.contribution_digest),
            receipt_digest: hex_encode(&resp.receipt_digest),
            reward_micro_units: resp.reward_micro_units,
            reject_reason: resp.reject_reason,
            delta_path: cfg.delta_path.display().to_string(),
            delta_sha256: hex_encode(&delta_sha256),
            tensor_count,
            expert_diff_count: 0,
            parent_epoch_id: cfg.parent_epoch,
            ortho_leak_ppm: cfg.ortho_leak_ppm,
            cosine_trust_bps: cfg.cosine_trust_bps,
            aggregation_method: cfg.method,
            verified_tokens,
            verified_rollouts_passed: cfg.verified_rollouts,
            frame_bytes: req_frame.len(),
            frame_sha256,
            dry_run_frame_path,
            socket_path: Some(socket_path.display().to_string()),
            chain_id: HANZO_MAINNET_CHAIN_ID,
            settlement_contract: POUI_SETTLEMENT_CONTRACT.to_string(),
            evo_epoch_registry: EVO_EPOCH_REGISTRY_CONTRACT.to_string(),
        })
    } else {
        Ok(EvoCommitReport {
            op: "commit".to_string(),
            dry_run: true,
            accepted: false,
            status: STATUS_OK,
            status_label: "dry_run".to_string(),
            contribution_digest: hex_encode(&expected_contribution_digest),
            receipt_digest: hex_encode(&[0u8; 32]),
            reward_micro_units: 0,
            reject_reason: String::new(),
            delta_path: cfg.delta_path.display().to_string(),
            delta_sha256: hex_encode(&delta_sha256),
            tensor_count,
            expert_diff_count: 0,
            parent_epoch_id: cfg.parent_epoch,
            ortho_leak_ppm: cfg.ortho_leak_ppm,
            cosine_trust_bps: cfg.cosine_trust_bps,
            aggregation_method: cfg.method,
            verified_tokens,
            verified_rollouts_passed: cfg.verified_rollouts,
            frame_bytes: req_frame.len(),
            frame_sha256,
            dry_run_frame_path,
            socket_path: None,
            chain_id: HANZO_MAINNET_CHAIN_ID,
            settlement_contract: POUI_SETTLEMENT_CONTRACT.to_string(),
            evo_epoch_registry: EVO_EPOCH_REGISTRY_CONTRACT.to_string(),
        })
    }
}
