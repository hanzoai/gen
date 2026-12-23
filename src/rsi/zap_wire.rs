//! Pure Binary ZAP (`0x50–0x5B`, ZERO JSON, ZERO HTTP) wire protocol & async client
//! for `hanzo-gen ↔ hanzod.zap.sock` (and `zap://` TCP).
//!
//! Enables `hanzo-gen` to submit [`PouiSettlementSubmission`]s (`PouiWorkReceipt`s),
//! Mugen [`SlashInstruction`]s, and [`PromotionBundle`]s directly to `hanzod` over
//! raw 24-byte `ZAP\0` v2 binary envelopes framed with `[u32 BE frame_len]` — byte-for-byte
//! identical to `hanzod`'s `quasar_zap::encode_zap_raw` and `socket.rs` stream framing.
//!
//! # Wire Envelope (24-byte `ZAP\0` v2 header + payload)
//! - `[0..4]`  : `b"ZAP\0"` magic
//! - `[4..6]`  : `u16 LE = 2` (protocol version)
//! - `[6..8]`  : `u16 LE = (op << 8)` (opcode in high byte)
//! - `[8..12]` : `u32 LE = 16` (root offset)
//! - `[12..16]`: `u32 LE = 24 + payload.len()` (total frame size)
//! - `[16..20]`: `u32 LE = if payload.is_empty() { 0 } else { 8 }` (var slot relative offset)
//! - `[20..24]`: `u32 LE = payload.len()` (payload byte length)
//! - `[24..]`  : raw binary payload (big-endian integers, raw `[u8; 32]` digests,
//!   `u16 BE` length-prefixed UTF-8 strings)

use std::io;
#[cfg(unix)]
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpStream;
#[cfg(unix)]
use tokio::net::UnixStream;

use crate::rsi::poui::{validate_node_id, PouiSettlementSubmission, PouiWorkClass, PouiWorkReceipt};
use crate::rsi::publish::{
    is_zero_digest, normalize_sha256_digest, MarketAssetKind, PromotionBundle,
};
use crate::wsp::math::hex_encode;
use crate::wsp::mugen_guard::SlashInstruction;
use crate::zap::{ZapAddr, MAX_FRAME};

/// 4-byte `ZAP\0` frame magic.
pub const ZAP_MAGIC: &[u8; 4] = b"ZAP\0";
/// ZAP binary envelope version (`2`).
pub const ZAP_VERSION: u16 = 2;
/// Fixed root offset (`16`).
pub const ZAP_ROOT_OFFSET: usize = 16;
/// Fixed 24-byte `ZAP\0` v2 envelope header (`16` header + `8` single var slot).
pub const ZAP_ENVELOPE_LEN: usize = 24;
/// Maximum allowed raw binary ZAP frame size in bytes (matches `crate::zap::MAX_FRAME`).
pub const MAX_ZAP_FRAME: u32 = MAX_FRAME;
/// Default RPC timeout for [`SiZapClient`].
pub const DEFAULT_SI_ZAP_TIMEOUT: Duration = Duration::from_secs(30);

/// Canonical status byte indicating success on SI ZAP responses.
pub const ZAP_SI_STATUS_OK: u8 = 0;

/// Guard-step telemetry flag bit 0: foreground game / fullscreen 3D app active.
pub const GUARD_FLAG_GAME_FOREGROUND: u8 = 0x01;
/// Guard-step telemetry flag bit 1: external AC wall power connected.
pub const GUARD_FLAG_AC_POWER_CONNECTED: u8 = 0x02;

// ---------------------------------------------------------------------------
// Opcodes (0x50–0x5B)
// ---------------------------------------------------------------------------

/// Query SI @ Home daemon status (empty payload).
pub const ZAP_OP_SI_STATUS: u16 = 0x50;
/// Response to [`ZAP_OP_SI_STATUS`].
pub const ZAP_OP_SI_STATUS_RESP: u16 = 0x51;

/// Bind a node ID and payout wallet address on the daemon.
pub const ZAP_OP_SI_BIND: u16 = 0x52;
/// Response to [`ZAP_OP_SI_BIND`].
pub const ZAP_OP_SI_BIND_RESP: u16 = 0x53;

/// Advance the daemon's `<1s` game-preemptive `IdleGpuGuard` state machine.
pub const ZAP_OP_SI_GUARD_STEP: u16 = 0x54;
/// Response to [`ZAP_OP_SI_GUARD_STEP`].
pub const ZAP_OP_SI_GUARD_STEP_RESP: u16 = 0x55;

/// Submit a verified PoUI work receipt (`PouiSettlementSubmission`).
pub const ZAP_OP_SI_RECEIPT: u16 = 0x56;
/// Response to [`ZAP_OP_SI_RECEIPT`].
pub const ZAP_OP_SI_RECEIPT_RESP: u16 = 0x57;

/// Submit a Mugen/OGP adversarial `SlashInstruction` (`PouiSettlement.slashNode`).
pub const ZAP_OP_SI_SLASH: u16 = 0x58;
/// Response to [`ZAP_OP_SI_SLASH`].
pub const ZAP_OP_SI_SLASH_RESP: u16 = 0x59;

/// Submit a verified RSI capability `PromotionBundle` (`Market.sol` + `ResidentRegistry`).
pub const ZAP_OP_SI_PROMOTE: u16 = 0x5A;
/// Response to [`ZAP_OP_SI_PROMOTE`].
pub const ZAP_OP_SI_PROMOTE_RESP: u16 = 0x5B;

/// Returns `true` when `op` is in the pure binary SI ZAP opcode range (`0x50..=0x5B`).
pub const fn is_si_opcode(op: u16) -> bool {
    op >= ZAP_OP_SI_STATUS && op <= ZAP_OP_SI_PROMOTE_RESP
}

// ---------------------------------------------------------------------------
// 24-byte ZAP\0 v2 envelope encode/decode & [u32 BE len] stream framing
// ---------------------------------------------------------------------------

/// Encode `(op, payload)` into the exact 24-byte `ZAP\0` v2 binary envelope
/// (byte-for-byte identical to `hanzod`'s `quasar_zap::encode_zap_raw`).
pub fn encode_zap_raw(op: u16, payload: &[u8]) -> Result<Vec<u8>> {
    if op > 0x00FF {
        bail!("ZAP opcode 0x{op:04x} exceeds 8-bit frame type field");
    }
    let total_len = ZAP_ENVELOPE_LEN
        .checked_add(payload.len())
        .ok_or_else(|| anyhow!("ZAP frame size overflow"))?;
    if total_len > MAX_ZAP_FRAME as usize {
        bail!("ZAP frame size {total_len} exceeds MAX_ZAP_FRAME ({MAX_ZAP_FRAME})");
    }

    let mut frame = Vec::with_capacity(total_len);
    frame.extend_from_slice(ZAP_MAGIC); // [0..4]
    frame.extend_from_slice(&ZAP_VERSION.to_le_bytes()); // [4..6] = 2u16 LE
    frame.extend_from_slice(&(op << 8).to_le_bytes()); // [6..8] = (op << 8) LE
    frame.extend_from_slice(&(ZAP_ROOT_OFFSET as u32).to_le_bytes()); // [8..12] = 16u32 LE
    frame.extend_from_slice(&(total_len as u32).to_le_bytes()); // [12..16] = 24 + payload.len()
    let rel: u32 = if payload.is_empty() { 0 } else { 8 };
    frame.extend_from_slice(&rel.to_le_bytes()); // [16..20] = 0 or 8
    frame.extend_from_slice(&(payload.len() as u32).to_le_bytes()); // [20..24] = payload.len()
    frame.extend_from_slice(payload); // [24..]
    Ok(frame)
}

/// Decode and validate a 24-byte `ZAP\0` v2 binary envelope, returning `(op, payload_slice)`.
///
/// Fails closed on bad magic, unsupported version, invalid root/size/slot geometry,
/// truncation, trailing bytes, or oversize frames.
pub fn decode_zap_raw(frame: &[u8]) -> Result<(u16, &[u8])> {
    if frame.len() < ZAP_ENVELOPE_LEN {
        bail!(
            "truncated ZAP frame: {} bytes (minimum {ZAP_ENVELOPE_LEN})",
            frame.len()
        );
    }
    if frame.len() > MAX_ZAP_FRAME as usize {
        bail!(
            "oversize ZAP frame: {} bytes (maximum {MAX_ZAP_FRAME})",
            frame.len()
        );
    }
    if &frame[0..4] != ZAP_MAGIC {
        bail!("invalid ZAP frame magic");
    }
    let version = u16::from_le_bytes([frame[4], frame[5]]);
    if version != ZAP_VERSION {
        bail!("unsupported ZAP envelope version {version} (expected {ZAP_VERSION})");
    }
    let flags = u16::from_le_bytes([frame[6], frame[7]]);
    if (flags & 0x00FF) != 0 {
        bail!("unexpected non-zero low flags byte in ZAP header: 0x{flags:04x}");
    }
    let op = flags >> 8;

    let root = u32::from_le_bytes([frame[8], frame[9], frame[10], frame[11]]) as usize;
    if root != ZAP_ROOT_OFFSET {
        bail!("invalid ZAP root offset {root} (expected {ZAP_ROOT_OFFSET})");
    }
    let total_size = u32::from_le_bytes([frame[12], frame[13], frame[14], frame[15]]) as usize;
    if total_size != frame.len() {
        bail!(
            "ZAP frame size header mismatch: header={total_size}, actual={}",
            frame.len()
        );
    }

    let rel = u32::from_le_bytes([frame[16], frame[17], frame[18], frame[19]]) as usize;
    let payload_len = u32::from_le_bytes([frame[20], frame[21], frame[22], frame[23]]) as usize;

    if payload_len == 0 {
        if rel != 0 || total_size != ZAP_ENVELOPE_LEN {
            bail!(
                "invalid empty ZAP payload slot (rel={rel}, len={payload_len}, total_size={total_size})"
            );
        }
        return Ok((op, &[]));
    }

    if rel != 8 {
        bail!("invalid ZAP payload relative offset {rel} (expected 8)");
    }
    let end = ZAP_ENVELOPE_LEN
        .checked_add(payload_len)
        .ok_or_else(|| anyhow!("ZAP payload length overflow"))?;
    if end != total_size {
        bail!(
            "ZAP payload length mismatch: 24 + {payload_len} != total_size {total_size}"
        );
    }

    Ok((op, &frame[ZAP_ENVELOPE_LEN..end]))
}

/// Write a length-prefixed binary ZAP frame (`[u32 BE frame_len][frame]`) to an async stream.
pub async fn write_zap_frame<W: AsyncWrite + Unpin>(w: &mut W, frame: &[u8]) -> io::Result<()> {
    if frame.len() < ZAP_ENVELOPE_LEN || frame.len() > MAX_ZAP_FRAME as usize {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "ZAP frame length {} outside [{ZAP_ENVELOPE_LEN}..={MAX_ZAP_FRAME}]",
                frame.len()
            ),
        ));
    }
    w.write_all(&(frame.len() as u32).to_be_bytes()).await?;
    w.write_all(frame).await?;
    w.flush().await
}

/// Read one `[u32 BE frame_len][frame]` from an async stream.
///
/// Returns `Ok(None)` only on clean EOF at a frame boundary (zero prefix bytes read).
/// Truncated headers/bodies, frames `< 24` bytes, and frames `> MAX_ZAP_FRAME` fail closed.
pub async fn read_zap_frame<R: AsyncRead + Unpin>(r: &mut R) -> io::Result<Option<Vec<u8>>> {
    let mut len_buf = [0u8; 4];
    let first = r.read(&mut len_buf[..1]).await?;
    if first == 0 {
        return Ok(None);
    }
    r.read_exact(&mut len_buf[1..]).await?;
    let frame_len = u32::from_be_bytes(len_buf);
    if (frame_len as usize) < ZAP_ENVELOPE_LEN || frame_len > MAX_ZAP_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "ZAP frame length {frame_len} outside [{ZAP_ENVELOPE_LEN}..={MAX_ZAP_FRAME}]"
            ),
        ));
    }
    let mut buf = vec![0u8; frame_len as usize];
    r.read_exact(&mut buf).await?;
    Ok(Some(buf))
}

// ---------------------------------------------------------------------------
// Primitive big-endian binary reader/writer & enum tag codecs
// ---------------------------------------------------------------------------

struct BinWriter {
    buf: Vec<u8>,
}

impl BinWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    fn push_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    fn push_bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }

    fn push_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }

    fn push_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }

    fn push_u128(&mut self, v: u128) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }

    fn push_digest32(&mut self, digest: &[u8; 32]) {
        self.buf.extend_from_slice(digest);
    }

    fn push_str_u16(&mut self, s: &str, field: &'static str) -> Result<()> {
        let len = u16::try_from(s.len())
            .map_err(|_| anyhow!("ZAP field '{field}' length {} exceeds u16::MAX", s.len()))?;
        self.buf.extend_from_slice(&len.to_be_bytes());
        self.buf.extend_from_slice(s.as_bytes());
        Ok(())
    }

    fn finish(self) -> Vec<u8> {
        self.buf
    }
}

struct BinReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize, field: &'static str) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| anyhow!("ZAP decode overflow at field '{field}'"))?;
        if end > self.buf.len() {
            bail!(
                "truncated ZAP payload at field '{field}': need {n} bytes, only {} remaining",
                self.buf.len().saturating_sub(self.pos)
            );
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self, field: &'static str) -> Result<u8> {
        Ok(self.take(1, field)?[0])
    }

    fn read_bool(&mut self, field: &'static str) -> Result<bool> {
        match self.read_u8(field)? {
            0 => Ok(false),
            1 => Ok(true),
            other => bail!("invalid boolean byte {other} for ZAP field '{field}' (expected 0|1)"),
        }
    }

    fn read_u16(&mut self, field: &'static str) -> Result<u16> {
        let b = self.take(2, field)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self, field: &'static str) -> Result<u32> {
        let b = self.take(4, field)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self, field: &'static str) -> Result<u64> {
        let b = self.take(8, field)?;
        Ok(u64::from_be_bytes(b.try_into().unwrap()))
    }

    fn read_u128(&mut self, field: &'static str) -> Result<u128> {
        let b = self.take(16, field)?;
        Ok(u128::from_be_bytes(b.try_into().unwrap()))
    }

    fn read_digest32(&mut self, field: &'static str) -> Result<[u8; 32]> {
        let b = self.take(32, field)?;
        let mut out = [0u8; 32];
        out.copy_from_slice(b);
        Ok(out)
    }

    fn read_str_u16(&mut self, field: &'static str) -> Result<String> {
        let len = self.read_u16(field)? as usize;
        let bytes = self.take(len, field)?;
        let s = std::str::from_utf8(bytes)
            .map_err(|e| anyhow!("invalid UTF-8 in ZAP field '{field}': {e}"))?;
        Ok(s.to_owned())
    }

    fn finish(self) -> Result<()> {
        if self.pos != self.buf.len() {
            bail!(
                "trailing bytes in ZAP payload: consumed {} of {} bytes",
                self.pos,
                self.buf.len()
            );
        }
        Ok(())
    }
}

/// Decode a 64-char hex digest (with optional `0x` prefix) into raw `[u8; 32]`.
pub fn parse_hex_digest32(raw: &str, field: &'static str) -> Result<[u8; 32]> {
    let norm = normalize_sha256_digest(raw)
        .with_context(|| format!("invalid 32-byte hex digest for '{field}'"))?;
    let bytes = norm.as_bytes();
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = hex_nibble(bytes[2 * i])?;
        let lo = hex_nibble(bytes[2 * i + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => bail!("invalid hex digit '{}'", b as char),
    }
}

/// Map [`PouiWorkClass`] to its wire ordinal (`0..=3`).
pub const fn poui_work_class_to_u8(work_class: PouiWorkClass) -> u8 {
    work_class.solidity_enum_index()
}

/// Map a wire ordinal (`0..=3`) back to [`PouiWorkClass`].
pub fn poui_work_class_from_u8(tag: u8) -> Result<PouiWorkClass> {
    match tag {
        0 => Ok(PouiWorkClass::OpenInference),
        1 => Ok(PouiWorkClass::RlvrRolloutVerify),
        2 => Ok(PouiWorkClass::BlindEval),
        3 => Ok(PouiWorkClass::NullspaceDeltaStep),
        other => bail!("invalid PoUI work_class tag {other} (expected 0..=3)"),
    }
}

/// Map [`MarketAssetKind`] to its wire ordinal (`0..=6`).
pub const fn market_asset_kind_to_u8(kind: MarketAssetKind) -> u8 {
    match kind {
        MarketAssetKind::Hmem => 0,
        MarketAssetKind::Agent => 1,
        MarketAssetKind::Expert => 2,
        MarketAssetKind::Dataset => 3,
        MarketAssetKind::Skill => 4,
        MarketAssetKind::Nft => 5,
        MarketAssetKind::Compute => 6,
    }
}

/// Map a wire ordinal (`0..=6`) back to [`MarketAssetKind`].
pub fn market_asset_kind_from_u8(tag: u8) -> Result<MarketAssetKind> {
    match tag {
        0 => Ok(MarketAssetKind::Hmem),
        1 => Ok(MarketAssetKind::Agent),
        2 => Ok(MarketAssetKind::Expert),
        3 => Ok(MarketAssetKind::Dataset),
        4 => Ok(MarketAssetKind::Skill),
        5 => Ok(MarketAssetKind::Nft),
        6 => Ok(MarketAssetKind::Compute),
        other => bail!("invalid MarketAssetKind tag {other} (expected 0..=6)"),
    }
}

fn expect_opcode(frame: &[u8], expected: u16) -> Result<&[u8]> {
    let (op, payload) = decode_zap_raw(frame)?;
    if op != expected {
        bail!("unexpected ZAP opcode 0x{op:02x} (expected 0x{expected:02x})");
    }
    Ok(payload)
}

// ---------------------------------------------------------------------------
// 0x50 / 0x51: SI Status
// ---------------------------------------------------------------------------

/// `0x50` SI status request (empty payload).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SiStatusRequest;

impl SiStatusRequest {
    pub fn encode_payload(&self) -> Vec<u8> {
        Vec::new()
    }

    pub fn decode_payload(payload: &[u8]) -> Result<Self> {
        if !payload.is_empty() {
            bail!(
                "ZAP_OP_SI_STATUS (0x50) expects empty payload, got {} bytes",
                payload.len()
            );
        }
        Ok(Self)
    }

    pub fn encode_frame(&self) -> Result<Vec<u8>> {
        encode_zap_raw(ZAP_OP_SI_STATUS, &[])
    }

    pub fn decode_frame(frame: &[u8]) -> Result<Self> {
        let payload = expect_opcode(frame, ZAP_OP_SI_STATUS)?;
        Self::decode_payload(payload)
    }
}

/// `0x51` SI status response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SiStatusResponse {
    pub status: u8,
    pub chain_id: u32,
    pub hw_class: u8,
    pub gpu_backend: u8,
    pub model_tier: u8,
    pub guard_state: u8,
    pub flags: u8,
    pub max_temp_c: u8,
    pub effective_memory_mib: u64,
    pub last_preemption_ms: u64,
    pub total_receipts: u64,
    pub total_micro_units: u64,
    pub pending_settlements: u32,
    pub open_inf_micro: u64,
    pub rlvr_micro: u64,
    pub blind_eval_micro: u64,
    pub nullspace_micro: u64,
    pub node_id: String,
    pub bound_wallet: String,
    pub relay_endpoint: String,
}

impl SiStatusResponse {
    pub fn is_ok(&self) -> bool {
        self.status == ZAP_SI_STATUS_OK
    }

    pub fn encode_payload(&self) -> Result<Vec<u8>> {
        let mut w = BinWriter::with_capacity(
            85 + self.node_id.len() + self.bound_wallet.len() + self.relay_endpoint.len(),
        );
        w.push_u8(self.status);
        w.push_u32(self.chain_id);
        w.push_u8(self.hw_class);
        w.push_u8(self.gpu_backend);
        w.push_u8(self.model_tier);
        w.push_u8(self.guard_state);
        w.push_u8(self.flags);
        w.push_u8(self.max_temp_c);
        w.push_u64(self.effective_memory_mib);
        w.push_u64(self.last_preemption_ms);
        w.push_u64(self.total_receipts);
        w.push_u64(self.total_micro_units);
        w.push_u32(self.pending_settlements);
        w.push_u64(self.open_inf_micro);
        w.push_u64(self.rlvr_micro);
        w.push_u64(self.blind_eval_micro);
        w.push_u64(self.nullspace_micro);
        w.push_str_u16(&self.node_id, "node_id")?;
        w.push_str_u16(&self.bound_wallet, "bound_wallet")?;
        w.push_str_u16(&self.relay_endpoint, "relay_endpoint")?;
        Ok(w.finish())
    }

    pub fn decode_payload(payload: &[u8]) -> Result<Self> {
        let mut r = BinReader::new(payload);
        let msg = Self {
            status: r.read_u8("status")?,
            chain_id: r.read_u32("chain_id")?,
            hw_class: r.read_u8("hw_class")?,
            gpu_backend: r.read_u8("gpu_backend")?,
            model_tier: r.read_u8("model_tier")?,
            guard_state: r.read_u8("guard_state")?,
            flags: r.read_u8("flags")?,
            max_temp_c: r.read_u8("max_temp_c")?,
            effective_memory_mib: r.read_u64("effective_memory_mib")?,
            last_preemption_ms: r.read_u64("last_preemption_ms")?,
            total_receipts: r.read_u64("total_receipts")?,
            total_micro_units: r.read_u64("total_micro_units")?,
            pending_settlements: r.read_u32("pending_settlements")?,
            open_inf_micro: r.read_u64("open_inf_micro")?,
            rlvr_micro: r.read_u64("rlvr_micro")?,
            blind_eval_micro: r.read_u64("blind_eval_micro")?,
            nullspace_micro: r.read_u64("nullspace_micro")?,
            node_id: r.read_str_u16("node_id")?,
            bound_wallet: r.read_str_u16("bound_wallet")?,
            relay_endpoint: r.read_str_u16("relay_endpoint")?,
        };
        r.finish()?;
        Ok(msg)
    }

    pub fn encode_frame(&self) -> Result<Vec<u8>> {
        encode_zap_raw(ZAP_OP_SI_STATUS_RESP, &self.encode_payload()?)
    }

    pub fn decode_frame(frame: &[u8]) -> Result<Self> {
        let payload = expect_opcode(frame, ZAP_OP_SI_STATUS_RESP)?;
        Self::decode_payload(payload)
    }
}

// ---------------------------------------------------------------------------
// 0x52 / 0x53: SI Bind Wallet
// ---------------------------------------------------------------------------

/// `0x52` SI node/wallet bind request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SiBindRequest {
    pub node_id: String,
    pub wallet_address: String,
}

impl SiBindRequest {
    pub fn encode_payload(&self) -> Result<Vec<u8>> {
        let mut w = BinWriter::with_capacity(4 + self.node_id.len() + self.wallet_address.len());
        w.push_str_u16(&self.node_id, "node_id")?;
        w.push_str_u16(&self.wallet_address, "wallet_address")?;
        Ok(w.finish())
    }

    pub fn decode_payload(payload: &[u8]) -> Result<Self> {
        let mut r = BinReader::new(payload);
        let msg = Self {
            node_id: r.read_str_u16("node_id")?,
            wallet_address: r.read_str_u16("wallet_address")?,
        };
        r.finish()?;
        Ok(msg)
    }

    pub fn encode_frame(&self) -> Result<Vec<u8>> {
        encode_zap_raw(ZAP_OP_SI_BIND, &self.encode_payload()?)
    }

    pub fn decode_frame(frame: &[u8]) -> Result<Self> {
        let payload = expect_opcode(frame, ZAP_OP_SI_BIND)?;
        Self::decode_payload(payload)
    }
}

/// `0x53` SI node/wallet bind response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SiBindResponse {
    pub status: u8,
    pub chain_id: u32,
    pub qr_uri: String,
    pub err_msg: String,
}

impl SiBindResponse {
    pub fn is_ok(&self) -> bool {
        self.status == ZAP_SI_STATUS_OK
    }

    pub fn encode_payload(&self) -> Result<Vec<u8>> {
        let mut w = BinWriter::with_capacity(9 + self.qr_uri.len() + self.err_msg.len());
        w.push_u8(self.status);
        w.push_u32(self.chain_id);
        w.push_str_u16(&self.qr_uri, "qr_uri")?;
        w.push_str_u16(&self.err_msg, "err_msg")?;
        Ok(w.finish())
    }

    pub fn decode_payload(payload: &[u8]) -> Result<Self> {
        let mut r = BinReader::new(payload);
        let msg = Self {
            status: r.read_u8("status")?,
            chain_id: r.read_u32("chain_id")?,
            qr_uri: r.read_str_u16("qr_uri")?,
            err_msg: r.read_str_u16("err_msg")?,
        };
        r.finish()?;
        Ok(msg)
    }

    pub fn encode_frame(&self) -> Result<Vec<u8>> {
        encode_zap_raw(ZAP_OP_SI_BIND_RESP, &self.encode_payload()?)
    }

    pub fn decode_frame(frame: &[u8]) -> Result<Self> {
        let payload = expect_opcode(frame, ZAP_OP_SI_BIND_RESP)?;
        Self::decode_payload(payload)
    }
}

// ---------------------------------------------------------------------------
// 0x54 / 0x55: SI IdleGpuGuard Step
// ---------------------------------------------------------------------------

/// `0x54` SI `IdleGpuGuard` telemetry step request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SiGuardStepRequest {
    /// Bitmask: `bit0 = game_foreground`, `bit1 = ac_power_connected`.
    pub flags: u8,
    pub gpu_temp_c: u8,
    pub now_ms: u64,
    pub preemption_elapsed_ms: u64,
}

impl SiGuardStepRequest {
    pub fn new(
        game_foreground: bool,
        ac_power_connected: bool,
        gpu_temp_c: u8,
        now_ms: u64,
        preemption_elapsed_ms: u64,
    ) -> Self {
        let mut flags = 0u8;
        if game_foreground {
            flags |= GUARD_FLAG_GAME_FOREGROUND;
        }
        if ac_power_connected {
            flags |= GUARD_FLAG_AC_POWER_CONNECTED;
        }
        Self {
            flags,
            gpu_temp_c,
            now_ms,
            preemption_elapsed_ms,
        }
    }

    pub fn game_foreground(&self) -> bool {
        (self.flags & GUARD_FLAG_GAME_FOREGROUND) != 0
    }

    pub fn ac_power_connected(&self) -> bool {
        (self.flags & GUARD_FLAG_AC_POWER_CONNECTED) != 0
    }

    pub fn encode_payload(&self) -> Vec<u8> {
        let mut w = BinWriter::with_capacity(18);
        w.push_u8(self.flags);
        w.push_u8(self.gpu_temp_c);
        w.push_u64(self.now_ms);
        w.push_u64(self.preemption_elapsed_ms);
        w.finish()
    }

    pub fn decode_payload(payload: &[u8]) -> Result<Self> {
        let mut r = BinReader::new(payload);
        let msg = Self {
            flags: r.read_u8("flags")?,
            gpu_temp_c: r.read_u8("gpu_temp_c")?,
            now_ms: r.read_u64("now_ms")?,
            preemption_elapsed_ms: r.read_u64("preemption_elapsed_ms")?,
        };
        r.finish()?;
        Ok(msg)
    }

    pub fn encode_frame(&self) -> Result<Vec<u8>> {
        encode_zap_raw(ZAP_OP_SI_GUARD_STEP, &self.encode_payload())
    }

    pub fn decode_frame(frame: &[u8]) -> Result<Self> {
        let payload = expect_opcode(frame, ZAP_OP_SI_GUARD_STEP)?;
        Self::decode_payload(payload)
    }
}

/// `0x55` SI `IdleGpuGuard` step response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SiGuardStepResponse {
    pub status: u8,
    pub action: u8,
    pub guard_state: u8,
    pub flags: u8,
    pub last_preemption_ms: u64,
}

impl SiGuardStepResponse {
    pub fn is_ok(&self) -> bool {
        self.status == ZAP_SI_STATUS_OK
    }

    pub fn encode_payload(&self) -> Vec<u8> {
        let mut w = BinWriter::with_capacity(12);
        w.push_u8(self.status);
        w.push_u8(self.action);
        w.push_u8(self.guard_state);
        w.push_u8(self.flags);
        w.push_u64(self.last_preemption_ms);
        w.finish()
    }

    pub fn decode_payload(payload: &[u8]) -> Result<Self> {
        let mut r = BinReader::new(payload);
        let msg = Self {
            status: r.read_u8("status")?,
            action: r.read_u8("action")?,
            guard_state: r.read_u8("guard_state")?,
            flags: r.read_u8("flags")?,
            last_preemption_ms: r.read_u64("last_preemption_ms")?,
        };
        r.finish()?;
        Ok(msg)
    }

    pub fn encode_frame(&self) -> Result<Vec<u8>> {
        encode_zap_raw(ZAP_OP_SI_GUARD_STEP_RESP, &self.encode_payload())
    }

    pub fn decode_frame(frame: &[u8]) -> Result<Self> {
        let payload = expect_opcode(frame, ZAP_OP_SI_GUARD_STEP_RESP)?;
        Self::decode_payload(payload)
    }
}

// ---------------------------------------------------------------------------
// 0x56 / 0x57: SI PoUI Work Receipt Submission
// ---------------------------------------------------------------------------

/// `0x56` SI PoUI work receipt submission request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SiReceiptRequest {
    /// Work class ordinal (`0..=3`, matching [`PouiWorkClass::solidity_enum_index`]).
    pub work_class: u8,
    pub spot_check_passed: bool,
    pub verified_tokens: u64,
    pub verified_rollouts_passed: u32,
    pub model_sha256: [u8; 32],
    pub input_digest: [u8; 32],
    pub output_digest: [u8; 32],
    pub spot_check_seed: [u8; 32],
    pub pq_attestation_hash: [u8; 32],
    pub expected_digest: [u8; 32],
    pub node_id: String,
    pub wallet_address: String,
}

impl SiReceiptRequest {
    /// Fail-closed zero-JSON conversion from a verified [`PouiSettlementSubmission`].
    pub fn from_submission(sub: &PouiSettlementSubmission) -> Result<Self> {
        if !sub.verify() {
            bail!("refusing to encode unverified or tampered PouiSettlementSubmission");
        }
        let r = &sub.receipt;
        Ok(Self {
            work_class: poui_work_class_to_u8(r.work_class),
            spot_check_passed: r.spot_check_passed,
            verified_tokens: r.verified_tokens,
            verified_rollouts_passed: r.verified_rollouts_passed,
            model_sha256: parse_hex_digest32(&r.model_sha256, "model_sha256")?,
            input_digest: parse_hex_digest32(&r.input_digest, "input_digest")?,
            output_digest: parse_hex_digest32(&r.output_digest, "output_digest")?,
            spot_check_seed: parse_hex_digest32(&r.spot_check_seed, "spot_check_seed")?,
            pq_attestation_hash: parse_hex_digest32(
                &sub.pq_attestation_hash,
                "pq_attestation_hash",
            )?,
            expected_digest: parse_hex_digest32(&sub.expected_digest, "expected_digest")?,
            node_id: r.node_id.clone(),
            wallet_address: r.wallet_address.clone(),
        })
    }

    /// Resolve `self.work_class` into [`PouiWorkClass`] fail-closed.
    pub fn work_class_enum(&self) -> Result<PouiWorkClass> {
        poui_work_class_from_u8(self.work_class)
    }

    /// Reconstruct and verify the canonical [`PouiWorkReceipt`] from this binary request.
    pub fn to_verified_receipt(&self) -> Result<PouiWorkReceipt> {
        let wc = self.work_class_enum()?;
        let receipt = PouiWorkReceipt::new_sealed(
            self.node_id.clone(),
            self.wallet_address.clone(),
            wc,
            hex_encode(&self.model_sha256),
            hex_encode(&self.input_digest),
            hex_encode(&self.output_digest),
            self.verified_tokens,
            self.verified_rollouts_passed,
            hex_encode(&self.spot_check_seed),
            self.spot_check_passed,
        )
        .map_err(|e| anyhow!("invalid PoUI receipt fields in ZAP frame: {e}"))?;

        let expected_hex = hex_encode(&self.expected_digest);
        if receipt.receipt_digest != expected_hex {
            bail!(
                "PoUI receipt digest mismatch: computed {}, expected {}",
                receipt.receipt_digest,
                expected_hex
            );
        }
        Ok(receipt)
    }

    pub fn encode_payload(&self) -> Result<Vec<u8>> {
        poui_work_class_from_u8(self.work_class)?;
        let mut w =
            BinWriter::with_capacity(210 + self.node_id.len() + self.wallet_address.len());
        w.push_u8(self.work_class);
        w.push_bool(self.spot_check_passed);
        w.push_u64(self.verified_tokens);
        w.push_u32(self.verified_rollouts_passed);
        w.push_digest32(&self.model_sha256);
        w.push_digest32(&self.input_digest);
        w.push_digest32(&self.output_digest);
        w.push_digest32(&self.spot_check_seed);
        w.push_digest32(&self.pq_attestation_hash);
        w.push_digest32(&self.expected_digest);
        w.push_str_u16(&self.node_id, "node_id")?;
        w.push_str_u16(&self.wallet_address, "wallet_address")?;
        Ok(w.finish())
    }

    pub fn decode_payload(payload: &[u8]) -> Result<Self> {
        let mut r = BinReader::new(payload);
        let work_class = r.read_u8("work_class")?;
        poui_work_class_from_u8(work_class)?;
        let msg = Self {
            work_class,
            spot_check_passed: r.read_bool("spot_check_passed")?,
            verified_tokens: r.read_u64("verified_tokens")?,
            verified_rollouts_passed: r.read_u32("verified_rollouts_passed")?,
            model_sha256: r.read_digest32("model_sha256")?,
            input_digest: r.read_digest32("input_digest")?,
            output_digest: r.read_digest32("output_digest")?,
            spot_check_seed: r.read_digest32("spot_check_seed")?,
            pq_attestation_hash: r.read_digest32("pq_attestation_hash")?,
            expected_digest: r.read_digest32("expected_digest")?,
            node_id: r.read_str_u16("node_id")?,
            wallet_address: r.read_str_u16("wallet_address")?,
        };
        r.finish()?;
        Ok(msg)
    }

    pub fn encode_frame(&self) -> Result<Vec<u8>> {
        encode_zap_raw(ZAP_OP_SI_RECEIPT, &self.encode_payload()?)
    }

    pub fn decode_frame(frame: &[u8]) -> Result<Self> {
        let payload = expect_opcode(frame, ZAP_OP_SI_RECEIPT)?;
        Self::decode_payload(payload)
    }
}

/// `0x57` SI PoUI work receipt submission response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SiReceiptResponse {
    pub status: u8,
    pub receipt_digest: [u8; 32],
    pub reward_micro_units: u64,
    pub reward_wei: u128,
    pub err_msg: String,
}

impl SiReceiptResponse {
    pub fn is_ok(&self) -> bool {
        self.status == ZAP_SI_STATUS_OK
    }

    pub fn encode_payload(&self) -> Result<Vec<u8>> {
        let mut w = BinWriter::with_capacity(59 + self.err_msg.len());
        w.push_u8(self.status);
        w.push_digest32(&self.receipt_digest);
        w.push_u64(self.reward_micro_units);
        w.push_u128(self.reward_wei);
        w.push_str_u16(&self.err_msg, "err_msg")?;
        Ok(w.finish())
    }

    pub fn decode_payload(payload: &[u8]) -> Result<Self> {
        let mut r = BinReader::new(payload);
        let msg = Self {
            status: r.read_u8("status")?,
            receipt_digest: r.read_digest32("receipt_digest")?,
            reward_micro_units: r.read_u64("reward_micro_units")?,
            reward_wei: r.read_u128("reward_wei")?,
            err_msg: r.read_str_u16("err_msg")?,
        };
        r.finish()?;
        Ok(msg)
    }

    pub fn encode_frame(&self) -> Result<Vec<u8>> {
        encode_zap_raw(ZAP_OP_SI_RECEIPT_RESP, &self.encode_payload()?)
    }

    pub fn decode_frame(frame: &[u8]) -> Result<Self> {
        let payload = expect_opcode(frame, ZAP_OP_SI_RECEIPT_RESP)?;
        Self::decode_payload(payload)
    }
}

// ---------------------------------------------------------------------------
// 0x58 / 0x59: SI Mugen Slash Instruction
// ---------------------------------------------------------------------------

/// `0x58` SI Mugen slash request (`PouiSettlement.slashNode`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SiSlashRequest {
    pub reason_hash: [u8; 32],
    pub node_id: String,
}

impl SiSlashRequest {
    /// Fail-closed zero-JSON conversion from a Mugen [`SlashInstruction`].
    pub fn from_slash_instruction(slash: &SlashInstruction) -> Result<Self> {
        validate_node_id(&slash.node_id)
            .map_err(|e| anyhow!("invalid node_id on SlashInstruction: {e}"))?;
        if slash.reason_hash == [0u8; 32] {
            bail!("SlashInstruction reason_hash must be non-zero");
        }
        let expected_hex = format!("0x{}", hex_encode(&slash.reason_hash));
        if slash.reason_hash_hex != expected_hex {
            bail!(
                "SlashInstruction reason_hash_hex mismatch: '{}' != '{expected_hex}'",
                slash.reason_hash_hex
            );
        }
        Ok(Self {
            reason_hash: slash.reason_hash,
            node_id: slash.node_id.clone(),
        })
    }

    pub fn encode_payload(&self) -> Result<Vec<u8>> {
        let mut w = BinWriter::with_capacity(34 + self.node_id.len());
        w.push_digest32(&self.reason_hash);
        w.push_str_u16(&self.node_id, "node_id")?;
        Ok(w.finish())
    }

    pub fn decode_payload(payload: &[u8]) -> Result<Self> {
        let mut r = BinReader::new(payload);
        let msg = Self {
            reason_hash: r.read_digest32("reason_hash")?,
            node_id: r.read_str_u16("node_id")?,
        };
        r.finish()?;
        Ok(msg)
    }

    pub fn encode_frame(&self) -> Result<Vec<u8>> {
        encode_zap_raw(ZAP_OP_SI_SLASH, &self.encode_payload()?)
    }

    pub fn decode_frame(frame: &[u8]) -> Result<Self> {
        let payload = expect_opcode(frame, ZAP_OP_SI_SLASH)?;
        Self::decode_payload(payload)
    }
}

/// `0x59` SI Mugen slash response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SiSlashResponse {
    pub status: u8,
    pub reason_hash: [u8; 32],
    pub err_msg: String,
}

impl SiSlashResponse {
    pub fn is_ok(&self) -> bool {
        self.status == ZAP_SI_STATUS_OK
    }

    pub fn encode_payload(&self) -> Result<Vec<u8>> {
        let mut w = BinWriter::with_capacity(35 + self.err_msg.len());
        w.push_u8(self.status);
        w.push_digest32(&self.reason_hash);
        w.push_str_u16(&self.err_msg, "err_msg")?;
        Ok(w.finish())
    }

    pub fn decode_payload(payload: &[u8]) -> Result<Self> {
        let mut r = BinReader::new(payload);
        let msg = Self {
            status: r.read_u8("status")?,
            reason_hash: r.read_digest32("reason_hash")?,
            err_msg: r.read_str_u16("err_msg")?,
        };
        r.finish()?;
        Ok(msg)
    }

    pub fn encode_frame(&self) -> Result<Vec<u8>> {
        encode_zap_raw(ZAP_OP_SI_SLASH_RESP, &self.encode_payload()?)
    }

    pub fn decode_frame(frame: &[u8]) -> Result<Self> {
        let payload = expect_opcode(frame, ZAP_OP_SI_SLASH_RESP)?;
        Self::decode_payload(payload)
    }
}

// ---------------------------------------------------------------------------
// 0x5A / 0x5B: SI RSI Promotion Bundle
// ---------------------------------------------------------------------------

/// `0x5A` SI promotion request (`Market.sol` + `hanzo-engine` `ResidentRegistry`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SiPromoteRequest {
    /// Marketplace asset kind ordinal (`0..=6`, matching [`MarketAssetKind::ALL`]).
    pub asset_kind: u8,
    pub content_sha256: [u8; 32],
    pub parent_sha256: [u8; 32],
    pub base_expert_bank_sha256: [u8; 32],
    pub max_overlay_bytes: u64,
    pub rollback_on_canary_fail: bool,
    pub sku_id: String,
    pub namespace: String,
}

impl SiPromoteRequest {
    /// Fail-closed zero-JSON conversion from a verified [`PromotionBundle`].
    pub fn from_promotion_bundle(bundle: &PromotionBundle) -> Result<Self> {
        // Enforce gate + manifest + overlay + bundle digest integrity fail-closed.
        if !bundle.gate.mugen_passed || !bundle.gate.eval_gate_passed || !bundle.gate.artifact_verified
        {
            bail!("refusing to encode PromotionBundle with unpassed gate proof");
        }
        bundle
            .gate
            .sandbox
            .validate()
            .context("invalid sandbox isolation policy in PromotionBundle")?;
        let eval_seal = normalize_sha256_digest(&bundle.gate.eval_seal_sha256)
            .context("invalid eval_seal_sha256 in PromotionBundle")?;
        if is_zero_digest(&eval_seal) {
            bail!("eval_seal_sha256 in PromotionBundle must be non-zero");
        }

        bundle
            .manifest
            .verify()
            .context("PromotionBundle manifest failed fail-closed verification")?;
        let normalized_overlay = bundle
            .overlay
            .validated(bundle.manifest.asset_kind.requires_nonzero_parent())
            .context("PromotionBundle overlay failed validation")?;
        if normalized_overlay != bundle.overlay {
            bail!("PromotionBundle overlay is not canonical");
        }
        if bundle.overlay.overlay_sha256 != bundle.manifest.content_sha256 {
            bail!("PromotionBundle overlay_sha256 disagrees with manifest content_sha256");
        }
        if bundle.overlay.parent_overlay_sha256 != bundle.manifest.parent_sha256 {
            bail!("PromotionBundle parent_overlay_sha256 disagrees with manifest parent_sha256");
        }
        let expected_digest =
            PromotionBundle::compute_bundle_digest(&bundle.manifest, &bundle.overlay, &bundle.gate);
        if bundle.bundle_digest != expected_digest {
            bail!(
                "PromotionBundle bundle_digest tamper detected (recorded {}, computed {expected_digest})",
                bundle.bundle_digest
            );
        }

        Ok(Self {
            asset_kind: market_asset_kind_to_u8(bundle.manifest.asset_kind),
            content_sha256: parse_hex_digest32(&bundle.manifest.content_sha256, "content_sha256")?,
            parent_sha256: parse_hex_digest32(&bundle.manifest.parent_sha256, "parent_sha256")?,
            base_expert_bank_sha256: parse_hex_digest32(
                &bundle.overlay.base_expert_bank_sha256,
                "base_expert_bank_sha256",
            )?,
            max_overlay_bytes: bundle.overlay.max_overlay_bytes,
            rollback_on_canary_fail: bundle.overlay.rollback_on_canary_fail,
            sku_id: bundle.overlay.sku_id.clone(),
            namespace: bundle.manifest.namespace.clone(),
        })
    }

    /// Resolve `self.asset_kind` into [`MarketAssetKind`] fail-closed.
    pub fn asset_kind_enum(&self) -> Result<MarketAssetKind> {
        market_asset_kind_from_u8(self.asset_kind)
    }

    pub fn encode_payload(&self) -> Result<Vec<u8>> {
        market_asset_kind_from_u8(self.asset_kind)?;
        let mut w = BinWriter::with_capacity(110 + self.sku_id.len() + self.namespace.len());
        w.push_u8(self.asset_kind);
        w.push_digest32(&self.content_sha256);
        w.push_digest32(&self.parent_sha256);
        w.push_digest32(&self.base_expert_bank_sha256);
        w.push_u64(self.max_overlay_bytes);
        w.push_bool(self.rollback_on_canary_fail);
        w.push_str_u16(&self.sku_id, "sku_id")?;
        w.push_str_u16(&self.namespace, "namespace")?;
        Ok(w.finish())
    }

    pub fn decode_payload(payload: &[u8]) -> Result<Self> {
        let mut r = BinReader::new(payload);
        let asset_kind = r.read_u8("asset_kind")?;
        market_asset_kind_from_u8(asset_kind)?;
        let msg = Self {
            asset_kind,
            content_sha256: r.read_digest32("content_sha256")?,
            parent_sha256: r.read_digest32("parent_sha256")?,
            base_expert_bank_sha256: r.read_digest32("base_expert_bank_sha256")?,
            max_overlay_bytes: r.read_u64("max_overlay_bytes")?,
            rollback_on_canary_fail: r.read_bool("rollback_on_canary_fail")?,
            sku_id: r.read_str_u16("sku_id")?,
            namespace: r.read_str_u16("namespace")?,
        };
        r.finish()?;
        Ok(msg)
    }

    pub fn encode_frame(&self) -> Result<Vec<u8>> {
        encode_zap_raw(ZAP_OP_SI_PROMOTE, &self.encode_payload()?)
    }

    pub fn decode_frame(frame: &[u8]) -> Result<Self> {
        let payload = expect_opcode(frame, ZAP_OP_SI_PROMOTE)?;
        Self::decode_payload(payload)
    }
}

/// `0x5B` SI promotion response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SiPromoteResponse {
    pub status: u8,
    pub manifest_digest: [u8; 32],
    pub overlay_digest: [u8; 32],
    pub err_msg: String,
}

impl SiPromoteResponse {
    pub fn is_ok(&self) -> bool {
        self.status == ZAP_SI_STATUS_OK
    }

    pub fn encode_payload(&self) -> Result<Vec<u8>> {
        let mut w = BinWriter::with_capacity(67 + self.err_msg.len());
        w.push_u8(self.status);
        w.push_digest32(&self.manifest_digest);
        w.push_digest32(&self.overlay_digest);
        w.push_str_u16(&self.err_msg, "err_msg")?;
        Ok(w.finish())
    }

    pub fn decode_payload(payload: &[u8]) -> Result<Self> {
        let mut r = BinReader::new(payload);
        let msg = Self {
            status: r.read_u8("status")?,
            manifest_digest: r.read_digest32("manifest_digest")?,
            overlay_digest: r.read_digest32("overlay_digest")?,
            err_msg: r.read_str_u16("err_msg")?,
        };
        r.finish()?;
        Ok(msg)
    }

    pub fn encode_frame(&self) -> Result<Vec<u8>> {
        encode_zap_raw(ZAP_OP_SI_PROMOTE_RESP, &self.encode_payload()?)
    }

    pub fn decode_frame(frame: &[u8]) -> Result<Self> {
        let payload = expect_opcode(frame, ZAP_OP_SI_PROMOTE_RESP)?;
        Self::decode_payload(payload)
    }
}

// ---------------------------------------------------------------------------
// Direct zero-JSON frame converters
// ---------------------------------------------------------------------------

/// Directly encode a verified [`PouiSettlementSubmission`] into a pure binary
/// `ZAP_OP_SI_RECEIPT` (`0x56`) frame (ZERO JSON, ZERO HTTP).
pub fn encode_poui_submission_frame(submission: &PouiSettlementSubmission) -> Result<Vec<u8>> {
    SiReceiptRequest::from_submission(submission)?.encode_frame()
}

/// Directly encode a Mugen [`SlashInstruction`] into a pure binary
/// `ZAP_OP_SI_SLASH` (`0x58`) frame (ZERO JSON, ZERO HTTP).
pub fn encode_mugen_slash_frame(slash: &SlashInstruction) -> Result<Vec<u8>> {
    SiSlashRequest::from_slash_instruction(slash)?.encode_frame()
}

/// Directly encode a verified [`PromotionBundle`] into a pure binary
/// `ZAP_OP_SI_PROMOTE` (`0x5A`) frame (ZERO JSON, ZERO HTTP).
pub fn encode_promotion_bundle_frame(bundle: &PromotionBundle) -> Result<Vec<u8>> {
    SiPromoteRequest::from_promotion_bundle(bundle)?.encode_frame()
}

// ---------------------------------------------------------------------------
// Async binary ZAP stream & client (UnixStream hanzod.zap.sock + TcpStream zap://)
// ---------------------------------------------------------------------------

/// Pure binary SI ZAP RPC session over any `AsyncRead + AsyncWrite + Unpin` stream
/// (`UnixStream`, `TcpStream`, or `tokio::io::DuplexStream`).
pub struct SiZapStream<S> {
    stream: S,
}

impl<S: AsyncRead + AsyncWrite + Unpin> SiZapStream<S> {
    pub fn new(stream: S) -> Self {
        Self { stream }
    }

    pub fn into_inner(self) -> S {
        self.stream
    }

    async fn exchange(&mut self, req_frame: &[u8], expected_resp_op: u16) -> Result<Vec<u8>> {
        write_zap_frame(&mut self.stream, req_frame)
            .await
            .context("writing binary SI ZAP request frame")?;
        let resp_frame = read_zap_frame(&mut self.stream)
            .await
            .context("reading binary SI ZAP response frame")?
            .ok_or_else(|| anyhow!("SI ZAP peer closed connection without response"))?;
        let payload = expect_opcode(&resp_frame, expected_resp_op)?;
        Ok(payload.to_vec())
    }

    /// `0x50 -> 0x51`: Query SI @ Home daemon status.
    pub async fn status(&mut self) -> Result<SiStatusResponse> {
        let frame = SiStatusRequest.encode_frame()?;
        let payload = self.exchange(&frame, ZAP_OP_SI_STATUS_RESP).await?;
        SiStatusResponse::decode_payload(&payload)
    }

    /// `0x52 -> 0x53`: Bind a node ID and payout wallet address.
    pub async fn bind_wallet(
        &mut self,
        node_id: &str,
        wallet_address: &str,
    ) -> Result<SiBindResponse> {
        let req = SiBindRequest {
            node_id: node_id.to_owned(),
            wallet_address: wallet_address.to_owned(),
        };
        let frame = req.encode_frame()?;
        let payload = self.exchange(&frame, ZAP_OP_SI_BIND_RESP).await?;
        SiBindResponse::decode_payload(&payload)
    }

    /// `0x54 -> 0x55`: Step the daemon's `IdleGpuGuard` with host telemetry.
    pub async fn guard_step(&mut self, req: &SiGuardStepRequest) -> Result<SiGuardStepResponse> {
        let frame = req.encode_frame()?;
        let payload = self.exchange(&frame, ZAP_OP_SI_GUARD_STEP_RESP).await?;
        SiGuardStepResponse::decode_payload(&payload)
    }

    /// `0x56 -> 0x57`: Submit a verified [`PouiSettlementSubmission`].
    pub async fn submit_receipt(
        &mut self,
        submission: &PouiSettlementSubmission,
    ) -> Result<SiReceiptResponse> {
        let frame = encode_poui_submission_frame(submission)?;
        let payload = self.exchange(&frame, ZAP_OP_SI_RECEIPT_RESP).await?;
        SiReceiptResponse::decode_payload(&payload)
    }

    /// `0x56 -> 0x57`: Submit a raw [`SiReceiptRequest`].
    pub async fn submit_receipt_raw(
        &mut self,
        req: &SiReceiptRequest,
    ) -> Result<SiReceiptResponse> {
        let frame = req.encode_frame()?;
        let payload = self.exchange(&frame, ZAP_OP_SI_RECEIPT_RESP).await?;
        SiReceiptResponse::decode_payload(&payload)
    }

    /// `0x58 -> 0x59`: Submit a Mugen [`SlashInstruction`].
    pub async fn submit_slash(&mut self, slash: &SlashInstruction) -> Result<SiSlashResponse> {
        let frame = encode_mugen_slash_frame(slash)?;
        let payload = self.exchange(&frame, ZAP_OP_SI_SLASH_RESP).await?;
        SiSlashResponse::decode_payload(&payload)
    }

    /// `0x58 -> 0x59`: Submit a raw [`SiSlashRequest`].
    pub async fn submit_slash_raw(&mut self, req: &SiSlashRequest) -> Result<SiSlashResponse> {
        let frame = req.encode_frame()?;
        let payload = self.exchange(&frame, ZAP_OP_SI_SLASH_RESP).await?;
        SiSlashResponse::decode_payload(&payload)
    }

    /// `0x5A -> 0x5B`: Submit a verified [`PromotionBundle`].
    pub async fn submit_promotion(&mut self, bundle: &PromotionBundle) -> Result<SiPromoteResponse> {
        let frame = encode_promotion_bundle_frame(bundle)?;
        let payload = self.exchange(&frame, ZAP_OP_SI_PROMOTE_RESP).await?;
        SiPromoteResponse::decode_payload(&payload)
    }

    /// `0x5A -> 0x5B`: Submit a raw [`SiPromoteRequest`].
    pub async fn submit_promotion_raw(
        &mut self,
        req: &SiPromoteRequest,
    ) -> Result<SiPromoteResponse> {
        let frame = req.encode_frame()?;
        let payload = self.exchange(&frame, ZAP_OP_SI_PROMOTE_RESP).await?;
        SiPromoteResponse::decode_payload(&payload)
    }
}

/// Async pure-binary SI ZAP client connecting to `hanzod.zap.sock` (`UnixStream`)
/// or `zap://host[:port]` (`TcpStream`).
#[derive(Debug, Clone)]
pub struct SiZapClient {
    addr: ZapAddr,
    timeout: Duration,
}

impl SiZapClient {
    pub fn new(addr: ZapAddr) -> Self {
        Self {
            addr,
            timeout: DEFAULT_SI_ZAP_TIMEOUT,
        }
    }

    #[cfg(unix)]
    pub fn unix(path: impl Into<PathBuf>) -> Self {
        Self::new(ZapAddr::Unix(path.into()))
    }

    pub fn tcp(addr: impl Into<String>) -> Self {
        Self::new(ZapAddr::Tcp(addr.into()))
    }

    pub fn from_url(raw: &str) -> Result<Self> {
        Ok(Self::new(ZapAddr::parse(raw)?))
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    pub fn addr(&self) -> &ZapAddr {
        &self.addr
    }

    async fn exchange(&self, req_frame: &[u8], expected_resp_op: u16) -> Result<Vec<u8>> {
        tokio::time::timeout(self.timeout, self.exchange_inner(req_frame, expected_resp_op))
            .await
            .map_err(|_| {
                anyhow!(
                    "SI ZAP RPC to {:?} timed out after {}s",
                    self.addr,
                    self.timeout.as_secs()
                )
            })?
    }

    async fn exchange_inner(&self, req_frame: &[u8], expected_resp_op: u16) -> Result<Vec<u8>> {
        match &self.addr {
            ZapAddr::Tcp(addr) => {
                let stream = TcpStream::connect(addr)
                    .await
                    .with_context(|| format!("connecting SI ZAP TCP {addr}"))?;
                SiZapStream::new(stream)
                    .exchange(req_frame, expected_resp_op)
                    .await
            }
            #[cfg(unix)]
            ZapAddr::Unix(path) => {
                let stream = UnixStream::connect(path)
                    .await
                    .with_context(|| format!("connecting SI ZAP Unix socket {}", path.display()))?;
                SiZapStream::new(stream)
                    .exchange(req_frame, expected_resp_op)
                    .await
            }
        }
    }

    /// `0x50 -> 0x51`: Query SI @ Home daemon status.
    pub async fn status(&self) -> Result<SiStatusResponse> {
        let frame = SiStatusRequest.encode_frame()?;
        let payload = self.exchange(&frame, ZAP_OP_SI_STATUS_RESP).await?;
        SiStatusResponse::decode_payload(&payload)
    }

    /// `0x52 -> 0x53`: Bind a node ID and payout wallet address.
    pub async fn bind_wallet(
        &self,
        node_id: &str,
        wallet_address: &str,
    ) -> Result<SiBindResponse> {
        let req = SiBindRequest {
            node_id: node_id.to_owned(),
            wallet_address: wallet_address.to_owned(),
        };
        let frame = req.encode_frame()?;
        let payload = self.exchange(&frame, ZAP_OP_SI_BIND_RESP).await?;
        SiBindResponse::decode_payload(&payload)
    }

    /// `0x54 -> 0x55`: Step the daemon's `IdleGpuGuard` with host telemetry.
    pub async fn guard_step(&self, req: &SiGuardStepRequest) -> Result<SiGuardStepResponse> {
        let frame = req.encode_frame()?;
        let payload = self.exchange(&frame, ZAP_OP_SI_GUARD_STEP_RESP).await?;
        SiGuardStepResponse::decode_payload(&payload)
    }

    /// `0x56 -> 0x57`: Submit a verified [`PouiSettlementSubmission`].
    pub async fn submit_receipt(
        &self,
        submission: &PouiSettlementSubmission,
    ) -> Result<SiReceiptResponse> {
        let frame = encode_poui_submission_frame(submission)?;
        let payload = self.exchange(&frame, ZAP_OP_SI_RECEIPT_RESP).await?;
        SiReceiptResponse::decode_payload(&payload)
    }

    /// `0x58 -> 0x59`: Submit a Mugen [`SlashInstruction`].
    pub async fn submit_slash(&self, slash: &SlashInstruction) -> Result<SiSlashResponse> {
        let frame = encode_mugen_slash_frame(slash)?;
        let payload = self.exchange(&frame, ZAP_OP_SI_SLASH_RESP).await?;
        SiSlashResponse::decode_payload(&payload)
    }

    /// `0x5A -> 0x5B`: Submit a verified [`PromotionBundle`].
    pub async fn submit_promotion(&self, bundle: &PromotionBundle) -> Result<SiPromoteResponse> {
        let frame = encode_promotion_bundle_frame(bundle)?;
        let payload = self.exchange(&frame, ZAP_OP_SI_PROMOTE_RESP).await?;
        SiPromoteResponse::decode_payload(&payload)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rsi::poui::{HANZO_MAINNET_CHAIN_ID, WEI_PER_MICRO_UNIT};
    use crate::rsi::publish::{
        ContributorSplit, MarketRegistrationInput, PromotionGateProof, PromotionPublisher,
        PromotionRequest, DEFAULT_MAX_PROTOCOL_FEE_BPS,
    };
    use crate::rsi::spec::SandboxIsolationPolicy;
    use crate::wsp::mugen_guard::{CandidateUpdate, MugenEvolutionGuard, PoisoningSignals};
    use tempfile::TempDir;
    use tokio::net::TcpListener;
    #[cfg(unix)]
    use tokio::net::UnixListener;

    const CROSS_LANG_RECEIPT_DIGEST_HEX: &str =
        "0d7a80c2c9ca9bc98ecee564d222fd3b08c5b0d7eadaaf2cd5d9d366dc2a8b79";

    fn repeat_hex(byte: u8) -> String {
        hex_encode(&[byte; 32])
    }

    fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
        !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
    }

    fn assert_zero_json_zero_http(wire: &[u8], label: &str) {
        assert!(
            !wire.contains(&b'{') && !wire.contains(&b'}'),
            "{label}: wire frame must contain ZERO JSON braces"
        );
        for forbidden in [b"HTTP/".as_slice(), b"POST ".as_slice(), b"GET ".as_slice()] {
            assert!(
                !contains_subslice(wire, forbidden),
                "{label}: wire frame must contain ZERO HTTP marker {:?}",
                String::from_utf8_lossy(forbidden)
            );
        }
    }

    fn sample_cross_lang_poui_submission() -> PouiSettlementSubmission {
        let receipt = PouiWorkReceipt::new_sealed(
            "bc250-home-01",
            "0x70997970c51812dc3a010c7d01b50e0d17dc79c8",
            PouiWorkClass::OpenInference,
            repeat_hex(0x11),
            repeat_hex(0x22),
            repeat_hex(0x33),
            12_500,
            0,
            repeat_hex(0x44),
            true,
        )
        .unwrap();
        assert_eq!(receipt.receipt_digest, CROSS_LANG_RECEIPT_DIGEST_HEX);
        let sub = PouiSettlementSubmission::for_mainnet(receipt, repeat_hex(0xaa)).unwrap();
        assert_eq!(
            sub.expected_digest_bytes32(),
            format!("0x{CROSS_LANG_RECEIPT_DIGEST_HEX}")
        );
        sub
    }

    fn sample_mugen_slash_instruction() -> SlashInstruction {
        let mut guard = MugenEvolutionGuard::with_defaults();
        let adversarial = CandidateUpdate {
            node_id: "rogue-worker-09".into(),
            model_sha256: repeat_hex(0x55),
            parent_sha256: repeat_hex(0x11),
            delta_sha256: repeat_hex(0x66),
            delta_l2_norm: 0.25,
            base_l2_norm: 100.0,
            nullspace_leakage: 0.0,
            canary_scores_before: vec![0.90, 0.85],
            canary_scores_after: vec![0.91, 0.86],
            target_gain: 0.02,
            poisoning_signals: PoisoningSignals::default(),
            iteration: 1,
            touched_surfaces: vec!["sandbox_gate".into()],
        };
        let verdict = guard.approve_and_record(&adversarial);
        assert!(verdict.is_slashed());
        guard.drain_slash_instructions().pop().unwrap()
    }

    fn sample_promotion_bundle() -> (TempDir, PromotionBundle) {
        let dir = TempDir::new().unwrap();
        let publisher = PromotionPublisher::new(dir.path());
        let req = PromotionRequest {
            market: MarketRegistrationInput {
                asset_kind: MarketAssetKind::Expert,
                creator: "0x0000000000000000000000000000000000000001".into(),
                content_sha256: repeat_hex(0x31),
                parent_sha256: repeat_hex(0x21),
                namespace: "hanzo.rsi.expert".into(),
                metadata_uri: "ipfs://bafy/zen8-rust-expert-v2.bin".into(),
                price_per_call_wei: 1_000_000_000_000_000,
                license_price_wei: 25_000_000_000_000_000_000,
                sale_price_wei: 0,
                node_share_bps: 2_000,
                protocol_fee_bps: 500,
                royalty_bps: 1_000,
                max_protocol_fee_bps: DEFAULT_MAX_PROTOCOL_FEE_BPS,
                contributors: vec![
                    ContributorSplit::new("0x0000000000000000000000000000000000000002", 4_000)
                        .unwrap(),
                    ContributorSplit::new("0x0000000000000000000000000000000000000003", 1_500)
                        .unwrap(),
                ],
            },
            sku_id: "zen8-32b-rust-expert".into(),
            base_expert_bank_sha256: repeat_hex(0x41),
            max_overlay_bytes: 64 * 1024 * 1024,
            rollback_on_canary_fail: true,
            promoted_at_unix: Some(1_760_000_000),
            gate: PromotionGateProof {
                run_id: "rsi-run-2026-12-23".into(),
                mugen_passed: true,
                eval_gate_passed: true,
                artifact_verified: true,
                score_delta_pp: 6.4,
                mcnemar_p_value: 0.002,
                sandbox: SandboxIsolationPolicy::default(),
                eval_seal_sha256: repeat_hex(0x51),
            },
        };
        let bundle = publisher.publish(req).unwrap();
        (dir, bundle)
    }

    #[test]
    fn zap_v2_envelope_exact_24_byte_layout() {
        // Empty payload -> rel == 0, len == 0, total_size == 24
        let empty = encode_zap_raw(ZAP_OP_SI_STATUS, &[]).unwrap();
        assert_eq!(empty.len(), 24);
        assert_eq!(&empty[0..4], b"ZAP\0");
        assert_eq!(u16::from_le_bytes([empty[4], empty[5]]), 2);
        assert_eq!(
            u16::from_le_bytes([empty[6], empty[7]]),
            ZAP_OP_SI_STATUS << 8
        );
        assert_eq!(u32::from_le_bytes(empty[8..12].try_into().unwrap()), 16);
        assert_eq!(u32::from_le_bytes(empty[12..16].try_into().unwrap()), 24);
        assert_eq!(u32::from_le_bytes(empty[16..20].try_into().unwrap()), 0);
        assert_eq!(u32::from_le_bytes(empty[20..24].try_into().unwrap()), 0);
        assert_eq!(decode_zap_raw(&empty).unwrap(), (ZAP_OP_SI_STATUS, [].as_slice()));

        // Non-empty payload -> rel == 8, len == payload.len(), total_size == 24 + payload.len()
        let body = [0xDE, 0xAD, 0xBE, 0xEF, 0x42];
        let full = encode_zap_raw(ZAP_OP_SI_RECEIPT, &body).unwrap();
        assert_eq!(full.len(), 24 + body.len());
        assert_eq!(&full[0..4], b"ZAP\0");
        assert_eq!(u16::from_le_bytes([full[4], full[5]]), 2);
        assert_eq!(
            u16::from_le_bytes([full[6], full[7]]),
            ZAP_OP_SI_RECEIPT << 8
        );
        assert_eq!(u32::from_le_bytes(full[8..12].try_into().unwrap()), 16);
        assert_eq!(
            u32::from_le_bytes(full[12..16].try_into().unwrap()),
            (24 + body.len()) as u32
        );
        assert_eq!(u32::from_le_bytes(full[16..20].try_into().unwrap()), 8);
        assert_eq!(
            u32::from_le_bytes(full[20..24].try_into().unwrap()),
            body.len() as u32
        );
        assert_eq!(&full[24..], &body);
        assert_eq!(
            decode_zap_raw(&full).unwrap(),
            (ZAP_OP_SI_RECEIPT, body.as_slice())
        );

        for op in ZAP_OP_SI_STATUS..=ZAP_OP_SI_PROMOTE_RESP {
            assert!(is_si_opcode(op));
        }
        assert!(!is_si_opcode(0x4F));
        assert!(!is_si_opcode(0x5C));
    }

    #[test]
    fn round_trip_all_six_opcode_pairs_zero_json_zero_http() {
        // 1. 0x50 / 0x51: SI Status
        let status_req_frame = SiStatusRequest.encode_frame().unwrap();
        assert_zero_json_zero_http(&status_req_frame, "0x50 SiStatusRequest");
        assert_eq!(
            SiStatusRequest::decode_frame(&status_req_frame).unwrap(),
            SiStatusRequest
        );

        let status_resp = SiStatusResponse {
            status: ZAP_SI_STATUS_OK,
            chain_id: HANZO_MAINNET_CHAIN_ID as u32,
            hw_class: 0,
            gpu_backend: 2,
            model_tier: 1,
            guard_state: 0,
            flags: 0x05,
            max_temp_c: 82,
            effective_memory_mib: 16_384,
            last_preemption_ms: 420,
            total_receipts: 128,
            total_micro_units: 4_250_000,
            pending_settlements: 3,
            open_inf_micro: 1_000_000,
            rlvr_micro: 1_250_000,
            blind_eval_micro: 750_000,
            nullspace_micro: 1_250_000,
            node_id: "bc250-home-01".into(),
            bound_wallet: "0x70997970c51812dc3a010c7d01b50e0d17dc79c8".into(),
            relay_endpoint: "zap://relay.mainnet.hanzo.ai:3690".into(),
        };
        let status_resp_frame = status_resp.encode_frame().unwrap();
        assert_zero_json_zero_http(&status_resp_frame, "0x51 SiStatusResponse");
        // Spot-check big-endian field layout directly in payload
        let (op, p) = decode_zap_raw(&status_resp_frame).unwrap();
        assert_eq!(op, ZAP_OP_SI_STATUS_RESP);
        assert_eq!(p[0], 0);
        assert_eq!(u32::from_be_bytes(p[1..5].try_into().unwrap()), 36963);
        assert_eq!(p[10], 82); // max_temp_c
        assert_eq!(u64::from_be_bytes(p[11..19].try_into().unwrap()), 16_384);
        assert_eq!(
            SiStatusResponse::decode_frame(&status_resp_frame).unwrap(),
            status_resp
        );

        // 2. 0x52 / 0x53: SI Bind
        let bind_req = SiBindRequest {
            node_id: "bc250-home-01".into(),
            wallet_address: "0x70997970c51812dc3a010c7d01b50e0d17dc79c8".into(),
        };
        let bind_req_frame = bind_req.encode_frame().unwrap();
        assert_zero_json_zero_http(&bind_req_frame, "0x52 SiBindRequest");
        assert_eq!(SiBindRequest::decode_frame(&bind_req_frame).unwrap(), bind_req);

        let bind_resp = SiBindResponse {
            status: ZAP_SI_STATUS_OK,
            chain_id: HANZO_MAINNET_CHAIN_ID as u32,
            qr_uri: "hanzo://bind?chain=36963&node=bc250-home-01".into(),
            err_msg: String::new(),
        };
        let bind_resp_frame = bind_resp.encode_frame().unwrap();
        assert_zero_json_zero_http(&bind_resp_frame, "0x53 SiBindResponse");
        assert_eq!(
            SiBindResponse::decode_frame(&bind_resp_frame).unwrap(),
            bind_resp
        );

        // 3. 0x54 / 0x55: SI Guard Step
        let guard_req = SiGuardStepRequest::new(true, true, 74, 1_760_000_123_456, 380);
        assert!(guard_req.game_foreground());
        assert!(guard_req.ac_power_connected());
        assert_eq!(guard_req.flags, 0x03);
        let guard_req_frame = guard_req.encode_frame().unwrap();
        assert_zero_json_zero_http(&guard_req_frame, "0x54 SiGuardStepRequest");
        assert_eq!(guard_req_frame.len(), 24 + 18);
        assert_eq!(
            SiGuardStepRequest::decode_frame(&guard_req_frame).unwrap(),
            guard_req
        );

        let guard_resp = SiGuardStepResponse {
            status: ZAP_SI_STATUS_OK,
            action: 1,
            guard_state: 2,
            flags: 0x01,
            last_preemption_ms: 380,
        };
        let guard_resp_frame = guard_resp.encode_frame().unwrap();
        assert_zero_json_zero_http(&guard_resp_frame, "0x55 SiGuardStepResponse");
        assert_eq!(guard_resp_frame.len(), 24 + 12);
        assert_eq!(
            SiGuardStepResponse::decode_frame(&guard_resp_frame).unwrap(),
            guard_resp
        );

        // 4. 0x56 / 0x57: SI Receipt (all 4 work classes)
        for wc in PouiWorkClass::ALL {
            let receipt_req = SiReceiptRequest {
                work_class: poui_work_class_to_u8(wc),
                spot_check_passed: wc != PouiWorkClass::BlindEval,
                verified_tokens: 12_500,
                verified_rollouts_passed: 4,
                model_sha256: [0x11; 32],
                input_digest: [0x22; 32],
                output_digest: [0x33; 32],
                spot_check_seed: [0x44; 32],
                pq_attestation_hash: [0xaa; 32],
                expected_digest: [0x55; 32],
                node_id: "bc250-home-01".into(),
                wallet_address: "0x70997970c51812dc3a010c7d01b50e0d17dc79c8".into(),
            };
            let frame = receipt_req.encode_frame().unwrap();
            assert_zero_json_zero_http(&frame, "0x56 SiReceiptRequest");
            let decoded = SiReceiptRequest::decode_frame(&frame).unwrap();
            assert_eq!(decoded, receipt_req);
            assert_eq!(decoded.work_class_enum().unwrap(), wc);
        }

        let receipt_resp = SiReceiptResponse {
            status: ZAP_SI_STATUS_OK,
            receipt_digest: parse_hex_digest32(CROSS_LANG_RECEIPT_DIGEST_HEX, "digest").unwrap(),
            reward_micro_units: 25_000,
            reward_wei: 25_000u128 * WEI_PER_MICRO_UNIT,
            err_msg: String::new(),
        };
        let receipt_resp_frame = receipt_resp.encode_frame().unwrap();
        assert_zero_json_zero_http(&receipt_resp_frame, "0x57 SiReceiptResponse");
        assert_eq!(
            SiReceiptResponse::decode_frame(&receipt_resp_frame).unwrap(),
            receipt_resp
        );

        // 5. 0x58 / 0x59: SI Slash
        let slash_req = SiSlashRequest {
            reason_hash: [0x99; 32],
            node_id: "rogue-worker-09".into(),
        };
        let slash_req_frame = slash_req.encode_frame().unwrap();
        assert_zero_json_zero_http(&slash_req_frame, "0x58 SiSlashRequest");
        assert_eq!(
            SiSlashRequest::decode_frame(&slash_req_frame).unwrap(),
            slash_req
        );

        let slash_resp = SiSlashResponse {
            status: ZAP_SI_STATUS_OK,
            reason_hash: [0x99; 32],
            err_msg: String::new(),
        };
        let slash_resp_frame = slash_resp.encode_frame().unwrap();
        assert_zero_json_zero_http(&slash_resp_frame, "0x59 SiSlashResponse");
        assert_eq!(
            SiSlashResponse::decode_frame(&slash_resp_frame).unwrap(),
            slash_resp
        );

        // 6. 0x5A / 0x5B: SI Promote (all 7 asset kinds)
        for kind in MarketAssetKind::ALL {
            let promote_req = SiPromoteRequest {
                asset_kind: market_asset_kind_to_u8(kind),
                content_sha256: [0x12; 32],
                parent_sha256: [0x34; 32],
                base_expert_bank_sha256: [0x56; 32],
                max_overlay_bytes: 64 * 1024 * 1024,
                rollback_on_canary_fail: kind != MarketAssetKind::Dataset,
                sku_id: "zen8-32b-rust-expert".into(),
                namespace: format!("hanzo.rsi.{}", kind.as_str()),
            };
            let frame = promote_req.encode_frame().unwrap();
            assert_zero_json_zero_http(&frame, "0x5A SiPromoteRequest");
            let decoded = SiPromoteRequest::decode_frame(&frame).unwrap();
            assert_eq!(decoded, promote_req);
            assert_eq!(decoded.asset_kind_enum().unwrap(), kind);
        }

        let promote_resp = SiPromoteResponse {
            status: ZAP_SI_STATUS_OK,
            manifest_digest: [0xab; 32],
            overlay_digest: [0xcd; 32],
            err_msg: String::new(),
        };
        let promote_resp_frame = promote_resp.encode_frame().unwrap();
        assert_zero_json_zero_http(&promote_resp_frame, "0x5B SiPromoteResponse");
        assert_eq!(
            SiPromoteResponse::decode_frame(&promote_resp_frame).unwrap(),
            promote_resp
        );
    }

    #[test]
    fn direct_zero_json_converters_validate_and_encode() {
        // 1. PouiSettlementSubmission -> 0x56 (exact cross-language SHA-256 vector)
        let mut sub = sample_cross_lang_poui_submission();
        let poui_frame = encode_poui_submission_frame(&sub).unwrap();
        assert_zero_json_zero_http(&poui_frame, "encode_poui_submission_frame");
        let decoded_receipt = SiReceiptRequest::decode_frame(&poui_frame).unwrap();
        assert_eq!(
            hex_encode(&decoded_receipt.expected_digest),
            CROSS_LANG_RECEIPT_DIGEST_HEX
        );
        let reconstructed = decoded_receipt.to_verified_receipt().unwrap();
        assert_eq!(reconstructed.receipt_digest, CROSS_LANG_RECEIPT_DIGEST_HEX);
        assert_eq!(reconstructed.compute_ai_coin_micro_units(), 25_000);
        // Tampered submission fails closed
        sub.reward_micro_units += 1;
        assert!(encode_poui_submission_frame(&sub).is_err());

        // 2. Mugen SlashInstruction -> 0x58
        let mut slash = sample_mugen_slash_instruction();
        let slash_frame = encode_mugen_slash_frame(&slash).unwrap();
        assert_zero_json_zero_http(&slash_frame, "encode_mugen_slash_frame");
        let decoded_slash = SiSlashRequest::decode_frame(&slash_frame).unwrap();
        assert_eq!(decoded_slash.node_id, slash.node_id);
        assert_eq!(decoded_slash.reason_hash, slash.reason_hash);
        // Tampered reason_hash_hex fails closed
        slash.reason_hash_hex = format!("0x{}", repeat_hex(0x00));
        assert!(encode_mugen_slash_frame(&slash).is_err());

        // 3. PromotionBundle -> 0x5A
        let (_dir, mut bundle) = sample_promotion_bundle();
        let promo_frame = encode_promotion_bundle_frame(&bundle).unwrap();
        assert_zero_json_zero_http(&promo_frame, "encode_promotion_bundle_frame");
        let decoded_promo = SiPromoteRequest::decode_frame(&promo_frame).unwrap();
        assert_eq!(
            decoded_promo.asset_kind_enum().unwrap(),
            MarketAssetKind::Expert
        );
        assert_eq!(decoded_promo.sku_id, "zen8-32b-rust-expert");
        assert_eq!(decoded_promo.namespace, "hanzo.rsi.expert");
        assert_eq!(decoded_promo.max_overlay_bytes, 64 * 1024 * 1024);
        assert!(decoded_promo.rollback_on_canary_fail);
        assert_eq!(
            hex_encode(&decoded_promo.content_sha256),
            bundle.manifest.content_sha256
        );
        // Tampered bundle_digest fails closed
        bundle.bundle_digest = repeat_hex(0xff);
        assert!(encode_promotion_bundle_frame(&bundle).is_err());
    }

    async fn run_mock_si_zap_server<S: AsyncRead + AsyncWrite + Unpin>(mut stream: S) {
        while let Some(frame) = read_zap_frame(&mut stream).await.unwrap() {
            // Every wire frame arriving at the mock hanzod server MUST be pure binary ZAP.
            assert_zero_json_zero_http(&frame, "server received frame");
            let (op, payload) = decode_zap_raw(&frame).unwrap();
            let resp_frame = match op {
                ZAP_OP_SI_STATUS => {
                    let _ = SiStatusRequest::decode_payload(payload).unwrap();
                    SiStatusResponse {
                        status: ZAP_SI_STATUS_OK,
                        chain_id: HANZO_MAINNET_CHAIN_ID as u32,
                        hw_class: 0,
                        gpu_backend: 2,
                        model_tier: 1,
                        guard_state: 0,
                        flags: 0x01,
                        max_temp_c: 82,
                        effective_memory_mib: 16_384,
                        last_preemption_ms: 250,
                        total_receipts: 1,
                        total_micro_units: 25_000,
                        pending_settlements: 1,
                        open_inf_micro: 25_000,
                        rlvr_micro: 0,
                        blind_eval_micro: 0,
                        nullspace_micro: 0,
                        node_id: "bc250-home-01".into(),
                        bound_wallet: "0x70997970c51812dc3a010c7d01b50e0d17dc79c8".into(),
                        relay_endpoint: "zap://relay.mainnet.hanzo.ai:3690".into(),
                    }
                    .encode_frame()
                    .unwrap()
                }
                ZAP_OP_SI_BIND => {
                    let req = SiBindRequest::decode_payload(payload).unwrap();
                    SiBindResponse {
                        status: ZAP_SI_STATUS_OK,
                        chain_id: HANZO_MAINNET_CHAIN_ID as u32,
                        qr_uri: format!(
                            "hanzo://bind?chain=36963&node={}&wallet={}",
                            req.node_id, req.wallet_address
                        ),
                        err_msg: String::new(),
                    }
                    .encode_frame()
                    .unwrap()
                }
                ZAP_OP_SI_GUARD_STEP => {
                    let req = SiGuardStepRequest::decode_payload(payload).unwrap();
                    SiGuardStepResponse {
                        status: ZAP_SI_STATUS_OK,
                        action: u8::from(req.game_foreground()),
                        guard_state: if req.game_foreground() { 2 } else { 0 },
                        flags: req.flags,
                        last_preemption_ms: req.preemption_elapsed_ms,
                    }
                    .encode_frame()
                    .unwrap()
                }
                ZAP_OP_SI_RECEIPT => {
                    let req = SiReceiptRequest::decode_payload(payload).unwrap();
                    let verified = req.to_verified_receipt().unwrap();
                    assert_eq!(verified.receipt_digest, CROSS_LANG_RECEIPT_DIGEST_HEX);
                    let micro = verified.compute_ai_coin_micro_units();
                    let wei = verified.compute_ai_coin_wei();
                    SiReceiptResponse {
                        status: ZAP_SI_STATUS_OK,
                        receipt_digest: req.expected_digest,
                        reward_micro_units: micro,
                        reward_wei: wei,
                        err_msg: String::new(),
                    }
                    .encode_frame()
                    .unwrap()
                }
                ZAP_OP_SI_SLASH => {
                    let req = SiSlashRequest::decode_payload(payload).unwrap();
                    assert!(!req.node_id.is_empty());
                    assert_ne!(req.reason_hash, [0u8; 32]);
                    SiSlashResponse {
                        status: ZAP_SI_STATUS_OK,
                        reason_hash: req.reason_hash,
                        err_msg: String::new(),
                    }
                    .encode_frame()
                    .unwrap()
                }
                ZAP_OP_SI_PROMOTE => {
                    let req = SiPromoteRequest::decode_payload(payload).unwrap();
                    assert_eq!(req.asset_kind_enum().unwrap(), MarketAssetKind::Expert);
                    assert_eq!(req.sku_id, "zen8-32b-rust-expert");
                    assert_eq!(req.namespace, "hanzo.rsi.expert");
                    assert_eq!(req.max_overlay_bytes, 64 * 1024 * 1024);
                    assert!(req.rollback_on_canary_fail);
                    let manifest_digest = [req.content_sha256[0] ^ 0x0f; 32];
                    let overlay_digest = [req.base_expert_bank_sha256[0] ^ 0x0f; 32];
                    SiPromoteResponse {
                        status: ZAP_SI_STATUS_OK,
                        manifest_digest,
                        overlay_digest,
                        err_msg: String::new(),
                    }
                    .encode_frame()
                    .unwrap()
                }
                other => panic!("unexpected opcode 0x{other:02x}"),
            };
            assert_zero_json_zero_http(&resp_frame, "server response frame");
            write_zap_frame(&mut stream, &resp_frame).await.unwrap();
        }
    }

    #[tokio::test]
    async fn duplex_end_to_end_poui_mugen_slash_and_promotion_pure_binary_zap() {
        let (client_io, server_io) = tokio::io::duplex(64 * 1024);
        let server_task = tokio::spawn(run_mock_si_zap_server(server_io));

        let mut client = SiZapStream::new(client_io);

        // 1. 0x50 -> 0x51 Status
        let status = client.status().await.unwrap();
        assert!(status.is_ok());
        assert_eq!(status.chain_id, HANZO_MAINNET_CHAIN_ID as u32);
        assert_eq!(status.node_id, "bc250-home-01");
        assert_eq!(status.relay_endpoint, "zap://relay.mainnet.hanzo.ai:3690");

        // 2. 0x52 -> 0x53 Bind
        let bind = client
            .bind_wallet("bc250-home-01", "0x70997970c51812dc3a010c7d01b50e0d17dc79c8")
            .await
            .unwrap();
        assert!(bind.is_ok());
        assert_eq!(bind.chain_id, 36963);
        assert!(bind.qr_uri.contains("bc250-home-01"));

        // 3. 0x54 -> 0x55 Guard Step
        let guard_resp = client
            .guard_step(&SiGuardStepRequest::new(true, true, 76, 1_760_000_000_000, 310))
            .await
            .unwrap();
        assert!(guard_resp.is_ok());
        assert_eq!(guard_resp.action, 1);
        assert_eq!(guard_resp.guard_state, 2);
        assert_eq!(guard_resp.last_preemption_ms, 310);

        // 4. 0x56 -> 0x57 PouiSettlementSubmission with exact cross-language SHA-256 vector
        let submission = sample_cross_lang_poui_submission();
        let receipt_resp = client.submit_receipt(&submission).await.unwrap();
        assert!(receipt_resp.is_ok());
        assert_eq!(
            hex_encode(&receipt_resp.receipt_digest),
            CROSS_LANG_RECEIPT_DIGEST_HEX
        );
        assert_eq!(receipt_resp.reward_micro_units, 25_000);
        assert_eq!(receipt_resp.reward_wei, 25_000u128 * WEI_PER_MICRO_UNIT);

        // 5. 0x58 -> 0x59 Mugen SlashInstruction
        let slash = sample_mugen_slash_instruction();
        let slash_resp = client.submit_slash(&slash).await.unwrap();
        assert!(slash_resp.is_ok());
        assert_eq!(slash_resp.reason_hash, slash.reason_hash);

        // 6. 0x5A -> 0x5B PromotionBundle
        let (_dir, bundle) = sample_promotion_bundle();
        let promo_resp = client.submit_promotion(&bundle).await.unwrap();
        assert!(promo_resp.is_ok());
        assert_ne!(promo_resp.manifest_digest, [0u8; 32]);
        assert_ne!(promo_resp.overlay_digest, [0u8; 32]);

        drop(client);
        server_task.await.unwrap();
    }

    #[tokio::test]
    async fn si_zap_client_unix_and_tcp_transports() {
        let submission = sample_cross_lang_poui_submission();
        let slash = sample_mugen_slash_instruction();
        let (_promo_dir, bundle) = sample_promotion_bundle();

        // TCP (`zap://127.0.0.1:<port>`)
        let tcp_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let tcp_addr = tcp_listener.local_addr().unwrap();
        let tcp_server = tokio::spawn(async move {
            for _ in 0..3 {
                let (stream, _) = tcp_listener.accept().await.unwrap();
                run_mock_si_zap_server(stream).await;
            }
        });

        let tcp_client = SiZapClient::from_url(&format!("zap://{tcp_addr}")).unwrap();
        let r = tcp_client.submit_receipt(&submission).await.unwrap();
        assert_eq!(hex_encode(&r.receipt_digest), CROSS_LANG_RECEIPT_DIGEST_HEX);
        let s = tcp_client.submit_slash(&slash).await.unwrap();
        assert_eq!(s.reason_hash, slash.reason_hash);
        let p = tcp_client.submit_promotion(&bundle).await.unwrap();
        assert!(p.is_ok());
        tcp_server.await.unwrap();

        // Unix domain socket (`hanzod.zap.sock`)
        #[cfg(unix)]
        {
            let sock_dir = TempDir::new().unwrap();
            let sock_path = sock_dir.path().join("hanzod.zap.sock");
            let unix_listener = UnixListener::bind(&sock_path).unwrap();
            let unix_server = tokio::spawn(async move {
                let (stream, _) = unix_listener.accept().await.unwrap();
                run_mock_si_zap_server(stream).await;
            });

            let unix_client = SiZapClient::unix(&sock_path);
            let resp = unix_client.submit_receipt(&submission).await.unwrap();
            assert!(resp.is_ok());
            assert_eq!(
                hex_encode(&resp.receipt_digest),
                CROSS_LANG_RECEIPT_DIGEST_HEX
            );
            unix_server.await.unwrap();
        }
    }

    #[tokio::test]
    async fn fail_closed_truncated_bad_magic_bad_opcode_and_oversize_frames() {
        // 1. Truncated envelope (< 24 bytes)
        assert!(decode_zap_raw(&[]).is_err());
        assert!(decode_zap_raw(b"ZAP\0").is_err());
        assert!(decode_zap_raw(&[0u8; 23]).is_err());

        // 2. Bad magic
        let mut bad_magic = encode_zap_raw(ZAP_OP_SI_STATUS, &[]).unwrap();
        bad_magic[0..4].copy_from_slice(b"HTTP");
        assert!(decode_zap_raw(&bad_magic).is_err());

        // 3. Bad version (v1 / v3)
        let mut bad_ver = encode_zap_raw(ZAP_OP_SI_STATUS, &[]).unwrap();
        bad_ver[4..6].copy_from_slice(&1u16.to_le_bytes());
        assert!(decode_zap_raw(&bad_ver).is_err());

        // 4. Bad root offset / size mismatch / bad rel slot
        let mut bad_root = encode_zap_raw(ZAP_OP_SI_STATUS, &[]).unwrap();
        bad_root[8..12].copy_from_slice(&20u32.to_le_bytes());
        assert!(decode_zap_raw(&bad_root).is_err());

        let mut bad_size = encode_zap_raw(ZAP_OP_SI_STATUS, &[]).unwrap();
        bad_size[12..16].copy_from_slice(&25u32.to_le_bytes());
        assert!(decode_zap_raw(&bad_size).is_err());

        let mut bad_rel = encode_zap_raw(ZAP_OP_SI_SLASH, &[1, 2, 3, 4]).unwrap();
        bad_rel[16..20].copy_from_slice(&12u32.to_le_bytes());
        assert!(decode_zap_raw(&bad_rel).is_err());

        // 5. Bad / mismatched opcodes
        assert!(encode_zap_raw(0x0100, &[]).is_err());
        let status_frame = SiStatusRequest.encode_frame().unwrap();
        assert!(SiBindRequest::decode_frame(&status_frame).is_err());
        assert!(SiReceiptRequest::decode_frame(&status_frame).is_err());
        assert!(SiSlashRequest::decode_frame(&status_frame).is_err());
        assert!(SiPromoteRequest::decode_frame(&status_frame).is_err());

        // 6. Out-of-range work_class / asset_kind / boolean tags / trailing bytes / invalid UTF-8
        let mut bad_wc = SiReceiptRequest::from_submission(&sample_cross_lang_poui_submission())
            .unwrap()
            .encode_payload()
            .unwrap();
        bad_wc[0] = 4;
        assert!(SiReceiptRequest::decode_payload(&bad_wc).is_err());

        let mut bad_bool = SiReceiptRequest::from_submission(&sample_cross_lang_poui_submission())
            .unwrap()
            .encode_payload()
            .unwrap();
        bad_bool[1] = 2;
        assert!(SiReceiptRequest::decode_payload(&bad_bool).is_err());

        let mut trailing = SiGuardStepRequest::new(false, true, 60, 1, 0).encode_payload();
        trailing.push(0x00);
        assert!(SiGuardStepRequest::decode_payload(&trailing).is_err());

        let truncated_guard = &trailing[..17];
        assert!(SiGuardStepRequest::decode_payload(truncated_guard).is_err());

        let mut bad_asset = SiPromoteRequest {
            asset_kind: 0,
            content_sha256: [1; 32],
            parent_sha256: [2; 32],
            base_expert_bank_sha256: [3; 32],
            max_overlay_bytes: 1024,
            rollback_on_canary_fail: true,
            sku_id: "sku".into(),
            namespace: "ns".into(),
        }
        .encode_payload()
        .unwrap();
        bad_asset[0] = 7;
        assert!(SiPromoteRequest::decode_payload(&bad_asset).is_err());

        // Invalid UTF-8 in length-prefixed string
        let bad_utf8_bind = [0x00, 0x02, 0xFF, 0xFE, 0x00, 0x00];
        assert!(SiBindRequest::decode_payload(&bad_utf8_bind).is_err());

        // 7. Stream-level oversize frame (> MAX_ZAP_FRAME) fails closed without allocation
        let oversize_len = (MAX_ZAP_FRAME + 1).to_be_bytes();
        let mut cursor = io::Cursor::new(oversize_len);
        let err = read_zap_frame(&mut cursor).await.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        // Stream-level undersize frame (< 24 bytes) fails closed
        let undersize_len = 12u32.to_be_bytes();
        let mut cursor = io::Cursor::new(undersize_len);
        let err = read_zap_frame(&mut cursor).await.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        // Stream-level truncated body fails closed
        let mut truncated_stream = Vec::new();
        truncated_stream.extend_from_slice(&32u32.to_be_bytes());
        truncated_stream.extend_from_slice(&[0u8; 10]);
        let mut cursor = io::Cursor::new(truncated_stream);
        let err = read_zap_frame(&mut cursor).await.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);

        // Stream-level truncated 4-byte length prefix fails closed
        let mut cursor = io::Cursor::new([0x00u8, 0x00]);
        let err = read_zap_frame(&mut cursor).await.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);

        // Stream-level clean EOF returns Ok(None)
        let mut cursor = io::Cursor::new(&[][..]);
        assert!(read_zap_frame(&mut cursor).await.unwrap().is_none());

        // Client fails closed when peer answers with wrong response opcode
        let (client_io, mut server_io) = tokio::io::duplex(4096);
        let bad_server = tokio::spawn(async move {
            let _req = read_zap_frame(&mut server_io).await.unwrap().unwrap();
            let wrong_resp = SiGuardStepResponse {
                status: 0,
                action: 0,
                guard_state: 0,
                flags: 0,
                last_preemption_ms: 0,
            }
            .encode_frame()
            .unwrap();
            write_zap_frame(&mut server_io, &wrong_resp).await.unwrap();
        });
        let mut client = SiZapStream::new(client_io);
        assert!(client.status().await.is_err());
        bad_server.await.unwrap();
    }
}
