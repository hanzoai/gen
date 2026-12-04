//! Native ZAP binary transport (`zaphttp` v0.3 + router envelopes + binary
//! `HarnessProfileStatus` control/event frames) for `gen ↔ hanzod` and
//! `gen ↔ Enso` (`hanzoai/gen#28`).
//!
//! Wire framing is 100% byte-compatible with `hanzoai/node/zap` (`zaphttp`),
//! `@zap-proto/zap`, and `hanzoai/cloud` (`zap-proto.io/http`):
//! - ZAP-HTTP messages on the socket: `[u32 BE length][frame]`
//! - Router envelopes on the socket:  `[u32 LE length][frame]`
//! - 16-byte header: `ZAP\0` magic, `u16 LE` version, `u16 LE` flags
//!   (`flags >> 8` = frame type), `u32 LE` root offset, `u32 LE` frame size.
//!
//! External third-party LLM provider APIs (OpenAI / Anthropic / Gemini) that do
//! not speak ZAP stay strictly on HTTPS+JSON.

use anyhow::{anyhow, bail, Context, Result};
use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpStream;
#[cfg(unix)]
use tokio::net::UnixStream;

use crate::contract::{HarnessProfile, HarnessProfileStatus, HarnessVerificationStatus};
use crate::event::ProfilePhase;
use crate::root::Root;

pub const MAGIC: &[u8; 4] = b"ZAP\0";
pub const HEADER: usize = 16;
const SLOTS: usize = 48;
pub const MAX_FRAME: u32 = 64 << 20;

pub const FRAME_REQUEST: u16 = 0x01;
pub const FRAME_RESPONSE: u16 = 0x02;
pub const FRAME_HEAD: u16 = 0x03;
pub const FRAME_DATA: u16 = 0x04;
pub const FRAME_END: u16 = 0x05;
/// Native binary control/event frame carrying `(ProfilePhase, HarnessProfileStatus)`.
pub const FRAME_HARNESS_PROFILE: u16 = 0x10;
pub const FRAME_ROUTER: u16 = 200;

/// Canonical MIME content type for binary ZAP `HarnessProfileStatus` frames.
pub const CONTENT_TYPE_ZAP_PROFILE: &str = "application/vnd.hanzo.zap.harness-profile";

/// Default TCP port for `zap://host` endpoints when no port is specified (`hanzod`).
pub const DEFAULT_ZAP_PORT: u16 = 3690;

/// Default per-RPC connect/read timeout on ZAP sockets.
const DEFAULT_ZAP_TIMEOUT: Duration = Duration::from_secs(180);

/// One `zaphttp` request frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Request {
    pub method: String,
    pub target: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    /// The path without its query string.
    pub fn path(&self) -> &str {
        self.target.split('?').next().unwrap_or("")
    }

    pub fn bearer(&self) -> Option<&str> {
        self.header("authorization")?.strip_prefix("Bearer ")
    }
}

/// One `zaphttp` response frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Response {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Response {
    pub fn json(status: u16, v: &serde_json::Value) -> Response {
        Response {
            status,
            headers: vec![("Content-Type".into(), "application/json".into())],
            body: serde_json::to_vec(v).unwrap_or_default(),
        }
    }

    pub fn error(status: u16, why: &str) -> Response {
        Response::json(status, &serde_json::json!({ "error": why }))
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

pub fn frame_type(f: &[u8]) -> Option<u16> {
    if f.len() < HEADER || &f[0..4] != MAGIC {
        return None;
    }
    Some(u16::from_le_bytes([f[6], f[7]]) >> 8)
}

pub async fn read_frame<R: AsyncRead + Unpin>(r: &mut R) -> io::Result<Option<Vec<u8>>> {
    let mut p = [0u8; 4];
    match r.read_exact(&mut p).await {
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let n = u32::from_be_bytes(p);
    if n == 0 || n > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("frame of {n} bytes"),
        ));
    }
    let mut buf = vec![0u8; n as usize];
    r.read_exact(&mut buf).await?;
    Ok(Some(buf))
}

pub async fn write_frame<W: AsyncWrite + Unpin>(w: &mut W, f: &[u8]) -> io::Result<()> {
    w.write_all(&(f.len() as u32).to_be_bytes()).await?;
    w.write_all(f).await?;
    w.flush().await
}

pub async fn read_router_frame<R: AsyncRead + Unpin>(r: &mut R) -> io::Result<Option<Vec<u8>>> {
    let mut p = [0u8; 4];
    match r.read_exact(&mut p).await {
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let n = u32::from_le_bytes(p);
    if n == 0 || n > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("router frame of {n} bytes"),
        ));
    }
    let mut buf = vec![0u8; n as usize];
    r.read_exact(&mut buf).await?;
    Ok(Some(buf))
}

pub async fn write_router_frame<W: AsyncWrite + Unpin>(w: &mut W, f: &[u8]) -> io::Result<()> {
    w.write_all(&(f.len() as u32).to_le_bytes()).await?;
    w.write_all(f).await?;
    w.flush().await
}

fn bad(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why.to_string())
}

fn valid(f: &[u8]) -> io::Result<usize> {
    if f.len() < HEADER || &f[0..4] != MAGIC {
        return Err(bad("not a ZAP frame"));
    }
    let version = u16::from_le_bytes([f[4], f[5]]);
    if version != 1 && version != 2 {
        return Err(bad("unknown ZAP version"));
    }
    let root = u32::from_le_bytes([f[8], f[9], f[10], f[11]]) as usize;
    let size = u32::from_le_bytes([f[12], f[13], f[14], f[15]]) as usize;
    if size < HEADER || size > f.len() || root < HEADER || root + SLOTS > size {
        return Err(bad("frame geometry"));
    }
    Ok(size)
}

fn read_var(f: &[u8], size: usize, slot: usize) -> io::Result<&[u8]> {
    if slot + 8 > size {
        return Err(bad("slot past frame"));
    }
    let rel = u32::from_le_bytes(f[slot..slot + 4].try_into().unwrap()) as usize;
    if rel == 0 {
        return Ok(&[]);
    }
    let len = u32::from_le_bytes(f[slot + 4..slot + 8].try_into().unwrap()) as usize;
    let start = slot.checked_add(rel).ok_or_else(|| bad("overflow"))?;
    let end = start.checked_add(len).ok_or_else(|| bad("overflow"))?;
    if start < HEADER || end > size {
        return Err(bad("field past frame"));
    }
    Ok(&f[start..end])
}

fn put_var(f: &mut Vec<u8>, slot: usize, data: &[u8]) {
    if data.is_empty() {
        return;
    }
    let start = f.len();
    f.extend_from_slice(data);
    patch(f, slot, start);
}

fn patch(f: &mut [u8], slot: usize, start: usize) {
    let rel = (start - slot) as u32;
    let len = (f.len() - start) as u32;
    f[slot..slot + 4].copy_from_slice(&rel.to_le_bytes());
    f[slot + 4..slot + 8].copy_from_slice(&len.to_le_bytes());
}

fn headers_in(raw: &[u8]) -> io::Result<Vec<(String, String)>> {
    if raw.is_empty() {
        return Ok(vec![]);
    }
    let u32at = |at: usize| -> io::Result<usize> {
        raw.get(at..at + 4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize)
            .ok_or_else(|| bad("headers"))
    };
    let count = u32at(0)?;
    let mut at = 4;
    let mut out = Vec::new();
    for _ in 0..count.min(1024) {
        let kl = u32at(at)?;
        let k = raw.get(at + 4..at + 4 + kl).ok_or_else(|| bad("headers"))?;
        at += 4 + kl;
        let vl = u32at(at)?;
        let v = raw.get(at + 4..at + 4 + vl).ok_or_else(|| bad("headers"))?;
        at += 4 + vl;
        out.push((
            String::from_utf8_lossy(k).into_owned(),
            String::from_utf8_lossy(v).into_owned(),
        ));
    }
    Ok(out)
}

fn headers_out(f: &mut Vec<u8>, slot: usize, headers: &[(String, String)]) {
    if headers.is_empty() {
        return;
    }
    let start = f.len();
    f.extend_from_slice(&(headers.len() as u32).to_le_bytes());
    for (k, v) in headers {
        f.extend_from_slice(&(k.len() as u32).to_le_bytes());
        f.extend_from_slice(k.as_bytes());
        f.extend_from_slice(&(v.len() as u32).to_le_bytes());
        f.extend_from_slice(v.as_bytes());
    }
    patch(f, slot, start);
}

fn begin(version: u16, kind: u16) -> Vec<u8> {
    let mut f = Vec::with_capacity(256);
    f.extend_from_slice(MAGIC);
    f.extend_from_slice(&version.to_le_bytes());
    f.extend_from_slice(&(kind << 8).to_le_bytes());
    f.extend_from_slice(&(HEADER as u32).to_le_bytes());
    f.extend_from_slice(&0u32.to_le_bytes());
    f.resize(HEADER + SLOTS, 0);
    f
}

fn finish(mut f: Vec<u8>) -> Vec<u8> {
    let size = f.len() as u32;
    f[12..16].copy_from_slice(&size.to_le_bytes());
    f
}

pub fn encode_request(r: &Request) -> Vec<u8> {
    let mut f = begin(1, FRAME_REQUEST);
    put_var(&mut f, HEADER, r.method.as_bytes());
    put_var(&mut f, HEADER + 8, r.target.as_bytes());
    put_var(&mut f, HEADER + 16, b"HTTP/1.1");
    headers_out(&mut f, HEADER + 24, &r.headers);
    put_var(&mut f, HEADER + 32, &r.body);
    finish(f)
}

pub fn decode_request(f: &[u8]) -> io::Result<Request> {
    let size = valid(f)?;
    if frame_type(f) != Some(FRAME_REQUEST) {
        return Err(bad("not a request frame"));
    }
    let root = HEADER;
    let text = |slot| read_var(f, size, root + slot).map(|b| String::from_utf8_lossy(b).into_owned());
    Ok(Request {
        method: text(0)?,
        target: text(8)?,
        headers: headers_in(read_var(f, size, root + 24)?)?,
        body: read_var(f, size, root + 32)?.to_vec(),
    })
}

pub fn encode_response(r: &Response) -> Vec<u8> {
    let mut f = begin(1, FRAME_RESPONSE);
    f[HEADER..HEADER + 2].copy_from_slice(&r.status.to_le_bytes());
    put_var(&mut f, HEADER + 16, b"ZAP-HTTP/1.0");
    headers_out(&mut f, HEADER + 24, &r.headers);
    put_var(&mut f, HEADER + 32, &r.body);
    finish(f)
}

pub fn decode_response(f: &[u8]) -> io::Result<Response> {
    let size = valid(f)?;
    if frame_type(f) != Some(FRAME_RESPONSE) {
        return Err(bad("not a single-frame response"));
    }
    let root = HEADER;
    Ok(Response {
        status: u16::from_le_bytes([f[root], f[root + 1]]),
        headers: headers_in(read_var(f, size, root + 24)?)?,
        body: read_var(f, size, root + 32)?.to_vec(),
    })
}

/// A streamed response's head frame: status and headers, no body.
pub fn decode_head(f: &[u8]) -> io::Result<Response> {
    let size = valid(f)?;
    if frame_type(f) != Some(FRAME_HEAD) {
        return Err(bad("not a response head"));
    }
    Ok(Response {
        status: u16::from_le_bytes([f[HEADER], f[HEADER + 1]]),
        headers: headers_in(read_var(f, size, HEADER + 24)?)?,
        body: vec![],
    })
}

/// A data frame's chunk: one bytes slot at the root.
pub fn data_chunk(f: &[u8]) -> io::Result<&[u8]> {
    let size = valid(f)?;
    read_var(f, size, HEADER)
}

// ---- router envelopes (Dev / Enso sessions, byte-identical to @zap-proto/zap & Go router) ----

fn valid_router_object(f: &[u8], object: usize) -> io::Result<usize> {
    if f.len() < HEADER || &f[0..4] != MAGIC {
        return Err(bad("not a ZAP frame"));
    }
    if frame_type(f) != Some(FRAME_ROUTER) {
        return Err(bad("not a router envelope"));
    }
    let root = u32::from_le_bytes(f[8..12].try_into().unwrap()) as usize;
    let size = u32::from_le_bytes(f[12..16].try_into().unwrap()) as usize;
    if size < HEADER || size > f.len() || root < HEADER || root + object > size {
        return Err(bad("envelope geometry"));
    }
    Ok(size)
}

pub fn router_cap(f: &[u8]) -> io::Result<&[u8]> {
    let size = valid_router_object(f, 28)?;
    let root = u32::from_le_bytes(f[8..12].try_into().unwrap()) as usize;
    read_var(f, size, root + 12)
}

pub fn router_request(method: u32, promise: u32, cap: &[u8], payload: &[u8]) -> Vec<u8> {
    let mut f = Vec::with_capacity(HEADER + 28 + cap.len() + payload.len());
    f.extend_from_slice(MAGIC);
    f.extend_from_slice(&2u16.to_le_bytes());
    f.extend_from_slice(&(FRAME_ROUTER << 8).to_le_bytes());
    f.extend_from_slice(&(HEADER as u32).to_le_bytes());
    f.extend_from_slice(&0u32.to_le_bytes());
    f.extend_from_slice(&method.to_le_bytes());
    f.extend_from_slice(&promise.to_le_bytes());
    f.extend_from_slice(&0u32.to_le_bytes());
    f.resize(HEADER + 28, 0);
    put_var(&mut f, HEADER + 12, cap);
    put_var(&mut f, HEADER + 20, payload);
    finish(f)
}

pub fn router_request_parts(f: &[u8]) -> io::Result<(u32, u32, &[u8], &[u8])> {
    let size = valid_router_object(f, 28)?;
    let root = u32::from_le_bytes(f[8..12].try_into().unwrap()) as usize;
    let word = |at: usize| u32::from_le_bytes(f[root + at..root + at + 4].try_into().unwrap());
    Ok((
        word(0),
        word(4),
        read_var(f, size, root + 12)?,
        read_var(f, size, root + 20)?,
    ))
}

pub fn router_response(status: u32, promise: u32, body: &[u8]) -> Vec<u8> {
    let mut f = Vec::with_capacity(HEADER + 20 + body.len());
    f.extend_from_slice(MAGIC);
    f.extend_from_slice(&2u16.to_le_bytes());
    f.extend_from_slice(&(FRAME_ROUTER << 8).to_le_bytes());
    f.extend_from_slice(&(HEADER as u32).to_le_bytes());
    f.extend_from_slice(&0u32.to_le_bytes());
    f.extend_from_slice(&status.to_le_bytes());
    f.extend_from_slice(&promise.to_le_bytes());
    f.resize(HEADER + 20, 0);
    put_var(&mut f, HEADER + 12, body);
    finish(f)
}

pub fn router_response_parts(f: &[u8]) -> io::Result<(u32, u32, &[u8])> {
    let size = valid_router_object(f, 20)?;
    let root = u32::from_le_bytes(f[8..12].try_into().unwrap()) as usize;
    let word = |at: usize| u32::from_le_bytes(f[root + at..root + at + 4].try_into().unwrap());
    Ok((word(0), word(4), read_var(f, size, root + 12)?))
}

// ---- native binary ZAP control/event frame for HarnessProfileStatus ----

fn encode_phase(p: ProfilePhase) -> u8 {
    match p {
        ProfilePhase::Start => 0,
        ProfilePhase::Resume => 1,
        ProfilePhase::Compaction => 2,
    }
}

fn decode_phase(b: u8) -> io::Result<ProfilePhase> {
    match b {
        0 => Ok(ProfilePhase::Start),
        1 => Ok(ProfilePhase::Resume),
        2 => Ok(ProfilePhase::Compaction),
        _ => Err(bad("invalid ProfilePhase tag")),
    }
}

fn encode_profile(p: HarnessProfile) -> u8 {
    match p {
        HarnessProfile::Structured => 0,
        HarnessProfile::Minimal => 1,
        HarnessProfile::Adaptive => 2,
    }
}

fn decode_profile(b: u8) -> io::Result<HarnessProfile> {
    match b {
        0 => Ok(HarnessProfile::Structured),
        1 => Ok(HarnessProfile::Minimal),
        2 => Ok(HarnessProfile::Adaptive),
        _ => Err(bad("invalid HarnessProfile tag")),
    }
}

fn encode_verification(v: HarnessVerificationStatus) -> u8 {
    match v {
        HarnessVerificationStatus::Structured => 0,
        HarnessVerificationStatus::VerifiedMinimal => 1,
        HarnessVerificationStatus::ExternalUnverified => 2,
    }
}

fn decode_verification(b: u8) -> io::Result<HarnessVerificationStatus> {
    match b {
        0 => Ok(HarnessVerificationStatus::Structured),
        1 => Ok(HarnessVerificationStatus::VerifiedMinimal),
        2 => Ok(HarnessVerificationStatus::ExternalUnverified),
        _ => Err(bad("invalid HarnessVerificationStatus tag")),
    }
}

fn strings_out(f: &mut Vec<u8>, slot: usize, items: &[String]) {
    if items.is_empty() {
        return;
    }
    let start = f.len();
    f.extend_from_slice(&(items.len() as u32).to_le_bytes());
    for item in items {
        f.extend_from_slice(&(item.len() as u32).to_le_bytes());
        f.extend_from_slice(item.as_bytes());
    }
    patch(f, slot, start);
}

fn strings_in(raw: &[u8]) -> io::Result<Vec<String>> {
    if raw.is_empty() {
        return Ok(Vec::new());
    }
    let u32at = |at: usize| -> io::Result<usize> {
        raw.get(at..at + 4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize)
            .ok_or_else(|| bad("string list"))
    };
    let count = u32at(0)?;
    let mut at = 4;
    let mut out = Vec::with_capacity(count.min(256));
    for _ in 0..count.min(1024) {
        let len = u32at(at)?;
        let bytes = raw.get(at + 4..at + 4 + len).ok_or_else(|| bad("string item"))?;
        at += 4 + len;
        out.push(String::from_utf8_lossy(bytes).into_owned());
    }
    Ok(out)
}

/// Encode `(ProfilePhase, HarnessProfileStatus)` into a native binary ZAP v2
/// control/event frame (`FRAME_HARNESS_PROFILE = 0x10`, zero JSON overhead).
pub fn encode_harness_profile_frame(
    phase: ProfilePhase,
    status: &HarnessProfileStatus,
) -> Vec<u8> {
    let mut f = begin(2, FRAME_HARNESS_PROFILE);
    let root = HEADER;
    f[root] = encode_phase(phase);
    f[root + 1] = encode_profile(status.requested_profile);
    f[root + 2] = encode_profile(status.effective_profile);
    f[root + 3] = encode_verification(status.verification_status);
    f[root + 4] = u8::from(status.verified_minimal);
    f[root + 8..root + 12]
        .copy_from_slice(&(status.model_facing_tool_count as u32).to_le_bytes());
    f[root + 12..root + 16]
        .copy_from_slice(&(status.tool_schema_bytes as u32).to_le_bytes());
    put_var(&mut f, root + 16, status.provider.as_bytes());
    put_var(&mut f, root + 24, status.sandbox_mode.as_bytes());
    if let Some(reason) = &status.fallback_reason {
        put_var(&mut f, root + 32, reason.as_bytes());
    }
    strings_out(&mut f, root + 40, &status.tool_names);
    finish(f)
}

/// Decode a native binary ZAP `FRAME_HARNESS_PROFILE` frame into
/// `(ProfilePhase, HarnessProfileStatus)`.
pub fn decode_harness_profile_frame(f: &[u8]) -> io::Result<(ProfilePhase, HarnessProfileStatus)> {
    let size = valid(f)?;
    if frame_type(f) != Some(FRAME_HARNESS_PROFILE) {
        return Err(bad("not a harness profile ZAP frame"));
    }
    let root = u32::from_le_bytes(f[8..12].try_into().unwrap()) as usize;
    let phase = decode_phase(f[root])?;
    let requested_profile = decode_profile(f[root + 1])?;
    let effective_profile = decode_profile(f[root + 2])?;
    let verification_status = decode_verification(f[root + 3])?;
    let verified_minimal = match f[root + 4] {
        0 => false,
        1 => true,
        _ => return Err(bad("invalid verified_minimal bool")),
    };
    let model_facing_tool_count =
        u32::from_le_bytes(f[root + 8..root + 12].try_into().unwrap()) as usize;
    let tool_schema_bytes =
        u32::from_le_bytes(f[root + 12..root + 16].try_into().unwrap()) as usize;
    let provider = String::from_utf8_lossy(read_var(f, size, root + 16)?).into_owned();
    let sandbox_mode = String::from_utf8_lossy(read_var(f, size, root + 24)?).into_owned();
    let fallback_raw = read_var(f, size, root + 32)?;
    let fallback_reason = (!fallback_raw.is_empty())
        .then(|| String::from_utf8_lossy(fallback_raw).into_owned());
    let tool_names = strings_in(read_var(f, size, root + 40)?)?;
    Ok((
        phase,
        HarnessProfileStatus {
            requested_profile,
            effective_profile,
            model_facing_tool_count,
            tool_names,
            tool_schema_bytes,
            verified_minimal,
            verification_status,
            provider,
            sandbox_mode,
            fallback_reason,
        },
    ))
}

// ---- ZAP endpoint addressing & async socket client ----

/// Parsed native ZAP socket address (`zap://host:port` TCP or `zap+unix://` Unix socket).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ZapAddr {
    Tcp(String),
    #[cfg(unix)]
    Unix(PathBuf),
}

impl ZapAddr {
    /// Whether `raw` explicitly names a ZAP endpoint scheme (`zap://`, `zap+unix://`, `unix://`).
    pub fn is_zap_url(raw: &str) -> bool {
        let s = raw.trim();
        s.starts_with("zap://") || s.starts_with("zap+unix://") || s.starts_with("unix://")
    }

    /// Parse a ZAP endpoint URL (`zap://host[:port]`, `zap+unix:///path`, `unix:///path`,
    /// or a bare `host:port` / Unix socket path).
    pub fn parse(raw: &str) -> Result<Self> {
        let s = raw.trim();
        if s.is_empty() {
            bail!("empty ZAP address");
        }
        if let Some(rest) = s
            .strip_prefix("zap+unix://")
            .or_else(|| s.strip_prefix("unix://"))
        {
            #[cfg(unix)]
            {
                let path = rest.trim();
                if path.is_empty() {
                    bail!("empty Unix socket path in '{s}'");
                }
                return Ok(ZapAddr::Unix(PathBuf::from(path)));
            }
            #[cfg(not(unix))]
            {
                let _ = rest;
                bail!("Unix domain ZAP sockets are not supported on this platform");
            }
        }
        if let Some(rest) = s.strip_prefix("zap://") {
            let authority = rest.split('/').next().unwrap_or("").trim();
            if authority.is_empty() {
                bail!("empty host in ZAP URL '{s}'");
            }
            let addr = if authority.contains(':') {
                authority.to_string()
            } else {
                format!("{authority}:{DEFAULT_ZAP_PORT}")
            };
            return Ok(ZapAddr::Tcp(addr));
        }
        #[cfg(unix)]
        if s.starts_with('/') {
            return Ok(ZapAddr::Unix(PathBuf::from(s)));
        }
        if s.contains(':') {
            return Ok(ZapAddr::Tcp(s.to_string()));
        }
        Ok(ZapAddr::Tcp(format!("{s}:{DEFAULT_ZAP_PORT}")))
    }

    /// Parse `raw` only when it explicitly carries a ZAP scheme.
    pub fn parse_if_zap(raw: &str) -> Result<Option<Self>> {
        if Self::is_zap_url(raw) {
            Ok(Some(Self::parse(raw)?))
        } else {
            Ok(None)
        }
    }

    /// Whether this ZAP address targets loopback / local machine IPC.
    pub fn is_local(&self) -> bool {
        match self {
            ZapAddr::Tcp(addr) => {
                addr.starts_with("127.0.0.1:")
                    || addr.starts_with("localhost:")
                    || addr.starts_with("[::1]:")
            }
            #[cfg(unix)]
            ZapAddr::Unix(_) => true,
        }
    }

    /// Discover a native ZAP endpoint for a Hanzo Gateway / local `hanzod` route.
    ///
    /// Precedence:
    /// 1. Explicit `zap://` / `zap+unix://` / `unix://` in `api`
    /// 2. Explicit `explicit_zap` override (e.g. `MinimalPolicy::zap_addr`)
    /// 3. `HANZO_ZAP_ADDR` env var (supplied by caller so tests stay hermetic)
    /// 4. Local `hanzod.zap.sock` under `root` when `api` targets loopback (`127.0.0.1`/`localhost`)
    pub fn discover(
        root: &Root,
        api: &str,
        explicit_zap: Option<&ZapAddr>,
        env_zap: Option<&str>,
    ) -> Result<Option<Self>> {
        if let Some(addr) = Self::parse_if_zap(api)? {
            return Ok(Some(addr));
        }
        if let Some(addr) = explicit_zap {
            return Ok(Some(addr.clone()));
        }
        if let Some(raw) = env_zap.map(str::trim).filter(|s| !s.is_empty()) {
            return Ok(Some(Self::parse(raw)?));
        }
        #[cfg(unix)]
        {
            // Only auto-upgrade to `hanzod.zap.sock` for the default local
            // `hanzod` HTTP endpoints (`:3690` / `:36900`). Never hijack an
            // explicit custom HTTP URL (e.g. `http://127.0.0.1:19191`).
            if is_default_hanzod_http(api) {
                for candidate in [
                    root.data().join("hanzod.zap.sock"),
                    root.data().join("hanzo").join("hanzod.zap.sock"),
                ] {
                    if is_unix_socket(&candidate) {
                        return Ok(Some(ZapAddr::Unix(candidate)));
                    }
                }
            }
        }
        #[cfg(not(unix))]
        let _ = root;
        Ok(None)
    }
}

#[cfg(unix)]
fn is_default_hanzod_http(api: &str) -> bool {
    let trimmed = api.trim().trim_end_matches('/');
    let Some(rest) = trimmed.strip_prefix("http://") else {
        return false;
    };
    let host_port = rest.split('/').next().unwrap_or("");
    matches!(
        host_port,
        "127.0.0.1:3690"
            | "localhost:3690"
            | "[::1]:3690"
            | "127.0.0.1:36900"
            | "localhost:36900"
            | "[::1]:36900"
    )
}

#[cfg(unix)]
fn is_unix_socket(path: &Path) -> bool {
    use std::os::unix::fs::FileTypeExt;
    std::fs::symlink_metadata(path)
        .map(|m| m.file_type().is_socket())
        .unwrap_or(false)
}

/// Async native ZAP client speaking `zaphttp` v0.3 and router envelopes over
/// TCP (`zap://`) or Unix domain sockets (`zap+unix://` / `hanzod.zap.sock`).
#[derive(Debug, Clone)]
pub struct ZapClient {
    addr: ZapAddr,
    timeout: Duration,
}

impl ZapClient {
    pub fn new(addr: ZapAddr) -> Self {
        Self {
            addr,
            timeout: DEFAULT_ZAP_TIMEOUT,
        }
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    pub fn addr(&self) -> &ZapAddr {
        &self.addr
    }

    /// Execute one `zaphttp` request/response round-trip over a native ZAP binary socket.
    /// Transparently handles both single-frame (`FRAME_RESPONSE`) and streamed
    /// (`FRAME_HEAD` + `FRAME_DATA`* + `FRAME_END`) responses.
    pub async fn request(&self, req: &Request) -> Result<Response> {
        tokio::time::timeout(self.timeout, self.request_inner(req))
            .await
            .map_err(|_| anyhow!("ZAP request to {:?} timed out after {}s", self.addr, self.timeout.as_secs()))?
    }

    async fn request_inner(&self, req: &Request) -> Result<Response> {
        let frame = encode_request(req);
        match &self.addr {
            ZapAddr::Tcp(addr) => {
                let mut stream = TcpStream::connect(addr)
                    .await
                    .with_context(|| format!("connecting ZAP TCP {addr}"))?;
                exchange_http_frame(&mut stream, &frame).await
            }
            #[cfg(unix)]
            ZapAddr::Unix(path) => {
                let mut stream = UnixStream::connect(path)
                    .await
                    .with_context(|| format!("connecting ZAP Unix socket {}", path.display()))?;
                exchange_http_frame(&mut stream, &frame).await
            }
        }
    }

    /// Execute one `FRAME_ROUTER` envelope RPC (`[u32 LE length][frame]`).
    pub async fn router_call(
        &self,
        method: u32,
        promise: u32,
        cap: &[u8],
        payload: &[u8],
    ) -> Result<(u32, u32, Vec<u8>)> {
        tokio::time::timeout(
            self.timeout,
            self.router_call_inner(method, promise, cap, payload),
        )
        .await
        .map_err(|_| anyhow!("ZAP router call to {:?} timed out", self.addr))?
    }

    async fn router_call_inner(
        &self,
        method: u32,
        promise: u32,
        cap: &[u8],
        payload: &[u8],
    ) -> Result<(u32, u32, Vec<u8>)> {
        let frame = router_request(method, promise, cap, payload);
        let resp_bytes = match &self.addr {
            ZapAddr::Tcp(addr) => {
                let mut stream = TcpStream::connect(addr)
                    .await
                    .with_context(|| format!("connecting ZAP router TCP {addr}"))?;
                write_router_frame(&mut stream, &frame).await?;
                read_router_frame(&mut stream)
                    .await?
                    .ok_or_else(|| anyhow!("ZAP router closed connection without response"))?
            }
            #[cfg(unix)]
            ZapAddr::Unix(path) => {
                let mut stream = UnixStream::connect(path)
                    .await
                    .with_context(|| format!("connecting ZAP router Unix {}", path.display()))?;
                write_router_frame(&mut stream, &frame).await?;
                read_router_frame(&mut stream)
                    .await?
                    .ok_or_else(|| anyhow!("ZAP router closed connection without response"))?
            }
        };
        let (status, resp_promise, body) =
            router_response_parts(&resp_bytes).context("decoding ZAP router response")?;
        Ok((status, resp_promise, body.to_vec()))
    }

    /// Emit a native binary `FRAME_HARNESS_PROFILE` control/event frame over ZAP
    /// (`POST /v1/agents/sessions/{session_id}/events` with `CONTENT_TYPE_ZAP_PROFILE`).
    pub async fn send_harness_profile_event(
        &self,
        session_id: &str,
        token: &str,
        org: Option<&str>,
        phase: ProfilePhase,
        status: &HarnessProfileStatus,
    ) -> Result<Response> {
        let mut headers = vec![
            ("Content-Type".to_string(), CONTENT_TYPE_ZAP_PROFILE.to_string()),
            ("X-Hanzo-Event-Kind".to_string(), "status".to_string()),
            ("X-Hanzo-Event-Type".to_string(), "harness-profile".to_string()),
            ("X-Hanzo-Event-Phase".to_string(), phase.as_str().to_string()),
        ];
        if !token.trim().is_empty() {
            headers.push(("Authorization".to_string(), format!("Bearer {token}")));
        }
        if let Some(o) = org.map(str::trim).filter(|s| !s.is_empty()) {
            headers.push(("X-Org-Id".to_string(), o.to_string()));
        }
        let body = encode_harness_profile_frame(phase, status);
        let req = Request {
            method: "POST".to_string(),
            target: format!("/v1/agents/sessions/{session_id}/events"),
            headers,
            body,
        };
        self.request(&req).await
    }
}

async fn exchange_http_frame<S: AsyncRead + AsyncWrite + Unpin>(
    stream: &mut S,
    req_frame: &[u8],
) -> Result<Response> {
    write_frame(stream, req_frame)
        .await
        .context("writing ZAP request frame")?;
    let first = read_frame(stream)
        .await
        .context("reading ZAP response frame")?
        .ok_or_else(|| anyhow!("ZAP peer closed connection without a response frame"))?;

    match frame_type(&first) {
        Some(FRAME_RESPONSE) => decode_response(&first).context("decoding ZAP response frame"),
        Some(FRAME_HEAD) => {
            let mut resp = decode_head(&first).context("decoding ZAP head frame")?;
            while let Some(next) = read_frame(stream)
                .await
                .context("reading streamed ZAP chunk")?
            {
                match frame_type(&next) {
                    Some(FRAME_DATA) => {
                        let chunk = data_chunk(&next).context("decoding ZAP data chunk")?;
                        resp.body.extend_from_slice(chunk);
                    }
                    Some(FRAME_END) => break,
                    other => bail!("unexpected ZAP stream frame type {other:?}"),
                }
            }
            Ok(resp)
        }
        other => bail!("unexpected ZAP response frame type {other:?}"),
    }
}

/// Read `HANZO_ZAP_ADDR` from process environment in production builds.
/// Hermetic unit tests pass explicit `zap://` URLs or `MinimalPolicy::zap_addr`.
#[cfg(not(test))]
pub fn env_zap_addr() -> Option<String> {
    std::env::var("HANZO_ZAP_ADDR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

#[cfg(test)]
pub fn env_zap_addr() -> Option<String> {
    None
}

#[cfg(test)]
#[path = "zap_tests.rs"]
mod tests;
