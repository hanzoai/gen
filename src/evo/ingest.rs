//! Fail-closed HIP-0310 §5.3 zero-trust trace intake, PII/secret/policy quarantine,
//! 6-gram FNV-1a evaluation corpus decontamination, Axis-1 anonymous mode, and
//! symmetric 1:1 scientific discovery/falsification credit ledger (`hanzo-evo ingest`).
//!
//! Pure Rust, zero external regex dependencies, zero environment variable reads,
//! and zero plaintext retention in quarantine logs.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::wsp::math::hex_encode;

use super::safetensors::{fast_sha256_hex, sha256_bytes_32, worker_threads};

/// Schema version for `hanzo-evo ingest` JSON receipts.
pub const INGEST_RECEIPT_SCHEMA_VERSION: &str = "hanzo-evo-ingest-receipt/v1";

/// Normative HIP-0310 §5.3 evaluation corpus decontamination n-gram width.
pub const DECONTAM_NGRAM: usize = 6;

/// Constitutional HIP-0310 §6.4 symmetric 1:1 credit ratio between verified
/// falsifications and confirmed improvements.
pub const FALSIFICATION_TO_DISCOVERY_RATIO: f64 = 1.0;

// =========================================================================
// Zero-plaintext PII / Secret / Private-Repo / Policy Scanner
// (SHA-256 digests only — zero raw street addresses or ZIP codes in binary)
// =========================================================================

const PII_NUM_HASH: &str = "4f6ceab7942f9dece7e2e0e93b2c16560d49670d2187082af547c3c3dd339460";
const PII_STREET_2GRAM_HASH: &str =
    "9b6b05d3b0653fd9694e1af86d583b357387a5ef0fa96d78b9afaf683a2086db";
const PII_2GRAM_HASHES: &[&str] =
    &["e5cf400c4ddf73d735d659b5b226079a2b5499fb088e2005e8998b6dd7964682"];
const PII_3GRAM_HASHES: &[&str] =
    &["3648f1c0ecd8a7be61076de66511862f6f95f2f2fa2b91219cdfddcdf860cd37"];
const PII_GLUED_TOKEN_HASHES: &[&str] = &[
    "6fd7941f688a2a3c8a4bb84fddafaabaee5dcfe052cccf08c71908a1f9359a00",
    "9cf680e1a75aad83512b88fc76696938cc075e8a1d95f16742f9e84a42a337b4",
];

const fn hex_nibble(b: u8) -> u8 {
    match b {
        b'0'..=b'9' => b - b'0',
        b'a'..=b'f' => b - b'a' + 10,
        b'A'..=b'F' => b - b'A' + 10,
        _ => 0xff,
    }
}

const fn decode_hex_32_const(hex: &str) -> [u8; 32] {
    let bytes = hex.as_bytes();
    assert!(bytes.len() == 64);
    let mut out = [0u8; 32];
    let mut i = 0usize;
    while i < 32 {
        let hi = hex_nibble(bytes[i * 2]);
        let lo = hex_nibble(bytes[i * 2 + 1]);
        assert!(hi != 0xff && lo != 0xff);
        out[i] = (hi << 4) | lo;
        i += 1;
    }
    out
}

fn decode_hex_32(hex: &str) -> Option<[u8; 32]> {
    let bytes = hex.as_bytes();
    if bytes.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = hex_nibble(bytes[i * 2]);
        let lo = hex_nibble(bytes[i * 2 + 1]);
        if hi == 0xff || lo == 0xff {
            return None;
        }
        out[i] = (hi << 4) | lo;
    }
    Some(out)
}

const PII_NUM_BYTES: [u8; 32] = decode_hex_32_const(PII_NUM_HASH);
const PII_STREET_2GRAM_BYTES: [u8; 32] = decode_hex_32_const(PII_STREET_2GRAM_HASH);
const PII_2GRAM_BYTES: &[[u8; 32]] = &[decode_hex_32_const(PII_2GRAM_HASHES[0])];
const PII_3GRAM_BYTES: &[[u8; 32]] = &[decode_hex_32_const(PII_3GRAM_HASHES[0])];
const PII_GLUED_TOKEN_BYTES: &[[u8; 32]] = &[
    decode_hex_32_const(PII_GLUED_TOKEN_HASHES[0]),
    decode_hex_32_const(PII_GLUED_TOKEN_HASHES[1]),
];

/// Reusable per-thread token scratch buffer holding space-joined lowercase ASCII
/// alphanumeric tokens (`joined`) and their `(start, end)` byte ranges (`spans`).
/// Enables zero-copy 1/2/3-gram SHA-256 hashing and zero-alloc postal pattern matching.
#[derive(Default)]
struct TokenScratch {
    joined: Vec<u8>,
    spans: Vec<(usize, usize)>,
    num_positions: Vec<usize>,
    street_positions: Vec<usize>,
}

impl TokenScratch {
    /// Populate `self.joined` and `self.spans` in one single pass over `text.as_bytes()`.
    /// Also returns fast byte-presence flags for short-circuiting specialized scanners.
    #[inline]
    fn tokenize_with_flags(&mut self, text: &str) -> ByteFlags {
        self.joined.clear();
        self.spans.clear();
        let bytes = text.as_bytes();
        let mut flags = ByteFlags::default();
        let mut in_tok = false;
        let mut tok_start = 0usize;

        for &b in bytes {
            if b.is_ascii_alphanumeric() {
                if b.is_ascii_digit() {
                    flags.has_digit = true;
                }
                if !in_tok {
                    if !self.spans.is_empty() {
                        self.joined.push(b' ');
                    }
                    tok_start = self.joined.len();
                    in_tok = true;
                }
                self.joined.push(b.to_ascii_lowercase());
            } else {
                if in_tok {
                    self.spans.push((tok_start, self.joined.len()));
                    in_tok = false;
                }
                match b {
                    b'@' => flags.has_at = true,
                    b'-' => flags.has_dash = true,
                    b'_' => flags.has_underscore = true,
                    b'/' => flags.has_slash = true,
                    b'\\' => flags.has_backslash = true,
                    _ => {}
                }
            }
        }
        if in_tok {
            self.spans.push((tok_start, self.joined.len()));
        }
        flags
    }
}

#[derive(Default, Clone, Copy)]
struct ByteFlags {
    has_at: bool,
    has_dash: bool,
    has_underscore: bool,
    has_slash: bool,
    has_backslash: bool,
    has_digit: bool,
}

/// Lowercase ASCII alphanumeric tokenization (`[a-z0-9]+`).
pub fn tokenize_alnum_lower(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            tokens.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

#[inline]
fn detect_digest_blocklist_from_scratch(
    scratch: &mut TokenScratch,
    num_hash: Option<&[u8; 32]>,
    street_2gram_hash: Option<&[u8; 32]>,
    two_gram_hashes: &[[u8; 32]],
    three_gram_hashes: &[[u8; 32]],
    glued_token_hashes: &[[u8; 32]],
) -> bool {
    let n = scratch.spans.len();
    if n == 0 {
        return false;
    }
    scratch.num_positions.clear();
    scratch.street_positions.clear();
    let buf = &scratch.joined;
    let spans = &scratch.spans;

    for i in 0..n {
        let (s0, e0) = spans[i];
        let h1 = sha256_bytes_32(&buf[s0..e0]);
        if glued_token_hashes.contains(&h1) {
            return true;
        }
        if num_hash.is_some_and(|nh| &h1 == nh) {
            scratch.num_positions.push(i);
        }
        if i + 1 < n {
            let (_, e1) = spans[i + 1];
            let h2 = sha256_bytes_32(&buf[s0..e1]);
            if two_gram_hashes.contains(&h2) {
                return true;
            }
            if street_2gram_hash.is_some_and(|sh| &h2 == sh) {
                scratch.street_positions.push(i);
            }
        }
        if i + 2 < n {
            let (_, e2) = spans[i + 2];
            let h3 = sha256_bytes_32(&buf[s0..e2]);
            if three_gram_hashes.contains(&h3) {
                return true;
            }
        }
    }

    for &np in &scratch.num_positions {
        for &sp in &scratch.street_positions {
            if np.abs_diff(sp) <= 8 {
                return true;
            }
        }
    }
    false
}

/// Generic SHA-256 token / 2-gram / 3-gram / proximity matcher (zero plaintext).
pub fn detect_digest_blocklist_match(
    text: &str,
    num_hash: &str,
    street_2gram_hash: &str,
    two_gram_hashes: &[&str],
    three_gram_hashes: &[&str],
    glued_token_hashes: &[&str],
) -> bool {
    let mut scratch = TokenScratch::default();
    scratch.tokenize_with_flags(text);
    let nh = decode_hex_32(num_hash);
    let sh = decode_hex_32(street_2gram_hash);
    let two: Vec<[u8; 32]> = two_gram_hashes
        .iter()
        .filter_map(|h| decode_hex_32(h))
        .collect();
    let three: Vec<[u8; 32]> = three_gram_hashes
        .iter()
        .filter_map(|h| decode_hex_32(h))
        .collect();
    let glued: Vec<[u8; 32]> = glued_token_hashes
        .iter()
        .filter_map(|h| decode_hex_32(h))
        .collect();
    detect_digest_blocklist_from_scratch(
        &mut scratch,
        nh.as_ref(),
        sh.as_ref(),
        &two,
        &three,
        &glued,
    )
}

/// Detect prohibited residential/postal PII using SHA-256 digests only.
pub fn detect_prohibited_pii_address(text: &str) -> bool {
    let mut scratch = TokenScratch::default();
    scratch.tokenize_with_flags(text);
    detect_digest_blocklist_from_scratch(
        &mut scratch,
        Some(&PII_NUM_BYTES),
        Some(&PII_STREET_2GRAM_BYTES),
        PII_2GRAM_BYTES,
        PII_3GRAM_BYTES,
        PII_GLUED_TOKEN_BYTES,
    )
}

#[inline]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline]
fn is_left_boundary(bytes: &[u8], idx: usize) -> bool {
    idx == 0 || !is_word_byte(bytes[idx - 1])
}

#[inline]
fn is_right_boundary(bytes: &[u8], end: usize) -> bool {
    end >= bytes.len() || !is_word_byte(bytes[end])
}

#[inline]
fn starts_with_ignore_ascii_case(haystack: &[u8], needle_lower: &[u8]) -> bool {
    if haystack.len() < needle_lower.len() {
        return false;
    }
    for (&h, &n) in haystack.iter().zip(needle_lower.iter()) {
        if h.to_ascii_lowercase() != n {
            return false;
        }
    }
    true
}

#[inline]
fn contains_ignore_ascii_case(haystack: &[u8], needle_lower: &[u8]) -> bool {
    if needle_lower.is_empty() {
        return true;
    }
    if haystack.len() < needle_lower.len() {
        return false;
    }
    let first = needle_lower[0];
    let first_upper = first.to_ascii_uppercase();
    let limit = haystack.len() - needle_lower.len();
    for i in 0..=limit {
        let b = haystack[i];
        if (b == first || b == first_upper)
            && starts_with_ignore_ascii_case(&haystack[i..], needle_lower)
        {
            return true;
        }
    }
    false
}

/// Detect AWS IAM/STS access key IDs (`AKIA...` / `ASIA...`, 20 chars).
fn detect_aws_access_key(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() < 20 {
        return false;
    }
    for i in 0..=bytes.len() - 20 {
        if bytes[i] != b'A' {
            continue;
        }
        let b1 = bytes[i + 1];
        if (b1 == b'K' || b1 == b'S')
            && bytes[i + 2] == b'I'
            && bytes[i + 3] == b'A'
            && is_left_boundary(bytes, i)
            && bytes[i + 4..i + 20]
                .iter()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
            && is_right_boundary(bytes, i + 20)
        {
            return true;
        }
    }
    false
}

/// Detect OpenAI / Anthropic / Stripe-style `sk-` API keys (`>= 20` payload chars).
fn detect_openai_api_key(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i + 23 <= bytes.len() {
        if bytes[i] == b's'
            && bytes[i + 1] == b'k'
            && bytes[i + 2] == b'-'
            && is_left_boundary(bytes, i)
        {
            let mut j = i + 3;
            for sub in [&b"proj-"[..], &b"live-"[..], &b"test-"[..], &b"ant-"[..]] {
                if bytes[j..].starts_with(sub) {
                    j += sub.len();
                    break;
                }
            }
            let payload_start = j;
            while j < bytes.len()
                && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_' || bytes[j] == b'-')
            {
                j += 1;
            }
            if j - payload_start >= 20 && is_right_boundary(bytes, j) {
                return true;
            }
            i = j;
        } else {
            i += 1;
        }
    }
    false
}

/// Detect GitHub PAT / OAuth tokens (`ghp_`, `github_pat_`, `gho_`, `ghu_`, `ghs_`).
fn detect_github_token(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() < 24 {
        return false;
    }
    let mut i = 0usize;
    while i + 24 <= bytes.len() {
        if bytes[i] == b'g' && is_left_boundary(bytes, i) {
            let tail = &bytes[i..];
            let matched = if tail.starts_with(b"ghp_")
                || tail.starts_with(b"gho_")
                || tail.starts_with(b"ghu_")
                || tail.starts_with(b"ghs_")
            {
                Some((4usize, false))
            } else if tail.starts_with(b"github_pat_") {
                Some((11usize, true))
            } else {
                None
            };
            if let Some((plen, allow_underscore)) = matched {
                let start = i + plen;
                let mut j = start;
                while j < bytes.len()
                    && (bytes[j].is_ascii_alphanumeric()
                        || (allow_underscore && bytes[j] == b'_'))
                {
                    j += 1;
                }
                if j - start >= 20 && is_right_boundary(bytes, j) {
                    return true;
                }
                i = j;
                continue;
            }
        }
        i += 1;
    }
    false
}

/// Detect HuggingFace tokens (`hf_[A-Za-z0-9]{20,}`).
fn detect_hf_token(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i + 23 <= bytes.len() {
        if bytes[i] == b'h'
            && bytes[i + 1] == b'f'
            && bytes[i + 2] == b'_'
            && is_left_boundary(bytes, i)
        {
            let start = i + 3;
            let mut j = start;
            while j < bytes.len() && bytes[j].is_ascii_alphanumeric() {
                j += 1;
            }
            if j - start >= 20 && is_right_boundary(bytes, j) {
                return true;
            }
            i = j;
        } else {
            i += 1;
        }
    }
    false
}

/// Detect HTTP `Bearer <token>` authorization credentials (`>= 16` token chars).
/// Zero-alloc case-insensitive scan.
fn detect_bearer_token(text: &str) -> bool {
    let bytes = text.as_bytes();
    const NEEDLE: &[u8] = b"bearer";
    if bytes.len() < NEEDLE.len() + 17 {
        return false;
    }
    let mut i = 0usize;
    while i + NEEDLE.len() + 17 <= bytes.len() {
        let b = bytes[i];
        if (b == b'b' || b == b'B')
            && is_left_boundary(bytes, i)
            && starts_with_ignore_ascii_case(&bytes[i..], NEEDLE)
        {
            let mut j = i + NEEDLE.len();
            if j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
                while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
                    j += 1;
                }
                let start = j;
                while j < bytes.len()
                    && (bytes[j].is_ascii_alphanumeric()
                        || matches!(bytes[j], b'.' | b'_' | b'-' | b'+' | b'/' | b'='))
                {
                    j += 1;
                }
                if j - start >= 16 {
                    return true;
                }
                i = j;
                continue;
            }
        }
        i += 1;
    }
    false
}

/// Detect PEM/OpenSSH private key headers (`-----BEGIN .* PRIVATE KEY-----`).
fn detect_private_key_block(text: &str) -> bool {
    let begin_marker = "-----BEGIN ";
    let end_marker = "PRIVATE KEY-----";
    let mut offset = 0usize;
    while let Some(pos) = text[offset..].find(begin_marker) {
        let start = offset + pos + begin_marker.len();
        let line_end = text[start..]
            .find(['\n', '\r'])
            .map(|rel| start + rel)
            .unwrap_or(text.len());
        let header_tail = &text[start..line_end];
        if header_tail.len() <= 80 && header_tail.contains(end_marker) {
            return true;
        }
        offset = start;
    }
    false
}

/// Detect US SSN patterns (`\b\d{3}-\d{2}-\d{4}\b`).
fn detect_ssn_pii(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() < 11 {
        return false;
    }
    for i in 0..=bytes.len() - 11 {
        if bytes[i + 3] != b'-' || bytes[i + 6] != b'-' {
            continue;
        }
        let left_ok = i == 0 || (!bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'-');
        let right_ok = i + 11 == bytes.len()
            || (!bytes[i + 11].is_ascii_alphanumeric() && bytes[i + 11] != b'-');
        if !left_ok || !right_ok {
            continue;
        }
        if bytes[i].is_ascii_digit()
            && bytes[i + 1].is_ascii_digit()
            && bytes[i + 2].is_ascii_digit()
            && bytes[i + 4].is_ascii_digit()
            && bytes[i + 5].is_ascii_digit()
            && bytes[i + 7].is_ascii_digit()
            && bytes[i + 8].is_ascii_digit()
            && bytes[i + 9].is_ascii_digit()
            && bytes[i + 10].is_ascii_digit()
        {
            return true;
        }
    }
    false
}

/// Detect email addresses (`local@domain.tld`).
fn detect_email_pii(text: &str) -> bool {
    let bytes = text.as_bytes();
    for (at, &b) in bytes.iter().enumerate() {
        if b != b'@' || at == 0 || at + 4 >= bytes.len() {
            continue;
        }
        let mut l = at;
        while l > 0
            && (bytes[l - 1].is_ascii_alphanumeric()
                || matches!(bytes[l - 1], b'.' | b'_' | b'%' | b'+' | b'-'))
        {
            l -= 1;
        }
        if l == at || bytes[l] == b'.' || bytes[at - 1] == b'.' {
            continue;
        }
        let mut r = at + 1;
        while r < bytes.len()
            && (bytes[r].is_ascii_alphanumeric() || matches!(bytes[r], b'.' | b'-'))
        {
            r += 1;
        }
        let domain = &bytes[at + 1..r];
        if domain.len() < 4
            || domain[0] == b'.'
            || domain[domain.len() - 1] == b'.'
            || domain.windows(2).any(|w| w == b"..")
        {
            continue;
        }
        if let Some(last_dot) = domain.iter().rposition(|&c| c == b'.') {
            let tld = &domain[last_dot + 1..];
            if last_dot >= 1 && tld.len() >= 2 && tld.iter().all(u8::is_ascii_alphabetic) {
                return true;
            }
        }
    }
    false
}

/// Detect local OS user directory paths (`/Users/<name>/`, `/home/<name>/`, `C:\Users\`).
fn detect_local_user_path(text: &str, has_slash: bool, has_backslash: bool) -> bool {
    let bytes = text.as_bytes();
    if has_slash {
        let mut i = 0usize;
        while i + 6 < bytes.len() {
            if bytes[i] == b'/' {
                let tail = &bytes[i..];
                let plen = if tail.starts_with(b"/Users/") {
                    7
                } else if tail.starts_with(b"/home/") {
                    6
                } else {
                    0
                };
                if plen > 0 {
                    let name_start = i + plen;
                    let mut j = name_start;
                    while j < bytes.len()
                        && (bytes[j].is_ascii_alphanumeric()
                            || matches!(bytes[j], b'.' | b'_' | b'-'))
                    {
                        j += 1;
                    }
                    if j > name_start
                        && (j == bytes.len() || bytes[j] == b'/' || bytes[j] == b'\\')
                    {
                        return true;
                    }
                }
            }
            i += 1;
        }
    }
    if has_backslash
        && (contains_ignore_ascii_case(bytes, b"c:\\users\\")
            || contains_ignore_ascii_case(bytes, b"c:\\\\users\\\\"))
    {
        return true;
    }
    false
}

/// Detect private `hanzo-inc/` repository markers and private R2 storage URLs (zero-alloc).
fn detect_private_repo_or_r2(text: &str, has_slash: bool) -> Option<&'static str> {
    if !has_slash {
        return None;
    }
    let bytes = text.as_bytes();
    const MARKER: &[u8] = b"hanzo-inc/";
    let mut i = 0usize;
    while i + MARKER.len() <= bytes.len() {
        let b = bytes[i];
        if (b == b'h' || b == b'H')
            && is_left_boundary(bytes, i)
            && starts_with_ignore_ascii_case(&bytes[i..], MARKER)
        {
            return Some("private_hanzo_inc_repo");
        }
        i += 1;
    }
    if contains_ignore_ascii_case(bytes, b"r2.cloudflarestorage.com/") {
        return Some("private_r2_url");
    }
    None
}

/// Detect prohibited `Co-CEO` executive title violations while allowing explicit
/// negative policy reminders (e.g., `"not a co-ceo"`, `"never refer to ... co-ceo"`).
/// Zero-alloc fast path when no `co-ceo`/`coceo` match is present.
pub fn detect_co_ceo_violation(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() < 5 {
        return false;
    }
    let mut i = 0usize;
    while i + 5 <= bytes.len() {
        let b = bytes[i];
        if b != b'c' && b != b'C' {
            i += 1;
            continue;
        }
        let mlen = if starts_with_ignore_ascii_case(&bytes[i..], b"co-ceo") {
            6
        } else if starts_with_ignore_ascii_case(&bytes[i..], b"coceo") {
            5
        } else {
            i += 1;
            continue;
        };
        if !is_left_boundary(bytes, i) || !is_right_boundary(bytes, i + mlen) {
            i += 1;
            continue;
        }
        // Only allocate lowercase slice for the <= 60-byte context window when matched.
        let mut win_start = i.saturating_sub(60);
        while win_start < i && !text.is_char_boundary(win_start) {
            win_start += 1;
        }
        let raw_ctx = text[win_start..i].to_ascii_lowercase();
        let sentence_ctx = raw_ctx
            .rsplit(['.', '\n', ';'])
            .next()
            .unwrap_or(&raw_ctx)
            .trim_end();

        let negated_direct = [
            "not",
            "never",
            "isn't",
            "is not",
            "rather than",
            "instead of",
            "not as",
            "not a",
            "not the",
            "never a",
            "never the",
            "isn't a",
            "is not a",
            "rather than a",
            "instead of a",
            "not as a",
        ]
        .iter()
        .any(|prefix| {
            sentence_ctx.ends_with(prefix)
                && (sentence_ctx.len() == prefix.len()
                    || !is_word_byte(sentence_ctx.as_bytes()[sentence_ctx.len() - prefix.len() - 1]))
        });

        let negated_verb = [
            "never call",
            "never refer to",
            "never title",
            "never describe",
        ]
        .iter()
        .any(|phrase| sentence_ctx.contains(phrase));

        if !negated_direct && !negated_verb {
            return true;
        }
        i += mlen;
    }
    false
}

/// Detect generic US street address or state+ZIP structures without embedding any
/// real street address or ZIP code in source, reusing `TokenScratch`.
fn detect_generic_postal_address_from_scratch(text: &str, scratch: &TokenScratch) -> bool {
    const US_STATES: &[[u8; 2]] = &[
        *b"CA", *b"NY", *b"TX", *b"FL", *b"WA", *b"MA", *b"IL", *b"CO", *b"NV", *b"OR", *b"DE",
        *b"NJ", *b"PA", *b"VA", *b"GA",
    ];
    let bytes = text.as_bytes();
    // 1. US State + 5-digit ZIP (e.g., `ST 12345`)
    if bytes.len() >= 8 {
        for i in 0..=bytes.len() - 8 {
            if bytes[i + 2] != b' ' || !bytes[i].is_ascii_uppercase() || !is_left_boundary(bytes, i)
            {
                continue;
            }
            let pair = [bytes[i], bytes[i + 1]];
            if US_STATES.contains(&pair) {
                let mut j = i + 3;
                while j < bytes.len() && bytes[j] == b' ' {
                    j += 1;
                }
                if j + 5 <= bytes.len()
                    && bytes[j..j + 5].iter().all(u8::is_ascii_digit)
                    && is_right_boundary(bytes, j + 5)
                {
                    return true;
                }
            }
        }
    }

    // 2. Generic `suite|ste <digits>` or `<digits> <word> <street-suffix>`
    const STREET_SUFFIXES: &[&[u8]] = &[
        b"street",
        b"st",
        b"avenue",
        b"ave",
        b"boulevard",
        b"blvd",
        b"road",
        b"rd",
        b"drive",
        b"dr",
        b"lane",
        b"ln",
        b"way",
        b"court",
        b"ct",
        b"building",
        b"bldg",
    ];
    let buf = &scratch.joined;
    let spans = &scratch.spans;
    for w in spans.windows(2) {
        let t0 = &buf[w[0].0..w[0].1];
        if t0 == b"suite" || t0 == b"ste" {
            let t1 = &buf[w[1].0..w[1].1];
            if (1..=5).contains(&t1.len()) && t1.iter().all(u8::is_ascii_digit) {
                return true;
            }
        }
    }
    for w in spans.windows(3) {
        let t0 = &buf[w[0].0..w[0].1];
        if (1..=5).contains(&t0.len()) && t0.iter().all(u8::is_ascii_digit) {
            let t1 = &buf[w[1].0..w[1].1];
            let t2 = &buf[w[2].0..w[2].1];
            if t1.iter().any(u8::is_ascii_alphabetic) && STREET_SUFFIXES.contains(&t2) {
                return true;
            }
        }
    }
    false
}

fn scan_text_violations_into(text: &str, scratch: &mut TokenScratch, hits: &mut Vec<String>) {
    let flags = scratch.tokenize_with_flags(text);

    if detect_aws_access_key(text) {
        push_unique(hits, "policy_violation:aws_access_key");
    }
    if flags.has_dash && detect_openai_api_key(text) {
        push_unique(hits, "policy_violation:openai_api_key");
    }
    if flags.has_underscore && detect_github_token(text) {
        push_unique(hits, "policy_violation:github_token");
    }
    if flags.has_underscore && detect_hf_token(text) {
        push_unique(hits, "policy_violation:hf_token");
    }
    if detect_bearer_token(text) {
        push_unique(hits, "policy_violation:bearer_token");
    }
    if flags.has_dash && detect_private_key_block(text) {
        push_unique(hits, "policy_violation:private_key_block");
    }
    if flags.has_dash && flags.has_digit && detect_ssn_pii(text) {
        push_unique(hits, "policy_violation:ssn_pii");
    }
    if flags.has_at && detect_email_pii(text) {
        push_unique(hits, "policy_violation:email_pii");
    }
    if (flags.has_slash || flags.has_backslash)
        && detect_local_user_path(text, flags.has_slash, flags.has_backslash)
    {
        push_unique(hits, "policy_violation:local_user_path");
    }
    if let Some(label) = detect_private_repo_or_r2(text, flags.has_slash) {
        let code = format!("policy_violation:{label}");
        if !hits.iter().any(|h| h == &code) {
            hits.push(code);
        }
    }
    if detect_digest_blocklist_from_scratch(
        scratch,
        Some(&PII_NUM_BYTES),
        Some(&PII_STREET_2GRAM_BYTES),
        PII_2GRAM_BYTES,
        PII_3GRAM_BYTES,
        PII_GLUED_TOKEN_BYTES,
    ) {
        push_unique(hits, "policy_violation:prohibited_pii_address");
    }
    if flags.has_digit && detect_generic_postal_address_from_scratch(text, scratch) {
        push_unique(hits, "policy_violation:street_or_postal_address");
    }
    if detect_co_ceo_violation(text) {
        push_unique(hits, "policy_violation:co_ceo_title");
    }
}

#[inline]
fn push_unique(hits: &mut Vec<String>, code: &str) {
    if !hits.iter().any(|h| h == code) {
        hits.push(code.to_string());
    }
}

/// Scan a text buffer for all HIP-0310 §5.3 PII, secret, private-repo, and policy violations.
/// Returns ONLY symbolic policy violation codes (NEVER raw matched substrings).
pub fn scan_text_violations(text: &str) -> Vec<String> {
    let mut scratch = TokenScratch::default();
    let mut hits = Vec::new();
    scan_text_violations_into(text, &mut scratch, &mut hits);
    hits
}

/// Recursively visit borrowed JSON string slices with zero allocation.
fn visit_json_str_refs<F>(val: &Value, skip_receipt_meta: bool, f: &mut F)
where
    F: FnMut(&str),
{
    match val {
        Value::String(s) => f(s.as_str()),
        Value::Array(arr) => {
            for item in arr {
                visit_json_str_refs(item, skip_receipt_meta, f);
            }
        }
        Value::Object(map) => {
            for (k, v) in map {
                if skip_receipt_meta
                    && matches!(
                        k.as_str(),
                        "verifier_receipt"
                            | "node_id"
                            | "owner_id"
                            | "outcome"
                            | "contribution_kind"
                            | "kind"
                            | "timestamp_utc"
                    )
                {
                    continue;
                }
                visit_json_str_refs(v, skip_receipt_meta, f);
            }
        }
        _ => {}
    }
}

/// Recursively collect borrowed JSON string slices (zero `String` clones).
fn collect_json_str_refs<'a>(val: &'a Value, skip_receipt_meta: bool, out: &mut Vec<&'a str>) {
    match val {
        Value::String(s) => out.push(s.as_str()),
        Value::Array(arr) => {
            for item in arr {
                collect_json_str_refs(item, skip_receipt_meta, out);
            }
        }
        Value::Object(map) => {
            for (k, v) in map {
                if skip_receipt_meta
                    && matches!(
                        k.as_str(),
                        "verifier_receipt"
                            | "node_id"
                            | "owner_id"
                            | "outcome"
                            | "contribution_kind"
                            | "kind"
                            | "timestamp_utc"
                    )
                {
                    continue;
                }
                collect_json_str_refs(v, skip_receipt_meta, out);
            }
        }
        _ => {}
    }
}

// =========================================================================
// 6-Gram FNV-1a Evaluation Corpus Decontamination (HIP-0310 §5.3)
// =========================================================================

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Deterministic 64-bit FNV-1a hash over a contiguous slice of normalized tokens.
pub fn hash_ngram_fnv1a(tokens: &[String]) -> u64 {
    let mut h: u64 = FNV_OFFSET_BASIS;
    for t in tokens {
        for b in t.as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(FNV_PRIME);
        }
        h ^= 0x20;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// Zero-alloc rolling 6-gram FNV-1a visitor over raw `&str` slices.
/// Produces 100% bit-for-bit identical `u64` hashes to `hash_ngram_fnv1a(&tokenize_alnum_lower(text))`.
#[inline]
fn visit_text_6grams_zero_alloc<F>(text: &str, mut on_hash: F) -> bool
where
    F: FnMut(u64) -> bool,
{
    let bytes = text.as_bytes();
    let mut ring: [(usize, usize); DECONTAM_NGRAM] = [(0, 0); DECONTAM_NGRAM];
    let mut count = 0usize;
    let mut i = 0usize;
    let len = bytes.len();

    while i < len {
        while i < len && !bytes[i].is_ascii_alphanumeric() {
            i += 1;
        }
        if i >= len {
            break;
        }
        let start = i;
        while i < len && bytes[i].is_ascii_alphanumeric() {
            i += 1;
        }
        ring[count % DECONTAM_NGRAM] = (start, i);
        count += 1;
        if count >= DECONTAM_NGRAM {
            let mut h = FNV_OFFSET_BASIS;
            let base = count - DECONTAM_NGRAM;
            for k in 0..DECONTAM_NGRAM {
                let (s, e) = ring[(base + k) % DECONTAM_NGRAM];
                for &b in &bytes[s..e] {
                    h ^= u64::from(b.to_ascii_lowercase());
                    h = h.wrapping_mul(FNV_PRIME);
                }
                h ^= 0x20;
                h = h.wrapping_mul(FNV_PRIME);
            }
            if on_hash(h) {
                return true;
            }
        }
    }
    false
}

/// Zero-alloc rolling 6-gram FNV-1a visitor across multiple `&str` parts treated as space-joined
/// (`parts.join(" ")`), avoiding temporary joined-string allocations.
#[inline]
fn visit_parts_6grams_zero_alloc<F>(parts: &[&str], mut on_hash: F) -> bool
where
    F: FnMut(u64) -> bool,
{
    let mut ring: [(usize, usize, usize); DECONTAM_NGRAM] = [(0, 0, 0); DECONTAM_NGRAM];
    let mut count = 0usize;

    for (p_idx, &part) in parts.iter().enumerate() {
        let bytes = part.as_bytes();
        let len = bytes.len();
        let mut i = 0usize;
        while i < len {
            while i < len && !bytes[i].is_ascii_alphanumeric() {
                i += 1;
            }
            if i >= len {
                break;
            }
            let start = i;
            while i < len && bytes[i].is_ascii_alphanumeric() {
                i += 1;
            }
            ring[count % DECONTAM_NGRAM] = (p_idx, start, i);
            count += 1;
            if count >= DECONTAM_NGRAM {
                let mut h = FNV_OFFSET_BASIS;
                let base = count - DECONTAM_NGRAM;
                for k in 0..DECONTAM_NGRAM {
                    let (pi, s, e) = ring[(base + k) % DECONTAM_NGRAM];
                    for &b in &parts[pi].as_bytes()[s..e] {
                        h ^= u64::from(b.to_ascii_lowercase());
                        h = h.wrapping_mul(FNV_PRIME);
                    }
                    h ^= 0x20;
                    h = h.wrapping_mul(FNV_PRIME);
                }
                if on_hash(h) {
                    return true;
                }
            }
        }
    }
    false
}

#[inline]
fn index_text_ngrams(text: &str, set: &mut HashSet<u64>) {
    visit_text_6grams_zero_alloc(text, |h| {
        set.insert(h);
        false
    });
}

fn index_eval_line(line: &str, set: &mut HashSet<u64>) {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return;
    }
    // Fast path: non-JSON lines (e.g. `.txt`/`.md` corpora) don't start with `{` or `[` or `"`.
    let first = trimmed.as_bytes()[0];
    if matches!(first, b'{' | b'[' | b'"') {
        if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
            let mut str_refs = Vec::new();
            collect_json_str_refs(&val, true, &mut str_refs);
            for &s in &str_refs {
                index_text_ngrams(s, set);
            }
            if str_refs.len() > 1 {
                visit_parts_6grams_zero_alloc(&str_refs, |h| {
                    set.insert(h);
                    false
                });
            }
            return;
        }
    }
    index_text_ngrams(trimmed, set);
}

fn index_content_lines(content: &str, set: &mut HashSet<u64>) {
    if content.len() < 131_072 {
        for line in content.lines() {
            index_eval_line(line, set);
        }
        return;
    }
    let lines: Vec<&str> = content.lines().collect();
    let threads = worker_threads(lines.len().div_ceil(256));
    if threads <= 1 {
        for line in lines {
            index_eval_line(line, set);
        }
        return;
    }
    let chunk_size = lines.len().div_ceil(threads);
    let partial_sets: Vec<HashSet<u64>> = std::thread::scope(|s| {
        let handles: Vec<_> = lines
            .chunks(chunk_size)
            .map(|chunk| {
                s.spawn(move || {
                    let mut local = HashSet::with_capacity(chunk.len() * 16);
                    for &line in chunk {
                        index_eval_line(line, &mut local);
                    }
                    local
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("eval index worker panicked"))
            .collect()
    });
    let extra: usize = partial_sets.iter().map(HashSet::len).sum();
    set.reserve(extra);
    for local in partial_sets {
        set.extend(local);
    }
}

/// Build a 6-gram FNV-1a decontamination index from a file (`.jsonl`/`.txt`/`.json`/`.md`)
/// or recursively from a directory.
pub fn build_eval_ngram_index(corpus_path: &Path) -> Result<HashSet<u64>> {
    let mut set = HashSet::new();
    fn visit(dir: &Path, set: &mut HashSet<u64>) -> Result<()> {
        let entries = fs::read_dir(dir)
            .with_context(|| format!("failed to read eval corpus dir '{}'", dir.display()))?;
        for entry in entries {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() {
                visit(&path, set)?;
                continue;
            }
            let ext = path
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if !matches!(ext.as_str(), "txt" | "json" | "jsonl" | "md") {
                continue;
            }
            let content = fs::read_to_string(&path)
                .with_context(|| format!("failed to read eval corpus file '{}'", path.display()))?;
            index_content_lines(&content, set);
        }
        Ok(())
    }

    if corpus_path.is_file() {
        let content = fs::read_to_string(corpus_path)
            .with_context(|| format!("failed to read eval corpus '{}'", corpus_path.display()))?;
        index_content_lines(&content, &mut set);
    } else if corpus_path.is_dir() {
        visit(corpus_path, &mut set)?;
    } else {
        bail!(
            "eval corpus path '{}' does not exist",
            corpus_path.display()
        );
    }
    Ok(set)
}

/// Return `true` if `text` shares any contiguous 6-gram with `index`.
pub fn has_eval_overlap(text: &str, index: &HashSet<u64>) -> bool {
    if index.is_empty() {
        return false;
    }
    visit_text_6grams_zero_alloc(text, |h| index.contains(&h))
}

#[inline]
fn has_eval_overlap_parts(parts: &[&str], index: &HashSet<u64>) -> bool {
    if index.is_empty() {
        return false;
    }
    visit_parts_6grams_zero_alloc(parts, |h| index.contains(&h))
}

// =========================================================================
// Verifier Receipt Validation & Axis-1 Anonymous Tokens
// =========================================================================

/// Validate HIP-0310 §5.3 mandatory execution-verified `verifier_receipt`.
pub fn validate_verifier_receipt(row: &Value) -> std::result::Result<(), String> {
    let Some(vr) = row.get("verifier_receipt").and_then(Value::as_object) else {
        return Err("missing_verifier_receipt".to_string());
    };
    match vr.get("exit_code").and_then(Value::as_i64) {
        Some(0) => {}
        Some(code) => return Err(format!("verifier_exit_code_nonzero:{code}")),
        None => return Err("missing_verifier_exit_code".to_string()),
    }
    let sha = vr
        .get("verifier_sha256")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if sha.len() < 16
        || !sha.bytes().all(|b| b.is_ascii_hexdigit())
        || sha.bytes().all(|b| b == b'0')
    {
        return Err("invalid_verifier_sha256".to_string());
    }
    Ok(())
}

/// Derive a one-way ephemeral Axis-1 anonymous token `anon-<16-hex>` from
/// `SHA256(salt || batch_sha256 || row_index)`.
pub fn derive_anonymous_row_token(salt: &str, batch_sha256: &str, row_index: usize) -> String {
    let mut ctx = ring::digest::Context::new(&ring::digest::SHA256);
    ctx.update(salt.as_bytes());
    ctx.update(batch_sha256.as_bytes());
    ctx.update(&(row_index as u64).to_be_bytes());
    let digest = ctx.finish();
    let hex = hex_encode(&digest.as_ref()[..8]);
    format!("anon-{hex}")
}

/// Derive a one-way ephemeral Axis-1 batch token `anon-<16-hex>` from `SHA256(salt || batch_sha256)`.
pub fn derive_anonymous_batch_token(salt: &str, batch_sha256: &str) -> String {
    let mut ctx = ring::digest::Context::new(&ring::digest::SHA256);
    ctx.update(b"hanzo:evo:anon-batch:v1\0");
    ctx.update(salt.as_bytes());
    ctx.update(batch_sha256.as_bytes());
    let digest = ctx.finish();
    let hex = hex_encode(&digest.as_ref()[..8]);
    format!("anon-{hex}")
}

// =========================================================================
// Intake Options, Quarantine Entry, Ledger Record & Report
// =========================================================================

/// Configuration for [`run_ingest_traces`].
#[derive(Debug, Clone)]
pub struct IngestConfig {
    pub traces_path: PathBuf,
    pub out_dir: PathBuf,
    pub eval_corpus: Option<PathBuf>,
    pub anonymous: bool,
    pub salt: Option<String>,
    pub timestamp_utc: Option<String>,
}

/// Zero-plaintext quarantine record written to `<out_dir>/quarantine_traces.jsonl`.
/// MUST NEVER include raw offending trace text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuarantineRecord {
    pub timestamp_utc: String,
    pub node_id: String,
    pub anonymous: bool,
    pub reasons: Vec<String>,
    pub raw_sha256: String,
}

/// Symmetric 1:1 Scientific Discovery Credit breakdown (HIP-0310 §6.4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SymmetricCreditSummary {
    pub ratio: String,
    pub falsification_to_discovery_ratio: f64,
    pub discovery_credits: f64,
    pub falsification_credits: f64,
    pub total_credits: f64,
}

/// Ledger entry appended to `<out_dir>/intake_ledger.jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IntakeLedgerRecord {
    pub timestamp_utc: String,
    pub kind: String,
    pub node_id: String,
    pub anonymous: bool,
    pub free_tier_boost_eligible: bool,
    pub batch_sha256: String,
    pub total_rows: usize,
    pub accepted_rows: usize,
    pub quarantined_rows: usize,
    pub discovery_credits: f64,
    pub falsification_credits: f64,
    pub falsification_to_discovery_ratio: f64,
    pub reasons: Vec<String>,
    pub clean_traces_path: String,
    pub quarantine_traces_path: String,
}

/// Full JSON report returned by `hanzo-evo ingest`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IngestReport {
    pub schema_version: String,
    pub kind: String,
    pub timestamp_utc: String,
    pub node_id: String,
    pub anonymous: bool,
    pub free_tier_boost_eligible: bool,
    pub wallet_required: bool,
    pub poui_stake_required: bool,
    pub batch_sha256: String,
    pub total_rows: usize,
    pub accepted_rows: usize,
    pub quarantined_rows: usize,
    pub discovery_credits: f64,
    pub falsification_credits: f64,
    pub falsification_to_discovery_ratio: f64,
    pub symmetric_credits: SymmetricCreditSummary,
    pub reason_counts: BTreeMap<String, usize>,
    pub clean_traces_path: String,
    pub quarantine_traces_path: String,
    pub intake_ledger_path: String,
}

struct IngestChunkOutput {
    clean_buf: Vec<u8>,
    quar_buf: Vec<u8>,
    accepted_rows: usize,
    quarantined_rows: usize,
    discovery_credits: f64,
    falsification_credits: f64,
    reason_counts: BTreeMap<String, usize>,
    observed_node_ids: Vec<String>,
}

#[allow(clippy::too_many_arguments)]
fn process_ingest_chunk(
    rows: &[(usize, &str)],
    eval_index: &HashSet<u64>,
    anonymous: bool,
    effective_salt: &str,
    batch_sha256: &str,
    batch_anon_id: &str,
    timestamp_utc: &str,
) -> Result<IngestChunkOutput> {
    let mut out = IngestChunkOutput {
        clean_buf: Vec::with_capacity(rows.len() * 256),
        quar_buf: Vec::with_capacity(rows.len() * 32),
        accepted_rows: 0,
        quarantined_rows: 0,
        discovery_credits: 0.0,
        falsification_credits: 0.0,
        reason_counts: BTreeMap::new(),
        observed_node_ids: Vec::new(),
    };
    let mut scratch = TokenScratch::default();
    let mut policy_hits: Vec<String> = Vec::with_capacity(4);
    let mut row_reasons: Vec<String> = Vec::with_capacity(4);

    for &(row_index, trimmed) in rows {
        row_reasons.clear();
        let mut row_node_id = "unknown-node".to_string();

        match serde_json::from_str::<Value>(trimmed) {
            Err(_) => {
                row_reasons.push("invalid_json".to_string());
            }
            Ok(mut val) => {
                if !val.is_object() {
                    row_reasons.push("row_not_json_object".to_string());
                } else {
                    if let Some(nid) = val
                        .get("node_id")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        row_node_id = nid.to_string();
                        if !out.observed_node_ids.iter().any(|x| x == nid) {
                            out.observed_node_ids.push(nid.to_string());
                        }
                    }

                    // Filter 1: Mandatory execution-verified verifier_receipt
                    if let Err(reason) = validate_verifier_receipt(&val) {
                        row_reasons.push(reason);
                    }

                    // Filter 2: Zero-plaintext PII / secret / policy scanner
                    // Scan both the raw JSONL line and all decoded JSON string values
                    // so JSON escape sequences cannot evade detection.
                    policy_hits.clear();
                    scan_text_violations_into(trimmed, &mut scratch, &mut policy_hits);
                    visit_json_str_refs(&val, false, &mut |s| {
                        scan_text_violations_into(s, &mut scratch, &mut policy_hits);
                    });
                    row_reasons.append(&mut policy_hits);

                    // Filter 3: 6-gram FNV-1a evaluation corpus decontamination
                    if !eval_index.is_empty() {
                        let mut content_strings: Vec<&str> = Vec::with_capacity(8);
                        collect_json_str_refs(&val, true, &mut content_strings);
                        let overlap = content_strings
                            .iter()
                            .any(|&s| has_eval_overlap(s, eval_index))
                            || (content_strings.len() > 1
                                && has_eval_overlap_parts(&content_strings, eval_index))
                            || has_eval_overlap(trimmed, eval_index);
                        if overlap {
                            row_reasons.push("eval_corpus_ngram_overlap".to_string());
                        }
                    }

                    if row_reasons.is_empty() {
                        out.accepted_rows += 1;

                        // Symmetric 1:1 Scientific Discovery Credit (HIP-0310 §6.4)
                        let outcome = val
                            .get("outcome")
                            .or_else(|| val.get("contribution_kind"))
                            .or_else(|| val.get("kind"))
                            .and_then(Value::as_str)
                            .unwrap_or("improvement")
                            .trim();
                        if outcome.eq_ignore_ascii_case("falsification") {
                            out.falsification_credits += FALSIFICATION_TO_DISCOVERY_RATIO;
                        } else {
                            out.discovery_credits += 1.0;
                        }

                        if anonymous {
                            let row_anon_token = derive_anonymous_row_token(
                                effective_salt,
                                batch_sha256,
                                row_index,
                            );
                            if let Some(obj) = val.as_object_mut() {
                                obj.remove("node_id");
                                obj.remove("owner_id");
                                obj.insert(
                                    "anon_token".to_string(),
                                    Value::String(row_anon_token),
                                );
                                obj.insert(
                                    "anon_batch_id".to_string(),
                                    Value::String(batch_anon_id.to_string()),
                                );
                            }
                            serde_json::to_writer(&mut out.clean_buf, &val)?;
                            out.clean_buf.push(b'\n');
                        } else {
                            out.clean_buf.extend_from_slice(trimmed.as_bytes());
                            out.clean_buf.push(b'\n');
                        }
                        continue;
                    }
                }
            }
        }

        // Fail-closed quarantine: write ONLY {timestamp_utc, node_id, anonymous, reasons, raw_sha256}
        out.quarantined_rows += 1;
        for r in &row_reasons {
            *out.reason_counts.entry(r.clone()).or_insert(0) += 1;
        }
        let quar_node_id = if anonymous {
            derive_anonymous_row_token(effective_salt, batch_sha256, row_index)
        } else {
            row_node_id
        };
        let quar_entry = QuarantineRecord {
            timestamp_utc: timestamp_utc.to_string(),
            node_id: quar_node_id,
            anonymous,
            reasons: row_reasons.clone(),
            raw_sha256: fast_sha256_hex(trimmed.as_bytes()),
        };
        serde_json::to_writer(&mut out.quar_buf, &quar_entry)?;
        out.quar_buf.push(b'\n');
    }

    Ok(out)
}

/// Execute the fail-closed HIP-0310 §5.3 trace intake pipeline.
pub fn run_ingest_traces(cfg: &IngestConfig) -> Result<IngestReport> {
    if !cfg.traces_path.is_file() {
        bail!(
            "traces file '{}' does not exist or is not a regular file",
            cfg.traces_path.display()
        );
    }
    if let Some(ref salt) = cfg.salt {
        let trimmed = salt.trim();
        if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
            bail!("--salt must be a non-empty hexadecimal string");
        }
    }

    fs::create_dir_all(&cfg.out_dir)
        .with_context(|| format!("failed to create out_dir '{}'", cfg.out_dir.display()))?;

    // Overlap reading/hashing traces with building the eval 6-gram index.
    let (raw_file_bytes, batch_sha256, eval_index) =
        std::thread::scope(|s| -> Result<(Vec<u8>, String, HashSet<u64>)> {
            let eval_handle = cfg
                .eval_corpus
                .as_ref()
                .map(|path| s.spawn(move || build_eval_ngram_index(path)));

            let raw_bytes = fs::read(&cfg.traces_path).with_context(|| {
                format!("failed to read traces '{}'", cfg.traces_path.display())
            })?;
            let batch_sha = fast_sha256_hex(&raw_bytes);

            let eval_idx = match eval_handle {
                Some(h) => h.join().expect("eval corpus index worker panicked")?,
                None => HashSet::new(),
            };
            Ok((raw_bytes, batch_sha, eval_idx))
        })?;

    let raw_text = std::str::from_utf8(&raw_file_bytes)
        .context("failed reading line from traces jsonl")?;

    let timestamp_utc = cfg
        .timestamp_utc
        .clone()
        .unwrap_or_else(|| Utc::now().to_rfc3339());

    let effective_salt = match &cfg.salt {
        Some(s) => s.trim().to_ascii_lowercase(),
        None => {
            let mut h = Sha256::new();
            h.update(b"hanzo:evo:ephemeral-salt:v1\0");
            h.update(timestamp_utc.as_bytes());
            h.update(std::process::id().to_be_bytes());
            hex_encode(&h.finalize())
        }
    };

    let batch_anon_id = derive_anonymous_batch_token(&effective_salt, &batch_sha256);

    let rows: Vec<(usize, &str)> = raw_text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .enumerate()
        .collect();
    let total_rows = rows.len();

    let threads = if total_rows >= 64 {
        worker_threads(total_rows.div_ceil(32))
    } else {
        1
    };

    let chunk_outputs: Vec<IngestChunkOutput> = if threads <= 1 {
        vec![process_ingest_chunk(
            &rows,
            &eval_index,
            cfg.anonymous,
            &effective_salt,
            &batch_sha256,
            &batch_anon_id,
            &timestamp_utc,
        )?]
    } else {
        let chunk_size = rows.len().div_ceil(threads);
        let results: Vec<Result<IngestChunkOutput>> = std::thread::scope(|s| {
            let handles: Vec<_> = rows
                .chunks(chunk_size)
                .map(|chunk| {
                    let eval_ref = &eval_index;
                    let salt_ref = effective_salt.as_str();
                    let sha_ref = batch_sha256.as_str();
                    let anon_ref = batch_anon_id.as_str();
                    let ts_ref = timestamp_utc.as_str();
                    let is_anon = cfg.anonymous;
                    s.spawn(move || {
                        process_ingest_chunk(
                            chunk, eval_ref, is_anon, salt_ref, sha_ref, anon_ref, ts_ref,
                        )
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("ingest chunk worker panicked"))
                .collect()
        });
        let mut collected = Vec::with_capacity(results.len());
        for r in results {
            collected.push(r?);
        }
        collected
    };

    let clean_path = cfg.out_dir.join("clean_traces.jsonl");
    let quarantine_path = cfg.out_dir.join("quarantine_traces.jsonl");
    let ledger_path = cfg.out_dir.join("intake_ledger.jsonl");

    let clean_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&clean_path)
        .with_context(|| format!("failed to open '{}'", clean_path.display()))?;
    let quar_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&quarantine_path)
        .with_context(|| format!("failed to open '{}'", quarantine_path.display()))?;
    let mut clean_out = BufWriter::with_capacity(1 << 20, clean_file);
    let mut quar_out = BufWriter::with_capacity(256 * 1024, quar_file);

    let mut accepted_rows = 0usize;
    let mut quarantined_rows = 0usize;
    let mut discovery_credits = 0.0f64;
    let mut falsification_credits = 0.0f64;
    let mut reason_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut observed_node_ids: Vec<String> = Vec::new();

    for chunk in chunk_outputs {
        if !chunk.clean_buf.is_empty() {
            clean_out.write_all(&chunk.clean_buf)?;
        }
        if !chunk.quar_buf.is_empty() {
            quar_out.write_all(&chunk.quar_buf)?;
        }
        accepted_rows += chunk.accepted_rows;
        quarantined_rows += chunk.quarantined_rows;
        discovery_credits += chunk.discovery_credits;
        falsification_credits += chunk.falsification_credits;
        for (k, v) in chunk.reason_counts {
            *reason_counts.entry(k).or_insert(0) += v;
        }
        for nid in chunk.observed_node_ids {
            if !observed_node_ids.iter().any(|x| x == &nid) {
                observed_node_ids.push(nid);
            }
        }
    }
    clean_out.flush()?;
    quar_out.flush()?;

    let effective_batch_node_id = if cfg.anonymous {
        batch_anon_id
    } else if observed_node_ids.len() == 1 {
        observed_node_ids[0].clone()
    } else if observed_node_ids.is_empty() {
        "unknown-node".to_string()
    } else {
        "multi-node".to_string()
    };

    let free_tier_boost_eligible = cfg.anonymous && accepted_rows > 0;
    let reasons_list: Vec<String> = reason_counts.keys().cloned().collect();

    let ledger_rec = IntakeLedgerRecord {
        timestamp_utc: timestamp_utc.clone(),
        kind: "traces".to_string(),
        node_id: effective_batch_node_id.clone(),
        anonymous: cfg.anonymous,
        free_tier_boost_eligible,
        batch_sha256: batch_sha256.clone(),
        total_rows,
        accepted_rows,
        quarantined_rows,
        discovery_credits,
        falsification_credits,
        falsification_to_discovery_ratio: FALSIFICATION_TO_DISCOVERY_RATIO,
        reasons: reasons_list,
        clean_traces_path: clean_path.display().to_string(),
        quarantine_traces_path: quarantine_path.display().to_string(),
    };

    let mut ledger_out = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&ledger_path)
        .with_context(|| format!("failed to open '{}'", ledger_path.display()))?;
    writeln!(ledger_out, "{}", serde_json::to_string(&ledger_rec)?)?;

    // Emit canonical JSON report
    Ok(IngestReport {
        schema_version: INGEST_RECEIPT_SCHEMA_VERSION.to_string(),
        kind: "traces".to_string(),
        timestamp_utc,
        node_id: effective_batch_node_id,
        anonymous: cfg.anonymous,
        free_tier_boost_eligible,
        wallet_required: false,
        poui_stake_required: false,
        batch_sha256,
        total_rows,
        accepted_rows,
        quarantined_rows,
        discovery_credits,
        falsification_credits,
        falsification_to_discovery_ratio: FALSIFICATION_TO_DISCOVERY_RATIO,
        symmetric_credits: SymmetricCreditSummary {
            ratio: "1:1".to_string(),
            falsification_to_discovery_ratio: FALSIFICATION_TO_DISCOVERY_RATIO,
            discovery_credits,
            falsification_credits,
            total_credits: discovery_credits + falsification_credits,
        },
        reason_counts,
        clean_traces_path: clean_path.display().to_string(),
        quarantine_traces_path: quarantine_path.display().to_string(),
        intake_ledger_path: ledger_path.display().to_string(),
    })
}
