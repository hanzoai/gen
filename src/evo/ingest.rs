//! Fail-closed HIP-0310 §5.3 zero-trust trace intake, PII/secret/policy quarantine,
//! 6-gram FNV-1a evaluation corpus decontamination, Axis-1 anonymous mode, and
//! symmetric 1:1 scientific discovery/falsification credit ledger (`hanzo-evo ingest`).
//!
//! Pure Rust, zero external regex dependencies, zero environment variable reads,
//! and zero plaintext retention in quarantine logs.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::wsp::math::{hex_encode, sha256_hex_bytes};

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

/// Generic SHA-256 token / 2-gram / 3-gram / proximity matcher (zero plaintext).
pub fn detect_digest_blocklist_match(
    text: &str,
    num_hash: &str,
    street_2gram_hash: &str,
    two_gram_hashes: &[&str],
    three_gram_hashes: &[&str],
    glued_token_hashes: &[&str],
) -> bool {
    let tokens = tokenize_alnum_lower(text);
    if tokens.is_empty() {
        return false;
    }
    let mut num_positions: Vec<usize> = Vec::new();
    let mut street_positions: Vec<usize> = Vec::new();

    for i in 0..tokens.len() {
        let h1 = sha256_hex_bytes(tokens[i].as_bytes());
        if glued_token_hashes.contains(&h1.as_str()) {
            return true;
        }
        if h1 == num_hash {
            num_positions.push(i);
        }
        if i + 1 < tokens.len() {
            let pair = format!("{} {}", tokens[i], tokens[i + 1]);
            let h2 = sha256_hex_bytes(pair.as_bytes());
            if two_gram_hashes.contains(&h2.as_str()) {
                return true;
            }
            if h2 == street_2gram_hash {
                street_positions.push(i);
            }
        }
        if i + 2 < tokens.len() {
            let triple = format!("{} {} {}", tokens[i], tokens[i + 1], tokens[i + 2]);
            let h3 = sha256_hex_bytes(triple.as_bytes());
            if three_gram_hashes.contains(&h3.as_str()) {
                return true;
            }
        }
    }

    for &np in &num_positions {
        for &sp in &street_positions {
            if np.abs_diff(sp) <= 8 {
                return true;
            }
        }
    }
    false
}

/// Detect prohibited residential/postal PII using SHA-256 digests only.
pub fn detect_prohibited_pii_address(text: &str) -> bool {
    detect_digest_blocklist_match(
        text,
        PII_NUM_HASH,
        PII_STREET_2GRAM_HASH,
        PII_2GRAM_HASHES,
        PII_3GRAM_HASHES,
        PII_GLUED_TOKEN_HASHES,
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

/// Detect AWS IAM/STS access key IDs (`AKIA...` / `ASIA...`, 20 chars).
fn detect_aws_access_key(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() < 20 {
        return false;
    }
    for i in 0..=bytes.len() - 20 {
        if !is_left_boundary(bytes, i) {
            continue;
        }
        let prefix = &bytes[i..i + 4];
        if (prefix == b"AKIA" || prefix == b"ASIA")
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
    while i + 3 < bytes.len() {
        if &bytes[i..i + 3] == b"sk-" && is_left_boundary(bytes, i) {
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
    const PREFIXES: &[(&[u8], bool)] = &[
        (b"ghp_", false),
        (b"gho_", false),
        (b"ghu_", false),
        (b"ghs_", false),
        (b"github_pat_", true),
    ];
    for &(prefix, allow_underscore) in PREFIXES {
        let mut i = 0usize;
        while i + prefix.len() + 20 <= bytes.len() {
            if bytes[i..].starts_with(prefix) && is_left_boundary(bytes, i) {
                let start = i + prefix.len();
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
            } else {
                i += 1;
            }
        }
    }
    false
}

/// Detect HuggingFace tokens (`hf_[A-Za-z0-9]{20,}`).
fn detect_hf_token(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i + 23 <= bytes.len() {
        if bytes[i..].starts_with(b"hf_") && is_left_boundary(bytes, i) {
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
fn detect_bearer_token(text: &str) -> bool {
    let bytes = text.as_bytes();
    let lower: Vec<u8> = bytes.iter().map(u8::to_ascii_lowercase).collect();
    let needle = b"bearer";
    let mut i = 0usize;
    while i + needle.len() < lower.len() {
        if &lower[i..i + needle.len()] == needle && is_left_boundary(&lower, i) {
            let mut j = i + needle.len();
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
        let left_ok = i == 0 || (!bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'-');
        let right_ok = i + 11 == bytes.len()
            || (!bytes[i + 11].is_ascii_alphanumeric() && bytes[i + 11] != b'-');
        if !left_ok || !right_ok {
            continue;
        }
        if bytes[i..i + 3].iter().all(u8::is_ascii_digit)
            && bytes[i + 3] == b'-'
            && bytes[i + 4..i + 6].iter().all(u8::is_ascii_digit)
            && bytes[i + 6] == b'-'
            && bytes[i + 7..i + 11].iter().all(u8::is_ascii_digit)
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
fn detect_local_user_path(text: &str) -> bool {
    let bytes = text.as_bytes();
    for prefix in [&b"/Users/"[..], &b"/home/"[..]] {
        let mut i = 0usize;
        while i + prefix.len() < bytes.len() {
            if bytes[i..].starts_with(prefix) {
                let name_start = i + prefix.len();
                let mut j = name_start;
                while j < bytes.len()
                    && (bytes[j].is_ascii_alphanumeric()
                        || matches!(bytes[j], b'.' | b'_' | b'-'))
                {
                    j += 1;
                }
                if j > name_start && (j == bytes.len() || bytes[j] == b'/' || bytes[j] == b'\\') {
                    return true;
                }
            }
            i += 1;
        }
    }
    let lower = text.to_ascii_lowercase();
    if lower.contains("c:\\users\\") || lower.contains("c:\\\\users\\\\") {
        return true;
    }
    false
}

/// Detect private `hanzo-inc/` repository markers and private R2 storage URLs.
fn detect_private_repo_or_r2(text: &str) -> Option<&'static str> {
    let lower = text.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let marker = b"hanzo-inc/";
    let mut i = 0usize;
    while i + marker.len() <= bytes.len() {
        if bytes[i..].starts_with(marker) && is_left_boundary(bytes, i) {
            return Some("private_hanzo_inc_repo");
        }
        i += 1;
    }
    if lower.contains("r2.cloudflarestorage.com/") {
        return Some("private_r2_url");
    }
    None
}

/// Detect prohibited `Co-CEO` executive title violations while allowing explicit
/// negative policy reminders (e.g., `"not a co-ceo"`, `"never refer to ... co-ceo"`).
pub fn detect_co_ceo_violation(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    let bytes = lower.as_bytes();

    // Find every occurrence of `\bco-?ceo\b` and check whether it is explicitly negated.
    let mut i = 0usize;
    while i < bytes.len() {
        let mlen = if bytes[i..].starts_with(b"co-ceo") {
            6
        } else if bytes[i..].starts_with(b"coceo") {
            5
        } else {
            i += 1;
            continue;
        };
        if !is_left_boundary(bytes, i) || !is_right_boundary(bytes, i + mlen) {
            i += 1;
            continue;
        }
        // Inspect up to 60 bytes prior on the same sentence/line for an explicit negation phrase.
        let win_start = i.saturating_sub(60);
        let raw_ctx = &lower[win_start..i];
        let sentence_ctx = raw_ctx
            .rsplit(['.', '\n', ';'])
            .next()
            .unwrap_or(raw_ctx)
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

        let negated_verb = ["never call", "never refer to", "never title", "never describe"]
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
/// real street address or ZIP code in source.
fn detect_generic_postal_address(text: &str) -> bool {
    const US_STATES: &[&str] = &[
        "CA", "NY", "TX", "FL", "WA", "MA", "IL", "CO", "NV", "OR", "DE", "NJ", "PA", "VA", "GA",
    ];
    let bytes = text.as_bytes();
    // 1. US State + 5-digit ZIP (e.g., `ST 12345`)
    if bytes.len() >= 8 {
        for i in 0..=bytes.len() - 8 {
            if !is_left_boundary(bytes, i) {
                continue;
            }
            if let Ok(st) = std::str::from_utf8(&bytes[i..i + 2]) {
                if US_STATES.contains(&st) && bytes[i + 2] == b' ' {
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
    }

    // 2. Generic `suite|ste <digits>` or `<digits> <word> <street-suffix>`
    const STREET_SUFFIXES: &[&str] = &[
        "street",
        "st",
        "avenue",
        "ave",
        "boulevard",
        "blvd",
        "road",
        "rd",
        "drive",
        "dr",
        "lane",
        "ln",
        "way",
        "court",
        "ct",
        "building",
        "bldg",
    ];
    let tokens = tokenize_alnum_lower(text);
    for w in tokens.windows(2) {
        if (w[0] == "suite" || w[0] == "ste")
            && (1..=5).contains(&w[1].len())
            && w[1].bytes().all(|b| b.is_ascii_digit())
        {
            return true;
        }
    }
    for w in tokens.windows(3) {
        if (1..=5).contains(&w[0].len())
            && w[0].bytes().all(|b| b.is_ascii_digit())
            && w[1].bytes().any(|b| b.is_ascii_alphabetic())
            && STREET_SUFFIXES.contains(&w[2].as_str())
        {
            return true;
        }
    }
    false
}

/// Scan a text buffer for all HIP-0310 §5.3 PII, secret, private-repo, and policy violations.
/// Returns ONLY symbolic policy violation codes (NEVER raw matched substrings).
pub fn scan_text_violations(text: &str) -> Vec<String> {
    let mut hits = Vec::new();
    if detect_aws_access_key(text) {
        hits.push("policy_violation:aws_access_key".to_string());
    }
    if detect_openai_api_key(text) {
        hits.push("policy_violation:openai_api_key".to_string());
    }
    if detect_github_token(text) {
        hits.push("policy_violation:github_token".to_string());
    }
    if detect_hf_token(text) {
        hits.push("policy_violation:hf_token".to_string());
    }
    if detect_bearer_token(text) {
        hits.push("policy_violation:bearer_token".to_string());
    }
    if detect_private_key_block(text) {
        hits.push("policy_violation:private_key_block".to_string());
    }
    if detect_ssn_pii(text) {
        hits.push("policy_violation:ssn_pii".to_string());
    }
    if detect_email_pii(text) {
        hits.push("policy_violation:email_pii".to_string());
    }
    if detect_local_user_path(text) {
        hits.push("policy_violation:local_user_path".to_string());
    }
    if let Some(label) = detect_private_repo_or_r2(text) {
        hits.push(format!("policy_violation:{label}"));
    }
    if detect_prohibited_pii_address(text) {
        hits.push("policy_violation:prohibited_pii_address".to_string());
    }
    if detect_generic_postal_address(text) {
        hits.push("policy_violation:street_or_postal_address".to_string());
    }
    if detect_co_ceo_violation(text) {
        hits.push("policy_violation:co_ceo_title".to_string());
    }
    hits
}

/// Recursively collect all JSON string values so JSON-escaped payloads (`\\`, `\u0040`, `\n`)
/// are scanned identically to plaintext.
fn collect_json_strings(val: &Value, skip_receipt_meta: bool, out: &mut Vec<String>) {
    match val {
        Value::String(s) => out.push(s.clone()),
        Value::Array(arr) => {
            for item in arr {
                collect_json_strings(item, skip_receipt_meta, out);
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
                collect_json_strings(v, skip_receipt_meta, out);
            }
        }
        _ => {}
    }
}

// =========================================================================
// 6-Gram FNV-1a Evaluation Corpus Decontamination (HIP-0310 §5.3)
// =========================================================================

/// Deterministic 64-bit FNV-1a hash over a contiguous slice of normalized tokens.
pub fn hash_ngram_fnv1a(tokens: &[String]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for t in tokens {
        for b in t.as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h ^= 0x20;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn index_text_ngrams(text: &str, set: &mut HashSet<u64>) {
    let toks = tokenize_alnum_lower(text);
    if toks.len() >= DECONTAM_NGRAM {
        for win in toks.windows(DECONTAM_NGRAM) {
            set.insert(hash_ngram_fnv1a(win));
        }
    }
}

fn index_eval_line(line: &str, set: &mut HashSet<u64>) {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return;
    }
    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        let mut strings = Vec::new();
        collect_json_strings(&val, true, &mut strings);
        for s in &strings {
            index_text_ngrams(s, set);
        }
        if strings.len() > 1 {
            let joined = strings.join(" ");
            index_text_ngrams(&joined, set);
        }
    } else {
        index_text_ngrams(trimmed, set);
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
            for line in content.lines() {
                index_eval_line(line, set);
            }
        }
        Ok(())
    }

    if corpus_path.is_file() {
        let content = fs::read_to_string(corpus_path)
            .with_context(|| format!("failed to read eval corpus '{}'", corpus_path.display()))?;
        for line in content.lines() {
            index_eval_line(line, &mut set);
        }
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
    let toks = tokenize_alnum_lower(text);
    if toks.len() < DECONTAM_NGRAM {
        return false;
    }
    toks.windows(DECONTAM_NGRAM)
        .any(|win| index.contains(&hash_ngram_fnv1a(win)))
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
    let mut hasher = Sha256::new();
    hasher.update(salt.as_bytes());
    hasher.update(batch_sha256.as_bytes());
    hasher.update((row_index as u64).to_be_bytes());
    let digest = hex_encode(&hasher.finalize());
    format!("anon-{}", &digest[..16])
}

/// Derive a one-way ephemeral Axis-1 batch token `anon-<16-hex>` from `SHA256(salt || batch_sha256)`.
pub fn derive_anonymous_batch_token(salt: &str, batch_sha256: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"hanzo:evo:anon-batch:v1\0");
    hasher.update(salt.as_bytes());
    hasher.update(batch_sha256.as_bytes());
    let digest = hex_encode(&hasher.finalize());
    format!("anon-{}", &digest[..16])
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

    let eval_index = match &cfg.eval_corpus {
        Some(path) => build_eval_ngram_index(path)?,
        None => HashSet::new(),
    };

    let raw_file_bytes = fs::read(&cfg.traces_path)
        .with_context(|| format!("failed to read traces '{}'", cfg.traces_path.display()))?;
    let batch_sha256 = sha256_hex_bytes(&raw_file_bytes);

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

    let clean_path = cfg.out_dir.join("clean_traces.jsonl");
    let quarantine_path = cfg.out_dir.join("quarantine_traces.jsonl");
    let ledger_path = cfg.out_dir.join("intake_ledger.jsonl");

    let mut clean_out = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&clean_path)
        .with_context(|| format!("failed to open '{}'", clean_path.display()))?;
    let mut quar_out = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&quarantine_path)
        .with_context(|| format!("failed to open '{}'", quarantine_path.display()))?;

    let in_file = File::open(&cfg.traces_path)
        .with_context(|| format!("failed to open '{}'", cfg.traces_path.display()))?;
    let reader = BufReader::new(in_file);

    let mut total_rows = 0usize;
    let mut accepted_rows = 0usize;
    let mut quarantined_rows = 0usize;
    let mut discovery_credits = 0.0f64;
    let mut falsification_credits = 0.0f64;
    let mut reason_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut observed_node_ids: Vec<String> = Vec::new();

    for line_res in reader.lines() {
        let raw_line = line_res.context("failed reading line from traces jsonl")?;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row_index = total_rows;
        total_rows += 1;

        let mut row_reasons: Vec<String> = Vec::new();
        let mut row_node_id = "unknown-node".to_string();

        match serde_json::from_str::<Value>(trimmed) {
            Err(_) => {
                row_reasons.push("invalid_json".to_string());
            }
            Ok(val) => {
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
                        if !observed_node_ids.iter().any(|x| x == nid) {
                            observed_node_ids.push(nid.to_string());
                        }
                    }

                    // Filter 1: Mandatory execution-verified verifier_receipt
                    if let Err(reason) = validate_verifier_receipt(&val) {
                        row_reasons.push(reason);
                    }

                    // Filter 2: Zero-plaintext PII / secret / policy scanner
                    // Scan both the raw JSONL line and all decoded JSON string values
                    // so JSON escape sequences cannot evade detection.
                    let mut policy_hits = scan_text_violations(trimmed);
                    let mut all_strings = Vec::new();
                    collect_json_strings(&val, false, &mut all_strings);
                    for s in &all_strings {
                        for h in scan_text_violations(s) {
                            if !policy_hits.contains(&h) {
                                policy_hits.push(h);
                            }
                        }
                    }
                    row_reasons.append(&mut policy_hits);

                    // Filter 3: 6-gram FNV-1a evaluation corpus decontamination
                    if !eval_index.is_empty() {
                        let mut content_strings = Vec::new();
                        collect_json_strings(&val, true, &mut content_strings);
                        let overlap = content_strings
                            .iter()
                            .any(|s| has_eval_overlap(s, &eval_index))
                            || (content_strings.len() > 1
                                && has_eval_overlap(&content_strings.join(" "), &eval_index))
                            || has_eval_overlap(trimmed, &eval_index);
                        if overlap {
                            row_reasons.push("eval_corpus_ngram_overlap".to_string());
                        }
                    }

                    if row_reasons.is_empty() {
                        accepted_rows += 1;

                        // Symmetric 1:1 Scientific Discovery Credit (HIP-0310 §6.4)
                        let outcome = val
                            .get("outcome")
                            .or_else(|| val.get("contribution_kind"))
                            .or_else(|| val.get("kind"))
                            .and_then(Value::as_str)
                            .unwrap_or("improvement")
                            .trim()
                            .to_ascii_lowercase();
                        if outcome == "falsification" {
                            falsification_credits += FALSIFICATION_TO_DISCOVERY_RATIO;
                        } else {
                            discovery_credits += 1.0;
                        }

                        if cfg.anonymous {
                            let row_anon_token = derive_anonymous_row_token(
                                &effective_salt,
                                &batch_sha256,
                                row_index,
                            );
                            let mut clean_val = val.clone();
                            if let Some(obj) = clean_val.as_object_mut() {
                                obj.remove("node_id");
                                obj.remove("owner_id");
                                obj.insert(
                                    "anon_token".to_string(),
                                    Value::String(row_anon_token),
                                );
                                obj.insert(
                                    "anon_batch_id".to_string(),
                                    Value::String(batch_anon_id.clone()),
                                );
                            }
                            let serialized = serde_json::to_string(&clean_val)?;
                            writeln!(clean_out, "{serialized}")?;
                        } else {
                            writeln!(clean_out, "{trimmed}")?;
                        }
                        continue;
                    }
                }
            }
        }

        // Fail-closed quarantine: write ONLY {timestamp_utc, node_id, anonymous, reasons, raw_sha256}
        quarantined_rows += 1;
        for r in &row_reasons {
            *reason_counts.entry(r.clone()).or_insert(0) += 1;
        }
        let quar_node_id = if cfg.anonymous {
            derive_anonymous_row_token(&effective_salt, &batch_sha256, row_index)
        } else {
            row_node_id
        };
        let quar_entry = QuarantineRecord {
            timestamp_utc: timestamp_utc.clone(),
            node_id: quar_node_id,
            anonymous: cfg.anonymous,
            reasons: row_reasons,
            raw_sha256: sha256_hex_bytes(trimmed.as_bytes()),
        };
        let quar_line = serde_json::to_string(&quar_entry)?;
        writeln!(quar_out, "{quar_line}")?;
    }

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
