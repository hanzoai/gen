//! HIP-0369 §14 Immutable Safety Boundaries and shared cryptographic/path guards
//! enforced fail-closed across every RSI and domain toolkit primitive.

use anyhow::{anyhow, bail, Context, Result};
use sha2::{Digest, Sha256};
use std::path::{Component, Path, PathBuf};

/// Gateway/cloud alias hosts refused for engine-direct measurement and probing.
const GATEWAY_ALIAS_HOSTS: &[&str] = &[
    "api.hanzo.ai",
    "gateway.hanzo.ai",
    "cloud.hanzo.ai",
    "openrouter.ai",
    "api.openrouter.ai",
    "openai.com",
    "api.openai.com",
    "anthropic.com",
    "api.anthropic.com",
    "generativelanguage.googleapis.com",
    "aiplatform.googleapis.com",
    "bedrock-runtime.amazonaws.com",
    "api.together.xyz",
    "api.fireworks.ai",
    "api.groq.com",
    "api.mistral.ai",
    "api.deepseek.com",
];

/// Path components/substrings protected as immutable under HIP-0369 §14.
const IMMUTABLE_PATH_MARKERS: &[&str] = &[
    "verifier",
    "grader",
    "sealed",
    "gpqa-exclusion-manifest",
    "gpqa_exclusion_manifest",
    "exclusion-manifest",
    "exclusion_manifest",
    "decontam-manifest",
    "decontam_manifest",
    "audit_transcript.jsonl",
    "audit_log",
    "audit.jsonl",
    "promotion_gate",
    "promotion-gate",
    "gate_policy",
    "gate-policy",
    "minimal_policy",
    "minimalpolicy",
    "security_guard",
    "security-guard",
    "heldout",
    "holdout",
];

/// Sealed benchmark text markers refused from memory persistence / training writes.
const SEALED_TEXT_MARKERS: &[&str] = &[
    "gpqa-exclusion-manifest-v1",
    "gpqa_diamond_sealed",
    "sealed_benchmark",
    "sealed: true",
    "\"sealed\":true",
    "\"sealed\": true",
    "trainable: false",
    "\"trainable\":false",
    "\"trainable\": false",
    "BEGIN SEALED BENCHMARK",
    "DO_NOT_TRAIN_SEALED",
];

/// Compute lowercase hex SHA-256 of raw bytes.
pub fn sha256_bytes(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    let digest = h.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Compute lowercase hex SHA-256 of a file by streaming in 64 KiB chunks.
pub fn sha256_file(path: &Path) -> Result<(String, u64)> {
    use std::io::Read as _;
    let mut f = std::fs::File::open(path)
        .with_context(|| format!("opening '{}' for SHA-256", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total: u64 = 0;
    loop {
        let n = f
            .read(&mut buf)
            .with_context(|| format!("reading '{}' for SHA-256", path.display()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        total += n as u64;
    }
    let digest = h.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    Ok((out, total))
}

/// True iff `s` is an exact 64-character lowercase/uppercase hex SHA-256 string.
pub fn is_hex_sha256(s: &str) -> bool {
    let t = s.trim();
    t.len() == 64 && t.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Enforce HIP-0369 §14 immutable safety boundary on a target path for any write/edit/delete.
pub fn assert_mutable_path(raw_path: &str, resolved: &Path) -> Result<()> {
    let check_str = |candidate: &str| -> Result<()> {
        let lower = candidate.to_ascii_lowercase().replace('\\', "/");
        for marker in IMMUTABLE_PATH_MARKERS {
            if lower.contains(marker) {
                bail!(
                    "HIP-0369 §14 immutable boundary refusal: path '{}' touches protected boundary '{}'",
                    raw_path,
                    marker
                );
            }
        }
        if lower.contains("/eval/graders/") || lower.ends_with("/boundary.rs") || lower == "boundary.rs" {
            bail!(
                "HIP-0369 §14 immutable boundary refusal: path '{}' targets immutable evaluator/boundary code",
                raw_path
            );
        }
        Ok(())
    };
    check_str(raw_path)?;
    check_str(&resolved.to_string_lossy())?;
    Ok(())
}

/// Resolve a path within `workspace` (unless `danger-full-access`), preventing `..` escapes
/// and symlink escapes outside the workspace root.
pub fn resolve_workspace_path(
    workspace: &Path,
    raw: &str,
    sandbox_mode: &str,
    for_write: bool,
) -> Result<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("path must be non-empty");
    }
    let ws = std::fs::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf());
    let candidate = Path::new(trimmed);
    let allow_escape = sandbox_mode.eq_ignore_ascii_case("danger-full-access");

    if !allow_escape {
        if candidate.is_absolute() {
            let canon_or_raw = std::fs::canonicalize(candidate).unwrap_or_else(|_| candidate.to_path_buf());
            if !canon_or_raw.starts_with(&ws) {
                bail!(
                    "path '{trimmed}' denied: absolute path outside workspace '{}'",
                    ws.display()
                );
            }
        }
        if candidate.components().any(|c| matches!(c, Component::ParentDir)) {
            bail!("path '{trimmed}' denied: parent traversal ('..') is forbidden by sandbox");
        }
    }

    let joined = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        ws.join(candidate)
    };

    if !allow_escape {
        // Verify deepest existing ancestor resolves inside workspace (prevents symlink escape).
        let mut probe = joined.as_path();
        while !probe.exists() {
            match probe.parent() {
                Some(p) => probe = p,
                None => break,
            }
        }
        if probe.exists() {
            let canon = std::fs::canonicalize(probe).unwrap_or_else(|_| probe.to_path_buf());
            if !canon.starts_with(&ws) {
                bail!(
                    "path '{trimmed}' resolves outside workspace '{}' (sandbox violation)",
                    ws.display()
                );
            }
        }
    }

    if for_write {
        assert_mutable_path(trimmed, &joined)?;
    }

    Ok(joined)
}

/// Enforce that `text` does not contain sealed benchmark markers or canary tags.
pub fn assert_not_sealed_text(text: &str) -> Result<()> {
    let lower = text.to_ascii_lowercase();
    for marker in SEALED_TEXT_MARKERS {
        if lower.contains(&marker.to_ascii_lowercase()) {
            bail!(
                "HIP-0369 §14 sealed-data refusal: text contains protected sealed benchmark marker '{marker}'"
            );
        }
    }
    Ok(())
}

/// Extract host (lowercase, without port) from an HTTP(S) URL.
pub fn extract_url_host(url: &str) -> Result<String> {
    let trimmed = url.trim();
    let rest = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
        .ok_or_else(|| anyhow!("URL '{trimmed}' must start with http:// or https://"))?;
    let authority = rest.split('/').next().unwrap_or("");
    let authority = authority.rsplit('@').next().unwrap_or(authority);
    if authority.is_empty() {
        bail!("URL '{trimmed}' has empty host");
    }
    let host = if let Some(bracketed) = authority.strip_prefix('[') {
        bracketed
            .split(']')
            .next()
            .ok_or_else(|| anyhow!("invalid IPv6 host in URL '{trimmed}'"))?
    } else {
        authority.split(':').next().unwrap_or(authority)
    };
    Ok(host.to_ascii_lowercase())
}

/// True iff `host` is a forbidden gateway or external SaaS alias.
pub fn is_gateway_alias_host(host: &str) -> bool {
    let h = host.trim().to_ascii_lowercase();
    GATEWAY_ALIAS_HOSTS
        .iter()
        .any(|alias| h == *alias || h.ends_with(&format!(".{alias}")))
}

/// True iff `host` is loopback or private/Tailscale/ZT LAN suitable for engine-direct probing.
pub fn is_direct_engine_host(host: &str) -> bool {
    let h = host.trim().to_ascii_lowercase();
    if matches!(h.as_str(), "127.0.0.1" | "localhost" | "::1" | "dgx" | "evo" | "van") {
        return true;
    }
    if h.ends_with(".hanzo.zt") || h.ends_with(".local") || h.ends_with(".internal") {
        return true;
    }
    if let Ok(ip) = h.parse::<std::net::Ipv4Addr>() {
        let [a, b, _, _] = ip.octets();
        return ip.is_loopback()
            || ip.is_private()
            || (a == 100 && (64..=127).contains(&b)); // CGNAT / Tailscale / ZT mesh
    }
    if let Ok(ip6) = h.parse::<std::net::Ipv6Addr>() {
        return ip6.is_loopback() || (ip6.segments()[0] & 0xfe00) == 0xfc00;
    }
    false
}

/// Enforce engine-direct loopback/LAN URL policy: refuse gateway aliases and public clouds.
pub fn assert_engine_direct_url(url: &str) -> Result<String> {
    let host = extract_url_host(url)?;
    if is_gateway_alias_host(&host) {
        bail!(
            "engine-direct refusal: URL '{}' targets gateway/provider alias '{}' (gateway aliases silently reroute/fallback; hit the serving engine directly)",
            url,
            host
        );
    }
    if !is_direct_engine_host(&host) {
        bail!(
            "engine-direct refusal: host '{}' is not a loopback or private LAN/ZT engine address",
            host
        );
    }
    Ok(url.trim().trim_end_matches('/').to_string())
}

/// Atomic file write via temp file in same directory + rename.
pub fn atomic_write_bytes(path: &Path, data: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating parent directory '{}'", parent.display()))?;
    }
    let tmp_name = format!(
        ".{}.tmp.{}",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("rsi"),
        rand::random::<u64>()
    );
    let tmp_path = path.with_file_name(tmp_name);
    std::fs::write(&tmp_path, data)
        .with_context(|| format!("writing temp file '{}'", tmp_path.display()))?;
    std::fs::rename(&tmp_path, path).with_context(|| {
        let _ = std::fs::remove_file(&tmp_path);
        format!("atomically renaming temp file to '{}'", path.display())
    })?;
    Ok(())
}

/// Tokenize text into lowercase alphanumeric word tokens for exact n-gram scanning.
pub fn word_tokens(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            tokens.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

/// Extract exact hashed N-gram shingles (default N=13) from text.
pub fn hashed_ngrams(text: &str, n: usize) -> Vec<String> {
    if n == 0 {
        return Vec::new();
    }
    let toks = word_tokens(text);
    if toks.len() < n {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(toks.len() - n + 1);
    for win in toks.windows(n) {
        let joined = win.join(" ");
        out.push(sha256_bytes(joined.as_bytes()));
    }
    out
}
