//! 7-tuple deterministic evaluation cache for `surgical-1by1-autopilot-v1`.
//!
//! Cache key tuple:
//! `(checkpoint_sha256, engine_commit, runtime_config_sha256, harness_sha256,
//!   prompt_digest, seed, item_id)`
//!
//! Mutating ANY of the 7 fields produces a distinct canonical SHA-256 key and
//! forces a cache miss.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::wsp::math::hex_encode;

/// Exact 7-tuple cache key for reproducible surgical evaluation.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EvalCacheKey {
    pub checkpoint_sha256: String,
    pub engine_commit: String,
    pub runtime_config_sha256: String,
    pub harness_sha256: String,
    pub prompt_digest: String,
    pub seed: u64,
    pub item_id: String,
}

impl EvalCacheKey {
    /// Canonical length-prefixed SHA-256 digest of all 7 fields.
    pub fn digest(&self) -> String {
        let mut h = Sha256::new();
        for field in [
            self.checkpoint_sha256.as_bytes(),
            self.engine_commit.as_bytes(),
            self.runtime_config_sha256.as_bytes(),
            self.harness_sha256.as_bytes(),
            self.prompt_digest.as_bytes(),
            self.item_id.as_bytes(),
        ] {
            h.update((field.len() as u64).to_le_bytes());
            h.update(field);
        }
        h.update(self.seed.to_le_bytes());
        hex_encode(&h.finalize())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedEvalOutcome {
    pub key: EvalCacheKey,
    pub key_digest: String,
    pub passed: bool,
    pub score: f64,
    pub output_digest: String,
}

#[derive(Debug, Default, Clone)]
pub struct EvalCache {
    entries: BTreeMap<String, CachedEvalOutcome>,
    hits: usize,
    misses: usize,
}

impl EvalCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn load_jsonl(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::new());
        }
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading eval cache {}", path.display()))?;
        let mut cache = Self::new();
        for (line_no, line) in raw.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let entry: CachedEvalOutcome = serde_json::from_str(trimmed).with_context(|| {
                format!("parsing cache line {} in {}", line_no + 1, path.display())
            })?;
            // Re-verify canonical 7-tuple digest so tampered entries cannot poison hits.
            if entry.key.digest() == entry.key_digest {
                cache.entries.insert(entry.key_digest.clone(), entry);
            }
        }
        Ok(cache)
    }

    pub fn save_jsonl(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let mut buf = String::new();
        for entry in self.entries.values() {
            buf.push_str(&serde_json::to_string(entry)?);
            buf.push('\n');
        }
        let tmp = path.with_extension("jsonl.tmp");
        std::fs::write(&tmp, buf)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn get(&mut self, key: &EvalCacheKey) -> Option<&CachedEvalOutcome> {
        let digest = key.digest();
        if self.entries.contains_key(&digest) {
            self.hits += 1;
            self.entries.get(&digest)
        } else {
            self.misses += 1;
            None
        }
    }

    pub fn insert(&mut self, key: EvalCacheKey, passed: bool, score: f64, output_digest: String) {
        let key_digest = key.digest();
        self.entries.insert(
            key_digest.clone(),
            CachedEvalOutcome {
                key,
                key_digest,
                passed,
                score,
                output_digest,
            },
        );
    }

    pub fn hits(&self) -> usize {
        self.hits
    }

    pub fn misses(&self) -> usize {
        self.misses
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
