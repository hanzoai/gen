//! Binary artifact formats (`.hmem` memory bank, Safetensors `.safetensors`),
//! cryptographic checksum verification, atomic `current/` pointer swap, and manifest types.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};

use super::memory::{ExperienceEvent, MemoryFact};
use super::policy::WeightScope;
use super::redact::LearningError;

/// Magic 8-byte header for Hanzo Memory Bank (`.hmem`) files.
pub const HMEM_MAGIC: &[u8; 8] = b"HMEM\x00\x01\x00\x00";
/// Artifact filenames stored in every version directory and active `current/` pointer.
pub const PROJECT_HMEM_FILE: &str = "project.hmem";
pub const KNOWLEDGE_SAFETENSORS_FILE: &str = "knowledge.safetensors";
pub const SKILLS_SAFETENSORS_FILE: &str = "skills.safetensors";
pub const REVISION_TOML_FILE: &str = "revision.toml";
pub const MANIFEST_TOML_FILE: &str = "manifest.toml";

/// Current manifest schema version.
pub const MANIFEST_SCHEMA_VERSION: u32 = 1;

/// Minimum composite eval score required to pass verification.
pub const DEFAULT_EVAL_THRESHOLD: f64 = 0.85;

/// SHA-256 checksums and total byte size of a compiled weight revision's artifacts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactChecksums {
    pub project_hmem_sha256: String,
    pub knowledge_safetensors_sha256: String,
    pub skills_safetensors_sha256: String,
    pub total_bytes: u64,
}

/// One verification check inside an [`EvalReceipt`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalCheck {
    pub name: String,
    pub passed: bool,
    pub score: f64,
    pub detail: String,
}

/// Cryptographically hashed evaluation receipt gating promotion when `require_eval = true`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalReceipt {
    pub rev: String,
    pub evaluated_at: String,
    pub passed: bool,
    pub score: f64,
    pub threshold: f64,
    pub checks: Vec<EvalCheck>,
    pub summary: String,
    pub receipt_sha256: String,
}

/// Immutable provenance and verification record for one revision in `versions/<rev>/`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RevisionRecord {
    pub rev: String,
    pub created_at: String,
    pub model: String,
    pub base_model_sha256: String,
    pub tokenizer_sha256: String,
    pub project_id: String,
    pub git_rev: String,
    pub scope: WeightScope,
    pub compiler: String,
    #[serde(default)]
    pub evidence_ids: Vec<String>,
    #[serde(default)]
    pub fact_count: usize,
    #[serde(default)]
    pub experience_count: usize,
    pub artifacts: ArtifactChecksums,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_receipt: Option<EvalReceipt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_rev: Option<String>,
    #[serde(default)]
    pub promoted: bool,
}

/// Audit event stored in `manifest.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LifecycleEvent {
    pub timestamp: String,
    pub action: String,
    pub rev: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from_rev: Option<String>,
    pub detail: String,
}

/// `manifest.toml` tracking active revision, immutable version history, and audit trail.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeightsManifest {
    pub schema_version: u32,
    pub project_id: String,
    pub model: String,
    pub scope: WeightScope,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_rev: Option<String>,
    #[serde(default)]
    pub revisions: Vec<RevisionRecord>,
    #[serde(default)]
    pub events: Vec<LifecycleEvent>,
}

impl WeightsManifest {
    pub fn empty(project_id: String, model: String, scope: WeightScope) -> Self {
        Self {
            schema_version: MANIFEST_SCHEMA_VERSION,
            project_id,
            model,
            scope,
            active_rev: None,
            revisions: Vec::new(),
            events: Vec::new(),
        }
    }

    pub fn find_rev(&self, rev: &str) -> Option<&RevisionRecord> {
        self.revisions.iter().find(|r| r.rev == rev)
    }

    pub fn find_rev_mut(&mut self, rev: &str) -> Option<&mut RevisionRecord> {
        self.revisions.iter_mut().find(|r| r.rev == rev)
    }
}

/// Options for compiling a new weight revision.
#[derive(Debug, Clone)]
pub struct CompileOptions {
    pub scope: WeightScope,
    /// Optional local `hanzo-engine` URL (e.g. `http://127.0.0.1:1234`) exposing `/v1/memory/banks`.
    pub engine_url: Option<String>,
    /// Override base model digest (defaults to canonical Zen 7 binding digest or env).
    pub base_model_sha256: Option<String>,
    /// Override tokenizer digest (defaults to canonical Zen 7 tokenizer digest or env).
    pub tokenizer_sha256: Option<String>,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            scope: WeightScope::Project,
            engine_url: None,
            base_model_sha256: None,
            tokenizer_sha256: None,
        }
    }
}

/// Summary status returned by `status` API & `hanzo weights status`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LearningStatus {
    pub project_root: String,
    pub project_id: String,
    pub enabled: bool,
    pub model: String,
    pub mode: String,
    pub scope: WeightScope,
    pub weights_dir: String,
    pub gitignored: bool,
    pub active_rev: Option<String>,
    pub active_eval_passed: Option<bool>,
    pub total_revisions: usize,
    pub pending_revisions: usize,
    pub verified_facts: usize,
    pub verified_experiences: usize,
    pub agent_scopes: Vec<String>,
    pub disk_bytes: u64,
    pub max_weights_bytes: u64,
    pub require_eval: bool,
    pub auto_compile: bool,
    pub auto_promote: String,
    pub upload_weights: bool,
    pub upload_experiences: bool,
    pub exclude_secrets: bool,
}

/// History view returned by `history` API & `hanzo weights history`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistoryReport {
    pub scope: WeightScope,
    pub active_rev: Option<String>,
    pub revisions: Vec<RevisionRecord>,
    pub events: Vec<LifecycleEvent>,
}

/// Parsed payload inside `project.hmem`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct HmemPayload {
    pub version: u32,
    pub model: String,
    pub project_id: String,
    pub scope: WeightScope,
    pub revision: String,
    pub git_rev: String,
    pub base_model_sha256: String,
    pub tokenizer_sha256: String,
    pub memory_engram: bool,
    pub memory_compressed_deltas: bool,
    pub memory_lora: bool,
    pub evidence_ids: Vec<String>,
    pub facts: Vec<MemoryFact>,
    pub experiences: Vec<ExperienceEvent>,
}

/// Atomically switch `<store_dir>/current` to point to immutable `versions/<rev>`.
///
/// On Unix, creates a sibling temp symlink and atomically swaps it over `current` with
/// a single `rename(2)` call. On non-Unix platforms, falls back to staging directory copy.
pub(crate) fn atomic_switch_current(store_dir: &Path, rev: &str) -> Result<()> {
    validate_rev_name(rev)?;
    let target_rel = Path::new("versions").join(rev);
    let current = store_dir.join("current");

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let nonce: u64 = rand::random();
        let tmp_link = store_dir.join(format!(".current.tmp.{nonce:016x}"));
        symlink(&target_rel, &tmp_link).with_context(|| {
            format!(
                "creating temporary symlink {} -> {}",
                tmp_link.display(),
                target_rel.display()
            )
        })?;

        if let Ok(meta) = std::fs::symlink_metadata(&current) {
            if meta.is_dir() && !meta.file_type().is_symlink() {
                let backup = store_dir.join(format!(".current.old.{nonce:016x}"));
                std::fs::rename(&current, &backup).with_context(|| {
                    format!("moving legacy current dir {}", current.display())
                })?;
                if let Err(e) = std::fs::rename(&tmp_link, &current) {
                    let _ = std::fs::rename(&backup, &current);
                    let _ = std::fs::remove_file(&tmp_link);
                    return Err(e).context("atomically switching current symlink");
                }
                let _ = std::fs::remove_dir_all(&backup);
                return Ok(());
            }
        }

        std::fs::rename(&tmp_link, &current).with_context(|| {
            let _ = std::fs::remove_file(&tmp_link);
            format!(
                "atomically swapping {} -> {}",
                tmp_link.display(),
                current.display()
            )
        })?;
        Ok(())
    }

    #[cfg(not(unix))]
    {
        let src = store_dir.join(&target_rel);
        let nonce: u64 = rand::random();
        let staging = store_dir.join(format!(".current.staging.{nonce:016x}"));
        std::fs::create_dir_all(&staging)?;
        for name in [
            PROJECT_HMEM_FILE,
            KNOWLEDGE_SAFETENSORS_FILE,
            SKILLS_SAFETENSORS_FILE,
            REVISION_TOML_FILE,
        ] {
            std::fs::copy(src.join(name), staging.join(name))?;
        }
        if current.exists() {
            let old = store_dir.join(format!(".current.old.{nonce:016x}"));
            std::fs::rename(&current, &old)?;
            if let Err(e) = std::fs::rename(&staging, &current) {
                let _ = std::fs::rename(&old, &current);
                let _ = std::fs::remove_dir_all(&staging);
                return Err(e.into());
            }
            let _ = std::fs::remove_dir_all(&old);
        } else {
            std::fs::rename(&staging, &current)?;
        }
        Ok(())
    }
}

/// Verify SHA-256 checksums of every artifact file in `ver_dir` against `record.artifacts`.
pub fn verify_revision_checksums(ver_dir: &Path, record: &RevisionRecord) -> Result<()> {
    let check_one = |filename: &str, expected: &str| -> Result<()> {
        let path = ver_dir.join(filename);
        let bytes = std::fs::read(&path).map_err(|e| LearningError::IntegrityViolation {
            rev: record.rev.clone(),
            detail: format!("missing or unreadable {filename}: {e}"),
        })?;
        let actual = sha256_bytes(&bytes);
        if actual != expected {
            return Err(LearningError::IntegrityViolation {
                rev: record.rev.clone(),
                detail: format!(
                    "{filename} checksum mismatch (expected {expected}, got {actual})"
                ),
            }
            .into());
        }
        Ok(())
    };
    check_one(PROJECT_HMEM_FILE, &record.artifacts.project_hmem_sha256)?;
    check_one(
        KNOWLEDGE_SAFETENSORS_FILE,
        &record.artifacts.knowledge_safetensors_sha256,
    )?;
    check_one(
        SKILLS_SAFETENSORS_FILE,
        &record.artifacts.skills_safetensors_sha256,
    )?;
    Ok(())
}

/// Encode a canonical Hanzo Memory Bank (`.hmem`) file.
pub(crate) fn encode_hmem(payload: &HmemPayload) -> Result<Vec<u8>> {
    let json_bytes = serde_json::to_vec_pretty(payload).context("serializing project.hmem")?;
    let mut out = Vec::with_capacity(HMEM_MAGIC.len() + json_bytes.len());
    out.extend_from_slice(HMEM_MAGIC);
    out.extend_from_slice(&json_bytes);
    Ok(out)
}

/// Decode and validate a `.hmem` file.
pub(crate) fn decode_hmem(path: &Path) -> Result<HmemPayload> {
    let bytes =
        std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    if bytes.len() < HMEM_MAGIC.len() || &bytes[..HMEM_MAGIC.len()] != HMEM_MAGIC {
        bail!("invalid .hmem magic header in {}", path.display());
    }
    let payload: HmemPayload = serde_json::from_slice(&bytes[HMEM_MAGIC.len()..])
        .with_context(|| format!("parsing .hmem payload in {}", path.display()))?;
    Ok(payload)
}

/// Encode a spec-compliant Safetensors binary file (`[u64 LE header_len][JSON header][F32 bytes]`).
pub fn encode_safetensors(
    tensor_name: &str,
    values: &[f32],
    metadata: BTreeMap<String, String>,
) -> Result<Vec<u8>> {
    let data_bytes_len = values.len() * std::mem::size_of::<f32>();
    let header = json!({
        "__metadata__": metadata,
        tensor_name: {
            "dtype": "F32",
            "shape": [values.len()],
            "data_offsets": [0, data_bytes_len],
        }
    });
    let header_bytes = serde_json::to_vec(&header).context("serializing safetensors header")?;
    let header_len = header_bytes.len() as u64;

    let mut out = Vec::with_capacity(8 + header_bytes.len() + data_bytes_len);
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(&header_bytes);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

/// Verify Safetensors binary framing and confirm `__metadata__.model` matches `expected_model`.
pub fn verify_safetensors(path: &Path, expected_model: &str) -> Result<()> {
    let bytes =
        std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    if bytes.len() < 8 {
        bail!("safetensors file too short: {}", path.display());
    }
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    if header_len == 0 || 8 + header_len > bytes.len() {
        bail!("invalid safetensors header length in {}", path.display());
    }
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + header_len])
        .with_context(|| format!("invalid safetensors JSON header in {}", path.display()))?;
    let obj = header
        .as_object()
        .ok_or_else(|| anyhow!("safetensors header must be a JSON object"))?;
    let meta = obj
        .get("__metadata__")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| anyhow!("safetensors missing __metadata__"))?;
    let model = meta
        .get("model")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    if model != expected_model {
        bail!(
            "safetensors model mismatch in {}: expected `{expected_model}`, got `{model}`",
            path.display()
        );
    }

    let data_len = bytes.len() - (8 + header_len);
    let mut tensor_count = 0usize;
    for (key, val) in obj {
        if key == "__metadata__" {
            continue;
        }
        tensor_count += 1;
        let offsets = val
            .get("data_offsets")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| anyhow!("tensor `{key}` missing data_offsets"))?;
        if offsets.len() != 2 {
            bail!("tensor `{key}` invalid data_offsets");
        }
        let start = offsets[0].as_u64().unwrap_or(u64::MAX) as usize;
        let end = offsets[1].as_u64().unwrap_or(u64::MAX) as usize;
        if start > end || end > data_len {
            bail!("tensor `{key}` offsets [{start}, {end}] exceed payload length {data_len}");
        }
    }
    if tensor_count == 0 {
        bail!("safetensors file contains no tensors: {}", path.display());
    }
    Ok(())
}

/// Deterministic small low-rank projection vector derived from SHA-256 of verified evidence.
pub(crate) fn derive_projection_weights(seed: &str, salt: &str, count: usize) -> Vec<f32> {
    let clamped = count.clamp(16, 1024);
    let mut out = Vec::with_capacity(clamped);
    let mut counter: u64 = 0;
    while out.len() < clamped {
        let mut hasher = Sha256::new();
        hasher.update(seed.as_bytes());
        hasher.update(b"|");
        hasher.update(salt.as_bytes());
        hasher.update(counter.to_le_bytes());
        let digest = hasher.finalize();
        for chunk in digest.chunks_exact(4) {
            if out.len() >= clamped {
                break;
            }
            let raw = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let unit = (raw as f64 / u32::MAX as f64) * 2.0 - 1.0;
            out.push((unit * 0.02) as f32);
        }
        counter += 1;
    }
    out
}

pub(crate) fn validate_rev_name(rev: &str) -> Result<()> {
    let trimmed = rev.trim();
    if trimmed.is_empty()
        || trimmed == "."
        || trimmed == ".."
        || trimmed.contains('/')
        || trimmed.contains('\\')
    {
        bail!("invalid revision id '{rev}'");
    }
    Ok(())
}

pub(crate) fn canonical_digest(kind: &str, model: &str) -> String {
    sha256_bytes(format!("hanzo:{kind}:{model}:v1").as_bytes())
}

pub(crate) fn sha256_bytes(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub(crate) fn capture_git_rev(project_root: &Path) -> String {
    crate::context::Repo::capture(project_root)
        .head
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "untracked".to_string())
}

pub(crate) fn list_agent_scopes(base_dir: &Path) -> Vec<String> {
    let agents_dir = base_dir.join("agents");
    let Ok(entries) = std::fs::read_dir(agents_dir) else {
        return Vec::new();
    };
    let mut roles: Vec<String> = entries
        .flatten()
        .filter(|e| e.path().is_dir())
        .filter_map(|e| e.file_name().into_string().ok())
        .map(|r| format!("agent/{r}"))
        .collect();
    roles.sort();
    roles
}

/// Compute non-symlink disk usage (in bytes) under `dir` so symlinks like `current -> versions/<rev>`
/// are never double-counted against `budget.max_weights_mb`.
pub fn dir_disk_usage(dir: &Path) -> u64 {
    let Ok(meta) = std::fs::symlink_metadata(dir) else {
        return 0;
    };
    if meta.file_type().is_symlink() {
        return 0;
    }
    if meta.is_file() {
        return meta.len();
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        total = total.saturating_add(dir_disk_usage(&entry.path()));
    }
    total
}
