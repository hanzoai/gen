//! Binary artifact verification (`CompressedDeltaBundle` `.safetensors`, Engine `.hmem`),
//! revision lifecycle state types, cryptographic checksum verification, atomic `current/`
//! pointer swap, and manifest types.
//!
//! IMPORTANT: This module NEVER synthesizes fake learned weights or hash-derived projection
//! tensors. Real weight artifacts must be produced by an external semantic compiler and
//! strictly verified against their receipt and binary framing before storage or activation.

use std::collections::BTreeSet;
use std::fmt;
use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use super::policy::WeightScope;
use super::redact::LearningError;
pub use super::verify::{
    is_synthetic_model_digest, is_valid_sha256_hex, sha256_bytes,
    verify_compressed_delta_safetensors, verify_engine_hmem_file, verify_real_identity_digests,
};

/// Engine `.hmem` binary header magic (`b"HMEM"` + `u32 LE version` + `u64 LE json_len` + JSON).
pub const HMEM_MAGIC: &[u8; 4] = b"HMEM";
/// Engine `.hmem` binary format version.
pub const HMEM_FORMAT_VERSION: u32 = 1;
/// Safety cap matching `hanzo-engine`'s `MAX_HMEM_PAYLOAD_BYTES` (512 MiB).
pub const MAX_HMEM_PAYLOAD_BYTES: usize = 512 * 1024 * 1024;

/// Artifact filenames stored in compiled `versions/<rev>/` directories.
pub const DELTA_SAFETENSORS_FILE: &str = "delta.safetensors";
pub const PROJECT_HMEM_FILE: &str = "project.hmem";
pub const COMPILER_RECEIPT_FILE: &str = "compiler_receipt.json";
pub const EVAL_RECEIPT_FILE: &str = "eval_receipt.json";
pub const CHECKSUMS_SHA256_FILE: &str = "checksums.sha256";
pub const REVISION_TOML_FILE: &str = "revision.toml";
pub const MANIFEST_TOML_FILE: &str = "manifest.toml";
/// Optional user-defined evaluation probes file inside `.hanzo/`.
pub const EVAL_PROBES_REL: &str = ".hanzo/eval_probes.json";

/// Current manifest schema version.
pub const MANIFEST_SCHEMA_VERSION: u32 = 2;

/// Minimum composite eval score required to pass verification.
pub const DEFAULT_EVAL_THRESHOLD: f64 = 0.85;

/// Explicit lifecycle state of a weight revision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RevisionStatus {
    /// Evidence staged, but no real compiler produced artifacts (ZERO weight files written).
    Pending,
    /// Asynchronous real compiler job is currently running; active `Qualified` revision stays live.
    Compiling,
    /// Real compiler produced verified `delta.safetensors` (+ optional `.hmem`) & receipt.
    Compiled,
    /// Structural and generated-answer Engine evaluation completed and passed.
    Evaluated,
    /// Atomically promoted to `current/` AND confirmed mounted/activated on Engine.
    Qualified,
    /// Compiler execution or evaluation failed.
    Failed,
    /// Artifact failed integrity, tensor-manifest, or base/tokenizer compatibility verification.
    Invalid,
}

impl RevisionStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            RevisionStatus::Pending => "pending",
            RevisionStatus::Compiling => "compiling",
            RevisionStatus::Compiled => "compiled",
            RevisionStatus::Evaluated => "evaluated",
            RevisionStatus::Qualified => "qualified",
            RevisionStatus::Failed => "failed",
            RevisionStatus::Invalid => "invalid",
        }
    }

    pub const fn has_compiled_artifacts(self) -> bool {
        matches!(
            self,
            RevisionStatus::Compiled | RevisionStatus::Evaluated | RevisionStatus::Qualified
        )
    }
}

impl fmt::Display for RevisionStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Explicit outcome of revision evaluation gating `promote()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalOutcome {
    Passed,
    Failed,
    Pending,
    InvalidMeasurement,
}

impl EvalOutcome {
    pub const fn as_str(self) -> &'static str {
        match self {
            EvalOutcome::Passed => "passed",
            EvalOutcome::Failed => "failed",
            EvalOutcome::Pending => "pending",
            EvalOutcome::InvalidMeasurement => "invalid_measurement",
        }
    }
}

impl fmt::Display for EvalOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Explicit artifact format carried by a compiled revision.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactKind {
    #[default]
    CompressedDeltaBundle,
    HmemMemoryBank,
    Hybrid,
}

impl ArtifactKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            ArtifactKind::CompressedDeltaBundle => "compressed_delta_bundle",
            ArtifactKind::HmemMemoryBank => "hmem_memory_bank",
            ArtifactKind::Hybrid => "hybrid",
        }
    }

    pub const fn has_delta(self) -> bool {
        matches!(self, ArtifactKind::CompressedDeltaBundle | ArtifactKind::Hybrid)
    }

    pub const fn has_hmem(self) -> bool {
        matches!(self, ArtifactKind::HmemMemoryBank | ArtifactKind::Hybrid)
    }
}

impl fmt::Display for ArtifactKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// SHA-256 checksums, encoding, variable manifest, and total byte size of a real compiled
/// weight revision's artifacts. Absent (`None`) on `Pending` revisions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactChecksums {
    #[serde(default)]
    pub delta_safetensors_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_hmem_sha256: Option<String>,
    pub compiler_receipt_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_receipt_sha256: Option<String>,
    pub content_sha256: String,
    pub encoding: String,
    #[serde(default)]
    pub trainable_variable_manifest: Vec<String>,
    pub total_bytes: u64,
}

/// One generated-answer development probe used during `eval()`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalProbe {
    pub id: String,
    pub prompt: String,
    /// Substrings (case-insensitive) expected in the mounted model's generated answer.
    pub expected_contains: Vec<String>,
    /// Substrings (case-insensitive) that MUST NOT leak into another project's generated answer.
    /// When empty, defaults to `expected_contains`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub forbidden_in_other_projects: Vec<String>,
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
    /// Always [`crate::local::UNVERIFIED`]: this machine scored it and nothing was filed.
    #[serde(default = "local_label")]
    pub label: String,
    pub rev: String,
    pub evaluated_at: String,
    pub outcome: EvalOutcome,
    pub passed: bool,
    #[serde(default)]
    pub engine_evaluated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_delta_sha256: Option<String>,
    pub score: f64,
    pub threshold: f64,
    pub checks: Vec<EvalCheck>,
    pub summary: String,
    pub receipt_sha256: String,
}

fn local_label() -> String {
    crate::local::UNVERIFIED.to_string()
}

/// Alias matching `revision.toml` metadata terminology.
pub type RevisionMetadata = RevisionRecord;

/// Immutable provenance and verification record for one revision (`revision.toml`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RevisionRecord {
    pub rev: String,
    pub status: RevisionStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_reason: Option<String>,
    pub created_at: String,
    pub model: String,
    #[serde(default)]
    pub artifact_kind: ArtifactKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_sku: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub org_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_model_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_sha256: Option<String>,
    pub project_id: String,
    pub namespace: String,
    pub git_rev: String,
    pub scope: WeightScope,
    pub compiler: String,
    #[serde(default)]
    pub evidence_ids: Vec<String>,
    #[serde(default)]
    pub fact_count: usize,
    #[serde(default)]
    pub experience_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifacts: Option<ArtifactChecksums>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_receipt: Option<EvalReceipt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_rev: Option<String>,
    #[serde(default)]
    pub promoted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_mvcc_rev: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_bank_id: Option<String>,
}

impl RevisionRecord {
    /// Resolve the effective [`ArtifactKind`], also classifying legacy revisions serialized
    /// before `artifact_kind` existed.
    pub fn effective_artifact_kind(&self) -> ArtifactKind {
        match &self.artifacts {
            Some(arts) => {
                let has_delta = !arts.delta_safetensors_sha256.is_empty();
                let has_hmem = arts.project_hmem_sha256.is_some();
                match (has_delta, has_hmem) {
                    (true, true) => ArtifactKind::Hybrid,
                    (true, false) => ArtifactKind::CompressedDeltaBundle,
                    (false, true) => ArtifactKind::HmemMemoryBank,
                    (false, false) => self.artifact_kind,
                }
            }
            None => self.artifact_kind,
        }
    }

    /// Return the revision's verified `delta.safetensors` SHA-256 digest, if any.
    pub fn resolved_delta_sha256(&self) -> Option<&str> {
        self.delta_sha256.as_deref().or_else(|| {
            self.artifacts
                .as_ref()
                .map(|a| a.delta_safetensors_sha256.as_str())
                .filter(|s| !s.is_empty())
        })
    }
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub org_id: Option<String>,
    pub project_id: String,
    pub model: String,
    pub scope: WeightScope,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_rev: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_kind: Option<ArtifactKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_sku: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_sha256: Option<String>,
    #[serde(default)]
    pub revisions: Vec<RevisionRecord>,
    #[serde(default)]
    pub events: Vec<LifecycleEvent>,
}

impl WeightsManifest {
    pub fn empty(project_id: String, model: String, scope: WeightScope) -> Self {
        Self {
            schema_version: MANIFEST_SCHEMA_VERSION,
            org_id: None,
            project_id,
            model,
            scope,
            active_rev: None,
            artifact_kind: None,
            delta_sku: None,
            delta_sha256: None,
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

/// Options for compiling a new weight revision via a real local semantic compiler.
#[derive(Debug, Clone)]
pub struct CompileOptions {
    pub scope: WeightScope,
    /// Path or binary name for the real semantic compiler (`--compiler-bin`).
    pub compiler_bin: Option<String>,
    /// Optional local `hanzo-engine` URL (e.g. `http://127.0.0.1:1234`).
    pub engine_url: Option<String>,
    /// Optional Engine memory admin bearer token (falls back to env vars).
    pub admin_token: Option<String>,
    /// Require resident in-process Engine compilation only (never launch an external compiler
    /// subprocess that would double-load weights). Used by automatic session-end consolidation:
    /// if the resident Engine is unavailable, busy, or incompatible, keep evidence `Pending` and
    /// preserve any active revision.
    pub resident_only: bool,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            scope: WeightScope::Project,
            compiler_bin: None,
            engine_url: None,
            admin_token: None,
            resident_only: false,
        }
    }
}

/// Options for evaluating a compiled weight revision.
#[derive(Debug, Clone)]
pub struct EvalOptions {
    pub rev: Option<String>,
    pub scope: WeightScope,
    /// Local `hanzo-engine` URL exposing `/v1/memory/banks*` and `/v1/chat/completions`.
    pub engine_url: Option<String>,
    /// Optional Engine memory admin bearer token.
    pub admin_token: Option<String>,
    /// Optional explicit development probes (otherwise loads `.hanzo/eval_probes.json` or derives from facts).
    pub probes: Vec<EvalProbe>,
    /// Optional other-project namespace for cross-project leakage testing.
    pub isolation_namespace: Option<String>,
}

impl Default for EvalOptions {
    fn default() -> Self {
        Self {
            rev: None,
            scope: WeightScope::Project,
            engine_url: None,
            admin_token: None,
            probes: Vec::new(),
            isolation_namespace: None,
        }
    }
}

/// Options for promoting a verified revision (and optionally activating/mounting in Engine).
#[derive(Debug, Clone)]
pub struct PromoteOptions {
    pub rev: Option<String>,
    pub scope: WeightScope,
    pub force: bool,
    /// When `true`, mounts the promoted revision's `.hmem` bank into Engine via `POST /v1/memory/banks/mount`.
    pub activate: bool,
    /// Local `hanzo-engine` URL for `--activate`.
    pub engine_url: Option<String>,
    /// Optional Engine memory admin bearer token.
    pub admin_token: Option<String>,
}

impl Default for PromoteOptions {
    fn default() -> Self {
        Self {
            rev: None,
            scope: WeightScope::Project,
            force: false,
            activate: false,
            engine_url: None,
            admin_token: None,
        }
    }
}

/// Options for rolling back to a previous verified revision (and optionally rolling back Engine MVCC).
#[derive(Debug, Clone)]
pub struct RollbackOptions {
    pub rev: Option<String>,
    pub scope: WeightScope,
    /// Optional local `hanzo-engine` URL for `POST /v1/memory/banks/rollback`.
    pub engine_url: Option<String>,
    /// Optional Engine memory admin bearer token.
    pub admin_token: Option<String>,
}

impl Default for RollbackOptions {
    fn default() -> Self {
        Self {
            rev: None,
            scope: WeightScope::Project,
            engine_url: None,
            admin_token: None,
        }
    }
}

/// Summary status returned by `status` API & `hanzo weights status`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LearningStatus {
    pub project_root: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub org_id: Option<String>,
    pub project_id: String,
    pub namespace: String,
    pub enabled: bool,
    pub model: String,
    pub mode: String,
    pub scope: WeightScope,
    pub weights_dir: String,
    pub gitignored: bool,
    pub active_rev: Option<String>,
    pub active_status: Option<RevisionStatus>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_artifact_kind: Option<ArtifactKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_delta_sku: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_delta_sha256: Option<String>,
    pub active_eval_passed: Option<bool>,
    pub active_eval_outcome: Option<EvalOutcome>,
    pub engine_mvcc_rev: Option<u32>,
    pub total_revisions: usize,
    pub pending_revisions: usize,
    pub compiled_revisions: usize,
    pub promoted_revisions: usize,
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

/// Result of rolling back to a prior verified revision or pure baseline (MVCC rev 0).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RollbackResult {
    pub scope: WeightScope,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from_rev: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restored_rev: Option<RevisionRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_mvcc_rev: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_sku: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_sha256: Option<String>,
    #[serde(default)]
    pub unmounted_delta: bool,
    pub baseline_restored: bool,
}

/// Verified metadata extracted from an Engine `.hmem` binary bank (`HMEM` + v1 + len + JSON).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineHmemHeader {
    pub bank_id: String,
    pub namespace: String,
    #[serde(default)]
    pub version: u32,
    #[serde(default)]
    pub head_width: usize,
}

/// Atomically switch `<store_dir>/current` to point to immutable `versions/<rev>`.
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
        for entry in std::fs::read_dir(&src)? {
            let entry = entry?;
            if entry.file_type()?.is_file() {
                std::fs::copy(entry.path(), staging.join(entry.file_name()))?;
            }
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

/// Atomically remove `<store_dir>/current` when rolling back to pure base (MVCC rev 0).
pub(crate) fn remove_current_pointer(store_dir: &Path) -> Result<()> {
    let current = store_dir.join("current");
    let Ok(meta) = std::fs::symlink_metadata(&current) else {
        return Ok(());
    };
    if meta.file_type().is_symlink() || meta.is_file() {
        std::fs::remove_file(&current)
            .with_context(|| format!("removing current symlink {}", current.display()))?;
    } else if meta.is_dir() {
        std::fs::remove_dir_all(&current)
            .with_context(|| format!("removing current directory {}", current.display()))?;
    }
    Ok(())
}

/// Render a standard `sha256sum`-compatible `checksums.sha256` manifest for a revision.
pub fn render_checksums_sha256(artifacts: &ArtifactChecksums) -> String {
    let mut lines = Vec::new();
    if !artifacts.delta_safetensors_sha256.is_empty() {
        lines.push(format!(
            "{}  {}",
            artifacts.delta_safetensors_sha256, DELTA_SAFETENSORS_FILE
        ));
    }
    if let Some(hmem) = &artifacts.project_hmem_sha256 {
        lines.push(format!("{hmem}  {PROJECT_HMEM_FILE}"));
    }
    lines.push(format!(
        "{}  {}",
        artifacts.compiler_receipt_sha256, COMPILER_RECEIPT_FILE
    ));
    if let Some(eval_sha) = &artifacts.eval_receipt_sha256 {
        lines.push(format!("{eval_sha}  {EVAL_RECEIPT_FILE}"));
    }
    lines.join("\n") + "\n"
}

/// Verify SHA-256 checksums of every real compiled artifact file (and `checksums.sha256`)
/// in `ver_dir` against `record`.
pub fn verify_revision_checksums(ver_dir: &Path, record: &RevisionRecord) -> Result<()> {
    if !record.status.has_compiled_artifacts() {
        return Err(LearningError::PendingRevision {
            rev: record.rev.clone(),
            reason: format!(
                "revision status is `{}` ({})",
                record.status,
                record
                    .pending_reason
                    .as_deref()
                    .unwrap_or("no compiled artifacts")
            ),
        }
        .into());
    }
    let artifacts = record.artifacts.as_ref().ok_or_else(|| {
        LearningError::IntegrityViolation {
            rev: record.rev.clone(),
            detail: "compiled revision is missing artifact checksum metadata".to_string(),
        }
    })?;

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

    let kind = record.effective_artifact_kind();
    if kind.has_delta() {
        if artifacts.delta_safetensors_sha256.is_empty() {
            return Err(LearningError::IntegrityViolation {
                rev: record.rev.clone(),
                detail: format!("{kind} revision missing delta_safetensors_sha256"),
            }
            .into());
        }
        check_one(DELTA_SAFETENSORS_FILE, &artifacts.delta_safetensors_sha256)?;
        if artifacts.delta_safetensors_sha256 != artifacts.content_sha256 {
            return Err(LearningError::IntegrityViolation {
                rev: record.rev.clone(),
                detail: "delta.safetensors digest does not match content_sha256".to_string(),
            }
            .into());
        }
        if let Some(meta_sha) = record.delta_sha256.as_deref() {
            if meta_sha != artifacts.delta_safetensors_sha256 {
                return Err(LearningError::IntegrityViolation {
                    rev: record.rev.clone(),
                    detail: format!(
                        "revision metadata delta_sha256 `{meta_sha}` != delta.safetensors `{}`",
                        artifacts.delta_safetensors_sha256
                    ),
                }
                .into());
            }
        }
    }
    if kind.has_hmem() {
        let hmem_sha = artifacts.project_hmem_sha256.as_deref().ok_or_else(|| {
            LearningError::IntegrityViolation {
                rev: record.rev.clone(),
                detail: format!("{kind} revision missing project_hmem_sha256"),
            }
        })?;
        check_one(PROJECT_HMEM_FILE, hmem_sha)?;
    } else if let Some(hmem_sha) = &artifacts.project_hmem_sha256 {
        check_one(PROJECT_HMEM_FILE, hmem_sha)?;
    }
    check_one(COMPILER_RECEIPT_FILE, &artifacts.compiler_receipt_sha256)?;
    if let Some(eval_sha) = &artifacts.eval_receipt_sha256 {
        check_one(EVAL_RECEIPT_FILE, eval_sha)?;
    }

    // Verify `checksums.sha256` manifest exists and every listed line matches disk.
    let checksums_path = ver_dir.join(CHECKSUMS_SHA256_FILE);
    let checksums_raw =
        std::fs::read_to_string(&checksums_path).map_err(|e| LearningError::IntegrityViolation {
            rev: record.rev.clone(),
            detail: format!("missing or unreadable {CHECKSUMS_SHA256_FILE}: {e}"),
        })?;
    let mut listed = BTreeSet::new();
    for line in checksums_raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((digest, filename)) = trimmed.split_once("  ") else {
            return Err(LearningError::IntegrityViolation {
                rev: record.rev.clone(),
                detail: format!("malformed line in {CHECKSUMS_SHA256_FILE}: `{trimmed}`"),
            }
            .into());
        };
        check_one(filename.trim(), digest.trim())?;
        listed.insert(filename.trim().to_string());
    }
    let has_primary = if kind.has_delta() {
        listed.contains(DELTA_SAFETENSORS_FILE)
    } else {
        listed.contains(PROJECT_HMEM_FILE)
    };
    if !has_primary || !listed.contains(COMPILER_RECEIPT_FILE) {
        return Err(LearningError::IntegrityViolation {
            rev: record.rev.clone(),
            detail: format!("{CHECKSUMS_SHA256_FILE} missing required artifact entries"),
        }
        .into());
    }
    Ok(())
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
