//! Native Rust 4-Tier Hierarchical Memory Coordinator & Provenance Primitives.
//!
//! Coordinates four distinct memory tiers with cryptographic provenance end-to-end:
//! - **Tier 0**: Token-level recurrent / Unlimited QSA window
//!   (`--qsa-unlimited-window`, `--qsa-prefill-chunk`)
//! - **Tier 1**: Session-level nonlinear TTT fast weights (`--zen8-overlay` / `HMEM`
//!   fast-state boundary verified against `.hmem` magic or `.safetensors` SHA-256)
//! - **Tier 2**: Persistent episodic `.mem` with content-addressed immutable commit DAG
//!   (`commit_hash = SHA256(id|version|content|ts)`, `parent_hash`, `log`/`diff`/`checkout`/`revert`)
//!   and `session_memory_injections` provenance log
//! - **Tier 3**: Compiled semantic skills guarded by a hard verbatim-span quote verification
//!   gate + Ed25519 signed recall receipts emittable to Science Ledger / AI observability JSON
//! - **Interop**: MIF 1.0 JSON-LD export/import for `.mem` <-> MNEMOS / `zoo.network`

pub mod cli;
pub mod dag;
pub mod mif;
pub mod receipt;
pub mod skill;

#[cfg(test)]
mod tests;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::learning::format::{sha256_bytes, verify_engine_hmem_file, HMEM_MAGIC};
use crate::policy::{InferencePolicy, MAX_QSA_PREFILL_CHUNK, MIN_QSA_PREFILL_CHUNK};

pub use dag::{
    CommitDiff, DagVerificationReport, EpisodicCommit, EpisodicDagStore, SessionMemoryInjection,
    EPISODIC_MEM_REL, SESSION_INJECTIONS_REL,
};
pub use mif::{
    export_to_mif, import_mif_into_dag, mif_urn_for_id, MifBundle, MifConcept, MifConceptType,
    MifImportReport, MifProvenance, MIF_CONTEXT_URL, MIF_SCHEMA_ID, MIF_SPEC_VERSION,
    VAULT_REDACTED_CONTENT,
};
pub use receipt::{
    verify_recall_receipt, RecallReceiptEntry, RecallReceiptPayload, RecallRequestBinding,
    RecallSigner, RecallVerification, SignedRecallReceipt, MAX_RECEIPT_RESULTS,
    RECALL_RECEIPT_DOMAIN, RECALL_RECEIPT_TYPE, RECALL_RECEIPT_VERSION,
};
pub use skill::{
    slug_for_subject, verify_compiled_skill, CompiledSkill, CompiledSkillDraft, QuoteGateError,
    SemanticSkillStore, SkillClaimDraft, VerifiedClaim, SEMANTIC_SKILLS_REL,
};

/// Relative path to the owner-only Ed25519 recall-receipt signing key (`0600`).
pub const RECALL_SIGNING_KEY_REL: &str = ".hanzo/memory/recall_ed25519.pkcs8";

/// Tier 0: Token-level recurrent / Unlimited QSA window configuration.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenWindowConfig {
    /// Enable unbounded QSA sliding/recurrent token window (`--qsa-unlimited-window`).
    pub qsa_unlimited_window: bool,
    /// Chunk size in tokens for unlimited-window QSA prefill (`--qsa-prefill-chunk`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qsa_prefill_chunk: Option<usize>,
}

impl TokenWindowConfig {
    /// Build Tier 0 config from an [`InferencePolicy`], validating bounds.
    pub fn from_policy(policy: &InferencePolicy) -> Result<Self> {
        let valid = policy.validate()?;
        let cfg = Self {
            qsa_unlimited_window: valid.qsa_unlimited_window.unwrap_or(false),
            qsa_prefill_chunk: valid.qsa_prefill_chunk,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if let Some(chunk) = self.qsa_prefill_chunk {
            if !(MIN_QSA_PREFILL_CHUNK..=MAX_QSA_PREFILL_CHUNK).contains(&chunk)
                || !chunk.is_power_of_two()
            {
                bail!(
                    "tier0.qsa_prefill_chunk must be a power of 2 in {MIN_QSA_PREFILL_CHUNK}..={MAX_QSA_PREFILL_CHUNK}, got {chunk}"
                );
            }
        }
        Ok(())
    }

    /// Project Tier 0 settings onto an [`InferencePolicy`] without disturbing other fields.
    pub fn apply_to_policy(&self, policy: &mut InferencePolicy) -> Result<()> {
        self.validate()?;
        if self.qsa_unlimited_window {
            policy.qsa_unlimited_window = Some(true);
        }
        if let Some(chunk) = self.qsa_prefill_chunk {
            policy.qsa_prefill_chunk = Some(chunk);
        }
        policy.validate()?;
        Ok(())
    }
}

/// Kind of Tier 1 nonlinear TTT fast-state artifact mounted at the session boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FastStateKind {
    /// Binary Engine `.hmem` sparse/low-rank memory bank (`HMEM` header verified).
    HmemBank,
    /// Zen 8 nonlinear TTT / compressed delta overlay (`.safetensors` / `.overlay`).
    Zen8Overlay,
}

/// Tier 1: Session-level nonlinear TTT fast-weights boundary (`--zen8-overlay` / `HMEM`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FastStateBoundary {
    pub kind: FastStateKind,
    pub artifact_path: PathBuf,
    pub artifact_sha256: String,
    pub bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bank_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub namespace: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttt_task_id: Option<String>,
}

impl FastStateBoundary {
    /// Inspect and verify a Tier 1 fast-state artifact (`--zen8-overlay` or `.hmem` bank)
    /// fail-closed before attaching it to a session.
    pub fn open_verified(
        artifact_path: impl AsRef<Path>,
        expected_namespace: Option<&str>,
        ttt_task_id: Option<String>,
    ) -> Result<Self> {
        let path = artifact_path.as_ref();
        if !path.is_file() {
            bail!(
                "Tier 1 fast-state artifact does not exist or is not a file: {}",
                path.display()
            );
        }
        let raw =
            std::fs::read(path).with_context(|| format!("reading Tier 1 artifact {}", path.display()))?;
        if raw.is_empty() {
            bail!("Tier 1 fast-state artifact is empty: {}", path.display());
        }
        let sha = sha256_bytes(&raw);
        let bytes = raw.len() as u64;

        let is_hmem = path.extension().and_then(|e| e.to_str()) == Some("hmem")
            || raw.starts_with(HMEM_MAGIC);
        if is_hmem {
            let header = verify_engine_hmem_file(path, expected_namespace, true)?;
            return Ok(Self {
                kind: FastStateKind::HmemBank,
                artifact_path: path.to_path_buf(),
                artifact_sha256: sha,
                bytes,
                bank_id: Some(header.bank_id),
                namespace: Some(header.namespace),
                ttt_task_id,
            });
        }

        // Validate Zen 8 overlay / safetensors framing (8-byte LE header length + valid JSON header).
        if path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            if raw.len() < 10 {
                bail!("invalid safetensors overlay (too short): {}", path.display());
            }
            let hdr_len = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
            if hdr_len == 0 || 8 + hdr_len > raw.len() {
                bail!("invalid safetensors overlay header length: {}", path.display());
            }
            let _: Value = serde_json::from_slice(&raw[8..8 + hdr_len])
                .with_context(|| format!("invalid safetensors JSON header in {}", path.display()))?;
        }

        Ok(Self {
            kind: FastStateKind::Zen8Overlay,
            artifact_path: path.to_path_buf(),
            artifact_sha256: sha,
            bytes,
            bank_id: None,
            namespace: expected_namespace.map(String::from),
            ttt_task_id,
        })
    }

    /// HTTP headers binding this verified Tier 1 fast-state boundary to an Engine request.
    pub fn request_headers(&self) -> Vec<(String, String)> {
        let mut headers = vec![
            (
                "x-hanzo-fast-state-sha256".to_string(),
                self.artifact_sha256.clone(),
            ),
            (
                "x-hanzo-fast-state-kind".to_string(),
                match self.kind {
                    FastStateKind::HmemBank => "hmem_bank",
                    FastStateKind::Zen8Overlay => "zen8_overlay",
                }
                .to_string(),
            ),
        ];
        if let Some(ns) = &self.namespace {
            headers.push(("x-org-id".to_string(), ns.clone()));
        }
        if let Some(bank) = &self.bank_id {
            headers.push(("x-hanzo-hmem-bank-id".to_string(), bank.clone()));
        }
        if let Some(task) = &self.ttt_task_id {
            headers.push(("x-hanzo-ttt-task-id".to_string(), task.clone()));
        }
        headers
    }
}

/// One scored memory match returned by [`HierarchicalMemoryCoordinator::recall_with_receipt`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecalledMemory {
    pub rank: usize,
    pub tier: u8,
    pub memory_id: String,
    pub commit_hash: String,
    pub content_sha256: String,
    pub score: f64,
    pub scope: String,
    pub provenance: String,
    pub content: String,
}

/// Complete recall response bundling ordered memories, Ed25519 signed receipt, and
/// recorded `session_memory_injections` entries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecallOutcome {
    pub query_sha256: String,
    pub request: RecallRequestBinding,
    pub memories: Vec<RecalledMemory>,
    pub receipt: SignedRecallReceipt,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub injections: Vec<SessionMemoryInjection>,
}

/// Unified status snapshot across all 4 hierarchical memory tiers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HierarchicalMemoryStatus {
    pub project_root: String,
    pub tier0_token_window: TokenWindowConfig,
    pub tier1_fast_state: Option<FastStateBoundary>,
    pub tier2_dag: DagVerificationReport,
    pub tier2_injections_logged: usize,
    pub tier3_compiled_skills: usize,
    pub recall_signer_public_key: String,
}

/// Unified 4-tier Hierarchical Memory Coordinator (`Tier 0` .. `Tier 3`).
pub struct HierarchicalMemoryCoordinator {
    project_root: PathBuf,
    tier0: TokenWindowConfig,
    tier1: Option<FastStateBoundary>,
    tier2: EpisodicDagStore,
    tier3: SemanticSkillStore,
    signer: RecallSigner,
}

impl HierarchicalMemoryCoordinator {
    /// Open or initialize the 4-tier coordinator under `project_root`.
    pub fn open(project_root: impl Into<PathBuf>) -> Result<Self> {
        let project_root = project_root.into();
        let key_path = project_root.join(RECALL_SIGNING_KEY_REL);
        let signer = RecallSigner::load_or_create(&key_path)?;
        Ok(Self {
            tier2: EpisodicDagStore::new(&project_root),
            tier3: SemanticSkillStore::new(&project_root),
            project_root,
            tier0: TokenWindowConfig::default(),
            tier1: None,
            signer,
        })
    }

    /// Configure Tier 0 (unlimited QSA window & prefill chunk) with validation.
    pub fn with_tier0(mut self, tier0: TokenWindowConfig) -> Result<Self> {
        tier0.validate()?;
        self.tier0 = tier0;
        Ok(self)
    }

    /// Attach a verified Tier 1 fast-state boundary (`--zen8-overlay` or `.hmem` bank).
    pub fn with_tier1(mut self, boundary: FastStateBoundary) -> Self {
        self.tier1 = Some(boundary);
        self
    }

    pub fn tier0(&self) -> TokenWindowConfig {
        self.tier0
    }

    pub fn tier1(&self) -> Option<&FastStateBoundary> {
        self.tier1.as_ref()
    }

    pub fn dag(&self) -> &EpisodicDagStore {
        &self.tier2
    }

    pub fn skills(&self) -> &SemanticSkillStore {
        &self.tier3
    }

    pub fn signer(&self) -> &RecallSigner {
        &self.signer
    }

    /// Commit an episodic memory into Tier 2 `.mem` DAG.
    pub fn commit_episode(
        &self,
        id: Option<&str>,
        content: &str,
        scope: &str,
        provenance: &str,
        tags: Vec<String>,
    ) -> Result<EpisodicCommit> {
        self.tier2.commit(id, content, scope, provenance, tags)
    }

    /// Compile a Tier 3 semantic skill draft against verified Tier 2 episodic heads,
    /// enforcing the hard verbatim-span quote verification gate.
    pub fn compile_skill(&self, draft: &CompiledSkillDraft) -> Result<CompiledSkill> {
        let heads = self.tier2.heads()?;
        self.tier3.compile_and_store(draft, &heads)
    }

    /// Recall matching Tier 2 episodic heads & Tier 3 verified skills, emit an Ed25519
    /// signed recall receipt, and optionally record `session_memory_injections` rows.
    #[allow(clippy::too_many_arguments)]
    pub fn recall_with_receipt(
        &self,
        principal: &str,
        query: &str,
        namespace: &str,
        tags: Vec<String>,
        limit: usize,
        session_id: Option<&str>,
        turn_index: u64,
    ) -> Result<RecallOutcome> {
        let heads = self.tier2.heads()?;
        let skills = self.tier3.load_all()?;
        let q_terms = tokenize(query);
        let filter_ns = namespace.trim();
        let req_tags: BTreeSet<String> = tags.iter().map(|t| t.trim().to_ascii_lowercase()).collect();

        struct ScoredCandidate {
            score: f64,
            tier: u8,
            memory_id: String,
            commit_hash: String,
            content_sha256: String,
            scope: String,
            provenance: String,
            content: String,
        }
        let mut scored: Vec<ScoredCandidate> = Vec::new();

        for c in heads.values() {
            if !filter_ns.is_empty() && filter_ns != "*" && c.scope != filter_ns {
                continue;
            }
            if !req_tags.is_empty()
                && !c
                    .tags
                    .iter()
                    .any(|t| req_tags.contains(&t.to_ascii_lowercase()))
            {
                continue;
            }
            let score = lexical_score(&q_terms, &c.content, &c.tags);
            if q_terms.is_empty() || score > 0.0 {
                scored.push(ScoredCandidate {
                    score,
                    tier: 2,
                    memory_id: c.id.clone(),
                    commit_hash: c.commit_hash.clone(),
                    content_sha256: c.content_sha256(),
                    scope: c.scope.clone(),
                    provenance: c.provenance.clone(),
                    content: c.content.clone(),
                });
            }
        }

        for s in &skills {
            if !req_tags.is_empty()
                && !s
                    .entities
                    .iter()
                    .any(|e| req_tags.contains(&e.to_ascii_lowercase()))
            {
                continue;
            }
            let combined = format!("{}\n{}\n{}", s.subject, s.gist, s.body);
            let score = lexical_score(&q_terms, &combined, &s.entities) * s.confidence.max(0.1);
            if q_terms.is_empty() || score > 0.0 {
                let content = if s.body.is_empty() {
                    s.gist.clone()
                } else {
                    s.body.clone()
                };
                let content_sha = dag::sha256_str(&content);
                scored.push(ScoredCandidate {
                    score,
                    tier: 3,
                    memory_id: s.id.clone(),
                    commit_hash: s.skill_sha256.clone(),
                    content_sha256: content_sha,
                    scope: "semantic".to_string(),
                    provenance: "compiled_skill".to_string(),
                    content,
                });
            }
        }

        // Deterministic descending score, tie-breaking on memory_id for reproducibility.
        scored.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.memory_id.cmp(&b.memory_id))
        });
        scored.truncate(limit.min(MAX_RECEIPT_RESULTS));

        let mut memories = Vec::with_capacity(scored.len());
        let mut receipt_entries = Vec::with_capacity(scored.len());
        for (idx, item) in scored.into_iter().enumerate() {
            let rank = idx + 1;
            let rounded_score = (item.score * 1_000_000.0).round() / 1_000_000.0;
            receipt_entries.push(RecallReceiptEntry {
                rank,
                memory_id: item.memory_id.clone(),
                commit_hash: item.commit_hash.clone(),
                content_sha256: item.content_sha256.clone(),
                score: rounded_score,
            });
            memories.push(RecalledMemory {
                rank,
                tier: item.tier,
                memory_id: item.memory_id,
                commit_hash: item.commit_hash,
                content_sha256: item.content_sha256,
                score: rounded_score,
                scope: item.scope,
                provenance: item.provenance,
                content: item.content,
            });
        }

        let request = RecallRequestBinding {
            namespace: if filter_ns.is_empty() {
                "project".to_string()
            } else {
                filter_ns.to_string()
            },
            limit,
            mode: "hierarchical_lexical".to_string(),
            tags,
        };

        let receipt = self
            .signer
            .sign_recall(principal, query, &request, receipt_entries)?;

        let mut injections = Vec::new();
        if let Some(sid) = session_id.map(str::trim).filter(|s| !s.is_empty()) {
            for mem in &memories {
                let inj = self.tier2.record_injection(
                    sid,
                    turn_index,
                    mem.tier,
                    &mem.memory_id,
                    &mem.commit_hash,
                    &mem.content_sha256,
                    mem.rank,
                    mem.score,
                    Some(receipt.payload.receipt_id.clone()),
                )?;
                injections.push(inj);
            }
        }

        Ok(RecallOutcome {
            query_sha256: receipt.payload.query_sha256.clone(),
            request,
            memories,
            receipt,
            injections,
        })
    }

    /// Export Tier 2 episodic heads + Tier 3 semantic skills as a MIF 1.0 JSON-LD bundle.
    pub fn export_mif(
        &self,
        default_namespace: &str,
        zoo_bank_namespace: Option<&str>,
        redact_vault: bool,
    ) -> Result<MifBundle> {
        let heads: Vec<EpisodicCommit> = self.tier2.heads()?.into_values().collect();
        let skills = self.tier3.load_all()?;
        Ok(export_to_mif(
            &heads,
            &skills,
            default_namespace,
            zoo_bank_namespace,
            redact_vault,
        ))
    }

    /// Import a MIF 1.0 JSON-LD bundle into Tier 2 `.mem` commit DAG.
    pub fn import_mif(&self, bundle: &MifBundle, fallback_scope: &str) -> Result<MifImportReport> {
        import_mif_into_dag(bundle, &self.tier2, fallback_scope)
    }

    /// Inspect unified status across all 4 tiers.
    pub fn status(&self) -> Result<HierarchicalMemoryStatus> {
        Ok(HierarchicalMemoryStatus {
            project_root: self.project_root.display().to_string(),
            tier0_token_window: self.tier0,
            tier1_fast_state: self.tier1.clone(),
            tier2_dag: self.tier2.verify_dag()?,
            tier2_injections_logged: self.tier2.list_injections(None)?.len(),
            tier3_compiled_skills: self.tier3.load_all()?.len(),
            recall_signer_public_key: self.signer.public_key_hex(),
        })
    }
}

fn tokenize(text: &str) -> BTreeSet<String> {
    text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| s.len() >= 2)
        .collect()
}

fn lexical_score(query_terms: &BTreeSet<String>, content: &str, tags: &[String]) -> f64 {
    if query_terms.is_empty() {
        return 1.0;
    }
    let content_terms = tokenize(content);
    let mut tag_terms = BTreeSet::new();
    for t in tags {
        tag_terms.extend(tokenize(t));
    }
    let content_hits = query_terms.intersection(&content_terms).count() as f64;
    let tag_hits = query_terms.intersection(&tag_terms).count() as f64;
    if content_hits == 0.0 && tag_hits == 0.0 {
        return 0.0;
    }
    (content_hits + 1.5 * tag_hits) / (query_terms.len() as f64)
}
