//! Tier 3: Compiled semantic skills with a hard verbatim-span quote verification gate.
//!
//! Anti-hallucination & prompt-injection firewall:
//! Any compiled claim MUST cite at least one valid episodic source ID present in the
//! provided source snapshot AND supply a non-empty quote that appears **byte-for-byte**
//! as a substring of a cited episodic source. Policy-mutation directives and secrets are
//! refused fail-closed before any compiled skill is persisted.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};

use crate::learning::policy::ensure_hanzo_gitignore;
use crate::learning::redact::{detect_policy_mutation, reject_if_secret};

use super::dag::{sha256_str, EpisodicCommit};

/// Relative path to persisted verified semantic skills inside a project.
pub const SEMANTIC_SKILLS_REL: &str = ".hanzo/memory/semantic_skills.jsonl";

/// Unverified claim draft produced by a compiler / model before passing the quote gate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillClaimDraft {
    pub text: String,
    pub source_memory_ids: Vec<String>,
    pub quote: String,
}

/// Unverified compiled semantic skill draft awaiting hard quote-gate verification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompiledSkillDraft {
    pub subject: String,
    #[serde(default)]
    pub gist: String,
    #[serde(default)]
    pub body: String,
    #[serde(default)]
    pub entities: Vec<String>,
    #[serde(default = "default_confidence")]
    pub confidence: f64,
    pub claims: Vec<SkillClaimDraft>,
}

fn default_confidence() -> f64 {
    0.5
}

/// Verified claim bound cryptographically to the cited episodic commit hashes and exact byte span.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedClaim {
    pub text: String,
    pub source_memory_ids: Vec<String>,
    /// Map of cited `memory_id` -> exact `commit_hash` verified against.
    pub source_commit_hashes: BTreeMap<String, String>,
    pub quote: String,
    /// The cited `memory_id` in which the byte-exact quote span was located.
    pub matched_source_id: String,
    /// Exact UTF-8 byte offset of `quote` inside `matched_source_id`'s content.
    pub quote_byte_offset: usize,
    /// Exact UTF-8 byte length of `quote`.
    pub quote_byte_len: usize,
}

/// Verified, content-addressed Tier 3 compiled semantic skill.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompiledSkill {
    pub id: String,
    pub slug: String,
    pub subject: String,
    pub gist: String,
    pub body: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub entities: Vec<String>,
    pub confidence: f64,
    pub claims: Vec<VerifiedClaim>,
    pub compiled_at: String,
    pub skill_sha256: String,
}

/// Typed rejection emitted by the verbatim-span quote verification gate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuoteGateError {
    EmptySubject,
    NoClaims,
    InvalidConfidence(String),
    EmptyClaimText { claim_index: usize },
    EmptyQuote { claim_index: usize },
    NoCitedSources { claim_index: usize },
    UnknownSourceId { claim_index: usize, source_id: String },
    QuoteNotFoundVerbatim { claim_index: usize, cited_ids: Vec<String> },
    PolicyMutationBlocked { field: String, rule: &'static str },
    SecretDetected { field: String, detail: String },
    SourceIntegrityFailure { source_id: String, detail: String },
}

impl fmt::Display for QuoteGateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySubject => write!(f, "compiled skill draft has empty subject"),
            Self::NoClaims => write!(f, "compiled skill draft has zero claims"),
            Self::InvalidConfidence(v) => {
                write!(f, "compiled skill confidence must be finite in [0.0, 1.0], got `{v}`")
            }
            Self::EmptyClaimText { claim_index } => {
                write!(f, "claim {claim_index} has empty text")
            }
            Self::EmptyQuote { claim_index } => {
                write!(f, "claim {claim_index} has empty verbatim quote")
            }
            Self::NoCitedSources { claim_index } => {
                write!(f, "claim {claim_index} cites no source_memory_ids")
            }
            Self::UnknownSourceId {
                claim_index,
                source_id,
            } => write!(
                f,
                "claim {claim_index} cites unknown episodic source `{source_id}`"
            ),
            Self::QuoteNotFoundVerbatim {
                claim_index,
                cited_ids,
            } => write!(
                f,
                "claim {claim_index} quote is not a byte-exact verbatim substring of cited sources {cited_ids:?}"
            ),
            Self::PolicyMutationBlocked { field, rule } => write!(
                f,
                "prompt-injection / policy-mutation blocked in `{field}` (rule: {rule})"
            ),
            Self::SecretDetected { field, detail } => {
                write!(f, "secret detected in `{field}`: {detail}")
            }
            Self::SourceIntegrityFailure { source_id, detail } => {
                write!(f, "episodic source `{source_id}` failed hash verification: {detail}")
            }
        }
    }
}

impl std::error::Error for QuoteGateError {}

/// Hard verbatim-span quote verification gate.
///
/// Verifies every claim in `draft` against the immutable episodic commits in `sources`:
/// 1. Every referenced source commit must pass `verify_hash()`.
/// 2. Every claim must cite >= 1 valid source ID present in `sources`.
/// 3. Every claim's `quote` must appear **byte-for-byte** (`memmem`) inside a cited source.
/// 4. Subject, gist, body, entities, and claims must contain neither secrets nor policy-mutation
///    prompt injections.
pub fn verify_compiled_skill(
    draft: &CompiledSkillDraft,
    sources: &BTreeMap<String, EpisodicCommit>,
) -> std::result::Result<CompiledSkill, QuoteGateError> {
    let subject = draft.subject.trim();
    if subject.is_empty() {
        return Err(QuoteGateError::EmptySubject);
    }
    if !draft.confidence.is_finite() || !(0.0..=1.0).contains(&draft.confidence) {
        return Err(QuoteGateError::InvalidConfidence(draft.confidence.to_string()));
    }
    if draft.claims.is_empty() {
        return Err(QuoteGateError::NoClaims);
    }

    screen_text("subject", subject)?;
    let gist = draft.gist.trim();
    screen_text("gist", gist)?;
    let body = draft.body.trim();
    screen_text("body", body)?;

    let mut clean_entities = Vec::new();
    let mut seen_entities = BTreeSet::new();
    for entity in &draft.entities {
        let e = entity.trim();
        if e.is_empty() {
            continue;
        }
        screen_text("entities", e)?;
        if seen_entities.insert(e.to_string()) {
            clean_entities.push(e.to_string());
        }
    }

    let mut verified_claims = Vec::with_capacity(draft.claims.len());
    for (idx, claim) in draft.claims.iter().enumerate() {
        let text = claim.text.trim();
        if text.is_empty() {
            return Err(QuoteGateError::EmptyClaimText { claim_index: idx });
        }
        screen_text(&format!("claims[{idx}].text"), text)?;

        // Do NOT trim `quote` before byte-exact matching (preserve exact whitespace),
        // only reject quotes that are empty or all-whitespace.
        if claim.quote.trim().is_empty() {
            return Err(QuoteGateError::EmptyQuote { claim_index: idx });
        }
        screen_text(&format!("claims[{idx}].quote"), &claim.quote)?;

        let mut dedup_ids = Vec::new();
        let mut seen_ids = BTreeSet::new();
        for raw_id in &claim.source_memory_ids {
            let clean = raw_id.trim();
            if !clean.is_empty() && seen_ids.insert(clean.to_string()) {
                dedup_ids.push(clean.to_string());
            }
        }
        if dedup_ids.is_empty() {
            return Err(QuoteGateError::NoCitedSources { claim_index: idx });
        }

        let mut source_commit_hashes = BTreeMap::new();
        let mut matched: Option<(String, usize)> = None;
        for sid in &dedup_ids {
            let commit = sources.get(sid).ok_or_else(|| QuoteGateError::UnknownSourceId {
                claim_index: idx,
                source_id: sid.clone(),
            })?;
            if let Err(e) = commit.verify_hash() {
                return Err(QuoteGateError::SourceIntegrityFailure {
                    source_id: sid.clone(),
                    detail: e.to_string(),
                });
            }
            source_commit_hashes.insert(sid.clone(), commit.commit_hash.clone());
            if matched.is_none() {
                if let Some(offset) = find_byte_exact_span(commit.content.as_bytes(), claim.quote.as_bytes()) {
                    matched = Some((sid.clone(), offset));
                }
            }
        }

        let (matched_source_id, quote_byte_offset) =
            matched.ok_or_else(|| QuoteGateError::QuoteNotFoundVerbatim {
                claim_index: idx,
                cited_ids: dedup_ids.clone(),
            })?;

        verified_claims.push(VerifiedClaim {
            text: text.to_string(),
            source_memory_ids: dedup_ids,
            source_commit_hashes,
            quote: claim.quote.clone(),
            matched_source_id,
            quote_byte_offset,
            quote_byte_len: claim.quote.len(),
        });
    }

    let slug = slug_for_subject(subject);
    let compiled_at = Utc::now().to_rfc3339();
    let canonical_material = serde_json::json!({
        "slug": slug,
        "subject": subject,
        "gist": gist,
        "body": body,
        "entities": clean_entities,
        "claims": verified_claims,
    })
    .to_string();
    let skill_sha256 = sha256_str(&canonical_material);
    let id = format!("skill_{}", &skill_sha256[..12]);

    Ok(CompiledSkill {
        id,
        slug,
        subject: subject.to_string(),
        gist: gist.to_string(),
        body: body.to_string(),
        entities: clean_entities,
        confidence: draft.confidence,
        claims: verified_claims,
        compiled_at,
        skill_sha256,
    })
}

/// Persistent store for verified Tier 3 semantic skills (`.hanzo/memory/semantic_skills.jsonl`).
#[derive(Debug, Clone)]
pub struct SemanticSkillStore {
    project_root: PathBuf,
    skills_path: PathBuf,
}

impl SemanticSkillStore {
    pub fn new(project_root: impl Into<PathBuf>) -> Self {
        let project_root = project_root.into();
        let skills_path = project_root.join(SEMANTIC_SKILLS_REL);
        Self {
            project_root,
            skills_path,
        }
    }

    pub fn skills_path(&self) -> &Path {
        &self.skills_path
    }

    /// Verify `draft` through the hard verbatim-span quote gate and persist on success.
    pub fn compile_and_store(
        &self,
        draft: &CompiledSkillDraft,
        sources: &BTreeMap<String, EpisodicCommit>,
    ) -> Result<CompiledSkill> {
        let skill = verify_compiled_skill(draft, sources)?;
        let _ = ensure_hanzo_gitignore(&self.project_root);
        if let Some(parent) = self.skills_path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
        }
        let line = serde_json::to_string(&skill).context("serializing verified skill")?;
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.skills_path)
            .with_context(|| format!("opening {}", self.skills_path.display()))?;
        writeln!(f, "{line}").with_context(|| format!("writing {}", self.skills_path.display()))?;
        Ok(skill)
    }

    /// Load all persisted Tier 3 semantic skills.
    pub fn load_all(&self) -> Result<Vec<CompiledSkill>> {
        if !self.skills_path.is_file() {
            return Ok(Vec::new());
        }
        let text = std::fs::read_to_string(&self.skills_path)
            .with_context(|| format!("reading {}", self.skills_path.display()))?;
        let mut out = Vec::new();
        for (idx, line) in text.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let skill: CompiledSkill = serde_json::from_str(trimmed)
                .with_context(|| format!("parsing {}:{}", self.skills_path.display(), idx + 1))?;
            out.push(skill);
        }
        Ok(out)
    }
}

fn screen_text(field: &str, value: &str) -> std::result::Result<(), QuoteGateError> {
    if let Err(e) = reject_if_secret(value) {
        return Err(QuoteGateError::SecretDetected {
            field: field.to_string(),
            detail: e.to_string(),
        });
    }
    if let Some(rule) = detect_policy_mutation(value) {
        return Err(QuoteGateError::PolicyMutationBlocked {
            field: field.to_string(),
            rule,
        });
    }
    Ok(())
}

/// Byte-exact substring search returning the starting byte offset of `needle` inside `haystack`.
fn find_byte_exact_span(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Deterministic lowercase ASCII slug for a skill subject.
pub fn slug_for_subject(subject: &str) -> String {
    let mut slug = String::new();
    let mut prev_dash = false;
    for ch in subject.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !slug.is_empty() {
            slug.push('-');
            prev_dash = true;
        }
    }
    let trimmed = slug.trim_end_matches('-');
    if trimmed.is_empty() {
        "skill".to_string()
    } else {
        trimmed.to_string()
    }
}
