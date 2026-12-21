//! Tier 2: Persistent episodic `.mem` with content-addressed immutable commit DAG
//! and `session_memory_injections` provenance log.
//!
//! Each episodic commit is content-addressed by:
//! `commit_hash = SHA256("{id}|{version}|{content}|{ts}")` (lowercase hex).
//! Mutations never overwrite prior versions — updates and reverts append a new
//! immutable commit pointing `parent_hash` at the previous head.

use std::collections::{BTreeMap, HashMap};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::learning::policy::ensure_hanzo_gitignore;
use crate::learning::redact::{detect_policy_mutation, reject_if_secret, LearningError};

/// Relative path to the episodic `.mem` commit DAG log inside a project.
pub const EPISODIC_MEM_REL: &str = ".hanzo/memory/episodic.mem";
/// Relative path to the session injection provenance log inside a project.
pub const SESSION_INJECTIONS_REL: &str = ".hanzo/memory/session_memory_injections.jsonl";

/// One immutable, content-addressed episodic commit in the `.mem` DAG.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpisodicCommit {
    pub id: String,
    pub version: u64,
    pub content: String,
    pub ts: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_hash: Option<String>,
    pub commit_hash: String,
    pub scope: String,
    pub provenance: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reverted_from: Option<String>,
}

impl EpisodicCommit {
    /// Compute the normative content-addressed hash: `SHA256(id|version|content|ts)`.
    pub fn compute_hash(id: &str, version: u64, content: &str, ts: &str) -> String {
        let mut hasher = Sha256::new();
        hasher.update(id.as_bytes());
        hasher.update(b"|");
        hasher.update(version.to_string().as_bytes());
        hasher.update(b"|");
        hasher.update(content.as_bytes());
        hasher.update(b"|");
        hasher.update(ts.as_bytes());
        hex_lower(&hasher.finalize())
    }

    /// SHA-256 of the UTF-8 content bytes alone (for recall receipt content binding).
    pub fn content_sha256(&self) -> String {
        sha256_str(&self.content)
    }

    /// Verify that `self.commit_hash` matches `SHA256(id|version|content|ts)`.
    pub fn verify_hash(&self) -> Result<()> {
        let expected = Self::compute_hash(&self.id, self.version, &self.content, &self.ts);
        if !self.commit_hash.eq_ignore_ascii_case(&expected) {
            bail!(
                "commit hash mismatch for `{}` v{}: stored `{}` != computed `{expected}`",
                self.id,
                self.version,
                self.commit_hash
            );
        }
        Ok(())
    }
}

/// Structured diff between two commits in the episodic `.mem` DAG.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitDiff {
    pub from_hash: String,
    pub to_hash: String,
    pub from_id: String,
    pub to_id: String,
    pub from_version: u64,
    pub to_version: u64,
    pub added_lines: Vec<String>,
    pub removed_lines: Vec<String>,
    pub unchanged_lines: usize,
    pub unified: String,
}

/// One provenance record in `session_memory_injections.jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionMemoryInjection {
    pub injection_id: String,
    pub session_id: String,
    pub turn_index: u64,
    pub ts: String,
    pub tier: u8,
    pub memory_id: String,
    pub commit_hash: String,
    pub content_sha256: String,
    pub rank: usize,
    pub score: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt_id: Option<String>,
}

/// Integrity verification summary for the episodic `.mem` DAG.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DagVerificationReport {
    pub valid: bool,
    pub total_commits: usize,
    pub unique_memories: usize,
    pub errors: Vec<String>,
}

/// Persistent episodic `.mem` commit DAG + `session_memory_injections` store.
#[derive(Debug, Clone)]
pub struct EpisodicDagStore {
    project_root: PathBuf,
    mem_path: PathBuf,
    injections_path: PathBuf,
}

impl EpisodicDagStore {
    /// Open or target the canonical `.hanzo/memory/episodic.mem` store under `project_root`.
    pub fn new(project_root: impl Into<PathBuf>) -> Self {
        let project_root = project_root.into();
        let mem_path = project_root.join(EPISODIC_MEM_REL);
        let injections_path = project_root.join(SESSION_INJECTIONS_REL);
        Self {
            project_root,
            mem_path,
            injections_path,
        }
    }

    /// Construct a store targeting explicit file paths (useful for isolated tests or custom `.mem` files).
    pub fn with_paths(
        project_root: impl Into<PathBuf>,
        mem_path: impl Into<PathBuf>,
        injections_path: impl Into<PathBuf>,
    ) -> Self {
        Self {
            project_root: project_root.into(),
            mem_path: mem_path.into(),
            injections_path: injections_path.into(),
        }
    }

    pub fn mem_path(&self) -> &Path {
        &self.mem_path
    }

    pub fn injections_path(&self) -> &Path {
        &self.injections_path
    }

    /// Append a new immutable commit for `id`.
    ///
    /// Enforces secret rejection, policy-mutation screening for untrusted sources,
    /// deterministic `commit_hash = SHA256(id|version|content|ts)`, and `parent_hash` chaining.
    pub fn commit(
        &self,
        id: Option<&str>,
        content: &str,
        scope: &str,
        provenance: &str,
        tags: Vec<String>,
    ) -> Result<EpisodicCommit> {
        let cleaned = content.trim();
        if cleaned.is_empty() {
            bail!("cannot commit empty episodic memory content");
        }
        reject_if_secret(cleaned)?;
        for tag in &tags {
            reject_if_secret(tag)?;
        }
        let prov_clean = provenance.trim();
        let is_authoritative = matches!(prov_clean, "user_correction" | "explicit_fact");
        if !is_authoritative {
            if let Some(rule) = detect_policy_mutation(cleaned) {
                return Err(LearningError::UntrustedPolicyMutation { rule }.into());
            }
        }

        let existing = self.load_all_commits_unchecked()?;
        let mem_id = match id.map(str::trim).filter(|s| !s.is_empty()) {
            Some(explicit) => {
                validate_memory_id(explicit)?;
                explicit.to_string()
            }
            None => format!("mem_{}", &sha256_str(cleaned)[..12]),
        };

        let head = existing.iter().rev().find(|c| c.id == mem_id);
        let (version, parent_hash) = match head {
            Some(prev) => {
                prev.verify_hash()?;
                (prev.version + 1, Some(prev.commit_hash.clone()))
            }
            None => (1, None),
        };

        let ts = Utc::now().to_rfc3339();
        let commit_hash = EpisodicCommit::compute_hash(&mem_id, version, cleaned, &ts);
        let commit = EpisodicCommit {
            id: mem_id,
            version,
            content: cleaned.to_string(),
            ts,
            parent_hash,
            commit_hash,
            scope: normalize_non_empty(scope, "project"),
            provenance: normalize_non_empty(prov_clean, "explicit_fact"),
            tags,
            reverted_from: None,
        };
        self.append_commit(&commit)?;
        Ok(commit)
    }

    /// Return verified commit history for a specific memory `id`, or the full DAG log when `None`.
    pub fn log(&self, id: Option<&str>) -> Result<Vec<EpisodicCommit>> {
        let all = self.load_all_verified()?;
        Ok(match id.map(str::trim).filter(|s| !s.is_empty()) {
            Some(target) => all.into_iter().filter(|c| c.id == target).collect(),
            None => all,
        })
    }

    /// Return the latest verified commit for each unique memory ID.
    pub fn heads(&self) -> Result<BTreeMap<String, EpisodicCommit>> {
        let all = self.load_all_verified()?;
        let mut heads = BTreeMap::new();
        for c in all {
            heads.insert(c.id.clone(), c);
        }
        Ok(heads)
    }

    /// Checkout the exact immutable commit snapshot addressed by `commit_hash` (full or unique prefix >= 8 hex chars).
    pub fn checkout(&self, commit_hash: &str) -> Result<EpisodicCommit> {
        let needle = commit_hash.trim().to_ascii_lowercase();
        if needle.len() < 8 {
            bail!("commit hash `{commit_hash}` must be at least 8 hex characters");
        }
        let all = self.load_all_verified()?;
        let matches: Vec<EpisodicCommit> = all
            .into_iter()
            .filter(|c| c.commit_hash.to_ascii_lowercase().starts_with(&needle))
            .collect();
        match matches.len() {
            0 => bail!("no episodic commit matching hash `{commit_hash}`"),
            1 => Ok(matches.into_iter().next().unwrap()),
            n => bail!("ambiguous commit hash prefix `{commit_hash}` matched {n} commits"),
        }
    }

    /// Compute a line-level diff between two commits (`from_hash` -> `to_hash`).
    pub fn diff(&self, from_hash: &str, to_hash: &str) -> Result<CommitDiff> {
        let from = self.checkout(from_hash)?;
        let to = self.checkout(to_hash)?;
        Ok(diff_commits(&from, &to))
    }

    /// Immutably revert memory `id` back to the content of `target_commit_hash` by appending a
    /// new commit whose `parent_hash` is the current head and `reverted_from = Some(target_hash)`.
    pub fn revert(&self, id: &str, target_commit_hash: &str) -> Result<EpisodicCommit> {
        let target = self.checkout(target_commit_hash)?;
        if target.id != id.trim() {
            bail!(
                "commit `{}` belongs to memory `{}`, not `{id}`",
                target.commit_hash,
                target.id
            );
        }
        let history = self.log(Some(&target.id))?;
        let head = history
            .last()
            .ok_or_else(|| anyhow!("memory `{}` has no commits", target.id))?;
        let ts = Utc::now().to_rfc3339();
        let version = head.version + 1;
        let commit_hash = EpisodicCommit::compute_hash(&target.id, version, &target.content, &ts);
        let reverted = EpisodicCommit {
            id: target.id.clone(),
            version,
            content: target.content.clone(),
            ts,
            parent_hash: Some(head.commit_hash.clone()),
            commit_hash,
            scope: target.scope.clone(),
            provenance: target.provenance.clone(),
            tags: target.tags.clone(),
            reverted_from: Some(target.commit_hash.clone()),
        };
        self.append_commit(&reverted)?;
        Ok(reverted)
    }

    /// Verify every commit hash, version monotonicity, and `parent_hash` chain link in `.mem`.
    pub fn verify_dag(&self) -> Result<DagVerificationReport> {
        let commits = self.load_all_commits_unchecked()?;
        let mut errors = Vec::new();
        let mut last_by_id: HashMap<String, (u64, String)> = HashMap::new();
        let mut seen_hashes = HashMap::<String, usize>::new();

        for (idx, c) in commits.iter().enumerate() {
            if let Err(e) = c.verify_hash() {
                errors.push(format!("line {}: {e}", idx + 1));
            }
            if let Some(prev_line) = seen_hashes.insert(c.commit_hash.clone(), idx + 1) {
                errors.push(format!(
                    "line {}: duplicate commit_hash `{}` (first seen at line {prev_line})",
                    idx + 1,
                    c.commit_hash
                ));
            }
            match last_by_id.get(&c.id) {
                None => {
                    if c.version != 1 {
                        errors.push(format!(
                            "line {}: initial commit for `{}` has version {} (expected 1)",
                            idx + 1,
                            c.id,
                            c.version
                        ));
                    }
                    if c.parent_hash.is_some() {
                        errors.push(format!(
                            "line {}: initial commit for `{}` must have parent_hash=None",
                            idx + 1,
                            c.id
                        ));
                    }
                }
                Some((prev_ver, prev_hash)) => {
                    if c.version != prev_ver + 1 {
                        errors.push(format!(
                            "line {}: non-monotonic version for `{}`: {} -> {}",
                            idx + 1,
                            c.id,
                            prev_ver,
                            c.version
                        ));
                    }
                    if c.parent_hash.as_deref() != Some(prev_hash.as_str()) {
                        errors.push(format!(
                            "line {}: broken parent_hash chain for `{}` v{}: expected `{prev_hash}`, got `{:?}`",
                            idx + 1,
                            c.id,
                            c.version,
                            c.parent_hash
                        ));
                    }
                }
            }
            last_by_id.insert(c.id.clone(), (c.version, c.commit_hash.clone()));
        }

        Ok(DagVerificationReport {
            valid: errors.is_empty(),
            total_commits: commits.len(),
            unique_memories: last_by_id.len(),
            errors,
        })
    }

    /// Record a memory injection event into `session_memory_injections.jsonl`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_injection(
        &self,
        session_id: &str,
        turn_index: u64,
        tier: u8,
        memory_id: &str,
        commit_hash: &str,
        content_sha256: &str,
        rank: usize,
        score: f64,
        receipt_id: Option<String>,
    ) -> Result<SessionMemoryInjection> {
        if tier > 3 {
            bail!("hierarchical memory tier must be in 0..=3, got {tier}");
        }
        if !score.is_finite() {
            bail!("injection score must be finite");
        }
        let sid = session_id.trim();
        if sid.is_empty() {
            bail!("session_id must not be empty");
        }
        let ts = Utc::now().to_rfc3339();
        let inj_hash = sha256_str(&format!(
            "{sid}|{turn_index}|{tier}|{memory_id}|{commit_hash}|{rank}|{ts}"
        ));
        let record = SessionMemoryInjection {
            injection_id: format!("inj_{}", &inj_hash[..12]),
            session_id: sid.to_string(),
            turn_index,
            ts,
            tier,
            memory_id: memory_id.to_string(),
            commit_hash: commit_hash.to_string(),
            content_sha256: content_sha256.to_string(),
            rank,
            score,
            receipt_id,
        };
        self.append_jsonl(&self.injections_path, &record)?;
        Ok(record)
    }

    /// List recorded session memory injections, optionally filtered by `session_id`.
    pub fn list_injections(&self, session_id: Option<&str>) -> Result<Vec<SessionMemoryInjection>> {
        let all: Vec<SessionMemoryInjection> = read_jsonl(&self.injections_path)?;
        Ok(match session_id.map(str::trim).filter(|s| !s.is_empty()) {
            Some(target) => all.into_iter().filter(|r| r.session_id == target).collect(),
            None => all,
        })
    }

    fn load_all_commits_unchecked(&self) -> Result<Vec<EpisodicCommit>> {
        read_jsonl(&self.mem_path)
    }

    fn load_all_verified(&self) -> Result<Vec<EpisodicCommit>> {
        let report = self.verify_dag()?;
        if !report.valid {
            bail!(
                "episodic `.mem` DAG integrity check failed:\n  {}",
                report.errors.join("\n  ")
            );
        }
        self.load_all_commits_unchecked()
    }

    fn append_commit(&self, commit: &EpisodicCommit) -> Result<()> {
        let _ = ensure_hanzo_gitignore(&self.project_root);
        self.append_jsonl(&self.mem_path, commit)
    }

    fn append_jsonl<T: Serialize>(&self, path: &Path, record: &T) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
        }
        let line = serde_json::to_string(record).context("serializing JSONL record")?;
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .with_context(|| format!("opening {}", path.display()))?;
        writeln!(f, "{line}").with_context(|| format!("writing {}", path.display()))?;
        Ok(())
    }
}

fn diff_commits(from: &EpisodicCommit, to: &EpisodicCommit) -> CommitDiff {
    let a: Vec<&str> = from.content.lines().collect();
    let b: Vec<&str> = to.content.lines().collect();
    // Classic LCS DP over lines for clean deterministic unified diffs.
    let (m, n) = (a.len(), b.len());
    let mut dp = vec![vec![0usize; n + 1]; m + 1];
    for i in (0..m).rev() {
        for j in (0..n).rev() {
            dp[i][j] = if a[i] == b[j] {
                dp[i + 1][j + 1] + 1
            } else {
                dp[i + 1][j].max(dp[i][j + 1])
            };
        }
    }

    let mut added_lines = Vec::new();
    let mut removed_lines = Vec::new();
    let mut unchanged_lines = 0usize;
    let mut unified = format!(
        "--- {}@{} ({})\n+++ {}@{} ({})\n",
        from.id,
        from.version,
        &from.commit_hash[..12.min(from.commit_hash.len())],
        to.id,
        to.version,
        &to.commit_hash[..12.min(to.commit_hash.len())]
    );

    let (mut i, mut j) = (0usize, 0usize);
    while i < m && j < n {
        if a[i] == b[j] {
            unchanged_lines += 1;
            unified.push_str(&format!(" {}\n", a[i]));
            i += 1;
            j += 1;
        } else if dp[i + 1][j] >= dp[i][j + 1] {
            removed_lines.push(a[i].to_string());
            unified.push_str(&format!("-{}\n", a[i]));
            i += 1;
        } else {
            added_lines.push(b[j].to_string());
            unified.push_str(&format!("+{}\n", b[j]));
            j += 1;
        }
    }
    while i < m {
        removed_lines.push(a[i].to_string());
        unified.push_str(&format!("-{}\n", a[i]));
        i += 1;
    }
    while j < n {
        added_lines.push(b[j].to_string());
        unified.push_str(&format!("+{}\n", b[j]));
        j += 1;
    }

    CommitDiff {
        from_hash: from.commit_hash.clone(),
        to_hash: to.commit_hash.clone(),
        from_id: from.id.clone(),
        to_id: to.id.clone(),
        from_version: from.version,
        to_version: to.version,
        added_lines,
        removed_lines,
        unchanged_lines,
        unified,
    }
}

fn validate_memory_id(id: &str) -> Result<()> {
    if id.is_empty() || id.len() > 128 {
        bail!("memory id `{id}` must be 1..=128 characters");
    }
    if !id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':'))
    {
        bail!("memory id `{id}` contains invalid characters");
    }
    Ok(())
}

fn normalize_non_empty(raw: &str, fallback: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed.to_string()
    }
}

fn read_jsonl<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<Vec<T>> {
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut out = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed: T = serde_json::from_str(trimmed)
            .with_context(|| format!("parsing {}:{}", path.display(), idx + 1))?;
        out.push(parsed);
    }
    Ok(out)
}

pub(crate) fn sha256_str(s: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(s.as_bytes());
    hex_lower(&hasher.finalize())
}

pub(crate) fn hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}
