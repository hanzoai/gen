//! Verified working memory (`.hanzo/memory/facts.jsonl`), experience capture
//! (`.hanzo/memory/experiences.jsonl`), provenance weighting, and session event observer.

use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::event::Kind;

use super::policy::{ensure_hanzo_gitignore, LearningPolicy, WeightScope};
use super::redact::{
    contains_secret, detect_policy_mutation, redact_secrets, reject_if_secret, LearningError,
};

/// Relative directory holding exact working-memory and experience logs.
pub const MEMORY_DIR_REL: &str = ".hanzo/memory";
/// Verified exact facts available on the next turn.
pub const FACTS_FILE: &str = "facts.jsonl";
/// Verified experience events captured from sessions.
pub const EXPERIENCES_FILE: &str = "experiences.jsonl";

/// Provenance tag attached to every learning signal.
///
/// Verified signals (`UserCorrection`, `PassingTest`, `ExplicitFact`, `VerifiedDiff`,
/// `FailedApproach`) strictly outrank unverified assertions (`AgentAssertion`) and
/// untrusted tool output (`ToolOutput`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SignalProvenance {
    UserCorrection,
    PassingTest,
    ExplicitFact,
    VerifiedDiff,
    FailedApproach,
    AgentAssertion,
    ToolOutput,
}

impl SignalProvenance {
    /// Trust & ranking weight in `[0.0, 1.0]`. Verified signals are strictly higher
    /// than unverified assertions and untrusted tool outputs.
    pub const fn weight(self) -> f64 {
        match self {
            SignalProvenance::UserCorrection => 1.00,
            SignalProvenance::PassingTest => 0.95,
            SignalProvenance::ExplicitFact => 0.90,
            SignalProvenance::VerifiedDiff => 0.85,
            SignalProvenance::FailedApproach => 0.60,
            SignalProvenance::AgentAssertion => 0.35,
            SignalProvenance::ToolOutput => 0.15,
        }
    }

    /// Whether this provenance counts as verified evidence for working-memory recall
    /// and weight compilation.
    pub const fn is_verified(self) -> bool {
        matches!(
            self,
            SignalProvenance::UserCorrection
                | SignalProvenance::PassingTest
                | SignalProvenance::ExplicitFact
                | SignalProvenance::VerifiedDiff
                | SignalProvenance::FailedApproach
        )
    }

    /// Whether this provenance may be promoted directly into `facts.jsonl` as an
    /// authoritative instruction/fact. Untrusted `ToolOutput` is NEVER authoritative.
    pub const fn is_authoritative(self) -> bool {
        matches!(
            self,
            SignalProvenance::UserCorrection | SignalProvenance::ExplicitFact
        )
    }

    /// Whether this provenance is untrusted and must pass policy-mutation defense.
    pub const fn is_untrusted(self) -> bool {
        matches!(
            self,
            SignalProvenance::ToolOutput | SignalProvenance::AgentAssertion
        )
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            SignalProvenance::UserCorrection => "user_correction",
            SignalProvenance::PassingTest => "passing_test",
            SignalProvenance::ExplicitFact => "explicit_fact",
            SignalProvenance::VerifiedDiff => "verified_diff",
            SignalProvenance::FailedApproach => "failed_approach",
            SignalProvenance::AgentAssertion => "agent_assertion",
            SignalProvenance::ToolOutput => "tool_output",
        }
    }
}

/// One exact retrievable verified working-memory fact in `.hanzo/memory/facts.jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryFact {
    pub id: String,
    pub created_at: String,
    pub scope: WeightScope,
    pub provenance: SignalProvenance,
    pub weight: f64,
    pub verified: bool,
    pub text: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence_ref: Option<String>,
    /// Explicit decision-state training prompts reconstructed from the task BEFORE human
    /// intervention so the compiler never has to split a prose sentence halfway.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub train_prompts: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correction_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejected_decision: Option<String>,
    pub sha256: String,
}

/// One captured session experience in `.hanzo/memory/experiences.jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExperienceEvent {
    pub id: String,
    pub created_at: String,
    pub scope: WeightScope,
    pub provenance: SignalProvenance,
    pub weight: f64,
    pub verified: bool,
    pub summary: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<String>,
    #[serde(default)]
    pub redacted: bool,
    pub sha256: String,
}

/// Store for `.hanzo/memory/facts.jsonl` and `.hanzo/memory/experiences.jsonl`.
#[derive(Debug, Clone)]
pub struct MemoryStore {
    project_root: PathBuf,
}

impl MemoryStore {
    pub fn new(project_root: impl Into<PathBuf>) -> Self {
        Self {
            project_root: project_root.into(),
        }
    }

    pub fn project_root(&self) -> &Path {
        &self.project_root
    }

    pub fn memory_dir(&self) -> PathBuf {
        self.project_root.join(MEMORY_DIR_REL)
    }

    pub fn facts_path(&self) -> PathBuf {
        self.memory_dir().join(FACTS_FILE)
    }

    pub fn experiences_path(&self) -> PathBuf {
        self.memory_dir().join(EXPERIENCES_FILE)
    }

    /// Persist a verified fact into `.hanzo/memory/facts.jsonl`.
    ///
    /// Enforces:
    /// - Untrusted `ToolOutput` and `AgentAssertion` cannot promote directly into `facts.jsonl`.
    /// - Policy-mutation directives from non-authoritative sources are rejected.
    /// - Secrets are strictly rejected when `policy.privacy.exclude_secrets = true`.
    pub fn record_fact(
        &self,
        policy: &LearningPolicy,
        scope: WeightScope,
        provenance: SignalProvenance,
        text: &str,
        tags: Vec<String>,
        evidence_ref: Option<String>,
    ) -> Result<MemoryFact> {
        self.record_fact_with_decision_prompts(
            policy,
            scope,
            provenance,
            text,
            tags,
            evidence_ref,
            Vec::new(),
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_fact_with_decision_prompts(
        &self,
        policy: &LearningPolicy,
        scope: WeightScope,
        provenance: SignalProvenance,
        text: &str,
        tags: Vec<String>,
        evidence_ref: Option<String>,
        train_prompts: Vec<String>,
        correction_id: Option<String>,
        rejected_decision: Option<String>,
    ) -> Result<MemoryFact> {
        policy.ensure_updates_allowed()?;
        let cleaned = text.trim();
        if cleaned.is_empty() {
            bail!("cannot record an empty fact");
        }
        if provenance == SignalProvenance::ToolOutput || !provenance.is_verified() {
            return Err(LearningError::UntrustedFactPromotion {
                provenance: provenance.as_str().to_string(),
            }
            .into());
        }
        if !provenance.is_authoritative() {
            if let Some(rule) = detect_policy_mutation(cleaned) {
                return Err(LearningError::UntrustedPolicyMutation { rule }.into());
            }
        }
        if policy.privacy.exclude_secrets {
            reject_if_secret(cleaned)?;
            for value in tags.iter().chain(&train_prompts).chain(&rejected_decision) {
                reject_if_secret(value)?;
            }
        }

        ensure_hanzo_gitignore(&self.project_root)?;
        std::fs::create_dir_all(self.memory_dir())
            .with_context(|| format!("creating {}", self.memory_dir().display()))?;

        let created_at = Utc::now().to_rfc3339();
        let sha256 = sha256_hex(&format!(
            "fact|{}|{}|{}",
            scope.as_canonical(),
            provenance.as_str(),
            cleaned
        ));
        let id = format!("fact_{}", &sha256[..12]);

        let fact = MemoryFact {
            id,
            created_at,
            scope,
            provenance,
            weight: provenance.weight(),
            verified: provenance.is_verified(),
            text: cleaned.to_string(),
            tags,
            evidence_ref,
            train_prompts,
            correction_id,
            rejected_decision,
            sha256,
        };

        append_jsonl(&self.facts_path(), &fact)?;
        Ok(fact)
    }

    /// Persist a session experience event into `.hanzo/memory/experiences.jsonl`.
    ///
    /// Enforces:
    /// - Untrusted `ToolOutput` and `AgentAssertion` containing policy/auth override
    ///   directives are rejected immediately.
    /// - Secrets are redacted before write and re-verified so no secret can ever reach disk.
    pub fn record_experience(
        &self,
        policy: &LearningPolicy,
        scope: WeightScope,
        provenance: SignalProvenance,
        summary: &str,
        command: Option<&str>,
        files: Vec<String>,
    ) -> Result<ExperienceEvent> {
        policy.ensure_updates_allowed()?;
        let raw_summary = summary.trim();
        if raw_summary.is_empty() {
            bail!("cannot record an empty experience summary");
        }

        if provenance.is_untrusted() {
            if let Some(rule) = detect_policy_mutation(raw_summary) {
                return Err(LearningError::UntrustedPolicyMutation { rule }.into());
            }
            if let Some(cmd) = command {
                if let Some(rule) = detect_policy_mutation(cmd) {
                    return Err(LearningError::UntrustedPolicyMutation { rule }.into());
                }
            }
        }

        let mut redacted = false;
        let final_summary = if policy.privacy.exclude_secrets {
            let (s, matches) = redact_secrets(raw_summary);
            if !matches.is_empty() {
                redacted = true;
            }
            if contains_secret(&s) {
                return Err(LearningError::SecretDetected {
                    kinds: matches.into_iter().map(|m| m.kind.to_string()).collect(),
                }
                .into());
            }
            s
        } else {
            raw_summary.to_string()
        };

        let final_command = match command.map(str::trim).filter(|c| !c.is_empty()) {
            Some(cmd) if policy.privacy.exclude_secrets => {
                let (c, matches) = redact_secrets(cmd);
                if !matches.is_empty() {
                    redacted = true;
                }
                if contains_secret(&c) {
                    return Err(LearningError::SecretDetected {
                        kinds: matches.into_iter().map(|m| m.kind.to_string()).collect(),
                    }
                    .into());
                }
                Some(c)
            }
            Some(cmd) => Some(cmd.to_string()),
            None => None,
        };

        let safe_files: Vec<String> = files
            .into_iter()
            .filter(|f| !policy.privacy.exclude_secrets || !contains_secret(f))
            .collect();

        ensure_hanzo_gitignore(&self.project_root)?;
        std::fs::create_dir_all(self.memory_dir())
            .with_context(|| format!("creating {}", self.memory_dir().display()))?;

        let created_at = Utc::now().to_rfc3339();
        let nonce: u32 = rand::random();
        let sha256 = sha256_hex(&format!(
            "exp|{}|{}|{}|{}|{nonce:08x}",
            scope.as_canonical(),
            provenance.as_str(),
            final_summary,
            final_command.as_deref().unwrap_or("")
        ));
        let id = format!("exp_{}", &sha256[..12]);

        let event = ExperienceEvent {
            id,
            created_at,
            scope,
            provenance,
            weight: provenance.weight(),
            verified: provenance.is_verified(),
            summary: clamp_str(&final_summary, 2048),
            command: final_command.map(|c| clamp_str(&c, 512)),
            files: safe_files,
            redacted,
            sha256,
        };

        append_jsonl(&self.experiences_path(), &event)?;
        Ok(event)
    }

    /// Load facts from `.hanzo/memory/facts.jsonl`, optionally filtered to a single scope.
    pub fn load_facts(&self, scope: Option<&WeightScope>) -> Result<Vec<MemoryFact>> {
        let all: Vec<MemoryFact> = read_jsonl(&self.facts_path())?;
        Ok(match scope {
            Some(target) => all.into_iter().filter(|f| &f.scope == target).collect(),
            None => all,
        })
    }

    /// Load experiences from `.hanzo/memory/experiences.jsonl`, optionally filtered by scope.
    pub fn load_experiences(&self, scope: Option<&WeightScope>) -> Result<Vec<ExperienceEvent>> {
        let all: Vec<ExperienceEvent> = read_jsonl(&self.experiences_path())?;
        Ok(match scope {
            Some(target) => all.into_iter().filter(|e| &e.scope == target).collect(),
            None => all,
        })
    }

    /// Build an immediate next-turn working-memory context block from verified facts and
    /// recent verified lessons (ranked strictly by provenance weight then recency).
    ///
    /// Never includes unverified `ToolOutput` or `AgentAssertion` signals, and never
    /// leaks private `agent/<other>` memories across agent boundaries.
    pub fn recall_working_memory(
        &self,
        agent_role: Option<&str>,
        max_items: usize,
    ) -> Result<Option<String>> {
        self.recall_for_task(agent_role, max_items, None)
    }

    pub(crate) fn recall_for_task(
        &self,
        agent_role: Option<&str>,
        max_items: usize,
        task: Option<&str>,
    ) -> Result<Option<String>> {
        if max_items == 0 {
            return Ok(None);
        }
        let target_agent = match agent_role {
            Some(r) => Some(WeightScope::agent(r)?),
            None => None,
        };

        let (revoked_c, revoked_f, revoked_e) = super::corrections::CorrectionStore::new(
            &self.project_root,
        )
        .revoked_ids()?;

        let mut facts: Vec<MemoryFact> = self
            .load_facts(None)?
            .into_iter()
            .filter(|f| {
                !revoked_f.contains(&f.id)
                    && !f
                        .correction_id
                        .as_ref()
                        .is_some_and(|cid| revoked_c.contains(cid))
                    && f.verified
                    && f.provenance.is_verified()
                    && (f.scope == WeightScope::Project
                        || target_agent.as_ref().is_some_and(|a| &f.scope == a))
            })
            .collect();

        // Deduplicate by (scope, text), keeping the latest entry.
        let mut seen = std::collections::HashSet::new();
        facts.reverse();
        facts.retain(|f| seen.insert((f.scope.as_canonical(), f.text.clone())));
        // Rank only already-authorized evidence. Relevance breaks trust ties,
        // never overriding human corrections. Do not persist the query.
        let query = task.map(|q| {
            recall_terms(&clamp_str(q, 4096))
        }).unwrap_or_default();
        facts.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        if !query.is_empty() {
            // A module name in the source path is a stronger localization
            // signal than the same word in an unrelated signature. Score each
            // file once, without promoting a fact across trust boundaries.
            let mut paths = std::collections::HashMap::<String, usize>::new();
            facts.sort_by_cached_key(|fact| {
                let terms = recall_terms(&fact.text);
                let path_hits = if fact.tags.iter().any(|t| t == "repo_ingest") {
                    fact.evidence_ref.as_deref().and_then(|s| s.rsplit_once(':'))
                        .map(|(path, _)| {
                            if let Some(hits) = paths.get(path) {
                                return *hits;
                            }
                            let hits = recall_terms(path).intersection(&query).count();
                            paths.insert(path.to_owned(), hits);
                            hits
                        }).unwrap_or_default()
                } else {
                    0
                };
                std::cmp::Reverse(terms.intersection(&query).count() + path_hits)
            });
        }
        // Stable sorting preserves relevance within a trust tier. Equal
        // scores retain the newest-first order established above.
        facts.sort_by(|a, b| b.weight.total_cmp(&a.weight));
        facts.truncate(max_items);

        let mut lessons: Vec<ExperienceEvent> = self
            .load_experiences(None)?
            .into_iter()
            .filter(|e| {
                !revoked_e.contains(&e.id)
                    && e.verified
                    && e.provenance == SignalProvenance::FailedApproach
                    && (e.scope == WeightScope::Project
                        || target_agent.as_ref().is_some_and(|a| &e.scope == a))
            })
            .collect();
        lessons.reverse();
        lessons.truncate(max_items.min(5));

        if facts.is_empty() && lessons.is_empty() {
            return Ok(None);
        }

        let mut out = String::from(
            "## Verified Project Working Memory (local `.hanzo/memory/` — highest trust)\n",
        );
        for f in &facts {
            out.push_str(&format!(
                "- [{} | {}] {}\n",
                f.scope.as_canonical(),
                f.provenance.as_str(),
                f.text
            ));
        }
        if !lessons.is_empty() {
            out.push_str("\n### Recent Verified Pitfalls to Avoid\n");
            for l in &lessons {
                out.push_str(&format!(
                    "- [{}] {}\n",
                    l.scope.as_canonical(),
                    l.summary
                ));
            }
        }
        Ok(Some(out))
    }
}

#[derive(Debug, Clone)]
struct PendingToolCall {
    name: String,
    command: Option<String>,
    files: Vec<String>,
}

/// Stateful observer wired into `gen`'s session/event stream when `--learn` (or
/// `[learning] enabled = true`) is active.
///
/// Captures verified experiences (user corrections, passing tests, verified file diffs,
/// failed approaches) into `.hanzo/memory/` while isolating untrusted tool outputs and
/// redacting secrets.
#[derive(Debug, Clone)]
pub struct ExperienceObserver {
    store: MemoryStore,
    policy: LearningPolicy,
    scope: WeightScope,
    pending_tools: HashMap<String, PendingToolCall>,
    captured_facts: usize,
    captured_experiences: usize,
    last_failure: Option<(String, String)>,
    recent_edited_files: Vec<String>,
    user_id: Option<String>,
    last_user_task: Option<String>,
    last_agent_decision: Option<String>,
    revoked_corrections: usize,
    shadow: Option<super::shadow::ShadowObserver>,
}

impl ExperienceObserver {
    pub fn new(project_root: impl Into<PathBuf>, policy: LearningPolicy, scope: WeightScope) -> Self {
        Self {
            store: MemoryStore::new(project_root),
            policy,
            scope,
            pending_tools: HashMap::new(),
            captured_facts: 0,
            captured_experiences: 0,
            last_failure: None,
            recent_edited_files: Vec::new(),
            user_id: None,
            last_user_task: None,
            last_agent_decision: None,
            revoked_corrections: 0,
            shadow: None,
        }
    }

    pub(crate) fn is_shadow(&self) -> bool {
        self.policy.shadow_eval
    }

    pub(super) fn start_shadow(&mut self) -> Result<()> {
        self.shadow = Some(super::shadow::ShadowObserver::begin(self.store.project_root())?);
        Ok(())
    }

    pub fn with_user_id(mut self, user_id: impl Into<String>) -> Self {
        self.user_id = Some(user_id.into());
        self
    }

    pub fn revoked_corrections(&self) -> usize {
        self.revoked_corrections
    }

    pub fn captured_facts(&self) -> usize {
        self.captured_facts
    }

    pub fn captured_experiences(&self) -> usize {
        self.captured_experiences
    }

    pub fn last_failure(&self) -> Option<(&str, &str)> {
        self.last_failure
            .as_ref()
            .map(|(cmd, err)| (cmd.as_str(), err.as_str()))
    }

    pub fn recent_edited_files(&self) -> &[String] {
        &self.recent_edited_files
    }

    /// Observe one normalized `gen` event (`Kind`, JSON payload) and persist verified
    /// experiences / corrections locally.
    pub fn observe_event(&mut self, kind: Kind, payload: &Value) {
        if self.policy.shadow_eval {
            if let Some(shadow) = &mut self.shadow {
                shadow.observe(self.store.project_root(), kind, payload);
            }
            return;
        }
        match kind {
            Kind::Message => self.observe_message(payload),
            Kind::ToolCall => self.observe_tool_call(payload),
            Kind::Log => self.observe_log(payload),
            Kind::Spawn | Kind::Status | Kind::Control => {}
        }
    }

    /// Observe a standalone human prompt / correction / revocation directly.
    pub fn observe_user_text(&mut self, text: &str) {
        if self.policy.shadow_eval {
            if let Some(shadow) = &mut self.shadow {
                shadow.human(self.store.project_root(), text);
            }
            return;
        }
        let (facts, exps, revks) = super::correction_store::process_human_turn(
            &self.store,
            &self.policy,
            &self.scope,
            self.user_id.as_deref(),
            &mut self.last_user_task,
            self.last_agent_decision.as_deref(),
            text,
        );
        self.captured_facts += facts;
        self.captured_experiences += exps;
        self.revoked_corrections += revks;
    }

    fn observe_message(&mut self, payload: &Value) {
        let role = payload.get("role").and_then(Value::as_str).unwrap_or("");
        let text = payload.get("text").and_then(Value::as_str).unwrap_or("");
        if role == "user" && !text.trim().is_empty() {
            self.observe_user_text(text);
        } else if role == "assistant" && !text.trim().is_empty() {
            self.last_agent_decision = Some(clamp_str(text.trim(), 300));
        }
    }

    fn observe_tool_call(&mut self, payload: &Value) {
        let name = payload
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("tool")
            .to_string();
        let id = payload
            .get("id")
            .and_then(Value::as_str)
            .map(String::from)
            .unwrap_or_else(|| format!("anon_{}", self.pending_tools.len()));
        let input = payload.get("input");
        let command = input
            .and_then(|v| v.get("command").or_else(|| v.get("cmd")))
            .and_then(Value::as_str)
            .map(String::from);
        let mut files = Vec::new();
        if let Some(v) = input {
            for key in ["file_path", "path", "target_file", "filename"] {
                if let Some(p) = v.get(key).and_then(Value::as_str) {
                    if !p.trim().is_empty() {
                        files.push(p.trim().to_string());
                    }
                }
            }
        }
        let decision_summary = match (&command, files.is_empty()) {
            (Some(c), _) => format!("{name}({})", clamp_str(c, 160)),
            (None, false) => format!("{name}({})", files.join(", ")),
            (None, true) => name.clone(),
        };
        self.last_agent_decision = Some(decision_summary);
        self.pending_tools.insert(
            id,
            PendingToolCall {
                name,
                command,
                files,
            },
        );
    }

    fn observe_log(&mut self, payload: &Value) {
        if payload.get("type").and_then(Value::as_str) != Some("tool-result") {
            return;
        }
        let output = payload
            .get("output")
            .and_then(Value::as_str)
            .unwrap_or("");
        let call = payload
            .get("toolUseId")
            .and_then(Value::as_str)
            .and_then(|id| self.pending_tools.remove(id));

        // Consume the call even if the result is malformed. An unknown status
        // cannot establish a verified edit or a passing test.
        let Some(is_error) = payload.get("isError").and_then(Value::as_bool) else {
            return;
        };

        // Guard untrusted tool output against policy mutations regardless of exit status.
        if detect_policy_mutation(output).is_some() {
            return;
        }

        let Some(call) = call else {
            return;
        };
        if call
            .command
            .as_deref()
            .and_then(detect_policy_mutation)
            .is_some()
        {
            return;
        }

        if is_error {
            let err_line = extract_concise_error_line(output).unwrap_or("non-zero exit");
            let summary = format!("Tool `{}` failed: {err_line}", call.name);
            if self
                .store
                .record_experience(
                    &self.policy,
                    self.scope.clone(),
                    SignalProvenance::FailedApproach,
                    &summary,
                    call.command.as_deref(),
                    call.files,
                )
                .is_ok()
            {
                self.captured_experiences += 1;
            }
            if let Some(cmd) = call.command.as_deref() {
                if is_test_or_build_command(cmd) {
                    self.recent_edited_files.clear();
                    let tainted_secret = self.policy.privacy.exclude_secrets
                        && (contains_secret(cmd) || contains_secret(output));
                    if tainted_secret {
                        self.last_failure = None;
                    } else {
                        self.last_failure = Some((
                            cmd.trim().to_owned(),
                            clamp_str(err_line, 200),
                        ));
                    }
                }
            }
            return;
        }

        if let Some(cmd) = call.command.as_deref() {
            if is_test_or_build_command(cmd) {
                let mut exp_id = None;
                let has_pending_resolution =
                    self.last_failure.is_some() && !self.recent_edited_files.is_empty();
                if is_test_command(cmd) || has_pending_resolution {
                    let summary = format!(
                        "Passing test `{}`: {}",
                        clamp_str(cmd, 160),
                        first_non_empty_line(output).unwrap_or("passed")
                    );
                    if let Ok(exp) = self.store.record_experience(
                        &self.policy,
                        self.scope.clone(),
                        SignalProvenance::PassingTest,
                        &summary,
                        Some(cmd),
                        call.files,
                    ) {
                        self.captured_experiences += 1;
                        exp_id = Some(exp.id);
                    }
                }
                self.maybe_record_swe_resolution(cmd, output, exp_id);
                return;
            }
        }

        if is_edit_tool(&call.name) && !call.files.is_empty() {
            let summary = format!("Verified edit via `{}` on {}", call.name, call.files.join(", "));
            if self
                .store
                .record_experience(
                    &self.policy,
                    self.scope.clone(),
                    SignalProvenance::VerifiedDiff,
                    &summary,
                    call.command.as_deref(),
                    call.files.clone(),
                )
                .is_ok()
            {
                self.captured_experiences += 1;
            }
            if self.last_failure.is_some() {
                for file in call.files {
                    if self.recent_edited_files.len() >= 8 {
                        break;
                    }
                    if detect_policy_mutation(&file).is_some()
                        || (self.policy.privacy.exclude_secrets && contains_secret(&file))
                    {
                        continue;
                    }
                    if !self.recent_edited_files.iter().any(|existing| existing == &file) {
                        self.recent_edited_files.push(file);
                    }
                }
            }
        }
    }

    fn maybe_record_swe_resolution(
        &mut self,
        pass_cmd_raw: &str,
        pass_output: &str,
        evidence_ref: Option<String>,
    ) {
        // Compare the full check before truncating it for display. A different
        // passing test provides no evidence about this failure or its edits.
        if !self.last_failure.as_ref().is_some_and(|(cmd, _)| cmd == pass_cmd_raw.trim()) {
            return;
        }
        let Some((failed, fail_err)) = self.last_failure.take() else {
            return;
        };
        let edited = std::mem::take(&mut self.recent_edited_files);
        if edited.is_empty() || evidence_ref.is_none() {
            return;
        }
        let fail_cmd = clamp_str(&failed, 160);
        let pass_cmd = &fail_cmd;
        if self.policy.privacy.exclude_secrets
            && (contains_secret(pass_cmd_raw) || contains_secret(pass_output))
        {
            return;
        }
        let fact = format!(
            "Resolved failure in `{fail_cmd}` (`{fail_err}`) by editing {}; `{pass_cmd}` now passes.",
            edited.join(", ")
        );
        if detect_policy_mutation(&fact).is_some()
            || (self.policy.privacy.exclude_secrets && contains_secret(&fact))
        {
            return;
        }
        if self
            .store
            .record_fact(
                &self.policy,
                self.scope.clone(),
                SignalProvenance::PassingTest,
                &fact,
                vec!["swe-resolution".to_string(), "passing-test".to_string()],
                evidence_ref,
            )
            .is_ok()
        {
            self.captured_facts += 1;
        }
    }
}

// Keep the original identifier for exact matches. Also match natural-language
// references to snake_case, kebab-case and camelCase names in repair records.
// This is for retrieval only, never correction deduplication or authorization.
fn recall_terms(text: &str) -> std::collections::HashSet<String> {
    let mut terms = super::corrections::token_set(text);
    let mut words = String::with_capacity(text.len());
    let mut lower = false;
    for ch in text.chars() {
        if lower && ch.is_ascii_uppercase() {
            words.push(' ');
        }
        lower = ch.is_ascii_lowercase() || ch.is_ascii_digit();
        words.push(if matches!(ch, '_' | '-') { ' ' } else { ch });
    }
    if words != text {
        terms.extend(super::corrections::token_set(&words));
    }
    terms
}

fn is_test_or_build_command(cmd: &str) -> bool {
    if is_test_command(cmd) {
        return true;
    }
    let lower = cmd.to_ascii_lowercase();
    [
        "cargo check",
        "cargo build",
        "cargo clippy",
        "go build",
        "go vet",
        "npm run build",
        "pnpm build",
        "yarn build",
        "bun build",
        "tsc",
        "mypy",
        "cmake --build",
        "make",
        "ninja",
        "bazel build",
        "gradle",
        "mvn",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

fn extract_concise_error_line(output: &str) -> Option<&str> {
    const MARKERS: &[&str] = &[
        "error[",
        "error:",
        "failed",
        "panic",
        "assertion",
        "exception",
        "traceback",
        "syntaxerror",
        "typeerror",
        "valueerror",
        "nameerror",
        "importerror",
        "modulenotfounderror",
        "cannot find",
        "undefined",
    ];
    output
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .find(|line| {
            let lower = line.to_ascii_lowercase();
            MARKERS.iter().any(|m| lower.contains(m))
        })
        .or_else(|| first_non_empty_line(output))
}

fn is_test_command(cmd: &str) -> bool {
    let lower = cmd.to_ascii_lowercase();
    [
        "cargo test",
        "cargo nextest",
        "pytest",
        "npm test",
        "pnpm test",
        "yarn test",
        "bun test",
        "go test",
        "jest",
        "vitest",
        "unittest",
        "rspec",
        "make test",
        "ctest",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

fn is_edit_tool(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "edit"
            | "write"
            | "apply_patch"
            | "applypatch"
            | "str_replace"
            | "str_replace_editor"
            | "write_to_file"
            | "replace_file_content"
            | "multi_replace_file_content"
            | "notebookedit"
    )
}

fn first_non_empty_line(s: &str) -> Option<&str> {
    s.lines().map(str::trim).find(|l| !l.is_empty())
}

fn clamp_str(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}…", &s[..end])
}

pub(crate) fn sha256_hex(input: &str) -> String {
    format!("{:x}", Sha256::digest(input.as_bytes()))
}

fn append_jsonl<T: Serialize>(path: &Path, item: &T) -> Result<()> {
    let line = serde_json::to_string(item).context("serializing JSONL record")?;
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .with_context(|| format!("opening {}", path.display()))?;
    writeln!(f, "{line}").with_context(|| format!("appending {}", path.display()))?;
    f.sync_all()
        .with_context(|| format!("syncing {}", path.display()))?;
    Ok(())
}

fn read_jsonl<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<Vec<T>> {
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading {}", path.display()))?;
    let mut out = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let item: T = serde_json::from_str(trimmed).with_context(|| {
            format!("parsing JSONL line {} in {}", idx + 1, path.display())
        })?;
        out.push(item);
    }
    Ok(out)
}
