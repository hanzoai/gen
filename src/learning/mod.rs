//! Continuous Project-Local Learning for Zen 7 (`.hanzo/project.toml`, `.hanzo/memory/`,
//! and `.hanzo/weights/`).
//!
//! Implemented ONCE in `hanzo-gen` and exposed natively through both `gen` and `hanzoai/cli`.
//!
//! Layout:
//! ```text
//! .hanzo/
//!   .gitignore           # excludes weights/ and memory/ locally without touching tracked files
//!   project.toml         # [learning] policy (fail-closed privacy, Zen 7 default)
//!   memory/
//!     facts.jsonl        # exact retrievable verified working memory (available next turn)
//!     experiences.jsonl  # verified events (passing tests, diffs, corrections, failed approaches)
//!   weights/
//!     manifest.toml      # active revision, lifecycle states, provenance, scope boundaries
//!     current/           # atomic pointer to the active Qualified revision
//!     agents/            # per-agent private skills (architect/, developer/, reviewer/)
//!     versions/<rev>/    # immutable compiled snapshot:
//!       revision.toml
//!       delta.safetensors
//!       project.hmem     # when emitted by real semantic compiler
//!       compiler_receipt.json
//!       eval_receipt.json
//!       checksums.sha256
//! ```

mod answer;
pub mod compiler;
pub mod corpus;
mod corpus_io;
pub mod correction_store;
pub mod corrections;
pub mod distill;
mod distill_cli;
pub mod engine_compile;
pub mod engine_identity;
mod eval;
pub mod eval_receipt_v2;
pub mod format;
pub mod hmem;
mod hmem_ple;
pub mod ingest;
pub mod memory;
pub mod policy;
pub mod preferences;
pub mod redact;
pub mod runtime;
pub mod shadow;
mod signals;
pub mod startup;
pub mod ttt;
mod verify;
pub mod weights;

use std::path::{Path, PathBuf};

use anyhow::Result;

pub use corrections::{
    build_decision_train_prompts, classify_human_feedback, CorrectionLogEntry, CorrectionScope,
    CorrectionStore, CorrectionVerification, FeedbackClassification, FeedbackKind,
    HumanCorrectionRecord, MessageRole, RevocationOutcome, CORRECTIONS_FILE,
};
pub use ingest::{
    extract_repo_facts, format_ingest_report, ingest_repository, ExtractedRepoFact,
    IngestOptions, RepoIngestReport, RepoScanOutput, SourceLanguage, DEFAULT_MAX_FACTS,
    DEFAULT_MAX_FILES,
};
pub use memory::{
    ExperienceEvent, ExperienceObserver, MemoryFact, MemoryStore, SignalProvenance,
    EXPERIENCES_FILE, FACTS_FILE, MEMORY_DIR_REL,
};
pub use policy::{
    compute_project_id, compute_scope_namespace, effective_org_id, ensure_hanzo_gitignore,
    is_hanzo_gitignored, load_project_config, resolve_org_id, sanitize_role, save_project_config,
    AutoPromote, BudgetPolicy, CompilerPolicy, LearningMode, LearningPolicy, MemoryPolicy,
    PrivacyPolicy, ProjectConfig, ScopePolicy, WeightScope, DEFAULT_MAX_WEIGHTS_MB, DEFAULT_MODEL,
    DEFAULT_WEIGHTS_DIR, HANZO_GITIGNORE_REL, ORG_ID_ENV, PROJECT_TOML_REL,
};
pub use redact::{
    contains_secret, detect_policy_mutation, detect_secrets, redact_secrets, reject_if_secret,
    LearningError, SecretMatch, REDACTED,
};
pub use engine_compile::{
    detect_local_private_ai, invoke_engine_in_process_compiler, is_loopback_url,
    project_explicitly_disabled_learning, LOCAL_PRIVATE_AI_URLS,
};
pub use startup::{
    format_live_verification_report, LiveVerificationReport, ReactivateResult,
    StartupLearningHeaders, VerifyLiveOptions,
};
pub use ttt::{EphemeralActivation, TaskNeuralEditSession};
pub use weights::{
    dir_disk_usage, is_synthetic_model_digest, is_valid_sha256_hex, render_checksums_sha256,
    resolve_compiler_binary, resolve_engine_admin_token, resolve_engine_url, sha256_bytes,
    verify_compressed_delta_safetensors, verify_engine_hmem_file, verify_real_identity_digests,
    verify_revision_checksums, ArtifactChecksums, ArtifactKind, ChatCompletionReply,
    CompilationPack, CompileOptions, CompilerEvalHarnessReceipt, CompilerReceipt,
    EngineActivateRequest, EngineDeactivateRequest, EngineHmemHeader, EngineIdentityResponse,
    EngineLearningActivateRequest, EngineLearningActivateResponse, EngineLearningActiveProject,
    EngineLearningDeactivateRequest, EngineLearningDeactivateResponse, EngineLearningIdentity,
    EngineMemoryBankMutationResponse, EngineMemoryBanksStatus, EngineMemoryClient,
    EngineMountedBankSummary, EvalCheck, EvalOptions, EvalOutcome, EvalProbe, EvalReceipt,
    HistoryReport, LearningStatus, LifecycleEvent, PromoteOptions, ReactivateOptions,
    ReactivationResult, ResolvedCompiler, RevisionMetadata, RevisionRecord, RevisionStatus,
    RollbackOptions, RollbackResult, WeightsManager, WeightsManifest, CHECKSUMS_SHA256_FILE,
    COMPILER_BIN_ENV, COMPILER_RECEIPT_FILE, DEFAULT_EVAL_THRESHOLD, DELTA_SAFETENSORS_FILE,
    ENGINE_URL_ENV, EVAL_PROBES_REL, EVAL_RECEIPT_FILE, HMEM_FORMAT_VERSION, HMEM_MAGIC,
    MANIFEST_SCHEMA_VERSION, MANIFEST_TOML_FILE, PROJECT_HMEM_FILE, REVISION_TOML_FILE,
};

/// Active per-session learning handle prepared before launching a backend.
#[derive(Clone)]
pub struct SessionLearning {
    pub project: ProjectLearning,
    pub status: Option<LearningStatus>,
    pub context: Option<String>,
    pub observer: ExperienceObserver,
    /// Confirmed startup Engine reactivation result, if auto-restore succeeded.
    pub startup_restore: Option<ReactivationResult>,
    /// Verified active `delta.safetensors` SHA-256 digest confirmed by Engine on startup;
    /// cleared to `None` fail-closed if Engine is unreachable or identity mismatches.
    pub verified_active_delta_sha256: Option<String>,
    /// Verified active Engine `delta_sku` confirmed on startup; cleared to `None` on failure.
    pub verified_active_delta_sku: Option<String>,
    /// Fail-closed diagnostic recorded if startup Engine auto-restore failed.
    pub startup_restore_error: Option<String>,
}

impl SessionLearning {
    /// Activate project-local learning for a session when `--learn` is passed or
    /// `[learning] enabled = true` is configured in `.hanzo/project.toml`.
    pub fn activate(cwd: &Path, cli_learn: bool, initial_task: Option<&str>) -> Option<Self> {
        let project = if cli_learn {
            ProjectLearning::init(cwd, true)
        } else {
            ProjectLearning::open(cwd)
        };
        let project = match project {
            Ok(pl) if pl.is_active(cli_learn) => pl,
            Ok(_) => return None,
            Err(e) => {
                crate::warn(&format!("project learning initialization skipped: {e}"));
                return None;
            }
        };
        let mut observer = project.observer(WeightScope::Project);
        let (status, context) = if project.policy().shadow_eval {
            if observer.start_shadow().is_err() {
                crate::warn("shadow evaluation skipped because local metrics are unavailable");
                return None;
            }
            (None, None)
        } else {
            let status = project.status(&WeightScope::Project).ok();
            if let Some(task) = initial_task {
                observer.observe_user_text(task);
            }
            // Read after processing withdrawals so the current turn also honors them.
            let context = project.memory().recall_for_task(None, 24, initial_task).ok().flatten();
            (status, context)
        };
        Some(Self {
            project,
            status,
            context,
            observer,
            startup_restore: None,
            verified_active_delta_sha256: None,
            verified_active_delta_sku: None,
            startup_restore_error: None,
        })
    }

    /// Return the active isolated project namespace (sent as legacy Engine `x-org-id` header).
    pub fn namespace(&self) -> String {
        self.status
            .as_ref()
            .map(|s| s.namespace.clone())
            .unwrap_or_else(|| {
                let pid = compute_project_id(self.project.project_root());
                compute_scope_namespace(&pid, &WeightScope::Project)
            })
    }

    /// Return the project identifier sent in Engine's `x-project-id` header.
    pub fn project_id(&self) -> String {
        self.status
            .as_ref()
            .map(|s| s.project_id.clone())
            .unwrap_or_else(|| compute_project_id(self.project.project_root()))
    }

    /// Return the canonical organization identifier sent in Engine's `x-org-id` header.
    pub fn org_id(&self) -> String {
        let resolved = self
            .status
            .as_ref()
            .and_then(|s| s.org_id.as_deref())
            .map(String::from)
            .or_else(|| resolve_org_id(None, self.project.policy()));
        effective_org_id(resolved.as_deref())
    }

    /// Return the active revision's Engine `delta_sku`, if any.
    pub fn active_delta_sku(&self) -> Option<String> {
        self.verified_active_delta_sku
            .clone()
            .or_else(|| self.status.as_ref().and_then(|s| s.active_delta_sku.clone()))
    }

    /// Return the active revision's verified `delta.safetensors` SHA-256 digest, if any.
    pub fn active_delta_sha256(&self) -> Option<String> {
        self.verified_active_delta_sha256.clone().or_else(|| {
            self.status
                .as_ref()
                .and_then(|s| s.active_delta_sha256.clone())
        })
    }

    /// Re-verify and reactivate `current/` on Engine after a fresh Gen or Engine restart,
    /// refreshing `self.status`, `self.startup_restore`, and `self.verified_active_delta_sha256`.
    pub async fn reactivate_current_revision(
        &mut self,
        engine_url: Option<&str>,
        admin_token: Option<String>,
    ) -> Result<ReactivationResult> {
        match self
            .project
            .reactivate_current_revision(ReactivateOptions {
                scope: WeightScope::Project,
                engine_url: engine_url.map(String::from),
                admin_token,
            })
            .await
        {
            Ok(res) => {
                self.status = self.project.status(&WeightScope::Project).ok();
                self.startup_restore_error = None;
                if res.reactivated {
                    self.verified_active_delta_sha256 = res.delta_sha256.clone();
                    self.verified_active_delta_sku = res.delta_sku.clone();
                } else {
                    self.verified_active_delta_sha256 = None;
                    self.verified_active_delta_sku = None;
                }
                self.startup_restore = Some(res.clone());
                Ok(res)
            }
            Err(e) => {
                self.startup_restore = None;
                self.verified_active_delta_sha256 = None;
                self.verified_active_delta_sku = None;
                self.startup_restore_error = Some(format!("{e:#}"));
                Err(e)
            }
        }
    }

    /// Send a scoped inference request (`x-org-id` + `x-project-id`) to Engine and verify that
    /// `x-hanzo-delta-sha256` matches the active `CompressedDeltaBundle` digest when one is active.
    pub async fn infer_verified(
        &self,
        engine_url: &str,
        admin_token: Option<String>,
        prompt: &str,
    ) -> Result<ChatCompletionReply> {
        let client = EngineMemoryClient::new(engine_url, admin_token, self.project.policy())?;
        let headers = self.startup_headers();
        let reply = client
            .chat_completion_scoped(
                &self.project.policy().model,
                Some(&headers.org_id),
                Some(&headers.project_id),
                prompt,
            )
            .await?;
        let mut resp_headers: Vec<(&str, &str)> = Vec::new();
        if let Some(sha) = reply.delta_sha256.as_deref() {
            resp_headers.push(("x-hanzo-delta-sha256", sha));
        }
        if let Some(sku) = reply.delta_sku.as_deref() {
            resp_headers.push(("x-hanzo-delta-sku", sku));
        }
        self.verify_served_response_headers(resp_headers)?;
        Ok(reply)
    }

    /// Format a one-line banner summary for terminal display.
    pub fn banner_line(&self) -> Option<String> {
        if self.project.policy().shadow_eval {
            return Some("shadow evaluation on · local counts only · learning updates disabled".into());
        }
        let st = self.status.as_ref()?;
        let rev_label = st.active_rev.as_deref().unwrap_or("none");
        let state_label = if self.startup_restore_error.is_some() {
            "restore-failed/baseline"
        } else {
            st.active_status
                .map(|s| s.as_str())
                .unwrap_or(if st.pending_revisions > 0 {
                    "pending"
                } else {
                    "staging"
                })
        };
        let sha_note = self
            .verified_active_delta_sha256
            .as_deref()
            .and_then(|s| s.get(..12))
            .map(|p| format!(" · delta {p}"))
            .unwrap_or_default();
        Some(format!(
            "project learning: on ({} · {} · rev {} [{}]{sha_note} · {} verified facts)",
            st.model, st.mode, rev_label, state_label, st.verified_facts
        ))
    }

    /// Inject `HANZO_PROJECT_LEARNING`, isolated org/project headers, and verified active weights
    /// env vars onto a backend child process.
    pub fn apply_env(&self, cwd: &Path, cmd: &mut tokio::process::Command) {
        if self.project.policy().shadow_eval {
            return;
        }
        let hdrs = self.startup_headers();
        cmd.env("HANZO_PROJECT_LEARNING", "1");
        cmd.env("HANZO_WEIGHTS_NAMESPACE", self.namespace());
        cmd.env("HANZO_PROJECT_ID", &hdrs.project_id);
        cmd.env("HANZO_ORG_ID", &hdrs.org_id);
        if let Ok(wdir) = self.project.policy().resolve_weights_dir(cwd) {
            cmd.env("HANZO_WEIGHTS_DIR", wdir);
        }
        if self.startup_restore_error.is_some() {
            cmd.env_remove("HANZO_ACTIVE_DELTA_SKU")
                .env_remove("HANZO_EXPECTED_DELTA_SHA256")
                .env_remove("HANZO_WEIGHTS_DELTA_SKU")
                .env_remove("HANZO_WEIGHTS_DELTA_SHA256");
            return;
        }
        if let Some(st) = self.status.as_ref() {
            if let Some(active_rev) = st.active_rev.as_deref() {
                cmd.env("HANZO_WEIGHTS_ACTIVE_REV", active_rev);
            }
            if let Some(active_status) = st.active_status {
                cmd.env("HANZO_WEIGHTS_ACTIVE_STATUS", active_status.as_str());
            }
            if let Some(kind) = st.active_artifact_kind {
                cmd.env("HANZO_WEIGHTS_ARTIFACT_KIND", kind.as_str());
            }
        }
        if let Some(sku) = hdrs.active_delta_sku.as_deref() {
            cmd.env("HANZO_ACTIVE_DELTA_SKU", sku);
            cmd.env("HANZO_WEIGHTS_DELTA_SKU", sku);
        }
        if let Some(sha) = hdrs.expected_delta_sha256.as_deref() {
            cmd.env("HANZO_EXPECTED_DELTA_SHA256", sha);
            cmd.env("HANZO_WEIGHTS_DELTA_SHA256", sha);
        }
    }
}

/// High-level facade for project-local continuous learning operations.
#[derive(Debug, Clone)]
pub struct ProjectLearning {
    project_root: PathBuf,
    config: ProjectConfig,
}

impl ProjectLearning {
    /// Open project learning configuration read-only (never mutates files on disk).
    pub fn open(project_root: impl Into<PathBuf>) -> Result<Self> {
        let project_root = project_root.into();
        let config = load_project_config(&project_root)?;
        Ok(Self {
            project_root,
            config,
        })
    }

    /// Initialize `.hanzo/` project-local learning state (`project.toml`, `.hanzo/.gitignore`,
    /// `memory/`, `weights/`). If `.hanzo/project.toml` already exists, preserves user settings
    /// while optionally enabling learning when `enable_if_requested` is `true`.
    pub fn init(project_root: impl Into<PathBuf>, enable_if_requested: bool) -> Result<Self> {
        let project_root = project_root.into();
        let toml_path = project_root.join(PROJECT_TOML_REL);
        let mut config = load_project_config(&project_root)?;
        // A one-session shadow opt-in must never switch persistent learning on.
        if config.learning.shadow_eval {
            return Ok(Self { project_root, config });
        }
        let existed = toml_path.is_file();
        if enable_if_requested && !config.learning.enabled {
            config.learning.enabled = true;
        }
        ensure_hanzo_gitignore(&project_root)?;
        if !existed || enable_if_requested {
            save_project_config(&project_root, &config)?;
        }
        std::fs::create_dir_all(project_root.join(MEMORY_DIR_REL))?;
        std::fs::create_dir_all(config.learning.resolve_weights_dir(&project_root)?)?;
        Ok(Self {
            project_root,
            config,
        })
    }

    /// Override the organization ID (`x-org-id`) bound to this project learning handle.
    pub fn with_org_id(mut self, org_id: impl Into<String>) -> Self {
        let trimmed = org_id.into().trim().to_string();
        self.config.learning.org_id = (!trimmed.is_empty()).then_some(trimmed);
        self
    }

    pub fn project_root(&self) -> &Path {
        &self.project_root
    }

    pub fn config(&self) -> &ProjectConfig {
        &self.config
    }

    pub fn policy(&self) -> &LearningPolicy {
        &self.config.learning
    }

    /// Whether continuous learning should be active for a session (`--learn` or `enabled = true`).
    pub fn is_active(&self, cli_learn_flag: bool) -> bool {
        let policy = self.policy();
        (cli_learn_flag || (policy.enabled && !policy.shadow_eval)) && policy.mode != LearningMode::Off
    }

    pub fn memory(&self) -> MemoryStore {
        MemoryStore::new(&self.project_root)
    }

    pub fn weights(&self) -> WeightsManager {
        WeightsManager::new(&self.project_root, self.config.learning.clone())
    }

    /// Build an [`ExperienceObserver`] bound to this project's policy and target scope.
    pub fn observer(&self, scope: WeightScope) -> ExperienceObserver {
        ExperienceObserver::new(&self.project_root, self.config.learning.clone(), scope)
    }

    /// Retrieve verified immediate working-memory context for next-turn session injection.
    pub fn recall_context(
        &self,
        agent_role: Option<&str>,
        max_items: usize,
    ) -> Result<Option<String>> {
        if self.policy().shadow_eval {
            return Ok(None);
        }
        self.memory().recall_working_memory(agent_role, max_items)
    }

    /// Record an explicit verified fact into `.hanzo/memory/facts.jsonl` (and a linked
    /// `ExplicitFact` experience into `.hanzo/memory/experiences.jsonl`).
    pub fn learn(
        &self,
        fact: &str,
        scope: WeightScope,
        tags: Vec<String>,
    ) -> Result<MemoryFact> {
        let mem = self.memory();
        let saved = mem.record_fact(
            self.policy(),
            scope.clone(),
            SignalProvenance::ExplicitFact,
            fact,
            tags,
            None,
        )?;
        let _ = mem.record_experience(
            self.policy(),
            scope,
            SignalProvenance::ExplicitFact,
            &saved.text,
            None,
            Vec::new(),
        )?;
        Ok(saved)
    }

    pub async fn ingest_repo(&self, opts: IngestOptions) -> Result<RepoIngestReport> {
        ingest::ingest_repository(self, opts).await
    }

    pub async fn compile(&self, opts: CompileOptions) -> Result<RevisionRecord> {
        self.weights().compile(opts).await
    }

    pub async fn eval(&self, opts: EvalOptions) -> Result<EvalReceipt> {
        self.weights().eval(opts).await
    }

    pub async fn eval_with_thresholds(
        &self,
        opts: EvalOptions,
        contention_thresholds: eval_receipt_v2::HostContentionThresholds,
    ) -> Result<EvalReceipt> {
        self.weights()
            .eval_with_thresholds(opts, contention_thresholds)
            .await
    }

    pub async fn promote(&self, opts: PromoteOptions) -> Result<RevisionRecord> {
        self.weights().promote(opts).await
    }

    pub async fn rollback(&self, opts: RollbackOptions) -> Result<RollbackResult> {
        self.weights().rollback(opts).await
    }

    pub async fn reactivate_current_revision(
        &self,
        opts: ReactivateOptions,
    ) -> Result<ReactivationResult> {
        self.weights().reactivate_current_revision(opts).await
    }

    pub fn history(&self, scope: &WeightScope) -> Result<HistoryReport> {
        self.weights().history(scope)
    }

    pub fn status(&self, scope: &WeightScope) -> Result<LearningStatus> {
        self.weights().status(scope)
    }
}

/// Resolve a `(scope, agent)` CLI flag pair into a validated [`WeightScope`].
pub fn resolve_scope(scope: Option<&str>, agent: Option<&str>) -> Result<WeightScope> {
    let resolved = parse_scope(scope, agent)?;
    anyhow::ensure!(
        !matches!(&resolved, WeightScope::Agent(role) if role.starts_with("personal-")),
        "named personal scopes require authenticated user context"
    );
    Ok(resolved)
}

fn parse_scope(scope: Option<&str>, agent: Option<&str>) -> Result<WeightScope> {
    if let Some(role) = agent.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(s) = scope.map(str::trim).filter(|s| !s.is_empty()) {
            if s.eq_ignore_ascii_case("project") {
                anyhow::bail!("--agent `{role}` conflicts with `--scope project`; use `--scope agent` or omit `--scope`");
            }
            if !s.eq_ignore_ascii_case("agent") && s != format!("agent/{role}") {
                anyhow::bail!("conflicting scope flags: `--scope {s}` and `--agent {role}`");
            }
        }
        return WeightScope::agent(role);
    }
    match scope.map(str::trim).filter(|s| !s.is_empty()) {
        None => Ok(WeightScope::Project),
        Some(s) if s.eq_ignore_ascii_case("agent") => {
            anyhow::bail!("`--scope agent` requires `--agent <role>` (e.g. `--agent developer`)")
        }
        Some(s) => WeightScope::parse(s),
    }
}

/// Render human-readable status summary for `gen weights status` / `hanzo weights status`.
pub fn format_status(status: &LearningStatus) -> String {
    let active = status.active_rev.as_deref().unwrap_or("none");
    let state_badge = match (status.active_status, status.active_eval_outcome) {
        (Some(st), Some(ev)) => format!("status={}, eval={}", st.as_str(), ev.as_str()),
        (Some(st), None) => format!("status={}, eval=unverified", st.as_str()),
        (None, _) => "none".to_string(),
    };
    let engine_mvcc = status
        .engine_mvcc_rev
        .map(|r| format!("mvcc_rev={r}"))
        .unwrap_or_else(|| "not mounted".to_string());
    let mb_used = status.disk_bytes as f64 / (1024.0 * 1024.0);
    let mb_limit = status.max_weights_bytes as f64 / (1024.0 * 1024.0);
    let agents = if status.agent_scopes.is_empty() {
        "none".to_string()
    } else {
        status.agent_scopes.join(", ")
    };
    format!(
        "Project Learning ({})\n\
         \x20 project_id:     {} (namespace: {})\n\
         \x20 enabled:        {} (mode: {}, model: {})\n\
         \x20 scope:          {}\n\
         \x20 weights_dir:    {} (gitignored: {})\n\
         \x20 active_rev:     {} [{}] (engine: {})\n\
         \x20 revisions:      {} total ({} pending, {} compiled, {} qualified/promoted)\n\
         \x20 memory:         {} verified facts, {} verified experiences\n\
         \x20 agent_scopes:   {}\n\
         \x20 budget:         {:.2} MiB / {:.0} MiB\n\
         \x20 gates:          require_eval={}, auto_compile={}, auto_promote={}\n\
         \x20 privacy:        upload_weights={}, upload_experiences={}, exclude_secrets={}",
        status.project_root,
        status.project_id,
        status.namespace,
        status.enabled,
        status.mode,
        status.model,
        status.scope,
        status.weights_dir,
        status.gitignored,
        active,
        state_badge,
        engine_mvcc,
        status.total_revisions,
        status.pending_revisions,
        status.compiled_revisions,
        status.promoted_revisions,
        status.verified_facts,
        status.verified_experiences,
        agents,
        mb_used,
        mb_limit,
        status.require_eval,
        status.auto_compile,
        status.auto_promote,
        status.upload_weights,
        status.upload_experiences,
        status.exclude_secrets,
    )
}

/// Render human-readable eval receipt.
pub fn format_eval_receipt(receipt: &EvalReceipt) -> String {
    let mut lines = vec![format!(
        "Eval {} [outcome={}] — {} (receipt: {})",
        receipt.rev,
        receipt.outcome,
        receipt.summary,
        &receipt.receipt_sha256[..12]
    )];
    for check in &receipt.checks {
        let mark = if check.passed { "PASS" } else { "FAIL" };
        lines.push(format!(
            "  [{mark}] {:<24} ({:.2}) {}",
            check.name, check.score, check.detail
        ));
    }
    lines.join("\n")
}

/// Render human-readable revision history.
pub fn format_history(report: &HistoryReport) -> String {
    if report.revisions.is_empty() {
        return format!("No weight revisions found for scope `{}`.", report.scope);
    }
    let mut lines = vec![format!(
        "Weight Revisions (scope: {}, active: {})",
        report.scope,
        report.active_rev.as_deref().unwrap_or("none")
    )];
    for rev in report.revisions.iter().rev() {
        let active_marker = if report.active_rev.as_deref() == Some(rev.rev.as_str()) {
            "* "
        } else {
            "  "
        };
        let eval_badge = match &rev.eval_receipt {
            Some(r) => match r.outcome {
                EvalOutcome::Passed => format!("eval:PASS({:.2})", r.score),
                EvalOutcome::Failed => format!("eval:FAIL({:.2})", r.score),
                EvalOutcome::Pending => "eval:PENDING".to_string(),
                EvalOutcome::InvalidMeasurement => format!("eval:INVALID({:.2})", r.score),
            },
            None => "eval:none".to_string(),
        };
        let reason_suffix = rev
            .pending_reason
            .as_deref()
            .map(|r| format!("  reason={r}"))
            .unwrap_or_default();
        lines.push(format!(
            "{active_marker}{}  status={}  model={}  {}  facts={} exp={}  git={}  ({}){reason_suffix}",
            rev.rev,
            rev.status,
            rev.model,
            eval_badge,
            rev.fact_count,
            rev.experience_count,
            &rev.git_rev[..rev.git_rev.len().min(8)],
            rev.created_at
        ));
    }
    lines.join("\n")
}

/// Subcommand CLI surface shared by `gen weights ...` and `hanzo weights ...`.
pub mod cli;
mod evidence;

#[cfg(test)]
mod corrections_tests;
#[cfg(test)]
mod tests;
