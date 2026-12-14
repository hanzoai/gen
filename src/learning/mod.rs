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
//!     manifest.toml      # active revision, history, provenance, scope boundaries
//!     current/           # atomic pointer to the active verified revision
//!       project.hmem
//!       knowledge.safetensors
//!       skills.safetensors
//!     agents/            # per-agent private skills (architect/, developer/, reviewer/)
//!     versions/          # immutable versioned snapshots for instant byte-exact rollback
//! ```

pub mod format;
pub mod memory;
pub mod policy;
pub mod redact;
pub mod weights;

use std::path::{Path, PathBuf};

use anyhow::Result;

pub use memory::{
    ExperienceEvent, ExperienceObserver, MemoryFact, MemoryStore, SignalProvenance,
    EXPERIENCES_FILE, FACTS_FILE, MEMORY_DIR_REL,
};
pub use policy::{
    compute_project_id, ensure_hanzo_gitignore, is_hanzo_gitignored, load_project_config,
    sanitize_role, save_project_config, AutoPromote, BudgetPolicy, LearningMode, LearningPolicy,
    MemoryPolicy, PrivacyPolicy, ProjectConfig, ScopePolicy, WeightScope, DEFAULT_MAX_WEIGHTS_MB,
    DEFAULT_MODEL, DEFAULT_WEIGHTS_DIR, HANZO_GITIGNORE_REL, PROJECT_TOML_REL,
};
pub use redact::{
    contains_secret, detect_policy_mutation, detect_secrets, redact_secrets, reject_if_secret,
    LearningError, SecretMatch, REDACTED,
};
pub use weights::{
    dir_disk_usage, encode_safetensors, verify_revision_checksums, verify_safetensors,
    ArtifactChecksums, CompileOptions, EvalCheck, EvalReceipt, HistoryReport, LearningStatus,
    LifecycleEvent, RevisionRecord, WeightsManager, WeightsManifest, DEFAULT_EVAL_THRESHOLD,
    HMEM_MAGIC, KNOWLEDGE_SAFETENSORS_FILE, MANIFEST_TOML_FILE, PROJECT_HMEM_FILE,
    REVISION_TOML_FILE, SKILLS_SAFETENSORS_FILE,
};

/// Active per-session learning handle prepared before launching a backend.
pub struct SessionLearning {
    pub project: ProjectLearning,
    pub status: Option<LearningStatus>,
    pub context: Option<String>,
    pub observer: ExperienceObserver,
}

impl SessionLearning {
    /// Activate project-local learning for a session when `--learn` is passed or
    /// `[learning] enabled = true` is configured in `.hanzo/project.toml`.
    pub fn activate(cwd: &Path, cli_learn: bool, initial_task: Option<&str>) -> Option<Self> {
        let project = if cli_learn {
            match ProjectLearning::init(cwd, true) {
                Ok(pl) => pl,
                Err(e) => {
                    crate::warn(&format!("project learning initialization skipped: {e}"));
                    return None;
                }
            }
        } else {
            match ProjectLearning::open(cwd) {
                Ok(pl) if pl.is_active(false) => pl,
                _ => return None,
            }
        };
        let status = project.status(&WeightScope::Project).ok();
        let context = project.recall_context(None, 24).ok().flatten();
        let mut observer = project.observer(WeightScope::Project);
        if let Some(task) = initial_task {
            observer.observe_user_text(task);
        }
        Some(Self {
            project,
            status,
            context,
            observer,
        })
    }

    /// Format a one-line banner summary for terminal display.
    pub fn banner_line(&self) -> Option<String> {
        let st = self.status.as_ref()?;
        let rev_label = st.active_rev.as_deref().unwrap_or("staging");
        Some(format!(
            "project learning: on ({} · {} · rev {} · {} verified facts)",
            st.model, st.mode, rev_label, st.verified_facts
        ))
    }

    /// Inject `HANZO_PROJECT_LEARNING` and active weights directory env vars onto a backend child.
    pub fn apply_env(&self, cwd: &Path, cmd: &mut tokio::process::Command) {
        cmd.env("HANZO_PROJECT_LEARNING", "1");
        if let Ok(wdir) = self.project.policy().resolve_weights_dir(cwd) {
            cmd.env("HANZO_WEIGHTS_DIR", wdir);
        }
        if let Some(active_rev) = self.status.as_ref().and_then(|s| s.active_rev.as_deref()) {
            cmd.env("HANZO_WEIGHTS_ACTIVE_REV", active_rev);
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
        (cli_learn_flag || self.config.learning.enabled)
            && self.config.learning.mode != LearningMode::Off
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

    pub async fn compile(&self, opts: CompileOptions) -> Result<RevisionRecord> {
        self.weights().compile(opts).await
    }

    pub fn eval(&self, rev: Option<&str>, scope: &WeightScope) -> Result<EvalReceipt> {
        self.weights().eval(rev, scope)
    }

    pub fn promote(
        &self,
        rev: Option<&str>,
        scope: &WeightScope,
        force: bool,
    ) -> Result<RevisionRecord> {
        self.weights().promote(rev, scope, force)
    }

    pub fn rollback(&self, rev: Option<&str>, scope: &WeightScope) -> Result<RevisionRecord> {
        self.weights().rollback(rev, scope)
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
    let eval_state = match status.active_eval_passed {
        Some(true) => "verified (PASS)",
        Some(false) => "FAILED",
        None if status.active_rev.is_some() => "unverified",
        None => "n/a",
    };
    let mb_used = status.disk_bytes as f64 / (1024.0 * 1024.0);
    let mb_limit = status.max_weights_bytes as f64 / (1024.0 * 1024.0);
    let agents = if status.agent_scopes.is_empty() {
        "none".to_string()
    } else {
        status.agent_scopes.join(", ")
    };
    format!(
        "Project Learning ({})\n\
         \x20 project_id:     {}\n\
         \x20 enabled:        {} (mode: {}, model: {})\n\
         \x20 scope:          {}\n\
         \x20 weights_dir:    {} (gitignored: {})\n\
         \x20 active_rev:     {} [{}]\n\
         \x20 revisions:      {} total ({} pending)\n\
         \x20 memory:         {} verified facts, {} verified experiences\n\
         \x20 agent_scopes:   {}\n\
         \x20 budget:         {:.2} MiB / {:.0} MiB\n\
         \x20 gates:          require_eval={}, auto_compile={}, auto_promote={}\n\
         \x20 privacy:        upload_weights={}, upload_experiences={}, exclude_secrets={}",
        status.project_root,
        status.project_id,
        status.enabled,
        status.mode,
        status.model,
        status.scope,
        status.weights_dir,
        status.gitignored,
        active,
        eval_state,
        status.total_revisions,
        status.pending_revisions,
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
        "Eval {} — {} (receipt: {})",
        receipt.rev,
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
        return format!("No compiled weight revisions found for scope `{}`.", report.scope);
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
            Some(r) if r.passed => format!("eval:PASS({:.2})", r.score),
            Some(r) => format!("eval:FAIL({:.2})", r.score),
            None => "eval:pending".to_string(),
        };
        lines.push(format!(
            "{active_marker}{}  model={}  {}  facts={} exp={}  git={}  ({})",
            rev.rev,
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

/// Subcommand CLI surface shared by `gen weights ...` (and reusable by `hanzo weights ...`).
pub mod cli {
    use std::path::Path;

    use anyhow::Result;
    use clap::{Parser, Subcommand};

    use super::*;

    #[derive(Parser, Debug)]
    #[command(
        name = "weights",
        about = "Manage continuous project-local Zen 7 weights (`.hanzo/weights/` & `.hanzo/memory/`)"
    )]
    pub struct WeightsCli {
        #[command(subcommand)]
        pub command: WeightsSubcommand,
    }

    #[derive(Subcommand, Debug, Clone)]
    pub enum WeightsSubcommand {
        /// Show project learning policy, active Zen 7 weights revision, memory counts, and privacy status
        Status {
            /// Inspect per-agent private weights for this role (e.g. architect, developer, reviewer)
            #[arg(long)]
            agent: Option<String>,
            /// Scope (`project`, `agent`, `agent/<role>`, `domain`, `personal`, `org`)
            #[arg(long)]
            scope: Option<String>,
            /// Emit machine-readable JSON
            #[arg(long)]
            json: bool,
        },
        /// Record a verified project or agent fact into `.hanzo/memory/facts.jsonl` (available next turn)
        Learn {
            /// Verified fact, invariant, or correction to persist
            fact: String,
            /// Target agent role for private agent memory (e.g. developer, reviewer)
            #[arg(long)]
            agent: Option<String>,
            /// Scope (`project` or `agent`)
            #[arg(long)]
            scope: Option<String>,
            /// Emit machine-readable JSON
            #[arg(long)]
            json: bool,
        },
        /// Compile verified working memory and experiences into an immutable Zen 7 revision under `.hanzo/weights/versions/`
        Compile {
            /// Local hanzo-engine URL exposing `/v1/memory/banks` (falls back to offline staging if unreachable)
            #[arg(long)]
            engine_url: Option<String>,
            /// Compile per-agent private weights for this role
            #[arg(long)]
            agent: Option<String>,
            /// Scope (`project` or `agent`)
            #[arg(long)]
            scope: Option<String>,
            /// Emit machine-readable JSON
            #[arg(long)]
            json: bool,
        },
        /// Evaluate a compiled weight revision and emit a cryptographic EvalReceipt
        Eval {
            /// Revision ID to evaluate (defaults to latest compiled revision)
            #[arg(long)]
            rev: Option<String>,
            /// Evaluate per-agent private weights for this role
            #[arg(long)]
            agent: Option<String>,
            /// Scope (`project` or `agent`)
            #[arg(long)]
            scope: Option<String>,
            /// Emit machine-readable JSON
            #[arg(long)]
            json: bool,
        },
        /// Atomically promote a verified revision to `.hanzo/weights/current/` (enforces require_eval = true)
        Promote {
            /// Revision ID to promote (defaults to latest compiled revision)
            #[arg(long)]
            rev: Option<String>,
            /// Force promotion when require_eval = false (never bypasses require_eval = true)
            #[arg(long)]
            force: bool,
            /// Promote per-agent private weights for this role
            #[arg(long)]
            agent: Option<String>,
            /// Scope (`project` or `agent`)
            #[arg(long)]
            scope: Option<String>,
            /// Emit machine-readable JSON
            #[arg(long)]
            json: bool,
        },
        /// Show immutable revision history and promotion/rollback audit trail
        History {
            /// Show history for per-agent private weights
            #[arg(long)]
            agent: Option<String>,
            /// Scope (`project` or `agent`)
            #[arg(long)]
            scope: Option<String>,
            /// Emit machine-readable JSON
            #[arg(long)]
            json: bool,
        },
        /// Atomically roll back `.hanzo/weights/current/` to the previous (or specified) verified revision
        Rollback {
            /// Revision ID to restore (defaults to previous promoted revision)
            rev: Option<String>,
            /// Roll back per-agent private weights for this role
            #[arg(long)]
            agent: Option<String>,
            /// Scope (`project` or `agent`)
            #[arg(long)]
            scope: Option<String>,
            /// Emit machine-readable JSON
            #[arg(long)]
            json: bool,
        },
    }

    /// Execute a parsed [`WeightsSubcommand`] against `project_root` and return formatted output.
    pub async fn execute(project_root: &Path, cmd: WeightsSubcommand) -> Result<String> {
        match cmd {
            WeightsSubcommand::Status { agent, scope, json } => {
                let learning = ProjectLearning::open(project_root)?;
                let target_scope = resolve_scope(scope.as_deref(), agent.as_deref())?;
                let st = learning.status(&target_scope)?;
                if json {
                    Ok(serde_json::to_string_pretty(&st)?)
                } else {
                    Ok(format_status(&st))
                }
            }
            WeightsSubcommand::Learn {
                fact,
                agent,
                scope,
                json,
            } => {
                let learning = ProjectLearning::init(project_root, true)?;
                let target_scope = resolve_scope(scope.as_deref(), agent.as_deref())?;
                let saved = learning.learn(&fact, target_scope, Vec::new())?;
                if json {
                    Ok(serde_json::to_string_pretty(&saved)?)
                } else {
                    Ok(format!(
                        "Learned verified fact {} [scope={}]\n  {}\n  available immediately on next turn (.hanzo/memory/facts.jsonl)",
                        saved.id, saved.scope, saved.text
                    ))
                }
            }
            WeightsSubcommand::Compile {
                engine_url,
                agent,
                scope,
                json,
            } => {
                let learning = ProjectLearning::init(project_root, false)?;
                let target_scope = resolve_scope(scope.as_deref(), agent.as_deref())?;
                let rec = learning
                    .compile(CompileOptions {
                        scope: target_scope,
                        engine_url,
                        ..Default::default()
                    })
                    .await?;
                if json {
                    Ok(serde_json::to_string_pretty(&rec)?)
                } else {
                    Ok(format!(
                        "Compiled revision {} [scope={}, model={}, compiler={}]\n  evidence: {} facts, {} experiences\n  hmem_sha256: {}\n  knowledge_sha256: {}\n  skills_sha256: {}\n  next: run `hanzo weights eval --rev {}`",
                        rec.rev,
                        rec.scope,
                        rec.model,
                        rec.compiler,
                        rec.fact_count,
                        rec.experience_count,
                        &rec.artifacts.project_hmem_sha256[..16],
                        &rec.artifacts.knowledge_safetensors_sha256[..16],
                        &rec.artifacts.skills_safetensors_sha256[..16],
                        rec.rev
                    ))
                }
            }
            WeightsSubcommand::Eval {
                rev,
                agent,
                scope,
                json,
            } => {
                let learning = ProjectLearning::open(project_root)?;
                let target_scope = resolve_scope(scope.as_deref(), agent.as_deref())?;
                let receipt = learning.eval(rev.as_deref(), &target_scope)?;
                let rendered = if json {
                    serde_json::to_string_pretty(&receipt)?
                } else {
                    format_eval_receipt(&receipt)
                };
                if !receipt.passed {
                    anyhow::bail!("{rendered}");
                }
                Ok(rendered)
            }
            WeightsSubcommand::Promote {
                rev,
                force,
                agent,
                scope,
                json,
            } => {
                let learning = ProjectLearning::open(project_root)?;
                let target_scope = resolve_scope(scope.as_deref(), agent.as_deref())?;
                let rec = learning.promote(rev.as_deref(), &target_scope, force)?;
                if json {
                    Ok(serde_json::to_string_pretty(&rec)?)
                } else {
                    Ok(format!(
                        "Promoted revision {} [scope={}, model={}] -> .hanzo/weights/current/",
                        rec.rev, rec.scope, rec.model
                    ))
                }
            }
            WeightsSubcommand::History { agent, scope, json } => {
                let learning = ProjectLearning::open(project_root)?;
                let target_scope = resolve_scope(scope.as_deref(), agent.as_deref())?;
                let hist = learning.history(&target_scope)?;
                if json {
                    Ok(serde_json::to_string_pretty(&hist)?)
                } else {
                    Ok(format_history(&hist))
                }
            }
            WeightsSubcommand::Rollback {
                rev,
                agent,
                scope,
                json,
            } => {
                let learning = ProjectLearning::open(project_root)?;
                let target_scope = resolve_scope(scope.as_deref(), agent.as_deref())?;
                let rec = learning.rollback(rev.as_deref(), &target_scope)?;
                if json {
                    Ok(serde_json::to_string_pretty(&rec)?)
                } else {
                    Ok(format!(
                        "Rolled back scope `{}` to revision {} (byte-exact checksums verified)",
                        rec.scope, rec.rev
                    ))
                }
            }
        }
    }

    /// Run `gen weights ...` directly from raw argv slice (after `weights`).
    pub async fn run_argv(args: &[String], cwd: &Path) -> Result<()> {
        let argv = std::iter::once("weights".to_string()).chain(args.iter().cloned());
        let parsed = WeightsCli::try_parse_from(argv)?;
        let out = execute(cwd, parsed.command).await?;
        println!("{out}");
        Ok(())
    }
}

#[cfg(test)]
mod tests;
