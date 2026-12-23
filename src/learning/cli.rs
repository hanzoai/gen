use std::path::Path;

use anyhow::{Context, Result};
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
    /// List active local human corrections by ID, or show consented shadow aggregates
    Corrections {
        /// Choose the project or local personal scope (defaults to project)
        #[arg(long, value_parser = ["project", "personal"], conflicts_with = "shadow")]
        scope: Option<String>,
        /// Include redacted corrected decisions, omitting task history and rejected decisions
        #[arg(long, conflicts_with = "shadow")]
        show_text: bool,
        /// Show aggregate shadow workflow statistics only (JSON)
        #[arg(long)]
        shadow: bool,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Withdraw one local correction by exact ID and roll back affected active weights.
    Revoke {
        /// Full correction ID from `weights corrections`
        id: String,
        /// Choose the project or local personal scope
        #[arg(long, value_parser = ["project", "personal"], default_value = "project")]
        scope: String,
        /// Local Engine URL for rolling back an affected mounted revision
        #[arg(long, env = "HANZO_ENGINE_URL")]
        engine_url: Option<String>,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Show project learning policy, active Zen 7 weights revision, lifecycle counts, and privacy status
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
    /// Scan repository source files into verified memory and compile into Zen 7 weights (`.hmem` + Tier 2 Neural Edit)
    Ingest {
        /// Directory to scan (defaults to current project root)
        dir: Option<PathBuf>,
        /// Skip compilation after ingesting facts into `.hanzo/memory/facts.jsonl`
        #[arg(long = "no-compile", default_value_t = false)]
        no_compile: bool,
        /// Optional explicit local semantic compiler binary path (auto-detected if omitted)
        #[arg(long, env = "HANZO_SEMANTIC_COMPILER_BIN")]
        compiler_bin: Option<String>,
        /// Optional local hanzo-engine URL (auto-detected on 127.0.0.1:36900/3690 if omitted)
        #[arg(long, env = "HANZO_ENGINE_URL")]
        engine_url: Option<String>,
        /// Maximum number of source files to scan
        #[arg(long, default_value_t = DEFAULT_MAX_FILES)]
        max_files: usize,
        /// Maximum number of extracted facts to keep
        #[arg(long, default_value_t = DEFAULT_MAX_FACTS)]
        max_facts: usize,
        /// Ingest into per-agent private weights for this role
        #[arg(long)]
        agent: Option<String>,
        /// Scope (`project` or `agent`)
        #[arg(long)]
        scope: Option<String>,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Compile verified working memory via the real semantic compiler into `.hanzo/weights/versions/`
    /// (records a Pending revision with ZERO fake weight files when no compiler is available)
    Compile {
        /// Path or name of the real local semantic compiler binary (e.g. `zen7_semantic_compiler`)
        #[arg(long, env = "HANZO_SEMANTIC_COMPILER_BIN")]
        compiler_bin: Option<String>,
        /// Local hanzo-engine URL (e.g. `http://127.0.0.1:1234`)
        #[arg(long, env = "HANZO_ENGINE_URL")]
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
    /// Evaluate a compiled revision via structural checks & Engine generated-answer probes
    Eval {
        /// Revision ID to evaluate (defaults to latest revision)
        #[arg(long)]
        rev: Option<String>,
        /// Local hanzo-engine URL exposing `/v1/memory/banks*` and `/v1/chat/completions`
        #[arg(long, env = "HANZO_ENGINE_URL")]
        engine_url: Option<String>,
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
    /// Atomically promote a verified revision to Qualified and mount into local Engine
    Promote {
        /// Revision ID to promote (defaults to latest revision)
        #[arg(long)]
        rev: Option<String>,
        /// Confirm live activation into local Engine (`POST /v1/memory/banks/mount`)
        #[arg(long, default_value_t = true, action = clap::ArgAction::SetTrue)]
        activate: bool,
        /// Local hanzo-engine URL exposing `POST /v1/memory/banks/mount`
        #[arg(long, env = "HANZO_ENGINE_URL")]
        engine_url: Option<String>,
        /// Force promotion when require_eval = false (never bypasses require_eval = true or Pending)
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
    /// Show immutable revision history, lifecycle statuses, and promotion/rollback audit trail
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
    /// Atomically roll back `.hanzo/weights/current/` and confirm Engine MVCC rollback
    Rollback {
        /// Revision ID to restore (defaults to previous promoted revision, or `base`/`0` for baseline)
        rev: Option<String>,
        /// Local hanzo-engine URL exposing `POST /v1/memory/banks/rollback`
        #[arg(long, env = "HANZO_ENGINE_URL")]
        engine_url: Option<String>,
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
    /// Run startup auto-restore + live Engine inference + x-hanzo-delta-sha256 verification
    VerifyLive {
        /// Local hanzo-engine URL exposing `/v1/learning/*` and `/v1/chat/completions`
        #[arg(long, env = "HANZO_ENGINE_URL")]
        engine_url: Option<String>,
        /// Optional prompt to run during live Engine verification
        #[arg(long)]
        prompt: Option<String>,
        /// Verify per-agent private weights for this role
        #[arg(long)]
        agent: Option<String>,
        /// Scope (`project` or `agent`)
        #[arg(long)]
        scope: Option<String>,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Compile verified working-memory facts or a corpus file directly into a Zen 7 `.hmem` v1 bank
    CompileHmem {
        /// Output `.hmem` binary path (defaults to `.hanzo/weights/project.hmem`)
        #[arg(long)]
        out: Option<PathBuf>,
        /// Optional input JSONL/JSONL.gz/Parquet file or URL (defaults to `.hanzo/memory/facts.jsonl`)
        #[arg(long)]
        input: Option<String>,
        /// Memory bank ID (defaults to `project-<project_id>`)
        #[arg(long)]
        bank_id: Option<String>,
        /// Quantization format (`f32`, `int8`, `int4`)
        #[arg(long, default_value = "int8")]
        quant: String,
        /// Per-head PLE embedding width
        #[arg(long, default_value_t = hmem::DEFAULT_HEAD_WIDTH)]
        head_width: usize,
        /// Optional directory of sealed benchmark references for decontamination
        #[arg(long)]
        decontam_dir: Option<PathBuf>,
        /// Target agent role for private agent memory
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
        WeightsSubcommand::Corrections {
            scope,
            show_text,
            shadow,
            json,
        } => {
            if shadow {
                anyhow::ensure!(
                    scope.is_none() && !show_text,
                    "shadow reports contain aggregates only"
                );
                return Ok(serde_json::to_string_pretty(&super::shadow::summary(
                    project_root,
                )?)?);
            }
            let scope = correction_scope(scope.as_deref().unwrap_or("project"))?;
            list_corrections(&CorrectionStore::new(project_root), scope, show_text, json)
        }
        WeightsSubcommand::Revoke {
            id,
            scope,
            engine_url,
            json,
        } => {
            let scope = correction_scope(&scope)?;
            let learning = ProjectLearning::open(project_root)?;
            let weight_scope = scope.to_weight_scope(None).context("scope is temporary")?;
            let manifest = learning.weights().load_manifest(&weight_scope)?;
            let active = match manifest.active_rev.as_deref() {
                Some(rev) => Some(manifest.find_rev(rev).context("missing active revision")?),
                None => None,
            };
            let store = CorrectionStore::new(project_root);
            let withdrawal = store.revoke_exact(&id, scope, None)?;
            // Withdraw memory first. A failed deactivation cannot restore the rule.
            let affected = active.is_some_and(|rec| {
                rec.evidence_ids.iter().any(|key| {
                    withdrawal.revoked_fact_ids.contains(key)
                        || withdrawal.revoked_experience_ids.contains(key)
                        || withdrawal.revoked_correction_ids.contains(key)
                })
            });
            let rollback = if affected {
                Some(learning.rollback(RollbackOptions {
                    rev: Some("base".into()), scope: weight_scope, engine_url, admin_token: None
                }).await.with_context(|| format!(
                    "Revoked {id} locally. Engine rollback failed. Run weights rollback base --scope {} --engine-url <url> before reuse.",
                    scope.as_str()
                ))?)
            } else {
                None
            };
            if json {
                Ok(serde_json::to_string_pretty(&serde_json::json!({
                    "id": id, "scope": scope, "revoked": true,
                    "invalidates_compiled_weights": withdrawal.invalidates_compiled_weights,
                    "baseline_restored": rollback.as_ref().is_some_and(|r| r.baseline_restored),
                    "engine_mvcc_rev": rollback.and_then(|r| r.engine_mvcc_rev)
                }))?)
            } else {
                let suffix = if affected {
                    " Restored the baseline. Recompile to use remaining evidence."
                } else {
                    ""
                };
                Ok(format!(
                    "Revoked {id} in {} memory.{suffix}",
                    scope.as_str()
                ))
            }
        }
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
        WeightsSubcommand::Ingest {
            dir,
            no_compile,
            compiler_bin,
            engine_url,
            max_files,
            max_facts,
            agent,
            scope,
            json,
        } => {
            let learning = ProjectLearning::init(project_root, false)?;
            let target_scope = resolve_scope(scope.as_deref(), agent.as_deref())?;
            let report = learning
                .ingest_repo(IngestOptions {
                    dir,
                    scope: target_scope,
                    compile: !no_compile,
                    compiler_bin,
                    engine_url,
                    admin_token: None,
                    max_files,
                    max_facts,
                })
                .await?;
            if json {
                Ok(serde_json::to_string_pretty(&report)?)
            } else {
                Ok(format_ingest_report(&report))
            }
        }
        WeightsSubcommand::Compile {
            compiler_bin,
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
                    compiler_bin,
                    engine_url,
                    admin_token: None,
                    resident_only: false,
                })
                .await?;
            if json {
                Ok(serde_json::to_string_pretty(&rec)?)
            } else if rec.status == RevisionStatus::Pending {
                Ok(format!(
                    "Revision {} recorded as PENDING [scope={}, model={}, reason={}]\n  evidence: {} facts, {} experiences (0 fake weight files written)\n  next: configure `--compiler-bin` or `HANZO_SEMANTIC_COMPILER_BIN` to compile real weights",
                    rec.rev,
                    rec.scope,
                    rec.model,
                    rec.pending_reason.as_deref().unwrap_or("compiler_unavailable"),
                    rec.fact_count,
                    rec.experience_count
                ))
            } else {
                let arts = rec.artifacts.as_ref();
                let delta_sha = rec
                    .resolved_delta_sha256()
                    .and_then(|s| s.get(..16))
                    .unwrap_or("n/a");
                let encoding = arts.map(|a| a.encoding.as_str()).unwrap_or("n/a");
                let tensor_count = arts.map_or(0, |a| a.trainable_variable_manifest.len());
                Ok(format!(
                    "Compiled revision {} [status={}, kind={}, scope={}, model={}, compiler={}]\n  evidence: {} facts, {} experiences\n  delta_sha256: {} (encoding={}, {} trainable modules)\n  next: run `hanzo weights eval --rev {} --engine-url <url>`",
                    rec.rev,
                    rec.status,
                    rec.artifact_kind,
                    rec.scope,
                    rec.model,
                    rec.compiler,
                    rec.fact_count,
                    rec.experience_count,
                    delta_sha,
                    encoding,
                    tensor_count,
                    rec.rev
                ))
            }
        }
        WeightsSubcommand::Eval {
            rev,
            engine_url,
            agent,
            scope,
            json,
        } => {
            let learning = ProjectLearning::open(project_root)?;
            let target_scope = resolve_scope(scope.as_deref(), agent.as_deref())?;
            let receipt = learning
                .eval(EvalOptions {
                    rev,
                    scope: target_scope,
                    engine_url,
                    ..Default::default()
                })
                .await?;
            let rendered = if json {
                serde_json::to_string_pretty(&receipt)?
            } else {
                format_eval_receipt(&receipt)
            };
            if receipt.outcome != EvalOutcome::Passed {
                anyhow::bail!("{rendered}");
            }
            Ok(rendered)
        }
        WeightsSubcommand::Promote {
            rev,
            activate,
            engine_url,
            force,
            agent,
            scope,
            json,
        } => {
            let learning = ProjectLearning::open(project_root)?;
            let target_scope = resolve_scope(scope.as_deref(), agent.as_deref())?;
            let rec = learning
                .promote(PromoteOptions {
                    rev,
                    scope: target_scope,
                    force,
                    activate,
                    engine_url,
                    admin_token: None,
                })
                .await?;
            if json {
                Ok(serde_json::to_string_pretty(&rec)?)
            } else {
                Ok(format!(
                    "Promoted revision {} [status={}, scope={}, model={}, engine_mvcc_rev={:?}] -> .hanzo/weights/current/",
                    rec.rev, rec.status, rec.scope, rec.model, rec.engine_mvcc_rev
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
            engine_url,
            agent,
            scope,
            json,
        } => {
            let learning = ProjectLearning::open(project_root)?;
            let target_scope = resolve_scope(scope.as_deref(), agent.as_deref())?;
            let res = learning
                .rollback(RollbackOptions {
                    rev,
                    scope: target_scope,
                    engine_url,
                    admin_token: None,
                })
                .await?;
            if json {
                Ok(serde_json::to_string_pretty(&res)?)
            } else if let Some(restored) = &res.restored_rev {
                Ok(format!(
                    "Rolled back scope `{}` to revision {} [status={}] (engine_mvcc_rev={:?}; checksums verified)",
                    res.scope, restored.rev, restored.status, res.engine_mvcc_rev
                ))
            } else {
                Ok(format!(
                    "Rolled back scope `{}` to pure baseline (engine_mvcc_rev={:?})",
                    res.scope, res.engine_mvcc_rev
                ))
            }
        }
        WeightsSubcommand::VerifyLive {
            engine_url,
            prompt,
            agent,
            scope,
            json,
        } => {
            let learning = ProjectLearning::open(project_root)?;
            let target_scope = resolve_scope(scope.as_deref(), agent.as_deref())?;
            let report = learning
                .verify_live_engine(VerifyLiveOptions {
                    scope: target_scope,
                    engine_url,
                    admin_token: None,
                    prompt,
                })
                .await?;
            if json {
                Ok(serde_json::to_string_pretty(&report)?)
            } else {
                Ok(format_live_verification_report(&report))
            }
        }
        WeightsSubcommand::CompileHmem {
            out,
            input,
            bank_id,
            quant,
            head_width,
            decontam_dir,
            agent,
            scope,
            json,
        } => {
            let learning = ProjectLearning::open(project_root)?;
            let target_scope = resolve_scope(scope.as_deref(), agent.as_deref())?;
            let project_id = compute_project_id(project_root);
            let namespace = compute_scope_namespace(&project_id, &target_scope);
            let out_path = match out {
                Some(p) => p,
                None => learning.policy().resolve_weights_dir(project_root)?.join(PROJECT_HMEM_FILE),
            };
            let bank_id = bank_id.unwrap_or_else(|| format!("project-{project_id}"));
            let row_quant: hmem::RowQuant = quant.parse()?;

            let facts = if let Some(ref src) = input {
                let rows = corpus::read_corpus_rows(src, corpus::LicensePartition::Permissive, None).await?;
                let refs = corpus::load_decontam_references(decontam_dir.as_deref(), None)?;
                let (kept, _, _) = corpus::decontaminate_corpus(rows, &refs, corpus::LicensePartition::Permissive)?;
                corpus::materialize_hmem_facts(&kept)
            } else {
                learning
                    .memory()
                    .load_facts(Some(&target_scope))?
                    .iter()
                    .filter(|f| f.verified)
                    .map(hmem::HmemFact::from_memory_fact)
                    .collect()
            };

            let cfg = hmem::HmemCompileConfig {
                bank_id,
                namespace,
                head_width,
                quant: row_quant,
                source_repo: input.unwrap_or_else(|| project_root.display().to_string()),
                project_id: Some(project_id),
                ..Default::default()
            };
            let (bank, report) = hmem::compile_hmem_from_facts(&facts, &cfg)?;
            let file_bytes = hmem::save_hmem(&bank, &out_path)?;
            if json {
                Ok(serde_json::to_string_pretty(&serde_json::json!({
                    "out_path": out_path.display().to_string(),
                    "file_bytes": file_bytes,
                    "report": report,
                }))?)
            } else {
                Ok(format!(
                    "Compiled .hmem bank `{}` ({} entries, {} unique PLE rows, {} bytes, quant={}) -> {}",
                    report.bank_id,
                    report.entry_count,
                    report.unique_rows,
                    file_bytes,
                    report.quant,
                    out_path.display()
                ))
            }
        }
    }
}

/// Run `gen weights ...` directly from raw argv slice (after `weights`).
pub async fn run_argv(args: &[String], cwd: &Path) -> Result<()> {
    let argv = std::iter::once("weights".to_string()).chain(args.iter().cloned());
    let parsed = match WeightsCli::try_parse_from(argv) {
        Ok(p) => p,
        Err(e)
            if matches!(
                e.kind(),
                clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion
            ) =>
        {
            print!("{e}");
            return Ok(());
        }
        Err(e) => return Err(e.into()),
    };
    let out = execute(cwd, parsed.command).await?;
    println!("{out}");
    Ok(())
}
fn correction_scope(scope: &str) -> Result<CorrectionScope> {
    // This CLI is project-local. A user-provided ID or org flag is not authority.
    match scope {
        "project" => Ok(CorrectionScope::Project),
        "personal" => Ok(CorrectionScope::Personal),
        _ => anyhow::bail!("choose project or personal scope"),
    }
}

fn list_corrections(
    store: &CorrectionStore,
    scope: CorrectionScope,
    show_text: bool,
    json: bool,
) -> Result<String> {
    #[derive(serde::Serialize)]
    struct Row {
        id: String,
        created_at: String,
        scope: CorrectionScope,
        kind: FeedbackKind,
        verified_outcome: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        text: Option<String>,
    }

    let mut rows = Vec::new();
    for record in store.load_active(Some(&[scope]), None)? {
        // Only expose entries owned by this local session. Named identities must
        // be managed by a host with authenticated user context.
        if record.user_id.is_some() {
            continue;
        }
        anyhow::ensure!(
            correction_store::is_correction_id(&record.id),
            "invalid correction ID in local log"
        );
        let created_at = chrono::DateTime::parse_from_rfc3339(&record.created_at)?.to_rfc3339();
        let text = show_text.then(|| {
            let redacted = redact_secrets(&record.corrected_decision).0;
            if contains_secret(&redacted) {
                return REDACTED.to_owned();
            }
            redacted.chars().filter(|c| !c.is_control()).collect()
        });
        rows.push(Row {
            id: record.id,
            created_at,
            scope,
            kind: record.kind,
            verified_outcome: record.verification.verified_outcome,
            text,
        });
    }
    if json {
        return Ok(serde_json::to_string_pretty(&rows)?);
    }
    if rows.is_empty() {
        return Ok(format!("No active local {} corrections.", scope.as_str()));
    }
    Ok(rows
        .into_iter()
        .map(|r| {
            format!(
                "{}  {}  {}  {}{}",
                r.id,
                r.created_at,
                r.scope.as_str(),
                r.kind.as_str(),
                r.text.map(|s| format!("  {s}")).unwrap_or_default()
            )
        })
        .collect::<Vec<_>>()
        .join("\n"))
}
