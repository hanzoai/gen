//! Atomic `.hanzo/weights/` lifecycle: async real-compiler bridge, Engine generated-answer
//! evaluation, verified promotion + Engine activation, byte-exact rollback, provenance binding,
//! and strict project / per-agent scope isolation.
//!
//! Lifecycle states: `Pending | Compiling | Compiled | Evaluated | Qualified | Failed | Invalid`.
//! Zero fake weights or synthetic model-name hashes are ever fabricated.

use std::path::PathBuf;

use anyhow::{anyhow, bail, Context, Result};
use chrono::Utc;

pub use super::compiler::{
    resolve_compiler_binary, resolve_engine_admin_token, resolve_engine_url, CompilationPack,
    CompilerEvalHarnessReceipt, CompilerReceipt, EngineMemoryBankMutationResponse,
    EngineMemoryBanksStatus, EngineMemoryClient, EngineMountedBankSummary, ResolvedCompiler,
    COMPILER_BIN_ENV, ENGINE_URL_ENV,
};
pub use super::format::{
    dir_disk_usage, is_synthetic_model_digest, is_valid_sha256_hex, render_checksums_sha256,
    sha256_bytes, verify_compressed_delta_safetensors, verify_engine_hmem_file,
    verify_real_identity_digests, verify_revision_checksums, ArtifactChecksums, ArtifactKind,
    CompileOptions, EngineHmemHeader, EvalCheck, EvalOptions, EvalOutcome, EvalProbe, EvalReceipt,
    HistoryReport, LearningStatus, LifecycleEvent, PromoteOptions, RevisionMetadata,
    RevisionRecord, RevisionStatus, RollbackOptions, RollbackResult, WeightsManifest,
    CHECKSUMS_SHA256_FILE, COMPILER_RECEIPT_FILE, DEFAULT_EVAL_THRESHOLD, DELTA_SAFETENSORS_FILE,
    EVAL_PROBES_REL, EVAL_RECEIPT_FILE, HMEM_FORMAT_VERSION, HMEM_MAGIC, MANIFEST_SCHEMA_VERSION,
    MANIFEST_TOML_FILE, PROJECT_HMEM_FILE, REVISION_TOML_FILE,
};
use super::format::{
    atomic_switch_current, capture_git_rev, list_agent_scopes, remove_current_pointer,
    validate_rev_name,
};
use super::memory::{ExperienceEvent, MemoryFact, MemoryStore};
use super::policy::{
    atomic_write, compute_project_id, compute_scope_namespace, ensure_hanzo_gitignore,
    is_hanzo_gitignored, resolve_org_id, LearningPolicy, WeightScope,
};
use super::redact::{contains_secret, LearningError};
pub use super::runtime::{
    ChatCompletionReply, EngineActivateRequest, EngineDeactivateRequest, EngineIdentityResponse,
    EngineLearningActivateRequest, EngineLearningActivateResponse, EngineLearningActiveProject,
    EngineLearningDeactivateRequest, EngineLearningDeactivateResponse, EngineLearningIdentity,
    ReactivateOptions, ReactivationResult,
};

/// Manages `.hanzo/weights/` and `.hanzo/weights/agents/<role>/` atomic lifecycle.
#[derive(Debug, Clone)]
pub struct WeightsManager {
    pub(super) project_root: PathBuf,
    pub(super) policy: LearningPolicy,
    memory: MemoryStore,
}

impl WeightsManager {
    pub fn new(project_root: impl Into<PathBuf>, policy: LearningPolicy) -> Self {
        let root = project_root.into();
        let memory = MemoryStore::new(&root);
        Self {
            project_root: root,
            policy,
            memory,
        }
    }

    pub fn base_weights_dir(&self) -> Result<PathBuf> {
        self.policy.resolve_weights_dir(&self.project_root)
    }

    /// Resolve the isolated store directory for a scope:
    /// - `Project` -> `.hanzo/weights/`
    /// - `Agent(role)` -> `.hanzo/weights/agents/<role>/`
    /// - `Domain`/`Personal`/`Org` -> `.hanzo/weights/scopes/<kind>/`
    pub fn store_dir(&self, scope: &WeightScope) -> Result<PathBuf> {
        let base = self.base_weights_dir()?;
        Ok(match scope {
            WeightScope::Project => base,
            WeightScope::Agent(role) => base.join("agents").join(role),
            WeightScope::Domain => base.join("scopes").join("domain"),
            WeightScope::Personal => base.join("scopes").join("personal"),
            WeightScope::Org => base.join("scopes").join("org"),
        })
    }

    pub fn manifest_path(&self, scope: &WeightScope) -> Result<PathBuf> {
        Ok(self.store_dir(scope)?.join(MANIFEST_TOML_FILE))
    }

    pub fn current_dir(&self, scope: &WeightScope) -> Result<PathBuf> {
        Ok(self.store_dir(scope)?.join("current"))
    }

    pub fn version_dir(&self, scope: &WeightScope, rev: &str) -> Result<PathBuf> {
        validate_rev_name(rev)?;
        Ok(self.store_dir(scope)?.join("versions").join(rev))
    }

    /// Load `manifest.toml` for `scope`, returning an empty manifest if uninitialized.
    pub fn load_manifest(&self, scope: &WeightScope) -> Result<WeightsManifest> {
        let path = self.manifest_path(scope)?;
        if !path.is_file() {
            let mut m = WeightsManifest::empty(
                compute_project_id(&self.project_root),
                self.policy.model.clone(),
                scope.clone(),
            );
            m.org_id = resolve_org_id(None, &self.policy);
            return Ok(m);
        }
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let manifest: WeightsManifest =
            toml::from_str(&raw).with_context(|| format!("parsing {}", path.display()))?;
        Ok(manifest)
    }

    pub(super) fn save_manifest(
        &self,
        scope: &WeightScope,
        manifest: &WeightsManifest,
    ) -> Result<()> {
        let path = self.manifest_path(scope)?;
        let rendered = toml::to_string_pretty(manifest).context("serializing manifest.toml")?;
        atomic_write(&path, rendered.as_bytes())
    }

    /// Compile verified working memory and experiences for `opts.scope` via a real local
    /// semantic compiler binary.
    pub async fn compile(&self, opts: CompileOptions) -> Result<RevisionRecord> {
        let base_dir = self.base_weights_dir()?;
        let store_dir = self.store_dir(&opts.scope)?;
        let versions_dir = store_dir.join("versions");

        let current_bytes = dir_disk_usage(&base_dir);
        let limit_bytes = self.policy.max_weights_bytes();
        if limit_bytes > 0 && current_bytes >= limit_bytes {
            return Err(LearningError::BudgetExceeded {
                current_bytes,
                limit_bytes,
            }
            .into());
        }

        match &opts.scope {
            WeightScope::Project if !self.policy.scope.project => {
                bail!("project scope learning is disabled in .hanzo/project.toml");
            }
            WeightScope::Agent(_) if !self.policy.scope.agent => {
                bail!("per-agent scope learning is disabled in .hanzo/project.toml");
            }
            _ => {}
        }

        let (facts, experiences) = self.collect_scoped_evidence(&opts.scope)?;
        if facts.is_empty() && experiences.is_empty() {
            bail!(
                "no verified facts or experiences found for scope `{}` — add one with `hanzo weights learn \"<fact>\"` or run a `--learn` session first",
                opts.scope
            );
        }

        for f in &facts {
            if self.policy.privacy.exclude_secrets && contains_secret(&f.text) {
                return Err(LearningError::SecretDetected {
                    kinds: vec!["persisted-fact-secret".to_string()],
                }
                .into());
            }
        }
        for e in &experiences {
            if self.policy.privacy.exclude_secrets && contains_secret(&e.summary) {
                return Err(LearningError::SecretDetected {
                    kinds: vec!["persisted-experience-secret".to_string()],
                }
                .into());
            }
        }

        let mut manifest = self.load_manifest(&opts.scope)?;
        let org_id = resolve_org_id(None, &self.policy);
        if manifest.org_id.is_none() && org_id.is_some() {
            manifest.org_id = org_id.clone();
        }
        let project_id = if !manifest.project_id.trim().is_empty() {
            manifest.project_id.clone()
        } else {
            compute_project_id(&self.project_root)
        };
        let namespace = compute_scope_namespace(&project_id, &opts.scope);
        let git_rev = capture_git_rev(&self.project_root);
        let evidence_ids: Vec<String> = facts
            .iter()
            .map(|f| f.id.clone())
            .chain(experiences.iter().map(|e| e.id.clone()))
            .collect();

        let next_num = manifest.revisions.len() + 1;
        let created_at = Utc::now().to_rfc3339();
        let rev_seed = sha256_bytes(
            format!(
                "{project_id}|{}|{}|{}|{}|{next_num}",
                opts.scope.as_canonical(),
                git_rev,
                evidence_ids.join(","),
                created_at
            )
            .as_bytes(),
        );
        let rev = format!("rev-{next_num:04}-{}", &rev_seed[..8]);

        ensure_hanzo_gitignore(&self.project_root)?;

        let Some(target) = super::engine_compile::resolve_compiler_target(
            opts.compiler_bin.as_deref(),
            opts.engine_url.as_deref(),
            opts.admin_token.as_deref(),
            &self.policy,
            opts.resident_only,
        )
        .await
        else {
            let reason = if opts.resident_only { "resident_engine_unavailable" } else { "compiler_unavailable" };
            let pending_record = RevisionRecord {
                rev: rev.clone(),
                status: RevisionStatus::Pending,
                pending_reason: Some(reason.to_string()),
                created_at: created_at.clone(),
                model: self.policy.model.clone(),
                artifact_kind: ArtifactKind::CompressedDeltaBundle,
                delta_sku: None,
                delta_sha256: None,
                org_id,
                base_model_sha256: None,
                tokenizer_sha256: None,
                content_sha256: None,
                project_id,
                namespace,
                git_rev,
                scope: opts.scope.clone(),
                compiler: reason.to_string(),
                evidence_ids,
                fact_count: facts.len(),
                experience_count: experiences.len(),
                artifacts: None,
                eval_receipt: None,
                parent_rev: manifest.active_rev.clone(),
                promoted: false,
                engine_mvcc_rev: None,
                engine_bank_id: None,
            };
            manifest.revisions.push(pending_record.clone());
            manifest.events.push(LifecycleEvent {
                timestamp: created_at,
                action: "compile_pending".to_string(),
                rev,
                from_rev: pending_record.parent_rev.clone(),
                detail: format!("staged {} facts and {} experiences as Pending ({reason}; 0 weight files written)", pending_record.fact_count, pending_record.experience_count),
            });
            self.save_manifest(&opts.scope, &manifest)?;
            return Ok(pending_record);
        };

        // Record explicit `Compiling` state BEFORE invoking the async compiler so any active
        // `Qualified` revision in `current/` continues serving uninterrupted.
        let compiling_record = RevisionRecord {
            rev: rev.clone(),
            status: RevisionStatus::Compiling,
            pending_reason: None,
            created_at: created_at.clone(),
            model: self.policy.model.clone(),
            artifact_kind: ArtifactKind::CompressedDeltaBundle,
            delta_sku: None,
            delta_sha256: None,
            org_id: org_id.clone(),
            base_model_sha256: None,
            tokenizer_sha256: None,
            content_sha256: None,
            project_id: project_id.clone(),
            namespace: namespace.clone(),
            git_rev: git_rev.clone(),
            scope: opts.scope.clone(),
            compiler: target.label().to_string(),
            evidence_ids: evidence_ids.clone(),
            fact_count: facts.len(),
            experience_count: experiences.len(),
            artifacts: None,
            eval_receipt: None,
            parent_rev: manifest.active_rev.clone(),
            promoted: false,
            engine_mvcc_rev: None,
            engine_bank_id: None,
        };
        manifest.revisions.push(compiling_record);
        manifest.events.push(LifecycleEvent {
            timestamp: created_at.clone(),
            action: "compiling".to_string(),
            rev: rev.clone(),
            from_rev: manifest.active_rev.clone(),
            detail: format!("invoking real compiler `{}`", target.label()),
        });
        self.save_manifest(&opts.scope, &manifest)?;

        let pack = CompilationPack {
            pack_version: 1,
            project_id,
            namespace,
            scope: opts.scope.clone(),
            model: self.policy.model.clone(),
            revision: rev.clone(),
            git_rev,
            memory_policy: self.policy.memory.clone(),
            evidence_ids,
            facts,
            experiences,
        };

        let rev_dir_stage = self
            .store_dir(&opts.scope)?
            .join("versions")
            .join(format!(".engine-stage.{rev}"));
        let wb_state_path = self.store_dir(&opts.scope)?.join("woodbury_state.safetensors");
        let compile_res = super::engine_compile::execute_compiler_target(
            &target,
            opts.admin_token.as_deref(),
            org_id.as_deref(),
            &self.policy,
            &pack,
            &rev_dir_stage,
            Some(&wb_state_path),
        )
        .await;
        let _ = std::fs::remove_dir_all(&rev_dir_stage);
        let bundle = match compile_res {
            Ok(b) => b,
            Err(err) => {
                let err_msg = format!("{err:#}");
                let failed_status = if err_msg.contains("invalid artifact:") {
                    RevisionStatus::Invalid
                } else if opts.resident_only {
                    RevisionStatus::Pending
                } else {
                    RevisionStatus::Failed
                };
                let mut saved_rec = None;
                if let Some(entry) = manifest.find_rev_mut(&rev) {
                    entry.status = failed_status;
                    entry.pending_reason = Some(err_msg.clone());
                    saved_rec = Some(entry.clone());
                }
                manifest.events.push(LifecycleEvent {
                    timestamp: Utc::now().to_rfc3339(),
                    action: format!("compile_{}", failed_status.as_str()),
                    rev: rev.clone(),
                    from_rev: manifest.active_rev.clone(),
                    detail: err_msg,
                });
                let _ = self.save_manifest(&opts.scope, &manifest);
                if failed_status == RevisionStatus::Pending {
                    if let Some(rec) = saved_rec {
                        return Ok(rec);
                    }
                }
                return Err(err);
            }
        };

        if limit_bytes > 0 && current_bytes.saturating_add(bundle.checksums.total_bytes) > limit_bytes
        {
            if let Some(entry) = manifest.find_rev_mut(&rev) {
                entry.status = RevisionStatus::Failed;
                entry.pending_reason = Some("weights_budget_exceeded".to_string());
            }
            let _ = self.save_manifest(&opts.scope, &manifest);
            return Err(LearningError::BudgetExceeded {
                current_bytes: current_bytes.saturating_add(bundle.checksums.total_bytes),
                limit_bytes,
            }
            .into());
        }

        // Build final verified `Compiled` record.
        let delta_sha256 = (!bundle.checksums.delta_safetensors_sha256.is_empty())
            .then(|| bundle.checksums.delta_safetensors_sha256.clone());
        let compiled_record = {
            let entry = manifest
                .find_rev_mut(&rev)
                .ok_or_else(|| anyhow!("missing compiling revision `{rev}` in manifest"))?;
            entry.status = RevisionStatus::Compiled;
            entry.pending_reason = None;
            entry.artifact_kind = bundle.artifact_kind;
            entry.delta_sha256 = delta_sha256;
            entry.org_id = org_id;
            entry.compiler = bundle.receipt.compiler_id.clone();
            entry.base_model_sha256 = Some(bundle.receipt.base_model_sha256.clone());
            entry.tokenizer_sha256 = Some(bundle.receipt.tokenizer_sha256.clone());
            entry.content_sha256 = Some(bundle.receipt.content_sha256.clone());
            entry.artifacts = Some(bundle.checksums.clone());
            entry.engine_bank_id = bundle.bank_id.clone();
            entry.clone()
        };

        std::fs::create_dir_all(&versions_dir)
            .with_context(|| format!("creating {}", versions_dir.display()))?;
        let nonce: u64 = rand::random();
        let staging_dir = versions_dir.join(format!(".staging.{rev}.{nonce:016x}"));
        std::fs::create_dir_all(&staging_dir)
            .with_context(|| format!("creating {}", staging_dir.display()))?;

        let write_result = (|| -> Result<()> {
            if let Some(delta_bytes) = &bundle.compressed_delta_bytes {
                std::fs::write(staging_dir.join(DELTA_SAFETENSORS_FILE), delta_bytes)?;
            }
            if let Some(hmem_bytes) = &bundle.project_hmem_bytes {
                std::fs::write(staging_dir.join(PROJECT_HMEM_FILE), hmem_bytes)?;
            }
            std::fs::write(staging_dir.join(COMPILER_RECEIPT_FILE), &bundle.receipt_bytes)?;
            let checksums_txt = render_checksums_sha256(&bundle.checksums);
            std::fs::write(staging_dir.join(CHECKSUMS_SHA256_FILE), checksums_txt)?;
            let rev_toml =
                toml::to_string_pretty(&compiled_record).context("serializing revision.toml")?;
            std::fs::write(staging_dir.join(REVISION_TOML_FILE), rev_toml)?;
            Ok(())
        })();
        if let Err(e) = write_result {
            let _ = std::fs::remove_dir_all(&staging_dir);
            return Err(e);
        }

        let final_dir = versions_dir.join(&rev);
        std::fs::rename(&staging_dir, &final_dir).with_context(|| {
            let _ = std::fs::remove_dir_all(&staging_dir);
            format!(
                "committing compiled revision {} -> {}",
                staging_dir.display(),
                final_dir.display()
            )
        })?;

        manifest.events.push(LifecycleEvent {
            timestamp: Utc::now().to_rfc3339(),
            action: "compile".to_string(),
            rev: rev.clone(),
            from_rev: compiled_record.parent_rev.clone(),
            detail: format!(
                "compiled {} facts and {} experiences via {} (kind={}, {} tensors, encoding={})",
                compiled_record.fact_count,
                compiled_record.experience_count,
                compiled_record.compiler,
                compiled_record.artifact_kind,
                bundle.checksums.trainable_variable_manifest.len(),
                bundle.checksums.encoding
            ),
        });
        self.save_manifest(&opts.scope, &manifest)?;
        Ok(compiled_record)
    }

    /// Atomically promote an evaluated revision to `current/` AND confirm live Engine
    /// activation via `POST /v1/memory/banks/mount` (`RevisionStatus::Qualified`).
    ///
    /// Fail-closed invariants:
    /// - Refuses `Pending`, `Compiling`, `Failed`, `Invalid` revisions ALWAYS (even `--force`).
    /// - Refuses revisions lacking real verified `base_model_sha256` & `tokenizer_sha256`.
    /// - Enforces `EvalOutcome::Passed` (generated-answer Engine eval) when `require_eval = true`.
    /// - Confirms Engine project activation (`POST /v1/memory/banks/mount` with `x-org-id`)
    ///   BEFORE marking the revision `Qualified` and switching `current/`.
    pub async fn promote(&self, opts: PromoteOptions) -> Result<RevisionRecord> {
        let mut manifest = self.load_manifest(&opts.scope)?;
        let target_rev = match opts.rev.as_deref() {
            Some(r) => r.to_string(),
            None => manifest
                .revisions
                .last()
                .map(|r| r.rev.clone())
                .ok_or_else(|| anyhow!("no revisions found for scope `{}`", opts.scope))?,
        };
        let record = manifest
            .find_rev(&target_rev)
            .cloned()
            .ok_or_else(|| anyhow!("revision `{target_rev}` not found for scope `{}`", opts.scope))?;

        // 1. Refuse Pending / Compiling / Failed / Invalid ALWAYS (even with force=true).
        if !record.status.has_compiled_artifacts() {
            return Err(LearningError::PendingRevision {
                rev: target_rev,
                reason: format!(
                    "status is `{}` ({})",
                    record.status,
                    record
                        .pending_reason
                        .as_deref()
                        .unwrap_or("no compiled artifacts")
                ),
            }
            .into());
        }

        // 2. Enforce verified real base-model & tokenizer digests (rejects synthetic/None).
        verify_real_identity_digests(
            record.base_model_sha256.as_deref(),
            record.tokenizer_sha256.as_deref(),
            &record.model,
        )?;

        // 3. Enforce verified EvalOutcome::Passed gating.
        if self.policy.require_eval {
            match &record.eval_receipt {
                Some(r) if r.outcome == EvalOutcome::Passed && r.passed => {}
                Some(r) if r.outcome == EvalOutcome::Pending => {
                    return Err(LearningError::EvalRequired {
                        rev: target_rev,
                        reason: format!(
                            "generated-answer eval is pending ({}); run `hanzo weights eval --engine-url <url>` first",
                            r.summary
                        ),
                    }
                    .into());
                }
                Some(r) => {
                    return Err(LearningError::EvalRequired {
                        rev: target_rev,
                        reason: format!("eval failed ({})", r.summary),
                    }
                    .into());
                }
                None => {
                    return Err(LearningError::EvalRequired {
                        rev: target_rev,
                        reason: "revision has not been evaluated yet; run `hanzo weights eval --engine-url <url>` first".to_string(),
                    }
                    .into());
                }
            }
        } else if !opts.force
            && !record
                .eval_receipt
                .as_ref()
                .is_some_and(|r| r.outcome == EvalOutcome::Passed && r.passed)
        {
            return Err(LearningError::EvalRequired {
                rev: target_rev,
                reason: "eval not passed; pass `--force` only when require_eval = false".to_string(),
            }
            .into());
        }

        // 4. Verify artifact checksums and binary framing strictly according to ArtifactKind.
        let ver_dir = self.version_dir(&opts.scope, &target_rev)?;
        let kind = record.effective_artifact_kind();
        verify_revision_checksums(&ver_dir, &record)?;
        if kind.has_delta() {
            let expected_manifest = record
                .artifacts
                .as_ref()
                .map(|a| a.trainable_variable_manifest.as_slice())
                .unwrap_or(&[]);
            verify_compressed_delta_safetensors(
                &ver_dir.join(DELTA_SAFETENSORS_FILE),
                expected_manifest,
            )?;
        }
        if kind.has_hmem() {
            let hmem_path = ver_dir.join(PROJECT_HMEM_FILE);
            if !hmem_path.is_file() {
                bail!(
                    "cannot activate `{kind}` revision `{target_rev}` on Engine: missing `{PROJECT_HMEM_FILE}` in {}",
                    ver_dir.display()
                );
            }
            verify_engine_hmem_file(
                &hmem_path,
                Some(&record.namespace),
                self.policy.privacy.exclude_secrets,
            )?;
        }

        // 5. Confirm live Engine project activation routed by ArtifactKind BEFORE switching
        // `current/` and marking `Qualified`!
        let engine_url = resolve_engine_url(opts.engine_url.as_deref(), &self.policy)
            .ok_or_else(|| {
                anyhow!(
                    "cannot promote `{kind}` revision `{target_rev}` to Qualified without confirming Engine activation — pass `--engine-url <url>` or set `HANZO_ENGINE_URL`"
                )
            })?;
        let admin_token = resolve_engine_admin_token(opts.admin_token.as_deref(), &self.policy);
        let client = EngineMemoryClient::new(&engine_url, admin_token, &self.policy)?;
        let activation = self
            .activate_revision_on_engine(&client, &ver_dir, &record, "activate")
            .await
            .with_context(|| format!("activating `{kind}` revision `{target_rev}` on Engine"))?;

        // 6. Atomically flip `current/` and persist `Qualified` state.
        let store_dir = self.store_dir(&opts.scope)?;
        atomic_switch_current(&store_dir, &target_rev)?;

        let previous = manifest.active_rev.clone();
        let org_id = record
            .org_id
            .clone()
            .or_else(|| resolve_org_id(None, &self.policy));
        let delta_sha256 = activation
            .delta_sha256
            .clone()
            .or_else(|| record.resolved_delta_sha256().map(String::from));
        manifest.active_rev = Some(target_rev.clone());
        manifest.artifact_kind = Some(kind);
        manifest.delta_sku = activation.delta_sku.clone();
        manifest.delta_sha256 = delta_sha256.clone();
        if manifest.org_id.is_none() && org_id.is_some() {
            manifest.org_id = org_id.clone();
        }
        if let Some(entry) = manifest.find_rev_mut(&target_rev) {
            entry.status = RevisionStatus::Qualified;
            entry.promoted = true;
            entry.artifact_kind = kind;
            entry.delta_sku = activation.delta_sku.clone();
            entry.delta_sha256 = delta_sha256.clone();
            if entry.org_id.is_none() && org_id.is_some() {
                entry.org_id = org_id;
            }
            if activation.engine_mvcc_rev.is_some() {
                entry.engine_mvcc_rev = activation.engine_mvcc_rev;
            }
            if activation.engine_bank_id.is_some() {
                entry.engine_bank_id = activation.engine_bank_id.clone();
            }
            let rev_toml = toml::to_string_pretty(entry).context("updating revision.toml")?;
            atomic_write(&ver_dir.join(REVISION_TOML_FILE), rev_toml.as_bytes())?;
        }
        manifest.events.push(LifecycleEvent {
            timestamp: Utc::now().to_rfc3339(),
            action: "promote".to_string(),
            rev: target_rev.clone(),
            from_rev: previous,
            detail: format!(
                "promoted `{kind}` to Qualified and activated on Engine (learning_api={}, delta_sku={:?}, mvcc_rev={:?}, namespace={})",
                activation.used_learning_api,
                activation.delta_sku,
                activation.engine_mvcc_rev,
                record.namespace
            ),
        });
        self.save_manifest(&opts.scope, &manifest)?;

        Ok(manifest.find_rev(&target_rev).cloned().unwrap_or(record))
    }

    /// Atomically roll back `current/` to a previous verified revision (or pure baseline when
    /// no prior revision exists or `rev = Some("base" | "0")`), confirming Engine runtime
    /// rollback/deactivation routed by `ArtifactKind`.
    pub async fn rollback(&self, opts: RollbackOptions) -> Result<RollbackResult> {
        let mut manifest = self.load_manifest(&opts.scope)?;
        let current_active = manifest.active_rev.clone();
        let active_record = current_active
            .as_deref()
            .and_then(|r| manifest.find_rev(r))
            .cloned();

        let explicit_base = opts
            .rev
            .as_deref()
            .is_some_and(|r| r.eq_ignore_ascii_case("base") || r == "0");

        let target_rev_opt: Option<String> = if explicit_base {
            None
        } else if let Some(r) = opts.rev.as_deref() {
            Some(r.to_string())
        } else {
            let from_events = manifest.events.iter().rev().find_map(|ev| {
                if ev.action == "promote" || ev.action == "rollback" {
                    ev.from_rev
                        .as_deref()
                        .filter(|prev| Some(*prev) != current_active.as_deref())
                        .map(String::from)
                } else {
                    None
                }
            });
            let fallback_promoted = manifest
                .revisions
                .iter()
                .rev()
                .find(|r| {
                    r.promoted
                        && r.status.has_compiled_artifacts()
                        && Some(r.rev.as_str()) != current_active.as_deref()
                })
                .map(|r| r.rev.clone());
            from_events.or(fallback_promoted)
        };

        let store_dir = self.store_dir(&opts.scope)?;
        let project_id = active_record
            .as_ref()
            .filter(|r| !r.project_id.trim().is_empty())
            .map(|r| r.project_id.clone())
            .or_else(|| {
                (!manifest.project_id.trim().is_empty()).then(|| manifest.project_id.clone())
            })
            .unwrap_or_else(|| compute_project_id(&self.project_root));
        let namespace = active_record
            .as_ref()
            .filter(|r| !r.namespace.trim().is_empty())
            .map(|r| r.namespace.clone())
            .unwrap_or_else(|| compute_scope_namespace(&project_id, &opts.scope));
        let active_was_on_engine = active_record
            .as_ref()
            .is_some_and(|r| r.engine_mvcc_rev.is_some() || r.delta_sku.is_some());

        let engine_url = resolve_engine_url(opts.engine_url.as_deref(), &self.policy);
        let admin_token = resolve_engine_admin_token(opts.admin_token.as_deref(), &self.policy);

        match target_rev_opt {
            Some(target_rev) => {
                let mut record = manifest
                    .find_rev(&target_rev)
                    .cloned()
                    .ok_or_else(|| {
                        anyhow!(
                            "rollback target `{target_rev}` not found for scope `{}`",
                            opts.scope
                        )
                    })?;
                let target_ver_dir = self.version_dir(&opts.scope, &target_rev)?;
                let target_kind = record.effective_artifact_kind();
                verify_revision_checksums(&target_ver_dir, &record)?;
                verify_real_identity_digests(
                    record.base_model_sha256.as_deref(),
                    record.tokenizer_sha256.as_deref(),
                    &record.model,
                )?;
                if target_kind.has_delta() {
                    let expected_manifest = record
                        .artifacts
                        .as_ref()
                        .map(|a| a.trainable_variable_manifest.as_slice())
                        .unwrap_or(&[]);
                    verify_compressed_delta_safetensors(
                        &target_ver_dir.join(DELTA_SAFETENSORS_FILE),
                        expected_manifest,
                    )?;
                }

                let mut confirmed_mvcc = None;
                let mut confirmed_sku = record.delta_sku.clone();
                let mut confirmed_sha = record.resolved_delta_sha256().map(String::from);

                if let Some(url) = engine_url.as_deref() {
                    let client = EngineMemoryClient::new(url, admin_token, &self.policy)?;
                    let (mvcc, sku, sha) = self
                        .rollback_engine_to_revision(
                            &client,
                            &target_ver_dir,
                            &record,
                            active_record.as_ref(),
                        )
                        .await?;
                    confirmed_mvcc = mvcc;
                    confirmed_sku = sku;
                    confirmed_sha = sha.or(confirmed_sha);
                } else if active_was_on_engine {
                    bail!(
                        "cannot roll back Engine-activated revision without `--engine-url` or `HANZO_ENGINE_URL`"
                    );
                }

                atomic_switch_current(&store_dir, &target_rev)?;
                record.delta_sku = confirmed_sku.clone();
                record.delta_sha256 = confirmed_sha.clone();
                if let Some(entry) = manifest.find_rev_mut(&target_rev) {
                    entry.delta_sku = confirmed_sku.clone();
                    entry.delta_sha256 = confirmed_sha.clone();
                    if confirmed_mvcc.is_some() {
                        entry.engine_mvcc_rev = confirmed_mvcc;
                    }
                    let rev_toml = toml::to_string_pretty(entry).context("updating revision.toml")?;
                    atomic_write(&target_ver_dir.join(REVISION_TOML_FILE), rev_toml.as_bytes())?;
                }
                manifest.active_rev = Some(target_rev.clone());
                manifest.artifact_kind = Some(target_kind);
                manifest.delta_sku = confirmed_sku.clone();
                manifest.delta_sha256 = confirmed_sha.clone();
                manifest.events.push(LifecycleEvent {
                    timestamp: Utc::now().to_rfc3339(),
                    action: "rollback".to_string(),
                    rev: target_rev,
                    from_rev: current_active.clone(),
                    detail: format!(
                        "rolled back atomically; checksums verified (delta_sku={:?}, engine_mvcc_rev={:?})",
                        confirmed_sku, confirmed_mvcc
                    ),
                });
                self.save_manifest(&opts.scope, &manifest)?;
                Ok(RollbackResult {
                    scope: opts.scope,
                    from_rev: current_active,
                    restored_rev: Some(record),
                    engine_mvcc_rev: confirmed_mvcc,
                    delta_sku: confirmed_sku,
                    delta_sha256: confirmed_sha,
                    unmounted_delta: false,
                    baseline_restored: false,
                })
            }
            None => {
                if current_active.is_none() {
                    bail!(
                        "no active revision available to roll back for scope `{}`",
                        opts.scope
                    );
                }
                let mut confirmed_mvcc = None;
                let mut unmounted_delta = false;
                if let Some(url) = engine_url.as_deref() {
                    let client = EngineMemoryClient::new(url, admin_token, &self.policy)?;
                    let (mvcc, unmounted) = self
                        .deactivate_engine_to_baseline(
                            &client,
                            &project_id,
                            &namespace,
                            active_record
                                .as_ref()
                                .and_then(|r| r.org_id.as_deref())
                                .or(manifest.org_id.as_deref()),
                            active_record.as_ref(),
                        )
                        .await?;
                    confirmed_mvcc = mvcc;
                    unmounted_delta = unmounted;
                } else if active_was_on_engine {
                    bail!(
                        "cannot roll back Engine-activated revision to baseline without `--engine-url` or `HANZO_ENGINE_URL`"
                    );
                }

                remove_current_pointer(&store_dir)?;
                manifest.active_rev = None;
                manifest.artifact_kind = None;
                manifest.delta_sku = None;
                manifest.delta_sha256 = None;
                manifest.events.push(LifecycleEvent {
                    timestamp: Utc::now().to_rfc3339(),
                    action: "rollback".to_string(),
                    rev: "base".to_string(),
                    from_rev: current_active.clone(),
                    detail: format!(
                        "rolled back to pure baseline (unmounted_delta={unmounted_delta}, engine_mvcc_rev={:?})",
                        confirmed_mvcc
                    ),
                });
                self.save_manifest(&opts.scope, &manifest)?;
                Ok(RollbackResult {
                    scope: opts.scope,
                    from_rev: current_active,
                    restored_rev: None,
                    engine_mvcc_rev: confirmed_mvcc,
                    delta_sku: None,
                    delta_sha256: None,
                    unmounted_delta,
                    baseline_restored: true,
                })
            }
        }
    }

    /// Read revision history and lifecycle audit log for `scope`.
    pub fn history(&self, scope: &WeightScope) -> Result<HistoryReport> {
        let manifest = self.load_manifest(scope)?;
        Ok(HistoryReport {
            scope: scope.clone(),
            active_rev: manifest.active_rev,
            revisions: manifest.revisions,
            events: manifest.events,
        })
    }

    /// Inspect project learning and weights status for `scope` (read-only: never mutates disk).
    pub fn status(&self, scope: &WeightScope) -> Result<LearningStatus> {
        let manifest = self.load_manifest(scope)?;
        let base_dir = self.base_weights_dir()?;
        let (facts, experiences) = self.collect_scoped_evidence(scope)?;
        let project_id = if !manifest.project_id.trim().is_empty() {
            manifest.project_id.clone()
        } else {
            compute_project_id(&self.project_root)
        };
        let namespace = compute_scope_namespace(&project_id, scope);
        let org_id = manifest
            .org_id
            .clone()
            .or_else(|| resolve_org_id(None, &self.policy));

        let active_record = manifest
            .active_rev
            .as_deref()
            .and_then(|id| manifest.find_rev(id));
        let active_status = active_record.map(|r| r.status);
        let active_artifact_kind = active_record
            .map(RevisionRecord::effective_artifact_kind)
            .or(manifest.artifact_kind);
        let active_delta_sku = active_record
            .and_then(|r| r.delta_sku.clone())
            .or_else(|| manifest.delta_sku.clone());
        let active_delta_sha256 = active_record
            .and_then(|r| r.resolved_delta_sha256().map(String::from))
            .or_else(|| manifest.delta_sha256.clone());
        let active_eval_passed = active_record
            .and_then(|r| r.eval_receipt.as_ref())
            .map(|r| r.passed);
        let active_eval_outcome = active_record
            .and_then(|r| r.eval_receipt.as_ref())
            .map(|r| r.outcome);
        let engine_mvcc_rev = active_record.and_then(|r| r.engine_mvcc_rev);

        let pending_revisions = manifest
            .revisions
            .iter()
            .filter(|r| matches!(r.status, RevisionStatus::Pending | RevisionStatus::Compiling))
            .count();
        let compiled_revisions = manifest
            .revisions
            .iter()
            .filter(|r| matches!(r.status, RevisionStatus::Compiled | RevisionStatus::Evaluated))
            .count();
        let promoted_revisions = manifest
            .revisions
            .iter()
            .filter(|r| r.status == RevisionStatus::Qualified)
            .count();

        Ok(LearningStatus {
            project_root: self.project_root.display().to_string(),
            org_id,
            project_id,
            namespace,
            enabled: self.policy.enabled,
            model: self.policy.model.clone(),
            mode: self.policy.mode.as_str().to_string(),
            scope: scope.clone(),
            weights_dir: self.policy.weights_dir.clone(),
            gitignored: is_hanzo_gitignored(&self.project_root),
            active_rev: manifest.active_rev,
            active_status,
            active_artifact_kind,
            active_delta_sku,
            active_delta_sha256,
            active_eval_passed,
            active_eval_outcome,
            engine_mvcc_rev,
            total_revisions: manifest.revisions.len(),
            pending_revisions,
            compiled_revisions,
            promoted_revisions,
            verified_facts: facts.len(),
            verified_experiences: experiences.len(),
            agent_scopes: list_agent_scopes(&base_dir),
            disk_bytes: dir_disk_usage(&base_dir),
            max_weights_bytes: self.policy.max_weights_bytes(),
            require_eval: self.policy.require_eval,
            auto_compile: self.policy.auto_compile,
            auto_promote: self.policy.auto_promote.as_str().to_string(),
            upload_weights: self.policy.privacy.upload_weights,
            upload_experiences: self.policy.privacy.upload_experiences,
            exclude_secrets: self.policy.privacy.exclude_secrets,
        })
    }

    pub(super) fn collect_scoped_evidence(
        &self,
        scope: &WeightScope,
    ) -> Result<(Vec<MemoryFact>, Vec<ExperienceEvent>)> {
        let all_facts = self.memory.load_facts(None)?;
        let all_exps = self.memory.load_experiences(None)?;

        let facts: Vec<MemoryFact> = all_facts
            .into_iter()
            .filter(|f| f.verified && f.provenance.is_verified() && &f.scope == scope)
            .collect();

        let experiences: Vec<ExperienceEvent> = all_exps
            .into_iter()
            .filter(|e| {
                if !e.verified || !e.provenance.is_verified() {
                    return false;
                }
                if &e.scope == scope {
                    return true;
                }
                *scope == WeightScope::Project
                    && self.policy.scope.share_verified_experiences
                    && matches!(e.scope, WeightScope::Agent(_))
            })
            .collect();

        Ok((facts, experiences))
    }
}
