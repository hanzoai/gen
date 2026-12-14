//! Atomic `.hanzo/weights/` lifecycle: compile, eval, promote, history, rollback,
//! provenance binding, and per-agent scope isolation.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use chrono::Utc;
use serde_json::json;

pub use super::format::{
    dir_disk_usage, encode_safetensors, verify_revision_checksums, verify_safetensors,
    ArtifactChecksums, CompileOptions, EvalCheck, EvalReceipt, HistoryReport, LearningStatus,
    LifecycleEvent, RevisionRecord, WeightsManifest, DEFAULT_EVAL_THRESHOLD, HMEM_MAGIC,
    KNOWLEDGE_SAFETENSORS_FILE, MANIFEST_SCHEMA_VERSION, MANIFEST_TOML_FILE, PROJECT_HMEM_FILE,
    REVISION_TOML_FILE, SKILLS_SAFETENSORS_FILE,
};
use super::format::{
    atomic_switch_current, canonical_digest, capture_git_rev, decode_hmem,
    derive_projection_weights, encode_hmem, list_agent_scopes, sha256_bytes, validate_rev_name,
    HmemPayload,
};
use super::memory::{ExperienceEvent, MemoryFact, MemoryStore};
use super::policy::{
    atomic_write, compute_project_id, ensure_hanzo_gitignore, is_hanzo_gitignored, LearningPolicy,
    WeightScope,
};
use super::redact::{contains_secret, detect_policy_mutation, LearningError};

/// Manages `.hanzo/weights/` and `.hanzo/weights/agents/<role>/` atomic lifecycle.
#[derive(Debug, Clone)]
pub struct WeightsManager {
    project_root: PathBuf,
    policy: LearningPolicy,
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
            return Ok(WeightsManifest::empty(
                compute_project_id(&self.project_root),
                self.policy.model.clone(),
                scope.clone(),
            ));
        }
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let manifest: WeightsManifest =
            toml::from_str(&raw).with_context(|| format!("parsing {}", path.display()))?;
        Ok(manifest)
    }

    fn save_manifest(&self, scope: &WeightScope, manifest: &WeightsManifest) -> Result<()> {
        let path = self.manifest_path(scope)?;
        let rendered = toml::to_string_pretty(manifest).context("serializing manifest.toml")?;
        atomic_write(&path, rendered.as_bytes())
    }

    /// Compile verified working memory and experiences for `opts.scope` into a new
    /// immutable snapshot under `versions/<rev>/`.
    ///
    /// Does NOT touch `current/` — promotion happens exclusively through [`Self::promote`]
    /// after verification passes (when `require_eval = true`).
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
        let project_id = compute_project_id(&self.project_root);
        let git_rev = capture_git_rev(&self.project_root);
        let base_model_sha256 = opts
            .base_model_sha256
            .or_else(|| std::env::var("HANZO_ZEN7_BASE_SHA256").ok().filter(|s| !s.trim().is_empty()))
            .unwrap_or_else(|| canonical_digest("base-model", &self.policy.model));
        let tokenizer_sha256 = opts
            .tokenizer_sha256
            .or_else(|| std::env::var("HANZO_ZEN7_TOKENIZER_SHA256").ok().filter(|s| !s.trim().is_empty()))
            .unwrap_or_else(|| canonical_digest("tokenizer", &self.policy.model));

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

        let engine_url = opts
            .engine_url
            .or_else(|| std::env::var("HANZO_ENGINE_URL").ok().filter(|s| !s.trim().is_empty()));
        let compiler = match engine_url.as_deref() {
            Some(url) => {
                self.policy.ensure_endpoint_allowed(url)?;
                match self
                    .try_engine_compile(url, &project_id, &opts.scope, &rev, &facts, &experiences)
                    .await
                {
                    Ok(true) => format!("hanzo-engine:{}/v1/memory/banks", url.trim_end_matches('/')),
                    Ok(false) | Err(_) => "offline-staging".to_string(),
                }
            }
            None => "offline-staging".to_string(),
        };

        let hmem_payload = HmemPayload {
            version: 1,
            model: self.policy.model.clone(),
            project_id: project_id.clone(),
            scope: opts.scope.clone(),
            revision: rev.clone(),
            git_rev: git_rev.clone(),
            base_model_sha256: base_model_sha256.clone(),
            tokenizer_sha256: tokenizer_sha256.clone(),
            memory_engram: self.policy.memory.engram,
            memory_compressed_deltas: self.policy.memory.compressed_deltas,
            memory_lora: self.policy.memory.lora,
            evidence_ids: evidence_ids.clone(),
            facts: facts.clone(),
            experiences: experiences.clone(),
        };
        let hmem_bytes = encode_hmem(&hmem_payload)?;

        let mut knowledge_meta = BTreeMap::new();
        knowledge_meta.insert("format".to_string(), "hanzo-engram-delta".to_string());
        knowledge_meta.insert("model".to_string(), self.policy.model.clone());
        knowledge_meta.insert("project_id".to_string(), project_id.clone());
        knowledge_meta.insert("revision".to_string(), rev.clone());
        knowledge_meta.insert("scope".to_string(), opts.scope.as_canonical());
        knowledge_meta.insert("base_model_sha256".to_string(), base_model_sha256.clone());
        knowledge_meta.insert("tokenizer_sha256".to_string(), tokenizer_sha256.clone());
        knowledge_meta.insert("git_rev".to_string(), git_rev.clone());
        knowledge_meta.insert("evidence_count".to_string(), evidence_ids.len().to_string());
        let knowledge_bytes = encode_safetensors(
            "engram.project_memory",
            &derive_projection_weights(&rev_seed, "knowledge", facts.len().max(1) * 16),
            knowledge_meta,
        )?;

        let mut skills_meta = BTreeMap::new();
        skills_meta.insert("format".to_string(), "hanzo-skill-adapter".to_string());
        skills_meta.insert("model".to_string(), self.policy.model.clone());
        skills_meta.insert("project_id".to_string(), project_id.clone());
        skills_meta.insert("revision".to_string(), rev.clone());
        skills_meta.insert("scope".to_string(), opts.scope.as_canonical());
        skills_meta.insert("base_model_sha256".to_string(), base_model_sha256.clone());
        skills_meta.insert("lora_enabled".to_string(), self.policy.memory.lora.to_string());
        skills_meta.insert(
            "compressed_deltas".to_string(),
            self.policy.memory.compressed_deltas.to_string(),
        );
        let skills_bytes = encode_safetensors(
            "skills.delta_adapter",
            &derive_projection_weights(&rev_seed, "skills", experiences.len().max(1) * 16),
            skills_meta,
        )?;

        let total_bytes =
            (hmem_bytes.len() + knowledge_bytes.len() + skills_bytes.len()) as u64;
        if limit_bytes > 0 && current_bytes.saturating_add(total_bytes) > limit_bytes {
            return Err(LearningError::BudgetExceeded {
                current_bytes: current_bytes.saturating_add(total_bytes),
                limit_bytes,
            }
            .into());
        }

        let artifacts = ArtifactChecksums {
            project_hmem_sha256: sha256_bytes(&hmem_bytes),
            knowledge_safetensors_sha256: sha256_bytes(&knowledge_bytes),
            skills_safetensors_sha256: sha256_bytes(&skills_bytes),
            total_bytes,
        };

        let record = RevisionRecord {
            rev: rev.clone(),
            created_at: created_at.clone(),
            model: self.policy.model.clone(),
            base_model_sha256,
            tokenizer_sha256,
            project_id,
            git_rev,
            scope: opts.scope.clone(),
            compiler,
            evidence_ids,
            fact_count: facts.len(),
            experience_count: experiences.len(),
            artifacts,
            eval_receipt: None,
            parent_rev: manifest.active_rev.clone(),
            promoted: false,
        };

        ensure_hanzo_gitignore(&self.project_root)?;
        std::fs::create_dir_all(&versions_dir)
            .with_context(|| format!("creating {}", versions_dir.display()))?;

        let nonce: u64 = rand::random();
        let staging_dir = versions_dir.join(format!(".staging.{rev}.{nonce:016x}"));
        std::fs::create_dir_all(&staging_dir)
            .with_context(|| format!("creating {}", staging_dir.display()))?;

        let write_result = (|| -> Result<()> {
            std::fs::write(staging_dir.join(PROJECT_HMEM_FILE), &hmem_bytes)?;
            std::fs::write(staging_dir.join(KNOWLEDGE_SAFETENSORS_FILE), &knowledge_bytes)?;
            std::fs::write(staging_dir.join(SKILLS_SAFETENSORS_FILE), &skills_bytes)?;
            let rev_toml =
                toml::to_string_pretty(&record).context("serializing revision.toml")?;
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

        manifest.revisions.push(record.clone());
        manifest.events.push(LifecycleEvent {
            timestamp: created_at,
            action: "compile".to_string(),
            rev: rev.clone(),
            from_rev: record.parent_rev.clone(),
            detail: format!(
                "compiled {} facts and {} experiences via {}",
                record.fact_count, record.experience_count, record.compiler
            ),
        });
        self.save_manifest(&opts.scope, &manifest)?;
        Ok(record)
    }

    /// Evaluate a compiled revision (defaults to the most recent revision in `scope`)
    /// and record a cryptographic [`EvalReceipt`] gating promotion.
    pub fn eval(&self, rev: Option<&str>, scope: &WeightScope) -> Result<EvalReceipt> {
        let mut manifest = self.load_manifest(scope)?;
        let target_rev = match rev {
            Some(r) => r.to_string(),
            None => manifest
                .revisions
                .last()
                .map(|r| r.rev.clone())
                .ok_or_else(|| anyhow!("no compiled revisions found for scope `{scope}`"))?,
        };
        let record = manifest
            .find_rev(&target_rev)
            .cloned()
            .ok_or_else(|| anyhow!("revision `{target_rev}` not found for scope `{scope}`"))?;
        let ver_dir = self.version_dir(scope, &target_rev)?;

        let mut checks = Vec::new();

        // 1. SHA-256 artifact integrity.
        checks.push(match verify_revision_checksums(&ver_dir, &record) {
            Ok(()) => EvalCheck {
                name: "checksum_integrity".to_string(),
                passed: true,
                score: 1.0,
                detail: "SHA-256 verified for project.hmem, knowledge.safetensors, skills.safetensors"
                    .to_string(),
            },
            Err(e) => EvalCheck {
                name: "checksum_integrity".to_string(),
                passed: false,
                score: 0.0,
                detail: format!("{e}"),
            },
        });

        // 2. Safetensors framing + Zen 7 metadata binding.
        let st_check = (|| -> Result<()> {
            verify_safetensors(&ver_dir.join(KNOWLEDGE_SAFETENSORS_FILE), &record.model)?;
            verify_safetensors(&ver_dir.join(SKILLS_SAFETENSORS_FILE), &record.model)?;
            Ok(())
        })();
        checks.push(match st_check {
            Ok(()) => EvalCheck {
                name: "safetensors_format".to_string(),
                passed: true,
                score: 1.0,
                detail: format!("valid Safetensors framing bound to model `{}`", record.model),
            },
            Err(e) => EvalCheck {
                name: "safetensors_format".to_string(),
                passed: false,
                score: 0.0,
                detail: format!("{e}"),
            },
        });

        // 3. `.hmem` decode & secret hygiene.
        let decoded_hmem = decode_hmem(&ver_dir.join(PROJECT_HMEM_FILE));
        let hygiene = match &decoded_hmem {
            Ok(payload) => {
                let leaked = payload.facts.iter().any(|f| contains_secret(&f.text))
                    || payload.experiences.iter().any(|e| {
                        contains_secret(&e.summary)
                            || e.command.as_deref().is_some_and(contains_secret)
                    });
                if leaked {
                    Err(anyhow!("secret pattern detected inside project.hmem"))
                } else {
                    Ok(())
                }
            }
            Err(e) => Err(anyhow!("corrupt project.hmem: {e}")),
        };
        checks.push(match hygiene {
            Ok(()) => EvalCheck {
                name: "secret_hygiene".to_string(),
                passed: true,
                score: 1.0,
                detail: "zero secret patterns detected in compiled memory bank".to_string(),
            },
            Err(e) => EvalCheck {
                name: "secret_hygiene".to_string(),
                passed: false,
                score: 0.0,
                detail: format!("{e}"),
            },
        });

        // 4. Provenance binding & untrusted tool-output policy isolation.
        let prov_ok = record.base_model_sha256.len() == 64
            && record.tokenizer_sha256.len() == 64
            && !record.project_id.is_empty()
            && !record.evidence_ids.is_empty()
            && decoded_hmem.as_ref().is_ok_and(|p| {
                p.facts
                    .iter()
                    .all(|f| f.verified && f.provenance.is_verified())
                    && p.experiences.iter().all(|e| {
                        e.verified
                            && (!e.provenance.is_untrusted()
                                || detect_policy_mutation(&e.summary).is_none())
                    })
            });
        checks.push(EvalCheck {
            name: "provenance_binding".to_string(),
            passed: prov_ok,
            score: if prov_ok { 1.0 } else { 0.0 },
            detail: if prov_ok {
                format!(
                    "bound to base_model={}.. tokenizer={}.. ({} evidence items)",
                    &record.base_model_sha256[..12],
                    &record.tokenizer_sha256[..12],
                    record.evidence_ids.len()
                )
            } else {
                "missing provenance digests or unverified evidence in revision".to_string()
            },
        });

        // 5. Working memory recall coverage against verified facts in scope.
        let (expected_facts, _) = self.collect_scoped_evidence(scope)?;
        let recall_score = match &decoded_hmem {
            Ok(payload) => {
                if expected_facts.is_empty() {
                    if payload.evidence_ids.is_empty() { 0.0 } else { 1.0 }
                } else {
                    let compiled_ids: std::collections::HashSet<&str> =
                        payload.facts.iter().map(|f| f.id.as_str()).collect();
                    let matched = expected_facts
                        .iter()
                        .filter(|f| compiled_ids.contains(f.id.as_str()))
                        .count();
                    matched as f64 / expected_facts.len() as f64
                }
            }
            Err(_) => 0.0,
        };
        checks.push(EvalCheck {
            name: "working_memory_recall".to_string(),
            passed: recall_score >= DEFAULT_EVAL_THRESHOLD,
            score: recall_score,
            detail: format!("recall ratio {:.2}%", recall_score * 100.0),
        });

        // 6. Disk budget compliance.
        let base_dir = self.base_weights_dir()?;
        let disk_bytes = dir_disk_usage(&base_dir);
        let limit_bytes = self.policy.max_weights_bytes();
        let budget_ok = limit_bytes == 0 || disk_bytes <= limit_bytes;
        checks.push(EvalCheck {
            name: "budget_compliance".to_string(),
            passed: budget_ok,
            score: if budget_ok { 1.0 } else { 0.0 },
            detail: format!("{} bytes used / {} bytes budget", disk_bytes, limit_bytes),
        });

        let all_passed = checks.iter().all(|c| c.passed);
        let score = checks.iter().map(|c| c.score).sum::<f64>() / checks.len() as f64;
        let passed = all_passed && score >= DEFAULT_EVAL_THRESHOLD;
        let evaluated_at = Utc::now().to_rfc3339();
        let passed_count = checks.iter().filter(|c| c.passed).count();
        let summary = format!(
            "{} ({passed_count}/{} checks passed, score {:.2})",
            if passed { "PASS" } else { "FAIL" },
            checks.len(),
            score
        );

        let receipt_seed = serde_json::to_string(&json!({
            "rev": target_rev,
            "evaluated_at": evaluated_at,
            "passed": passed,
            "score": score,
            "checks": checks,
            "artifacts": record.artifacts,
        }))
        .unwrap_or_default();
        let receipt = EvalReceipt {
            rev: target_rev.clone(),
            evaluated_at: evaluated_at.clone(),
            passed,
            score,
            threshold: DEFAULT_EVAL_THRESHOLD,
            checks,
            summary: summary.clone(),
            receipt_sha256: sha256_bytes(receipt_seed.as_bytes()),
        };

        if let Some(entry) = manifest.find_rev_mut(&target_rev) {
            entry.eval_receipt = Some(receipt.clone());
            let rev_toml =
                toml::to_string_pretty(entry).context("serializing evaluated revision.toml")?;
            atomic_write(&ver_dir.join(REVISION_TOML_FILE), rev_toml.as_bytes())?;
        }
        manifest.events.push(LifecycleEvent {
            timestamp: evaluated_at,
            action: "eval".to_string(),
            rev: target_rev,
            from_rev: None,
            detail: summary,
        });
        self.save_manifest(scope, &manifest)?;
        Ok(receipt)
    }

    /// Atomically promote a compiled revision to `current/`.
    ///
    /// Enforces `policy.require_eval = true`: refuses to promote revisions that have not
    /// been evaluated or failed evaluation. Always verifies artifact SHA-256 checksums.
    pub fn promote(
        &self,
        rev: Option<&str>,
        scope: &WeightScope,
        force: bool,
    ) -> Result<RevisionRecord> {
        let mut manifest = self.load_manifest(scope)?;
        let target_rev = match rev {
            Some(r) => r.to_string(),
            None => manifest
                .revisions
                .last()
                .map(|r| r.rev.clone())
                .ok_or_else(|| anyhow!("no compiled revisions found for scope `{scope}`"))?,
        };
        let record = manifest
            .find_rev(&target_rev)
            .cloned()
            .ok_or_else(|| anyhow!("revision `{target_rev}` not found for scope `{scope}`"))?;

        if self.policy.require_eval {
            match &record.eval_receipt {
                Some(receipt) if receipt.passed => {}
                Some(receipt) => {
                    return Err(LearningError::EvalRequired {
                        rev: target_rev,
                        reason: format!("eval failed ({})", receipt.summary),
                    }
                    .into());
                }
                None => {
                    return Err(LearningError::EvalRequired {
                        rev: target_rev,
                        reason: "revision has not been evaluated yet; run `hanzo weights eval` first"
                            .to_string(),
                    }
                    .into());
                }
            }
        } else if !force && record.eval_receipt.as_ref().is_some_and(|r| !r.passed) {
            return Err(LearningError::EvalRequired {
                rev: target_rev,
                reason: "eval failed; pass `--force` only when require_eval = false".to_string(),
            }
            .into());
        }

        let ver_dir = self.version_dir(scope, &target_rev)?;
        verify_revision_checksums(&ver_dir, &record)?;

        let store_dir = self.store_dir(scope)?;
        atomic_switch_current(&store_dir, &target_rev)?;

        let previous = manifest.active_rev.clone();
        manifest.active_rev = Some(target_rev.clone());
        if let Some(entry) = manifest.find_rev_mut(&target_rev) {
            entry.promoted = true;
            let rev_toml = toml::to_string_pretty(entry).context("updating revision.toml")?;
            atomic_write(&ver_dir.join(REVISION_TOML_FILE), rev_toml.as_bytes())?;
        }
        manifest.events.push(LifecycleEvent {
            timestamp: Utc::now().to_rfc3339(),
            action: "promote".to_string(),
            rev: target_rev.clone(),
            from_rev: previous,
            detail: if force {
                "promoted atomically (--force)".to_string()
            } else {
                "promoted atomically after verified eval".to_string()
            },
        });
        self.save_manifest(scope, &manifest)?;

        Ok(manifest.find_rev(&target_rev).cloned().unwrap_or(record))
    }

    /// Atomically roll back `current/` to a previous revision (or the specified `rev`),
    /// restoring the previous snapshot byte-for-byte after verifying its SHA-256 checksums.
    pub fn rollback(&self, rev: Option<&str>, scope: &WeightScope) -> Result<RevisionRecord> {
        let mut manifest = self.load_manifest(scope)?;
        let current_active = manifest.active_rev.clone();

        let target_rev = match rev {
            Some(r) => r.to_string(),
            None => {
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
                    .find(|r| r.promoted && Some(r.rev.as_str()) != current_active.as_deref())
                    .map(|r| r.rev.clone());

                from_events.or(fallback_promoted).ok_or_else(|| {
                    anyhow!(
                        "no previous promoted revision available to roll back to for scope `{scope}`"
                    )
                })?
            }
        };

        let record = manifest
            .find_rev(&target_rev)
            .cloned()
            .ok_or_else(|| anyhow!("rollback target `{target_rev}` not found for scope `{scope}`"))?;

        let ver_dir = self.version_dir(scope, &target_rev)?;
        verify_revision_checksums(&ver_dir, &record)?;

        let store_dir = self.store_dir(scope)?;
        atomic_switch_current(&store_dir, &target_rev)?;

        manifest.active_rev = Some(target_rev.clone());
        manifest.events.push(LifecycleEvent {
            timestamp: Utc::now().to_rfc3339(),
            action: "rollback".to_string(),
            rev: target_rev,
            from_rev: current_active,
            detail: "rolled back atomically; checksums verified".to_string(),
        });
        self.save_manifest(scope, &manifest)?;
        Ok(record)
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

        let active_eval_passed = manifest
            .active_rev
            .as_deref()
            .and_then(|id| manifest.find_rev(id))
            .and_then(|r| r.eval_receipt.as_ref())
            .map(|r| r.passed);

        let pending_revisions = manifest
            .revisions
            .iter()
            .filter(|r| Some(r.rev.as_str()) != manifest.active_rev.as_deref() && !r.promoted)
            .count();

        Ok(LearningStatus {
            project_root: self.project_root.display().to_string(),
            project_id: compute_project_id(&self.project_root),
            enabled: self.policy.enabled,
            model: self.policy.model.clone(),
            mode: self.policy.mode.as_str().to_string(),
            scope: scope.clone(),
            weights_dir: self.policy.weights_dir.clone(),
            gitignored: is_hanzo_gitignored(&self.project_root),
            active_rev: manifest.active_rev,
            active_eval_passed,
            total_revisions: manifest.revisions.len(),
            pending_revisions,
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

    /// Collect strictly verified facts and experiences for `scope` without leaking
    /// private agent memories across scope boundaries.
    fn collect_scoped_evidence(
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

    async fn try_engine_compile(
        &self,
        engine_url: &str,
        project_id: &str,
        scope: &WeightScope,
        rev: &str,
        facts: &[MemoryFact],
        experiences: &[ExperienceEvent],
    ) -> Result<bool> {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(2))
            .timeout(Duration::from_secs(10))
            .no_proxy()
            .build()
            .context("building local engine compiler client")?;

        let endpoint = format!("{}/v1/memory/banks", engine_url.trim_end_matches('/'));
        let body = json!({
            "project_id": project_id,
            "model": self.policy.model,
            "revision": rev,
            "scope": scope.as_canonical(),
            "memory": {
                "engram": self.policy.memory.engram,
                "compressed_deltas": self.policy.memory.compressed_deltas,
                "lora": self.policy.memory.lora,
            },
            "yield_to_inference": self.policy.budget.yield_to_inference,
            "facts": facts,
            "experiences": experiences,
        });

        let resp = client.post(&endpoint).json(&body).send().await?;
        Ok(resp.status().is_success())
    }
}
