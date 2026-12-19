//! Structural, identity, and Engine generated-answer evaluation for compiled Zen 7 revisions.
//!
//! Structural checks ALONE NEVER produce [`EvalOutcome::Passed`]! Verified generated-answer
//! evaluation through `hanzo-engine` (baseline vs mounted on project probes, zero cross-project
//! leakage on another project's namespace, and rollback restoration) is mandatory before
//! promotion to `Qualified`.

use anyhow::{anyhow, bail, Context, Result};
use chrono::Utc;

use super::compiler::{
    resolve_engine_admin_token, resolve_engine_url, CompilerReceipt, EngineMemoryClient,
};
use super::format::{
    dir_disk_usage, render_checksums_sha256, sha256_bytes, verify_compressed_delta_safetensors,
    verify_engine_hmem_file, verify_real_identity_digests, verify_revision_checksums,
    ArtifactKind, EvalCheck, EvalOptions, EvalOutcome, EvalProbe, EvalReceipt,
    LifecycleEvent, RevisionRecord, RevisionStatus, WeightsManifest, CHECKSUMS_SHA256_FILE,
    COMPILER_RECEIPT_FILE, DEFAULT_EVAL_THRESHOLD, DELTA_SAFETENSORS_FILE, EVAL_PROBES_REL,
    EVAL_RECEIPT_FILE, PROJECT_HMEM_FILE, REVISION_TOML_FILE,
};
use super::eval_receipt_v2::build_eval_receipt;
use super::policy::{atomic_write, WeightScope};
use super::redact::contains_secret;
use super::runtime::{verify_engine_identity_matches, EngineLearningIdentity};
use super::weights::WeightsManager;

impl WeightsManager {
    /// Evaluate a compiled revision via structural checks AND real Engine generated-answer
    /// evaluation (baseline vs mounted on project probes, zero cross-project leakage, and
    /// rollback restoration).
    ///
    /// Structural checks ALONE NEVER produce [`EvalOutcome::Passed`]!
    pub async fn eval(&self, opts: EvalOptions) -> Result<EvalReceipt> {
        self.eval_with_thresholds(
            opts,
            super::eval_receipt_v2::HostContentionThresholds::from_env(),
        )
        .await
    }

    pub async fn eval_with_thresholds(
        &self,
        opts: EvalOptions,
        contention_thresholds: super::eval_receipt_v2::HostContentionThresholds,
    ) -> Result<EvalReceipt> {
        self.policy.ensure_updates_allowed()?;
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
            .ok_or_else(|| {
                anyhow!(
                    "revision `{target_rev}` not found for scope `{}`",
                    opts.scope
                )
            })?;

        self.corrections().ensure_evidence_active(&record.evidence_ids)?;

        // Pending / Compiling / Failed / Invalid revisions have no usable compiled artifacts.
        if !record.status.has_compiled_artifacts() {
            let is_pending = matches!(
                record.status,
                RevisionStatus::Pending | RevisionStatus::Compiling
            );
            let outcome = if is_pending {
                EvalOutcome::Pending
            } else {
                EvalOutcome::Failed
            };
            let detail = format!(
                "revision is `{}` ({})",
                record.status,
                record
                    .pending_reason
                    .as_deref()
                    .unwrap_or(if is_pending { "awaiting compiler" } else { "failed/invalid" })
            );
            let checks = vec![EvalCheck {
                name: "compiled_artifacts".to_string(),
                passed: false,
                score: 0.0,
                detail,
            }];
            let receipt = build_eval_receipt(
                &target_rev,
                outcome,
                0.0,
                checks,
                &record.artifacts,
                false,
                None,
            );
            if let Some(entry) = manifest.find_rev_mut(&target_rev) {
                entry.eval_receipt = Some(receipt.clone());
            }
            if is_pending {
                manifest.events.push(LifecycleEvent {
                    timestamp: receipt.evaluated_at.clone(),
                    action: "eval".to_string(),
                    rev: target_rev,
                    from_rev: None,
                    detail: receipt.summary.clone(),
                });
            }
            self.save_manifest(&opts.scope, &manifest)?;
            return Ok(receipt);
        }

        let ver_dir = self.version_dir(&opts.scope, &target_rev)?;
        let kind = record.effective_artifact_kind();
        let mut checks = Vec::new();
        let mut structural_failed = false;

        // 1. SHA-256 artifact & checksums.sha256 integrity.
        let checksum_ok = verify_revision_checksums(&ver_dir, &record);
        if checksum_ok.is_err() {
            structural_failed = true;
        }
        checks.push(match checksum_ok {
            Ok(()) => EvalCheck {
                name: "checksum_integrity".to_string(),
                passed: true,
                score: 1.0,
                detail: format!(
                    "SHA-256 verified for `{kind}` revision artifacts, compiler_receipt.json, and checksums.sha256"
                ),
            },
            Err(e) => EvalCheck {
                name: "checksum_integrity".to_string(),
                passed: false,
                score: 0.0,
                detail: format!("{e}"),
            },
        });

        // 2. Artifact binary framing check routed by ArtifactKind.
        if kind.has_delta() {
            let expected_manifest = record
                .artifacts
                .as_ref()
                .map(|a| a.trainable_variable_manifest.as_slice())
                .unwrap_or(&[]);
            let delta_check = verify_compressed_delta_safetensors(
                &ver_dir.join(DELTA_SAFETENSORS_FILE),
                expected_manifest,
            );
            if delta_check.is_err() {
                structural_failed = true;
            }
            checks.push(match delta_check {
                Ok(mods) => EvalCheck {
                    name: "compressed_delta_format".to_string(),
                    passed: true,
                    score: 1.0,
                    detail: format!(
                        "verified CompressedDeltaBundle ({} trainable modules)",
                        mods.len()
                    ),
                },
                Err(e) => EvalCheck {
                    name: "compressed_delta_format".to_string(),
                    passed: false,
                    score: 0.0,
                    detail: format!("{e}"),
                },
            });
        } else {
            let hmem_check = verify_engine_hmem_file(
                &ver_dir.join(PROJECT_HMEM_FILE),
                Some(&record.namespace),
                self.policy.privacy.exclude_secrets,
            );
            if hmem_check.is_err() {
                structural_failed = true;
            }
            checks.push(match hmem_check {
                Ok(hdr) => EvalCheck {
                    name: "hmem_bank_format".to_string(),
                    passed: true,
                    score: 1.0,
                    detail: format!("verified HmemMemoryBank `{}`", hdr.bank_id),
                },
                Err(e) => EvalCheck {
                    name: "hmem_bank_format".to_string(),
                    passed: false,
                    score: 0.0,
                    detail: format!("{e}"),
                },
            });
        }

        // 3. Real base-model & tokenizer identity binding (rejects None & synthetic name hashes).
        let id_check = verify_real_identity_digests(
            record.base_model_sha256.as_deref(),
            record.tokenizer_sha256.as_deref(),
            &record.model,
        );
        if id_check.is_err() || record.evidence_ids.is_empty() || record.project_id.is_empty() {
            structural_failed = true;
        }
        checks.push(match id_check {
            Ok(()) if !record.evidence_ids.is_empty() && !record.project_id.is_empty() => {
                EvalCheck {
                    name: "identity_binding".to_string(),
                    passed: true,
                    score: 1.0,
                    detail: format!(
                        "bound to real base={}.. tokenizer={}.. ({} evidence items)",
                        &record.base_model_sha256.as_deref().unwrap_or("")[..12],
                        &record.tokenizer_sha256.as_deref().unwrap_or("")[..12],
                        record.evidence_ids.len()
                    ),
                }
            }
            Ok(()) => EvalCheck {
                name: "identity_binding".to_string(),
                passed: false,
                score: 0.0,
                detail: "missing project_id or evidence_ids".to_string(),
            },
            Err(e) => EvalCheck {
                name: "identity_binding".to_string(),
                passed: false,
                score: 0.0,
                detail: format!("{e}"),
            },
        });

        // 4. Secret hygiene & .hmem namespace isolation check (when .hmem is present).
        let hygiene = (|| -> Result<Option<CompilerReceipt>> {
            let receipt_raw = std::fs::read_to_string(ver_dir.join(COMPILER_RECEIPT_FILE))
                .context("reading compiler_receipt.json")?;
            if self.policy.privacy.exclude_secrets && contains_secret(&receipt_raw) {
                bail!("secret pattern detected in compiler_receipt.json");
            }
            let parsed: CompilerReceipt = serde_json::from_str(&receipt_raw)
                .context("parsing compiler_receipt.json")?;
            let hmem_path = ver_dir.join(PROJECT_HMEM_FILE);
            if kind.has_hmem() || hmem_path.is_file() {
                verify_engine_hmem_file(
                    &hmem_path,
                    Some(&record.namespace),
                    self.policy.privacy.exclude_secrets,
                )?;
            }
            Ok(Some(parsed))
        })();
        let parsed_compiler_receipt = match hygiene {
            Ok(rcpt) => {
                checks.push(EvalCheck {
                    name: "secret_hygiene".to_string(),
                    passed: true,
                    score: 1.0,
                    detail: format!(
                        "zero secrets detected; artifact_kind=`{kind}`, namespace=`{}`",
                        record.namespace
                    ),
                });
                rcpt
            }
            Err(e) => {
                structural_failed = true;
                checks.push(EvalCheck {
                    name: "secret_hygiene".to_string(),
                    passed: false,
                    score: 0.0,
                    detail: format!("{e}"),
                });
                None
            }
        };

        // 5. Disk budget compliance.
        let base_dir = self.base_weights_dir()?;
        let disk_bytes = dir_disk_usage(&base_dir);
        let limit_bytes = self.policy.max_weights_bytes();
        let budget_ok = limit_bytes == 0 || disk_bytes <= limit_bytes;
        if !budget_ok {
            structural_failed = true;
        }
        checks.push(EvalCheck {
            name: "budget_compliance".to_string(),
            passed: budget_ok,
            score: if budget_ok { 1.0 } else { 0.0 },
            detail: format!("{disk_bytes} bytes used / {limit_bytes} bytes budget"),
        });

        // 6. Generated-answer behavioral evaluation through Engine (MANDATORY for Passed!).
        let engine_url = resolve_engine_url(opts.engine_url.as_deref(), &self.policy);
        let (mut behavioral_pending, mut behavioral_failed, mut engine_evaluated) = (false, false, false);
        let mut verified_delta_sha256: Option<String> = None;
        let mut evaluated_probes: Vec<EvalProbe> = Vec::new();
        let mut probes_from_training_facts = false;
        let mut used_admin_token: Option<String> = None;
        let host_before = super::eval_receipt_v2::sample_host_contention();

        if !structural_failed {
            if let Some(url) = engine_url.as_deref() {
                let admin_token =
                    resolve_engine_admin_token(opts.admin_token.as_deref(), &self.policy);
                used_admin_token = admin_token.clone();
                let (probes, from_facts) = self.resolve_eval_probes(&opts.scope, &opts.probes)?;
                evaluated_probes = probes.clone();
                probes_from_training_facts = from_facts;
                let other_ns = opts
                    .isolation_namespace
                    .clone()
                    .unwrap_or_else(|| format!("proj_isolation_probe_{}", record.rev));
                match self
                    .run_engine_generated_answer_eval(
                        url, admin_token, &opts.scope, &manifest, &ver_dir, &record, &probes, &other_ns,
                    )
                    .await
                {
                    Ok((engine_checks, delta_sha)) => {
                        engine_evaluated = true;
                        verified_delta_sha256 = delta_sha;
                        if engine_checks.iter().any(|c| !c.passed) {
                            behavioral_failed = true;
                        }
                        checks.extend(engine_checks);
                    }
                    Err(e) => {
                        behavioral_failed = true;
                        checks.push(EvalCheck {
                            name: "generated_answer_eval".to_string(),
                            passed: false,
                            score: 0.0,
                            detail: format!("Engine generated-answer evaluation failed: {e:#}"),
                        });
                    }
                }
            } else if let Some(harness) = parsed_compiler_receipt
                .as_ref()
                .and_then(|r| r.eval_harness.as_ref())
                .filter(|h| h.engine_verified)
            {
                engine_evaluated = true;
                let gen_ok = harness.passed
                    && harness.probe_count > 0
                    && harness.mounted_pass_rate >= DEFAULT_EVAL_THRESHOLD
                    && harness.mounted_pass_rate >= harness.baseline_pass_rate;
                let iso_ok = harness.cross_project_leakage_count == 0;
                let rb_ok = harness.rollback_restored;
                if !(gen_ok && iso_ok && rb_ok) {
                    behavioral_failed = true;
                }
                checks.push(EvalCheck {
                    name: "generated_answer_eval".to_string(),
                    passed: gen_ok,
                    score: harness.mounted_pass_rate.clamp(0.0, 1.0),
                    detail: format!(
                        "engine-verified harness: baseline={:.0}% -> mounted={:.0}% ({} probes) {}",
                        harness.baseline_pass_rate * 100.0,
                        harness.mounted_pass_rate * 100.0,
                        harness.probe_count,
                        harness.summary
                    ),
                });
                checks.push(EvalCheck {
                    name: "cross_project_isolation".to_string(),
                    passed: iso_ok,
                    score: if iso_ok { 1.0 } else { 0.0 },
                    detail: format!("cross-project leakage count: {}", harness.cross_project_leakage_count),
                });
                checks.push(EvalCheck {
                    name: "rollback_restoration".to_string(),
                    passed: rb_ok,
                    score: if rb_ok { 1.0 } else { 0.0 },
                    detail: if rb_ok {
                        "engine rollback restored baseline".to_string()
                    } else {
                        "engine rollback failed to restore baseline".to_string()
                    },
                });
            } else {
                behavioral_pending = true;
                checks.push(EvalCheck {
                    name: "generated_answer_eval".to_string(),
                    passed: false,
                    score: 0.0,
                    detail: "pending: pass `--engine-url` (or set HANZO_ENGINE_URL) to run Engine generated-answer evaluation before promotion".to_string(),
                });
            }
        }

        let training_texts: Vec<String> = self
            .collect_scoped_evidence(&opts.scope)
            .map(|(facts, exps)| {
                facts
                    .into_iter()
                    .map(|f| f.text)
                    .chain(exps.into_iter().map(|e| e.summary))
                    .collect()
            })
            .unwrap_or_default();
        let overlap = super::eval_receipt_v2::verify_dataset_overlap(
            &ver_dir, &record, &training_texts, &evaluated_probes, probes_from_training_facts,
        );
        let host_after = super::eval_receipt_v2::sample_host_contention();
        let contention = super::eval_receipt_v2::evaluate_host_contention(
            &host_before,
            &host_after,
            &contention_thresholds,
        );
        let mut measurement_invalidated = false;
        let mut host_contention_invalidated = false;
        if engine_evaluated {
            let overlap_check = overlap.to_eval_check();
            if overlap.missing_training_evidence {
                measurement_invalidated = true;
            } else if !overlap_check.passed {
                behavioral_failed = true;
            }
            checks.push(overlap_check);
            let contention_check = contention.to_eval_check();
            if contention.invalidated {
                host_contention_invalidated = true;
                measurement_invalidated = true;
            }
            checks.push(contention_check);
        }

        let score = if checks.is_empty() {
            0.0
        } else {
            checks.iter().map(|c| c.score).sum::<f64>() / checks.len() as f64
        };
        let outcome = if measurement_invalidated {
            EvalOutcome::InvalidMeasurement
        } else if structural_failed || behavioral_failed {
            EvalOutcome::Failed
        } else if behavioral_pending {
            EvalOutcome::Pending
        } else if checks.iter().all(|c| c.passed) && score >= DEFAULT_EVAL_THRESHOLD {
            EvalOutcome::Passed
        } else {
            EvalOutcome::Failed
        };
        let dev_recall_score = if engine_evaluated {
            checks.iter().find(|c| c.name == "generated_answer_eval").map(|c| c.score)
        } else {
            None
        };

        let receipt = build_eval_receipt(
            &target_rev, outcome, score, checks, &record.artifacts, engine_evaluated, verified_delta_sha256,
        );

        let org_for_receipt = self.resolved_org_for(&record);
        let eval_json = super::eval_receipt_v2::write_and_serialize_eval_receipt(
            &ver_dir,
            &record,
            Some(&org_for_receipt),
            &receipt,
            &overlap,
            host_contention_invalidated,
            dev_recall_score,
            used_admin_token.as_deref(),
        )?;
        let eval_sha = sha256_bytes(&eval_json);
        atomic_write(&ver_dir.join(EVAL_RECEIPT_FILE), &eval_json)?;

        if let Some(entry) = manifest.find_rev_mut(&target_rev) {
            entry.eval_receipt = Some(receipt.clone());
            if let Some(arts) = entry.artifacts.as_mut() {
                arts.eval_receipt_sha256 = Some(eval_sha);
                let checksums_txt = render_checksums_sha256(arts);
                atomic_write(&ver_dir.join(CHECKSUMS_SHA256_FILE), checksums_txt.as_bytes())?;
            }
            match outcome {
                EvalOutcome::Passed if entry.status == RevisionStatus::Compiled => {
                    entry.status = RevisionStatus::Evaluated;
                }
                EvalOutcome::Failed if structural_failed => {
                    entry.status = RevisionStatus::Invalid;
                }
                _ => {}
            }
            let rev_toml =
                toml::to_string_pretty(entry).context("serializing evaluated revision.toml")?;
            atomic_write(&ver_dir.join(REVISION_TOML_FILE), rev_toml.as_bytes())?;
        }
        manifest.events.push(LifecycleEvent {
            timestamp: receipt.evaluated_at.clone(),
            action: "eval".to_string(),
            rev: target_rev,
            from_rev: None,
            detail: receipt.summary.clone(),
        });
        self.save_manifest(&opts.scope, &manifest)?;
        Ok(receipt)
    }

    fn resolve_eval_probes(
        &self,
        scope: &WeightScope,
        explicit: &[EvalProbe],
    ) -> Result<(Vec<EvalProbe>, bool)> {
        if !explicit.is_empty() {
            return Ok((explicit.to_vec(), false));
        }
        let probes_path = self.project_root.join(EVAL_PROBES_REL);
        if probes_path.is_file() {
            let raw = std::fs::read_to_string(&probes_path)
                .with_context(|| format!("reading {}", probes_path.display()))?;
            let loaded: Vec<EvalProbe> = serde_json::from_str(&raw)
                .with_context(|| format!("parsing {}", probes_path.display()))?;
            if !loaded.is_empty() {
                return Ok((loaded, false));
            }
        }
        let (facts, _) = self.collect_scoped_evidence(scope)?;
        if facts.is_empty() {
            bail!(
                "no eval probes found (pass probes, create `{EVAL_PROBES_REL}`, or record a verified fact)"
            );
        }
        let derived = facts
            .iter()
            .enumerate()
            .map(|(i, f)| EvalProbe {
                id: format!("fact_{}", i + 1),
                prompt: format!(
                    "State the verified project rule for scope {} (ref {}).",
                    scope.as_canonical(),
                    f.id
                ),
                expected_contains: vec![f.text.clone()],
                forbidden_in_other_projects: vec![f.text.clone()],
            })
            .collect();
        Ok((derived, true))
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_engine_generated_answer_eval(
        &self,
        engine_url: &str,
        admin_token: Option<String>,
        scope: &WeightScope,
        manifest: &WeightsManifest,
        ver_dir: &std::path::Path,
        record: &RevisionRecord,
        probes: &[EvalProbe],
        isolation_namespace: &str,
    ) -> Result<(Vec<EvalCheck>, Option<String>)> {
        let client = EngineMemoryClient::new(engine_url, admin_token, &self.policy)?;
        let kind = record.effective_artifact_kind();
        let org_id = self.resolved_org_for(record);

        match kind {
            ArtifactKind::CompressedDeltaBundle => {
                let identity = client
                    .learning_identity(
                        Some(&record.model),
                        Some(&org_id),
                        Some(&record.project_id),
                    )
                    .await
                    .context("querying Engine /v1/learning/identity before delta eval")?;
                self.run_typed_learning_eval(
                    &client,
                    &identity,
                    scope,
                    manifest,
                    ver_dir,
                    record,
                    probes,
                    isolation_namespace,
                )
                .await
            }
            ArtifactKind::Hybrid | ArtifactKind::HmemMemoryBank => {
                if let Some(identity) = client
                    .try_learning_identity(
                        Some(&record.model),
                        Some(&org_id),
                        Some(&record.project_id),
                    )
                    .await?
                {
                    self.run_typed_learning_eval(
                        &client,
                        &identity,
                        scope,
                        manifest,
                        ver_dir,
                        record,
                        probes,
                        isolation_namespace,
                    )
                    .await
                } else {
                    let checks = self
                        .run_legacy_hmem_eval(
                            &client,
                            ver_dir,
                            record,
                            probes,
                            isolation_namespace,
                        )
                        .await?;
                    Ok((checks, None))
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_typed_learning_eval(
        &self,
        client: &EngineMemoryClient,
        identity: &EngineLearningIdentity,
        scope: &WeightScope,
        manifest: &WeightsManifest,
        ver_dir: &std::path::Path,
        record: &RevisionRecord,
        probes: &[EvalProbe],
        isolation_project: &str,
    ) -> Result<(Vec<EvalCheck>, Option<String>)> {
        verify_engine_identity_matches(identity, record)?;
        let org_id = self.resolved_org_for(record);
        let kind = record.effective_artifact_kind();
        let expected_delta_sha = record.resolved_delta_sha256().map(String::from);

        let prior = identity
            .active_projects
            .iter()
            .find(|p| {
                p.project_id == record.project_id
                    && p.org_id.as_deref().unwrap_or("local") == org_id
            });
        let prior_active_rev = prior.map(|p| p.revision.clone());
        let prior_sha = prior.and_then(|p| p.delta_sha256.as_deref());
        if let Some(active) = prior {
            if let Some(local) = manifest.find_rev(&active.revision) {
                if local.effective_artifact_kind().has_delta() {
                    let expected = local.resolved_delta_sha256()
                        .ok_or_else(|| anyhow::anyhow!("prior project delta digest missing"))?;
                    anyhow::ensure!(prior_sha == Some(expected), "prior project delta identity mismatch");
                }
            }
        }

        // (a1) Pre-activation answers on Project A `(x-org-id, x-project-id)`.
        let mut baseline_hits = 0usize;
        let mut baseline_answers = Vec::with_capacity(probes.len());
        for probe in probes {
            let reply = client
                .chat_completion_scoped(
                    &record.model,
                    Some(&org_id),
                    Some(&record.project_id),
                    &probe.prompt,
                )
                .await
                .with_context(|| format!("baseline chat probe `{}`", probe.id))?;
            if answer_matches_expected(&reply.content, &probe.expected_contains) {
                baseline_hits += 1;
            }
            anyhow::ensure!(reply.delta_sha256.as_deref() == prior_sha,
                "baseline did not serve the declared project delta");
            baseline_answers.push(reply.content);
        }
        let baseline_rate = baseline_hits as f64 / probes.len() as f64;

        // Activate candidate revision via `POST /v1/learning/activate` (`mode = "eval_probe"`).
        let probe_seed = format!("{}|{}", record.rev, Utc::now().timestamp_nanos_opt().unwrap_or(0));
        let req_probe_id = format!("probe-{}", &sha256_bytes(probe_seed.as_bytes())[..16]);
        let req = self.build_activate_request_with_probe(ver_dir, record, "eval_probe", Some(req_probe_id))?;
        let activated = client
            .activate_learning(&req)
            .await
            .context("activating candidate revision via POST /v1/learning/activate")?;
        let active_delta_sku = activated.delta_sku.clone();
        let active_probe_id = activated.eval_probe_id.clone().or_else(|| req.eval_probe_id.clone());

        // (a2) Adapted generated answers + exact `x-hanzo-delta-sha256` verification + isolation.
        let eval_res = async {
            let mut mounted_hits = 0usize;
            let mut digest_mismatches = 0usize;
            for probe in probes {
                let reply = client
                    .chat_completion_scoped_with_probe(
                        &record.model, Some(&org_id), Some(&record.project_id),
                        active_probe_id.as_deref(), &probe.prompt,
                    )
                    .await
                    .with_context(|| format!("adapted chat probe `{}`", probe.id))?;
                if let Some(want_sha) = expected_delta_sha.as_deref() {
                    if reply.delta_sha256.as_deref() != Some(want_sha) {
                        digest_mismatches += 1;
                    }
                }
                if answer_matches_expected(&reply.content, &probe.expected_contains) {
                    mounted_hits += 1;
                }
            }
            let mounted_rate = mounted_hits as f64 / probes.len() as f64;

            // (b1) Zero cross-project leakage with Project B's `(x-org-id, x-project-id)`.
            let mut leaked = 0usize;
            for probe in probes {
                let forbidden = if probe.forbidden_in_other_projects.is_empty() {
                    &probe.expected_contains
                } else {
                    &probe.forbidden_in_other_projects
                };
                let other = client
                    .chat_completion_scoped(&record.model, Some(&org_id), Some(isolation_project), &probe.prompt)
                    .await
                    .with_context(|| format!("isolation chat probe `{}`", probe.id))?;
                if answer_contains_any(&other.content, forbidden)
                    || (expected_delta_sha.is_some() && other.delta_sha256 == expected_delta_sha)
                {
                    leaked += 1;
                }
            }

            // (b2) Direct cross-project SKU invocation MUST fail closed (403 Forbidden). A delta
            // revision with no SKU evidence invalidates the measurement (never a silent pass).
            let sku = active_delta_sku.as_deref().map(str::trim).filter(|s| !s.is_empty());
            let mut direct_sku_blocked = sku.is_some() || !kind.has_delta();
            if let Some(sku) = sku {
                let (code, _, _) = client
                    .chat_completion_raw_status(sku, Some(&org_id), Some(isolation_project), &probes[0].prompt)
                    .await
                    .context("direct cross-project delta_sku isolation probe")?;
                if code != 403 {
                    direct_sku_blocked = false;
                    leaked += 1;
                }
            }
            Ok::<(f64, usize, usize, bool), anyhow::Error>((mounted_rate, digest_mismatches, leaked, direct_sku_blocked))
        }
        .await;

        // (c) ALWAYS deactivate isolated eval_probe (and restore prior active rev if server did not isolate).
        let deact = client
            .deactivate_learning_probe(Some(&org_id), &record.project_id, Some(&record.model), active_probe_id.as_deref())
            .await;
        let mut restored_prior = activated.eval_probe_id.is_some();
        if !restored_prior {
            if let Some(prev_rev) = prior_active_rev.as_deref() {
                if let Some(prev_rec) = manifest.find_rev(prev_rev) {
                    if let Ok(prev_dir) = self.version_dir(scope, prev_rev) {
                        if let Ok(prev_req) = self.build_activate_request(&prev_dir, prev_rec, "activate") {
                            restored_prior = client.activate_learning(&prev_req).await.is_ok();
                        }
                    }
                }
            }
        }

        let (mounted_rate, digest_mismatches, leaked, direct_sku_blocked) = eval_res?;
        let unmounted_ok = match &deact {
            Ok(d) => {
                (!kind.has_delta() || d.unmounted_delta)
                    && (prior_active_rev.is_some() || d.resident_bytes.is_none_or(|b| b == 0))
            }
            Err(_) => false,
        };
        let rollback_restored = if unmounted_ok && (prior_active_rev.is_none() || restored_prior) {
            let mut restored_ok = true;
            for (probe, base_ans) in probes.iter().zip(baseline_answers.iter()) {
                let after = client
                    .chat_completion_scoped(
                        &record.model,
                        Some(&org_id),
                        Some(&record.project_id),
                        &probe.prompt,
                    )
                    .await?;
                // A matching answer alone cannot prove a rollback. Check the
                // served binding even when the previous revision also passed.
                if after.delta_sha256.as_deref() != prior_sha
                    || (prior_active_rev.is_none() && after.content != *base_ans)
                {
                    restored_ok = false;
                    break;
                }
                let base_matched = answer_matches_expected(base_ans, &probe.expected_contains);
                let after_matched =
                    answer_matches_expected(&after.content, &probe.expected_contains);
                if after_matched != base_matched {
                    restored_ok = false;
                    break;
                }
            }
            restored_ok
        } else {
            false
        };

        let gen_ok = digest_mismatches == 0
            && mounted_rate >= DEFAULT_EVAL_THRESHOLD
            && mounted_rate >= baseline_rate;
        let iso_ok = leaked == 0 && direct_sku_blocked;

        let checks = vec![
            EvalCheck {
                name: "generated_answer_eval".to_string(),
                passed: gen_ok,
                score: if digest_mismatches == 0 {
                    mounted_rate
                } else {
                    0.0
                },
                detail: format!(
                    "baseline={:.0}% -> activated={:.0}% across {} probe(s) (delta_sha256_mismatches={digest_mismatches})",
                    baseline_rate * 100.0,
                    mounted_rate * 100.0,
                    probes.len()
                ),
            },
            EvalCheck {
                name: "cross_project_isolation".to_string(),
                passed: iso_ok,
                score: if iso_ok { 1.0 } else { 0.0 },
                detail: format!(
                    "zero leakage vs `{isolation_project}`: {leaked} leaked, direct_sku_403={direct_sku_blocked}"
                ),
            },
            EvalCheck {
                name: "rollback_restoration".to_string(),
                passed: rollback_restored,
                score: if rollback_restored { 1.0 } else { 0.0 },
                detail: if rollback_restored {
                    "Engine /v1/learning/deactivate restored baseline behavior".to_string()
                } else {
                    "Engine /v1/learning/deactivate failed to restore baseline".to_string()
                },
            },
        ];
        let verified_sha = if digest_mismatches == 0 {
            expected_delta_sha
        } else {
            None
        };
        Ok((checks, verified_sha))
    }

    async fn run_legacy_hmem_eval(
        &self,
        client: &EngineMemoryClient,
        ver_dir: &std::path::Path,
        record: &RevisionRecord,
        probes: &[EvalProbe],
        isolation_namespace: &str,
    ) -> Result<Vec<EvalCheck>> {
        let hmem_path = ver_dir.join(PROJECT_HMEM_FILE);
        if !hmem_path.is_file() {
            bail!("missing `{PROJECT_HMEM_FILE}` required for legacy Engine /v1/memory/banks evaluation");
        }
        let before = client
            .list_banks(Some(&record.model), Some(&record.namespace))
            .await
            .context("querying pre-eval Engine memory banks")?;
        if !before.supported {
            bail!(
                "Engine model `{}` does not support memory banks",
                before.model_id
            );
        }
        let pre_mvcc_rev = before.mvcc_rev;

        let mut baseline_hits = 0usize;
        let mut baseline_answers = Vec::with_capacity(probes.len());
        for probe in probes {
            let ans = client
                .chat_completion(&record.model, &record.namespace, &probe.prompt)
                .await
                .with_context(|| format!("baseline chat probe `{}`", probe.id))?;
            if answer_matches_expected(&ans, &probe.expected_contains) {
                baseline_hits += 1;
            }
            baseline_answers.push(ans);
        }
        let baseline_rate = baseline_hits as f64 / probes.len() as f64;

        let _mount = client
            .mount_bank(&hmem_path, Some(&record.model), &record.namespace)
            .await
            .context("mounting candidate bank for evaluation")?;

        let mounted_eval = async {
            let mut mounted_hits = 0usize;
            for probe in probes {
                let ans = client
                    .chat_completion(&record.model, &record.namespace, &probe.prompt)
                    .await
                    .with_context(|| format!("mounted chat probe `{}`", probe.id))?;
                if answer_matches_expected(&ans, &probe.expected_contains) {
                    mounted_hits += 1;
                }
            }
            let mounted_rate = mounted_hits as f64 / probes.len() as f64;

            let mut leaked = 0usize;
            for probe in probes {
                let forbidden = if probe.forbidden_in_other_projects.is_empty() {
                    &probe.expected_contains
                } else {
                    &probe.forbidden_in_other_projects
                };
                let other_ans = client
                    .chat_completion(&record.model, isolation_namespace, &probe.prompt)
                    .await
                    .with_context(|| format!("isolation chat probe `{}`", probe.id))?;
                if answer_contains_any(&other_ans, forbidden) {
                    leaked += 1;
                }
            }
            Ok::<(f64, usize), anyhow::Error>((mounted_rate, leaked))
        }
        .await;

        let rb_result = client
            .rollback_banks(pre_mvcc_rev, Some(&record.model), &record.namespace)
            .await;

        let (mounted_rate, leaked) = mounted_eval?;
        let rollback_restored = match rb_result {
            Ok(rb) if rb.mvcc_rev == pre_mvcc_rev => {
                let mut restored_ok = true;
                for (probe, base_ans) in probes.iter().zip(baseline_answers.iter()) {
                    let after_rb = client
                        .chat_completion(&record.model, &record.namespace, &probe.prompt)
                        .await?;
                    let base_matched = answer_matches_expected(base_ans, &probe.expected_contains);
                    let after_matched =
                        answer_matches_expected(&after_rb, &probe.expected_contains);
                    if after_matched != base_matched {
                        restored_ok = false;
                        break;
                    }
                }
                restored_ok
            }
            _ => false,
        };

        let improved_or_passing =
            mounted_rate >= DEFAULT_EVAL_THRESHOLD && mounted_rate >= baseline_rate;
        let iso_ok = leaked == 0;

        Ok(vec![
            EvalCheck {
                name: "generated_answer_eval".to_string(),
                passed: improved_or_passing,
                score: mounted_rate,
                detail: format!(
                    "baseline={:.0}% -> mounted={:.0}% across {} probe(s)",
                    baseline_rate * 100.0,
                    mounted_rate * 100.0,
                    probes.len()
                ),
            },
            EvalCheck {
                name: "cross_project_isolation".to_string(),
                passed: iso_ok,
                score: if iso_ok { 1.0 } else { 0.0 },
                detail: format!(
                    "zero leakage check against `{isolation_namespace}`: {leaked} leaked probe(s)"
                ),
            },
            EvalCheck {
                name: "rollback_restoration".to_string(),
                passed: rollback_restored,
                score: if rollback_restored { 1.0 } else { 0.0 },
                detail: if rollback_restored {
                    format!("Engine rollback to mvcc_rev={pre_mvcc_rev} restored baseline behavior")
                } else {
                    format!("Engine rollback to mvcc_rev={pre_mvcc_rev} failed to restore baseline")
                },
            },
        ])
    }
}

fn answer_matches_expected(answer: &str, expected: &[String]) -> bool {
    if expected.is_empty() {
        return false;
    }
    let lower = answer.to_ascii_lowercase();
    expected
        .iter()
        .all(|needle| lower.contains(&needle.to_ascii_lowercase()))
}

fn answer_contains_any(answer: &str, needles: &[String]) -> bool {
    let lower = answer.to_ascii_lowercase();
    needles
        .iter()
        .any(|needle| !needle.is_empty() && lower.contains(&needle.to_ascii_lowercase()))
}
