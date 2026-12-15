//! Structural, identity, and Engine generated-answer evaluation for compiled Zen 7 revisions.
//!
//! Structural checks ALONE NEVER produce [`EvalOutcome::Passed`]! Verified generated-answer
//! evaluation through `hanzo-engine` (baseline vs mounted on project probes, zero cross-project
//! leakage on another project's namespace, and rollback restoration) is mandatory before
//! promotion to `Qualified`.

use anyhow::{anyhow, bail, Context, Result};
use chrono::Utc;
use serde_json::json;

use super::compiler::{
    resolve_engine_admin_token, resolve_engine_url, CompilerReceipt, EngineMemoryClient,
};
use super::format::{
    dir_disk_usage, render_checksums_sha256, sha256_bytes, verify_compressed_delta_safetensors,
    verify_engine_hmem_file, verify_real_identity_digests, verify_revision_checksums,
    ArtifactChecksums, EvalCheck, EvalOptions, EvalOutcome, EvalProbe, EvalReceipt, LifecycleEvent,
    RevisionRecord, RevisionStatus, CHECKSUMS_SHA256_FILE, COMPILER_RECEIPT_FILE,
    DEFAULT_EVAL_THRESHOLD, DELTA_SAFETENSORS_FILE, EVAL_PROBES_REL, EVAL_RECEIPT_FILE,
    PROJECT_HMEM_FILE, REVISION_TOML_FILE,
};
use super::policy::{atomic_write, WeightScope};
use super::redact::contains_secret;
use super::weights::WeightsManager;

impl WeightsManager {
    /// Evaluate a compiled revision via structural checks AND real Engine generated-answer
    /// evaluation (baseline vs mounted on project probes, zero cross-project leakage, and
    /// rollback restoration).
    ///
    /// Structural checks ALONE NEVER produce [`EvalOutcome::Passed`]!
    pub async fn eval(&self, opts: EvalOptions) -> Result<EvalReceipt> {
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

        // Pending / Compiling revisions have ZERO compiled weights -> explicit Pending outcome.
        if matches!(
            record.status,
            RevisionStatus::Pending | RevisionStatus::Compiling
        ) {
            let checks = vec![EvalCheck {
                name: "compiled_artifacts".to_string(),
                passed: false,
                score: 0.0,
                detail: format!(
                    "revision is `{}` ({}); zero compiled weight files exist",
                    record.status,
                    record
                        .pending_reason
                        .as_deref()
                        .unwrap_or("awaiting compiler")
                ),
            }];
            let receipt = build_eval_receipt(
                &target_rev,
                EvalOutcome::Pending,
                0.0,
                checks,
                &record.artifacts,
            );
            if let Some(entry) = manifest.find_rev_mut(&target_rev) {
                entry.eval_receipt = Some(receipt.clone());
            }
            manifest.events.push(LifecycleEvent {
                timestamp: receipt.evaluated_at.clone(),
                action: "eval".to_string(),
                rev: target_rev,
                from_rev: None,
                detail: receipt.summary.clone(),
            });
            self.save_manifest(&opts.scope, &manifest)?;
            return Ok(receipt);
        }

        if matches!(
            record.status,
            RevisionStatus::Failed | RevisionStatus::Invalid
        ) {
            let checks = vec![EvalCheck {
                name: "compiled_artifacts".to_string(),
                passed: false,
                score: 0.0,
                detail: format!(
                    "revision is `{}` ({})",
                    record.status,
                    record.pending_reason.as_deref().unwrap_or("failed/invalid")
                ),
            }];
            let receipt = build_eval_receipt(
                &target_rev,
                EvalOutcome::Failed,
                0.0,
                checks,
                &record.artifacts,
            );
            if let Some(entry) = manifest.find_rev_mut(&target_rev) {
                entry.eval_receipt = Some(receipt.clone());
            }
            self.save_manifest(&opts.scope, &manifest)?;
            return Ok(receipt);
        }

        let ver_dir = self.version_dir(&opts.scope, &target_rev)?;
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
                detail: "SHA-256 verified for delta.safetensors, compiler_receipt.json, project.hmem, and checksums.sha256".to_string(),
            },
            Err(e) => EvalCheck {
                name: "checksum_integrity".to_string(),
                passed: false,
                score: 0.0,
                detail: format!("{e}"),
            },
        });

        // 2. Real CompressedDeltaBundle tensor framing + trainable_variable_manifest parity.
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

        // 4. Secret hygiene & .hmem namespace isolation check.
        let hygiene = (|| -> Result<Option<CompilerReceipt>> {
            let receipt_raw = std::fs::read_to_string(ver_dir.join(COMPILER_RECEIPT_FILE))
                .context("reading compiler_receipt.json")?;
            if self.policy.privacy.exclude_secrets && contains_secret(&receipt_raw) {
                bail!("secret pattern detected in compiler_receipt.json");
            }
            let parsed: CompilerReceipt = serde_json::from_str(&receipt_raw)
                .context("parsing compiler_receipt.json")?;
            let hmem_path = ver_dir.join(PROJECT_HMEM_FILE);
            if hmem_path.is_file() {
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
                        "zero secrets detected; .hmem namespace bound to `{}`",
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
        let mut behavioral_pending = false;
        let mut behavioral_failed = false;

        if !structural_failed {
            if let Some(url) = engine_url.as_deref() {
                let admin_token =
                    resolve_engine_admin_token(opts.admin_token.as_deref(), &self.policy);
                let probes = self.resolve_eval_probes(&opts.scope, &opts.probes)?;
                let other_ns = opts
                    .isolation_namespace
                    .clone()
                    .unwrap_or_else(|| format!("proj_isolation_probe_{}", &record.rev));
                match self
                    .run_engine_generated_answer_eval(
                        url,
                        admin_token,
                        &ver_dir,
                        &record,
                        &probes,
                        &other_ns,
                    )
                    .await
                {
                    Ok(engine_checks) => {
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
                    detail: format!(
                        "cross-project leakage count: {}",
                        harness.cross_project_leakage_count
                    ),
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

        let score = if checks.is_empty() {
            0.0
        } else {
            checks.iter().map(|c| c.score).sum::<f64>() / checks.len() as f64
        };
        let outcome = if structural_failed || behavioral_failed {
            EvalOutcome::Failed
        } else if behavioral_pending {
            EvalOutcome::Pending
        } else if checks.iter().all(|c| c.passed) && score >= DEFAULT_EVAL_THRESHOLD {
            EvalOutcome::Passed
        } else {
            EvalOutcome::Failed
        };

        let receipt = build_eval_receipt(&target_rev, outcome, score, checks, &record.artifacts);

        // Persist `eval_receipt.json`, update `checksums.sha256` and `revision.toml`.
        let eval_json =
            serde_json::to_vec_pretty(&receipt).context("serializing eval_receipt.json")?;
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
    ) -> Result<Vec<EvalProbe>> {
        if !explicit.is_empty() {
            return Ok(explicit.to_vec());
        }
        let probes_path = self.project_root.join(EVAL_PROBES_REL);
        if probes_path.is_file() {
            let raw = std::fs::read_to_string(&probes_path)
                .with_context(|| format!("reading {}", probes_path.display()))?;
            let loaded: Vec<EvalProbe> = serde_json::from_str(&raw)
                .with_context(|| format!("parsing {}", probes_path.display()))?;
            if !loaded.is_empty() {
                return Ok(loaded);
            }
        }
        let (facts, _) = self.collect_scoped_evidence(scope)?;
        if facts.is_empty() {
            bail!(
                "no eval probes found (pass probes, create `{EVAL_PROBES_REL}`, or record a verified fact)"
            );
        }
        Ok(facts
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
            .collect())
    }

    async fn run_engine_generated_answer_eval(
        &self,
        engine_url: &str,
        admin_token: Option<String>,
        ver_dir: &std::path::Path,
        record: &RevisionRecord,
        probes: &[EvalProbe],
        isolation_namespace: &str,
    ) -> Result<Vec<EvalCheck>> {
        let hmem_path = ver_dir.join(PROJECT_HMEM_FILE);
        if !hmem_path.is_file() {
            bail!("missing `{PROJECT_HMEM_FILE}` required for live Engine evaluation");
        }
        let client = EngineMemoryClient::new(engine_url, admin_token, &self.policy)?;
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

        // (a1) Baseline generated answers BEFORE mounting candidate revision.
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

        // Mount candidate `.hmem` bank for the authorized project namespace.
        let _mount = client
            .mount_bank(&hmem_path, Some(&record.model), &record.namespace)
            .await
            .context("mounting candidate bank for evaluation")?;

        // (a2) Mounted generated answers on authorized project namespace.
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

            // (b) Zero cross-project leakage check on a different project's namespace.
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

        // (c) ALWAYS roll back Engine to pre_mvcc_rev after evaluation and verify restoration!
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

fn build_eval_receipt(
    rev: &str,
    outcome: EvalOutcome,
    score: f64,
    checks: Vec<EvalCheck>,
    artifacts: &Option<ArtifactChecksums>,
) -> EvalReceipt {
    let passed = outcome == EvalOutcome::Passed;
    let evaluated_at = Utc::now().to_rfc3339();
    let passed_count = checks.iter().filter(|c| c.passed).count();
    let badge = match outcome {
        EvalOutcome::Passed => "PASS",
        EvalOutcome::Failed => "FAIL",
        EvalOutcome::Pending => "PENDING",
    };
    let summary = format!(
        "{badge} ({passed_count}/{} checks passed, score {:.2})",
        checks.len(),
        score
    );
    let receipt_seed = serde_json::to_string(&json!({
        "rev": rev,
        "evaluated_at": evaluated_at,
        "outcome": outcome,
        "passed": passed,
        "score": score,
        "checks": checks,
        "artifacts": artifacts,
    }))
    .unwrap_or_default();
    EvalReceipt {
        rev: rev.to_string(),
        evaluated_at,
        outcome,
        passed,
        score,
        threshold: DEFAULT_EVAL_THRESHOLD,
        checks,
        summary,
        receipt_sha256: sha256_bytes(receipt_seed.as_bytes()),
    }
}
