//! Native Gen startup auto-restore, served `x-hanzo-delta-sha256` response header
//! verification, and live Engine acceptance verification (`weights verify-live`).

use std::io::Write;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};

use super::compiler::{resolve_engine_admin_token, resolve_engine_url, EngineMemoryClient};
use super::engine_compile::is_loopback_url;
use super::format::{
    verify_compressed_delta_safetensors, verify_engine_hmem_file, verify_real_identity_digests,
    verify_revision_checksums, ArtifactKind, CompileOptions, EvalOptions, LifecycleEvent,
    PromoteOptions, RevisionRecord, RevisionStatus, DELTA_SAFETENSORS_FILE, PROJECT_HMEM_FILE,
    REVISION_TOML_FILE,
};
use super::policy::{atomic_write, AutoPromote, WeightScope};
use super::runtime::{ReactivateOptions, ReactivationResult};
use super::weights::WeightsManager;
use super::{ProjectLearning, SessionLearning};

/// Alias for [`ReactivationResult`] matching the startup restore contract.
pub type ReactivateResult = ReactivationResult;

/// Authorized project headers and expected served digest exposed by [`SessionLearning::startup_headers`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StartupLearningHeaders {
    pub org_id: String,
    pub project_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_delta_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_delta_sku: Option<String>,
}

impl StartupLearningHeaders {
    /// Outbound HTTP/ZAP headers that scope every Gen session inference request to the
    /// authorized `(x-org-id, x-project-id)` tenant/project pair.
    pub fn http_headers(&self) -> Vec<(String, String)> {
        vec![
            ("x-org-id".to_string(), self.org_id.clone()),
            ("x-project-id".to_string(), self.project_id.clone()),
        ]
    }
}

/// Options for [`ProjectLearning::verify_live_engine`] / `gen weights verify-live`.
#[derive(Debug, Clone)]
pub struct VerifyLiveOptions {
    pub scope: WeightScope,
    pub engine_url: Option<String>,
    pub admin_token: Option<String>,
    pub prompt: Option<String>,
}

impl Default for VerifyLiveOptions {
    fn default() -> Self {
        Self {
            scope: WeightScope::Project,
            engine_url: None,
            admin_token: None,
            prompt: None,
        }
    }
}

/// Result of a real startup auto-restore + live Engine inference + `x-hanzo-delta-sha256`
/// digest verification run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveVerificationReport {
    pub project_id: String,
    pub org_id: String,
    pub engine_url: String,
    pub model: String,
    pub rev: String,
    pub artifact_kind: ArtifactKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_sku: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_delta_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub served_delta_sha256: Option<String>,
    pub digest_verified: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_mvcc_rev: Option<u32>,
    pub prompt: String,
    pub response_preview: String,
}

/// Format a human-readable summary for `gen weights verify-live`.
pub fn format_live_verification_report(report: &LiveVerificationReport) -> String {
    let sku = report.delta_sku.as_deref().unwrap_or("none");
    let expected = report.expected_delta_sha256.as_deref().unwrap_or("none");
    let served = report.served_delta_sha256.as_deref().unwrap_or("none");
    format!(
        "Live Engine Learning Verification: PASS\n\
         \x20 engine_url:     {}\n\
         \x20 tenant:         org={} project={}\n\
         \x20 revision:       {} [kind={}, model={}, mvcc_rev={:?}]\n\
         \x20 delta_sku:      {}\n\
         \x20 expected_sha:   {}\n\
         \x20 served_sha:     {} (verified={})\n\
         \x20 response:       {}",
        report.engine_url,
        report.org_id,
        report.project_id,
        report.rev,
        report.artifact_kind,
        report.model,
        report.engine_mvcc_rev,
        sku,
        expected,
        served,
        report.digest_verified,
        report.response_preview,
    )
}

fn log_startup_restore_note(res: &ReactivationResult) {
    let rev = res.rev.as_deref().unwrap_or("unknown");
    let kind = res
        .artifact_kind
        .map(|k| k.as_str())
        .unwrap_or("unknown");
    let sku = res.delta_sku.as_deref().unwrap_or("none");
    let sha = res.delta_sha256.as_deref().unwrap_or("none");
    let _ = writeln!(
        std::io::stderr(),
        "project learning: restored rev={rev} kind={kind} delta_sku={sku} delta_sha256={sha}"
    );
}

impl WeightsManager {
    /// Re-verify checksums, artifact framing, and live Engine identity for the currently
    /// promoted `Qualified` revision under `current/`, and reactivate its exact `delta_sha256`
    /// SKU (or `.hmem` bank) on a fresh Engine/Gen startup BEFORE serving inference.
    pub async fn reactivate_current_revision(
        &self,
        opts: ReactivateOptions,
    ) -> Result<ReactivationResult> {
        self.policy.ensure_updates_allowed()?;
        let mut manifest = self.load_manifest(&opts.scope)?;
        let Some(active_rev) = manifest.active_rev.clone() else {
            return Ok(ReactivationResult {
                reactivated: false,
                rev: None,
                artifact_kind: None,
                delta_sku: None,
                delta_sha256: None,
                engine_mvcc_rev: None,
            });
        };
        let current_dir = self.current_dir(&opts.scope)?;
        if !current_dir.exists() {
            bail!(
                "manifest declares active_rev `{active_rev}` but `{}` is missing",
                current_dir.display()
            );
        }
        let rev_toml_raw = std::fs::read_to_string(current_dir.join(REVISION_TOML_FILE))
            .with_context(|| format!("reading {}/{REVISION_TOML_FILE}", current_dir.display()))?;
        let current_record: RevisionRecord =
            toml::from_str(&rev_toml_raw).context("parsing current/revision.toml")?;
        if current_record.rev != active_rev {
            bail!(
                "current/revision.toml rev `{}` does not match manifest active_rev `{active_rev}`",
                current_record.rev
            );
        }
        if current_record.status != RevisionStatus::Qualified {
            let delta_sha256 = current_record.resolved_delta_sha256().map(String::from);
            return Ok(ReactivationResult {
                reactivated: false,
                rev: Some(active_rev),
                artifact_kind: Some(current_record.effective_artifact_kind()),
                delta_sku: current_record.delta_sku.clone(),
                delta_sha256,
                engine_mvcc_rev: current_record.engine_mvcc_rev,
            });
        }

        // Re-verify checksums, real identity digests, and binary framing fail-closed.
        super::correction_store::CorrectionStore::new(&self.project_root)
            .ensure_evidence_active(&current_record.evidence_ids)?;
        verify_revision_checksums(&current_dir, &current_record)?;
        verify_real_identity_digests(
            current_record.base_model_sha256.as_deref(),
            current_record.tokenizer_sha256.as_deref(),
            &current_record.model,
        )?;
        let kind = current_record.effective_artifact_kind();
        if kind.has_delta() {
            let expected_manifest = current_record
                .artifacts
                .as_ref()
                .map(|a| a.trainable_variable_manifest.as_slice())
                .unwrap_or(&[]);
            verify_compressed_delta_safetensors(
                &current_dir.join(DELTA_SAFETENSORS_FILE),
                expected_manifest,
            )?;
        }
        if kind.has_hmem() {
            verify_engine_hmem_file(
                &current_dir.join(PROJECT_HMEM_FILE),
                Some(&current_record.namespace),
                self.policy.privacy.exclude_secrets,
            )?;
        }

        let engine_url = resolve_engine_url(opts.engine_url.as_deref(), &self.policy).ok_or_else(
            || {
                anyhow!(
                    "cannot reactivate Qualified revision `{active_rev}` without `--engine-url`, `HANZO_ENGINE_URL`, or `ENGINE_URL`"
                )
            },
        )?;
        let admin_token = resolve_engine_admin_token(opts.admin_token.as_deref(), &self.policy);
        let client = EngineMemoryClient::new(&engine_url, admin_token, &self.policy)?;
        let ver_dir = self.version_dir(&opts.scope, &active_rev)?;
        let outcome = self
            .activate_revision_on_engine(&client, &ver_dir, &current_record, "activate")
            .await
            .with_context(|| format!("reactivating Qualified revision `{active_rev}` on Engine"))?;

        if let Some(entry) = manifest.find_rev_mut(&active_rev) {
            entry.artifact_kind = kind;
            if outcome.delta_sku.is_some() {
                entry.delta_sku = outcome.delta_sku.clone();
            }
            if outcome.delta_sha256.is_some() {
                entry.delta_sha256 = outcome.delta_sha256.clone();
            }
            if outcome.engine_mvcc_rev.is_some() {
                entry.engine_mvcc_rev = outcome.engine_mvcc_rev;
            }
            if outcome.engine_bank_id.is_some() {
                entry.engine_bank_id = outcome.engine_bank_id.clone();
            }
            let rev_toml = toml::to_string_pretty(entry).context("updating revision.toml")?;
            atomic_write(&ver_dir.join(REVISION_TOML_FILE), rev_toml.as_bytes())?;
        }
        let fallback_sha = current_record.resolved_delta_sha256().map(String::from);
        manifest.artifact_kind = Some(kind);
        manifest.delta_sku = outcome.delta_sku.clone().or(current_record.delta_sku);
        manifest.delta_sha256 = outcome.delta_sha256.clone().or(fallback_sha);
        manifest.events.push(LifecycleEvent {
            timestamp: Utc::now().to_rfc3339(),
            action: "reactivate".to_string(),
            rev: active_rev.clone(),
            from_rev: None,
            detail: format!(
                "reactivated Qualified `{kind}` revision on Engine (delta_sku={:?}, mvcc_rev={:?})",
                manifest.delta_sku, outcome.engine_mvcc_rev
            ),
        });
        self.save_manifest(&opts.scope, &manifest)?;

        Ok(ReactivationResult {
            reactivated: true,
            rev: Some(active_rev),
            artifact_kind: Some(kind),
            delta_sku: manifest.delta_sku,
            delta_sha256: manifest.delta_sha256,
            engine_mvcc_rev: outcome.engine_mvcc_rev,
        })
    }
}

impl SessionLearning {
    /// Activate project-local learning AND automatically restore any `Qualified` `current/`
    /// revision on Engine when an Engine URL is configured (`engine_url_hint`,
    /// `HANZO_ENGINE_URL`, `ENGINE_URL`, or `[learning.compiler].engine_url`).
    ///
    /// Fails closed on unreachable Engine or identity mismatch: logs a clear warning and clears
    /// `verified_active_delta_sha256` to `None` rather than silently pretending learned weights
    /// are active.
    pub async fn activate_and_restore(
        cwd: &Path,
        cli_learn: bool,
        initial_task: Option<&str>,
        engine_url_hint: Option<&str>,
        admin_token: Option<String>,
    ) -> Option<Self> {
        let mut sl = Self::activate(cwd, cli_learn, initial_task)?;
        sl.auto_restore_on_startup(engine_url_hint, admin_token).await;
        Some(sl)
    }

    /// Auto-restore `current/` on startup whenever an Engine URL is configured.
    ///
    /// Stores the confirmed [`ReactivationResult`] and `verified_active_delta_sha256` on `self`,
    /// or fails closed by clearing `verified_active_delta_sha256` to `None` and logging a warning.
    pub async fn auto_restore_on_startup(
        &mut self,
        engine_url_hint: Option<&str>,
        admin_token: Option<String>,
    ) -> Option<ReactivationResult> {
        if self.project.policy().shadow_eval {
            return None;
        }
        let engine_url = resolve_engine_url(engine_url_hint, self.project.policy())?;
        match self
            .reactivate_current_revision(Some(&engine_url), admin_token)
            .await
        {
            Ok(res) => {
                if res.reactivated {
                    log_startup_restore_note(&res);
                }
                Some(res)
            }
            Err(e) => {
                crate::warn(&format!(
                    "project learning Engine auto-restore failed closed (serving baseline only): {e:#}"
                ));
                None
            }
        }
    }

    /// Quiet variant of [`Self::auto_restore_on_startup`] for background interactive
    /// tasks: logs via `tracing` instead of writing directly to stderr over an active TUI.
    pub async fn auto_restore_quiet(
        &mut self,
        engine_url_hint: Option<&str>,
        admin_token: Option<String>,
    ) -> Option<ReactivationResult> {
        if self.project.policy().shadow_eval {
            return None;
        }
        let engine_url = resolve_engine_url(engine_url_hint, self.project.policy())?;
        match self
            .reactivate_current_revision(Some(&engine_url), admin_token)
            .await
        {
            Ok(res) => {
                if res.reactivated {
                    tracing::info!(
                        rev = res.rev.as_deref().unwrap_or("unknown"),
                        delta_sku = res.delta_sku.as_deref().unwrap_or("none"),
                        "project learning: restored revision on engine"
                    );
                }
                Some(res)
            }
            Err(e) => {
                tracing::warn!(
                    "project learning Engine auto-restore failed closed (serving baseline only): {e:#}"
                );
                None
            }
        }
    }

    /// Automatic learn-as-you-go consolidation at the end of a `--learn` / local-private-AI
    /// session: when new verified facts or passing-test experiences were captured during the
    /// session, runs zero-double-load in-process `engine:neural_edit` compilation, evaluates
    /// generated answers + preservation + isolation + rollback, and promotes only when the gate
    /// passes and `policy.auto_promote == AutoPromote::Verified`.
    ///
    /// Strictly local-only (loopback Engine URL) and non-fatal: any compilation or evaluation
    /// failure preserves the previously active revision untouched.
    pub async fn consolidate_on_session_exit(
        &self,
        engine_url_hint: Option<&str>,
        admin_token: Option<String>,
    ) -> Option<String> {
        let policy = self.project.policy();
        if policy.shadow_eval || !policy.auto_compile {
            return None;
        }
        let engine_url = resolve_engine_url(engine_url_hint, policy)?;
        if !is_loopback_url(&engine_url) {
            return None;
        }
        let mem = self.project.memory();
        let cur_facts = mem.load_facts(Some(&WeightScope::Project)).ok()?.len();
        let cur_exps = mem.load_experiences(Some(&WeightScope::Project)).ok()?.len();
        let (init_facts, init_exps, has_active) = self
            .status
            .as_ref()
            .map(|s| {
                (
                    s.verified_facts,
                    s.verified_experiences,
                    s.active_rev.is_some(),
                )
            })
            .unwrap_or((0, 0, false));
        let grew = cur_facts > init_facts || cur_exps > init_exps;
        let has_uncompiled = !has_active && cur_facts > 0;
        if (!grew && !has_uncompiled) || cur_facts == 0 {
            return None;
        }
        let rec = match self
            .project
            .compile(CompileOptions {
                scope: WeightScope::Project,
                compiler_bin: None,
                engine_url: Some(engine_url.clone()),
                admin_token: admin_token.clone(),
                resident_only: true,
            })
            .await
        {
            Ok(r) if r.status == RevisionStatus::Compiled => r,
            Ok(r) if r.status == RevisionStatus::Pending => {
                let why = r
                    .pending_reason
                    .as_deref()
                    .unwrap_or("resident engine unavailable or incompatible");
                return Some(format!(
                    "project learning: kept evidence pending in rev={} (resident compile deferred: {}; preserved active revision)",
                    r.rev, why
                ));
            }
            Ok(_) | Err(_) => return None,
        };
        let backend = rec.compiler.as_str();
        let eval = match self
            .project
            .eval(EvalOptions {
                rev: Some(rec.rev.clone()),
                scope: WeightScope::Project,
                engine_url: Some(engine_url.clone()),
                admin_token: admin_token.clone(),
                ..Default::default()
            })
            .await
        {
            Ok(e) => e,
            Err(_) => {
                return Some(format!(
                    "project learning: compiled rev={} via {backend} (eval skipped; kept prior active revision)",
                    rec.rev
                ));
            }
        };
        if eval.passed
            && policy.auto_promote == AutoPromote::Verified
            && self
                .project
                .promote(PromoteOptions {
                    rev: Some(rec.rev.clone()),
                    scope: WeightScope::Project,
                    force: false,
                    activate: true,
                    engine_url: Some(engine_url),
                    admin_token,
                })
                .await
                .is_ok()
        {
            return Some(format!(
                "project learning: auto-compiled + promoted rev={} via {backend} (facts={cur_facts})",
                rec.rev
            ));
        }
        Some(format!(
            "project learning: compiled rev={} via {backend} (eval passed={}; kept prior active revision)",
            rec.rev, eval.passed
        ))
    }

    /// Expose authorized `(x-org-id, x-project-id)` headers and expected served delta metadata
    /// so every Gen session inference request carries the exact project identity and digest contract.
    pub fn startup_headers(&self) -> StartupLearningHeaders {
        StartupLearningHeaders {
            org_id: self.org_id(),
            project_id: self.project_id(),
            expected_delta_sha256: self.expected_served_delta_sha256(),
            active_delta_sku: self.effective_active_delta_sku(),
        }
    }

    /// Build outbound inference HTTP headers for a Gen session turn, including project scope
    /// authorization and loopback-only Bearer JWT auth for local Engine #320 verification.
    pub fn inference_http_headers_for_url(&self, url: Option<&str>) -> Vec<(String, String)> {
        if self.project.policy().shadow_eval {
            return Vec::new();
        }
        let mut hdrs = self.startup_headers().http_headers();
        hdrs.push(("x-hanzo-authorized-projects".to_string(), self.project_id()));
        if let Some(u) = url {
            let lower = u.to_ascii_lowercase();
            let is_loopback = lower.starts_with("http://127.0.0.1")
                || lower.starts_with("http://localhost")
                || lower.starts_with("http://[::1]");
            if is_loopback {
                if let Some(tok) =
                    super::resolve_engine_admin_token(None, self.project.policy())
                {
                    hdrs.push(("authorization".to_string(), format!("Bearer {tok}")));
                }
            }
        }
        hdrs
    }

    /// Expected `x-hanzo-delta-sha256` digest when a delta-bearing revision is active and not
    /// failed-closed on startup.
    pub fn expected_served_delta_sha256(&self) -> Option<String> {
        if self.startup_restore_error.is_some() {
            return None;
        }
        if let Some(sha) = self.verified_active_delta_sha256.as_deref() {
            return Some(sha.to_string());
        }
        let st = self.status.as_ref()?;
        let is_qualified = st.active_status == Some(RevisionStatus::Qualified);
        let has_delta = st
            .active_artifact_kind
            .is_none_or(ArtifactKind::has_delta);
        if is_qualified && has_delta {
            st.active_delta_sha256.clone()
        } else {
            None
        }
    }

    pub(super) fn effective_active_delta_sku(&self) -> Option<String> {
        if self.startup_restore_error.is_some() {
            return None;
        }
        self.verified_active_delta_sku
            .clone()
            .or_else(|| self.active_delta_sku())
    }

    fn requires_verified_delta_header(&self) -> bool {
        if self.startup_restore_error.is_some() {
            return false;
        }
        if self.verified_active_delta_sha256.is_some() {
            return true;
        }
        if let Some(res) = self.startup_restore.as_ref() {
            if res.reactivated && res.artifact_kind.is_some_and(ArtifactKind::has_delta) {
                return true;
            }
        }
        self.status.as_ref().is_some_and(|st| {
            st.active_status == Some(RevisionStatus::Qualified)
                && st.active_artifact_kind == Some(ArtifactKind::CompressedDeltaBundle)
        })
    }

    /// Fail-closed verification of Engine inference response headers against the active revision's
    /// expected `delta_sha256`.
    ///
    /// Returns `Ok(Some(served_sha))` when `x-hanzo-delta-sha256` is present and valid, `Ok(None)`
    /// when no delta-bearing revision is active, and `Err` whenever a `CompressedDeltaBundle`
    /// revision is active and the response omits or mismatches `x-hanzo-delta-sha256`.
    pub fn verify_served_response_headers<I, K, V>(
        &self,
        response_headers: I,
    ) -> Result<Option<String>>
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<str>,
        V: AsRef<str>,
    {
        let mut served_sha: Option<String> = None;
        for (k, v) in response_headers {
            if k.as_ref().eq_ignore_ascii_case("x-hanzo-delta-sha256") {
                let trimmed = v.as_ref().trim();
                if !trimmed.is_empty() {
                    served_sha = Some(trimmed.to_string());
                }
            }
        }

        if let Some(expected_sha) = self.expected_served_delta_sha256() {
            match served_sha.as_deref() {
                Some(got) if got.eq_ignore_ascii_case(&expected_sha) => Ok(Some(got.to_string())),
                Some(got) => bail!(
                    "Engine inference response x-hanzo-delta-sha256 `{got}` did not match active revision digest `{expected_sha}`"
                ),
                None => bail!(
                    "Engine inference response omitted required x-hanzo-delta-sha256 header for active revision (expected `{expected_sha}`)"
                ),
            }
        } else if self.requires_verified_delta_header() {
            bail!(
                "active CompressedDeltaBundle revision is missing an expected delta_sha256 digest; refusing unverified inference response"
            );
        } else {
            Ok(served_sha)
        }
    }
}

impl ProjectLearning {
    /// Run a real non-mocked startup auto-restore + live Engine inference +
    /// `x-hanzo-delta-sha256` digest check against an actual Engine URL.
    pub async fn verify_live_engine(
        &self,
        opts: VerifyLiveOptions,
    ) -> Result<LiveVerificationReport> {
        self.policy().ensure_updates_allowed()?;
        let engine_url = resolve_engine_url(opts.engine_url.as_deref(), self.policy())
            .ok_or_else(|| {
                anyhow!(
                    "verify-live requires `--engine-url`, `HANZO_ENGINE_URL`, `ENGINE_URL`, or `[learning.compiler].engine_url`"
                )
            })?;
        let admin_token = resolve_engine_admin_token(opts.admin_token.as_deref(), self.policy());

        let prompt = match opts.prompt.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(p) => p.to_string(),
            None => {
                let facts = self.memory().load_facts(Some(&opts.scope)).unwrap_or_default();
                if let Some(first) = facts.first() {
                    format!(
                        "State the verified project rule for scope {} (ref {}).",
                        opts.scope.as_canonical(),
                        first.id
                    )
                } else {
                    "Confirm the active project learning configuration.".to_string()
                }
            }
        };

        if opts.scope == WeightScope::Project {
            let mut sl = SessionLearning {
                project: self.clone(),
                status: self.status(&WeightScope::Project).ok(),
                context: self.recall_context(None, 24).ok().flatten(),
                observer: self.observer(WeightScope::Project),
                startup_restore: None,
                verified_active_delta_sha256: None,
                verified_active_delta_sku: None,
                startup_restore_error: None,
            };
            let res = sl
                .reactivate_current_revision(Some(&engine_url), admin_token.clone())
                .await
                .context("live startup auto-restore failed")?;
            if !res.reactivated {
                bail!(
                    "no Qualified active revision in `.hanzo/weights/current/` to verify live (active_rev={:?})",
                    res.rev
                );
            }
            let headers = sl.startup_headers();
            let reply = sl
                .infer_verified(&engine_url, admin_token, &prompt)
                .await
                .context("live Engine verified inference failed")?;
            let preview = crate::stream::cut(reply.content.trim(), 160);
            let digest_verified = headers.expected_delta_sha256.as_deref().is_none_or(|exp| {
                reply
                    .delta_sha256
                    .as_deref()
                    .is_some_and(|got| got.eq_ignore_ascii_case(exp))
            });
            return Ok(LiveVerificationReport {
                project_id: headers.project_id,
                org_id: headers.org_id,
                engine_url,
                model: self.policy().model.clone(),
                rev: res.rev.unwrap_or_default(),
                artifact_kind: res
                    .artifact_kind
                    .unwrap_or(ArtifactKind::CompressedDeltaBundle),
                delta_sku: res.delta_sku.or(reply.delta_sku),
                expected_delta_sha256: headers.expected_delta_sha256,
                served_delta_sha256: reply.delta_sha256,
                digest_verified,
                engine_mvcc_rev: res.engine_mvcc_rev,
                prompt,
                response_preview: preview,
            });
        }

        // Scoped (e.g. per-agent) live verification.
        let res = self
            .reactivate_current_revision(ReactivateOptions {
                scope: opts.scope.clone(),
                engine_url: Some(engine_url.clone()),
                admin_token: admin_token.clone(),
            })
            .await
            .context("live scoped reactivation failed")?;
        if !res.reactivated {
            bail!(
                "no Qualified active revision for scope `{}` to verify live (active_rev={:?})",
                opts.scope,
                res.rev
            );
        }
        let st = self.status(&opts.scope)?;
        let org_id = super::effective_org_id(
            st.org_id
                .as_deref()
                .or(self.policy().org_id.as_deref()),
        );
        let client = EngineMemoryClient::new(&engine_url, admin_token, self.policy())?;
        let reply = client
            .chat_completion_scoped(&self.policy().model, Some(&org_id), Some(&st.project_id), &prompt)
            .await
            .context("live scoped Engine inference failed")?;
        if let Some(exp) = res.delta_sha256.as_deref() {
            match reply.delta_sha256.as_deref() {
                Some(got) if got.eq_ignore_ascii_case(exp) => {}
                other => bail!(
                    "Engine inference response x-hanzo-delta-sha256 `{other:?}` did not match active revision digest `{exp}`"
                ),
            }
        }
        Ok(LiveVerificationReport {
            project_id: st.project_id,
            org_id,
            engine_url,
            model: self.policy().model.clone(),
            rev: res.rev.unwrap_or_default(),
            artifact_kind: res
                .artifact_kind
                .unwrap_or(ArtifactKind::CompressedDeltaBundle),
            delta_sku: res.delta_sku.or(reply.delta_sku),
            expected_delta_sha256: res.delta_sha256,
            served_delta_sha256: reply.delta_sha256,
            digest_verified: true,
            engine_mvcc_rev: res.engine_mvcc_rev,
            prompt,
            response_preview: crate::stream::cut(reply.content.trim(), 160),
        })
    }
}
