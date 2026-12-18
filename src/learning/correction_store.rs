//! Persistent append-only store for decision-bound human corrections, immediate scoped
//! corrective recall (`< 1 ms`), and explicit revocation/withdrawal tombstones (Tracks 2 & 4).

use std::collections::{HashMap, HashSet};
use std::fs::OpenOptions;
use std::io::{Read, Write};
use std::path::PathBuf;

use anyhow::{Context, Result};
use chrono::Utc;

use super::corrections::{
    build_decision_train_prompts, clamp_str, sha256_str, token_set, CorrectionLogEntry,
    CorrectionScope, CorrectionVerification, FeedbackClassification, HumanCorrectionRecord,
    MessageRole, RevocationOutcome, CORRECTIONS_FILE,
};
use super::memory::MEMORY_DIR_REL;
use super::policy::{ensure_hanzo_gitignore, LearningPolicy};
use super::redact::{contains_secret, redact_secrets};

pub(super) fn is_correction_id(id: &str) -> bool {
    id.strip_prefix("corr_")
        .is_some_and(|suffix| suffix.len() == 12 && suffix.bytes().all(|c| c.is_ascii_hexdigit()))
}

/// Persistent append-only store for decision-bound human corrections and revocations.
#[derive(Debug, Clone)]
pub struct CorrectionStore {
    project_root: PathBuf,
}

impl CorrectionStore {
    pub fn new(project_root: impl Into<PathBuf>) -> Self {
        Self {
            project_root: project_root.into(),
        }
    }

    pub fn corrections_path(&self) -> PathBuf {
        self.project_root
            .join(MEMORY_DIR_REL)
            .join(CORRECTIONS_FILE)
    }

    /// Persist a decision-bound human correction and supersede directly conflicting records
    /// sharing the same scope & high topic overlap.
    #[allow(clippy::too_many_arguments)]
    pub fn record_correction(
        &self,
        policy: &LearningPolicy,
        class: &FeedbackClassification,
        user_id: Option<&str>,
        original_task: Option<&str>,
        original_decision: Option<&str>,
        human_feedback: &str,
        linked_fact_id: Option<String>,
        linked_experience_id: Option<String>,
    ) -> Result<Option<HumanCorrectionRecord>> {
        policy.ensure_updates_allowed()?;
        if policy.privacy.exclude_secrets
            && [
                original_task,
                original_decision,
                Some(&class.normalized_instruction),
            ]
            .into_iter()
            .flatten()
            .any(contains_secret)
        {
            return Ok(None);
        }
        if !class.kind.is_persistent_candidate() || !class.scope.is_persistent() {
            return Ok(None);
        }
        let clean_fb = if policy.privacy.exclude_secrets {
            if contains_secret(human_feedback) {
                return Ok(None);
            }
            redact_secrets(human_feedback).0
        } else {
            human_feedback.trim().to_string()
        };
        let corrected = if class.normalized_instruction.is_empty() {
            clean_fb.clone()
        } else {
            class.normalized_instruction.clone()
        };
        let lesson = match original_task.map(str::trim).filter(|s| !s.is_empty()) {
            Some(t) => format!("When handling `{}`: {}", clamp_str(t, 120), corrected),
            None => corrected.clone(),
        };
        let train_prompts = build_decision_train_prompts(
            original_task,
            original_decision,
            class.kind,
            class.scope,
            &lesson,
        );

        let existing = self.load_active(None, user_id)?;
        let new_toks = token_set(&format!("{corrected} {}", original_task.unwrap_or("")));
        let mut supersedes = Vec::new();
        for prev in &existing {
            if prev.scope != class.scope || prev.user_id.as_deref() != user_id {
                continue;
            }
            let prev_toks = token_set(&format!(
                "{} {}",
                prev.corrected_decision,
                prev.original_task.as_deref().unwrap_or("")
            ));
            let overlap = new_toks.intersection(&prev_toks).count();
            if prev.kind == class.kind && overlap >= 2 && prev.corrected_decision != corrected {
                supersedes.push(prev.id.clone());
            }
        }

        ensure_hanzo_gitignore(&self.project_root)?;
        std::fs::create_dir_all(self.project_root.join(MEMORY_DIR_REL))?;

        let created_at = Utc::now().to_rfc3339();
        let digest = sha256_str(&format!(
            "corr|{}|{}|{}|{}|{}",
            class.kind.as_str(),
            class.scope.as_str(),
            user_id.unwrap_or(""),
            original_task.unwrap_or(""),
            corrected
        ));
        let id = format!("corr_{}", &digest[..12]);
        let record = HumanCorrectionRecord {
            id,
            created_at,
            kind: class.kind,
            scope: class.scope,
            source_role: MessageRole::Human,
            user_id: user_id.map(str::to_string),
            original_task: original_task.map(|s| clamp_str(s.trim(), 300)),
            original_decision: original_decision.map(|s| clamp_str(s.trim(), 300)),
            human_feedback: clean_fb,
            corrected_decision: corrected,
            generalized_lesson: lesson,
            train_prompts,
            verification: CorrectionVerification::default(),
            linked_fact_id,
            linked_experience_id,
            supersedes,
            revoked: false,
            revoked_at: None,
            revoked_by: None,
            sha256: digest,
        };
        self.append_entry(&CorrectionLogEntry::Record(record.clone()))?;
        Ok(Some(record))
    }

    /// Explicitly revoke matching active corrections (by ID, target keywords, or latest when
    /// target is omitted) and emit an immutable tombstone invalidating linked facts/weights.
    pub fn revoke_matching(
        &self,
        target: Option<&str>,
        user_id: Option<&str>,
        reason: &str,
    ) -> Result<RevocationOutcome> {
        let mut active = self.load_active(None, user_id)?;
        active.retain(|r| r.user_id.as_deref() == user_id);
        if active.is_empty() {
            return Ok(RevocationOutcome::default());
        }
        let target_clean = target.map(str::trim).filter(|s| !s.is_empty());
        let matched: Vec<HumanCorrectionRecord> = if let Some(q) = target_clean {
            if let Some(exact) = active.iter().find(|r| r.id == q) {
                vec![exact.clone()]
            } else {
                let q_toks = token_set(q);
                let scored: Vec<(usize, HumanCorrectionRecord)> = active
                    .iter()
                    .filter_map(|r| {
                        let r_toks = token_set(&format!(
                            "{} {} {}",
                            r.human_feedback, r.corrected_decision, r.generalized_lesson
                        ));
                        let ov = q_toks.intersection(&r_toks).count();
                        if !q_toks.is_empty() && ov >= 1 {
                            Some((ov, r.clone()))
                        } else {
                            None
                        }
                    })
                    .collect();
                let max_ov = scored.iter().map(|(ov, _)| *ov).max().unwrap_or(0);
                let hits: Vec<HumanCorrectionRecord> = scored
                    .into_iter()
                    .filter(|(ov, _)| *ov == max_ov)
                    .map(|(_, r)| r)
                    .collect();
                // A miss or tie must not withdraw an arbitrary rule.
                if hits.len() != 1 || q.starts_with("corr_") {
                    return Ok(RevocationOutcome::default());
                }
                hits
            }
        } else {
            active.into_iter().rev().take(1).collect()
        };

        self.append_revocation(&matched, reason)
    }

    /// Explicit users of the CLI must never fall back to fuzzy or latest matching.
    pub fn revoke_exact(
        &self,
        id: &str,
        scope: CorrectionScope,
        user_id: Option<&str>,
    ) -> Result<RevocationOutcome> {
        anyhow::ensure!(
            is_correction_id(id) && scope.is_persistent(),
            "expected a full correction ID and persistent scope"
        );
        let record = self
            .load_active(Some(&[scope]), user_id)?
            .into_iter()
            .find(|r| r.id == id && r.user_id.as_deref() == user_id)
            .context("no matching active correction in this scope")?;
        self.append_revocation(&[record], "explicit withdrawal by ID")
    }

    fn append_revocation(
        &self,
        matched: &[HumanCorrectionRecord],
        reason: &str,
    ) -> Result<RevocationOutcome> {
        let mut outcome = RevocationOutcome::default();
        for r in matched {
            outcome.revoked_correction_ids.push(r.id.clone());
            if let Some(ref fid) = r.linked_fact_id {
                outcome.revoked_fact_ids.push(fid.clone());
            }
            if let Some(ref eid) = r.linked_experience_id {
                outcome.revoked_experience_ids.push(eid.clone());
            }
        }
        if outcome.revoked_correction_ids.is_empty() {
            return Ok(outcome);
        }
        outcome.invalidates_compiled_weights = true;
        let revoked_at = Utc::now().to_rfc3339();
        let rev_id = format!(
            "revk_{}",
            &sha256_str(&format!(
                "{revoked_at}|{}",
                outcome.revoked_correction_ids.join(",")
            ))[..12]
        );
        self.append_entry(&CorrectionLogEntry::Revocation {
            revocation_id: rev_id,
            revoked_at,
            target_ids: outcome.revoked_correction_ids.clone(),
            linked_fact_ids: outcome.revoked_fact_ids.clone(),
            linked_experience_ids: outcome.revoked_experience_ids.clone(),
            reason: redact_secrets(reason.trim()).0,
            invalidates_compiled_weights: true,
        })?;
        Ok(outcome)
    }

    /// Return the sets of all revoked/superseded `(correction_ids, fact_ids, experience_ids)`.
    pub fn revoked_ids(&self) -> Result<(HashSet<String>, HashSet<String>, HashSet<String>)> {
        let entries = self.load_entries()?;
        let mut c_ids = HashSet::new();
        let mut f_ids = HashSet::new();
        let mut e_ids = HashSet::new();
        for entry in &entries {
            match entry {
                CorrectionLogEntry::Revocation {
                    target_ids,
                    linked_fact_ids,
                    linked_experience_ids,
                    ..
                } => {
                    c_ids.extend(target_ids.iter().cloned());
                    f_ids.extend(linked_fact_ids.iter().cloned());
                    e_ids.extend(linked_experience_ids.iter().cloned());
                }
                CorrectionLogEntry::Record(r) if !r.supersedes.is_empty() => {
                    c_ids.extend(r.supersedes.iter().cloned());
                }
                _ => {}
            }
        }
        for entry in entries {
            if let CorrectionLogEntry::Record(r) = entry {
                if c_ids.contains(&r.id) {
                    if let Some(fid) = r.linked_fact_id {
                        f_ids.insert(fid);
                    }
                    if let Some(eid) = r.linked_experience_id {
                        e_ids.insert(eid);
                    }
                }
            }
        }
        Ok((c_ids, f_ids, e_ids))
    }

    /// Load all active (non-revoked, non-superseded) corrections filtered by optional scope/user.
    pub fn load_active(
        &self,
        scopes: Option<&[CorrectionScope]>,
        user_id: Option<&str>,
    ) -> Result<Vec<HumanCorrectionRecord>> {
        let entries = self.load_entries()?;
        let mut by_id: HashMap<String, HumanCorrectionRecord> = HashMap::new();
        let mut order: Vec<String> = Vec::new();
        let mut revoked: HashSet<String> = HashSet::new();

        for entry in entries {
            match entry {
                CorrectionLogEntry::Record(r) => {
                    for sup in &r.supersedes {
                        revoked.insert(sup.clone());
                    }
                    if !by_id.contains_key(&r.id) {
                        order.push(r.id.clone());
                    }
                    by_id.insert(r.id.clone(), r);
                }
                CorrectionLogEntry::Revocation { target_ids, .. } => {
                    revoked.extend(target_ids);
                }
                CorrectionLogEntry::VerificationUpdate {
                    target_id,
                    verification,
                    corrected_decision,
                    ..
                } => {
                    if let Some(rec) = by_id.get_mut(&target_id) {
                        rec.verification = verification;
                        if let Some(dec) = corrected_decision {
                            rec.corrected_decision = dec;
                        }
                    }
                }
            }
        }

        let mut out = Vec::new();
        for id in order {
            if revoked.contains(&id) {
                continue;
            }
            let Some(rec) = by_id.remove(&id) else {
                continue;
            };
            if rec.revoked {
                continue;
            }
            if let Some(allowed) = scopes {
                if !allowed.contains(&rec.scope) {
                    continue;
                }
            }
            if rec.scope == CorrectionScope::Personal && rec.user_id.as_deref() != user_id {
                continue;
            }
            out.push(rec);
        }
        Ok(out)
    }

    /// Immediate `< 1 ms` scoped corrective recall for the next turn.
    pub fn recall_for_task(
        &self,
        task_prompt: &str,
        authorized_scopes: &[CorrectionScope],
        user_id: Option<&str>,
        max_items: usize,
    ) -> Result<Vec<HumanCorrectionRecord>> {
        if max_items == 0 || authorized_scopes.is_empty() {
            return Ok(Vec::new());
        }
        let active = self.load_active(Some(authorized_scopes), user_id)?;
        if active.is_empty() {
            return Ok(Vec::new());
        }
        let q_toks = token_set(task_prompt);
        let mut scored: Vec<(usize, usize, HumanCorrectionRecord)> = Vec::new();
        for (idx, rec) in active.into_iter().enumerate() {
            let r_toks = token_set(&format!(
                "{} {} {} {}",
                rec.original_task.as_deref().unwrap_or(""),
                rec.corrected_decision,
                rec.generalized_lesson,
                rec.train_prompts.join(" ")
            ));
            let overlap = q_toks.intersection(&r_toks).count();
            if overlap > 0 {
                scored.push((overlap, idx, rec));
            }
        }
        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        Ok(scored
            .into_iter()
            .take(max_items)
            .map(|(_, _, r)| r)
            .collect())
    }

    // Keep repository-provided symlinks and devices outside the correction log.
    fn check_directories(&self) -> Result<()> {
        for dir in [".hanzo", MEMORY_DIR_REL] {
            match std::fs::symlink_metadata(self.project_root.join(dir)) {
                Ok(meta) => anyhow::ensure!(meta.is_dir(), "invalid correction directory"),
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => return Err(err.into()),
            }
        }
        Ok(())
    }

    fn log_options() -> OpenOptions {
        let mut options = OpenOptions::new();
        options.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options
                .mode(0o600)
                .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
        }
        options
    }

    fn load_entries(&self) -> Result<Vec<CorrectionLogEntry>> {
        self.check_directories()?;
        let path = self.corrections_path();
        let mut f = match Self::log_options().open(&path) {
            Ok(f) => f,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(err) => return Err(err).with_context(|| format!("reading {}", path.display())),
        };
        anyhow::ensure!(f.metadata()?.is_file(), "invalid correction log");
        f.lock_shared()?;
        let mut raw = String::new();
        f.read_to_string(&mut raw)?;
        drop(f);
        let mut out = Vec::new();
        for (i, line) in raw.lines().enumerate() {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            let entry: CorrectionLogEntry = serde_json::from_str(t)
                .with_context(|| format!("parsing line {} of {}", i + 1, path.display()))?;
            out.push(entry);
        }
        Ok(out)
    }

    fn append_entry(&self, entry: &CorrectionLogEntry) -> Result<()> {
        self.check_directories()?;
        ensure_hanzo_gitignore(&self.project_root)?;
        std::fs::create_dir_all(self.project_root.join(MEMORY_DIR_REL))?;
        let path = self.corrections_path();
        let line = serde_json::to_string(entry)?;
        let mut f = Self::log_options().create(true).append(true).open(&path)?;
        anyhow::ensure!(f.metadata()?.is_file(), "invalid correction log");
        f.lock()?;
        writeln!(f, "{line}")?;
        f.sync_all()?;
        Ok(())
    }
}

/// Process one human-role turn inside [`super::memory::ExperienceObserver`]: classify feedback,
/// execute revocations, ignore temporary/non-persistent/bypass turns, or bind persistent
/// corrections to `(original_task, original_decision)` with explicit `train_prompts`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn process_human_turn(
    store: &super::memory::MemoryStore,
    policy: &LearningPolicy,
    default_scope: &super::policy::WeightScope,
    user_id: Option<&str>,
    last_user_task: &mut Option<String>,
    last_agent_decision: Option<&str>,
    text: &str,
) -> (usize, usize, usize) {
    use super::corrections::{classify_human_feedback, FeedbackKind, MessageRole};
    use super::memory::SignalProvenance;

    let class = classify_human_feedback(MessageRole::Human, text, last_agent_decision.is_some());
    let cstore = CorrectionStore::new(store.project_root());
    match class.kind {
        FeedbackKind::Revocation => {
            let n = cstore
                .revoke_matching(class.revocation_target.as_deref(), user_id, text)
                .map(|o| o.revoked_correction_ids.len())
                .unwrap_or(0);
            (0, 0, n)
        }
        FeedbackKind::TemporaryInstruction
        | FeedbackKind::RefusedPolicyBypass
        | FeedbackKind::IgnoredNonHuman => (0, 0, 0),
        FeedbackKind::Neutral => {
            let t = text.trim();
            if !t.is_empty() {
                *last_user_task = Some(clamp_str(t, 300));
            }
            (0, 0, 0)
        }
        FeedbackKind::Preference
        | FeedbackKind::FactualCorrection
        | FeedbackKind::ProceduralCorrection
        | FeedbackKind::Reinforcement => {
            if !class.scope.is_persistent() {
                return (0, 0, 0);
            }
            let target = if class.normalized_instruction.is_empty() {
                text.trim().to_string()
            } else {
                class.normalized_instruction.clone()
            };
            if policy.privacy.exclude_secrets
                && [
                    last_user_task.as_deref(),
                    last_agent_decision,
                    Some(&target),
                    Some(text),
                ]
                .into_iter()
                .flatten()
                .any(contains_secret)
            {
                *last_user_task = None;
                return (0, 0, 0);
            }
            let prompts = build_decision_train_prompts(
                last_user_task.as_deref(),
                last_agent_decision,
                class.kind,
                class.scope,
                &target,
            );
            let wscope = class
                .scope
                .to_weight_scope(user_id)
                .unwrap_or_else(|| default_scope.clone());
            let mut exps = 0usize;
            let mut facts = 0usize;
            let exp_id = store
                .record_experience(
                    policy,
                    wscope.clone(),
                    SignalProvenance::UserCorrection,
                    &target,
                    None,
                    Vec::new(),
                )
                .ok()
                .map(|e| {
                    exps += 1;
                    e.id
                });
            let corr_id = cstore
                .record_correction(
                    policy,
                    &class,
                    user_id,
                    last_user_task.as_deref(),
                    last_agent_decision,
                    text,
                    None,
                    exp_id.clone(),
                )
                .ok()
                .flatten()
                .map(|r| r.id);
            if let Ok(fact) = store.record_fact_with_decision_prompts(
                policy,
                wscope,
                SignalProvenance::UserCorrection,
                &target,
                vec![
                    "user-correction".to_string(),
                    class.kind.as_str().to_string(),
                ],
                exp_id.clone(),
                prompts,
                corr_id,
                last_agent_decision.map(str::to_string),
            ) {
                facts += 1;
                let _ = cstore.record_correction(
                    policy,
                    &class,
                    user_id,
                    last_user_task.as_deref(),
                    last_agent_decision,
                    text,
                    Some(fact.id),
                    exp_id,
                );
            }
            // Consume the bound decision context so subsequent standalone preferences do not
            // falsely inherit an earlier unrelated task.
            *last_user_task = None;
            (facts, exps, 0)
        }
    }
}
