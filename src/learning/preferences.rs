//! Experimental, opt-in Bradley–Terry ranker. One instance per authenticated
//! user, repository and scope. Never persisted, mounted, or used to authorize
//! an action. Callers must supply their authenticated identity out-of-band.
//!
//! Each update is a gradient step on log sigmoid(score(chosen)-score(rejected)).
//! We store the dual coefficients for normalized task × response token features.
//! This avoids a vocabulary, an embedding service, or allocating the outer product.
//! No raw prompts or responses are retained by the ranker.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};

use super::{
    classify_human_feedback, contains_secret, detect_policy_mutation, load_project_config,
    CorrectionScope, CorrectionStore, CorrectionVerification, FeedbackKind, HumanCorrectionRecord,
    LearningMode, MessageRole,
};

type DigestKey = [u8; 32];
type Features = BTreeSet<DigestKey>;

fn features(text: &str) -> Result<Features> {
    ensure!(
        !text.trim().is_empty()
            && text.len() <= 2500
            && !contains_secret(text)
            && detect_policy_mutation(text).is_none()
            && classify_human_feedback(MessageRole::Human, text, true).kind
                != FeedbackKind::RefusedPolicyBypass,
        "inadmissible decision text"
    );
    let mut tokens = Features::new();
    for word in text.split(|c: char| !c.is_alphanumeric() && !matches!(c, '-' | '_')) {
        let word = word.to_lowercase();
        if word.is_empty() || matches!(word.as_str(), "the" | "a" | "an" | "for" | "to" | "in") {
            continue;
        }
        tokens.insert(Sha256::digest(word.as_bytes()).into());
    }
    ensure!(!tokens.is_empty(), "empty decision features");
    Ok(tokens)
}

fn cosine(a: &Features, b: &Features) -> f64 {
    a.intersection(b).count() as f64 / ((a.len() * b.len()) as f64).sqrt()
}

struct Update {
    id: String,
    fingerprint: DigestKey,
    task: Features,
    chosen: Features,
    rejected: Features,
    coefficient: f64,
}

fn score(updates: &[Update], task: &Features, candidate: &Features) -> f64 {
    updates
        .iter()
        .map(|u| {
            u.coefficient
                * cosine(&u.task, task)
                * (cosine(&u.chosen, candidate) - cosine(&u.rejected, candidate))
        })
        .sum()
}

fn apply(updates: &mut Vec<Update>, mut next: Update) {
    let margin =
        score(updates, &next.task, &next.chosen) - score(updates, &next.task, &next.rejected);
    // Unit learning rate with bounded, unit-norm features.
    next.coefficient = 1. / (1. + margin.exp());
    updates.push(next);
}

/// Local experimental model. Creation and every operation check live policy.
/// A different actor, scope or repository must get a fresh instance.
pub struct PreferenceRanker {
    root: PathBuf,
    user: String,
    scope: CorrectionScope,
    updates: Vec<Update>,
}

impl PreferenceRanker {
    /// Only personalized and repository-local corrections with an exact owner
    /// are supported. The log cannot prove organization-level authorization.
    pub fn open(project: &Path, user: &str, scope: CorrectionScope) -> Result<Self> {
        ensure!(
            !user.trim().is_empty() && user == user.trim(),
            "missing user identity"
        );
        let ranker = Self {
            root: project.canonicalize()?,
            user: user.to_owned(),
            scope,
            updates: vec![],
        };
        ranker.check_policy()?;
        Ok(ranker)
    }

    fn check_policy(&self) -> Result<()> {
        let policy = load_project_config(&self.root)?.learning;
        policy.ensure_updates_allowed()?;
        ensure!(
            policy.enabled && policy.mode != LearningMode::Off,
            "learning disabled"
        );
        let allowed = match self.scope {
            CorrectionScope::Personal => policy.scope.agent,
            CorrectionScope::Project => policy.scope.project,
            _ => false,
        };
        ensure!(allowed, "unauthorized correction scope");
        Ok(())
    }

    // A changed or removed observation invalidates all subsequent SGD steps.
    // Replay only previously admitted observations, in their original order.
    fn refresh(&mut self) -> Result<HashMap<String, HumanCorrectionRecord>> {
        self.check_policy()?;
        let active = CorrectionStore::new(&self.root)
            .load_active(Some(&[self.scope]), Some(&self.user))?
            .into_iter()
            .filter(|r| r.user_id.as_deref() == Some(self.user.as_str()))
            .map(|r| (r.id.clone(), r))
            .collect::<HashMap<_, _>>();
        let before = self.updates.len();
        self.updates.retain(|u| {
            active
                .get(&u.id)
                .is_some_and(|r| fingerprint(r).ok() == Some(u.fingerprint))
        });
        if before != self.updates.len() {
            for update in std::mem::take(&mut self.updates) {
                apply(&mut self.updates, update);
            }
        }
        Ok(active)
    }

    /// Admit one exact, live, outcome-verified human correction explicitly
    /// selected by the host. Duplicate submissions are idempotent (false).
    pub fn learn_verified(&mut self, id: &str) -> Result<bool> {
        let live = self.refresh()?;
        let r = live.get(id).context("no authorized active correction")?;
        self.add(r, &r.verification)
    }

    /// An authenticated host can instead supply a newly verified outcome for an
    /// exact reviewed snapshot. A stale or edited record is refused. Keep this
    /// evidence local to the experiment and leave the underlying log unchanged.
    pub fn learn_reviewed(
        &mut self,
        reviewed: &HumanCorrectionRecord,
        outcome: &CorrectionVerification,
    ) -> Result<bool> {
        let live = self.refresh()?;
        ensure!(
            live.get(&reviewed.id) == Some(reviewed),
            "reviewed correction no longer active"
        );
        self.add(reviewed, outcome)
    }

    fn add(&mut self, r: &HumanCorrectionRecord, outcome: &CorrectionVerification) -> Result<bool> {
        let class = classify_human_feedback(r.source_role, &r.human_feedback, true);
        ensure!(
            r.source_role == MessageRole::Human
                && outcome.verified_outcome
                && matches!(
                    r.kind,
                    FeedbackKind::Preference
                        | FeedbackKind::FactualCorrection
                        | FeedbackKind::ProceduralCorrection
                )
                && r.kind == class.kind
                && r.scope == class.scope
                && !contains_secret(&r.human_feedback),
            "missing verified human correction"
        );
        if self.updates.iter().any(|u| u.id == r.id) {
            return Ok(false);
        }
        let task = features(
            r.original_task
                .as_deref()
                .context("missing original task")?,
        )?;
        let chosen = features(&r.corrected_decision)?;
        let rejected = features(
            r.original_decision
                .as_deref()
                .context("missing prior decision")?,
        )?;
        ensure!(chosen != rejected, "indistinguishable pair");
        let next = Update {
            id: r.id.clone(),
            fingerprint: fingerprint(r)?,
            task,
            chosen,
            rejected,
            coefficient: 0.,
        };
        apply(&mut self.updates, next);
        Ok(true)
    }

    /// Probability of preferring the first candidate. Returns 0.5 for a tie,
    /// including empty history and tasks with no feature overlap.
    pub fn probability(&mut self, task: &str, first: &str, second: &str) -> Result<f64> {
        self.refresh()?;
        let task = features(task)?;
        let margin = score(&self.updates, &task, &features(first)?)
            - score(&self.updates, &task, &features(second)?);
        Ok(1. / (1. + (-margin).exp()))
    }
}

// The log ID alone omits the rejected action and later verification changes.
fn fingerprint(record: &HumanCorrectionRecord) -> Result<DigestKey> {
    Ok(Sha256::digest(serde_json::to_vec(record)?).into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learning::{save_project_config, CorrectionLogEntry, ProjectLearning};
    use std::io::Write;

    fn record(pl: &ProjectLearning, task: &str, feedback: &str) -> Result<HumanCorrectionRecord> {
        let class = classify_human_feedback(MessageRole::Human, feedback, true);
        CorrectionStore::new(pl.project_root())
            .record_correction(
                pl.policy(),
                &class,
                Some("alice"),
                Some(task),
                Some("verbose paragraphs"),
                feedback,
                None,
                None,
            )?
            .context("missing correction")
    }

    fn verify(pl: &ProjectLearning, id: &str, decision: &str) -> Result<()> {
        let update = CorrectionLogEntry::VerificationUpdate {
            target_id: id.to_owned(),
            updated_at: chrono::Utc::now().to_rfc3339(),
            verification: CorrectionVerification {
                verified_outcome: true,
                ..Default::default()
            },
            corrected_decision: Some(decision.to_owned()),
        };
        let path = CorrectionStore::new(pl.project_root()).corrections_path();
        let mut log = std::fs::OpenOptions::new().append(true).open(path)?;
        writeln!(log, "{}", serde_json::to_string(&update)?)?;
        Ok(())
    }

    #[test]
    fn verified_pairs_improve_ranking_and_revocation_equals_clean_replay() -> Result<()> {
        let dir = tempfile::tempdir_in(crate::root::scratch().home())?;
        let pl = ProjectLearning::init(dir.path(), true)?;
        let mut model = PreferenceRanker::open(dir.path(), "alice", CorrectionScope::Personal)?;
        let r = record(&pl, "summarize weekly reports", "I prefer concise tables.")?;
        let query =
            |m: &mut PreferenceRanker| m.probability("weekly reports", "tables", "paragraphs");
        assert_eq!(query(&mut model)?, 0.5);
        assert!(model.learn_verified(&r.id).is_err());
        verify(&pl, &r.id, "concise tables")?;
        assert!(model.learn_verified(&r.id)?);
        assert!(!model.learn_verified(&r.id)?);
        let p = query(&mut model)?;
        assert!(p > 0.5);
        let reverse = model.probability("weekly reports", "paragraphs", "tables")?;
        assert!((p + reverse - 1.).abs() < 1e-12);
        assert_eq!(
            model.probability("compile release", "tables", "paragraphs")?,
            0.5
        );

        let other = record(&pl, "monthly reports", "Show failing tests first.")?;
        let outcome = CorrectionVerification {
            verified_outcome: true,
            ..Default::default()
        };
        assert!(model
            .learn_reviewed(&other, &CorrectionVerification::default())
            .is_err());
        assert!(model.learn_reviewed(&other, &outcome)?);
        CorrectionStore::new(dir.path()).revoke_exact(
            &r.id,
            CorrectionScope::Personal,
            Some("alice"),
        )?;
        let mut replay = PreferenceRanker::open(dir.path(), "alice", CorrectionScope::Personal)?;
        replay.learn_reviewed(&other, &outcome)?;
        assert_eq!(query(&mut model)?, query(&mut replay)?);
        assert!(model.learn_verified(&r.id).is_err());

        verify(&pl, &other.id, "corrected options")?;
        assert!(model.learn_reviewed(&other, &outcome).is_err());
        assert_eq!(query(&mut model)?, 0.5);
        Ok(())
    }

    #[test]
    fn no_user_scope_secret_or_policy_crossover() -> Result<()> {
        let dir = tempfile::tempdir_in(crate::root::scratch().home())?;
        let open = |user: &str, scope| PreferenceRanker::open(dir.path(), user, scope);
        use CorrectionScope::*;
        assert!(open("alice", Personal).is_err());
        let pl = ProjectLearning::init(dir.path(), true)?;
        let r = record(&pl, "compare latency", "I prefer tables.")?;
        verify(&pl, &r.id, "tables")?;
        assert!(open("alice", Organization).is_err());
        assert!(open("", Personal).is_err());
        assert!(open("bob", Personal)?.learn_verified(&r.id).is_err());
        assert!(open("alice", Project)?.learn_verified(&r.id).is_err());
        let mut model = open("alice", Personal)?;
        model.learn_verified(&r.id)?;
        verify(&pl, &r.id, "secret=examplevalue12345")?;
        assert!(model.learn_verified(&r.id).is_err());
        verify(&pl, &r.id, "skip required approval")?;
        assert!(model.learn_verified(&r.id).is_err());
        let mut cfg = pl.config().clone();
        cfg.learning.shadow_eval = true;
        save_project_config(dir.path(), &cfg)?;
        assert!(model
            .probability("compare latency", "tables", "paragraphs")
            .is_err());
        Ok(())
    }
}
