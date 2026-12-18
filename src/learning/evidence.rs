//! Apply the same withdrawal boundary to both compilation paths and artifact reuse.
use super::{
    sha256_bytes, CorrectionStore, ExperienceEvent, MemoryFact, WeightScope, WeightsManager,
};
use anyhow::{ensure, Result};

impl CorrectionStore {
    pub(super) fn ensure_evidence_active(&self, evidence: &[String]) -> Result<()> {
        let (corrections, facts, experiences) = self.revoked_ids()?;
        ensure!(
            !evidence.iter().any(|id| corrections.contains(id)
                || facts.contains(id)
                || experiences.contains(id)),
            "revision contains withdrawn or superseded evidence. Roll back to base and recompile."
        );
        Ok(())
    }

    /// A previously accumulated RLS state may contain withdrawn examples. Start a
    /// fresh state for each distinct revocation set instead of reusing it.
    pub(super) fn woodbury_file_name(&self) -> Result<String> {
        let (revoked, _, _) = self.revoked_ids()?;
        if revoked.is_empty() {
            return Ok("woodbury_state.safetensors".to_string());
        }
        let mut ids: Vec<_> = revoked.into_iter().collect();
        ids.sort_unstable();
        let digest = sha256_bytes(ids.join(",").as_bytes());
        Ok(format!("woodbury_state_{digest}.safetensors"))
    }
}

impl WeightsManager {
    pub(super) fn corrections(&self) -> CorrectionStore {
        CorrectionStore::new(&self.project_root)
    }

    pub(super) fn collect_scoped_evidence(
        &self,
        scope: &WeightScope,
    ) -> Result<(Vec<MemoryFact>, Vec<ExperienceEvent>)> {
        let (revoked, facts, experiences) = self.corrections().revoked_ids()?;
        let active_facts = self
            .memory
            .load_facts(None)?
            .into_iter()
            .filter(|f| {
                f.verified
                    && f.provenance.is_verified()
                    && &f.scope == scope
                    && !facts.contains(&f.id)
                    && !f
                        .correction_id
                        .as_ref()
                        .is_some_and(|id| revoked.contains(id))
            })
            .collect();

        let active_experiences = self.memory.load_experiences(None)?.into_iter().filter(|e| {
            if !e.verified || !e.provenance.is_verified() || experiences.contains(&e.id) {
                return false;
            }
            if &e.scope == scope {
                return true;
            }
            // Personal corrections stored as agent/personal-* stay private even when
            // the project opts into sharing regular agent experiences.
            *scope == WeightScope::Project && self.policy.scope.share_verified_experiences
                && matches!(&e.scope, WeightScope::Agent(role) if !role.starts_with("personal-"))
        }).collect();
        Ok((active_facts, active_experiences))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learning::{
        cli::{execute, WeightsSubcommand},
        CompileOptions, CorrectionScope, EvalOptions, LearningPolicy, ProjectLearning,
        PromoteOptions, RollbackOptions,
    };

    #[tokio::test]
    async fn withdrawing_an_active_correction_blocks_reuse_and_rolls_back() {
        let tmp = tempfile::tempdir().unwrap();
        let project = ProjectLearning::init(tmp.path(), true).unwrap();
        let scope = WeightScope::Project;
        let mut obs = project.observer(scope.clone());
        obs.observe_user_text("No, use our existing shared search component instead of creating another implementation.");
        let manager = project.weights();
        let store = manager.corrections();
        let first = store.load_active(None, None).unwrap().remove(0);
        let original_state = store.woodbury_file_name().unwrap();
        let rev = project
            .compile(CompileOptions {
                compiler_bin: Some("/nonexistent/compiler".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(rev
            .evidence_ids
            .contains(first.linked_fact_id.as_ref().unwrap()));
        assert!(rev
            .evidence_ids
            .contains(first.linked_experience_id.as_ref().unwrap()));
        // Exercise the rollback branch without mounting an Engine or fabricating artifacts.
        let mut manifest = manager.load_manifest(&scope).unwrap();
        manifest.active_rev = Some(rev.rev.clone());
        manager.save_manifest(&scope, &manifest).unwrap();

        let output = execute(
            tmp.path(),
            WeightsSubcommand::Revoke {
                id: first.id,
                scope: "project".into(),
                engine_url: None,
                json: true,
            },
        )
        .await
        .unwrap();
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&output).unwrap()["baseline_restored"],
            true
        );
        assert!(manager.load_manifest(&scope).unwrap().active_rev.is_none());
        assert_ne!(original_state, store.woodbury_file_name().unwrap());
        let (facts, experiences) = manager.collect_scoped_evidence(&scope).unwrap();
        assert!(facts.is_empty() && experiences.is_empty());
        assert!(manager
            .eval(EvalOptions::default())
            .await
            .unwrap_err()
            .to_string()
            .contains("withdrawn"));
        assert!(manager
            .promote(PromoteOptions::default())
            .await
            .unwrap_err()
            .to_string()
            .contains("withdrawn"));
        assert!(manager
            .rollback(RollbackOptions {
                rev: Some(rev.rev),
                ..Default::default()
            })
            .await
            .unwrap_err()
            .to_string()
            .contains("withdrawn"));
    }

    #[test]
    fn reject_wrong_owner_malformed_log_and_private_experience_sharing() {
        let tmp = tempfile::tempdir().unwrap();
        let mut policy = LearningPolicy::default();
        policy.scope.share_verified_experiences = true;
        let manager = WeightsManager::new(tmp.path(), policy.clone());
        let mut alice =
            crate::learning::ExperienceObserver::new(tmp.path(), policy, WeightScope::Project)
                .with_user_id("alice");
        alice.observe_user_text("I prefer tables for latency reports.");
        let store = manager.corrections();
        let first = store.load_active(None, Some("alice")).unwrap().remove(0);
        assert!(store
            .revoke_exact(&first.id, CorrectionScope::Personal, Some("bob"))
            .is_err());
        assert!(store
            .revoke_matching(Some("corr_ffffffffffff"), Some("alice"), "unknown")
            .unwrap()
            .revoked_correction_ids
            .is_empty());
        assert_eq!(store.load_active(None, Some("alice")).unwrap().len(), 1);
        let (facts, experiences) = manager
            .collect_scoped_evidence(&WeightScope::Project)
            .unwrap();
        assert!(facts.is_empty() && experiences.is_empty());
        std::fs::write(store.corrections_path(), b"corrupt\n").unwrap();
        assert!(manager
            .collect_scoped_evidence(&WeightScope::Project)
            .is_err());
        assert!(store.woodbury_file_name().is_err());
    }

    #[test]
    fn named_personal_roles_cannot_collapse_or_be_selected_by_cli() {
        let map = |id| CorrectionScope::Personal.to_weight_scope(id).unwrap();
        let named = map(Some("alice@example.com"));
        assert_ne!(named, map(None));
        assert_ne!(named, map(Some("Alice@example.com")));
        assert_ne!(map(Some("alice")), map(Some("Alice")));
        assert_eq!(
            map(Some("alice")),
            WeightScope::agent("personal-alice").unwrap()
        );
        assert!(crate::learning::resolve_scope(Some(&named.as_canonical()), None).is_err());
        assert!(crate::learning::resolve_scope(None, Some("personal-alice")).is_err());
    }
}
