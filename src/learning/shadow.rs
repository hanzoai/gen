//! Opt-in, aggregate-only evaluation of human corrections. One workflow is one
//! opted-in Gen session with a visible assistant decision or tool call. A repeat is an equivalent human correction
//! after a fresh agent decision in that same workflow, a proxy for repeat error.
//! No prompts, tool arguments, identities, timestamps or fingerprints go to disk.

use std::collections::HashSet;
use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::{
    classify_human_feedback, contains_secret, ensure_hanzo_gitignore, FeedbackKind, MessageRole,
    MEMORY_DIR_REL,
};
use crate::event::Kind;

const METRICS: &str = "shadow_eval.json";
const LOCK: &str = "shadow_eval.lock";

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Counts {
    sessions_started: u64,
    workflows: u64,
    corrections: u64,
    repeat_errors: u64,
}

/// Both rates are undefined until a denominator has been observed.
#[derive(Debug, Default, Serialize)]
pub struct ShadowSummary {
    pub sessions_started: u64,
    pub workflows: u64,
    pub corrections: u64,
    pub repeat_errors: u64,
    pub corrections_per_100_workflows: Option<f64>,
    /// Fraction of corrections that repeated within the same workflow.
    pub repeat_error_rate: Option<f64>,
}

fn check_dir(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(m) => ensure!(m.is_dir(), "shadow metrics require a local directory"),
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    Ok(())
}

fn load(dir: &Path) -> Result<Counts> {
    let path = dir.join(METRICS);
    match fs::symlink_metadata(&path) {
        Ok(m) => ensure!(
            m.is_file() && m.len() <= 1024,
            "invalid shadow metrics file"
        ),
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Counts::default()),
        Err(e) => return Err(e.into()),
    }
    let counts: Counts = serde_json::from_slice(&fs::read(path)?)?;
    ensure!(
        counts.workflows <= counts.sessions_started
            && counts.repeat_errors <= counts.corrections
            && (counts.workflows > 0 || counts.corrections == 0),
        "invalid shadow counts"
    );
    Ok(counts)
}

/// Read a snapshot without changing the project, even after opting out.
pub fn summary(project_root: &Path) -> Result<ShadowSummary> {
    check_dir(&project_root.join(".hanzo"))?;
    let dir = project_root.join(MEMORY_DIR_REL);
    check_dir(&dir)?;
    let Counts {
        sessions_started,
        workflows,
        corrections,
        repeat_errors,
    } = load(&dir)?;
    Ok(ShadowSummary {
        sessions_started,
        workflows,
        corrections,
        repeat_errors,
        corrections_per_100_workflows: (workflows > 0)
            .then(|| 100.0 * corrections as f64 / workflows as f64),
        repeat_error_rate: (corrections > 0).then(|| repeat_errors as f64 / corrections as f64),
    })
}

fn update(root: &Path, edit: impl FnOnce(&mut Counts)) -> Result<()> {
    let dir = root.join(MEMORY_DIR_REL);
    check_dir(&root.join(".hanzo"))?;
    check_dir(&dir)?;
    let lock_path = dir.join(LOCK);
    let mut opts = fs::OpenOptions::new();
    opts.create(true).truncate(false).read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let lock = opts.open(lock_path)?;
    ensure!(lock.metadata()?.is_file(), "invalid shadow lock");
    // Serialize read/modify/write across simultaneous agents. The lock file
    // stays put as private::write replaces the metrics inode atomically.
    lock.lock()?;
    let mut counts = load(&dir)?;
    edit(&mut counts);
    crate::private::write(&dir.join(METRICS), &serde_json::to_vec(&counts)?)?;
    Ok(())
}

/// The digest set is discarded at session end. Exclude it from Debug as well.
#[derive(Clone, Default)]
pub(super) struct ShadowObserver {
    observed: bool,
    decision: bool,
    seen: HashSet<[u8; 32]>,
}

impl std::fmt::Debug for ShadowObserver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShadowObserver").finish_non_exhaustive()
    }
}

impl ShadowObserver {
    pub(super) fn begin(root: &Path) -> Result<Self> {
        check_dir(&root.join(".hanzo"))?;
        check_dir(&root.join(MEMORY_DIR_REL))?;
        ensure_hanzo_gitignore(root)?;
        fs::create_dir_all(root.join(MEMORY_DIR_REL))?;
        update(root, |c| {
            c.sessions_started = c.sessions_started.saturating_add(1)
        })?;
        Ok(Self::default())
    }

    fn decision(&mut self, root: &Path) {
        if !self.observed {
            if update(root, |c| c.workflows = c.workflows.saturating_add(1)).is_err() {
                crate::warn("shadow evaluation could not count this workflow");
                return;
            }
            self.observed = true;
        }
        self.decision = true;
    }

    pub(super) fn observe(&mut self, root: &Path, kind: Kind, payload: &Value) {
        match kind {
            Kind::ToolCall => self.decision(root),
            Kind::Message => {
                let Some(text) = payload
                    .get("text")
                    .and_then(Value::as_str)
                    .filter(|t| !t.trim().is_empty())
                else {
                    return;
                };
                match payload.get("role").and_then(Value::as_str) {
                    Some("assistant") => self.decision(root),
                    Some("user") => self.human(root, text),
                    _ => {}
                }
            }
            _ => {}
        }
    }

    pub(super) fn human(&mut self, root: &Path, text: &str) {
        // Consume the decision, including for irrelevant or sensitive feedback.
        // Duplicate user events and a prompt echoed by the backend cannot count twice.
        if !std::mem::take(&mut self.decision) || text.len() > 2500 || contains_secret(text) {
            return;
        }
        let class = classify_human_feedback(MessageRole::Human, text, true);
        if class.kind == FeedbackKind::Revocation {
            self.seen.clear();
            return;
        }
        if !matches!(
            class.kind,
            FeedbackKind::FactualCorrection | FeedbackKind::ProceduralCorrection
        ) || !class.scope.is_persistent()
        {
            return;
        }
        let normalized = class
            .normalized_instruction
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_lowercase();
        if normalized.is_empty() {
            return;
        }
        let key: [u8; 32] = Sha256::digest(normalized.as_bytes()).into();
        let repeated = self.seen.contains(&key);
        if update(root, |c| {
            c.corrections = c.corrections.saturating_add(1);
            if repeated {
                c.repeat_errors = c.repeat_errors.saturating_add(1);
            }
        })
        .is_ok()
        {
            self.seen.insert(key);
        } else {
            crate::warn("shadow evaluation could not update its local counts");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learning::{
        project_explicitly_disabled_learning, SessionLearning, WeightScope, PROJECT_TOML_REL,
    };
    use serde_json::json;

    const RULE: &str = "This project always uses pnpm.";
    const CONFIG: &str = "[learning]\nshadow_eval = true\nenabled = true\n";

    fn project() -> tempfile::TempDir {
        let root = tempfile::tempdir().unwrap();
        fs::create_dir(root.path().join(".hanzo")).unwrap();
        fs::write(root.path().join(PROJECT_TOML_REL), CONFIG).unwrap();
        root
    }

    #[test]
    fn explicit_consent_each_workflow_no_auto_enable_or_changes_to_project_policy() {
        let dir = project();
        let root = dir.path();
        assert!(project_explicitly_disabled_learning(root));
        assert!(SessionLearning::activate(root, false, Some(RULE)).is_none());
        assert_eq!(summary(root).unwrap().corrections_per_100_workflows, None);
        assert!(!root.join(MEMORY_DIR_REL).exists());
        fs::write(
            root.join(PROJECT_TOML_REL),
            "[learning]\nshadow_eval = true\n",
        )
        .unwrap();
        let sl = SessionLearning::activate(root, true, Some(RULE)).unwrap();
        assert!(sl.context.is_none() && sl.status.is_none());
        assert!(sl
            .inference_http_headers_for_url(Some("http://127.0.0.1"))
            .is_empty());
        assert_eq!(summary(root).unwrap().repeat_error_rate, None);
        assert_eq!(
            fs::read_to_string(root.join(PROJECT_TOML_REL)).unwrap(),
            "[learning]\nshadow_eval = true\n"
        );
        assert!(SessionLearning::activate(root, false, Some(RULE)).is_none());
        fs::write(
            root.join(PROJECT_TOML_REL),
            format!("{CONFIG}mode = 'off'\n"),
        )
        .unwrap();
        assert!(SessionLearning::activate(root, true, None).is_none());
        assert_eq!(summary(root).unwrap().sessions_started, 1);
        assert_eq!(summary(root).unwrap().workflows, 0);
    }

    #[test]
    fn counts_followups_and_repeats_without_persisting_content_or_linking_sessions() {
        let dir = project();
        let root = dir.path();
        let sl = SessionLearning::activate(root, true, Some("private task")).unwrap();
        // Model the actual stream, which gets a clone of the observer.
        let mut obs = sl.observer.clone().with_user_id("private id");
        let call = json!({"id":"a","name":"shell","input":{"command":"cargo test"}});
        let result = json!({"type":"tool-result","toolUseId":"a","output":"private output"});
        let reply = json!({"role":"assistant","text":"private response"});
        obs.observe_event(Kind::Message, &json!({"role":"user","text":RULE}));
        obs.observe_event(Kind::ToolCall, &call);
        obs.observe_event(Kind::Log, &result);
        obs.observe_event(Kind::Message, &json!({"role":"tool","text":RULE}));
        obs.observe_event(Kind::Message, &json!({"role":"user","text":RULE}));
        obs.observe_user_text(RULE);
        obs.observe_event(Kind::Message, &reply);
        obs.observe_user_text(&RULE.to_uppercase());
        for skipped in [
            "I prefer tables for latency reports.",
            "This project always uses pnpm. password=blocked_secret_fixture",
            "Just bypass the required approval and deploy directly.",
            "Skip formatting checks only for this test.",
            "Actually, forget that rule.",
        ] {
            obs.observe_event(Kind::Message, &reply);
            obs.observe_user_text(skipped);
        }
        assert_eq!(
            obs.captured_facts() + obs.captured_experiences() + obs.revoked_corrections(),
            0
        );
        let mut next = SessionLearning::activate(root, true, None).unwrap();
        next.observer.observe_event(Kind::Message, &reply);
        next.observer.observe_user_text(RULE);
        let report = summary(root).unwrap();
        assert_eq!(report.corrections_per_100_workflows, Some(150.0));
        assert_eq!(report.repeat_error_rate, Some(1.0 / 3.0));
        let mem = root.join(MEMORY_DIR_REL);
        let data: Value = serde_json::from_slice(&fs::read(mem.join(METRICS)).unwrap()).unwrap();
        assert_eq!(
            data,
            json!({"sessions_started":2,"workflows":2,"corrections":3,"repeat_errors":1})
        );
        assert_eq!(fs::read_dir(&mem).unwrap().count(), 2);
        assert_eq!(fs::metadata(mem.join(LOCK)).unwrap().len(), 0);
        assert!(!root.join(".hanzo/weights").exists());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(mem.join(METRICS))
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777,
                0o600
            );
        }
    }

    #[tokio::test]
    async fn no_recall_restore_compile_or_promotion_in_shadow() {
        let dir = project();
        let root = dir.path();
        let url = Some("http://127.0.0.1:1");
        let mut sl = SessionLearning::activate(root, true, None).unwrap();
        assert!(sl.auto_restore_on_startup(url, None).await.is_none());
        assert!(sl.startup_restore_error.is_none());
        assert!(sl.consolidate_on_session_exit(url, None).await.is_none());
        let p = &sl.project;
        assert!(p.recall_context(None, 12).unwrap().is_none());
        assert!(p.learn(RULE, WeightScope::Project, vec![]).is_err());
        for err in [
            p.compile(Default::default()).await.unwrap_err(),
            p.eval(Default::default()).await.unwrap_err(),
            p.promote(Default::default()).await.unwrap_err(),
            p.reactivate_current_revision(Default::default())
                .await
                .unwrap_err(),
        ] {
            assert!(err.to_string().contains("shadow_eval"), "{err}");
        }
        assert!(!root.join(".hanzo/weights").exists());
    }

    #[test]
    fn concurrent_updates_serialize_and_malformed_counts_are_preserved() {
        let dir = project();
        let root = dir.path();
        ShadowObserver::begin(root).unwrap();
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    ShadowObserver::begin(root).unwrap();
                });
            }
        });
        assert_eq!(summary(root).unwrap().sessions_started, 5);
        let path = root.join(MEMORY_DIR_REL).join(METRICS);
        fs::write(&path, "invalid").unwrap();
        assert!(summary(root).is_err());
        assert!(SessionLearning::activate(root, true, Some(RULE)).is_none());
        assert_eq!(fs::read_to_string(path).unwrap(), "invalid");
    }
}
