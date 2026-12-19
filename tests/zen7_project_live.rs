//! Managed worker only. No compiler stubs, mock server or injected memory.
//! Requires a dedicated local Zen 7 instance with project learning enabled.
use anyhow::{ensure, Context, Result};
use hanzo_gen::learning::{
    EngineMemoryClient, EvalProbe, RollbackOptions, SessionLearning, WeightScope, EVAL_PROBES_REL,
};
use std::path::Path;

fn session(path: &Path) -> Result<SessionLearning> {
    SessionLearning::activate(path, true, None).context("project learning unavailable")
}

struct Trial {
    url: String,
    token: Option<String>,
    labels: [String; 2],
}

impl Trial {
    async fn check(
        &self,
        project: &SessionLearning,
        count: usize,
        sha: Option<&str>,
    ) -> Result<()> {
        for (i, prompt) in [
            "Return just the project build queue name.",
            "Return just the project test queue name.",
        ]
        .iter()
        .enumerate()
        {
            // infer_verified sends only the question and the scoped model binding.
            let response = project
                .infer_verified(&self.url, self.token.clone(), prompt)
                .await?;
            ensure!(
                response.delta_sha256.as_deref() == sha,
                "incorrect served weights"
            );
            let text = response.content.trim();
            ensure!(!text.is_empty(), "empty answer");
            if i < count {
                ensure!(text == self.labels[i], "incorrect recall for queue {i}");
            } else {
                ensure!(
                    !self.labels.iter().any(|v| text.contains(v)),
                    "unexpected project recall"
                );
            }
        }
        Ok(())
    }

    async fn run(&self, root: &Path, other: &SessionLearning) -> Result<()> {
        let mut project = session(root)?;
        ensure!(other.project_id() != project.project_id());
        self.check(&project, 0, None).await?;
        self.check(other, 0, None).await?;
        let mut probes = Vec::new();
        let mut digests = Vec::new();
        for (i, kind) in ["build", "test"].iter().enumerate() {
            project.project.learn(
                &format!("This project's {kind} queue is {}.", self.labels[i]),
                WeightScope::Project,
                vec!["queue".into()],
            )?;
            probes.push(EvalProbe {
                id: format!("queue-{i}"),
                prompt: format!("What queue handles {kind} jobs here? Answer with the name alone."),
                expected_contains: vec![self.labels[i].clone()],
                forbidden_in_other_projects: vec![self.labels[i].clone()],
            });
            std::fs::write(root.join(EVAL_PROBES_REL), serde_json::to_vec(&probes)?)?;
            project
                .consolidate_on_session_exit(Some(&self.url), self.token.clone())
                .await
                .context("no automatic consolidation")?;
            project = SessionLearning::activate_and_restore(
                root,
                true,
                None,
                Some(&self.url),
                self.token.clone(),
            )
            .await
            .context("startup restore missing")?;
            let sha = project
                .verified_active_delta_sha256
                .clone()
                .context("no verified weight digest")?;
            ensure!(!digests.contains(&sha), "revision reused old weights");
            self.check(&project, i + 1, Some(&sha)).await?;
            self.check(other, 0, None).await?;
            println!(
                "revision={} delta={} recall={} isolation=ok",
                i + 1,
                sha,
                i + 1
            );
            digests.push(sha);
        }
        let rb = project
            .project
            .rollback(RollbackOptions {
                engine_url: Some(self.url.clone()),
                admin_token: self.token.clone(),
                ..Default::default()
            })
            .await?;
        ensure!(rb.delta_sha256.as_ref() == digests.first());
        self.check(&session(root)?, 1, Some(&digests[0])).await?;
        self.check(other, 0, None).await?;
        Ok(())
    }
}

#[tokio::test]
#[ignore = "requires a managed resident Zen 7 worker"]
async fn two_revisions_retain_isolate_and_rollback() -> Result<()> {
    let url = std::env::var("HANZO_LIVE_TTT_ENGINE_URL")?;
    let parsed = reqwest::Url::parse(&url)?;
    ensure!(
        parsed.scheme() == "http"
            && parsed.host_str() == Some("127.0.0.1")
            && parsed.port().is_some()
            && parsed.username().is_empty()
            && parsed.password().is_none()
            && parsed.path() == "/"
            && parsed.query().is_none()
            && parsed.fragment().is_none(),
        "loopback engine required"
    );
    let root = tempfile::tempdir()?;
    let second = tempfile::tempdir()?;
    let a = session(root.path())?;
    let b = session(second.path())?;
    let trial = Trial {
        url,
        token: std::env::var("HANZO_ENGINE_ADMIN_TOKEN").ok(),
        labels: [
            format!("build-{:08x}", rand::random::<u32>()),
            format!("test-{:08x}", rand::random::<u32>()),
        ],
    };
    let client = EngineMemoryClient::new(&trial.url, trial.token.clone(), a.project.policy())?;
    let identity = client
        .learning_identity(Some("zen7"), Some(&a.org_id()), Some(&a.project_id()))
        .await?;
    ensure!(
        matches!(
            identity.model_id.to_ascii_lowercase().as_str(),
            "zen7" | "zen7-35b-a3b-mlx-4bit"
        ),
        "unexpected resident model"
    );
    hanzo_gen::learning::verify_real_identity_digests(
        identity.base_model_sha256.as_deref(),
        identity.tokenizer_sha256.as_deref(),
        &identity.model_id,
    )?;
    println!(
        "base={} tokenizer={}",
        identity.base_model_sha256.as_deref().unwrap(),
        identity.tokenizer_sha256.as_deref().unwrap()
    );
    ensure!(!identity
        .active_projects
        .iter()
        .any(|p| p.project_id == a.project_id() || p.project_id == b.project_id()));
    let outcome = trial.run(root.path(), &b).await;
    // Even failed behavioral checks must not leave the test project active.
    let state = client
        .learning_identity(Some("zen7"), Some(&a.org_id()), Some(&a.project_id()))
        .await?;
    if state
        .active_projects
        .iter()
        .any(|p| p.project_id == a.project_id())
    {
        client
            .deactivate_learning(Some(&a.org_id()), &a.project_id(), Some("zen7"))
            .await?;
    }
    ensure!(
        identity.base_model_sha256 == state.base_model_sha256
            && identity.tokenizer_sha256 == state.tokenizer_sha256
            && identity.model_id == state.model_id,
        "resident model changed"
    );
    trial.check(&a, 0, None).await?;
    outcome
}
