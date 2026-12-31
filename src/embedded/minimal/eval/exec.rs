//! Works through a run's tasks with one harness, a few at a time, in the suite's order.

use anyhow::Result;
use std::sync::Arc;
use std::time::Duration;
use tokio::task::JoinSet;

use super::super::budget::RunBudget;
use super::cloud::resolve_cloud_auth;
use super::provenance::Stamp;
use super::relay::Endpoint;
use super::{
    agent, run_task_minimal_with_options, sealed, settle, structured, EvalRunConfig, EvalTaskResult, EvalTaskSpec,
    Harness, CONTEXT_WINDOW,
};
use crate::backend::{Route, Routing};
use crate::learning::engine_identity::VerifiedEngine;
use crate::policy::InferencePolicy;
use crate::root::Root;

/// What every task of a run is worked on with.
pub(super) struct Bench {
    pub cfg: EvalRunConfig,
    pub to: Endpoint,
    pub model: String,
    pub stamp: Stamp,
    /// The sign-in token ages out within the hour, so it is read again before each task.
    pub refresh: bool,
    pub inference_policy: Option<InferencePolicy>,
}

impl Bench {
    async fn endpoint(&self) -> Endpoint {
        if self.refresh {
            if let Ok((api, token, org)) =
                resolve_cloud_auth(self.cfg.api.as_deref(), None, self.cfg.org.as_deref()).await
            {
                return Endpoint { api, token, org };
            }
        }
        self.to.clone()
    }

    async fn work(&self, harness: Harness, task: &EvalTaskSpec) -> Result<EvalTaskResult> {
        let (cfg, to) = (&self.cfg, self.endpoint().await);
        match harness {
            Harness::Minimal => {
                let route = Route::Via(Routing::Gateway {
                    api: to.api,
                    token: to.token,
                    org: to.org,
                    model: self.model.clone(),
                    small_fast_model: self.model.clone(),
                    context_window: CONTEXT_WINDOW,
                });
                run_task_minimal_with_options(
                    task,
                    &route,
                    &self.model,
                    cfg.max_steps,
                    &self.stamp,
                    cfg.instructions.as_deref(),
                    cfg.effort,
                    self.inference_policy,
                    cfg.toolkit.clone(),
                )
                .await
            }
            Harness::Structured => {
                structured::run_task_structured(
                    task,
                    &to.api,
                    &to.token,
                    to.org.as_deref(),
                    &self.model,
                    cfg.max_steps,
                    &self.stamp,
                    self.inference_policy.as_ref(),
                )
                .await
            }
            Harness::Agent(kind) => {
                let home = tempfile::tempdir()?;
                let limit = cfg.run_caps.max_wall_secs.map(Duration::from_secs);
                let root = Root::at(home.path());
                agent::run_task_agent(task, kind, &root, to, &self.model, cfg.effort, limit, &self.stamp).await
            }
        }
    }
}

/// Run every task, at most `--concurrency` at once. The run's limits are read before a
/// task starts, and its cost is charged and a pinned engine asked who it is when it ends.
pub(super) async fn run(
    bench: &Arc<Bench>,
    harness: Harness,
    tasks: &[EvalTaskSpec],
    engine: Option<&VerifiedEngine>,
    budget: &mut RunBudget,
) -> Result<Vec<EvalTaskResult>> {
    let mut results: Vec<Option<EvalTaskResult>> = vec![None; tasks.len()];
    let mut waiting = tasks.iter().cloned().enumerate();
    let mut working = JoinSet::new();
    loop {
        while working.len() < bench.cfg.concurrency.max(1) {
            let Some((at, task)) = waiting.next() else { break };
            budget.check()?;
            let bench = Arc::clone(bench);
            working.spawn(async move {
                let result = bench.work(harness, &task).await;
                (at, task, result)
            });
        }
        let Some(done) = working.join_next().await else { break };
        let (at, task, result) = done?;
        let result = result?;
        settle(engine, bench.cfg.token.as_ref(), budget, &result).await?;
        results[at] = Some(sealed::conceal(&task, result));
    }
    Ok(results.into_iter().flatten().collect())
}
