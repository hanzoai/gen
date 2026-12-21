//! Sequential and bounded-parallel task execution for `hanzo eval run`.
//!
//! Sequential (`concurrency == 1`) checks `RunBudget` and re-verifies any pinned
//! engine after every task. Bounded parallel (`concurrency > 1`, non-engine routes
//! only) fans out tasks via a `tokio::sync::Semaphore` while preserving exact
//! input task order in the receipt.

use anyhow::Result;
use std::sync::Arc;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use crate::backend::{Route, Routing};
use crate::learning::engine_identity::VerifiedEngine;
use crate::policy::InferencePolicy;
use crate::reasoning::ReasoningEffort;

use super::super::budget::RunBudget;
use super::cloud::resolve_cloud_auth;
use super::provenance::Stamp;
use super::{
    run_task_minimal_with_options, sealed, settle, structured, EvalRunConfig, EvalTaskResult,
    EvalTaskSpec,
};

/// Shared route and execution context for running one profile's tasks.
pub(super) struct ProfileExecCtx<'a> {
    pub cfg: &'a EvalRunConfig,
    pub engine: Option<&'a VerifiedEngine>,
    pub api_url: &'a str,
    pub token: &'a str,
    pub org: Option<&'a str>,
    pub model_id: &'a str,
    pub routing: &'a Route,
    pub stamp: &'a Stamp,
    pub refresh_auth: bool,
    pub concurrency: usize,
    pub effort: Option<ReasoningEffort>,
    pub instructions: Option<&'a str>,
    pub inference_policy: Option<InferencePolicy>,
}

async fn resolve_task_creds(
    cfg: &EvalRunConfig,
    refresh_auth: bool,
    fallback_api: &str,
    fallback_tok: &str,
    fallback_org: Option<&str>,
) -> (String, String, Option<String>) {
    if refresh_auth {
        if let Ok((fresh_api, fresh_tok, fresh_org)) =
            resolve_cloud_auth(cfg.api.as_deref(), None, cfg.org.as_deref()).await
        {
            return (fresh_api, fresh_tok, fresh_org);
        }
    }
    (
        fallback_api.to_string(),
        fallback_tok.to_string(),
        fallback_org.map(str::to_string),
    )
}

pub(super) async fn run_minimal_profile(
    tasks: &[EvalTaskSpec],
    ctx: &ProfileExecCtx<'_>,
    run_budget: &mut RunBudget,
) -> Result<Vec<EvalTaskResult>> {
    if ctx.concurrency <= 1 || tasks.len() <= 1 {
        let mut results = Vec::with_capacity(tasks.len());
        for task in tasks {
            let (api, tok, org) =
                resolve_task_creds(ctx.cfg, ctx.refresh_auth, ctx.api_url, ctx.token, ctx.org)
                    .await;
            let task_routing = if ctx.refresh_auth {
                Route::Via(Routing::Gateway {
                    api,
                    token: tok,
                    org,
                    model: ctx.model_id.to_string(),
                    small_fast_model: ctx.model_id.to_string(),
                    context_window: 200_000,
                })
            } else {
                ctx.routing.clone()
            };
            run_budget.check()?;
            let result = run_task_minimal_with_options(
                task,
                &task_routing,
                ctx.model_id,
                ctx.cfg.max_steps,
                ctx.stamp,
                ctx.instructions,
                ctx.effort,
                ctx.inference_policy,
                ctx.cfg.toolkit.clone(),
            )
            .await?;
            settle(ctx.engine, ctx.cfg.token.as_ref(), run_budget, &result).await?;
            results.push(sealed::conceal(task, result));
        }
        return Ok(results);
    }

    run_budget.check()?;
    let sem = Arc::new(Semaphore::new(ctx.concurrency));
    let mut set = JoinSet::new();
    for (idx, task) in tasks.iter().cloned().enumerate() {
        let sem = Arc::clone(&sem);
        let cfg = ctx.cfg.clone();
        let fallback_api = ctx.api_url.to_string();
        let fallback_tok = ctx.token.to_string();
        let fallback_org = ctx.org.map(str::to_string);
        let model_id = ctx.model_id.to_string();
        let routing = ctx.routing.clone();
        let stamp = ctx.stamp.clone();
        let refresh_auth = ctx.refresh_auth;
        let effort = ctx.effort;
        let instructions = ctx.instructions.map(str::to_string);
        let inference_policy = ctx.inference_policy;
        set.spawn(async move {
            let _permit = sem.acquire_owned().await?;
            let (api, tok, org) = resolve_task_creds(
                &cfg,
                refresh_auth,
                &fallback_api,
                &fallback_tok,
                fallback_org.as_deref(),
            )
            .await;
            let task_routing = if refresh_auth {
                Route::Via(Routing::Gateway {
                    api,
                    token: tok,
                    org,
                    model: model_id.clone(),
                    small_fast_model: model_id.clone(),
                    context_window: 200_000,
                })
            } else {
                routing
            };
            let res = run_task_minimal_with_options(
                &task,
                &task_routing,
                &model_id,
                cfg.max_steps,
                &stamp,
                instructions.as_deref(),
                effort,
                inference_policy,
                cfg.toolkit.clone(),
            )
            .await?;
            Ok::<(usize, EvalTaskSpec, EvalTaskResult), anyhow::Error>((idx, task, res))
        });
    }

    let mut slots: Vec<Option<EvalTaskResult>> = vec![None; tasks.len()];
    while let Some(joined) = set.join_next().await {
        let (idx, task, result) = joined??;
        settle(ctx.engine, ctx.cfg.token.as_ref(), run_budget, &result).await?;
        slots[idx] = Some(sealed::conceal(&task, result));
    }
    Ok(slots.into_iter().map(|s| s.expect("every task slot filled")).collect())
}

pub(super) async fn run_structured_profile(
    tasks: &[EvalTaskSpec],
    ctx: &ProfileExecCtx<'_>,
    run_budget: &mut RunBudget,
) -> Result<Vec<EvalTaskResult>> {
    if ctx.concurrency <= 1 || tasks.len() <= 1 {
        let mut results = Vec::with_capacity(tasks.len());
        for task in tasks {
            let (api, tok, org) =
                resolve_task_creds(ctx.cfg, ctx.refresh_auth, ctx.api_url, ctx.token, ctx.org)
                    .await;
            run_budget.check()?;
            let result = structured::run_task_structured(
                task,
                &api,
                &tok,
                org.as_deref(),
                ctx.model_id,
                ctx.cfg.max_steps,
                ctx.stamp,
                ctx.inference_policy.as_ref(),
            )
            .await?;
            settle(ctx.engine, ctx.cfg.token.as_ref(), run_budget, &result).await?;
            results.push(sealed::conceal(task, result));
        }
        return Ok(results);
    }

    run_budget.check()?;
    let sem = Arc::new(Semaphore::new(ctx.concurrency));
    let mut set = JoinSet::new();
    for (idx, task) in tasks.iter().cloned().enumerate() {
        let sem = Arc::clone(&sem);
        let cfg = ctx.cfg.clone();
        let fallback_api = ctx.api_url.to_string();
        let fallback_tok = ctx.token.to_string();
        let fallback_org = ctx.org.map(str::to_string);
        let model_id = ctx.model_id.to_string();
        let stamp = ctx.stamp.clone();
        let refresh_auth = ctx.refresh_auth;
        let inference_policy = ctx.inference_policy;
        set.spawn(async move {
            let _permit = sem.acquire_owned().await?;
            let (api, tok, org) = resolve_task_creds(
                &cfg,
                refresh_auth,
                &fallback_api,
                &fallback_tok,
                fallback_org.as_deref(),
            )
            .await;
            let res = structured::run_task_structured(
                &task,
                &api,
                &tok,
                org.as_deref(),
                &model_id,
                cfg.max_steps,
                &stamp,
                inference_policy.as_ref(),
            )
            .await?;
            Ok::<(usize, EvalTaskSpec, EvalTaskResult), anyhow::Error>((idx, task, res))
        });
    }

    let mut slots: Vec<Option<EvalTaskResult>> = vec![None; tasks.len()];
    while let Some(joined) = set.join_next().await {
        let (idx, task, result) = joined??;
        settle(ctx.engine, ctx.cfg.token.as_ref(), run_budget, &result).await?;
        slots[idx] = Some(sealed::conceal(&task, result));
    }
    Ok(slots.into_iter().map(|s| s.expect("every task slot filled")).collect())
}
