//! Sequential and bounded-parallel task execution for `hanzo eval run`.
//!
//! Sequential (`concurrency == 1`) checks `RunBudget` and re-verifies any pinned
//! engine after every task. Bounded parallel (`concurrency > 1`, non-engine routes
//! only) fans out tasks via a `tokio::sync::Semaphore` while preserving exact
//! input task order in the receipt.

use anyhow::Result;
use std::future::Future;
use std::io::Write;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use crate::backend::{Route, Routing};
use crate::learning::engine_identity::VerifiedEngine;
use crate::policy::InferencePolicy;
use crate::reasoning::ReasoningEffort;

use super::super::budget::RunBudget;
use super::cloud::resolve_cloud_auth;
use super::progress::ProgressLog;
use super::provenance::{Stamp, TaskOutcome};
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

fn emit_start(idx: usize, total: usize, task_id: &str, profile: &str) {
    eprintln!(
        "[eval {}/{total}] START {task_id} (profile={profile})",
        idx + 1
    );
    let _ = std::io::stderr().flush();
}

fn emit_complete(done: usize, total: usize, passed: usize, result: &EvalTaskResult) {
    let status = match result.stamped.outcome {
        TaskOutcome::Pass => "PASS",
        TaskOutcome::Fail => "FAIL",
        TaskOutcome::InfraError => "INFRA",
    };
    let dur_s = result.duration_ms as f64 / 1000.0;
    eprintln!(
        "[eval {done}/{total}] {status} {} turns={} calls={} dur={dur_s:.1}s (pass={passed}/{done})",
        result.task_id, result.turns, result.tool_calls
    );
    let _ = std::io::stderr().flush();
}

async fn run_with_timeout<F>(
    task: &EvalTaskSpec,
    max_steps_override: Option<u32>,
    stamp: &Stamp,
    timeout_secs: Option<u64>,
    fut: F,
) -> Result<EvalTaskResult>
where
    F: Future<Output = Result<EvalTaskResult>>,
{
    let Some(secs) = timeout_secs else {
        return fut.await;
    };
    let host_before = Stamp::host_before();
    let started = Instant::now();
    match tokio::time::timeout(Duration::from_secs(secs), fut).await {
        Ok(res) => res,
        Err(_) => {
            let msg = format!("task wall timeout exceeded ({secs}s)");
            Ok(EvalTaskResult {
                task_id: task.id.clone(),
                title: task.title.clone(),
                category: task.category.clone(),
                passed: false,
                agent_ok: false,
                verify_exit_code: -1,
                verify_summary: msg.clone(),
                tool_calls: 0,
                turns: 0,
                steps: 0,
                input_tokens: 0,
                output_tokens: 0,
                cached_tokens: 0,
                duration_ms: started.elapsed().as_millis() as u64,
                policy_violations_blocked: 0,
                verified_minimal: false,
                max_steps: max_steps_override.or(task.max_steps),
                error: Some(msg),
                stamped: stamp.measure_timeout(&host_before),
            })
        }
    }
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
    mut progress: Option<&mut ProgressLog>,
) -> Result<Vec<EvalTaskResult>> {
    let total = tasks.len();
    if ctx.concurrency <= 1 || total <= 1 {
        let mut results = Vec::with_capacity(total);
        let mut passed = 0usize;
        for (idx, task) in tasks.iter().enumerate() {
            run_budget.check()?;
            emit_start(idx, total, &task.id, "minimal");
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
            let result = run_with_timeout(
                task,
                ctx.cfg.max_steps,
                ctx.stamp,
                ctx.cfg.task_timeout_secs,
                run_task_minimal_with_options(
                    task,
                    &task_routing,
                    ctx.model_id,
                    ctx.cfg.max_steps,
                    ctx.stamp,
                    ctx.instructions,
                    ctx.effort,
                    ctx.inference_policy,
                ),
            )
            .await?;
            settle(ctx.engine, ctx.cfg.token.as_ref(), run_budget, &result).await?;
            let concealed = sealed::conceal(task, result);
            let done = idx + 1;
            if concealed.stamped.outcome == TaskOutcome::Pass {
                passed += 1;
            }
            emit_complete(done, total, passed, &concealed);
            if let Some(log) = progress.as_mut() {
                log.append(&concealed)?;
            }
            results.push(concealed);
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
            emit_start(idx, total, &task.id, "minimal");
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
            let res = run_with_timeout(
                &task,
                cfg.max_steps,
                &stamp,
                cfg.task_timeout_secs,
                run_task_minimal_with_options(
                    &task,
                    &task_routing,
                    &model_id,
                    cfg.max_steps,
                    &stamp,
                    instructions.as_deref(),
                    effort,
                    inference_policy,
                ),
            )
            .await?;
            Ok::<(usize, EvalTaskSpec, EvalTaskResult), anyhow::Error>((idx, task, res))
        });
    }

    let mut done = 0usize;
    let mut passed = 0usize;
    let mut slots: Vec<Option<EvalTaskResult>> = vec![None; total];
    while let Some(joined) = set.join_next().await {
        let (idx, task, result) = joined??;
        settle(ctx.engine, ctx.cfg.token.as_ref(), run_budget, &result).await?;
        let concealed = sealed::conceal(&task, result);
        done += 1;
        if concealed.stamped.outcome == TaskOutcome::Pass {
            passed += 1;
        }
        emit_complete(done, total, passed, &concealed);
        if let Some(log) = progress.as_mut() {
            log.append(&concealed)?;
        }
        slots[idx] = Some(concealed);
    }
    Ok(slots
        .into_iter()
        .map(|s| s.expect("every task slot filled"))
        .collect())
}

pub(super) async fn run_structured_profile(
    tasks: &[EvalTaskSpec],
    ctx: &ProfileExecCtx<'_>,
    run_budget: &mut RunBudget,
    mut progress: Option<&mut ProgressLog>,
) -> Result<Vec<EvalTaskResult>> {
    let total = tasks.len();
    if ctx.concurrency <= 1 || total <= 1 {
        let mut results = Vec::with_capacity(total);
        let mut passed = 0usize;
        for (idx, task) in tasks.iter().enumerate() {
            run_budget.check()?;
            emit_start(idx, total, &task.id, "structured");
            let (api, tok, org) =
                resolve_task_creds(ctx.cfg, ctx.refresh_auth, ctx.api_url, ctx.token, ctx.org)
                    .await;
            let result = run_with_timeout(
                task,
                ctx.cfg.max_steps,
                ctx.stamp,
                ctx.cfg.task_timeout_secs,
                structured::run_task_structured(
                    task,
                    &api,
                    &tok,
                    org.as_deref(),
                    ctx.model_id,
                    ctx.cfg.max_steps,
                    ctx.stamp,
                    ctx.inference_policy.as_ref(),
                ),
            )
            .await?;
            settle(ctx.engine, ctx.cfg.token.as_ref(), run_budget, &result).await?;
            let concealed = sealed::conceal(task, result);
            let done = idx + 1;
            if concealed.stamped.outcome == TaskOutcome::Pass {
                passed += 1;
            }
            emit_complete(done, total, passed, &concealed);
            if let Some(log) = progress.as_mut() {
                log.append(&concealed)?;
            }
            results.push(concealed);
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
            emit_start(idx, total, &task.id, "structured");
            let (api, tok, org) = resolve_task_creds(
                &cfg,
                refresh_auth,
                &fallback_api,
                &fallback_tok,
                fallback_org.as_deref(),
            )
            .await;
            let res = run_with_timeout(
                &task,
                cfg.max_steps,
                &stamp,
                cfg.task_timeout_secs,
                structured::run_task_structured(
                    &task,
                    &api,
                    &tok,
                    org.as_deref(),
                    &model_id,
                    cfg.max_steps,
                    &stamp,
                    inference_policy.as_ref(),
                ),
            )
            .await?;
            Ok::<(usize, EvalTaskSpec, EvalTaskResult), anyhow::Error>((idx, task, res))
        });
    }

    let mut done = 0usize;
    let mut passed = 0usize;
    let mut slots: Vec<Option<EvalTaskResult>> = vec![None; total];
    while let Some(joined) = set.join_next().await {
        let (idx, task, result) = joined??;
        settle(ctx.engine, ctx.cfg.token.as_ref(), run_budget, &result).await?;
        let concealed = sealed::conceal(&task, result);
        done += 1;
        if concealed.stamped.outcome == TaskOutcome::Pass {
            passed += 1;
        }
        emit_complete(done, total, passed, &concealed);
        if let Some(log) = progress.as_mut() {
            log.append(&concealed)?;
        }
        slots[idx] = Some(concealed);
    }
    Ok(slots
        .into_iter()
        .map(|s| s.expect("every task slot filled"))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedded::minimal::budget::RunCaps;
    use crate::embedded::minimal::confined::Sandbox;
    use crate::embedded::minimal::eval::progress::progress_path;
    use crate::embedded::minimal::eval::run_eval;
    use crate::learning::eval_receipt_v2::HostContentionThresholds;
    use std::collections::BTreeMap;
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn task_timeout_caps_stalled_task_and_writes_progress_jsonl() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let stall_srv = tokio::spawn(async move {
            if let Ok((_stream, _)) = listener.accept().await {
                tokio::time::sleep(Duration::from_secs(30)).await;
            }
        });

        let api_url = format!("http://{addr}");
        let routing = Route::Via(Routing::Gateway {
            api: api_url.clone(),
            token: "tok".to_string(),
            org: None,
            model: "test-model".to_string(),
            small_fast_model: "test-model".to_string(),
            context_window: 200_000,
        });
        let stamp = Stamp {
            checkpoint_sha256: None,
            engine_build: None,
            trainable: false,
            pinned_model: None,
            thresholds: HostContentionThresholds::functional_mock(),
            sandbox: Sandbox::Absent,
        };
        let cfg = EvalRunConfig {
            task_timeout_secs: Some(1),
            ..Default::default()
        };
        let ctx = ProfileExecCtx {
            cfg: &cfg,
            engine: None,
            api_url: &api_url,
            token: "tok",
            org: None,
            model_id: "test-model",
            routing: &routing,
            stamp: &stamp,
            refresh_auth: false,
            concurrency: 1,
            effort: None,
            inference_policy: None,
            instructions: None,
        };
        let task = EvalTaskSpec {
            id: "stall-task".to_string(),
            title: "Stalled task".to_string(),
            category: "timeout".to_string(),
            prompt: "hang forever".to_string(),
            setup_files: BTreeMap::new(),
            setup_script: None,
            verify_command: "true".to_string(),
            expected_stdout: None,
            timeout_secs: 60,
            max_steps: None,
            verifier_files: Vec::new(),
            grader_files: BTreeMap::new(),
            sealed: false,
        };

        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("stall.json");
        let mut progress = ProgressLog::create(&out).unwrap();
        let mut budget = RunBudget::new(RunCaps::default());

        let started = Instant::now();
        let results = run_minimal_profile(&[task], &ctx, &mut budget, Some(&mut progress))
            .await
            .unwrap();
        assert!(
            started.elapsed() < Duration::from_secs(6),
            "task timeout should abort stalled task promptly"
        );
        assert_eq!(results.len(), 1);
        let r = &results[0];
        assert!(!r.passed);
        assert!(!r.agent_ok);
        assert_eq!(r.stamped.outcome, TaskOutcome::Fail);
        assert_eq!(r.error.as_deref(), Some("task wall timeout exceeded (1s)"));

        let raw = std::fs::read_to_string(progress_path(&out)).unwrap();
        let lines: Vec<&str> = raw.lines().collect();
        assert_eq!(lines.len(), 1);
        let parsed: EvalTaskResult = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(parsed.task_id, "stall-task");
        assert_eq!(parsed.stamped.outcome, TaskOutcome::Fail);
        assert_eq!(
            parsed.error.as_deref(),
            Some("task wall timeout exceeded (1s)")
        );
        stall_srv.abort();
    }

    #[tokio::test]
    async fn run_eval_with_out_writes_incremental_progress_jsonl_and_omits_unset_task_timeout() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("quick-receipt.json");
        let receipt = run_eval(EvalRunConfig {
            suite: "quick".to_string(),
            mock: true,
            out: Some(out.clone()),
            concurrency: 2,
            ..Default::default()
        })
        .await
        .unwrap();

        let expected = receipt.profiles[0].tasks.len();
        assert!(expected >= 1);
        let raw_progress = std::fs::read_to_string(progress_path(&out)).unwrap();
        let progress_lines: Vec<EvalTaskResult> = raw_progress
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(progress_lines.len(), expected);

        let raw_receipt: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
        assert!(
            raw_receipt["limits"].get("taskTimeoutSecs").is_none(),
            "unset task_timeout_secs must be omitted from limits JSON"
        );
    }
}
