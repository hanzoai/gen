//! Hanzo Gen evals.
//!
//! `hanzo eval run` and `hanzo eval show` are a thin client of the cloud (`remote.rs`): a score is
//! made by `POST /v1/eval/runs` on the cloud, never here. This module keeps the task runner that
//! `hanzo rsi` drives on an engine whose checkpoint was verified, the grading workspace, and the
//! read of `/v1/eval/datasets/{dataset}/items` behind `hanzo eval results`.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::Instant;

use crate::backend::{Approval, Route, Routing};
use crate::contract::HarnessProfile;
use crate::learning::eval_receipt_v2::HostContentionThresholds;
use crate::reasoning::ReasoningEffort;
use crate::root::Root;

use super::confined::Sandbox;
use super::shell::MinimalPolicy;
use super::{run_native_minimal_turn, MinimalTurnParams};

mod cloud;
pub mod fhe;
pub(crate) mod provenance;
pub(crate) mod remote;
pub(crate) mod sealed;
pub(crate) mod suites;
pub(crate) mod workspace;

pub use cloud::{
    check_cloud_egress_env, check_cloud_egress_policy, fetch_cloud_results, resolve_cloud_auth,
    PlacementPolicyError,
};
pub use fhe::{BfvCiphertext, BfvKeyPair, BfvPublicKey, BfvSecretKey};
pub use provenance::{check_infra_rate, HostContention, Stamped, TaskOutcome, MAX_INFRA_PER_MILLE};
use provenance::Stamp;
pub use suites::{builtin_suites, load_suite};
use workspace::{prepare_workspace, verdict};

/// Default Hanzo Cloud eval dataset name used for Hanzo Gen results collection.
pub const DEFAULT_CLOUD_DATASET: &str = "hanzo-gen-results";

/// Default live model on Hanzo Cloud when `--model` is omitted.
pub const DEFAULT_EVAL_MODEL: &str = "enso";

/// Canonical Hanzo Gen eval suite specification.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalTaskSpec {
    pub id: String,
    pub title: String,
    pub category: String,
    pub prompt: String,
    #[serde(default)]
    pub setup_files: BTreeMap<String, String>,
    #[serde(default)]
    pub setup_script: Option<String>,
    /// Verifier shell command run inside the task workspace after the agent finishes.
    /// Exit code 0 (and optional `expected_stdout` substring match) = pass.
    pub verify_command: String,
    #[serde(default)]
    pub expected_stdout: Option<String>,
    #[serde(default = "default_task_timeout_secs")]
    pub timeout_secs: u64,
    /// Most model rounds this task may take. Absent: no limit.
    #[serde(default)]
    pub max_steps: Option<u32>,
    /// Setup files that are the verifier's: put back from the setup text, outside the
    /// workspace the model writes in, before the verifier runs. Each must be a setup file.
    #[serde(default)]
    pub verifier_files: Vec<String>,
    /// Files written into the copy of the workspace that is graded, and into no other place: the
    /// grader and what it knows. The model is never handed them, so a grader can hold the
    /// reference answer. A grader that runs the model's code compares its answers itself and
    /// prints `{marker}` (see `workspace.rs`) only when they are right.
    #[serde(default)]
    pub grader_files: BTreeMap<String, String>,
    /// Test-set content that must never leave the run: the receipt names the
    /// task by id only, carries no verifier output, is `trainable: false` and
    /// is never shared in plaintext (see `sealed.rs`). A task read from a file is
    /// sealed unless it says `"sealed": false`.
    #[serde(default = "default_task_sealed")]
    pub sealed: bool,
}

fn default_task_sealed() -> bool {
    true
}

fn default_task_timeout_secs() -> u64 {
    60
}

/// Summary descriptor for a suite (returned by `hanzo eval suites --json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalSuiteSummary {
    pub id: String,
    pub title: String,
    pub description: String,
    pub task_count: usize,
    pub tasks: Vec<EvalTaskMeta>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalTaskMeta {
    pub id: String,
    pub title: String,
    pub category: String,
}

/// Per-task graded outcome inside one profile run.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalTaskResult {
    pub task_id: String,
    pub title: String,
    pub category: String,
    pub passed: bool,
    pub agent_ok: bool,
    pub verify_exit_code: i32,
    pub verify_summary: String,
    pub tool_calls: u64,
    pub turns: u64,
    /// Model/tool iterations the agent took to reach its answer.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub steps: u32,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cached_tokens: u64,
    pub duration_ms: u64,
    pub policy_violations_blocked: u64,
    pub verified_minimal: bool,
    /// The step limit this task ran under: the run's `--max-steps`, else the manifest's `maxSteps`.
    /// `None` is no limit.
    #[serde(default)]
    pub max_steps: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// How the sample was measured: outcome, request ids, who served it, contention, trainable.
    #[serde(flatten)]
    pub stamped: Stamped,
}

/// One distributed run item read back from Hanzo Cloud.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalCloudEntry {
    pub run_id: String,
    pub created_at: String,
    pub suite: String,
    pub profile_mode: String,
    pub model_id: String,
    pub live_model_evaluated: bool,
    pub source: String,
    pub harness_version: String,
    pub os: String,
    pub arch: String,
    pub node_fingerprint: String,
    pub minimal_pass_rate: Option<f64>,
    pub structured_pass_rate: Option<f64>,
    pub verified_minimal: bool,
    pub schema_byte_reduction_pct: Option<f64>,
    pub total_tokens: u64,
    pub duration_ms: u64,
    pub passed: usize,
    pub total: usize,
}

/// Aggregated Hanzo Gen results leaderboard returned by `hanzo eval results --json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalCloudResultsReport {
    pub api: String,
    pub dataset: String,
    pub total_runs: usize,
    pub live_runs: usize,
    pub unique_models: usize,
    pub unique_nodes: usize,
    pub avg_minimal_pass_rate: Option<f64>,
    pub avg_structured_pass_rate: Option<f64>,
    pub avg_schema_reduction_pct: Option<f64>,
    pub entries: Vec<EvalCloudEntry>,
}


/// Default extra instructions passed to the minimal eval runtime (empty: pure
/// runtime description with zero prescriptive workflow rules unless overridden).
pub const DEFAULT_MINIMAL_EVAL_INSTRUCTIONS: &str = "";

/// Execute a single task under the **Minimal** native single-shell runtime.
pub(crate) async fn run_task_minimal_with_instructions(
    task: &EvalTaskSpec,
    routing: &Route,
    model: &str,
    max_steps_override: Option<u32>,
    stamp: &Stamp,
    instructions_override: Option<&str>,
) -> Result<EvalTaskResult> {
    run_task_minimal_with_options(
        task,
        routing,
        model,
        max_steps_override,
        stamp,
        instructions_override,
        None,
    )
    .await
}

pub(crate) async fn run_task_minimal_with_options(
    task: &EvalTaskSpec,
    routing: &Route,
    model: &str,
    max_steps_override: Option<u32>,
    stamp: &Stamp,
    instructions_override: Option<&str>,
    effort: Option<ReasoningEffort>,
) -> Result<EvalTaskResult> {
    let host_before = Stamp::host_before();
    let root_dir = tempfile::tempdir()?;
    let ws = prepare_workspace(task, stamp.sandbox).await?;
    let max_steps = max_steps_override.or(task.max_steps);
    let sandbox_mode = if stamp.sandbox == Sandbox::Host {
        "danger-full-access"
    } else {
        "workspace-write"
    };
    let policy = MinimalPolicy {
        max_steps,
        default_command_timeout_secs: super::shell::DEFAULT_COMMAND_TIMEOUT_SECS,
        max_command_timeout_secs: super::shell::DEFAULT_MAX_COMMAND_TIMEOUT_SECS,
        approval: Approval::Auto,
        sandbox_mode: sandbox_mode.to_string(),
        pinned_model: stamp.pinned_model.clone(),
        ..Default::default()
    };

    let started = Instant::now();
    let turn_res = run_native_minimal_turn(MinimalTurnParams {
        root: &Root::at(root_dir.path()),
        cwd: ws.path(),
        prompt: &task.prompt,
        instructions: instructions_override,
        routing,
        model,
        effort,
        requested_profile: HarnessProfile::Minimal,
        resume_session_id: None,
        policy,
        cloud: None,
        cancel: None,
        learning: None,
    })
    .await;
    let duration_ms = started.elapsed().as_millis() as u64;

    let graded = verdict(ws.path(), task, stamp.sandbox).await?;
    let (passed, verify_exit_code, verify_summary) = (graded.passed, graded.exit_code, graded.summary);

    match turn_res {
        Ok(res) => {
            let stamped = stamp.measure(
                passed,
                res.usage.request_ids.clone(),
                res.usage.total_cost_usd,
                graded.not_measured.is_some(),
                &res.usage.served_identity,
                &host_before,
            )
            .with_runtime_state(res.usage.runtime_state.clone());
            Ok(EvalTaskResult {
            task_id: task.id.clone(),
            title: task.title.clone(),
            category: task.category.clone(),
            passed: stamped.outcome == TaskOutcome::Pass,
            agent_ok: res.ok,
            verify_exit_code,
            verify_summary,
            tool_calls: res.tool_calls,
            turns: res.usage.num_turns.unwrap_or(1),
            steps: res.steps,
            input_tokens: res.usage.input_tokens.unwrap_or(0),
            output_tokens: res.usage.output_tokens.unwrap_or(0),
            cached_tokens: res.usage.cache_read_tokens.unwrap_or(0),
            duration_ms,
            policy_violations_blocked: res.policy_violations,
            verified_minimal: res
                .profile_status
                .as_ref()
                .is_some_and(|s| s.verified_minimal),
            max_steps,
            error: res.error.or(graded.not_measured),
            stamped,
        })
        }
        Err(err) => {
            if err.downcast_ref::<crate::learning::engine_identity::Drift>().is_some() {
                return Err(err);
            }
            let stamped = stamp.measure(passed, Vec::new(), None, true, &[], &host_before);
            Ok(EvalTaskResult {
            task_id: task.id.clone(),
            title: task.title.clone(),
            category: task.category.clone(),
            passed: false,
            agent_ok: false,
            verify_exit_code,
            verify_summary,
            tool_calls: 0,
            turns: 0,
            steps: 0,
            input_tokens: 0,
            output_tokens: 0,
            cached_tokens: 0,
            duration_ms,
            policy_violations_blocked: 0,
            verified_minimal: false,
            max_steps,
            error: Some(err.to_string()),
            stamped,
        })
        }
    }
}

/// Run one task against an engine whose checkpoint the caller verified, and return the stamped
/// result. The stamp is `trainable: false`: a sample is never promoted to training by the runner
/// that made it.
pub(crate) async fn run_task_on_engine_with_instructions(
    task: &EvalTaskSpec,
    engine: &crate::learning::engine_identity::VerifiedEngine,
    token: &str,
    max_steps: Option<u32>,
    thresholds: HostContentionThresholds,
    sandbox: Sandbox,
    instructions_override: Option<&str>,
) -> Result<EvalTaskResult> {
    let route = Route::Via(Routing::Gateway {
        api: engine.url.clone(),
        token: token.to_string(),
        org: None,
        model: engine.model_id.clone(),
        small_fast_model: engine.model_id.clone(),
        context_window: 200_000,
    });
    let stamp = Stamp {
        checkpoint_sha256: Some(engine.base_model_sha256.clone()),
        engine_build: Some(engine.build.clone()),
        trainable: false,
        pinned_model: Some(engine.model_id.clone()),
        identities: Default::default(),
        thresholds,
        sandbox,
    };
    run_task_minimal_with_instructions(
        task,
        &route,
        &engine.model_id,
        max_steps,
        &stamp,
        instructions_override,
    )
    .await
}

#[cfg(all(test, unix))]
mod verifier_tests {
    use crate::embedded::minimal::shell::structured_reference_tools_schema;

    #[test]
    fn advertised_tools_have_workspace_handlers() {
        let tools = structured_reference_tools_schema();
        let names: Vec<_> = tools.as_array().unwrap().iter()
            .map(|t| t["function"]["name"].as_str().unwrap()).collect();
        assert_eq!(names, ["shell", "file_read", "file_edit", "grep_search"]);
    }
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}
