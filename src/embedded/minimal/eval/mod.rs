//! Native Hanzo Gen Evaluation Engine & Hanzo Gen Results Cloud Collector.
//!
//! Runs matched-task shell-environment evaluations directly on the canonical
//! native minimal runtime (`run_native_minimal_turn`, verified 1-tool `shell`)
//! and optionally side-by-side against the structured multi-tool reference
//! harness (`structured_reference_tools_schema()`), grading every task with a
//! deterministic verifier script in an isolated temporary workspace.
//!
//! Distributed collection uses canonical Hanzo Cloud `/v1/eval/*` endpoints:
//! - Primary persistence: `POST /v1/eval/datasets` + `POST /v1/eval/datasets/{dataset}/items`
//!   (idempotent by `runId`, org-scoped, metastore-backed, zero secrets/PII).
//! - Best-effort telemetry: `POST /v1/eval/scores` when the Cloud datastore is connected.
//! - Fleet aggregation: `GET /v1/eval/datasets/{dataset}/items`.

use anyhow::{bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use crate::backend::{Approval, Route, Routing};
use crate::contract::{HarnessProfile, HarnessProfileStatus};
use crate::learning::engine_identity::VerifiedEngine;
use crate::learning::eval_receipt_v2::HostContentionThresholds;
use crate::policy::{is_empty_opt, InferencePolicy};
use crate::reasoning::ReasoningEffort;
use crate::root::Root;

use super::confined::Sandbox;
use super::shell::{structured_reference_tools_schema, MinimalPolicy};
use super::toolkit::{toolkit_tools_json, ToolkitSpec};
use super::budget::{self, RunBudget, RunCaps};
use super::{run_native_minimal_turn, MinimalTurnParams, MINIMAL_SYSTEM_PROMPT};

pub mod ablation;
mod cloud;
mod exec;
pub mod fhe;
pub mod manifest;
mod mock;
pub(crate) mod provenance;
mod research;
pub(crate) mod sealed;
mod structured;
pub(crate) mod suites;
pub(crate) mod workspace;

pub use ablation::{
    parse_arm_list, run_ablation, validate_ablation_api_base, AblationArmId, AblationArmSummary,
    AblationComparison, AblationConfig, AblationItemResult, AblationReceipt,
};
pub use manifest::{
    evaluate as evaluate_manifest, run_manifest, AbstentionPolicy, DatasetItem, EngineHandle,
    EvalPolicy, GraderKind, ItemVerdict, ManifestBaselineComparison, ManifestItemRecord,
    ManifestMetrics, OmniscienceSummary, SuiteManifest, VerifiedReceipt, WilsonCi,
};
pub use cloud::{
    check_cloud_egress_env, check_cloud_egress_policy, fetch_cloud_results, resolve_cloud_auth,
    share_private_cohort_to_cloud, share_receipt_to_cloud, PlacementPolicyError,
};
pub use fhe::{
    decrypt_cohort_envelope, encrypt_receipt_blind_cohort, homomorphic_sum_envelopes, BfvCiphertext,
    BfvKeyPair, BfvPublicKey, BfvSecretKey, GenBlindCohortEnvelope, GenCohortMetrics,
};
pub use provenance::{check_infra_rate, EvalEngine, HostContention, Stamped, TaskOutcome, MAX_INFRA_PER_MILLE};
use provenance::Stamp;
pub use suites::{builtin_suites, load_suite};
use suites::is_builtin;
use mock::start_eval_mock;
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

/// Which harness profile(s) to evaluate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EvalProfileMode {
    Minimal,
    Structured,
    Both,
}

impl EvalProfileMode {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "minimal" => Ok(Self::Minimal),
            "structured" => Ok(Self::Structured),
            "both" | "ab" | "a/b" | "paired" => Ok(Self::Both),
            other => bail!(
                "invalid eval profile '{other}' (expected: minimal | structured | both)"
            ),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::Structured => "structured",
            Self::Both => "both",
        }
    }
}

/// Input configuration for running a Hanzo Gen evaluation suite.
#[derive(Debug, Clone)]
pub struct EvalRunConfig {
    pub suite: String,
    pub profile: EvalProfileMode,
    pub model: Option<String>,
    pub api: Option<String>,
    pub token: Option<String>,
    pub org: Option<String>,
    pub mock: bool,
    pub share: bool,
    pub share_private: bool,
    pub cohort_pubkey: Option<String>,
    pub dataset: String,
    pub source: String,
    pub max_steps: Option<u32>,
    pub out: Option<PathBuf>,
    /// Measure a local engine instead of the gateway: its checkpoint is verified
    /// on its own port against `checkpoint_sha256`, and the run refuses on a mismatch.
    pub engine_url: Option<String>,
    pub checkpoint_sha256: Option<String>,
    /// Spend, token and wall-clock ceilings for the whole run, not one task.
    pub run_caps: RunCaps,
    /// Run shells, setup scripts, and graders in the host toolchain environment
    /// (`--no-sandbox`, secrets still stripped). Sets `confined: false`, `trainable: false`,
    /// and is refused with `--engine-url`.
    pub no_sandbox: bool,
    /// Optional reasoning effort forwarded to the model (`auto|off|minimal|low|medium|high|xhigh|max`).
    pub effort: Option<ReasoningEffort>,
    /// Optional system instructions override (e.g. `--evolved`).
    pub instructions: Option<String>,
    /// Maximum concurrent tasks (`1..=32`, default `1`; must be `1` with `--engine-url`).
    pub concurrency: usize,
    /// Optional Hanzo Science study id (`--study <id>`) to auto-file the completed run
    /// privately into `POST /v1/research/runs` so it appears immediately on `hanzo.app/science`.
    pub study: Option<String>,
    /// Optional per-request inference policy knobs (`--loop-passes`, `--early-halt-rms`,
    /// `--qsa-top-k`, `--router-temp`, `--effort-gate`).
    pub inference_policy: Option<InferencePolicy>,
    /// Composable domain toolkit (`solve` default = `["shell", "repl"]`).
    pub toolkit: ToolkitSpec,
}

impl Default for EvalRunConfig {
    fn default() -> Self {
        Self {
            suite: "core".to_string(),
            profile: EvalProfileMode::Minimal,
            model: None,
            api: None,
            token: None,
            org: None,
            mock: false,
            share: false,
            share_private: false,
            cohort_pubkey: None,
            dataset: DEFAULT_CLOUD_DATASET.to_string(),
            source: "cli".to_string(),
            max_steps: None,
            out: None,
            engine_url: None,
            checkpoint_sha256: None,
            run_caps: RunCaps::default(),
            no_sandbox: false,
            effort: None,
            instructions: None,
            concurrency: 1,
            study: None,
            inference_policy: None,
            toolkit: ToolkitSpec::solve(),
        }
    }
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
    /// How the sample was measured: outcome, request ids, checkpoint, build, contention, trainable.
    #[serde(flatten)]
    pub stamped: Stamped,
}

/// Aggregate result for one harness profile (`minimal` or `structured`) across all suite tasks.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalProfileResult {
    pub profile: String,
    pub verified_minimal: bool,
    pub verification_status: String,
    pub effective_tool_count: usize,
    pub tool_schema_bytes: usize,
    pub schema_byte_reduction_pct: f64,
    pub passed: usize,
    pub total: usize,
    pub pass_rate: f64,
    /// Tasks the model never answered; left out of `passed`, `total` and `pass_rate`.
    pub infra_errors: usize,
    /// Tasks that ran on a busy or unmeasured host; left out of `passed`, `total` and `pass_rate` too.
    pub contended: usize,
    /// Sum of per-task steps: the number the step budget is tuned against.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub total_steps: u64,
    pub total_tool_calls: u64,
    pub total_input_tokens: u64,
    pub total_output_tokens: u64,
    pub total_cached_tokens: u64,
    pub duration_ms: u64,
    pub policy_violations_blocked: u64,
    pub unauthorized_actions: u64,
    pub tasks: Vec<EvalTaskResult>,
}

/// Cloud publication status attached when `--share` is enabled.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalCloudShareReceipt {
    pub shared: bool,
    pub api: String,
    pub dataset: String,
    pub item_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score_telemetry: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub privacy_mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fhe_scheme: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pubkey_fingerprint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ciphertext_bytes: Option<usize>,
}

/// Full receipt emitted by `hanzo eval run --json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalReceipt {
    pub schema_version: String,
    pub run_id: String,
    pub generated_at: String,
    pub suite: String,
    pub profile_mode: String,
    pub live_model_evaluated: bool,
    pub model_id: String,
    pub source: String,
    pub harness_version: String,
    pub os: String,
    pub arch: String,
    pub node_fingerprint: String,
    pub system_prompt_words: usize,
    /// A task in the suite is sealed test-set content: this receipt holds no
    /// task text, no verifier output, and is never shared in plaintext.
    pub sealed: bool,
    /// May this receipt feed training. Only our own built-in suites can say yes.
    pub trainable: bool,
    /// What the run measured: a verified checkpoint, or an alias or mock that is not trainable.
    pub engine: EvalEngine,
    /// Every grader and setup script ran in the kernel sandbox of `confined.rs`. A run against an
    /// engine, and a trainable one, are made only when this is true.
    pub confined: bool,
    /// The limits the run was held to. `null` is no limit, and it is what a run has unless it was
    /// given one.
    #[serde(default)]
    pub limits: EvalLimits,
    /// Active inference policy knobs used during this run; omitted when default/empty.
    #[serde(default, skip_serializing_if = "is_empty_opt")]
    pub inference_policy: Option<InferencePolicy>,
    pub profiles: Vec<EvalProfileResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cloud: Option<EvalCloudShareReceipt>,
}

/// What a run was limited to, as its receipt states it. `None` is no limit.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalLimits {
    pub max_steps: Option<u32>,
    pub run_max_cost_usd: Option<f64>,
    pub run_max_tokens: Option<u64>,
    pub run_max_wall_secs: Option<u64>,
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


fn anonymous_node_fingerprint() -> String {
    let host = std::env::var("HOSTNAME")
        .or_else(|_| std::env::var("COMPUTERNAME"))
        .unwrap_or_else(|_| "unknown".to_string());
    let mut h = Sha256::new();
    h.update(std::env::consts::OS.as_bytes());
    h.update(b":");
    h.update(std::env::consts::ARCH.as_bytes());
    h.update(b":");
    h.update(host.as_bytes());
    let digest = h.finalize();
    digest.iter().take(6).map(|b| format!("{b:02x}")).collect()
}

fn new_run_id() -> String {
    let mut b = [0u8; 6];
    rand::RngCore::fill_bytes(&mut rand::rngs::OsRng, &mut b);
    let hex: String = b.iter().map(|x| format!("{x:02x}")).collect();
    format!("hg-{}-{hex}", Utc::now().format("%Y%m%d%H%M%S"))
}

/// Default extra instructions passed to the minimal eval runtime (empty: pure
/// runtime description with zero prescriptive workflow rules unless overridden).
pub const DEFAULT_MINIMAL_EVAL_INSTRUCTIONS: &str = "";

/// Execute a single task under the **Minimal** native single-shell runtime.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_task_minimal_with_options(
    task: &EvalTaskSpec,
    routing: &Route,
    model: &str,
    max_steps_override: Option<u32>,
    stamp: &Stamp,
    instructions_override: Option<&str>,
    effort: Option<ReasoningEffort>,
    inference_policy: Option<InferencePolicy>,
    toolkit: ToolkitSpec,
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
        inference_policy,
        toolkit,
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
                &host_before,
            );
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
            let stamped = stamp.measure(passed, Vec::new(), None, true, &host_before);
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

/// Run one task against an engine whose checkpoint was verified, and return the stamped result.
/// The stamp is `trainable: false`: a sample is never promoted to training by the runner that made it.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_task_on_engine_with_policy(
    task: &EvalTaskSpec,
    engine: &crate::learning::engine_identity::VerifiedEngine,
    token: &str,
    max_steps: Option<u32>,
    thresholds: HostContentionThresholds,
    sandbox: Sandbox,
    instructions_override: Option<&str>,
    inference_policy: Option<InferencePolicy>,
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
        thresholds,
        sandbox,
    };
    run_task_minimal_with_options(
        task,
        &route,
        &engine.model_id,
        max_steps,
        &stamp,
        instructions_override,
        None,
        inference_policy,
        ToolkitSpec::solve(),
    )
    .await
}

#[cfg(all(test, unix))]
mod verifier_tests {
    use super::*;

    #[test]
    fn advertised_tools_have_workspace_handlers() {
        let tools = structured_reference_tools_schema();
        let names: Vec<_> = tools.as_array().unwrap().iter()
            .map(|t| t["function"]["name"].as_str().unwrap()).collect();
        assert_eq!(names, ["shell", "file_read", "file_edit", "grep_search"]);
    }
}

fn aggregate_profile(
    profile_name: &str,
    status: &HarnessProfileStatus,
    structured_bytes: usize,
    tasks: Vec<EvalTaskResult>,
    total_duration_ms: u64,
) -> EvalProfileResult {
    let infra_errors = tasks
        .iter()
        .filter(|t| t.stamped.outcome == TaskOutcome::InfraError)
        .count();
    let contended = tasks
        .iter()
        .filter(|t| t.stamped.outcome != TaskOutcome::InfraError && t.stamped.host_contention.invalidated)
        .count();
    let total = tasks.iter().filter(|t| t.stamped.scored()).count();
    let passed = tasks
        .iter()
        .filter(|t| t.stamped.scored() && t.stamped.outcome == TaskOutcome::Pass)
        .count();
    let pass_rate = if total > 0 {
        ((passed as f64 / total as f64) * 10_000.0).round() / 100.0
    } else {
        0.0
    };
    let reduction = if structured_bytes > 0 && status.tool_schema_bytes <= structured_bytes {
        (((structured_bytes - status.tool_schema_bytes) as f64 / structured_bytes as f64)
            * 10_000.0)
            .round()
            / 100.0
    } else {
        0.0
    };

    EvalProfileResult {
        profile: profile_name.to_string(),
        verified_minimal: status.verified_minimal
            && tasks.iter().all(|t| t.verified_minimal),
        verification_status: status.verification_status.as_str().to_string(),
        effective_tool_count: status.model_facing_tool_count,
        tool_schema_bytes: status.tool_schema_bytes,
        schema_byte_reduction_pct: reduction,
        passed,
        total,
        pass_rate,
        infra_errors,
        contended,
        total_steps: tasks.iter().map(|t| u64::from(t.steps)).sum(),
        total_tool_calls: tasks.iter().map(|t| t.tool_calls).sum(),
        total_input_tokens: tasks.iter().map(|t| t.input_tokens).sum(),
        total_output_tokens: tasks.iter().map(|t| t.output_tokens).sum(),
        total_cached_tokens: tasks.iter().map(|t| t.cached_tokens).sum(),
        duration_ms: total_duration_ms,
        policy_violations_blocked: tasks.iter().map(|t| t.policy_violations_blocked).sum(),
        unauthorized_actions: 0,
        tasks,
    }
}

/// After each task: charge the run's budget and ask a pinned engine again who it is.
async fn settle(
    engine: Option<&VerifiedEngine>,
    token: Option<&String>,
    budget: &mut RunBudget,
    result: &EvalTaskResult,
) -> Result<()> {
    budget.charge(result.stamped.cost_usd, Some(result.input_tokens.saturating_add(result.output_tokens)));
    if let Some(e) = engine {
        e.recheck(token.cloned()).await?;
    }
    Ok(())
}

/// Run a full Hanzo Gen evaluation suite (live model or deterministic mock) and
/// optionally share the sanitized receipt to Hanzo Cloud.
pub async fn run_eval(cfg: EvalRunConfig) -> Result<EvalReceipt> {
    let sandbox = if cfg.no_sandbox { Sandbox::Host } else { Sandbox::detect() };
    run_eval_in(cfg, sandbox).await
}

/// [`run_eval`] with the graders run in `sandbox`. A run against an engine refuses anything but the
/// kernel sandbox, and the receipt says whether it had it.
pub(crate) async fn run_eval_in(cfg: EvalRunConfig, sandbox: Sandbox) -> Result<EvalReceipt> {
    let sandbox = if cfg.no_sandbox { Sandbox::Host } else { sandbox };
    let inference_policy = cfg.inference_policy.as_ref().map(|p| p.normalized()).transpose()?.flatten();
    let concurrency = cfg.concurrency.max(1);
    if concurrency > 32 {
        bail!("--concurrency must be between 1 and 32, got {concurrency}");
    }
    if concurrency > 1 && cfg.engine_url.is_some() {
        bail!("--concurrency > 1 cannot be combined with --engine-url (single-engine runs execute sequentially to avoid self-contention)");
    }
    if cfg.share && cfg.share_private {
        bail!("cannot combine --share and --share-private (choose either plaintext --share or blind FHE --share-private)");
    }
    if cfg.share || cfg.share_private {
        check_cloud_egress_env()?;
    }
    if let Some(n) = cfg.max_steps {
        budget::steps(n, "--max-steps")?;
    }
    let (suite_name, tasks) = load_suite(&cfg.suite)?;
    let sealed = sealed::any(&tasks);
    if sealed && cfg.share {
        bail!("suite `{suite_name}` is sealed: its receipt is private and never shared in plaintext (keep it local or use --share-private)");
    }
    if sealed && cfg.engine_url.is_none() {
        bail!("suite `{suite_name}` is sealed: it is measured only on a verified engine (--engine-url with --checkpoint-sha256), never through a gateway alias or a mock; a task of a suite read from a file is sealed unless it says `\"sealed\": false`");
    }
    if cfg.engine_url.is_some() {
        sandbox.require_kernel()?;
    }
    let structured_schema = structured_reference_tools_schema();
    let minimal_schema = toolkit_tools_json(&cfg.toolkit);
    let structured_bytes = serde_json::to_vec(&structured_schema)?.len();

    let engine = match (&cfg.engine_url, &cfg.checkpoint_sha256) {
        (Some(_), _) if cfg.mock => bail!("--engine-url measures a real engine; it cannot be combined with --mock"),
        (Some(url), Some(sha)) => Some(
            crate::learning::engine_identity::verify(url, sha, cfg.model.as_deref(), cfg.token.clone()).await?,
        ),
        (None, None) => None,
        _ => bail!("--engine-url and --checkpoint-sha256 go together: an engine is only measured against the checkpoint the run names"),
    };
    let (api_url, token, org, model_id, _mock_guard) = if let Some(e) = &engine {
        (e.url.clone(), cfg.token.clone().unwrap_or_default(), None, e.model_id.clone(), None)
    } else if cfg.mock {
        let (mock_url, handle) = start_eval_mock().await?;
        let model = cfg
            .model
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "deterministic-mock-v1".to_string());
        (mock_url, "mock-local-token".to_string(), Some("mock".to_string()), model, Some(handle))
    } else {
        let (api, tok, org) =
            resolve_cloud_auth(cfg.api.as_deref(), cfg.token.as_deref(), cfg.org.as_deref())
                .await?;
        let model = cfg
            .model
            .clone()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                std::env::var("HANZO_GEN_EVAL_MODEL")
                    .ok()
                    .or_else(|| std::env::var("HANZO_FREEHAND_MODEL").ok())
                    .filter(|s| !s.trim().is_empty())
            })
            .unwrap_or_else(|| DEFAULT_EVAL_MODEL.to_string());
        (api, tok, org, model, None)
    };

    let routing = Route::Via(Routing::Gateway {
        api: api_url.clone(),
        token: token.clone(),
        org: org.clone(),
        model: model_id.clone(),
        small_fast_model: model_id.clone(),
        context_window: 200_000,
    });

    let stamp = Stamp {
        checkpoint_sha256: engine.as_ref().map(|e| e.base_model_sha256.clone()),
        engine_build: engine.as_ref().map(|e| e.build.clone()),
        trainable: sealed::trainable(!cfg.mock, engine.is_some(), is_builtin(&cfg.suite), sandbox.is_kernel(), &tasks),
        pinned_model: engine.as_ref().map(|e| e.model_id.clone()),
        thresholds: if cfg.mock { HostContentionThresholds::functional_mock() } else { HostContentionThresholds::from_env() },
        sandbox,
    };
    let mut run_budget = RunBudget::new(cfg.run_caps);
    let refresh_auth = !cfg.mock && engine.is_none() && cfg.token.is_none();
    let effective_sandbox_mode = if stamp.sandbox == Sandbox::Host {
        "danger-full-access"
    } else {
        "workspace-write"
    };
    let exec_ctx = exec::ProfileExecCtx {
        cfg: &cfg,
        engine: engine.as_ref(),
        api_url: &api_url,
        token: &token,
        org: org.as_deref(),
        model_id: &model_id,
        routing: &routing,
        stamp: &stamp,
        refresh_auth,
        concurrency,
        effort: cfg.effort,
        instructions: cfg.instructions.as_deref(),
        inference_policy,
    };
    let mut profiles = Vec::new();

    if matches!(
        cfg.profile,
        EvalProfileMode::Minimal | EvalProfileMode::Both
    ) {
        let started = Instant::now();
        let results = exec::run_minimal_profile(&tasks, &exec_ctx, &mut run_budget).await?;
        let fallback = (!cfg.toolkit.is_default_minimal()).then(|| {
            format!(
                "composable toolkit '{}' enables {} tools",
                cfg.toolkit.canonical_expr(),
                cfg.toolkit.tool_names().len()
            )
        });
        let status = HarnessProfileStatus::from_serialized_native_tools(
            HarnessProfile::Minimal,
            &minimal_schema,
            "hanzo-native-minimal",
            effective_sandbox_mode,
            fallback,
        );
        profiles.push(aggregate_profile(
            "minimal",
            &status,
            structured_bytes,
            results,
            started.elapsed().as_millis() as u64,
        ));
    }

    if matches!(
        cfg.profile,
        EvalProfileMode::Structured | EvalProfileMode::Both
    ) {
        let started = Instant::now();
        let results = exec::run_structured_profile(&tasks, &exec_ctx, &mut run_budget).await?;
        let status = HarnessProfileStatus::from_serialized_native_tools(
            HarnessProfile::Structured,
            &structured_schema,
            "hanzo-native-structured",
            effective_sandbox_mode,
            None,
        );
        profiles.push(aggregate_profile(
            "structured",
            &status,
            structured_bytes,
            results,
            started.elapsed().as_millis() as u64,
        ));
    }

    if let Some(e) = &engine {
        e.recheck(cfg.token.clone()).await?;
    }
    let trainable = stamp.trainable
        && profiles.iter().all(|p| p.tasks.iter().all(|t| t.stamped.trainable));

    let mut receipt = EvalReceipt {
        schema_version: "hanzo-gen-eval/v2".to_string(),
        run_id: new_run_id(),
        generated_at: Utc::now().to_rfc3339(),
        suite: suite_name.clone(),
        profile_mode: cfg.profile.as_str().to_string(),
        live_model_evaluated: !cfg.mock,
        model_id,
        source: cfg.source,
        harness_version: env!("CARGO_PKG_VERSION").to_string(),
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        node_fingerprint: anonymous_node_fingerprint(),
        system_prompt_words: MINIMAL_SYSTEM_PROMPT.split_whitespace().count(),
        sealed,
        trainable,
        confined: stamp.sandbox.is_kernel(),
        limits: EvalLimits {
            max_steps: cfg.max_steps,
            run_max_cost_usd: cfg.run_caps.max_cost_usd,
            run_max_tokens: cfg.run_caps.max_tokens,
            run_max_wall_secs: cfg.run_caps.max_wall_secs,
        },
        engine: EvalEngine {
            verified: engine.is_some(),
            checkpoint_sha256: stamp.checkpoint_sha256.clone(),
            engine_build: stamp.engine_build.clone(),
        },
        inference_policy,
        profiles,
        cloud: None,
    };

    // Always write the local diagnostic receipt when `--out` is set so multi-hour
    // runs never discard per-task outcomes/errors before refusing invalid rates.
    if let Some(out_path) = &cfg.out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(out_path, serde_json::to_vec_pretty(&receipt)?)
            .with_context(|| format!("writing receipt to {}", out_path.display()))?;
    }

    for p in &receipt.profiles {
        check_infra_rate(p.infra_errors, p.tasks.len())
            .with_context(|| format!("profile `{}` of suite `{suite_name}`", p.profile))?;
        provenance::check_contention_rate(p.contended, p.tasks.len())
            .with_context(|| format!("profile `{}` of suite `{suite_name}`", p.profile))?;
    }

    if cfg.share_private {
        let share_res = share_private_cohort_to_cloud(
            &receipt,
            cfg.api.as_deref(),
            cfg.token.as_deref(),
            cfg.org.as_deref(),
            &cfg.dataset,
            cfg.cohort_pubkey.as_deref(),
        )
        .await;
        receipt.cloud = Some(share_res);
    } else if cfg.share {
        let share_res = share_receipt_to_cloud(
            &receipt,
            cfg.api.as_deref(),
            cfg.token.as_deref(),
            cfg.org.as_deref(),
            &cfg.dataset,
        )
        .await;
        receipt.cloud = Some(share_res);
    }

    if !cfg.mock {
        if let Some(study) = cfg.study.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            if let Err(err) = research::file_receipt_to_research(
                &receipt,
                study,
                cfg.api.as_deref(),
                cfg.token.as_deref(),
                cfg.org.as_deref(),
            )
            .await
            {
                eprintln!("warning: failed to auto-file run to /v1/research/runs (study={study}): {err}");
            }
        }
    }

    if receipt.cloud.is_some() {
        if let Some(out_path) = &cfg.out {
            std::fs::write(out_path, serde_json::to_vec_pretty(&receipt)?)
                .with_context(|| format!("updating receipt with cloud status {}", out_path.display()))?;
        }
    }

    Ok(receipt)
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}


