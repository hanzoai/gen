//! The live executor: every outcome here comes from a model call on an engine
//! whose checkpoint was verified on its own port.
//!
//! Nothing in this crate produces an outcome any other way. An outcome carries
//! the id of each model call behind it, and the analysis refuses one that does not.

use anyhow::{bail, Context, Result};
use serde_json::json;

use crate::embedded::minimal::confined::Sandbox;
use crate::embedded::minimal::eval::suites::check_task;
use crate::embedded::minimal::eval::sealed::conceal;
use crate::embedded::minimal::eval::{
    run_task_on_engine_with_policy, EvalTaskResult, EvalTaskSpec, TaskOutcome,
};
use crate::learning::engine_identity::{verify, VerifiedEngine};
use crate::learning::eval_receipt_v2::HostContentionThresholds;
use crate::policy::InferencePolicy;
use crate::wsp::math::sha256_hex_bytes;

use super::runner::{RsiRunConfig, RsiTask, RsiTaskExecutor};
use super::spec::{AblationArm, ItemOutcome};

/// The arms this build can run natively on a verified engine checkpoint.
/// Arms requiring external retrieval or weight-mutation pipelines (`rag`,
/// `persistent_memory`, `neural_edit`, `unrestricted_combined`) are refused
/// before any call is made until their native pipelines land.
pub const LIVE_ARMS: [AblationArm; 2] = [
    AblationArm::FrozenBaseline,
    AblationArm::HarnessEvolution,
];

/// Pareto-pruned, zero-wrapper evolutionary verification instructions for the
/// native `harness_evolution` arm (no extra tools, no wrapper tags).
pub const EVOLVED_EXECUTION_INSTRUCTIONS: &str = "\
Complete the task inside the workspace using the shell tool with strict engineering verification:\n\
1. Inspect every input file, schema, and constraint completely before editing.\n\
2. Check boundary cases, exact formats, numeric/count invariants, and complexity bounds.\n\
3. After producing your solution, run an independent verification command checking every requirement from scratch; do not stop until verification exits 0.\n\
4. Reply concisely with zero wrapper tags or unnecessary prose.";

pub struct EngineExecutor {
    engine: VerifiedEngine,
    token: String,
    thresholds: HostContentionThresholds,
    sandbox: Sandbox,
    inference_policy: Option<InferencePolicy>,
    evolved_inference_policy: Option<InferencePolicy>,
}

/// SHA-256 of the running executable: the harness that produced a report, not a version string.
pub fn harness_sha256() -> Result<String> {
    let exe = std::env::current_exe().context("locating the running harness")?;
    let bytes = std::fs::read(&exe).with_context(|| format!("reading the running harness {}", exe.display()))?;
    Ok(sha256_hex_bytes(&bytes))
}

impl EngineExecutor {
    /// Verify the engine serves `checkpoint_sha256` and hold it to that for the whole run.
    ///
    /// Refused before the engine is asked anything on a host with no kernel sandbox: the graders run
    /// code the model wrote, and an outcome that came from graders that were not confined is not made.
    pub async fn connect(
        engine_url: &str,
        checkpoint_sha256: &str,
        model: Option<&str>,
        token: Option<String>,
    ) -> Result<Self> {
        Self::connect_in(Sandbox::detect(), engine_url, checkpoint_sha256, model, token).await
    }

    /// [`Self::connect`] for graders run in `sandbox`.
    pub(crate) async fn connect_in(
        sandbox: Sandbox,
        engine_url: &str,
        checkpoint_sha256: &str,
        model: Option<&str>,
        token: Option<String>,
    ) -> Result<Self> {
        sandbox.require_kernel()?;
        let engine = verify(engine_url, checkpoint_sha256, model, token.clone()).await?;
        Ok(Self {
            engine,
            token: token.unwrap_or_default(),
            thresholds: HostContentionThresholds::from_env(),
            sandbox,
            inference_policy: None,
            evolved_inference_policy: None,
        })
    }

    /// Hold host contention to `thresholds` instead of the environment's.
    pub fn with_thresholds(mut self, thresholds: HostContentionThresholds) -> Self {
        self.thresholds = thresholds;
        self
    }

    /// Set default inference policy knobs applied to every arm executed by this executor.
    pub fn with_inference_policy(mut self, policy: InferencePolicy) -> Result<Self> {
        self.inference_policy = policy.normalized()?;
        Ok(self)
    }

    /// Set inference policy overrides applied specifically to the `harness_evolution` arm.
    pub fn with_evolved_inference_policy(mut self, policy: InferencePolicy) -> Result<Self> {
        self.evolved_inference_policy = policy.normalized()?;
        Ok(self)
    }

    pub fn engine(&self) -> &VerifiedEngine {
        &self.engine
    }

    fn token(&self) -> Option<String> {
        Some(self.token.clone()).filter(|t| !t.is_empty())
    }

    /// Ask the engine once more, at the end of the run, whether it is still what the run was pinned to.
    pub async fn finish(&self) -> Result<()> {
        self.engine.recheck(self.token()).await
    }
}

/// Refuse an arm this build cannot run, before a single call is made.
pub fn ensure_live_arms(arms: &[AblationArm]) -> Result<()> {
    if let Some(arm) = arms.iter().find(|a| !LIVE_ARMS.contains(a)) {
        bail!(
            "arm `{arm}` has no live executor in this build (live arms: {}); a result for it would not come from a model run",
            LIVE_ARMS.iter().map(|a| a.as_str()).collect::<Vec<_>>().join(", ")
        );
    }
    Ok(())
}

impl RsiTaskExecutor for EngineExecutor {
    fn execute_task(&self, cfg: &RsiRunConfig, task: &RsiTask, arm: AblationArm) -> Result<ItemOutcome> {
        cfg.sandbox.validate()?;
        ensure_live_arms(&[arm])?;
        if !cfg.checkpoint_sha256.eq_ignore_ascii_case(&self.engine.base_model_sha256) {
            bail!(
                "run is pinned to {} but the engine serves {}; refusing to measure",
                cfg.checkpoint_sha256,
                self.engine.base_model_sha256
            );
        }
        let spec: EvalTaskSpec = serde_json::from_value(json!({
            "id": task.item_id,
            "title": task.item_id,
            "category": task.track.as_str(),
            "prompt": task.prompt,
            "verifyCommand": task.verifier_cmd,
            "setupFiles": task.setup_files,
            "verifierFiles": task.verifier_files,
            "graderFiles": task.grader_files,
            "sealed": task.sealed,
        }))
        .context("building the task for the turn loop")?;
        check_task(&spec, "rsi tasks")?;
        let (arm_instructions, arm_policy_override) = match arm {
            AblationArm::FrozenBaseline => (None, None),
            AblationArm::HarnessEvolution => (
                Some(EVOLVED_EXECUTION_INSTRUCTIONS),
                self.evolved_inference_policy,
            ),
            _ => bail!("arm `{arm}` has no live executor in this build"),
        };
        let effective_policy = arm_policy_override
            .unwrap_or_default()
            .merge_with_default(&cfg.inference_policy.unwrap_or_default())
            .merge_with_default(&self.inference_policy.unwrap_or_default())
            .normalized()?;
        let result = tokio::task::block_in_place(|| {
            tokio::runtime::Handle::current().block_on(async {
                let result = run_task_on_engine_with_policy(
                    &spec,
                    &self.engine,
                    &self.token,
                    cfg.max_steps,
                    self.thresholds.clone(),
                    self.sandbox,
                    arm_instructions,
                    effective_policy,
                )
                .await?;
                // After every task: still the engine the run was pinned to?
                self.engine.recheck(self.token()).await?;
                Ok::<_, anyhow::Error>(result)
            })
        })?;
        // What a sealed task's row says, and nothing more: its error text is test-set content too.
        Ok(outcome_of(task, arm, &conceal(&spec, result)))
    }
}

/// The outcome a task result gives: what the model call and the verifier said, nothing added.
fn outcome_of(task: &RsiTask, arm: AblationArm, r: &EvalTaskResult) -> ItemOutcome {
    let infra_error = (r.stamped.outcome == TaskOutcome::InfraError)
        .then(|| r.error.clone().unwrap_or_else(|| "the model returned no request id".to_string()));
    ItemOutcome {
        item_id: task.item_id.clone(),
        track: task.track,
        arm,
        split: task.split,
        passed: r.stamped.outcome == TaskOutcome::Pass,
        infra_error,
        model_calls: u32::try_from(r.stamped.request_ids.len()).unwrap_or(u32::MAX),
        request_ids: r.stamped.request_ids.clone(),
        usd_cost_micros: r.stamped.cost_usd.map(|c| (c * 1_000_000.0).round() as u64),
        // Power is not measured in-process: unknown, never zero.
        watt_hours_micros: None,
        tokens: Some(r.input_tokens.saturating_add(r.output_tokens)).filter(|n| *n > 0),
        engine_build: r.stamped.engine_build.clone().unwrap_or_default(),
        host_contention: r.stamped.host_contention.clone(),
        // A run through here is never promoted to training by the runner that made it.
        trainable: false,
    }
}
