//! The live executor: every outcome here comes from a model call on an engine
//! whose checkpoint was verified on its own port.
//!
//! Nothing in this crate produces an outcome any other way. An outcome carries
//! the id of each model call behind it, and the analysis refuses one that does not.

use anyhow::{bail, Context, Result};
use serde_json::json;

use crate::embedded::minimal::eval::{run_task_on_engine, EvalTaskResult, EvalTaskSpec, TaskOutcome};
use crate::learning::engine_identity::{verify, VerifiedEngine};
use crate::wsp::math::sha256_hex_bytes;

use super::runner::{RsiRunConfig, RsiTask, RsiTaskExecutor};
use super::spec::{AblationArm, ItemOutcome};

/// The arms this build can run. The others change what the model is given
/// (retrieved context, a memory, an edited checkpoint, an evolved harness) and need
/// a pipeline this build does not have; they are refused before any call is made.
pub const LIVE_ARMS: [AblationArm; 1] = [AblationArm::FrozenBaseline];

pub struct EngineExecutor {
    engine: VerifiedEngine,
    token: String,
}

impl EngineExecutor {
    /// Verify the engine serves `checkpoint_sha256` and hold it to that for the whole run.
    pub async fn connect(
        engine_url: &str,
        checkpoint_sha256: &str,
        model: Option<&str>,
        token: Option<String>,
    ) -> Result<Self> {
        let engine = verify(engine_url, checkpoint_sha256, model, token.clone()).await?;
        Ok(Self { engine, token: token.unwrap_or_default() })
    }

    pub fn engine(&self) -> &VerifiedEngine {
        &self.engine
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
        }))
        .context("building the task for the turn loop")?;
        let result = tokio::task::block_in_place(|| {
            tokio::runtime::Handle::current().block_on(run_task_on_engine(&spec, &self.engine, &self.token, None))
        })?;
        Ok(outcome_of(task, arm, &result))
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
        output_digest: sha256_hex_bytes(r.verify_summary.as_bytes()),
    }
}
