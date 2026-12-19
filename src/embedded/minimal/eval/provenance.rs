//! What every eval sample says about how it was measured.
//!
//! A sample carries the id of each model call behind it, the checkpoint and
//! engine build it ran on, whether the host was contended, and whether it may
//! feed training. A sample whose model never answered (a 404, a timeout, no
//! request id) is `infra_error`: neither a pass nor a fail, and left out of every rate.
//!
//! `spec/schema/eval-receipt.json` is the contract.

use serde::{Deserialize, Serialize};

use crate::learning::eval_receipt_v2::{
    evaluate_host_contention, sample_host_contention, HostContentionSample, HostContentionThresholds,
};

/// How one task came out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskOutcome {
    Pass,
    Fail,
    /// The model was not measured: the run, not the model, failed.
    InfraError,
}

/// Was the host busy while the task ran.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HostContention {
    /// True when contention was seen, or could not be measured.
    pub invalidated: bool,
    pub detail: String,
}

/// The measurement fields of one task result.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Stamped {
    pub outcome: TaskOutcome,
    /// The id each model call returned; empty only for an `infra_error`.
    pub request_ids: Vec<String>,
    pub checkpoint_sha256: Option<String>,
    pub engine_build: Option<String>,
    pub host_contention: HostContention,
    /// False whenever test content, a mock, or an unverified engine is behind the sample.
    pub trainable: bool,
    /// `None` is unknown (the route reports no cost), never zero.
    pub cost_usd: Option<f64>,
}

/// What a run is pinned to, shared by every task in it.
#[derive(Debug, Clone)]
pub(crate) struct Stamp {
    pub checkpoint_sha256: Option<String>,
    pub engine_build: Option<String>,
    pub trainable: bool,
}

impl Stamp {
    pub(crate) fn host_before() -> HostContentionSample {
        sample_host_contention()
    }

    /// Stamp one finished task. `transport_error` is a request that never got an answer.
    pub(crate) fn measure(
        &self,
        passed: bool,
        request_ids: Vec<String>,
        cost_usd: Option<f64>,
        transport_error: bool,
        before: &HostContentionSample,
    ) -> Stamped {
        let contention = evaluate_host_contention(
            before,
            &sample_host_contention(),
            &HostContentionThresholds::default(),
        );
        let outcome = if transport_error || request_ids.is_empty() {
            TaskOutcome::InfraError
        } else if passed {
            TaskOutcome::Pass
        } else {
            TaskOutcome::Fail
        };
        Stamped {
            outcome,
            request_ids,
            checkpoint_sha256: self.checkpoint_sha256.clone(),
            engine_build: self.engine_build.clone(),
            host_contention: HostContention {
                invalidated: contention.invalidated,
                detail: contention.detail,
            },
            trainable: self.trainable,
            cost_usd,
        }
    }
}

/// The run-level engine record on a receipt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalEngine {
    /// The checkpoint was verified on the engine's own port. False for a gateway alias or a mock.
    pub verified: bool,
    pub checkpoint_sha256: Option<String>,
    pub engine_build: Option<String>,
}

/// Highest share of a run's tasks that may be infra errors, in thousandths; above it the run is refused.
pub const MAX_INFRA_PER_MILLE: usize = 50;

/// Refuse a run whose infra errors are more than [`MAX_INFRA_PER_MILLE`] of its tasks.
pub fn check_infra_rate(infra: usize, total: usize) -> anyhow::Result<()> {
    if total > 0 && infra * 1000 > total * MAX_INFRA_PER_MILLE {
        anyhow::bail!(
            "{infra} of {total} tasks never reached the model (infra errors, more than {}%); refusing to report rates for a run that did not measure the model",
            MAX_INFRA_PER_MILLE / 10
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stamp() -> Stamp {
        Stamp { checkpoint_sha256: None, engine_build: None, trainable: false }
    }

    #[test]
    fn a_task_the_model_never_answered_is_an_infra_error_not_a_fail() {
        let before = Stamp::host_before();
        let m = |passed, ids: &[&str], transport| {
            stamp().measure(passed, ids.iter().map(|s| s.to_string()).collect(), None, transport, &before).outcome
        };
        assert_eq!(m(false, &[], true), TaskOutcome::InfraError);
        assert_eq!(m(true, &[], false), TaskOutcome::InfraError, "a pass nobody can look up is not a pass");
        assert_eq!(m(false, &["r1"], false), TaskOutcome::Fail);
        assert_eq!(m(true, &["r1"], false), TaskOutcome::Pass);
    }

    #[test]
    fn a_run_that_mostly_missed_the_model_is_refused() {
        assert!(check_infra_rate(0, 20).is_ok());
        assert!(check_infra_rate(1, 20).is_ok());
        assert!(check_infra_rate(2, 20).is_err());
        assert!(check_infra_rate(1, 6).is_err());
        assert!(check_infra_rate(0, 0).is_ok());
    }
}
