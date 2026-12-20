//! What every eval sample says about how it was measured.
//!
//! A sample carries the id of each model call behind it, the checkpoint and
//! engine build it ran on, whether the host was contended, and whether it may
//! feed training. A sample whose model never answered (a 404, a timeout, no
//! request id) is `infra_error`: neither a pass nor a fail, and left out of every rate.
//!
//! `spec/schema/eval-receipt.json` is the contract.

use serde::{Deserialize, Serialize};

use crate::embedded::minimal::confined::Sandbox;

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
    /// May the run feed training at all (a verified engine, our own suite, no test content).
    /// A sample is trainable only if this holds and its own host was uncontended.
    pub trainable: bool,
    /// The model every response must name, for a run pinned to a verified engine.
    pub pinned_model: Option<String>,
    /// What counts as a busy host. A mock run measures no model, so it is held to nothing.
    pub thresholds: HostContentionThresholds,
    /// What the graders and setup scripts of the run are run in.
    pub sandbox: Sandbox,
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
        let contention = evaluate_host_contention(before, &sample_host_contention(), &self.thresholds);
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
            trainable: self.trainable && !contention.invalidated && outcome != TaskOutcome::InfraError,
            host_contention: HostContention {
                invalidated: contention.invalidated,
                detail: contention.detail,
            },
            cost_usd,
        }
    }

    /// Stamp a task cancelled by an opt-in `--task-timeout-secs` wall-clock cap.
    /// Recorded as an honest `Fail` (never `trainable`, never inflating `infra_errors`).
    pub(crate) fn measure_timeout(&self, before: &HostContentionSample) -> Stamped {
        let contention =
            evaluate_host_contention(before, &sample_host_contention(), &self.thresholds);
        Stamped {
            outcome: TaskOutcome::Fail,
            request_ids: Vec::new(),
            checkpoint_sha256: self.checkpoint_sha256.clone(),
            engine_build: self.engine_build.clone(),
            trainable: false,
            host_contention: HostContention {
                invalidated: contention.invalidated,
                detail: contention.detail,
            },
            cost_usd: None,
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

/// Refuse a run whose contended samples (a busy host, or a host that could not be measured) are
/// more than [`MAX_INFRA_PER_MILLE`] of its tasks. They are left out of every rate, so too many
/// of them would leave a rate that describes a few quiet moments.
pub fn check_contention_rate(contended: usize, total: usize) -> anyhow::Result<()> {
    if total > 0 && contended * 1000 > total * MAX_INFRA_PER_MILLE {
        anyhow::bail!(
            "{contended} of {total} tasks ran on a contended or unmeasured host (more than {}%); refusing to report rates for a run that was not measured on a quiet host",
            MAX_INFRA_PER_MILLE / 10
        );
    }
    Ok(())
}

impl Stamped {
    /// Counts toward a rate: the model answered and the host was quiet.
    pub fn scored(&self) -> bool {
        self.outcome != TaskOutcome::InfraError && !self.host_contention.invalidated
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stamp() -> Stamp {
        Stamp {
            checkpoint_sha256: None,
            engine_build: None,
            trainable: false,
            pinned_model: None,
            thresholds: HostContentionThresholds::functional_mock(),
            sandbox: Sandbox::Absent,
        }
    }

    #[test]
    fn a_contended_sample_is_not_scored_and_not_trainable() {
        let before = Stamp::host_before();
        let quiet = Stamp { trainable: true, ..stamp() }.measure(true, vec!["r".into()], None, false, &before);
        assert!(quiet.scored() && quiet.trainable);
        let busy = Stamp {
            trainable: true,
            thresholds: HostContentionThresholds { force_contention: true, ..HostContentionThresholds::functional_mock() },
            ..stamp()
        }
        .measure(true, vec!["r".into()], None, false, &before);
        assert!(busy.host_contention.invalidated);
        assert!(!busy.scored(), "a contended sample is left out of the rate");
        assert!(!busy.trainable, "and out of training");
    }

    #[test]
    fn a_run_on_a_busy_host_is_refused() {
        assert!(check_contention_rate(1, 20).is_ok());
        assert!(check_contention_rate(2, 20).is_err());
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
