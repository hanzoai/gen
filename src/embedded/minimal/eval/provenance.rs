//! What every eval sample says about how it was measured.
//!
//! A sample carries the id of each model call behind it, who served those calls, whether the
//! host was contended, and whether it may feed training. A sample whose model never answered (a
//! 404, a timeout, no request id) is `infra_error`: neither a pass nor a fail, and left out of
//! every rate.
//!
//! `spec/schema/eval-receipt.json` is the contract.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::embedded::minimal::confined::Sandbox;
use crate::embedded::minimal::identity::{self, Seen, ServedIdentity};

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
    /// False whenever test content, a mock, or a call an engine did not serve is behind the sample.
    pub trainable: bool,
    /// `None` is unknown (the route reports no cost), never zero.
    pub cost_usd: Option<f64>,
    /// The digests of the distinct identities the task's calls reported, first seen first; the
    /// run's `identities` table holds the values. Empty: no call carried one. More than one: the
    /// identity changed inside the task. The key is exactly `served_identity`.
    #[serde(rename = "served_identity", default, skip_serializing_if = "Vec::is_empty")]
    pub served_identity: Vec<String>,
    /// The sorted distinct union of the runtime state the engine named across the task's calls
    /// (state that shaped the run and that no digest states). Empty: none named. Whether a run
    /// is reproducible from its identity is for the reader to derive from this. The key is
    /// exactly `runtime_state`.
    #[serde(rename = "runtime_state", default, skip_serializing_if = "Vec::is_empty")]
    pub runtime_state: Vec<String>,
}

/// What a run is pinned to, shared by every task in it.
#[derive(Debug, Clone)]
pub(crate) struct Stamp {
    pub checkpoint_sha256: Option<String>,
    pub engine_build: Option<String>,
    /// May the run feed training at all (a live run of our own suite, no test content, the graders
    /// confined). A sample is trainable only if this holds, its own host was uncontended and an
    /// engine served every one of its calls.
    pub trainable: bool,
    /// The model every response must name: set only for the RSI executor's engine run
    /// (`run_task_on_engine_with_instructions`); `eval run` never sets it.
    pub pinned_model: Option<String>,
    /// Every identity the run's calls reported.
    pub identities: Seen,
    /// What counts as a busy host. A mock run measures no model, so it is held to nothing.
    pub thresholds: HostContentionThresholds,
    /// What the graders and setup scripts of the run are run in.
    pub sandbox: Sandbox,
}

impl Stamp {
    pub(crate) fn host_before() -> HostContentionSample {
        sample_host_contention()
    }

    /// Stamp one finished task. `transport_error` is a request that never got an answer; `served`
    /// is who served each of its calls, `None` for a call that stated no valid identity.
    pub(crate) fn measure(
        &self,
        passed: bool,
        request_ids: Vec<String>,
        cost_usd: Option<f64>,
        transport_error: bool,
        served: &[Option<ServedIdentity>],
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
            trainable: self.trainable
                && !contention.invalidated
                && outcome != TaskOutcome::InfraError
                && identity::all_engine(served),
            host_contention: HostContention {
                invalidated: contention.invalidated,
                detail: contention.detail,
            },
            cost_usd,
            served_identity: self.identities.note(served),
            runtime_state: Vec::new(),
        }
    }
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
    /// The runtime state the engine named across the task's calls, as [`identity::union`] folds it.
    pub(crate) fn with_runtime_state(mut self, state: Vec<String>) -> Self {
        self.runtime_state = state;
        self
    }

    /// Counts toward a rate: the model answered and the host was quiet.
    pub fn scored(&self) -> bool {
        self.outcome != TaskOutcome::InfraError && !self.host_contention.invalidated
    }
}

/// Percent of `total` that `passed`, to two places; 0 when nothing was scored.
pub fn pass_rate(passed: usize, total: usize) -> f64 {
    if total > 0 {
        ((passed as f64 / total as f64) * 10_000.0).round() / 100.0
    } else {
        0.0
    }
}

/// The samples that reported one set of identities, and how they did.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IdentityGroup {
    /// The digests every sample of the group reported, sorted. Empty: the samples that carried
    /// none, the unidentified.
    pub identity: Vec<String>,
    /// Samples in the group, scored or not.
    pub count: usize,
    pub passed: usize,
    /// Samples in the group that count toward a rate.
    pub total: usize,
    pub pass_rate: f64,
}

/// Group `samples` by the set of identities they reported, unidentified first.
pub fn by_identity<'a>(samples: impl IntoIterator<Item = &'a Stamped>) -> Vec<IdentityGroup> {
    let mut groups: BTreeMap<Vec<String>, IdentityGroup> = BTreeMap::new();
    for s in samples {
        let mut identity = s.served_identity.clone();
        identity.sort();
        let g = groups.entry(identity.clone()).or_insert(IdentityGroup {
            identity,
            count: 0,
            passed: 0,
            total: 0,
            pass_rate: 0.0,
        });
        g.count += 1;
        g.total += usize::from(s.scored());
        g.passed += usize::from(s.scored() && s.outcome == TaskOutcome::Pass);
    }
    groups
        .into_values()
        .map(|g| IdentityGroup { pass_rate: pass_rate(g.passed, g.total), ..g })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn stamp() -> Stamp {
        Stamp {
            checkpoint_sha256: None,
            engine_build: None,
            trainable: false,
            pinned_model: None,
            identities: Seen::default(),
            thresholds: HostContentionThresholds::functional_mock(),
            sandbox: Sandbox::Absent,
        }
    }

    fn served(v: serde_json::Value) -> Option<ServedIdentity> {
        identity::parse(&json!({ "served_identity": v }))
    }

    fn engine() -> Option<ServedIdentity> {
        served(json!({"engine": {"checkpoint_sha256": "ab".repeat(32)}}))
    }

    fn vendor() -> Option<ServedIdentity> {
        served(json!({"provider": {"model": "gpt-4o-2024-08-06", "provider": "openai"}}))
    }

    #[test]
    fn a_contended_sample_is_not_scored_and_not_trainable() {
        let before = Stamp::host_before();
        let quiet = Stamp { trainable: true, ..stamp() }.measure(true, vec!["r".into()], None, false, &[engine()], &before);
        assert!(quiet.scored() && quiet.trainable);
        let busy = Stamp {
            trainable: true,
            thresholds: HostContentionThresholds { force_contention: true, ..HostContentionThresholds::functional_mock() },
            ..stamp()
        }
        .measure(true, vec!["r".into()], None, false, &[engine()], &before);
        assert!(busy.host_contention.invalidated);
        assert!(!busy.scored(), "a contended sample is left out of the rate");
        assert!(!busy.trainable, "and out of training");
    }

    #[test]
    fn a_sample_is_trainable_only_when_an_engine_served_every_call() {
        let before = Stamp::host_before();
        let run = Stamp { trainable: true, ..stamp() };
        let trainable = |served: &[Option<ServedIdentity>]| run.measure(true, vec!["r".into()], None, false, served, &before).trainable;
        assert!(trainable(&[engine(), engine()]));
        assert!(!trainable(&[engine(), vendor()]), "a vendor answered one call");
        assert!(!trainable(&[vendor()]), "an alias that a vendor answered");
        assert!(!trainable(&[engine(), None]), "a call that stated no identity");
        assert!(!trainable(&[]), "no call stated one");
    }

    #[test]
    fn a_sample_names_the_distinct_identities_of_its_calls_and_the_run_keeps_their_values() {
        let before = Stamp::host_before();
        let run = stamp();
        let both = run.measure(true, vec!["r1".into(), "r2".into()], None, false, &[engine(), vendor(), engine()], &before);
        let (e, v) = (engine().unwrap().digest(), vendor().unwrap().digest());
        assert_eq!(both.served_identity, vec![e.clone(), v.clone()], "first seen first, each once");
        let none = run.measure(true, vec!["r3".into()], None, false, &[None], &before);
        assert!(none.served_identity.is_empty());
        let table = run.identities.table();
        assert_eq!(table.len(), 2);
        assert_eq!(table[&e], engine().unwrap());
        assert_eq!(table[&v], vendor().unwrap());

        let row = serde_json::to_value(&both).unwrap();
        assert_eq!(row["served_identity"], json!([e, v]), "the key is exactly served_identity, next to camelCase siblings");
        assert!(row.get("requestIds").is_some());
        let row = serde_json::to_value(&none).unwrap();
        assert!(row.get("served_identity").is_none(), "empty is left out, never null");
    }

    #[test]
    fn samples_are_grouped_by_the_set_of_identities_they_reported() {
        let before = Stamp::host_before();
        let run = stamp();
        let (e, v) = (engine().unwrap().digest(), vendor().unwrap().digest());
        let sample = |passed: bool, ids: &[&str], served: &[Option<ServedIdentity>]| {
            run.measure(passed, ids.iter().map(|s| s.to_string()).collect(), None, false, served, &before)
        };
        let samples = vec![
            sample(true, &["a"], &[engine()]),
            sample(false, &["b"], &[engine()]),
            sample(true, &["c"], &[vendor(), engine()]),
            sample(true, &["d"], &[engine(), vendor()]),
            sample(true, &["e"], &[None]),
            sample(false, &[], &[]),
        ];
        let groups = by_identity(&samples);
        assert!(v < e, "the groups come out in the order of their digests");
        assert_eq!(
            groups,
            vec![
                IdentityGroup { identity: Vec::new(), count: 2, passed: 1, total: 1, pass_rate: 100.0 },
                IdentityGroup { identity: vec![v, e.clone()], count: 2, passed: 2, total: 2, pass_rate: 100.0 },
                IdentityGroup { identity: vec![e], count: 2, passed: 1, total: 2, pass_rate: 50.0 },
            ]
        );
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
            stamp().measure(passed, ids.iter().map(|s| s.to_string()).collect(), None, transport, &[], &before).outcome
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
