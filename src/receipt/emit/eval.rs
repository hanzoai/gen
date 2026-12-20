//! `hanzo eval run`: its own record as a `hanzo-run-receipt/v1`.
//!
//! The harness measured itself and nothing stands between it and the model: the receipt is its own
//! record, role `smoke`.

use std::collections::BTreeMap;

use serde_json::{json, Value};

use super::{micros, Reach, NOT_RECORDED};
use crate::receipt::build::finish;
use crate::receipt::hash::{canon_sha256, list_sha256, sha256};
use crate::embedded::minimal::eval::{EvalReceipt, EvalTaskResult, EvalTaskSpec, TaskOutcome};

/// The digests of one task: the input the model is given, and what grades it.
pub struct Digests {
    pub input: String,
    pub grader: String,
}

pub fn digests(tasks: &[EvalTaskSpec]) -> BTreeMap<String, Digests> {
    tasks
        .iter()
        .map(|t| {
            let input = canon_sha256(&json!({"prompt": t.prompt, "setup_files": t.setup_files, "setup_script": t.setup_script}));
            let grader = canon_sha256(&json!({"verify_command": t.verify_command, "expected_stdout": t.expected_stdout, "timeout_secs": t.timeout_secs, "verifier_files": t.verifier_files, "grader_files": t.grader_files}));
            (t.id.clone(), Digests { input, grader })
        })
        .collect()
}

fn sample(seq: usize, arm: &str, t: &EvalTaskResult, d: &Digests) -> Value {
    let s = &t.stamped;
    let outcome = match s.outcome {
        TaskOutcome::Pass => "pass",
        TaskOutcome::Fail => "fail",
        TaskOutcome::InfraError => "infra_error",
    };
    let none = sha256(NOT_RECORDED);
    json!({
        "seq": seq, "arm": arm, "item_id": t.task_id, "item_input_sha256": d.input, "family": null, "norm_prompt_sha256": null,
        "split": "report", "repeat": 0, "outcome": outcome,
        "score_micros": match s.outcome { TaskOutcome::Pass => json!(1_000_000), TaskOutcome::Fail => json!(0), TaskOutcome::InfraError => Value::Null },
        "native_score_micros": null,
        "infra": if s.outcome == TaskOutcome::InfraError {
            json!({"class": "transport", "detail_sha256": sha256(t.error.as_deref().unwrap_or("the model never answered").as_bytes()), "detail": null})
        } else { Value::Null },
        "limit_hit": null,
        "calls": {"n": s.request_ids.len(), "request_ids": s.request_ids},
        "completion_sha256": none,
        "grader_out_sha256": sha256(t.verify_summary.as_bytes()),
        "tokens": {"in": t.input_tokens, "out": t.output_tokens, "cached": t.cached_tokens},
        "cost_usd_micros": s.cost_usd.map(micros),
        "duration_ms": t.duration_ms,
        "checkpoint_sha256": s.checkpoint_sha256.clone().unwrap_or_else(|| none.clone()),
        "engine_build": s.engine_build.clone().unwrap_or_else(|| "unknown".to_string()),
        "host_contention": {"invalidated": s.host_contention.invalidated, "detail": s.host_contention.detail},
        "trainable": s.trainable,
        "prev_sha256": none, "sample_sha256": none,
    })
}

/// The receipt of an eval run: its arms are the profiles, its samples the tasks.
pub fn from_eval(r: &EvalReceipt, tasks: &[EvalTaskSpec], builtin: bool, route: Reach, harness_sha256: &str, started_at: &str) -> Result<Value, String> {
    let dig = digests(tasks);
    let first = r.profiles.first().ok_or("a run with no profile")?;
    let rows: Vec<(String, String)> = first.tasks.iter().map(|t| Ok((t.task_id.clone(), dig.get(&t.task_id).ok_or("a result names a task the suite lacks")?.input.clone()))).collect::<Result<_, &str>>()?;
    let graders: Vec<(String, String)> = first.tasks.iter().filter_map(|t| dig.get(&t.task_id).map(|d| (t.task_id.clone(), d.grader.clone()))).collect();
    let list = json!({"list_sha256": list_sha256(&rows), "n": rows.len()});
    let engine = json!({
        "verified": r.engine.verified, "url_class": route.name(), "model_id": r.model_id, "base_model_sha256": r.engine.checkpoint_sha256, "tokenizer_sha256": null,
        "engine_build": r.engine.engine_build, "probes": [],
    });
    let arm_config = |p: &crate::embedded::minimal::eval::EvalProfileResult| {
        json!({"profile": p.profile, "effective_tool_count": p.effective_tool_count, "tool_schema_bytes": p.tool_schema_bytes, "system_prompt_words": r.system_prompt_words, "output_limit": {"max_steps": r.limits.max_steps}})
    };
    let arms_design: Vec<Value> = r.profiles.iter().enumerate().map(|(i, p)| json!({"id": p.profile, "role": if i == 0 { "control" } else { "treatment" }, "config": arm_config(p), "treatment_paths": if i == 0 { json!([]) } else { json!(["/config/profile", "/config/effective_tool_count", "/config/tool_schema_bytes"]) }})).collect();
    let arms: Vec<Value> = r.profiles.iter().enumerate().map(|(i, p)| json!({
        "id": p.profile, "role": if i == 0 { "control" } else { "treatment" }, "treatment": if i == 0 { Value::Null } else { json!(p.profile) },
        "config": arm_config(p), "config_hash": sha256(NOT_RECORDED), "lineage": null, "infra_reported": p.infra_errors,
    })).collect();
    let mut samples = Vec::new();
    for p in &r.profiles {
        for t in &p.tasks {
            let d = dig.get(&t.task_id).ok_or("a result names a task the suite lacks")?;
            samples.push(sample(samples.len(), &p.profile, t, d));
        }
    }
    let lim = &r.limits;
    let mut receipt = json!({
        "schema": crate::receipt::SCHEMA_ID, "run_id": r.run_id, "kind": "eval", "created_at": r.generated_at, "started_at": started_at,
        "claim": {"role": "smoke", "hypothesis_id": null, "study_id": format!("eval-{}", r.suite), "design_hash": sha256(NOT_RECORDED), "design": {
            "arms": arms_design, "items": {"report": list.clone()}, "repeats": 1, "contrasts": [], "power": null, "multiplicity": {"declared_m": 0},
            "compute_matched": false, "engine": {"model_id": r.model_id, "base_model_sha256": r.engine.checkpoint_sha256, "tokenizer_sha256": null},
        }},
        "benchmark": {
            "id": r.suite,
            "source": {"repo": "github.com/hanzoai/gen", "commit": null, "dirty": null, "upstream_commit": null},
            "dataset": {"name": r.suite, "revision": r.harness_version, "license": if builtin { "Apache-2.0" } else { "unknown" }, "sealed": r.sealed},
            "grader": {"id": "verify_command", "digest": list_sha256(&graders), "kind": "program", "pass_rule": "verifier exit code 0 and its expected stdout"},
            "items": list.clone(),
            "split": {"seed": 0, "rule": "all", "report": list, "select": {"list_sha256": null, "n": 0}},
        },
        "engine": engine,
        "harness": {
            "name": "hanzo-gen", "version": r.harness_version, "binary_sha256": harness_sha256, "source_commit": null, "source_dirty": null,
            "agent": {"name": "hanzo-gen", "profile_mode": r.profile_mode, "system_prompt_words": r.system_prompt_words, "confined": r.confined},
        },
        "limits": {
            "max_steps": lim.max_steps, "max_wall_secs": null, "max_cost_usd_micros": null, "max_turn_tokens": null,
            "run_max_cost_usd_micros": lim.run_max_cost_usd.map(micros), "run_max_tokens": lim.run_max_tokens, "run_max_wall_secs": lim.run_max_wall_secs,
            "max_output_tokens": null, "harness_imposed": [],
        },
        "arms": arms,
        "samples": samples,
        "chain": {"genesis_sha256": sha256(NOT_RECORDED), "samples_head_sha256": sha256(NOT_RECORDED), "receipt_sha256": sha256(NOT_RECORDED)},
        "stats": null,
        "host": {"hostname_sha256": sha256(r.node_fingerprint.as_bytes()), "os": r.os, "arch": r.arch},
    });
    finish(&mut receipt)?;
    Ok(receipt)
}

#[cfg(test)]
mod tests {
    use crate::embedded::minimal::eval::{run_eval_record, EvalRunConfig};
    use crate::receipt::{verify, Inputs, State};

    #[test]
    fn a_mock_run_is_a_schema_valid_smoke_receipt() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (_, receipt) = rt.block_on(run_eval_record(EvalRunConfig { suite: "quick".to_string(), mock: true, ..Default::default() })).unwrap();
        assert_eq!(receipt["claim"]["role"], "smoke");
        assert_eq!(receipt["engine"]["url_class"], "mock");
        let (checks, verdict) = verify(&receipt, &Inputs { ledger: None, chain: None });
        assert_eq!(checks[0].state, State::Pass, "the schema and every hash: {:?}", checks[0]);
        assert_eq!(checks[1].state, State::Fail, "a mock answered: {:?}", checks[1]);
        assert_eq!(verdict.verdict, "INVALID", "a self-measured mock run is never verified: {verdict:?}");
    }
}
