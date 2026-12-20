//! `hanzo eval run`: its own record as a `hanzo-run-receipt/v1`.
//!
//! The harness measured itself and nothing stands between it and the model: the receipt is its own
//! record, role `smoke`, unless the run was given a registered design (`--design <lock>`), which makes
//! it that design's report under the hypothesis the lock names. Against an engine it records the two
//! identity probes it took, at the start and at the end.

use std::collections::BTreeMap;

use serde_json::{json, Value};

use super::{micros, Reach, NOT_RECORDED};
use crate::embedded::minimal::eval::{EvalReceipt, EvalTaskResult, EvalTaskSpec, TaskOutcome};
use crate::learning::engine_identity::VerifiedEngine;
use crate::receipt::build::finish;
use crate::receipt::hash::{canon_sha256, list_sha256, sha256};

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
    // The engine's record binds a sample to one A-Chain request only when one call made it and the engine
    // said what it read and wrote. A call without an id still counts: the sample then names fewer ids
    // than calls, which the verifier refuses.
    let calls = s.request_ids.len().max(s.runs.len());
    let run = match s.runs.as_slice() {
        [r] if calls == 1 && s.request_ids.len() == 1 && !r.input_ids_sha256.is_empty() && !r.output_ids_sha256.is_empty() => Some(json!({"input_ids_sha256": r.input_ids_sha256, "output_ids_sha256": r.output_ids_sha256})),
        _ => None,
    };
    json!({
        "seq": seq, "arm": arm, "item_id": t.task_id, "item_input_sha256": d.input, "family": null, "norm_prompt_sha256": null,
        "split": "report", "repeat": 0, "outcome": outcome,
        "score_micros": match s.outcome { TaskOutcome::Pass => json!(1_000_000), TaskOutcome::Fail => json!(0), TaskOutcome::InfraError => Value::Null },
        "native_score_micros": null,
        "infra": if s.outcome == TaskOutcome::InfraError {
            { let why = t.error.as_deref().unwrap_or("the model never answered"); json!({"class": "transport", "detail_sha256": sha256(why.as_bytes()), "detail": why}) }
        } else { Value::Null },
        "limit_hit": null,
        "calls": {"n": calls, "request_ids": s.request_ids},
        "run": run,
        "completion_sha256": s.runs.last().map_or_else(|| none.clone(), |r| r.completion_sha256.clone()),
        "grader_out_sha256": sha256(t.verify_summary.as_bytes()),
        "tokens": {"in": t.input_tokens, "out": t.output_tokens, "cached": t.cached_tokens},
        "cost_usd_micros": s.cost_usd.map(micros),
        "duration_ms": t.duration_ms,
        "served_identity": s.checkpoint_sha256.clone().unwrap_or_else(|| none.clone()),
        "engine_build": s.engine_build.clone().unwrap_or_else(|| "unknown".to_string()),
        "host_contention": {"invalidated": s.host_contention.invalidated, "detail": s.host_contention.detail},
        "trainable": s.trainable,
        "prev_sha256": none, "sample_sha256": none,
    })
}

/// The registered design a run is given: `hanzo eval register`'s lock, held to what it says it is.
pub fn read_lock(path: &std::path::Path) -> Result<Value, String> {
    let lock: Value = serde_json::from_slice(&std::fs::read(path).map_err(|e| format!("reading {}: {e}", path.display()))?).map_err(|e| format!("{} is not JSON: {e}", path.display()))?;
    let (design, id) = (&lock["design"], lock["hypothesis_id"].as_str().unwrap_or_default());
    if lock["design_hash"].as_str() != Some(canon_sha256(design).as_str()) || id.is_empty() {
        return Err(format!("{} is not a lock `hanzo eval register` wrote: its design_hash is not its design's or it names no hypothesis", path.display()));
    }
    if design["role"] != "report" || design["repeats"] != 1 {
        return Err("hanzo eval run runs a report design once per item: the design is not role report with one repeat".to_string());
    }
    Ok(lock)
}

/// The receipt of an eval run: its arms are the profiles, its samples the tasks.
#[allow(clippy::too_many_arguments)]
pub fn from_eval(r: &EvalReceipt, tasks: &[EvalTaskSpec], builtin: bool, route: Reach, harness_sha256: &str, started_at: &str, probes: &[VerifiedEngine], lock: Option<&Value>) -> Result<Value, String> {
    let dig = digests(tasks);
    let first = r.profiles.first().ok_or("a run with no profile")?;
    let rows: Vec<(String, String)> = first.tasks.iter().map(|t| Ok((t.task_id.clone(), dig.get(&t.task_id).ok_or("a result names a task the suite lacks")?.input.clone()))).collect::<Result<_, &str>>()?;
    let graders: Vec<(String, String)> = first.tasks.iter().filter_map(|t| dig.get(&t.task_id).map(|d| (t.task_id.clone(), d.grader.clone()))).collect();
    let list = json!({"list_sha256": list_sha256(&rows), "n": rows.len()});
    let tokenizer = probes.first().map(|p| json!(p.tokenizer_sha256)).unwrap_or(Value::Null);
    let engine = json!({
        "verified": r.engine.verified, "url_class": route.name(), "model_id": r.model_id, "base_model_sha256": r.engine.checkpoint_sha256, "tokenizer_sha256": tokenizer,
        "engine_build": r.engine.engine_build,
        "probes": probes.iter().map(|p| json!({"model_id": p.model_id, "base_model_sha256": p.base_model_sha256, "tokenizer_sha256": p.tokenizer_sha256, "engine_build": p.build})).collect::<Vec<_>>(),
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
    // Where the benchmark is held is what the registered design says: this harness does not know the commit it was
    // built from, and nothing but a registry's own record could tell it the commit of a benchmark.
    let source = match lock {
        Some(l) => json!({"repo": l["design"]["benchmark"]["source"]["repo"], "commit": l["design"]["benchmark"]["source"]["commit"], "dirty": null, "upstream_commit": null}),
        None => json!({"repo": "github.com/hanzoai/gen", "commit": null, "dirty": null, "upstream_commit": null}),
    };
    let mut receipt = json!({
        "schema": crate::receipt::SCHEMA_ID, "run_id": r.run_id, "kind": "eval", "created_at": r.generated_at, "started_at": started_at,
        "claim": match lock {
            Some(l) => json!({"role": "report", "hypothesis_id": l["hypothesis_id"], "study_id": format!("eval-{}", r.suite), "design_hash": sha256(NOT_RECORDED), "design": l["design"]}),
            None => json!({"role": "smoke", "hypothesis_id": null, "study_id": format!("eval-{}", r.suite), "design_hash": sha256(NOT_RECORDED), "design": {
                "arms": arms_design, "items": {"report": list.clone()}, "repeats": 1, "contrasts": [], "power": null, "multiplicity": {"declared_m": 1},
                "compute_matched": false, "engine": {"model_id": r.model_id, "base_model_sha256": r.engine.checkpoint_sha256, "tokenizer_sha256": tokenizer},
            }}),
        },
        "benchmark": {
            "id": r.suite,
            "source": source,
            "dataset": {"name": r.suite, "revision": r.harness_version, "license": if builtin { "Apache-2.0" } else { "unknown" }, "sealed": r.sealed},
            "grader": {"id": "verify_command", "digest": list_sha256(&graders), "kind": "workspace", "pass_rule": "verifier exit code 0 and its expected stdout"},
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
    use crate::event::RunDigest;
    use crate::receipt::{verify, Inputs, State};
    use serde_json::json;

    fn result(request_ids: &[&str], runs: Vec<RunDigest>) -> crate::embedded::minimal::eval::EvalTaskResult {
        serde_json::from_value(json!({
            "taskId": "t1", "title": "t", "category": "c", "passed": true, "agentOk": true, "verifyExitCode": 0, "verifySummary": "ok", "toolCalls": 0, "turns": 1,
            "inputTokens": 1, "outputTokens": 1, "cachedTokens": 0, "durationMs": 1, "policyViolationsBlocked": 0, "verifiedMinimal": true,
            "outcome": "pass", "requestIds": request_ids, "checkpointSha256": null, "engineBuild": null, "hostContention": {"invalidated": false, "detail": ""}, "trainable": false, "costUsd": null,
            "runs": runs,
        }))
        .expect("a task result")
    }

    fn digest(k: &str) -> RunDigest {
        RunDigest { input_ids_sha256: crate::receipt::hash::sha256(format!("p{k}").as_bytes()), output_ids_sha256: crate::receipt::hash::sha256(format!("o{k}").as_bytes()), completion_sha256: crate::receipt::hash::sha256(format!("c{k}").as_bytes()) }
    }

    #[test]
    fn a_sample_holds_the_engine_run_only_when_one_call_made_it() {
        let d = super::Digests { input: "1".repeat(64), grader: "2".repeat(64) };
        let one = super::sample(0, "minimal", &result(&["req-1"], vec![digest("1")]), &d);
        assert_eq!(one["run"], json!({"input_ids_sha256": digest("1").input_ids_sha256, "output_ids_sha256": digest("1").output_ids_sha256}));
        assert_eq!(one["completion_sha256"], digest("1").completion_sha256);
        let two = super::sample(0, "minimal", &result(&["req-1", "req-2"], vec![digest("1"), digest("2")]), &d);
        assert!(two["run"].is_null(), "several calls cannot be bound to one A-Chain request");
        assert_eq!(two["completion_sha256"], digest("2").completion_sha256, "the last call's text is the answer");
        let none = super::sample(0, "minimal", &result(&["req-1"], vec![]), &d);
        assert!(none["run"].is_null());
        assert_eq!(none["completion_sha256"], crate::receipt::hash::sha256(super::NOT_RECORDED));
        let said_nothing = RunDigest { input_ids_sha256: String::new(), output_ids_sha256: String::new(), completion_sha256: digest("3").completion_sha256 };
        assert!(super::sample(0, "minimal", &result(&["req-1"], vec![said_nothing.clone()]), &d)["run"].is_null(), "an engine that gave no digests binds nothing");
        let idless = super::sample(0, "minimal", &result(&["req-1"], vec![digest("1"), said_nothing]), &d);
        assert_eq!(idless["calls"]["n"], 2, "a call with no id is still a call");
        assert!(idless["run"].is_null());
    }

    /// The build is not evidence: a receipt names no commit its harness was built from, which a PATH `git` or a
    /// `GIT_DIR` would have chosen for it, and no build script runs to find one.
    #[test]
    fn a_receipt_names_no_build_and_no_build_script_runs() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (_, receipt) = rt.block_on(run_eval_record(EvalRunConfig { suite: "quick".to_string(), mock: true, ..Default::default() })).unwrap();
        assert!(receipt["harness"]["source_commit"].is_null() && receipt["harness"]["source_dirty"].is_null(), "{}", receipt["harness"]);
        assert!(receipt["benchmark"]["source"]["commit"].is_null() && receipt["benchmark"]["source"]["dirty"].is_null(), "{}", receipt["benchmark"]["source"]);
        assert_eq!(receipt["benchmark"]["grader"]["kind"], "workspace", "the verdict is a function of the workspace, not of the completion");
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        assert!(!root.join("build.rs").exists(), "a build script that runs git on the PATH");
        let needle = concat!("HANZO_GEN", "_COMMIT");
        let mut stack = vec![root.join("src")];
        while let Some(dir) = stack.pop() {
            for e in std::fs::read_dir(&dir).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().is_some_and(|x| x == "rs") {
                    assert!(!std::fs::read_to_string(&p).unwrap().contains(needle), "{} reads a commit the build script chose", p.display());
                }
            }
        }
    }

    #[test]
    fn a_mock_run_is_a_schema_valid_smoke_receipt() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (_, receipt) = rt.block_on(run_eval_record(EvalRunConfig { suite: "quick".to_string(), mock: true, ..Default::default() })).unwrap();
        assert_eq!(receipt["claim"]["role"], "smoke");
        assert_eq!(receipt["engine"]["url_class"], "mock");
        let (checks, verdict) = verify(&receipt, &Inputs { ledger: None, chain: None, regrade: None });
        assert_eq!(checks[0].state, State::Pass, "the schema and every hash: {:?}", checks[0]);
        assert_eq!(checks[1].state, State::Fail, "a mock answered: {:?}", checks[1]);
        assert_eq!(verdict.verdict, "INVALID", "a self-measured mock run is never verified: {verdict:?}");
    }
}
