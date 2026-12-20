//! `hanzo rsi run`: its record as a `hanzo-run-receipt/v1` of kind `rsi`.
//!
//! The arms are the ablation arms (`frozen_baseline` is the control), an item is `<track>/<id>`, and
//! every outcome is a sample, chosen-on and reported-on alike, each labelled with its split. A sample
//! carries the checkpoint the engine reported when it ran, never the one the run was configured with.

use std::collections::BTreeMap;

use serde_json::{json, Value};

use super::{micros, Reach, NOT_RECORDED};
use crate::learning::engine_identity::VerifiedEngine;
use crate::receipt::build::finish;
use crate::receipt::hash::{canon_sha256, list_sha256, sha256};
use crate::rsi::runner::{RsiRunConfig, RsiTask};
use crate::rsi::spec::{AblationArm, ItemOutcome, RECURSIVE_SI_SPEC_VERSION};
use crate::rsi::split::{normalise, Split};

fn id(o: &ItemOutcome) -> String {
    format!("{}/{}", o.track, o.item_id)
}

fn arm_config(arm: AblationArm, max_steps: Option<u32>) -> Value {
    json!({"arm": arm.as_str(), "modifies_weights": arm.modifies_weights(), "modifies_system_harness": arm.modifies_system_harness(), "output_limit": {"max_steps": max_steps}})
}

/// The receipt of an RSI run over `tasks` (the items) with `outcomes` (the samples).
pub fn from_rsi(cfg: &RsiRunConfig, tasks: &[RsiTask], outcomes: &[ItemOutcome], reach: Reach, probes: &[VerifiedEngine], started_at: &str, created_at: &str) -> Result<Value, String> {
    let by_item: BTreeMap<String, &RsiTask> = tasks.iter().map(|t| (format!("{}/{}", t.track, t.item_id), t)).collect();
    let task_of = |o: &ItemOutcome| by_item.get(&id(o)).copied().ok_or_else(|| format!("outcome for `{}` has no task", id(o)));
    let input = |t: &RsiTask| canon_sha256(&json!({"prompt": t.prompt, "setup_files": t.setup_files}));
    let grader = |t: &RsiTask| canon_sha256(&json!({"verify_command": t.verifier_cmd, "verifier_files": t.verifier_files, "grader_files": t.grader_files}));

    let rows = |side: Option<Split>| -> Vec<(String, String)> {
        by_item.iter().filter(|(_, t)| side.is_none_or(|s| t.split == s)).map(|(k, t)| (k.clone(), input(t))).collect()
    };
    let list = |side: Option<Split>| {
        let r = rows(side);
        json!({"list_sha256": list_sha256(&r), "n": r.len()})
    };
    let select = rows(Some(Split::Select));
    let select_list = if select.is_empty() { json!({"list_sha256": null, "n": 0}) } else { list(Some(Split::Select)) };
    let graders: Vec<(String, String)> = by_item.iter().map(|(k, t)| (k.clone(), grader(t))).collect();

    let engine_build = outcomes.iter().map(|o| o.engine_build.as_str()).find(|b| !b.is_empty()).map(str::to_string);
    let arms: Vec<Value> = cfg.arms.iter().map(|&a| {
        let control = a == AblationArm::FrozenBaseline;
        let infra = outcomes.iter().filter(|o| o.arm == a && o.split == Split::Report && o.infra()).count();
        json!({"id": a.as_str(), "role": if control { "control" } else { "treatment" }, "treatment": if control { Value::Null } else { json!(a.as_str()) },
            "config": arm_config(a, cfg.max_steps), "config_hash": sha256(NOT_RECORDED), "lineage": null, "infra_reported": infra})
    }).collect();
    let arms_design: Vec<Value> = cfg.arms.iter().map(|&a| {
        let control = a == AblationArm::FrozenBaseline;
        json!({"id": a.as_str(), "role": if control { "control" } else { "treatment" }, "config": arm_config(a, cfg.max_steps),
            "treatment_paths": if control { json!([]) } else { json!(["/config/arm", "/config/modifies_weights", "/config/modifies_system_harness"]) }})
    }).collect();

    let none = sha256(NOT_RECORDED);
    let mut samples = Vec::new();
    for o in outcomes {
        let t = task_of(o)?;
        let norm = sha256(normalise(&t.prompt).as_bytes());
        let infra = o.infra();
        samples.push(json!({
            "seq": samples.len(), "arm": o.arm.as_str(), "item_id": id(o), "item_input_sha256": input(t), "family": t.family, "norm_prompt_sha256": norm,
            "split": o.split.as_str(), "repeat": 0, "outcome": if infra { "infra_error" } else if o.passed { "pass" } else { "fail" },
            "score_micros": if infra { Value::Null } else if o.passed { json!(1_000_000) } else { json!(0) }, "native_score_micros": null,
            "infra": o.infra_error.as_ref().map(|e| json!({"class": "transport", "detail_sha256": sha256(e.as_bytes()), "detail": e})),
            "limit_hit": null,
            "calls": {"n": o.model_calls, "request_ids": o.request_ids},
            "run": null, "completion_sha256": none, "grader_out_sha256": none,
            "tokens": {"in": o.input_tokens, "out": o.output_tokens, "cached": o.cached_tokens},
            "cost_usd_micros": o.usd_cost_micros, "duration_ms": o.duration_ms,
            "checkpoint_sha256": o.checkpoint_sha256.clone().unwrap_or_else(|| none.clone()), "engine_build": if o.engine_build.is_empty() { "unknown" } else { o.engine_build.as_str() },
            "host_contention": {"invalidated": o.host_contention.invalidated, "detail": o.host_contention.detail},
            "trainable": o.trainable,
            "prev_sha256": none, "sample_sha256": none,
        }));
    }

    let built = super::built_from();
    let tokenizer = probes.first().map(|p| json!(p.tokenizer_sha256)).unwrap_or(Value::Null);
    let all = list(None);
    let report = list(Some(Split::Report));
    let mut receipt = json!({
        "schema": crate::receipt::SCHEMA_ID, "run_id": cfg.run_id, "kind": "rsi", "created_at": created_at, "started_at": started_at,
        "claim": {"role": "smoke", "hypothesis_id": null, "study_id": format!("rsi-{}", cfg.run_id), "design_hash": none, "design": {
            "arms": arms_design, "items": {"report": report.clone()}, "repeats": 1, "contrasts": [], "power": null, "multiplicity": {"declared_m": 1},
            "compute_matched": true, "engine": {"model_id": cfg.model_id, "base_model_sha256": cfg.checkpoint_sha256, "tokenizer_sha256": tokenizer},
        }},
        "benchmark": {
            "id": "recursive-si",
            "source": {"repo": "github.com/hanzoai/gen", "commit": built.0, "dirty": built.1, "upstream_commit": null},
            "dataset": {"name": "recursive-si", "revision": RECURSIVE_SI_SPEC_VERSION, "license": "unknown", "sealed": tasks.iter().any(|t| t.sealed)},
            "grader": {"id": "verifier_cmd", "digest": list_sha256(&graders), "kind": "program", "pass_rule": "verifier exit code 0"},
            "items": all,
            "split": {"seed": 0, "rule": "file", "report": report, "select": select_list},
        },
        "engine": {
            "verified": reach != Reach::Mock, "url_class": reach.name(), "model_id": cfg.model_id, "base_model_sha256": cfg.checkpoint_sha256, "tokenizer_sha256": tokenizer,
            "engine_build": engine_build,
            "probes": probes.iter().map(|p| json!({"model_id": p.model_id, "base_model_sha256": p.base_model_sha256, "tokenizer_sha256": p.tokenizer_sha256, "engine_build": p.build})).collect::<Vec<_>>(),
        },
        "harness": {
            "name": "hanzo-gen", "version": env!("CARGO_PKG_VERSION"), "binary_sha256": cfg.harness_sha256, "source_commit": built.0, "source_dirty": built.1,
            "agent": {"name": "hanzo-gen", "spec": RECURSIVE_SI_SPEC_VERSION, "sandbox": {"runtime": cfg.sandbox.runtime, "network_isolated": cfg.sandbox.network_isolated, "read_only_rootfs": cfg.sandbox.read_only_rootfs}},
        },
        "limits": {
            "max_steps": cfg.max_steps, "max_wall_secs": null, "max_cost_usd_micros": null, "max_turn_tokens": null,
            "run_max_cost_usd_micros": cfg.caps.max_cost_usd.map(micros), "run_max_tokens": cfg.caps.max_tokens, "run_max_wall_secs": cfg.caps.max_wall_secs,
            "max_output_tokens": null, "harness_imposed": [],
        },
        "arms": arms,
        "samples": samples,
        "chain": {"genesis_sha256": none, "samples_head_sha256": none, "receipt_sha256": none},
        "stats": null,
        "host": {"hostname_sha256": sha256(std::env::consts::OS.as_bytes()), "os": std::env::consts::OS, "arch": std::env::consts::ARCH},
    });
    finish(&mut receipt)?;
    Ok(receipt)
}
