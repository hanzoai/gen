//! Suite manifests, grading, sealed receipts, sample provenance and the receipt schema.

use serde_json::{json, Value};

use super::{check, fixture, schema};
use crate::embedded::minimal::confined::Sandbox;
use crate::embedded::minimal::eval::provenance::{check_contention_rate, Stamp};
use crate::embedded::minimal::identity;
use crate::embedded::minimal::eval::sealed;
use crate::embedded::minimal::eval::workspace::grade;
use crate::learning::eval_receipt_v2::HostContentionThresholds;
use crate::embedded::minimal::eval::suites::parse_suite;
use crate::embedded::minimal::eval::{
    check_infra_rate, load_suite, run_eval, EvalRunConfig, EvalTaskResult, EvalTaskSpec,
};

#[test]
fn manifests_match_the_fixture() {
    for c in fixture("eval")["manifest"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        match (parse_suite(c["raw"].as_str().unwrap(), "fixture"), c["tasks"].as_array()) {
            (Err(_), None) => {}
            (Ok(got), Some(want)) => {
                assert_eq!(got.len(), want.len(), "{name}");
                for (g, w) in got.iter().zip(want) {
                    assert_eq!(g.id, w["id"].as_str().unwrap(), "{name}");
                    assert_eq!(g.max_steps.map(u64::from), w["maxSteps"].as_u64(), "{name}");
                    assert_eq!(g.timeout_secs, w["timeoutSecs"].as_u64().unwrap(), "{name}");
                    assert_eq!(g.sealed, w["sealed"].as_bool().unwrap(), "{name}");
                    assert_eq!(g.expected_stdout.as_deref(), w["expectedStdout"].as_str(), "{name}");
                    let files: Vec<&str> = w["verifierFiles"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
                    assert_eq!(g.verifier_files, files, "{name}");
                }
            }
            (got, want) => panic!("{name}: {:?} vs {want:?}", got.map(|t| t.len())),
        }
    }
}

#[test]
fn grading_matches_the_fixture() {
    for c in fixture("eval")["grade"].as_array().unwrap() {
        let (passed, summary) = grade(c["code"].as_i64().unwrap() as i32, c["stdout"].as_str().unwrap(), c["stderr"].as_str().unwrap(), c["expected_stdout"].as_str(), c["marker"].as_str().unwrap_or(""));
        assert_eq!(passed, c["passed"].as_bool().unwrap(), "{c}");
        assert_eq!(summary, c["summary"].as_str().unwrap(), "{c}");
    }
}

#[test]
fn built_in_suites_match_the_fixture() {
    let fx = &fixture("eval")["builtin"];
    for (name, ids) in fx["suites"].as_object().unwrap() {
        let (_, tasks) = load_suite(name).unwrap();
        let got: Vec<&str> = tasks.iter().map(|t| t.id.as_str()).collect();
        let want: Vec<&str> = ids.as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
        assert_eq!(got, want, "{name}");
        assert!(tasks.iter().all(|t| t.max_steps.map(u64::from) == fx["max_steps"].as_u64()), "{name}");
    }
}

fn spec_of(task: &Value) -> EvalTaskSpec {
    serde_json::from_value(task.clone()).unwrap()
}

#[test]
fn sealed_rows_match_the_fixture() {
    for c in fixture("receipt")["conceal"].as_array().unwrap() {
        let result: EvalTaskResult = serde_json::from_value(c["result"].clone()).unwrap();
        let got = serde_json::to_value(sealed::conceal(&spec_of(&c["task"]), result)).unwrap();
        assert_eq!(got, c["expect"], "{c}");
    }
}

#[test]
fn trainable_matches_the_fixture() {
    for c in fixture("receipt")["trainable"].as_array().unwrap() {
        let tasks: Vec<EvalTaskSpec> = c["sealed_flags"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(i, s)| spec_of(&json!({ "id": format!("t{i}"), "title": "", "category": "", "prompt": "", "verifyCommand": "true", "sealed": s })))
            .collect();
        let got = sealed::trainable(c["live"].as_bool().unwrap(), c["builtin"].as_bool().unwrap(), c["confined"].as_bool().unwrap(), &tasks);
        assert_eq!(got, c["trainable"].as_bool().unwrap(), "{c}");
        assert_eq!(sealed::any(&tasks), c["sealed"].as_bool().unwrap(), "{c}");
    }
}

#[test]
fn outcomes_and_infra_rates_match_the_fixture() {
    let before = Stamp::host_before();
    let stamp = Stamp {
        checkpoint_sha256: None,
        engine_build: None,
        trainable: false,
        pinned_model: None,
        identities: Default::default(),
        thresholds: HostContentionThresholds::functional_mock(),
        sandbox: Sandbox::Absent,
    };
    for c in fixture("receipt")["outcome"].as_array().unwrap() {
        let ids: Vec<String> = c["request_ids"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
        let got = stamp.measure(c["passed"].as_bool().unwrap(), ids, None, c["transport_error"].as_bool().unwrap(), &[], &before);
        assert_eq!(serde_json::to_value(got.outcome).unwrap(), c["outcome"], "{c}");
    }
    for c in fixture("receipt")["infra_rate"].as_array().unwrap() {
        let r = check_infra_rate(c["infra"].as_u64().unwrap() as usize, c["total"].as_u64().unwrap() as usize);
        assert_eq!(r.is_ok(), c["ok"].as_bool().unwrap(), "{c}");
    }
    for c in fixture("receipt")["contention_rate"].as_array().unwrap() {
        let r = check_contention_rate(c["contended"].as_u64().unwrap() as usize, c["total"].as_u64().unwrap() as usize);
        assert_eq!(r.is_ok(), c["ok"].as_bool().unwrap(), "{c}");
    }
}

#[test]
fn a_contended_sample_is_not_scored_and_not_trainable_as_the_fixture_says() {
    for c in fixture("receipt")["sample"].as_array().unwrap() {
        let thresholds = HostContentionThresholds {
            force_contention: c["invalidated"].as_bool().unwrap(),
            ..HostContentionThresholds::functional_mock()
        };
        let stamp = Stamp {
            checkpoint_sha256: None,
            engine_build: None,
            trainable: c["run_trainable"].as_bool().unwrap(),
            pinned_model: None,
            identities: Default::default(),
            thresholds,
            sandbox: Sandbox::Absent,
        };
        let answered = c["outcome"] == "pass";
        let ids = if answered { vec!["r1".to_string()] } else { Vec::new() };
        let engine = identity::parse(&json!({ "served_identity": { "engine": { "checkpoint_sha256": "ab".repeat(32) } } }));
        let got = stamp.measure(answered, ids, None, !answered, &[engine], &Stamp::host_before());
        assert_eq!(got.scored(), c["scored"].as_bool().unwrap(), "{c}");
        assert_eq!(got.trainable, c["trainable"].as_bool().unwrap(), "{c}");
    }
}

#[test]
fn the_receipt_schema_accepts_and_refuses_what_the_fixture_says() {
    let sch = schema("eval-receipt");
    let fx = fixture("receipt");
    for inst in fx["schema"]["receipt_valid"].as_array().unwrap() {
        assert!(check(inst, &sch, "$").is_empty(), "{:?}", check(inst, &sch, "$"));
    }
    for c in fx["schema"]["receipt_invalid"].as_array().unwrap() {
        assert!(!check(&c["instance"], &sch, "$").is_empty(), "accepted: {}", c["why"]);
    }
}

#[test]
fn a_receipt_the_harness_writes_meets_the_schema() {
    let receipt = tokio::runtime::Runtime::new().unwrap().block_on(run_eval(EvalRunConfig {
        suite: "quick".into(),
        mock: true,
        ..Default::default()
    }))
    .unwrap();
    let json = serde_json::to_value(&receipt).unwrap();
    assert_eq!(check(&json, &schema("eval-receipt"), "$"), Vec::<String>::new());
    assert!(json.get("engine").is_none(), "a run records who served it, not a verified-engine state");
    assert_eq!(json["identities"], json!({}), "a mock states no identity");
    assert_eq!(json["trainable"], false, "a mock is never training data");
    let tasks = json["profiles"][0]["tasks"].as_array().unwrap();
    assert!(!tasks.is_empty());
    for t in tasks {
        assert_eq!(t["outcome"], "pass");
        assert!(!t["requestIds"].as_array().unwrap().is_empty(), "every scored sample names its model call");
        assert_eq!(t["trainable"], false);
        assert!(t.get("served_identity").is_none(), "a call that stated none records none");
    }
    assert_eq!(json["profiles"][0]["byIdentity"][0]["identity"], json!([]), "they are the unidentified");
}

#[test]
fn the_task_schema_accepts_every_fixture_manifest_entry() {
    let sch = schema("eval-task");
    for c in fixture("eval")["manifest"].as_array().unwrap() {
        if c["tasks"].is_null() {
            continue;
        }
        for t in parse_suite(c["raw"].as_str().unwrap(), "fixture").unwrap() {
            assert!(check(&serde_json::to_value(&t).unwrap(), &sch, "$").is_empty(), "{}", c["name"]);
        }
    }
}
