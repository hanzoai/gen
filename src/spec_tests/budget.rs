//! Step budget, spend/wall/loop caps, retry judgement, SSE reassembly, request ids.

use serde_json::Value;

use super::fixture;
use crate::embedded::minimal::budget::{self, RepeatGuard, RunCaps};
use crate::embedded::minimal::protocol::request_id;
use crate::embedded::minimal::shell::{DEFAULT_MAX_STEPS, HARD_MAX_STEPS};
use crate::embedded::minimal::store::{
    embedded_failure, is_retryable_http_status, is_retryable_malformed_json_body, judge_response,
    reassemble_sse_chat_completion, HTTP_RETRY_BACKOFFS_MS,
};
use crate::embedded::minimal::MinimalPolicy;

fn u32_of(v: &Value) -> u32 {
    v.as_u64().unwrap() as u32
}

#[test]
fn step_budget_matches_the_fixture() {
    let fx = fixture("steps");
    assert_eq!(DEFAULT_MAX_STEPS, u32_of(&fx["default_max_steps"]));
    assert_eq!(HARD_MAX_STEPS, u32_of(&fx["hard_max_steps"]));
    for c in fx["effective"].as_array().unwrap() {
        assert_eq!(budget::effective(u32_of(&c["configured"])), u32_of(&c["effective"]), "{c}");
    }
    for c in fx["exceeded"].as_array().unwrap() {
        assert_eq!(budget::exceeded(u32_of(&c["step"]), u32_of(&c["ceiling"])), c["exceeded"].as_bool().unwrap(), "{c}");
    }
    for c in fx["warning"].as_array().unwrap() {
        assert_eq!(budget::warning(u32_of(&c["step"]), u32_of(&c["ceiling"])).as_deref(), c["warning"].as_str(), "{c}");
    }
    for c in fx["check"].as_array().unwrap() {
        assert_eq!(budget::check(u32_of(&c["value"]), "value").is_ok(), c["ok"].as_bool().unwrap(), "{c}");
    }
}

#[test]
fn a_default_policy_is_bounded_in_steps_spend_time_and_repetition() {
    let caps = &fixture("steps")["caps"];
    let p = MinimalPolicy::default();
    assert_eq!(p.max_steps, DEFAULT_MAX_STEPS);
    assert_eq!(p.max_cost_usd, caps["default_max_cost_usd"].as_f64());
    assert_eq!(p.max_wall_secs, caps["default_max_wall_secs"].as_u64());
    assert_eq!(p.max_repeat_failures, caps["default_max_repeat_failures"].as_u64().map(|n| n as u32));
    assert_eq!(p.max_tokens, caps["default_max_tokens"].as_u64());
}

#[test]
fn caps_match_the_fixture() {
    let caps = &fixture("steps")["caps"];
    for c in caps["cost"].as_array().unwrap() {
        assert_eq!(budget::cost_exceeded(c["spent"].as_f64(), c["cap"].as_f64()).as_deref(), c["message"].as_str(), "{c}");
    }
    for c in caps["wall"].as_array().unwrap() {
        assert_eq!(budget::wall_exceeded(c["elapsed_secs"].as_u64().unwrap(), c["cap_secs"].as_u64()).as_deref(), c["message"].as_str(), "{c}");
    }
    for c in caps["tokens"].as_array().unwrap() {
        assert_eq!(budget::tokens_exceeded(c["used"].as_u64().unwrap(), c["cap"].as_u64()).as_deref(), c["message"].as_str(), "{c}");
    }
    assert_eq!(budget::HARD_MAX_WALL_SECS, caps["hard_max_wall_secs"].as_u64().unwrap());
    for c in caps["check_wall"].as_array().unwrap() {
        assert_eq!(budget::check_wall(c["secs"].as_u64().unwrap(), "secs").is_ok(), c["ok"].as_bool().unwrap(), "{c}");
    }
    for c in caps["check_usd"].as_array().unwrap() {
        assert_eq!(budget::check_usd(c["usd"].as_f64().unwrap(), c["ceiling"].as_f64().unwrap(), "usd").is_ok(), c["ok"].as_bool().unwrap(), "{c}");
    }
    assert_eq!(budget::HARD_MAX_COST_USD, caps["hard_max_cost_usd"].as_f64().unwrap());
    assert_eq!(budget::HARD_MAX_TOKENS, caps["hard_max_tokens"].as_u64().unwrap());
    assert_eq!(budget::HARD_RUN_MAX_COST_USD, caps["hard_run_max_cost_usd"].as_f64().unwrap());
    assert_eq!(budget::HARD_RUN_MAX_TOKENS, caps["hard_run_max_tokens"].as_u64().unwrap());
    for c in caps["check_tokens"].as_array().unwrap() {
        assert_eq!(budget::check_tokens(c["tokens"].as_u64().unwrap(), c["ceiling"].as_u64().unwrap(), "tokens").is_ok(), c["ok"].as_bool().unwrap(), "{c}");
    }
    for c in caps["normalise"].as_array().unwrap() {
        assert_eq!(budget::normalise_command(c["command"].as_str().unwrap()), c["normalised"].as_str().unwrap(), "{c}");
    }
    let run = &caps["run"];
    let defaults = RunCaps::default();
    assert_eq!(defaults.max_cost_usd, run["default_max_cost_usd"].as_f64());
    assert_eq!(defaults.max_tokens, run["default_max_tokens"].as_u64());
    assert_eq!(defaults.max_wall_secs, run["default_max_wall_secs"].as_u64());
    for c in run["cases"].as_array().unwrap() {
        let caps = RunCaps {
            max_cost_usd: c["caps"]["max_cost_usd"].as_f64(),
            max_tokens: c["caps"]["max_tokens"].as_u64(),
            max_wall_secs: c["caps"]["max_wall_secs"].as_u64(),
        };
        let got = budget::run_exceeded(c["spent_usd"].as_f64().unwrap(), c["tokens"].as_u64().unwrap(), c["elapsed_secs"].as_u64().unwrap(), &caps);
        assert_eq!(got.as_deref(), c["message"].as_str(), "{}", c["name"]);
    }
    for c in caps["repeat"].as_array().unwrap() {
        let mut g = RepeatGuard::default();
        for s in c["sequence"].as_array().unwrap() {
            g.observe(s["command"].as_str().unwrap(), s["failed"].as_bool().unwrap());
        }
        assert_eq!(g.tripped(c["cap"].as_u64().map(|n| n as u32)).as_deref(), c["message"].as_str(), "{}", c["name"]);
    }
}

#[test]
fn retry_policy_matches_the_fixture() {
    let fx = fixture("retry");
    let backoffs: Vec<u64> = fx["backoffs_ms"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
    assert_eq!(HTTP_RETRY_BACKOFFS_MS.to_vec(), backoffs);
    for c in fx["status"].as_array().unwrap() {
        assert_eq!(is_retryable_http_status(c["code"].as_u64().unwrap() as u16), c["retryable"].as_bool().unwrap(), "{c}");
    }
    for c in fx["embedded_failure"].as_array().unwrap() {
        assert_eq!(embedded_failure(c["body"].as_str().unwrap()).map(u64::from), c["status"].as_u64(), "{c}");
    }
    for c in fx["malformed"].as_array().unwrap() {
        assert_eq!(is_retryable_malformed_json_body(c["code"].as_u64().unwrap() as u16, c["body"].as_str().unwrap()), c["malformed"].as_bool().unwrap(), "{c}");
    }
}

#[test]
fn the_retry_judge_matches_the_fixture() {
    for c in fixture("retry")["judge"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let headers: Vec<(String, String)> = c["headers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|h| (h[0].as_str().unwrap().to_string(), h[1].as_str().unwrap().to_string()))
            .collect();
        let judged = judge_response(c["status"].as_u64().unwrap() as u16, &headers, c["body"].as_str().unwrap());
        assert_eq!(judged.transient, c["transient"].as_bool().unwrap(), "{name}");
        match (&judged.reply, c["reply"].as_object()) {
            (Err(_), None) => {}
            (Ok((code, body)), Some(want)) => {
                assert_eq!(*code as u64, want["code"].as_u64().unwrap(), "{name}");
                match want.get("body_json") {
                    Some(json) => assert_eq!(&serde_json::from_str::<Value>(body).unwrap(), json, "{name}"),
                    None => assert_eq!(body, want["body"].as_str().unwrap(), "{name}"),
                }
            }
            (got, want) => panic!("{name}: reply {:?} vs fixture {want:?}", got.as_ref().map(|r| r.0)),
        }
    }
}

#[test]
fn sse_reassembly_matches_the_fixture() {
    for c in fixture("sse")["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        match (reassemble_sse_chat_completion(c["sse"].as_str().unwrap()), c["expect"].is_null()) {
            (Err(_), true) => {}
            (Ok(got), false) => assert_eq!(got, c["expect"], "{name}"),
            (got, _) => panic!("{name}: {got:?} vs {}", c["expect"]),
        }
    }
}

#[test]
fn request_ids_match_the_fixture() {
    for c in fixture("receipt")["request_id"].as_array().unwrap() {
        let headers: Vec<(String, String)> = c["headers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|h| (h[0].as_str().unwrap().to_string(), h[1].as_str().unwrap().to_string()))
            .collect();
        assert_eq!(request_id(&headers, &c["body"]).as_deref(), c["expect"].as_str(), "{c}");
    }
}
