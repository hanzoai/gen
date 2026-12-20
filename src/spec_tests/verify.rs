//! `spec/fixtures/verify.json`: golden runs and one mutation per rule, each with the verdict and the
//! failing and unknown checks the verifier must answer. The Python mirror runs the same file.

use serde_json::{json, Value};

use super::verify_cases::{fixture, run};
use super::verify_world::World;
use crate::receipt::{ChainSnapshot, Snapshot};

fn matches(v: &Value, at: &Value) -> bool {
    at.as_object().is_none_or(|o| o.iter().all(|(ptr, want)| v.pointer(ptr) == Some(want)))
}

fn set_at(v: &mut Value, ptr: &str, value: Value) {
    let (parent, last) = ptr.rsplit_once('/').unwrap_or(("", ptr));
    let target = if parent.is_empty() { Some(v) } else { v.pointer_mut(parent) };
    match target {
        Some(Value::Object(m)) => {
            m.insert(last.to_string(), value);
        }
        Some(Value::Array(a)) => {
            if let Some(slot) = last.parse::<usize>().ok().and_then(|i| a.get_mut(i)) {
                *slot = value;
            }
        }
        _ => panic!("a patch names {ptr}, which is not in the run"),
    }
}

fn delete_at(v: &mut Value, ptr: &str) {
    let (parent, last) = ptr.rsplit_once('/').unwrap_or(("", ptr));
    match if parent.is_empty() { Some(v) } else { v.pointer_mut(parent) } {
        Some(Value::Object(m)) => {
            m.remove(last);
        }
        Some(Value::Array(a)) => {
            if let Some(i) = last.parse::<usize>().ok().filter(|i| *i < a.len()) {
                a.remove(i);
            }
        }
        _ => {}
    }
}

/// The records a patch on `on` addresses: the array itself, and the rest of the run.
fn apply(w: &mut World, patch: &Value) {
    let on = patch["on"].as_str().unwrap_or_default();
    let op = patch["op"].as_str().unwrap_or_default();
    let path = patch["path"].as_str().unwrap_or_default();
    let value = patch["value"].clone();
    match on {
        "samples" => {
            let rows: &mut Vec<Value> = w.receipt["samples"].as_array_mut().expect("samples");
            match op {
                "set" => rows.iter_mut().filter(|r| matches(r, &patch["where"])).for_each(|r| set_at(r, path, value.clone())),
                "delete" => rows.iter_mut().filter(|r| matches(r, &patch["where"])).for_each(|r| delete_at(r, path)),
                "remove" => rows.retain(|r| !matches(r, &patch["where"])),
                "copy" => {
                    let mut copy = rows.iter().find(|r| matches(r, &patch["where"])).expect("a record to copy").clone();
                    for (ptr, v) in patch["set"].as_object().expect("a set") {
                        set_at(&mut copy, ptr, v.clone());
                    }
                    rows.push(copy);
                }
                other => panic!("unknown op {other}"),
            }
        }
        "receipt" | "ledger" | "chain" => {
            let root = match on {
                "receipt" => &mut w.receipt,
                "ledger" => &mut w.ledger,
                _ => &mut w.chain,
            };
            match op {
                "set" => set_at(root, path, value),
                "delete" => delete_at(root, path),
                "append" => {
                    let copy = root.pointer(patch["from"].as_str().unwrap_or_default()).cloned().expect("a value to append");
                    if let Some(Value::Array(a)) = root.pointer_mut(path) {
                        a.push(copy);
                    }
                }
                other => panic!("unknown op {other}"),
            }
        }
        other => panic!("unknown target {other}"),
    }
}

fn world(base: &Value) -> World {
    World { receipt: base["receipt"].clone(), ledger: base["ledger"].clone(), chain: base["chain"].clone() }
}

fn ids(report: &Value, state: &str) -> Vec<u64> {
    report["checks"].as_array().into_iter().flatten().filter(|c| c["state"] == state).filter_map(|c| c["id"].as_u64()).collect()
}

fn answer(f: &Value, case: &Value) -> Value {
    let mut w = world(&f["bases"][case["base"].as_str().unwrap_or("l1")]);
    for p in case["patches"].as_array().into_iter().flatten() {
        apply(&mut w, p);
    }
    match case["reseal"].as_str() {
        Some("all") => super::verify_world::reseal(&mut w),
        Some("receipt") => w.receipt["chain"]["receipt_sha256"] = json!(crate::receipt::hash::receipt_hash(&w.receipt)),
        _ => {}
    }
    let ledger = (case["no_ledger"] != true).then(|| Snapshot(w.ledger.clone()));
    let chain = (case["no_chain"] != true && !w.chain.is_null()).then(|| ChainSnapshot(w.chain.clone()));
    let r = run(&w, ledger.as_ref(), chain.as_ref());
    json!({"verdict": r["verdict"], "fails": ids(&r, "fail"), "unknowns": ids(&r, "unknown")})
}

#[test]
fn every_case_gets_its_intended_answer() {
    let f = super::read(&super::root().join("fixtures").join("verify.json"));
    let cases = f["cases"].as_array().expect("cases");
    assert!(cases.len() >= 40, "{} cases", cases.len());
    let wrong: Vec<String> = cases.iter().filter(|case| answer(&f, case) != case["expect"]).map(|case| format!("{}: answered {}, intended {}", case["name"], answer(&f, case), case["expect"])).collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn the_committed_fixture_is_what_the_generator_writes() {
    let committed = super::read(&super::root().join("fixtures").join("verify.json"));
    assert!(committed == fixture(), "spec/fixtures/verify.json is stale: run `cargo test write_the_verify_fixture -- --ignored`");
}

#[test]
#[ignore = "writes spec/fixtures/verify.json"]
fn write_the_verify_fixture() {
    let mut text = serde_json::to_string(&fixture()).expect("fixture is JSON");
    text.push('\n');
    std::fs::write(super::root().join("fixtures").join("verify.json"), text).expect("write the fixture");
}
