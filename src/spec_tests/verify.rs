//! `spec/fixtures/verify.json`: golden runs and one mutation per rule, each with the verdict and the
//! failing and unknown checks the verifier must answer. The Python mirror runs the same file.

use serde_json::{json, Value};

use super::verify_cases::{fixture, run};
use super::verify_world::World;
use crate::receipt::{ChainSnapshot, Origin, RegradeSnapshot, Snapshot};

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
        "receipt" | "ledger" | "chain" | "regrade" => {
            let root = match on {
                "receipt" => &mut w.receipt,
                "ledger" => &mut w.ledger,
                "chain" => &mut w.chain,
                _ => &mut w.regrade,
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
    World { receipt: base["receipt"].clone(), ledger: base["ledger"].clone(), chain: base["chain"].clone(), regrade: base["regrade"].clone() }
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
    // What a served reader reads stands outside the run; a file the caller supplied does not.
    let origin = |name: &str| {
        if case["local"].as_array().is_some_and(|l| l.iter().any(|n| n == name)) {
            Origin::Local(format!("{name}.json"))
        } else {
            Origin::Network(format!("https://fixture.invalid/{name}"))
        }
    };
    let ledger = (case["no_ledger"] != true).then(|| Snapshot { data: w.ledger.clone(), origin: origin("ledger") });
    let chain = (case["no_chain"] != true && !w.chain.is_null()).then(|| ChainSnapshot { data: w.chain.clone(), origin: origin("chain") });
    let regrade = (case["no_regrade"] != true && !w.regrade.is_null()).then(|| RegradeSnapshot { data: w.regrade.clone(), origin: origin("regrade") });
    let r = run(&w, ledger.as_ref(), chain.as_ref(), regrade.as_ref());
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

/// The preimages of the hashes a planned request carries to the A-Chain: one rule, in `spec/`. The
/// engine layer (token ids to the digests `usage.run` carries) is the engine's, written out here so the
/// fixture is checked end to end; the chain layer is what the verifier derives.
#[test]
fn the_preimages_match_the_spec() {
    use sha2::{Digest, Sha256};
    let f = super::fixture("preimage");
    let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
    let raw = |d: &str| (0..d.len() / 2).map(|i| u8::from_str_radix(&d[2 * i..2 * i + 2], 16).expect("hex")).collect::<Vec<u8>>();
    for c in f["engine"]["ids"]["cases"].as_array().expect("cases") {
        let ids: Vec<u64> = c["ids"].as_array().expect("ids").iter().filter_map(Value::as_u64).collect();
        let mut hasher = Sha256::new();
        hasher.update(c["tag"].as_str().unwrap_or_default().as_bytes());
        for id in &ids {
            hasher.update(u32::try_from(*id).expect("a token id is a u32").to_le_bytes());
        }
        hasher.update((ids.len() as u64).to_le_bytes());
        assert_eq!(hex(&hasher.finalize()), c["sha256"].as_str().unwrap_or_default(), "{c}");
    }
    for c in f["engine"]["fold"]["cases"].as_array().expect("cases") {
        let parts: Vec<&str> = c["parts"].as_array().expect("parts").iter().filter_map(Value::as_str).collect();
        let folded = if let [one] = parts.as_slice() {
            (*one).to_string()
        } else {
            let mut hasher = Sha256::new();
            hasher.update(b"hanzo/run/fold/v1");
            hasher.update((parts.len() as u64).to_le_bytes());
            parts.iter().for_each(|p| hasher.update(raw(p)));
            hex(&hasher.finalize())
        };
        assert_eq!(folded, c["sha256"].as_str().unwrap_or_default(), "{c}");
    }
    for c in f["prompt_hash"]["cases"].as_array().expect("cases") {
        let s = |k: &str| c[k].as_str().unwrap_or_default();
        let got = crate::receipt::hash::prompt_hash(s("nonce"), s("input_ids_sha256"), s("item_sha256"), s("request_sha256"));
        assert_eq!(got.as_deref(), c["prompt_hash"].as_str(), "{c}");
    }
    for c in f["nonce"]["cases"].as_array().expect("cases") {
        let got = crate::receipt::hash::nonce_of(c["core_sha256"].as_str().unwrap_or_default(), c["arm"].as_str().unwrap_or_default(), c["item"].as_str().unwrap_or_default(), c["repeat"].as_u64().unwrap_or_default());
        assert_eq!(got.as_deref(), c["nonce"].as_str(), "{c}");
    }
    for c in f["canon"]["cases"].as_array().expect("cases") {
        let v: Value = serde_json::from_str(c["json"].as_str().unwrap_or_default()).expect("the text of a JSON number");
        assert_eq!(crate::receipt::hash::canon(&v), c["canon"].as_str().unwrap_or_default(), "{c}");
    }
    for c in f["request"]["cases"].as_array().expect("cases") {
        let (item, request) = (crate::receipt::hash::item_sha256(&c["body"]), crate::receipt::hash::request_sha256(&c["body"]));
        assert_eq!((item.as_deref(), request.as_deref()), (c["item_sha256"].as_str(), c["request_sha256"].as_str()), "{c}");
    }
    for c in f["output_hash"]["cases"].as_array().expect("cases") {
        let got = crate::receipt::hash::output_hash(c["completion_sha256"].as_str().unwrap_or_default(), c["output_ids_sha256"].as_str().unwrap_or_default());
        assert_eq!(got.as_deref(), c["output_hash"].as_str(), "{c}");
    }
}

/// The audit's own run: 100 IFBench items on two arms through the gateway alias `zen7/api.hanzo.ai`,
/// no checkpoint identity, no request ids, outputs or prompts, 11 and 10 infra errors counted and not
/// shown, no registered design. `spec/fixtures/acceptance.json` holds it as hashes and pass flags, as
/// rebuilt from the two files the audit left; the verifier must refuse it.
#[test]
fn the_audits_ifbench_run_is_invalid() {
    let f = super::read(&super::root().join("fixtures").join("acceptance.json"));
    assert_eq!(f["source"]["results_sha256"], "8bfb6725f27f45bdbed3b7c87b69b5ad088ee8899091c74cab298ede6051a03f");
    assert_eq!(f["source"]["payload_sha256"], "9a03eadac14c89f8980ae39789d54ce37e273810f7bbaa55e6718b6cbaccd025");
    let (checks, v) = crate::receipt::verify(&f["receipt"], &crate::receipt::Inputs { ledger: None, chain: None, regrade: None });
    let r = crate::receipt::report(&checks, &v);
    assert_eq!(json!({"verdict": r["verdict"], "fails": ids(&r, "fail"), "unknowns": ids(&r, "unknown")}), f["expect"], "{}", r["reasons"]);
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
