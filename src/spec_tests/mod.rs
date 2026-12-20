//! Conformance to the language-neutral spec in `spec/`.
//!
//! `spec/schema/*.json` and `spec/fixtures/*.json` are the contract between this
//! crate (authoritative) and the Python mirror in hanzoai/python-sdk
//! (`pkg/hanzo-gen`), which runs the same files through its own code. A change to
//! behaviour changes a fixture; a change to a fixture moves `spec/DIGEST`, and the
//! Python copy refuses to pass until it is synced and its pin moved.
//!
//! These tests live in the crate, not in `tests/`, because they reach crate-private
//! items (the retry judge, the budget, the sealed-receipt rules).

use std::path::{Path, PathBuf};

use serde_json::Value;
use sha2::{Digest, Sha256};

mod autopilot;
mod budget;
mod eval;
mod rsi;
mod stats;
mod verify;
mod verify_cases;
mod verify_world;

pub(super) fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("spec")
}

pub(super) fn read(path: &Path) -> Value {
    let raw = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
    serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parsing {}: {e}", path.display()))
}

pub(super) fn fixture(name: &str) -> Value {
    read(&root().join("fixtures").join(format!("{name}.json")))
}

pub(super) fn schema(name: &str) -> Value {
    read(&root().join("schema").join(format!("{name}.json")))
}

pub(super) fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9
}

/// `Some(x)` for a JSON number, `None` for null.
pub(super) fn num(v: &Value) -> Option<f64> {
    v.as_f64()
}

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let p = entry.unwrap().path();
        if p.is_dir() {
            files(&p, out);
        } else {
            out.push(p);
        }
    }
}

/// SHA-256 over `"<sha256>  <path>\n"` for every file under `spec/` but `DIGEST`, sorted by path.
pub(super) fn digest() -> String {
    let base = root();
    let mut all = Vec::new();
    files(&base, &mut all);
    let mut rows: Vec<(String, String)> = all
        .into_iter()
        .filter(|p| p.file_name().is_some_and(|n| n != "DIGEST"))
        .map(|p| {
            let rel = p.strip_prefix(&base).unwrap().to_string_lossy().replace('\\', "/");
            (rel, crate::wsp::math::hex_encode(&Sha256::digest(std::fs::read(&p).unwrap())))
        })
        .collect();
    rows.sort();
    let manifest: String = rows.iter().map(|(rel, sha)| format!("{sha}  {rel}\n")).collect();
    crate::wsp::math::hex_encode(&Sha256::digest(manifest.as_bytes()))
}

/// The violations of `instance` against `sch`: the validator of `receipt::schema`, which the Python
/// mirror implements as `hanzo_gen.spec.check`.
pub(super) fn check(instance: &Value, sch: &Value, at: &str) -> Vec<String> {
    crate::receipt::schema::check(instance, sch, at)
}

#[test]
fn the_spec_digest_is_current() {
    let recorded = std::fs::read_to_string(root().join("DIGEST")).expect("spec/DIGEST");
    assert_eq!(
        recorded.trim(),
        digest(),
        "spec/ changed: write the new digest to spec/DIGEST, then sync spec/ into python-sdk (pkg/hanzo-gen) and move its pin"
    );
}

#[test]
fn the_validator_applies_conditionals() {
    let sch = serde_json::json!({
        "type": "object",
        "required": ["a"],
        "allOf": [{ "if": { "required": ["b"] }, "else": { "properties": { "a": { "minimum": 2 } } } }],
        "properties": { "a": { "type": "integer" }, "b": { "type": ["string", "null"] } }
    });
    assert!(check(&serde_json::json!({ "a": 1, "b": null }), &sch, "$").is_empty());
    assert!(check(&serde_json::json!({ "a": 1 }), &sch, "$").iter().any(|m| m.contains("below")));
    assert!(check(&serde_json::json!({ "a": 2 }), &sch, "$").is_empty());
    assert!(!check(&serde_json::json!({ "a": true }), &sch, "$").is_empty());
    assert!(!check(&serde_json::json!({}), &sch, "$").is_empty());
}

#[test]
fn the_validator_applies_pattern_and_not() {
    let sch = serde_json::json!({ "type": ["string", "null"], "pattern": "^[0-9a-f]{4}$", "not": { "const": "0000" } });
    assert!(check(&serde_json::json!("ab12"), &sch, "$").is_empty());
    assert!(check(&serde_json::json!(null), &sch, "$").is_empty());
    for bad in ["AB12", "ab1", "ab123", "zz12", "0000", ""] {
        assert!(!check(&serde_json::json!(bad), &sch, "$").is_empty(), "{bad}");
    }
}
