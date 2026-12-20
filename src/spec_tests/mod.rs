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

fn is(value: &Value, kind: &str) -> bool {
    match kind {
        "object" => value.is_object(),
        "array" => value.is_array(),
        "string" => value.is_string(),
        "boolean" => value.is_boolean(),
        "integer" => value.is_i64() || value.is_u64() || value.as_f64().is_some_and(|f| f.fract() == 0.0),
        "number" => value.is_number(),
        "null" => value.is_null(),
        other => panic!("unsupported schema type `{other}`"),
    }
}

/// Whether `s` is exactly `n` characters from the class of `^[<class>]{<n>}$` (`a-b` ranges and single characters).
fn pattern_matches(pattern: &str, s: &str) -> bool {
    let (class, count) = pattern
        .strip_prefix("^[")
        .and_then(|p| p.strip_suffix("}$"))
        .and_then(|p| p.split_once("]{"))
        .unwrap_or_else(|| panic!("unsupported schema pattern `{pattern}`"));
    let count: usize = count.parse().unwrap_or_else(|_| panic!("unsupported schema pattern `{pattern}`"));
    let class: Vec<char> = class.chars().collect();
    let (mut ranges, mut i) = (Vec::new(), 0);
    while i < class.len() {
        if i + 2 < class.len() && class[i + 1] == '-' {
            ranges.push((class[i], class[i + 2]));
            i += 3;
        } else {
            ranges.push((class[i], class[i]));
            i += 1;
        }
    }
    s.chars().count() == count && s.chars().all(|c| ranges.iter().any(|&(lo, hi)| lo <= c && c <= hi))
}

/// The violations of `instance` against the subset of JSON Schema the spec uses:
/// `type`, `const`, `enum`, `required`, `properties`, `additionalProperties: false`,
/// `items`, `minimum`, `exclusiveMinimum`, `minLength`, `maxLength`, `minItems`, `pattern`, `not`, `allOf` and `if`/`then`/`else`.
/// `pattern` is the one form `^[<class>]{<n>}$`; any other is a spec error, not a silent pass.
/// The Python mirror implements the same subset (`hanzo_gen.spec.check`).
pub(super) fn check(instance: &Value, sch: &Value, at: &str) -> Vec<String> {
    let mut bad = Vec::new();
    if let Some(t) = sch.get("type") {
        let kinds: Vec<&str> = match t {
            Value::Array(a) => a.iter().filter_map(Value::as_str).collect(),
            Value::String(s) => vec![s.as_str()],
            _ => Vec::new(),
        };
        if !kinds.iter().any(|k| is(instance, k)) {
            return vec![format!("{at}: expected {t}")];
        }
    }
    if let Some(c) = sch.get("const") {
        if instance != c {
            bad.push(format!("{at}: expected {c}"));
        }
    }
    if let Some(Value::Array(e)) = sch.get("enum") {
        if !e.contains(instance) {
            bad.push(format!("{at}: not one of {e:?}"));
        }
    }
    if let (Some(n), Some(min)) = (instance.as_f64(), sch.get("minimum").and_then(Value::as_f64)) {
        if !instance.is_boolean() && n < min {
            bad.push(format!("{at}: below {min}"));
        }
    }
    if let (Some(n), Some(min)) = (instance.as_f64(), sch.get("exclusiveMinimum").and_then(Value::as_f64)) {
        if !instance.is_boolean() && n <= min {
            bad.push(format!("{at}: not above {min}"));
        }
    }
    if let Some(s) = instance.as_str() {
        let n = s.chars().count() as u64;
        if n < sch.get("minLength").and_then(Value::as_u64).unwrap_or(0) {
            bad.push(format!("{at}: too short"));
        }
        if n > sch.get("maxLength").and_then(Value::as_u64).unwrap_or(n) {
            bad.push(format!("{at}: too long"));
        }
        if let Some(p) = sch.get("pattern").and_then(Value::as_str) {
            if !pattern_matches(p, s) {
                bad.push(format!("{at}: does not match {p}"));
            }
        }
    }
    if let Some(obj) = instance.as_object() {
        let props = sch.get("properties").and_then(Value::as_object);
        for k in sch.get("required").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str) {
            if !obj.contains_key(k) {
                bad.push(format!("{at}.{k}: required"));
            }
        }
        if sch.get("additionalProperties") == Some(&Value::Bool(false)) {
            for k in obj.keys() {
                if !props.is_some_and(|p| p.contains_key(k)) {
                    bad.push(format!("{at}.{k}: not allowed"));
                }
            }
        }
        for (k, sub) in props.into_iter().flatten() {
            if let Some(v) = obj.get(k) {
                bad.extend(check(v, sub, &format!("{at}.{k}")));
            }
        }
    }
    if let Some(arr) = instance.as_array() {
        if (arr.len() as u64) < sch.get("minItems").and_then(Value::as_u64).unwrap_or(0) {
            bad.push(format!("{at}: too few items"));
        }
        if let Some(items) = sch.get("items") {
            for (i, item) in arr.iter().enumerate() {
                bad.extend(check(item, items, &format!("{at}[{i}]")));
            }
        }
    }
    if let Some(sub) = sch.get("not") {
        if check(instance, sub, at).is_empty() {
            bad.push(format!("{at}: matches what the schema forbids"));
        }
    }
    for sub in sch.get("allOf").and_then(Value::as_array).into_iter().flatten() {
        bad.extend(check(instance, sub, at));
    }
    if let Some(cond) = sch.get("if") {
        let branch = if check(instance, cond, at).is_empty() { "then" } else { "else" };
        if let Some(b) = sch.get(branch) {
            bad.extend(check(instance, b, at));
        }
    }
    bad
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
