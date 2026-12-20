//! The subset of JSON Schema the spec uses, run on the receipt, the design and the call log.
//!
//! `type`, `const`, `enum`, `required`, `properties`, `additionalProperties: false`, `items`,
//! `minimum`, `maximum`, `exclusiveMinimum`, `minLength`, `maxLength`, `minItems`, `pattern`, `not`,
//! `allOf`, `if`/`then`/`else` and `$ref` to `#/$defs/<name>`. `pattern` is the one form
//! `^[<class>]{<n>}$`; any other pattern, type or `$ref` is a spec error and is reported as a
//! violation, never passed. The Python mirror implements the same subset (`hanzo_gen.spec.check`).

use serde_json::Value;

fn is(value: &Value, kind: &str) -> Option<bool> {
    Some(match kind {
        "object" => value.is_object(),
        "array" => value.is_array(),
        "string" => value.is_string(),
        "boolean" => value.is_boolean(),
        "integer" => value.is_i64() || value.is_u64() || value.as_f64().is_some_and(|f| f.fract() == 0.0),
        "number" => value.is_number(),
        "null" => value.is_null(),
        _ => return None,
    })
}

/// Whether `s` is exactly `n` characters from the class of `^[<class>]{<n>}$` (`a-b` ranges and single characters).
fn pattern_matches(pattern: &str, s: &str) -> Option<bool> {
    let (class, count) = pattern.strip_prefix("^[")?.strip_suffix("}$")?.split_once("]{")?;
    let count: usize = count.parse().ok()?;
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
    Some(s.chars().count() == count && s.chars().all(|c| ranges.iter().any(|&(lo, hi)| lo <= c && c <= hi)))
}

/// The violations of `instance` against `schema`, each prefixed by where it is (`at`).
pub fn check(instance: &Value, schema: &Value, at: &str) -> Vec<String> {
    walk(schema, instance, schema, at)
}

fn walk(root: &Value, instance: &Value, sch: &Value, at: &str) -> Vec<String> {
    let mut bad = Vec::new();
    if let Some(r) = sch.get("$ref").and_then(Value::as_str) {
        return match r.strip_prefix("#/$defs/").and_then(|name| root.get("$defs")?.get(name)) {
            Some(target) => walk(root, instance, target, at),
            None => vec![format!("{at}: spec error, unknown $ref {r}")],
        };
    }
    if let Some(t) = sch.get("type") {
        let kinds: Vec<&str> = match t {
            Value::Array(a) => a.iter().filter_map(Value::as_str).collect(),
            Value::String(s) => vec![s.as_str()],
            _ => Vec::new(),
        };
        let mut hit = false;
        for k in &kinds {
            match is(instance, k) {
                Some(true) => hit = true,
                Some(false) => {}
                None => return vec![format!("{at}: spec error, unsupported type {k}")],
            }
        }
        if !hit {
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
    if let (Some(n), false) = (instance.as_f64(), instance.is_boolean()) {
        if sch.get("minimum").and_then(Value::as_f64).is_some_and(|min| n < min) {
            bad.push(format!("{at}: below the minimum"));
        }
        if sch.get("maximum").and_then(Value::as_f64).is_some_and(|max| n > max) {
            bad.push(format!("{at}: above the maximum"));
        }
        if sch.get("exclusiveMinimum").and_then(Value::as_f64).is_some_and(|min| n <= min) {
            bad.push(format!("{at}: not above the exclusive minimum"));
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
            match pattern_matches(p, s) {
                Some(true) => {}
                Some(false) => bad.push(format!("{at}: does not match {p}")),
                None => bad.push(format!("{at}: spec error, unsupported pattern {p}")),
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
                bad.extend(walk(root, v, sub, &format!("{at}.{k}")));
            }
        }
    }
    if let Some(arr) = instance.as_array() {
        if (arr.len() as u64) < sch.get("minItems").and_then(Value::as_u64).unwrap_or(0) {
            bad.push(format!("{at}: too few items"));
        }
        if let Some(items) = sch.get("items") {
            for (i, item) in arr.iter().enumerate() {
                bad.extend(walk(root, item, items, &format!("{at}[{i}]")));
            }
        }
    }
    if let Some(sub) = sch.get("not") {
        if walk(root, instance, sub, at).is_empty() {
            bad.push(format!("{at}: matches what the schema forbids"));
        }
    }
    for sub in sch.get("allOf").and_then(Value::as_array).into_iter().flatten() {
        bad.extend(walk(root, instance, sub, at));
    }
    if let Some(cond) = sch.get("if") {
        let branch = if walk(root, instance, cond, at).is_empty() { "then" } else { "else" };
        if let Some(b) = sch.get(branch) {
            bad.extend(walk(root, instance, b, at));
        }
    }
    bad
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_ref_resolves_and_an_unknown_one_is_a_violation_not_a_pass() {
        let s = json!({"$defs": {"n": {"type": "integer", "minimum": 1}}, "properties": {"a": {"$ref": "#/$defs/n"}, "b": {"$ref": "#/$defs/missing"}}});
        assert!(check(&json!({"a": 2}), &s, "$").is_empty());
        assert_eq!(check(&json!({"a": 0}), &s, "$"), vec!["$.a: below the minimum".to_string()]);
        assert!(check(&json!({"b": 1}), &s, "$")[0].contains("unknown $ref"));
    }

    #[test]
    fn a_type_or_pattern_the_subset_lacks_is_refused() {
        assert!(check(&json!(1), &json!({"type": "date"}), "$")[0].contains("unsupported type"));
        assert!(check(&json!("a"), &json!({"pattern": "^a+$"}), "$")[0].contains("unsupported pattern"));
    }
}
