//! Who served a model call, and what shaped the engine's run.
//!
//! A chat-completion response states who served it in one top-level value, `served_identity`:
//!
//! - `{"engine":{"checkpoint_sha256":"<64 hex>"}}`, with an optional `"adapter_sha256"` and an
//!   optional `"binary_sha256"`, or
//! - `{"provider":{"provider":"<name>","model":"<id>","fingerprint":"<opaque>"}}`, with no
//!   `fingerprint` when the provider gave none.
//!
//! A response with no `served_identity`, or an invalid one, records nothing for that call: an
//! identity is never inferred from `model`. The digest names the value: SHA-256 over its
//! canonical JSON, re-encoded from the parsed struct, never the response bytes.
//!
//! An engine also names, in `usage.run.runtime_state`, the state that shaped the run and that no
//! digest states (`"lsa"`, `"passes"`, ...); a response without it records nothing.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServedIdentity {
    Engine(Engine),
    Provider(Provider),
}

/// An engine serving a checkpoint, with the adapter on it when it is an adapter SKU and the
/// binary it runs as when it names one.
///
/// Fields are declared in bytewise key order: serde writes them in that order, so the
/// derived encoding is the canonical one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Engine {
    #[serde(default, deserialize_with = "hex_opt", skip_serializing_if = "Option::is_none")]
    pub adapter_sha256: Option<String>,
    #[serde(default, deserialize_with = "hex_opt", skip_serializing_if = "Option::is_none")]
    pub binary_sha256: Option<String>,
    #[serde(deserialize_with = "hex")]
    pub checkpoint_sha256: String,
}

/// A vendor's model, with the fingerprint the vendor gave it (opaque to us).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Provider {
    #[serde(default, deserialize_with = "text_opt", skip_serializing_if = "Option::is_none")]
    pub fingerprint: Option<String>,
    #[serde(deserialize_with = "text")]
    pub model: String,
    #[serde(deserialize_with = "text")]
    pub provider: String,
}

fn hex<'de, D: Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    let s = String::deserialize(d)?;
    if s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        Ok(s)
    } else {
        Err(D::Error::custom("expected 64 lowercase hex characters"))
    }
}

fn text<'de, D: Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    let s = String::deserialize(d)?;
    if s.is_empty() {
        Err(D::Error::custom("expected a non-empty string"))
    } else {
        Ok(s)
    }
}

fn hex_opt<'de, D: Deserializer<'de>>(d: D) -> Result<Option<String>, D::Error> {
    hex(d).map(Some)
}

fn text_opt<'de, D: Deserializer<'de>>(d: D) -> Result<Option<String>, D::Error> {
    text(d).map(Some)
}

impl ServedIdentity {
    /// Bare 64 lowercase hex: SHA-256 over the canonical JSON of this value (compact, keys
    /// sorted bytewise, UTF-8).
    pub fn digest(&self) -> String {
        let canonical = serde_json::to_vec(self).expect("a value of plain strings always encodes");
        Sha256::digest(canonical).iter().map(|b| format!("{b:02x}")).collect()
    }

    pub fn is_engine(&self) -> bool {
        matches!(self, Self::Engine(_))
    }
}

/// The identity a response states, or `None` when it states none or an invalid one.
pub fn parse(resp: &Value) -> Option<ServedIdentity> {
    serde_json::from_value(resp.get("served_identity")?.clone()).ok()
}

/// The runtime state one response names in `usage.run.runtime_state`, given the response's
/// `usage`: nothing unless it is an array of non-empty strings.
pub fn runtime_state(usage: Option<&Value>) -> Vec<String> {
    let Some(Value::Array(names)) = usage.and_then(|u| u.pointer("/run/runtime_state")) else {
        return Vec::new();
    };
    match names.iter().map(|n| n.as_str().filter(|s| !s.is_empty())).collect::<Option<Vec<_>>>() {
        Some(names) => names.into_iter().map(str::to_string).collect(),
        None => Vec::new(),
    }
}

/// Fold one call's runtime state into a task's: the sorted distinct union.
pub fn union(into: &mut Vec<String>, call: Vec<String>) {
    into.extend(call);
    into.sort();
    into.dedup();
}

/// The digests of the distinct identities among the calls of one task, first seen first.
pub fn digests(calls: &[Option<ServedIdentity>]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for digest in calls.iter().flatten().map(ServedIdentity::digest) {
        if !out.contains(&digest) {
            out.push(digest);
        }
    }
    out
}

/// Every call was served by an engine. A call that stated no identity, or a vendor's, is not one;
/// no calls at all is not either.
pub fn all_engine(calls: &[Option<ServedIdentity>]) -> bool {
    !calls.is_empty() && calls.iter().all(|c| c.as_ref().is_some_and(ServedIdentity::is_engine))
}

/// Every distinct identity a run has seen, by digest, so each digest in a sample can be read and
/// checked. One value for the whole run, shared by its tasks.
#[derive(Debug, Clone, Default)]
pub struct Seen(Arc<Mutex<BTreeMap<String, ServedIdentity>>>);

impl Seen {
    /// Record the identities of one task's calls and return their digests as [`digests`] does.
    pub fn note(&self, calls: &[Option<ServedIdentity>]) -> Vec<String> {
        let mut table = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        for call in calls.iter().flatten() {
            table.entry(call.digest()).or_insert_with(|| call.clone());
        }
        digests(calls)
    }

    pub fn table(&self) -> BTreeMap<String, ServedIdentity> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn ab() -> String {
        "ab".repeat(32)
    }

    fn cd() -> String {
        "cd".repeat(32)
    }

    fn ef() -> String {
        "ef".repeat(32)
    }

    fn of(served: Value) -> ServedIdentity {
        parse(&json!({ "served_identity": served })).expect("a valid identity")
    }

    #[test]
    fn the_digest_names_the_value_as_the_golden_vectors_say() {
        let cases = [
            (json!({"engine": {"checkpoint_sha256": ab()}}), "a12ba28c162361a2a99ae515c311f114a25d189edbe96cbe62b86e5eb013c6ce"),
            (
                json!({"engine": {"binary_sha256": ef(), "checkpoint_sha256": ab()}}),
                "7847310092c955d29983dd253b39364f20632c823cd0e5e4ba5f2eeb9533abb6",
            ),
            (
                json!({"engine": {"adapter_sha256": cd(), "binary_sha256": ef(), "checkpoint_sha256": ab()}}),
                "bc24b1ce245d45401eb8c4d167b665be23545dccc4cdb6b0e580c98960db3969",
            ),
            (
                json!({"engine": {"adapter_sha256": cd(), "checkpoint_sha256": ab()}}),
                "a0f57c06af7b1923fc4be0d74cf4415d84496091360347cb8f6d413e38086805",
            ),
            (
                json!({"provider": {"fingerprint": "fp_44709d6fcb", "model": "gpt-4o-2024-08-06", "provider": "openai"}}),
                "7b6c3bf2cd1fb179cfd53197a6a7712a2705ad94bcd3b7f61c04a6d9cba96452",
            ),
            (
                json!({"provider": {"model": "gpt-4o-2024-08-06", "provider": "openai"}}),
                "a121c675ede87ab010bdeba2c16df10656fcedb7d0090f9024da9a455d3f18fa",
            ),
        ];
        for (value, digest) in cases {
            assert_eq!(of(value.clone()).digest(), digest, "{value}");
        }
    }

    #[test]
    fn the_digest_is_of_the_parsed_value_not_of_how_the_response_wrote_it() {
        let reordered: Value = serde_json::from_str(&format!(
            r#"{{"served_identity": {{ "engine": {{ "checkpoint_sha256": "{}", "binary_sha256": "{}", "adapter_sha256": "{}" }} }}}}"#,
            ab(),
            ef(),
            cd()
        ))
        .unwrap();
        assert_eq!(parse(&reordered).unwrap().digest(), "bc24b1ce245d45401eb8c4d167b665be23545dccc4cdb6b0e580c98960db3969");
    }

    #[test]
    fn a_response_that_states_no_valid_identity_records_nothing() {
        let bad = [
            json!({}),
            json!({"model": "gpt-4o"}),
            json!({"served_identity": null}),
            json!({"served_identity": {}}),
            json!({"served_identity": "engine"}),
            json!({"served_identity": {"engine": {"checkpoint_sha256": ab(), "build": "1"}}}),
            json!({"served_identity": {"engine": {"checkpoint_sha256": ab()}, "provider": {"model": "m", "provider": "p"}}}),
            json!({"served_identity": {"vendor": {"model": "m", "provider": "p"}}}),
            json!({"served_identity": {"engine": {"checkpoint_sha256": "ab"}}}),
            json!({"served_identity": {"engine": {"checkpoint_sha256": "AB".repeat(32)}}}),
            json!({"served_identity": {"engine": {"checkpoint_sha256": "zz".repeat(32)}}}),
            json!({"served_identity": {"engine": {"checkpoint_sha256": ab(), "adapter_sha256": "cd"}}}),
            json!({"served_identity": {"engine": {"checkpoint_sha256": ab(), "adapter_sha256": null}}}),
            json!({"served_identity": {"engine": {"checkpoint_sha256": ab(), "binary_sha256": "ef"}}}),
            json!({"served_identity": {"engine": {"checkpoint_sha256": ab(), "binary_sha256": null}}}),
            json!({"served_identity": {"engine": {"binary_sha256": ef()}}}),
            json!({"served_identity": {"engine": {}}}),
            json!({"served_identity": {"provider": {"model": "", "provider": "openai"}}}),
            json!({"served_identity": {"provider": {"model": "m"}}}),
            json!({"served_identity": {"provider": {"model": "m", "provider": "p", "fingerprint": ""}}}),
            json!({"served_identity": {"provider": {"model": "m", "provider": "p", "fingerprint": null}}}),
            json!({"served_identity": {"provider": {"model": "m", "provider": "p", "region": "us"}}}),
        ];
        for resp in bad {
            assert_eq!(parse(&resp), None, "{resp}");
        }
    }

    #[test]
    fn an_identity_encodes_back_to_the_value_it_was_read_from() {
        for value in [
            json!({"engine": {"adapter_sha256": cd(), "binary_sha256": ef(), "checkpoint_sha256": ab()}}),
            json!({"provider": {"model": "m", "provider": "p"}}),
        ] {
            assert_eq!(serde_json::to_value(of(value.clone())).unwrap(), value);
        }
    }

    #[test]
    fn the_runtime_state_is_what_the_response_names_and_nothing_when_it_is_not_a_list_of_names() {
        let state = |usage: Value| runtime_state(Some(&usage));
        assert_eq!(state(json!({"run": {"runtime_state": ["lsa", "passes"]}})), ["lsa", "passes"]);
        assert!(state(json!({"run": {"runtime_state": []}})).is_empty());
        assert!(state(json!({"run": {}})).is_empty(), "a run that names none");
        assert!(state(json!({"prompt_tokens": 3})).is_empty(), "no usage.run records nothing");
        assert!(state(json!({"run": {"runtime_state": "lsa"}})).is_empty());
        assert!(state(json!({"run": {"runtime_state": ["lsa", 3]}})).is_empty());
        assert!(state(json!({"run": {"runtime_state": ["lsa", ""]}})).is_empty());
        assert!(runtime_state(None).is_empty(), "a response without usage");
    }

    #[test]
    fn a_task_holds_the_sorted_distinct_union_of_its_calls_runtime_state() {
        let mut task = Vec::new();
        union(&mut task, vec!["passes".into(), "lsa".into()]);
        union(&mut task, Vec::new());
        union(&mut task, vec!["latent_edit".into(), "lsa".into()]);
        assert_eq!(task, ["latent_edit", "lsa", "passes"]);
    }

    #[test]
    fn a_task_names_each_distinct_identity_once_in_the_order_first_seen() {
        let engine = of(json!({"engine": {"checkpoint_sha256": ab()}}));
        let vendor = of(json!({"provider": {"model": "m", "provider": "p"}}));
        let calls = vec![Some(vendor.clone()), None, Some(engine.clone()), Some(vendor.clone())];
        assert_eq!(digests(&calls), vec![vendor.digest(), engine.digest()]);
        assert!(digests(&[None, None]).is_empty());
        assert!(digests(&[]).is_empty());
    }

    #[test]
    fn only_a_task_every_call_of_which_an_engine_served_is_all_engine() {
        let engine = of(json!({"engine": {"checkpoint_sha256": ab()}}));
        let vendor = of(json!({"provider": {"model": "m", "provider": "p"}}));
        assert!(all_engine(&[Some(engine.clone()), Some(engine.clone())]));
        assert!(!all_engine(&[Some(engine.clone()), Some(vendor)]));
        assert!(!all_engine(&[Some(engine), None]));
        assert!(!all_engine(&[None]));
        assert!(!all_engine(&[]));
    }

    #[test]
    fn a_run_keeps_every_distinct_value_under_its_digest() {
        let seen = Seen::default();
        let engine = of(json!({"engine": {"checkpoint_sha256": ab()}}));
        let vendor = of(json!({"provider": {"model": "m", "provider": "p"}}));
        assert_eq!(seen.note(&[Some(engine.clone()), None]), vec![engine.digest()]);
        assert_eq!(seen.note(&[Some(engine.clone()), Some(vendor.clone())]), vec![engine.digest(), vendor.digest()]);
        assert_eq!(seen.note(&[None]), Vec::<String>::new());
        let table = seen.table();
        assert_eq!(table.len(), 2);
        assert_eq!(table[&engine.digest()], engine);
        assert_eq!(table[&vendor.digest()], vendor);
    }
}
