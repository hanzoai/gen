//! The hashes and chains of a receipt, one way (spec 1.3).
//!
//! `canon` is canonical JSON (keys sorted, no whitespace), `H` is SHA-256. Every tag below is
//! followed by a NUL byte, and a 64-hex digest enters a hash as its 32 bytes. Hashed objects
//! hold no floats, so no language formats one differently.

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::contract::canonical_json;
use crate::wsp::math::hex_encode;

pub fn sha256(bytes: &[u8]) -> String {
    hex_encode(&Sha256::digest(bytes))
}

pub fn canon(v: &Value) -> String {
    canonical_json(v)
}

/// `H(canon(v))`.
pub fn canon_sha256(v: &Value) -> String {
    sha256(canon(v).as_bytes())
}

/// The 32 bytes of a 64-hex digest.
pub fn unhex(s: &str) -> Option<[u8; 32]> {
    if s.len() != 64 || !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(out)
}

/// `H(tag || 0x00 || parts...)`, where a part is bytes as given.
fn tagged(tag: &str, parts: &[&[u8]]) -> String {
    let mut h = Sha256::new();
    h.update(tag.as_bytes());
    h.update([0u8]);
    for p in parts {
        h.update(p);
    }
    hex_encode(&h.finalize())
}

/// The SHA-256 of the running executable: what a receipt names as the harness that produced it.
pub fn running_binary() -> Option<String> {
    std::fs::read(std::env::current_exe().ok()?).ok().map(|b| sha256(&b))
}

/// A copy of the object without `keys`.
pub fn without(v: &Value, keys: &[&str]) -> Value {
    match v {
        Value::Object(m) => Value::Object(m.iter().filter(|(k, _)| !keys.contains(&k.as_str())).map(|(k, x)| (k.clone(), x.clone())).collect::<Map<_, _>>()),
        other => other.clone(),
    }
}

/// `H("hanzo-sample-genesis-v1" 0 design_hash base_model_sha256 binary_sha256)`; None when a digest is
/// not 64 hex. A run that measured no checkpoint (`base_model_sha256` empty, a null in the receipt)
/// enters 32 zero bytes in its place.
pub fn genesis(design_hash: &str, base_model_sha256: &str, binary_sha256: &str) -> Option<String> {
    let base = if base_model_sha256.is_empty() { [0u8; 32] } else { unhex(base_model_sha256)? };
    Some(tagged("hanzo-sample-genesis-v1", &[&unhex(design_hash)?, &base, &unhex(binary_sha256)?]))
}

/// The hash of one sample in the chain: `H("hanzo-sample-v1" 0 prev canon(sample without prev_sha256, sample_sha256))`.
pub fn sample_link(prev: &str, sample: &Value) -> Option<String> {
    Some(tagged("hanzo-sample-v1", &[&unhex(prev)?, canon(&without(sample, &["prev_sha256", "sample_sha256"])).as_bytes()]))
}

/// `H("hanzo-receipt-v1" 0 canon(receipt without chain.receipt_sha256))`.
pub fn receipt_hash(receipt: &Value) -> String {
    let mut r = receipt.clone();
    if let Some(chain) = r.get_mut("chain").and_then(Value::as_object_mut) {
        chain.remove("receipt_sha256");
    }
    tagged("hanzo-receipt-v1", &[canon(&r).as_bytes()])
}

/// The A-Chain `PromptHash` of one request: `H("hanzo/attest/prompt/v1" 0 nonce ids item request)`, each digest
/// as its 32 bytes. `nonce` is the request's own (`nonce_of`, registered in the design and sent as
/// `X-Hanzo-Request-Nonce`); `ids` is the engine's digest of the token ids it read (`usage.run.input_ids_sha256`),
/// `item` the digest of the request's last message and `request` the digest of the rest of the request
/// (`item_sha256`, `request_sha256` of the body hanzod received and forwarded). The verifier derives `item` and
/// `request` from the registered item and arm, so a prompt that is not the registered item under the registered
/// arm hashes to another receipt. None when a digest is not 64 lowercase hex. The one rule is
/// `spec/fixtures/preimage.json`: engine, hanzod, harness and verifier all conform to it.
pub fn prompt_hash(nonce: &str, input_ids: &str, item: &str, request: &str) -> Option<String> {
    Some(tagged("hanzo/attest/prompt/v1", &[&unhex(nonce)?, &unhex(input_ids)?, &unhex(item)?, &unhex(request)?]))
}

/// The nonce of one planned request: `H("hanzo/attest/nonce/v1" 0 core canon([arm, item, repeat]))`, where
/// `core` is the design without its `requests`. A nonce belongs to one design and one request, so a chain
/// receipt made for one design backs no other.
pub fn nonce_of(core: &str, arm: &str, item: &str, repeat: u64) -> Option<String> {
    Some(tagged("hanzo/attest/nonce/v1", &[&unhex(core)?, canon(&serde_json::json!([arm, item, repeat])).as_bytes()]))
}

/// `H(canon(design without requests))`: what the nonces of a design's requests are derived from.
pub fn design_core_sha256(design: &Value) -> String {
    canon_sha256(&without(design, &["requests"]))
}

/// The item digest of a chat request body: the SHA-256 of the content of its last message, the string's UTF-8
/// bytes or, for a list of parts, their canonical JSON. A benchmark row's `input_sha256` is this digest of the
/// user message.
pub fn item_sha256(body: &Value) -> Option<String> {
    let content = &body["messages"].as_array()?.last()?["content"];
    Some(match content {
        Value::String(s) => sha256(s.as_bytes()),
        other => canon_sha256(other),
    })
}

/// The request digest of a chat request body: `H("hanzo/attest/request/v1" 0 canon(body))`, the body without
/// its last message and without `stream`, `stream_options` and `user`: the system prompt, the model, the tools
/// and every sampling field. An arm registers this digest of the request it sends.
pub fn request_sha256(body: &Value) -> Option<String> {
    let mut rest = without(body, &["stream", "stream_options", "user"]);
    rest["messages"].as_array_mut()?.pop()?;
    Some(tagged("hanzo/attest/request/v1", &[canon(&rest).as_bytes()]))
}

/// The A-Chain `CanonicalOutputHash` of one request: `H("hanzo/attest/output/v1" 0 completion_sha256
/// output_ids_sha256)`: the sha256 of the completion text and the engine's digest of the token ids it
/// produced (`usage.run.output_ids_sha256`). None when a digest is not 64 lowercase hex.
pub fn output_hash(completion_sha256: &str, output_ids: &str) -> Option<String> {
    Some(tagged("hanzo/attest/output/v1", &[&unhex(completion_sha256)?, &unhex(output_ids)?]))
}

/// `H(canon([{id, input_sha256} sorted by id]))`, the list hash of a set of items.
pub fn list_sha256(items: &[(String, String)]) -> String {
    let mut sorted: Vec<&(String, String)> = items.iter().collect();
    sorted.sort();
    let rows: Vec<Value> = sorted.iter().map(|(id, input)| serde_json::json!({"id": id, "input_sha256": input})).collect();
    canon_sha256(&Value::Array(rows))
}

/// The path of the first float anywhere in `v`: a hashed object holds none.
pub fn float_at(v: &Value, at: &str) -> Option<String> {
    match v {
        Value::Number(n) if n.is_f64() => Some(at.to_string()),
        Value::Array(a) => a.iter().enumerate().find_map(|(i, x)| float_at(x, &format!("{at}[{i}]"))),
        Value::Object(m) => m.iter().find_map(|(k, x)| float_at(x, &format!("{at}.{k}"))),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_digest_that_is_not_64_lowercase_hex_does_not_hash() {
        assert!(genesis(&"a".repeat(64), &"b".repeat(64), "short").is_none());
        assert!(unhex(&"A".repeat(64)).is_none());
    }

    #[test]
    fn a_float_is_found_and_an_integer_is_not() {
        assert_eq!(float_at(&json!({"a": [1, {"b": 0.5}]}), "$").as_deref(), Some("$.a[1].b"));
        assert!(float_at(&json!({"a": [1, 2]}), "$").is_none());
    }
}
