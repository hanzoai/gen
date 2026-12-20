//! The hashes and chains of a receipt, one way (spec 1.3).
//!
//! `canon` is canonical JSON (keys sorted, no whitespace, numbers as RFC 8785 writes them), `H` is
//! SHA-256. Every tag below is followed by a NUL byte, and a 64-hex digest enters a hash as its 32 bytes.
//! A hashed object holds no float except under an arm's `config.request`, the body its requests are made
//! of; a number there is written the one way, so no language formats one differently.

use serde_json::{Map, Number, Value};
use sha2::{Digest, Sha256};

use crate::wsp::math::hex_encode;

pub fn sha256(bytes: &[u8]) -> String {
    hex_encode(&Sha256::digest(bytes))
}

pub fn canon(v: &Value) -> String {
    let mut out = String::new();
    write_canon(v, &mut out);
    out
}

fn write_canon(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&number(n)),
        Value::String(s) => out.push_str(&serde_json::to_string(s).unwrap_or_default()),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canon(x, out);
            }
            out.push(']');
        }
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            out.push('{');
            for (i, k) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(k).unwrap_or_default());
                out.push(':');
                write_canon(&m[k], out);
            }
            out.push('}');
        }
    }
}

/// An integer in `[-2^63, 2^64)` in full; any other number as ECMAScript writes it (RFC 8785 3.2.2.3): the
/// shortest digits that read back to the same double, in plain decimal for a decimal exponent from -6 to 21
/// and in exponent form outside it, and zero, `-0` too, as `0`.
fn number(n: &Number) -> String {
    if let Some(i) = n.as_i64() {
        return i.to_string();
    }
    if let Some(u) = n.as_u64() {
        return u.to_string();
    }
    let f = n.as_f64().unwrap_or(0.0);
    if f == 0.0 {
        return "0".to_string();
    }
    let (digits, exponent) = shortest(f.abs());
    let (k, n) = (digits.len() as i32, exponent + 1);
    let mut out = String::new();
    if f < 0.0 {
        out.push('-');
    }
    if (k..=21).contains(&n) {
        out.push_str(&digits);
        out.push_str(&"0".repeat((n - k) as usize));
    } else if (1..=21).contains(&n) {
        out.push_str(&digits[..n as usize]);
        out.push('.');
        out.push_str(&digits[n as usize..]);
    } else if (-5..=0).contains(&n) {
        out.push_str("0.");
        out.push_str(&"0".repeat((-n) as usize));
        out.push_str(&digits);
    } else {
        let e = n - 1;
        out.push_str(&digits[..1]);
        if k > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        out.push(if e < 0 { '-' } else { '+' });
        out.push_str(&e.abs().to_string());
    }
    out
}

/// The shortest decimal digits that read back to `f`, and the exponent of the first. Where two such strings
/// stand equally near `f` (it lies exactly between them), ECMAScript takes the one that ends in an even digit.
fn shortest(f: f64) -> (String, i32) {
    let split = |text: &str| {
        let (mantissa, exponent) = text.split_once('e').unwrap_or((text, "0"));
        (mantissa.chars().filter(|c| *c != '.').collect::<String>(), exponent.parse::<i32>().unwrap_or(0))
    };
    let (digits, exponent) = split(&format!("{f:e}"));
    let (exact, at) = split(&format!("{f:.60e}"));
    let k = digits.len();
    let between = at == exponent && exact.len() > k && exact.as_bytes()[k] == b'5' && exact[k + 1..].bytes().all(|b| b == b'0');
    if !between {
        return (digits, exponent);
    }
    // Of the two strings the value lies between, the one that ends in an even digit: the exact expansion cut at k
    // digits when that is even, else one more in the last digit (a last digit 9 carries into a shorter string).
    let mut even = exact.as_bytes()[..k].to_vec();
    if even[k - 1] % 2 == 1 {
        if even[k - 1] == b'9' {
            return (digits, exponent);
        }
        even[k - 1] += 1;
    }
    let even = String::from_utf8_lossy(&even).into_owned();
    let reads_back = format!("{even}e{}", exponent - k as i32 + 1).parse::<f64>().is_ok_and(|g| g == f);
    if reads_back {
        (even, exponent)
    } else {
        (digits, exponent)
    }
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

/// The request digest of what an arm sends before the item: `H("hanzo/attest/request/v1" 0 canon(request))`,
/// the request without `stream`, `stream_options` and `user`. An arm registers the request itself, in
/// `config.request`: the model, the system prompt, the tools and every sampling field, and the verifier
/// derives this digest from it.
pub fn request_digest(request: &Value) -> String {
    tagged("hanzo/attest/request/v1", &[canon(&without(request, &["stream", "stream_options", "user"])).as_bytes()])
}

/// The request digest of a chat request body: that of the body without its last message, the item.
pub fn request_sha256(body: &Value) -> Option<String> {
    let mut rest = body.clone();
    rest["messages"].as_array_mut()?.pop()?;
    Some(request_digest(&rest))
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

/// The path of the first float anywhere in `v`: a hashed object holds none, except the request an arm's
/// `config` holds (`<arm>.config.request`), whose numbers are the ones a request body carries.
pub fn float_at(v: &Value, at: &str) -> Option<String> {
    match v {
        Value::Number(n) if n.is_f64() => Some(at.to_string()),
        Value::Array(a) => a.iter().enumerate().find_map(|(i, x)| float_at(x, &format!("{at}[{i}]"))),
        Value::Object(m) => m.iter().find_map(|(k, x)| {
            let here = format!("{at}.{k}");
            if here.ends_with(".config.request") {
                return None;
            }
            float_at(x, &here)
        }),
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

    #[test]
    fn a_float_in_an_arms_request_is_no_float_of_the_receipt() {
        let arm = json!({"id": "R1", "config": {"request": {"temperature": 0.7, "logit_bias": {"50256": -100.5}}, "passes": 1}});
        assert!(float_at(&json!({"arms": [arm.clone()], "claim": {"design": {"arms": [arm]}}}), "$").is_none());
        assert_eq!(float_at(&json!({"arms": [{"config": {"passes": 1.5}}]}), "$").as_deref(), Some("$.arms[0].config.passes"));
        assert_eq!(float_at(&json!({"arms": [{"config": {"requests": {"temperature": 0.7}}}]}), "$").as_deref(), Some("$.arms[0].config.requests.temperature"));
    }

    /// The doubles of RFC 8785 appendix B, written as ECMAScript writes them, and the rows `request_sha256` of the
    /// red team's differential disagreed on (`spec/fixtures/preimage.json` holds more, read by the Python mirror too).
    #[test]
    fn a_number_is_written_as_ecmascript_writes_it() {
        let bits = |b: u64| serde_json::Number::from_f64(f64::from_bits(b)).map(Value::Number).expect("a finite double");
        for (b, want) in [
            (0x0000_0000_0000_0001, "5e-324"),
            (0x7fef_ffff_ffff_ffff, "1.7976931348623157e+308"),
            (0x4340_0000_0000_0000, "9007199254740992"),
            (0x4430_0000_0000_0000, "295147905179352830000"),
            (0x44b5_2d02_c7e1_4af5, "9.999999999999997e+22"),
            (0x44b5_2d02_c7e1_4af6, "1e+23"),
            (0x44b5_2d02_c7e1_4af7, "1.0000000000000001e+23"),
            (0x444b_1ae4_d6e2_ef4e, "999999999999999700000"),
            (0x444b_1ae4_d6e2_ef4f, "999999999999999900000"),
            (0x444b_1ae4_d6e2_ef50, "1e+21"),
            (0x3eb0_c6f7_a0b5_ed8c, "9.999999999999997e-7"),
            (0x3eb0_c6f7_a0b5_ed8d, "0.000001"),
            (0x8000_0000_0000_0000, "0"),
        ] {
            assert_eq!(canon(&bits(b)), want, "{b:#x}");
        }
        for (text, want) in [("1e-7", "1e-7"), ("1e16", "10000000000000000"), ("-0.0", "0"), ("18446744073709551616", "18446744073709552000"), ("1.5e300", "1.5e+300"), ("1024.0", "1024"), ("9223372036854775807", "9223372036854775807"), ("-9223372036854775808", "-9223372036854775808"), ("18446744073709551615", "18446744073709551615")] {
            assert_eq!(canon(&serde_json::from_str::<Value>(text).expect("a number")), want, "{text}");
        }
    }

    #[test]
    fn a_number_is_read_as_the_double_it_names() {
        // 0.1 + 0.2 written out: a reader that rounds the last digit wrongly hashes another request.
        let v: Value = serde_json::from_str(r#"{"a": 0.30000000000000004, "b": 5e-324, "c": 2.2250738585072014e-308}"#).expect("json");
        assert_eq!(canon(&v), r#"{"a":0.30000000000000004,"b":5e-324,"c":2.2250738585072014e-308}"#);
    }
}
