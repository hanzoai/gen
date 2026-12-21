//! Loader for the official public LiveCodeBench problem rows (`gen bench code --dataset`).
//!
//! Row shape (see the public `lcb_runner/benchmarks/code_generation.py`,
//! `CodeGenerationProblem.__post_init__`): `public_test_cases` and `metadata` are JSON strings;
//! `private_test_cases` is either a JSON string or `base64 -> zlib -> pickled str -> JSON`.
//! The pickle step is untrusted input, so it is read by a decoder that accepts a single pickled
//! string and nothing else.

use std::io::Read;

use anyhow::{anyhow, bail, ensure, Context, Result};
use base64::Engine;
use serde_json::Value;

use crate::bench_suite::lcb::CodingBenchProblem;
use crate::solve::PublicTestCase;

/// Upper bound on the decompressed payload (guards against a zlib bomb).
const MAX_DECOMPRESSED: u64 = 1 << 30;

/// Decode a pickle that holds exactly one `str`.
///
/// Accepted opcodes: `PROTO` (2 to 5), `FRAME`, `SHORT_BINUNICODE`, `BINUNICODE`,
/// `BINUNICODE8`, `MEMOIZE`, `BINPUT`, `LONG_BINPUT`, `STOP`. Every other opcode, trailing
/// bytes, a missing or repeated string, or a truncated payload is an error.
pub fn decode_pickled_str(data: &[u8]) -> Result<String> {
    fn take<'a>(data: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8]> {
        let end = pos
            .checked_add(n)
            .filter(|e| *e <= data.len())
            .ok_or_else(|| anyhow!("pickle truncated at byte {}", *pos))?;
        let out = &data[*pos..end];
        *pos = end;
        Ok(out)
    }
    let mut pos = 0usize;
    let mut value: Option<String> = None;
    let mut seen_proto = false;
    loop {
        let op = take(data, &mut pos, 1)?[0];
        match op {
            0x80 => {
                ensure!(!seen_proto && pos == 1, "pickle PROTO not at start");
                let v = take(data, &mut pos, 1)?[0];
                ensure!((2..=5).contains(&v), "unsupported pickle protocol {v}");
                seen_proto = true;
            }
            0x95 => {
                // FRAME: 8-byte length; the frame must fit in the payload.
                let n = u64::from_le_bytes(take(data, &mut pos, 8)?.try_into().unwrap());
                ensure!(
                    n <= (data.len() - pos) as u64,
                    "pickle frame length {n} exceeds payload"
                );
            }
            0x8c | 0x58 | 0x8d => {
                ensure!(value.is_none(), "pickle holds more than one string");
                let n: u64 = match op {
                    0x8c => take(data, &mut pos, 1)?[0] as u64,
                    0x58 => u32::from_le_bytes(take(data, &mut pos, 4)?.try_into().unwrap()) as u64,
                    _ => u64::from_le_bytes(take(data, &mut pos, 8)?.try_into().unwrap()),
                };
                let n = usize::try_from(n).map_err(|_| anyhow!("pickle string too large"))?;
                let bytes = take(data, &mut pos, n)?;
                value = Some(
                    String::from_utf8(bytes.to_vec())
                        .map_err(|_| anyhow!("pickled string is not valid UTF-8"))?,
                );
            }
            0x94 => ensure!(value.is_some(), "pickle MEMOIZE before the string"),
            0x71 => {
                take(data, &mut pos, 1)?; // BINPUT index
                ensure!(value.is_some(), "pickle BINPUT before the string");
            }
            0x72 => {
                take(data, &mut pos, 4)?; // LONG_BINPUT index
                ensure!(value.is_some(), "pickle LONG_BINPUT before the string");
            }
            b'.' => {
                ensure!(pos == data.len(), "trailing bytes after pickle STOP");
                return value.ok_or_else(|| anyhow!("pickle holds no string"));
            }
            other => bail!("pickle opcode 0x{other:02x} is not allowed (only a plain string)"),
        }
    }
}

/// Decode `private_test_cases`: a plain JSON string first, else base64, zlib, pickled str, JSON.
pub fn decode_private_tests(payload: &str) -> Result<Vec<PublicTestCase>> {
    if let Ok(tests) = serde_json::from_str::<Vec<PublicTestCase>>(payload) {
        return Ok(tests);
    }
    let compressed = base64::engine::general_purpose::STANDARD
        .decode(payload.trim())
        .context("private_test_cases is neither JSON nor base64")?;
    let mut raw = Vec::new();
    flate2::read::ZlibDecoder::new(compressed.as_slice())
        .take(MAX_DECOMPRESSED + 1)
        .read_to_end(&mut raw)
        .context("private_test_cases zlib stream is corrupt")?;
    ensure!(
        raw.len() as u64 <= MAX_DECOMPRESSED,
        "private_test_cases decompresses past {MAX_DECOMPRESSED} bytes"
    );
    let json = decode_pickled_str(&raw).context("private_test_cases pickle")?;
    serde_json::from_str(&json).context("private_test_cases inner JSON is not a test list")
}

/// True for a row in the official shape.
pub fn is_official_row(row: &Value) -> bool {
    row.get("public_test_cases").is_some() || row.get("private_test_cases").is_some()
}

fn str_field(row: &Value, key: &str) -> Option<String> {
    row.get(key).and_then(Value::as_str).map(str::to_string)
}

/// A field that the official file stores as a JSON string (a decoded value is also accepted).
fn json_field(row: &Value, key: &str) -> Result<Value> {
    match row.get(key) {
        Some(Value::String(s)) => {
            serde_json::from_str(s).with_context(|| format!("`{key}` is not valid JSON"))
        }
        Some(v) => Ok(v.clone()),
        None => Ok(Value::Null),
    }
}

/// Convert one official row into a problem. Errors name the problem id.
pub fn problem_from_official_row(row: &Value) -> Result<CodingBenchProblem> {
    let id = str_field(row, "question_id")
        .or_else(|| row.get("question_id").map(Value::to_string))
        .ok_or_else(|| anyhow!("official row has no question_id"))?;
    let build = || -> Result<CodingBenchProblem> {
        let public_tests: Vec<PublicTestCase> = match json_field(row, "public_test_cases")? {
            Value::Null => Vec::new(),
            v => serde_json::from_value(v).context("public_test_cases is not a test list")?,
        };
        let private_tests = match row.get("private_test_cases") {
            Some(Value::String(s)) => decode_private_tests(s)?,
            Some(Value::Null) | None => Vec::new(),
            Some(v) => serde_json::from_value(v.clone())
                .context("private_test_cases is not a test list")?,
        };
        let metadata = json_field(row, "metadata")?;
        let func_name = metadata
            .get("func_name")
            .and_then(Value::as_str)
            .map(str::to_string)
            .filter(|n| !n.trim().is_empty());
        Ok(CodingBenchProblem {
            id: id.clone(),
            difficulty: str_field(row, "difficulty").unwrap_or_else(|| "unknown".into()),
            problem: str_field(row, "question_content").unwrap_or_default(),
            public_tests,
            private_tests,
            starter_code: str_field(row, "starter_code"),
            test_type: Some(if func_name.is_some() { "functional" } else { "stdin" }.into()),
            func_name,
            platform: str_field(row, "platform"),
            contest_date: str_field(row, "contest_date"),
        })
    };
    build().with_context(|| format!("problem {id}"))
}
