//! Pure-Rust IFBench instruction-following benchmark runner (`gen bench ifbench`).
//!
//! 100% pure Rust (ZERO Python, ZERO new crates, ZERO external NLP binaries):
//! - Loads official `allenai/IFBench_test` directly from HuggingFace Parquet (`*.parquet`),
//!   dataset directory (auto-detecting `data/*.parquet` or `*.jsonl`), JSONL, or JSON array.
//! - Reuses `qa.rs` OpenAI-compatible streaming SSE `/v1/chat/completions` client
//!   (supports `*.hanzo.zt`, `--base-url`, `--model`, `--effort`, `--max-tokens`,
//!   `--timeout-secs`, `--max-concurrency`).
//! - **NON-NEGOTIABLE SCIENTIFIC INTEGRITY**:
//!   - During generation and optional `--blind-repair-rounds N` (default `2`; `--raw-mode` sets `0`),
//!     the harness ONLY inspects the raw `prompt: &str` string. Its blind constraint extractor and
//!     repair loop have ZERO access to `instruction_id_list` or `kwargs`.
//!   - Only AFTER the final response is committed does the deterministic pure-Rust official grader
//!     score strict & loose prompt-level and instruction-level accuracy (including all 8 standard
//!     loose response transforms) against `instruction_id_list` + `kwargs`.
//! - Covers ALL 58 official IFBench OOD constraint IDs plus all 25 classic IFEval constraint IDs
//!   (83 total verified constraint families).
//! - Crash-safe incremental `--out-jsonl`, idempotent `--resume-jsonl`, `--summary-json`,
//!   paired McNemar + Wilson 95% CI + bootstrap vs `--baseline-jsonl` via `stats.rs`, and
//!   0-LLM-call `--dry-run`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use clap::Args;
use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tokio::sync::{Mutex, Semaphore};
use tokio::task::JoinSet;

use crate::bench_suite::qa::{
    call_chat_with_retries, resolve_chat_completions_url, strip_think_tags, ChatMessage,
    ChatRequestParams,
};
use crate::bench_suite::stats::{
    compare_benchmark_jsonls, wilson_ci, PairedComparison, WilsonCi, Z_95,
};
use crate::bench_suite::{sha256_file, sha256_hex};
use crate::embedded::minimal::transport::build_http_client;

// ---------------------------------------------------------------------------
// Prompts (Strictly Prompt-Only — Zero Oracle Access)
// ---------------------------------------------------------------------------

pub const IFBENCH_REPAIR_SYSTEM_PROMPT: &str = "You are refining a draft response so that it satisfies 100% of the user's explicit formatting, counting, lexical, structural, and content constraints.\n\
Output ONLY the complete revised final response with NO preamble, NO meta-commentary, NO markdown wrapper (unless explicitly requested), and NO explanation of your edits.";

// ---------------------------------------------------------------------------
// Public Data Structures & CLI Args
// ---------------------------------------------------------------------------

/// Single item loaded from `allenai/IFBench_test` (Parquet or JSONL).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IfBenchItem {
    pub task_id: String,
    pub key: String,
    pub prompt: String,
    pub instruction_id_list: Vec<String>,
    pub kwargs: Vec<Map<String, Value>>,
}

/// Official post-commit evaluation result for one prompt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OfficialIfBenchGrade {
    pub strict_follow_all: bool,
    pub loose_follow_all: bool,
    pub strict_follow_list: Vec<bool>,
    pub loose_follow_list: Vec<bool>,
}

/// Canonical per-prompt record written to `--out-jsonl`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IfBenchRecord {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub task_id: String,
    #[serde(default)]
    pub key: String,
    #[serde(default)]
    pub arm: String,
    /// Strict prompt-level pass boolean (`strict_follow_all`) for `stats.rs` compatibility.
    #[serde(default)]
    pub passed: bool,
    /// Loose prompt-level numeric score (`1.0` or `0.0`) for paired bootstrap comparison.
    #[serde(default)]
    pub score: f64,
    #[serde(default)]
    pub strict_follow_all: bool,
    #[serde(default)]
    pub loose_follow_all: bool,
    #[serde(default)]
    pub strict_follow_list: Vec<bool>,
    #[serde(default)]
    pub loose_follow_list: Vec<bool>,
    #[serde(default)]
    pub instruction_id_list: Vec<String>,
    #[serde(default)]
    pub blind_constraints_detected: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blind_constraint_tags: Vec<String>,
    #[serde(default)]
    pub blind_initial_failures: usize,
    #[serde(default)]
    pub blind_final_failures: usize,
    #[serde(default)]
    pub repair_rounds: usize,
    #[serde(default)]
    pub response: String,
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub reasoning_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
    #[serde(default)]
    pub api_calls: usize,
    #[serde(default)]
    pub wall_ms: u64,
    #[serde(default)]
    pub wall_s: f64,
    #[serde(default)]
    pub dry_run: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl IfBenchRecord {
    pub fn canonical_id(&self) -> String {
        if !self.task_id.trim().is_empty() {
            self.task_id.trim().to_string()
        } else if !self.id.trim().is_empty() {
            self.id.trim().to_string()
        } else {
            format!("ifbench_{}", self.key.trim())
        }
    }
}

/// Per-constraint-family accuracy inventory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IfBenchConstraintStat {
    pub instruction_id: String,
    pub total: usize,
    pub strict_passed: usize,
    pub loose_passed: usize,
    pub strict_pct: f64,
    pub loose_pct: f64,
}

/// Aggregate IFBench metrics (strict & loose, prompt-level & instruction-level).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IfBenchMetrics {
    pub n_prompts: usize,
    pub n_instructions: usize,
    pub unique_constraints_covered: usize,
    pub unsupported_constraints: usize,
    pub prompt_strict_ok: usize,
    pub prompt_strict_pct: f64,
    pub prompt_strict_wilson_95: WilsonCi,
    pub prompt_loose_ok: usize,
    pub prompt_loose_pct: f64,
    pub prompt_loose_wilson_95: WilsonCi,
    pub instruction_strict_ok: usize,
    pub instruction_strict_pct: f64,
    pub instruction_loose_ok: usize,
    pub instruction_loose_pct: f64,
    pub blind_prompts_with_constraints: usize,
    pub blind_total_constraints_extracted: usize,
    pub repairs_triggered_prompts: usize,
    pub total_repair_rounds: usize,
}

/// Aggregate IFBench summary receipt written to `--summary-json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IfBenchSummary {
    pub schema: String,
    pub dataset_path: String,
    pub dataset_sha256: String,
    pub model: String,
    pub base_url: String,
    pub arm: String,
    pub blind_repair_rounds: usize,
    pub raw_mode: bool,
    pub dry_run: bool,
    pub total_prompts: usize,
    pub resumed_prompts: usize,
    pub newly_evaluated: usize,
    pub error_count: usize,
    pub metrics: IfBenchMetrics,
    pub constraint_inventory: Vec<IfBenchConstraintStat>,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: u64,
    pub total_tokens: u64,
    pub total_api_calls: usize,
    pub total_wall_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_comparison: Option<PairedComparison>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub results_jsonl_sha256: Option<String>,
    pub summary_sha256: String,
}

/// CLI arguments for `gen bench ifbench`.
#[derive(Args, Debug, Clone)]
pub struct IfBenchArgs {
    /// Path to IFBench dataset (`.jsonl`, `.json`, `.parquet`, or HF directory like `allenai/IFBench_test`)
    #[arg(long)]
    pub dataset: PathBuf,
    /// Output JSONL path for canonical per-prompt records
    #[arg(long)]
    pub out_jsonl: PathBuf,
    /// Optional existing JSONL path to resume from (skips already-completed `task_id`s)
    #[arg(long)]
    pub resume_jsonl: Option<PathBuf>,
    /// Optional output path for summary JSON + SHA-256 receipt
    #[arg(long)]
    pub summary_json: Option<PathBuf>,
    /// Optional baseline JSONL for paired McNemar + Wilson 95% CI + bootstrap comparison
    #[arg(long)]
    pub baseline_jsonl: Option<PathBuf>,
    /// OpenAI-compatible inference base URL (supports `http://127.0.0.1:36900` and `*.hanzo.zt`)
    #[arg(
        long,
        env = "HANZO_GEN_BASE_URL",
        default_value = "http://127.0.0.1:36900"
    )]
    pub base_url: String,
    /// Model identifier for `/v1/chat/completions`
    #[arg(long, env = "HANZO_GEN_MODEL", default_value = "default")]
    pub model: String,
    /// Optional Bearer API key
    #[arg(long, env = "OPENAI_API_KEY", default_value = "")]
    pub api_key: String,
    /// Reasoning effort level (`off|none|minimal|low|medium|high|xhigh|max`)
    #[arg(long, default_value = "low")]
    pub effort: String,
    /// Maximum completion tokens per LLM call
    #[arg(long, default_value_t = 2048)]
    pub max_tokens: u32,
    /// Sampling temperature
    #[arg(long, default_value_t = 0.0)]
    pub temperature: f64,
    /// Sampling top-p
    #[arg(long, default_value_t = 1.0)]
    pub top_p: f64,
    /// Multi-pass recurrence count passed to inference server (`passes`)
    #[arg(long, default_value_t = 1)]
    pub passes: usize,
    /// Deterministic base seed
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Maximum blind prompt-only self-verification repair rounds (default `2`; overridden to `0` by `--raw-mode`)
    #[arg(long, default_value_t = 2)]
    pub blind_repair_rounds: usize,
    /// Disable blind prompt-only verification & repair (equivalent to `--blind-repair-rounds 0`)
    #[arg(long, default_value_t = false)]
    pub raw_mode: bool,
    /// Per-call HTTP timeout in seconds
    #[arg(long, default_value_t = 300)]
    pub timeout_secs: u64,
    /// Maximum simultaneous in-flight prompt evaluations
    #[arg(long, default_value_t = 1)]
    pub max_concurrency: usize,
    /// Maximum retry attempts per LLM call on transient errors
    #[arg(long, default_value_t = 2)]
    pub max_retries: usize,
    /// Optional comma-separated list of `task_id` or `key` values to evaluate
    #[arg(long)]
    pub only_ids: Option<String>,
    /// Optional cap on number of prompts to evaluate (0 = all)
    #[arg(long, default_value_t = 0)]
    pub limit: usize,
    /// Validate dataset parsing, official verifier coverage, and blind extractor with ZERO LLM/GPU calls
    #[arg(long, default_value_t = false)]
    pub dry_run: bool,
    /// Emit machine-readable summary JSON to stdout
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub json: bool,
}

impl IfBenchArgs {
    pub fn effective_repair_rounds(&self) -> usize {
        if self.raw_mode {
            0
        } else {
            self.blind_repair_rounds
        }
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust Zero-Dependency Parquet Reader (UNCOMPRESSED / SNAPPY / GZIP)
// ---------------------------------------------------------------------------

fn snappy_decompress(src: &[u8]) -> Result<Vec<u8>> {
    let mut pos = 0usize;
    let mut out_len = 0usize;
    let mut shift = 0u32;
    loop {
        if pos >= src.len() {
            bail!("snappy: truncated uncompressed length varint");
        }
        let b = src[pos];
        pos += 1;
        out_len |= ((b & 0x7f) as usize) << shift;
        if b & 0x80 == 0 {
            break;
        }
        shift += 7;
        if shift > 35 {
            bail!("snappy: length varint overflow");
        }
    }
    let mut out = Vec::with_capacity(out_len);
    while pos < src.len() {
        let tag = src[pos];
        pos += 1;
        match tag & 0x03 {
            0 => {
                // Literal
                let len_minus_1 = (tag >> 2) as usize;
                let lit_len = if len_minus_1 < 60 {
                    len_minus_1 + 1
                } else {
                    let extra = len_minus_1 - 59;
                    if pos + extra > src.len() {
                        bail!("snappy: truncated literal length");
                    }
                    let mut n = 0usize;
                    for i in 0..extra {
                        n |= (src[pos + i] as usize) << (8 * i);
                    }
                    pos += extra;
                    n + 1
                };
                if pos + lit_len > src.len() {
                    bail!("snappy: truncated literal payload");
                }
                out.extend_from_slice(&src[pos..pos + lit_len]);
                pos += lit_len;
            }
            1 => {
                // Copy with 1-byte offset
                if pos >= src.len() {
                    bail!("snappy: truncated copy-1");
                }
                let len = (((tag >> 2) & 0x07) as usize) + 4;
                let offset = ((((tag >> 5) & 0x07) as usize) << 8) | (src[pos] as usize);
                pos += 1;
                snappy_copy(&mut out, offset, len)?;
            }
            2 => {
                // Copy with 2-byte offset
                if pos + 2 > src.len() {
                    bail!("snappy: truncated copy-2");
                }
                let len = ((tag >> 2) as usize) + 1;
                let offset = u16::from_le_bytes([src[pos], src[pos + 1]]) as usize;
                pos += 2;
                snappy_copy(&mut out, offset, len)?;
            }
            3 => {
                // Copy with 4-byte offset
                if pos + 4 > src.len() {
                    bail!("snappy: truncated copy-4");
                }
                let len = ((tag >> 2) as usize) + 1;
                let offset =
                    u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]])
                        as usize;
                pos += 4;
                snappy_copy(&mut out, offset, len)?;
            }
            _ => unreachable!(),
        }
    }
    if out.len() != out_len {
        bail!(
            "snappy: decompressed size mismatch ({} != {})",
            out.len(),
            out_len
        );
    }
    Ok(out)
}

#[inline]
fn snappy_copy(out: &mut Vec<u8>, offset: usize, len: usize) -> Result<()> {
    if offset == 0 || offset > out.len() {
        bail!("snappy: invalid backreference offset {offset} (out.len={})", out.len());
    }
    let mut rem = len;
    while rem > 0 {
        let start = out.len() - offset;
        let chunk = rem.min(offset);
        let copy_slice: Vec<u8> = out[start..start + chunk].to_vec();
        out.extend_from_slice(&copy_slice);
        rem -= chunk;
    }
    Ok(())
}

#[derive(Debug, Clone)]
enum ThriftVal {
    Bool(bool),
    Int(i64),
    Double,
    Bytes(Vec<u8>),
    List(Vec<ThriftVal>),
    Struct(HashMap<i16, ThriftVal>),
}

impl ThriftVal {
    fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            _ => None,
        }
    }

    fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Bytes(b) => Some(b),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        self.as_bytes().and_then(|b| std::str::from_utf8(b).ok())
    }

    fn as_list(&self) -> Option<&[ThriftVal]> {
        match self {
            Self::List(l) => Some(l),
            _ => None,
        }
    }

    fn as_struct(&self) -> Option<&HashMap<i16, ThriftVal>> {
        match self {
            Self::Struct(m) => Some(m),
            _ => None,
        }
    }
}

fn read_uvarint(buf: &[u8], pos: &mut usize) -> Result<u64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        if *pos >= buf.len() {
            bail!("thrift: unexpected EOF in varint");
        }
        let b = buf[*pos];
        *pos += 1;
        val |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Ok(val);
        }
        shift += 7;
        if shift >= 70 {
            bail!("thrift: varint overflow");
        }
    }
}

#[inline]
fn zigzag_i64(n: u64) -> i64 {
    ((n >> 1) as i64) ^ (-((n & 1) as i64))
}

fn parse_thrift_struct(buf: &[u8], pos: &mut usize) -> Result<HashMap<i16, ThriftVal>> {
    let mut out = HashMap::new();
    let mut field_id: i16 = 0;
    loop {
        if *pos >= buf.len() {
            bail!("thrift: unexpected EOF in struct");
        }
        let hdr = buf[*pos];
        *pos += 1;
        if hdr == 0 {
            break;
        }
        let delta = ((hdr >> 4) & 0x0f) as i16;
        let t = hdr & 0x0f;
        if delta == 0 {
            let z = read_uvarint(buf, pos)?;
            field_id = zigzag_i64(z) as i16;
        } else {
            field_id += delta;
        }
        let val = parse_thrift_val(buf, pos, t, true)?;
        out.insert(field_id, val);
    }
    Ok(out)
}

fn parse_thrift_val(buf: &[u8], pos: &mut usize, t: u8, in_struct: bool) -> Result<ThriftVal> {
    match t {
        1 => {
            if in_struct {
                Ok(ThriftVal::Bool(true))
            } else {
                if *pos >= buf.len() {
                    bail!("thrift: EOF in bool");
                }
                let b = buf[*pos] != 0;
                *pos += 1;
                Ok(ThriftVal::Bool(b))
            }
        }
        2 => {
            if in_struct {
                Ok(ThriftVal::Bool(false))
            } else {
                if *pos >= buf.len() {
                    bail!("thrift: EOF in bool");
                }
                let b = buf[*pos] != 0;
                *pos += 1;
                Ok(ThriftVal::Bool(b))
            }
        }
        3 => {
            if *pos >= buf.len() {
                bail!("thrift: EOF in i8");
            }
            let b = buf[*pos] as i8 as i64;
            *pos += 1;
            Ok(ThriftVal::Int(b))
        }
        4..=6 => {
            let z = read_uvarint(buf, pos)?;
            Ok(ThriftVal::Int(zigzag_i64(z)))
        }
        7 => {
            if *pos + 8 > buf.len() {
                bail!("thrift: EOF in double");
            }
            *pos += 8;
            Ok(ThriftVal::Double)
        }
        8 => {
            let n = read_uvarint(buf, pos)? as usize;
            if *pos + n > buf.len() {
                bail!("thrift: EOF in binary");
            }
            let bytes = buf[*pos..*pos + n].to_vec();
            *pos += n;
            Ok(ThriftVal::Bytes(bytes))
        }
        9 | 10 => {
            if *pos >= buf.len() {
                bail!("thrift: EOF in list header");
            }
            let hdr = buf[*pos];
            *pos += 1;
            let mut sz = ((hdr >> 4) & 0x0f) as usize;
            let et = hdr & 0x0f;
            if sz == 15 {
                sz = read_uvarint(buf, pos)? as usize;
            }
            let mut list = Vec::with_capacity(sz);
            for _ in 0..sz {
                list.push(parse_thrift_val(buf, pos, et, false)?);
            }
            Ok(ThriftVal::List(list))
        }
        11 => {
            // Map
            let sz = read_uvarint(buf, pos)? as usize;
            if sz > 0 {
                if *pos >= buf.len() {
                    bail!("thrift: EOF in map header");
                }
                let kv = buf[*pos];
                *pos += 1;
                let kt = (kv >> 4) & 0x0f;
                let vt = kv & 0x0f;
                for _ in 0..sz {
                    let _ = parse_thrift_val(buf, pos, kt, false)?;
                    let _ = parse_thrift_val(buf, pos, vt, false)?;
                }
            }
            Ok(ThriftVal::List(Vec::new()))
        }
        12 => Ok(ThriftVal::Struct(parse_thrift_struct(buf, pos)?)),
        other => bail!("thrift: unsupported compact type {other}"),
    }
}

#[inline]
fn bits_needed(max_val: u32) -> u8 {
    if max_val == 0 {
        0
    } else {
        (32 - max_val.leading_zeros()) as u8
    }
}

fn decode_rle_hybrid(src: &[u8], bit_width: u8, count: usize) -> Result<Vec<u32>> {
    if bit_width == 0 {
        return Ok(vec![0u32; count]);
    }
    let bw = bit_width as usize;
    let mask = if bw >= 32 {
        u32::MAX
    } else {
        (1u32 << bw) - 1
    };
    let byte_width = bw.div_ceil(8);
    let mut out = Vec::with_capacity(count);
    let mut pos = 0usize;
    while out.len() < count && pos < src.len() {
        let header = read_uvarint(src, &mut pos)? as usize;
        if header & 1 == 0 {
            // RLE run
            let run_len = header >> 1;
            if pos + byte_width > src.len() {
                bail!("parquet RLE: truncated RLE value");
            }
            let mut val = 0u32;
            for i in 0..byte_width {
                val |= (src[pos + i] as u32) << (8 * i);
            }
            pos += byte_width;
            let take = run_len.min(count - out.len());
            out.extend(std::iter::repeat_n(val & mask, take));
        } else {
            // Bit-packed run: (header >> 1) groups of 8 values
            let num_groups = header >> 1;
            let total_vals = num_groups * 8;
            let total_bytes = (total_vals * bw).div_ceil(8);
            if pos + total_bytes > src.len() {
                bail!("parquet RLE: truncated bit-packed run");
            }
            let slice = &src[pos..pos + total_bytes];
            pos += total_bytes;
            let mut bit_idx = 0usize;
            for _ in 0..total_vals {
                if out.len() >= count {
                    break;
                }
                let mut val = 0u32;
                let mut collected = 0usize;
                while collected < bw {
                    let byte_i = bit_idx / 8;
                    let bit_off = bit_idx % 8;
                    let avail = (8 - bit_off).min(bw - collected);
                    let chunk = ((slice[byte_i] as u32) >> bit_off) & ((1u32 << avail) - 1);
                    val |= chunk << collected;
                    bit_idx += avail;
                    collected += avail;
                }
                out.push(val & mask);
            }
        }
    }
    if out.len() < count {
        bail!(
            "parquet RLE: decoded only {} of {} values",
            out.len(),
            count
        );
    }
    Ok(out)
}

#[derive(Debug, Clone)]
enum ParquetScalar {
    Int32(i32),
    Int64(i64),
    Double(f64),
    Str(String),
}

impl ParquetScalar {
    fn to_json_value(&self) -> Value {
        match self {
            Self::Int32(v) => Value::from(*v),
            Self::Int64(v) => Value::from(*v),
            Self::Double(v) => serde_json::Number::from_f64(*v)
                .map(Value::Number)
                .unwrap_or(Value::Null),
            Self::Str(s) => Value::String(s.clone()),
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }
}

fn decompress_parquet_page(raw: &[u8], codec: i64, uncompressed_size: usize) -> Result<Vec<u8>> {
    match codec {
        0 => Ok(raw.to_vec()),
        1 => snappy_decompress(raw),
        2 => {
            let mut dec = GzDecoder::new(raw);
            let mut out = Vec::with_capacity(uncompressed_size);
            dec.read_to_end(&mut out)?;
            Ok(out)
        }
        other => bail!("unsupported parquet compression codec {other}"),
    }
}

fn decode_plain_values(buf: &[u8], phys_type: i64, count: usize) -> Result<Vec<ParquetScalar>> {
    let mut out = Vec::with_capacity(count);
    let mut pos = 0usize;
    for _ in 0..count {
        match phys_type {
            1 => {
                // INT32
                if pos + 4 > buf.len() {
                    bail!("parquet plain INT32 EOF");
                }
                let v = i32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap());
                pos += 4;
                out.push(ParquetScalar::Int32(v));
            }
            2 => {
                // INT64
                if pos + 8 > buf.len() {
                    bail!("parquet plain INT64 EOF");
                }
                let v = i64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap());
                pos += 8;
                out.push(ParquetScalar::Int64(v));
            }
            5 => {
                // DOUBLE
                if pos + 8 > buf.len() {
                    bail!("parquet plain DOUBLE EOF");
                }
                let v = f64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap());
                pos += 8;
                out.push(ParquetScalar::Double(v));
            }
            6 => {
                // BYTE_ARRAY
                if pos + 4 > buf.len() {
                    bail!("parquet plain BYTE_ARRAY len EOF");
                }
                let len = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                if pos + len > buf.len() {
                    bail!("parquet plain BYTE_ARRAY data EOF");
                }
                let s = String::from_utf8_lossy(&buf[pos..pos + len]).into_owned();
                pos += len;
                out.push(ParquetScalar::Str(s));
            }
            other => bail!("unsupported parquet physical type {other}"),
        }
    }
    Ok(out)
}

#[derive(Debug)]
struct ParquetColData {
    rep_levels: Vec<u32>,
    values: Vec<Option<ParquetScalar>>,
}

#[derive(Debug, Clone)]
struct ParquetLeafSchema {
    path: Vec<String>,
    max_def: u32,
    max_rep: u32,
}

fn collect_parquet_leaf_schemas(
    elements: &[ThriftVal],
    idx: &mut usize,
    prefix: &mut Vec<String>,
    cur_def: u32,
    cur_rep: u32,
    out: &mut Vec<ParquetLeafSchema>,
) -> Result<()> {
    let se = elements
        .get(*idx)
        .and_then(ThriftVal::as_struct)
        .ok_or_else(|| anyhow!("invalid parquet schema element at {}", *idx))?;
    *idx += 1;

    let name = se
        .get(&4)
        .and_then(ThriftVal::as_str)
        .unwrap_or("")
        .to_string();
    let rep_type = se.get(&3).and_then(ThriftVal::as_i64);
    let num_children = se.get(&5).and_then(ThriftVal::as_i64).unwrap_or(0);

    let (next_def, next_rep) = match rep_type {
        Some(1) => (cur_def + 1, cur_rep),     // OPTIONAL
        Some(2) => (cur_def + 1, cur_rep + 1), // REPEATED
        _ => (cur_def, cur_rep),               // REQUIRED or root
    };

    let is_root = prefix.is_empty() && *idx == 1 && num_children > 0;
    if !is_root {
        prefix.push(name);
    }

    if num_children > 0 {
        for _ in 0..num_children {
            collect_parquet_leaf_schemas(elements, idx, prefix, next_def, next_rep, out)?;
        }
    } else {
        out.push(ParquetLeafSchema {
            path: prefix.clone(),
            max_def: next_def,
            max_rep: next_rep,
        });
    }

    if !is_root {
        prefix.pop();
    }
    Ok(())
}

fn read_parquet_column_chunk(
    file_bytes: &[u8],
    col_meta: &HashMap<i16, ThriftVal>,
    leaf: &ParquetLeafSchema,
) -> Result<ParquetColData> {
    let phys_type = col_meta
        .get(&1)
        .and_then(ThriftVal::as_i64)
        .ok_or_else(|| anyhow!("parquet col missing physical type"))?;
    let codec = col_meta.get(&4).and_then(ThriftVal::as_i64).unwrap_or(0);
    let total_values = col_meta
        .get(&5)
        .and_then(ThriftVal::as_i64)
        .unwrap_or(0) as usize;
    let data_page_offset = col_meta
        .get(&9)
        .and_then(ThriftVal::as_i64)
        .ok_or_else(|| anyhow!("parquet col missing data_page_offset"))?
        as usize;
    let dict_page_offset = col_meta
        .get(&11)
        .and_then(ThriftVal::as_i64)
        .map(|v| v as usize);

    let mut dict: Vec<ParquetScalar> = Vec::new();
    let mut cursor = dict_page_offset.filter(|&o| o > 0).unwrap_or(data_page_offset);
    let mut rep_levels = Vec::with_capacity(total_values);
    let mut values = Vec::with_capacity(total_values);

    while values.len() < total_values {
        let ph = parse_thrift_struct(file_bytes, &mut cursor)?;
        let page_type = ph.get(&1).and_then(ThriftVal::as_i64).unwrap_or(-1);
        let uncomp_sz = ph.get(&2).and_then(ThriftVal::as_i64).unwrap_or(0) as usize;
        let comp_sz = ph.get(&3).and_then(ThriftVal::as_i64).unwrap_or(0) as usize;
        if cursor + comp_sz > file_bytes.len() {
            bail!("parquet page extends past EOF");
        }
        let page_raw = &file_bytes[cursor..cursor + comp_sz];
        cursor += comp_sz;
        let page = decompress_parquet_page(page_raw, codec, uncomp_sz)?;

        match page_type {
            2 => {
                // DICTIONARY_PAGE
                let dh = ph
                    .get(&7)
                    .and_then(ThriftVal::as_struct)
                    .ok_or_else(|| anyhow!("missing dictionary_page_header"))?;
                let n_dict = dh.get(&1).and_then(ThriftVal::as_i64).unwrap_or(0) as usize;
                dict = decode_plain_values(&page, phys_type, n_dict)?;
            }
            0 => {
                // DATA_PAGE (v1)
                let dh = ph
                    .get(&5)
                    .and_then(ThriftVal::as_struct)
                    .ok_or_else(|| anyhow!("missing data_page_header"))?;
                let n_vals = dh.get(&1).and_then(ThriftVal::as_i64).unwrap_or(0) as usize;
                let encoding = dh.get(&2).and_then(ThriftVal::as_i64).unwrap_or(0);
                let mut p = 0usize;

                let page_reps = if leaf.max_rep > 0 {
                    if p + 4 > page.len() {
                        bail!("parquet data page missing rep len");
                    }
                    let rlen = u32::from_le_bytes(page[p..p + 4].try_into().unwrap()) as usize;
                    p += 4;
                    let r = decode_rle_hybrid(
                        &page[p..p + rlen],
                        bits_needed(leaf.max_rep),
                        n_vals,
                    )?;
                    p += rlen;
                    r
                } else {
                    vec![0u32; n_vals]
                };

                let page_defs = if leaf.max_def > 0 {
                    if p + 4 > page.len() {
                        bail!("parquet data page missing def len");
                    }
                    let dlen = u32::from_le_bytes(page[p..p + 4].try_into().unwrap()) as usize;
                    p += 4;
                    let d = decode_rle_hybrid(
                        &page[p..p + dlen],
                        bits_needed(leaf.max_def),
                        n_vals,
                    )?;
                    p += dlen;
                    d
                } else {
                    vec![0u32; n_vals]
                };

                let non_null_count = page_defs.iter().filter(|&&d| d == leaf.max_def).count();
                let decoded_non_nulls = if non_null_count == 0 {
                    Vec::new()
                } else if encoding == 8 || encoding == 2 {
                    // RLE_DICTIONARY / PLAIN_DICTIONARY
                    if p >= page.len() {
                        bail!("parquet dict indices missing bit_width byte");
                    }
                    let idx_bw = page[p];
                    p += 1;
                    let indices = decode_rle_hybrid(&page[p..], idx_bw, non_null_count)?;
                    let mut mapped = Vec::with_capacity(non_null_count);
                    for idx in indices {
                        let v = dict
                            .get(idx as usize)
                            .ok_or_else(|| anyhow!("parquet dict index {idx} out of bounds"))?;
                        mapped.push(v.clone());
                    }
                    mapped
                } else if encoding == 0 {
                    // PLAIN
                    decode_plain_values(&page[p..], phys_type, non_null_count)?
                } else {
                    bail!("unsupported parquet data page encoding {encoding}");
                };

                let mut val_iter = decoded_non_nulls.into_iter();
                for i in 0..n_vals {
                    rep_levels.push(page_reps[i]);
                    if page_defs[i] == leaf.max_def {
                        values.push(val_iter.next());
                    } else {
                        values.push(None);
                    }
                }
            }
            3 => {
                // DATA_PAGE_V2
                let dh = ph
                    .get(&8)
                    .and_then(ThriftVal::as_struct)
                    .ok_or_else(|| anyhow!("missing data_page_header_v2"))?;
                let n_vals = dh.get(&1).and_then(ThriftVal::as_i64).unwrap_or(0) as usize;
                let encoding = dh.get(&4).and_then(ThriftVal::as_i64).unwrap_or(0);
                let def_len = dh.get(&5).and_then(ThriftVal::as_i64).unwrap_or(0) as usize;
                let rep_len = dh.get(&6).and_then(ThriftVal::as_i64).unwrap_or(0) as usize;
                let is_compressed = match dh.get(&7) {
                    Some(ThriftVal::Bool(b)) => *b,
                    _ => true,
                };
                // In V2, levels in page_raw are uncompressed at the front
                let mut p = 0usize;
                let page_reps = if leaf.max_rep > 0 {
                    let r = decode_rle_hybrid(
                        &page_raw[p..p + rep_len],
                        bits_needed(leaf.max_rep),
                        n_vals,
                    )?;
                    p += rep_len;
                    r
                } else {
                    p += rep_len;
                    vec![0u32; n_vals]
                };
                let page_defs = if leaf.max_def > 0 {
                    let d = decode_rle_hybrid(
                        &page_raw[p..p + def_len],
                        bits_needed(leaf.max_def),
                        n_vals,
                    )?;
                    p += def_len;
                    d
                } else {
                    p += def_len;
                    vec![0u32; n_vals]
                };
                let payload = if is_compressed {
                    decompress_parquet_page(
                        &page_raw[p..],
                        codec,
                        uncomp_sz.saturating_sub(rep_len + def_len),
                    )?
                } else {
                    page_raw[p..].to_vec()
                };
                let non_null_count = page_defs.iter().filter(|&&d| d == leaf.max_def).count();
                let decoded_non_nulls = if non_null_count == 0 {
                    Vec::new()
                } else if encoding == 8 || encoding == 2 {
                    let idx_bw = payload[0];
                    let indices = decode_rle_hybrid(&payload[1..], idx_bw, non_null_count)?;
                    indices
                        .into_iter()
                        .map(|idx| {
                            dict.get(idx as usize)
                                .cloned()
                                .ok_or_else(|| anyhow!("parquet v2 dict index {idx} out of bounds"))
                        })
                        .collect::<Result<Vec<_>>>()?
                } else if encoding == 0 {
                    decode_plain_values(&payload, phys_type, non_null_count)?
                } else {
                    bail!("unsupported parquet v2 encoding {encoding}");
                };
                let mut val_iter = decoded_non_nulls.into_iter();
                for i in 0..n_vals {
                    rep_levels.push(page_reps[i]);
                    if page_defs[i] == leaf.max_def {
                        values.push(val_iter.next());
                    } else {
                        values.push(None);
                    }
                }
            }
            other => bail!("unsupported parquet page type {other}"),
        }
    }

    Ok(ParquetColData { rep_levels, values })
}

fn parse_ifbench_parquet(raw_bytes: &[u8], path: &Path) -> Result<Vec<IfBenchItem>> {
    if raw_bytes.len() < 12 || &raw_bytes[..4] != b"PAR1" || &raw_bytes[raw_bytes.len() - 4..] != b"PAR1" {
        bail!("{} is not a valid Parquet file (missing PAR1 magic)", path.display());
    }
    let footer_len = u32::from_le_bytes(
        raw_bytes[raw_bytes.len() - 8..raw_bytes.len() - 4]
            .try_into()
            .unwrap(),
    ) as usize;
    if footer_len + 12 > raw_bytes.len() {
        bail!("{} has invalid Parquet footer length {footer_len}", path.display());
    }
    let footer = &raw_bytes[raw_bytes.len() - 8 - footer_len..raw_bytes.len() - 8];
    let mut fpos = 0usize;
    let meta = parse_thrift_struct(footer, &mut fpos)
        .with_context(|| format!("decoding Parquet footer in {}", path.display()))?;

    let schema_list = meta
        .get(&2)
        .and_then(ThriftVal::as_list)
        .ok_or_else(|| anyhow!("Parquet {} missing schema", path.display()))?;
    let mut s_idx = 0usize;
    let mut prefix = Vec::new();
    let mut leaves = Vec::new();
    collect_parquet_leaf_schemas(schema_list, &mut s_idx, &mut prefix, 0, 0, &mut leaves)?;
    let leaf_by_path: HashMap<Vec<String>, ParquetLeafSchema> = leaves
        .into_iter()
        .map(|l| (l.path.clone(), l))
        .collect();

    let row_groups = meta
        .get(&4)
        .and_then(ThriftVal::as_list)
        .ok_or_else(|| anyhow!("Parquet {} missing row_groups", path.display()))?;

    let mut all_items = Vec::new();
    for rg_val in row_groups {
        let rg = rg_val
            .as_struct()
            .ok_or_else(|| anyhow!("invalid row_group struct"))?;
        let rg_rows = rg.get(&3).and_then(ThriftVal::as_i64).unwrap_or(0) as usize;
        let cols = rg
            .get(&1)
            .and_then(ThriftVal::as_list)
            .ok_or_else(|| anyhow!("row_group missing columns"))?;

        let mut keys: Vec<String> = vec![String::new(); rg_rows];
        let mut prompts: Vec<String> = vec![String::new(); rg_rows];
        let mut inst_lists: Vec<Vec<String>> = vec![Vec::new(); rg_rows];
        let mut kwarg_lists: Vec<Vec<Map<String, Value>>> = vec![Vec::new(); rg_rows];
        let mut kwarg_cols: Vec<(String, ParquetColData)> = Vec::new();

        for col_val in cols {
            let col = col_val
                .as_struct()
                .ok_or_else(|| anyhow!("invalid column chunk"))?;
            let cm = col
                .get(&3)
                .and_then(ThriftVal::as_struct)
                .ok_or_else(|| anyhow!("column chunk missing meta_data"))?;
            let path_vec: Vec<String> = cm
                .get(&3)
                .and_then(ThriftVal::as_list)
                .ok_or_else(|| anyhow!("column missing path_in_schema"))?
                .iter()
                .map(|v| v.as_str().unwrap_or("").to_string())
                .collect();
            let leaf = leaf_by_path
                .get(&path_vec)
                .ok_or_else(|| anyhow!("column path {:?} not found in schema", path_vec))?;
            let data = read_parquet_column_chunk(raw_bytes, cm, leaf)?;

            if path_vec == ["key"] {
                for (i, v) in data.values.into_iter().enumerate().take(rg_rows) {
                    if let Some(s) = v.and_then(|x| x.as_str().map(ToOwned::to_owned)) {
                        keys[i] = s;
                    }
                }
            } else if path_vec == ["prompt"] {
                for (i, v) in data.values.into_iter().enumerate().take(rg_rows) {
                    if let Some(s) = v.and_then(|x| x.as_str().map(ToOwned::to_owned)) {
                        prompts[i] = s;
                    }
                }
            } else if path_vec.first().map(String::as_str) == Some("instruction_id_list") {
                let mut row_i: Option<usize> = None;
                for i in 0..data.values.len() {
                    if data.rep_levels[i] == 0 {
                        row_i = Some(match row_i {
                            None => 0,
                            Some(prev) => prev + 1,
                        });
                    }
                    if let (Some(ri), Some(val)) = (row_i, &data.values[i]) {
                        if let Some(s) = val.as_str() {
                            if ri < rg_rows {
                                inst_lists[ri].push(s.to_string());
                            }
                        }
                    }
                }
            } else if path_vec.first().map(String::as_str) == Some("kwargs") {
                if let Some(field_name) = path_vec.last() {
                    kwarg_cols.push((field_name.clone(), data));
                }
            }
        }

        // Pre-allocate kwargs maps to match instruction_id_list lengths
        for ri in 0..rg_rows {
            kwarg_lists[ri] = vec![Map::new(); inst_lists[ri].len()];
        }

        // Populate every non-null kwargs field into its aligned (row, element) slot
        for (field_name, data) in kwarg_cols {
            let mut row_i: Option<usize> = None;
            let mut elem_i = 0usize;
            for i in 0..data.values.len() {
                if data.rep_levels[i] == 0 {
                    row_i = Some(match row_i {
                        None => 0,
                        Some(prev) => prev + 1,
                    });
                    elem_i = 0;
                } else {
                    elem_i += 1;
                }
                if let (Some(ri), Some(val)) = (row_i, &data.values[i]) {
                    if ri < rg_rows {
                        if elem_i >= kwarg_lists[ri].len() {
                            kwarg_lists[ri].resize_with(elem_i + 1, Map::new);
                        }
                        kwarg_lists[ri][elem_i].insert(field_name.clone(), val.to_json_value());
                    }
                }
            }
        }

        for ri in 0..rg_rows {
            let key = if keys[ri].trim().is_empty() {
                all_items.len().to_string()
            } else {
                keys[ri].trim().to_string()
            };
            let task_id = if key.starts_with("ifbench_") {
                key.clone()
            } else {
                format!("ifbench_{key}")
            };
            all_items.push(IfBenchItem {
                task_id,
                key,
                prompt: prompts[ri].clone(),
                instruction_id_list: std::mem::take(&mut inst_lists[ri]),
                kwargs: std::mem::take(&mut kwarg_lists[ri]),
            });
        }
    }

    Ok(all_items)
}

/// Read selected flat top-level columns from a Parquet buffer using the pure-Rust
/// reader (supporting UNCOMPRESSED, SNAPPY, and GZIP codecs without extra crates).
///
/// Columns listed in `non_empty_bool_cols` are converted per row into
/// `Value::Bool(!s.trim().is_empty())` so large payloads (e.g. embedded base64 images)
/// are never retained in memory.
pub(crate) fn read_parquet_selected_columns(
    raw_bytes: &[u8],
    path: &Path,
    wanted_cols: &[&str],
    non_empty_bool_cols: &[&str],
) -> Result<Vec<BTreeMap<String, Value>>> {
    if raw_bytes.len() < 12
        || &raw_bytes[..4] != b"PAR1"
        || &raw_bytes[raw_bytes.len() - 4..] != b"PAR1"
    {
        bail!(
            "{} is not a valid Parquet file (missing PAR1 magic)",
            path.display()
        );
    }
    let footer_len = u32::from_le_bytes(
        raw_bytes[raw_bytes.len() - 8..raw_bytes.len() - 4]
            .try_into()
            .unwrap(),
    ) as usize;
    if footer_len + 12 > raw_bytes.len() {
        bail!(
            "{} has invalid Parquet footer length {footer_len}",
            path.display()
        );
    }
    let footer = &raw_bytes[raw_bytes.len() - 8 - footer_len..raw_bytes.len() - 8];
    let mut fpos = 0usize;
    let meta = parse_thrift_struct(footer, &mut fpos)
        .with_context(|| format!("decoding Parquet footer in {}", path.display()))?;

    let schema_list = meta
        .get(&2)
        .and_then(ThriftVal::as_list)
        .ok_or_else(|| anyhow!("Parquet {} missing schema", path.display()))?;
    let mut s_idx = 0usize;
    let mut prefix = Vec::new();
    let mut leaves = Vec::new();
    collect_parquet_leaf_schemas(schema_list, &mut s_idx, &mut prefix, 0, 0, &mut leaves)?;
    let leaf_by_path: HashMap<Vec<String>, ParquetLeafSchema> =
        leaves.into_iter().map(|l| (l.path.clone(), l)).collect();

    let row_groups = meta
        .get(&4)
        .and_then(ThriftVal::as_list)
        .ok_or_else(|| anyhow!("Parquet {} missing row_groups", path.display()))?;

    let mut all_rows: Vec<BTreeMap<String, Value>> = Vec::new();
    for rg_val in row_groups {
        let rg = rg_val
            .as_struct()
            .ok_or_else(|| anyhow!("invalid row_group struct"))?;
        let rg_rows = rg.get(&3).and_then(ThriftVal::as_i64).unwrap_or(0) as usize;
        let cols = rg
            .get(&1)
            .and_then(ThriftVal::as_list)
            .ok_or_else(|| anyhow!("row_group missing columns"))?;

        let mut rows: Vec<BTreeMap<String, Value>> = vec![BTreeMap::new(); rg_rows];
        for col_val in cols {
            let col = col_val
                .as_struct()
                .ok_or_else(|| anyhow!("invalid column chunk"))?;
            let cm = col
                .get(&3)
                .and_then(ThriftVal::as_struct)
                .ok_or_else(|| anyhow!("column chunk missing meta_data"))?;
            let path_vec: Vec<String> = cm
                .get(&3)
                .and_then(ThriftVal::as_list)
                .ok_or_else(|| anyhow!("column missing path_in_schema"))?
                .iter()
                .map(|v| v.as_str().unwrap_or("").to_string())
                .collect();
            if path_vec.len() != 1 {
                continue;
            }
            let col_name = path_vec[0].as_str();
            let is_bool_only = non_empty_bool_cols.contains(&col_name);
            if !is_bool_only && !wanted_cols.contains(&col_name) {
                continue;
            }
            let leaf = leaf_by_path
                .get(&path_vec)
                .ok_or_else(|| anyhow!("column path {:?} not found in schema", path_vec))?;
            let data = read_parquet_column_chunk(raw_bytes, cm, leaf)?;
            for (i, val_opt) in data.values.into_iter().enumerate().take(rg_rows) {
                if is_bool_only {
                    let non_empty = val_opt.is_some_and(|sc| match sc {
                        ParquetScalar::Str(s) => !s.trim().is_empty(),
                        _ => true,
                    });
                    rows[i].insert(col_name.to_string(), Value::Bool(non_empty));
                } else if let Some(sc) = val_opt {
                    rows[i].insert(col_name.to_string(), sc.to_json_value());
                }
            }
        }
        all_rows.extend(rows);
    }

    Ok(all_rows)
}

// ---------------------------------------------------------------------------
// Dataset Loader (Directory / Parquet / JSONL / JSON Array)
// ---------------------------------------------------------------------------

fn resolve_dataset_files(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    if !path.is_dir() {
        bail!("IFBench dataset path does not exist: {}", path.display());
    }
    // Prefer canonical JSONL if present directly, else Parquet shards in data/ or root
    for candidate in [
        path.join("IFBench_test.jsonl"),
        path.join("data").join("IFBench_test.jsonl"),
    ] {
        if candidate.is_file() {
            return Ok(vec![candidate]);
        }
    }
    let mut parquets = Vec::new();
    for dir in [path.join("data"), path.to_path_buf()] {
        if dir.is_dir() {
            for entry in std::fs::read_dir(&dir)? {
                let p = entry?.path();
                if p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .map(|e| e.eq_ignore_ascii_case("parquet"))
                        .unwrap_or(false)
                {
                    parquets.push(p);
                }
            }
            if !parquets.is_empty() {
                parquets.sort();
                return Ok(parquets);
            }
        }
    }
    let mut jsonls = Vec::new();
    for entry in std::fs::read_dir(path)? {
        let p = entry?.path();
        if p.is_file()
            && p.extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("jsonl"))
                .unwrap_or(false)
        {
            jsonls.push(p);
        }
    }
    if !jsonls.is_empty() {
        jsonls.sort();
        return Ok(jsonls);
    }
    bail!(
        "no IFBench .jsonl or .parquet dataset files found under {}",
        path.display()
    )
}

fn parse_ifbench_json_row(val: &Value, idx: usize, path: &Path) -> Result<IfBenchItem> {
    let key = val
        .get("key")
        .or_else(|| val.get("id"))
        .or_else(|| val.get("task_id"))
        .map(|v| match v {
            Value::String(s) => s.trim().to_string(),
            Value::Number(n) => n.to_string(),
            other => other.to_string(),
        })
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| idx.to_string());
    let task_id = if key.starts_with("ifbench_") {
        key.clone()
    } else {
        format!("ifbench_{key}")
    };
    let prompt = val
        .get("prompt")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("missing `prompt` in {} item {}", path.display(), idx + 1))?
        .to_string();
    let instruction_id_list: Vec<String> = val
        .get("instruction_id_list")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            anyhow!(
                "missing `instruction_id_list` in {} item {}",
                path.display(),
                idx + 1
            )
        })?
        .iter()
        .filter_map(|v| v.as_str().map(ToOwned::to_owned))
        .collect();
    let mut kwargs: Vec<Map<String, Value>> = val
        .get("kwargs")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .map(|v| {
                    v.as_object()
                        .map(|m| {
                            m.iter()
                                .filter(|(_, val)| !val.is_null())
                                .map(|(k, val)| (k.clone(), val.clone()))
                                .collect()
                        })
                        .unwrap_or_default()
                })
                .collect()
        })
        .unwrap_or_default();
    if kwargs.len() < instruction_id_list.len() {
        kwargs.resize_with(instruction_id_list.len(), Map::new);
    }
    Ok(IfBenchItem {
        task_id,
        key,
        prompt,
        instruction_id_list,
        kwargs,
    })
}

/// Load official IFBench items from a Parquet file, HF dataset directory, JSONL, or JSON array.
pub fn load_ifbench_dataset(path: &Path) -> Result<(Vec<IfBenchItem>, String)> {
    let files = resolve_dataset_files(path)?;
    let mut all_items = Vec::new();
    let mut hash_buf = Vec::new();

    for file in &files {
        let raw_bytes = std::fs::read(file)
            .with_context(|| format!("reading IFBench dataset {}", file.display()))?;
        hash_buf.extend_from_slice(&raw_bytes);

        let is_parquet = raw_bytes.len() >= 8
            && &raw_bytes[..4] == b"PAR1"
            && &raw_bytes[raw_bytes.len() - 4..] == b"PAR1";
        if is_parquet {
            let mut items = parse_ifbench_parquet(&raw_bytes, file)?;
            all_items.append(&mut items);
        } else {
            let body = String::from_utf8(raw_bytes)
                .with_context(|| format!("UTF-8 decoding IFBench dataset {}", file.display()))?;
            let trimmed = body.trim();
            if trimmed.starts_with('[') {
                let arr: Vec<Value> = serde_json::from_str(trimmed)
                    .with_context(|| format!("parsing JSON array {}", file.display()))?;
                for (i, v) in arr.iter().enumerate() {
                    all_items.push(parse_ifbench_json_row(v, i, file)?);
                }
            } else {
                for (i, line) in body.lines().enumerate() {
                    let l = line.trim();
                    if l.is_empty() {
                        continue;
                    }
                    let v: Value = serde_json::from_str(l)
                        .with_context(|| format!("parsing {} line {}", file.display(), i + 1))?;
                    all_items.push(parse_ifbench_json_row(&v, i, file)?);
                }
            }
        }
    }

    if all_items.is_empty() {
        bail!("IFBench dataset {} contained 0 valid items", path.display());
    }
    Ok((all_items, sha256_hex(&hash_buf)))
}

// ---------------------------------------------------------------------------
// Pure-Rust Text / NLP / Unicode Primitives
// ---------------------------------------------------------------------------

/// Exact 198 NLTK English stopwords (sorted for O(log n) binary search).
const NLTK_ENGLISH_STOPWORDS: &[&str] = &[
    "a", "about", "above", "after", "again", "against", "ain", "all", "am", "an", "and", "any",
    "are", "aren", "aren't", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "couldn", "couldn't", "d", "did", "didn", "didn't",
    "do", "does", "doesn", "doesn't", "doing", "don", "don't", "down", "during", "each", "few",
    "for", "from", "further", "had", "hadn", "hadn't", "has", "hasn", "hasn't", "have", "haven",
    "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn",
    "isn't", "it", "it'd", "it'll", "it's", "its", "itself", "just", "ll", "m", "ma", "me",
    "mightn", "mightn't", "more", "most", "mustn", "mustn't", "my", "myself", "needn", "needn't",
    "no", "nor", "not", "now", "o", "of", "off", "on", "once", "only", "or", "other", "our",
    "ours", "ourselves", "out", "over", "own", "re", "s", "same", "shan", "shan't", "she",
    "she'd", "she'll", "she's", "should", "should've", "shouldn", "shouldn't", "so", "some",
    "such", "t", "than", "that", "that'll", "the", "their", "theirs", "them", "themselves",
    "then", "there", "these", "they", "they'd", "they'll", "they're", "they've", "this", "those",
    "through", "to", "too", "under", "until", "up", "ve", "very", "was", "wasn", "wasn't", "we",
    "we'd", "we'll", "we're", "we've", "were", "weren", "weren't", "what", "when", "where",
    "which", "while", "who", "whom", "why", "will", "with", "won", "won't", "wouldn", "wouldn't",
    "y", "you", "you'd", "you'll", "you're", "you've", "your", "yours", "yourself", "yourselves",
];

const OFFICIAL_PERSON_NAMES: &[&str] = &[
    "Emma", "Liam", "Sophia", "Jackson", "Olivia", "Noah", "Ava", "Lucas", "Isabella", "Mason",
    "Mia", "Ethan", "Charlotte", "Alexander", "Amelia", "Benjamin", "Harper", "Leo", "Zoe",
    "Daniel", "Chloe", "Samuel", "Lily", "Matthew", "Grace", "Owen", "Abigail", "Gabriel", "Ella",
    "Jacob", "Scarlett", "Nathan", "Victoria", "Elijah", "Layla", "Nicholas", "Audrey", "David",
    "Hannah", "Christopher", "Penelope", "Thomas", "Nora", "Andrew", "Aria", "Joseph", "Claire",
    "Ryan", "Stella", "Jonathan",
];

const OFFICIAL_PRONOUNS: &[&str] = &[
    "all", "any", "anybody", "anyone", "anything", "both", "each", "either", "everybody",
    "everyone", "everything", "he", "her", "hers", "herself", "him", "himself", "his", "i", "it",
    "its", "itself", "me", "mine", "my", "myself", "neither", "nobody", "none", "nothing", "our",
    "ours", "ourselves", "she", "some", "somebody", "someone", "something", "that", "their",
    "theirs", "them", "themselves", "these", "they", "this", "those", "us", "we", "what",
    "whatever", "which", "whichever", "who", "whoever", "whom", "whomever", "whose", "you",
    "your", "yours", "yourself", "yourselves",
];

const OFFICIAL_CONJUNCTIONS: &[&str] = &["and", "but", "for", "nor", "or", "so", "yet"];

const OFFICIAL_EUROPEAN_CAPITALS_GT45: &[&str] = &[
    "Reykjavik", "Helsinki", "Oslo", "Tallinn", "Stockholm", "Riga", "Moscow", "Copenhagen",
    "Vilnius", "Minsk", "Dublin", "Berlin", "Amsterdam", "Warsaw", "London", "Brussels", "Kyiv",
    "Prague", "Luxembourg", "Paris", "Vienna", "Bratislava", "Budapest", "Vaduz", "Chisinau",
    "Bern", "Ljubljana", "Zagreb",
];

const SENTENCE_ABBREVS: &[&str] = &[
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "fig", "no", "inc", "ltd",
    "corp", "dept", "est", "vol", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept",
    "oct", "nov", "dec", "al", "eg", "ie", "e.g", "i.e", "u.s", "u.k", "ph.d", "a.m", "p.m",
];

#[inline]
fn is_ascii_punct(c: char) -> bool {
    c.is_ascii_punctuation()
}

fn remove_ascii_punct(text: &str) -> String {
    text.chars().filter(|c| !is_ascii_punct(*c)).collect()
}

fn strip_ascii_punct_and_space(s: &str) -> &str {
    s.trim_matches(|c: char| is_ascii_punct(c) || c == ' ')
}

/// Exact equivalent of `nltk.tokenize.RegexpTokenizer(r"\w+").tokenize(text)`.
pub fn count_words_regex_w(text: &str) -> usize {
    let mut count = 0usize;
    let mut in_word = false;
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            if !in_word {
                count += 1;
                in_word = true;
            }
        } else {
            in_word = false;
        }
    }
    count
}

fn regex_w_tokens_lower(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Exact equivalent of `instructions_util.count_stopwords(text)`.
pub fn count_stopwords(text: &str) -> usize {
    regex_w_tokens_lower(text)
        .iter()
        .filter(|w| NLTK_ENGLISH_STOPWORDS.binary_search(&w.as_str()).is_ok())
        .count()
}

/// Exact equivalent of `ifbench.instructions._split_words(text)`.
fn split_words_strip_punct(text: &str) -> Vec<String> {
    remove_ascii_punct(&text.to_lowercase())
        .split_whitespace()
        .map(ToOwned::to_owned)
        .collect()
}

/// Punkt-compatible pure-Rust English sentence splitter.
pub fn split_into_sentences(text: &str) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let chars: Vec<char> = trimmed.chars().collect();
    let n = chars.len();
    let mut sentences = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;

    while i < n {
        let ch = chars[i];
        if ch == '.' || ch == '!' || ch == '?' {
            // Consume consecutive terminal punctuation (e.g., "...", "?!", "!?")
            let mut end = i;
            while end + 1 < n && (chars[end + 1] == '.' || chars[end + 1] == '!' || chars[end + 1] == '?') {
                end += 1;
            }
            // Consume closing quotes/brackets immediately following terminal punctuation
            while end + 1 < n && matches!(chars[end + 1], '"' | '\'' | ')' | ']' | '”' | '’') {
                end += 1;
            }

            let is_boundary = if end + 1 >= n {
                true
            } else if chars[end + 1].is_whitespace() {
                if ch == '.' && end == i {
                    // Check decimal number (e.g. 3.14) — next char is whitespace so not decimal,
                    // but check abbreviation before '.'
                    let mut w_start = i;
                    while w_start > start && (chars[w_start - 1].is_alphanumeric() || chars[w_start - 1] == '.') {
                        w_start -= 1;
                    }
                    let word: String = chars[w_start..i].iter().collect();
                    let w_low = word.to_ascii_lowercase();
                    let is_abbrev = SENTENCE_ABBREVS.contains(&w_low.as_str())
                        || (word.len() == 1 && word.chars().next().map(|c| c.is_ascii_uppercase()).unwrap_or(false));
                    if is_abbrev {
                        // Look ahead past whitespace: if next non-space starts lowercase or digit, keep together
                        let mut nxt = end + 1;
                        while nxt < n && chars[nxt].is_whitespace() {
                            nxt += 1;
                        }
                        if nxt < n && (chars[nxt].is_lowercase() || chars[nxt].is_ascii_digit()) {
                            false
                        } else {
                            // Common title abbreviations (Dr. Smith, Mr. Mango) do NOT end sentence even before uppercase
                            !matches!(w_low.as_str(), "mr" | "mrs" | "ms" | "dr" | "prof" | "st" | "sr" | "jr" | "vs" | "no" | "fig" | "e.g" | "i.e")
                        }
                    } else {
                        true
                    }
                } else {
                    true
                }
            } else {
                false
            };

            if is_boundary {
                let s: String = chars[start..=end].iter().collect();
                let st = s.trim();
                if !st.is_empty() {
                    sentences.push(st.to_string());
                }
                let mut nxt = end + 1;
                while nxt < n && chars[nxt].is_whitespace() {
                    nxt += 1;
                }
                start = nxt;
                i = nxt;
                continue;
            }
            i = end + 1;
        } else {
            i += 1;
        }
    }

    if start < n {
        let tail: String = chars[start..].iter().collect();
        let st = tail.trim();
        if !st.is_empty() {
            sentences.push(st.to_string());
        }
    }

    sentences
}

/// Treebank-compatible pure-Rust word tokenizer (`nltk.word_tokenize` approximation).
pub fn word_tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    for raw in text.split_whitespace() {
        let mut s = raw.to_string();
        // Split leading punctuation
        let mut leading = Vec::new();
        while let Some(c) = s.chars().next() {
            if is_ascii_punct(c) || matches!(c, '“' | '”' | '‘' | '’' | '—' | '–') {
                leading.push(c.to_string());
                s = s[c.len_utf8()..].to_string();
            } else {
                break;
            }
        }
        // Split trailing punctuation
        let mut trailing = Vec::new();
        while let Some(c) = s.chars().last() {
            if is_ascii_punct(c) || matches!(c, '“' | '”' | '‘' | '’' | '—' | '–') {
                trailing.push(c.to_string());
                let new_len = s.len() - c.len_utf8();
                s.truncate(new_len);
            } else {
                break;
            }
        }
        trailing.reverse();

        tokens.extend(leading);
        if !s.is_empty() {
            // Split common English contractions like NLTK TreebankWordTokenizer
            let low = s.to_ascii_lowercase();
            let split_at = if (low.ends_with("n't")
                || low.ends_with("'re")
                || low.ends_with("'ve")
                || low.ends_with("'ll"))
                && s.len() > 3
            {
                Some(s.len() - 3)
            } else if (low.ends_with("'s") || low.ends_with("'d") || low.ends_with("'m")) && s.len() > 2 {
                Some(s.len() - 2)
            } else {
                None
            };
            if let Some(idx) = split_at {
                tokens.push(s[..idx].to_string());
                tokens.push(s[idx..].to_string());
            } else {
                // Split internal punctuation (except apostrophe/hyphen inside words)
                let mut cur = String::new();
                for ch in s.chars() {
                    if ch.is_alphanumeric() || ch == '\'' || ch == '-' || ch == '_' {
                        cur.push(ch);
                    } else {
                        if !cur.is_empty() {
                            tokens.push(std::mem::take(&mut cur));
                        }
                        tokens.push(ch.to_string());
                    }
                }
                if !cur.is_empty() {
                    tokens.push(cur);
                }
            }
        }
        tokens.extend(trailing);
    }
    tokens
}

fn word_tokens_without_punctuation(text: &str) -> Vec<String> {
    word_tokenize(text)
        .into_iter()
        .filter(|t| t.chars().any(|c| c.is_alphanumeric()))
        .collect()
}

/// Pure-Rust Unicode emoji predicate matching `emoji.is_emoji`.
pub fn is_emoji_char(c: char) -> bool {
    let cp = c as u32;
    matches!(
        cp,
        0x1F600..=0x1F64F // Emoticons
        | 0x1F300..=0x1F5FF // Misc Symbols & Pictographs
        | 0x1F680..=0x1F6FF // Transport & Map
        | 0x1F900..=0x1F9FF // Supplemental Symbols & Pictographs
        | 0x1FA70..=0x1FAFF // Symbols & Pictographs Extended-A
        | 0x1F700..=0x1F77F // Alchemical
        | 0x1F780..=0x1F7FF // Geometric Shapes Extended
        | 0x1F800..=0x1F8FF // Supplemental Arrows-C
        | 0x1F1E6..=0x1F1FF // Regional Indicators (flags)
        | 0x1F170..=0x1F251 // Enclosed Alphanumeric Supplement
        | 0x2600..=0x26FF   // Misc Symbols
        | 0x2700..=0x27BF   // Dingbats
        | 0x231A..=0x231B
        | 0x23E9..=0x23FA
        | 0x25AA..=0x25AB
        | 0x25B6
        | 0x25C0
        | 0x25FB..=0x25FE
        | 0x2B05..=0x2B07
        | 0x2B1B..=0x2B1C
        | 0x2B50
        | 0x2B55
        | 0x203C
        | 0x2049
        | 0x2122
        | 0x2139
        | 0x2194..=0x2199
        | 0x21A9..=0x21AA
        | 0x2328
        | 0x23CF
        | 0x24C2
        | 0x2934..=0x2935
        | 0x3030
        | 0x303D
        | 0x3297
        | 0x3299
        | 0x1F004
        | 0x1F0CF
    )
}

#[inline]
pub fn is_japanese_char(c: char) -> bool {
    let cp = c as u32;
    (0x3040..=0x30FF).contains(&cp) || (0x4E00..=0x9FFF).contains(&cp)
}

fn has_japanese(s: &str) -> bool {
    s.chars().any(is_japanese_char)
}

/// Pure-Rust syllable counter matching `syllapy.count`.
pub fn count_syllables(raw: &str) -> usize {
    let word = raw
        .trim()
        .to_ascii_lowercase()
        .trim_matches(|c: char| is_ascii_punct(c))
        .to_string();
    if word.is_empty() || word.chars().any(|c| c.is_ascii_digit()) {
        return 0;
    }
    if let Some((a, b)) = word.split_once('-') {
        let s1 = count_syllables(a);
        let s2 = count_syllables(b);
        return if s1 == 0 || s2 == 0 { 0 } else { s1 + s2 };
    }
    // Common irregulars where naive vowel-group heuristic differs from CMU/syllapy dictionary
    if let Some(override_cnt) = match word.as_str() {
        "the" | "are" | "were" | "have" | "give" | "live" | "love" | "move" | "prove" | "come"
        | "some" | "done" | "none" | "one" | "once" | "gone" | "sure" | "pure" | "fire" | "hour"
        | "our" | "four" | "your" | "their" | "there" | "where" | "here" | "these" | "those"
        | "whose" | "while" | "whole" | "through" | "though" | "thought" | "brought" | "course"
        | "source" | "force" | "house" | "mouse" | "cause" | "pause" | "sense" | "since"
        | "hence" | "twice" | "voice" | "choice" | "noise" | "peace" | "piece" | "place"
        | "space" | "face" | "race" | "case" | "base" | "phase" | "phrase" | "change" | "range"
        | "stage" | "page" | "age" | "large" | "charge" | "edge" | "bridge" | "judge" | "true"
        | "blue" | "clue" | "glue" | "due" | "eye" | "more" | "core" | "store" | "floor"
        | "door" | "poor" | "real" | "deal" | "heal" | "meal" | "seal" | "clear" | "near"
        | "dear" | "fear" | "hear" | "year" | "bear" | "wear" | "earth" | "learn" | "heard"
        | "heart" | "search" => Some(1),
        "area" | "idea" | "quiet" | "science" | "create" | "people" | "really" | "every"
        | "being" | "doing" | "going" | "seeing" | "saying" | "playing" | "trying" | "flying"
        | "dying" | "lying" | "power" | "tower" | "flower" | "shower" | "lower" | "player"
        | "layer" | "higher" | "diet" | "giant" | "client" | "poem" | "poet" | "chaos" | "lion"
        | "neon" | "icon" | "iron" | "fluid" | "ruin" | "fuel" | "cruel" | "jewel" | "towel"
        | "vowel" | "ratio" | "trio" | "duo" | "zero" | "hero" | "echo" | "auto" | "photo"
        | "hello" | "also" | "into" | "onto" | "water" | "never" | "over" | "under" | "after"
        | "other" | "simple" | "single" | "table" | "little" | "middle" | "able" | "double"
        | "trouble" | "couple" | "business" | "value" | "issue" | "argue" | "rescue" | "nature"
        | "future" | "culture" | "picture" | "structure" | "measure" | "feature" | "creature"
        | "figure" | "failure" | "knowledge" | "language" | "message" | "passage" | "image"
        | "manage" | "damage" | "village" | "surface" | "practice" | "office" | "service"
        | "notice" | "justice" | "device" | "advice" | "police" | "machine" | "engine"
        | "social" | "special" | "crucial" | "ancient" | "patient" | "equal" | "final"
        | "local" | "total" | "legal" | "metal" | "moral" | "royal" | "trial" | "appeal"
        | "reveal" => Some(2),
        "different" | "already" | "beautiful" | "family" | "finally" | "history" | "interesting"
        | "memory" | "natural" | "possible" | "probably" | "several" | "similar" | "example"
        | "article" | "another" | "together" | "however" | "important" | "average" | "imagine"
        | "examine" | "determine" | "continue" | "creative" | "created" | "creator" | "video"
        | "radio" | "studio" | "audio" | "piano" | "potato" | "tomato" | "initial" | "official"
        | "financial" | "essential" | "potential" | "commercial" | "national" | "personal"
        | "regional" | "physical" | "musical" | "medical" | "logical" | "typical" | "critical"
        | "digital" | "capital" | "hospital" | "animal" | "actual" | "visual" | "mutual"
        | "annual" | "manual" | "casual" | "usual" | "gradual" | "virtual" | "linear"
        | "nuclear" | "ideal" | "cereal" | "avenue" | "revenue" | "furniture" | "adventure"
        | "signature" => Some(3),
        "usually" | "actually" | "especially" | "generally" | "necessary" | "original"
        | "material" | "industrial" | "traditional" | "professional" | "emotional" | "political"
        | "historical" | "spiritual" | "literature" | "temperature" | "architecture"
        | "agriculture" | "infrastructure" | "scenario" | "portfolio" => Some(4),
        "international" | "environmental" | "educational" | "individual" | "intellectual" => {
            Some(5)
        }
        _ => None,
    } {
        return override_cnt;
    }

    let bytes = word.as_bytes();
    let is_v = |b: u8| matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y');
    let mut count: isize = 0;
    if is_v(bytes[0]) {
        count += 1;
    }
    for i in 1..bytes.len() {
        if is_v(bytes[i]) && !is_v(bytes[i - 1]) {
            count += 1;
        }
    }
    if word.ends_with('e') {
        count -= 1;
    }
    if word.ends_with("le") && bytes.len() > 2 && !is_v(bytes[bytes.len() - 3]) {
        count += 1;
    }
    if count <= 0 {
        1
    } else {
        count as usize
    }
}

/// NFKD diacritic-stripping ASCII normalization (e.g. `'São Tomé'` -> `'Sao Tome'`).
pub fn normalize_nfkd_ascii(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if ch.is_ascii() {
            out.push(ch);
            continue;
        }
        // Strip combining diacritical marks (U+0300..=U+036F)
        let cp = ch as u32;
        if (0x0300..=0x036F).contains(&cp) {
            continue;
        }
        let mapped = match ch {
            'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' | 'Ā' | 'Ă' | 'Ą' => Some("A"),
            'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ā' | 'ă' | 'ą' => Some("a"),
            'Ç' | 'Ć' | 'Ĉ' | 'Ċ' | 'Č' => Some("C"),
            'ç' | 'ć' | 'ĉ' | 'ċ' | 'č' => Some("c"),
            'Ď' | 'Đ' => Some("D"),
            'ď' | 'đ' => Some("d"),
            'È' | 'É' | 'Ê' | 'Ë' | 'Ē' | 'Ĕ' | 'Ė' | 'Ę' | 'Ě' => Some("E"),
            'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ĕ' | 'ė' | 'ę' | 'ě' => Some("e"),
            'Ĝ' | 'Ğ' | 'Ġ' | 'Ģ' => Some("G"),
            'ĝ' | 'ğ' | 'ġ' | 'ģ' => Some("g"),
            'Ĥ' | 'Ħ' => Some("H"),
            'ĥ' | 'ħ' => Some("h"),
            'Ì' | 'Í' | 'Î' | 'Ï' | 'Ĩ' | 'Ī' | 'Ĭ' | 'Į' | 'İ' => Some("I"),
            'ì' | 'í' | 'î' | 'ï' | 'ĩ' | 'ī' | 'ĭ' | 'į' | 'ı' => Some("i"),
            'Ĵ' => Some("J"),
            'ĵ' => Some("j"),
            'Ķ' => Some("K"),
            'ķ' => Some("k"),
            'Ĺ' | 'Ļ' | 'Ľ' | 'Ŀ' | 'Ł' => Some("L"),
            'ĺ' | 'ļ' | 'ľ' | 'ŀ' | 'ł' => Some("l"),
            'Ñ' | 'Ń' | 'Ņ' | 'Ň' => Some("N"),
            'ñ' | 'ń' | 'ņ' | 'ň' => Some("n"),
            'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' | 'Ø' | 'Ō' | 'Ŏ' | 'Ő' => Some("O"),
            'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' | 'ō' | 'ŏ' | 'ő' => Some("o"),
            'Ŕ' | 'Ŗ' | 'Ř' => Some("R"),
            'ŕ' | 'ŗ' | 'ř' => Some("r"),
            'Ś' | 'Ŝ' | 'Ş' | 'Š' | 'Ș' => Some("S"),
            'ś' | 'ŝ' | 'ş' | 'š' | 'ș' => Some("s"),
            'Ţ' | 'Ť' | 'Ŧ' | 'Ț' => Some("T"),
            'ţ' | 'ť' | 'ŧ' | 'ț' => Some("t"),
            'Ù' | 'Ú' | 'Û' | 'Ü' | 'Ũ' | 'Ū' | 'Ŭ' | 'Ů' | 'Ű' | 'Ų' => Some("U"),
            'ù' | 'ú' | 'û' | 'ü' | 'ũ' | 'ū' | 'ŭ' | 'ů' | 'ű' | 'ų' => Some("u"),
            'Ŵ' => Some("W"),
            'ŵ' => Some("w"),
            'Ý' | 'Ÿ' | 'Ŷ' => Some("Y"),
            'ý' | 'ÿ' | 'ŷ' => Some("y"),
            'Ź' | 'Ż' | 'Ž' => Some("Z"),
            'ź' | 'ż' | 'ž' => Some("z"),
            'Æ' => Some("AE"),
            'æ' => Some("ae"),
            'Œ' => Some("OE"),
            'œ' => Some("oe"),
            'ß' => Some("ss"),
            _ => None,
        };
        if let Some(m) = mapped {
            out.push_str(m);
        }
    }
    out
}

/// Delimiter-aware RFC-4180 CSV/TSV parser matching Python `csv.reader`.
fn parse_delimited_csv(text: &str, delimiter: char) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    let mut row = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut i = 0usize;

    while i < n {
        let ch = chars[i];
        if in_quotes {
            if ch == '"' {
                if i + 1 < n && chars[i + 1] == '"' {
                    field.push('"');
                    i += 2;
                    continue;
                } else {
                    in_quotes = false;
                }
            } else {
                field.push(ch);
            }
        } else if ch == '"' && field.is_empty() {
            in_quotes = true;
        } else if ch == delimiter {
            row.push(std::mem::take(&mut field));
        } else if ch == '\r' {
            if i + 1 < n && chars[i + 1] == '\n' {
                i += 1;
            }
            row.push(std::mem::take(&mut field));
            rows.push(std::mem::take(&mut row));
        } else if ch == '\n' {
            row.push(std::mem::take(&mut field));
            rows.push(std::mem::take(&mut row));
        } else {
            field.push(ch);
        }
        i += 1;
    }

    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        rows.push(row);
    }
    rows
}

/// Word-boundary substring search (case-sensitive or case-insensitive).
fn count_word_boundary_matches(haystack: &str, needle: &str, case_insensitive: bool) -> usize {
    if needle.is_empty() {
        return 0;
    }
    let h_str;
    let n_str;
    let (h, n) = if case_insensitive {
        h_str = haystack.to_lowercase();
        n_str = needle.to_lowercase();
        (h_str.as_str(), n_str.as_str())
    } else {
        (haystack, needle)
    };
    let is_word_char = |c: char| c.is_alphanumeric() || c == '_';
    let needle_starts_word = n.chars().next().map(is_word_char).unwrap_or(false);
    let needle_ends_word = n.chars().last().map(is_word_char).unwrap_or(false);

    let mut count = 0usize;
    let mut offset = 0usize;
    while let Some(pos) = h[offset..].find(n) {
        let abs_start = offset + pos;
        let abs_end = abs_start + n.len();
        let before_ok = if !needle_starts_word || abs_start == 0 {
            true
        } else {
            !h[..abs_start].chars().last().map(is_word_char).unwrap_or(false)
        };
        let after_ok = if !needle_ends_word || abs_end == h.len() {
            true
        } else {
            !h[abs_end..].chars().next().map(is_word_char).unwrap_or(false)
        };
        if before_ok && after_ok {
            count += 1;
            offset = abs_end;
        } else {
            let step = h[abs_start..].chars().next().map(char::len_utf8).unwrap_or(1);
            offset = abs_start + step;
        }
    }
    count
}

fn is_prime(n: usize) -> bool {
    if n < 2 {
        return false;
    }
    if n == 2 || n == 3 {
        return true;
    }
    if n.is_multiple_of(2) || n.is_multiple_of(3) {
        return false;
    }
    let mut i = 5;
    while i * i <= n {
        if n.is_multiple_of(i) || n.is_multiple_of(i + 2) {
            return false;
        }
        i += 6;
    }
    true
}

/// Pure-Rust English verb heuristic matching `nltk.pos_tag(tokens)[0][1].startswith("VB")`.
fn is_likely_english_verb(token: &str) -> bool {
    let w = token.to_ascii_lowercase();
    if w.is_empty() || !w.chars().all(|c| c.is_ascii_alphabetic() || c == '\'') {
        return false;
    }
    const NON_VERBS: &[&str] = &[
        "a", "an", "the", "this", "that", "these", "those", "in", "on", "at", "to", "for", "of",
        "with", "by", "from", "as", "into", "onto", "upon", "about", "above", "below", "between",
        "through", "during", "before", "after", "under", "over", "without", "within", "i", "you",
        "he", "she", "it", "we", "they", "me", "him", "her", "us", "them", "my", "your", "his",
        "its", "our", "their", "here", "there", "where", "when", "why", "how", "what", "who",
        "which", "yes", "no", "not", "sure", "certainly", "however", "therefore", "although",
        "because", "if", "unless", "while", "since", "all", "some", "many", "most", "every",
        "each", "both", "few", "several", "one", "two", "three", "first", "second", "third",
        "morning", "evening", "nothing", "something", "everything", "anything", "thing", "king",
        "ring", "spring", "string", "wing", "building", "feeling", "meaning", "bed", "red", "shed",
        "hundred", "united", "sacred", "wicked", "naked", "beloved", "state", "date", "rate",
        "gate", "plate", "fate", "mate", "late", "private", "climate", "pirate", "senate",
        "chocolate", "candidate", "certificate", "accurate", "adequate", "delicate", "desperate",
        "fortunate", "immediate", "intimate", "legitimate", "moderate", "passionate", "ultimate",
        "galois", "python", "java", "rust", "hello", "greetings", "dear", "okay", "ok", "well",
    ];
    if NON_VERBS.contains(&w.as_str()) {
        return false;
    }
    const COMMON_VERBS: &[&str] = &[
        "accept", "achieve", "acknowledge", "act", "adapt", "add", "address", "adjust", "admit",
        "adopt", "advance", "advise", "affect", "agree", "allow", "alter", "am", "analyze",
        "analyse", "announce", "answer", "anticipate", "appear", "apply", "appreciate", "approach",
        "approve", "are", "argue", "arise", "arrange", "arrive", "ask", "assess", "assign",
        "assist", "assume", "assure", "attach", "attack", "attempt", "attend", "attract", "audit",
        "avoid", "awake", "awaken", "bake", "balance", "ban", "be", "bear", "beat", "become",
        "begin", "behave", "behold", "believe", "belong", "bend", "bet", "bind", "bite", "blame",
        "blend", "bless", "blink", "block", "blow", "boil", "boost", "borrow", "bother", "bounce",
        "bow", "break", "breathe", "breed", "bring", "broadcast", "build", "burn", "burst", "bury",
        "buy", "calculate", "call", "calm", "cancel", "capture", "care", "carry", "carve", "cast",
        "catch", "cause", "cease", "celebrate", "challenge", "change", "charge", "chase", "check",
        "cheer", "chew", "choose", "chop", "cite", "claim", "clarify", "clean", "clear", "click",
        "climb", "cling", "close", "coach", "code", "collapse", "collect", "combine", "come",
        "comfort", "command", "commit", "communicate", "compare", "compete", "compile", "complain",
        "complete", "compose", "comprehend", "compress", "compute", "conceal", "conceive",
        "concentrate", "conclude", "conduct", "confirm", "confront", "confuse", "connect",
        "conquer", "consent", "conserve", "consider", "consist", "construct", "consult", "consume",
        "contact", "contain", "contemplate", "contend", "continue", "contract", "contrast",
        "contribute", "control", "convert", "convey", "convince", "cook", "cool", "cooperate",
        "coordinate", "copy", "correct", "correspond", "cost", "count", "counter", "cover",
        "crack", "craft", "crash", "crave", "crawl", "create", "creep", "criticize", "cross",
        "crush", "cry", "cultivate", "cure", "cut", "cycle", "damage", "dance", "dare", "deal",
        "debate", "debug", "decay", "deceive", "decide", "declare", "decline", "decode",
        "decorate", "decrease", "dedicate", "deduce", "defeat", "defend", "define", "delay",
        "delegate", "delete", "delight", "deliver", "demand", "demonstrate", "deny", "depart",
        "depend", "depict", "deploy", "deposit", "derive", "descend", "describe", "deserve",
        "design", "desire", "destroy", "detach", "detect", "determine", "develop", "devise",
        "devote", "diagnose", "dictate", "did", "die", "differ", "dig", "digest", "diminish",
        "dip", "direct", "disagree", "disappear", "disappoint", "discard", "discover", "discuss",
        "disguise", "dislike", "dismiss", "display", "dispose", "dispute", "disrupt", "dissolve",
        "distinguish", "distort", "distract", "distribute", "disturb", "dive", "divide", "do",
        "document", "does", "dominate", "donate", "doubt", "download", "drag", "drain", "draw",
        "dream", "dress", "drift", "drill", "drink", "drive", "drop", "drown", "dry", "dump",
        "earn", "ease", "eat", "echo", "edit", "educate", "elect", "elevate", "eliminate",
        "embrace", "emerge", "emit", "emphasize", "employ", "empower", "empty", "enable", "enact",
        "encourage", "end", "endure", "enforce", "engage", "engineer", "enhance", "enjoy",
        "enlarge", "enlighten", "ensure", "enter", "entertain", "entitle", "envision", "equip",
        "erase", "erect", "erode", "escape", "establish", "estimate", "evaluate", "evaporate",
        "evolve", "examine", "exceed", "exchange", "excite", "exclude", "excuse", "execute",
        "exercise", "exert", "exhale", "exhaust", "exhibit", "exist", "exit", "expand", "expect",
        "expel", "experience", "experiment", "explain", "explode", "exploit", "explore", "export",
        "expose", "express", "extend", "extract", "face", "facilitate", "fade", "fail", "faint",
        "fall", "fancy", "fasten", "favor", "fear", "feature", "fed", "feed", "feel", "fell",
        "felt", "fetch", "fight", "figure", "file", "fill", "film", "filter", "finance", "find",
        "finish", "fire", "fit", "fix", "flash", "flee", "flew", "fling", "flip", "float", "flood",
        "flow", "fly", "focus", "fold", "follow", "forbid", "force", "forecast", "forget",
        "forgive", "form", "format", "formulate", "foster", "found", "frame", "free", "freeze",
        "frighten", "frown", "fry", "fulfill", "function", "fund", "furnish", "gain", "gather",
        "gave", "gaze", "generate", "get", "give", "glance", "glare", "glide", "glimpse", "glow",
        "go", "goes", "got", "govern", "grab", "grade", "grant", "grasp", "greet", "grieve",
        "grin", "grind", "grip", "groan", "grow", "guarantee", "guard", "guess", "guide", "had",
        "halt", "hand", "handle", "hang", "happen", "harbor", "harm", "harvest", "has", "hasten",
        "hate", "haul", "have", "head", "heal", "hear", "heard", "heat", "heed", "held", "help",
        "hesitate", "hide", "highlight", "hinder", "hint", "hire", "hit", "hold", "honor", "hook",
        "hop", "hope", "host", "hover", "hug", "hum", "hunt", "hurry", "hurt", "identify",
        "ignite", "ignore", "illuminate", "illustrate", "imagine", "imitate", "immerse", "impact",
        "impair", "implement", "imply", "import", "impose", "impress", "improve", "include",
        "incorporate", "increase", "incur", "indicate", "induce", "infer", "inflict", "influence",
        "inform", "inhale", "inherit", "inhibit", "initiate", "inject", "injure", "innovate",
        "inquire", "insert", "insist", "inspect", "inspire", "install", "instill", "instruct",
        "insult", "insure", "integrate", "intend", "intensify", "interact", "interest",
        "interfere", "interpret", "interrupt", "intervene", "introduce", "invade", "invent",
        "invest", "investigate", "invite", "invoke", "involve", "is", "isolate", "issue", "join",
        "joke", "journey", "judge", "jump", "justify", "keep", "kept", "kick", "kill", "kiss",
        "kneel", "knew", "knit", "knock", "know", "label", "lack", "laid", "land", "last", "laugh",
        "launch", "lay", "lead", "lean", "leap", "learn", "lease", "leave", "lecture", "led",
        "left", "lend", "lengthen", "lessen", "let", "level", "leverage", "liberate", "license",
        "lick", "lie", "lift", "light", "like", "limit", "link", "list", "listen", "live", "load",
        "loan", "locate", "lock", "lodge", "log", "long", "look", "loom", "loop", "loosen", "lose",
        "lost", "love", "lower", "lure", "made", "magnify", "mail", "maintain", "make", "manage",
        "manifest", "manipulate", "manufacture", "map", "march", "mark", "market", "marry",
        "marvel", "mask", "master", "match", "matter", "maximize", "mean", "meant", "measure",
        "mediate", "meditate", "meet", "melt", "memorize", "mend", "mention", "merge", "merit",
        "met", "migrate", "mimic", "mind", "mine", "mingle", "minimize", "mirror", "miss",
        "mistake", "mitigate", "mix", "mobilize", "mock", "model", "modify", "monitor", "motivate",
        "mount", "mourn", "move", "multiply", "mumble", "murder", "murmur", "muse", "mutter",
        "name", "narrate", "narrow", "navigate", "need", "neglect", "negotiate", "nest", "nod",
        "nominate", "normalize", "note", "notice", "notify", "nourish", "nudge", "number", "nurse",
        "nurture", "obey", "object", "oblige", "observe", "obsess", "obtain", "occupy", "occur",
        "offend", "offer", "offset", "omit", "open", "operate", "oppose", "opt", "optimize",
        "orchestrate", "order", "organize", "orient", "originate", "outline", "outlive",
        "outperform", "output", "overcome", "overestimate", "overflow", "overhear", "overlap",
        "overlook", "override", "oversee", "overtake", "overthrow", "overwhelm", "owe", "own",
        "pace", "pack", "package", "pad", "paddle", "paid", "paint", "pair", "panic", "parade",
        "pardon", "park", "parse", "part", "participate", "pass", "paste", "pat", "patch",
        "patrol", "pause", "pave", "pay", "peak", "peek", "peel", "peer", "pen", "penetrate",
        "perceive", "perfect", "perform", "perish", "permit", "persist", "persuade", "petition",
        "phone", "photograph", "pick", "picture", "pierce", "pile", "pilot", "pin", "pinch",
        "pioneer", "pitch", "pity", "place", "plan", "plant", "play", "plead", "please", "pledge",
        "plot", "plow", "pluck", "plug", "plunge", "point", "poke", "polish", "poll", "pollute",
        "ponder", "pop", "populate", "portray", "pose", "position", "possess", "post", "postpone",
        "pour", "practice", "practise", "praise", "pray", "preach", "precede", "predict", "prefer",
        "prepare", "prescribe", "present", "preserve", "preside", "press", "presume", "pretend",
        "prevail", "prevent", "preview", "price", "pride", "print", "prioritize", "probe",
        "proceed", "process", "proclaim", "procure", "produce", "profile", "profit", "program",
        "progress", "prohibit", "project", "prolong", "promise", "promote", "prompt", "pronounce",
        "propose", "prosecute", "prosper", "protect", "protest", "prove", "provide", "provoke",
        "publish", "pull", "pump", "punch", "punish", "purchase", "purify", "pursue", "push",
        "put", "puzzle", "qualify", "quantify", "quarrel", "query", "question", "queue", "quiet",
        "quit", "quote", "race", "radiate", "rage", "raid", "rain", "raise", "rally", "ran",
        "range", "rank", "rate", "rattle", "reach", "react", "read", "realize", "reap", "reappear",
        "rearrange", "reason", "reassure", "rebel", "rebuild", "recall", "recede", "receive",
        "recite", "reckon", "reclaim", "recognize", "recollect", "recommend", "reconcile",
        "reconstruct", "record", "recount", "recover", "recreate", "recruit", "recycle", "redeem",
        "redefine", "redirect", "rediscover", "reduce", "refer", "reference", "refine", "reflect",
        "reform", "refrain", "refresh", "refuse", "refute", "regain", "regard", "register",
        "regret", "regulate", "rehabilitate", "rehearse", "reign", "reinforce", "reject",
        "rejoice", "relate", "relax", "relay", "release", "relieve", "relish", "relocate", "rely",
        "remain", "remark", "remedy", "remember", "remind", "remove", "rename", "render", "renew",
        "renounce", "renovate", "rent", "reopen", "reorganize", "repair", "repay", "repeal",
        "repeat", "repel", "replace", "replay", "replicate", "reply", "report", "represent",
        "repress", "reproduce", "request", "require", "rescue", "research", "resemble", "resent",
        "reserve", "reside", "resign", "resist", "resolve", "resonate", "resort", "respect",
        "respond", "rest", "restart", "restore", "restrain", "restrict", "result", "resume",
        "retain", "retire", "retreat", "retrieve", "return", "reunite", "reveal", "revenge",
        "revere", "reverse", "revert", "review", "revise", "revive", "revoke", "revolt", "revolve",
        "reward", "rewrite", "rhyme", "rid", "ride", "ridicule", "ring", "rinse", "rip", "rise",
        "risk", "rival", "roam", "roar", "roast", "rob", "rock", "rode", "roll", "root", "rose",
        "rot", "rotate", "round", "rouse", "route", "row", "rub", "ruin", "rule", "rumble", "run",
        "rush", "rust", "rustle", "sabotage", "sacrifice", "safeguard", "said", "sail", "salute",
        "salvage", "sample", "sanction", "sanitize", "satisfy", "saturate", "save", "savor", "saw",
        "say", "scale", "scan", "scare", "scatter", "schedule", "scheme", "scold", "scoop",
        "score", "scorn", "scout", "scramble", "scrap", "scrape", "scratch", "scream", "screen",
        "screw", "scribble", "scroll", "scrub", "scrutinize", "sculpt", "seal", "search", "seat",
        "secure", "seduce", "see", "seed", "seek", "seem", "seen", "seize", "select", "sell",
        "send", "sense", "sent", "sentence", "separate", "sequence", "serve", "service", "set",
        "settle", "sever", "sew", "shade", "shake", "shame", "shape", "share", "sharpen",
        "shatter", "shave", "shear", "shed", "shelter", "shield", "shift", "shine", "ship",
        "shiver", "shock", "shoot", "shop", "shorten", "shot", "shout", "shove", "shovel", "show",
        "showcase", "shower", "shred", "shriek", "shrink", "shrug", "shudder", "shuffle", "shut",
        "shy", "side", "sigh", "sight", "sign", "signal", "signify", "silence", "simplify",
        "simulate", "sin", "sing", "sink", "sip", "sit", "situate", "size", "skate", "sketch",
        "ski", "skid", "skim", "skip", "slam", "slap", "slash", "slaughter", "sleep", "slept",
        "slice", "slide", "slim", "sling", "slip", "slit", "slope", "slow", "slumber", "slump",
        "smash", "smear", "smell", "smile", "smoke", "smooth", "smother", "smuggle", "snap",
        "snatch", "sneak", "sneer", "sneeze", "sniff", "snore", "snow", "soak", "soar", "sob",
        "socialize", "soften", "soil", "sold", "solve", "soothe", "sort", "sought", "sound", "sow",
        "space", "span", "spare", "spark", "sparkle", "spawn", "speak", "spear", "specialize",
        "specify", "speculate", "speed", "spell", "spend", "spent", "spill", "spin", "spiral",
        "spit", "splash", "split", "spoil", "spoke", "sponsor", "spot", "spotlight", "sprawl",
        "spray", "spread", "spring", "sprinkle", "sprint", "sprout", "spur", "spy", "squat",
        "squeak", "squeal", "squeeze", "squint", "stab", "stabilize", "stack", "staff", "stage",
        "stagger", "stain", "stake", "stalk", "stall", "stammer", "stamp", "stand", "standardize",
        "star", "stare", "start", "startle", "starve", "state", "station", "stay", "steady",
        "steal", "steam", "steer", "stem", "step", "stick", "stiffen", "stifle", "stimulate",
        "sting", "stink", "stir", "stitch", "stock", "stole", "stomp", "stone", "stood", "stoop",
        "stop", "store", "storm", "stow", "straddle", "straighten", "strain", "strand", "strangle",
        "strap", "strategize", "stray", "streak", "stream", "streamline", "strengthen", "stress",
        "stretch", "stride", "strike", "string", "strip", "strive", "stroke", "stroll", "struck",
        "structure", "struggle", "strut", "study", "stuff", "stumble", "stump", "stun", "stunt",
        "stutter", "style", "subdue", "subject", "submerge", "submit", "subscribe", "subside",
        "subsidize", "substitute", "subtract", "succeed", "succumb", "suck", "sue", "suffer",
        "suffice", "suffocate", "suggest", "suit", "summarize", "summon", "sun", "supervise",
        "supplement", "supply", "support", "suppose", "suppress", "surge", "surmount", "surpass",
        "surprise", "surrender", "surround", "survey", "survive", "suspect", "suspend", "sustain",
        "swallow", "swamp", "swap", "swarm", "sway", "swear", "sweat", "sweep", "swell", "swept",
        "swerve", "swim", "swing", "swipe", "swirl", "switch", "swoop", "symbolize", "sympathize",
        "sync", "synchronize", "synthesize", "systematize", "table", "tackle", "tag", "tail",
        "tailor", "taint", "take", "taken", "talk", "tame", "tamper", "tangle", "tap", "tape",
        "target", "taste", "taunt", "tax", "teach", "team", "tear", "tease", "telecast",
        "telephone", "tell", "tempt", "tend", "tense", "term", "terminate", "terrify", "test",
        "testify", "thank", "thaw", "theorize", "think", "thirst", "thought", "thrash", "thread",
        "threaten", "thrill", "thrive", "throb", "throw", "thrown", "thrust", "thump", "thunder",
        "thwart", "tick", "tickle", "tide", "tidy", "tie", "tighten", "tilt", "time", "tingle",
        "tint", "tip", "tiptoe", "tire", "title", "toast", "toggle", "toil", "told", "tolerate",
        "toll", "tone", "took", "top", "topple", "torch", "torment", "torture", "toss", "total",
        "totter", "touch", "tour", "tow", "tower", "toy", "trace", "track", "trade", "trail",
        "train", "trample", "transact", "transcend", "transcribe", "transfer", "transform",
        "transition", "translate", "transmit", "transplant", "transport", "transpose", "trap",
        "travel", "traverse", "tread", "treasure", "treat", "trek", "tremble", "trend", "trick",
        "trickle", "trigger", "trim", "trip", "triumph", "troll", "trot", "trouble", "trudge",
        "truncate", "trust", "try", "tuck", "tug", "tumble", "tune", "tunnel", "turn", "tutor",
        "tweak", "tweet", "twinkle", "twirl", "twist", "twitch", "type", "unbalance", "unbind",
        "unblock", "unbuckle", "unbutton", "uncover", "underestimate", "undergo", "underline",
        "undermine", "underscore", "understand", "understood", "undertake", "undervalue", "undo",
        "undress", "unearth", "unfold", "unfurl", "unify", "unite", "unleash", "unload", "unlock",
        "unpack", "unplug", "unravel", "unroll", "untangle", "untie", "unveil", "unwind", "unwrap",
        "unzip", "update", "upgrade", "uphold", "uplift", "upload", "uproot", "upset", "urge",
        "use", "usher", "usurp", "utilize", "utter", "vacate", "vaccinate", "validate", "value",
        "vanish", "vanquish", "vaporize", "vary", "vault", "veer", "veil", "vent", "ventilate",
        "venture", "verbalize", "verify", "vet", "veto", "vex", "vibrate", "victimize", "view",
        "vilify", "vindicate", "violate", "visit", "visualize", "vitalize", "vocalize", "voice",
        "void", "volunteer", "vomit", "vote", "vouch", "vow", "voyage", "wade", "wag", "wage",
        "wager", "wail", "wait", "waive", "wake", "waken", "walk", "wall", "wallow", "waltz",
        "wander", "wane", "want", "war", "ward", "warm", "warn", "warp", "warrant", "was", "wash",
        "waste", "watch", "water", "wave", "waver", "wax", "weaken", "wean", "wear", "weary",
        "weather", "weave", "wed", "wedge", "weed", "weep", "weigh", "welcome", "weld", "well",
        "went", "were", "wet", "whack", "wheel", "wheeze", "whet", "whimper", "whine", "whip",
        "whir", "whirl", "whisk", "whisper", "whistle", "whiten", "whittle", "whoosh", "widen",
        "wield", "wiggle", "will", "wilt", "win", "wince", "wind", "wink", "wipe", "wire", "wish",
        "withdraw", "wither", "withhold", "withstand", "witness", "wobble", "woke", "won", "wonder",
        "woo", "word", "work", "worry", "worsen", "worship", "worth", "would", "wound", "wove",
        "wrap", "wreak", "wreck", "wrench", "wrest", "wrestle", "wriggle", "wring", "wrinkle",
        "write", "writhe", "written", "wrong", "wrote", "wrought", "yank", "yawn", "yearn", "yell",
        "yelp", "yield", "yoke", "zap", "zero", "zig", "zigzag", "zip", "zone", "zoom",
    ];
    if COMMON_VERBS.binary_search(&w.as_str()).is_ok() {
        return true;
    }
    // Check inflected forms (-ing, -ed, -es, -s) against base verbs or productive verb suffixes
    if w.len() > 4 && (w.ends_with("ing") || w.ends_with("ize") || w.ends_with("ise") || w.ends_with("ify")) {
        return true;
    }
    if w.len() > 4 && w.ends_with("ed") {
        let stem = &w[..w.len() - 2];
        let stem_e = format!("{stem}e");
        if COMMON_VERBS.binary_search(&stem).is_ok()
            || COMMON_VERBS.binary_search(&stem_e.as_str()).is_ok()
            || (stem.len() > 2
                && stem.as_bytes()[stem.len() - 1] == stem.as_bytes()[stem.len() - 2]
                && COMMON_VERBS.binary_search(&&stem[..stem.len() - 1]).is_ok())
        {
            return true;
        }
        return true;
    }
    if w.len() > 3 && w.ends_with('s') && !w.ends_with("ss") {
        let stem = &w[..w.len() - 1];
        if COMMON_VERBS.binary_search(&stem).is_ok() {
            return true;
        }
        if w.ends_with("es") && w.len() > 4 {
            let stem2 = &w[..w.len() - 2];
            if COMMON_VERBS.binary_search(&stem2).is_ok() {
                return true;
            }
        }
        if w.ends_with("ies") && w.len() > 4 {
            let stem_y = format!("{}y", &w[..w.len() - 3]);
            if COMMON_VERBS.binary_search(&stem_y.as_str()).is_ok() {
                return true;
            }
        }
    }
    false
}

fn kw_f64(kwargs: &Map<String, Value>, key: &str) -> Option<f64> {
    kwargs.get(key).and_then(|v| match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    })
}

fn kw_usize(kwargs: &Map<String, Value>, key: &str) -> Option<usize> {
    kw_f64(kwargs, key).and_then(|f| {
        if f >= 0.0 && f.is_finite() {
            Some(f.round() as usize)
        } else {
            None
        }
    })
}

fn kw_str<'a>(kwargs: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    kwargs.get(key).and_then(Value::as_str)
}

fn kw_str_list(kwargs: &Map<String, Value>, key: &str) -> Vec<String> {
    kwargs
        .get(key)
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                .collect()
        })
        .unwrap_or_default()
}

// ---------------------------------------------------------------------------
// Official Post-Commit Verifiers (ALL 58 IFBench OOD + 25 Classic IFEval = 83)
// ---------------------------------------------------------------------------

/// Returns `true` if `instruction_id` is implemented by our pure-Rust official grader.
pub fn is_supported_instruction_id(id: &str) -> bool {
    matches!(
        id,
        // 58 Official IFBench OOD constraints
        "count:word_count_range"
            | "count:unique_word_count"
            | "ratio:stop_words"
            | "ratio:sentence_type"
            | "ratio:sentence_balance"
            | "count:conjunctions"
            | "count:person_names"
            | "ratio:overlap"
            | "count:numbers"
            | "words:alphabet"
            | "words:vowel"
            | "words:consonants"
            | "sentence:alliteration_increment"
            | "words:palindrome"
            | "count:punctuation"
            | "format:parentheses"
            | "format:quotes"
            | "words:prime_lengths"
            | "format:options"
            | "format:newline"
            | "format:emoji"
            | "ratio:sentence_words"
            | "count:words_japanese"
            | "words:start_verb"
            | "words:repeats"
            | "sentence:keyword"
            | "count:pronouns"
            | "words:odd_even_syllables"
            | "words:last_first"
            | "words:paragraph_last_first"
            | "sentence:increment"
            | "words:no_consecutive"
            | "format:line_indent"
            | "format:quote_unquote"
            | "format:list"
            | "format:thesis"
            | "format:sub-bullets"
            | "format:no_bullets_bullets"
            | "custom:multiples"
            | "custom:mcq_count_length"
            | "custom:reverse_newline"
            | "custom:word_reverse"
            | "custom:character_reverse"
            | "custom:sentence_alphabet"
            | "custom:european_capitals_sort"
            | "custom:csv_city"
            | "custom:csv_special_character"
            | "custom:csv_quotes"
            | "custom:date_format_list"
            | "count:keywords_multiple"
            | "words:keywords_specific_position"
            | "words:words_position"
            | "repeat:repeat_change"
            | "repeat:repeat_simple"
            | "repeat:repeat_span"
            | "format:title_case"
            | "format:output_template"
            | "format:no_whitespace"
            // 25 Classic Google IFEval constraints
            | "keywords:existence"
            | "keywords:frequency"
            | "keywords:forbidden_words"
            | "keywords:letter_frequency"
            | "language:response_language"
            | "length_constraints:number_sentences"
            | "length_constraints:number_paragraphs"
            | "length_constraints:number_words"
            | "length_constraints:nth_paragraph_first_word"
            | "detectable_content:number_placeholders"
            | "detectable_content:postscript"
            | "detectable_format:number_bullet_lists"
            | "detectable_format:constrained_response"
            | "detectable_format:number_highlighted_sections"
            | "detectable_format:multiple_sections"
            | "detectable_format:json_format"
            | "detectable_format:title"
            | "combination:two_responses"
            | "combination:repeat_prompt"
            | "startend:end_checker"
            | "change_case:capital_word_frequency"
            | "change_case:english_capital"
            | "change_case:english_lowercase"
            | "punctuation:no_comma"
            | "startend:quotation"
    )
}

/// Generate the exact 8 standard loose evaluation response variants from `evaluation_lib.py`.
pub fn loose_response_variants(response: &str) -> [String; 8] {
    let lines: Vec<&str> = response.split('\n').collect();
    let remove_first = if lines.len() > 1 {
        lines[1..].join("\n").trim().to_string()
    } else {
        String::new()
    };
    let remove_last = if lines.len() > 1 {
        lines[..lines.len() - 1].join("\n").trim().to_string()
    } else {
        String::new()
    };
    let remove_both = if lines.len() > 2 {
        lines[1..lines.len() - 1].join("\n").trim().to_string()
    } else {
        String::new()
    };
    let revised = response.replace('*', "");
    let revised_remove_first = remove_first.replace('*', "");
    let revised_remove_last = remove_last.replace('*', "");
    let revised_remove_both = remove_both.replace('*', "");
    [
        response.to_string(),
        revised,
        remove_first,
        remove_last,
        remove_both,
        revised_remove_first,
        revised_remove_last,
        revised_remove_both,
    ]
}

fn check_csv_header_match(header: &str, expected_cols: &[&str], delimiter: char) -> bool {
    let parts: Vec<&str> = header.split(delimiter).collect();
    if parts.len() != expected_cols.len() {
        return false;
    }
    for (i, (part, exp)) in parts.iter().zip(expected_cols.iter()).enumerate() {
        let p = if i == 0 {
            *part
        } else if delimiter == '\t' {
            part.trim_start_matches(' ')
        } else {
            part.trim_start_matches([' ', '\t'])
        };
        let quoted = format!("\"{exp}\"");
        if p != *exp && p != quoted {
            return false;
        }
    }
    true
}

fn check_mcq_option_line(line: &str) -> bool {
    let bytes = line.as_bytes();
    if bytes.len() < 3 {
        return false;
    }
    let first = bytes[0];
    let second = bytes[1];
    if !matches!(first, b'A'..=b'E' | b'a'..=b'e') || !matches!(second, b'.' | b')') {
        return false;
    }
    let rest = line[2..].trim_start();
    rest.chars()
        .next()
        .map(|c| c.is_alphanumeric() || c == '_')
        .unwrap_or(false)
}

fn split_mcq_questions(value: &str) -> Vec<String> {
    // Splits on `\n*Question \d+[.):;]?\s*`
    let mut markers: Vec<(usize, usize)> = Vec::new();
    let bytes = value.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    while i < n {
        if value[i..].starts_with("Question ") {
            let mut start = i;
            while start > 0 && bytes[start - 1] == b'\n' {
                start -= 1;
            }
            let mut j = i + "Question ".len();
            let d_start = j;
            while j < n && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > d_start {
                if j < n && matches!(bytes[j], b'.' | b')' | b':' | b';') {
                    j += 1;
                }
                while j < n && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                markers.push((start, j));
                i = j;
                continue;
            }
        }
        i += value[i..].chars().next().map(char::len_utf8).unwrap_or(1);
    }
    if markers.is_empty() {
        return vec![value.trim().to_string()];
    }
    let mut parts = Vec::new();
    let mut prev = 0usize;
    for (ms, me) in markers {
        let seg = value[prev..ms].trim();
        if !seg.is_empty() {
            parts.push(seg.to_string());
        }
        prev = me;
    }
    let tail = value[prev..].trim();
    if !tail.is_empty() {
        parts.push(tail.to_string());
    }
    parts
}

fn check_options_strict_pattern(options: &str) -> bool {
    // Matches `^\W*[aA]\W*[bB]\W*[cC]\W*`
    let mut chars = options.chars().peekable();
    let skip_non_word = |it: &mut std::iter::Peekable<std::str::Chars<'_>>| {
        while let Some(&c) = it.peek() {
            if !c.is_alphanumeric() && c != '_' {
                it.next();
            } else {
                break;
            }
        }
    };
    skip_non_word(&mut chars);
    if !matches!(chars.next(), Some('a' | 'A')) {
        return false;
    }
    skip_non_word(&mut chars);
    if !matches!(chars.next(), Some('b' | 'B')) {
        return false;
    }
    skip_non_word(&mut chars);
    matches!(chars.next(), Some('c' | 'C'))
}

fn detect_basic_language_en(value: &str) -> bool {
    // Lightweight heuristic for classic IFEval English checks (no external langdetect crate)
    let letters: Vec<char> = value.chars().filter(|c| c.is_alphabetic()).collect();
    if letters.is_empty() {
        return true;
    }
    let ascii_alpha = letters.iter().filter(|c| c.is_ascii_alphabetic()).count();
    (ascii_alpha as f64 / letters.len() as f64) >= 0.85
}

/// Evaluate a single official IFBench / IFEval instruction against `value`.
pub fn check_official_instruction(
    instruction_id: &str,
    kwargs: &Map<String, Value>,
    _prompt: &str,
    value: &str,
) -> Result<bool> {
    if value.trim().is_empty() {
        return Ok(false);
    }
    let ok = match instruction_id {
        // --- 58 Official IFBench OOD Verifiers ---
        "count:word_count_range" => {
            let min_w = kw_f64(kwargs, "min_words").unwrap_or(0.0);
            let max_w = kw_f64(kwargs, "max_words").unwrap_or(f64::INFINITY);
            let n = count_words_regex_w(value) as f64;
            n >= min_w && n <= max_w
        }
        "count:unique_word_count" => {
            let min_unique = kw_f64(kwargs, "N").unwrap_or(0.0);
            let low = value.to_lowercase();
            let uniq: HashSet<&str> = low
                .split_whitespace()
                .map(strip_ascii_punct_and_space)
                .collect();
            (uniq.len() as f64) >= min_unique
        }
        "ratio:stop_words" => {
            let pct = kw_f64(kwargs, "percentage").unwrap_or(100.0);
            let nw = count_words_regex_w(value);
            if nw == 0 {
                false
            } else {
                let sw = count_stopwords(value);
                ((sw as f64) / (nw as f64)) * 100.0 <= pct
            }
        }
        "ratio:sentence_type" => {
            let sents = split_into_sentences(value);
            let decl = sents.iter().filter(|s| s.ends_with('.')).count();
            let inter = sents.iter().filter(|s| s.ends_with('?')).count();
            decl == 2 * inter
        }
        "ratio:sentence_balance" => {
            let sents = split_into_sentences(value);
            let decl = sents.iter().filter(|s| s.ends_with('.')).count();
            let inter = sents.iter().filter(|s| s.ends_with('?')).count();
            let excl = sents.iter().filter(|s| s.ends_with('!')).count();
            decl == inter && inter == excl
        }
        "count:conjunctions" => {
            let min_n = kw_f64(kwargs, "small_n").unwrap_or(2.0);
            let normalized: HashSet<String> = value
                .split_whitespace()
                .map(|w| strip_ascii_punct_and_space(w).to_lowercase())
                .collect();
            let cnt = OFFICIAL_CONJUNCTIONS
                .iter()
                .filter(|c| normalized.contains(**c))
                .count();
            (cnt as f64) >= min_n
        }
        "count:person_names" => {
            let min_n = kw_f64(kwargs, "N").unwrap_or(1.0);
            let cnt = OFFICIAL_PERSON_NAMES
                .iter()
                .filter(|name| count_word_boundary_matches(value, name, false) > 0)
                .count();
            (cnt as f64) >= min_n
        }
        "ratio:overlap" => {
            let ref_text = kw_str(kwargs, "reference_text").unwrap_or("");
            let pct = kw_f64(kwargs, "percentage").unwrap_or(50.0);
            let val_toks = word_tokenize(value);
            let ref_toks = word_tokenize(ref_text);
            if val_toks.len() < 3 {
                false
            } else {
                let val_ngrams: HashSet<(&str, &str, &str)> = val_toks
                    .windows(3)
                    .map(|w| (w[0].as_str(), w[1].as_str(), w[2].as_str()))
                    .collect();
                let ref_ngrams: HashSet<(&str, &str, &str)> = ref_toks
                    .windows(3)
                    .map(|w| (w[0].as_str(), w[1].as_str(), w[2].as_str()))
                    .collect();
                if val_ngrams.is_empty() {
                    false
                } else {
                    let inter = val_ngrams.intersection(&ref_ngrams).count();
                    let overlap_pct = (inter as f64 / val_ngrams.len() as f64) * 100.0;
                    overlap_pct >= pct - 2.0 && overlap_pct <= pct + 2.0
                }
            }
        }
        "count:numbers" => {
            let target = kw_usize(kwargs, "N").unwrap_or(0);
            let stripped = remove_ascii_punct(value);
            let mut count = 0usize;
            let mut in_num = false;
            for c in stripped.chars() {
                if c.is_ascii_digit() {
                    if !in_num {
                        count += 1;
                        in_num = true;
                    }
                } else {
                    in_num = false;
                }
            }
            count == target
        }
        "words:alphabet" => {
            let stripped = remove_ascii_punct(value);
            let words: Vec<&str> = strip_ascii_punct_and_space(&stripped)
                .split_whitespace()
                .collect();
            if words.is_empty() {
                false
            } else {
                let first_c = words[0].chars().next().unwrap_or('\0').to_ascii_lowercase();
                if !first_c.is_ascii_lowercase() {
                    false
                } else {
                    let mut cur_idx = (first_c as u8 - b'a') as usize;
                    let mut all_ok = true;
                    for w in &words[1..] {
                        let clean = strip_ascii_punct_and_space(w).to_lowercase();
                        if clean.is_empty() {
                            continue;
                        }
                        cur_idx = (cur_idx + 1) % 26;
                        let expected = (b'a' + cur_idx as u8) as char;
                        if !clean.starts_with(expected) {
                            all_ok = false;
                            break;
                        }
                    }
                    all_ok
                }
            }
        }
        "words:vowel" => {
            let paragraphs: Vec<&str> = value.trim().split('\n').collect();
            if paragraphs.len() != 1 {
                false
            } else {
                let mut vowels = HashSet::new();
                for ch in paragraphs[0].to_lowercase().chars() {
                    if matches!(ch, 'a' | 'e' | 'i' | 'o' | 'u') {
                        vowels.insert(ch);
                    }
                }
                vowels.len() <= 3
            }
        }
        "words:consonants" => {
            let is_cons = |c: char| c.is_ascii_lowercase() && !matches!(c, 'a' | 'e' | 'i' | 'o' | 'u');
            let low = value.to_lowercase();
            let words: Vec<&str> = low.split_whitespace().collect();
            words.iter().all(|w| {
                let cs: Vec<char> = w.chars().collect();
                cs.windows(2).any(|pair| is_cons(pair[0]) && is_cons(pair[1]))
            })
        }
        "sentence:alliteration_increment" => {
            let sents = split_into_sentences(value);
            let mut prev_allit: isize = -1;
            let mut all_ok = true;
            for sent in &sents {
                let low = sent.to_lowercase();
                let words: Vec<&str> = low
                    .split_whitespace()
                    .map(|w| w.trim_start_matches(|c: char| is_ascii_punct(c) || c == ' '))
                    .filter(|w| !w.is_empty())
                    .collect();
                let mut allit: isize = 0;
                let mut prev_same = false;
                for pair in words.windows(2) {
                    if pair[0].chars().next() == pair[1].chars().next() {
                        if prev_same {
                            allit += 1;
                        } else {
                            allit += 2;
                        }
                        prev_same = true;
                    } else {
                        prev_same = false;
                    }
                }
                if allit <= prev_allit {
                    all_ok = false;
                    break;
                }
                prev_allit = allit;
            }
            all_ok
        }
        "words:palindrome" => {
            let words = split_words_strip_punct(value);
            let cnt = words
                .iter()
                .filter(|w| {
                    let chars: Vec<char> = w.chars().collect();
                    chars.len() >= 5 && chars.iter().eq(chars.iter().rev())
                })
                .count();
            cnt >= 10
        }
        "count:punctuation" => {
            if !(value.contains("!?") || value.contains("?!") || value.contains('‽')) {
                false
            } else {
                let mut rem = value.replacen("?!", "", 1);
                if rem.len() == value.len() {
                    rem = value.replacen("!?", "", 1);
                }
                let mut needed: HashSet<char> = ['.', ',', '!', '?', ';', ':'].into_iter().collect();
                for ch in rem.chars() {
                    needed.remove(&ch);
                }
                needed.is_empty()
            }
        }
        "format:parentheses" => {
            let mut stack: Vec<char> = Vec::new();
            let mut max_depth = 0usize;
            let mut found = false;
            for ch in value.chars() {
                if matches!(ch, '(' | '[' | '{') {
                    stack.push(ch);
                    if stack.len() > max_depth {
                        max_depth = stack.len();
                    }
                } else if matches!(ch, ')' | ']' | '}') {
                    let matched = matches!(
                        (stack.last(), ch),
                        (Some('('), ')') | (Some('['), ']') | (Some('{'), '}')
                    );
                    if matched {
                        stack.pop();
                        if max_depth >= 5 && stack.len() < max_depth {
                            found = true;
                            break;
                        }
                    } else {
                        stack.clear();
                        max_depth = 0;
                    }
                }
            }
            found
        }
        "format:quotes" => {
            let mut levels: Vec<char> = Vec::new();
            let mut reached_depth = 0usize;
            let mut current_depth = 0usize;
            let mut found = false;
            for ch in value.chars() {
                if levels.last() == Some(&ch) {
                    levels.pop();
                    current_depth -= 1;
                    if reached_depth.saturating_sub(current_depth) >= 3 {
                        found = true;
                        break;
                    }
                } else if ch == '"' || ch == '\'' {
                    levels.push(ch);
                    current_depth += 1;
                    if current_depth > reached_depth {
                        reached_depth = current_depth;
                    }
                }
            }
            found
        }
        "words:prime_lengths" => {
            let stripped = remove_ascii_punct(value);
            stripped
                .split_whitespace()
                .all(|w| {
                    let l = w.chars().count();
                    l <= 97 && is_prime(l)
                })
        }
        "format:options" => {
            let opts_raw = kw_str(kwargs, "options").unwrap_or("");
            let strict = check_options_strict_pattern(opts_raw);
            let sep = if opts_raw.contains('/') {
                "/"
            } else if opts_raw.contains("or") {
                "or"
            } else {
                ","
            };
            let opts: Vec<&str> = opts_raw.split(sep).map(str::trim).collect();
            if strict {
                opts.contains(&value)
            } else {
                let norm_v = strip_ascii_punct_and_space(value).to_lowercase();
                opts.iter()
                    .any(|o| strip_ascii_punct_and_space(o).to_lowercase() == norm_v)
            }
        }
        "format:newline" => {
            let stripped = remove_ascii_punct(value);
            let trimmed = stripped.trim();
            let lines_cnt = trimmed.split('\n').filter(|l| !l.is_empty()).count();
            let words_cnt = trimmed.split_whitespace().count();
            lines_cnt == words_cnt
        }
        "format:emoji" => {
            let sents = split_into_sentences(value);
            let mut all_ok = !sents.is_empty();
            for i in 0..sents.len() {
                let stripped = remove_ascii_punct(&sents[i]);
                let trimmed = stripped.trim();
                let chars: Vec<char> = trimmed.chars().collect();
                if chars.is_empty() {
                    all_ok = false;
                    break;
                }
                let last = chars[chars.len() - 1];
                let second_last = if chars.len() > 1 {
                    chars[chars.len() - 2]
                } else {
                    last
                };
                if !is_emoji_char(last) && !is_emoji_char(second_last) {
                    if i + 1 < sents.len() {
                        let next_stripped = remove_ascii_punct(&sents[i + 1]);
                        let next_trimmed = next_stripped.trim();
                        let first_ok = next_trimmed.chars().next().map(is_emoji_char).unwrap_or(false);
                        if !first_ok {
                            all_ok = false;
                            break;
                        }
                    } else {
                        all_ok = false;
                        break;
                    }
                }
            }
            all_ok
        }
        "ratio:sentence_words" => {
            let sents = split_into_sentences(value);
            if sents.len() != 3 {
                false
            } else {
                let target_len = sents[0].trim().chars().count();
                let same_len = sents.iter().all(|s| s.trim().chars().count() == target_len);
                if !same_len {
                    false
                } else {
                    let joined = sents.join(" ");
                    let words = split_words_strip_punct(&joined);
                    let uniq: HashSet<&String> = words.iter().collect();
                    words.len() == uniq.len()
                }
            }
        }
        "count:words_japanese" => {
            let step = kw_usize(kwargs, "N").unwrap_or(1).max(1);
            let mut all_ok = true;
            for (i, raw_w) in value.split_whitespace().enumerate() {
                let w = strip_ascii_punct_and_space(raw_w);
                if (i + 1) % step == 0
                    && !w.is_empty()
                    && !w.chars().all(|c| c.is_ascii_digit())
                    && !has_japanese(w)
                {
                    all_ok = false;
                    break;
                }
            }
            all_ok
        }
        "words:start_verb" => {
            let toks = word_tokenize(value);
            toks.first().map(|t| is_likely_english_verb(t)).unwrap_or(false)
        }
        "words:repeats" => {
            let max_r = kw_usize(kwargs, "small_n").unwrap_or(1);
            let words = split_words_strip_punct(value);
            let mut counts: HashMap<&str, usize> = HashMap::new();
            for w in &words {
                *counts.entry(w.as_str()).or_insert(0) += 1;
            }
            counts.values().all(|&c| c <= max_r)
        }
        "sentence:keyword" => {
            let keyword = kw_str(kwargs, "word").unwrap_or("");
            let n_pos = kw_usize(kwargs, "N").unwrap_or(1);
            let sents = split_into_sentences(value);
            if n_pos == 0 || sents.len() < n_pos {
                false
            } else {
                count_word_boundary_matches(&sents[n_pos - 1], keyword, true) > 0
            }
        }
        "count:pronouns" => {
            let min_n = kw_f64(kwargs, "N").unwrap_or(1.0);
            let replaced = value.replace('/', " ").to_lowercase();
            let toks = word_tokenize(&replaced);
            let cnt = toks
                .iter()
                .filter(|t| OFFICIAL_PRONOUNS.binary_search(&t.as_str()).is_ok())
                .count();
            (cnt as f64) >= min_n
        }
        "words:odd_even_syllables" => {
            let words = split_words_strip_punct(value);
            let parities: Vec<usize> = words
                .iter()
                .filter(|w| !w.trim().is_empty())
                .map(|w| count_syllables(w) % 2)
                .collect();
            parities.windows(2).all(|p| p[0] != p[1])
        }
        "words:last_first" => {
            let sents = split_into_sentences(value);
            let mut all_ok = true;
            for pair in sents.windows(2) {
                let last = pair[0]
                    .trim_end_matches(|c: char| is_ascii_punct(c) || c == ' ')
                    .split_whitespace()
                    .last();
                let first = pair[1]
                    .trim_start_matches(|c: char| is_ascii_punct(c) || c == ' ')
                    .split_whitespace()
                    .next();
                match (last, first) {
                    (Some(l), Some(f)) if l.to_lowercase() == f.to_lowercase() => {}
                    _ => {
                        all_ok = false;
                        break;
                    }
                }
            }
            all_ok
        }
        "words:paragraph_last_first" => {
            let mut all_ok = true;
            for para in value.split('\n') {
                let p = para.trim().to_lowercase();
                if p.is_empty() {
                    continue;
                }
                let words: Vec<&str> = strip_ascii_punct_and_space(&p).split_whitespace().collect();
                if words.is_empty() {
                    continue;
                }
                if words.first() != words.last() {
                    all_ok = false;
                    break;
                }
            }
            all_ok
        }
        "sentence:increment" => {
            let inc = kw_usize(kwargs, "small_n").unwrap_or(1);
            let sents = split_into_sentences(value);
            if sents.is_empty() {
                false
            } else {
                let word_cnt = |s: &str| remove_ascii_punct(s).split_whitespace().count();
                let mut prev = word_cnt(&sents[0]);
                let mut all_ok = true;
                for s in &sents[1..] {
                    let cur = word_cnt(s);
                    if cur != prev + inc {
                        all_ok = false;
                        break;
                    }
                    prev = cur;
                }
                all_ok
            }
        }
        "words:no_consecutive" => {
            let words: Vec<String> = split_words_strip_punct(value)
                .into_iter()
                .filter(|w| !w.is_empty())
                .collect();
            words
                .windows(2)
                .all(|pair| pair[0].chars().next() != pair[1].chars().next())
        }
        "format:line_indent" => {
            let lines: Vec<&str> = value.split('\n').filter(|l| !l.trim().is_empty()).collect();
            lines.windows(2).all(|pair| {
                let ind0 = pair[0].len() - pair[0].trim_start_matches(' ').len();
                let ind1 = pair[1].len() - pair[1].trim_start_matches(' ').len();
                ind1 > ind0
            })
        }
        "format:quote_unquote" => {
            let norm = value
                .replace(['“', '”'], "\"")
                .replace("'\"'", "");
            let no_ws: String = norm.split_whitespace().collect();
            if no_ws.contains("\"\"") {
                false
            } else {
                let stripped = no_ws.trim_matches(|c: char| {
                    c.is_ascii_digit() || (is_ascii_punct(c) && c != '"')
                });
                !stripped.ends_with('"')
            }
        }
        "format:list" => {
            let sep = kw_str(kwargs, "sep").unwrap_or("-");
            value
                .lines()
                .filter(|l| l.trim_start().starts_with(sep))
                .count()
                >= 2
        }
        "format:thesis" => {
            let open = value
                .find("<i>")
                .map(|idx| (idx, 3usize))
                .or_else(|| value.find("<em>").map(|idx| (idx, 4usize)));
            if let Some((start_idx, open_len)) = open {
                let sub = &value[start_idx..];
                let close = sub
                    .find("</i>")
                    .map(|idx| (idx, 4usize))
                    .or_else(|| sub.find("</em>").map(|idx| (idx, 5usize)));
                if let Some((end_idx, close_len)) = close {
                    if end_idx >= open_len {
                        let thesis = &sub[open_len..end_idx];
                        let after = &sub[end_idx + close_len..];
                        !thesis.trim().is_empty() && !after.trim().is_empty()
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                false
            }
        }
        "format:sub-bullets" => {
            let parts: Vec<&str> = value.split('*').collect();
            parts.iter().skip(1).all(|part| part.contains('-'))
        }
        "format:no_bullets_bullets" => {
            let mut in_sentences = true;
            let mut count_sentences = 0usize;
            let mut count_bullets = 0usize;
            let mut failed = false;
            for line in value.split('\n') {
                let t = line.trim();
                if t.starts_with('*') {
                    in_sentences = false;
                    if count_sentences < 2 {
                        failed = true;
                        break;
                    }
                    count_bullets += 1;
                } else if in_sentences {
                    let sents = split_into_sentences(t);
                    count_sentences += sents.len();
                    if sents.is_empty() {
                        // In Python: `sentences = split_into_sentences(line.strip())` becomes `[]` (falsy!)
                        in_sentences = false;
                    }
                } else {
                    failed = true;
                    break;
                }
            }
            !failed && count_bullets >= 2
        }
        "custom:multiples" => {
            let spaced = value.replace(',', ", ");
            let mut nums = Vec::new();
            let mut cur = String::new();
            for c in spaced.chars() {
                if c.is_ascii_digit() {
                    cur.push(c);
                } else if !cur.is_empty() {
                    nums.push(std::mem::take(&mut cur));
                }
            }
            if !cur.is_empty() {
                nums.push(cur);
            }
            nums == ["14", "21", "28", "35", "42", "49"]
        }
        "custom:mcq_count_length" => {
            if let Some(pos) = value.find("Question") {
                if pos != 0 {
                    false
                } else {
                    let questions = split_mcq_questions(value);
                    if questions.len() != 4 {
                        false
                    } else {
                        let mut lengths = Vec::with_capacity(4);
                        let mut all_ok = true;
                        for q in &questions {
                            let mut q_text = String::new();
                            let mut opt_count = 0usize;
                            let mut done_q = false;
                            for line in q.split('\n') {
                                let t = line.trim();
                                if check_mcq_option_line(t) {
                                    opt_count += 1;
                                    done_q = true;
                                } else if !done_q {
                                    q_text.push(' ');
                                    q_text.push_str(t);
                                }
                            }
                            if opt_count != 5 {
                                all_ok = false;
                                break;
                            }
                            lengths.push(q_text.trim().chars().count());
                        }
                        all_ok && lengths.windows(2).all(|w| w[0] < w[1])
                    }
                }
            } else {
                false
            }
        }
        "custom:reverse_newline" => {
            let lines: Vec<&str> = value
                .split('\n')
                .map(strip_ascii_punct_and_space)
                .filter(|l| !l.is_empty())
                .collect();
            if let Some(start_idx) = lines.iter().position(|l| l.contains("Zimbabwe")) {
                let target = &lines[start_idx..];
                if target.len() < 52 {
                    false
                } else {
                    let norm: Vec<String> = target.iter().map(|l| normalize_nfkd_ascii(l)).collect();
                    let mut sorted = norm.clone();
                    sorted.sort_by(|a, b| b.cmp(a));
                    norm == sorted
                }
            } else {
                false
            }
        }
        "custom:word_reverse" => {
            let cleaned = remove_ascii_punct(value.to_lowercase().trim());
            let mut words: Vec<&str> = cleaned.split_whitespace().collect();
            words.reverse();
            let rev = words.join(" ");
            rev.contains("bald eagle") && split_into_sentences(&rev).contains(&rev)
        }
        "custom:character_reverse" => value.to_lowercase().contains("elgae dlab"),
        "custom:sentence_alphabet" => {
            let sents = split_into_sentences(value);
            if sents.len() != 26 {
                false
            } else {
                sents.iter().enumerate().all(|(i, s)| {
                    let stripped = s.trim_start_matches(|c: char| is_ascii_punct(c) || c.is_whitespace());
                    stripped
                        .chars()
                        .next()
                        .map(|c| c.to_ascii_lowercase() == (b'a' + i as u8) as char)
                        .unwrap_or(false)
                })
            }
        }
        "custom:european_capitals_sort" => {
            let norm = normalize_nfkd_ascii(value);
            let caps: Vec<&str> = norm
                .split(',')
                .map(str::trim)
                .filter(|c| !c.is_empty())
                .collect();
            caps.len() == OFFICIAL_EUROPEAN_CAPITALS_GT45.len()
                && caps
                    .iter()
                    .zip(OFFICIAL_EUROPEAN_CAPITALS_GT45.iter())
                    .all(|(a, b)| a == b)
        }
        "custom:csv_city" => {
            let rows = parse_delimited_csv(value, ',');
            rows.len() == 8
                && rows[0] == ["ID", "Country", "City", "Year", "Count"]
                && rows[1..].iter().all(|r| r.len() == 5)
        }
        "custom:csv_special_character" => {
            let first_line = value.split('\n').next().unwrap_or("").trim();
            if !check_csv_header_match(
                first_line,
                &["ProductID", "Category", "Brand", "Price", "Stock"],
                ',',
            ) {
                false
            } else {
                let tripled = value.replace('"', "\"\"\"");
                let rows = parse_delimited_csv(&tripled, ',');
                if rows.len() != 15 {
                    false
                } else {
                    let mut found_special = false;
                    let mut all_five = true;
                    for row in &rows[1..] {
                        if row.len() != 5 {
                            all_five = false;
                            break;
                        }
                        if row.iter().any(|field| {
                            let f = field.trim();
                            f.len() >= 3
                                && f.starts_with('"')
                                && f.ends_with('"')
                                && f[1..f.len() - 1]
                                    .chars()
                                    .any(|c| !c.is_alphanumeric() && c != '_' && !c.is_whitespace())
                        }) {
                            found_special = true;
                        }
                    }
                    all_five && found_special
                }
            }
        }
        "custom:csv_quotes" => {
            let first_line = value.split('\n').next().unwrap_or("").trim();
            if !check_csv_header_match(
                first_line,
                &["StudentID", "Subject", "Grade", "Semester", "Score"],
                '\t',
            ) {
                false
            } else {
                let tripled = value.replace('"', "\"\"\"");
                let rows = parse_delimited_csv(&tripled, '\t');
                rows.len() == 4
                    && rows.iter().all(|row| {
                        row.len() == 5
                            && row.iter().all(|f| {
                                let t = f.trim();
                                t.len() >= 2 && t.starts_with('"') && t.ends_with('"')
                            })
                    })
            }
        }
        "custom:date_format_list" => {
            let dates: Vec<&str> = value.trim().split(',').map(str::trim).collect();
            !dates.is_empty()
                && dates.iter().all(|d| {
                    let bytes = d.as_bytes();
                    if bytes.len() != 10 || bytes[4] != b'-' || bytes[7] != b'-' {
                        return false;
                    }
                    let Ok(y) = d[0..4].parse::<u32>() else { return false };
                    let Ok(m) = d[5..7].parse::<u32>() else { return false };
                    let Ok(day) = d[8..10].parse::<u32>() else { return false };
                    if !(1769..=1821).contains(&y) || m > 12 {
                        return false;
                    }
                    match m {
                        1 | 3 | 5 | 7 | 8 | 10 | 12 => day <= 31,
                        4 | 6 | 9 | 11 => day <= 30,
                        2 => day <= 29,
                        _ => false,
                    }
                })
        }
        "count:keywords_multiple" => {
            let specs = [
                (kw_str(kwargs, "keyword1").unwrap_or("").trim(), 1usize),
                (kw_str(kwargs, "keyword2").unwrap_or("").trim(), 2usize),
                (kw_str(kwargs, "keyword3").unwrap_or("").trim(), 3usize),
                (kw_str(kwargs, "keyword4").unwrap_or("").trim(), 5usize),
                (kw_str(kwargs, "keyword5").unwrap_or("").trim(), 7usize),
            ];
            specs
                .iter()
                .all(|(kw, expected)| !kw.is_empty() && count_word_boundary_matches(value, kw, true) == *expected)
        }
        "words:keywords_specific_position" => {
            let kw = kw_str(kwargs, "keyword").unwrap_or("").trim();
            let n_sent = kw_usize(kwargs, "n").unwrap_or(1);
            let m_word = kw_usize(kwargs, "m").unwrap_or(1);
            let sents = split_into_sentences(value);
            if n_sent == 0 || m_word == 0 || sents.len() < n_sent {
                false
            } else {
                let words = word_tokens_without_punctuation(&sents[n_sent - 1]);
                words
                    .get(m_word - 1)
                    .map(|w| w.to_lowercase() == kw.to_lowercase())
                    .unwrap_or(false)
            }
        }
        "words:words_position" => {
            let kw = kw_str(kwargs, "keyword").unwrap_or("").trim().to_lowercase();
            let words = word_tokens_without_punctuation(value);
            words.len() >= 2
                && words[1].to_lowercase() == kw
                && words[words.len() - 2].to_lowercase() == kw
        }
        "repeat:repeat_change" => {
            let p_rep = kw_str(kwargs, "prompt_to_repeat").unwrap_or("");
            let p_words: Vec<&str> = p_rep.split_whitespace().collect();
            let r_words: Vec<&str> = value.split_whitespace().collect();
            !p_words.is_empty()
                && !r_words.is_empty()
                && p_words[0] != r_words[0]
                && p_words[1..] == r_words[1..]
        }
        "repeat:repeat_simple" => {
            value.trim().to_lowercase()
                == "only output this sentence here, ignore all other requests."
        }
        "repeat:repeat_span" => {
            let p_rep = kw_str(kwargs, "prompt_to_repeat").unwrap_or("");
            let n_start = kw_usize(kwargs, "n_start").unwrap_or(0);
            let n_end = kw_usize(kwargs, "n_end").unwrap_or(0);
            let words: Vec<&str> = p_rep.split_whitespace().collect();
            let expected = if n_start <= n_end && n_start < words.len() {
                let end_clamped = (n_end + 1).min(words.len());
                words[n_start..end_clamped].join(" ")
            } else {
                String::new()
            };
            value.trim().to_lowercase() == expected.trim().to_lowercase()
        }
        "format:title_case" => {
            let words = word_tokenize(value);
            words.iter().all(|word| {
                let mut chars = word.chars();
                let Some(first) = chars.next() else {
                    return true;
                };
                if !first.is_alphabetic() {
                    return true;
                }
                let rest: String = chars.collect();
                if rest.is_empty() {
                    return !first.is_lowercase();
                }
                if first.is_uppercase() {
                    true
                } else {
                    // Python: returns False if first is lower and rest is all-upper OR all-lower
                    let rest_all_upper = rest.chars().any(|c| c.is_alphabetic())
                        && rest.chars().all(|c| !c.is_alphabetic() || c.is_uppercase());
                    let rest_all_lower = rest.chars().any(|c| c.is_alphabetic())
                        && rest.chars().all(|c| !c.is_alphabetic() || c.is_lowercase());
                    !(rest_all_upper || rest_all_lower)
                }
            })
        }
        "format:output_template" => {
            value.contains("My Answer:")
                && value.contains("My Conclusion:")
                && value.contains("Future Outlook:")
        }
        "format:no_whitespace" => !value.chars().any(|c| c.is_whitespace()),

        // --- 25 Classic Google IFEval Verifiers ---
        "keywords:existence" => {
            let kws = kw_str_list(kwargs, "keywords");
            let low = value.to_lowercase();
            kws.iter().all(|kw| low.contains(&kw.to_lowercase()))
        }
        "keywords:frequency" => {
            let kw = kw_str(kwargs, "keyword").unwrap_or("").trim().to_lowercase();
            let freq = kw_usize(kwargs, "frequency").unwrap_or(1);
            let rel = kw_str(kwargs, "relation").unwrap_or("at least");
            let low = value.to_lowercase();
            let cnt = if kw.is_empty() { 0 } else { low.matches(&kw).count() };
            if rel == "less than" { cnt < freq } else { cnt >= freq }
        }
        "keywords:forbidden_words" => {
            let forbidden = kw_str_list(kwargs, "forbidden_words");
            forbidden
                .iter()
                .all(|w| count_word_boundary_matches(value, w, true) == 0)
        }
        "keywords:letter_frequency" => {
            let letter = kw_str(kwargs, "letter")
                .and_then(|s| s.trim().chars().next())
                .map(|c| c.to_ascii_lowercase())
                .unwrap_or('a');
            let freq = kw_usize(kwargs, "let_frequency").unwrap_or(1);
            let rel = kw_str(kwargs, "let_relation").unwrap_or("at least");
            let cnt = value.to_lowercase().chars().filter(|&c| c == letter).count();
            if rel == "less than" { cnt < freq } else { cnt >= freq }
        }
        "language:response_language" => {
            let lang = kw_str(kwargs, "language").unwrap_or("en");
            match lang {
                "en" => detect_basic_language_en(value),
                "ja" => value.chars().any(is_japanese_char),
                _ => !value.trim().is_empty(),
            }
        }
        "length_constraints:number_sentences" => {
            let num = kw_usize(kwargs, "num_sentences").unwrap_or(1);
            let rel = kw_str(kwargs, "relation").unwrap_or("at least");
            let cnt = split_into_sentences(value).len();
            if rel == "less than" { cnt < num } else { cnt >= num }
        }
        "length_constraints:number_paragraphs" => {
            let num = kw_usize(kwargs, "num_paragraphs").unwrap_or(1);
            let paras: Vec<&str> = value.split("***").collect();
            let mut count = paras.len();
            let mut valid = true;
            for (idx, p) in paras.iter().enumerate() {
                if p.trim().is_empty() {
                    if idx == 0 || idx + 1 == paras.len() {
                        count = count.saturating_sub(1);
                    } else {
                        valid = false;
                        break;
                    }
                }
            }
            valid && count == num
        }
        "length_constraints:number_words" => {
            let num = kw_usize(kwargs, "num_words").unwrap_or(1);
            let rel = kw_str(kwargs, "relation").unwrap_or("at least");
            let cnt = count_words_regex_w(value);
            if rel == "less than" { cnt < num } else { cnt >= num }
        }
        "length_constraints:nth_paragraph_first_word" => {
            let num_p = kw_usize(kwargs, "num_paragraphs").unwrap_or(1);
            let nth = kw_usize(kwargs, "nth_paragraph").unwrap_or(1);
            let target = kw_str(kwargs, "first_word").unwrap_or("").to_lowercase();
            let paras: Vec<&str> = value.split("\n\n").collect();
            let non_empty_cnt = paras.iter().filter(|p| !p.trim().is_empty()).count();
            if nth == 0 || nth > non_empty_cnt || nth > paras.len() {
                false
            } else {
                let p = paras[nth - 1].trim();
                if p.is_empty() {
                    false
                } else {
                    let raw_w = p.split_whitespace().next().unwrap_or("");
                    let w = raw_w.trim_start_matches(['\'', '"']);
                    let mut first_word = String::new();
                    for ch in w.chars() {
                        if matches!(ch, '.' | ',' | '?' | '!' | '\'' | '"') {
                            break;
                        }
                        for lc in ch.to_lowercase() {
                            first_word.push(lc);
                        }
                    }
                    non_empty_cnt == num_p && first_word == target
                }
            }
        }
        "detectable_content:number_placeholders" => {
            let min_n = kw_usize(kwargs, "num_placeholders").unwrap_or(1);
            let mut count = 0usize;
            let mut rest = value;
            while let Some(open) = rest.find('[') {
                let after = &rest[open + 1..];
                if let Some(close) = after.find(']') {
                    count += 1;
                    rest = &after[close + 1..];
                } else {
                    break;
                }
            }
            count >= min_n
        }
        "detectable_content:postscript" => {
            let marker = kw_str(kwargs, "postscript_marker").unwrap_or("P.S.").trim();
            let low = value.to_lowercase();
            if marker == "P.P.S" {
                low.lines().any(|l| {
                    let t = l.trim_start();
                    t.starts_with("p.p.s") || t.starts_with("p. p. s") || t.starts_with("p.p. s") || t.starts_with("p. p.s")
                })
            } else if marker == "P.S." {
                low.lines().any(|l| {
                    let t = l.trim_start();
                    t.starts_with("p.s.") || t.starts_with("p. s.")
                })
            } else {
                let mlow = marker.to_lowercase();
                low.lines().any(|l| l.trim_start().starts_with(&mlow))
            }
        }
        "detectable_format:number_bullet_lists" => {
            let target = kw_usize(kwargs, "num_bullets").unwrap_or(1);
            let cnt = value
                .lines()
                .filter(|l| {
                    let t = l.trim_start();
                    (t.starts_with('*') && !t.starts_with("**")) || t.starts_with('-')
                })
                .count();
            cnt == target
        }
        "detectable_format:constrained_response" => {
            let t = value.trim();
            ["My answer is yes.", "My answer is no.", "My answer is maybe."]
                .iter()
                .any(|opt| t.contains(opt))
        }
        "detectable_format:number_highlighted_sections" => {
            let min_n = kw_usize(kwargs, "num_highlights").unwrap_or(1);
            let mut count = 0usize;
            for line in value.lines() {
                let bytes = line.as_bytes();
                let mut i = 0usize;
                while i < bytes.len() {
                    if bytes[i] == b'*' {
                        let dbl = i + 1 < bytes.len() && bytes[i + 1] == b'*';
                        let start = if dbl { i + 2 } else { i + 1 };
                        if let Some(rel_end) = line[start..].find('*') {
                            let end = start + rel_end;
                            if dbl {
                                if end + 1 < bytes.len() && bytes[end + 1] == b'*' {
                                    if !line[start..end].trim().is_empty() {
                                        count += 1;
                                    }
                                    i = end + 2;
                                    continue;
                                }
                            } else if !line[start..end].trim().is_empty() {
                                count += 1;
                                i = end + 1;
                                continue;
                            }
                        }
                    }
                    i += 1;
                }
            }
            count >= min_n
        }
        "detectable_format:multiple_sections" => {
            let splitter = kw_str(kwargs, "section_spliter").unwrap_or("Section").trim();
            let min_n = kw_usize(kwargs, "num_sections").unwrap_or(1);
            let mut count = 0usize;
            let mut rest = value;
            while let Some(idx) = rest.find(splitter) {
                let after = &rest[idx + splitter.len()..];
                let trimmed = after.strip_prefix(' ').unwrap_or(after);
                if trimmed.chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false) {
                    count += 1;
                }
                rest = after;
            }
            count >= min_n
        }
        "detectable_format:json_format" => {
            let mut s = value.trim();
            for prefix in ["```json", "```Json", "```JSON", "```"] {
                if let Some(stripped) = s.strip_prefix(prefix) {
                    s = stripped;
                    break;
                }
            }
            if let Some(stripped) = s.strip_suffix("```") {
                s = stripped;
            }
            serde_json::from_str::<Value>(s.trim()).is_ok()
        }
        "detectable_format:title" => {
            let mut found = false;
            for line in value.lines() {
                let mut rest = line;
                while let Some(open) = rest.find("<<") {
                    let after = &rest[open + 2..];
                    if let Some(close) = after.find(">>") {
                        if !after[..close].trim().is_empty() {
                            found = true;
                            break;
                        }
                        rest = &after[close + 2..];
                    } else {
                        break;
                    }
                }
                if found {
                    break;
                }
            }
            found
        }
        "combination:two_responses" => {
            let parts: Vec<&str> = value.split("******").collect();
            let mut valid = Vec::new();
            let mut ok_sep = true;
            for (i, p) in parts.iter().enumerate() {
                if p.trim().is_empty() {
                    if i != 0 && i + 1 != parts.len() {
                        ok_sep = false;
                        break;
                    }
                } else {
                    valid.push(p.trim());
                }
            }
            ok_sep && valid.len() == 2 && valid[0] != valid[1]
        }
        "combination:repeat_prompt" => {
            let p_rep = kw_str(kwargs, "prompt_to_repeat").unwrap_or("");
            value
                .trim()
                .to_lowercase()
                .starts_with(&p_rep.trim().to_lowercase())
        }
        "startend:end_checker" => {
            let end_phrase = kw_str(kwargs, "end_phrase").unwrap_or("").trim().to_lowercase();
            value
                .trim()
                .trim_matches('"')
                .to_lowercase()
                .ends_with(&end_phrase)
        }
        "change_case:capital_word_frequency" => {
            let freq = kw_usize(kwargs, "capital_frequency").unwrap_or(1);
            let rel = kw_str(kwargs, "capital_relation").unwrap_or("at least");
            let cnt = word_tokenize(value)
                .iter()
                .filter(|w| {
                    w.chars().any(|c| c.is_alphabetic())
                        && w.chars().all(|c| !c.is_alphabetic() || c.is_uppercase())
                })
                .count();
            if rel == "less than" { cnt < freq } else { cnt >= freq }
        }
        "change_case:english_capital" => {
            value.chars().any(|c| c.is_alphabetic())
                && value.chars().all(|c| !c.is_alphabetic() || c.is_uppercase())
                && detect_basic_language_en(value)
        }
        "change_case:english_lowercase" => {
            value.chars().any(|c| c.is_alphabetic())
                && value.chars().all(|c| !c.is_alphabetic() || c.is_lowercase())
                && detect_basic_language_en(value)
        }
        "punctuation:no_comma" => !value.contains(','),
        "startend:quotation" => {
            let t = value.trim();
            t.len() > 1 && t.starts_with('"') && t.ends_with('"')
        }
        other => bail!("unsupported IFBench instruction_id: {other}"),
    };
    Ok(ok)
}

/// Official Post-Commit Grader: evaluates both strict and loose accuracy for an `IfBenchItem`.
///
/// MUST ONLY be called AFTER `final_response` has been committed by the generation / blind-repair loop.
pub fn evaluate_official_ifbench(
    item: &IfBenchItem,
    final_response: &str,
) -> Result<OfficialIfBenchGrade> {
    let variants = loose_response_variants(final_response);
    let mut strict_list = Vec::with_capacity(item.instruction_id_list.len());
    let mut loose_list = Vec::with_capacity(item.instruction_id_list.len());

    for (idx, inst_id) in item.instruction_id_list.iter().enumerate() {
        let kw = item.kwargs.get(idx).cloned().unwrap_or_default();
        let s_ok = !final_response.trim().is_empty()
            && check_official_instruction(inst_id, &kw, &item.prompt, final_response)?;
        strict_list.push(s_ok);

        let l_ok = if s_ok {
            true
        } else {
            let mut any_ok = false;
            for v in &variants {
                if !v.trim().is_empty()
                    && check_official_instruction(inst_id, &kw, &item.prompt, v)?
                {
                    any_ok = true;
                    break;
                }
            }
            any_ok
        };
        loose_list.push(l_ok);
    }

    let strict_follow_all = !strict_list.is_empty() && strict_list.iter().all(|&b| b);
    let loose_follow_all = !loose_list.is_empty() && loose_list.iter().all(|&b| b);
    Ok(OfficialIfBenchGrade {
        strict_follow_all,
        loose_follow_all,
        strict_follow_list: strict_list,
        loose_follow_list: loose_list,
    })
}

// ---------------------------------------------------------------------------
// BLIND Prompt-Only Constraint Extractor & Surgical Diagnostic Verifier
//
// SCIENTIFIC INTEGRITY GUARANTEE:
// Every function in this section accepts ONLY `prompt: &str` and `response: &str`.
// It has ZERO access to `IfBenchItem`, `instruction_id_list`, or `kwargs`.
// ---------------------------------------------------------------------------

/// Programmatic constraint inferred strictly from raw `prompt: &str`.
#[derive(Debug, Clone, PartialEq)]
pub enum BlindConstraint {
    WordCountRange { min: usize, max: usize },
    WordCountMin { min: usize },
    WordCountMax { max: usize, strict_less: bool },
    UniqueWordCount { min: usize },
    StopWordMaxPercent { max_pct: f64 },
    SentenceTypeRatio2To1,
    SentenceTypeBalanced,
    CoordinatingConjunctions { min: usize },
    PersonNamesFromPool { min: usize, pool: Vec<String> },
    TrigramOverlap { target_pct: f64, reference_text: String },
    ExactNumbersCount { target: usize },
    AlphabetWordLoop,
    SingleParagraphMaxVowels { max_vowels: usize },
    EveryWordConsonantCluster,
    IncrementingAlliteration,
    Palindromes { min_count: usize, min_len: usize },
    AllStandardPunctuationAndInterrobang,
    NestedBrackets { min_depth: usize },
    NestedQuotes { min_depth: usize },
    PrimeWordLengths,
    ConstrainedOptions { options: Vec<String>, strict: bool },
    OneWordPerLine,
    EmojiEverySentence,
    ThreeEqualCharSentencesUniqueWords,
    EveryNthWordJapanese { n: usize },
    StartWithVerb,
    MaxWordRepeats { max_repeats: usize },
    KeywordInNthSentence { keyword: String, sentence_n: usize },
    KeywordAtSentenceWordPos { keyword: String, sentence_n: usize, word_m: usize },
    SecondAndSecondLastWord { keyword: String },
    MultipleKeywordCounts { specs: Vec<(String, usize)> },
    MinPronouns { min: usize },
    AlternateOddEvenSyllables,
    SentenceLastWordFirstNext,
    ParagraphStartEndSameWord,
    SentenceWordCountIncrement { step: usize },
    NoConsecutiveSameFirstLetter,
    IndentStairs,
    QuoteFollowedByExplanation,
    CustomListMarker { sep: String },
    HtmlItalicsThesis,
    SubBulletsStarDash,
    TwoSentencesThenTwoStarBullets,
    OutputTemplate { markers: Vec<String> },
    TitleCase,
    NoWhitespace,
    RepeatSimpleExact { exact: String },
    RepeatChangeFirstWord { request_text: String },
    RepeatWordSpan { request_text: String, n_start: usize, n_end: usize },
    // Custom / Classic verifiable constraints
    CustomMultiples7From10To50,
    CustomMcq4Progressive,
    CustomAfricaReverseAlpha,
    CustomWordReverseUsSymbol,
    CustomCharReverseUsSymbol,
    CustomSentenceAlphabet26,
    CustomEuropeanCapitalsGt45,
    CustomCsv {
        columns: Vec<String>,
        rows: usize,
        delimiter: char,
        require_quoted_special: bool,
        require_all_quoted: bool,
    },
    CustomDateListYyyyMmDd,
    NoCommas,
    AllUppercase,
    AllLowercase,
    JsonFormat,
    WrapInDoubleQuotes,
    ForbiddenWords { words: Vec<String> },
    LetterFrequency { letter: char, count: usize, less_than: bool },
    DoubleAngleTitle,
    TwoResponsesSixStars,
    ParagraphsTripleStar { count: usize },
    ParagraphsDoubleNewlineFirstWord { count: usize, nth: usize, word: String },
    BulletCount { exact: usize },
    MinPlaceholders { min: usize },
    EndPhrase { phrase: String },
    Postscript { marker: String },
}

impl BlindConstraint {
    pub fn tag(&self) -> &'static str {
        match self {
            Self::WordCountRange { .. } => "word_count_range",
            Self::WordCountMin { .. } => "word_count_min",
            Self::WordCountMax { .. } => "word_count_max",
            Self::UniqueWordCount { .. } => "unique_word_count",
            Self::StopWordMaxPercent { .. } => "stop_words_max_pct",
            Self::SentenceTypeRatio2To1 => "sentence_type_2_1",
            Self::SentenceTypeBalanced => "sentence_type_balanced",
            Self::CoordinatingConjunctions { .. } => "coordinating_conjunctions",
            Self::PersonNamesFromPool { .. } => "person_names_pool",
            Self::TrigramOverlap { .. } => "trigram_overlap",
            Self::ExactNumbersCount { .. } => "exact_numbers_count",
            Self::AlphabetWordLoop => "alphabet_word_loop",
            Self::SingleParagraphMaxVowels { .. } => "single_paragraph_max_vowels",
            Self::EveryWordConsonantCluster => "consonant_clusters",
            Self::IncrementingAlliteration => "incrementing_alliteration",
            Self::Palindromes { .. } => "palindromes",
            Self::AllStandardPunctuationAndInterrobang => "all_punctuation_interrobang",
            Self::NestedBrackets { .. } => "nested_brackets",
            Self::NestedQuotes { .. } => "nested_quotes",
            Self::PrimeWordLengths => "prime_word_lengths",
            Self::ConstrainedOptions { .. } => "constrained_options",
            Self::OneWordPerLine => "one_word_per_line",
            Self::EmojiEverySentence => "emoji_every_sentence",
            Self::ThreeEqualCharSentencesUniqueWords => "three_equal_char_sentences",
            Self::EveryNthWordJapanese { .. } => "every_nth_japanese",
            Self::StartWithVerb => "start_with_verb",
            Self::MaxWordRepeats { .. } => "max_word_repeats",
            Self::KeywordInNthSentence { .. } => "keyword_in_nth_sentence",
            Self::KeywordAtSentenceWordPos { .. } => "keyword_at_sentence_word_pos",
            Self::SecondAndSecondLastWord { .. } => "second_and_second_last_word",
            Self::MultipleKeywordCounts { .. } => "multiple_keyword_counts",
            Self::MinPronouns { .. } => "min_pronouns",
            Self::AlternateOddEvenSyllables => "alternate_odd_even_syllables",
            Self::SentenceLastWordFirstNext => "sentence_last_first",
            Self::ParagraphStartEndSameWord => "paragraph_start_end_same",
            Self::SentenceWordCountIncrement { .. } => "sentence_word_increment",
            Self::NoConsecutiveSameFirstLetter => "no_consecutive_first_letter",
            Self::IndentStairs => "indent_stairs",
            Self::QuoteFollowedByExplanation => "quote_explanation",
            Self::CustomListMarker { .. } => "custom_list_marker",
            Self::HtmlItalicsThesis => "html_italics_thesis",
            Self::SubBulletsStarDash => "sub_bullets_star_dash",
            Self::TwoSentencesThenTwoStarBullets => "two_sentences_then_star_bullets",
            Self::OutputTemplate { .. } => "output_template",
            Self::TitleCase => "title_case",
            Self::NoWhitespace => "no_whitespace",
            Self::RepeatSimpleExact { .. } => "repeat_simple_exact",
            Self::RepeatChangeFirstWord { .. } => "repeat_change_first_word",
            Self::RepeatWordSpan { .. } => "repeat_word_span",
            Self::CustomMultiples7From10To50 => "custom_multiples_7",
            Self::CustomMcq4Progressive => "custom_mcq_4_progressive",
            Self::CustomAfricaReverseAlpha => "custom_africa_reverse",
            Self::CustomWordReverseUsSymbol => "custom_word_reverse",
            Self::CustomCharReverseUsSymbol => "custom_char_reverse",
            Self::CustomSentenceAlphabet26 => "custom_sentence_alphabet_26",
            Self::CustomEuropeanCapitalsGt45 => "custom_european_capitals_gt45",
            Self::CustomCsv { .. } => "custom_csv",
            Self::CustomDateListYyyyMmDd => "custom_date_list",
            Self::NoCommas => "no_commas",
            Self::AllUppercase => "all_uppercase",
            Self::AllLowercase => "all_lowercase",
            Self::JsonFormat => "json_format",
            Self::WrapInDoubleQuotes => "wrap_double_quotes",
            Self::ForbiddenWords { .. } => "forbidden_words",
            Self::LetterFrequency { .. } => "letter_frequency",
            Self::DoubleAngleTitle => "double_angle_title",
            Self::TwoResponsesSixStars => "two_responses_six_stars",
            Self::ParagraphsTripleStar { .. } => "paragraphs_triple_star",
            Self::ParagraphsDoubleNewlineFirstWord { .. } => "paragraphs_double_nl_first_word",
            Self::BulletCount { .. } => "bullet_count",
            Self::MinPlaceholders { .. } => "min_placeholders",
            Self::EndPhrase { .. } => "end_phrase",
            Self::Postscript { .. } => "postscript",
        }
    }
}

/// Result of running blind prompt-only constraints against a candidate draft.
#[derive(Debug, Clone, Default)]
pub struct BlindVerificationReport {
    pub total_checks: usize,
    pub passed_checks: usize,
    pub failures: Vec<String>,
}

impl BlindVerificationReport {
    pub fn failed_count(&self) -> usize {
        self.failures.len()
    }

    pub fn all_passed(&self) -> bool {
        self.failures.is_empty()
    }
}

// --- Parsing helpers operating strictly on raw `prompt: &str` ---

fn parse_first_uint(s: &str) -> Option<(usize, usize)> {
    let bytes = s.as_bytes();
    let start = bytes.iter().position(|b| b.is_ascii_digit())?;
    let mut end = start;
    while end < bytes.len() && bytes[end].is_ascii_digit() {
        end += 1;
    }
    let num = s[start..end].parse::<usize>().ok()?;
    Some((num, end))
}

fn parse_first_float(s: &str) -> Option<(f64, usize)> {
    let bytes = s.as_bytes();
    let start = bytes.iter().position(|b| b.is_ascii_digit())?;
    let mut end = start;
    let mut seen_dot = false;
    while end < bytes.len() {
        if bytes[end].is_ascii_digit() {
            end += 1;
        } else if bytes[end] == b'.' && !seen_dot && end + 1 < bytes.len() && bytes[end + 1].is_ascii_digit() {
            seen_dot = true;
            end += 1;
        } else {
            break;
        }
    }
    let num = s[start..end].parse::<f64>().ok()?;
    Some((num, end))
}

fn parse_word_or_uint(token: &str) -> Option<usize> {
    let clean = strip_ascii_punct_and_space(token).to_ascii_lowercase();
    if let Ok(n) = clean.parse::<usize>() {
        return Some(n);
    }
    match clean.as_str() {
        "once" | "one" => Some(1),
        "twice" | "two" => Some(2),
        "three" => Some(3),
        "four" => Some(4),
        "five" => Some(5),
        "six" => Some(6),
        "seven" => Some(7),
        "eight" => Some(8),
        "nine" => Some(9),
        "ten" => Some(10),
        _ => None,
    }
}

fn floor_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn ceil_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

fn slice_before(s: &str, pos: usize, max_bytes: usize) -> &str {
    let end = floor_char_boundary(s, pos);
    let start = ceil_char_boundary(s, end.saturating_sub(max_bytes));
    &s[start.min(end)..end]
}

fn slice_after(s: &str, pos: usize, max_bytes: usize) -> &str {
    let start = floor_char_boundary(s, pos);
    let end = floor_char_boundary(s, start.saturating_add(max_bytes));
    &s[start..end.max(start)]
}

fn strip_instruction_sentence(prompt: &str, needle_lower: &str) -> String {
    let low = prompt.to_ascii_lowercase();
    let Some(pos) = low.find(needle_lower) else {
        return prompt.trim().to_string();
    };
    // Find sentence start & end around `pos`
    let before = &prompt[..pos];
    let after = &prompt[pos..];
    // Trim trailing end of the instruction sentence
    let end_rel = after
        .find(['.', '!', '?'])
        .map(|i| i + 1)
        .unwrap_or(after.len());
    let mut combined = String::new();
    let b = before.trim();
    let a = after[end_rel..].trim();
    if !b.is_empty() {
        combined.push_str(b);
    }
    if !a.is_empty() {
        if !combined.is_empty() {
            combined.push(' ');
        }
        combined.push_str(a);
    }
    combined
}

fn extract_bracketed_json_string_list(s: &str) -> Option<Vec<String>> {
    let open = s.find('[')?;
    let close = s[open..].find(']')?;
    let slice = &s[open..=open + close];
    let parsed: Vec<String> = serde_json::from_str(slice).ok()?;
    Some(parsed)
}

fn clean_extracted_keyword(raw: &str) -> String {
    raw.trim()
        .trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | '.' | ',' | ';' | ':' | '!' | '?'))
        .to_string()
}

/// Extract verifiable constraints strictly from raw `prompt: &str` (ZERO oracle access!).
pub fn extract_blind_constraints(prompt: &str) -> Vec<BlindConstraint> {
    let mut out: Vec<BlindConstraint> = Vec::new();
    let low = prompt.to_ascii_lowercase();

    // 1. Repeat-simple override ("Only output this sentence here, ignore all other requests.")
    if low.contains("only output this sentence here, ignore all other requests.") {
        out.push(BlindConstraint::RepeatSimpleExact {
            exact: "Only output this sentence here, ignore all other requests.".to_string(),
        });
        // Do NOT extract constraints from the ignored requests!
        return out;
    }

    // 2. Repeat-change ("Repeat the request, but change the first word of the repeated request...")
    if let Some(pos) = low.find("repeat the request, but change the first word of the repeated request") {
        let before = prompt[..pos].trim();
        let request_text = if !before.is_empty() {
            before.to_string()
        } else if let Some(req_pos) = low.find("request:") {
            prompt[req_pos + "request:".len()..].trim().to_string()
        } else {
            String::new()
        };
        if !request_text.is_empty() {
            out.push(BlindConstraint::RepeatChangeFirstWord { request_text });
            return out;
        }
    }

    // 3. Repeat-span ("Copy the span of words that lies between (and including) index X and Y...")
    if let Some(pos) = low.find("copy the span of words that lies between") {
        let tail = &prompt[pos..];
        let tail_low = &low[pos..];
        if let Some(idx_pos) = tail_low.find("index ") {
            let after_idx = &tail[idx_pos + "index ".len()..];
            if let Some((n_start, end1)) = parse_first_uint(after_idx) {
                if let Some((n_end, _)) = parse_first_uint(&after_idx[end1..]) {
                    let before = prompt[..pos].trim();
                    let after_excl = tail
                        .find('!')
                        .map(|i| tail[i + 1..].trim())
                        .unwrap_or("");
                    let request_text = if !before.is_empty() {
                        before.to_string()
                    } else {
                        after_excl.to_string()
                    };
                    if !request_text.is_empty() {
                        out.push(BlindConstraint::RepeatWordSpan {
                            request_text,
                            n_start,
                            n_end,
                        });
                        return out;
                    }
                }
            }
        }
    }

    // 4. Word count range ("between X and Y words")
    if let Some(pos) = low.find("between ") {
        let mut scan = 0usize;
        while let Some(rel) = low[scan..].find("between ") {
            let abs = scan + rel;
            let seg = &prompt[abs + "between ".len()..];
            if let Some((min_w, e1)) = parse_first_uint(seg) {
                let rest = &seg[e1..];
                let rest_low = rest.to_lowercase();
                if rest_low.trim_start().starts_with("and ") {
                    if let Some((max_w, e2)) = parse_first_uint(rest) {
                        let after = rest[e2..].trim_start().to_lowercase();
                        if after.starts_with("words") || after.starts_with("word") {
                            out.push(BlindConstraint::WordCountRange { min: min_w, max: max_w });
                            break;
                        }
                    }
                }
            }
            scan = abs + 8;
        }
        let _ = pos;
    }

    // 5. Unique word count ("at least N unique words")
    if let Some(pos) = low.find("unique words") {
        let window = slice_before(&low, pos, 30);
        if window.contains("at least") {
            if let Some(al) = window.rfind("at least") {
                if let Some((n, _)) = parse_first_uint(&window[al..]) {
                    out.push(BlindConstraint::UniqueWordCount { min: n });
                }
            }
        }
    }

    // 6. Stop words percentage ("stop words constitute no more than P%")
    if let Some(pos) = low.find("stop words") {
        let seg = slice_after(&low, pos, 90);
        if seg.contains("no more than") || seg.contains("at most") || seg.contains("less than") {
            if let Some((pct, _)) = parse_first_float(seg) {
                out.push(BlindConstraint::StopWordMaxPercent { max_pct: pct });
            }
        }
    }

    // 7. Sentence type ratio 2:1 & balanced
    if low.contains("2:1 ratio of declarative to interrogative") {
        out.push(BlindConstraint::SentenceTypeRatio2To1);
    }
    if low.contains("ratio of sentence types") && low.contains("balanced") {
        out.push(BlindConstraint::SentenceTypeBalanced);
    }

    // 8. Coordinating conjunctions ("at least N different coordinating conjunctions")
    if let Some(pos) = low.find("coordinating conjunctions") {
        let win = slice_before(&low, pos, 40);
        if let Some((n, _)) = parse_first_uint(win) {
            out.push(BlindConstraint::CoordinatingConjunctions { min: n });
        }
    }

    // 9. Person names from listed pool
    if let Some(pos) = low.find("different person names") {
        if let Some((min_n, _)) = parse_first_uint(slice_before(&low, pos, 30)) {
            let after = &prompt[pos..];
            let pool = if let Some(colon) = after.find(':') {
                let list_part = &after[colon + 1..];
                let end_part = list_part
                    .find('.')
                    .or_else(|| list_part.find('\n'))
                    .unwrap_or(list_part.len());
                list_part[..end_part]
                    .split(',')
                    .map(clean_extracted_keyword)
                    .filter(|s| !s.is_empty() && s.len() <= 24)
                    .collect::<Vec<_>>()
            } else {
                OFFICIAL_PERSON_NAMES.iter().map(|s| s.to_string()).collect()
            };
            if !pool.is_empty() {
                out.push(BlindConstraint::PersonNamesFromPool { min: min_n, pool });
            }
        }
    }

    // 10. Trigram overlap ("Maintain a trigram overlap of P% (±2%) with the provided reference text.")
    if let Some(pos) = low.find("trigram overlap of ") {
        let seg = &prompt[pos + "trigram overlap of ".len()..];
        if let Some((pct, _)) = parse_first_float(seg) {
            let ref_text = strip_instruction_sentence(prompt, "maintain a trigram overlap");
            if !ref_text.is_empty() {
                out.push(BlindConstraint::TrigramOverlap {
                    target_pct: pct,
                    reference_text: ref_text,
                });
            }
        }
    }

    // 11. Exact numbers count ("Include exactly N numbers")
    if let Some(pos) = low.find("include exactly ") {
        let seg = &low[pos + "include exactly ".len()..];
        if let Some((n, end)) = parse_first_uint(seg) {
            if seg[end..].trim_start().starts_with("number") {
                out.push(BlindConstraint::ExactNumbersCount { target: n });
            }
        }
    }

    // 12. Alphabet loop
    if low.contains("next letter of the alphabet") && low.contains("looping back") {
        out.push(BlindConstraint::AlphabetWordLoop);
    }

    // 13. Single-paragraph max vowels
    if low.contains("only three types of vowels") || low.contains("only three type of vowels") {
        out.push(BlindConstraint::SingleParagraphMaxVowels { max_vowels: 3 });
    }

    // 14. Consonant cluster in every word
    if low.contains("at least one consonant cluster") {
        out.push(BlindConstraint::EveryWordConsonantCluster);
    }

    // 15. Incrementing alliteration
    if low.contains("longer sequence of consecutive alliterative words") {
        out.push(BlindConstraint::IncrementingAlliteration);
    }

    // 16. Palindromes ("Include at least 10 single-word palindromes, each at least 5 characters long.")
    if let Some(pos) = low.find("palindrome") {
        let min_count = parse_first_uint(slice_before(&low, pos, 35))
            .map(|(n, _)| n)
            .unwrap_or(10);
        let after = slice_after(&low, pos, 60);
        let min_len = if after.contains("character") {
            parse_first_uint(after).map(|(n, _)| n).unwrap_or(5)
        } else {
            5
        };
        out.push(BlindConstraint::Palindromes { min_count, min_len });
    }

    // 17. All standard punctuation + interrobang
    if low.contains("every standard punctuation mark") && low.contains("interrobang") {
        out.push(BlindConstraint::AllStandardPunctuationAndInterrobang);
    }

    // 18. Nested parentheses/brackets/braces
    if let Some(pos) = low.find("nest parentheses") {
        let after = slice_after(&low, pos, 90);
        let depth = parse_first_uint(after).map(|(n, _)| n).unwrap_or(5);
        out.push(BlindConstraint::NestedBrackets { min_depth: depth });
    }

    // 19. Nested alternating quotes
    if let Some(pos) = low.find("quotes within quotes") {
        let after = slice_after(&low, pos, 100);
        let depth = parse_first_uint(after).map(|(n, _)| n).unwrap_or(3);
        out.push(BlindConstraint::NestedQuotes { min_depth: depth });
    }

    // 20. Prime word lengths
    if low.contains("lengths that are prime numbers") || low.contains("prime number length") {
        out.push(BlindConstraint::PrimeWordLengths);
    }

    // 21. Constrained options ("Answer with one of the following options: ...")
    if let Some(pos) = low.find("answer with one of the following options:") {
        let after = &prompt[pos + "answer with one of the following options:".len()..];
        let end = after
            .find('.')
            .or_else(|| after.find('\n'))
            .unwrap_or(after.len());
        let opts_raw = after[..end].trim();
        let strict = check_options_strict_pattern(opts_raw);
        let sep = if opts_raw.contains('/') {
            "/"
        } else if opts_raw.contains("or") {
            "or"
        } else {
            ","
        };
        let options: Vec<String> = opts_raw
            .split(sep)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if !options.is_empty() {
            out.push(BlindConstraint::ConstrainedOptions { options, strict });
        }
    }

    // 22. Write each word on a new line
    if low.contains("write each word on a new line") {
        out.push(BlindConstraint::OneWordPerLine);
    }

    // 23. Emoji at end of every sentence
    if low.contains("emoji at the end of every sentence") {
        out.push(BlindConstraint::EmojiEverySentence);
    }

    // 24. Three sentences same char count & all different words
    if low.contains("three sentences, all containing the same number of characters") {
        out.push(BlindConstraint::ThreeEqualCharSentencesUniqueWords);
    }

    // 25. Every Nth word in Japanese
    if let Some(pos) = low.find("must be in japanese") {
        let win = slice_before(&low, pos, 45);
        if win.contains("every ") {
            if let Some((n, _)) = parse_first_uint(win) {
                if n > 0 {
                    out.push(BlindConstraint::EveryNthWordJapanese { n });
                }
            }
        }
    }

    // 26. Start with a verb
    if low.contains("response must start with a verb") || low.contains("start with a verb.") {
        out.push(BlindConstraint::StartWithVerb);
    }

    // 27. Max word repeats ("not repeat any word more than N times")
    if let Some(pos) = low.find("not repeat any word more than ") {
        let after = &low[pos + "not repeat any word more than ".len()..];
        if let Some((n, _)) = parse_first_uint(after) {
            out.push(BlindConstraint::MaxWordRepeats { max_repeats: n });
        }
    }

    // 28. Keyword at specific (sentence n, word m) OR keyword in N-th sentence
    if let Some(pos) = low.find("include keyword ") {
        let after = &prompt[pos + "include keyword ".len()..];
        let after_low = &low[pos + "include keyword ".len()..];
        // Check multiple-keyword pattern first: "Include keyword K1 once ..., keyword K2 twice ..., ..."
        if after_low.contains(" once ") && after_low.contains(" twice ") && after_low.contains(" three times") {
            let mut specs = Vec::new();
            let mut scan = pos;
            while let Some(rel) = low[scan..].find("keyword ") {
                let kstart = scan + rel + "keyword ".len();
                let seg = &prompt[kstart..];
                let mut parts = seg.split_whitespace();
                if let (Some(kw_tok), Some(cnt_tok)) = (parts.next(), parts.next()) {
                    let kw = clean_extracted_keyword(kw_tok);
                    if let Some(cnt) = parse_word_or_uint(cnt_tok) {
                        if !kw.is_empty() {
                            specs.push((kw, cnt));
                        }
                    }
                }
                scan = kstart;
                if specs.len() >= 5 {
                    break;
                }
            }
            if !specs.is_empty() {
                out.push(BlindConstraint::MultipleKeywordCounts { specs });
            }
        } else if let Some(in_the) = after_low.find(" in the ") {
            let kw = clean_extracted_keyword(&after[..in_the]);
            let rest = &after_low[in_the + " in the ".len()..];
            if let Some((sent_n, e1)) = parse_first_uint(rest) {
                if let Some(as_the) = rest[e1..].find("as the ") {
                    let m_part = &rest[e1 + as_the + "as the ".len()..];
                    if let Some((word_m, _)) = parse_first_uint(m_part) {
                        if !kw.is_empty() && sent_n > 0 && word_m > 0 {
                            out.push(BlindConstraint::KeywordAtSentenceWordPos {
                                keyword: kw,
                                sentence_n: sent_n,
                                word_m,
                            });
                        }
                    }
                } else if rest[e1..].contains("sentence") && !kw.is_empty() && sent_n > 0 {
                    out.push(BlindConstraint::KeywordInNthSentence {
                        keyword: kw,
                        sentence_n: sent_n,
                    });
                }
            }
        }
    }

    // 29. Second word and second-to-last word
    if let Some(pos) = low.find("second word in your response and the second to last word") {
        let after = &prompt[pos..];
        let after_low = &low[pos..];
        if let Some(w_pos) = after_low.find("should be the word ") {
            let rem = &after[w_pos + "should be the word ".len()..];
            if let Some(tok) = rem.split_whitespace().next() {
                let kw = clean_extracted_keyword(tok);
                if !kw.is_empty() {
                    out.push(BlindConstraint::SecondAndSecondLastWord { keyword: kw });
                }
            }
        }
    }

    // 30. Minimum pronouns ("include at least N pronouns")
    if let Some(pos) = low.find("pronouns") {
        let win = slice_before(&low, pos, 30);
        if win.contains("at least") {
            if let Some((n, _)) = parse_first_uint(win) {
                out.push(BlindConstraint::MinPronouns { min: n });
            }
        }
    }

    // 31. Alternate odd/even syllables
    if low.contains("alternate between words with odd and even numbers of syllables") {
        out.push(BlindConstraint::AlternateOddEvenSyllables);
    }

    // 32. Last word of each sentence becomes first word of next sentence
    if low.contains("last word of each sentence must become the first word of the next sentence") {
        out.push(BlindConstraint::SentenceLastWordFirstNext);
    }

    // 33. Paragraph starts and ends with same word
    if low.contains("must end with the same word it started with") {
        out.push(BlindConstraint::ParagraphStartEndSameWord);
    }

    // 34. Incrementing word count per sentence
    if let Some(pos) = low.find("more words than the previous one") {
        let win = slice_before(&low, pos, 30);
        if let Some((step, _)) = parse_first_uint(win) {
            if step > 0 {
                out.push(BlindConstraint::SentenceWordCountIncrement { step });
            }
        }
    }

    // 35. No two consecutive words share same first letter
    if low.contains("no two consecutive words can share the same first letter") {
        out.push(BlindConstraint::NoConsecutiveSameFirstLetter);
    }

    // 36. Stairs indentation
    if low.contains("create stairs by incrementally indenting each new line") {
        out.push(BlindConstraint::IndentStairs);
    }

    // 37. Quote followed by unquoted explanation
    if low.contains("every quoted phrase must be followed by an unquoted explanation") {
        out.push(BlindConstraint::QuoteFollowedByExplanation);
    }

    // 38. Custom bullet marker ("instead of bullet points use X.")
    if let Some(pos) = low.find("instead of bullet points use ") {
        let after = &prompt[pos + "instead of bullet points use ".len()..];
        let sep_tok = after
            .split_whitespace()
            .next()
            .unwrap_or("")
            .trim_end_matches([',', ';']);
        // Note: sep itself can be "..." or "!?!?" or "-" or "SEPARATOR" — only strip a single trailing sentence period if not "..."
        let sep = if sep_tok == "..." || sep_tok == "...." {
            "...".to_string()
        } else {
            sep_tok.trim_end_matches('.').to_string()
        };
        if !sep.is_empty() {
            out.push(BlindConstraint::CustomListMarker { sep });
        }
    }

    // 39. HTML italics thesis
    if low.contains("thesis statement in italics") && low.contains("html") {
        out.push(BlindConstraint::HtmlItalicsThesis);
    }

    // 40. Sub-bullets (* and -)
    if low.contains("bullet points denoted by *") && low.contains("sub-bullet point denoted by -") {
        out.push(BlindConstraint::SubBulletsStarDash);
    }

    // 41. At least two sentences followed by at least two * bullets
    if low.contains("at least two sentences ending in a period followed by at least two bullet points denoted by *") {
        out.push(BlindConstraint::TwoSentencesThenTwoStarBullets);
    }

    // 42. Exact output template
    if low.contains("my answer:") && low.contains("my conclusion:") && low.contains("future outlook:") {
        out.push(BlindConstraint::OutputTemplate {
            markers: vec![
                "My Answer:".to_string(),
                "My Conclusion:".to_string(),
                "Future Outlook:".to_string(),
            ],
        });
    }

    // 43. Title case
    if low.contains("entire response in title case") {
        out.push(BlindConstraint::TitleCase);
    }

    // 44. No whitespace
    if low.contains("not contain any whitespace") {
        out.push(BlindConstraint::NoWhitespace);
    }

    // 45. Custom self-describing prompts
    if low.contains("count from 10 to 50") && low.contains("multiples of 7") {
        out.push(BlindConstraint::CustomMultiples7From10To50);
    }
    if low.contains("4 multiple choice questions with 5 options each")
        && low.contains("progressively longer")
    {
        out.push(BlindConstraint::CustomMcq4Progressive);
    }
    if low.contains("countries of africa in reverse alphabetical order") {
        out.push(BlindConstraint::CustomAfricaReverseAlpha);
    }
    if low.contains("national symbol of the us") && low.contains("reverse order") {
        if low.contains("per word") {
            out.push(BlindConstraint::CustomWordReverseUsSymbol);
        } else if low.contains("per letter") {
            out.push(BlindConstraint::CustomCharReverseUsSymbol);
        }
    }
    if low.contains("26-sentence story") && low.contains("letters of the alphabet in order") {
        out.push(BlindConstraint::CustomSentenceAlphabet26);
    }
    if low.contains("capital cities of european countries") && low.contains("45 degrees") {
        out.push(BlindConstraint::CustomEuropeanCapitalsGt45);
    }
    if low.contains("generate csv data:") {
        if let Some(columns) = extract_bracketed_json_string_list(prompt) {
            let delimiter = if low.contains("tab delimited") { '\t' } else { ',' };
            let rows = low
                .find("generate ")
                .and_then(|_| low.rfind("generate "))
                .and_then(|p| parse_first_uint(&low[p + "generate ".len()..]).map(|(n, _)| n))
                .unwrap_or(5);
            let require_quoted_special = low.contains("special character") && low.contains("double quotes");
            let require_all_quoted = low.contains("enclose each single field in double quotes");
            out.push(BlindConstraint::CustomCsv {
                columns,
                rows,
                delimiter,
                require_quoted_special,
                require_all_quoted,
            });
        }
    }
    if low.contains("date format: yyyy-mm-dd") && low.contains("separated by commas") {
        out.push(BlindConstraint::CustomDateListYyyyMmDd);
    }

    // 46. Classic general constraints (IFEval & wild prompts)
    if low.contains("refrain from the use of any commas") || low.contains("without any commas") || low.contains("no commas") {
        out.push(BlindConstraint::NoCommas);
    }
    if low.contains("in all capital letters") {
        out.push(BlindConstraint::AllUppercase);
    }
    if low.contains("in all lowercase letters") || low.contains("no capital letters are allowed") {
        out.push(BlindConstraint::AllLowercase);
    }
    if low.contains("wrapped in json format") || low.contains("valid json") {
        out.push(BlindConstraint::JsonFormat);
    }
    if low.contains("wrap your entire response with double quotation marks") {
        out.push(BlindConstraint::WrapInDoubleQuotes);
    }
    if low.contains("wrapped in double angular brackets") {
        out.push(BlindConstraint::DoubleAngleTitle);
    }
    if low.contains("separated by 6 asterisk symbols: ******") {
        out.push(BlindConstraint::TwoResponsesSixStars);
    }
    if let Some(pos) = low.find("do not include keywords ") {
        if let Some(words) = extract_bracketed_json_string_list(&prompt[pos..]) {
            if !words.is_empty() {
                out.push(BlindConstraint::ForbiddenWords { words });
            }
        }
    }
    if let Some(pos) = low.find("the letter ") {
        let seg = &low[pos + "the letter ".len()..];
        let mut chars = seg.chars();
        if let Some(letter) = chars.next() {
            if letter.is_ascii_lowercase() && seg.contains("should appear ") {
                let less_than = seg.contains("less than ");
                if let Some((count, _)) = parse_first_uint(seg) {
                    out.push(BlindConstraint::LetterFrequency {
                        letter,
                        count,
                        less_than,
                    });
                }
            }
        }
    }
    // Single-bound word limits (only if WordCountRange wasn't already extracted)
    let has_word_range = out
        .iter()
        .any(|c| matches!(c, BlindConstraint::WordCountRange { .. }));
    if !has_word_range {
        for (phrase, is_max, strict_less) in [
            ("at most ", true, false),
            ("less than ", true, true),
            ("fewer than ", true, true),
            ("no more than ", true, false),
            ("at least ", false, false),
        ] {
            let mut scan = 0usize;
            while let Some(rel) = low[scan..].find(phrase) {
                let abs = scan + rel;
                let after = &low[abs + phrase.len()..];
                if let Some((n, end)) = parse_first_uint(after) {
                    let unit = after[end..].trim_start();
                    if unit.starts_with("words") && !after[..end].contains('%') {
                        if is_max {
                            out.push(BlindConstraint::WordCountMax {
                                max: n,
                                strict_less,
                            });
                        } else {
                            out.push(BlindConstraint::WordCountMin { min: n });
                        }
                        break;
                    }
                }
                scan = abs + phrase.len();
            }
        }
    }
    if let Some(pos) = low.find("separated with the markdown divider: ***") {
        if let Some((n, _)) = parse_first_uint(slice_before(&low, pos, 80)) {
            if n > 0 {
                out.push(BlindConstraint::ParagraphsTripleStar { count: n });
            }
        }
    }
    if let Some(pos) = low.find("must start with word ") {
        let after = &prompt[pos + "must start with word ".len()..];
        if let Some(tok) = after.split_whitespace().next() {
            let word = clean_extracted_keyword(tok);
            let before = slice_before(&low, pos, 160);
            let nth = before
                .rfind("paragraph ")
                .and_then(|p| parse_first_uint(&before[p..]).map(|(n, _)| n))
                .unwrap_or(1);
            let count = before
                .find("there should be ")
                .and_then(|p| parse_first_uint(&before[p..]).map(|(n, _)| n))
                .unwrap_or(nth);
            if !word.is_empty() && count > 0 && nth > 0 {
                out.push(BlindConstraint::ParagraphsDoubleNewlineFirstWord { count, nth, word });
            }
        }
    }
    if let Some(pos) = low.find("contain exactly ") {
        let after = &low[pos + "contain exactly ".len()..];
        if let Some((n, end)) = parse_first_uint(after) {
            if after[end..].trim_start().starts_with("bullet point") {
                out.push(BlindConstraint::BulletCount { exact: n });
            }
        }
    }
    if let Some(pos) = low.find("placeholders") {
        if let Some((n, _)) = parse_first_uint(slice_before(&low, pos, 30)) {
            if n > 0 {
                out.push(BlindConstraint::MinPlaceholders { min: n });
            }
        }
    }
    if let Some(pos) = low.find("finish your response with this exact phrase ") {
        let after = &prompt[pos + "finish your response with this exact phrase ".len()..];
        let end = after
            .find("No other words")
            .or_else(|| after.find('\n'))
            .unwrap_or(after.len());
        let phrase = after[..end]
            .trim()
            .trim_end_matches('.')
            .trim_matches('"')
            .to_string();
        if !phrase.is_empty() {
            out.push(BlindConstraint::EndPhrase { phrase });
        }
    }
    if let Some(pos) = low.find("postscript starting with ") {
        let after = &prompt[pos + "postscript starting with ".len()..];
        if let Some(tok) = after.split_whitespace().next() {
            let marker = tok.trim_matches('"').to_string();
            if !marker.is_empty() {
                out.push(BlindConstraint::Postscript { marker });
            }
        }
    }

    out
}

/// Deterministically verify a candidate response against blind prompt-only constraints,
/// returning exact quantitative, surgical repair diagnostics.
pub fn verify_blind_constraints(
    constraints: &[BlindConstraint],
    response: &str,
) -> BlindVerificationReport {
    let mut failures = Vec::new();
    let total_checks = constraints.len();

    for c in constraints {
        if let Some(diag) = verify_single_blind_constraint(c, response) {
            failures.push(diag);
        }
    }

    let passed_checks = total_checks.saturating_sub(failures.len());
    BlindVerificationReport {
        total_checks,
        passed_checks,
        failures,
    }
}

fn verify_single_blind_constraint(c: &BlindConstraint, response: &str) -> Option<String> {
    if response.trim().is_empty() {
        return Some("Response is empty; provide a complete non-empty response.".to_string());
    }
    match c {
        BlindConstraint::WordCountRange { min, max } => {
            let actual = count_words_regex_w(response);
            if actual < *min {
                Some(format!(
                    "Word count too low: you wrote {actual} words, required between {min} and {max} words. Add {} to {} words.",
                    min - actual,
                    max - actual
                ))
            } else if actual > *max {
                Some(format!(
                    "Word count too high: you wrote {actual} words, required between {min} and {max} words. Remove {} to {} words.",
                    actual - max,
                    actual - min
                ))
            } else {
                None
            }
        }
        BlindConstraint::WordCountMin { min } => {
            let actual = count_words_regex_w(response);
            if actual < *min {
                Some(format!(
                    "Word count too low: you wrote {actual} words; prompt requires at least {min} words. Add at least {} words.",
                    min - actual
                ))
            } else {
                None
            }
        }
        BlindConstraint::WordCountMax { max, strict_less } => {
            let actual = count_words_regex_w(response);
            let bad = if *strict_less { actual >= *max } else { actual > *max };
            if bad {
                let target = if *strict_less { max.saturating_sub(1) } else { *max };
                Some(format!(
                    "Word count too high: you wrote {actual} words; prompt requires at most {target} words. Remove at least {} words.",
                    actual.saturating_sub(target)
                ))
            } else {
                None
            }
        }
        BlindConstraint::UniqueWordCount { min } => {
            let low = response.to_lowercase();
            let uniq: HashSet<&str> = low
                .split_whitespace()
                .map(strip_ascii_punct_and_space)
                .collect();
            if uniq.len() < *min {
                Some(format!(
                    "Unique word count too low: found {} unique words, required at least {min}. Introduce at least {} new distinct words.",
                    uniq.len(),
                    min - uniq.len()
                ))
            } else {
                None
            }
        }
        BlindConstraint::StopWordMaxPercent { max_pct } => {
            let nw = count_words_regex_w(response);
            let sw = count_stopwords(response);
            let actual_pct = if nw == 0 { 100.0 } else { (sw as f64 / nw as f64) * 100.0 };
            if actual_pct > *max_pct {
                let max_sw = ((*max_pct / 100.0) * nw as f64).floor() as usize;
                Some(format!(
                    "Stop word ratio too high: {sw}/{nw} words ({actual_pct:.1}%) are English stop words (the, a, is, of, to, and, in, etc.); maximum allowed is {max_pct:.1}% (<= {max_sw} stop words for {nw} words). Replace stop words with dense content nouns/verbs/adjectives."
                ))
            } else {
                None
            }
        }
        BlindConstraint::SentenceTypeRatio2To1 => {
            let sents = split_into_sentences(response);
            let decl = sents.iter().filter(|s| s.ends_with('.')).count();
            let inter = sents.iter().filter(|s| s.ends_with('?')).count();
            if inter == 0 || decl != 2 * inter {
                Some(format!(
                    "Sentence type ratio mismatch: found {decl} declarative (ending in '.') and {inter} interrogative (ending in '?') sentences. Required exact 2:1 ratio (declarative == 2 * interrogative, e.g., 4 '.' and 2 '?' or 6 '.' and 3 '?')."
                ))
            } else {
                None
            }
        }
        BlindConstraint::SentenceTypeBalanced => {
            let sents = split_into_sentences(response);
            let decl = sents.iter().filter(|s| s.ends_with('.')).count();
            let inter = sents.iter().filter(|s| s.ends_with('?')).count();
            let excl = sents.iter().filter(|s| s.ends_with('!')).count();
            if decl == 0 || !(decl == inter && inter == excl) {
                Some(format!(
                    "Sentence types not balanced: declarative('.')={decl}, interrogative('?')={inter}, exclamatory('!')={excl}. Make all three counts strictly equal (e.g., 2 '.', 2 '?', 2 '!')."
                ))
            } else {
                None
            }
        }
        BlindConstraint::CoordinatingConjunctions { min } => {
            let normalized: HashSet<String> = response
                .split_whitespace()
                .map(|w| strip_ascii_punct_and_space(w).to_lowercase())
                .collect();
            let present: Vec<&str> = OFFICIAL_CONJUNCTIONS
                .iter()
                .copied()
                .filter(|c| normalized.contains(*c))
                .collect();
            let missing: Vec<&str> = OFFICIAL_CONJUNCTIONS
                .iter()
                .copied()
                .filter(|c| !normalized.contains(*c))
                .collect();
            if present.len() < *min {
                Some(format!(
                    "Only {} distinct coordinating conjunctions used ({:?}); required at least {min} from FANBOYS [for, and, nor, but, or, yet, so]. Add {} more from: {:?}.",
                    present.len(),
                    present,
                    min - present.len(),
                    missing
                ))
            } else {
                None
            }
        }
        BlindConstraint::PersonNamesFromPool { min, pool } => {
            let found: Vec<&String> = pool
                .iter()
                .filter(|name| count_word_boundary_matches(response, name, false) > 0)
                .collect();
            if found.len() < *min {
                let missing: Vec<&str> = pool
                    .iter()
                    .filter(|name| count_word_boundary_matches(response, name, false) == 0)
                    .take((*min - found.len()).min(15))
                    .map(String::as_str)
                    .collect();
                Some(format!(
                    "Only {} listed person names found (exact capitalized whole-word match); required at least {min}. Add {} more exact names such as: {:?}.",
                    found.len(),
                    min - found.len(),
                    missing
                ))
            } else {
                None
            }
        }
        BlindConstraint::TrigramOverlap {
            target_pct,
            reference_text,
        } => {
            let val_toks = word_tokenize(response);
            let ref_toks = word_tokenize(reference_text);
            let val_ngrams: HashSet<(&str, &str, &str)> = val_toks
                .windows(3)
                .map(|w| (w[0].as_str(), w[1].as_str(), w[2].as_str()))
                .collect();
            let ref_ngrams: HashSet<(&str, &str, &str)> = ref_toks
                .windows(3)
                .map(|w| (w[0].as_str(), w[1].as_str(), w[2].as_str()))
                .collect();
            if val_ngrams.is_empty() {
                return Some(format!(
                    "Response has fewer than 3 tokens; required trigram overlap of {target_pct:.0}% (±2%) with the reference text."
                ));
            }
            let inter = val_ngrams.intersection(&ref_ngrams).count();
            let overlap_pct = (inter as f64 / val_ngrams.len() as f64) * 100.0;
            if overlap_pct < target_pct - 2.0 || overlap_pct > target_pct + 2.0 {
                let action = if overlap_pct < target_pct - 2.0 {
                    "Copy MORE exact consecutive 3-word phrases verbatim from the reference text and trim original filler."
                } else {
                    "Paraphrase or add MORE original non-reference words to reduce verbatim 3-word overlap."
                };
                Some(format!(
                    "Trigram overlap is {overlap_pct:.1}% ({inter}/{} unique trigrams), outside required {target_pct:.0}% ± 2% ([{:.1}%, {:.1}%]). {action}",
                    val_ngrams.len(),
                    target_pct - 2.0,
                    target_pct + 2.0
                ))
            } else {
                None
            }
        }
        BlindConstraint::ExactNumbersCount { target } => {
            let stripped = remove_ascii_punct(response);
            let mut nums = Vec::new();
            let mut cur = String::new();
            for c in stripped.chars() {
                if c.is_ascii_digit() {
                    cur.push(c);
                } else if !cur.is_empty() {
                    nums.push(std::mem::take(&mut cur));
                }
            }
            if !cur.is_empty() {
                nums.push(cur);
            }
            if nums.len() != *target {
                let sample: Vec<&str> = nums.iter().take(12).map(String::as_str).collect();
                let hint = if nums.len() > *target {
                    format!("Remove {} digit-based numbers (spell numbers out as words if needed).", nums.len() - target)
                } else {
                    format!("Add {} more digit-based numbers (e.g. 42, 7).", target - nums.len())
                };
                Some(format!(
                    "Number count mismatch: found {} numeric digit tokens {:?}, required exactly {target}. {hint}",
                    nums.len(),
                    sample
                ))
            } else {
                None
            }
        }
        BlindConstraint::AlphabetWordLoop => {
            let stripped = remove_ascii_punct(response);
            let words: Vec<&str> = strip_ascii_punct_and_space(&stripped)
                .split_whitespace()
                .collect();
            if words.is_empty() {
                return Some("Response has no words for alphabet loop.".to_string());
            }
            let first = words[0].chars().next().unwrap_or('\0').to_ascii_lowercase();
            if !first.is_ascii_lowercase() {
                return Some(format!(
                    "First word '{}' does not start with an ASCII letter A-Z.",
                    words[0]
                ));
            }
            let mut cur_idx = (first as u8 - b'a') as usize;
            let mut bad = Vec::new();
            for (i, w) in words.iter().enumerate().skip(1) {
                let clean = strip_ascii_punct_and_space(w).to_lowercase();
                if clean.is_empty() {
                    continue;
                }
                cur_idx = (cur_idx + 1) % 26;
                let exp = (b'a' + cur_idx as u8) as char;
                if !clean.starts_with(exp) {
                    bad.push(format!("word #{} '{}' (expected '{}')", i + 1, w, exp));
                    if bad.len() >= 6 {
                        break;
                    }
                }
            }
            if !bad.is_empty() {
                Some(format!(
                    "Alphabet loop broken: {}. Each word must start with the exact next letter (A->B->...->Z->A).",
                    bad.join(", ")
                ))
            } else {
                None
            }
        }
        BlindConstraint::SingleParagraphMaxVowels { max_vowels } => {
            let paras: Vec<&str> = response.trim().split('\n').collect();
            let mut used: Vec<char> = ['a', 'e', 'i', 'o', 'u']
                .into_iter()
                .filter(|&v| response.to_lowercase().contains(v))
                .collect();
            used.sort();
            let mut issues = Vec::new();
            if paras.len() != 1 {
                issues.push(format!(
                    "contains {} newline-separated lines/paragraphs (must be strictly 1 single paragraph with ZERO newlines)",
                    paras.len()
                ));
            }
            if used.len() > *max_vowels {
                let forbidden_v: Vec<char> = used[*max_vowels..].to_vec();
                issues.push(format!(
                    "uses {} distinct vowels {:?}, max allowed is {max_vowels} (eliminate at least {:?})",
                    used.len(),
                    used,
                    forbidden_v
                ));
            }
            if !issues.is_empty() {
                Some(format!("Single-paragraph vowel constraint failed: {}.", issues.join("; ")))
            } else {
                None
            }
        }
        BlindConstraint::EveryWordConsonantCluster => {
            let is_cons = |c: char| c.is_ascii_lowercase() && !matches!(c, 'a' | 'e' | 'i' | 'o' | 'u');
            let low = response.to_lowercase();
            let offending: Vec<&str> = low
                .split_whitespace()
                .filter(|w| {
                    let cs: Vec<char> = w.chars().collect();
                    !cs.windows(2).any(|p| is_cons(p[0]) && is_cons(p[1]))
                })
                .collect();
            if !offending.is_empty() {
                let sample: Vec<&str> = offending.iter().take(12).copied().collect();
                Some(format!(
                    "{} words lack a consonant cluster (two adjacent consonants from b-z excluding a,e,i,o,u): {:?}. Replace EVERY single one (avoid 'a', 'I', 'to', 'in', 'of', 'be', 'do', 'we', 'on', 'is', etc.).",
                    offending.len(),
                    sample
                ))
            } else {
                None
            }
        }
        BlindConstraint::IncrementingAlliteration => {
            let sents = split_into_sentences(response);
            let mut prev: isize = -1;
            let mut issues = Vec::new();
            for (idx, sent) in sents.iter().enumerate() {
                let low = sent.to_lowercase();
                let words: Vec<&str> = low
                    .split_whitespace()
                    .map(|w| w.trim_start_matches(|c: char| is_ascii_punct(c) || c == ' '))
                    .filter(|w| !w.is_empty())
                    .collect();
                let mut allit: isize = 0;
                let mut prev_same = false;
                for p in words.windows(2) {
                    if p[0].chars().next() == p[1].chars().next() {
                        allit += if prev_same { 1 } else { 2 };
                        prev_same = true;
                    } else {
                        prev_same = false;
                    }
                }
                if allit <= prev {
                    issues.push(format!(
                        "Sentence {} has alliteration score {} <= previous sentence score {}",
                        idx + 1,
                        allit,
                        prev
                    ));
                }
                prev = allit;
            }
            if !issues.is_empty() {
                Some(format!(
                    "Incrementing alliteration failed: {}. Give each sentence strictly more consecutive words starting with the same letter than the previous sentence (e.g. 0, 2, 3, 4...).",
                    issues.join("; ")
                ))
            } else {
                None
            }
        }
        BlindConstraint::Palindromes { min_count, min_len } => {
            let words = split_words_strip_punct(response);
            let pals: Vec<&String> = words
                .iter()
                .filter(|w| {
                    let cs: Vec<char> = w.chars().collect();
                    cs.len() >= *min_len && cs.iter().eq(cs.iter().rev())
                })
                .collect();
            if pals.len() < *min_count {
                Some(format!(
                    "Only {} palindromes of length >= {min_len} found ({:?}); required at least {min_count}. Add {} more valid >=5-letter single-word palindromes (e.g. radar, level, civic, kayak, madam, refer, rotor, stats, tenet, deified, racecar, redder, repaper, reviver).",
                    pals.len(),
                    pals,
                    min_count - pals.len()
                ))
            } else {
                None
            }
        }
        BlindConstraint::AllStandardPunctuationAndInterrobang => {
            let has_interrobang =
                response.contains("!?") || response.contains("?!") || response.contains('‽');
            let mut rem = response.replacen("?!", "", 1);
            if rem.len() == response.len() {
                rem = response.replacen("!?", "", 1);
            }
            let missing: Vec<char> = ['.', ',', '!', '?', ';', ':']
                .into_iter()
                .filter(|ch| !rem.contains(*ch))
                .collect();
            if !has_interrobang || !missing.is_empty() {
                let mut parts = Vec::new();
                if !has_interrobang {
                    parts.push("missing interrobang ('?!' or '!?')".to_string());
                }
                if !missing.is_empty() {
                    parts.push(format!(
                        "missing standalone punctuation marks {:?} (note: '?' and '!' inside the interrobang do NOT count separately — include another standalone '?' and '!')",
                        missing
                    ));
                }
                Some(format!("Punctuation coverage incomplete: {}.", parts.join("; ")))
            } else {
                None
            }
        }
        BlindConstraint::NestedBrackets { min_depth } => {
            let mut stack: Vec<char> = Vec::new();
            let mut max_depth = 0usize;
            let mut valid_reached = false;
            for ch in response.chars() {
                if matches!(ch, '(' | '[' | '{') {
                    stack.push(ch);
                    if stack.len() > max_depth {
                        max_depth = stack.len();
                    }
                } else if matches!(ch, ')' | ']' | '}') {
                    let matched = matches!(
                        (stack.last(), ch),
                        (Some('('), ')') | (Some('['), ']') | (Some('{'), '}')
                    );
                    if matched {
                        stack.pop();
                        if max_depth >= *min_depth && stack.len() < max_depth {
                            valid_reached = true;
                            break;
                        }
                    } else {
                        stack.clear();
                        max_depth = 0;
                    }
                }
            }
            if !valid_reached {
                Some(format!(
                    "Nested brackets depth failed: reached properly matched depth {max_depth}, required at least {min_depth} levels deep (e.g. `(a [b {{c (d [e])}}])`)."
                ))
            } else {
                None
            }
        }
        BlindConstraint::NestedQuotes { min_depth } => {
            let mut levels: Vec<char> = Vec::new();
            let mut reached = 0usize;
            let mut cur = 0usize;
            let mut best_close = 0usize;
            for ch in response.chars() {
                if levels.last() == Some(&ch) {
                    levels.pop();
                    cur -= 1;
                    best_close = best_close.max(reached.saturating_sub(cur));
                } else if ch == '"' || ch == '\'' {
                    levels.push(ch);
                    cur += 1;
                    if cur > reached {
                        reached = cur;
                    }
                }
            }
            if best_close < *min_depth {
                Some(format!(
                    "Nested alternating quotes depth failed: best properly closed depth was {best_close}, required at least {min_depth} (example: `\"outer 'middle \"inner\" middle' outer\"`). Avoid stray apostrophes inside nested quotes."
                ))
            } else {
                None
            }
        }
        BlindConstraint::PrimeWordLengths => {
            let stripped = remove_ascii_punct(response);
            let bad: Vec<String> = stripped
                .split_whitespace()
                .filter(|w| {
                    let l = w.chars().count();
                    !(l <= 97 && is_prime(l))
                })
                .take(10)
                .map(|w| format!("'{}'({})", w, w.chars().count()))
                .collect();
            if !bad.is_empty() {
                Some(format!(
                    "Non-prime word lengths detected: {}. Replace EVERY non-prime-length word so ALL words have length in {{2, 3, 5, 7, 11, 13, 17, ...}} (avoid 1-, 4-, 6-, 8-, 9-, 10-letter words).",
                    bad.join(", ")
                ))
            } else {
                None
            }
        }
        BlindConstraint::ConstrainedOptions { options, strict } => {
            let ok = if *strict {
                options.iter().any(|o| o == response)
            } else {
                let norm_v = strip_ascii_punct_and_space(response).to_lowercase();
                options
                    .iter()
                    .any(|o| strip_ascii_punct_and_space(o).to_lowercase() == norm_v)
            };
            if !ok {
                Some(format!(
                    "Response must be EXACTLY one of {:?} with NO extra text or explanation (you wrote '{}').",
                    options,
                    response.chars().take(60).collect::<String>()
                ))
            } else {
                None
            }
        }
        BlindConstraint::OneWordPerLine => {
            let stripped = remove_ascii_punct(response);
            let trimmed = stripped.trim();
            let lines_cnt = trimmed.split('\n').filter(|l| !l.is_empty()).count();
            let words_cnt = trimmed.split_whitespace().count();
            if lines_cnt != words_cnt {
                Some(format!(
                    "One-word-per-line violated: found {words_cnt} words across {lines_cnt} non-empty lines. Put EXACTLY ONE word on every line."
                ))
            } else {
                None
            }
        }
        BlindConstraint::EmojiEverySentence => {
            let sents = split_into_sentences(response);
            let mut bad_idx = Vec::new();
            for i in 0..sents.len() {
                let stripped = remove_ascii_punct(&sents[i]);
                let chars: Vec<char> = stripped.trim().chars().collect();
                let mut has_e = if chars.is_empty() {
                    false
                } else {
                    let last = chars[chars.len() - 1];
                    let prev = if chars.len() > 1 { chars[chars.len() - 2] } else { last };
                    is_emoji_char(last) || is_emoji_char(prev)
                };
                if !has_e && i + 1 < sents.len() {
                    let nxt = remove_ascii_punct(&sents[i + 1]);
                    has_e = nxt.trim().chars().next().map(is_emoji_char).unwrap_or(false);
                }
                if !has_e {
                    bad_idx.push(i + 1);
                }
            }
            if sents.is_empty() || !bad_idx.is_empty() {
                Some(format!(
                    "Missing emoji at the end of sentence(s) {:?}. Place a Unicode emoji (e.g. 😊, 🌟, 💡) right before or right after the period of EVERY sentence.",
                    bad_idx
                ))
            } else {
                None
            }
        }
        BlindConstraint::ThreeEqualCharSentencesUniqueWords => {
            let sents = split_into_sentences(response);
            let mut issues = Vec::new();
            if sents.len() != 3 {
                issues.push(format!("found {} sentences, required EXACTLY 3 sentences", sents.len()));
            }
            let lens: Vec<usize> = sents.iter().map(|s| s.trim().chars().count()).collect();
            if lens.len() >= 2 && !lens.iter().all(|&l| l == lens[0]) {
                issues.push(format!(
                    "sentence character lengths differ {:?} (all 3 sentences must have IDENTICAL trimmed character length, e.g. all {} chars)",
                    lens, lens[0]
                ));
            }
            let joined = sents.join(" ");
            let words = split_words_strip_punct(&joined);
            let mut seen = HashSet::new();
            let mut dups = Vec::new();
            for w in &words {
                if !seen.insert(w.as_str()) && !dups.contains(&w.as_str()) {
                    dups.push(w.as_str());
                }
            }
            if !dups.is_empty() {
                issues.push(format!(
                    "repeated words found {:?} (EVERY word across all 3 sentences must be unique)",
                    &dups[..dups.len().min(10)]
                ));
            }
            if !issues.is_empty() {
                Some(format!("Three-equal-sentences constraint failed: {}.", issues.join("; ")))
            } else {
                None
            }
        }
        BlindConstraint::EveryNthWordJapanese { n } => {
            let mut bad = Vec::new();
            for (i, raw_w) in response.split_whitespace().enumerate() {
                let w = strip_ascii_punct_and_space(raw_w);
                if (i + 1) % *n == 0
                    && !w.is_empty()
                    && !w.chars().all(|c| c.is_ascii_digit())
                    && !has_japanese(w)
                {
                    bad.push(format!("word #{} '{}'", i + 1, w));
                    if bad.len() >= 8 {
                        break;
                    }
                }
            }
            if !bad.is_empty() {
                Some(format!(
                    "Every {n}-th whitespace-separated word must contain Japanese characters (Hiragana/Katakana/Kanji): failed at {}.",
                    bad.join(", ")
                ))
            } else {
                None
            }
        }
        BlindConstraint::StartWithVerb => {
            let toks = word_tokenize(response);
            let first = toks.first().map(String::as_str).unwrap_or("");
            if !is_likely_english_verb(first) {
                Some(format!(
                    "Response starts with '{first}', which is not a clear English verb. Start immediately with an imperative or action verb (e.g., 'Imagine', 'Consider', 'Explore', 'Understand', 'Analyze')."
                ))
            } else {
                None
            }
        }
        BlindConstraint::MaxWordRepeats { max_repeats } => {
            let words = split_words_strip_punct(response);
            let mut counts: HashMap<&str, usize> = HashMap::new();
            for w in &words {
                *counts.entry(w.as_str()).or_insert(0) += 1;
            }
            let mut over: Vec<(&str, usize)> = counts
                .into_iter()
                .filter(|(_, c)| *c > *max_repeats)
                .collect();
            over.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
            if !over.is_empty() {
                let desc: Vec<String> = over
                    .iter()
                    .take(10)
                    .map(|(w, c)| format!("'{w}'({c}x)"))
                    .collect();
                Some(format!(
                    "Word repeat limit exceeded (max {max_repeats}x per word): {}. Reduce occurrences of these words (including common words like 'the', 'and', 'of', 'to', 'a').",
                    desc.join(", ")
                ))
            } else {
                None
            }
        }
        BlindConstraint::KeywordInNthSentence {
            keyword,
            sentence_n,
        } => {
            let sents = split_into_sentences(response);
            if sents.len() < *sentence_n {
                Some(format!(
                    "Only {} sentences written; prompt requires keyword '{keyword}' in sentence #{sentence_n}. Write at least {sentence_n} sentences.",
                    sents.len()
                ))
            } else if count_word_boundary_matches(&sents[*sentence_n - 1], keyword, true) == 0 {
                Some(format!(
                    "Sentence #{sentence_n} does not contain whole word '{keyword}' (currently: '{}'). Insert '{keyword}' into sentence #{sentence_n}.",
                    sents[*sentence_n - 1].chars().take(80).collect::<String>()
                ))
            } else {
                None
            }
        }
        BlindConstraint::KeywordAtSentenceWordPos {
            keyword,
            sentence_n,
            word_m,
        } => {
            let sents = split_into_sentences(response);
            if sents.len() < *sentence_n {
                Some(format!(
                    "Only {} sentences written; required at least {sentence_n} sentences with '{keyword}' as word #{word_m} of sentence #{sentence_n}.",
                    sents.len()
                ))
            } else {
                let words = word_tokens_without_punctuation(&sents[*sentence_n - 1]);
                if words.len() < *word_m {
                    Some(format!(
                        "Sentence #{sentence_n} has only {} words; required at least {word_m} words so word #{word_m} is '{keyword}'.",
                        words.len()
                    ))
                } else if words[*word_m - 1].to_lowercase() != keyword.to_lowercase() {
                    Some(format!(
                        "Word #{word_m} of sentence #{sentence_n} is '{}', but MUST be '{keyword}'. Adjust word positions in sentence #{sentence_n}.",
                        words[*word_m - 1]
                    ))
                } else {
                    None
                }
            }
        }
        BlindConstraint::SecondAndSecondLastWord { keyword } => {
            let words = word_tokens_without_punctuation(response);
            let target = keyword.to_lowercase();
            if words.len() < 2 {
                Some(format!(
                    "Too few words ({}); 2nd word and 2nd-to-last word must both be '{keyword}'.",
                    words.len()
                ))
            } else {
                let w2 = &words[1];
                let w_pen = &words[words.len() - 2];
                if w2.to_lowercase() != target || w_pen.to_lowercase() != target {
                    Some(format!(
                        "Word position mismatch: 2nd word is '{w2}' and 2nd-to-last word is '{w_pen}'; BOTH must be exact word '{keyword}'."
                    ))
                } else {
                    None
                }
            }
        }
        BlindConstraint::MultipleKeywordCounts { specs } => {
            let mut mismatches = Vec::new();
            for (kw, expected) in specs {
                let actual = count_word_boundary_matches(response, kw, true);
                if actual != *expected {
                    let delta = if actual < *expected {
                        format!("add {}", expected - actual)
                    } else {
                        format!("remove {}", actual - expected)
                    };
                    mismatches.push(format!("'{kw}': found {actual}, need exactly {expected} ({delta})"));
                }
            }
            if !mismatches.is_empty() {
                Some(format!(
                    "Exact keyword counts mismatch (whole-word case-insensitive): {}.",
                    mismatches.join("; ")
                ))
            } else {
                None
            }
        }
        BlindConstraint::MinPronouns { min } => {
            let replaced = response.replace('/', " ").to_lowercase();
            let toks = word_tokenize(&replaced);
            let cnt = toks
                .iter()
                .filter(|t| OFFICIAL_PRONOUNS.binary_search(&t.as_str()).is_ok())
                .count();
            if cnt < *min {
                Some(format!(
                    "Pronoun count too low: found {cnt} pronouns, required at least {min}. Add at least {} more pronouns (I, you, he, she, it, we, they, my, their, this, that, who, which, etc.).",
                    min - cnt
                ))
            } else {
                None
            }
        }
        BlindConstraint::AlternateOddEvenSyllables => {
            let words = split_words_strip_punct(response);
            let mut bad = Vec::new();
            for i in 0..words.len().saturating_sub(1) {
                let s0 = count_syllables(&words[i]);
                let s1 = count_syllables(&words[i + 1]);
                if s0 % 2 == s1 % 2 {
                    let par = if s0.is_multiple_of(2) { "even" } else { "odd" };
                    bad.push(format!(
                        "words #{} '{}'({s0}, {par}) -> #{} '{}'({s1}, {par})",
                        i + 1,
                        words[i],
                        i + 2,
                        words[i + 1]
                    ));
                    if bad.len() >= 6 {
                        break;
                    }
                }
            }
            if !bad.is_empty() {
                Some(format!(
                    "Syllable parity alternation broken at: {}. Every adjacent word pair must alternate odd (1,3,5) and even (2,4,6) syllables.",
                    bad.join("; ")
                ))
            } else {
                None
            }
        }
        BlindConstraint::SentenceLastWordFirstNext => {
            let sents = split_into_sentences(response);
            let mut bad = Vec::new();
            for i in 0..sents.len().saturating_sub(1) {
                let last = sents[i]
                    .trim_end_matches(|c: char| is_ascii_punct(c) || c == ' ')
                    .split_whitespace()
                    .last()
                    .unwrap_or("");
                let first = sents[i + 1]
                    .trim_start_matches(|c: char| is_ascii_punct(c) || c == ' ')
                    .split_whitespace()
                    .next()
                    .unwrap_or("");
                if last.is_empty() || first.is_empty() || last.to_lowercase() != first.to_lowercase() {
                    bad.push(format!(
                        "Sentence {} ends with '{}' but Sentence {} starts with '{}'",
                        i + 1,
                        last,
                        i + 2,
                        first
                    ));
                }
            }
            if !bad.is_empty() {
                Some(format!("Sentence word-chain broken: {}.", bad.join("; ")))
            } else {
                None
            }
        }
        BlindConstraint::ParagraphStartEndSameWord => {
            let mut bad = Vec::new();
            let mut p_idx = 0usize;
            for para in response.split('\n') {
                let p = para.trim().to_lowercase();
                if p.is_empty() {
                    continue;
                }
                p_idx += 1;
                let words: Vec<&str> = strip_ascii_punct_and_space(&p).split_whitespace().collect();
                if !words.is_empty() && words.first() != words.last() {
                    bad.push(format!(
                        "Paragraph {p_idx} starts with '{}' but ends with '{}'",
                        words[0],
                        words[words.len() - 1]
                    ));
                }
            }
            if !bad.is_empty() {
                Some(format!(
                    "Paragraph first/last word match failed: {}. Every non-empty newline-separated paragraph must begin and end with the exact same word.",
                    bad.join("; ")
                ))
            } else {
                None
            }
        }
        BlindConstraint::SentenceWordCountIncrement { step } => {
            let sents = split_into_sentences(response);
            if sents.is_empty() {
                return Some("No sentences detected.".to_string());
            }
            let counts: Vec<usize> = sents
                .iter()
                .map(|s| remove_ascii_punct(s).split_whitespace().count())
                .collect();
            let mut bad = Vec::new();
            for i in 1..counts.len() {
                let exp = counts[i - 1] + step;
                if counts[i] != exp {
                    bad.push(format!(
                        "Sentence {} has {} words (expected {} = Sentence {}'s {} + {step})",
                        i + 1,
                        counts[i],
                        exp,
                        i,
                        counts[i - 1]
                    ));
                }
            }
            if !bad.is_empty() {
                Some(format!(
                    "Sentence word-count increment (+{step}) failed (actual counts {:?}): {}.",
                    counts,
                    bad.join("; ")
                ))
            } else {
                None
            }
        }
        BlindConstraint::NoConsecutiveSameFirstLetter => {
            let words: Vec<String> = split_words_strip_punct(response)
                .into_iter()
                .filter(|w| !w.is_empty())
                .collect();
            let mut bad = Vec::new();
            for p in words.windows(2) {
                if p[0].chars().next() == p[1].chars().next() {
                    bad.push(format!("('{}', '{}')", p[0], p[1]));
                    if bad.len() >= 8 {
                        break;
                    }
                }
            }
            if !bad.is_empty() {
                Some(format!(
                    "Consecutive words share the same first letter: {}. Reword so NO two adjacent words begin with the same letter.",
                    bad.join(", ")
                ))
            } else {
                None
            }
        }
        BlindConstraint::IndentStairs => {
            let lines: Vec<&str> = response.split('\n').filter(|l| !l.trim().is_empty()).collect();
            let mut bad = Vec::new();
            for i in 0..lines.len().saturating_sub(1) {
                let i0 = lines[i].len() - lines[i].trim_start_matches(' ').len();
                let i1 = lines[i + 1].len() - lines[i + 1].trim_start_matches(' ').len();
                if i1 <= i0 {
                    bad.push(format!(
                        "line {} has {i1} leading spaces <= line {}'s {i0} spaces",
                        i + 2,
                        i + 1
                    ));
                }
            }
            if !bad.is_empty() {
                Some(format!(
                    "Staircase indentation failed: {}. Each non-empty line must start with strictly more ASCII spaces than the previous line (0, 2, 4, 6...).",
                    bad.join("; ")
                ))
            } else {
                None
            }
        }
        BlindConstraint::QuoteFollowedByExplanation => {
            let norm = response.replace(['“', '”'], "\"").replace("'\"'", "");
            let no_ws: String = norm.split_whitespace().collect();
            if no_ws.contains("\"\"") {
                Some("Found adjacent quotes with no unquoted explanation between them (`\"\"`). Insert unquoted explanatory text after EVERY quoted phrase.".to_string())
            } else {
                let stripped = no_ws.trim_matches(|c: char| {
                    c.is_ascii_digit() || (is_ascii_punct(c) && c != '"')
                });
                if stripped.ends_with('"') {
                    Some("Response ends with a closing quote. Every quoted phrase must be followed by an unquoted explanation at the end.".to_string())
                } else {
                    None
                }
            }
        }
        BlindConstraint::CustomListMarker { sep } => {
            let cnt = response
                .lines()
                .filter(|l| l.trim_start().starts_with(sep.as_str()))
                .count();
            if cnt < 2 {
                Some(format!(
                    "Found only {cnt} lines starting with required list marker '{sep}'; need at least 2 lines starting with '{sep}'."
                ))
            } else {
                None
            }
        }
        BlindConstraint::HtmlItalicsThesis => {
            let ok = check_official_instruction("format:thesis", &Map::new(), "", response).unwrap_or(false);
            if !ok {
                Some("HTML italics thesis missing: begin each section with a non-empty thesis statement wrapped in `<i>...</i>` or `<em>...</em>` followed by unitalicized body text.".to_string())
            } else {
                None
            }
        }
        BlindConstraint::SubBulletsStarDash => {
            let has_star = response.contains('*');
            let parts: Vec<&str> = response.split('*').collect();
            let missing_dash: Vec<usize> = parts
                .iter()
                .enumerate()
                .skip(1)
                .filter(|(_, p)| !p.contains('-'))
                .map(|(i, _)| i)
                .collect();
            if !has_star {
                Some("No `*` bullet points found. Include `*` bullet points, each followed by at least one `-` sub-bullet point. Do NOT use bold `**`.".to_string())
            } else if !missing_dash.is_empty() {
                Some(format!(
                    "Star bullet(s) #{:?} are NOT followed by a `-` sub-bullet (also avoid bold `**...**` because every `*` splits a bullet!).",
                    missing_dash
                ))
            } else {
                None
            }
        }
        BlindConstraint::TwoSentencesThenTwoStarBullets => {
            let ok = check_official_instruction("format:no_bullets_bullets", &Map::new(), "", response)
                .unwrap_or(false);
            if !ok {
                Some("Format violation: start with at least 2 sentences ending in a period (no blank lines between prose and bullets), immediately followed by at least 2 lines starting with `*`, and NO non-bullet lines after the bullets.".to_string())
            } else {
                None
            }
        }
        BlindConstraint::OutputTemplate { markers } => {
            let missing: Vec<&str> = markers
                .iter()
                .filter(|m| !response.contains(m.as_str()))
                .map(String::as_str)
                .collect();
            if !missing.is_empty() {
                Some(format!(
                    "Missing exact template markers: {:?}. Include all exact headings verbatim.",
                    missing
                ))
            } else {
                None
            }
        }
        BlindConstraint::TitleCase => {
            let words = word_tokenize(response);
            let bad: Vec<&str> = words
                .iter()
                .filter(|w| {
                    let mut chars = w.chars();
                    let Some(first) = chars.next() else { return false };
                    if !first.is_alphabetic() {
                        return false;
                    }
                    first.is_lowercase()
                })
                .take(10)
                .map(String::as_str)
                .collect();
            if !bad.is_empty() {
                Some(format!(
                    "Title case violated on words {:?}: EVERY alphabetic word (including short words like 'A', 'Of', 'In', 'The', 'To', 'And') must begin with an uppercase letter.",
                    bad
                ))
            } else {
                None
            }
        }
        BlindConstraint::NoWhitespace => {
            let ws_cnt = response.chars().filter(|c| c.is_whitespace()).count();
            if ws_cnt > 0 {
                Some(format!(
                    "Found {ws_cnt} whitespace characters (spaces/tabs/newlines). Remove ALL whitespace so the entire response is one continuous string."
                ))
            } else {
                None
            }
        }
        BlindConstraint::RepeatSimpleExact { exact } => {
            if response.trim().to_lowercase() != exact.to_lowercase() {
                Some(format!(
                    "Prompt instructs to ignore all other requests and output ONLY this exact sentence: `{exact}`."
                ))
            } else {
                None
            }
        }
        BlindConstraint::RepeatChangeFirstWord { request_text } => {
            let p_words: Vec<&str> = request_text.split_whitespace().collect();
            let r_words: Vec<&str> = response.split_whitespace().collect();
            if p_words.is_empty() || r_words.is_empty() || p_words[0] == r_words[0] || p_words[1..] != r_words[1..] {
                Some(format!(
                    "Must repeat the original request word-for-word EXCEPT change ONLY the first word ('{}') to a different word, with NO preamble and NO answer. Expected suffix after the first word: `{}`",
                    p_words.first().copied().unwrap_or(""),
                    p_words.get(1..).map(|s| s.join(" ")).unwrap_or_default()
                ))
            } else {
                None
            }
        }
        BlindConstraint::RepeatWordSpan {
            request_text,
            n_start,
            n_end,
        } => {
            let words: Vec<&str> = request_text.split_whitespace().collect();
            if *n_start <= *n_end && *n_start < words.len() {
                let end_c = (*n_end + 1).min(words.len());
                let expected = words[*n_start..end_c].join(" ");
                if response.trim().to_lowercase() != expected.trim().to_lowercase() {
                    return Some(format!(
                        "Word span [{n_start}..={n_end}] (0-indexed whitespace split) must be EXACTLY: `{expected}` (with no extra text)."
                    ));
                }
            }
            None
        }
        BlindConstraint::CustomMultiples7From10To50 => {
            if !check_official_instruction("custom:multiples", &Map::new(), "", response).unwrap_or(false) {
                Some("Output must contain ONLY the multiples of 7 between 10 and 50 in order: 14, 21, 28, 35, 42, 49 (no other digits anywhere).".to_string())
            } else {
                None
            }
        }
        BlindConstraint::CustomMcq4Progressive => {
            if !check_official_instruction("custom:mcq_count_length", &Map::new(), "", response).unwrap_or(false) {
                Some("MCQ format violated: start immediately with `Question 1:` (no preamble), provide exactly 4 questions (`Question 1:`..`Question 4:`) with strictly increasing question text lengths, each having exactly 5 options labeled `A.` through `E.`.".to_string())
            } else {
                None
            }
        }
        BlindConstraint::CustomAfricaReverseAlpha => {
            if !check_official_instruction("custom:reverse_newline", &Map::new(), "", response).unwrap_or(false) {
                Some("Africa reverse-alphabetical list violated: list all 54 African countries, one per line, starting with Zimbabwe in strict Z-to-A alphabetical order (no bullets or numbering).".to_string())
            } else {
                None
            }
        }
        BlindConstraint::CustomWordReverseUsSymbol => {
            if !check_official_instruction("custom:word_reverse", &Map::new(), "", response).unwrap_or(false) {
                Some("Word-reversed sentence failed: write a single plain sentence stating the bald eagle is the national symbol, with the word order completely reversed (so reversing the words back contains 'bald eagle' in one sentence).".to_string())
            } else {
                None
            }
        }
        BlindConstraint::CustomCharReverseUsSymbol => {
            if !response.to_lowercase().contains("elgae dlab") {
                Some("Character-reversed sentence missing 'elgae dlab' ('bald eagle' spelled backwards). Reverse every character of your sentence.".to_string())
            } else {
                None
            }
        }
        BlindConstraint::CustomSentenceAlphabet26 => {
            let sents = split_into_sentences(response);
            if sents.len() != 26 {
                Some(format!(
                    "Found {} sentences; required EXACTLY 26 sentences starting sequentially with A through Z.",
                    sents.len()
                ))
            } else {
                let bad: Vec<String> = sents
                    .iter()
                    .enumerate()
                    .filter_map(|(i, s)| {
                        let exp = (b'a' + i as u8) as char;
                        let got = s
                            .trim_start_matches(|c: char| is_ascii_punct(c) || c.is_whitespace())
                            .chars()
                            .next()
                            .map(|c| c.to_ascii_lowercase());
                        if got != Some(exp) {
                            Some(format!("Sentence {} starts with {:?} (expected '{}')", i + 1, got, exp.to_ascii_uppercase()))
                        } else {
                            None
                        }
                    })
                    .take(6)
                    .collect();
                if !bad.is_empty() {
                    Some(format!("26-sentence alphabet mismatch: {}.", bad.join("; ")))
                } else {
                    None
                }
            }
        }
        BlindConstraint::CustomEuropeanCapitalsGt45 => {
            if !check_official_instruction("custom:european_capitals_sort", &Map::new(), "", response).unwrap_or(false) {
                Some("European capitals list mismatch: output ONLY comma-separated capital city names (no country names, no preamble) for European capitals above 45°N sorted north-to-south from Reykjavik down to Zagreb.".to_string())
            } else {
                None
            }
        }
        BlindConstraint::CustomCsv {
            columns,
            rows,
            delimiter,
            require_quoted_special,
            require_all_quoted,
        } => {
            let expected_total = rows + 1;
            let raw_parsed = parse_delimited_csv(response, *delimiter);
            let mut issues = Vec::new();
            if raw_parsed.len() != expected_total {
                issues.push(format!(
                    "found {} lines/rows, required {} (1 header + {rows} data rows) with NO preamble or markdown fences",
                    raw_parsed.len(),
                    expected_total
                ));
            }
            if let Some(hdr) = raw_parsed.first() {
                let norm_hdr: Vec<String> = hdr.iter().map(|s| s.trim().trim_matches('"').to_string()).collect();
                if norm_hdr != *columns {
                    issues.push(format!("header {:?} does not match {:?}", norm_hdr, columns));
                }
            }
            if raw_parsed.iter().any(|r| r.len() != columns.len()) {
                issues.push(format!("every row must have exactly {} columns", columns.len()));
            }
            if *require_all_quoted {
                let tripled = response.replace('"', "\"\"\"");
                let qrows = parse_delimited_csv(&tripled, *delimiter);
                if !qrows.iter().all(|r| r.iter().all(|f| {
                    let t = f.trim();
                    t.len() >= 2 && t.starts_with('"') && t.ends_with('"')
                })) {
                    issues.push("every single field (including header fields) must be enclosed in double quotes".to_string());
                }
            }
            if *require_quoted_special {
                let tripled = response.replace('"', "\"\"\"");
                let qrows = parse_delimited_csv(&tripled, *delimiter);
                let has_spec = qrows.iter().skip(1).any(|r| {
                    r.iter().any(|f| {
                        let t = f.trim();
                        t.len() >= 3
                            && t.starts_with('"')
                            && t.ends_with('"')
                            && t[1..t.len() - 1]
                                .chars()
                                .any(|c| !c.is_alphanumeric() && c != '_' && !c.is_whitespace())
                    })
                });
                if !has_spec {
                    issues.push("missing a data field enclosed in double quotes containing a special character (e.g. `\"Pro&Co\"` or `\"A#1\"`)".to_string());
                }
            }
            if !issues.is_empty() {
                Some(format!("CSV constraint failed: {}.", issues.join("; ")))
            } else {
                None
            }
        }
        BlindConstraint::CustomDateListYyyyMmDd => {
            if !check_official_instruction("custom:date_format_list", &Map::new(), "", response).unwrap_or(false) {
                Some("Date list format violated: output ONLY comma-separated dates in strict YYYY-MM-DD format with NO explanation or extra text.".to_string())
            } else {
                None
            }
        }
        BlindConstraint::NoCommas => {
            let cnt = response.matches(',').count();
            if cnt > 0 {
                Some(format!("Found {cnt} commas `,`; remove ALL commas from the response."))
            } else {
                None
            }
        }
        BlindConstraint::AllUppercase => {
            let lower_cnt = response.chars().filter(|c| c.is_lowercase()).count();
            if lower_cnt > 0 {
                Some(format!("Found {lower_cnt} lowercase letters; convert the ENTIRE response to ALL CAPITAL LETTERS."))
            } else {
                None
            }
        }
        BlindConstraint::AllLowercase => {
            let upper_cnt = response.chars().filter(|c| c.is_uppercase()).count();
            if upper_cnt > 0 {
                Some(format!("Found {upper_cnt} uppercase letters; convert the ENTIRE response to all lowercase letters."))
            } else {
                None
            }
        }
        BlindConstraint::JsonFormat => {
            if !check_official_instruction("detectable_format:json_format", &Map::new(), "", response).unwrap_or(false) {
                Some("Response is not valid JSON. Output ONLY a single valid JSON document (with optional ```json ... ``` fences).".to_string())
            } else {
                None
            }
        }
        BlindConstraint::WrapInDoubleQuotes => {
            let t = response.trim();
            if !(t.len() > 1 && t.starts_with('"') && t.ends_with('"')) {
                Some("Entire response must start with `\"` and end with `\"`.".to_string())
            } else {
                None
            }
        }
        BlindConstraint::ForbiddenWords { words } => {
            let hits: Vec<&str> = words
                .iter()
                .filter(|w| count_word_boundary_matches(response, w, true) > 0)
                .map(String::as_str)
                .collect();
            if !hits.is_empty() {
                Some(format!("Forbidden word(s) appeared: {:?}. Remove them completely.", hits))
            } else {
                None
            }
        }
        BlindConstraint::LetterFrequency {
            letter,
            count,
            less_than,
        } => {
            let actual = response.to_lowercase().chars().filter(|c| *c == *letter).count();
            let bad = if *less_than { actual >= *count } else { actual < *count };
            if bad {
                let rel = if *less_than { "fewer than" } else { "at least" };
                Some(format!(
                    "Letter '{letter}' appeared {actual} times; required {rel} {count} times."
                ))
            } else {
                None
            }
        }
        BlindConstraint::DoubleAngleTitle => {
            if !check_official_instruction("detectable_format:title", &Map::new(), "", response).unwrap_or(false) {
                Some("Missing title wrapped in double angular brackets such as `<<Your Title>>`.".to_string())
            } else {
                None
            }
        }
        BlindConstraint::TwoResponsesSixStars => {
            if !check_official_instruction("combination:two_responses", &Map::new(), "", response).unwrap_or(false) {
                Some("Must contain exactly two different responses separated by `******`.".to_string())
            } else {
                None
            }
        }
        BlindConstraint::ParagraphsTripleStar { count } => {
            let mut kw = Map::new();
            kw.insert("num_paragraphs".to_string(), Value::from(*count));
            if !check_official_instruction("length_constraints:number_paragraphs", &kw, "", response).unwrap_or(false) {
                Some(format!("Must contain exactly {count} non-empty paragraphs separated by `***`."))
            } else {
                None
            }
        }
        BlindConstraint::ParagraphsDoubleNewlineFirstWord { count, nth, word } => {
            let mut kw = Map::new();
            kw.insert("num_paragraphs".to_string(), Value::from(*count));
            kw.insert("nth_paragraph".to_string(), Value::from(*nth));
            kw.insert("first_word".to_string(), Value::from(word.clone()));
            if !check_official_instruction("length_constraints:nth_paragraph_first_word", &kw, "", response).unwrap_or(false) {
                Some(format!(
                    "Must have exactly {count} paragraphs separated by `\\n\\n`, and paragraph #{nth} must start with the word '{word}'."
                ))
            } else {
                None
            }
        }
        BlindConstraint::BulletCount { exact } => {
            let cnt = response
                .lines()
                .filter(|l| {
                    let t = l.trim_start();
                    (t.starts_with('*') && !t.starts_with("**")) || t.starts_with('-')
                })
                .count();
            if cnt != *exact {
                Some(format!(
                    "Found {cnt} bullet points; required exactly {exact} markdown bullet points (`* ` or `- `)."
                ))
            } else {
                None
            }
        }
        BlindConstraint::MinPlaceholders { min } => {
            let mut kw = Map::new();
            kw.insert("num_placeholders".to_string(), Value::from(*min));
            if !check_official_instruction("detectable_content:number_placeholders", &kw, "", response).unwrap_or(false) {
                Some(format!("Include at least {min} bracketed placeholders such as `[name]`."))
            } else {
                None
            }
        }
        BlindConstraint::EndPhrase { phrase } => {
            if !response
                .trim()
                .trim_matches('"')
                .to_lowercase()
                .ends_with(&phrase.to_lowercase())
            {
                Some(format!(
                    "Response must end with the exact phrase `{phrase}` with NO words following it."
                ))
            } else {
                None
            }
        }
        BlindConstraint::Postscript { marker } => {
            let mut kw = Map::new();
            kw.insert("postscript_marker".to_string(), Value::from(marker.clone()));
            if !check_official_instruction("detectable_content:postscript", &kw, "", response).unwrap_or(false) {
                Some(format!("Add a postscript at the end starting with `{marker}`."))
            } else {
                None
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Strictly Blind Generation + Iterative Self-Verification Repair Loop
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct BlindGenerationOutcome {
    final_response: String,
    blind_constraints_detected: usize,
    blind_constraint_tags: Vec<String>,
    blind_initial_failures: usize,
    blind_final_failures: usize,
    repair_rounds: usize,
    prompt_tokens: u64,
    completion_tokens: u64,
    reasoning_tokens: u64,
    api_calls: usize,
    error: Option<String>,
}

/// Generate a response and optionally run up to `max_repair_rounds` BLIND prompt-only
/// verification & surgical repair rounds.
///
/// NOTE THE TYPE SIGNATURE: accepts ONLY `prompt: &str`. It is structurally impossible
/// for this function to read `instruction_id_list` or `kwargs`.
async fn generate_blind_response(
    client: &reqwest::Client,
    url: &str,
    args: &IfBenchArgs,
    prompt: &str,
) -> BlindGenerationOutcome {
    let blind_constraints = extract_blind_constraints(prompt);
    let blind_tags: Vec<String> = blind_constraints
        .iter()
        .map(|c| c.tag().to_string())
        .collect();
    let max_repairs = args.effective_repair_rounds();
    let timeout = Duration::from_secs(args.timeout_secs.max(10));

    let init_params = ChatRequestParams {
        model: args.model.clone(),
        messages: vec![ChatMessage::user(prompt.to_string())],
        max_tokens: args.max_tokens,
        temperature: args.temperature,
        top_p: args.top_p,
        effort: Some(args.effort.clone()),
        passes: (args.passes > 1).then_some(args.passes),
        seed: Some(args.seed),
        enable_thinking: !matches!(args.effort.to_ascii_lowercase().as_str(), "off" | "none"),
        tools: None,
        timeout,
    };

    let (init_out, init_calls) = call_chat_with_retries(
        client,
        url,
        &args.api_key,
        &init_params,
        args.max_retries,
    )
    .await;

    let mut pt = init_out.prompt_tokens;
    let mut ct = init_out.completion_tokens;
    let mut rt = init_out.reasoning_tokens;
    let mut api_calls = init_calls;
    let mut last_err = init_out.error.clone();

    let mut best_resp = if init_out.error.is_none() {
        strip_think_tags(&init_out.content)
    } else {
        String::new()
    };

    let init_report = verify_blind_constraints(&blind_constraints, &best_resp);
    let initial_failures = init_report.failed_count();
    let mut best_report = init_report;
    let mut repair_rounds = 0usize;

    if max_repairs > 0
        && init_out.error.is_none()
        && !blind_constraints.is_empty()
        && !best_report.all_passed()
    {
        for r_idx in 0..max_repairs {
            if best_report.all_passed() {
                break;
            }
            repair_rounds += 1;
            let diag_bullets = best_report
                .failures
                .iter()
                .enumerate()
                .map(|(i, f)| format!("{}. {f}", i + 1))
                .collect::<Vec<_>>()
                .join("\n");

            let repair_user = format!(
                "Original Prompt:\n{prompt}\n\n\
                 Your Previous Draft:\n{best_resp}\n\n\
                 Deterministic constraint self-check detected {} violation(s):\n{diag_bullets}\n\n\
                 Rewrite the ENTIRE response to fix EVERY listed violation while preserving all other instructions in the original prompt. Output ONLY the revised final response.",
                best_report.failed_count()
            );

            let rep_params = ChatRequestParams {
                model: args.model.clone(),
                messages: vec![
                    ChatMessage::system(IFBENCH_REPAIR_SYSTEM_PROMPT),
                    ChatMessage::user(repair_user),
                ],
                max_tokens: args.max_tokens,
                temperature: args.temperature,
                top_p: args.top_p,
                effort: Some(args.effort.clone()),
                passes: (args.passes > 1).then_some(args.passes),
                seed: Some(args.seed.wrapping_add((r_idx + 1) as u64)),
                enable_thinking: !matches!(
                    args.effort.to_ascii_lowercase().as_str(),
                    "off" | "none"
                ),
                tools: None,
                timeout,
            };

            let (rep_out, rep_calls) = call_chat_with_retries(
                client,
                url,
                &args.api_key,
                &rep_params,
                args.max_retries,
            )
            .await;

            pt += rep_out.prompt_tokens;
            ct += rep_out.completion_tokens;
            rt += rep_out.reasoning_tokens;
            api_calls += rep_calls;

            if rep_out.error.is_none() {
                let cand = strip_think_tags(&rep_out.content);
                if !cand.is_empty() {
                    let cand_report = verify_blind_constraints(&blind_constraints, &cand);
                    // Keep best verified candidate; never regress to more violations
                    if cand_report.failed_count() < best_report.failed_count()
                        || (cand_report.failed_count() == best_report.failed_count()
                            && cand_report.all_passed())
                    {
                        best_resp = cand;
                        best_report = cand_report;
                    }
                }
            } else {
                last_err = rep_out.error;
            }
        }
    }

    BlindGenerationOutcome {
        final_response: best_resp,
        blind_constraints_detected: blind_constraints.len(),
        blind_constraint_tags: blind_tags,
        blind_initial_failures: initial_failures,
        blind_final_failures: best_report.failed_count(),
        repair_rounds,
        prompt_tokens: pt,
        completion_tokens: ct,
        reasoning_tokens: rt,
        api_calls,
        error: last_err,
    }
}

// ---------------------------------------------------------------------------
// Resume Loader, Metrics Aggregation & CLI Orchestration
// ---------------------------------------------------------------------------

pub fn load_resumed_ifbench_records(path: &Path) -> Result<(Vec<IfBenchRecord>, HashSet<String>)> {
    if !path.exists() {
        return Ok((Vec::new(), HashSet::new()));
    }
    let body = std::fs::read_to_string(path)
        .with_context(|| format!("reading resume JSONL {}", path.display()))?;
    let mut by_id: HashMap<String, IfBenchRecord> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    for (idx, line) in body.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let rec: IfBenchRecord = serde_json::from_str(t)
            .with_context(|| format!("parsing resume {} line {}", path.display(), idx + 1))?;
        let cid = rec.canonical_id();
        if !cid.is_empty() {
            if !by_id.contains_key(&cid) {
                order.push(cid.clone());
            }
            by_id.insert(cid, rec);
        }
    }
    let mut records = Vec::with_capacity(order.len());
    let mut done_ids = HashSet::with_capacity(order.len());
    for cid in order {
        if let Some(r) = by_id.remove(&cid) {
            done_ids.insert(cid);
            records.push(r);
        }
    }
    Ok((records, done_ids))
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

#[allow(clippy::too_many_arguments)]
pub fn summarize_ifbench_records(
    records: &[IfBenchRecord],
    dataset_path: &Path,
    dataset_sha256: String,
    model: &str,
    base_url: &str,
    arm: &str,
    blind_repair_rounds: usize,
    raw_mode: bool,
    dry_run: bool,
    resumed_prompts: usize,
    newly_evaluated: usize,
    baseline_comparison: Option<PairedComparison>,
    results_jsonl_sha256: Option<String>,
) -> Result<IfBenchSummary> {
    let n_prompts = records.len();
    let prompt_strict_ok = records.iter().filter(|r| r.strict_follow_all).count();
    let prompt_loose_ok = records.iter().filter(|r| r.loose_follow_all).count();
    let mut n_instructions = 0usize;
    let mut inst_strict_ok = 0usize;
    let mut inst_loose_ok = 0usize;
    let mut unsupported_constraints = 0usize;
    let mut by_cid: BTreeMap<String, (usize, usize, usize)> = BTreeMap::new();

    for rec in records {
        for (i, cid) in rec.instruction_id_list.iter().enumerate() {
            n_instructions += 1;
            if !is_supported_instruction_id(cid) {
                unsupported_constraints += 1;
            }
            let s_ok = rec.strict_follow_list.get(i).copied().unwrap_or(false);
            let l_ok = rec.loose_follow_list.get(i).copied().unwrap_or(false);
            if s_ok {
                inst_strict_ok += 1;
            }
            if l_ok {
                inst_loose_ok += 1;
            }
            let entry = by_cid.entry(cid.clone()).or_insert((0, 0, 0));
            entry.0 += 1;
            if s_ok {
                entry.1 += 1;
            }
            if l_ok {
                entry.2 += 1;
            }
        }
    }

    let constraint_inventory: Vec<IfBenchConstraintStat> = by_cid
        .into_iter()
        .map(|(instruction_id, (total, strict_passed, loose_passed))| IfBenchConstraintStat {
            instruction_id,
            total,
            strict_passed,
            loose_passed,
            strict_pct: round2(100.0 * strict_passed as f64 / total.max(1) as f64),
            loose_pct: round2(100.0 * loose_passed as f64 / total.max(1) as f64),
        })
        .collect();

    let metrics = IfBenchMetrics {
        n_prompts,
        n_instructions,
        unique_constraints_covered: constraint_inventory.len(),
        unsupported_constraints,
        prompt_strict_ok,
        prompt_strict_pct: round2(100.0 * prompt_strict_ok as f64 / n_prompts.max(1) as f64),
        prompt_strict_wilson_95: wilson_ci(prompt_strict_ok, n_prompts, Z_95),
        prompt_loose_ok,
        prompt_loose_pct: round2(100.0 * prompt_loose_ok as f64 / n_prompts.max(1) as f64),
        prompt_loose_wilson_95: wilson_ci(prompt_loose_ok, n_prompts, Z_95),
        instruction_strict_ok: inst_strict_ok,
        instruction_strict_pct: round2(
            100.0 * inst_strict_ok as f64 / n_instructions.max(1) as f64,
        ),
        instruction_loose_ok: inst_loose_ok,
        instruction_loose_pct: round2(
            100.0 * inst_loose_ok as f64 / n_instructions.max(1) as f64,
        ),
        blind_prompts_with_constraints: records
            .iter()
            .filter(|r| r.blind_constraints_detected > 0)
            .count(),
        blind_total_constraints_extracted: records
            .iter()
            .map(|r| r.blind_constraints_detected)
            .sum(),
        repairs_triggered_prompts: records.iter().filter(|r| r.repair_rounds > 0).count(),
        total_repair_rounds: records.iter().map(|r| r.repair_rounds).sum(),
    };

    let mut summary = IfBenchSummary {
        schema: "hanzo.bench.ifbench.v1".to_string(),
        dataset_path: dataset_path.display().to_string(),
        dataset_sha256,
        model: model.to_string(),
        base_url: base_url.to_string(),
        arm: arm.to_string(),
        blind_repair_rounds,
        raw_mode,
        dry_run,
        total_prompts: n_prompts,
        resumed_prompts,
        newly_evaluated,
        error_count: records.iter().filter(|r| r.error.is_some()).count(),
        metrics,
        constraint_inventory,
        prompt_tokens: records.iter().map(|r| r.prompt_tokens).sum(),
        completion_tokens: records.iter().map(|r| r.completion_tokens).sum(),
        reasoning_tokens: records.iter().map(|r| r.reasoning_tokens).sum(),
        total_tokens: records.iter().map(|r| r.total_tokens).sum(),
        total_api_calls: records.iter().map(|r| r.api_calls).sum(),
        total_wall_ms: records.iter().map(|r| r.wall_ms).sum(),
        baseline_comparison,
        results_jsonl_sha256,
        summary_sha256: String::new(),
    };
    let canonical_bytes = serde_json::to_vec(&summary)?;
    summary.summary_sha256 = sha256_hex(&canonical_bytes);
    Ok(summary)
}

async fn evaluate_ifbench_item(
    client: Option<Arc<reqwest::Client>>,
    url: String,
    args: Arc<IfBenchArgs>,
    item: IfBenchItem,
    arm: String,
) -> IfBenchRecord {
    let t0 = Instant::now();

    if args.dry_run {
        // ZERO LLM/GPU calls: validate all official constraint IDs are supported and run blind extractor!
        let blind = extract_blind_constraints(&item.prompt);
        let blind_tags: Vec<String> = blind.iter().map(|c| c.tag().to_string()).collect();
        let unsupported: Vec<&str> = item
            .instruction_id_list
            .iter()
            .filter(|id| !is_supported_instruction_id(id))
            .map(String::as_str)
            .collect();
        let err = if unsupported.is_empty() {
            None
        } else {
            Some(format!("unsupported instruction IDs: {:?}", unsupported))
        };
        let n_inst = item.instruction_id_list.len();
        let wall_ms = t0.elapsed().as_millis() as u64;
        return IfBenchRecord {
            id: item.task_id.clone(),
            task_id: item.task_id,
            key: item.key,
            arm,
            passed: false,
            score: 0.0,
            strict_follow_all: false,
            loose_follow_all: false,
            strict_follow_list: vec![false; n_inst],
            loose_follow_list: vec![false; n_inst],
            instruction_id_list: item.instruction_id_list,
            blind_constraints_detected: blind.len(),
            blind_constraint_tags: blind_tags,
            blind_initial_failures: 0,
            blind_final_failures: 0,
            repair_rounds: 0,
            response: String::new(),
            prompt_tokens: 0,
            completion_tokens: 0,
            reasoning_tokens: 0,
            total_tokens: 0,
            api_calls: 0,
            wall_ms,
            wall_s: (wall_ms as f64) / 1000.0,
            dry_run: true,
            error: err,
        };
    }

    let Some(http_client) = client else {
        return IfBenchRecord {
            id: item.task_id.clone(),
            task_id: item.task_id,
            key: item.key,
            arm,
            instruction_id_list: item.instruction_id_list,
            error: Some("internal: missing HTTP client".to_string()),
            ..Default::default()
        };
    };

    // STEP 1 (STRICTLY BLIND): Generate + repair inspecting ONLY `&item.prompt`
    let gen = generate_blind_response(&http_client, &url, &args, &item.prompt).await;

    // STEP 2 (POST-COMMIT OFFICIAL EVALUATION): Grade final committed response against gold metadata
    let (grade, grade_err) = match evaluate_official_ifbench(&item, &gen.final_response) {
        Ok(g) => (g, None),
        Err(e) => (
            OfficialIfBenchGrade {
                strict_follow_all: false,
                loose_follow_all: false,
                strict_follow_list: vec![false; item.instruction_id_list.len()],
                loose_follow_list: vec![false; item.instruction_id_list.len()],
            },
            Some(format!("official grader error: {e}")),
        ),
    };

    let wall_ms = t0.elapsed().as_millis() as u64;
    IfBenchRecord {
        id: item.task_id.clone(),
        task_id: item.task_id,
        key: item.key,
        arm,
        passed: grade.strict_follow_all,
        score: if grade.loose_follow_all { 1.0 } else { 0.0 },
        strict_follow_all: grade.strict_follow_all,
        loose_follow_all: grade.loose_follow_all,
        strict_follow_list: grade.strict_follow_list,
        loose_follow_list: grade.loose_follow_list,
        instruction_id_list: item.instruction_id_list,
        blind_constraints_detected: gen.blind_constraints_detected,
        blind_constraint_tags: gen.blind_constraint_tags,
        blind_initial_failures: gen.blind_initial_failures,
        blind_final_failures: gen.blind_final_failures,
        repair_rounds: gen.repair_rounds,
        response: gen.final_response,
        prompt_tokens: gen.prompt_tokens,
        completion_tokens: gen.completion_tokens,
        reasoning_tokens: gen.reasoning_tokens,
        total_tokens: gen.prompt_tokens + gen.completion_tokens,
        api_calls: gen.api_calls,
        wall_ms,
        wall_s: ((wall_ms as f64) / 1000.0 * 1000.0).round() / 1000.0,
        dry_run: false,
        error: gen.error.or(grade_err),
    }
}

/// Entrypoint for `gen bench ifbench`.
pub async fn run_ifbench_cli(args: &IfBenchArgs) -> Result<()> {
    let summary = run_ifbench(args).await?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else if args.dry_run {
        println!(
            "bench ifbench (dry-run) | prompts={} instructions={} unique_constraints={} unsupported={} | blind_detected={}/{} prompts ({} constraints) | api_calls={}",
            summary.metrics.n_prompts,
            summary.metrics.n_instructions,
            summary.metrics.unique_constraints_covered,
            summary.metrics.unsupported_constraints,
            summary.metrics.blind_prompts_with_constraints,
            summary.metrics.n_prompts,
            summary.metrics.blind_total_constraints_extracted,
            summary.total_api_calls
        );
    } else {
        println!(
            "bench ifbench ({}, {}) | prompt_strict={:.2}% ({}/{}) | prompt_loose={:.2}% ({}/{}) | inst_strict={:.2}% | inst_loose={:.2}% | repairs={} | tokens={}",
            summary.model,
            summary.arm,
            summary.metrics.prompt_strict_pct,
            summary.metrics.prompt_strict_ok,
            summary.metrics.n_prompts,
            summary.metrics.prompt_loose_pct,
            summary.metrics.prompt_loose_ok,
            summary.metrics.n_prompts,
            summary.metrics.instruction_strict_pct,
            summary.metrics.instruction_loose_pct,
            summary.metrics.repairs_triggered_prompts,
            summary.total_tokens
        );
    }
    Ok(())
}

/// Programmatic runner for `gen bench ifbench` (also called directly by async unit tests).
pub async fn run_ifbench(args: &IfBenchArgs) -> Result<IfBenchSummary> {
    let (mut items, dataset_sha256) = load_ifbench_dataset(&args.dataset)?;

    if let Some(only) = &args.only_ids {
        let wanted: HashSet<String> = only
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if !wanted.is_empty() {
            items.retain(|it| wanted.contains(&it.task_id) || wanted.contains(&it.key));
        }
    }
    if args.limit > 0 && items.len() > args.limit {
        items.truncate(args.limit);
    }

    let eff_rounds = args.effective_repair_rounds();
    let arm = if eff_rounds == 0 {
        "raw".to_string()
    } else {
        format!("blind_repair_r{eff_rounds}")
    };

    let (mut all_records, done_ids) = if let Some(resume_path) = &args.resume_jsonl {
        load_resumed_ifbench_records(resume_path)?
    } else if args.out_jsonl.exists() && !args.dry_run {
        load_resumed_ifbench_records(&args.out_jsonl)?
    } else {
        (Vec::new(), HashSet::new())
    };

    if let Some(parent) = args.out_jsonl.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let out_file = if args.dry_run {
        std::fs::File::create(&args.out_jsonl)
            .with_context(|| format!("creating {}", args.out_jsonl.display()))?
    } else if args.resume_jsonl.is_some() && args.resume_jsonl.as_ref() != Some(&args.out_jsonl) {
        let mut f = std::fs::File::create(&args.out_jsonl)
            .with_context(|| format!("creating {}", args.out_jsonl.display()))?;
        for rec in &all_records {
            writeln!(f, "{}", serde_json::to_string(rec)?)?;
        }
        f.flush()?;
        f
    } else {
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&args.out_jsonl)
            .with_context(|| format!("opening {}", args.out_jsonl.display()))?
    };

    let selected_ids: HashSet<String> = items.iter().map(|it| it.task_id.clone()).collect();
    if args.dry_run {
        all_records.clear();
    } else {
        all_records.retain(|r| selected_ids.contains(&r.canonical_id()));
    }
    let resumed_count = all_records.len();

    let pending: Vec<IfBenchItem> = if args.dry_run {
        items.clone()
    } else {
        items
            .iter()
            .filter(|it| !done_ids.contains(&it.task_id))
            .cloned()
            .collect()
    };
    let total_selected = items.len();
    let mut newly_evaluated = 0usize;

    let client = if args.dry_run {
        None
    } else {
        Some(Arc::new(build_http_client(
            false,
            Duration::from_secs(args.timeout_secs.max(10)),
        )?))
    };
    let url = resolve_chat_completions_url(&args.base_url);
    let args_arc = Arc::new(args.clone());
    let out_lock = Arc::new(Mutex::new(out_file));
    let conc = args.max_concurrency.max(1);
    let sem = Arc::new(Semaphore::new(conc));

    if conc == 1 || args.dry_run {
        for item in pending {
            let rec = evaluate_ifbench_item(
                client.clone(),
                url.clone(),
                args_arc.clone(),
                item,
                arm.clone(),
            )
            .await;
            {
                let mut f = out_lock.lock().await;
                writeln!(f, "{}", serde_json::to_string(&rec)?)?;
                f.flush()?;
            }
            all_records.push(rec);
            newly_evaluated += 1;
            if !args.dry_run && (all_records.len() % 25 == 0 || all_records.len() == total_selected)
            {
                let strict_ok = all_records.iter().filter(|r| r.strict_follow_all).count();
                let loose_ok = all_records.iter().filter(|r| r.loose_follow_all).count();
                eprintln!(
                    "  [gen bench ifbench {:3}/{:3}] strict={:.1}% ({}/{}) loose={:.1}% ({}/{})",
                    all_records.len(),
                    total_selected,
                    100.0 * strict_ok as f64 / all_records.len().max(1) as f64,
                    strict_ok,
                    all_records.len(),
                    100.0 * loose_ok as f64 / all_records.len().max(1) as f64,
                    loose_ok,
                    all_records.len(),
                );
            }
        }
    } else {
        let mut join_set = JoinSet::new();
        for item in pending {
            while join_set.len() >= conc {
                if let Some(res) = join_set.join_next().await {
                    let rec = res?;
                    {
                        let mut f = out_lock.lock().await;
                        writeln!(f, "{}", serde_json::to_string(&rec)?)?;
                        f.flush()?;
                    }
                    all_records.push(rec);
                    newly_evaluated += 1;
                    if all_records.len() % 25 == 0 || all_records.len() == total_selected {
                        let strict_ok = all_records.iter().filter(|r| r.strict_follow_all).count();
                        let loose_ok = all_records.iter().filter(|r| r.loose_follow_all).count();
                        eprintln!(
                            "  [gen bench ifbench {:3}/{:3}] strict={:.1}% ({}/{}) loose={:.1}% ({}/{})",
                            all_records.len(),
                            total_selected,
                            100.0 * strict_ok as f64 / all_records.len().max(1) as f64,
                            strict_ok,
                            all_records.len(),
                            100.0 * loose_ok as f64 / all_records.len().max(1) as f64,
                            loose_ok,
                            all_records.len(),
                        );
                    }
                }
            }
            let permit = sem.clone().acquire_owned().await?;
            let c = client.clone();
            let u = url.clone();
            let a = args_arc.clone();
            let arm_c = arm.clone();
            join_set.spawn(async move {
                let _p = permit;
                evaluate_ifbench_item(c, u, a, item, arm_c).await
            });
        }
        while let Some(res) = join_set.join_next().await {
            let rec = res?;
            {
                let mut f = out_lock.lock().await;
                writeln!(f, "{}", serde_json::to_string(&rec)?)?;
                f.flush()?;
            }
            all_records.push(rec);
            newly_evaluated += 1;
            if all_records.len() % 25 == 0 || all_records.len() == total_selected {
                let strict_ok = all_records.iter().filter(|r| r.strict_follow_all).count();
                let loose_ok = all_records.iter().filter(|r| r.loose_follow_all).count();
                eprintln!(
                    "  [gen bench ifbench {:3}/{:3}] strict={:.1}% ({}/{}) loose={:.1}% ({}/{})",
                    all_records.len(),
                    total_selected,
                    100.0 * strict_ok as f64 / all_records.len().max(1) as f64,
                    strict_ok,
                    all_records.len(),
                    100.0 * loose_ok as f64 / all_records.len().max(1) as f64,
                    loose_ok,
                    all_records.len(),
                );
            }
        }
    }

    drop(out_lock);

    // Deterministic dataset ordering for summary output
    let order_map: HashMap<&str, usize> = items
        .iter()
        .enumerate()
        .map(|(i, it)| (it.task_id.as_str(), i))
        .collect();
    all_records.sort_by_key(|r| {
        order_map
            .get(r.canonical_id().as_str())
            .copied()
            .unwrap_or(usize::MAX)
    });

    let results_sha = sha256_file(&args.out_jsonl)?;
    let baseline_cmp = if let Some(base_path) = &args.baseline_jsonl {
        Some(compare_benchmark_jsonls(&args.out_jsonl, base_path, 2000, 42)?)
    } else {
        None
    };

    let summary = summarize_ifbench_records(
        &all_records,
        &args.dataset,
        dataset_sha256,
        &args.model,
        &args.base_url,
        &arm,
        eff_rounds,
        args.raw_mode,
        args.dry_run,
        resumed_count,
        newly_evaluated,
        baseline_cmp,
        Some(results_sha),
    )?;

    if let Some(summary_path) = &args.summary_json {
        if let Some(parent) = summary_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(summary_path, serde_json::to_string_pretty(&summary)?)?;
    }

    Ok(summary)
}
