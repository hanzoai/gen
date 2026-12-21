//! Full Recursive Self-Improvement (RSI) & Zen 8 Neural Hacking Toolkit
//! (`--toolkit rsi`), pure Rust, orthogonal, fail-closed, enforcing HIP-0369 §14
//! immutable safety boundaries across every primitive:
//! - `corpus`: JSONL inspection, SHA-256 `cert -> manifest -> partition` verification,
//!   SPDX license bucket auditing, and exact 13-gram decontamination.
//! - `probe`: engine-direct `/v1/learning/identity` & `/v1/models` (refusing gateway
//!   aliases), local checkpoint SHA-256, and numerical activation/matrix spectrum analysis.
//! - `edit`: content-addressed SHA-256 MVCC snapshots & atomic rollback, frozen-tensor
//!   SHA-256 verification (`shared_expert`, `ple`, `embed_tokens`, `lm_head`), and pure-Rust
//!   null-space drift verification (`< 1e-12`, rejecting zero-delta edits).
//! - `quant`: BF16-vs-quantized SNR/MSE/max-err/Forward-KL parity analysis & local format audit.
//! - `memory`: HMEM 2.0 5-timescale workspace memory store with tombstones, SHA-256 integrity,
//!   and sealed-benchmark refusal.
//! - `harness`: safe, reversible Zen 8 harness self-modification (`inspect | diff | propose |
//!   snapshot | rollback | validate`) refusing any mutation to immutable boundaries.
//! - `eval`: strictly read-only exact two-sided McNemar, Wilson 95% CI, receipt verifier,
//!   and M4 second-order `W_0` + `delta_l2 > 0` check.

use anyhow::{bail, Result};
use serde_json::{json, Value};
use std::path::Path;

use super::toolkit::ToolkitSpec;

pub mod boundary;
pub mod corpus;
pub mod edit;
pub mod eval_tool;
pub mod harness;
pub mod memory;
pub mod probe;
pub mod quant;

/// All canonical RSI primitive tool names (excluding `shell` and `repl`).
pub const RSI_PRIMITIVE_TOOLS: &[&str] = &[
    "corpus", "probe", "edit", "quant", "memory", "harness", "eval",
];

/// Execution context passed to every RSI primitive.
pub struct RsiExecCtx<'a> {
    pub workspace: &'a Path,
    pub sandbox_mode: &'a str,
    pub toolkit: &'a ToolkitSpec,
    pub checkpoint_sha256: Option<&'a str>,
}

/// True iff `name` is one of the 7 native RSI primitive tools.
pub fn is_rsi_tool(name: &str) -> bool {
    RSI_PRIMITIVE_TOOLS.contains(&name)
}

/// Compact OpenAI-compatible JSON schema for one of the 7 RSI primitive tools.
pub fn rsi_tool_schema(name: &str) -> Option<Value> {
    match name {
        "corpus" => Some(json!({
            "type": "function",
            "function": {
                "name": "corpus",
                "description": "Inspect JSONL corpora, verify cert->manifest->partition SHA-256 chains & SPDX buckets, or run fail-closed exact 13-gram decontamination against sealed benchmarks.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "op": { "type": "string", "enum": ["inspect", "verify_manifest", "decontam"] },
                        "path": { "type": "string" },
                        "manifest_path": { "type": "string" },
                        "cert_path": { "type": "string" },
                        "sealed_path": { "type": "string" },
                        "sealed_paths": { "type": "array", "items": { "type": "string" } },
                        "sealed_texts": { "type": "array", "items": { "type": "string" } },
                        "ngram_n": { "type": "integer", "minimum": 5, "maximum": 64 }
                    },
                    "required": ["op"]
                }
            }
        })),
        "probe" => Some(json!({
            "type": "function",
            "function": {
                "name": "probe",
                "description": "Engine-direct neural prober: verify /v1/learning/identity & /v1/models (refuses gateway aliases), compute local checkpoint SHA-256, or analyze activation/matrix spectrum & collapse.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "op": { "type": "string", "enum": ["identity", "models", "checkpoint_sha", "spectrum"] },
                        "engine_url": { "type": "string" },
                        "expected_sha256": { "type": "string" },
                        "path": { "type": "string" },
                        "matrix": { "type": "array" },
                        "values": { "type": "array" },
                        "expert_counts": { "type": "array" }
                    },
                    "required": ["op"]
                }
            }
        })),
        "edit" => Some(json!({
            "type": "function",
            "function": {
                "name": "edit",
                "description": "Transactional weight-space guard: content-addressed SHA-256 snapshots & atomic rollback, frozen-tensor SHA-256 verification, and null-space drift verification (< 1e-12).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "op": { "type": "string", "enum": ["snapshot", "rollback", "nullspace_check", "freeze_verify"] },
                        "path": { "type": "string" },
                        "paths": {},
                        "snapshot_id": { "type": "string" },
                        "baseline": { "type": "object" },
                        "after": { "type": "object" },
                        "delta": { "type": "array" },
                        "preserved_basis": { "type": "array" },
                        "projector": { "type": "array" },
                        "max_drift": { "type": "number" }
                    },
                    "required": ["op"]
                }
            }
        })),
        "quant" => Some(json!({
            "type": "function",
            "function": {
                "name": "quant",
                "description": "Quantization parity analyzer (SNR dB, MSE, max abs err, cosine, Forward KL) and local checkpoint format/shard SHA-256 auditor.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "op": { "type": "string", "enum": ["parity_check", "format_audit"] },
                        "reference": { "type": "array" },
                        "quantized": { "type": "array" },
                        "format": { "type": "string" },
                        "min_snr_db": { "type": "number" },
                        "max_kl": { "type": "number" },
                        "path": { "type": "string" }
                    },
                    "required": ["op"]
                }
            }
        })),
        "memory" => Some(json!({
            "type": "function",
            "function": {
                "name": "memory",
                "description": "HMEM 2.0 5-timescale workspace memory store (ephemeral|session|project|skill|canonical) with provenance, tags, confidence, tombstones, SHA-256 integrity, and sealed-benchmark refusal.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "op": { "type": "string", "enum": ["recall", "store", "invalidate", "list", "verify"] },
                        "id": { "type": "string" },
                        "timescale": { "type": "string", "enum": ["ephemeral", "session", "project", "skill", "canonical"] },
                        "content": { "type": "string" },
                        "query": { "type": "string" },
                        "provenance": { "type": "string" },
                        "tags": { "type": "array", "items": { "type": "string" } },
                        "confidence": { "type": "number" },
                        "reason": { "type": "string" },
                        "limit": { "type": "integer" }
                    },
                    "required": ["op"]
                }
            }
        })),
        "harness" => Some(json!({
            "type": "function",
            "function": {
                "name": "harness",
                "description": "Zen 8 reversible harness self-modification (inspect|diff|propose|snapshot|rollback|validate) under HIP-0369 §14 immutable safety boundaries.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "op": { "type": "string", "enum": ["inspect", "diff", "propose", "snapshot", "rollback", "validate"] },
                        "patch": { "type": "object" },
                        "snapshot_id": { "type": "string" },
                        "proposal_id": { "type": "string" },
                        "apply": { "type": "boolean" }
                    },
                    "required": ["op"]
                }
            }
        })),
        "eval" => Some(json!({
            "type": "function",
            "function": {
                "name": "eval",
                "description": "Strictly read-only statistical & receipt verifier: exact two-sided McNemar test, Wilson 95% CI, receipt audit, and M4 second-order identical-W_0 + delta_l2 > 0 verification.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "op": { "type": "string", "enum": ["mcnemar", "wilson", "verify_receipt", "m4_check"] },
                        "a": { "type": "integer" },
                        "b": { "type": "integer" },
                        "c": { "type": "integer" },
                        "d": { "type": "integer" },
                        "arm_a": { "type": "array" },
                        "arm_b": { "type": "array" },
                        "passed": { "type": "integer" },
                        "total": { "type": "integer" },
                        "confidence": { "type": "number" },
                        "receipt": { "type": "object" },
                        "path": { "type": "string" },
                        "baseline_w0_sha256": { "type": "string" },
                        "candidate_w0_sha256": { "type": "string" },
                        "candidate_checkpoint_sha256": { "type": "string" },
                        "delta_l2": { "type": "number" },
                        "retention_delta": { "type": "number" }
                    },
                    "required": ["op"]
                }
            }
        })),
        _ => None,
    }
}

/// Dispatch one RSI primitive tool call natively with fail-closed error handling.
pub async fn execute_rsi_tool(
    ctx: &RsiExecCtx<'_>,
    tool_name: &str,
    args: &Value,
) -> Result<Value> {
    match tool_name {
        "corpus" => corpus::execute(ctx, args),
        "probe" => probe::execute(ctx, args).await,
        "edit" => edit::execute(ctx, args),
        "quant" => quant::execute(ctx, args),
        "memory" => memory::execute(ctx, args),
        "harness" => harness::execute(ctx, args),
        "eval" => eval_tool::execute(ctx, args),
        other => bail!("unknown RSI tool '{other}'"),
    }
}
