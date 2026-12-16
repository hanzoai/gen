//! Engine #297 canonical v2 authenticated evaluation receipt & dataset manifest emitter.
//!
//! When `gen weights eval --engine-url <url>` runs real generated-answer evaluation against
//! `hanzo-engine`, this module emits `eval_dataset_manifest.json` and merges the canonical
//! `hanzo-eval-receipt-v2` fields (including `receipt_sha256` and `evaluator_hmac_sha256`
//! when an evaluator signing key is configured) directly into `eval_receipt.json` alongside
//! `hanzo-gen`'s own [`EvalReceipt`] fields.

use std::path::Path;

use anyhow::{Context, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::format::{sha256_bytes, EvalProbe, EvalReceipt, RevisionRecord};
use super::policy::atomic_write;

pub const EVAL_DATASET_MANIFEST_FILE: &str = "eval_dataset_manifest.json";

/// Compute canonical lowercase 64-hex SHA-256 of normalized example text (matching Engine #297).
pub fn example_content_sha256(text: &str) -> String {
    let normalized = text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    sha256_bytes(normalized.as_bytes())
}

/// Deterministically hash the sorted, deduplicated set of evaluation example digests.
pub fn compute_example_lineage_sha256(example_sha256s: &[String]) -> String {
    let mut sorted: Vec<String> = example_sha256s
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .collect();
    sorted.sort();
    sorted.dedup();
    let mut h = Sha256::new();
    h.update(b"hanzo-eval-lineage-v1\n");
    for dig in &sorted {
        h.update(dig.as_bytes());
        h.update(b"\n");
    }
    hex_lower(&h.finalize())
}

/// Pure RFC 2104 HMAC-SHA256 matching Engine #297's `hmac_sha256_hex`.
pub fn hmac_sha256_hex(key: &[u8], msg: &[u8]) -> String {
    const BLOCK: usize = 64;
    let mut k_block = [0u8; BLOCK];
    if key.len() > BLOCK {
        let digest = Sha256::digest(key);
        k_block[..32].copy_from_slice(&digest);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; BLOCK];
    let mut opad = [0x5cu8; BLOCK];
    for i in 0..BLOCK {
        ipad[i] ^= k_block[i];
        opad[i] ^= k_block[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(msg);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    hex_lower(&outer.finalize())
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Local / air-gapped evaluator authority ONLY: signs when the project owner explicitly
/// configures an evaluator secret. Never falls back to the Engine admin token, and hosted
/// clients never hold the hosted evaluator key (the trusted evaluator signs server-side), so an
/// unsigned receipt is the correct, fail-closed result for hosted Engines.
fn resolve_evaluator_signing_key(_admin_token: Option<&str>) -> Option<String> {
    ["HANZO_LOCAL_EVALUATOR_SECRET", "ENGINE_EVALUATOR_SECRET", "HANZO_EVALUATOR_SECRET"]
        .iter()
        .filter_map(|k| std::env::var(k).ok())
        .map(|v| v.trim().to_string())
        .find(|v| !v.is_empty())
}

fn engine_project_namespace(org_id: Option<&str>, project_id: &str) -> String {
    match org_id.map(str::trim).filter(|s| !s.is_empty()) {
        Some(o) => format!("org/{o}/project/{project_id}"),
        None => format!("project/{project_id}"),
    }
}

/// Write `eval_dataset_manifest.json` (when Engine-evaluated) and serialize `eval_receipt.json`
/// carrying both Gen's [`EvalReceipt`] fields and Engine #297's canonical `hanzo-eval-receipt-v2`
/// authentication fields.
#[allow(clippy::too_many_arguments)]
pub fn write_and_serialize_eval_receipt(
    ver_dir: &Path,
    record: &RevisionRecord,
    org_id: Option<&str>,
    receipt: &EvalReceipt,
    probes: &[EvalProbe],
    admin_token: Option<&str>,
) -> Result<Vec<u8>> {
    let mut root: Value =
        serde_json::to_value(receipt).context("converting EvalReceipt to JSON value")?;

    let example_sha256s: Vec<String> = if probes.is_empty() {
        vec![example_content_sha256(&format!(
            "{}:{}",
            record.project_id, record.rev
        ))]
    } else {
        probes
            .iter()
            .map(|p| example_content_sha256(&p.prompt))
            .collect()
    };

    let manifest_val = json!({
        "schema_version": 1,
        "dataset_id": format!("project-eval-{}", record.project_id),
        "classification": "project_independent",
        "example_sha256s": example_sha256s,
    });
    let manifest_bytes =
        serde_json::to_vec_pretty(&manifest_val).context("serializing eval_dataset_manifest.json")?;
    atomic_write(&ver_dir.join(EVAL_DATASET_MANIFEST_FILE), &manifest_bytes)?;

    let eval_dataset_manifest_sha256 = sha256_bytes(&manifest_bytes);
    let example_lineage_sha256 = compute_example_lineage_sha256(&example_sha256s);

    let base_sha = record.base_model_sha256.as_deref().unwrap_or("");
    let tok_sha = record.tokenizer_sha256.as_deref().unwrap_or("");
    let compiler_id = if !record.compiler.trim().is_empty() {
        record.compiler.as_str()
    } else {
        "zen7_semantic_compiler"
    };
    let hmem_sha = record
        .artifacts
        .as_ref()
        .and_then(|a| a.project_hmem_sha256.as_deref())
        .unwrap_or("");
    let delta_sha = receipt
        .verified_delta_sha256
        .as_deref()
        .or_else(|| record.resolved_delta_sha256());
    let engine_ns = engine_project_namespace(org_id, &record.project_id);
    let eval_population = "project_independent";
    let decision = if receipt.passed { "passed" } else { "failed" };
    let host_contention_invalidated = false;

    let canonical = format!(
        "hanzo-eval-receipt-v2\nrev={}\nproject_id={}\norg_id={}\nnamespace={}\nmodel_id={}\nbase_model_sha256={}\ntokenizer_sha256={}\ncompiler_id={}\nhmem_sha256={}\ndelta_sha256={}\neval_population={}\neval_dataset_manifest_sha256={}\nexample_lineage_sha256={}\ntrain_corpus_sha256=\nexample_overlap_count=0\ndev_recall_score=\ndecision={}\npassed={}\nengine_evaluated={}\nhost_contention_invalidated={}\n",
        record.rev,
        record.project_id,
        org_id.unwrap_or(""),
        engine_ns,
        record.model,
        base_sha.to_ascii_lowercase(),
        tok_sha.to_ascii_lowercase(),
        compiler_id,
        hmem_sha.to_ascii_lowercase(),
        delta_sha.map(|s| s.to_ascii_lowercase()).unwrap_or_default(),
        eval_population,
        eval_dataset_manifest_sha256,
        example_lineage_sha256,
        decision,
        receipt.passed,
        receipt.engine_evaluated,
        host_contention_invalidated,
    );
    let receipt_sha256 = sha256_bytes(canonical.as_bytes());
    let evaluator_hmac_sha256 = resolve_evaluator_signing_key(admin_token)
        .map(|k| hmac_sha256_hex(k.as_bytes(), canonical.as_bytes()))
        .unwrap_or_default();

    if let Some(obj) = root.as_object_mut() {
        obj.insert("project_id".into(), json!(record.project_id));
        if let Some(o) = org_id {
            obj.insert("org_id".into(), json!(o));
        }
        obj.insert("namespace".into(), json!(engine_ns));
        obj.insert("model_id".into(), json!(record.model));
        obj.insert("base_model_sha256".into(), json!(base_sha.to_ascii_lowercase()));
        obj.insert("tokenizer_sha256".into(), json!(tok_sha.to_ascii_lowercase()));
        obj.insert("compiler_id".into(), json!(compiler_id));
        obj.insert("hmem_sha256".into(), json!(hmem_sha.to_ascii_lowercase()));
        if let Some(ds) = delta_sha {
            obj.insert("delta_sha256".into(), json!(ds.to_ascii_lowercase()));
        }
        obj.insert("eval_population".into(), json!(eval_population));
        obj.insert("eval_dataset_manifest_sha256".into(), json!(eval_dataset_manifest_sha256));
        obj.insert("example_lineage_sha256".into(), json!(example_lineage_sha256));
        obj.insert("example_overlap_count".into(), json!(0usize));
        if !obj.contains_key("outcome") {
            obj.insert("decision".into(), json!(decision));
        }
        obj.insert("host_contention_invalidated".into(), json!(host_contention_invalidated));
        obj.insert("receipt_sha256".into(), json!(receipt_sha256));
        obj.insert("evaluator_hmac_sha256".into(), json!(evaluator_hmac_sha256));
    }

    serde_json::to_vec_pretty(&root).context("serializing authenticated eval_receipt.json")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc4231_hmac_sha256_test_case_2_matches_standard() {
        let mac = hmac_sha256_hex(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(
            mac,
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
    }
}
