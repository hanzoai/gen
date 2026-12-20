//! Derive every hash a receipt carries from what it holds: the harness fills the facts, this
//! fills the chains. The verifier recomputes the same values from the same content.

use serde_json::{json, Value};

use super::hash::{canon_sha256, genesis, receipt_hash, sample_link};

fn st(v: &Value) -> &str {
    v.as_str().unwrap_or("")
}

/// Set `design_hash` and every arm's `config_hash`, chain the samples from the genesis and write
/// the receipt hash.
pub fn finish(receipt: &mut Value) -> Result<(), String> {
    let design_hash = canon_sha256(&receipt["claim"]["design"]);
    receipt["claim"]["design_hash"] = json!(design_hash);
    if let Some(arms) = receipt["arms"].as_array_mut() {
        for a in arms {
            a["config_hash"] = json!(canon_sha256(&a["config"]));
        }
    }
    let gen = genesis(&design_hash, st(&receipt["engine"]["base_model_sha256"]), st(&receipt["harness"]["binary_sha256"])).ok_or("a digest of the genesis is not 64 hex")?;
    receipt["chain"]["genesis_sha256"] = json!(gen);
    let mut prev = gen;
    if let Some(samples) = receipt["samples"].as_array_mut() {
        for s in samples.iter_mut() {
            s["prev_sha256"] = json!(prev);
            let link = sample_link(&prev, s).ok_or("a sample has no hashable prev")?;
            s["sample_sha256"] = json!(link);
            prev = link;
        }
    }
    receipt["chain"]["samples_head_sha256"] = json!(prev);
    receipt["chain"]["receipt_sha256"] = json!(receipt_hash(receipt));
    Ok(())
}
