//! Ed25519 signed recall receipts & Science Ledger / AI observability JSON export.
//!
//! Each recall receipt cryptographically attests the exact ordered list of
//! `(memory_id, commit_hash, rank, score)` and `content_sha256` returned for a query
//! under a fresh per-receipt salt. Signatures use Ed25519 (`ring::signature`) over a
//! domain-separated canonical JSON payload (`b"hanzo.recall_receipt.v2\n" + canonical_json`),
//! verifiable offline with only the signer's 32-byte Ed25519 public key.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{anyhow, Context, Result};
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use chrono::Utc;
use ring::rand::SystemRandom;
use ring::signature::{Ed25519KeyPair, KeyPair, UnparsedPublicKey, ED25519};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::dag::{hex_lower, sha256_str};

/// Receipt schema discriminator.
pub const RECALL_RECEIPT_TYPE: &str = "hanzo.recall_receipt";
/// Receipt schema version (v2 binds normalized request parameters with a per-receipt salt).
pub const RECALL_RECEIPT_VERSION: u32 = 2;
/// Domain separation prefix prepended to canonical JSON before Ed25519 signing.
pub const RECALL_RECEIPT_DOMAIN: &[u8] = b"hanzo.recall_receipt.v2\n";
/// Maximum results attested by a single recall receipt.
pub const MAX_RECEIPT_RESULTS: usize = 1000;

/// One attested item in a signed recall receipt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecallReceiptEntry {
    pub rank: usize,
    pub memory_id: String,
    pub commit_hash: String,
    pub content_sha256: String,
    pub score: f64,
}

/// Normalized request parameters bound into `request_sha256`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecallRequestBinding {
    pub namespace: String,
    pub limit: usize,
    pub mode: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
}

/// Canonical payload signed by the Ed25519 recall key.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecallReceiptPayload {
    #[serde(rename = "type")]
    pub receipt_type: String,
    pub version: u32,
    pub receipt_id: String,
    pub issued_at: String,
    pub principal: String,
    pub query_sha256: String,
    pub request_sha256: String,
    pub request_salt: String,
    pub count: usize,
    pub results: Vec<RecallReceiptEntry>,
    pub signer_public_key: String,
}

/// Complete Ed25519 signed recall receipt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignedRecallReceipt {
    pub payload: RecallReceiptPayload,
    pub signature: String,
    pub algorithm: String,
    pub public_key: String,
}

/// Offline verification outcome (never panics; reports every violation reason).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecallVerification {
    pub valid: bool,
    pub reasons: Vec<String>,
}

/// Ed25519 signer for recall receipts.
pub struct RecallSigner {
    keypair: Ed25519KeyPair,
}

impl RecallSigner {
    /// Generate a fresh ephemeral Ed25519 keypair.
    pub fn generate() -> Result<Self> {
        let rng = SystemRandom::new();
        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&rng)
            .map_err(|_| anyhow!("failed generating Ed25519 PKCS#8 keypair"))?;
        Self::from_pkcs8(pkcs8.as_ref())
    }

    /// Load an Ed25519 signer from PKCS#8 DER bytes.
    pub fn from_pkcs8(pkcs8_bytes: &[u8]) -> Result<Self> {
        let keypair = Ed25519KeyPair::from_pkcs8(pkcs8_bytes)
            .map_err(|_| anyhow!("invalid Ed25519 PKCS#8 key material"))?;
        Ok(Self { keypair })
    }

    /// Load an existing owner-only key at `path`, or atomically generate and persist one (`0600`).
    pub fn load_or_create(path: &Path) -> Result<Self> {
        if path.is_file() {
            let bytes =
                std::fs::read(path).with_context(|| format!("reading recall key {}", path.display()))?;
            return Self::from_pkcs8(&bytes);
        }
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
        }
        let rng = SystemRandom::new();
        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&rng)
            .map_err(|_| anyhow!("failed generating Ed25519 PKCS#8 keypair"))?;
        crate::private::write(path, pkcs8.as_ref())
            .with_context(|| format!("writing recall key {}", path.display()))?;
        Self::from_pkcs8(pkcs8.as_ref())
    }

    /// Raw 32-byte Ed25519 public key.
    pub fn public_key_bytes(&self) -> &[u8] {
        self.keypair.public_key().as_ref()
    }

    /// Lowercase hex encoding of the 32-byte Ed25519 public key.
    pub fn public_key_hex(&self) -> String {
        hex_lower(self.public_key_bytes())
    }

    /// Standard base64 encoding of the 32-byte Ed25519 public key.
    pub fn public_key_base64(&self) -> String {
        B64.encode(self.public_key_bytes())
    }

    /// Sign an ordered recall result set into a verifiable [`SignedRecallReceipt`].
    pub fn sign_recall(
        &self,
        principal: &str,
        query: &str,
        request: &RecallRequestBinding,
        results: Vec<RecallReceiptEntry>,
    ) -> Result<SignedRecallReceipt> {
        if results.len() > MAX_RECEIPT_RESULTS {
            anyhow::bail!(
                "recall receipt supports at most {MAX_RECEIPT_RESULTS} results, got {}",
                results.len()
            );
        }
        for (idx, item) in results.iter().enumerate() {
            if item.rank != idx + 1 {
                anyhow::bail!(
                    "recall receipt entry {idx} has rank {} (expected 1-based rank {})",
                    item.rank,
                    idx + 1
                );
            }
            if !item.score.is_finite() {
                anyhow::bail!("recall receipt entry {idx} has non-finite score");
            }
        }

        let salt_bytes: [u8; 16] = rand::random();
        let request_salt = hex_lower(&salt_bytes);
        let query_sha256 = sha256_str(query);
        let request_sha256 = compute_request_hash(&request_salt, request)?;
        let issued_at = Utc::now().to_rfc3339();
        let receipt_id = format!(
            "rcpt_{}",
            &sha256_str(&format!("{principal}|{query_sha256}|{request_salt}|{issued_at}"))[..16]
        );

        let payload = RecallReceiptPayload {
            receipt_type: RECALL_RECEIPT_TYPE.to_string(),
            version: RECALL_RECEIPT_VERSION,
            receipt_id,
            issued_at,
            principal: principal.trim().to_string(),
            query_sha256,
            request_sha256,
            request_salt,
            count: results.len(),
            results,
            signer_public_key: self.public_key_hex(),
        };

        let signed_bytes = signing_input(&payload)?;
        let sig = self.keypair.sign(&signed_bytes);

        Ok(SignedRecallReceipt {
            payload,
            signature: B64.encode(sig.as_ref()),
            algorithm: "Ed25519".to_string(),
            public_key: self.public_key_base64(),
        })
    }
}

impl SignedRecallReceipt {
    /// Emit a Science Ledger (`/v1/research/runs`) & AI observability JSON receipt
    /// attesting this recall event without leaking the raw query text.
    pub fn to_science_ledger_receipt(&self, study: &str, model_id: &str) -> Value {
        let commits: Vec<Value> = self
            .payload
            .results
            .iter()
            .map(|r| {
                json!({
                    "rank": r.rank,
                    "memory_id": r.memory_id,
                    "commit_hash": r.commit_hash,
                    "content_sha256": r.content_sha256,
                    "score": r.score,
                })
            })
            .collect();
        json!({
            "schema": "hanzo.science_recall_receipt/v1",
            "id": self.payload.receipt_id,
            "study": study,
            "model_id": model_id,
            "issued_at": self.payload.issued_at,
            "principal": self.payload.principal,
            "query_sha256": self.payload.query_sha256,
            "request_sha256": self.payload.request_sha256,
            "algorithm": self.algorithm,
            "signer_public_key": self.payload.signer_public_key,
            "signature": self.signature,
            "count": self.payload.count,
            "recalled_commits": commits,
            "measures": [
                { "category": "memory_recall", "metric": "recalled_count", "value": self.payload.count as f64 },
                {
                    "category": "memory_recall",
                    "metric": "top_score",
                    "value": self.payload.results.first().map(|r| r.score).unwrap_or(0.0)
                }
            ]
        })
    }
}

/// Offline verification of a [`SignedRecallReceipt`] against a trusted 32-byte Ed25519 public key.
///
/// Never panics. Checks type, version, algorithm, public key binding, Ed25519 signature over
/// canonical JSON, result count, optional exact ordered result set, and optional request binding.
pub fn verify_recall_receipt(
    receipt: &SignedRecallReceipt,
    trusted_public_key: &[u8],
    expected_results: Option<&[RecallReceiptEntry]>,
    expected_request: Option<&RecallRequestBinding>,
) -> RecallVerification {
    let mut reasons = Vec::new();

    if receipt.payload.receipt_type != RECALL_RECEIPT_TYPE {
        reasons.push("type_unsupported".to_string());
    }
    if receipt.payload.version != RECALL_RECEIPT_VERSION {
        reasons.push("version_unsupported".to_string());
    }
    if receipt.algorithm != "Ed25519" {
        reasons.push("algorithm_unsupported".to_string());
    }
    if trusted_public_key.len() != 32 {
        reasons.push("public_key_malformed".to_string());
    } else {
        let trusted_hex = hex_lower(trusted_public_key);
        let trusted_b64 = B64.encode(trusted_public_key);
        if !receipt.payload.signer_public_key.eq_ignore_ascii_case(&trusted_hex)
            || receipt.public_key != trusted_b64
        {
            reasons.push("public_key_mismatch".to_string());
        }
    }

    if receipt.payload.count != receipt.payload.results.len() {
        reasons.push("count_mismatch".to_string());
    }

    match B64.decode(&receipt.signature) {
        Ok(sig_bytes) if sig_bytes.len() == 64 => {
            if trusted_public_key.len() == 32 {
                match signing_input(&receipt.payload) {
                    Ok(msg) => {
                        let verifier = UnparsedPublicKey::new(&ED25519, trusted_public_key);
                        if verifier.verify(&msg, &sig_bytes).is_err() {
                            reasons.push("signature_invalid".to_string());
                        }
                    }
                    Err(_) => reasons.push("payload_malformed".to_string()),
                }
            }
        }
        _ => reasons.push("signature_malformed".to_string()),
    }

    if let Some(expected) = expected_results {
        if receipt.payload.results.len() != expected.len()
            || receipt.payload.results.iter().zip(expected.iter()).any(|(a, b)| {
                a.rank != b.rank
                    || a.memory_id != b.memory_id
                    || a.commit_hash != b.commit_hash
                    || a.content_sha256 != b.content_sha256
                    || (a.score - b.score).abs() > 1e-9
            })
        {
            reasons.push("results_mismatch".to_string());
        }
    }

    if let Some(req) = expected_request {
        match compute_request_hash(&receipt.payload.request_salt, req) {
            Ok(expected_hash) => {
                if receipt.payload.request_sha256 != expected_hash {
                    reasons.push("request_mismatch".to_string());
                }
            }
            Err(_) => reasons.push("request_malformed".to_string()),
        }
    }

    RecallVerification {
        valid: reasons.is_empty(),
        reasons,
    }
}

fn compute_request_hash(salt: &str, request: &RecallRequestBinding) -> Result<String> {
    let mut tags = request.tags.clone();
    tags.sort();
    tags.dedup();
    let normalized = json!({
        "limit": request.limit,
        "mode": request.mode.trim(),
        "namespace": request.namespace.trim(),
        "tags": tags,
    });
    let canonical = canonical_json_string(&normalized)?;
    Ok(sha256_str(&format!("{salt}|{canonical}")))
}

fn signing_input(payload: &RecallReceiptPayload) -> Result<Vec<u8>> {
    let value = serde_json::to_value(payload).context("serializing recall receipt payload")?;
    let canonical = canonical_json_string(&value)?;
    let mut out = Vec::with_capacity(RECALL_RECEIPT_DOMAIN.len() + canonical.len());
    out.extend_from_slice(RECALL_RECEIPT_DOMAIN);
    out.extend_from_slice(canonical.as_bytes());
    Ok(out)
}

/// Deterministic key-sorted compact JSON string (equivalent to Python's
/// `json.dumps(val, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`).
pub(crate) fn canonical_json_string(value: &Value) -> Result<String> {
    let sorted = sort_json_value(value);
    serde_json::to_string(&sorted).context("encoding canonical JSON")
}

fn sort_json_value(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut ordered = BTreeMap::new();
            for (k, v) in map {
                ordered.insert(k.clone(), sort_json_value(v));
            }
            let mut out = serde_json::Map::with_capacity(ordered.len());
            for (k, v) in ordered {
                out.insert(k, v);
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(sort_json_value).collect()),
        other => other.clone(),
    }
}
