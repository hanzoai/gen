//! v2 evaluator-authenticated qualification receipts, immutable dataset manifest & example-lineage
//! verification, isolated `EvalProbe` HTTP helpers, and async `/v1/learning/compile` client calls.

use std::collections::BTreeSet;

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::compiler::EngineMemoryClient;
use super::format::{is_valid_sha256_hex, sha256_bytes};
use super::runtime::{ChatCompletionReply, EngineLearningDeactivateResponse};

pub const EVAL_DATASET_MANIFEST_FILE: &str = "eval_dataset_manifest.json";

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Standard RFC 2104 HMAC-SHA256 returning lowercase 64-char hex.
pub fn hmac_sha256_hex(key: &[u8], message: &[u8]) -> String {
    const BLOCK_SIZE: usize = 64;
    let mut k_block = [0u8; BLOCK_SIZE];
    if key.len() > BLOCK_SIZE {
        let digest = Sha256::digest(key);
        k_block[..32].copy_from_slice(&digest);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }
    let mut i_pad = [0x36u8; BLOCK_SIZE];
    let mut o_pad = [0x5cu8; BLOCK_SIZE];
    for i in 0..BLOCK_SIZE {
        i_pad[i] ^= k_block[i];
        o_pad[i] ^= k_block[i];
    }
    let mut inner = Sha256::new();
    inner.update(i_pad);
    inner.update(message);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(o_pad);
    outer.update(inner_hash);
    format!("{:x}", outer.finalize())
}

/// Canonical lowercase 64-hex SHA-256 content digest for a normalized example string.
pub fn example_content_sha256(text: &str) -> String {
    let normalized = text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    sha256_bytes(normalized.as_bytes())
}

/// Deterministic SHA-256 fingerprint over the sorted, deduplicated evaluation example hashes.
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
    format!("{:x}", h.finalize())
}

/// Immutable evaluation dataset manifest pinning exact content hashes & example lineage.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalDatasetManifest {
    pub schema_version: u32,
    pub dataset_id: String,
    pub classification: String,
    pub example_sha256s: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disjoint_from_train_corpus_sha256: Option<String>,
}

/// Evaluator-authenticated v2 qualification receipt matching Engine's server-side verifier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuthenticatedEvalReceipt {
    pub rev: String,
    pub project_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub org_id: Option<String>,
    pub namespace: String,
    pub model_id: String,
    pub base_model_sha256: String,
    pub tokenizer_sha256: String,
    pub compiler_id: String,
    pub hmem_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_sha256: Option<String>,
    pub eval_population: String,
    pub eval_dataset_manifest_sha256: String,
    pub example_lineage_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub train_corpus_sha256: Option<String>,
    pub example_overlap_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dev_recall_score: Option<f64>,
    #[serde(alias = "outcome")]
    pub decision: String,
    pub passed: bool,
    #[serde(default)]
    pub engine_evaluated: bool,
    #[serde(default)]
    pub host_contention_invalidated: bool,
    pub receipt_sha256: String,
    pub evaluator_hmac_sha256: String,
}

/// Canonical deterministic v2 receipt payload shared byte-for-byte with `hanzo-engine`.
#[allow(clippy::too_many_arguments)]
pub fn canonical_eval_receipt_payload(
    rev: &str,
    project_id: &str,
    org_id: Option<&str>,
    namespace: &str,
    model_id: &str,
    base_model_sha256: &str,
    tokenizer_sha256: &str,
    compiler_id: &str,
    hmem_sha256: &str,
    delta_sha256: Option<&str>,
    eval_population: &str,
    eval_dataset_manifest_sha256: &str,
    example_lineage_sha256: &str,
    train_corpus_sha256: Option<&str>,
    example_overlap_count: usize,
    dev_recall_score: Option<f64>,
    decision: &str,
    passed: bool,
    engine_evaluated: bool,
    host_contention_invalidated: bool,
) -> String {
    format!(
        "hanzo-eval-receipt-v2\nrev={rev}\nproject_id={project_id}\norg_id={}\nnamespace={namespace}\nmodel_id={model_id}\nbase_model_sha256={}\ntokenizer_sha256={}\ncompiler_id={compiler_id}\nhmem_sha256={}\ndelta_sha256={}\neval_population={eval_population}\neval_dataset_manifest_sha256={}\nexample_lineage_sha256={}\ntrain_corpus_sha256={}\nexample_overlap_count={example_overlap_count}\ndev_recall_score={}\ndecision={}\npassed={passed}\nengine_evaluated={engine_evaluated}\nhost_contention_invalidated={host_contention_invalidated}\n",
        org_id.unwrap_or(""),
        base_model_sha256.to_ascii_lowercase(),
        tokenizer_sha256.to_ascii_lowercase(),
        hmem_sha256.to_ascii_lowercase(),
        delta_sha256.map(|s| s.to_ascii_lowercase()).unwrap_or_default(),
        eval_dataset_manifest_sha256.to_ascii_lowercase(),
        example_lineage_sha256.to_ascii_lowercase(),
        train_corpus_sha256
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default(),
        dev_recall_score
            .map(|v| format!("{v:.6}"))
            .unwrap_or_default(),
        decision.to_ascii_lowercase(),
    )
}

/// Issue an evaluator-authenticated v2 [`AuthenticatedEvalReceipt`] signed with `evaluator_key`.
#[allow(clippy::too_many_arguments)]
pub fn issue_authenticated_eval_receipt(
    evaluator_key: &str,
    rev: &str,
    project_id: &str,
    org_id: Option<&str>,
    namespace: &str,
    model_id: &str,
    base_model_sha256: &str,
    tokenizer_sha256: &str,
    compiler_id: &str,
    hmem_sha256: &str,
    delta_sha256: Option<&str>,
    eval_population: &str,
    eval_dataset_manifest_sha256: &str,
    example_lineage_sha256: &str,
    train_corpus_sha256: Option<&str>,
    example_overlap_count: usize,
    dev_recall_score: Option<f64>,
    decision: &str,
    passed: bool,
    engine_evaluated: bool,
    host_contention_invalidated: bool,
) -> AuthenticatedEvalReceipt {
    let payload = canonical_eval_receipt_payload(
        rev,
        project_id,
        org_id,
        namespace,
        model_id,
        base_model_sha256,
        tokenizer_sha256,
        compiler_id,
        hmem_sha256,
        delta_sha256,
        eval_population,
        eval_dataset_manifest_sha256,
        example_lineage_sha256,
        train_corpus_sha256,
        example_overlap_count,
        dev_recall_score,
        decision,
        passed,
        engine_evaluated,
        host_contention_invalidated,
    );
    let receipt_sha256 = sha256_bytes(payload.as_bytes());
    let evaluator_hmac_sha256 = hmac_sha256_hex(evaluator_key.as_bytes(), payload.as_bytes());
    AuthenticatedEvalReceipt {
        rev: rev.to_string(),
        project_id: project_id.to_string(),
        org_id: org_id.map(str::to_string),
        namespace: namespace.to_string(),
        model_id: model_id.to_string(),
        base_model_sha256: base_model_sha256.to_ascii_lowercase(),
        tokenizer_sha256: tokenizer_sha256.to_ascii_lowercase(),
        compiler_id: compiler_id.to_string(),
        hmem_sha256: hmem_sha256.to_ascii_lowercase(),
        delta_sha256: delta_sha256.map(|s| s.to_ascii_lowercase()),
        eval_population: eval_population.to_string(),
        eval_dataset_manifest_sha256: eval_dataset_manifest_sha256.to_ascii_lowercase(),
        example_lineage_sha256: example_lineage_sha256.to_ascii_lowercase(),
        train_corpus_sha256: train_corpus_sha256.map(|s| s.to_ascii_lowercase()),
        example_overlap_count,
        dev_recall_score,
        decision: decision.to_ascii_lowercase(),
        passed,
        engine_evaluated,
        host_contention_invalidated,
        receipt_sha256,
        evaluator_hmac_sha256,
    }
}

/// Fail-closed client-side verification of an [`AuthenticatedEvalReceipt`] against a dedicated
/// evaluator key, dataset manifest, and training example lineage (rejecting unauthenticated,
/// admin-signed, or contaminated receipts before promotion).
pub fn verify_authenticated_eval_receipt(
    receipt: &AuthenticatedEvalReceipt,
    evaluator_key: &str,
    manifest: Option<&EvalDatasetManifest>,
    manifest_bytes: Option<&[u8]>,
    train_example_hashes: &BTreeSet<String>,
) -> Result<()> {
    if !is_valid_sha256_hex(&receipt.eval_dataset_manifest_sha256)
        || !is_valid_sha256_hex(&receipt.example_lineage_sha256)
    {
        bail!("eval receipt missing valid eval_dataset_manifest_sha256 or example_lineage_sha256");
    }
    if receipt.example_overlap_count > 0 {
        bail!(
            "refusing contaminated eval receipt (example_overlap_count={})",
            receipt.example_overlap_count
        );
    }
    if let Some(train_sha) = receipt.train_corpus_sha256.as_deref() {
        if receipt
            .eval_dataset_manifest_sha256
            .eq_ignore_ascii_case(train_sha)
            || receipt
                .example_lineage_sha256
                .eq_ignore_ascii_case(train_sha)
        {
            bail!("refusing eval receipt whose dataset hash equals train_corpus_sha256");
        }
    }
    if let Some(m) = manifest {
        if let Some(raw) = manifest_bytes {
            let actual = sha256_bytes(raw);
            if !actual.eq_ignore_ascii_case(&receipt.eval_dataset_manifest_sha256) {
                bail!("eval_dataset_manifest.json SHA-256 mismatch against receipt");
            }
        }
        let cls = m.classification.trim().to_ascii_lowercase();
        if cls.is_empty()
            || cls == "dev"
            || cls == "development"
            || cls == "dev_only"
            || cls == "training"
        {
            bail!(
                "eval_dataset_manifest classification `{}` is not release-eligible",
                m.classification
            );
        }
        let lineage = compute_example_lineage_sha256(&m.example_sha256s);
        if !lineage.eq_ignore_ascii_case(&receipt.example_lineage_sha256) {
            bail!("eval_dataset_manifest example_lineage_sha256 mismatch against receipt");
        }
        let overlap = m
            .example_sha256s
            .iter()
            .filter(|h| train_example_hashes.contains(&h.to_ascii_lowercase()))
            .count();
        if overlap > 0 {
            bail!("eval_dataset_manifest overlaps {overlap} training example hash(es)");
        }
    }
    if !receipt.passed
        || !receipt.decision.eq_ignore_ascii_case("passed")
        || receipt.host_contention_invalidated
    {
        bail!(
            "eval receipt not qualified: decision=`{}` passed={} contention_invalidated={}",
            receipt.decision,
            receipt.passed,
            receipt.host_contention_invalidated
        );
    }
    let payload = canonical_eval_receipt_payload(
        &receipt.rev,
        &receipt.project_id,
        receipt.org_id.as_deref(),
        &receipt.namespace,
        &receipt.model_id,
        &receipt.base_model_sha256,
        &receipt.tokenizer_sha256,
        &receipt.compiler_id,
        &receipt.hmem_sha256,
        receipt.delta_sha256.as_deref(),
        &receipt.eval_population,
        &receipt.eval_dataset_manifest_sha256,
        &receipt.example_lineage_sha256,
        receipt.train_corpus_sha256.as_deref(),
        receipt.example_overlap_count,
        receipt.dev_recall_score,
        &receipt.decision,
        receipt.passed,
        receipt.engine_evaluated,
        receipt.host_contention_invalidated,
    );
    let expected_digest = sha256_bytes(payload.as_bytes());
    if !constant_time_eq(
        receipt.receipt_sha256.to_ascii_lowercase().as_bytes(),
        expected_digest.as_bytes(),
    ) {
        bail!("eval receipt receipt_sha256 mismatch");
    }
    let expected_hmac = hmac_sha256_hex(evaluator_key.as_bytes(), payload.as_bytes());
    if !constant_time_eq(
        receipt.evaluator_hmac_sha256.to_ascii_lowercase().as_bytes(),
        expected_hmac.as_bytes(),
    ) {
        bail!("eval receipt evaluator_hmac_sha256 authentication failed");
    }
    Ok(())
}

impl EngineMemoryClient {
    /// Tear down ONLY an isolated `EvalProbe` staging binding without disturbing the active
    /// qualified production revision.
    pub async fn deactivate_eval_probe(
        &self,
        org_id: Option<&str>,
        project_id: &str,
        eval_probe_id: &str,
        model: Option<&str>,
    ) -> Result<EngineLearningDeactivateResponse> {
        let url = format!("{}/v1/learning/deactivate", self.base_url);
        let payload = json!({
            "org_id": org_id,
            "project_id": project_id,
            "eval_probe_id": eval_probe_id,
            "model": model,
        });
        let resp = self
            .apply_scoped_headers(
                self.http.post(&url).json(&payload),
                org_id,
                Some(project_id),
                true,
            )
            .send()
            .await
            .with_context(|| format!("POST {url}"))?;
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!("POST {url} failed ({status}): {body}");
        }
        let parsed: EngineLearningDeactivateResponse = serde_json::from_str(&body)
            .with_context(|| format!("invalid JSON response from POST {url}: {body}"))?;
        if !parsed.deactivated {
            bail!("POST {url} reported deactivated=false for eval_probe_id `{eval_probe_id}`");
        }
        Ok(parsed)
    }

    /// Execute `POST /v1/chat/completions` pinned strictly to an isolated `EvalProbe` staging
    /// namespace via `x-hanzo-eval-probe`, leaving normal project traffic untouched.
    pub async fn chat_completion_with_probe(
        &self,
        model: &str,
        org_id: Option<&str>,
        project_id: Option<&str>,
        eval_probe_id: &str,
        prompt: &str,
    ) -> Result<ChatCompletionReply> {
        let url = format!("{}/v1/chat/completions", self.base_url);
        let payload = json!({
            "model": model,
            "messages": [
                { "role": "user", "content": prompt }
            ],
            "temperature": 0.0,
        });
        let req = self
            .apply_scoped_headers(
                self.http.post(&url).json(&payload),
                org_id,
                project_id,
                false,
            )
            .header("x-hanzo-eval-probe", eval_probe_id.trim());
        let resp = req.send().await.with_context(|| format!("POST {url}"))?;
        let status = resp.status();
        let header_delta_sha = resp
            .headers()
            .get("x-hanzo-delta-sha256")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from);
        let header_delta_sku = resp
            .headers()
            .get("x-hanzo-delta-sku")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from);
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!("POST {url} (eval_probe={eval_probe_id}) failed ({status}): {body}");
        }
        let parsed: Value = serde_json::from_str(&body)
            .with_context(|| format!("invalid JSON response from POST {url}: {body}"))?;
        let content = parsed
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("POST {url} response missing choices[0].message.content"))?
            .to_string();
        Ok(ChatCompletionReply {
            content,
            model: parsed.get("model").and_then(Value::as_str).map(String::from),
            delta_sha256: header_delta_sha.or_else(|| {
                parsed
                    .get("delta_sha256")
                    .and_then(Value::as_str)
                    .map(String::from)
            }),
            delta_sku: header_delta_sku.or_else(|| {
                parsed
                    .get("delta_sku")
                    .and_then(Value::as_str)
                    .map(String::from)
            }),
        })
    }

    /// `POST /v1/learning/compile` — submit an asynchronous Engine compilation job (`202 Accepted`).
    pub async fn submit_learning_compile(
        &self,
        org_id: Option<&str>,
        project_id: &str,
        payload: &Value,
    ) -> Result<Value> {
        let url = format!("{}/v1/learning/compile", self.base_url);
        let resp = self
            .apply_scoped_headers(
                self.http.post(&url).json(payload),
                org_id,
                Some(project_id),
                true,
            )
            .send()
            .await
            .with_context(|| format!("POST {url}"))?;
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!("POST {url} failed ({status}): {body}");
        }
        serde_json::from_str(&body)
            .with_context(|| format!("invalid JSON response from POST {url}: {body}"))
    }

    /// `GET /v1/learning/jobs/{job_id}` — poll authenticated, owner-scoped compile job status.
    pub async fn poll_learning_job(
        &self,
        org_id: Option<&str>,
        project_id: &str,
        job_id: &str,
    ) -> Result<Value> {
        let url = format!("{}/v1/learning/jobs/{job_id}", self.base_url);
        let resp = self
            .apply_scoped_headers(self.http.get(&url), org_id, Some(project_id), true)
            .send()
            .await
            .with_context(|| format!("GET {url}"))?;
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!("GET {url} failed ({status}): {body}");
        }
        serde_json::from_str(&body)
            .with_context(|| format!("invalid JSON response from GET {url}: {body}"))
    }
}
