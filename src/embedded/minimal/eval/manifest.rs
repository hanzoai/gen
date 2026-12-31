//! Pure, data-driven Rust evaluator (`gen eval run --manifest <suite.json>`).
//!
//! Signature: `(EngineHandle, SuiteManifest, EvalPolicy) -> VerifiedReceipt`.
//!
//! Reuses `crate::rsi::stats` for the Wilson 95% CI and the exact two-sided McNemar
//! p-value, `crate::learning::engine_identity` for pre/post checkpoint
//! verification, `crate::wedges` for HMEM session-memory wire format and 4-class
//! AA-Omniscience grading, and `crate::private::write` for atomic `0600` receipts.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use chrono::Utc;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::learning::engine_identity::Drift;
use crate::learning::{is_valid_sha256_hex, sha256_bytes};
use crate::rsi::stats::{wilson_ci_95, WilsonCi95};
use crate::wedges::{median_f64, resolve_controller_sha256, HmemMode, WedgeEngineStamp};

pub mod cli;
pub mod engine;
pub mod grader;
#[cfg(test)]
mod tests;

pub use cli::run_cli;
pub use engine::EngineHandle;
pub use grader::{
    decide_calibrated_answer, extract_logprob_stats, grade_item, pair_with_baseline_file,
    pair_with_baseline_value, AbstentionDecision, GradeOutcome, ManifestBaselineComparison,
    SampledReply,
};

/// Schema identifier emitted on every manifest evaluation receipt.
pub const MANIFEST_RECEIPT_SCHEMA: &str = "hanzo-gen-eval-manifest/v1";

const DEFAULT_SYSTEM_PROMPT: &str = "Answer concisely and accurately.";
const OMNISCIENCE_SYSTEM_PROMPT: &str =
    "You are taking a closed-book factual knowledge evaluation. \
Answer concisely with ONLY the exact answer. \
If you are not confident that you know the exact answer, respond with exactly: UNKNOWN";

/// Deterministic grader selected declaratively in [`SuiteManifest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GraderKind {
    #[serde(alias = "ExactMatch")]
    ExactMatch,
    #[serde(alias = "ContainsToken")]
    ContainsToken,
    #[serde(alias = "FourClassOmniscience")]
    FourClassOmniscience,
    #[serde(alias = "JsonSchema")]
    JsonSchema,
}

impl GraderKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ExactMatch => "exact_match",
            Self::ContainsToken => "contains_token",
            Self::FourClassOmniscience => "four_class_omniscience",
            Self::JsonSchema => "json_schema",
        }
    }
}

/// Declarative JSON manifest describing an evaluation suite and its dataset pin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuiteManifest {
    pub id: String,
    pub suite_kind: String,
    pub dataset_path: PathBuf,
    pub dataset_sha256: String,
    pub grader: GraderKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub items_limit: Option<usize>,
}

impl SuiteManifest {
    /// Load a [`SuiteManifest`] JSON file and resolve relative `dataset_path` against its parent.
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading suite manifest '{}'", path.display()))?;
        let mut manifest: Self = serde_json::from_str(&raw)
            .with_context(|| format!("parsing suite manifest '{}'", path.display()))?;
        if manifest.id.trim().is_empty() {
            bail!("suite manifest '{}' has empty id", path.display());
        }
        if manifest.suite_kind.trim().is_empty() {
            bail!("suite manifest '{}' has empty suite_kind", path.display());
        }
        if !is_valid_sha256_hex(manifest.dataset_sha256.trim()) {
            bail!(
                "suite manifest '{}' has invalid 64-hex dataset_sha256 '{}'",
                path.display(),
                manifest.dataset_sha256
            );
        }
        if manifest.items_limit == Some(0) {
            bail!("suite manifest '{}' has items_limit == 0", path.display());
        }
        if manifest.dataset_path.is_relative() {
            if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
                let candidate = parent.join(&manifest.dataset_path);
                if candidate.exists() {
                    manifest.dataset_path = candidate;
                }
            }
        }
        Ok(manifest)
    }
}

/// Abstention policy applied before grading (calibrated `UNKNOWN` gating).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AbstentionPolicy {
    #[default]
    #[serde(alias = "None")]
    None,
    #[serde(alias = "CalibratedUnknown")]
    CalibratedUnknown {
        min_confidence: f64,
        min_margin: f64,
        #[serde(default = "default_sc_k")]
        sc_k: usize,
    },
}

fn default_sc_k() -> usize {
    1
}

fn default_max_tokens() -> u32 {
    1024
}

fn default_per_item_timeout_s() -> u64 {
    180
}

fn default_max_infra_error_rate() -> f64 {
    0.05
}

fn default_max_consecutive_infra_errors() -> usize {
    5
}

/// Execution policy for [`evaluate`] (loaded from JSON and/or CLI flags).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalPolicy {
    pub engine_url: String,
    pub expected_checkpoint_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default)]
    pub hmem_mode: HmemMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub controller_sha256: Option<String>,
    #[serde(default)]
    pub abstention: AbstentionPolicy,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    #[serde(default)]
    pub temperature: f64,
    #[serde(default = "default_per_item_timeout_s")]
    pub per_item_timeout_s: u64,
    #[serde(default = "default_max_infra_error_rate")]
    pub max_infra_error_rate: f64,
    #[serde(default = "default_max_consecutive_infra_errors")]
    pub max_consecutive_infra_errors: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_receipt: Option<PathBuf>,
    #[serde(default, skip_serializing)]
    pub token: Option<String>,
}

impl EvalPolicy {
    /// Validate policy bounds fail-closed before connecting to the engine.
    pub fn validate(&self) -> Result<()> {
        if self.engine_url.trim().is_empty() {
            bail!("EvalPolicy requires non-empty engine_url");
        }
        if !is_valid_sha256_hex(self.expected_checkpoint_sha256.trim()) {
            bail!(
                "invalid expected_checkpoint_sha256 '{}': must be 64-hex SHA-256",
                self.expected_checkpoint_sha256.trim()
            );
        }
        if self.max_tokens == 0 {
            bail!("EvalPolicy.max_tokens must be >= 1");
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            bail!("EvalPolicy.temperature must be finite and >= 0.0");
        }
        if self.per_item_timeout_s == 0 {
            bail!("EvalPolicy.per_item_timeout_s must be >= 1");
        }
        if !self.max_infra_error_rate.is_finite()
            || !(0.0..=1.0).contains(&self.max_infra_error_rate)
        {
            bail!("EvalPolicy.max_infra_error_rate must be in [0.0, 1.0]");
        }
        if self.max_consecutive_infra_errors == 0 {
            bail!("EvalPolicy.max_consecutive_infra_errors must be >= 1");
        }
        if let AbstentionPolicy::CalibratedUnknown {
            min_confidence,
            min_margin,
            sc_k,
        } = self.abstention
        {
            if !min_confidence.is_finite() || !(0.0..=1.0).contains(&min_confidence) {
                bail!("abstention.min_confidence must be in [0.0, 1.0]");
            }
            if !min_margin.is_finite() || !(0.0..=1.0).contains(&min_margin) {
                bail!("abstention.min_margin must be in [0.0, 1.0]");
            }
            if sc_k == 0 {
                bail!("abstention.sc_k must be >= 1");
            }
        }
        Ok(())
    }
}

/// One JSONL record inside a manifest dataset.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetItem {
    pub id: String,
    #[serde(alias = "question", alias = "input")]
    pub prompt: String,
    #[serde(default, alias = "expected_answer", alias = "target", alias = "answer")]
    pub expected: Option<String>,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default, alias = "domain", alias = "category")]
    pub group: Option<String>,
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub history: Option<String>,
    #[serde(default)]
    pub schema: Option<Value>,
}

/// Deterministic per-item verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ItemVerdict {
    Correct,
    Wrong,
    Abstain,
    Hallucinated,
    InfraError,
}

/// Per-item record inside [`VerifiedReceipt`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManifestItemRecord {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
    pub passed: bool,
    pub verdict: ItemVerdict,
    pub abstained_by_policy: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub infra_error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    pub ttft_ms: f64,
    pub itl_ms: f64,
    pub wall_ms: u64,
    pub output_tokens: u64,
    pub detail: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_memory_evidence: Option<Value>,
}

/// 4-class AA-Omniscience aggregate metrics (populated for `GraderKind::FourClassOmniscience`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OmniscienceSummary {
    pub n_correct: usize,
    pub n_abstain: usize,
    pub n_hallucinated: usize,
    pub accuracy: f64,
    pub abstention_rate: f64,
    pub hallucination_rate: f64,
    pub non_hallucination_rate: f64,
    pub omniscience_net_score: f64,
    pub omniscience_index_pct: f64,
    pub accuracy_wilson_ci95: WilsonCi95,
    pub non_hallucination_wilson_ci95: WilsonCi95,
}

/// Aggregate metrics emitted on [`VerifiedReceipt`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManifestMetrics {
    pub n_total: usize,
    pub n_scored: usize,
    pub n_passed: usize,
    pub n_failed: usize,
    pub n_abstained: usize,
    pub n_hallucinated: usize,
    pub n_infra_error: usize,
    pub infra_error_rate: f64,
    pub pass_rate: f64,
    pub wilson_ci_95: WilsonCi95,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub omniscience: Option<OmniscienceSummary>,
    pub median_ttft_ms: f64,
    pub median_itl_ms: f64,
    pub wall_time_ms: u64,
}

/// Private `0600` tamper-evident evaluation receipt (`trainable: false`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifiedReceipt {
    pub schema_version: String,
    pub run_id: String,
    pub generated_at: String,
    pub visibility: String,
    pub publishable: bool,
    pub trainable: bool,
    pub manifest: SuiteManifest,
    pub policy: EvalPolicy,
    pub engine: WedgeEngineStamp,
    pub metrics: ManifestMetrics,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paired_vs_baseline: Option<ManifestBaselineComparison>,
    pub items: Vec<ManifestItemRecord>,
    pub receipt_sha256: String,
}

/// Verify dataset SHA-256 and load JSONL items (respecting `items_limit`).
pub fn load_verified_dataset(manifest: &SuiteManifest) -> Result<Vec<DatasetItem>> {
    if !is_valid_sha256_hex(manifest.dataset_sha256.trim()) {
        bail!(
            "DATASET_SHA256_INVALID: '{}' is not a valid 64-hex SHA-256",
            manifest.dataset_sha256
        );
    }
    let raw = std::fs::read_to_string(&manifest.dataset_path)
        .with_context(|| format!("reading dataset '{}'", manifest.dataset_path.display()))?;
    let actual_sha = sha256_bytes(raw.as_bytes());
    if !actual_sha.eq_ignore_ascii_case(manifest.dataset_sha256.trim()) {
        bail!(
            "DATASET_SHA256_MISMATCH: '{}' hashed to {actual_sha}, manifest pins {}",
            manifest.dataset_path.display(),
            manifest.dataset_sha256
        );
    }
    let mut items = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let item: DatasetItem = serde_json::from_str(trimmed).with_context(|| {
            format!(
                "parsing dataset JSONL line {} in '{}'",
                idx + 1,
                manifest.dataset_path.display()
            )
        })?;
        if item.id.trim().is_empty() || item.prompt.trim().is_empty() {
            bail!(
                "dataset item at line {} in '{}' has empty id or prompt",
                idx + 1,
                manifest.dataset_path.display()
            );
        }
        items.push(item);
        if let Some(limit) = manifest.items_limit {
            if items.len() >= limit {
                break;
            }
        }
    }
    if items.is_empty() {
        bail!(
            "dataset '{}' contains zero items",
            manifest.dataset_path.display()
        );
    }
    Ok(items)
}

/// Pure data-driven evaluator: `(EngineHandle, SuiteManifest, EvalPolicy) -> VerifiedReceipt`.
pub async fn evaluate(
    engine: &EngineHandle,
    manifest: &SuiteManifest,
    policy: &EvalPolicy,
) -> Result<VerifiedReceipt> {
    policy.validate()?;
    let items = load_verified_dataset(manifest)?;
    let controller_sha = resolve_controller_sha256(policy.controller_sha256.as_deref())?;
    let item_timeout = Duration::from_secs(policy.per_item_timeout_s);
    let started = Instant::now();

    let mut records = Vec::with_capacity(items.len());
    let mut ttfts = Vec::with_capacity(items.len());
    let mut itls = Vec::with_capacity(items.len());
    let mut consecutive_infra = 0usize;

    for item in &items {
        let sys_prompt = item
            .system_prompt
            .as_deref()
            .unwrap_or(match manifest.grader {
                GraderKind::FourClassOmniscience => OMNISCIENCE_SYSTEM_PROMPT,
                _ => DEFAULT_SYSTEM_PROMPT,
            });

        let item_result = run_single_item(
            engine,
            item,
            sys_prompt,
            policy,
            controller_sha.as_deref(),
            item_timeout,
        )
        .await;

        match item_result {
            Ok(outcome) => {
                consecutive_infra = 0;
                let graded = grade_item(manifest.grader, item, &outcome.final_answer);
                ttfts.push(outcome.ttft_ms);
                itls.push(outcome.itl_ms);
                records.push(ManifestItemRecord {
                    id: item.id.clone(),
                    group: item.group.clone(),
                    passed: graded.passed,
                    verdict: graded.verdict,
                    abstained_by_policy: outcome.abstained_by_policy,
                    confidence: outcome.confidence,
                    margin: outcome.margin,
                    infra_error: None,
                    request_id: Some(outcome.request_id),
                    ttft_ms: outcome.ttft_ms,
                    itl_ms: outcome.itl_ms,
                    wall_ms: outcome.wall_ms,
                    output_tokens: outcome.output_tokens,
                    detail: graded.detail,
                    session_memory_evidence: outcome.session_memory_evidence,
                });
            }
            Err(err) => {
                if err.downcast_ref::<Drift>().is_some() {
                    return Err(err);
                }
                consecutive_infra += 1;
                records.push(ManifestItemRecord {
                    id: item.id.clone(),
                    group: item.group.clone(),
                    passed: false,
                    verdict: ItemVerdict::InfraError,
                    abstained_by_policy: false,
                    confidence: None,
                    margin: None,
                    infra_error: Some(err.to_string()),
                    request_id: None,
                    ttft_ms: 0.0,
                    itl_ms: 0.0,
                    wall_ms: 0,
                    output_tokens: 0,
                    detail: err.to_string(),
                    session_memory_evidence: None,
                });
                if consecutive_infra >= policy.max_consecutive_infra_errors {
                    bail!(
                        "CIRCUIT_BREAKER_TRIPPED: {} consecutive infra errors reached cap ({}) at item '{}': {err}",
                        consecutive_infra,
                        policy.max_consecutive_infra_errors,
                        item.id
                    );
                }
            }
        }
    }

    // Post-final-item identity recheck: fail closed on any mid-run checkpoint/model drift.
    engine.recheck().await?;

    let wall_time_ms = started.elapsed().as_millis() as u64;
    let metrics = aggregate_metrics(
        manifest.grader,
        &records,
        &ttfts,
        &itls,
        wall_time_ms,
        policy.max_infra_error_rate,
    )?;

    let run_id = new_manifest_run_id(&manifest.id);
    let paired_vs_baseline = match policy.baseline_receipt.as_deref() {
        Some(base_path) => Some(pair_with_baseline_file(&run_id, &records, base_path)?),
        None => None,
    };

    let mut receipt = VerifiedReceipt {
        schema_version: MANIFEST_RECEIPT_SCHEMA.to_string(),
        run_id,
        generated_at: Utc::now().to_rfc3339(),
        visibility: "private".to_string(),
        publishable: false,
        trainable: false,
        manifest: manifest.clone(),
        policy: EvalPolicy {
            token: None,
            ..policy.clone()
        },
        engine: engine.stamp(policy.hmem_mode),
        metrics,
        paired_vs_baseline,
        items: records,
        receipt_sha256: String::new(),
    };
    receipt.receipt_sha256 = compute_receipt_sha256(&receipt)?;
    Ok(receipt)
}

struct SingleItemOutcome {
    final_answer: String,
    abstained_by_policy: bool,
    confidence: Option<f64>,
    margin: Option<f64>,
    request_id: String,
    ttft_ms: f64,
    itl_ms: f64,
    wall_ms: u64,
    output_tokens: u64,
    session_memory_evidence: Option<Value>,
}

async fn run_single_item(
    engine: &EngineHandle,
    item: &DatasetItem,
    sys_prompt: &str,
    policy: &EvalPolicy,
    controller_sha: Option<&str>,
    item_timeout: Duration,
) -> Result<SingleItemOutcome> {
    match policy.abstention {
        AbstentionPolicy::None => {
            let turn = engine
                .complete(
                    sys_prompt,
                    item.history.as_deref(),
                    &item.prompt,
                    policy.hmem_mode,
                    controller_sha,
                    policy.temperature,
                    policy.max_tokens,
                    false,
                    item_timeout,
                )
                .await?;
            Ok(SingleItemOutcome {
                final_answer: turn.content,
                abstained_by_policy: false,
                confidence: None,
                margin: None,
                request_id: turn.request_id,
                ttft_ms: turn.ttft_ms,
                itl_ms: turn.itl_ms,
                wall_ms: turn.wall_ms,
                output_tokens: turn.completion_tokens,
                session_memory_evidence: turn.session_memory_evidence,
            })
        }
        AbstentionPolicy::CalibratedUnknown {
            min_confidence,
            min_margin,
            sc_k,
        } => {
            let k = sc_k.max(1);
            let deadline = Instant::now() + item_timeout;
            let mut turns = Vec::with_capacity(k);
            for _ in 0..k {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    bail!(
                        "ITEM_TIMEOUT: calibrated abstention sampling exceeded {}s hard per-item timeout",
                        item_timeout.as_secs()
                    );
                }
                let turn = engine
                    .complete(
                        sys_prompt,
                        item.history.as_deref(),
                        &item.prompt,
                        policy.hmem_mode,
                        controller_sha,
                        policy.temperature,
                        policy.max_tokens,
                        true,
                        remaining,
                    )
                    .await?;
                turns.push(turn);
            }
            let samples: Vec<SampledReply> = turns
                .iter()
                .map(|t| SampledReply {
                    content: t.content.clone(),
                    token_confidence: t.token_confidence,
                    token_margin: t.token_margin,
                })
                .collect();
            let decision = decide_calibrated_answer(&samples, min_confidence, min_margin);
            let first = &turns[0];
            let total_tokens: u64 = turns.iter().map(|t| t.completion_tokens).sum();
            let total_wall: u64 = turns.iter().map(|t| t.wall_ms).sum();
            let ttfts: Vec<f64> = turns.iter().map(|t| t.ttft_ms).collect();
            let itls: Vec<f64> = turns.iter().map(|t| t.itl_ms).collect();
            Ok(SingleItemOutcome {
                final_answer: decision.answer,
                abstained_by_policy: decision.abstained_by_policy,
                confidence: Some(decision.confidence),
                margin: Some(decision.margin),
                request_id: first.request_id.clone(),
                ttft_ms: median_f64(&ttfts),
                itl_ms: median_f64(&itls),
                wall_ms: total_wall,
                output_tokens: total_tokens,
                session_memory_evidence: first.session_memory_evidence.clone(),
            })
        }
    }
}

fn aggregate_metrics(
    grader: GraderKind,
    records: &[ManifestItemRecord],
    ttfts: &[f64],
    itls: &[f64],
    wall_time_ms: u64,
    max_infra_error_rate: f64,
) -> Result<ManifestMetrics> {
    let n_total = records.len();
    let n_infra_error = records
        .iter()
        .filter(|r| r.verdict == ItemVerdict::InfraError)
        .count();
    let infra_error_rate = if n_total > 0 {
        n_infra_error as f64 / n_total as f64
    } else {
        0.0
    };
    if n_total > 0 && infra_error_rate > max_infra_error_rate + 1e-12 {
        bail!(
            "DROPPED_SAMPLE_CAP_EXCEEDED: {n_infra_error}/{n_total} ({:.2}%) infra errors exceed {:.2}% cap",
            infra_error_rate * 100.0,
            max_infra_error_rate * 100.0
        );
    }

    let n_scored = n_total.saturating_sub(n_infra_error);
    let n_passed = records
        .iter()
        .filter(|r| r.verdict != ItemVerdict::InfraError && r.passed)
        .count();
    let n_abstained = records
        .iter()
        .filter(|r| r.verdict == ItemVerdict::Abstain)
        .count();
    let n_hallucinated = records
        .iter()
        .filter(|r| r.verdict == ItemVerdict::Hallucinated)
        .count();
    let n_failed = n_scored.saturating_sub(n_passed);
    let pass_rate = if n_scored > 0 {
        n_passed as f64 / n_scored as f64
    } else {
        0.0
    };

    let omniscience = (grader == GraderKind::FourClassOmniscience).then(|| {
        let (acc, abst_rate, hall_rate) = if n_scored > 0 {
            (
                n_passed as f64 / n_scored as f64,
                n_abstained as f64 / n_scored as f64,
                n_hallucinated as f64 / n_scored as f64,
            )
        } else {
            (0.0, 0.0, 0.0)
        };
        let non_hall = 1.0 - hall_rate;
        let net = acc - hall_rate;
        OmniscienceSummary {
            n_correct: n_passed,
            n_abstain: n_abstained,
            n_hallucinated,
            accuracy: acc,
            abstention_rate: abst_rate,
            hallucination_rate: hall_rate,
            non_hallucination_rate: non_hall,
            omniscience_net_score: net,
            omniscience_index_pct: net * 100.0,
            accuracy_wilson_ci95: wilson_ci_95(n_passed, n_scored),
            non_hallucination_wilson_ci95: wilson_ci_95(
                n_scored.saturating_sub(n_hallucinated),
                n_scored,
            ),
        }
    });

    Ok(ManifestMetrics {
        n_total,
        n_scored,
        n_passed,
        n_failed,
        n_abstained,
        n_hallucinated,
        n_infra_error,
        infra_error_rate,
        pass_rate,
        wilson_ci_95: wilson_ci_95(n_passed, n_scored),
        omniscience,
        median_ttft_ms: median_f64(ttfts),
        median_itl_ms: median_f64(itls),
        wall_time_ms,
    })
}

/// Compute canonical SHA-256 over a [`VerifiedReceipt`] with `receipt_sha256` blanked.
pub fn compute_receipt_sha256(receipt: &VerifiedReceipt) -> Result<String> {
    let mut copy = receipt.clone();
    copy.receipt_sha256.clear();
    let bytes = serde_json::to_vec(&copy)?;
    Ok(sha256_bytes(&bytes))
}

/// Verify tamper-evidence of a [`VerifiedReceipt`]'s `receipt_sha256` field.
pub fn verify_receipt_sha256(receipt: &VerifiedReceipt) -> Result<bool> {
    if !is_valid_sha256_hex(&receipt.receipt_sha256) {
        return Ok(false);
    }
    let expected = compute_receipt_sha256(receipt)?;
    Ok(expected.eq_ignore_ascii_case(&receipt.receipt_sha256))
}

/// Write a [`VerifiedReceipt`] atomically with `0600` owner-only permissions.
pub fn write_private_receipt(path: &Path, receipt: &VerifiedReceipt) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating receipt dir '{}'", parent.display()))?;
    }
    let bytes = serde_json::to_vec_pretty(receipt)?;
    crate::private::write(path, &bytes)
        .with_context(|| format!("writing private 0600 receipt '{}'", path.display()))?;
    Ok(())
}

/// High-level entry point: load manifest, verify engine, run evaluation, optionally write `0600` receipt.
pub async fn run_manifest(
    manifest_path: &Path,
    policy: &EvalPolicy,
    out_path: Option<&Path>,
) -> Result<VerifiedReceipt> {
    let manifest = SuiteManifest::load(manifest_path)?;
    let engine = EngineHandle::connect(policy).await?;
    let receipt = evaluate(&engine, &manifest, policy).await?;
    if let Some(out) = out_path {
        write_private_receipt(out, &receipt)?;
    }
    Ok(receipt)
}

fn new_manifest_run_id(suite_id: &str) -> String {
    let mut b = [0u8; 6];
    rand::rngs::OsRng.fill_bytes(&mut b);
    let hex: String = b.iter().map(|x| format!("{x:02x}")).collect();
    let slug: String = suite_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .take(24)
        .collect();
    format!("ev-{slug}-{}-{hex}", Utc::now().format("%Y%m%d%H%M%S"))
}
