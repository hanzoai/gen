//! Engine #297 canonical v2 authenticated evaluation receipt, dataset overlap verifier, and
//! host contention monitor.
//!
//! When `gen weights eval --engine-url <url>` runs generated-answer evaluation against
//! `hanzo-engine`, this module:
//! 1. Independently verifies dataset overlap against the revision's training corpus
//!    (`compiler_receipt.json`, `compile_corpus.json`, `project.hmem`, and scoped project
//!    evidence) by normalized content SHA-256 — never hardcoding `example_overlap_count = 0`.
//! 2. Independently measures host contention before and after Engine evaluation (CPU load per
//!    core, late load surge, CPU busy percentage, available RAM) and invalidates the measurement
//!    (`EvalOutcome::InvalidMeasurement`, `passed = false`, `host_contention_invalidated = true`)
//!    when contention exceeds thresholds.
//! 3. Emits `eval_dataset_manifest.json` and merges the canonical `hanzo-eval-receipt-v2` fields
//!    (`train_corpus_sha256`, `example_overlap_count`, `dev_recall_score`,
//!    `host_contention_invalidated`, `receipt_sha256`, and optional local `evaluator_hmac_sha256`)
//!    into `eval_receipt.json` alongside [`EvalReceipt`] without duplicating `outcome`/`decision`.

use std::collections::BTreeSet;
use std::path::Path;

use anyhow::{Context, Result};
use chrono::Utc;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::format::{
    is_valid_sha256_hex, sha256_bytes, ArtifactChecksums, EvalCheck, EvalOutcome, EvalProbe,
    EvalReceipt, RevisionRecord, COMPILER_RECEIPT_FILE, DEFAULT_EVAL_THRESHOLD, HMEM_MAGIC,
    MAX_HMEM_PAYLOAD_BYTES, PROJECT_HMEM_FILE,
};
use super::policy::atomic_write;

pub const EVAL_DATASET_MANIFEST_FILE: &str = "eval_dataset_manifest.json";
const COMPILE_CORPUS_FILE: &str = "compile_corpus.json";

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

/// Verified dataset-overlap and training-corpus lineage report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DatasetOverlapReport {
    pub train_corpus_sha256: Option<String>,
    pub train_example_count: usize,
    pub eval_example_sha256s: Vec<String>,
    pub example_overlap_count: usize,
    pub eval_population: String,
    pub manifest_classification: String,
}

impl DatasetOverlapReport {
    pub fn to_eval_check(&self) -> EvalCheck {
        let passed = self.example_overlap_count == 0
            && self.manifest_classification == "project_independent";
        EvalCheck {
            name: "dataset_overlap".to_string(),
            passed,
            score: if passed { 1.0 } else { 0.0 },
            detail: format!(
                "population=`{}` overlap={} across {} eval probe(s) vs {} train example hash(es) (train_corpus={})",
                self.eval_population,
                self.example_overlap_count,
                self.eval_example_sha256s.len(),
                self.train_example_count,
                self.train_corpus_sha256
                    .as_deref()
                    .map(|s| &s[..s.len().min(12)])
                    .unwrap_or("none"),
            ),
        }
    }
}

fn collect_json_example_hashes(val: &Value, out: &mut BTreeSet<String>) {
    match val {
        Value::String(s) => {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                if is_valid_sha256_hex(trimmed) {
                    out.insert(trimmed.to_ascii_lowercase());
                } else {
                    out.insert(example_content_sha256(trimmed));
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_json_example_hashes(item, out);
            }
        }
        Value::Object(map) => {
            for key in [
                "prompt",
                "question",
                "fact",
                "text",
                "summary",
                "content",
                "input",
                "key",
            ] {
                if let Some(v) = map.get(key) {
                    collect_json_example_hashes(v, out);
                }
            }
        }
        _ => {}
    }
}

fn extract_valid_sha(val: &Value, keys: &[&str]) -> Option<String> {
    for key in keys {
        if let Some(s) = val.get(*key).and_then(Value::as_str).map(str::trim) {
            if is_valid_sha256_hex(s) {
                return Some(s.to_ascii_lowercase());
            }
        }
    }
    None
}

fn inspect_hmem_training_provenance(
    hmem_path: &Path,
    train_hashes: &mut BTreeSet<String>,
) -> Option<String> {
    let bytes = std::fs::read(hmem_path).ok()?;
    if bytes.len() < 16 || &bytes[..4] != HMEM_MAGIC {
        return None;
    }
    let json_len = u64::from_le_bytes(bytes[8..16].try_into().ok()?) as usize;
    if json_len == 0 || json_len > MAX_HMEM_PAYLOAD_BYTES || bytes.len() < 16 + json_len {
        return None;
    }
    let payload: Value = serde_json::from_slice(&bytes[16..16 + json_len]).ok()?;
    let prov = payload.get("provenance");
    let corpus_sha = prov.and_then(|p| extract_valid_sha(p, &["corpus_sha256", "train_corpus_sha256"]));
    if let Some(arr) = prov.and_then(|p| p.get("train_example_sha256s")) {
        collect_json_example_hashes(arr, train_hashes);
    }
    if let Some(entries) = payload.get("entries") {
        collect_json_example_hashes(entries, train_hashes);
    }
    corpus_sha
}

/// Independently verify evaluation probes against all available training corpus evidence for
/// `record` in `ver_dir` (scoped facts/experiences, `compiler_receipt.json`, `compile_corpus.json`,
/// and `project.hmem` provenance).
pub fn verify_dataset_overlap(
    ver_dir: &Path,
    record: &RevisionRecord,
    training_texts: &[String],
    probes: &[EvalProbe],
    probes_from_training_facts: bool,
) -> DatasetOverlapReport {
    let mut train_hashes = BTreeSet::new();
    for text in training_texts {
        let trimmed = text.trim();
        if !trimmed.is_empty() {
            train_hashes.insert(example_content_sha256(trimmed));
        }
    }

    let mut explicit_train_corpus_sha = inspect_hmem_training_provenance(
        &ver_dir.join(PROJECT_HMEM_FILE),
        &mut train_hashes,
    );

    if let Ok(raw) = std::fs::read_to_string(ver_dir.join(COMPILER_RECEIPT_FILE)) {
        if let Ok(rcpt) = serde_json::from_str::<Value>(&raw) {
            if explicit_train_corpus_sha.is_none() {
                explicit_train_corpus_sha =
                    extract_valid_sha(&rcpt, &["train_corpus_sha256", "corpus_sha256"]).or_else(
                        || {
                            rcpt.get("provenance").and_then(|p| {
                                extract_valid_sha(p, &["corpus_sha256", "train_corpus_sha256"])
                            })
                        },
                    );
            }
            for key in ["train_example_sha256s", "facts", "train_facts", "examples"] {
                if let Some(v) = rcpt.get(key) {
                    collect_json_example_hashes(v, &mut train_hashes);
                }
            }
        }
    }

    if let Ok(raw) = std::fs::read_to_string(ver_dir.join(COMPILE_CORPUS_FILE)) {
        if let Ok(corpus) = serde_json::from_str::<Value>(&raw) {
            if explicit_train_corpus_sha.is_none() {
                explicit_train_corpus_sha =
                    extract_valid_sha(&corpus, &["corpus_sha256", "train_corpus_sha256"]);
            }
            for key in ["facts", "train_facts", "train", "examples", "train_example_sha256s"] {
                if let Some(v) = corpus.get(key) {
                    collect_json_example_hashes(v, &mut train_hashes);
                }
            }
        }
    }

    let train_corpus_sha256 = explicit_train_corpus_sha.or_else(|| {
        if train_hashes.is_empty() {
            None
        } else {
            let list: Vec<String> = train_hashes.iter().cloned().collect();
            Some(compute_example_lineage_sha256(&list))
        }
    });

    let eval_example_sha256s: Vec<String> = if probes.is_empty() {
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

    let hash_overlap = if probes.is_empty() {
        0
    } else {
        eval_example_sha256s
            .iter()
            .filter(|h| train_hashes.contains(*h))
            .count()
    };
    let example_overlap_count = if probes_from_training_facts {
        hash_overlap.max(probes.len())
    } else {
        hash_overlap
    };

    let (eval_population, manifest_classification) = if probes_from_training_facts {
        ("project_dev_only".to_string(), "dev_only".to_string())
    } else if example_overlap_count > 0 {
        ("project_dev_overlap".to_string(), "dev_only".to_string())
    } else {
        (
            "project_independent".to_string(),
            "project_independent".to_string(),
        )
    };

    DatasetOverlapReport {
        train_corpus_sha256,
        train_example_count: train_hashes.len(),
        eval_example_sha256s,
        example_overlap_count,
        eval_population,
        manifest_classification,
    }
}

/// Snapshot of host CPU load, jiffies, and available memory used for contention detection.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HostContentionSample {
    pub load_1m: Option<f64>,
    pub logical_cpus: usize,
    pub mem_free_pct: Option<f64>,
    pub cpu_busy_jiffies: Option<u64>,
    pub cpu_total_jiffies: Option<u64>,
}

impl HostContentionSample {
    pub fn load_per_core(&self) -> Option<f64> {
        let load = self.load_1m?;
        let cpus = self.logical_cpus.max(1) as f64;
        Some(load / cpus)
    }
}

/// Configurable thresholds for independent host contention invalidation.
#[derive(Debug, Clone, PartialEq)]
pub struct HostContentionThresholds {
    pub max_load_per_core: f64,
    pub max_late_load_delta_per_core: f64,
    pub min_mem_free_pct: f64,
    pub force_contention: bool,
}

impl Default for HostContentionThresholds {
    fn default() -> Self {
        Self {
            max_load_per_core: 4.0,
            max_late_load_delta_per_core: 1.5,
            min_mem_free_pct: 5.0,
            force_contention: false,
        }
    }
}

impl HostContentionThresholds {
    /// Unbounded thresholds strictly for mock-HTTP functional tests running on shared CI build
    /// runners where parallel compilation spikes host load. Production evaluation MUST use
    /// [`Self::from_env`].
    pub fn functional_mock() -> Self {
        Self {
            max_load_per_core: f64::MAX,
            max_late_load_delta_per_core: f64::MAX,
            min_mem_free_pct: 0.0,
            force_contention: false,
        }
    }

    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(raw) = std::env::var("HANZO_EVAL_MAX_LOAD_PER_CORE") {
            if let Ok(v) = raw.trim().parse::<f64>() {
                if v.is_finite() && v > 0.0 {
                    cfg.max_load_per_core = v;
                }
            }
        }
        if let Ok(raw) = std::env::var("HANZO_EVAL_MAX_LATE_LOAD_DELTA") {
            if let Ok(v) = raw.trim().parse::<f64>() {
                if v.is_finite() && v > 0.0 {
                    cfg.max_late_load_delta_per_core = v;
                }
            }
        }
        if let Ok(raw) = std::env::var("HANZO_EVAL_MIN_MEM_FREE_PCT") {
            if let Ok(v) = raw.trim().parse::<f64>() {
                if v.is_finite() && (0.0..=100.0).contains(&v) {
                    cfg.min_mem_free_pct = v;
                }
            }
        }
        if let Ok(raw) = std::env::var("HANZO_EVAL_FORCE_CONTENTION") {
            let lower = raw.trim().to_ascii_lowercase();
            cfg.force_contention = matches!(lower.as_str(), "1" | "true" | "yes");
        }
        cfg
    }
}

/// Outcome of before/after host contention measurement across an Engine evaluation window.
#[derive(Debug, Clone, PartialEq)]
pub struct HostContentionReport {
    pub invalidated: bool,
    pub detail: String,
}

impl HostContentionReport {
    pub fn to_eval_check(&self) -> EvalCheck {
        EvalCheck {
            name: "host_contention".to_string(),
            passed: !self.invalidated,
            score: if self.invalidated { 0.0 } else { 1.0 },
            detail: self.detail.clone(),
        }
    }
}

/// Capture a real host telemetry snapshot from OS procfs counters when available.
pub fn sample_host_contention() -> HostContentionSample {
    let logical_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let load_1m = std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|s| s.split_whitespace().next()?.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0);
    let mem_free_pct = parse_proc_meminfo_free_pct(
        &std::fs::read_to_string("/proc/meminfo").unwrap_or_default(),
    );
    let (cpu_busy_jiffies, cpu_total_jiffies) = parse_proc_stat_cpu(
        &std::fs::read_to_string("/proc/stat").unwrap_or_default(),
    )
    .map(|(b, t)| (Some(b), Some(t)))
    .unwrap_or((None, None));
    HostContentionSample {
        load_1m,
        logical_cpus,
        mem_free_pct,
        cpu_busy_jiffies,
        cpu_total_jiffies,
    }
}

fn parse_proc_meminfo_free_pct(raw: &str) -> Option<f64> {
    let mut total_kb: Option<f64> = None;
    let mut avail_kb: Option<f64> = None;
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest.split_whitespace().next()?.parse::<f64>().ok();
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest.split_whitespace().next()?.parse::<f64>().ok();
        }
    }
    let total = total_kb.filter(|v| *v > 0.0)?;
    let avail = avail_kb?;
    Some((avail / total * 100.0).clamp(0.0, 100.0))
}

fn parse_proc_stat_cpu(raw: &str) -> Option<(u64, u64)> {
    let cpu_line = raw.lines().find(|l| l.starts_with("cpu "))?;
    let nums: Vec<u64> = cpu_line
        .split_whitespace()
        .skip(1)
        .filter_map(|tok| tok.parse::<u64>().ok())
        .collect();
    if nums.len() < 4 {
        return None;
    }
    let idle = nums[3].saturating_add(nums.get(4).copied().unwrap_or(0));
    let total: u64 = nums.iter().copied().sum();
    Some((total.saturating_sub(idle), total))
}

/// Evaluate pre- and post-eval host telemetry snapshots; late contention spikes invalidate
/// qualification cleanly (`invalidated = true`).
pub fn evaluate_host_contention(
    before: &HostContentionSample,
    after: &HostContentionSample,
    thresholds: &HostContentionThresholds,
) -> HostContentionReport {
    let mut reasons = Vec::new();
    if thresholds.force_contention {
        reasons.push("forced via HANZO_EVAL_FORCE_CONTENTION".to_string());
    }
    if let Some(lpc) = before.load_per_core() {
        if lpc > thresholds.max_load_per_core {
            reasons.push(format!(
                "pre-eval load/core {lpc:.2} > {:.2}",
                thresholds.max_load_per_core
            ));
        }
    }
    if let Some(lpc) = after.load_per_core() {
        if lpc > thresholds.max_load_per_core {
            reasons.push(format!(
                "post-eval load/core {lpc:.2} > {:.2}",
                thresholds.max_load_per_core
            ));
        }
    }
    if let (Some(b), Some(a)) = (before.load_per_core(), after.load_per_core()) {
        let delta = a - b;
        if delta > thresholds.max_late_load_delta_per_core {
            reasons.push(format!(
                "late load/core surge +{delta:.2} > {:.2} ({b:.2} -> {a:.2})",
                thresholds.max_late_load_delta_per_core
            ));
        }
    }
    if let Some(pct) = before.mem_free_pct {
        if pct < thresholds.min_mem_free_pct {
            reasons.push(format!(
                "pre-eval free RAM {pct:.1}% < {:.1}%",
                thresholds.min_mem_free_pct
            ));
        }
    }
    if let Some(pct) = after.mem_free_pct {
        if pct < thresholds.min_mem_free_pct {
            reasons.push(format!(
                "post-eval free RAM {pct:.1}% < {:.1}%",
                thresholds.min_mem_free_pct
            ));
        }
    }

    let cpu_busy_pct = match (
        before.cpu_busy_jiffies,
        before.cpu_total_jiffies,
        after.cpu_busy_jiffies,
        after.cpu_total_jiffies,
    ) {
        (Some(b0), Some(t0), Some(b1), Some(t1)) if t1 > t0 => {
            Some(b1.saturating_sub(b0) as f64 / (t1 - t0) as f64 * 100.0)
        }
        _ => None,
    };

    let invalidated = !reasons.is_empty();
    let summary_stats = format!(
        "load/core={}->{}, free_ram={}->{}, cpu_busy={}",
        before
            .load_per_core()
            .map(|v| format!("{v:.2}"))
            .unwrap_or_else(|| "n/a".into()),
        after
            .load_per_core()
            .map(|v| format!("{v:.2}"))
            .unwrap_or_else(|| "n/a".into()),
        before
            .mem_free_pct
            .map(|v| format!("{v:.1}%"))
            .unwrap_or_else(|| "n/a".into()),
        after
            .mem_free_pct
            .map(|v| format!("{v:.1}%"))
            .unwrap_or_else(|| "n/a".into()),
        cpu_busy_pct
            .map(|v| format!("{v:.1}%"))
            .unwrap_or_else(|| "n/a".into()),
    );
    let detail = if invalidated {
        format!(
            "measurement invalidated by host contention ({}): {summary_stats}",
            reasons.join("; ")
        )
    } else {
        format!("quiet host verified ({summary_stats})")
    };
    HostContentionReport {
        invalidated,
        detail,
    }
}

/// Local / air-gapped evaluator authority ONLY: signs when the project owner explicitly
/// configures an evaluator secret. Never falls back to the Engine admin token, and hosted
/// clients never hold the hosted evaluator key (the trusted evaluator signs server-side), so an
/// unsigned receipt is the correct, fail-closed result for hosted Engines.
fn resolve_evaluator_signing_key(_admin_token: Option<&str>) -> Option<String> {
    [
        "HANZO_LOCAL_EVALUATOR_SECRET",
        "ENGINE_EVALUATOR_SECRET",
        "HANZO_EVALUATOR_SECRET",
    ]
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

/// Write `eval_dataset_manifest.json` and serialize `eval_receipt.json` carrying both Gen's
/// [`EvalReceipt`] fields and Engine #297's canonical `hanzo-eval-receipt-v2` fields.
#[allow(clippy::too_many_arguments)]
pub fn write_and_serialize_eval_receipt(
    ver_dir: &Path,
    record: &RevisionRecord,
    org_id: Option<&str>,
    receipt: &EvalReceipt,
    overlap: &DatasetOverlapReport,
    host_contention_invalidated: bool,
    dev_recall_score: Option<f64>,
    admin_token: Option<&str>,
) -> Result<Vec<u8>> {
    let mut root: Value =
        serde_json::to_value(receipt).context("converting EvalReceipt to JSON value")?;

    let mut manifest_val = json!({
        "schema_version": 1,
        "dataset_id": format!("project-eval-{}", record.project_id),
        "classification": overlap.manifest_classification,
        "example_sha256s": overlap.eval_example_sha256s,
    });
    if overlap.example_overlap_count == 0 {
        if let Some(train_sha) = overlap.train_corpus_sha256.as_deref() {
            if let Some(obj) = manifest_val.as_object_mut() {
                obj.insert(
                    "disjoint_from_train_corpus_sha256".into(),
                    json!(train_sha.to_ascii_lowercase()),
                );
            }
        }
    }
    let manifest_bytes =
        serde_json::to_vec_pretty(&manifest_val).context("serializing eval_dataset_manifest.json")?;
    atomic_write(&ver_dir.join(EVAL_DATASET_MANIFEST_FILE), &manifest_bytes)?;

    let eval_dataset_manifest_sha256 = sha256_bytes(&manifest_bytes);
    let example_lineage_sha256 = compute_example_lineage_sha256(&overlap.eval_example_sha256s);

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
    let decision = receipt.outcome.as_str();
    let train_corpus_sha = overlap
        .train_corpus_sha256
        .as_deref()
        .map(|s| s.to_ascii_lowercase());
    let dev_recall_formatted = dev_recall_score
        .map(|v| format!("{v:.6}"))
        .unwrap_or_default();

    let canonical = format!(
        "hanzo-eval-receipt-v2\nrev={}\nproject_id={}\norg_id={}\nnamespace={}\nmodel_id={}\nbase_model_sha256={}\ntokenizer_sha256={}\ncompiler_id={}\nhmem_sha256={}\ndelta_sha256={}\neval_population={}\neval_dataset_manifest_sha256={}\nexample_lineage_sha256={}\ntrain_corpus_sha256={}\nexample_overlap_count={}\ndev_recall_score={}\ndecision={}\npassed={}\nengine_evaluated={}\nhost_contention_invalidated={}\n",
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
        overlap.eval_population,
        eval_dataset_manifest_sha256,
        example_lineage_sha256,
        train_corpus_sha.as_deref().unwrap_or(""),
        overlap.example_overlap_count,
        dev_recall_formatted,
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
        obj.insert("eval_population".into(), json!(overlap.eval_population));
        obj.insert(
            "eval_dataset_manifest_sha256".into(),
            json!(eval_dataset_manifest_sha256),
        );
        obj.insert("example_lineage_sha256".into(), json!(example_lineage_sha256));
        if let Some(tc) = train_corpus_sha {
            obj.insert("train_corpus_sha256".into(), json!(tc));
        }
        obj.insert(
            "example_overlap_count".into(),
            json!(overlap.example_overlap_count),
        );
        if let Some(score) = dev_recall_score {
            obj.insert("dev_recall_score".into(), json!(score));
        }
        if !obj.contains_key("outcome") {
            obj.insert("decision".into(), json!(decision));
        }
        obj.insert(
            "host_contention_invalidated".into(),
            json!(host_contention_invalidated),
        );
        obj.insert("receipt_sha256".into(), json!(receipt_sha256));
        obj.insert("evaluator_hmac_sha256".into(), json!(evaluator_hmac_sha256));
    }

    serde_json::to_vec_pretty(&root).context("serializing authenticated eval_receipt.json")
}

pub(crate) fn build_eval_receipt(
    rev: &str,
    outcome: EvalOutcome,
    score: f64,
    checks: Vec<EvalCheck>,
    artifacts: &Option<ArtifactChecksums>,
    engine_evaluated: bool,
    verified_delta_sha256: Option<String>,
) -> EvalReceipt {
    let passed = outcome == EvalOutcome::Passed;
    let evaluated_at = Utc::now().to_rfc3339();
    let passed_count = checks.iter().filter(|c| c.passed).count();
    let badge = match outcome {
        EvalOutcome::Passed => "PASS",
        EvalOutcome::Failed => "FAIL",
        EvalOutcome::Pending => "PENDING",
        EvalOutcome::InvalidMeasurement => "INVALID_MEASUREMENT",
    };
    let summary = format!("{badge} ({passed_count}/{} checks passed, score {score:.2})", checks.len());
    let receipt_seed = serde_json::to_string(&json!({
        "rev": rev, "evaluated_at": evaluated_at, "outcome": outcome, "passed": passed,
        "engine_evaluated": engine_evaluated, "verified_delta_sha256": verified_delta_sha256,
        "score": score, "checks": checks, "artifacts": artifacts,
    }))
    .unwrap_or_default();
    EvalReceipt {
        rev: rev.to_string(),
        evaluated_at,
        outcome,
        passed,
        engine_evaluated,
        verified_delta_sha256,
        score,
        threshold: DEFAULT_EVAL_THRESHOLD,
        checks,
        summary,
        receipt_sha256: sha256_bytes(receipt_seed.as_bytes()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learning::format::{ArtifactKind, EvalOutcome, RevisionStatus};
    use crate::learning::policy::WeightScope;

    fn sample_record() -> RevisionRecord {
        RevisionRecord {
            rev: "rev-0001-deadbeef".into(),
            status: RevisionStatus::Compiled,
            pending_reason: None,
            created_at: "2026-12-16T00:00:00Z".into(),
            model: "zen7".into(),
            artifact_kind: ArtifactKind::CompressedDeltaBundle,
            delta_sku: None,
            delta_sha256: Some("a".repeat(64)),
            org_id: Some("org-test".into()),
            base_model_sha256: Some("b".repeat(64)),
            tokenizer_sha256: Some("c".repeat(64)),
            content_sha256: Some("a".repeat(64)),
            project_id: "proj_alpha".into(),
            namespace: "proj_alpha".into(),
            git_rev: "01234567".into(),
            scope: WeightScope::Project,
            compiler: "zen7_semantic_compiler".into(),
            evidence_ids: vec!["fact-1".into()],
            fact_count: 1,
            experience_count: 0,
            artifacts: None,
            eval_receipt: None,
            parent_rev: None,
            promoted: false,
            engine_mvcc_rev: None,
            engine_bank_id: None,
        }
    }

    #[test]
    fn rfc4231_hmac_sha256_test_case_2_matches_standard() {
        let mac = hmac_sha256_hex(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(
            mac,
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
    }

    #[test]
    fn dataset_overlap_detects_normalized_duplicate_and_populates_train_corpus_sha() {
        let dir = tempfile::tempdir().unwrap();
        let corpus_sha = "d".repeat(64);
        std::fs::write(
            dir.path().join(COMPILER_RECEIPT_FILE),
            serde_json::to_vec(&json!({
                "corpus_sha256": corpus_sha,
                "facts": ["Alpha   uses port 9444"]
            }))
            .unwrap(),
        )
        .unwrap();
        let rec = sample_record();
        let overlapping = vec![EvalProbe {
            id: "dup".into(),
            prompt: "  alpha uses   PORT 9444 ".into(),
            expected_contains: vec!["9444".into()],
            forbidden_in_other_projects: vec![],
        }];
        let report = verify_dataset_overlap(dir.path(), &rec, &[], &overlapping, false);
        assert_eq!(report.example_overlap_count, 1);
        assert_eq!(report.train_corpus_sha256.as_deref(), Some(corpus_sha.as_str()));
        assert_eq!(report.eval_population, "project_dev_overlap");
        assert_eq!(report.manifest_classification, "dev_only");
        assert!(!report.to_eval_check().passed);

        let disjoint = vec![EvalProbe {
            id: "indep".into(),
            prompt: "Which telemetry port is configured for Alpha?".into(),
            expected_contains: vec!["9444".into()],
            forbidden_in_other_projects: vec![],
        }];
        let clean = verify_dataset_overlap(dir.path(), &rec, &[], &disjoint, false);
        assert_eq!(clean.example_overlap_count, 0);
        assert_eq!(clean.train_corpus_sha256.as_deref(), Some(corpus_sha.as_str()));
        assert_eq!(clean.eval_population, "project_independent");
        assert_eq!(clean.manifest_classification, "project_independent");
        assert!(clean.to_eval_check().passed);
    }

    #[test]
    fn late_host_contention_and_low_memory_invalidate_measurement() {
        let thresholds = HostContentionThresholds::default();
        let quiet_before = HostContentionSample {
            load_1m: Some(2.0),
            logical_cpus: 8,
            mem_free_pct: Some(50.0),
            cpu_busy_jiffies: Some(100),
            cpu_total_jiffies: Some(1000),
        };
        let quiet_after = HostContentionSample {
            load_1m: Some(2.4),
            logical_cpus: 8,
            mem_free_pct: Some(49.0),
            cpu_busy_jiffies: Some(140),
            cpu_total_jiffies: Some(1200),
        };
        assert!(!evaluate_host_contention(&quiet_before, &quiet_after, &thresholds).invalidated);

        let late_surge_after = HostContentionSample {
            load_1m: Some(18.0), // +2.0 load/core surge (> 1.5 threshold)
            logical_cpus: 8,
            mem_free_pct: Some(45.0),
            cpu_busy_jiffies: Some(900),
            cpu_total_jiffies: Some(1200),
        };
        let late = evaluate_host_contention(&quiet_before, &late_surge_after, &thresholds);
        assert!(late.invalidated);
        assert!(late.detail.contains("late load/core surge"));
        assert!(!late.to_eval_check().passed);

        let low_mem_after = HostContentionSample {
            mem_free_pct: Some(2.5),
            ..quiet_after
        };
        let low_mem = evaluate_host_contention(&quiet_before, &low_mem_after, &thresholds);
        assert!(low_mem.invalidated);
        assert!(low_mem.detail.contains("free RAM"));
    }

    #[test]
    fn eval_receipt_v2_binds_overlap_contention_recall_and_avoids_duplicate_decision_key() {
        let dir = tempfile::tempdir().unwrap();
        let rec = sample_record();
        let overlap = verify_dataset_overlap(
            dir.path(),
            &rec,
            &["Alpha service runs on port 9444".to_string()],
            &[EvalProbe {
                id: "p1".into(),
                prompt: "What port does Alpha use?".into(),
                expected_contains: vec!["9444".into()],
                forbidden_in_other_projects: vec![],
            }],
            false,
        );
        let rcpt = EvalReceipt {
            rev: rec.rev.clone(),
            evaluated_at: "2026-12-16T00:00:01Z".into(),
            outcome: EvalOutcome::InvalidMeasurement,
            passed: false,
            engine_evaluated: true,
            verified_delta_sha256: rec.delta_sha256.clone(),
            score: 0.75,
            threshold: 0.85,
            checks: vec![],
            summary: "INVALID_MEASUREMENT".into(),
            receipt_sha256: String::new(),
        };
        let bytes = write_and_serialize_eval_receipt(
            dir.path(),
            &rec,
            Some("org-test"),
            &rcpt,
            &overlap,
            true,
            Some(0.95),
            None,
        )
        .unwrap();
        let parsed: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(parsed["outcome"], "invalid_measurement");
        assert!(parsed.get("decision").is_none(), "must not duplicate outcome & decision");
        assert_eq!(parsed["host_contention_invalidated"], true);
        assert_eq!(parsed["example_overlap_count"], 0);
        assert!(parsed["train_corpus_sha256"].as_str().is_some_and(is_valid_sha256_hex));
        assert_eq!(parsed["dev_recall_score"], 0.95);
    }
}
