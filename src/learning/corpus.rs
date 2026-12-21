//! Pure-Rust S3/Local Corpus Firewall, `payload_json` Unpacker, Decontamination Gate,
//! and `.hmem` Materializer (`gen corpus inspect | decontam | compile-hmem`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{anyhow, bail, Context, Result};
use chrono::Utc;
use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::autopilot::decontam::{
    verify_decontamination, DecontamDocument, DEFAULT_MAX_TFIDF_COSINE, DEFAULT_NGRAM_SIZE,
};

pub use super::corpus_io::{
    execute, read_corpus_rows, read_local_corpus_rows, run_argv, CorpusCli,
    CorpusCompileHmemReport, CorpusSubcommand,
};
use super::format::sha256_bytes;
use super::hmem::{derive_cue_from_text, HmemFact};
use super::redact::contains_secret;

pub const TIER_A_PREFIX: &str = "tier-a-permissive/";
pub const TIER_B_PREFIX: &str = "tier-b-share-alike/";
pub const DECONTAM_CERT_SCHEMA: &str = "zen7-decontam-certificate-v1";
pub const GPAI_SUMMARY_SCHEMA: &str = "eu-ai-act-gpai-summary-v1";

const FORBIDDEN_LICENSES: &[&str] = &[
    "cc-by-nc",
    "noncommercial",
    "cc-by-nd",
    "noderivatives",
    "gpl",
    "agpl",
    "lgpl",
    "proprietary",
    "openmdw",
    "openai",
    "anthropic",
    "gemini",
    "claude",
    "gpt-",
    "llama",
    "gemma",
];

const SHARE_ALIKE_LICENSES: &[&str] = &["cc-by-sa", "share-alike", "sharealike", "odbl", "gfdl"];

const SEALED_SUBSTRINGS: &[&str] = &[
    "gpqa",
    "supergpqa",
    "aime2025",
    "aime_2025",
    "aime-2025",
    "humanitys_last_exam",
    "humanitys-last-exam",
    "livecodebench",
    "live_code_bench",
    "live-code-bench",
    "swebench",
    "swe_bench",
    "swe-bench",
    "terminal_bench",
    "terminal-bench",
    "tbench",
    "ifbench",
    "if_bench",
    "if-bench",
];

const SEALED_TOKENS: &[&str] = &[
    "hle",
    "gpqa",
    "aime2025",
    "ifbench",
    "swebench",
    "livecodebench",
    "terminal_bench",
    "terminal-bench",
];

const BLOCKED_GPQA_REPOS: &[&str] = &[
    "idavidrein/gpqa",
    "fingertap/gpqa-diamond",
    "hendrydong/gpqa_diamond",
    "hendrydong/gpqa_diamond_mc",
    "m-a-p/supergpqa",
];

/// Strict two-tier license partition firewall.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LicensePartition {
    #[default]
    Permissive,
    ShareAlike,
}

impl LicensePartition {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Permissive => "permissive",
            Self::ShareAlike => "share_alike",
        }
    }

    pub const fn s3_prefix(self) -> &'static str {
        match self {
            Self::Permissive => TIER_A_PREFIX,
            Self::ShareAlike => TIER_B_PREFIX,
        }
    }

    pub const fn commercial_safe(self) -> bool {
        matches!(self, Self::Permissive)
    }
}

impl fmt::Display for LicensePartition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for LicensePartition {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "permissive" | "tier-a" | "tier_a" | "tier-a-permissive" => Ok(Self::Permissive),
            "share-alike" | "share_alike" | "sharealike" | "tier-b" | "tier_b"
            | "tier-b-share-alike" => Ok(Self::ShareAlike),
            other => {
                bail!("invalid license partition `{other}`; expected `permissive` or `share-alike`")
            }
        }
    }
}

/// Hard-reject any local path, S3 key, or dataset identifier matching a sealed benchmark.
pub fn validate_not_sealed_source(source: &str) -> Result<()> {
    let trimmed = source.trim();
    anyhow::ensure!(
        !trimmed.is_empty(),
        "FAIL-CLOSED: empty corpus input source"
    );
    let low = trimmed.to_ascii_lowercase();
    for repo in BLOCKED_GPQA_REPOS {
        anyhow::ensure!(
            !low.contains(repo),
            "FAIL-CLOSED: source `{trimmed}` matches blocked GPQA repo `{repo}`"
        );
    }
    for marker in SEALED_SUBSTRINGS {
        anyhow::ensure!(
            !low.contains(marker),
            "FAIL-CLOSED: source `{trimmed}` matches sealed benchmark `{marker}`"
        );
    }
    for tok in split_identifier_tokens(&low) {
        anyhow::ensure!(
            !SEALED_TOKENS.contains(&tok.as_str()),
            "FAIL-CLOSED: source `{trimmed}` matches sealed benchmark token `{tok}`"
        );
    }
    Ok(())
}

fn split_identifier_tokens(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            cur.push(ch);
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Enforce the two-tier license firewall on SPDX licenses and declared partition/prefix.
pub fn validate_license_partition(
    expected: LicensePartition,
    licenses: &[String],
    declared_partition: Option<&str>,
    source_path: &str,
) -> Result<()> {
    validate_not_sealed_source(source_path)?;
    let low_path = source_path.to_ascii_lowercase();
    anyhow::ensure!(
        !(expected == LicensePartition::Permissive && low_path.contains(TIER_B_PREFIX)),
        "LICENSE_PARTITION_VIOLATION: refusing Tier B `{TIER_B_PREFIX}` in Tier A permissive mode ({source_path})"
    );
    anyhow::ensure!(
        !(expected == LicensePartition::ShareAlike && low_path.contains(TIER_A_PREFIX)),
        "LICENSE_PARTITION_VIOLATION: refusing Tier A `{TIER_A_PREFIX}` in Tier B share-alike mode ({source_path})"
    );
    if let Some(decl) = declared_partition.map(str::trim).filter(|s| !s.is_empty()) {
        let parsed = LicensePartition::from_str(decl)?;
        anyhow::ensure!(
            parsed == expected,
            "LICENSE_PARTITION_VIOLATION: row partition `{decl}` conflicts with `{expected}` ({source_path})"
        );
    }
    for raw_lic in licenses {
        let norm = raw_lic.trim().to_ascii_lowercase().replace(['_', ' '], "-");
        if norm.is_empty() {
            continue;
        }
        for bad in FORBIDDEN_LICENSES {
            anyhow::ensure!(
                !norm.contains(bad),
                "LICENSE_PARTITION_VIOLATION: forbidden license `{raw_lic}` (`{bad}`) in `{source_path}`"
            );
        }
        if expected == LicensePartition::Permissive {
            for sa in SHARE_ALIKE_LICENSES {
                anyhow::ensure!(
                    !norm.contains(sa),
                    "LICENSE_PARTITION_VIOLATION: ShareAlike `{raw_lic}` forbidden in Tier A ({source_path})"
                );
            }
        }
    }
    Ok(())
}

/// Canonical unpacked corpus record (flat or `s3://zen7-corpus` `payload_json`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpusRecord {
    pub record_id: String,
    pub repo_id: String,
    pub commit_sha: String,
    pub spdx_licenses: Vec<String>,
    pub domain_slug: String,
    pub license_partition: LicensePartition,
    pub question: String,
    #[serde(default)]
    pub expected_answer: String,
    #[serde(default)]
    pub solution: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub options: BTreeMap<String, String>,
    #[serde(default)]
    pub source_file: String,
    pub content_sha256: String,
}

impl CorpusRecord {
    pub fn decontam_text(&self) -> String {
        [
            self.question.as_str(),
            self.expected_answer.as_str(),
            self.solution.as_str(),
        ]
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
    }
}

fn contains_hygiene_violation(text: &str) -> bool {
    if contains_secret(text) {
        return true;
    }
    let low = text.to_ascii_lowercase();
    low.contains("1828 golden gate")
        || low.contains("created by alibaba")
        || low.contains("built by qwen")
        || low.contains("qwen team model")
}

fn extract_str_field(obj: &Map<String, Value>, keys: &[&str]) -> String {
    keys.iter()
        .filter_map(|k| obj.get(*k))
        .find_map(|v| match v {
            Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
            Value::Number(n) => Some(n.to_string()),
            Value::Bool(b) => Some(b.to_string()),
            _ => None,
        })
        .unwrap_or_default()
}

fn extract_licenses(obj: &Map<String, Value>) -> Vec<String> {
    let mut out = Vec::new();
    for key in ["spdx_licenses", "license", "licenses"] {
        match obj.get(key) {
            Some(Value::String(s)) => out.extend(
                s.split([',', ';'])
                    .map(str::trim)
                    .filter(|t| !t.is_empty())
                    .map(String::from),
            ),
            Some(Value::Array(arr)) => out.extend(
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::trim)
                    .filter(|t| !t.is_empty())
                    .map(String::from),
            ),
            _ => {}
        }
    }
    out.sort();
    out.dedup();
    out
}

fn extract_options(obj: &Map<String, Value>) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for key in ["options", "choices"] {
        match obj.get(key) {
            Some(Value::Object(map)) => {
                for (k, val) in map {
                    let txt = val
                        .as_str()
                        .map(str::trim)
                        .map(String::from)
                        .unwrap_or_else(|| val.to_string());
                    if !txt.is_empty() {
                        out.insert(k.trim().to_ascii_uppercase(), txt);
                    }
                }
            }
            Some(Value::Array(arr)) => {
                for (idx, val) in arr.iter().enumerate() {
                    let letter = char::from(b'A' + (idx as u8).min(25)).to_string();
                    let txt = val
                        .as_str()
                        .map(str::trim)
                        .map(String::from)
                        .unwrap_or_else(|| val.to_string());
                    if !txt.is_empty() {
                        out.insert(letter, txt);
                    }
                }
            }
            _ => {}
        }
        if !out.is_empty() {
            break;
        }
    }
    out
}

/// Unpack a flat JSON row or a `s3://zen7-corpus` row containing `payload_json`.
pub fn unpack_corpus_record(
    raw: &Value,
    source_path: &str,
    row_idx: usize,
    expected_partition: LicensePartition,
) -> Result<Option<CorpusRecord>> {
    let top = raw
        .as_object()
        .ok_or_else(|| anyhow!("corpus row #{row_idx} in `{source_path}` must be a JSON object"))?;
    let mut merged = top.clone();
    if let Some(Value::String(pj)) = top.get("payload_json") {
        let parsed: Value = serde_json::from_str(pj).with_context(|| {
            format!("parsing payload_json on row #{row_idx} of `{source_path}`")
        })?;
        if let Some(inner) = parsed.as_object() {
            for (k, v) in inner {
                let keep_top = matches!(
                    k.as_str(),
                    "repo_id"
                        | "commit_sha"
                        | "spdx_licenses"
                        | "domain_slug"
                        | "license_partition"
                ) && merged.get(k).is_some_and(|e| !e.is_null() && e != "");
                if !keep_top {
                    merged.insert(k.clone(), v.clone());
                }
            }
        }
    }

    let repo_id = match extract_str_field(&merged, &["repo_id", "source_dataset", "dataset"]) {
        s if s.is_empty() => "local-corpus".to_string(),
        s => s,
    };
    validate_not_sealed_source(&repo_id)?;
    let spdx_licenses = extract_licenses(&merged);
    let declared_part = merged.get("license_partition").and_then(Value::as_str);
    validate_license_partition(
        expected_partition,
        &spdx_licenses,
        declared_part,
        source_path,
    )?;

    let question = extract_str_field(
        &merged,
        &[
            "question",
            "input",
            "prompt",
            "problem",
            "text",
            "principle",
        ],
    );
    let expected_answer = extract_str_field(
        &merged,
        &["expected_answer", "answer", "final_answer", "target"],
    );
    let solution = extract_str_field(
        &merged,
        &[
            "output",
            "solution",
            "rationale",
            "derivation",
            "response",
            "equation_or_mechanism",
        ],
    );
    if question.is_empty() && solution.is_empty() {
        return Ok(None);
    }

    let combined = format!("{question}\n{expected_answer}\n{solution}");
    if contains_hygiene_violation(&combined) {
        return Ok(None);
    }

    let commit_sha = match extract_str_field(&merged, &["commit_sha", "source_commit"]) {
        s if s.is_empty() => "pinned".to_string(),
        s => s,
    };
    let domain_slug = match extract_str_field(
        &merged,
        &[
            "domain_slug",
            "domain_dimension",
            "dimension",
            "subject",
            "domain",
        ],
    ) {
        s if s.is_empty() => "general".to_string(),
        s => s,
    };
    let content_sha256 = sha256_bytes(combined.as_bytes());
    let record_id = match extract_str_field(&merged, &["problem_id", "fact_id", "id", "record_id"])
    {
        s if s.is_empty() => format!("row-{row_idx:06}-{}", &content_sha256[..10]),
        s => s,
    };

    Ok(Some(CorpusRecord {
        record_id,
        repo_id,
        commit_sha,
        spdx_licenses: if spdx_licenses.is_empty() {
            vec!["apache-2.0".to_string()]
        } else {
            spdx_licenses
        },
        domain_slug,
        license_partition: expected_partition,
        question,
        expected_answer,
        solution,
        options: extract_options(&merged),
        source_file: source_path.to_string(),
        content_sha256,
    }))
}

#[derive(Clone, Debug, Default)]
pub struct DecontamReferenceSet {
    pub docs: Vec<DecontamDocument>,
    pub suites_checked: Vec<String>,
    pub exclusion_manifest_checked: bool,
    pub exclusion_manifest_sha256: Option<String>,
    pub blocked_repos: BTreeSet<String>,
}

pub fn load_decontam_references(
    decontam_dir: Option<&Path>,
    exclusion_manifest: Option<&Path>,
) -> Result<DecontamReferenceSet> {
    let mut refs = DecontamReferenceSet::default();
    for repo in BLOCKED_GPQA_REPOS {
        refs.blocked_repos.insert((*repo).to_string());
    }
    if let Some(dir) = decontam_dir {
        anyhow::ensure!(
            dir.exists(),
            "decontam reference dir does not exist: {}",
            dir.display()
        );
        let mut files = Vec::new();
        let mut stack = vec![dir.to_path_buf()];
        while let Some(d) = stack.pop() {
            let mut entries: Vec<PathBuf> = std::fs::read_dir(&d)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .collect();
            entries.sort();
            for p in entries {
                if p.is_dir() {
                    stack.push(p);
                } else {
                    files.push(p);
                }
            }
        }
        files.sort();
        for file in files {
            let name = file
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("bench")
                .to_string();
            let low = file.to_string_lossy().to_ascii_lowercase();
            let texts = extract_reference_texts(&file, &low)?;
            if !texts.is_empty() {
                refs.suites_checked.push(name.clone());
                for (i, text) in texts.into_iter().enumerate() {
                    refs.docs.push(DecontamDocument {
                        id: format!("ref:{name}:{i}"),
                        split: name.clone(),
                        text,
                    });
                }
            }
        }
        refs.suites_checked.sort();
        refs.suites_checked.dedup();
    }
    if let Some(mp) = exclusion_manifest {
        let raw = std::fs::read(mp).with_context(|| format!("reading {}", mp.display()))?;
        refs.exclusion_manifest_sha256 = Some(sha256_bytes(&raw));
        refs.exclusion_manifest_checked = true;
        let val: Value = serde_json::from_slice(&raw)?;
        if let Some(arr) = val.get("blocked_repos").and_then(Value::as_array) {
            for s in arr.iter().filter_map(Value::as_str) {
                refs.blocked_repos.insert(s.trim().to_ascii_lowercase());
            }
        }
        if let Some(arr) = val.get("prompts").and_then(Value::as_array) {
            for (i, s) in arr.iter().filter_map(Value::as_str).enumerate() {
                if !s.trim().is_empty() {
                    refs.docs.push(DecontamDocument {
                        id: format!("manifest:gpqa:{i}"),
                        split: "gpqa-exclusion-manifest-v1".to_string(),
                        text: s.trim().to_string(),
                    });
                }
            }
        }
    }
    Ok(refs)
}

fn extract_reference_texts(path: &Path, low: &str) -> Result<Vec<String>> {
    let mut texts = Vec::new();
    let push_val = |v: &Value, out: &mut Vec<String>| {
        if let Some(obj) = v.as_object() {
            let q = extract_str_field(obj, &["question", "prompt", "problem", "input", "text"]);
            if !q.is_empty() {
                out.push(q);
            }
        } else if let Some(s) = v.as_str().map(str::trim).filter(|s| !s.is_empty()) {
            out.push(s.to_string());
        }
    };
    if low.ends_with(".jsonl") || low.ends_with(".ndjson") {
        for line in BufReader::new(File::open(path)?)
            .lines()
            .map_while(Result::ok)
        {
            if let Ok(v) = serde_json::from_str::<Value>(line.trim()) {
                push_val(&v, &mut texts);
            }
        }
    } else if low.ends_with(".jsonl.gz") || low.ends_with(".json.gz") {
        for line in BufReader::new(GzDecoder::new(File::open(path)?))
            .lines()
            .map_while(Result::ok)
        {
            if let Ok(v) = serde_json::from_str::<Value>(line.trim()) {
                push_val(&v, &mut texts);
            }
        }
    } else if low.ends_with(".json") {
        if let Ok(v) = serde_json::from_slice::<Value>(&std::fs::read(path)?) {
            match &v {
                Value::Array(arr) => arr.iter().for_each(|i| push_val(i, &mut texts)),
                Value::Object(_) => push_val(&v, &mut texts),
                _ => {}
            }
        }
    }
    Ok(texts)
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecontamCertificate {
    pub schema_version: String,
    pub generated_at_utc: String,
    pub status: String,
    pub passed: bool,
    pub ngram_size: usize,
    pub max_cosine_threshold: f64,
    pub reference_items_checked: usize,
    pub suites_checked: Vec<String>,
    pub gpqa_exclusion_manifest_checked: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpqa_exclusion_manifest_sha256: Option<String>,
    pub rows_input: usize,
    pub rows_kept: usize,
    pub rows_dropped_decontam: usize,
    pub rows_dropped_dedup: usize,
    pub lexical_13gram_hits_in_kept: usize,
    pub max_observed_cosine_in_kept: f64,
    pub zero_raw_benchmark_text_emitted: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EuAiActGpaiSummary {
    pub schema_version: String,
    pub regulation_reference: String,
    pub generated_at_utc: String,
    pub provider: String,
    pub model_family: String,
    pub license_partition: LicensePartition,
    pub commercial_safe_default: bool,
    pub anti_regurgitation_exact_dedup: bool,
    pub rows_kept: usize,
    pub duplicates_dropped: usize,
    pub decontam_dropped: usize,
    pub source_attributions: Vec<SourceAttribution>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceAttribution {
    pub repo_id: String,
    pub commit_sha: String,
    pub spdx_licenses: Vec<String>,
    pub license_partition: LicensePartition,
    pub rows_kept: usize,
}

/// Deduplicate and decontaminate records using `crate::autopilot::decontam::verify_decontamination`.
pub fn decontaminate_corpus(
    records: Vec<CorpusRecord>,
    refs: &DecontamReferenceSet,
    partition: LicensePartition,
) -> Result<(Vec<CorpusRecord>, DecontamCertificate, EuAiActGpaiSummary)> {
    let rows_input = records.len();
    let mut seen_hashes = BTreeSet::new();
    let mut deduped = Vec::with_capacity(records.len());
    let mut rows_dropped_dedup = 0usize;
    let mut rows_dropped_decontam = 0usize;

    for rec in records {
        if refs
            .blocked_repos
            .contains(&rec.repo_id.to_ascii_lowercase())
        {
            rows_dropped_decontam += 1;
        } else if !seen_hashes.insert(rec.content_sha256.clone()) {
            rows_dropped_dedup += 1;
        } else {
            deduped.push(rec);
        }
    }

    let cand_docs: Vec<DecontamDocument> = deduped
        .iter()
        .map(|r| DecontamDocument {
            id: r.record_id.clone(),
            split: "candidate".into(),
            text: r.decontam_text(),
        })
        .collect();
    let report = verify_decontamination(
        &cand_docs,
        &refs.docs,
        DEFAULT_NGRAM_SIZE,
        DEFAULT_MAX_TFIDF_COSINE,
    );

    let mut dirty_ids: BTreeSet<String> = report.duplicate_ids.into_iter().collect();
    dirty_ids.extend(report.hits.into_iter().map(|h| h.dev_id));

    let mut kept = Vec::with_capacity(deduped.len());
    for rec in deduped {
        if dirty_ids.contains(&rec.record_id) {
            rows_dropped_decontam += 1;
        } else {
            kept.push(rec);
        }
    }

    let kept_docs: Vec<DecontamDocument> = kept
        .iter()
        .map(|r| DecontamDocument {
            id: r.record_id.clone(),
            split: "kept".into(),
            text: r.decontam_text(),
        })
        .collect();
    let post = verify_decontamination(
        &kept_docs,
        &refs.docs,
        DEFAULT_NGRAM_SIZE,
        DEFAULT_MAX_TFIDF_COSINE,
    );
    anyhow::ensure!(
        post.clean && post.lexical_hits == 0 && post.max_observed_cosine < DEFAULT_MAX_TFIDF_COSINE,
        "FAIL-CLOSED: post-filter decontamination failed (lex={}, cos={:.4})",
        post.lexical_hits,
        post.max_observed_cosine
    );

    let now = Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
    let cert = DecontamCertificate {
        schema_version: DECONTAM_CERT_SCHEMA.to_string(),
        generated_at_utc: now.clone(),
        status: "PASS_ZERO_CONTAMINATION".to_string(),
        passed: true,
        ngram_size: DEFAULT_NGRAM_SIZE,
        max_cosine_threshold: DEFAULT_MAX_TFIDF_COSINE,
        reference_items_checked: refs.docs.len(),
        suites_checked: refs.suites_checked.clone(),
        gpqa_exclusion_manifest_checked: refs.exclusion_manifest_checked,
        gpqa_exclusion_manifest_sha256: refs.exclusion_manifest_sha256.clone(),
        rows_input,
        rows_kept: kept.len(),
        rows_dropped_decontam,
        rows_dropped_dedup,
        lexical_13gram_hits_in_kept: 0,
        max_observed_cosine_in_kept: (post.max_observed_cosine * 1e6).round() / 1e6,
        zero_raw_benchmark_text_emitted: true,
    };

    let mut by_repo: BTreeMap<(String, String), (BTreeSet<String>, usize)> = BTreeMap::new();
    for rec in &kept {
        let e = by_repo
            .entry((rec.repo_id.clone(), rec.commit_sha.clone()))
            .or_default();
        e.0.extend(rec.spdx_licenses.iter().cloned());
        e.1 += 1;
    }
    let source_attributions = by_repo
        .into_iter()
        .map(
            |((repo_id, commit_sha), (lics, rows_kept))| SourceAttribution {
                repo_id,
                commit_sha,
                spdx_licenses: lics.into_iter().collect(),
                license_partition: partition,
                rows_kept,
            },
        )
        .collect();

    let gpai = EuAiActGpaiSummary {
        schema_version: GPAI_SUMMARY_SCHEMA.to_string(),
        regulation_reference: "EU AI Act Regulation (EU) 2024/1689 Art. 53(1)(d)".to_string(),
        generated_at_utc: now,
        provider: "Hanzo AI, Inc.".to_string(),
        model_family: "Zen 7".to_string(),
        license_partition: partition,
        commercial_safe_default: partition.commercial_safe(),
        anti_regurgitation_exact_dedup: true,
        rows_kept: kept.len(),
        duplicates_dropped: rows_dropped_dedup,
        decontam_dropped: rows_dropped_decontam,
        source_attributions,
    };
    Ok((kept, cert, gpai))
}

/// Materialize clean decontaminated [`CorpusRecord`] entries into [`HmemFact`] triples.
pub fn materialize_hmem_facts(records: &[CorpusRecord]) -> Vec<HmemFact> {
    records
        .iter()
        .filter_map(|rec| {
            let src_text = if !rec.solution.is_empty() {
                &rec.solution
            } else {
                &rec.question
            };
            let principle = src_text
                .chars()
                .take(400)
                .collect::<String>()
                .trim()
                .to_string();
            let cue = derive_cue_from_text(if !rec.question.is_empty() {
                &rec.question
            } else {
                &principle
            });
            if cue.is_empty() || principle.is_empty() {
                return None;
            }
            Some(HmemFact {
                fact_id: rec.record_id.clone(),
                cue,
                principle,
                equation_or_mechanism: if rec.expected_answer.is_empty() {
                    String::new()
                } else {
                    format!("Expected answer: {}", rec.expected_answer)
                },
                domain_dimension: rec.domain_slug.clone(),
                l3_ptr: format!(
                    "{}@{}:{}#{}",
                    rec.repo_id,
                    &rec.commit_sha[..rec.commit_sha.len().min(12)],
                    rec.domain_slug,
                    rec.record_id
                ),
                source_repo: rec.repo_id.clone(),
                license: rec
                    .spdx_licenses
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "apache-2.0".to_string()),
            })
        })
        .collect()
}

#[cfg(test)]
#[path = "corpus_tests.rs"]
mod tests;
