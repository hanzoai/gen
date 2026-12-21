//! Pure-Rust Agentic Science Self-Distillation Harness (`gen distill plan | run`).
//!
//! - Loads Tier A permissive problems via [`super::corpus`] (local or S3 presigned URLs).
//! - Fail-closed open-weight teacher allowlist (`kimi-k3.1-pro`, `qwen/qwen4-max`,
//!   `qwen/qwen4-35b-a3b`, `zen7`); hard-refuses closed models (`gpt-*`, `claude-*`,
//!   `gemini-*`, `openai/*`, `anthropic/*`, `google/*`, `grok-*`).
//! - Local/fleet Zen 7 STaR requires BOTH `--engine-url` AND 64-hex `--checkpoint-sha256`
//!   verified via [`super::engine_identity::verify`] BEFORE item 0.
//! - Emits ONLY verified-passing items into 3 decontaminated Tier A JSONL streams + `.hmem`
//!   bank + `decontam_certificate.json` + `eu_ai_act_gpai_summary.json`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Write;
use std::path::Path;

use anyhow::Result;
use chrono::Utc;
use serde::{Deserialize, Serialize};

use crate::autopilot::decontam::{
    verify_decontamination, DecontamDocument, DEFAULT_MAX_TFIDF_COSINE, DEFAULT_NGRAM_SIZE,
};

use super::corpus::{
    CorpusRecord, DecontamCertificate, DecontamReferenceSet, EuAiActGpaiSummary, LicensePartition,
    SourceAttribution, DECONTAM_CERT_SCHEMA, GPAI_SUMMARY_SCHEMA,
};
pub use super::distill_cli::{execute, run_argv, DistillCli, DistillSubcommand};
use super::engine_identity::VerifiedEngine;
use super::format::is_valid_sha256_hex;
use super::hmem::{
    compile_hmem_from_facts, derive_cue_from_text, save_hmem, CollisionPolicy, HmemCompileConfig,
    HmemCompileReport, HmemFact, PleHashConfig, RowQuant, DEFAULT_HEAD_WIDTH,
};

pub const DEFAULT_HANZO_API_BASE: &str = "https://api.hanzo.ai/v1";

pub const ALLOWED_OPEN_WEIGHT_TEACHERS: &[&str] = &[
    "kimi-k3.1-pro",
    "qwen/qwen4-max",
    "qwen/qwen4-35b-a3b",
    "zen7",
];

const CLOSED_MODEL_PREFIXES: &[&str] = &[
    "gpt-",
    "gpt4",
    "gpt5",
    "o1-",
    "o3-",
    "o4-",
    "claude-",
    "claude",
    "gemini-",
    "gemini",
    "openai/",
    "anthropic/",
    "google/",
    "vertex/",
    "bedrock/",
    "grok-",
    "sonnet",
    "opus",
    "haiku",
];

const CLOSED_MODEL_EXACT: &[&str] = &["gpt", "o1", "o3", "o4", "claude", "gemini", "chatgpt"];

const PHYSICS_KWS: &[&str] = &[
    "quantum",
    "hamiltonian",
    "lagrangian",
    "relativity",
    "lorentz",
    "maxwell",
    "thermodynamic",
    "entropy",
    "boltzmann",
    "photon",
    "boson",
    "fermion",
    "optics",
    "diffraction",
    "eigenvalue",
    "wavefunction",
    "heisenberg",
    "oscillator",
    "capacitor",
    "mechanics",
];

const CHEMISTRY_KWS: &[&str] = &[
    "stereochem",
    "enantiomer",
    "diastereomer",
    "chiral",
    "iupac",
    "nmr",
    "diels-alder",
    "diels alder",
    "electrophil",
    "nucleophil",
    "carbonyl",
    "alkene",
    "aromatic",
    "benzene",
    "ligand",
    "pka",
    "titration",
    "enthalpy",
    "gibbs",
    "arrhenius",
    "catalys",
    "redox",
    "stoichiometr",
    "grignard",
    "aldol",
    "electrocyclic",
];

const BIOLOGY_KWS: &[&str] = &[
    "dna",
    "rna",
    "mrna",
    "ribosome",
    "transcription",
    "translation",
    "codon",
    "exon",
    "intron",
    "chromatin",
    "histone",
    "crispr",
    "polymerase",
    "enzyme",
    "allosteric",
    "glycolysis",
    "mitochondri",
    "chloroplast",
    "photosynthesis",
    "mitosis",
    "meiosis",
    "apoptosis",
    "kinase",
    "antibody",
    "cytokine",
    "synapse",
    "mendelian",
    "allele",
    "protein",
    "operon",
];

/// Validate a teacher model ID fail-closed against the open-weight allowlist.
pub fn validate_teacher_model(model: &str) -> Result<String> {
    let norm = model.trim().to_ascii_lowercase();
    anyhow::ensure!(!norm.is_empty(), "FAIL-CLOSED: empty teacher model ID");
    anyhow::ensure!(
        !CLOSED_MODEL_EXACT.contains(&norm.as_str())
            && !CLOSED_MODEL_PREFIXES.iter().any(|p| norm.starts_with(p)),
        "FAIL-CLOSED: closed/proprietary teacher `{model}` is prohibited; allowed: {}",
        ALLOWED_OPEN_WEIGHT_TEACHERS.join(", ")
    );
    anyhow::ensure!(
        ALLOWED_OPEN_WEIGHT_TEACHERS.contains(&norm.as_str()),
        "FAIL-CLOSED: teacher `{model}` not in open-weight allowlist ({})",
        ALLOWED_OPEN_WEIGHT_TEACHERS.join(", ")
    );
    Ok(norm)
}

/// Validate distillation API routing & paired `--engine-url` + `--checkpoint-sha256`.
pub fn validate_distill_routing(
    api_base: &str,
    teacher: &str,
    engine_url: Option<&str>,
    checkpoint_sha256: Option<&str>,
) -> Result<()> {
    let norm_teacher = validate_teacher_model(teacher)?;
    let trimmed_api = api_base.trim().trim_end_matches('/');
    let eng = engine_url.map(str::trim).filter(|s| !s.is_empty());
    let sha = checkpoint_sha256.map(str::trim).filter(|s| !s.is_empty());

    anyhow::ensure!(
        eng.is_some() == sha.is_some(),
        "FAIL-CLOSED: `--engine-url` and `--checkpoint-sha256` must be specified together"
    );
    anyhow::ensure!(
        norm_teacher != "zen7" || (eng.is_some() && sha.is_some()),
        "FAIL-CLOSED: Zen 7 STaR requires BOTH `--engine-url` and 64-hex `--checkpoint-sha256` (no gateway alias)"
    );

    if let (Some(url), Some(digest)) = (eng, sha) {
        anyhow::ensure!(
            is_valid_sha256_hex(digest),
            "FAIL-CLOSED: `--checkpoint-sha256` must be a non-zero 64-hex SHA-256 digest, got `{digest}`"
        );
        let low = url.to_ascii_lowercase();
        anyhow::ensure!(
            low.starts_with("http://") || low.starts_with("https://"),
            "FAIL-CLOSED: invalid --engine-url `{url}`"
        );
        for bad in [
            "api.openai.com",
            "api.anthropic.com",
            "generativelanguage.googleapis.com",
            "openrouter.ai",
        ] {
            anyhow::ensure!(
                !low.contains(bad),
                "FAIL-CLOSED: --engine-url cannot target external vendor `{bad}`"
            );
        }
    } else {
        anyhow::ensure!(
            trimmed_api.eq_ignore_ascii_case(DEFAULT_HANZO_API_BASE),
            "FAIL-CLOSED: cloud distillation API `{api_base}` must be `{DEFAULT_HANZO_API_BASE}`"
        );
    }
    Ok(())
}

/// Deterministically classify a science problem onto `science.{physics,chemistry,biology}`.
pub fn classify_science_dimension(subject_hint: &str, text: &str) -> &'static str {
    let s = subject_hint.trim().to_ascii_lowercase();
    if s == "science.physics" || s.contains("phys") || s.contains("astro") || s.contains("quant") {
        return "science.physics";
    }
    if s == "science.chemistry" || s.contains("chem") {
        return "science.chemistry";
    }
    if s == "science.biology" || s.contains("bio") || s.contains("genet") || s.contains("neuro") {
        return "science.biology";
    }
    let low = text.to_ascii_lowercase();
    let p = PHYSICS_KWS.iter().filter(|k| low.contains(*k)).count();
    let c = CHEMISTRY_KWS.iter().filter(|k| low.contains(*k)).count();
    let b = BIOLOGY_KWS.iter().filter(|k| low.contains(*k)).count();
    if c > p && c >= b {
        "science.chemistry"
    } else if b > p && b > c {
        "science.biology"
    } else {
        "science.physics"
    }
}

/// Deterministic answer equivalence check (exact normalized string, option letter, or float tolerance).
pub fn answers_match(got: &str, expected: &str) -> bool {
    let norm = |s: &str| {
        s.trim()
            .trim_matches(['$', '.', ' ', '\n', '\r', '\t'])
            .to_ascii_lowercase()
    };
    let (cg, ce) = (norm(got), norm(expected));
    if cg.is_empty() || ce.is_empty() {
        return false;
    }
    if cg == ce {
        return true;
    }
    if ce.len() == 1 && matches!(ce.as_bytes()[0], b'a'..=b'j') {
        let stripped = cg
            .trim_start_matches("option ")
            .trim_start_matches("choice ")
            .trim_start_matches('(');
        if stripped.as_bytes().first() == Some(&ce.as_bytes()[0])
            && stripped
                .as_bytes()
                .get(1)
                .is_none_or(|b| matches!(b, b')' | b'.' | b':' | b' '))
        {
            return true;
        }
    }
    if let (Ok(fg), Ok(fe)) = (cg.parse::<f64>(), ce.parse::<f64>()) {
        if fg.is_finite() && fe.is_finite() {
            return (fg - fe).abs() <= 1e-6_f64.max(1e-4 * fe.abs().max(fg.abs()));
        }
    }
    false
}

/// Strip tool-call tags, shell fences, and harness boilerplate for clean closed-book CoT.
pub fn strip_tool_scaffolding(text: &str) -> String {
    let mut s = text.to_string();
    for tag in [
        "tool_call",
        "tool_response",
        "function_call",
        "bash",
        "shell",
    ] {
        let (open, close) = (format!("<{tag}>"), format!("</{tag}>"));
        while let Some(start) = s.to_ascii_lowercase().find(&open) {
            if let Some(rel_end) = s[start..].to_ascii_lowercase().find(&close) {
                s.replace_range(start..start + rel_end + close.len(), "");
            } else {
                break;
            }
        }
    }
    let mut out_lines = Vec::new();
    let mut in_shell = false;
    for line in s.lines() {
        let trimmed = line.trim();
        let low = trimmed.to_ascii_lowercase();
        if !in_shell
            && ["```bash", "```sh", "```shell", "```zsh", "```console"]
                .iter()
                .any(|p| low.starts_with(p))
        {
            in_shell = true;
            continue;
        }
        if in_shell {
            if trimmed.starts_with("```") {
                in_shell = false;
            }
            continue;
        }
        if trimmed.starts_with("$ ")
            || low.starts_with("cat <<")
            || low.starts_with("running bash")
            || low.starts_with("executing python3 .grade")
        {
            continue;
        }
        out_lines.push(line);
    }
    out_lines.join("\n").trim().to_string()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DistillAttempt {
    pub problem: CorpusRecord,
    pub teacher_model: String,
    pub passed: bool,
    pub outcome: String,
    pub verify_exit_code: i32,
    #[serde(default)]
    pub host_contention_invalidated: bool,
    pub final_answer: String,
    pub derivation: String,
    #[serde(default)]
    pub option_elimination: String,
    #[serde(default)]
    pub dimensional_check: String,
    #[serde(default)]
    pub verification_code: String,
    #[serde(default)]
    pub verification_output: String,
    #[serde(default)]
    pub hmem_facts: Vec<RawDistillFact>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RawDistillFact {
    #[serde(default, alias = "cue")]
    pub cue_trigram_topic: String,
    pub principle: String,
    #[serde(default, alias = "equation")]
    pub equation_or_mechanism: String,
}

/// Strict passing predicate: ONLY verified-passing, uncontended, answer-matching attempts pass.
pub fn is_verified_passing(attempt: &DistillAttempt) -> bool {
    attempt.passed
        && attempt.outcome.trim().eq_ignore_ascii_case("pass")
        && attempt.verify_exit_code == 0
        && !attempt.host_contention_invalidated
        && !attempt.derivation.trim().is_empty()
        && (attempt.problem.expected_answer.trim().is_empty()
            || answers_match(&attempt.final_answer, &attempt.problem.expected_answer))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AgenticTrajectoryRecord {
    pub problem_id: String,
    pub dimension: String,
    pub teacher_model: String,
    pub distillation_mode: String,
    pub license: String,
    pub license_partition: LicensePartition,
    pub question: String,
    pub final_answer: String,
    pub derivation: String,
    pub verification_code: String,
    pub verification_output: String,
    pub verified_by_hanzo_gen: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClosedBookCotRecord {
    pub problem_id: String,
    pub dimension: String,
    pub teacher_model: String,
    pub distillation_mode: String,
    pub license: String,
    pub license_partition: LicensePartition,
    pub question: String,
    pub closed_book_derivation: String,
    pub option_elimination: String,
    pub dimensional_check: String,
    pub final_answer: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DistillBundle {
    pub agentic_trajectories: Vec<AgenticTrajectoryRecord>,
    pub closed_book_cot: Vec<ClosedBookCotRecord>,
    pub hmem_facts: Vec<HmemFact>,
    pub decontam_certificate: DecontamCertificate,
    pub gpai_summary: EuAiActGpaiSummary,
    pub attempts_total: usize,
    pub attempts_verified_pass: usize,
    pub attempts_rejected_unverified: usize,
}

/// Filter attempts to verified-passing items, emit 3 streams, and enforce fail-closed decontam.
pub fn distill_attempts(
    attempts: &[DistillAttempt],
    refs: &DecontamReferenceSet,
) -> Result<DistillBundle> {
    let mut agentic = Vec::new();
    let mut closed = Vec::new();
    let mut facts = Vec::new();
    let mut passed_count = 0usize;
    let mut rejected_count = 0usize;
    let mut repo_meta: BTreeMap<String, (String, String, Vec<String>)> = BTreeMap::new();

    for att in attempts {
        let teacher = validate_teacher_model(&att.teacher_model)?;
        if !is_verified_passing(att) {
            rejected_count += 1;
            continue;
        }
        passed_count += 1;
        let dim =
            classify_science_dimension(&att.problem.domain_slug, &att.problem.question).to_string();
        let mode = if teacher == "zen7" {
            "star_self_distill"
        } else {
            "teacher_distill"
        }
        .to_string();
        let pid = att.problem.record_id.clone();
        repo_meta.insert(
            pid.clone(),
            (
                att.problem.repo_id.clone(),
                att.problem.commit_sha.clone(),
                att.problem.spdx_licenses.clone(),
            ),
        );

        agentic.push(AgenticTrajectoryRecord {
            problem_id: pid.clone(),
            dimension: dim.clone(),
            teacher_model: teacher.clone(),
            distillation_mode: mode.clone(),
            license: "apache-2.0".into(),
            license_partition: LicensePartition::Permissive,
            question: att.problem.question.clone(),
            final_answer: att.final_answer.clone(),
            derivation: att.derivation.clone(),
            verification_code: att.verification_code.clone(),
            verification_output: att.verification_output.clone(),
            verified_by_hanzo_gen: true,
        });

        let clean_deriv = strip_tool_scaffolding(&att.derivation);
        let clean_opt = strip_tool_scaffolding(&att.option_elimination);
        let clean_dim = strip_tool_scaffolding(&att.dimensional_check);
        closed.push(ClosedBookCotRecord {
            problem_id: pid.clone(),
            dimension: dim.clone(),
            teacher_model: teacher,
            distillation_mode: mode,
            license: "apache-2.0".into(),
            license_partition: LicensePartition::Permissive,
            question: att.problem.question.clone(),
            closed_book_derivation: clean_deriv.clone(),
            option_elimination: clean_opt,
            dimensional_check: clean_dim.clone(),
            final_answer: att.final_answer.clone(),
        });

        let mut emitted = false;
        for (idx, rf) in att.hmem_facts.iter().enumerate() {
            let p = strip_tool_scaffolding(&rf.principle);
            let eq = strip_tool_scaffolding(&rf.equation_or_mechanism);
            if p.is_empty() && eq.is_empty() {
                continue;
            }
            let cue = if rf.cue_trigram_topic.trim().is_empty() {
                derive_cue_from_text(&p)
            } else {
                rf.cue_trigram_topic.trim().to_string()
            };
            facts.push(HmemFact {
                fact_id: format!("{pid}:hmem:{idx}"),
                cue,
                principle: if p.is_empty() { eq.clone() } else { p },
                equation_or_mechanism: eq,
                domain_dimension: dim.clone(),
                l3_ptr: format!("distill:{dim}/{pid}#fact-{idx}"),
                source_repo: att.problem.repo_id.clone(),
                license: "apache-2.0".into(),
            });
            emitted = true;
        }
        if !emitted {
            let first = clean_deriv
                .split(['.', '!', '?'])
                .next()
                .unwrap_or(&clean_deriv)
                .trim();
            let principle: String = if first.is_empty() {
                &att.problem.question
            } else {
                first
            }
            .chars()
            .take(320)
            .collect();
            facts.push(HmemFact {
                fact_id: format!("{pid}:hmem:0"),
                cue: derive_cue_from_text(&principle),
                principle,
                equation_or_mechanism: if clean_dim.is_empty() {
                    format!("Verified answer: {}", att.final_answer)
                } else {
                    clean_dim
                },
                domain_dimension: dim,
                l3_ptr: format!("distill:{pid}#fact-0"),
                source_repo: att.problem.repo_id.clone(),
                license: "apache-2.0".into(),
            });
        }
    }

    let build_docs = |a: &[AgenticTrajectoryRecord],
                      c: &[ClosedBookCotRecord],
                      h: &[HmemFact]|
     -> Vec<DecontamDocument> {
        a.iter()
            .map(|r| DecontamDocument {
                id: format!("agentic::{}", r.problem_id),
                split: "agentic".into(),
                text: format!("{}\n{}\n{}", r.question, r.derivation, r.final_answer),
            })
            .chain(c.iter().map(|r| DecontamDocument {
                id: format!("closed::{}", r.problem_id),
                split: "closed".into(),
                text: format!(
                    "{}\n{}\n{}",
                    r.question, r.closed_book_derivation, r.final_answer
                ),
            }))
            .chain(h.iter().map(|f| DecontamDocument {
                id: format!(
                    "hmem::{}",
                    f.fact_id.split(":hmem:").next().unwrap_or(&f.fact_id)
                ),
                split: "hmem".into(),
                text: format!("{} {} {}", f.cue, f.principle, f.equation_or_mechanism),
            }))
            .collect()
    };

    let report = verify_decontamination(
        &build_docs(&agentic, &closed, &facts),
        &refs.docs,
        DEFAULT_NGRAM_SIZE,
        DEFAULT_MAX_TFIDF_COSINE,
    );
    let mut dirty_pids = BTreeSet::new();
    for id in report
        .hits
        .iter()
        .map(|h| &h.dev_id)
        .chain(report.duplicate_ids.iter())
    {
        if let Some((_, pid)) = id.split_once("::") {
            dirty_pids.insert(pid.to_string());
        }
    }

    let kept_agentic: Vec<_> = agentic
        .into_iter()
        .filter(|r| !dirty_pids.contains(&r.problem_id))
        .collect();
    let kept_closed: Vec<_> = closed
        .into_iter()
        .filter(|r| !dirty_pids.contains(&r.problem_id))
        .collect();
    let kept_facts: Vec<_> = facts
        .into_iter()
        .filter(|f| !dirty_pids.contains(f.fact_id.split(":hmem:").next().unwrap_or(&f.fact_id)))
        .collect();

    let post = verify_decontamination(
        &build_docs(&kept_agentic, &kept_closed, &kept_facts),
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
        rows_input: passed_count,
        rows_kept: kept_agentic.len(),
        rows_dropped_decontam: dirty_pids.len(),
        rows_dropped_dedup: 0,
        lexical_13gram_hits_in_kept: 0,
        max_observed_cosine_in_kept: (post.max_observed_cosine * 1e6).round() / 1e6,
        zero_raw_benchmark_text_emitted: true,
    };

    let mut by_repo: BTreeMap<(String, String), (BTreeSet<String>, usize)> = BTreeMap::new();
    for r in &kept_agentic {
        if let Some((repo, sha, lics)) = repo_meta.get(&r.problem_id) {
            let e = by_repo.entry((repo.clone(), sha.clone())).or_default();
            e.0.extend(lics.iter().cloned());
            e.1 += 1;
        }
    }
    let gpai = EuAiActGpaiSummary {
        schema_version: GPAI_SUMMARY_SCHEMA.to_string(),
        regulation_reference: "EU AI Act Regulation (EU) 2024/1689 Art. 53(1)(d)".to_string(),
        generated_at_utc: now,
        provider: "Hanzo AI, Inc.".to_string(),
        model_family: "Zen 7".to_string(),
        license_partition: LicensePartition::Permissive,
        commercial_safe_default: true,
        anti_regurgitation_exact_dedup: true,
        rows_kept: kept_agentic.len(),
        duplicates_dropped: 0,
        decontam_dropped: dirty_pids.len(),
        source_attributions: by_repo
            .into_iter()
            .map(
                |((repo_id, commit_sha), (lics, rows_kept))| SourceAttribution {
                    repo_id,
                    commit_sha,
                    spdx_licenses: lics.into_iter().collect(),
                    license_partition: LicensePartition::Permissive,
                    rows_kept,
                },
            )
            .collect(),
    };

    Ok(DistillBundle {
        agentic_trajectories: kept_agentic,
        closed_book_cot: kept_closed,
        hmem_facts: kept_facts,
        decontam_certificate: cert,
        gpai_summary: gpai,
        attempts_total: attempts.len(),
        attempts_verified_pass: passed_count,
        attempts_rejected_unverified: rejected_count,
    })
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DistillRunReport {
    pub out_dir: String,
    pub teacher_model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_checkpoint_sha256: Option<String>,
    pub attempts_total: usize,
    pub attempts_verified_pass: usize,
    pub attempts_rejected_unverified: usize,
    pub kept_agentic_trajectories: usize,
    pub kept_closed_book_cot: usize,
    pub kept_hmem_facts: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hmem_bank_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hmem_report: Option<HmemCompileReport>,
    pub decontam_certificate: DecontamCertificate,
    pub gpai_summary: EuAiActGpaiSummary,
}

/// Persist all 3 JSONL streams, `.hmem` bank, and both certificates.
pub fn write_distill_outputs(
    out_dir: &Path,
    bundle: &DistillBundle,
    teacher_model: &str,
    verified_engine: Option<&VerifiedEngine>,
    bank_id: &str,
    namespace: &str,
    quant: RowQuant,
) -> Result<DistillRunReport> {
    std::fs::create_dir_all(out_dir)?;
    write_jsonl(
        &out_dir.join("agentic_trajectories.jsonl"),
        &bundle.agentic_trajectories,
    )?;
    write_jsonl(
        &out_dir.join("closed_book_cot.jsonl"),
        &bundle.closed_book_cot,
    )?;
    write_jsonl(&out_dir.join("hmem_facts.jsonl"), &bundle.hmem_facts)?;
    std::fs::write(
        out_dir.join("decontam_certificate.json"),
        serde_json::to_vec_pretty(&bundle.decontam_certificate)?,
    )?;
    std::fs::write(
        out_dir.join("eu_ai_act_gpai_summary.json"),
        serde_json::to_vec_pretty(&bundle.gpai_summary)?,
    )?;

    let (hmem_bank_path, hmem_report) = if !bundle.hmem_facts.is_empty() {
        let bank_path = out_dir.join(format!("{bank_id}.hmem"));
        let cfg = HmemCompileConfig {
            bank_id: bank_id.to_string(),
            namespace: namespace.to_string(),
            head_width: DEFAULT_HEAD_WIDTH,
            quant,
            ple: PleHashConfig::zen7_default(),
            collision_policy: CollisionPolicy::Average,
            source_repo: "hanzoai/gen:distill".to_string(),
            base_model_sha256: verified_engine.map(|e| e.base_model_sha256.clone()),
            tokenizer_sha256: verified_engine.map(|e| e.tokenizer_sha256.clone()),
            ..Default::default()
        };
        let (bank, rep) = compile_hmem_from_facts(&bundle.hmem_facts, &cfg)?;
        save_hmem(&bank, &bank_path)?;
        (Some(bank_path.display().to_string()), Some(rep))
    } else {
        (None, None)
    };

    Ok(DistillRunReport {
        out_dir: out_dir.display().to_string(),
        teacher_model: teacher_model.to_string(),
        verified_checkpoint_sha256: verified_engine.map(|e| e.base_model_sha256.clone()),
        attempts_total: bundle.attempts_total,
        attempts_verified_pass: bundle.attempts_verified_pass,
        attempts_rejected_unverified: bundle.attempts_rejected_unverified,
        kept_agentic_trajectories: bundle.agentic_trajectories.len(),
        kept_closed_book_cot: bundle.closed_book_cot.len(),
        kept_hmem_facts: bundle.hmem_facts.len(),
        hmem_bank_path,
        hmem_report,
        decontam_certificate: bundle.decontam_certificate.clone(),
        gpai_summary: bundle.gpai_summary.clone(),
    })
}

fn write_jsonl<T: Serialize>(path: &Path, rows: &[T]) -> Result<()> {
    let mut f = File::create(path)?;
    for row in rows {
        writeln!(f, "{}", serde_json::to_string(row)?)?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "distill_tests.rs"]
mod tests;
