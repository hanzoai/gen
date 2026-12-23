//! Live teacher chat-completion runner and `gen distill <plan|run>` CLI surface.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{anyhow, Context, Result};
use clap::{Parser, Subcommand};
use serde_json::{json, Value};

use super::corpus::{load_decontam_references, read_corpus_rows, CorpusRecord, LicensePartition};
use super::distill::{
    answers_match, classify_science_dimension, distill_attempts, validate_distill_routing,
    validate_teacher_model, write_distill_outputs, DistillAttempt, RawDistillFact,
    DEFAULT_HANZO_API_BASE,
};
use super::engine_identity::{self, ensure_response_model};
use super::hmem::RowQuant;

async fn solve_problem_via_chat(
    client: &reqwest::Client,
    endpoint_base: &str,
    model: &str,
    api_token: Option<&str>,
    pinned_model: Option<&str>,
    problem: &CorpusRecord,
) -> Result<DistillAttempt> {
    let dim = classify_science_dimension(&problem.domain_slug, &problem.question);
    let mut prompt = format!(
        "Solve this PhD-level {dim} problem and respond ONLY with a JSON object with keys: \
         final_answer, derivation, option_elimination, dimensional_check, hmem_facts \
         (array of {{cue_trigram_topic, principle, equation_or_mechanism}}).\n\nProblem:\n{}",
        problem.question
    );
    if !problem.options.is_empty() {
        prompt.push_str("\n\nOptions:\n");
        for (k, v) in &problem.options {
            prompt.push_str(&format!("  {k}. {v}\n"));
        }
    }

    let url = format!("{}/chat/completions", endpoint_base.trim_end_matches('/'));
    let mut req = client.post(&url).json(&json!({
        "model": model,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": "You are a rigorous scientific reasoning verifier. Output valid JSON only."},
            {"role": "user", "content": prompt}
        ]
    }));
    if let Some(tok) = api_token.filter(|t| !t.trim().is_empty()) {
        req = req.bearer_auth(tok.trim());
    }
    let resp = req.send().await.with_context(|| format!("POST {url}"))?;
    anyhow::ensure!(
        resp.status().is_success(),
        "distillation teacher HTTP {} at {url}",
        resp.status()
    );
    let body: Value = resp.json().await?;
    if let Some(pinned) = pinned_model {
        ensure_response_model(pinned, body.get("model").and_then(Value::as_str))?;
    }
    let content = body["choices"][0]["message"]["content"]
        .as_str()
        .ok_or_else(|| anyhow!("missing choices[0].message.content from teacher response"))?;
    let json_slice = content
        .find('{')
        .and_then(|s| {
            content
                .rfind('}')
                .filter(|&e| e > s)
                .map(|e| &content[s..=e])
        })
        .unwrap_or(content);
    let parsed: Value = serde_json::from_str(json_slice)
        .unwrap_or_else(|_| json!({"final_answer": "", "derivation": content}));

    let final_answer = parsed
        .get("final_answer")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let derivation = parsed
        .get("derivation")
        .and_then(Value::as_str)
        .unwrap_or(content)
        .trim()
        .to_string();
    let option_elimination = parsed
        .get("option_elimination")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let dimensional_check = parsed
        .get("dimensional_check")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let hmem_facts: Vec<RawDistillFact> = parsed
        .get("hmem_facts")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();
    let matched = !problem.expected_answer.trim().is_empty()
        && answers_match(&final_answer, &problem.expected_answer);

    Ok(DistillAttempt {
        problem: problem.clone(),
        teacher_model: model.to_string(),
        passed: matched,
        outcome: if matched { "pass" } else { "fail" }.to_string(),
        verify_exit_code: if matched { 0 } else { 1 },
        host_contention_invalidated: false,
        final_answer,
        derivation,
        option_elimination,
        dimensional_check,
        verification_code: String::new(),
        verification_output: if matched { "VERIFIED" } else { "MISMATCH" }.to_string(),
        hmem_facts,
    })
}

#[derive(Parser, Debug)]
#[command(
    name = "distill",
    about = "Pure-Rust fail-closed agentic science self-distillation harness"
)]
pub struct DistillCli {
    #[command(subcommand)]
    pub command: DistillSubcommand,
}

#[derive(Subcommand, Debug, Clone)]
pub enum DistillSubcommand {
    /// Validate teacher allowlist, checkpoint pin, and Tier A corpus firewall
    Plan {
        #[arg(long)]
        input: String,
        #[arg(long)]
        teacher: String,
        #[arg(long, default_value = DEFAULT_HANZO_API_BASE)]
        api_base: String,
        #[arg(long)]
        engine_url: Option<String>,
        #[arg(long)]
        checkpoint_sha256: Option<String>,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long)]
        json: bool,
    },
    /// Run fail-closed distillation, decontaminate all 3 streams, and compile `.hmem` + certificates
    Run {
        #[arg(long)]
        input: String,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long)]
        teacher: String,
        #[arg(long, default_value = DEFAULT_HANZO_API_BASE)]
        api_base: String,
        #[arg(long)]
        engine_url: Option<String>,
        #[arg(long)]
        checkpoint_sha256: Option<String>,
        #[arg(long)]
        decontam_dir: Option<PathBuf>,
        #[arg(long)]
        exclusion_manifest: Option<PathBuf>,
        #[arg(long, default_value = "zen7-science-distill")]
        bank_id: String,
        #[arg(long, default_value = "org/hanzo")]
        namespace: String,
        #[arg(long, default_value = "int8")]
        quant: String,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long)]
        json: bool,
    },
}

pub async fn execute(_cwd: &Path, cmd: DistillSubcommand) -> Result<String> {
    match cmd {
        DistillSubcommand::Plan {
            input,
            teacher,
            api_base,
            engine_url,
            checkpoint_sha256,
            limit,
            json,
        } => {
            let norm_teacher = validate_teacher_model(&teacher)?;
            validate_distill_routing(
                &api_base,
                &norm_teacher,
                engine_url.as_deref(),
                checkpoint_sha256.as_deref(),
            )?;
            let problems = read_corpus_rows(&input, LicensePartition::Permissive, limit).await?;
            let mut by_dim: BTreeMap<&'static str, usize> = BTreeMap::new();
            for p in &problems {
                *by_dim
                    .entry(classify_science_dimension(&p.domain_slug, &p.question))
                    .or_default() += 1;
            }
            let plan = json!({
                "teacher": norm_teacher,
                "api_base": api_base,
                "checkpoint_pinned": engine_url.is_some() && checkpoint_sha256.is_some(),
                "license_partition": LicensePartition::Permissive,
                "problems_ready": problems.len(),
                "dimensions": by_dim,
            });
            if json {
                Ok(serde_json::to_string_pretty(&plan)?)
            } else {
                Ok(format!(
                    "Distill plan: teacher={norm_teacher} problems={} checkpoint_pinned={} dims={by_dim:?}",
                    problems.len(),
                    engine_url.is_some()
                ))
            }
        }
        DistillSubcommand::Run {
            input,
            out_dir,
            teacher,
            api_base,
            engine_url,
            checkpoint_sha256,
            decontam_dir,
            exclusion_manifest,
            bank_id,
            namespace,
            quant,
            limit,
            json,
        } => {
            let norm_teacher = validate_teacher_model(&teacher)?;
            validate_distill_routing(
                &api_base,
                &norm_teacher,
                engine_url.as_deref(),
                checkpoint_sha256.as_deref(),
            )?;
            let row_quant = RowQuant::from_str(&quant)?;
            let token = ["HANZO_API_KEY", "HANZO_TOKEN"]
                .iter()
                .find_map(|k| std::env::var(k).ok().filter(|v| !v.trim().is_empty()));

            let verified_engine = if let (Some(url), Some(sha)) =
                (engine_url.as_deref(), checkpoint_sha256.as_deref())
            {
                let req_model = if norm_teacher == "zen7" {
                    None
                } else {
                    Some(norm_teacher.as_str())
                };
                Some(engine_identity::verify(url, sha, req_model, token.clone()).await?)
            } else {
                None
            };

            let problems = read_corpus_rows(&input, LicensePartition::Permissive, limit).await?;
            let refs =
                load_decontam_references(decontam_dir.as_deref(), exclusion_manifest.as_deref())?;
            let http = reqwest::Client::new();
            let (endpoint_base, model_for_req, pinned_model) = match &verified_engine {
                Some(ve) => (
                    format!("{}/v1", ve.url.trim_end_matches('/')),
                    ve.model_id.as_str(),
                    Some(ve.model_id.as_str()),
                ),
                None => (api_base.clone(), norm_teacher.as_str(), None),
            };

            let mut attempts = Vec::with_capacity(problems.len());
            for prob in &problems {
                attempts.push(
                    solve_problem_via_chat(
                        &http,
                        &endpoint_base,
                        model_for_req,
                        token.as_deref(),
                        pinned_model,
                        prob,
                    )
                    .await?,
                );
            }
            let bundle = distill_attempts(&attempts, &refs)?;
            let report = write_distill_outputs(
                &out_dir,
                &bundle,
                &norm_teacher,
                verified_engine.as_ref(),
                &bank_id,
                &namespace,
                row_quant,
            )?;
            if json {
                Ok(serde_json::to_string_pretty(&report)?)
            } else {
                Ok(format!(
                    "Distilled {}/{} passing -> {} trajectories, {} CoT, {} hmem facts (out: {})",
                    report.attempts_verified_pass,
                    report.attempts_total,
                    report.kept_agentic_trajectories,
                    report.kept_closed_book_cot,
                    report.kept_hmem_facts,
                    report.out_dir
                ))
            }
        }
    }
}

pub async fn run_argv(args: &[String], cwd: &Path) -> Result<()> {
    let argv = std::iter::once("distill".to_string()).chain(args.iter().cloned());
    let parsed = match DistillCli::try_parse_from(argv) {
        Ok(c) => c,
        Err(e)
            if matches!(
                e.kind(),
                clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion
            ) =>
        {
            print!("{e}");
            return Ok(());
        }
        Err(e) => return Err(e.into()),
    };
    println!("{}", execute(cwd, parsed.command).await?);
    Ok(())
}
