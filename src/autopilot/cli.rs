//! CLI surface for `gen autopilot` (`surgical-1by1-autopilot-v1`).

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use serde_json::{json, Value};

use crate::wsp::guard::DeltaPatchPolicy;

use super::cache::EvalCacheKey;
use super::decontam::{
    verify_decontamination, DecontamDocument, DEFAULT_MAX_TFIDF_COSINE, DEFAULT_NGRAM_SIZE,
};
use super::engine::{AutopilotConfig, AUTOPILOT_PROTOCOL_VERSION};

#[derive(Parser, Debug)]
#[command(
    name = "autopilot",
    about = "Native Rust surgical-1by1-autopilot-v1 engine (decontamination, 7-tuple cache, K=5 watermark, P_reserved gate) and the improvement loop (propose, gate)"
)]
pub struct AutopilotCli {
    #[command(subcommand)]
    pub command: AutopilotSubcommand,
}

#[derive(Subcommand, Debug, Clone)]
pub enum AutopilotSubcommand {
    /// Verify lexical (13-gram) + semantic (TF-IDF cosine < 0.55) decontamination & split disjointness
    Decontam {
        /// Path to T_dev JSON array of `{id, split, text}`
        #[arg(long)]
        dev: PathBuf,
        /// Path to P_reserved JSON array of `{id, split, text}`
        #[arg(long)]
        reserved: PathBuf,
        /// Lexical n-gram size (default 13)
        #[arg(long, default_value_t = DEFAULT_NGRAM_SIZE)]
        ngram: usize,
        /// Maximum allowed TF-IDF cosine similarity (default 0.55)
        #[arg(long, default_value_t = DEFAULT_MAX_TFIDF_COSINE)]
        max_cosine: f64,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Compute canonical SHA-256 digest for a 7-tuple surgical evaluation cache key
    CacheKey {
        #[arg(long)]
        checkpoint_sha256: String,
        #[arg(long)]
        engine_commit: String,
        #[arg(long)]
        runtime_config_sha256: String,
        #[arg(long)]
        harness_sha256: String,
        #[arg(long)]
        prompt_digest: String,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long)]
        item_id: String,
        #[arg(long)]
        json: bool,
    },
    /// Validate an autopilot budget & protocol configuration JSON fail-closed
    VerifyBudget {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Emit canonical `surgical-1by1-autopilot-v1` protocol schema JSON
    Schema,
    /// File a change as an EvolutionCandidate and pre-register the runs that will judge it
    Propose {
        /// harness.policy, engine.strategy, router.cascade, model.adapter or research.protocol
        #[arg(long)]
        surface: String,
        /// The candidate promoted on that surface, or `root`
        #[arg(long)]
        parent: String,
        /// The benchmark or suite version that gates the candidate
        #[arg(long)]
        gate_ref: String,
        /// The change as a patch against the parent
        #[arg(long)]
        diff: String,
        /// The changed artifact (binary, adapter, config) the runs measure
        #[arg(long)]
        artifact: String,
        #[arg(long)]
        study: Option<String>,
        /// `<run_id>=<benchmark>`, once per run that will judge the candidate
        #[arg(long)]
        expect: Vec<String>,
        #[arg(long)]
        api: Option<String>,
    },
    /// Judge a candidate's receipts; file the decision; with --qualify, ask the server to qualify it
    Gate {
        #[arg(long)]
        candidate: String,
        #[arg(long)]
        study: String,
        /// The report run of the registered effect: a receipt file or `sha256:<hex>` in the ledger
        #[arg(long)]
        primary: String,
        /// A guard run (another benchmark, or the sealed held-out set), once each
        #[arg(long)]
        guard: Vec<String>,
        /// On a pass, `POST /v1/science/review` with action `qualify`
        #[arg(long)]
        qualify: bool,
        #[arg(long)]
        api: Option<String>,
    },
}

pub fn autopilot_protocol_schema() -> Value {
    let default_policy = DeltaPatchPolicy::default();
    json!({
        "protocol": AUTOPILOT_PROTOCOL_VERSION,
        "runtime": "native-rust",
        "steps": [
            "1_select_single_proven_failing_t_dev_item",
            "2_propose_minimal_edit_and_fail_closed_wsp_gate",
            "3_shadow_apply_and_verify_target_plus_negative_controls",
            "4_commit_or_atomic_sha256_rollback",
            "5_periodic_k5_full_t_dev_watermark_check",
            "6_unreadable_p_reserved_submit_or_withdraw_gate"
        ],
        "budget_invariants": {
            "max_tensors": default_policy.max_tensors,
            "max_rel_frob": default_policy.max_rel_frob,
            "max_calign_leak": default_policy.max_calign_leak,
            "lora_forbidden": default_policy.lora_forbidden,
            "watermark_interval_k": 5
        },
        "cache_key_7tuple": [
            "checkpoint_sha256",
            "engine_commit",
            "runtime_config_sha256",
            "harness_sha256",
            "prompt_digest",
            "seed",
            "item_id"
        ],
        "decontamination": {
            "lexical_ngram": DEFAULT_NGRAM_SIZE,
            "semantic_tfidf_cosine_max": DEFAULT_MAX_TFIDF_COSINE
        },
        "control_plane_endpoints": {
            "expected_runs": "POST /v1/research/expected-runs",
            "gpu_activities": "POST /v1/workflow/namespaces/gpu-jobs/activities (when_idle_only=true)",
            "artifacts": "POST /v1/research/artifacts (base64 immutable -> evidence_refs)"
        }
    })
}

pub async fn run_argv(argv: &[String], _cwd: &Path) -> Result<()> {
    let mut full = Vec::with_capacity(argv.len() + 1);
    full.push("hanzo autopilot".to_string());
    full.extend_from_slice(argv);
    let cli = match AutopilotCli::try_parse_from(full) {
        Ok(cli) => cli,
        Err(err)
            if matches!(
                err.kind(),
                clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion
            ) =>
        {
            print!("{err}");
            return Ok(());
        }
        Err(err) => return Err(err.into()),
    };
    run(cli).await
}

pub async fn run(cli: AutopilotCli) -> Result<()> {
    match cli.command {
        AutopilotSubcommand::Propose { surface, parent, gate_ref, diff, artifact, study, expect, api } => {
            super::propose::run(super::propose::Args { surface, parent, gate_ref, diff, artifact, study, expect, api }).await
        }
        AutopilotSubcommand::Gate { candidate, study, primary, guard, qualify, api } => {
            super::gate::run(super::gate::Args { candidate, study, primary, guards: guard, qualify, api }).await
        }
        AutopilotSubcommand::Decontam {
            dev,
            reserved,
            ngram,
            max_cosine,
            json: as_json,
        } => {
            let dev_docs: Vec<DecontamDocument> = serde_json::from_str(
                &std::fs::read_to_string(&dev)
                    .with_context(|| format!("reading dev split {}", dev.display()))?,
            )?;
            let res_docs: Vec<DecontamDocument> = serde_json::from_str(
                &std::fs::read_to_string(&reserved)
                    .with_context(|| format!("reading reserved split {}", reserved.display()))?,
            )?;
            let report = verify_decontamination(&dev_docs, &res_docs, ngram, max_cosine);
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "clean={} dev={} reserved={} lexical_hits={} semantic_hits={} max_cos={:.4}",
                    report.clean,
                    report.dev_count,
                    report.reserved_count,
                    report.lexical_hits,
                    report.semantic_hits,
                    report.max_observed_cosine
                );
            }
            if !report.clean {
                bail!("decontamination check failed");
            }
            Ok(())
        }
        AutopilotSubcommand::CacheKey {
            checkpoint_sha256,
            engine_commit,
            runtime_config_sha256,
            harness_sha256,
            prompt_digest,
            seed,
            item_id,
            json: as_json,
        } => {
            let key = EvalCacheKey {
                checkpoint_sha256,
                engine_commit,
                runtime_config_sha256,
                harness_sha256,
                prompt_digest,
                seed,
                item_id,
            };
            let digest = key.digest();
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({ "key": key, "digest": digest }))?
                );
            } else {
                println!("{digest}");
            }
            Ok(())
        }
        AutopilotSubcommand::VerifyBudget {
            config,
            json: as_json,
        } => {
            let cfg: AutopilotConfig = serde_json::from_str(
                &std::fs::read_to_string(&config)
                    .with_context(|| format!("reading config {}", config.display()))?,
            )?;
            cfg.validate()?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "valid": true,
                        "protocol": AUTOPILOT_PROTOCOL_VERSION,
                        "run_id": cfg.run_id
                    }))?
                );
            } else {
                println!("valid=true protocol={AUTOPILOT_PROTOCOL_VERSION} run_id={}", cfg.run_id);
            }
            Ok(())
        }
        AutopilotSubcommand::Schema => {
            println!("{}", serde_json::to_string_pretty(&autopilot_protocol_schema())?);
            Ok(())
        }
    }
}
