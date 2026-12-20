//! CLI surface for `gen rsi` (`RecursiveSI v1` runner).

use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use serde_json::{json, Value};

use super::engine::{ensure_live_arms, harness_sha256, EngineExecutor, LIVE_ARMS};
use crate::embedded::minimal::budget::{self, RunCaps};
use crate::policy::InferencePolicy;
use super::runner::{run_recursive_si, RecursiveSiReport, RsiRunConfig, RsiTask};
use super::spec::{AblationArm, RsiTrack, SandboxIsolationPolicy, RECURSIVE_SI_SPEC_VERSION};

#[derive(Parser, Debug)]
#[command(
    name = "rsi",
    about = "Native Rust RecursiveSI v1 runner (6 tracks x 6 ablation arms, hanzo-vm isolation, McNemar/Wilson/attribution/anti-tamper seal)"
)]
pub struct RsiCli {
    #[command(subcommand)]
    pub command: RsiSubcommand,
}

#[derive(Subcommand, Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum RsiSubcommand {
    /// Run a baseline and candidate checkpoints across a shared set of dimensions.
    Orchestrate {
        /// JSON plan with targets, tasks, engines and equal per-checkpoint limits.
        #[arg(long)]
        plan: PathBuf,
        /// Write a new private JSON archive. Existing files are never replaced.
        #[arg(long)]
        out: PathBuf,
        /// Also write a private SVG of the held-out scores and targets.
        #[arg(long)]
        radar: Option<PathBuf>,
        #[arg(long, env = "HANZO_ENGINE_TOKEN", hide_env_values = true)]
        token: Option<String>,
    },
    /// Print the canonical 6-track x 6-arm RecursiveSI v1 specification matrix
    Matrix {
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Execute a RecursiveSI v1 run: every task goes through the turn loop against a
    /// local engine whose checkpoint is verified first (hanzo-vm isolation, fail-closed)
    Run {
        #[arg(long, default_value = "rsi-run-1")]
        run_id: String,
        /// The engine's own URL (its /v1/learning/identity is probed); never a gateway alias
        #[arg(long)]
        engine_url: String,
        /// The base-model SHA-256 the run is pinned to; the run refuses unless the engine serves it
        #[arg(long)]
        checkpoint_sha256: String,
        /// A model loaded on the engine; defaults to the one it serves
        #[arg(long)]
        model: Option<String>,
        #[arg(long, env = "HANZO_ENGINE_TOKEN", hide_env_values = true)]
        token: Option<String>,
        #[arg(long, default_value = "hanzo-vm")]
        sandbox: String,
        /// Optional comma-separated subset of tracks (defaults to all 6)
        #[arg(long)]
        tracks: Option<String>,
        /// Comma-separated ablation arms (defaults to the arms this build can run: frozen_baseline, harness_evolution)
        #[arg(long)]
        arms: Option<String>,
        /// Tasks JSON file (`Vec<RsiTask>`: item_id, track, family, prompt, verifier_cmd, split)
        #[arg(long)]
        tasks: PathBuf,
        /// Optional output path to write the sealed RecursiveSiReport JSON
        #[arg(long)]
        out: Option<PathBuf>,
        /// Stop the run once it has spent this many dollars (unset: no limit); a call with no price counts by tokens
        #[arg(long)]
        run_max_cost_usd: Option<f64>,
        /// Stop the run once the model calls have used this many tokens (unset: no limit)
        #[arg(long)]
        run_max_tokens: Option<u64>,
        /// Stop the run after this many seconds (unset: no limit)
        #[arg(long)]
        run_max_wall_secs: Option<u64>,
        /// Most model rounds one task may take (unset: no limit)
        #[arg(long)]
        max_steps: Option<u32>,
        #[command(flatten)]
        inference_policy: InferencePolicy,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Verify the cryptographic AntiTamperSeal and sandbox policy of a saved RecursiveSI v1 report
    VerifySeal {
        #[arg(long)]
        report: PathBuf,
        #[arg(long)]
        json: bool,
    },
}

pub fn matrix_schema() -> Value {
    let tracks: Vec<Value> = RsiTrack::ALL
        .iter()
        .map(|t| json!({ "id": t.as_str(), "description": t.description() }))
        .collect();
    let arms: Vec<Value> = AblationArm::ALL
        .iter()
        .map(|a| {
            json!({
                "id": a.as_str(),
                "modifies_weights": a.modifies_weights(),
                "modifies_system_harness": a.modifies_system_harness()
            })
        })
        .collect();
    json!({
        "spec_version": RECURSIVE_SI_SPEC_VERSION,
        "runtime": "native-rust",
        "sandbox_required": "hanzo-vm",
        "sandbox_rejected": ["docker", "runc", "orbstack", "colima", "podman", "containerd"],
        "tracks": tracks,
        "arms": arms,
        "metrics": ["paired_mcnemar_exact_p", "wilson_ci_95", "usd_per_pp", "kwh_per_pp", "weight_vs_system_attribution", "anti_tamper_seal_sha256"]
    })
}

pub async fn run_argv(argv: &[String], _cwd: &Path) -> Result<()> {
    let mut full = Vec::with_capacity(argv.len() + 1);
    full.push("hanzo rsi".to_string());
    full.extend_from_slice(argv);
    let cli = match RsiCli::try_parse_from(full) {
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

pub async fn run(cli: RsiCli) -> Result<()> {
    match cli.command {
        RsiSubcommand::Orchestrate { plan, out, radar, token } => {
            let input = std::fs::read(&plan).with_context(|| format!("reading {}", plan.display()))?;
            let plan = serde_json::from_slice(&input)?;
            super::orchestrator::run(plan, token, &out, radar.as_deref()).await
        }
        RsiSubcommand::Matrix { json: as_json } => {
            let schema = matrix_schema();
            if as_json {
                println!("{}", serde_json::to_string_pretty(&schema)?);
            } else {
                println!("{RECURSIVE_SI_SPEC_VERSION} (native Rust, hanzo-vm isolation)");
                println!(
                    "Tracks ({}): {}",
                    RsiTrack::ALL.len(),
                    RsiTrack::ALL
                        .iter()
                        .map(RsiTrack::as_str)
                        .collect::<Vec<_>>()
                        .join(", ")
                );
                println!(
                    "Arms   ({}): {}",
                    AblationArm::ALL.len(),
                    AblationArm::ALL
                        .iter()
                        .map(AblationArm::as_str)
                        .collect::<Vec<_>>()
                        .join(", ")
                );
            }
            Ok(())
        }
        RsiSubcommand::Run {
            run_id,
            engine_url,
            checkpoint_sha256,
            model,
            token,
            sandbox,
            tracks,
            arms,
            tasks,
            out,
            run_max_cost_usd,
            run_max_tokens,
            run_max_wall_secs,
            max_steps,
            inference_policy,
            json: as_json,
        } => {
            let inference_policy = inference_policy.normalized()?;
            let max_steps = max_steps.map(|n| budget::steps(n, "--max-steps")).transpose()?;
            let mut caps = RunCaps::default();
            if let Some(usd) = run_max_cost_usd {
                caps.max_cost_usd = Some(budget::usd(usd, "--run-max-cost-usd")?);
            }
            if let Some(tokens) = run_max_tokens {
                caps.max_tokens = Some(budget::tokens(tokens, "--run-max-tokens")?);
            }
            if let Some(secs) = run_max_wall_secs {
                caps.max_wall_secs = Some(budget::seconds(secs, "--run-max-wall-secs")?);
            }
            let parsed_tracks = match tracks {
                Some(raw) => raw
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                    .map(RsiTrack::from_str)
                    .collect::<Result<Vec<_>>>()?,
                None => RsiTrack::ALL.to_vec(),
            };
            let parsed_arms = match arms {
                Some(raw) => raw
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                    .map(AblationArm::from_str)
                    .collect::<Result<Vec<_>>>()?,
                None => LIVE_ARMS.to_vec(),
            };
            ensure_live_arms(&parsed_arms)?;
            let sandbox_policy = SandboxIsolationPolicy {
                runtime: sandbox,
                ..SandboxIsolationPolicy::default()
            };
            // Fail-closed immediately before loading tasks.
            sandbox_policy.validate()?;

            let task_list: Vec<RsiTask> = serde_json::from_str(
                &std::fs::read_to_string(&tasks)
                    .with_context(|| format!("reading tasks {}", tasks.display()))?,
            )
            .with_context(|| format!("parsing tasks {}", tasks.display()))?;
            let executor =
                EngineExecutor::connect(&engine_url, &checkpoint_sha256, model.as_deref(), token).await?;

            let cfg = RsiRunConfig {
                run_id,
                model_id: executor.engine().model_id.clone(),
                checkpoint_sha256: executor.engine().base_model_sha256.clone(),
                harness_sha256: harness_sha256()?,
                tracks: parsed_tracks.clone(),
                arms: parsed_arms,
                sandbox: sandbox_policy,
                max_steps,
                caps,
                inference_policy,
            };

            let report = tokio::task::block_in_place(|| run_recursive_si(&cfg, &task_list, &executor))?;
            // The engine must still be the pinned one now; if not, nothing the run measured is written.
            executor.finish().await?;
            if let Some(out_path) = out {
                std::fs::write(&out_path, serde_json::to_string_pretty(&report)?)?;
            }
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "{} run={} model={} sandbox={} summaries={} seal={}",
                    report.spec_version,
                    report.run_id,
                    report.model_id,
                    report.sandbox.runtime,
                    report.summaries.len(),
                    &report.seal.seal_sha256[..16]
                );
            }
            Ok(())
        }
        RsiSubcommand::VerifySeal {
            report,
            json: as_json,
        } => {
            let raw = std::fs::read_to_string(&report)
                .with_context(|| format!("reading report {}", report.display()))?;
            let parsed: RecursiveSiReport = serde_json::from_str(&raw)?;
            parsed.verify_seal()?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "verified": true,
                        "run_id": parsed.run_id,
                        "sandbox": parsed.sandbox.runtime,
                        "seal_sha256": parsed.seal.seal_sha256
                    }))?
                );
            } else {
                println!(
                    "verified=true run={} sandbox={} seal={}",
                    parsed.run_id, parsed.sandbox.runtime, parsed.seal.seal_sha256
                );
            }
            Ok(())
        }
    }
}
