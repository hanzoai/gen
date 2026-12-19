//! CLI surface for `gen rsi` (`RecursiveSI v1` runner).

use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use serde_json::{json, Value};

use super::runner::{
    run_recursive_si, smoke_tasks_for_tracks, DryRunExecutor, RecursiveSiReport, RsiRunConfig,
    RsiTask,
};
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
pub enum RsiSubcommand {
    /// Print the canonical 6-track x 6-arm RecursiveSI v1 specification matrix
    Matrix {
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Execute a RecursiveSI v1 evaluation run (enforces native hanzo-vm isolation fail-closed)
    Run {
        #[arg(long, default_value = "rsi-run-1")]
        run_id: String,
        #[arg(long, default_value = "model-agnostic")]
        model: String,
        #[arg(long, default_value = "hanzo-vm")]
        sandbox: String,
        /// Optional comma-separated subset of tracks (defaults to all 6)
        #[arg(long)]
        tracks: Option<String>,
        /// Optional comma-separated subset of ablation arms (defaults to all 6)
        #[arg(long)]
        arms: Option<String>,
        /// Optional tasks JSON file (`Vec<RsiTask>`); uses offline smoke tasks if omitted
        #[arg(long)]
        tasks: Option<PathBuf>,
        /// Optional output path to write the sealed RecursiveSiReport JSON
        #[arg(long)]
        out: Option<PathBuf>,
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
    full.push("gen rsi".to_string());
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
    run(cli)
}

pub fn run(cli: RsiCli) -> Result<()> {
    match cli.command {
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
            model,
            sandbox,
            tracks,
            arms,
            tasks,
            out,
            json: as_json,
        } => {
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
                None => AblationArm::ALL.to_vec(),
            };
            let sandbox_policy = SandboxIsolationPolicy {
                runtime: sandbox,
                ..SandboxIsolationPolicy::default()
            };
            // Fail-closed immediately before loading tasks.
            sandbox_policy.validate()?;

            let cfg = RsiRunConfig {
                run_id,
                model_id: model,
                checkpoint_sha256: "checkpoint-unset".into(),
                harness_sha256: format!("hanzo-gen-{}", env!("CARGO_PKG_VERSION")),
                tracks: parsed_tracks.clone(),
                arms: parsed_arms,
                sandbox: sandbox_policy,
            };

            let task_list: Vec<RsiTask> = match tasks {
                Some(path) => serde_json::from_str(
                    &std::fs::read_to_string(&path)
                        .with_context(|| format!("reading tasks {}", path.display()))?,
                )?,
                None => smoke_tasks_for_tracks(&parsed_tracks),
            };

            let report = run_recursive_si(&cfg, &task_list, &DryRunExecutor)?;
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
