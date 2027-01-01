//! CLI surface for `gen rsi` (`RecursiveSI v1` runner).

use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use serde_json::{json, Value};

use super::engine::{ensure_live_arms, harness_sha256, EngineExecutor, LIVE_ARMS};
use super::gate::{
    compare_reports, DomainScoreReport, NonRegressionGate, NonRegressionVerdict,
    DEFAULT_MAX_TRACK_LOSS_PP,
};
use crate::embedded::minimal::budget::{self, RunCaps};
use crate::policy::InferencePolicy;
use super::runner::{run_recursive_si, RecursiveSiReport, RsiRunConfig, RsiTask};
use super::spec::{AblationArm, RsiTrack, SandboxIsolationPolicy, RECURSIVE_SI_SPEC_VERSION};
use super::split::{
    build_sealed_fingerprints, partition_items_stratified, validate_report_per_mille, Entry,
    SealedFingerprintManifest, Split, CANONICAL_PRIVATE_REPORT_PER_MILLE,
};

pub const DEFAULT_SPLIT_SEED: u64 = 20270101;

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
    /// Deterministically split an RSI-I JSON task pack or JSONL panel into ~35% public Select,
    /// ~65% private sealed Report, and a one-way contamination fingerprint manifest
    Split {
        /// Input dataset path (JSON array of RsiTask or JSONL panel)
        #[arg(long = "in")]
        input: PathBuf,
        /// Output path for the public Select split (~35%)
        #[arg(long)]
        out_public: PathBuf,
        /// Output path for the private sealed Report split (~65%)
        #[arg(long)]
        out_private: PathBuf,
        /// Output path for the one-way SealedFingerprintManifest JSON (zero plaintext private prompts)
        #[arg(long)]
        out_fingerprints: PathBuf,
        /// Logical index name recorded in the fingerprint manifest (defaults to input file stem)
        #[arg(long)]
        index_name: Option<String>,
        /// Deterministic SHA-256 split seed
        #[arg(long, default_value_t = DEFAULT_SPLIT_SEED)]
        seed: u64,
        /// Share of families assigned to the private sealed Report side, in thousandths (600..=700)
        #[arg(long, default_value_t = CANONICAL_PRIVATE_REPORT_PER_MILLE)]
        report_per_mille: u32,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Compare incumbent vs candidate RSI reports with fail-closed per-domain/per-track non-regression gates
    Compare {
        /// Path to the incumbent report JSON (RecursiveSiReport or DomainScoreReport)
        #[arg(long)]
        incumbent: PathBuf,
        /// Path to the candidate report JSON (RecursiveSiReport or DomainScoreReport)
        #[arg(long)]
        candidate: PathBuf,
        /// Maximum permitted regression on any single track/domain in percentage points (must be finite and >= 0.0)
        #[arg(long, default_value_t = DEFAULT_MAX_TRACK_LOSS_PP, allow_hyphen_values = true)]
        max_domain_loss: f64,
        /// Optional ablation arm filter when comparing full RecursiveSiReport files
        #[arg(long)]
        arm: Option<String>,
        /// Optional output path to write the NonRegressionVerdict JSON
        #[arg(long)]
        out: Option<PathBuf>,
        /// Emit machine-readable JSON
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
        RsiSubcommand::Split {
            input,
            out_public,
            out_private,
            out_fingerprints,
            index_name,
            seed,
            report_per_mille,
            json: as_json,
        } => {
            let manifest = execute_split(
                &input,
                &out_public,
                &out_private,
                &out_fingerprints,
                index_name.as_deref(),
                seed,
                report_per_mille,
            )?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&manifest)?);
            } else {
                println!(
                    "index={} seed={} report_per_mille={} total={} public_select={} private_report={} ({:.2}%) families={}/{}/{} fingerprints={}",
                    manifest.index_name,
                    manifest.split_seed,
                    manifest.report_per_mille,
                    manifest.total_items,
                    manifest.public_select_items,
                    manifest.private_report_items,
                    manifest.private_report_share_pct,
                    manifest.public_select_families,
                    manifest.private_report_families,
                    manifest.total_families,
                    out_fingerprints.display()
                );
                for (stratum, counts) in &manifest.strata {
                    println!(
                        "  stratum={} items={}/{}/{} families={}/{}/{}",
                        stratum,
                        counts.public_select_items,
                        counts.private_report_items,
                        counts.total_items,
                        counts.public_select_families,
                        counts.private_report_families,
                        counts.total_families,
                    );
                }
            }
            Ok(())
        }
        RsiSubcommand::Compare {
            incumbent,
            candidate,
            max_domain_loss,
            arm,
            out,
            json: as_json,
        } => {
            let parsed_arm = arm.as_deref().map(AblationArm::from_str).transpose()?;
            let verdict = execute_compare(
                &incumbent,
                &candidate,
                max_domain_loss,
                parsed_arm,
                out.as_deref(),
            )?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&verdict)?);
            } else {
                let status = if verdict.passed { "PASS" } else { "FAIL" };
                println!(
                    "non_regression_gate={} max_domain_loss_pp={} aggregate_delta_pp={} worst_track={} min_delta_pp={}",
                    status,
                    verdict
                        .max_track_loss_pp
                        .map(|v| format!("{v:.2}"))
                        .unwrap_or_else(|| "invalid".to_string()),
                    verdict
                        .aggregate_delta_pp
                        .map(|v| format!("{v:+.2}"))
                        .unwrap_or_else(|| "n/a".to_string()),
                    verdict.worst_track.as_deref().unwrap_or("n/a"),
                    verdict
                        .min_delta_pp
                        .map(|v| format!("{v:+.2}"))
                        .unwrap_or_else(|| "n/a".to_string()),
                );
                for td in &verdict.track_deltas {
                    println!(
                        "  track={} incumbent={:.2}% candidate={:.2}% delta={:+.2}pp{}",
                        td.track,
                        td.incumbent_pct,
                        td.candidate_pct,
                        td.delta_pp,
                        if td.regressed { " [REGRESSED]" } else { "" }
                    );
                }
                if !verdict.missing_tracks.is_empty() {
                    println!("  missing_tracks={}", verdict.missing_tracks.join(", "));
                }
                if let Some(ref items) = verdict.item_regressions {
                    println!(
                        "  paired_items={} regressed_items={} improved_items={}",
                        items.total_paired_items,
                        items.total_regressed_items,
                        items.total_improved_items
                    );
                }
                if let Some(ref detail) = verdict.refusal_detail {
                    println!(
                        "  refusal={} ({})",
                        verdict.refusal_code.as_deref().unwrap_or("gate_failed"),
                        detail
                    );
                }
            }
            verdict.require_passed()
        }
    }
}

/// Load a comparison report from JSON, accepting either a cryptographically sealed
/// [`RecursiveSiReport`] (verifying its `AntiTamperSeal` and `hanzo-vm` policy) or a
/// lightweight [`DomainScoreReport`].
pub fn load_comparison_report(path: &Path, arm: Option<AblationArm>) -> Result<DomainScoreReport> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading comparison report {}", path.display()))?;
    let val: Value = serde_json::from_str(&raw)
        .with_context(|| format!("parsing JSON report {}", path.display()))?;
    let obj = val
        .as_object()
        .with_context(|| format!("report {} must be a JSON object", path.display()))?;

    // Route ANY RecursiveSI-shaped JSON strictly to RecursiveSiReport so stripping `"seal"`
    // fails closed with a missing-seal error and NEVER falls back to DomainScoreReport.
    let is_rsi_report = obj.contains_key("summaries")
        || obj.contains_key("outcomes")
        || obj.contains_key("seal")
        || obj
            .get("spec_version")
            .and_then(Value::as_str)
            .is_some_and(|s| s == RECURSIVE_SI_SPEC_VERSION);
    if is_rsi_report {
        let rsi_report: RecursiveSiReport = serde_json::from_value(val)
            .with_context(|| format!("parsing RecursiveSiReport {}", path.display()))?;
        DomainScoreReport::from_recursive_si_report(&rsi_report, arm)
            .with_context(|| format!("loading RecursiveSiReport {}", path.display()))
    } else {
        if arm.is_some() {
            bail!(
                "--arm filter is only valid for full RecursiveSiReport inputs, not DomainScoreReport ({})",
                path.display()
            );
        }
        let report: DomainScoreReport = serde_json::from_value(val)
            .with_context(|| format!("parsing DomainScoreReport {}", path.display()))?;
        report
            .validate_schema()
            .with_context(|| format!("validating DomainScoreReport schema {}", path.display()))?;
        Ok(report)
    }
}

/// Compare an incumbent report against a candidate report under a fail-closed per-track
/// non-regression gate and optionally write the [`NonRegressionVerdict`] JSON atomically.
pub fn execute_compare(
    incumbent: &Path,
    candidate: &Path,
    max_domain_loss: f64,
    arm: Option<AblationArm>,
    out: Option<&Path>,
) -> Result<NonRegressionVerdict> {
    let gate = NonRegressionGate::new(max_domain_loss)?;

    if let Some(out_path) = out {
        let resolved_out = resolve_path_for_collision_check(out_path)?;
        let resolved_inc = resolve_path_for_collision_check(incumbent)?;
        let resolved_cand = resolve_path_for_collision_check(candidate)?;
        if resolved_out == resolved_inc {
            bail!(
                "refusing compare: --out resolves to the same path as --incumbent ({})",
                resolved_out.display()
            );
        }
        if resolved_out == resolved_cand {
            bail!(
                "refusing compare: --out resolves to the same path as --candidate ({})",
                resolved_out.display()
            );
        }
    }

    let inc_report = load_comparison_report(incumbent, arm)?;
    let cand_report = load_comparison_report(candidate, arm)?;
    let verdict = compare_reports(&inc_report, &cand_report, gate);

    if let Some(out_path) = out {
        let body = format!("{}\n", serde_json::to_string_pretty(&verdict)?);
        write_files_atomically(&[(out_path, body.as_bytes())])?;
    }

    Ok(verdict)
}

/// Split an input dataset (JSON array of `RsiTask` or JSONL panel) into ~35% public `Select`,
/// ~65% private sealed `Report`, and a one-way [`SealedFingerprintManifest`].
///
/// Fail-closed: validates `report_per_mille` in `600..=700`, checks family-clustered
/// disjointness (`ensure_disjoint`), and finishes all validation before writing any output file.
pub fn execute_split(
    input: &Path,
    out_public: &Path,
    out_private: &Path,
    out_fingerprints: &Path,
    index_name: Option<&str>,
    seed: u64,
    report_per_mille: u32,
) -> Result<SealedFingerprintManifest> {
    validate_report_per_mille(report_per_mille)?;
    ensure_distinct_paths(input, out_public, out_private, out_fingerprints)?;

    let raw = std::fs::read_to_string(input)
        .with_context(|| format!("reading input dataset {}", input.display()))?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("input dataset {} is empty", input.display());
    }

    let resolved_index_name = index_name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| {
            input
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("unnamed-index")
                .to_string()
        });

    let (public_text, private_text, manifest) = if trimmed.starts_with('[') {
        split_json_array(trimmed, &resolved_index_name, seed, report_per_mille)
            .with_context(|| format!("splitting JSON array {}", input.display()))?
    } else {
        split_jsonl(trimmed, &resolved_index_name, seed, report_per_mille)
            .with_context(|| format!("splitting JSONL {}", input.display()))?
    };

    let manifest_text = format!("{}\n", serde_json::to_string_pretty(&manifest)?);

    write_files_atomically(&[
        (out_public, public_text.as_bytes()),
        (out_private, private_text.as_bytes()),
        (out_fingerprints, manifest_text.as_bytes()),
    ])?;

    Ok(manifest)
}

fn resolve_path_for_collision_check(path: &Path) -> Result<PathBuf> {
    resolve_path_depth(path, 0)
}

fn resolve_path_depth(path: &Path, depth: u8) -> Result<PathBuf> {
    if depth > 16 {
        bail!("too many symlink levels while resolving {}", path.display());
    }
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .context("resolving current working directory")?
            .join(path)
    };

    let mut normalized = PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }

    if let Ok(canon) = std::fs::canonicalize(&normalized) {
        return Ok(canon);
    }

    // Handle dangling symlinks directly so a symlink pointing to an uncreated target still collides.
    if let Ok(link_target) = std::fs::read_link(&normalized) {
        let next = if link_target.is_absolute() {
            link_target
        } else {
            normalized
                .parent()
                .unwrap_or_else(|| Path::new("/"))
                .join(link_target)
        };
        return resolve_path_depth(&next, depth + 1);
    }

    let mut tail = Vec::new();
    let mut cur = normalized.as_path();
    while !cur.exists() {
        match cur.file_name() {
            Some(name) => {
                tail.push(name.to_os_string());
                match cur.parent() {
                    Some(parent) => cur = parent,
                    None => break,
                }
            }
            None => break,
        }
    }
    let mut resolved = std::fs::canonicalize(cur).unwrap_or_else(|_| cur.to_path_buf());
    for name in tail.into_iter().rev() {
        resolved.push(name);
    }
    Ok(resolved)
}

fn ensure_distinct_paths(
    input: &Path,
    out_public: &Path,
    out_private: &Path,
    out_fingerprints: &Path,
) -> Result<()> {
    let labeled = [
        ("--in", resolve_path_for_collision_check(input)?),
        ("--out-public", resolve_path_for_collision_check(out_public)?),
        ("--out-private", resolve_path_for_collision_check(out_private)?),
        (
            "--out-fingerprints",
            resolve_path_for_collision_check(out_fingerprints)?,
        ),
    ];
    for i in 0..labeled.len() {
        for j in (i + 1)..labeled.len() {
            if labeled[i].1 == labeled[j].1 {
                bail!(
                    "refusing split: {} and {} resolve to the same path ({})",
                    labeled[i].0,
                    labeled[j].0,
                    labeled[i].1.display()
                );
            }
        }
    }
    Ok(())
}

static TMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

fn stage_sibling_temp_file(target: &Path, bytes: &[u8]) -> Result<PathBuf> {
    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)
        .with_context(|| format!("creating parent directory {}", parent.display()))?;
    let file_name = target
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .with_context(|| format!("output path {} has no file name", target.display()))?;
    let pid = std::process::id();
    let seq = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{file_name}.tmp.{pid}.{seq}"));

    let write_res = (|| -> Result<()> {
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .with_context(|| format!("creating staged temp file {}", tmp_path.display()))?;
        f.write_all(bytes)
            .with_context(|| format!("writing staged temp file {}", tmp_path.display()))?;
        f.sync_all()
            .with_context(|| format!("syncing staged temp file {}", tmp_path.display()))?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(tmp_path)
}

fn write_files_atomically(targets: &[(&Path, &[u8])]) -> Result<()> {
    let mut staged: Vec<(PathBuf, &Path)> = Vec::with_capacity(targets.len());
    for &(target, bytes) in targets {
        match stage_sibling_temp_file(target, bytes) {
            Ok(tmp) => staged.push((tmp, target)),
            Err(err) => {
                for (tmp, _) in &staged {
                    let _ = std::fs::remove_file(tmp);
                }
                return Err(err);
            }
        }
    }

    for i in 0..staged.len() {
        let (ref tmp, target) = staged[i];
        if let Err(err) = std::fs::rename(tmp, target)
            .with_context(|| format!("atomically moving {} -> {}", tmp.display(), target.display()))
        {
            for (remaining_tmp, _) in &staged[i..] {
                let _ = std::fs::remove_file(remaining_tmp);
            }
            return Err(err);
        }
    }
    Ok(())
}

fn split_json_array(
    trimmed: &str,
    index_name: &str,
    seed: u64,
    report_per_mille: u32,
) -> Result<(String, String, SealedFingerprintManifest)> {
    if let Ok(tasks) = serde_json::from_str::<Vec<RsiTask>>(trimmed) {
        let mut part = partition_items_stratified(tasks, seed, report_per_mille, |t| {
            (
                Entry::new(t.item_id.as_str(), t.family.as_str(), &t.prompt),
                Some(t.track.as_str().to_string()),
            )
        })?;
        for t in &mut part.public_select {
            t.split = Split::Select;
            t.sealed = false;
        }
        for t in &mut part.private_report {
            t.split = Split::Report;
            t.sealed = true;
        }
        let public_text = format!("{}\n", serde_json::to_string_pretty(&part.public_select)?);
        let private_text = format!("{}\n", serde_json::to_string_pretty(&part.private_report)?);
        let mut manifest = build_sealed_fingerprints(
            index_name,
            seed,
            report_per_mille,
            &part.select_entries,
            &part.report_entries,
            Some(public_text.as_bytes()),
            Some(private_text.as_bytes()),
        )?;
        manifest.strata = part.strata;
        return Ok((public_text, private_text, manifest));
    }

    let values: Vec<Value> = serde_json::from_str(trimmed)
        .context("parsing JSON array (neither Vec<RsiTask> nor generic JSON object array)")?;
    let records = extract_generic_records(values)?;
    let mut part = partition_items_stratified(
        records,
        seed,
        report_per_mille,
        |(entry, stratum, _)| (entry.clone(), stratum.clone()),
    )?;
    let public_vals: Vec<Value> = part
        .public_select
        .drain(..)
        .map(|(_, _, mut v)| {
            stamp_split_fields(&mut v, Split::Select, false);
            v
        })
        .collect();
    let private_vals: Vec<Value> = part
        .private_report
        .drain(..)
        .map(|(_, _, mut v)| {
            stamp_split_fields(&mut v, Split::Report, true);
            v
        })
        .collect();
    let public_text = format!("{}\n", serde_json::to_string_pretty(&public_vals)?);
    let private_text = format!("{}\n", serde_json::to_string_pretty(&private_vals)?);
    let mut manifest = build_sealed_fingerprints(
        index_name,
        seed,
        report_per_mille,
        &part.select_entries,
        &part.report_entries,
        Some(public_text.as_bytes()),
        Some(private_text.as_bytes()),
    )?;
    manifest.strata = part.strata;
    Ok((public_text, private_text, manifest))
}

fn split_jsonl(
    trimmed: &str,
    index_name: &str,
    seed: u64,
    report_per_mille: u32,
) -> Result<(String, String, SealedFingerprintManifest)> {
    let mut values = Vec::new();
    for (idx, line) in trimmed.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let val: Value = serde_json::from_str(line)
            .with_context(|| format!("parsing JSONL line {}", idx + 1))?;
        values.push(val);
    }
    let records = extract_generic_records(values)?;
    let mut part = partition_items_stratified(
        records,
        seed,
        report_per_mille,
        |(entry, stratum, _)| (entry.clone(), stratum.clone()),
    )?;

    let mut public_text = String::new();
    for (_, _, mut v) in part.public_select.drain(..) {
        stamp_split_fields(&mut v, Split::Select, false);
        public_text.push_str(&serde_json::to_string(&v)?);
        public_text.push('\n');
    }

    let mut private_text = String::new();
    for (_, _, mut v) in part.private_report.drain(..) {
        stamp_split_fields(&mut v, Split::Report, true);
        private_text.push_str(&serde_json::to_string(&v)?);
        private_text.push('\n');
    }

    let mut manifest = build_sealed_fingerprints(
        index_name,
        seed,
        report_per_mille,
        &part.select_entries,
        &part.report_entries,
        Some(public_text.as_bytes()),
        Some(private_text.as_bytes()),
    )?;
    manifest.strata = part.strata;
    Ok((public_text, private_text, manifest))
}

fn extract_generic_records(values: Vec<Value>) -> Result<Vec<(Entry, Option<String>, Value)>> {
    let mut out = Vec::with_capacity(values.len());
    for (idx, val) in values.into_iter().enumerate() {
        let obj = val
            .as_object()
            .with_context(|| format!("record {}: expected JSON object", idx + 1))?;
        let item_id = extract_optional_nonempty_string(obj, &["item_id", "id"], idx + 1)?
            .with_context(|| {
                format!(
                    "record {}: missing non-empty string field (expected one of: item_id, id)",
                    idx + 1
                )
            })?;
        let family_id = extract_optional_nonempty_string(
            obj,
            &["sei_family_id", "family_id", "family"],
            idx + 1,
        )?
        .unwrap_or_default();
        let stratum = extract_optional_nonempty_string(
            obj,
            &["sei_domain", "domain", "track", "category"],
            idx + 1,
        )?;
        let prompt = extract_prompt_text(obj, idx + 1)?;
        let entry = Entry::new(item_id, family_id, &prompt);
        out.push((entry, stratum, val));
    }
    Ok(out)
}

fn extract_prompt_text(obj: &serde_json::Map<String, Value>, record_num: usize) -> Result<String> {
    for &key in &["prompt", "question", "problem"] {
        if let Some(val) = obj.get(key) {
            if let Some(s) = val.as_str() {
                if !s.trim().is_empty() {
                    return Ok(s.to_string());
                }
            } else if !val.is_null() {
                bail!("record {record_num}: field `{key}` must be a string");
            }
        }
    }
    if let Some(msgs) = obj.get("messages").and_then(Value::as_array) {
        let mut user_parts = Vec::new();
        for msg in msgs {
            let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
            if !role.eq_ignore_ascii_case("user") {
                continue;
            }
            if let Some(s) = msg.get("content").and_then(Value::as_str) {
                if !s.trim().is_empty() {
                    user_parts.push(s.trim().to_string());
                }
            } else if let Some(arr) = msg.get("content").and_then(Value::as_array) {
                for part in arr {
                    if let Some(t) = part
                        .get("text")
                        .and_then(Value::as_str)
                        .or_else(|| part.as_str())
                    {
                        if !t.trim().is_empty() {
                            user_parts.push(t.trim().to_string());
                        }
                    }
                }
            }
        }
        if !user_parts.is_empty() {
            return Ok(user_parts.join("\n"));
        }
    }
    bail!(
        "record {record_num}: missing non-empty prompt (expected prompt, question, problem, or messages[].user content)"
    )
}

fn extract_optional_nonempty_string(
    obj: &serde_json::Map<String, Value>,
    keys: &[&str],
    record_num: usize,
) -> Result<Option<String>> {
    for &key in keys {
        if let Some(val) = obj.get(key) {
            if let Some(s) = val.as_str() {
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    return Ok(Some(trimmed.to_string()));
                }
            } else if !val.is_null() {
                bail!("record {record_num}: field `{key}` must be a string");
            }
        }
    }
    Ok(None)
}

fn stamp_split_fields(val: &mut Value, split: Split, sealed: bool) {
    if let Some(obj) = val.as_object_mut() {
        obj.insert("split".to_string(), json!(split.as_str()));
        obj.insert("sealed".to_string(), json!(sealed));
    }
}
