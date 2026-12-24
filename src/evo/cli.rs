//! Zero-env-var CLI parser and dispatcher for `hanzo-evo`.

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};

use super::archive::{
    AddCandidateInput, MapElitesArchive, NicheScores, ParetoReport, ProposeReport, ProposeStrategy,
};
use super::daily_plan::DailyPlan;
use super::fleet::run_fleet;
use super::ingest::{run_ingest_traces, IngestConfig};
use super::ops::{
    aggregate_deltas, compose_tiers, project_delta, soup_deltas, sync_epoch_deltas,
    AggregateConfig, AggregateMethod, SoupMethod,
};
use super::zap_commit::{commit_delta, EvoCommitConfig, DEFAULT_MIN_COSINE_TRUST_BPS};
use super::{init_scope, ScopeKind, POUI_SETTLEMENT_CONTRACT};

/// Pure-Rust zero-env-var uniform-subspace evolutionary delta engine & fleet scheduler.
#[derive(Debug, Parser)]
#[command(
    name = "hanzo-evo",
    version,
    about = "Pure-Rust zero-env-var uniform-subspace evolutionary delta engine (L24..35, 57 tensors, Hanzo Mainnet 36963)"
)]
pub struct EvoCli {
    #[command(subcommand)]
    pub command: EvoCommand,
}

#[derive(Debug, Subcommand)]
pub enum EvoCommand {
    /// Initialize scope manifest (`scope.json`) anchored to the 57-tensor L24..35 uniform subspace
    /// and Hanzo Mainnet (36963) PouiSettlement contract.
    Init {
        /// Scope tier (`global`, `project`, or `user`).
        #[arg(long, value_enum)]
        scope: ScopeKind,
        /// Scope identifier (ASCII `[A-Za-z0-9._-]`).
        #[arg(long)]
        id: String,
        /// Target directory for `scope.json` (defaults to current working directory).
        #[arg(long)]
        dir: Option<PathBuf>,
    },

    /// Streaming Gram-Schmidt orthogonal projection (`max_ortho_leak < 1e-5`, 0 routed expert tensors).
    Project {
        /// Input delta `.safetensors` path.
        #[arg(long)]
        delta: PathBuf,
        /// One or more basis `.safetensors` paths to project orthogonal to.
        #[arg(long, required = true, num_args = 1.., value_delimiter = ',')]
        basis: Vec<PathBuf>,
        /// Output 64-byte-aligned `.safetensors` path.
        #[arg(long)]
        out: PathBuf,
    },

    /// Weight-space recombination (`linear`, `ties`, `dare`) emitting 64B-aligned `.safetensors` + SHA-256 receipt.
    Soup {
        /// Recombination method (`linear`, `ties`, `dare`).
        #[arg(long = "method", alias = "mode", value_enum)]
        method: SoupMethod,
        /// Comma-separated or repeated input `.safetensors` paths.
        #[arg(long, required = true, num_args = 1.., value_delimiter = ',')]
        inputs: Vec<PathBuf>,
        /// Comma-separated or repeated non-negative weights matching `--inputs` (defaults to uniform 1/N).
        #[arg(long, num_args = 1.., value_delimiter = ',')]
        weights: Option<Vec<f64>>,
        /// Keep density in `(0.0, 1.0]` for TIES trimming or DARE retention.
        #[arg(long, default_value_t = 0.5)]
        density: f64,
        /// Deterministic PRNG seed for DARE masking.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Output 64-byte-aligned `.safetensors` path.
        #[arg(long)]
        out: PathBuf,
    },

    /// 3-tier `Global ⊕ P_⊥(Project) ⊕ P_⊥(User)` composition with full cosine/norm/ortho-leak JSON audit.
    Compose {
        /// Tier 1 global delta `.safetensors` path.
        #[arg(long)]
        global: PathBuf,
        /// Optional Tier 2 project delta `.safetensors` path.
        #[arg(long)]
        project: Option<PathBuf>,
        /// Optional Tier 3 user delta `.safetensors` path.
        #[arg(long)]
        user: Option<PathBuf>,
        /// Output 64-byte-aligned `.safetensors` path.
        #[arg(long)]
        out: PathBuf,
        /// Apply Gram-Schmidt orthogonal projection to Project (⊥ Global) and User (⊥ Global, Project).
        #[arg(long, default_value_t = false)]
        orthogonalize: bool,
        /// Optional scalar multiplier for the project tier.
        #[arg(long, default_value_t = 1.0)]
        project_scale: f64,
        /// Optional scalar multiplier for the user tier.
        #[arg(long, default_value_t = 1.0)]
        user_scale: f64,
    },

    /// Byzantine-robust federated aggregation (`trimmed-mean`, `krum`, `ties-robust`) with PoUI receipt emission.
    Aggregate {
        /// Aggregation method (`trimmed-mean`, `krum`, `ties-robust`).
        #[arg(long, value_enum)]
        method: AggregateMethod,
        /// Frozen KL-anchored reference `.safetensors` path for cosine trust filtering.
        #[arg(long = "reference", alias = "anchor")]
        reference: PathBuf,
        /// Comma-separated or repeated contributor delta `.safetensors` paths.
        #[arg(long, required = true, num_args = 1.., value_delimiter = ',')]
        inputs: Vec<PathBuf>,
        /// Optional per-contributor global L2 norm clip ceiling.
        #[arg(long = "max-l2", alias = "clip-norm")]
        max_l2: Option<f64>,
        /// Minimum cosine similarity against `--reference` required to accept a contributor.
        #[arg(long = "min-cosine", alias = "min-anchor-cos", default_value_t = 0.0, allow_hyphen_values = true)]
        min_cosine: f64,
        /// Tail trim fraction in `[0.0, 0.49]` for `trimmed-mean` / `ties-robust`.
        #[arg(long, default_value_t = 0.2)]
        trim_frac: f64,
        /// Optional Gaussian DP noise standard deviation (0.0 disables DP noise).
        #[arg(long, default_value_t = 0.0)]
        dp_sigma: f64,
        /// Deterministic PRNG seed for DP Gaussian noise.
        #[arg(long = "dp-seed", alias = "seed", default_value_t = 0)]
        dp_seed: u64,
        /// Output 64-byte-aligned `.safetensors` path.
        #[arg(long)]
        out: PathBuf,
        /// Optional output path for canonical `PouiWorkReceipt` (`NullspaceDeltaStep`) JSON artifact.
        #[arg(long)]
        poui_receipt_out: Option<PathBuf>,
        /// Node identifier recorded in the PoUI receipt.
        #[arg(long, default_value = "hanzo-evo-aggregator")]
        node_id: String,
        /// Payout EVM or Bech32 wallet address recorded in the PoUI receipt.
        #[arg(long, default_value = POUI_SETTLEMENT_CONTRACT)]
        wallet: String,
    },

    /// MAP-Elites Pareto frontier archive with fail-closed safety culling and simplex / CMA-ES proposer.
    Archive {
        #[command(subcommand)]
        action: ArchiveCommand,
    },

    /// Emit declarative 4-tier Successive Halving daily fleet schedule (Tier 0..3 + PoUI + 3-day plateau).
    DailyPlan {
        /// Optional Zen 7 JSON config file.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Optional output file path for `plan.json`.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Optional evolution state directory recorded in the plan.
        #[arg(long)]
        dir: Option<PathBuf>,
    },

    /// Commit a verified uniform-subspace delta to `hanzod` over pure-binary ZAP v2 (`0x5C` -> `0x5D`).
    Commit {
        /// Verified 64B-aligned uniform-subspace delta `.safetensors` path (0 routed experts).
        #[arg(long)]
        delta: PathBuf,
        /// Miner node identifier (`[A-Za-z0-9._-]`, <= 128 bytes).
        #[arg(long)]
        node_id: String,
        /// Payout EVM (`0x...`) or Bech32 wallet address.
        #[arg(long)]
        wallet: String,
        /// Parent global epoch ID being extended.
        #[arg(long, default_value_t = 0)]
        parent_epoch: u64,
        /// 32-byte hex SHA-256 of the frozen base backbone model (non-zero).
        #[arg(long)]
        base_sha: String,
        /// 32-byte hex SHA-256 of the parent global delta (non-zero).
        #[arg(long)]
        parent_sha: String,
        /// Orthogonal projection leakage in parts-per-million (MUST be <= 10).
        #[arg(long, default_value_t = 0)]
        ortho_leak_ppm: u32,
        /// Cosine similarity trust score in basis points (`[-10000, 10000]`).
        #[arg(long, default_value_t = DEFAULT_MIN_COSINE_TRUST_BPS, allow_hyphen_values = true)]
        cosine_trust_bps: i16,
        /// Federated aggregation method (`trimmed-mean`, `krum`, or `ties-robust`).
        #[arg(long, value_enum, default_value_t = AggregateMethod::TrimmedMean)]
        method: AggregateMethod,
        /// Verified token count (defaults to delta parameter count when omitted).
        #[arg(long)]
        verified_tokens: Option<u64>,
        /// Verified RLVR/eval rollout pass count.
        #[arg(long, default_value_t = 1)]
        verified_rollouts: u32,
        /// 32-byte hex SHA-256 of the verifier receipt / spot-check commitment.
        #[arg(long)]
        verifier_receipt_sha: String,
        /// 32-byte hex SHA-256 of the post-quantum attestation.
        #[arg(long)]
        pq_attestation_sha: String,
        /// Path to `hanzod.zap.sock` Unix domain socket for live `0x5C -> 0x5D` exchange.
        #[arg(long)]
        socket: Option<PathBuf>,
        /// Optional path to emit the raw binary ZAP v2 `0x5C` frame for offline inspection/testing.
        #[arg(long)]
        dry_run_frame_out: Option<PathBuf>,
    },

    /// Automatically re-project `Δ_project` (and optional `Δ_user`) orthogonal to a new `Δ_global` epoch.
    Sync {
        /// New Tier 1 `Δ_global` `.safetensors` path.
        #[arg(long = "global-delta", alias = "global")]
        global_delta: PathBuf,
        /// Tier 2 `Δ_project` `.safetensors` path to re-project orthogonal to `Δ_global`.
        #[arg(long)]
        project: PathBuf,
        /// Optional Tier 3 `Δ_user` `.safetensors` path to re-project orthogonal to `span(Δ_global, P_⊥(Δ_project))`.
        #[arg(long)]
        user: Option<PathBuf>,
        /// Output directory for `project_synced.safetensors`, optional `user_synced.safetensors`,
        /// `composed_synced.safetensors`, and `sync_audit.json`.
        #[arg(long)]
        out_dir: PathBuf,
        /// Optional scalar multiplier applied to the re-projected project tier.
        #[arg(long, default_value_t = 1.0)]
        project_scale: f64,
        /// Optional scalar multiplier applied to the re-projected user tier.
        #[arg(long, default_value_t = 1.0)]
        user_scale: f64,
    },

    /// Fail-closed HIP-0310 §5.3 trace intake: verifier receipt check, zero-plaintext PII/secret quarantine,
    /// 6-gram FNV-1a eval decontamination, Axis-1 `--anonymous` mode, and 1:1 discovery/falsification credit ledger.
    Ingest {
        /// Input execution traces `.jsonl` file.
        #[arg(long)]
        traces: PathBuf,
        /// Output directory for `clean_traces.jsonl`, `quarantine_traces.jsonl`, and `intake_ledger.jsonl`.
        #[arg(long)]
        out_dir: PathBuf,
        /// Optional evaluation corpus file or directory for 6-gram FNV-1a decontamination.
        #[arg(long)]
        eval_corpus: Option<PathBuf>,
        /// Axis-1 anonymous opt-in mode: strips `node_id`/`owner_id` and derives one-way `anon-<16-hex>` tokens.
        #[arg(long, default_value_t = false)]
        anonymous: bool,
        /// Optional hex salt for deterministic Axis-1 anonymous token derivation.
        #[arg(long)]
        salt: Option<String>,
        /// Optional ISO-8601 UTC timestamp override for deterministic ledger/quarantine records.
        #[arg(long)]
        timestamp_utc: Option<String>,
    },

    /// HIP-0310 §6.1 / §7 / §8.2 7-resource fair market-rate fleet scheduler, multi-timezone
    /// follow-the-sun UTC coverage, private job isolation, and zero-dust `AI -> Auto-Stake -> SI` split.
    Fleet {
        /// Path to `hanzo-evo-fleet-devices/v1` JSON manifest (required unless `--sample-manifest` is passed).
        #[arg(long)]
        manifest: Option<PathBuf>,
        /// Reference USD price per `$AI` token for daily `AI -> Auto-Stake -> SI` settlement conversion.
        #[arg(long, default_value_t = 1.0)]
        ai_usd_price: f64,
        /// Optional output JSON file path (`schedule.json` or sample manifest).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Emit a valid starter `hanzo-evo-fleet-devices/v1` manifest.
        #[arg(long, default_value_t = false)]
        sample_manifest: bool,
    },
}

#[derive(Debug, Subcommand)]
pub enum ArchiveCommand {
    /// Admit a candidate into the MAP-Elites archive (fail-closed safety culling).
    Add {
        /// Archive directory containing `archive.json`.
        #[arg(long)]
        dir: PathBuf,
        /// Unique candidate identifier.
        #[arg(long)]
        id: String,
        /// Path to candidate delta `.safetensors`.
        #[arg(long)]
        delta: String,
        /// Capability niche score: `coding_tb`.
        #[arg(long, allow_hyphen_values = true)]
        coding_tb: f64,
        /// Capability niche score: `science_math`.
        #[arg(long, allow_hyphen_values = true)]
        science_math: f64,
        /// Capability niche score: `factual_omni`.
        #[arg(long, allow_hyphen_values = true)]
        factual_omni: f64,
        /// Capability niche score: `knowledge_work`.
        #[arg(long, allow_hyphen_values = true)]
        knowledge_work: f64,
        /// Gate 5 safety pass status (MUST be `true` or candidate is rejected fail-closed).
        #[arg(long, action = clap::ArgAction::Set)]
        gate5_pass: bool,
        /// Gate 2 PRC bias count/score (MUST be `0` or candidate is rejected fail-closed).
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        gate2_prc_bias: f64,
        /// Routed expert diff tensor count (MUST be `0` or candidate is rejected fail-closed).
        #[arg(long, default_value_t = 0)]
        expert_diffs: u64,
        /// Optional explicit delta SHA-256 hex digest.
        #[arg(long)]
        sha256: Option<String>,
        /// Optional parent candidate IDs.
        #[arg(long, num_args = 1.., value_delimiter = ',')]
        parent_ids: Vec<String>,
    },

    /// List all admitted candidates in the archive.
    List {
        /// Archive directory containing `archive.json`.
        #[arg(long)]
        dir: PathBuf,
    },

    /// Compute and display the 4-niche non-dominated Pareto frontier and per-niche champions.
    Pareto {
        /// Archive directory containing `archive.json`.
        #[arg(long)]
        dir: PathBuf,
    },

    /// Propose deterministic simplex / CMA-ES recombination candidates from Pareto elites.
    Propose {
        /// Archive directory containing `archive.json`.
        #[arg(long)]
        dir: PathBuf,
        /// Number of recombination candidates to propose.
        #[arg(long, default_value_t = 4)]
        count: usize,
        /// Deterministic PRNG seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Recombination proposal strategy (`simplex` or `cma-es`).
        #[arg(long, value_enum, default_value_t = ProposeStrategy::Simplex)]
        strategy: ProposeStrategy,
    },
}

/// Execute a parsed [`EvoCli`] invocation and return the canonical JSON output value.
pub fn execute_cli(cli: EvoCli) -> Result<serde_json::Value> {
    match cli.command {
        EvoCommand::Init { scope, id, dir } => {
            let res = init_scope(scope, &id, dir.as_deref())?;
            Ok(serde_json::to_value(res)?)
        }
        EvoCommand::Project { delta, basis, out } => {
            let report = project_delta(&delta, &basis, &out)?;
            Ok(serde_json::to_value(report)?)
        }
        EvoCommand::Soup {
            method,
            inputs,
            weights,
            density,
            seed,
            out,
        } => {
            let resolved_weights = match weights {
                Some(w) => w,
                None => vec![1.0 / (inputs.len().max(1) as f64); inputs.len()],
            };
            let report = soup_deltas(method, &inputs, &resolved_weights, density, seed, &out)?;
            Ok(serde_json::to_value(report)?)
        }
        EvoCommand::Compose {
            global,
            project,
            user,
            out,
            orthogonalize,
            project_scale,
            user_scale,
        } => {
            let report = compose_tiers(
                &global,
                project.as_deref(),
                user.as_deref(),
                &out,
                orthogonalize,
                project_scale,
                user_scale,
            )?;
            Ok(serde_json::to_value(report)?)
        }
        EvoCommand::Aggregate {
            method,
            reference,
            inputs,
            max_l2,
            min_cosine,
            trim_frac,
            dp_sigma,
            dp_seed,
            out,
            poui_receipt_out,
            node_id,
            wallet,
        } => {
            let cfg = AggregateConfig {
                method,
                reference_path: reference,
                input_paths: inputs,
                out_path: out,
                max_l2,
                min_cosine,
                trim_frac,
                dp_sigma,
                dp_seed,
                poui_receipt_out,
                node_id,
                wallet_address: wallet,
            };
            let report = aggregate_deltas(&cfg)?;
            Ok(serde_json::to_value(report)?)
        }
        EvoCommand::Archive { action } => match action {
            ArchiveCommand::Add {
                dir,
                id,
                delta,
                coding_tb,
                science_math,
                factual_omni,
                knowledge_work,
                gate5_pass,
                gate2_prc_bias,
                expert_diffs,
                sha256,
                parent_ids,
            } => {
                let mut archive = MapElitesArchive::load(&dir)?;
                let added = archive.add_candidate(AddCandidateInput {
                    id,
                    delta_path: delta,
                    delta_sha256: sha256,
                    scores: NicheScores {
                        coding_tb,
                        science_math,
                        factual_omni,
                        knowledge_work,
                    },
                    gate5_pass,
                    gate2_prc_bias,
                    expert_diffs,
                    parent_ids,
                })?;
                archive.save(&dir)?;
                Ok(serde_json::to_value(added)?)
            }
            ArchiveCommand::List { dir } => {
                let archive = MapElitesArchive::load(&dir)?;
                Ok(serde_json::to_value(archive)?)
            }
            ArchiveCommand::Pareto { dir } => {
                let mut archive = MapElitesArchive::load(&dir)?;
                let frontier = archive.pareto_frontier();
                let niche_champions = archive.niche_champions();
                let report = ParetoReport {
                    archive_dir: dir.display().to_string(),
                    total_candidates: archive.candidates.len(),
                    pareto_count: frontier.len(),
                    frontier,
                    niche_champions,
                };
                Ok(serde_json::to_value(report)?)
            }
            ArchiveCommand::Propose {
                dir,
                count,
                seed,
                strategy,
            } => {
                let mut archive = MapElitesArchive::load(&dir)?;
                let pool_size = archive.pareto_frontier().len();
                let proposals = archive.propose(count, seed, strategy)?;
                let report = ProposeReport {
                    archive_dir: dir.display().to_string(),
                    strategy,
                    seed,
                    count: proposals.len(),
                    parent_pool_size: pool_size,
                    proposals,
                };
                Ok(serde_json::to_value(report)?)
            }
        },
        EvoCommand::DailyPlan { config, out, dir } => {
            let plan = DailyPlan::build(config.as_deref(), dir.as_deref())?;
            if let Some(ref out_path) = out {
                plan.write_atomic(out_path)?;
            }
            Ok(serde_json::to_value(plan)?)
        }
        EvoCommand::Commit {
            delta,
            node_id,
            wallet,
            parent_epoch,
            base_sha,
            parent_sha,
            ortho_leak_ppm,
            cosine_trust_bps,
            method,
            verified_tokens,
            verified_rollouts,
            verifier_receipt_sha,
            pq_attestation_sha,
            socket,
            dry_run_frame_out,
        } => {
            let cfg = EvoCommitConfig {
                delta_path: delta,
                node_id,
                wallet,
                parent_epoch,
                base_sha,
                parent_sha,
                ortho_leak_ppm,
                cosine_trust_bps,
                method,
                verified_tokens,
                verified_rollouts,
                verifier_receipt_sha,
                pq_attestation_sha,
                socket,
                dry_run_frame_out,
            };
            let report = commit_delta(&cfg)?;
            Ok(serde_json::to_value(report)?)
        }
        EvoCommand::Sync {
            global_delta,
            project,
            user,
            out_dir,
            project_scale,
            user_scale,
        } => {
            let report = sync_epoch_deltas(
                &global_delta,
                &project,
                user.as_deref(),
                &out_dir,
                project_scale,
                user_scale,
            )?;
            Ok(serde_json::to_value(report)?)
        }
        EvoCommand::Ingest {
            traces,
            out_dir,
            eval_corpus,
            anonymous,
            salt,
            timestamp_utc,
        } => {
            let cfg = IngestConfig {
                traces_path: traces,
                out_dir,
                eval_corpus,
                anonymous,
                salt,
                timestamp_utc,
            };
            let report = run_ingest_traces(&cfg)?;
            Ok(serde_json::to_value(report)?)
        }
        EvoCommand::Fleet {
            manifest,
            ai_usd_price,
            out,
            sample_manifest,
        } => run_fleet(manifest.as_deref(), ai_usd_price, out.as_deref(), sample_manifest),
    }
}

/// Parse an argument slice (including argv[0] binary name) and execute.
pub fn run_from_iter<I, T>(iter: I) -> Result<serde_json::Value>
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    let cli = EvoCli::try_parse_from(iter)?;
    execute_cli(cli)
}

/// Entrypoint for the `hanzo-evo` binary: parses process argv and prints canonical JSON.
pub fn main_entry() -> Result<()> {
    let cli = EvoCli::parse();
    let value = execute_cli(cli)?;
    println!("{}", serde_json::to_string_pretty(&value)?);
    Ok(())
}
