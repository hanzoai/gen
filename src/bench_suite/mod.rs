//! Pure-Rust benchmark orchestration, parallel GRPO/RLVR reward scoring,
//! exact scientific statistics, and cryptographic receipt uploading (`gen bench`).
//!
//! Subcommands:
//! - `gen bench code` — resumable zero-leakage coding benchmark runner invoking
//!   `hanzo-gen`'s native Rust `solve` engine directly in-process
//! - `gen bench lcr` — resumable pure-Rust AA-LCR long-context document reasoning
//!   benchmark runner invoking `hanzo-gen`'s native `doc-solve` engine in-process
//! - `gen bench qa` — resumable pure-Rust AIME 2025, GPQA Diamond & HLE-Diamond evaluator with
//!   self-consistency majority voting, blind choice shuffling, and sandboxed code verification
//! - `gen bench omniscience` — resumable pure-Rust AA-Omniscience calibrated abstention
//!   evaluator (Kai-65 no-critic protocol)
//! - `gen bench ifbench` — resumable pure-Rust IFBench instruction-following evaluator with
//!   blind prompt-only self-verification & surgical repair and official post-commit scoring
//! - `gen bench tb` — pure-Rust native `hanzo-vm` runner for Terminal-Bench Science v0.1 &
//!   Terminal-Bench 4.1 with zero-leakage post-commit grading and process-group teardown
//! - `gen bench reward` — parallel multi-core GRPO/RLVR executable reward scorer
//!   with group-relative advantage normalization
//! - `gen bench export-rlvr` — pure-Rust RLVR rollout exporter (multi-turn expansion,
//!   SHA-256 eval decontamination, and fail-closed privacy guard) for `zen7-qat grpo-rlvr`
//! - `gen bench stats` — exact Wilson 95% CI, exact paired McNemar test, and
//!   deterministic paired bootstrap CI
//! - `gen bench sync` — pure-Rust SHA-256 cryptographic receipt builder and uploader

#[deny(warnings)]
pub mod export_rlvr;
pub mod ifbench;
pub mod lcb;
pub mod lcr;
pub mod official;
pub mod omniscience;
pub mod qa;
#[deny(warnings)]
pub mod reward;
pub mod science_sync;
pub mod stats;
pub mod tb;

#[cfg(test)]
mod tests;

use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use sha2::{Digest, Sha256};

use crate::Root;

/// Pure-Rust lowercase hex SHA-256 digest of a byte slice.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    let digest = h.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

/// Streaming pure-Rust lowercase hex SHA-256 digest of a file on disk.
pub fn sha256_file(path: &Path) -> Result<String> {
    let mut f = std::fs::File::open(path)
        .with_context(|| format!("opening {} for SHA-256", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = [0u8; 16_384];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    let digest = h.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

#[derive(Parser, Debug)]
#[command(
    name = "bench",
    about = "Native Rust benchmark runner, parallel GRPO/RLVR reward scorer, scientific statistics, and cryptographic receipt sync"
)]
pub struct BenchCli {
    #[command(subcommand)]
    pub command: BenchSubcommand,
}

#[derive(Subcommand, Debug, Clone)]
pub enum BenchSubcommand {
    /// Run a resumable zero-leakage coding benchmark using the native in-process `solve` engine
    Code(lcb::CodeBenchArgs),
    /// Run a resumable pure-Rust AA-LCR benchmark using the native in-process `doc-solve` engine
    Lcr(lcr::LcrBenchArgs),
    /// Run a resumable pure-Rust AIME 2025, GPQA Diamond, or HLE-Diamond QA benchmark
    Qa(qa::QaBenchArgs),
    /// Run a resumable pure-Rust AA-Omniscience calibrated abstention benchmark (Kai-65 no-critic)
    Omniscience(omniscience::OmniscienceBenchArgs),
    /// Run a resumable pure-Rust IFBench instruction-following benchmark with blind self-verification
    Ifbench(ifbench::IfBenchArgs),
    /// Run Terminal-Bench Science v0.1 / Terminal-Bench 4.1 natively inside `hanzo-vm` microVMs
    Tb(tb::TbBenchArgs),
    /// Score GRPO/RLVR coding rollouts concurrently across CPU cores with group-relative advantages
    Reward(reward::RewardArgs),
    /// Export benchmark results & multi-turn traces into decontaminated `zen7-qat grpo-rlvr` JSONL
    ExportRlvr(export_rlvr::ExportRlvrArgs),
    /// Compute exact Wilson 95% CIs, exact paired McNemar p-values, and paired bootstrap CIs
    Stats(stats::StatsArgs),
    /// Compute SHA-256 receipts and upload benchmark artifacts/operations to Hanzo Science
    Sync(science_sync::ScienceSyncArgs),
}

/// Entrypoint invoked by `gen bench ...`.
pub async fn run_argv(argv: &[String], root: Option<Root>) -> Result<()> {
    run_argv_as("gen bench", argv, root).await
}

/// Entrypoint invoked by `gen bench ...` or `hanzo-bench bench ...` with an explicit command name.
pub async fn run_argv_as(program: &str, argv: &[String], root: Option<Root>) -> Result<()> {
    let mut full = Vec::with_capacity(argv.len() + 1);
    full.push(program.to_string());
    full.extend_from_slice(argv);

    let cli = match BenchCli::try_parse_from(full) {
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

    match cli.command {
        BenchSubcommand::Code(args) => lcb::run_code_bench_cli(&args).await,
        BenchSubcommand::Lcr(args) => lcr::run_lcr_bench_cli(&args).await,
        BenchSubcommand::Qa(args) => qa::run_qa_bench_cli(&args).await,
        BenchSubcommand::Omniscience(args) => omniscience::run_omniscience_bench_cli(&args).await,
        BenchSubcommand::Ifbench(args) => ifbench::run_ifbench_cli(&args).await,
        BenchSubcommand::Tb(args) => tb::run_tb_bench_cli(&args).await,
        BenchSubcommand::Reward(args) => reward::run_reward_cli(&args).await,
        BenchSubcommand::ExportRlvr(args) => export_rlvr::run_export_rlvr_cli(&args),
        BenchSubcommand::Stats(args) => stats::run_stats_cli(&args),
        BenchSubcommand::Sync(args) => science_sync::run_science_sync_cli(&args, root.as_ref()).await,
    }
}
