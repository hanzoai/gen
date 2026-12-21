//! Pure-Rust benchmark orchestration, parallel GRPO/RLVR reward scoring,
//! exact scientific statistics, and cryptographic receipt uploading (`gen bench`).
//!
//! Subcommands:
//! - `gen bench code` — resumable zero-leakage coding benchmark runner invoking
//!   `hanzo-gen`'s native Rust `solve` engine directly in-process
//! - `gen bench reward` — parallel multi-core GRPO/RLVR executable reward scorer
//!   with group-relative advantage normalization
//! - `gen bench stats` — exact Wilson 95% CI, exact paired McNemar test, and
//!   deterministic paired bootstrap CI
//! - `gen bench sync` — pure-Rust SHA-256 cryptographic receipt builder and uploader

pub mod lcb;
pub mod narrow;
pub mod official;
pub mod reward;
pub mod science_sync;
pub mod stats;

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
    /// Score GRPO/RLVR coding rollouts concurrently across CPU cores with group-relative advantages
    Reward(reward::RewardArgs),
    /// Compute exact Wilson 95% CIs, exact paired McNemar p-values, and paired bootstrap CIs
    Stats(stats::StatsArgs),
    /// Compute SHA-256 receipts and upload benchmark artifacts/operations to Hanzo Science
    Sync(science_sync::ScienceSyncArgs),
}

/// Entrypoint invoked by `gen bench ...`.
///
/// `gen bench code --verdict` exits 0 when every problem passed, 1 when one failed, and 2 on any
/// error, including a malformed command line, so a caller can tell a failed problem from a broken run.
pub async fn run_argv(argv: &[String], root: Option<Root>) -> Result<()> {
    let verdict = argv.first().map(String::as_str) == Some("code") && argv.iter().any(|a| a == "--verdict");
    match dispatch(argv, root).await {
        Ok(status) if verdict && status != 0 => std::process::exit(status),
        Ok(_) => Ok(()),
        Err(err) if verdict => {
            eprintln!("Error: {err:#}");
            std::process::exit(2)
        }
        Err(err) => Err(err),
    }
}

async fn dispatch(argv: &[String], root: Option<Root>) -> Result<i32> {
    let mut full = Vec::with_capacity(argv.len() + 1);
    full.push("gen bench".to_string());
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
            return Ok(0);
        }
        Err(err) => return Err(err.into()),
    };

    match cli.command {
        BenchSubcommand::Code(args) => lcb::run_code_bench_cli(&args).await,
        BenchSubcommand::Reward(args) => reward::run_reward_cli(&args).await.map(|()| 0),
        BenchSubcommand::Stats(args) => stats::run_stats_cli(&args).map(|()| 0),
        BenchSubcommand::Sync(args) => science_sync::run_science_sync_cli(&args, root.as_ref()).await.map(|()| 0),
    }
}
