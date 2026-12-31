//! CLI surface for `gen satori` — Zen 8 / Satori Collective Recursive
//! Intelligence bounded Milestone-1 engine and Science Ledger verifier.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};

use super::harness::{
    canonical_15_campaigns, run_milestone1_experiment, verify_receipt_integrity,
    ScienceLedgerReceipt,
};
use super::horns::DescentOutcome;

#[derive(Parser, Debug)]
#[command(
    name = "satori",
    about = "Zen 8 / Satori Collective Recursive Intelligence Engine (CGA Cl(4,1), Cayley-Dickson, ResidualBench A-F, LexiconBench, HornBench & Federated Sheaf Descent)"
)]
pub struct SatoriCli {
    #[command(subcommand)]
    pub command: SatoriSubcommand,
}

#[derive(Subcommand, Debug, Clone)]
pub enum SatoriSubcommand {
    /// Execute the bounded Milestone-1 end-to-end experiment and emit a sealed Science Ledger JSON receipt
    Milestone1 {
        /// Optional path to save the sealed Science Ledger JSON receipt
        #[arg(long)]
        out: Option<PathBuf>,
        /// Emit full machine-readable JSON to stdout
        #[arg(long)]
        json: bool,
    },
    /// List all 15 registered Zen 8 / Satori RSI research campaigns
    Campaigns {
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Verify the SHA-256 content and receipt integrity hashes of a saved Science Ledger receipt
    VerifyReceipt {
        /// Path to the saved Science Ledger JSON receipt
        #[arg(long)]
        receipt: PathBuf,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
}

pub fn run_argv(argv: &[String], _cwd: &Path) -> Result<()> {
    let mut full = Vec::with_capacity(argv.len() + 1);
    full.push("gen satori".to_string());
    full.extend_from_slice(argv);
    let parsed = SatoriCli::try_parse_from(full)?;

    match parsed.command {
        SatoriSubcommand::Milestone1 { out, json } => {
            let receipt = run_milestone1_experiment()?;
            let pretty = serde_json::to_string_pretty(&receipt)?;
            if let Some(path) = out {
                if let Some(parent) = path.parent() {
                    std::fs::create_dir_all(parent).with_context(|| {
                        format!("failed creating parent dir {}", parent.display())
                    })?;
                }
                std::fs::write(&path, format!("{pretty}\n"))
                    .with_context(|| format!("failed writing receipt to {}", path.display()))?;
            }
            if json {
                println!("{pretty}");
            } else {
                print_human_summary(&receipt);
            }
            Ok(())
        }
        SatoriSubcommand::Campaigns { json } => {
            let campaigns = canonical_15_campaigns();
            if json {
                println!("{}", serde_json::to_string_pretty(&campaigns)?);
            } else {
                for c in campaigns {
                    println!(
                        "{:02}  {:<26}  [{}]  {}",
                        c.number, c.slug, c.primary_bench, c.phase_focus
                    );
                }
            }
            Ok(())
        }
        SatoriSubcommand::VerifyReceipt { receipt, json } => {
            let raw = std::fs::read_to_string(&receipt)
                .with_context(|| format!("failed reading {}", receipt.display()))?;
            let parsed_receipt: ScienceLedgerReceipt = serde_json::from_str(&raw)
                .with_context(|| format!("invalid ScienceLedgerReceipt JSON in {}", receipt.display()))?;
            let valid = verify_receipt_integrity(&parsed_receipt)?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "valid": valid,
                        "spec_version": parsed_receipt.spec_version,
                        "content_sha256": parsed_receipt.content_sha256,
                        "receipt_sha256": parsed_receipt.receipt_sha256,
                    }))?
                );
            } else {
                println!(
                    "receipt={} valid={} sha256={}",
                    receipt.display(),
                    valid,
                    parsed_receipt.receipt_sha256
                );
            }
            if !valid {
                bail!("Science Ledger receipt integrity verification failed");
            }
            Ok(())
        }
    }
}

fn print_human_summary(r: &ScienceLedgerReceipt) {
    println!("Zen 8 / Satori Milestone-1 Science Ledger Receipt");
    println!("  spec:            {}", r.spec_version);
    println!("  lexicon_sha256:  {}", r.lexicon_sha256);
    println!("  receipt_sha256:  {}", r.receipt_sha256);
    println!("\nResidualBench (Arms A-F):");
    for a in &r.residual_bench.arms {
        println!(
            "  Arm {} | fidelity={:.4} | exact={} | l2={:.4} | mv_err={:.4} | bytes={:<6} | enc={}us dec={}us",
            a.arm_code,
            a.equivalence.fidelity_score,
            a.equivalence.exact_semantic_property_match,
            a.l2_numerical_error,
            a.multivector_residual_error,
            a.memory_bytes,
            a.encode_us,
            a.decode_us
        );
    }
    println!("\nHornBench & Federated Witness Descent:");
    let compat_str = match &r.horn_bench.compatible_federated_descent {
        DescentOutcome::ConstructiveFiller(f) => format!(
            "CONSTRUCTIVE FILLER (nodes={}, overlaps={}, cocycles={}, fidelity={:?})",
            f.participating_nodes.len(),
            f.pairwise_overlaps_checked,
            f.triple_cocycles_checked,
            f.exact_target_fidelity
        ),
        DescentOutcome::Obstruction(o) => format!("UNEXPECTED OBSTRUCTION: {:?}", o.kind),
    };
    let incompat_str = match &r.horn_bench.incompatible_overlap_descent {
        DescentOutcome::Obstruction(o) => format!("OBSTRUCTION {:?} (verified={})", o.kind, o.verified_by_checker),
        DescentOutcome::ConstructiveFiller(_) => "UNEXPECTED FILLER".to_string(),
    };
    let sed_str = match &r.horn_bench.algebraic_degeneracy_descent {
        DescentOutcome::Obstruction(o) => format!("OBSTRUCTION {:?} (verified={})", o.kind, o.verified_by_checker),
        DescentOutcome::ConstructiveFiller(_) => "UNEXPECTED FILLER".to_string(),
    };
    println!("  Compatible 3-node cover:  {compat_str}");
    println!("  Incompatible overlap:     {incompat_str}");
    println!("  Sedenion zero-divisor:    {sed_str}");
    println!(
        "  HornBench score:          {}/{} (obstruction_detection={:.2})",
        r.horn_bench.tasks_passed,
        r.horn_bench.tasks_total,
        r.horn_bench.obstruction_detection_score
    );
}
