//! CLI surface for `gen satori` — Zen 8 / Satori Collective Recursive
//! Intelligence bounded Milestone-1 engine and Science Ledger verifier.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};

use super::evolution::{run_evolution_bench, EvolutionBenchReport};
use super::fast_cga::{run_complexity_benchmark, ComplexityBenchmarkReport};
use super::harness::{
    canonical_15_campaigns, run_milestone1_experiment, verify_receipt_integrity,
    ScienceLedgerReceipt,
};
use super::horns::DescentOutcome;

#[derive(Parser, Debug)]
#[command(
    name = "satori",
    about = "Zen 8 / Satori Collective Recursive Intelligence Engine (CGA Cl(4,1), Sparse CGA, Pushout Editing, Betti/Horn Discovery, Network Co-Evolution & EvolutionBench)"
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
    /// Run multi-generation closed-loop EvolutionBench (Arms A/D/E/F + Pushout + Betti/Horns + Network Co-Evolution + Campaign 10)
    Evolve {
        /// Number of recursive generations to execute
        #[arg(long, default_value_t = 20)]
        generations: usize,
        /// Optional path to save the sealed Phase-2 EvolutionBench JSON receipt
        #[arg(long)]
        out: Option<PathBuf>,
        /// Emit full machine-readable JSON to stdout
        #[arg(long)]
        json: bool,
    },
    /// Run Campaign 10 Sparse Cl(4,1) CGA & Filler Complexity scaling benchmarks
    BenchComplexity {
        /// Comma-separated concept counts to benchmark (default: 16,64,256,1024)
        #[arg(long, value_delimiter = ',', default_values_t = vec![16usize, 64, 256, 1024])]
        sizes: Vec<usize>,
        /// Optional path to save the complexity benchmark JSON report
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

fn write_optional_json(out: Option<PathBuf>, pretty: &str) -> Result<()> {
    if let Some(path) = out {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).with_context(|| {
                    format!("failed creating parent dir {}", parent.display())
                })?;
            }
        }
        std::fs::write(&path, format!("{pretty}\n"))
            .with_context(|| format!("failed writing receipt to {}", path.display()))?;
    }
    Ok(())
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
            write_optional_json(out, &pretty)?;
            if json {
                println!("{pretty}");
            } else {
                print_human_summary(&receipt);
            }
            Ok(())
        }
        SatoriSubcommand::Evolve {
            generations,
            out,
            json,
        } => {
            let report = run_evolution_bench(generations)?;
            let pretty = serde_json::to_string_pretty(&report)?;
            write_optional_json(out, &pretty)?;
            if json {
                println!("{pretty}");
            } else {
                print_evolution_summary(&report);
            }
            Ok(())
        }
        SatoriSubcommand::BenchComplexity { sizes, out, json } => {
            let report = run_complexity_benchmark(&sizes);
            let pretty = serde_json::to_string_pretty(&report)?;
            write_optional_json(out, &pretty)?;
            if json {
                println!("{pretty}");
            } else {
                print_complexity_summary(&report);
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

fn print_evolution_summary(r: &EvolutionBenchReport) {
    println!("Zen 8 / Satori Phase-2 EvolutionBench Receipt");
    println!("  spec:            {}", r.spec_version);
    println!("  generations:     {}", r.generations);
    println!("  receipt_sha256:  {}", r.receipt_sha256);
    println!(
        "  conflicts:       {}/{} adversarial pushout conflicts blocked",
        r.total_adversarial_conflicts_blocked, r.total_adversarial_conflicts_tested
    );
    println!("\nPer-Arm Closed-Loop Evolution Summaries:");
    for a in &r.arm_summaries {
        println!(
            "  Arm {} | final_ret={:.4} | max_drift={:.4} | b0={:.2} b1={:.2} | horn_prec={:.2} | xagent={}/{} | ex_cpl={}/{} | kai={}/{}",
            a.arm_code,
            a.final_retention,
            a.max_semantic_drift,
            a.beta_0_preservation_rate,
            a.beta_1_preservation_rate,
            a.mean_horn_discovery_precision,
            a.cross_agent_exact_generations,
            a.generations_evaluated,
            a.ex_coupling_verified_generations,
            a.generations_evaluated,
            a.kai_admitted_generations,
            a.generations_evaluated,
        );
    }
    print_complexity_summary(&r.complexity_benchmark);
}

fn print_complexity_summary(c: &ComplexityBenchmarkReport) {
    println!("\nCampaign 10 Sparse Cl(4,1) CGA & Filler Complexity Benchmarks:");
    println!(
        "  agreement (<1e-13): {} (mul={:.2e}, outer={:.2e}, inner={:.2e})",
        c.agreement.exact_within_1e13,
        c.agreement.max_mul_error,
        c.agreement.max_outer_error,
        c.agreement.max_inner_error
    );
    for p in &c.points {
        println!(
            "  N={:<4} | mul={:.1}ns ({:.2}x) | outer={:.1}ns ({:.2}x) | inner={:.1}ns ({:.2}x) | enc={}us dec={}us | betti={}us horns={}us (open={}, b0={}, b1={})",
            p.n_concepts,
            p.sparse_mul_ns_per_op,
            p.mul_speedup,
            p.sparse_outer_ns_per_op,
            p.outer_speedup,
            p.sparse_inner_ns_per_op,
            p.inner_speedup,
            p.lexicon_encode_arm_f_us,
            p.lexicon_decode_arm_f_us,
            p.betti_compute_us,
            p.horn_discovery_us,
            p.open_horns_found,
            p.beta_0,
            p.beta_1,
        );
    }
}
