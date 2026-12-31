//! CLI surface for `gen satori` — Zen 8 / Satori Collective Recursive
//! Intelligence bounded Milestone-1 engine and Science Ledger verifier.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};

use super::biomed_witness::{
    run_biomed_witness_demo, BiomedWitnessReceipt, OncologyDescentOutcome,
};
use super::contribute::{
    list_open_horns, run_contributor_workflow, Zip0903ContributionReceipt,
};
use super::evolution::{run_evolution_bench, EvolutionBenchReport};
use super::fast_cga::{run_complexity_benchmark, ComplexityBenchmarkReport};
use super::fingerprint::{
    fingerprint_model_preset, fingerprint_weight_file, WeightFingerprintV1,
};
use super::harness::{
    canonical_15_campaigns, run_milestone1_experiment, verify_receipt_integrity,
    ScienceLedgerReceipt,
};
use super::horns::DescentOutcome;
use super::societies::{run_satori_societies_suite, SatoriSocietiesReceipt};
use super::world_sim::{run_world_sim_suite, UnpackOutcome, WorldSimReceipt};
use super::zen8_runtime::{run_zen8_runtime_demo, PushoutWriteOutcome, Zen8RuntimeDemoReport};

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
    /// Run Zen 8 runtime demo: HMEM open-horn retrieval, pushout write guard, and 4-breed epistemic society
    Zen8Demo {
        /// Number of concepts for the HMEM open-horn retrieval latency benchmark (default: 1024)
        #[arg(long, default_value_t = 1024)]
        concepts: usize,
        /// Optional path to save the sealed Zen 8 runtime demo JSON receipt
        #[arg(long)]
        out: Option<PathBuf>,
        /// Emit full machine-readable JSON to stdout
        #[arg(long)]
        json: bool,
    },
    /// Run Higher Cayley-Dickson (32D Pathions / 64D Chingons) + synthetic biomedical/oncology witness demo
    BiomedDemo {
        /// Optional path to save the deterministic Science Ledger JSON receipt
        #[arg(long)]
        out: Option<PathBuf>,
        /// Emit full deterministic machine-readable JSON to stdout
        #[arg(long)]
        json: bool,
    },
    /// List all 15 registered Zen 8 / Satori RSI research campaigns
    Campaigns {
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Execute the Epistemic Societies suite (Sekai Conformal CSG/SDF world-sim, self-bootstrapping glyph packets, Epistemic LoRA, 4-breed Zoo/Zen 8 Artificial Society)
    Society {
        /// Optional path to save the sealed Epistemic Societies Science Ledger JSON receipt
        #[arg(long)]
        out: Option<PathBuf>,
        /// Emit full machine-readable JSON to stdout
        #[arg(long)]
        json: bool,
    },
    /// Execute Sekai Conformal CSG/SDF world-sim lexicon unioning & De Morgan duality verification
    WorldSim {
        /// Optional path to save the sealed Sekai World-Sim JSON receipt
        #[arg(long)]
        out: Option<PathBuf>,
        /// Emit full machine-readable JSON to stdout
        #[arg(long)]
        json: bool,
    },
    /// Stream-inspect a .safetensors or .gguf weight file (or synthetic preset) and emit <2 KB hanzo.satori.weight_fingerprint.v1 JSON
    Fingerprint {
        /// Path to a local .safetensors or .gguf weight file (omit with --synthetic-demo or --model-preset)
        path: Option<PathBuf>,
        /// Run a reproducible synthetic in-memory safetensors demo (zen7-35b-a3b)
        #[arg(long)]
        synthetic_demo: bool,
        /// Run a named synthetic Zen/Hanzo preset (e.g. zen7-35b-a3b, zen7-35b-a3b-ple-off, zen6-9b, zen8-satori)
        #[arg(long)]
        model_preset: Option<String>,
        /// Optional path to save the weight fingerprint JSON
        #[arg(long)]
        out: Option<PathBuf>,
        /// Emit compact machine-readable JSON (<2 KB) to stdout
        #[arg(long)]
        json: bool,
    },
    /// Open-network external contributor workflow (ZIP-0903): claim open horn -> attach partial witness -> verify sheaf descent -> emit Science Ledger receipt
    Contribute {
        /// List available open horns in the Zoo / Satori Collective Horn Registry
        #[arg(long)]
        list_horns: bool,
        /// External contributor node/handle identifier
        #[arg(long, default_value = "zoo-contributor-01")]
        contributor: String,
        /// Open horn ID to claim
        #[arg(long, default_value = "semantic-reconstruction-001")]
        horn: String,
        /// Cover patch slot to claim (0=U0, 1=U1, 2=U2)
        #[arg(long, default_value_t = 1)]
        patch: usize,
        /// Inject an adversarial overlap conflict to verify fail-closed obstruction emission
        #[arg(long)]
        adversarial: bool,
        /// Optional path to save the sealed ZIP-0903 Science Ledger JSON receipt
        #[arg(long)]
        out: Option<PathBuf>,
        /// Emit full machine-readable JSON to stdout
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
        SatoriSubcommand::Zen8Demo {
            concepts,
            out,
            json,
        } => {
            let report = run_zen8_runtime_demo(concepts)?;
            let pretty = serde_json::to_string_pretty(&report)?;
            write_optional_json(out, &pretty)?;
            if json {
                println!("{pretty}");
            } else {
                print_zen8_demo_summary(&report);
            }
            Ok(())
        }
        SatoriSubcommand::BiomedDemo { out, json } => {
            let receipt = run_biomed_witness_demo()?;
            let pretty = serde_json::to_string_pretty(&receipt)?;
            write_optional_json(out, &pretty)?;
            if json {
                println!("{pretty}");
            } else {
                print_biomed_demo_summary(&receipt);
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
        SatoriSubcommand::Society { out, json } => {
            let receipt = run_satori_societies_suite()?;
            let pretty = serde_json::to_string_pretty(&receipt)?;
            write_optional_json(out, &pretty)?;
            if json {
                println!("{pretty}");
            } else {
                print_societies_summary(&receipt);
            }
            Ok(())
        }
        SatoriSubcommand::WorldSim { out, json } => {
            let receipt = run_world_sim_suite()?;
            let pretty = serde_json::to_string_pretty(&receipt)?;
            write_optional_json(out, &pretty)?;
            if json {
                println!("{pretty}");
            } else {
                print_world_sim_summary(&receipt);
            }
            Ok(())
        }
        SatoriSubcommand::Fingerprint {
            path,
            synthetic_demo,
            model_preset,
            out,
            json,
        } => {
            let fp = if let Some(p) = path {
                fingerprint_weight_file(&p)?
            } else if let Some(preset) = model_preset {
                fingerprint_model_preset(&preset)?
            } else if synthetic_demo {
                fingerprint_model_preset("zen7-35b-a3b")?
            } else {
                bail!("provide <PATH> to a .safetensors/.gguf file, or pass --synthetic-demo / --model-preset <NAME>");
            };
            let compact = serde_json::to_string(&fp)?;
            write_optional_json(out, &compact)?;
            if json {
                println!("{compact}");
            } else {
                print_fingerprint_summary(&fp, compact.len());
            }
            Ok(())
        }
        SatoriSubcommand::Contribute {
            list_horns,
            contributor,
            horn,
            patch,
            adversarial,
            out,
            json,
        } => {
            if list_horns {
                let horns = list_open_horns();
                if json {
                    println!("{}", serde_json::to_string_pretty(&horns)?);
                } else {
                    for h in horns {
                        println!("{}  [{}]  ({} patches)  {}", h.horn_id, h.zip_ref, h.cover_patches, h.title);
                    }
                }
                return Ok(());
            }
            let receipt = run_contributor_workflow(&contributor, &horn, patch, adversarial)?;
            let pretty = serde_json::to_string_pretty(&receipt)?;
            write_optional_json(out, &pretty)?;
            if json {
                println!("{pretty}");
            } else {
                print_contribution_summary(&receipt);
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

fn print_societies_summary(r: &SatoriSocietiesReceipt) {
    println!("Zen 8 / Satori Epistemic Societies & Sekai World-Sim Receipt");
    println!("  spec:            {}", r.spec_version);
    println!("  receipt_sha256:  {}", r.receipt_sha256);
    println!(
        "  Sekai World-Sim: {} + {} -> {} concepts (DeMorgan verified={}, max_cga_err={:.2e})",
        r.sekai_world_sim_union.balls_a,
        r.sekai_world_sim_union.balls_b,
        r.sekai_world_sim_union.union_concept_count,
        r.sekai_world_sim_union.demorgan_check.all_verified,
        r.sekai_world_sim_union.demorgan_check.max_cga_quadratic_identity_err
    );
    let unpack_str = match &r.bootstrap_packet_report.blind_full_unpack {
        UnpackOutcome::Unlocked {
            tiers_unlocked,
            reconstructed_concepts,
            concepts_per_token,
            compression_ratio,
            ..
        } => format!(
            "UNLOCKED {tiers_unlocked}/4 tiers, {reconstructed_concepts} concepts ({concepts_per_token:.3} concepts/tok, {compression_ratio:.2}x compression)"
        ),
        UnpackOutcome::LockedAtTier { failed_tier, reason, .. } => {
            format!("LOCKED at tier {failed_tier}: {reason}")
        }
    };
    println!("  Bootstrap Pkt:   {unpack_str}");
    println!(
        "  Epistemic LoRA:  {} adapters, unmutated={}, gf_exact={}",
        r.epistemic_lora_report.inhabitations.len(),
        r.epistemic_lora_report.all_base_states_unmutated,
        r.epistemic_lora_report.all_roundtrips_valid
    );
    println!(
        "  4-Breed Society: union={} -> collective={} | emergent={} | meta={} | superadditive={} | adv_blocked={}",
        r.artificial_society_report.union_of_individuals_size,
        r.artificial_society_report.collective_theory_size,
        r.artificial_society_report.superadditive_emergent_theorems.len(),
        r.artificial_society_report.recursive_self_study_meta_theorems.len(),
        r.artificial_society_report.superadditive_discovery_proven,
        r.artificial_society_report.adversarial_claim_blocked_by_obstructionist
    );
}

fn print_world_sim_summary(r: &WorldSimReceipt) {
    println!("Sekai Conformal CSG/SDF World-Sim Receipt");
    println!("  spec:            {}", r.spec_version);
    println!("  receipt_sha256:  {}", r.receipt_sha256);
    println!(
        "  CSG/SDF Union:   {} + {} -> {} concepts (DeMorgan verified={}, max_cga_err={:.2e})",
        r.csg_lexicon_union.balls_a,
        r.csg_lexicon_union.balls_b,
        r.csg_lexicon_union.union_concept_count,
        r.csg_lexicon_union.demorgan_check.all_verified,
        r.csg_lexicon_union.demorgan_check.max_cga_quadratic_identity_err
    );
}

fn print_contribution_summary(r: &Zip0903ContributionReceipt) {
    println!("Zoo / Satori Open-Network Contributor Receipt ({})", r.zip_proposal);
    println!("  contributor:     {} (patch {})", r.contributor_id, r.claimed_patch_id);
    println!("  horn_id:         {}", r.horn_id);
    println!("  status:          {:?} ({})", r.final_horn_status, r.credit_class);
    println!("  witness_sha256:  {}", r.partial_witness_sha256);
    println!("  receipt_sha256:  {}", r.receipt_sha256);
}

fn print_fingerprint_summary(fp: &WeightFingerprintV1, json_bytes: usize) {
    println!("Zen 8 / Satori Weight Fingerprint ({})", fp.schema);
    println!("  model:       {} ({}, {} bytes JSON)", fp.model_id, fp.format, json_bytes);
    println!(
        "  tensors:     {} across {} layers (~{} params, {} sampled)",
        fp.tensor_count, fp.total_layers, fp.total_params_est, fp.sampled_values
    );
    println!(
        "  attractor:   seed=({:.4}, {:.4}) angle={:.4} julia_mix={:.4}",
        fp.seed_x0, fp.seed_y0, fp.base_flow_angle, fp.julia_mix
    );
    println!(
        "  geometry:    degeneracy={:.4} residual_norm={:.4} betti=[{}, {}]",
        fp.degeneracy_score, fp.residual_norm, fp.betti[0], fp.betti[1]
    );
    println!("  cga_grades:  {:?}", fp.cga_grades);
    println!("  sha256:      {}", fp.sha256);
}

fn print_zen8_demo_summary(r: &Zen8RuntimeDemoReport) {
    let h = &r.horn_retrieval_benchmark;
    println!("Zen 8 Runtime Integration Demo ({})", r.spec_version);
    println!("  standards:       math={} | engine={}", r.math_standards, r.engine_standards);
    println!("  backbone:        {} (frozen=true, no_dflash={})", r.backbone_id, h.telemetry.no_dflash);
    println!("  receipt_sha256:  {}", r.receipt_sha256);
    println!(
        "\n1. HmemHornRetriever (N={}, E={}, open_2_horns={}, b0={}, b1={}):",
        h.concepts_scanned, h.relations_scanned, h.total_open_2_horns, h.betti.beta_0, h.betti.beta_1
    );
    println!(
        "  betti={}us | horn_discovery={}us | total={}us | cycle_closing={}",
        h.betti_us, h.horn_discovery_us, h.total_latency_us, h.cycle_closing_horns
    );
    for q in h.queries.iter().take(3) {
        println!("  #{}: {}", q.rank, q.qsa_bridge_query);
    }
    let s = &r.pushout_guard_stats;
    println!(
        "\n2. HmemPushoutGuard (attempted={}, admitted={}, blocked={}, intact={}, mean={:.1}us):",
        s.writes_attempted, s.writes_admitted, s.conflicts_blocked, s.verified_knowledge_intact, s.mean_guard_latency_us
    );
    if let PushoutWriteOutcome::Admitted { write_id, square_commutes, universal_property_verified, .. } = &r.pushout_admitted_demo {
        println!("  coherent write '{write_id}': ADMITTED (commutes={square_commutes}, univ={universal_property_verified})");
    }
    if let PushoutWriteOutcome::Blocked { write_id, obstruction, .. } = &r.pushout_blocked_demo {
        println!("  conflict write '{write_id}': BLOCKED ({:?}, verified={})", obstruction.kind, obstruction.verified_by_checker);
    }
    let p = &r.paired_society_eval;
    println!(
        "\n3. Zen8SocietyOrchestrator (HIP-0311 paired_valid={}, no_dflash={}):",
        p.hip0311_paired_valid, p.no_dflash
    );
    println!(
        "  weight_only:   promoted={} | obstructions_caught={}",
        p.weight_only_promoted, p.weight_only_obstructions_caught
    );
    println!(
        "  adaptive_zen8: promoted={} | obstructions_caught={} | obstructionist_reward={:.2}",
        p.adaptive_zen8_promoted, p.adaptive_zen8_obstructions_caught, p.adaptive_obstructionist_total_reward
    );
}

fn print_biomed_demo_summary(r: &BiomedWitnessReceipt) {
    println!("Zen 8 / Satori Higher Cayley-Dickson & Synthetic Biomed Witness Demo ({})", r.spec_version);
    println!("  standard:        {} | runtime={}", r.zip_standard, r.runtime);
    println!("  disclaimer:      {}", r.fixture_disclaimer);
    println!("  content_sha256:  {}", r.content_sha256);
    println!("  receipt_sha256:  {}", r.receipt_sha256);
    println!("\n1. Cayley-Dickson Tower (R .. 32D Pathions .. 64D Chingons):");
    for lvl in &r.cayley_dickson_tower {
        let zd_str = match &lvl.zero_divisor {
            Some(z) => format!(
                "ZD ({})*({}) = {:.1e} [||a||={:.4}, ||b||={:.4}, hi={}]",
                z.a_label, z.b_label, z.product_norm, z.norm_a, z.norm_b, z.high_half_active
            ),
            None => format!("division (norm_mult_err={:.2e})", lvl.max_norm_multiplicativity_err),
        };
        println!("  L{} dim={:<2} {:<34} | {}", lvl.level, lvl.dim, lvl.algebra, zd_str);
    }
    println!("\n2. Non-Scalar 2F1 Hypergeometric Witnesses & 4-State Probes:");
    println!(
        "  Cl(4,1):    scalar={:.6} non_scalar_norm={:.6} tail={:.2e}",
        r.hypergeometric_cga_witness.scalar_part,
        r.hypergeometric_cga_witness.non_scalar_norm,
        r.hypergeometric_cga_witness.last_term_norm
    );
    println!(
        "  Pathion32:  real={:.6} imag_norm={:.6} annihilator_prod={:?}",
        r.hypergeometric_cd32_witness.real_part,
        r.hypergeometric_cd32_witness.imaginary_norm,
        r.hypergeometric_cd32_witness.annihilator_product_norm
    );
    println!(
        "  Chingon64:  real={:.6} imag_norm={:.6} annihilator_prod={:?}",
        r.hypergeometric_cd64_witness.real_part,
        r.hypergeometric_cd64_witness.imaginary_norm,
        r.hypergeometric_cd64_witness.annihilator_product_norm
    );
    println!("\n3. Cl(4,1) Binding-Pocket & Activity-Cliff Detector:");
    println!(
        "  cliffs_detected={} | max_witness_err={:.2e} | min_scalarized_err={:.4}",
        r.binding_pocket_report.cliffs_detected,
        r.binding_pocket_report.max_witness_reconstruction_error,
        r.binding_pocket_report.min_scalarized_reconstruction_error
    );
    println!("\n4. Multi-Omics Oncology Sheaf Descent:");
    if let OncologyDescentOutcome::GluedConsistent { pairwise_overlaps_checked, triple_cocycles_checked, .. } = &r.sensitive_tumor_descent {
        println!("  sensitive tumor:   GLUED CONSISTENT (overlaps={pairwise_overlaps_checked}, cocycles={triple_cocycles_checked})");
    }
    if let OncologyDescentOutcome::ResistanceEscapeObstruction { conflicting_charts, conflicting_biomarkers, .. } = &r.resistance_escape_descent {
        println!("  resistance escape: OBSTRUCTION {:?} on {:?}", conflicting_charts, conflicting_biomarkers);
    }
    println!("\n5. Non-Aggregated Hard ADMET / Toxicology Pareto Gate:");
    println!(
        "  highest_potency={} (pIC50={:.1}, excluded={}) | frontier={:?} | excluded={:?}",
        r.admet_pareto_report.highest_potency_compound,
        r.admet_pareto_report.highest_potency_pic50,
        r.admet_pareto_report.highest_potency_excluded,
        r.admet_pareto_report.pareto_frontier_ids,
        r.admet_pareto_report.excluded_ids
    );
}
