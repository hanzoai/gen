//! CLI surface for `gen gate` (open-source `mugen` bounded-evolution stage-gate engine).
//!
//! Subcommands:
//! - `gen gate evaluate` — evaluate a candidate JSON through Stage A -> B -> C and emit a SHA-256 `GateReceipt`
//! - `gen gate verify-receipt` — verify tamper integrity (and optional input/boundary binding) of a `GateReceipt`
//! - `gen gate archive` — check falsified-hypothesis memory, evaluate, and update a persistent `QdArchive`
//! - `gen gate schema` — emit the canonical JSON schema and immutable boundary defaults

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use serde_json::{json, Value};

use super::archive::QdArchive;
use super::boundary::{ImmutableBoundary, DEFAULT_PROTECTED_SURFACES};
use super::gate::{
    GateCandidate, GateReceipt, GateVerdict, StageGateEvaluator, GATE_RECEIPT_SCHEMA_VERSION,
};

#[derive(Parser, Debug)]
#[command(
    name = "gate",
    about = "Open-source Mugen bounded-evolution stage-gate engine (ImmutableBoundary, Stage A/B/C promotion, QdArchive, SHA-256 GateReceipt)"
)]
pub struct GateCli {
    #[command(subcommand)]
    pub command: GateSubcommand,
}

#[derive(Subcommand, Debug, Clone)]
pub enum GateSubcommand {
    /// Evaluate a candidate JSON through Stage A -> B -> C and emit a content-addressed GateReceipt
    Evaluate {
        /// Path to a GateCandidate JSON file
        #[arg(long)]
        candidate: PathBuf,
        /// Optional path to an ImmutableBoundary JSON file (defaults to strict_default)
        #[arg(long)]
        boundary: Option<PathBuf>,
        /// Optional path to write the content-addressed GateReceipt JSON
        #[arg(long)]
        out: Option<PathBuf>,
        /// Exit with non-zero status when verdict is Rollback
        #[arg(long)]
        fail_on_rollback: bool,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Verify the SHA-256 digest and optional input/boundary binding of a saved GateReceipt JSON
    VerifyReceipt {
        /// Path to a GateReceipt JSON file
        #[arg(long)]
        receipt: PathBuf,
        /// Optional GateCandidate JSON to verify inputs_sha256 binding
        #[arg(long)]
        candidate: Option<PathBuf>,
        /// Optional ImmutableBoundary JSON to verify boundary_sha256 binding (uses strict_default if candidate is given without boundary)
        #[arg(long)]
        boundary: Option<PathBuf>,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Check falsified-hypothesis guard, evaluate a candidate, and update a persistent QdArchive JSON
    Archive {
        /// Path to the persistent QdArchive JSON store (created if absent)
        #[arg(long)]
        store: PathBuf,
        /// Path to a GateCandidate JSON file
        #[arg(long)]
        candidate: PathBuf,
        /// Optional path to an ImmutableBoundary JSON file (defaults to strict_default)
        #[arg(long)]
        boundary: Option<PathBuf>,
        /// Optional path to write the content-addressed GateReceipt JSON
        #[arg(long)]
        out_receipt: Option<PathBuf>,
        /// Exit with non-zero status if hypothesis is blocked or verdict is Rollback
        #[arg(long)]
        fail_on_rollback: bool,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Print the canonical stage-gate schema and ImmutableBoundary defaults
    Schema {
        /// Emit machine-readable JSON (default true)
        #[arg(long, default_value_t = true)]
        json: bool,
    },
}

pub fn gate_schema() -> Value {
    let default_boundary = ImmutableBoundary::strict_default();
    json!({
        "schema_version": GATE_RECEIPT_SCHEMA_VERSION,
        "runtime": "native-rust",
        "stages": [
            {
                "id": "stage_a_spectral_budget",
                "checks": [
                    "disallow_self_modification (protected_surfaces & permitted_surfaces)",
                    "delta_l2_norm <= max_delta_l2_norm",
                    "spectral_norm_ratio <= max_spectral_norm_ratio",
                    "compute_budget_used <= max_compute_budget",
                    "cost_usd <= max_cost_usd",
                    "warm_latency_overhead_pct <= max_latency_overhead_pct",
                    "disabled_max_abs_diff == 0.0"
                ]
            },
            {
                "id": "stage_b_heldout_dev_gain",
                "checks": [
                    "external_verifier_passed == true",
                    "heldout_dev_gain >= min_heldout_dev_gain"
                ]
            },
            {
                "id": "stage_c_retention_replication",
                "checks": [
                    "foundational_retention >= min_foundational_retention",
                    "max_retention_drop_pp <= max_retention_drop_pp",
                    "replicated_independently == true",
                    "replication_count >= min_replications",
                    "verifier_id != proposer_id"
                ]
            }
        ],
        "verdicts": ["promote", "rollback"],
        "protected_surfaces": DEFAULT_PROTECTED_SURFACES,
        "default_boundary": default_boundary,
        "default_boundary_sha256": default_boundary.sha256_digest()
    })
}

pub async fn run_argv(argv: &[String], _cwd: &Path) -> Result<()> {
    let mut full = Vec::with_capacity(argv.len() + 1);
    full.push("gen gate".to_string());
    full.extend_from_slice(argv);
    let cli = match GateCli::try_parse_from(full) {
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

fn load_boundary(path: Option<&Path>) -> Result<ImmutableBoundary> {
    match path {
        Some(p) => {
            let raw = std::fs::read_to_string(p)
                .with_context(|| format!("reading boundary {}", p.display()))?;
            let b: ImmutableBoundary = serde_json::from_str(&raw)
                .with_context(|| format!("parsing boundary {}", p.display()))?;
            b.validate()?;
            Ok(b)
        }
        None => Ok(ImmutableBoundary::strict_default()),
    }
}

fn load_candidate(path: &Path) -> Result<GateCandidate> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading candidate {}", path.display()))?;
    serde_json::from_str(&raw).with_context(|| format!("parsing candidate {}", path.display()))
}

pub fn run(cli: GateCli) -> Result<()> {
    match cli.command {
        GateSubcommand::Evaluate {
            candidate,
            boundary,
            out,
            fail_on_rollback,
            json: as_json,
        } => {
            let b = load_boundary(boundary.as_deref())?;
            let c = load_candidate(&candidate)?;
            let evaluator = StageGateEvaluator::new(b)?;
            let receipt = evaluator.evaluate(&c);

            if let Some(out_path) = out {
                if let Some(parent) = out_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                std::fs::write(&out_path, serde_json::to_string_pretty(&receipt)?)?;
            }

            if as_json {
                println!("{}", serde_json::to_string_pretty(&receipt)?);
            } else {
                println!(
                    "candidate={} domain={} verdict={} reasons={} receipt_sha256={}",
                    receipt.candidate_id,
                    receipt.domain,
                    receipt.verdict.as_str(),
                    receipt.reason_codes.len(),
                    &receipt.receipt_sha256[..16]
                );
                for code in &receipt.reason_codes {
                    println!("  reason: {code}");
                }
            }

            if fail_on_rollback && receipt.verdict == GateVerdict::Rollback {
                bail!(
                    "candidate '{}' rolled back ({})",
                    receipt.candidate_id,
                    receipt.reason_codes.join(", ")
                );
            }
            Ok(())
        }
        GateSubcommand::VerifyReceipt {
            receipt,
            candidate,
            boundary,
            json: as_json,
        } => {
            let raw = std::fs::read_to_string(&receipt)
                .with_context(|| format!("reading receipt {}", receipt.display()))?;
            let parsed: GateReceipt = serde_json::from_str(&raw)
                .with_context(|| format!("parsing receipt {}", receipt.display()))?;
            let binding_checked = if let Some(cand_path) = candidate.as_deref() {
                let b = load_boundary(boundary.as_deref())?;
                let c = load_candidate(cand_path)?;
                parsed.verify_against(&b, &c)?;
                true
            } else {
                parsed.verify_self()?;
                if let Some(b_path) = boundary.as_deref() {
                    let b = load_boundary(Some(b_path))?;
                    let b_digest = b.sha256_digest();
                    if b_digest != parsed.boundary_sha256 {
                        bail!(
                            "receipt boundary_sha256 mismatch: receipt has {}, boundary has {b_digest}",
                            parsed.boundary_sha256
                        );
                    }
                }
                false
            };

            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "verified": true,
                        "binding_checked": binding_checked,
                        "candidate_id": parsed.candidate_id,
                        "verdict": parsed.verdict,
                        "receipt_sha256": parsed.receipt_sha256
                    }))?
                );
            } else {
                println!(
                    "verified=true binding_checked={binding_checked} candidate={} verdict={} receipt_sha256={}",
                    parsed.candidate_id,
                    parsed.verdict.as_str(),
                    parsed.receipt_sha256
                );
            }
            Ok(())
        }
        GateSubcommand::Archive {
            store,
            candidate,
            boundary,
            out_receipt,
            fail_on_rollback,
            json: as_json,
        } => {
            let b = load_boundary(boundary.as_deref())?;
            let c = load_candidate(&candidate)?;
            let mut archive = QdArchive::load_or_default(&store)?;
            let check = archive.check_candidate_hypothesis(&c);

            if !check.is_allowed() {
                let payload = json!({
                    "blocked": true,
                    "candidate_id": c.candidate_id,
                    "domain": c.domain,
                    "hypothesis_fingerprint": c.canonical_hypothesis_fingerprint(),
                    "hypothesis_check": check
                });
                if as_json {
                    println!("{}", serde_json::to_string_pretty(&payload)?);
                } else {
                    println!(
                        "blocked=true candidate={} domain={} reason=already_falsified_without_new_evidence",
                        c.candidate_id, c.domain
                    );
                }
                if fail_on_rollback {
                    bail!(
                        "candidate '{}' blocked: hypothesis was previously falsified without new evidence",
                        c.candidate_id
                    );
                }
                return Ok(());
            }

            let evaluator = StageGateEvaluator::new(b)?;
            let receipt = evaluator.evaluate(&c);
            let update = archive.record_evaluation(&c, &receipt);
            archive.save(&store)?;

            if let Some(out_path) = out_receipt {
                if let Some(parent) = out_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                std::fs::write(&out_path, serde_json::to_string_pretty(&receipt)?)?;
            }

            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "blocked": false,
                        "hypothesis_check": check,
                        "receipt": receipt,
                        "archive_update": update
                    }))?
                );
            } else {
                println!(
                    "candidate={} domain={} verdict={} frontier_size={} ancestry_depth={} receipt_sha256={}",
                    update.candidate_id,
                    update.domain,
                    update.verdict.as_str(),
                    update.domain_frontier_size,
                    update.ancestry_depth,
                    &receipt.receipt_sha256[..16]
                );
            }

            if fail_on_rollback && receipt.verdict == GateVerdict::Rollback {
                bail!(
                    "candidate '{}' rolled back ({})",
                    receipt.candidate_id,
                    receipt.reason_codes.join(", ")
                );
            }
            Ok(())
        }
        GateSubcommand::Schema { json: _ } => {
            println!("{}", serde_json::to_string_pretty(&gate_schema())?);
            Ok(())
        }
    }
}
