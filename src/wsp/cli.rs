//! CLI surface for `gen wsp`:
//! - `gen wsp inspect`
//! - `gen wsp diagnose`
//! - `gen wsp edit`
//! - `gen wsp rollback`
//! - `gen wsp schema` (emits canonical MCP tool JSON for all 12 WSP primitives)

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use serde_json::{json, Value};

use super::diagnostics::{
    analytical_scale_migrate, block_2_4_obs_prune, dead_neuron_certify_prune,
    rope_positional_kernel, weight_oracle_diagnostics, QuantFormat,
};
use super::guard::{inspect_delta_patch, AtomicRollbackStore, DeltaPatch, DeltaPatchPolicy};
use super::math::Matrix;
use super::primitives::{
    contrast_residual_profile_from_file, dominant_layer_prefix, gdn_timescale_tune,
    linearized_swiglu_steer, moe_expert_attribute_and_shard, nullspace_projected_edit,
    residual_rank1_edit, GdnTimescaleConfig,
};

#[derive(Parser, Debug)]
#[command(
    name = "wsp",
    about = "Native Rust Weight-Space Programming (12 model-agnostic primitives, zero Python)"
)]
pub struct WspCli {
    #[command(subcommand)]
    pub command: WspSubcommand,
}

#[derive(Subcommand, Debug, Clone)]
pub enum WspSubcommand {
    /// Inspect a delta patch JSON against the fail-closed WSP policy (or resolve dominant layer prefix)
    Inspect {
        /// Path to a DeltaPatch JSON file
        #[arg(long)]
        patch: Option<PathBuf>,
        /// Path to a JSON array of tensor names to resolve dominant layer prefix
        #[arg(long)]
        tensors: Option<PathBuf>,
        /// Maximum tensors allowed in a patch
        #[arg(long, default_value_t = 2)]
        max_tensors: usize,
        /// Maximum relative Frobenius norm ratio (default 0.0035 = 0.35%)
        #[arg(long, default_value_t = 0.0035)]
        max_rel_frob: f64,
        /// Maximum alignment null-space leak (default 1e-6)
        #[arg(long, default_value_t = 1e-6)]
        max_calign_leak: f64,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Run the 17-question Oxford arXiv:2610.07334 static Weight Oracle + 200σ outlier localization
    Diagnose {
        /// Path to a Matrix JSON file (`{rows, cols, data}`)
        #[arg(long)]
        matrix: Option<PathBuf>,
        /// Path to single-file activations JSON for contrastive residual profiling
        #[arg(long)]
        activations: Option<PathBuf>,
        /// Target text delimiter for partitioning single-file activations
        #[arg(long)]
        target_text: Option<String>,
        /// Outlier robust-sigma threshold (default 200.0)
        #[arg(long, default_value_t = 200.0)]
        sigma_threshold: f64,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Execute a native Rust weight-space edit primitive from a JSON spec
    Edit {
        /// Primitive operation: rank1 | swiglu | nullspace | gdn | moe | scale-migrate | ibp-prune | obs-2-4 | rope
        #[arg(long)]
        op: String,
        /// Path to operation input JSON
        #[arg(long)]
        input: PathBuf,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Verify and restore an atomic SHA-256 weight snapshot from a rollback directory
    Rollback {
        /// Rollback snapshot directory containing `<revision>.json`
        #[arg(long)]
        store_dir: PathBuf,
        /// Target revision ID to restore and verify
        #[arg(long)]
        revision: String,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Emit canonical MCP tool JSON schema covering all 12 WSP primitives
    Schema {
        /// Pretty-print JSON output (default true)
        #[arg(long, default_value_t = true)]
        pretty: bool,
    },
}

/// Canonical MCP tool definitions for all 12 Weight-Space Programming primitives.
pub fn mcp_tool_schemas() -> Value {
    json!({
        "protocol": "mcp/2025-03-26",
        "namespace": "wsp",
        "runtime": "native-rust",
        "tools": [
            {
                "name": "wsp.dominant_layer_prefix",
                "description": "Resolve dominant transformer backbone layer prefix while ignoring auxiliary mtp.*/visual.*/head tensors.",
                "inputSchema": {
                    "type": "object",
                    "required": ["tensor_names"],
                    "properties": {
                        "tensor_names": { "type": "array", "items": { "type": "string" } }
                    }
                }
            },
            {
                "name": "wsp.contrast_residual_profile",
                "description": "Compute per-layer difference-in-means contrast directions, SNR, and Fisher separability from single-file activations with optional --target-text delimiter.",
                "inputSchema": {
                    "type": "object",
                    "required": ["activations_path"],
                    "properties": {
                        "activations_path": { "type": "string" },
                        "target_text": { "type": "string" }
                    }
                }
            },
            {
                "name": "wsp.residual_rank1_edit",
                "description": "Apply rank-1 residual projection edit W' = W - alpha * u * u^T * W or linearized SwiGLU steer W_up + alpha * u * v^T.",
                "inputSchema": {
                    "type": "object",
                    "required": ["weights", "u", "alpha"],
                    "properties": {
                        "weights": { "type": "object" },
                        "u": { "type": "array", "items": { "type": "number" } },
                        "v": { "type": "array", "items": { "type": "number" } },
                        "alpha": { "type": "number" }
                    }
                }
            },
            {
                "name": "wsp.nullspace_projected_edit",
                "description": "Project delta onto P_null(C_align) = I - U_align U_align^T with optional Fisher diagonal preconditioning (max_calign_leak < 1e-12).",
                "inputSchema": {
                    "type": "object",
                    "required": ["weights", "raw_delta", "c_align_cols"],
                    "properties": {
                        "weights": { "type": "object" },
                        "raw_delta": { "type": "object" },
                        "c_align_cols": { "type": "array", "items": { "type": "array", "items": { "type": "number" } } },
                        "fisher_diag": { "type": "array", "items": { "type": "number" } }
                    }
                }
            },
            {
                "name": "wsp.gdn_timescale_tune",
                "description": "Bounded dt_bias / A_log decay timescale tuning for hybrid linear-attention / GDN layers.",
                "inputSchema": {
                    "type": "object",
                    "required": ["dt_bias", "a_log"],
                    "properties": {
                        "dt_bias": { "type": "array", "items": { "type": "number" } },
                        "a_log": { "type": "array", "items": { "type": "number" } },
                        "target_horizon_tokens": { "type": "number" }
                    }
                }
            },
            {
                "name": "wsp.moe_expert_attribute_and_shard",
                "description": "Top-k MoE expert attribution plus orthogonal expert-sharded null-space edit capacity math.",
                "inputSchema": {
                    "type": "object",
                    "required": ["router_logits", "top_k", "hidden_dim", "alignment_subspace_rank"],
                    "properties": {
                        "router_logits": { "type": "object" },
                        "top_k": { "type": "integer", "minimum": 1 },
                        "hidden_dim": { "type": "integer", "minimum": 1 },
                        "alignment_subspace_rank": { "type": "integer", "minimum": 0 }
                    }
                }
            },
            {
                "name": "wsp.weight_oracle_diagnostics",
                "description": "Oxford arXiv:2610.07334 17-question static spectral/pathology/backdoor suite + 200-sigma outlier localization.",
                "inputSchema": {
                    "type": "object",
                    "required": ["matrix"],
                    "properties": {
                        "matrix": { "type": "object" },
                        "sigma_threshold": { "type": "number", "default": 200.0 }
                    }
                }
            },
            {
                "name": "wsp.analytical_scale_migrate",
                "description": "SmoothQuant analytical scale migration for INT8/INT6/FP4 quantization.",
                "inputSchema": {
                    "type": "object",
                    "required": ["weights", "activations", "alpha", "format"],
                    "properties": {
                        "weights": { "type": "object" },
                        "activations": { "type": "object" },
                        "alpha": { "type": "number" },
                        "format": { "type": "string", "enum": ["int8", "int6", "fp4"] }
                    }
                }
            },
            {
                "name": "wsp.dead_neuron_certify_prune",
                "description": "IBP/CROWN interval-bound certified dead-unit pruning with exact 0.0 functional error.",
                "inputSchema": {
                    "type": "object",
                    "required": ["w1", "b1", "w2", "x_min", "x_max"],
                    "properties": {
                        "w1": { "type": "object" },
                        "b1": { "type": "array", "items": { "type": "number" } },
                        "w2": { "type": "object" },
                        "x_min": { "type": "array", "items": { "type": "number" } },
                        "x_max": { "type": "array", "items": { "type": "number" } }
                    }
                }
            },
            {
                "name": "wsp.block_2_4_obs_prune",
                "description": "2:4 structured Optimal Brain Surgeon pruning with exact 4x4 Hessian compensation.",
                "inputSchema": {
                    "type": "object",
                    "required": ["weights", "calibration_x"],
                    "properties": {
                        "weights": { "type": "object" },
                        "calibration_x": { "type": "object" },
                        "ridge": { "type": "number", "default": 1e-4 }
                    }
                }
            },
            {
                "name": "wsp.rope_positional_kernel",
                "description": "RoPE/QSA frequency band, attention-sink channel, and aliasing forensics.",
                "inputSchema": {
                    "type": "object",
                    "required": ["head_dim", "base_theta", "max_context_len", "q_head", "k_head"],
                    "properties": {
                        "head_dim": { "type": "integer" },
                        "base_theta": { "type": "number" },
                        "max_context_len": { "type": "integer" },
                        "q_head": { "type": "array", "items": { "type": "number" } },
                        "k_head": { "type": "array", "items": { "type": "number" } }
                    }
                }
            },
            {
                "name": "wsp.inspect_delta_patch_and_rollback",
                "description": "Fail-closed delta-patch safety inspector (NaN/Inf/forbidden/scalar-rescale/duplicate/calign_leak<1e-6) + <1ms SHA-256 AtomicRollbackStore.",
                "inputSchema": {
                    "type": "object",
                    "required": ["patch"],
                    "properties": {
                        "patch": { "type": "object" },
                        "policy": { "type": "object" }
                    }
                }
            }
        ]
    })
}

pub async fn run_argv(argv: &[String], _cwd: &Path) -> Result<()> {
    let mut full = Vec::with_capacity(argv.len() + 1);
    full.push("hanzo wsp".to_string());
    full.extend_from_slice(argv);
    let cli = match WspCli::try_parse_from(full) {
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

pub fn run(cli: WspCli) -> Result<()> {
    match cli.command {
        WspSubcommand::Inspect {
            patch,
            tensors,
            max_tensors,
            max_rel_frob,
            max_calign_leak,
            json: as_json,
        } => {
            if let Some(tpath) = tensors {
                let raw = std::fs::read_to_string(&tpath)
                    .with_context(|| format!("reading tensor list {}", tpath.display()))?;
                let names: Vec<String> = serde_json::from_str(&raw)?;
                let dom = dominant_layer_prefix(&names)?;
                if as_json {
                    println!("{}", serde_json::to_string_pretty(&dom)?);
                } else {
                    println!(
                        "dominant_prefix={} layers={} ({}..={}) ignored_aux={}",
                        dom.prefix,
                        dom.layer_count,
                        dom.min_layer,
                        dom.max_layer,
                        dom.ignored_auxiliary_count
                    );
                }
                return Ok(());
            }
            let Some(ppath) = patch else {
                bail!("provide either --patch <delta.json> or --tensors <names.json>");
            };
            let raw = std::fs::read_to_string(&ppath)
                .with_context(|| format!("reading delta patch {}", ppath.display()))?;
            let delta_patch: DeltaPatch = serde_json::from_str(&raw)?;
            let policy = DeltaPatchPolicy {
                max_tensors,
                max_rel_frob,
                max_calign_leak,
                ..DeltaPatchPolicy::default()
            };
            let report = inspect_delta_patch(&delta_patch, &policy);
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "patch={} accepted={} tensors={} max_rel_frob={:.6} max_leak={:.3e}",
                    report.patch_id,
                    report.accepted,
                    report.tensor_count,
                    report.max_observed_rel_frob,
                    report.max_observed_calign_leak
                );
                for v in &report.violations {
                    println!("  violation: {v}");
                }
            }
            if !report.accepted {
                bail!("delta patch failed inspection gate");
            }
            Ok(())
        }
        WspSubcommand::Diagnose {
            matrix,
            activations,
            target_text,
            sigma_threshold,
            json: as_json,
        } => {
            if let Some(apath) = activations {
                let prof = contrast_residual_profile_from_file(&apath, target_text.as_deref())?;
                if as_json {
                    println!("{}", serde_json::to_string_pretty(&prof)?);
                } else {
                    println!(
                        "peak_layer={} peak_snr={:.3} matched_pos={} matched_neg={}",
                        prof.peak_layer, prof.peak_snr, prof.matched_positive, prof.matched_negative
                    );
                }
                return Ok(());
            }
            let mat = if let Some(mpath) = matrix {
                let raw = std::fs::read_to_string(&mpath)
                    .with_context(|| format!("reading matrix {}", mpath.display()))?;
                serde_json::from_str::<Matrix>(&raw)?
            } else {
                // Deterministic healthy 16x16 self-diagnostic matrix when no path provided.
                let mut m = Matrix::zeros(16, 16);
                for r in 0..16 {
                    for c in 0..16 {
                        let v = ((r * 7 + c * 13) as f64).sin() * 0.05;
                        m.set(r, c, v);
                    }
                }
                m
            };
            let report = weight_oracle_diagnostics(&mat, sigma_threshold)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "{}: {}/{} passed (health={:.1}%), outliers_200sigma={}",
                    report.reference,
                    report.passed_count,
                    report.total_questions,
                    report.health_score * 100.0,
                    report.outliers_200sigma.len()
                );
            }
            Ok(())
        }
        WspSubcommand::Edit { op, input, json: _ } => {
            let raw = std::fs::read_to_string(&input)
                .with_context(|| format!("reading edit input {}", input.display()))?;
            let val: Value = serde_json::from_str(&raw)?;
            let out = dispatch_edit_op(&op, &val)?;
            println!("{}", serde_json::to_string_pretty(&out)?);
            Ok(())
        }
        WspSubcommand::Rollback {
            store_dir,
            revision,
            json: as_json,
        } => {
            let snap_path = store_dir.join(format!("{revision}.json"));
            let snap = AtomicRollbackStore::load_snapshot_from_disk(&snap_path)?;
            let mut verified = AtomicRollbackStore::new(snap.revision_id.clone(), snap.tensors.clone());
            let receipt = verified.rollback_to(&revision)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&receipt)?);
            } else {
                println!(
                    "restored={} sha256={} tensors={} elapsed={}us",
                    receipt.restored_revision,
                    receipt.verified_sha256,
                    receipt.tensor_count,
                    receipt.elapsed_micros
                );
            }
            Ok(())
        }
        WspSubcommand::Schema { pretty } => {
            let schema = mcp_tool_schemas();
            if pretty {
                println!("{}", serde_json::to_string_pretty(&schema)?);
            } else {
                println!("{}", serde_json::to_string(&schema)?);
            }
            Ok(())
        }
    }
}

fn dispatch_edit_op(op: &str, v: &Value) -> Result<Value> {
    match op {
        "rank1" => {
            let w: Matrix = serde_json::from_value(v["weights"].clone())?;
            let u: Vec<f64> = serde_json::from_value(v["u"].clone())?;
            let alpha = v["alpha"].as_f64().unwrap_or(1.0);
            Ok(serde_json::to_value(residual_rank1_edit(&w, &u, alpha)?)?)
        }
        "swiglu" => {
            let w: Matrix = serde_json::from_value(v["w_up"].clone())?;
            let u: Vec<f64> = serde_json::from_value(v["u"].clone())?;
            let vv: Vec<f64> = serde_json::from_value(v["v"].clone())?;
            let alpha = v["alpha"].as_f64().unwrap_or(1.0);
            Ok(serde_json::to_value(linearized_swiglu_steer(
                &w, &u, &vv, alpha, None, None,
            )?)?)
        }
        "nullspace" => {
            let w: Matrix = serde_json::from_value(v["weights"].clone())?;
            let delta: Matrix = serde_json::from_value(v["raw_delta"].clone())?;
            let c_align: Vec<Vec<f64>> = serde_json::from_value(v["c_align_cols"].clone())?;
            let fisher: Option<Vec<f64>> = v
                .get("fisher_diag")
                .and_then(|f| serde_json::from_value(f.clone()).ok());
            Ok(serde_json::to_value(nullspace_projected_edit(
                &w,
                &delta,
                &c_align,
                fisher.as_deref(),
            )?)?)
        }
        "gdn" => {
            let dt: Vec<f64> = serde_json::from_value(v["dt_bias"].clone())?;
            let al: Vec<f64> = serde_json::from_value(v["a_log"].clone())?;
            let cfg: GdnTimescaleConfig = v
                .get("config")
                .and_then(|c| serde_json::from_value(c.clone()).ok())
                .unwrap_or_default();
            Ok(serde_json::to_value(gdn_timescale_tune(&dt, &al, &cfg)?)?)
        }
        "moe" => {
            let logits: Matrix = serde_json::from_value(v["router_logits"].clone())?;
            let top_k = v["top_k"].as_u64().unwrap_or(2) as usize;
            let hidden_dim = v["hidden_dim"].as_u64().unwrap_or(1024) as usize;
            let rank = v["alignment_subspace_rank"].as_u64().unwrap_or(64) as usize;
            Ok(serde_json::to_value(moe_expert_attribute_and_shard(
                &logits, top_k, hidden_dim, rank,
            )?)?)
        }
        "scale-migrate" => {
            let w: Matrix = serde_json::from_value(v["weights"].clone())?;
            let x: Matrix = serde_json::from_value(v["activations"].clone())?;
            let alpha = v["alpha"].as_f64().unwrap_or(0.5);
            let fmt: QuantFormat = serde_json::from_value(v["format"].clone())?;
            Ok(serde_json::to_value(analytical_scale_migrate(
                &w, &x, alpha, fmt,
            )?)?)
        }
        "ibp-prune" => {
            let w1: Matrix = serde_json::from_value(v["w1"].clone())?;
            let b1: Vec<f64> = serde_json::from_value(v["b1"].clone())?;
            let w2: Matrix = serde_json::from_value(v["w2"].clone())?;
            let x_min: Vec<f64> = serde_json::from_value(v["x_min"].clone())?;
            let x_max: Vec<f64> = serde_json::from_value(v["x_max"].clone())?;
            Ok(serde_json::to_value(dead_neuron_certify_prune(
                &w1, &b1, &w2, &x_min, &x_max,
            )?)?)
        }
        "obs-2-4" => {
            let w: Matrix = serde_json::from_value(v["weights"].clone())?;
            let x: Matrix = serde_json::from_value(v["calibration_x"].clone())?;
            let ridge = v["ridge"].as_f64().unwrap_or(1e-4);
            Ok(serde_json::to_value(block_2_4_obs_prune(&w, &x, ridge)?)?)
        }
        "rope" => {
            let head_dim = v["head_dim"].as_u64().unwrap_or(64) as usize;
            let base_theta = v["base_theta"].as_f64().unwrap_or(10_000.0);
            let max_ctx = v["max_context_len"].as_u64().unwrap_or(4096) as usize;
            let q: Vec<f64> = serde_json::from_value(v["q_head"].clone())?;
            let k: Vec<f64> = serde_json::from_value(v["k_head"].clone())?;
            Ok(serde_json::to_value(rope_positional_kernel(
                head_dim, base_theta, max_ctx, &q, &k,
            )?)?)
        }
        other => bail!("unsupported wsp edit op '{other}'"),
    }
}
