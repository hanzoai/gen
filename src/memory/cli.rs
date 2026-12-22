//! CLI surface for `gen memory <subcommand>`:
//! commit, log, diff, checkout, revert, verify-dag, injections, compile-skill,
//! recall, verify-receipt, export-mif, import-mif, and status.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use clap::{Parser, Subcommand};

use super::*;

#[derive(Parser, Debug)]
#[command(
    name = "memory",
    about = "4-tier hierarchical memory coordinator (.mem commit DAG, quote-gated skills, signed recall receipts, MIF 1.0)"
)]
pub struct MemoryCli {
    /// Enable Tier 0 unlimited QSA token window
    #[arg(long, global = true)]
    pub qsa_unlimited_window: bool,
    /// Tier 0 QSA prefill chunk size in tokens (power of 2 in 256..=131072)
    #[arg(long, global = true, value_name = "TOKENS")]
    pub qsa_prefill_chunk: Option<usize>,
    /// Tier 1 Zen 8 / HMEM fast-state overlay artifact path
    #[arg(long, global = true, value_name = "FILE")]
    pub zen8_overlay: Option<PathBuf>,
    #[command(subcommand)]
    pub command: MemorySubcommand,
}

#[derive(Subcommand, Debug, Clone)]
pub enum MemorySubcommand {
    /// Inspect status across all 4 hierarchical memory tiers
    Status {
        #[arg(long)]
        json: bool,
    },
    /// Append an immutable content-addressed commit to Tier 2 `.mem` DAG
    Commit {
        /// Memory text content to commit
        content: String,
        /// Optional logical memory ID (auto-derived if omitted)
        #[arg(long)]
        id: Option<String>,
        /// Namespace / scope (default: project)
        #[arg(long, default_value = "project")]
        scope: String,
        /// Provenance tag (e.g. explicit_fact, user_correction, passing_test)
        #[arg(long, default_value = "explicit_fact")]
        provenance: String,
        /// Comma-separated tags
        #[arg(long, value_delimiter = ',')]
        tags: Vec<String>,
        #[arg(long)]
        json: bool,
    },
    /// Show verified commit history for a memory ID (or the entire `.mem` DAG)
    Log {
        /// Optional logical memory ID
        id: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Show line-level diff between two immutable commit hashes
    Diff {
        from_hash: String,
        to_hash: String,
        #[arg(long)]
        json: bool,
    },
    /// Checkout an immutable commit snapshot by commit hash (or unique prefix >= 8 chars)
    Checkout {
        commit_hash: String,
        #[arg(long)]
        json: bool,
    },
    /// Immutably revert a memory ID back to an earlier commit hash
    Revert {
        id: String,
        target_hash: String,
        #[arg(long)]
        json: bool,
    },
    /// Verify every commit hash and parent link in `.mem`
    VerifyDag {
        #[arg(long)]
        json: bool,
    },
    /// List recorded `session_memory_injections` provenance entries
    Injections {
        #[arg(long)]
        session_id: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Compile and store a Tier 3 semantic skill draft JSON through the verbatim-span quote gate
    CompileSkill {
        /// Path to CompiledSkillDraft JSON file
        draft_json: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Recall memories with an Ed25519 signed recall receipt (and optional Science Ledger payload)
    Recall {
        query: String,
        #[arg(long, default_value = "local")]
        principal: String,
        #[arg(long, default_value = "project")]
        namespace: String,
        #[arg(long, default_value_t = 10)]
        limit: usize,
        #[arg(long, value_delimiter = ',')]
        tags: Vec<String>,
        #[arg(long)]
        session_id: Option<String>,
        #[arg(long, default_value_t = 0)]
        turn_index: u64,
        /// Also include a Science Ledger (`/v1/research/runs`) JSON receipt under this study ID
        #[arg(long)]
        science_study: Option<String>,
        #[arg(long, default_value = "zen7")]
        model: String,
        #[arg(long)]
        json: bool,
    },
    /// Offline verify a saved RecallOutcome or SignedRecallReceipt JSON file
    VerifyReceipt {
        receipt_json: PathBuf,
        /// Optional trusted Ed25519 public key (base64 or 64-char hex); defaults to local project key
        #[arg(long)]
        pubkey: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Export `.mem` commits and compiled skills as a MIF 1.0 JSON-LD bundle
    ExportMif {
        /// Output JSON-LD file path (prints to stdout when omitted)
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long, default_value = "default")]
        namespace: String,
        #[arg(long)]
        zoo_bank: Option<String>,
        /// Allow unredacted vault export (disabled by default, fail-closed)
        #[arg(long)]
        unredacted_vault: bool,
    },
    /// Import a MIF 1.0 JSON-LD bundle into the local `.mem` commit DAG
    ImportMif {
        bundle_json: PathBuf,
        #[arg(long, default_value = "project")]
        scope: String,
        #[arg(long)]
        json: bool,
    },
}

/// Entry point invoked from `main.rs` (`gen memory ...`).
pub async fn run_argv(argv: &[String], cwd: &Path) -> Result<()> {
    let mut full = Vec::with_capacity(argv.len() + 1);
    full.push("memory".to_string());
    full.extend_from_slice(argv);
    let parsed = MemoryCli::try_parse_from(full)?;
    let out = execute(cwd, parsed)?;
    println!("{out}");
    Ok(())
}

/// Execute a parsed [`MemoryCli`] command against `project_root`.
pub fn execute(project_root: &Path, cli: MemoryCli) -> Result<String> {
    let mut coord = HierarchicalMemoryCoordinator::open(project_root)?.with_tier0(
        TokenWindowConfig {
            qsa_unlimited_window: cli.qsa_unlimited_window,
            qsa_prefill_chunk: cli.qsa_prefill_chunk,
        },
    )?;
    if let Some(overlay) = &cli.zen8_overlay {
        let boundary = FastStateBoundary::open_verified(overlay, None, None)?;
        coord = coord.with_tier1(boundary);
    }

    match cli.command {
        MemorySubcommand::Status { json } => {
            let st = coord.status()?;
            if json {
                Ok(serde_json::to_string_pretty(&st)?)
            } else {
                Ok(format!(
                    "Hierarchical Memory ({})\n  tier0: qsa_unlimited_window={}, prefill_chunk={:?}\n  tier1: {}\n  tier2: {} commits across {} memories (dag_valid={}), {} injections logged\n  tier3: {} verified semantic skills\n  recall_pubkey: {}",
                    st.project_root,
                    st.tier0_token_window.qsa_unlimited_window,
                    st.tier0_token_window.qsa_prefill_chunk,
                    st.tier1_fast_state
                        .as_ref()
                        .map(|b| format!("{:?} ({})", b.kind, &b.artifact_sha256[..12]))
                        .unwrap_or_else(|| "none".to_string()),
                    st.tier2_dag.total_commits,
                    st.tier2_dag.unique_memories,
                    st.tier2_dag.valid,
                    st.tier2_injections_logged,
                    st.tier3_compiled_skills,
                    st.recall_signer_public_key,
                ))
            }
        }
        MemorySubcommand::Commit {
            content,
            id,
            scope,
            provenance,
            tags,
            json,
        } => {
            let c = coord.commit_episode(id.as_deref(), &content, &scope, &provenance, tags)?;
            if json {
                Ok(serde_json::to_string_pretty(&c)?)
            } else {
                Ok(format!("{} v{} {}", c.id, c.version, c.commit_hash))
            }
        }
        MemorySubcommand::Log { id, json } => {
            let commits = coord.dag().log(id.as_deref())?;
            if json {
                Ok(serde_json::to_string_pretty(&commits)?)
            } else {
                Ok(commits
                    .iter()
                    .map(|c| format!("{} v{} {} {}", c.id, c.version, &c.commit_hash[..12], c.ts))
                    .collect::<Vec<_>>()
                    .join("\n"))
            }
        }
        MemorySubcommand::Diff {
            from_hash,
            to_hash,
            json,
        } => {
            let d = coord.dag().diff(&from_hash, &to_hash)?;
            if json {
                Ok(serde_json::to_string_pretty(&d)?)
            } else {
                Ok(d.unified)
            }
        }
        MemorySubcommand::Checkout { commit_hash, json } => {
            let c = coord.dag().checkout(&commit_hash)?;
            if json {
                Ok(serde_json::to_string_pretty(&c)?)
            } else {
                Ok(c.content)
            }
        }
        MemorySubcommand::Revert {
            id,
            target_hash,
            json,
        } => {
            let c = coord.dag().revert(&id, &target_hash)?;
            if json {
                Ok(serde_json::to_string_pretty(&c)?)
            } else {
                Ok(format!(
                    "reverted {} -> v{} {} (from {})",
                    c.id,
                    c.version,
                    c.commit_hash,
                    c.reverted_from.as_deref().unwrap_or("")
                ))
            }
        }
        MemorySubcommand::VerifyDag { json } => {
            let report = coord.dag().verify_dag()?;
            if !report.valid && !json {
                bail!("DAG verification failed: {}", report.errors.join("; "));
            }
            if json {
                Ok(serde_json::to_string_pretty(&report)?)
            } else {
                Ok(format!(
                    "OK: {} commits across {} memories verified",
                    report.total_commits, report.unique_memories
                ))
            }
        }
        MemorySubcommand::Injections { session_id, json } => {
            let rows = coord.dag().list_injections(session_id.as_deref())?;
            if json {
                Ok(serde_json::to_string_pretty(&rows)?)
            } else {
                Ok(format!("{} session_memory_injections records", rows.len()))
            }
        }
        MemorySubcommand::CompileSkill { draft_json, json } => {
            let raw = std::fs::read_to_string(&draft_json)
                .with_context(|| format!("reading {}", draft_json.display()))?;
            let draft: CompiledSkillDraft = serde_json::from_str(&raw)?;
            let skill = coord.compile_skill(&draft)?;
            if json {
                Ok(serde_json::to_string_pretty(&skill)?)
            } else {
                Ok(format!(
                    "compiled {} ({}, {} verified claims)",
                    skill.id,
                    skill.slug,
                    skill.claims.len()
                ))
            }
        }
        MemorySubcommand::Recall {
            query,
            principal,
            namespace,
            limit,
            tags,
            session_id,
            turn_index,
            science_study,
            model,
            json,
        } => {
            let outcome = coord.recall_with_receipt(
                &principal,
                &query,
                &namespace,
                tags,
                limit,
                session_id.as_deref(),
                turn_index,
            )?;
            if json || science_study.is_some() {
                let mut val = serde_json::to_value(&outcome)?;
                if let Some(study) = science_study {
                    val["science_ledger_receipt"] =
                        outcome.receipt.to_science_ledger_receipt(&study, &model);
                }
                Ok(serde_json::to_string_pretty(&val)?)
            } else {
                Ok(format!(
                    "recalled {} items (receipt {})",
                    outcome.memories.len(),
                    outcome.receipt.payload.receipt_id
                ))
            }
        }
        MemorySubcommand::VerifyReceipt {
            receipt_json,
            pubkey,
            json,
        } => {
            let raw = std::fs::read_to_string(&receipt_json)
                .with_context(|| format!("reading {}", receipt_json.display()))?;
            let trusted_bytes = match pubkey {
                Some(k) => decode_pubkey(&k)?,
                None => coord.signer().public_key_bytes().to_vec(),
            };
            let verification = if let Ok(outcome) = serde_json::from_str::<RecallOutcome>(&raw) {
                let expected: Vec<RecallReceiptEntry> = outcome
                    .memories
                    .iter()
                    .map(|m| RecallReceiptEntry {
                        rank: m.rank,
                        memory_id: m.memory_id.clone(),
                        commit_hash: m.commit_hash.clone(),
                        content_sha256: m.content_sha256.clone(),
                        score: m.score,
                    })
                    .collect();
                verify_recall_receipt(
                    &outcome.receipt,
                    &trusted_bytes,
                    Some(&expected),
                    Some(&outcome.request),
                )
            } else {
                let rcpt: SignedRecallReceipt = serde_json::from_str(&raw)?;
                verify_recall_receipt(&rcpt, &trusted_bytes, None, None)
            };
            if json {
                Ok(serde_json::to_string_pretty(&verification)?)
            } else if verification.valid {
                Ok("VALID recall receipt".to_string())
            } else {
                bail!("INVALID recall receipt: {}", verification.reasons.join(", "))
            }
        }
        MemorySubcommand::ExportMif {
            out,
            namespace,
            zoo_bank,
            unredacted_vault,
        } => {
            let bundle = coord.export_mif(&namespace, zoo_bank.as_deref(), !unredacted_vault)?;
            let serialized = serde_json::to_string_pretty(&bundle)?;
            if let Some(path) = out {
                std::fs::write(&path, &serialized)
                    .with_context(|| format!("writing {}", path.display()))?;
                Ok(format!(
                    "exported {} MIF 1.0 concepts to {}",
                    bundle.concept_count,
                    path.display()
                ))
            } else {
                Ok(serialized)
            }
        }
        MemorySubcommand::ImportMif {
            bundle_json,
            scope,
            json,
        } => {
            let raw = std::fs::read_to_string(&bundle_json)
                .with_context(|| format!("reading {}", bundle_json.display()))?;
            let bundle: MifBundle = serde_json::from_str(&raw)?;
            let report = coord.import_mif(&bundle, &scope)?;
            if json {
                Ok(serde_json::to_string_pretty(&report)?)
            } else {
                Ok(format!(
                    "imported {} MIF 1.0 concepts ({} vault-redacted skipped)",
                    report.imported, report.skipped_vault_redacted
                ))
            }
        }
    }
}

fn decode_pubkey(raw: &str) -> Result<Vec<u8>> {
    let trimmed = raw.trim();
    if trimmed.len() == 64 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        let mut out = Vec::with_capacity(32);
        for chunk in trimmed.as_bytes().as_chunks::<2>().0 {
            let hex_pair = std::str::from_utf8(chunk)?;
            out.push(u8::from_str_radix(hex_pair, 16)?);
        }
        return Ok(out);
    }
    B64.decode(trimmed)
        .context("decoding Ed25519 public key (expected 64-char hex or standard base64)")
}
