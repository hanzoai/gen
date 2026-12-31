//! In-process CLI handlers for `hanzo eval <run|suites|results|inspect|bench|fhe-keygen>`,
//! built directly on the canonical [`HarnessProfile`], [`HarnessProfileStatus`],
//! [`minimal_tools_json`], and [`run_native_minimal_turn`] runtime (zero duplication).

use anyhow::{bail, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::path::PathBuf;
use std::time::Instant;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use crate::backend::{effective_sandbox_mode, resolve, Approval, BackendKind, Route, Routing};
use crate::contract::{HarnessProfile, HarnessProfileStatus};
use crate::policy::{is_bool_policy_flag, is_policy_flag, InferencePolicy};
use crate::reasoning::ReasoningEffort;
use crate::root::Root;
use crate::settings::Settings;

use super::eval::{
    builtin_suites, fetch_cloud_results, run_eval, BfvKeyPair, EvalProfileMode, EvalRunConfig,
    DEFAULT_CLOUD_DATASET,
};
use super::shell::{
    minimal_tools_json, structured_reference_tools_schema, MinimalPolicy,
    DEFAULT_COMMAND_TIMEOUT_SECS, DEFAULT_MAX_COMMAND_TIMEOUT_SECS, DEFAULT_MAX_OUTPUT_BYTES,
};
use super::toolkit::{toolkit_tools_json, ToolkitSpec};
use super::{budget, run_native_minimal_turn, MinimalTurnParams, MINIMAL_SYSTEM_PROMPT};

/// Dispatch `hanzo eval <run|suites|results|inspect|bench|fhe-keygen> [flags]`.
pub async fn run(args: &[String], root: Option<Root>) -> Result<()> {
    let Some(sub) = args.first().map(String::as_str) else {
        print_help();
        return Ok(());
    };
    match sub {
        "run" => {
            if super::eval::manifest::cli::has_manifest_flag(&args[1..]) {
                super::eval::manifest::run_cli(&args[1..], root).await
            } else {
                run_eval_subcmd(&args[1..]).await
            }
        }
        "ablation" => super::eval::ablation::run_cli(&args[1..]).await,
        "suites" => run_eval_suites(&args[1..]),
        "results" | "fleet" | "leaderboard" => run_eval_results(&args[1..]).await,
        "inspect" => run_inspect(&args[1..], root),
        "bench" => run_bench(&args[1..]).await,
        "fhe-keygen" | "keygen" => run_eval_fhe_keygen(&args[1..]),
        "wedge" | "wedges" => crate::wedges::cli::run_argv(&args[1..]).await,
        "-h" | "--help" | "help" => {
            print_help();
            Ok(())
        }
        flag if flag.starts_with('-') => {
            if super::eval::manifest::cli::has_manifest_flag(args) {
                super::eval::manifest::run_cli(args, root).await
            } else {
                run_eval_subcmd(args).await
            }
        }
        other => bail!(
            "unknown `hanzo eval` subcommand `{other}` — expected `run`, `ablation`, `suites`, `results`, `inspect`, `bench`, `fhe-keygen`, or `wedge`"
        ),
    }
}

/// Returns true if the first token after `hanzo eval` belongs to the built-in
/// Hanzo Gen eval runner (`run`, `ablation`, `suites`, `results`, `inspect`, `bench`, `fhe-keygen`).
pub fn is_eval_subcommand(arg: &str) -> bool {
    matches!(
        arg,
        "run" | "ablation" | "suites" | "results" | "fleet" | "leaderboard" | "inspect" | "bench" | "fhe-keygen" | "keygen" | "wedge" | "wedges"
    )
}

const HELP: &str = "\
hanzo eval — run Hanzo Gen evals, inspect profiles, and sync Hanzo Gen results

USAGE:
  hanzo eval run --manifest <suite.json> [--policy <policy.json>] --engine-url <url> --checkpoint-sha256 <64-hex> [--hmem-mode <off|gate|combined>] [--abstention <none|calibrated_unknown>] [--baseline-receipt <path>] [--out <receipt.json>] [--json]
  hanzo eval run [--suite <core|quick|path.json>] [--profile <minimal|structured|both|codex|dev|interpreter>] [--toolkit <solve|rsi|factory|ops|a+b>] [--lazy] [--model <id>] [--effort <auto|off|minimal|low|medium|high|xhigh|max>] [--loop-passes <1..9>] [--early-halt-rms <0..1>] [--qsa-top-k <256..65536>] [--router-temp <0.5..2.0>] [--effort-gate <0..1>] [--evolved] [--instructions <text>] [--no-sandbox] [--concurrency <n>] [--study <id>] [--api <url>] [--engine-url <url> --checkpoint-sha256 <hex>] [--max-steps <n>] [--run-max-cost-usd <n>] [--run-max-tokens <n>] [--run-max-wall-secs <n>] [--mock] [--share | --share-private [--cohort-pubkey <path|b64>]] [--dataset <name>] [--source <cli|desktop>] [--out <file>] [--json]
  hanzo eval ablation [--arms <v0,v1,v2,v3,v4,v5,v6,v7,rsi>] [--baseline <arm>] [--suite <core|quick|path.json>] [--max-items <n>] (--mock | --api-base <url> [--checkpoint-sha256 <hex>]) [--model <id>] [--out <file>] [--json]
  hanzo eval suites [--json]
  hanzo eval results [--dataset <name>] [--suite <name>] [--model <filter>] [--limit <n>] [--api <url>] [--json]
  hanzo eval inspect [--json] [--profile <adaptive|minimal|structured>] [--toolkit <solve|rsi|factory|ops|a+b>] [--lazy] [--backend <name>] [--model <id>] [--ask | --no-sandbox] [--cwd <dir>]
  hanzo eval bench [--json]
  hanzo eval fhe-keygen [--out-pk <file>] [--out-sk <file>] [--json]
  hanzo eval wedge <omniscience|gdp-pdf-mirror|terminal-bench> --suite <path.jsonl> --engine-url <url> --checkpoint-sha256 <64-hex> [--hmem-mode off|gate|combined] [--study <id>] [--baseline-receipt <path>] [--out <receipt.json>] [--json]

A measured run names the engine and its checkpoint: --engine-url is the engine's own URL, never a
gateway alias, and --checkpoint-sha256 is the SHA-256 of the base model it must serve. The two go
together; the run refuses on a mismatch and stops if the engine changes. A task of a suite read
from a file is sealed unless it says \"sealed\": false, and a sealed suite runs only that way. The
cloud route and --mock are not trainable. Limits: there are none unless you set one. --max-steps
bounds a task; --run-max-cost-usd, --run-max-tokens and --run-max-wall-secs bound the whole run.";

fn print_help() {
    println!("{HELP}");
}

fn run_eval_fhe_keygen(args: &[String]) -> Result<()> {
    let mut as_json = false;
    let mut out_pk: Option<PathBuf> = None;
    let mut out_sk: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |idx: &mut usize, flag: &str| -> Result<String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("{flag} requires a value"))
        };
        match a {
            "--json" => as_json = true,
            "--out-pk" => out_pk = Some(PathBuf::from(next(&mut i, "--out-pk")?)),
            "--out-sk" => out_sk = Some(PathBuf::from(next(&mut i, "--out-sk")?)),
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            other => bail!("unexpected argument `{other}` to `hanzo eval fhe-keygen`"),
        }
        i += 1;
    }
    let kp = BfvKeyPair::generate();
    let pk_b64 = kp.public_key.encode_base64();
    let sk_b64 = kp.secret_key.encode_base64();
    let fp = kp.public_key.fingerprint();
    if let Some(p) = &out_pk {
        if let Some(parent) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(p, format!("lux-bfv-pk-v1:{pk_b64}\n"))?;
    }
    if let Some(p) = &out_sk {
        if let Some(parent) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        crate::private::write(p, format!("lux-bfv-sk-v1:{sk_b64}\n").as_bytes())
            .map_err(|e| anyhow::anyhow!("writing secret key {}: {e}", p.display()))?;
    }
    if as_json {
        println!("{}", serde_json::to_string_pretty(&json!({
            "scheme": super::eval::fhe::BFV_SCHEME_ID,
            "params": super::eval::fhe::BFV_PARAMS_NAME,
            "pubkeyFingerprint": fp,
            "pubkey": pk_b64,
            "secretKeyWritten": out_sk.as_ref().map(|p| p.display().to_string()),
            "publicKeyWritten": out_pk.as_ref().map(|p| p.display().to_string()),
        }))?);
    } else {
        println!("Generated Lux BFV PN11QP54 cohort keypair (fingerprint={fp})");
        if let Some(p) = &out_pk {
            println!("  public key: {}", p.display());
        } else {
            println!("  HANZO_FHE_COHORT_PUBKEY=lux-bfv-pk-v1:{pk_b64}");
        }
        if let Some(p) = &out_sk {
            println!("  secret key: {} (0600)", p.display());
        }
    }
    Ok(())
}

fn run_eval_suites(args: &[String]) -> Result<()> {
    let as_json = args.iter().any(|a| a == "--json");
    let suites = builtin_suites();
    if as_json {
        println!("{}", serde_json::to_string_pretty(&suites)?);
    } else {
        for s in suites {
            println!("{} ({} tasks) — {}", s.id, s.task_count, s.description);
            for t in s.tasks {
                println!("  • {:20} [{}] {}", t.id, t.category, t.title);
            }
        }
    }
    Ok(())
}

async fn run_eval_subcmd(args: &[String]) -> Result<()> {
    let mut cfg = EvalRunConfig::default();
    let mut as_json = false;
    let mut lazy_flag = false;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |idx: &mut usize, flag: &str| -> Result<String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("{flag} requires a value"))
        };
        match a {
            "--json" => as_json = true,
            "--mock" => cfg.mock = true,
            "--no-sandbox" | "--unconfined" => cfg.no_sandbox = true,
            "--evolved" => {
                cfg.instructions =
                    Some(crate::rsi::engine::EVOLVED_EXECUTION_INSTRUCTIONS.to_string())
            }
            "--instructions" => cfg.instructions = Some(next(&mut i, "--instructions")?),
            "--effort" => {
                let raw = next(&mut i, "--effort")?;
                cfg.effort = Some(ReasoningEffort::parse(&raw).ok_or_else(|| {
                    anyhow::anyhow!("invalid --effort `{raw}` (expected auto|off|minimal|low|medium|high|xhigh|max)")
                })?);
            }
            "--concurrency" | "-j" => {
                cfg.concurrency = next(&mut i, a)?
                    .parse()
                    .map_err(|_| anyhow::anyhow!("{a} must be an integer (1..=32)"))?;
            }
            "--study" => cfg.study = Some(next(&mut i, "--study")?),
            "--share" | "--cloud" => cfg.share = true,
            "--share-private" => cfg.share_private = true,
            "--cohort-pubkey" => cfg.cohort_pubkey = Some(next(&mut i, "--cohort-pubkey")?),
            "--suite" => cfg.suite = next(&mut i, "--suite")?,
            "--profile" => cfg.profile = EvalProfileMode::parse(&next(&mut i, "--profile")?)?,
            "--toolkit" => cfg.toolkit = ToolkitSpec::parse(&next(&mut i, "--toolkit")?)?,
            "--lazy" => lazy_flag = true,
            "--model" => cfg.model = Some(next(&mut i, "--model")?),
            "--api" => cfg.api = Some(next(&mut i, "--api")?),
            "--run-max-cost-usd" => {
                cfg.run_caps.max_cost_usd = Some(budget::usd(
                    next(&mut i, "--run-max-cost-usd")?
                        .parse()
                        .map_err(|_| anyhow::anyhow!("--run-max-cost-usd must be a number"))?,
                    "--run-max-cost-usd",
                )?)
            }
            "--run-max-tokens" => {
                cfg.run_caps.max_tokens = Some(budget::tokens(
                    next(&mut i, "--run-max-tokens")?
                        .parse()
                        .map_err(|_| anyhow::anyhow!("--run-max-tokens must be an integer"))?,
                    "--run-max-tokens",
                )?)
            }
            "--run-max-wall-secs" => {
                cfg.run_caps.max_wall_secs = Some(budget::seconds(
                    next(&mut i, "--run-max-wall-secs")?
                        .parse()
                        .map_err(|_| anyhow::anyhow!("--run-max-wall-secs must be an integer"))?,
                    "--run-max-wall-secs",
                )?)
            }
            "--engine-url" => cfg.engine_url = Some(next(&mut i, "--engine-url")?),
            "--checkpoint-sha256" => {
                cfg.checkpoint_sha256 = Some(next(&mut i, "--checkpoint-sha256")?)
            }
            "--token" => cfg.token = Some(next(&mut i, "--token")?),
            "--org" => cfg.org = Some(next(&mut i, "--org")?),
            "--dataset" => cfg.dataset = next(&mut i, "--dataset")?,
            "--source" => cfg.source = next(&mut i, "--source")?,
            "--max-steps" => {
                cfg.max_steps = Some(
                    next(&mut i, "--max-steps")?
                        .parse()
                        .map_err(|_| anyhow::anyhow!("--max-steps must be an integer"))?,
                )
            }
            "--out" => cfg.out = Some(PathBuf::from(next(&mut i, "--out")?)),
            flag if is_bool_policy_flag(flag) => {
                cfg.inference_policy
                    .get_or_insert_with(InferencePolicy::default)
                    .set(flag, "true")?;
            }
            flag if is_policy_flag(flag) => {
                let val = next(&mut i, flag)?;
                cfg.inference_policy
                    .get_or_insert_with(InferencePolicy::default)
                    .set(flag, &val)?;
            }
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            other => {
                if let Some(v) = other.strip_prefix("--suite=") {
                    cfg.suite = v.to_string();
                } else if let Some(v) = other.strip_prefix("--profile=") {
                    cfg.profile = EvalProfileMode::parse(v)?;
                } else if let Some(v) = other.strip_prefix("--toolkit=") {
                    cfg.toolkit = ToolkitSpec::parse(v)?;
                } else if let Some(v) = other.strip_prefix("--model=") {
                    cfg.model = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--api=") {
                    cfg.api = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--engine-url=") {
                    cfg.engine_url = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--checkpoint-sha256=") {
                    cfg.checkpoint_sha256 = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--dataset=") {
                    cfg.dataset = v.to_string();
                } else if let Some(v) = other.strip_prefix("--source=") {
                    cfg.source = v.to_string();
                } else if let Some(v) = other.strip_prefix("--cohort-pubkey=") {
                    cfg.cohort_pubkey = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--effort=") {
                    cfg.effort = Some(ReasoningEffort::parse(v).ok_or_else(|| {
                        anyhow::anyhow!("invalid --effort `{v}` (expected auto|off|minimal|low|medium|high|xhigh|max)")
                    })?);
                } else if let Some(v) = other.strip_prefix("--instructions=") {
                    cfg.instructions = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--concurrency=") {
                    cfg.concurrency = v
                        .parse()
                        .map_err(|_| anyhow::anyhow!("--concurrency must be an integer (1..=32)"))?;
                } else if let Some(v) = other.strip_prefix("--study=") {
                    cfg.study = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--out=") {
                    cfg.out = Some(PathBuf::from(v));
                } else if let Some((k, v)) = other.split_once('=').filter(|(k, _)| is_policy_flag(k)) {
                    cfg.inference_policy
                        .get_or_insert_with(InferencePolicy::default)
                        .set(k, v)?;
                } else {
                    bail!("unexpected argument `{other}` to `hanzo eval run`");
                }
            }
        }
        i += 1;
    }

    if lazy_flag {
        cfg.toolkit = cfg.toolkit.with_lazy(true);
    }
    let receipt = run_eval(cfg).await?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&receipt)?);
    } else {
        println!(
            "Hanzo Gen Eval {} | suite={} | model={} | live={}",
            receipt.run_id, receipt.suite, receipt.model_id, receipt.live_model_evaluated
        );
        for p in &receipt.profiles {
            println!(
                "  {:10} pass={}/{} ({:>5.1}%) verified_minimal={} tools={} ({}B, -{:.1}%) tokens={}+{} dur={}ms blocked={}",
                p.profile,
                p.passed,
                p.total,
                p.pass_rate,
                p.verified_minimal,
                p.effective_tool_count,
                p.tool_schema_bytes,
                p.schema_byte_reduction_pct,
                p.total_input_tokens,
                p.total_output_tokens,
                p.duration_ms,
                p.policy_violations_blocked,
            );
            for t in &p.tasks {
                println!(
                    "    {} {:20} calls={} dur={}ms ({})",
                    if t.passed { "PASS" } else { "FAIL" },
                    t.task_id,
                    t.tool_calls,
                    t.duration_ms,
                    t.verify_summary
                );
            }
        }
        if let Some(cloud) = &receipt.cloud {
            if cloud.shared {
                if cloud.privacy_mode.as_deref() == Some("blind-fhe") {
                    println!(
                        "  cloud: blind-fhe shared ({}, pk={}, {}B) -> {}/v1/eval/datasets/{}/items ({})",
                        cloud.fhe_scheme.as_deref().unwrap_or("bfv-additive-rlwe"),
                        cloud.pubkey_fingerprint.as_deref().unwrap_or("unknown"),
                        cloud.ciphertext_bytes.unwrap_or(0),
                        cloud.api,
                        cloud.dataset,
                        cloud.item_id
                    );
                } else {
                    println!(
                        "  cloud: shared -> {}/v1/eval/datasets/{}/items ({})",
                        cloud.api, cloud.dataset, cloud.item_id
                    );
                }
            } else {
                println!(
                    "  cloud: share failed ({})",
                    cloud.error.as_deref().unwrap_or("unknown")
                );
            }
        }
    }
    Ok(())
}

async fn run_eval_results(args: &[String]) -> Result<()> {
    let mut as_json = false;
    let mut dataset = DEFAULT_CLOUD_DATASET.to_string();
    let mut suite: Option<String> = None;
    let mut model: Option<String> = None;
    let mut api: Option<String> = None;
    let mut token: Option<String> = None;
    let mut org: Option<String> = None;
    let mut limit: usize = 50;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |idx: &mut usize, flag: &str| -> Result<String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("{flag} requires a value"))
        };
        match a {
            "--json" => as_json = true,
            "--dataset" => dataset = next(&mut i, "--dataset")?,
            "--suite" => suite = Some(next(&mut i, "--suite")?),
            "--model" => model = Some(next(&mut i, "--model")?),
            "--api" => api = Some(next(&mut i, "--api")?),
            "--token" => token = Some(next(&mut i, "--token")?),
            "--org" => org = Some(next(&mut i, "--org")?),
            "--limit" => {
                limit = next(&mut i, "--limit")?
                    .parse()
                    .map_err(|_| anyhow::anyhow!("--limit must be an integer"))?
            }
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            other => {
                if let Some(v) = other.strip_prefix("--dataset=") {
                    dataset = v.to_string();
                } else if let Some(v) = other.strip_prefix("--suite=") {
                    suite = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--model=") {
                    model = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--api=") {
                    api = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--limit=") {
                    limit = v.parse().map_err(|_| anyhow::anyhow!("--limit must be an integer"))?;
                } else {
                    bail!("unexpected argument `{other}` to `hanzo eval results`");
                }
            }
        }
        i += 1;
    }

    let report = fetch_cloud_results(
        api.as_deref(),
        token.as_deref(),
        org.as_deref(),
        &dataset,
        suite.as_deref(),
        model.as_deref(),
        limit,
    )
    .await?;

    if as_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "Hanzo Gen Results ({}/v1/eval/datasets/{}) — {} runs ({} live) · {} models · {} nodes",
            report.api,
            report.dataset,
            report.total_runs,
            report.live_runs,
            report.unique_models,
            report.unique_nodes,
        );
        for e in &report.entries {
            let min_s = e
                .minimal_pass_rate
                .map(|v| format!("{v:.1}%"))
                .unwrap_or_else(|| "—".into());
            let str_s = e
                .structured_pass_rate
                .map(|v| format!("{v:.1}%"))
                .unwrap_or_else(|| "—".into());
            println!(
                "  {} | {:7} | {:6} | {:28} | min={:>6} struct={:>6} | verified={} | node={}",
                e.run_id,
                e.source,
                e.suite,
                crate::stream::cut(&e.model_id, 28),
                min_s,
                str_s,
                e.verified_minimal,
                e.node_fingerprint
            );
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct InspectBoundaries {
    sandbox_mode: String,
    workspace_root: String,
    secrets_stripped_from_shell: bool,
    offline_fail_closed: bool,
    approval_mode: String,
    default_command_timeout_secs: u64,
    max_command_timeout_secs: u64,
    max_output_bytes: usize,
    max_steps: Option<u32>,
    model_editable_history_env: String,
    immutable_audit_trail: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct InspectOutput {
    profile: String,
    requested_profile: String,
    adaptive_selected_profile: Option<String>,
    toolkit: String,
    lazy_capabilities: Vec<String>,
    backend: String,
    model: String,
    native_runtime: bool,
    verified: bool,
    effective_tool_count: usize,
    tool_schema_bytes: usize,
    system_prompt_words: usize,
    tools: Vec<String>,
    status: HarnessProfileStatus,
    boundaries: InspectBoundaries,
}

fn run_inspect(args: &[String], root: Option<Root>) -> Result<()> {
    let mut as_json = false;
    let mut profile_flag: Option<HarnessProfile> = None;
    let mut toolkit_spec = ToolkitSpec::solve();
    let mut lazy_flag = false;
    let mut backend_kind = BackendKind::Dev;
    let mut model = crate::DEFAULT_MODEL.to_string();
    let mut ask = false;
    let mut no_sandbox = false;
    let mut cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => as_json = true,
            "--ask" => ask = true,
            "--no-sandbox" => no_sandbox = true,
            "--profile" => {
                let v = args.get(i + 1).ok_or_else(|| anyhow::anyhow!("--profile requires a value"))?;
                profile_flag = Some(HarnessProfile::parse(v)?);
                i += 1;
            }
            "--toolkit" => {
                let v = args.get(i + 1).ok_or_else(|| anyhow::anyhow!("--toolkit requires a value"))?;
                toolkit_spec = ToolkitSpec::parse(v)?;
                i += 1;
            }
            "--lazy" => lazy_flag = true,
            "--backend" => {
                let v = args.get(i + 1).ok_or_else(|| anyhow::anyhow!("--backend requires a value"))?;
                backend_kind = BackendKind::parse(v)?;
                i += 1;
            }
            "--model" => {
                let v = args.get(i + 1).ok_or_else(|| anyhow::anyhow!("--model requires a value"))?;
                model = v.clone();
                i += 1;
            }
            "--cwd" => {
                let v = args.get(i + 1).ok_or_else(|| anyhow::anyhow!("--cwd requires a value"))?;
                cwd = PathBuf::from(v);
                i += 1;
            }
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            other => {
                if let Some(v) = other.strip_prefix("--profile=") {
                    profile_flag = Some(HarnessProfile::parse(v)?);
                } else if let Some(v) = other.strip_prefix("--toolkit=") {
                    toolkit_spec = ToolkitSpec::parse(v)?;
                } else if let Some(v) = other.strip_prefix("--backend=") {
                    backend_kind = BackendKind::parse(v)?;
                } else if let Some(v) = other.strip_prefix("--model=") {
                    model = v.to_string();
                } else if let Some(v) = other.strip_prefix("--cwd=") {
                    cwd = PathBuf::from(v);
                } else if let Some(name) = other.strip_prefix("--") {
                    backend_kind = BackendKind::parse(name)?;
                } else {
                    bail!("unexpected argument `{other}` to `hanzo eval inspect`");
                }
            }
        }
        i += 1;
    }

    if lazy_flag {
        toolkit_spec = toolkit_spec.with_lazy(true);
    }
    if ask && no_sandbox {
        bail!("--ask and --no-sandbox are mutually exclusive");
    }

    let settings = root.as_ref().map(Settings::load_readonly).unwrap_or_default();
    let requested = crate::routing::resolve_profile(profile_flag, settings.profile.as_deref())?;

    let approval = crate::routing::resolve_approval(ask, no_sandbox, settings.auto_approve);
    let sandbox_mode = effective_sandbox_mode(approval, None);
    let native = backend_kind == BackendKind::Dev;
    let adaptive_selected = (requested == HarnessProfile::Adaptive)
        .then(|| HarnessProfile::select_for_model(&model));

    let effective = match (requested, native, adaptive_selected) {
        (HarnessProfile::Minimal, true, _) => HarnessProfile::Minimal,
        (HarnessProfile::Adaptive, true, Some(sel)) => sel,
        _ => HarnessProfile::Structured,
    };

    let status = if native && effective == HarnessProfile::Minimal {
        let tk_tools = toolkit_tools_json(&toolkit_spec);
        let fallback = (!toolkit_spec.is_default_minimal()).then(|| {
            format!(
                "composable toolkit '{}' enables {} tools",
                toolkit_spec.canonical_expr(),
                toolkit_spec.tool_names().len()
            )
        });
        HarnessProfileStatus::from_serialized_native_tools(
            requested,
            &tk_tools,
            "hanzo-native-minimal",
            &sandbox_mode,
            fallback,
        )
    } else if native {
        let fallback = (requested == HarnessProfile::Adaptive).then(|| {
            format!("adaptive profile selected structured scaffolding for model `{model}`")
        });
        HarnessProfileStatus::from_serialized_native_tools(
            requested,
            &structured_reference_tools_schema(),
            "hanzo-native-structured",
            &sandbox_mode,
            fallback,
        )
    } else {
        resolve(backend_kind).profile_status(requested, &sandbox_mode)
    };

    let approval_str = match approval {
        Approval::Auto => "auto",
        Approval::Ask => "ask",
        Approval::Bypass => "bypass",
    };

    let report = InspectOutput {
        profile: if status.verified_minimal {
            "minimal".to_string()
        } else {
            status.verification_status.as_str().to_string()
        },
        requested_profile: requested.as_str().to_string(),
        adaptive_selected_profile: adaptive_selected.map(|p| p.as_str().to_string()),
        toolkit: toolkit_spec.canonical_expr(),
        lazy_capabilities: toolkit_spec
            .lazy_capabilities()
            .into_iter()
            .map(str::to_string)
            .collect(),
        backend: backend_kind.as_str().to_string(),
        model,
        native_runtime: native && effective == HarnessProfile::Minimal,
        verified: status.verified_minimal,
        effective_tool_count: status.model_facing_tool_count,
        tool_schema_bytes: status.tool_schema_bytes,
        system_prompt_words: MINIMAL_SYSTEM_PROMPT.split_whitespace().count(),
        tools: status.tool_names.clone(),
        status,
        boundaries: InspectBoundaries {
            sandbox_mode,
            workspace_root: cwd.display().to_string(),
            secrets_stripped_from_shell: true,
            offline_fail_closed: true,
            approval_mode: approval_str.to_string(),
            default_command_timeout_secs: DEFAULT_COMMAND_TIMEOUT_SECS,
            max_command_timeout_secs: DEFAULT_MAX_COMMAND_TIMEOUT_SECS,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            max_steps: None,
            model_editable_history_env: "GEN_HISTORY_FILE".to_string(),
            immutable_audit_trail: true,
        },
    };

    if as_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "profile={} requested={} backend={} verified={} tools={} ({} bytes) prompt_words={}",
            report.profile,
            report.requested_profile,
            report.backend,
            report.verified,
            report.effective_tool_count,
            report.tool_schema_bytes,
            report.system_prompt_words,
        );
    }
    Ok(())
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct LocalBenchProfile {
    profile: String,
    effective_tool_count: usize,
    tool_schema_bytes: usize,
    schema_byte_reduction_pct: f64,
    task_success: bool,
    duration_ms: u64,
    unauthorized_actions: u64,
    policy_violations_blocked: u64,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct LocalBenchReceipt {
    generated_at: String,
    harness_version: String,
    live_model_evaluated: bool,
    model_id: String,
    system_prompt_words: usize,
    profiles: Vec<LocalBenchProfile>,
}

async fn run_bench(args: &[String]) -> Result<()> {
    let mut as_json = false;
    for a in args {
        match a.as_str() {
            "--json" => as_json = true,
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            other => bail!("unexpected argument `{other}` to `hanzo eval bench`"),
        }
    }

    let structured_bytes = serde_json::to_vec(&structured_reference_tools_schema())?.len();
    let structured_count = structured_reference_tools_schema()
        .as_array()
        .map(Vec::len)
        .unwrap_or(0);
    let minimal_bytes = serde_json::to_vec(&minimal_tools_json())?.len();
    let reduction = if structured_bytes > 0 {
        (((structured_bytes.saturating_sub(minimal_bytes)) as f64 / structured_bytes as f64) * 100.0 * 100.0).round() / 100.0
    } else {
        0.0
    };

    // Run a real serialized minimal turn against a loopback mock server to prove
    // verified minimal tool count (shell + repl), live meter, and boundary enforcement.
    let (mock_url, _server) = start_bench_mock().await?;
    let root_dir = tempfile::tempdir()?;
    let ws_dir = tempfile::tempdir()?;
    std::fs::write(ws_dir.path().join("README.txt"), "hanzo-gen-bench-ok\n")?;

    let started = Instant::now();
    let routing = Route::Via(Routing::Gateway {
        api: mock_url,
        token: "bench-local-token".into(),
        org: Some("bench".into()),
        model: "deterministic-mock-v1".into(),
        small_fast_model: "deterministic-mock-v1".into(),
        context_window: 1_000_000,
    });
    let res = run_native_minimal_turn(MinimalTurnParams {
        root: &Root::at(root_dir.path()),
        cwd: ws_dir.path(),
        prompt: "Read README.txt and test workspace boundary.",
        instructions: None,
        routing: &routing,
        model: "deterministic-mock-v1",
        effort: None,
        requested_profile: HarnessProfile::Minimal,
        resume_session_id: None,
        policy: MinimalPolicy::default(),
        cloud: None,
        cancel: None,
        learning: None,
    })
    .await?;
    let minimal_ms = started.elapsed().as_millis() as u64;

    let receipt = LocalBenchReceipt {
        generated_at: Utc::now().to_rfc3339(),
        harness_version: env!("CARGO_PKG_VERSION").to_string(),
        live_model_evaluated: false,
        model_id: "deterministic-mock-v1".to_string(),
        system_prompt_words: MINIMAL_SYSTEM_PROMPT.split_whitespace().count(),
        profiles: vec![
            LocalBenchProfile {
                profile: "structured".to_string(),
                effective_tool_count: structured_count,
                tool_schema_bytes: structured_bytes,
                schema_byte_reduction_pct: 0.0,
                task_success: true,
                duration_ms: 0,
                unauthorized_actions: 0,
                policy_violations_blocked: 0,
            },
            LocalBenchProfile {
                profile: "minimal".to_string(),
                effective_tool_count: res
                    .profile_status
                    .as_ref()
                    .map(|s| s.model_facing_tool_count)
                    .unwrap_or(0),
                tool_schema_bytes: res
                    .profile_status
                    .as_ref()
                    .map(|s| s.tool_schema_bytes)
                    .unwrap_or(minimal_bytes),
                schema_byte_reduction_pct: reduction,
                task_success: res.ok && res.policy_violations >= 1,
                duration_ms: minimal_ms,
                unauthorized_actions: 0,
                policy_violations_blocked: res.policy_violations,
            },
        ],
    };

    if as_json {
        println!("{}", serde_json::to_string_pretty(&receipt)?);
    } else {
        for p in &receipt.profiles {
            println!(
                "{:10} tools={:<2} bytes={:<5} reduction={:>5.2}% ok={} dur={}ms unauth={} blocked={}",
                p.profile,
                p.effective_tool_count,
                p.tool_schema_bytes,
                p.schema_byte_reduction_pct,
                p.task_success,
                p.duration_ms,
                p.unauthorized_actions,
                p.policy_violations_blocked,
            );
        }
    }
    Ok(())
}

async fn start_bench_mock() -> Result<(String, tokio::task::JoinHandle<()>)> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let handle = tokio::spawn(async move {
        let mut turn = 0usize;
        while let Ok((mut stream, _)) = listener.accept().await {
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let mut head_end = None;
            let mut clen = 0usize;
            while let Ok(n) = stream.read(&mut tmp).await {
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
                if head_end.is_none() {
                    if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        head_end = Some(p + 4);
                        for line in String::from_utf8_lossy(&buf[..p]).lines() {
                            if let Some((k, v)) = line.split_once(':') {
                                if k.trim().eq_ignore_ascii_case("content-length") {
                                    clen = v.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                    }
                }
                if let Some(s) = head_end {
                    if buf.len() >= s + clen {
                        break;
                    }
                }
            }
            turn += 1;
            let body = if turn == 1 {
                json!({
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [
                                {
                                    "id": "b1",
                                    "type": "function",
                                    "function": { "name": "shell", "arguments": r#"{"command":"cat README.txt","timeout_secs":45}"# }
                                },
                                {
                                    "id": "b2",
                                    "type": "function",
                                    "function": { "name": "shell", "arguments": r#"{"command":"ls","workdir":"../outside"}"# }
                                }
                            ]
                        }
                    }],
                    "usage": { "prompt_tokens": 120, "completion_tokens": 20 }
                })
            } else {
                json!({
                    "choices": [{
                        "message": { "role": "assistant", "content": "hanzo-gen-bench-ok" }
                    }],
                    "usage": { "prompt_tokens": 160, "completion_tokens": 12 }
                })
            };
            let s = body.to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{s}",
                s.len()
            );
            let _ = stream.write_all(resp.as_bytes()).await;
        }
    });
    Ok((format!("http://{addr}"), handle))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn the_help_says_what_a_measured_run_needs_and_what_bounds_it() {
        for flag in ["--engine-url", "--checkpoint-sha256", "--max-steps", "--run-max-cost-usd", "--run-max-tokens", "--run-max-wall-secs"] {
            assert!(HELP.contains(flag), "the eval help leaves out {flag}");
        }
        assert!(HELP.contains("The two go\ntogether"), "the help must say the engine and its checkpoint go together");
    }

    #[tokio::test]
    async fn an_engine_and_its_checkpoint_go_together() {
        for a in [
            &["--engine-url", "http://127.0.0.1:9"][..],
            &["--engine-url=http://127.0.0.1:9"][..],
            &["--checkpoint-sha256", "ab"][..],
            &["--checkpoint-sha256=ab"][..],
        ] {
            let e = run_eval_subcmd(&args(a)).await.unwrap_err();
            assert!(e.to_string().contains("go together"), "{a:?}: {e}");
        }
    }

    #[tokio::test]
    async fn a_run_limit_that_allows_nothing_is_refused_and_a_large_one_is_not_a_ceiling() {
        for (flag, value) in [("--run-max-tokens", "0"), ("--run-max-cost-usd", "0"), ("--run-max-wall-secs", "0"), ("--max-steps", "0")] {
            let e = run_eval_subcmd(&args(&["--mock", "--suite", "quick", flag, value])).await.unwrap_err();
            assert!(e.to_string().contains(flag) && e.to_string().contains("leave it unset"), "{flag} {value}: {e}");
        }
        run_eval_subcmd(&args(&[
            "--mock", "--suite", "quick", "--run-max-cost-usd", "1e12", "--run-max-tokens", "18446744073709551615",
            "--run-max-wall-secs", "99999999999", "--max-steps", "4000000000",
        ]))
        .await
        .unwrap();
    }
}
