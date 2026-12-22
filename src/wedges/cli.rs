//! CLI handler for `gen eval wedge <omniscience|gdp-pdf-mirror|terminal-bench>`.

use std::path::PathBuf;

use anyhow::{bail, Context, Result};

use super::runner::DEFAULT_ITEM_TIMEOUT_SECS;
use super::{
    file_wedge_receipt_to_research, gdp_mirror, omniscience, terminal_bench, AbstentionPolicy,
    HmemMode, WedgeKind, WedgeReceipt, WedgeRunConfig,
};

const DEFAULT_CALIBRATED_MIN_CONFIDENCE: f64 = 0.70;
const DEFAULT_CALIBRATED_MIN_MARGIN: f64 = 0.15;
const DEFAULT_CALIBRATED_SC_K: usize = 3;

const WEDGE_HELP: &str = "\
gen eval wedge — Pure-Rust Frontier Wedge evaluators (zero Python / zero numpy)

USAGE:
  gen eval wedge <omniscience|gdp-pdf-mirror|terminal-bench> \\
    --suite <path.jsonl> \\
    --engine-url <http://127.0.0.1:36900> \\
    --checkpoint-sha256 <64-hex> \\
    [--hmem-mode <off|gate|combined>] \\
    [--controller-sha256 <64-hex>] \\
    [--model <id>] \\
    [--token <bearer>] \\
    [--study <study-id>] \\
    [--baseline-receipt <receipt.json>] \\
    [--abstention <none|calibrated>] \\
    [--sc-k <3>] \\
    [--min-confidence <0.70>] \\
    [--min-margin <0.15>] \\
    [--verify-py] \\
    [--resume] \\
    [--concurrency <1>] \\
    [--item-timeout-s <180>] \\
    [--max-turns <12>] \\
    [--sandbox-runtime <hanzo-vm>] \\
    [--temperature <0.0>] \\
    [--max-tokens <1024>] \\
    [--out <receipt.json>] \\
    [--json]

RULES:
  - Both --engine-url (direct loopback engine) and 64-hex --checkpoint-sha256 are required.
  - /v1/learning/identity is verified BEFORE item 0; mismatches or gateway aliases fail closed.
  - Runs fail closed if infra_error_rate > 5% (DROPPED_SAMPLE_CAP_EXCEEDED) or 5 consecutive infra errors trip the circuit breaker.
  - --resume requires --out <receipt.json> and skips completed items from atomic 0600 <out>.items.jsonl.
  - terminal-bench enforces confined execution (hanzo-vm) and hard-rejects --no-sandbox.
  - gdp-pdf-mirror always stamps suite_kind = \"cleanroom_mirror\" and supports confined --verify-py.";

/// Parse `gen eval wedge ...` arguments into a validated [`WedgeRunConfig`].
pub fn parse_args(args: &[String]) -> Result<Option<WedgeRunConfig>> {
    let Some(first) = args.first().map(String::as_str) else {
        return Ok(None);
    };
    if matches!(first, "-h" | "--help" | "help") {
        return Ok(None);
    }
    let wedge = WedgeKind::parse(first)?;

    let mut suite: Option<PathBuf> = None;
    let mut engine_url: Option<String> = None;
    let mut checkpoint_sha256: Option<String> = None;
    let mut hmem_mode = HmemMode::Off;
    let mut controller_sha256: Option<String> = None;
    let mut model: Option<String> = None;
    let mut token: Option<String> = None;
    let mut study: Option<String> = None;
    let mut baseline_receipt: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut json = false;
    let mut no_sandbox = false;
    let mut sandbox_runtime = "hanzo-vm".to_string();
    let mut temperature = 0.0_f64;
    let mut max_tokens = 1024_u32;
    let mut abstention_mode: Option<String> = None;
    let mut sc_k: Option<usize> = None;
    let mut min_confidence: Option<f64> = None;
    let mut min_margin: Option<f64> = None;
    let mut verify_py = false;
    let mut resume = false;
    let mut concurrency = 1_usize;
    let mut item_timeout_s = DEFAULT_ITEM_TIMEOUT_SECS;
    let mut max_turns: Option<usize> = None;

    let rest = &args[1..];
    let mut i = 0;
    while i < rest.len() {
        let raw = rest[i].as_str();
        let (flag, inline_val) = match raw.split_once('=') {
            Some((k, v)) => (k, Some(v)),
            None => (raw, None),
        };
        let next = |idx: &mut usize, f: &str, inline: Option<&str>| -> Result<String> {
            if let Some(v) = inline {
                return Ok(v.to_string());
            }
            *idx += 1;
            rest.get(*idx)
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("{f} requires a value"))
        };
        match flag {
            "-h" | "--help" => return Ok(None),
            "--json" => json = true,
            "--verify-py" => verify_py = true,
            "--resume" => resume = true,
            "--no-sandbox" | "--unconfined" => {
                no_sandbox = true;
            }
            "--suite" => suite = Some(PathBuf::from(next(&mut i, flag, inline_val)?)),
            "--engine-url" => engine_url = Some(next(&mut i, flag, inline_val)?),
            "--checkpoint-sha256" => {
                checkpoint_sha256 = Some(next(&mut i, flag, inline_val)?);
            }
            "--hmem-mode" => hmem_mode = HmemMode::parse(&next(&mut i, flag, inline_val)?)?,
            "--controller-sha256" => {
                controller_sha256 = Some(next(&mut i, flag, inline_val)?);
            }
            "--model" => model = Some(next(&mut i, flag, inline_val)?),
            "--token" => token = Some(next(&mut i, flag, inline_val)?),
            "--study" => study = Some(next(&mut i, flag, inline_val)?),
            "--baseline-receipt" => {
                baseline_receipt = Some(PathBuf::from(next(&mut i, flag, inline_val)?));
            }
            "--abstention" => abstention_mode = Some(next(&mut i, flag, inline_val)?),
            "--sc-k" => {
                sc_k = Some(
                    next(&mut i, flag, inline_val)?
                        .parse()
                        .map_err(|_| anyhow::anyhow!("--sc-k must be a positive integer"))?,
                );
            }
            "--min-confidence" => {
                min_confidence =
                    Some(next(&mut i, flag, inline_val)?.parse().map_err(|_| {
                        anyhow::anyhow!("--min-confidence must be a finite number")
                    })?);
            }
            "--min-margin" => {
                min_margin = Some(
                    next(&mut i, flag, inline_val)?
                        .parse()
                        .map_err(|_| anyhow::anyhow!("--min-margin must be a finite number"))?,
                );
            }
            "--concurrency" => {
                concurrency = next(&mut i, flag, inline_val)?
                    .parse()
                    .map_err(|_| anyhow::anyhow!("--concurrency must be a positive integer"))?;
            }
            "--item-timeout-s" | "--per-item-timeout-s" => {
                item_timeout_s = next(&mut i, flag, inline_val)?
                    .parse()
                    .map_err(|_| anyhow::anyhow!("--item-timeout-s must be a positive integer"))?;
            }
            "--max-turns" => {
                max_turns = Some(
                    next(&mut i, flag, inline_val)?
                        .parse()
                        .map_err(|_| anyhow::anyhow!("--max-turns must be a positive integer"))?,
                );
            }
            "--sandbox-runtime" => sandbox_runtime = next(&mut i, flag, inline_val)?,
            "--temperature" => {
                temperature = next(&mut i, flag, inline_val)?
                    .parse()
                    .map_err(|_| anyhow::anyhow!("--temperature must be a finite number"))?;
            }
            "--max-tokens" => {
                max_tokens = next(&mut i, flag, inline_val)?
                    .parse()
                    .map_err(|_| anyhow::anyhow!("--max-tokens must be a positive integer"))?;
            }
            "--out" => out = Some(PathBuf::from(next(&mut i, flag, inline_val)?)),
            other => bail!("unexpected argument `{other}` to `gen eval wedge`"),
        }
        i += 1;
    }

    if no_sandbox {
        bail!(
            "CONFINEMENT_REQUIRED: --no-sandbox is hard-rejected by `gen eval wedge`; confined execution is mandatory"
        );
    }
    if concurrency == 0 {
        bail!("--concurrency must be >= 1");
    }
    if item_timeout_s == 0 {
        bail!("--item-timeout-s must be >= 1");
    }
    if matches!(max_turns, Some(0)) {
        bail!("--max-turns must be >= 1");
    }
    if resume && out.is_none() {
        bail!("--resume requires --out <receipt.json> (checkpoint stored at <out>.items.jsonl)");
    }

    let abstention = match abstention_mode.as_deref() {
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "none" | "off" => AbstentionPolicy::None,
            "calibrated" | "calibrated_unknown" | "calibrated-unknown" => {
                AbstentionPolicy::CalibratedUnknown {
                    min_confidence: min_confidence.unwrap_or(DEFAULT_CALIBRATED_MIN_CONFIDENCE),
                    min_margin: min_margin.unwrap_or(DEFAULT_CALIBRATED_MIN_MARGIN),
                    sc_k: sc_k.unwrap_or(DEFAULT_CALIBRATED_SC_K),
                }
            }
            other => bail!("invalid --abstention `{other}` (expected: none | calibrated)"),
        },
        None if sc_k.is_some() || min_confidence.is_some() || min_margin.is_some() => {
            AbstentionPolicy::CalibratedUnknown {
                min_confidence: min_confidence.unwrap_or(DEFAULT_CALIBRATED_MIN_CONFIDENCE),
                min_margin: min_margin.unwrap_or(DEFAULT_CALIBRATED_MIN_MARGIN),
                sc_k: sc_k.unwrap_or(DEFAULT_CALIBRATED_SC_K),
            }
        }
        None => AbstentionPolicy::None,
    };

    if let AbstentionPolicy::CalibratedUnknown {
        min_confidence: c,
        min_margin: m,
        sc_k: k,
    } = abstention
    {
        if !c.is_finite() || !(0.0..=1.0).contains(&c) {
            bail!("--min-confidence must be in [0.0, 1.0]");
        }
        if !m.is_finite() || !(0.0..=1.0).contains(&m) {
            bail!("--min-margin must be in [0.0, 1.0]");
        }
        if k == 0 {
            bail!("--sc-k must be >= 1");
        }
    }

    let suite = suite.ok_or_else(|| anyhow::anyhow!("--suite <path.jsonl> is required"))?;
    let engine_url = engine_url.ok_or_else(|| anyhow::anyhow!("--engine-url <url> is required"))?;
    let checkpoint_sha256 = checkpoint_sha256
        .ok_or_else(|| anyhow::anyhow!("--checkpoint-sha256 <64-hex> is required"))?;

    Ok(Some(WedgeRunConfig {
        wedge,
        suite,
        engine_url,
        checkpoint_sha256,
        hmem_mode,
        controller_sha256,
        model,
        token,
        study,
        baseline_receipt,
        out,
        json,
        no_sandbox,
        sandbox_runtime,
        temperature,
        max_tokens,
        abstention,
        verify_py,
        resume,
        concurrency,
        item_timeout_s,
        max_turns,
    }))
}

/// Dispatch `gen eval wedge <omniscience|gdp-pdf-mirror|terminal-bench> [flags]`.
pub async fn run_argv(args: &[String]) -> Result<()> {
    let Some(cfg) = parse_args(args)? else {
        println!("{WEDGE_HELP}");
        return Ok(());
    };

    let receipt = execute_wedge(&cfg).await?;

    if let Some(out_path) = &cfg.out {
        if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating parent dir for {}", out_path.display()))?;
        }
        let body = serde_json::to_vec_pretty(&receipt)?;
        crate::private::write(out_path, &body).with_context(|| {
            format!("writing private 0600 wedge receipt {}", out_path.display())
        })?;
    }

    if let Some(study) = cfg.study.as_deref().filter(|s| !s.trim().is_empty()) {
        if let Err(err) = file_wedge_receipt_to_research(&receipt, study).await {
            crate::warn(&format!("private research filing skipped: {err:#}"));
        }
    }

    if cfg.json {
        println!("{}", serde_json::to_string_pretty(&receipt)?);
    } else {
        print_summary(&receipt);
    }
    Ok(())
}

/// Execute the configured wedge evaluator and return its structured receipt.
pub async fn execute_wedge(cfg: &WedgeRunConfig) -> Result<WedgeReceipt> {
    match cfg.wedge {
        WedgeKind::Omniscience => omniscience::run_omniscience(cfg).await,
        WedgeKind::GdpPdfMirror => gdp_mirror::run_gdp_mirror(cfg).await,
        WedgeKind::TerminalBench => terminal_bench::run_terminal_bench(cfg).await,
    }
}

fn print_summary(receipt: &WedgeReceipt) {
    println!(
        "Wedge {} ({}) | run={} | model={} | hmem={} | confined={}",
        receipt.wedge,
        receipt.suite_kind,
        receipt.run_id,
        receipt.engine.model_id,
        receipt.hmem_mode,
        receipt.confined
    );
    println!("  metrics: {}", receipt.metrics);
    if let Some(paired) = &receipt.paired_vs_baseline {
        println!(
            "  paired vs {} (n={}): delta={:+.2}pp exact_mcnemar_p={:.4}",
            paired.baseline_run_id,
            paired.paired_items,
            paired.mcnemar.delta_pp,
            paired.mcnemar.exact_p_value
        );
        if let Some(nh) = &paired.non_hallucination_mcnemar {
            println!(
                "  non-hallucination vs {}: delta={:+.2}pp b={} c={} exact_mcnemar_p={:.4}",
                paired.baseline_run_id,
                nh.delta_pp,
                nh.baseline_only_b,
                nh.candidate_only_c,
                nh.exact_p_value
            );
        }
    }
}
