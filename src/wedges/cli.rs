//! CLI handler for `gen eval wedge <omniscience|gdp-pdf-mirror|terminal-bench>`.

use std::path::PathBuf;

use anyhow::{bail, Context, Result};

use super::{
    file_wedge_receipt_to_research, gdp_mirror, omniscience, terminal_bench, HmemMode, WedgeKind,
    WedgeReceipt, WedgeRunConfig,
};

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
    [--sandbox-runtime <hanzo-vm>] \\
    [--temperature <0.0>] \\
    [--max-tokens <1024>] \\
    [--out <receipt.json>] \\
    [--json]

RULES:
  - Both --engine-url (direct loopback engine) and 64-hex --checkpoint-sha256 are required.
  - /v1/learning/identity is verified BEFORE item 0; mismatches or gateway aliases fail closed.
  - Runs fail closed if infra_error_rate > 5% (DROPPED_SAMPLE_CAP_EXCEEDED).
  - terminal-bench enforces confined execution (hanzo-vm) and hard-rejects --no-sandbox.
  - gdp-pdf-mirror always stamps suite_kind = \"cleanroom_mirror\".";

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

    let rest = &args[1..];
    let mut i = 0;
    while i < rest.len() {
        let a = rest[i].as_str();
        let next = |idx: &mut usize, flag: &str| -> Result<String> {
            *idx += 1;
            rest.get(*idx)
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("{flag} requires a value"))
        };
        match a {
            "-h" | "--help" => return Ok(None),
            "--json" => json = true,
            "--no-sandbox" | "--unconfined" => {
                no_sandbox = true;
            }
            "--suite" => suite = Some(PathBuf::from(next(&mut i, "--suite")?)),
            "--engine-url" => engine_url = Some(next(&mut i, "--engine-url")?),
            "--checkpoint-sha256" => {
                checkpoint_sha256 = Some(next(&mut i, "--checkpoint-sha256")?);
            }
            "--hmem-mode" => hmem_mode = HmemMode::parse(&next(&mut i, "--hmem-mode")?)?,
            "--controller-sha256" => {
                controller_sha256 = Some(next(&mut i, "--controller-sha256")?);
            }
            "--model" => model = Some(next(&mut i, "--model")?),
            "--token" => token = Some(next(&mut i, "--token")?),
            "--study" => study = Some(next(&mut i, "--study")?),
            "--baseline-receipt" => {
                baseline_receipt = Some(PathBuf::from(next(&mut i, "--baseline-receipt")?));
            }
            "--sandbox-runtime" => sandbox_runtime = next(&mut i, "--sandbox-runtime")?,
            "--temperature" => {
                temperature = next(&mut i, "--temperature")?
                    .parse()
                    .map_err(|_| anyhow::anyhow!("--temperature must be a finite number"))?;
            }
            "--max-tokens" => {
                max_tokens = next(&mut i, "--max-tokens")?
                    .parse()
                    .map_err(|_| anyhow::anyhow!("--max-tokens must be a positive integer"))?;
            }
            "--out" => out = Some(PathBuf::from(next(&mut i, "--out")?)),
            other => {
                if let Some(v) = other.strip_prefix("--suite=") {
                    suite = Some(PathBuf::from(v));
                } else if let Some(v) = other.strip_prefix("--engine-url=") {
                    engine_url = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--checkpoint-sha256=") {
                    checkpoint_sha256 = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--hmem-mode=") {
                    hmem_mode = HmemMode::parse(v)?;
                } else if let Some(v) = other.strip_prefix("--controller-sha256=") {
                    controller_sha256 = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--model=") {
                    model = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--token=") {
                    token = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--study=") {
                    study = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--baseline-receipt=") {
                    baseline_receipt = Some(PathBuf::from(v));
                } else if let Some(v) = other.strip_prefix("--sandbox-runtime=") {
                    sandbox_runtime = v.to_string();
                } else if let Some(v) = other.strip_prefix("--temperature=") {
                    temperature = v
                        .parse()
                        .map_err(|_| anyhow::anyhow!("--temperature must be a finite number"))?;
                } else if let Some(v) = other.strip_prefix("--max-tokens=") {
                    max_tokens = v
                        .parse()
                        .map_err(|_| anyhow::anyhow!("--max-tokens must be a positive integer"))?;
                } else if let Some(v) = other.strip_prefix("--out=") {
                    out = Some(PathBuf::from(v));
                } else {
                    bail!("unexpected argument `{other}` to `gen eval wedge`");
                }
            }
        }
        i += 1;
    }

    if no_sandbox {
        bail!(
            "CONFINEMENT_REQUIRED: --no-sandbox is hard-rejected by `gen eval wedge`; confined execution is mandatory"
        );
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
        let body = serde_json::to_string_pretty(&receipt)?;
        std::fs::write(out_path, body)
            .with_context(|| format!("writing wedge receipt {}", out_path.display()))?;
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
    }
}
