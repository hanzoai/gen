//! CLI handler for `gen eval ablation ...`.

use anyhow::{anyhow, bail, Result};
use std::path::PathBuf;

use crate::reasoning::ReasoningEffort;

use super::{parse_arm_list, run_ablation, AblationArmId, AblationConfig};

const ABLATION_HELP: &str = "\
gen eval ablation — pre-registered tooling efficiency ablation runner (V0–V7, solve, rsi, factory, ops)

USAGE:
  gen eval ablation [--arms <v0,v1,v2,v3,v4,v5,v6,v7,rsi,...>] [--baseline <arm>] [--suite <core|quick|path.json>] [--max-items <n>] (--mock | --api-base <http://127.0.0.1:36900> [--checkpoint-sha256 <hex>]) [--model <id>] [--token <tok>] [--max-steps <n>] [--effort <level>] [--no-sandbox] [--out <file>] [--json]

ARMS:
  v0           [shell] (default baseline)
  v1           [shell, repl] (solve)
  v2           [shell, fs]
  v3           [shell, fs, code]
  v4           [shell, repl, fs, code]
  v5           V4 + [memory]
  v6           V4 + lazy [browser, computer]
  v7           expands to v7-flat + v7-lazy (direct flat vs lazy mount comparison)
  v7-flat      all 8 tools eagerly mounted
  v7-lazy      [shell, repl] + mount_tool -> 6 lazy tools
  solve | rsi | factory | factory-lazy | ops";

/// CLI entrypoint for `gen eval ablation ...`.
pub async fn run_cli(args: &[String]) -> Result<()> {
    let mut cfg = AblationConfig::default();
    let mut as_json = false;
    let mut i = 0;

    while i < args.len() {
        let a = args[i].as_str();
        let next = |idx: &mut usize, flag: &str| -> Result<String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| anyhow!("{flag} requires a value"))
        };
        match a {
            "-h" | "--help" => {
                println!("{ABLATION_HELP}");
                return Ok(());
            }
            "--json" => as_json = true,
            "--mock" => cfg.mock = true,
            "--no-sandbox" => cfg.no_sandbox = true,
            "--arms" => cfg.arms = parse_arm_list(&next(&mut i, "--arms")?)?,
            "--baseline" => {
                let parsed = AblationArmId::parse_token(&next(&mut i, "--baseline")?)?;
                if parsed.len() != 1 {
                    bail!("--baseline must name a single arm (e.g. v0 or v7-flat)");
                }
                cfg.baseline = Some(parsed[0]);
            }
            "--suite" => cfg.suite = next(&mut i, "--suite")?,
            "--max-items" => {
                cfg.max_items = Some(
                    next(&mut i, "--max-items")?
                        .parse()
                        .map_err(|_| anyhow!("--max-items must be a positive integer"))?,
                );
            }
            "--api-base" | "--engine-url" => cfg.api_base = Some(next(&mut i, a)?),
            "--checkpoint-sha256" => {
                cfg.checkpoint_sha256 = Some(next(&mut i, "--checkpoint-sha256")?);
            }
            "--model" => cfg.model = Some(next(&mut i, "--model")?),
            "--token" => cfg.token = Some(next(&mut i, "--token")?),
            "--max-steps" => {
                cfg.max_steps = Some(
                    next(&mut i, "--max-steps")?
                        .parse()
                        .map_err(|_| anyhow!("--max-steps must be an integer"))?,
                );
            }
            "--effort" => {
                let raw = next(&mut i, "--effort")?;
                cfg.effort = Some(
                    ReasoningEffort::parse(&raw)
                        .ok_or_else(|| anyhow!("invalid --effort '{raw}'"))?,
                );
            }
            "--out" => cfg.out = Some(PathBuf::from(next(&mut i, "--out")?)),
            other => {
                if let Some(v) = other.strip_prefix("--arms=") {
                    cfg.arms = parse_arm_list(v)?;
                } else if let Some(v) = other.strip_prefix("--baseline=") {
                    let parsed = AblationArmId::parse_token(v)?;
                    if parsed.len() != 1 {
                        bail!("--baseline must name a single arm");
                    }
                    cfg.baseline = Some(parsed[0]);
                } else if let Some(v) = other.strip_prefix("--suite=") {
                    cfg.suite = v.to_string();
                } else if let Some(v) = other.strip_prefix("--max-items=") {
                    cfg.max_items = Some(
                        v.parse()
                            .map_err(|_| anyhow!("--max-items must be a positive integer"))?,
                    );
                } else if let Some(v) = other
                    .strip_prefix("--api-base=")
                    .or_else(|| other.strip_prefix("--engine-url="))
                {
                    cfg.api_base = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--checkpoint-sha256=") {
                    cfg.checkpoint_sha256 = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--model=") {
                    cfg.model = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--token=") {
                    cfg.token = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--max-steps=") {
                    cfg.max_steps = Some(
                        v.parse()
                            .map_err(|_| anyhow!("--max-steps must be an integer"))?,
                    );
                } else if let Some(v) = other.strip_prefix("--effort=") {
                    cfg.effort = Some(
                        ReasoningEffort::parse(v)
                            .ok_or_else(|| anyhow!("invalid --effort '{v}'"))?,
                    );
                } else if let Some(v) = other.strip_prefix("--out=") {
                    cfg.out = Some(PathBuf::from(v));
                } else {
                    bail!("unexpected argument '{other}' to `gen eval ablation`");
                }
            }
        }
        i += 1;
    }

    let receipt = run_ablation(cfg).await?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&receipt)?);
    } else {
        println!(
            "Tooling Efficiency Ablation {} | suite={} ({} items) | baseline={} | live={}",
            receipt.run_id,
            receipt.suite,
            receipt.item_ids.len(),
            receipt.baseline_arm,
            receipt.live_model_evaluated
        );
        for arm in &receipt.arms {
            let tok_s = arm
                .tokens_per_solved
                .map(|v| format!("{v:.0}"))
                .unwrap_or_else(|| "inf".into());
            let wall_s = arm
                .wall_s_per_solved
                .map(|v| format!("{v:.2}s"))
                .unwrap_or_else(|| "inf".into());
            println!(
                "  {:12} pass@1={:>5.1}% [{:.1}%,{:.1}%] schema={:>5}B tok/sol={:>7} wall/sol={:>7} med_turns={:.1} pareto={} gate={}",
                arm.arm_id,
                arm.pass_at_1 * 100.0,
                arm.wilson_ci_95[0] * 100.0,
                arm.wilson_ci_95[1] * 100.0,
                arm.tool_schema_bytes,
                tok_s,
                wall_s,
                arm.median_turns,
                if arm.pareto_optimal { "*" } else { "-" },
                arm.promotion.rule,
            );
        }
        for cmp in &receipt.comparisons {
            println!(
                "  vs {:<8}  {:<12} Δpass={:+.1}pp McNemar p={:.4} (Holm {:.4}) Wilc(tok p={:.4}, wall p={:.4}) -> {}",
                cmp.baseline_arm_id,
                cmp.arm_id,
                cmp.pass_at_1_delta * 100.0,
                cmp.mcnemar_p_raw,
                cmp.mcnemar_p_holm,
                cmp.wilcoxon_tokens.p_value,
                cmp.wilcoxon_wall_s.p_value,
                cmp.promotion.rule,
            );
        }
        if let Some(p) = &receipt.receipt_path {
            println!("  private receipt (0600): {p}");
        }
    }
    Ok(())
}
