//! CLI handler for `gen eval run --manifest <suite.json> [policy flags]`.

use std::path::PathBuf;

use anyhow::{anyhow, bail, Context, Result};

use crate::root::Root;
use crate::wedges::HmemMode;

use super::{run_manifest, write_private_receipt, AbstentionPolicy, EvalPolicy, VerifiedReceipt};

const MANIFEST_HELP: &str = "\
gen eval run --manifest — pure data-driven Rust evaluator

USAGE:
  gen eval run --manifest <suite.json> \\
    [--policy <policy.json>] \\
    [--engine-url <http://127.0.0.1:36900>] \\
    [--checkpoint-sha256 <64-hex>] \\
    [--model <id>] \\
    [--hmem-mode <off|gate|combined>] \\
    [--controller-sha256 <64-hex>] \\
    [--abstention <none|calibrated_unknown>] \\
    [--min-confidence <0..1>] \\
    [--min-margin <0..1>] \\
    [--sc-k <n>] \\
    [--max-tokens <1024>] \\
    [--temperature <0.0>] \\
    [--per-item-timeout-s <180>] \\
    [--max-infra-error-rate <0.05>] \\
    [--max-consecutive-infra-errors <5>] \\
    [--baseline-receipt <receipt.json>] \\
    [--token <bearer>] \\
    [--out <receipt.json>] \\
    [--json]

INVARIANTS:
  - Refuses api.hanzo.ai and all non-loopback gateway aliases.
  - Verifies dataset SHA-256 + /v1/learning/identity before item 0 and after final item.
  - Hard per-item timeout + fail-fast consecutive infra-error circuit breaker.
  - Exact Wilson 95% CI + exact paired McNemar p via hanzo-rsi.
  - Writes private 0600 trainable:false receipt JSON with receipt_sha256.";

/// Parsed CLI arguments for `gen eval run --manifest ...`.
#[derive(Debug, Clone)]
pub struct ManifestCliArgs {
    pub manifest: PathBuf,
    pub policy: EvalPolicy,
    pub out: Option<PathBuf>,
    pub json: bool,
}

/// True iff `args` requests the declarative `--manifest` evaluator.
pub fn has_manifest_flag(args: &[String]) -> bool {
    args.iter()
        .any(|a| a == "--manifest" || a.starts_with("--manifest="))
}

/// Parse `gen eval run --manifest ...` arguments into [`ManifestCliArgs`].
pub fn parse_args(args: &[String]) -> Result<Option<ManifestCliArgs>> {
    let mut manifest: Option<PathBuf> = None;
    let mut policy_path: Option<PathBuf> = None;
    let mut engine_url: Option<String> = None;
    let mut checkpoint_sha256: Option<String> = None;
    let mut model: Option<String> = None;
    let mut hmem_mode: Option<HmemMode> = None;
    let mut controller_sha256: Option<String> = None;
    let mut abstention_mode: Option<String> = None;
    let mut min_confidence: Option<f64> = None;
    let mut min_margin: Option<f64> = None;
    let mut sc_k: Option<usize> = None;
    let mut max_tokens: Option<u32> = None;
    let mut temperature: Option<f64> = None;
    let mut per_item_timeout_s: Option<u64> = None;
    let mut max_infra_error_rate: Option<f64> = None;
    let mut max_consecutive_infra_errors: Option<usize> = None;
    let mut baseline_receipt: Option<PathBuf> = None;
    let mut token: Option<String> = None;
    let mut out: Option<PathBuf> = None;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        let raw = args[i].as_str();
        let (flag, inline_val) = match raw.split_once('=') {
            Some((k, v)) => (k, Some(v)),
            None => (raw, None),
        };
        let take_val = |idx: &mut usize, f: &str, inline: Option<&str>| -> Result<String> {
            if let Some(v) = inline {
                return Ok(v.to_string());
            }
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| anyhow!("{f} requires a value"))
        };

        match flag {
            "-h" | "--help" => return Ok(None),
            "--json" => json = true,
            "--manifest" => manifest = Some(PathBuf::from(take_val(&mut i, flag, inline_val)?)),
            "--policy" => policy_path = Some(PathBuf::from(take_val(&mut i, flag, inline_val)?)),
            "--engine-url" => engine_url = Some(take_val(&mut i, flag, inline_val)?),
            "--checkpoint-sha256" | "--expected-checkpoint-sha256" => {
                checkpoint_sha256 = Some(take_val(&mut i, flag, inline_val)?);
            }
            "--model" => model = Some(take_val(&mut i, flag, inline_val)?),
            "--hmem-mode" => {
                hmem_mode = Some(HmemMode::parse(&take_val(&mut i, flag, inline_val)?)?)
            }
            "--controller-sha256" => {
                controller_sha256 = Some(take_val(&mut i, flag, inline_val)?);
            }
            "--abstention" => abstention_mode = Some(take_val(&mut i, flag, inline_val)?),
            "--min-confidence" => {
                min_confidence = Some(
                    take_val(&mut i, flag, inline_val)?
                        .parse()
                        .map_err(|_| anyhow!("--min-confidence must be a finite number"))?,
                );
            }
            "--min-margin" => {
                min_margin = Some(
                    take_val(&mut i, flag, inline_val)?
                        .parse()
                        .map_err(|_| anyhow!("--min-margin must be a finite number"))?,
                );
            }
            "--sc-k" => {
                sc_k = Some(
                    take_val(&mut i, flag, inline_val)?
                        .parse()
                        .map_err(|_| anyhow!("--sc-k must be a positive integer"))?,
                );
            }
            "--max-tokens" => {
                max_tokens = Some(
                    take_val(&mut i, flag, inline_val)?
                        .parse()
                        .map_err(|_| anyhow!("--max-tokens must be a positive integer"))?,
                );
            }
            "--temperature" => {
                temperature = Some(
                    take_val(&mut i, flag, inline_val)?
                        .parse()
                        .map_err(|_| anyhow!("--temperature must be a finite number"))?,
                );
            }
            "--per-item-timeout-s" => {
                per_item_timeout_s = Some(
                    take_val(&mut i, flag, inline_val)?
                        .parse()
                        .map_err(|_| anyhow!("--per-item-timeout-s must be a positive integer"))?,
                );
            }
            "--max-infra-error-rate" => {
                max_infra_error_rate =
                    Some(take_val(&mut i, flag, inline_val)?.parse().map_err(|_| {
                        anyhow!("--max-infra-error-rate must be a number in [0, 1]")
                    })?);
            }
            "--max-consecutive-infra-errors" => {
                max_consecutive_infra_errors =
                    Some(take_val(&mut i, flag, inline_val)?.parse().map_err(|_| {
                        anyhow!("--max-consecutive-infra-errors must be a positive integer")
                    })?);
            }
            "--baseline-receipt" => {
                baseline_receipt = Some(PathBuf::from(take_val(&mut i, flag, inline_val)?));
            }
            "--token" => token = Some(take_val(&mut i, flag, inline_val)?),
            "--out" => out = Some(PathBuf::from(take_val(&mut i, flag, inline_val)?)),
            other => bail!("unexpected argument '{other}' to `gen eval run --manifest`"),
        }
        i += 1;
    }

    let manifest = manifest.ok_or_else(|| anyhow!("--manifest <suite.json> is required"))?;

    let mut policy = if let Some(p) = &policy_path {
        let raw = std::fs::read_to_string(p)
            .with_context(|| format!("reading eval policy '{}'", p.display()))?;
        serde_json::from_str::<EvalPolicy>(&raw)
            .with_context(|| format!("parsing eval policy '{}'", p.display()))?
    } else {
        EvalPolicy {
            engine_url: String::new(),
            expected_checkpoint_sha256: String::new(),
            model: None,
            hmem_mode: HmemMode::Off,
            controller_sha256: None,
            abstention: AbstentionPolicy::None,
            max_tokens: 1024,
            temperature: 0.0,
            per_item_timeout_s: 180,
            max_infra_error_rate: 0.05,
            max_consecutive_infra_errors: 5,
            baseline_receipt: None,
            token: None,
        }
    };

    if let Some(v) = engine_url {
        policy.engine_url = v;
    }
    if let Some(v) = checkpoint_sha256 {
        policy.expected_checkpoint_sha256 = v;
    }
    if let Some(v) = model {
        policy.model = Some(v);
    }
    if let Some(v) = hmem_mode {
        policy.hmem_mode = v;
    }
    if let Some(v) = controller_sha256 {
        policy.controller_sha256 = Some(v);
    }
    if let Some(v) = max_tokens {
        policy.max_tokens = v;
    }
    if let Some(v) = temperature {
        policy.temperature = v;
    }
    if let Some(v) = per_item_timeout_s {
        policy.per_item_timeout_s = v;
    }
    if let Some(v) = max_infra_error_rate {
        policy.max_infra_error_rate = v;
    }
    if let Some(v) = max_consecutive_infra_errors {
        policy.max_consecutive_infra_errors = v;
    }
    if let Some(v) = baseline_receipt {
        policy.baseline_receipt = Some(v);
    }
    if let Some(v) = token {
        policy.token = Some(v);
    }

    if let Some(mode) = abstention_mode.as_deref() {
        match mode.trim().to_ascii_lowercase().as_str() {
            "none" | "off" => policy.abstention = AbstentionPolicy::None,
            "calibrated_unknown" | "calibrated-unknown" | "calibrated" => {
                policy.abstention = AbstentionPolicy::CalibratedUnknown {
                    min_confidence: min_confidence.unwrap_or(0.70),
                    min_margin: min_margin.unwrap_or(0.15),
                    sc_k: sc_k.unwrap_or(1),
                };
            }
            other => bail!("invalid --abstention '{other}' (expected: none | calibrated_unknown)"),
        }
    } else if min_confidence.is_some() || min_margin.is_some() || sc_k.is_some() {
        let (base_c, base_m, base_k) = match policy.abstention {
            AbstentionPolicy::CalibratedUnknown {
                min_confidence: c,
                min_margin: m,
                sc_k: k,
            } => (c, m, k),
            AbstentionPolicy::None => (0.70, 0.15, 1),
        };
        policy.abstention = AbstentionPolicy::CalibratedUnknown {
            min_confidence: min_confidence.unwrap_or(base_c),
            min_margin: min_margin.unwrap_or(base_m),
            sc_k: sc_k.unwrap_or(base_k),
        };
    }

    policy.validate()?;

    Ok(Some(ManifestCliArgs {
        manifest,
        policy,
        out,
        json,
    }))
}

/// CLI entrypoint for `gen eval run --manifest <suite.json> ...`.
pub async fn run_cli(args: &[String], root: Option<Root>) -> Result<()> {
    let Some(parsed) = parse_args(args)? else {
        println!("{MANIFEST_HELP}");
        return Ok(());
    };

    let receipt = run_manifest(&parsed.manifest, &parsed.policy, None).await?;
    let receipt_path = parsed.out.unwrap_or_else(|| {
        root.as_ref()
            .map(|r| {
                r.hanzo()
                    .join("eval")
                    .join(format!("{}.json", receipt.run_id))
            })
            .unwrap_or_else(|| std::env::temp_dir().join(format!("{}.json", receipt.run_id)))
    });
    write_private_receipt(&receipt_path, &receipt)?;

    if parsed.json {
        println!("{}", serde_json::to_string_pretty(&receipt)?);
    } else {
        print_summary(&receipt, &receipt_path);
    }
    Ok(())
}

fn print_summary(receipt: &VerifiedReceipt, receipt_path: &std::path::Path) {
    let m = &receipt.metrics;
    println!(
        "Manifest Eval {} | suite={} ({}) | grader={} | model={} | hmem={}",
        receipt.run_id,
        receipt.manifest.id,
        receipt.manifest.suite_kind,
        receipt.manifest.grader.as_str(),
        receipt.engine.model_id,
        receipt.engine.session_memory_mode,
    );
    println!(
        "  pass={}/{} ({:.2}%) wilson95=[{:.2}%, {:.2}%] infra={}/{} ({:.2}%)",
        m.n_passed,
        m.n_scored,
        m.pass_rate * 100.0,
        m.wilson_ci_95.lower * 100.0,
        m.wilson_ci_95.upper * 100.0,
        m.n_infra_error,
        m.n_total,
        m.infra_error_rate * 100.0,
    );
    if let Some(o) = &m.omniscience {
        println!(
            "  omniscience: acc={:.2}% abstain={:.2}% halluc={:.2}% non_halluc={:.2}% net={:+.2}pp",
            o.accuracy * 100.0,
            o.abstention_rate * 100.0,
            o.hallucination_rate * 100.0,
            o.non_hallucination_rate * 100.0,
            o.omniscience_index_pct,
        );
    }
    if let Some(p) = &receipt.paired_vs_baseline {
        println!(
            "  vs {} (n={}): delta={:+.2}pp b={} c={} exact_mcnemar_p={:.4}",
            p.baseline_run_id,
            p.paired_items,
            p.delta_pp,
            p.b_baseline_only,
            p.c_candidate_only,
            p.exact_mcnemar_p,
        );
    }
    println!(
        "  private receipt (0600, trainable={}): {} (sha256={})",
        receipt.trainable,
        receipt_path.display(),
        &receipt.receipt_sha256[..16],
    );
}
