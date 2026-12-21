//! Pre-Registered Tooling Efficiency Ablation Runner (`V0–V7`, `solve`, `rsi`, `factory`, `ops`).
//!
//! Runs matched-compute paired evaluation across canonical tool surfaces on the exact same
//! item list, refusing gateway aliases (`api.hanzo.ai` etc.) on live runs, halting fail-closed
//! if `infra_error_rate > 5%`, computing exact Wilson 95% CI, exact McNemar + Holm-Bonferroni
//! correction, exact paired Wilcoxon signed-rank on jointly solved items, 3D Pareto frontier
//! (`pass@1` ↑, `tokens/solved` ↓, `wall_s/solved` ↓), and exact promotion decisions, then
//! writing a private `0600` receipt JSON (`visibility: "private"`, `publishable: false`,
//! `trainable: false`).

use anyhow::{anyhow, bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;
use std::time::Instant;

use crate::backend::{Route, Routing};
use crate::contract::serialized_tool_schema_bytes;
use crate::learning::eval_receipt_v2::HostContentionThresholds;
use crate::reasoning::ReasoningEffort;

use super::super::confined::Sandbox;
use super::super::rsi::boundary::assert_engine_direct_url;
use super::super::toolkit::{toolkit_tools_json, ToolkitSpec};
use super::provenance::{check_infra_rate, Stamp, TaskOutcome};
use super::{load_suite, run_task_minimal_with_options, sealed};

mod cli;
mod mock;
pub mod stats;
pub use cli::run_cli;
use mock::start_ablation_mock;
pub use stats::{
    dominates_3d, evaluate_promotion, exact_mcnemar_p, exact_wilcoxon_signed_rank,
    holm_bonferroni, median_f64, pareto_frontier_3d, relative_cost_delta_pct, wilson_ci_95,
    ParetoPoint, PromotionDecision, WilcoxonResult,
};

/// Canonical pre-registered ablation arm identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AblationArmId {
    V0,
    V1,
    V2,
    V3,
    V4,
    V5,
    V6,
    V7Flat,
    V7Lazy,
    Solve,
    Rsi,
    Factory,
    FactoryLazy,
    Ops,
}

impl AblationArmId {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::V0 => "v0",
            Self::V1 => "v1",
            Self::V2 => "v2",
            Self::V3 => "v3",
            Self::V4 => "v4",
            Self::V5 => "v5",
            Self::V6 => "v6",
            Self::V7Flat => "v7-flat",
            Self::V7Lazy => "v7-lazy",
            Self::Solve => "solve",
            Self::Rsi => "rsi",
            Self::Factory => "factory",
            Self::FactoryLazy => "factory-lazy",
            Self::Ops => "ops",
        }
    }

    pub const fn description(self) -> &'static str {
        match self {
            Self::V0 => "V0 baseline: [shell]",
            Self::V1 => "V1 solve pair: [shell, repl]",
            Self::V2 => "V2 filesystem: [shell, fs]",
            Self::V3 => "V3 code intel: [shell, fs, code]",
            Self::V4 => "V4 core dev: [shell, repl, fs, code]",
            Self::V5 => "V5 +memory: [shell, repl, fs, code, memory]",
            Self::V6 => "V6 +lazy browser/computer: V4 + lazy [browser, computer]",
            Self::V7Flat => "V7 all-8 flat: [shell, repl, fs, code, memory, hanzo, browser, computer]",
            Self::V7Lazy => "V7 all-8 lazy: [shell, repl] + mount_tool -> [fs, code, memory, hanzo, browser, computer]",
            Self::Solve => "solve preset: [shell, repl]",
            Self::Rsi => "rsi preset: Zen 8 RSI toolkit (9 tools)",
            Self::Factory => "factory preset: [shell, repl, fs, code, memory, hanzo]",
            Self::FactoryLazy => "factory-lazy preset: [shell, repl] + mount_tool -> 6 lazy tools",
            Self::Ops => "ops preset: [shell, hanzo]",
        }
    }

    /// Build the exact [`ToolkitSpec`] for this ablation arm.
    pub fn toolkit_spec(self) -> Result<ToolkitSpec> {
        match self {
            Self::V0 => ToolkitSpec::from_explicit_tools("v0", &["shell"], &[], false),
            Self::V1 => Ok(ToolkitSpec::solve()),
            Self::V2 => ToolkitSpec::from_explicit_tools("v2", &["shell", "fs"], &[], false),
            Self::V3 => {
                ToolkitSpec::from_explicit_tools("v3", &["shell", "fs", "code"], &[], false)
            }
            Self::V4 => ToolkitSpec::from_explicit_tools(
                "v4",
                &["shell", "repl", "fs", "code"],
                &[],
                false,
            ),
            Self::V5 => ToolkitSpec::from_explicit_tools(
                "v5",
                &["shell", "repl", "fs", "code", "memory"],
                &[],
                false,
            ),
            Self::V6 => ToolkitSpec::from_explicit_tools(
                "v6",
                &["shell", "repl", "fs", "code"],
                &["browser", "computer"],
                true,
            ),
            Self::V7Flat => ToolkitSpec::from_explicit_tools(
                "v7-flat",
                &[
                    "shell", "repl", "fs", "code", "memory", "hanzo", "browser", "computer",
                ],
                &[],
                false,
            ),
            Self::V7Lazy => ToolkitSpec::from_explicit_tools(
                "v7-lazy",
                &["shell", "repl"],
                &["fs", "code", "memory", "hanzo", "browser", "computer"],
                true,
            ),
            Self::Solve => Ok(ToolkitSpec::solve()),
            Self::Rsi => Ok(ToolkitSpec::rsi()),
            Self::Factory => Ok(ToolkitSpec::factory()),
            Self::FactoryLazy => Ok(ToolkitSpec::factory_lazy()),
            Self::Ops => Ok(ToolkitSpec::ops()),
        }
    }

    /// Parse a single arm token (`v7` expands to `[V7Flat, V7Lazy]` for direct flat-vs-lazy comparison).
    pub fn parse_token(raw: &str) -> Result<Vec<Self>> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "v0" => Ok(vec![Self::V0]),
            "v1" => Ok(vec![Self::V1]),
            "v2" => Ok(vec![Self::V2]),
            "v3" => Ok(vec![Self::V3]),
            "v4" => Ok(vec![Self::V4]),
            "v5" => Ok(vec![Self::V5]),
            "v6" => Ok(vec![Self::V6]),
            "v7" => Ok(vec![Self::V7Flat, Self::V7Lazy]),
            "v7-flat" | "v7_flat" | "v7flat" => Ok(vec![Self::V7Flat]),
            "v7-lazy" | "v7_lazy" | "v7lazy" => Ok(vec![Self::V7Lazy]),
            "solve" => Ok(vec![Self::Solve]),
            "rsi" => Ok(vec![Self::Rsi]),
            "factory" => Ok(vec![Self::Factory]),
            "factory-lazy" | "factory_lazy" | "factory:lazy" => Ok(vec![Self::FactoryLazy]),
            "ops" => Ok(vec![Self::Ops]),
            other => bail!(
                "unknown ablation arm '{other}' (expected: v0..v7, v7-flat, v7-lazy, solve, rsi, factory, factory-lazy, ops)"
            ),
        }
    }

    /// Default full pre-registered `V0–V7` matrix.
    pub fn default_matrix() -> Vec<Self> {
        vec![
            Self::V0,
            Self::V1,
            Self::V2,
            Self::V3,
            Self::V4,
            Self::V5,
            Self::V6,
            Self::V7Flat,
            Self::V7Lazy,
        ]
    }
}

/// Parse a comma-separated `--arms` list deterministically with deduplication.
pub fn parse_arm_list(expr: &str) -> Result<Vec<AblationArmId>> {
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        bail!("--arms cannot be empty");
    }
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for part in trimmed.split(',') {
        let tok = part.trim();
        if tok.is_empty() {
            bail!("malformed --arms list '{expr}': empty entry");
        }
        for arm in AblationArmId::parse_token(tok)? {
            if seen.insert(arm) {
                out.push(arm);
            }
        }
    }
    Ok(out)
}

/// Input configuration for `gen eval ablation`.
#[derive(Debug, Clone)]
pub struct AblationConfig {
    pub arms: Vec<AblationArmId>,
    pub baseline: Option<AblationArmId>,
    pub suite: String,
    pub max_items: Option<usize>,
    pub mock: bool,
    pub api_base: Option<String>,
    pub checkpoint_sha256: Option<String>,
    pub model: Option<String>,
    pub token: Option<String>,
    pub max_steps: Option<u32>,
    pub effort: Option<ReasoningEffort>,
    pub no_sandbox: bool,
    pub out: Option<PathBuf>,
}

impl Default for AblationConfig {
    fn default() -> Self {
        Self {
            arms: AblationArmId::default_matrix(),
            baseline: None,
            suite: "core".to_string(),
            max_items: None,
            mock: false,
            api_base: None,
            checkpoint_sha256: None,
            model: None,
            token: None,
            max_steps: None,
            effort: None,
            no_sandbox: false,
            out: None,
        }
    }
}

/// Per-item execution record within an ablation arm.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AblationItemResult {
    pub task_id: String,
    pub outcome: TaskOutcome,
    pub scored: bool,
    pub passed: bool,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cached_tokens: u64,
    pub total_tokens: u64,
    pub wall_s: f64,
    pub turns: u64,
    pub steps: u32,
    pub tool_calls: u64,
    pub request_ids: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Aggregate metrics for one arm across the matched item list.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AblationArmSummary {
    pub arm_id: String,
    pub description: String,
    pub toolkit_expr: String,
    pub lazy_mount: bool,
    pub eager_tools: Vec<String>,
    pub lazy_tools: Vec<String>,
    pub effective_tool_count: usize,
    pub tool_schema_bytes: usize,
    pub passed: usize,
    pub scored_total: usize,
    pub total_items: usize,
    pub infra_errors: usize,
    pub contended: usize,
    pub infra_error_rate: f64,
    pub pass_at_1: f64,
    pub wilson_ci_95: [f64; 2],
    pub total_tokens: u64,
    pub total_input_tokens: u64,
    pub total_output_tokens: u64,
    pub total_cached_tokens: u64,
    pub tokens_per_solved: Option<f64>,
    pub total_wall_s: f64,
    pub wall_s_per_solved: Option<f64>,
    pub median_turns: f64,
    pub pareto_optimal: bool,
    pub promotion: PromotionDecision,
    pub items: Vec<AblationItemResult>,
}

/// Pairwise matched comparison of a candidate arm against the baseline (`V0`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AblationComparison {
    pub arm_id: String,
    pub baseline_arm_id: String,
    pub n_paired_scored: usize,
    pub a_both_pass: u64,
    pub b_baseline_only: u64,
    pub c_candidate_only: u64,
    pub d_both_fail: u64,
    pub pass_at_1_delta: f64,
    pub mcnemar_p_raw: f64,
    pub mcnemar_p_holm: f64,
    pub n_jointly_solved: usize,
    pub wilcoxon_tokens: WilcoxonResult,
    pub wilcoxon_wall_s: WilcoxonResult,
    pub tokens_per_solved_delta_pct: Option<f64>,
    pub wall_s_per_solved_delta_pct: Option<f64>,
    pub schema_bytes_delta: i64,
    pub promotion: PromotionDecision,
}

/// Private `0600` receipt emitted by `gen eval ablation`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AblationReceipt {
    pub schema_version: String,
    pub visibility: String,
    pub publishable: bool,
    pub trainable: bool,
    pub run_id: String,
    pub generated_at: String,
    pub suite: String,
    pub item_ids: Vec<String>,
    pub baseline_arm: String,
    pub live_model_evaluated: bool,
    pub api_base: String,
    pub model_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engine_build: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub receipt_path: Option<String>,
    pub arms: Vec<AblationArmSummary>,
    pub comparisons: Vec<AblationComparison>,
    pub pareto_frontier: Vec<String>,
    pub promoted_arms: Vec<String>,
}

fn new_ablation_run_id() -> String {
    let mut b = [0u8; 6];
    rand::RngCore::fill_bytes(&mut rand::rngs::OsRng, &mut b);
    let hex: String = b.iter().map(|x| format!("{x:02x}")).collect();
    format!("abl-{}-{hex}", Utc::now().format("%Y%m%d%H%M%S"))
}

fn default_private_receipt_path(run_id: &str) -> PathBuf {
    if let Ok(dir) = std::env::var("HANZO_ABLATION_DIR") {
        if !dir.trim().is_empty() {
            return PathBuf::from(dir).join(format!("{run_id}.json"));
        }
    }
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    home.join(".hanzo").join("eval").join(format!("{run_id}.json"))
}

/// Validate engine-direct `--api-base` (refuses `api.hanzo.ai` and all gateway aliases).
pub fn validate_ablation_api_base(api_base: &str) -> Result<String> {
    assert_engine_direct_url(api_base)
}

/// Execute the full pre-registered tooling efficiency ablation study.
pub async fn run_ablation(cfg: AblationConfig) -> Result<AblationReceipt> {
    if cfg.arms.is_empty() {
        bail!("ablation requires at least one arm");
    }
    if cfg.mock && cfg.api_base.is_some() {
        bail!("--mock and --api-base are mutually exclusive");
    }

    let (suite_name, mut tasks) = load_suite(&cfg.suite)?;
    if let Some(limit) = cfg.max_items {
        if limit == 0 {
            bail!("--max-items must be >= 1");
        }
        tasks.truncate(limit);
    }
    if tasks.is_empty() {
        bail!("suite '{suite_name}' has zero items to evaluate");
    }
    let is_sealed = sealed::any(&tasks);
    if is_sealed && (cfg.mock || cfg.checkpoint_sha256.is_none()) {
        bail!(
            "suite '{suite_name}' is sealed: requires engine-direct --api-base AND --checkpoint-sha256"
        );
    }

    // Validate engine-direct URL FIRST so gateway aliases (api.hanzo.ai etc.) always fail closed immediately.
    let validated_api_base = if cfg.mock {
        None
    } else {
        let raw_base = cfg.api_base.as_deref().ok_or_else(|| {
            anyhow!(
                "ablation requires either --mock (offline CI) or engine-direct --api-base <url> (never api.hanzo.ai gateway aliases)"
            )
        })?;
        Some(validate_ablation_api_base(raw_base)?)
    };

    let sandbox = if cfg.no_sandbox {
        Sandbox::Host
    } else {
        Sandbox::detect()
    };
    if is_sealed || (!cfg.mock && cfg.checkpoint_sha256.is_some()) {
        sandbox.require_kernel()?;
    }

    let (api_url, token, model_id, verified_engine, ckpt_sha, engine_build, _mock_guard) =
        if cfg.mock {
            let (url, guard) = start_ablation_mock().await?;
            let model = cfg
                .model
                .clone()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "deterministic-ablation-mock-v1".to_string());
            (url, "mock-local-token".to_string(), model, None, None, None, Some(guard))
        } else {
            let clean_base = validated_api_base.expect("validated above");
            if let Some(sha) = cfg.checkpoint_sha256.as_deref() {
                let eng = crate::learning::engine_identity::verify(
                    &clean_base,
                    sha,
                    cfg.model.as_deref(),
                    cfg.token.clone(),
                )
                .await?;
                let model = eng.model_id.clone();
                let ckpt = Some(eng.base_model_sha256.clone());
                let build = Some(eng.build.clone());
                (
                    eng.url.clone(),
                    cfg.token.clone().unwrap_or_else(|| "local".into()),
                    model,
                    Some(eng),
                    ckpt,
                    build,
                    None,
                )
            } else {
                // Best-effort probe of /v1/learning/identity on direct loopback/LAN engine.
                let (probed_sha, probed_build, probed_model) =
                    probe_direct_identity(&clean_base).await;
                let model = cfg
                    .model
                    .clone()
                    .filter(|s| !s.trim().is_empty())
                    .or(probed_model)
                    .unwrap_or_else(|| "local-engine".to_string());
                (
                    clean_base,
                    cfg.token.clone().unwrap_or_else(|| "local".into()),
                    model,
                    None,
                    probed_sha,
                    probed_build,
                    None,
                )
            }
        };

    let routing = Route::Via(Routing::Gateway {
        api: api_url.clone(),
        token: token.clone(),
        org: None,
        model: model_id.clone(),
        small_fast_model: model_id.clone(),
        context_window: 200_000,
    });

    let stamp = Stamp {
        checkpoint_sha256: ckpt_sha.clone(),
        engine_build: engine_build.clone(),
        trainable: false, // Ablation receipts are ALWAYS private & non-trainable.
        pinned_model: verified_engine.as_ref().map(|e| e.model_id.clone()),
        thresholds: if cfg.mock {
            HostContentionThresholds::functional_mock()
        } else {
            HostContentionThresholds::from_env()
        },
        sandbox,
    };

    let baseline_id = cfg.baseline.unwrap_or_else(|| {
        if cfg.arms.contains(&AblationArmId::V0) {
            AblationArmId::V0
        } else {
            cfg.arms[0]
        }
    });
    if !cfg.arms.contains(&baseline_id) {
        bail!(
            "--baseline '{}' must be included in --arms",
            baseline_id.as_str()
        );
    }

    let mut arm_summaries: Vec<AblationArmSummary> = Vec::with_capacity(cfg.arms.len());
    let mut infra_halt: Option<anyhow::Error> = None;

    for &arm in &cfg.arms {
        let spec = arm.toolkit_spec()?;
        let initial_tools = toolkit_tools_json(&spec);
        let schema_bytes = serialized_tool_schema_bytes(&initial_tools);
        let eager_tools: Vec<String> = spec.tool_names().into_iter().map(str::to_string).collect();
        let lazy_tools: Vec<String> = spec
            .lazy_capabilities()
            .into_iter()
            .map(str::to_string)
            .collect();

        let mut items = Vec::with_capacity(tasks.len());
        for task in &tasks {
            let t0 = Instant::now();
            let raw_res = run_task_minimal_with_options(
                task,
                &routing,
                &model_id,
                cfg.max_steps,
                &stamp,
                None,
                cfg.effort,
                None,
                spec.clone(),
            )
            .await?;
            let wall_s = (raw_res.duration_ms as f64 / 1000.0).max(t0.elapsed().as_secs_f64().min(0.000_001));
            let res = sealed::conceal(task, raw_res);
            if let Some(eng) = &verified_engine {
                eng.recheck(cfg.token.clone()).await?;
            }
            let total_tokens = res.input_tokens.saturating_add(res.output_tokens);
            items.push(AblationItemResult {
                task_id: res.task_id,
                outcome: res.stamped.outcome,
                scored: res.stamped.scored(),
                passed: res.stamped.scored() && res.stamped.outcome == TaskOutcome::Pass,
                input_tokens: res.input_tokens,
                output_tokens: res.output_tokens,
                cached_tokens: res.cached_tokens,
                total_tokens,
                wall_s,
                turns: res.turns,
                steps: res.steps,
                tool_calls: res.tool_calls,
                request_ids: res.stamped.request_ids,
                error: res.error,
            });
        }

        let summary = summarize_arm(
            arm,
            &spec,
            eager_tools,
            lazy_tools,
            schema_bytes,
            items,
        );
        if let Err(err) = check_infra_rate(summary.infra_errors, summary.total_items) {
            infra_halt = Some(anyhow!("arm '{}': {err}", summary.arm_id));
            arm_summaries.push(summary);
            break;
        }
        arm_summaries.push(summary);
    }

    let run_id = new_ablation_run_id();
    let receipt_path = cfg
        .out
        .clone()
        .unwrap_or_else(|| default_private_receipt_path(&run_id));

    let (comparisons, pareto_frontier, promoted_arms) = if infra_halt.is_none() {
        finalize_statistics_and_pareto(&mut arm_summaries, baseline_id.as_str())
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };

    let receipt = AblationReceipt {
        schema_version: "hanzo-gen-ablation/v1".to_string(),
        visibility: "private".to_string(),
        publishable: false,
        trainable: false,
        run_id,
        generated_at: Utc::now().to_rfc3339(),
        suite: suite_name,
        item_ids: tasks.iter().map(|t| t.id.clone()).collect(),
        baseline_arm: baseline_id.as_str().to_string(),
        live_model_evaluated: !cfg.mock,
        api_base: api_url,
        model_id,
        checkpoint_sha256: ckpt_sha,
        engine_build,
        receipt_path: Some(receipt_path.display().to_string()),
        arms: arm_summaries,
        comparisons,
        pareto_frontier,
        promoted_arms,
    };

    if let Some(parent) = receipt_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating receipt directory '{}'", parent.display()))?;
    }
    let payload = serde_json::to_vec_pretty(&receipt)?;
    crate::private::write(&receipt_path, &payload)
        .with_context(|| format!("writing private 0600 ablation receipt '{}'", receipt_path.display()))?;

    if let Some(err) = infra_halt {
        return Err(err);
    }
    Ok(receipt)
}

fn summarize_arm(
    arm: AblationArmId,
    spec: &ToolkitSpec,
    eager_tools: Vec<String>,
    lazy_tools: Vec<String>,
    tool_schema_bytes: usize,
    items: Vec<AblationItemResult>,
) -> AblationArmSummary {
    let total_items = items.len();
    let infra_errors = items
        .iter()
        .filter(|it| it.outcome == TaskOutcome::InfraError)
        .count();
    let contended = items
        .iter()
        .filter(|it| it.outcome != TaskOutcome::InfraError && !it.scored)
        .count();
    let scored_items: Vec<&AblationItemResult> = items.iter().filter(|it| it.scored).collect();
    let scored_total = scored_items.len();
    let passed = scored_items.iter().filter(|it| it.passed).count();

    let pass_at_1 = if scored_total > 0 {
        passed as f64 / scored_total as f64
    } else {
        0.0
    };
    let wilson = wilson_ci_95(passed, scored_total);
    let total_input_tokens: u64 = scored_items.iter().map(|it| it.input_tokens).sum();
    let total_output_tokens: u64 = scored_items.iter().map(|it| it.output_tokens).sum();
    let total_cached_tokens: u64 = scored_items.iter().map(|it| it.cached_tokens).sum();
    let total_tokens: u64 = scored_items.iter().map(|it| it.total_tokens).sum();
    let total_wall_s: f64 = scored_items.iter().map(|it| it.wall_s).sum();

    let tokens_per_solved = (passed > 0).then(|| total_tokens as f64 / passed as f64);
    let wall_s_per_solved = (passed > 0).then(|| total_wall_s / passed as f64);
    let turns_vec: Vec<f64> = scored_items.iter().map(|it| it.turns as f64).collect();
    let median_turns = median_f64(&turns_vec);
    let infra_error_rate = if total_items > 0 {
        infra_errors as f64 / total_items as f64
    } else {
        0.0
    };

    AblationArmSummary {
        arm_id: arm.as_str().to_string(),
        description: arm.description().to_string(),
        toolkit_expr: spec.canonical_expr(),
        lazy_mount: spec.is_lazy(),
        effective_tool_count: eager_tools.len(),
        eager_tools,
        lazy_tools,
        tool_schema_bytes,
        passed,
        scored_total,
        total_items,
        infra_errors,
        contended,
        infra_error_rate,
        pass_at_1,
        wilson_ci_95: wilson,
        total_tokens,
        total_input_tokens,
        total_output_tokens,
        total_cached_tokens,
        tokens_per_solved,
        total_wall_s,
        wall_s_per_solved,
        median_turns,
        pareto_optimal: false,
        promotion: PromotionDecision {
            promoted: false,
            rule: "pending".to_string(),
            reason: String::new(),
        },
        items,
    }
}

/// Compute pairwise McNemar + Holm-Bonferroni, Wilcoxon on jointly solved items,
/// 3D Pareto frontier, and promotion decisions across all arms.
pub fn finalize_statistics_and_pareto(
    arms: &mut [AblationArmSummary],
    baseline_arm_id: &str,
) -> (Vec<AblationComparison>, Vec<String>, Vec<String>) {
    // 1. 3D Pareto frontier across all arms.
    let pts: Vec<ParetoPoint> = arms
        .iter()
        .map(|a| ParetoPoint {
            pass_at_1: a.pass_at_1,
            tokens_per_solved: a.tokens_per_solved,
            wall_s_per_solved: a.wall_s_per_solved,
        })
        .collect();
    let pareto_mask = pareto_frontier_3d(&pts);
    let mut pareto_frontier = Vec::new();
    for (arm, &is_opt) in arms.iter_mut().zip(pareto_mask.iter()) {
        arm.pareto_optimal = is_opt;
        if is_opt {
            pareto_frontier.push(arm.arm_id.clone());
        }
    }

    let Some(base_idx) = arms.iter().position(|a| a.arm_id == baseline_arm_id) else {
        return (Vec::new(), pareto_frontier, Vec::new());
    };
    let baseline = arms[base_idx].clone();
    arms[base_idx].promotion = PromotionDecision {
        promoted: false,
        rule: "baseline".to_string(),
        reason: "reference baseline arm".to_string(),
    };

    let base_map: BTreeMap<&str, &AblationItemResult> = baseline
        .items
        .iter()
        .map(|it| (it.task_id.as_str(), it))
        .collect();

    // 2. Gather raw pairwise stats vs baseline for all non-baseline arms.
    let mut cand_indices = Vec::new();
    let mut raw_mcnemar_ps = Vec::new();
    let mut drafts: Vec<AblationComparison> = Vec::new();

    for (idx, arm) in arms.iter().enumerate() {
        if idx == base_idx {
            continue;
        }
        let (mut a, mut b, mut c, mut d) = (0u64, 0u64, 0u64, 0u64);
        let mut base_toks = Vec::new();
        let mut cand_toks = Vec::new();
        let mut base_wall = Vec::new();
        let mut cand_wall = Vec::new();

        for item in &arm.items {
            let Some(&b_item) = base_map.get(item.task_id.as_str()) else {
                continue;
            };
            if !b_item.scored || !item.scored {
                continue;
            }
            match (b_item.passed, item.passed) {
                (true, true) => {
                    a += 1;
                    base_toks.push(b_item.total_tokens as f64);
                    cand_toks.push(item.total_tokens as f64);
                    base_wall.push(b_item.wall_s);
                    cand_wall.push(item.wall_s);
                }
                (true, false) => b += 1,
                (false, true) => c += 1,
                (false, false) => d += 1,
            }
        }
        let p_raw = exact_mcnemar_p(b, c);
        let wilc_tok = exact_wilcoxon_signed_rank(&base_toks, &cand_toks);
        let wilc_wall = exact_wilcoxon_signed_rank(&base_wall, &cand_wall);
        let tok_delta_pct = relative_cost_delta_pct(baseline.tokens_per_solved, arm.tokens_per_solved);
        let wall_delta_pct = relative_cost_delta_pct(baseline.wall_s_per_solved, arm.wall_s_per_solved);

        cand_indices.push(idx);
        raw_mcnemar_ps.push(p_raw);
        drafts.push(AblationComparison {
            arm_id: arm.arm_id.clone(),
            baseline_arm_id: baseline.arm_id.clone(),
            n_paired_scored: (a + b + c + d) as usize,
            a_both_pass: a,
            b_baseline_only: b,
            c_candidate_only: c,
            d_both_fail: d,
            pass_at_1_delta: arm.pass_at_1 - baseline.pass_at_1,
            mcnemar_p_raw: p_raw,
            mcnemar_p_holm: p_raw,
            n_jointly_solved: a as usize,
            wilcoxon_tokens: wilc_tok,
            wilcoxon_wall_s: wilc_wall,
            tokens_per_solved_delta_pct: tok_delta_pct,
            wall_s_per_solved_delta_pct: wall_delta_pct,
            schema_bytes_delta: arm.tool_schema_bytes as i64 - baseline.tool_schema_bytes as i64,
            promotion: PromotionDecision {
                promoted: false,
                rule: "pending".to_string(),
                reason: String::new(),
            },
        });
    }

    // 3. Apply Holm-Bonferroni correction across all candidate arms and evaluate promotion gate.
    let holm_ps = holm_bonferroni(&raw_mcnemar_ps);
    let mut promoted_arms = Vec::new();
    for ((draft, &arm_idx), &p_holm) in drafts
        .iter_mut()
        .zip(cand_indices.iter())
        .zip(holm_ps.iter())
    {
        draft.mcnemar_p_holm = p_holm;
        let decision = evaluate_promotion(
            draft.pass_at_1_delta,
            p_holm,
            draft.tokens_per_solved_delta_pct,
            draft.wall_s_per_solved_delta_pct,
            arms[arm_idx].infra_error_rate,
        );
        if decision.promoted {
            promoted_arms.push(arms[arm_idx].arm_id.clone());
        }
        arms[arm_idx].promotion = decision.clone();
        draft.promotion = decision;
    }

    (drafts, pareto_frontier, promoted_arms)
}

async fn probe_direct_identity(api_base: &str) -> (Option<String>, Option<String>, Option<String>) {
    let url = format!("{}/v1/learning/identity", api_base.trim_end_matches('/'));
    let Ok(client) = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(5))
        .no_proxy()
        .build()
    else {
        return (None, None, None);
    };
    let Ok(resp) = client.get(&url).send().await else {
        return (None, None, None);
    };
    if !resp.status().is_success() {
        return (None, None, None);
    }
    let Ok(val) = resp.json::<Value>().await else {
        return (None, None, None);
    };
    let sha = val
        .get("base_model_sha256")
        .and_then(Value::as_str)
        .map(str::to_string);
    let build = val
        .get("engine_build")
        .and_then(Value::as_str)
        .map(str::to_string);
    let model = val
        .get("model_id")
        .and_then(Value::as_str)
        .map(str::to_string);
    (sha, build, model)
}
