//! Pure-Rust Terminal-Bench 4.1 evaluator (`gen eval wedge terminal-bench`).
//!
//! Enforces strict confinement (`confined: true`, native `hanzo-vm` isolation policy,
//! kernel sandbox, hard-rejecting `--no-sandbox`), supports Hierarchical Memory (HMEM)
//! `session_memory.mode` (`off | gate | combined`) on `hanzo-engine v1.7.121`,
//! grades deterministically by verifier exit code + stdout assertions, and reports
//! `frontier` vs `grid` sub-scores, `grid_delta_pp` stop-rule check (`<= 1.0 pp`
//! non-regression), median ITL, Wilson 95% CI, and exact two-sided McNemar p-value.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};

use crate::embedded::minimal::confined::{run_confined, Sandbox};
use crate::rsi::spec::SandboxIsolationPolicy;
use crate::rsi::stats::{wilson_ci_95, WilsonCi95};

use super::runner::run_items_bounded;
use super::{
    check_dropped_sample_cap, median_f64, new_wedge_run_id, pair_with_baseline, percentile_f64,
    resolve_controller_sha256, sha256_hex, strip_think_blocks, DirectEngineClient, WedgeItemRecord,
    WedgeKind, WedgeReceipt, WedgeRunConfig, GRID_STOP_RULE_MAX_REGRESSION_PP,
    WEDGE_RECEIPT_SCHEMA,
};

pub const TERMINAL_BENCH_SUITE_KIND: &str = "confined_terminal";
const DEFAULT_TIMEOUT_SECS: u64 = 60;

const TERMINAL_SYSTEM_PROMPT: &str = "You are solving a confined Linux terminal engineering task inside an isolated workspace. \
Output a single POSIX shell script inside a ```sh ... ``` code fence that completes the task cleanly with zero network access.";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TerminalGroup {
    Frontier,
    Grid,
}

impl TerminalGroup {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Frontier => "frontier",
            Self::Grid => "grid",
        }
    }
}

/// One JSONL task in a Terminal-Bench 4.1 suite.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TerminalBenchTask {
    pub id: String,
    pub group: TerminalGroup,
    pub prompt: String,
    pub verify_cmd: String,
    #[serde(default)]
    pub timeout_secs: Option<u64>,
    #[serde(default)]
    pub expected_stdout: Option<String>,
    #[serde(default)]
    pub setup_files: BTreeMap<String, String>,
    #[serde(default)]
    pub setup_script: Option<String>,
    #[serde(default)]
    pub history: Option<String>,
}

/// Aggregate Terminal-Bench 4.1 metrics separated by `frontier` vs `grid`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TerminalBenchMetrics {
    pub confined: bool,
    pub sandbox_runtime: String,
    pub session_memory_mode: String,
    pub n_total: usize,
    pub n_scored: usize,
    pub n_infra_error: usize,
    pub infra_error_rate: f64,
    pub frontier_passed: usize,
    pub frontier_total: usize,
    pub frontier_pass_rate: f64,
    pub frontier_wilson_ci95: WilsonCi95,
    pub grid_passed: usize,
    pub grid_total: usize,
    pub grid_pass_rate: f64,
    pub grid_wilson_ci95: WilsonCi95,
    pub combined_passed: usize,
    pub combined_total: usize,
    pub combined_pass_rate: f64,
    pub combined_wilson_ci95: WilsonCi95,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_delta_pp: Option<f64>,
    pub grid_stop_rule_max_regression_pp: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_stop_rule_passed: Option<bool>,
    pub median_itl_ms: f64,
    pub p95_itl_ms: f64,
    pub wall_time_ms: u64,
}

/// Pure stop-rule evaluator: passes iff Grid regression is `<= 1.0 pp` (`delta_pp >= -1.0`).
pub fn evaluate_grid_stop_rule(baseline_grid_rate: f64, candidate_grid_rate: f64) -> (f64, bool) {
    let delta_pp = (candidate_grid_rate - baseline_grid_rate) * 100.0;
    let passed = delta_pp >= -GRID_STOP_RULE_MAX_REGRESSION_PP - 1e-9;
    (delta_pp, passed)
}

/// Enforce mandatory confinement (`confined: true`, native `hanzo-vm`, hard-reject `--no-sandbox`).
pub(crate) fn enforce_confinement(
    no_sandbox: bool,
    sandbox_runtime: &str,
    sandbox: Sandbox,
) -> Result<()> {
    if no_sandbox {
        bail!(
            "CONFINEMENT_REQUIRED: --no-sandbox is hard-rejected for terminal-bench; confined execution (hanzo-vm) is mandatory"
        );
    }
    let policy = SandboxIsolationPolicy {
        runtime: sandbox_runtime.to_string(),
        network_isolated: true,
        read_only_rootfs: true,
    };
    policy.validate()?;
    sandbox.require_kernel().context("CONFINEMENT_REQUIRED")?;
    Ok(())
}

/// Extract a POSIX shell script from a model response (` ```sh|bash|shell ... ``` ` or plain body).
pub fn extract_shell_script(response: &str) -> String {
    let cleaned = strip_think_blocks(response);
    for fence in ["```sh", "```bash", "```shell", "```"] {
        if let Some(start) = cleaned.find(fence) {
            let after = &cleaned[start + fence.len()..];
            let body = after
                .strip_prefix('\n')
                .or_else(|| after.strip_prefix("\r\n"))
                .unwrap_or(after);
            if let Some(end) = body.find("```") {
                let script = body[..end].trim();
                if !script.is_empty() {
                    return script.to_string();
                }
            }
        }
    }
    cleaned.trim().to_string()
}

/// Deterministically grade verifier exit code and optional stdout assertion.
pub fn grade_verifier_output(
    exit_code: i32,
    stdout: &str,
    expected_stdout: Option<&str>,
) -> (bool, String) {
    if exit_code != 0 {
        return (false, format!("verify_exit_code={exit_code}"));
    }
    if let Some(exp) = expected_stdout.map(str::trim).filter(|s| !s.is_empty()) {
        if !stdout.contains(exp) {
            return (
                false,
                format!(
                    "verify_exit_code=0 but stdout missing `{}`",
                    crate::stream::cut(exp, 60)
                ),
            );
        }
    }
    (true, "verify_exit_code=0".to_string())
}

/// Load a JSONL Terminal-Bench 4.1 suite from disk.
pub fn load_suite(path: &Path) -> Result<(Vec<TerminalBenchTask>, String)> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading terminal-bench suite {}", path.display()))?;
    let digest = sha256_hex(raw.as_bytes());
    let mut tasks = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let task: TerminalBenchTask = serde_json::from_str(trimmed).with_context(|| {
            format!(
                "parsing terminal-bench JSONL line {} in {}",
                idx + 1,
                path.display()
            )
        })?;
        if task.id.trim().is_empty()
            || task.prompt.trim().is_empty()
            || task.verify_cmd.trim().is_empty()
        {
            bail!(
                "terminal-bench task at line {} has empty id, prompt, or verify_cmd",
                idx + 1
            );
        }
        tasks.push(task);
    }
    if tasks.is_empty() {
        bail!("terminal-bench suite {} contains no tasks", path.display());
    }
    Ok((tasks, digest))
}

fn write_setup_files(dir: &Path, setup_files: &BTreeMap<String, String>) -> Result<()> {
    for (rel, content) in setup_files {
        let rel_path = Path::new(rel);
        if rel_path.is_absolute()
            || rel_path
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            bail!("unsafe setup_files path `{rel}`");
        }
        let dst = dir.join(rel_path);
        if let Some(parent) = dst.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&dst, content)?;
    }
    Ok(())
}

/// Run one task inside an isolated confined workspace and execute its deterministic verifier.
pub(crate) async fn execute_and_grade_task(
    task: &TerminalBenchTask,
    model_response: &str,
    sandbox: Sandbox,
) -> Result<(bool, String)> {
    sandbox.require_kernel()?;
    let ws = tempfile::tempdir().context("creating isolated task workspace")?;
    write_setup_files(ws.path(), &task.setup_files)?;
    let timeout = Duration::from_secs(task.timeout_secs.unwrap_or(DEFAULT_TIMEOUT_SECS).max(1));

    if let Some(setup) = task
        .setup_script
        .as_deref()
        .filter(|s| !s.trim().is_empty())
    {
        let (code, _, err) = run_confined(ws.path(), setup, timeout, None, sandbox).await?;
        if code != 0 {
            bail!(
                "setup_script failed (exit {code}): {}",
                crate::stream::cut(err.trim(), 160)
            );
        }
    }

    let script = extract_shell_script(model_response);
    if !script.is_empty() {
        let _ = run_confined(ws.path(), &script, timeout, None, sandbox).await?;
    }

    let (verify_code, verify_stdout, _) =
        run_confined(ws.path(), &task.verify_cmd, timeout, None, sandbox).await?;
    Ok(grade_verifier_output(
        verify_code,
        &verify_stdout,
        task.expected_stdout.as_deref(),
    ))
}

/// Run the full Terminal-Bench 4.1 evaluation directly against the verified engine.
pub async fn run_terminal_bench(cfg: &WedgeRunConfig) -> Result<WedgeReceipt> {
    let sandbox = Sandbox::detect();
    run_terminal_bench_in(cfg, sandbox).await
}

pub(crate) async fn run_terminal_bench_in(
    cfg: &WedgeRunConfig,
    sandbox: Sandbox,
) -> Result<WedgeReceipt> {
    enforce_confinement(cfg.no_sandbox, &cfg.sandbox_runtime, sandbox)?;
    let (tasks, suite_sha256) = load_suite(&cfg.suite)?;
    let controller_sha256 = resolve_controller_sha256(cfg.controller_sha256.as_deref())?;
    let client = Arc::new(
        DirectEngineClient::connect_verified(
            &cfg.engine_url,
            &cfg.checkpoint_sha256,
            cfg.model.as_deref(),
            cfg.token.clone(),
        )
        .await?,
    );

    let started = Instant::now();
    let client_bg = Arc::clone(&client);
    let ctrl_bg = controller_sha256.clone();
    let hmem_mode = cfg.hmem_mode;
    let temperature = cfg.temperature;
    let max_tokens = cfg.max_tokens;

    let records = run_items_bounded(
        &tasks,
        |t| t.id.clone(),
        |t| Some(t.group.as_str().to_string()),
        cfg,
        move |task, item_timeout| {
            let client = Arc::clone(&client_bg);
            let ctrl = ctrl_bg.clone();
            async move {
                let out = client
                    .chat_completion_with_options(
                        TERMINAL_SYSTEM_PROMPT,
                        task.history.as_deref(),
                        &task.prompt,
                        hmem_mode,
                        ctrl.as_deref(),
                        temperature,
                        max_tokens,
                        false,
                        item_timeout,
                    )
                    .await?;

                let (passed, detail) =
                    match execute_and_grade_task(&task, &out.content, sandbox).await {
                        Ok(res) => res,
                        Err(err) => {
                            return Ok(WedgeItemRecord {
                                id: task.id.clone(),
                                group: Some(task.group.as_str().to_string()),
                                passed: false,
                                verdict: "infra_error".to_string(),
                                infra_error: Some(err.to_string()),
                                request_id: Some(out.request_id),
                                ttft_ms: out.ttft_ms,
                                itl_ms: out.itl_ms,
                                wall_ms: out.wall_ms,
                                output_tokens: out.completion_tokens,
                                detail: err.to_string(),
                                citation_matched: None,
                                abstained_by_policy: None,
                                confidence: None,
                                margin: None,
                                py_verified: None,
                                session_memory_evidence: out.session_memory_evidence,
                            });
                        }
                    };

                Ok(WedgeItemRecord {
                    id: task.id.clone(),
                    group: Some(task.group.as_str().to_string()),
                    passed,
                    verdict: if passed { "pass" } else { "fail" }.to_string(),
                    infra_error: None,
                    request_id: Some(out.request_id),
                    ttft_ms: out.ttft_ms,
                    itl_ms: out.itl_ms,
                    wall_ms: out.wall_ms,
                    output_tokens: out.completion_tokens,
                    detail,
                    citation_matched: None,
                    abstained_by_policy: None,
                    confidence: None,
                    margin: None,
                    py_verified: None,
                    session_memory_evidence: out.session_memory_evidence,
                })
            }
        },
    )
    .await?;

    client.recheck().await?;
    let n_infra_error = records.iter().filter(|r| r.infra_error.is_some()).count();
    let itls: Vec<f64> = records
        .iter()
        .filter(|r| r.infra_error.is_none())
        .map(|r| r.itl_ms)
        .collect();
    check_dropped_sample_cap(n_infra_error, tasks.len())?;

    let wall_time_ms = started.elapsed().as_millis() as u64;
    let run_id = new_wedge_run_id(WedgeKind::TerminalBench);
    let paired_vs_baseline = match cfg.baseline_receipt.as_deref() {
        Some(path) => Some(pair_with_baseline(&run_id, &records, path)?),
        None => None,
    };

    let scored: Vec<&WedgeItemRecord> =
        records.iter().filter(|r| r.infra_error.is_none()).collect();
    let frontier_total = scored
        .iter()
        .filter(|r| r.group.as_deref() == Some("frontier"))
        .count();
    let frontier_passed = scored
        .iter()
        .filter(|r| r.group.as_deref() == Some("frontier") && r.passed)
        .count();
    let grid_total = scored
        .iter()
        .filter(|r| r.group.as_deref() == Some("grid"))
        .count();
    let grid_passed = scored
        .iter()
        .filter(|r| r.group.as_deref() == Some("grid") && r.passed)
        .count();
    let combined_total = scored.len();
    let combined_passed = scored.iter().filter(|r| r.passed).count();

    let rate = |p: usize, t: usize| if t > 0 { p as f64 / t as f64 } else { 0.0 };
    let metrics = TerminalBenchMetrics {
        confined: true,
        sandbox_runtime: cfg.sandbox_runtime.clone(),
        session_memory_mode: cfg.hmem_mode.as_str().to_string(),
        n_total: tasks.len(),
        n_scored: combined_total,
        n_infra_error,
        infra_error_rate: n_infra_error as f64 / tasks.len() as f64,
        frontier_passed,
        frontier_total,
        frontier_pass_rate: rate(frontier_passed, frontier_total),
        frontier_wilson_ci95: wilson_ci_95(frontier_passed, frontier_total),
        grid_passed,
        grid_total,
        grid_pass_rate: rate(grid_passed, grid_total),
        grid_wilson_ci95: wilson_ci_95(grid_passed, grid_total),
        combined_passed,
        combined_total,
        combined_pass_rate: rate(combined_passed, combined_total),
        combined_wilson_ci95: wilson_ci_95(combined_passed, combined_total),
        grid_delta_pp: paired_vs_baseline.as_ref().and_then(|b| b.grid_delta_pp),
        grid_stop_rule_max_regression_pp: GRID_STOP_RULE_MAX_REGRESSION_PP,
        grid_stop_rule_passed: paired_vs_baseline
            .as_ref()
            .and_then(|b| b.grid_stop_rule_passed),
        median_itl_ms: median_f64(&itls),
        p95_itl_ms: percentile_f64(&itls, 0.95),
        wall_time_ms,
    };

    Ok(WedgeReceipt {
        schema_version: WEDGE_RECEIPT_SCHEMA.to_string(),
        run_id,
        generated_at: Utc::now().to_rfc3339(),
        wedge: WedgeKind::TerminalBench.as_str().to_string(),
        suite_kind: TERMINAL_BENCH_SUITE_KIND.to_string(),
        suite_path: cfg.suite.display().to_string(),
        suite_sha256,
        study_id: cfg.study.clone(),
        visibility: "private".to_string(),
        trainable: false,
        publishable: false,
        confined: true,
        sandbox_runtime: Some(cfg.sandbox_runtime.clone()),
        hmem_mode: cfg.hmem_mode.as_str().to_string(),
        engine: client.stamp(cfg.hmem_mode),
        metrics: serde_json::to_value(&metrics)?,
        paired_vs_baseline,
        items: records,
    })
}
