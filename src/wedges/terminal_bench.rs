//! Pure-Rust Terminal-Bench 4.1 evaluator (`gen eval wedge terminal-bench`).
//!
//! Runs every task inside a dedicated native `hanzo-vm` hardware-isolated microVM
//! (`TaskVm` — zero `bwrap`, zero `sandbox-exec`, zero Docker, zero network, zero
//! host mounts) with native writable `/app` and `/tmp`, interactive multi-turn
//! stdout/stderr feedback (`--max-turns`, default `12`), deterministic grading by
//! verifier exit code + stdout assertions, zero verifier leakage, and SHA-384
//! `vm-measure` launch digest recorded on every receipt.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};

use crate::embedded::minimal::confined::{Sandbox, TaskVm};
use crate::rsi::spec::SandboxIsolationPolicy;
use crate::rsi::stats::{wilson_ci_95, WilsonCi95};

use super::runner::run_items_bounded;
use super::{
    build_user_and_session_memory, check_dropped_sample_cap, median_f64, new_wedge_run_id,
    pair_with_baseline, percentile_f64, resolve_controller_sha256, sha256_hex, strip_think_blocks,
    ChatMessage, DirectEngineClient, HmemMode, WedgeItemRecord, WedgeKind, WedgeReceipt,
    WedgeRunConfig, GRID_STOP_RULE_MAX_REGRESSION_PP, WEDGE_RECEIPT_SCHEMA,
};

pub const TERMINAL_BENCH_SUITE_KIND: &str = "confined_terminal";
/// `0` means unlimited turns (bounded by `task_timeout_s`, not an artificial turn cap).
pub const DEFAULT_TERMINAL_BENCH_MAX_TURNS: usize = 0;
const DEFAULT_TIMEOUT_SECS: u64 = 60;
const DEFAULT_TASK_TIMEOUT_SECS: u64 = 1800;
const MAX_STUCK_REPEAT_FAILS: usize = 3;
const MAX_TURN_OUTPUT_CHARS: usize = 4000;
const MAX_HISTORY_CHARS: usize = 64_000;
const COMPACT_OLD_TURN_CHARS: usize = 800;

const TERMINAL_SINGLE_SHOT_SYSTEM_PROMPT: &str = "You are solving a confined Linux terminal engineering task inside an isolated microVM with working directory /app, writable /tmp, and zero network access. \
Output a single POSIX shell script inside a ```sh ... ``` code fence that completes the task cleanly.";

const TERMINAL_MULTITURN_SYSTEM_PROMPT: &str = "You are solving a Linux terminal engineering task inside an isolated microVM with zero network access.\n\
Your working directory is /app, and /tmp is writable and persists across turns.\n\
Take as many turns as necessary to inspect, implement, test, and verify thoroughly.\n\
Each turn, output one shell script inside a ```sh ... ``` code fence.\n\
You will receive exit_code, stdout, and stderr on the next turn.\n\
When the task is complete and verified, reply with DONE and no shell code fence.";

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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vm_measurement_sha384: Option<String>,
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
    #[serde(default)]
    pub max_turns: usize,
    #[serde(default)]
    pub mean_turns_used: f64,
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

/// Extract a fenced shell script (` ```sh|bash|shell ... ``` ` or bare ` ``` ... ``` `).
/// Returns `None` when no shell code fence is present (e.g. model signaled `DONE`).
pub fn extract_shell_script_fence(response: &str) -> Option<String> {
    let cleaned = strip_think_blocks(response);
    let mut rest = cleaned.as_str();
    while let Some(open) = rest.find("```") {
        let after_open = &rest[open + 3..];
        let Some(nl) = after_open.find('\n') else {
            break;
        };
        let lang = after_open[..nl].trim().to_ascii_lowercase();
        let body_start = &after_open[nl + 1..];
        let Some(close) = body_start.find("```") else {
            break;
        };
        if matches!(lang.as_str(), "" | "sh" | "bash" | "shell") {
            let script = body_start[..close].trim();
            if !script.is_empty() {
                return Some(script.to_string());
            }
        }
        rest = &body_start[close + 3..];
    }
    None
}

/// Extract a POSIX shell script from a model response (` ```sh|bash|shell ... ``` ` or plain body).
pub fn extract_shell_script(response: &str) -> String {
    extract_shell_script_fence(response).unwrap_or_else(|| strip_think_blocks(response))
}

fn truncate_output(raw: &str, max_chars: usize) -> String {
    let total = raw.chars().count();
    if total <= max_chars {
        return raw.to_string();
    }
    let usable = max_chars.saturating_sub(40);
    let head_len = usable / 2;
    let tail_len = usable - head_len;
    let head: String = raw.chars().take(head_len).collect();
    let tail: String = raw.chars().skip(total.saturating_sub(tail_len)).collect();
    let omitted = total.saturating_sub(head_len + tail_len);
    format!("{head}\n... [truncated {omitted} chars] ...\n{tail}")
}

fn compact_conversation(messages: &mut [ChatMessage], max_total_chars: usize) {
    let total_chars = |msgs: &[ChatMessage]| {
        msgs.iter()
            .map(|m| m.content.chars().count())
            .sum::<usize>()
    };
    if messages.len() <= 4 || total_chars(messages) <= max_total_chars {
        return;
    }
    let protected_tail_start = messages.len().saturating_sub(2);
    for idx in (3..protected_tail_start).step_by(2) {
        if total_chars(messages) <= max_total_chars {
            return;
        }
        if messages[idx].content.chars().count() > COMPACT_OLD_TURN_CHARS {
            messages[idx].content = truncate_output(&messages[idx].content, COMPACT_OLD_TURN_CHARS);
        }
    }
    for idx in (2..protected_tail_start).step_by(2) {
        if total_chars(messages) <= max_total_chars {
            return;
        }
        if messages[idx].content.chars().count() > COMPACT_OLD_TURN_CHARS {
            messages[idx].content = truncate_output(&messages[idx].content, COMPACT_OLD_TURN_CHARS);
        }
    }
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

fn validate_setup_rel(rel: &str) -> Result<String> {
    let rel_path = Path::new(rel);
    if rel_path.is_absolute()
        || rel_path
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        bail!("unsafe setup_files path `{rel}`");
    }
    Ok(format!("/app/{}", rel.trim_start_matches("./")))
}

async fn prepare_task_vm(task: &TerminalBenchTask, timeout: Duration) -> Result<TaskVm> {
    let vm = TaskVm::boot_default().await?;
    for (rel, content) in &task.setup_files {
        let guest_path = validate_setup_rel(rel)?;
        vm.write_file(&guest_path, content.as_bytes()).await?;
    }
    if let Some(setup) = task
        .setup_script
        .as_deref()
        .filter(|s| !s.trim().is_empty())
    {
        let (code, _, err) = vm.exec(setup, "/app", timeout, None).await?;
        if code != 0 {
            bail!(
                "setup_script failed (exit {code}): {}",
                crate::stream::cut(err.trim(), 160)
            );
        }
    }
    Ok(vm)
}

#[allow(clippy::too_many_arguments)]
async fn eval_single_task(
    client: &DirectEngineClient,
    task: &TerminalBenchTask,
    hmem_mode: HmemMode,
    controller_sha256: Option<&str>,
    temperature: f64,
    max_tokens: u32,
    item_timeout: Duration,
    max_turns: usize,
) -> Result<(WedgeItemRecord, Option<String>)> {
    let cmd_timeout = Duration::from_secs(task.timeout_secs.unwrap_or(DEFAULT_TIMEOUT_SECS).max(1));
    let (user_content, session_memory) = build_user_and_session_memory(
        task.history.as_deref(),
        &task.prompt,
        hmem_mode,
        controller_sha256,
    )?;

    let vm = match prepare_task_vm(task, cmd_timeout).await {
        Ok(vm) => vm,
        Err(err) => {
            return Ok((
                infra_item(task, err.to_string(), None, 0.0, 0.0, 0, 0, 0, None),
                None,
            ));
        }
    };
    let measurement = vm.measurement_sha384.clone();

    let system_prompt = if max_turns == 1 {
        TERMINAL_SINGLE_SHOT_SYSTEM_PROMPT
    } else {
        TERMINAL_MULTITURN_SYSTEM_PROMPT
    };
    let mut messages = vec![
        ChatMessage::system(system_prompt),
        ChatMessage::user(user_content),
    ];

    let started = Instant::now();
    let task_deadline = started + Duration::from_secs(DEFAULT_TASK_TIMEOUT_SECS);
    let mut total_tokens = 0u64;
    let mut first_ttft_ms = 0.0;
    let mut itls = Vec::new();
    let mut last_request_id = None;
    let mut last_evidence = None;
    let mut turns_used = 0usize;
    let mut vm_tainted = false;
    let mut last_failed_script: Option<String> = None;
    let mut repeat_fail_count = 0usize;

    let mut turn_idx = 0usize;
    loop {
        if max_turns > 0 && turn_idx >= max_turns {
            break;
        }
        if Instant::now() >= task_deadline {
            break;
        }
        compact_conversation(&mut messages, MAX_HISTORY_CHARS);
        let out = client
            .chat_completion_messages(
                &messages,
                if turn_idx == 0 {
                    session_memory.clone()
                } else {
                    None
                },
                temperature,
                max_tokens,
                false,
                item_timeout,
            )
            .await?;
        turns_used = turn_idx + 1;
        if turn_idx == 0 {
            first_ttft_ms = out.ttft_ms;
        }
        itls.push(out.itl_ms);
        total_tokens = total_tokens.saturating_add(out.completion_tokens);
        last_request_id = Some(out.request_id.clone());
        if out.session_memory_evidence.is_some() {
            last_evidence = out.session_memory_evidence.clone();
        }

        let script = if max_turns == 1 {
            let s = extract_shell_script(&out.content);
            (!s.trim().is_empty()).then_some(s)
        } else {
            extract_shell_script_fence(&out.content)
        };
        let Some(script) = script else {
            break;
        };

        let (code, stdout, stderr) = match vm.exec(&script, "/app", cmd_timeout, None).await {
            Ok(res) => res,
            Err(err) => {
                vm.stop_now();
                return Ok((
                    infra_item(
                        task,
                        err.to_string(),
                        last_request_id,
                        first_ttft_ms,
                        median_f64(&itls),
                        started.elapsed().as_millis() as u64,
                        total_tokens,
                        turns_used,
                        last_evidence,
                    ),
                    Some(measurement),
                ));
            }
        };
        if code == 124 {
            // A timed-out command inside the guest may have left unkillable state;
            // stop the VM after recording the timeout so no rogue child lingers.
            vm_tainted = true;
            if max_turns == 1 {
                break;
            }
            messages.push(ChatMessage::assistant(out.content));
            messages.push(ChatMessage::user(format!(
                "exit_code: {code}\nstdout:\n{}\nstderr:\n{}",
                truncate_output(&stdout, MAX_TURN_OUTPUT_CHARS),
                truncate_output(&stderr, MAX_TURN_OUTPUT_CHARS),
            )));
            break;
        }
        if max_turns == 1 || (max_turns > 0 && turn_idx + 1 >= max_turns) {
            break;
        }
        let mut feedback = format!(
            "exit_code: {code}\nstdout:\n{}\nstderr:\n{}",
            truncate_output(&stdout, MAX_TURN_OUTPUT_CHARS),
            truncate_output(&stderr, MAX_TURN_OUTPUT_CHARS),
        );
        if code != 0 {
            let norm = script.trim().to_string();
            if last_failed_script.as_deref() == Some(norm.as_str()) {
                repeat_fail_count += 1;
            } else {
                last_failed_script = Some(norm);
                repeat_fail_count = 1;
            }
            if repeat_fail_count >= MAX_STUCK_REPEAT_FAILS {
                feedback.push_str(
                    "\n\nNote: This exact command has failed multiple times in a row. \
                     Diagnose the root cause and try a different approach, or reply DONE if blocked.",
                );
            }
        } else {
            last_failed_script = None;
            repeat_fail_count = 0;
        }
        messages.push(ChatMessage::assistant(out.content));
        messages.push(ChatMessage::user(feedback));
        turn_idx += 1;
    }

    let (passed, detail) = if vm_tainted {
        (false, "verify_skipped:command_timed_out".to_string())
    } else {
        match vm.exec(&task.verify_cmd, "/app", cmd_timeout, None).await {
            Ok((vcode, vout, _)) => {
                grade_verifier_output(vcode, &vout, task.expected_stdout.as_deref())
            }
            Err(err) => {
                vm.stop_now();
                return Ok((
                    infra_item(
                        task,
                        err.to_string(),
                        last_request_id,
                        first_ttft_ms,
                        median_f64(&itls),
                        started.elapsed().as_millis() as u64,
                        total_tokens,
                        turns_used,
                        last_evidence,
                    ),
                    Some(measurement),
                ));
            }
        }
    };
    vm.stop_now();

    Ok((
        WedgeItemRecord {
            id: task.id.clone(),
            group: Some(task.group.as_str().to_string()),
            passed,
            verdict: if passed { "pass" } else { "fail" }.to_string(),
            infra_error: None,
            request_id: last_request_id,
            ttft_ms: first_ttft_ms,
            itl_ms: median_f64(&itls),
            wall_ms: started.elapsed().as_millis() as u64,
            output_tokens: total_tokens,
            detail,
            citation_matched: None,
            abstained_by_policy: None,
            confidence: None,
            margin: None,
            py_verified: None,
            turns_used: Some(turns_used),
            session_memory_evidence: last_evidence,
        },
        Some(measurement),
    ))
}

#[allow(clippy::too_many_arguments)]
fn infra_item(
    task: &TerminalBenchTask,
    err: String,
    request_id: Option<String>,
    ttft_ms: f64,
    itl_ms: f64,
    wall_ms: u64,
    output_tokens: u64,
    turns_used: usize,
    session_memory_evidence: Option<serde_json::Value>,
) -> WedgeItemRecord {
    WedgeItemRecord {
        id: task.id.clone(),
        group: Some(task.group.as_str().to_string()),
        passed: false,
        verdict: "infra_error".to_string(),
        infra_error: Some(err.clone()),
        request_id,
        ttft_ms,
        itl_ms,
        wall_ms,
        output_tokens,
        detail: err,
        citation_matched: None,
        abstained_by_policy: None,
        confidence: None,
        margin: None,
        py_verified: None,
        turns_used: (turns_used > 0).then_some(turns_used),
        session_memory_evidence,
    }
}

/// Run the full Terminal-Bench 4.1 evaluation inside native `hanzo-vm` microVMs.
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
    let max_turns = cfg.max_turns.unwrap_or(DEFAULT_TERMINAL_BENCH_MAX_TURNS);
    let mut runner_cfg = cfg.clone();
    // Give multi-turn terminal-bench tasks a full wall-time budget instead of
    // aborting mid-solve at the single-call 180s default (unless explicitly raised).
    if max_turns != 1 && runner_cfg.item_timeout_s < DEFAULT_TASK_TIMEOUT_SECS {
        runner_cfg.item_timeout_s = DEFAULT_TASK_TIMEOUT_SECS;
    }
    let per_call_timeout = Duration::from_secs(cfg.item_timeout_s.max(1));
    let client = DirectEngineClient::connect_verified(
        &cfg.engine_url,
        &cfg.checkpoint_sha256,
        cfg.model.as_deref(),
        cfg.token.clone(),
    )
    .await?;

    let measurement_slot = std::sync::Arc::new(std::sync::Mutex::new(None::<String>));
    let started = Instant::now();
    let records = run_items_bounded(
        &tasks,
        |t| t.id.clone(),
        |t| Some(t.group.as_str().to_string()),
        &runner_cfg,
        {
            let client = client.clone();
            let controller_sha256 = controller_sha256.clone();
            let measurement_slot = measurement_slot.clone();
            let hmem_mode = cfg.hmem_mode;
            let temperature = cfg.temperature;
            let max_tokens = cfg.max_tokens;
            move |task, _wall_budget| {
                let client = client.clone();
                let controller_sha256 = controller_sha256.clone();
                let measurement_slot = measurement_slot.clone();
                async move {
                    let (rec, m) = eval_single_task(
                        &client,
                        &task,
                        hmem_mode,
                        controller_sha256.as_deref(),
                        temperature,
                        max_tokens,
                        per_call_timeout,
                        max_turns,
                    )
                    .await?;
                    if let Some(hex) = m {
                        let mut slot = measurement_slot.lock().unwrap();
                        if slot.is_none() {
                            *slot = Some(hex);
                        }
                    }
                    Ok(rec)
                }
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
    let mean_turns_used = if scored.is_empty() {
        0.0
    } else {
        scored
            .iter()
            .map(|r| r.turns_used.unwrap_or(1) as f64)
            .sum::<f64>()
            / scored.len() as f64
    };
    let rate = |p: usize, t: usize| if t > 0 { p as f64 / t as f64 } else { 0.0 };
    let vm_measurement_sha384 = measurement_slot.lock().unwrap().clone();

    let metrics = TerminalBenchMetrics {
        confined: true,
        sandbox_runtime: cfg.sandbox_runtime.clone(),
        session_memory_mode: cfg.hmem_mode.as_str().to_string(),
        vm_measurement_sha384,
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
        max_turns,
        mean_turns_used,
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
