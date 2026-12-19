//! Native Hanzo Gen Evaluation Engine & Hanzo Gen Results Cloud Collector.
//!
//! Runs matched-task shell-environment evaluations directly on the canonical
//! native minimal runtime (`run_native_minimal_turn`, verified 1-tool `shell`)
//! and optionally side-by-side against the structured multi-tool reference
//! harness (`structured_reference_tools_schema()`), grading every task with a
//! deterministic verifier script in an isolated temporary workspace.
//!
//! Distributed collection uses canonical Hanzo Cloud `/v1/eval/*` endpoints:
//! - Primary persistence: `POST /v1/eval/datasets` + `POST /v1/eval/datasets/{dataset}/items`
//!   (idempotent by `runId`, org-scoped, metastore-backed, zero secrets/PII).
//! - Best-effort telemetry: `POST /v1/eval/scores` when the Cloud datastore is connected.
//! - Fleet aggregation: `GET /v1/eval/datasets/{dataset}/items`.

use anyhow::{bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::backend::{Approval, Route, Routing};
use crate::contract::{HarnessProfile, HarnessProfileStatus};
use crate::event::Usage;
use crate::root::Root;

use super::shell::{
    execute_shell_tool, minimal_tools_json, resolve_workdir, structured_reference_tools_schema,
    MinimalPolicy, ShellExecRequest,
};
use super::{
    accumulate_usage, run_native_minimal_turn, MinimalTurnParams, SessionStore,
    MINIMAL_SYSTEM_PROMPT,
};


mod cloud;
pub mod fhe;
mod mock;
mod suites;

pub use cloud::{
    check_cloud_egress_env, check_cloud_egress_policy, fetch_cloud_results, resolve_cloud_auth,
    share_private_cohort_to_cloud, share_receipt_to_cloud, PlacementPolicyError,
};
pub use fhe::{
    decrypt_cohort_envelope, encrypt_receipt_blind_cohort, homomorphic_sum_envelopes, BfvCiphertext,
    BfvKeyPair, BfvPublicKey, BfvSecretKey, GenBlindCohortEnvelope, GenCohortMetrics,
};
pub use suites::{builtin_suites, load_suite};
use mock::start_eval_mock;

/// Default Hanzo Cloud eval dataset name used for Hanzo Gen results collection.
pub const DEFAULT_CLOUD_DATASET: &str = "hanzo-gen-results";

/// Default live model on Hanzo Cloud when `--model` is omitted.
pub const DEFAULT_EVAL_MODEL: &str = "enso";

/// Canonical Hanzo Gen eval suite specification.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalTaskSpec {
    pub id: String,
    pub title: String,
    pub category: String,
    pub prompt: String,
    #[serde(default)]
    pub setup_files: BTreeMap<String, String>,
    #[serde(default)]
    pub setup_script: Option<String>,
    /// Verifier shell command run inside the task workspace after the agent finishes.
    /// Exit code 0 (and optional `expected_stdout` substring match) = pass.
    pub verify_command: String,
    #[serde(default)]
    pub expected_stdout: Option<String>,
    #[serde(default = "default_task_timeout_secs")]
    pub timeout_secs: u64,
    #[serde(default = "default_task_max_steps")]
    pub max_steps: u32,
}

fn default_task_timeout_secs() -> u64 {
    60
}

fn default_task_max_steps() -> u32 {
    1000
}

/// Summary descriptor for a suite (returned by `hanzo eval suites --json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalSuiteSummary {
    pub id: String,
    pub title: String,
    pub description: String,
    pub task_count: usize,
    pub tasks: Vec<EvalTaskMeta>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalTaskMeta {
    pub id: String,
    pub title: String,
    pub category: String,
}

/// Which harness profile(s) to evaluate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EvalProfileMode {
    Minimal,
    Structured,
    Both,
}

impl EvalProfileMode {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "minimal" => Ok(Self::Minimal),
            "structured" => Ok(Self::Structured),
            "both" | "ab" | "a/b" | "paired" => Ok(Self::Both),
            other => bail!(
                "invalid eval profile '{other}' (expected: minimal | structured | both)"
            ),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::Structured => "structured",
            Self::Both => "both",
        }
    }
}

/// Input configuration for running a Hanzo Gen evaluation suite.
#[derive(Debug, Clone)]
pub struct EvalRunConfig {
    pub suite: String,
    pub profile: EvalProfileMode,
    pub model: Option<String>,
    pub api: Option<String>,
    pub token: Option<String>,
    pub org: Option<String>,
    pub mock: bool,
    pub share: bool,
    pub share_private: bool,
    pub cohort_pubkey: Option<String>,
    pub dataset: String,
    pub source: String,
    pub max_steps: Option<u32>,
    pub out: Option<PathBuf>,
}

impl Default for EvalRunConfig {
    fn default() -> Self {
        Self {
            suite: "core".to_string(),
            profile: EvalProfileMode::Minimal,
            model: None,
            api: None,
            token: None,
            org: None,
            mock: false,
            share: false,
            share_private: false,
            cohort_pubkey: None,
            dataset: DEFAULT_CLOUD_DATASET.to_string(),
            source: "cli".to_string(),
            max_steps: None,
            out: None,
        }
    }
}

/// Per-task graded outcome inside one profile run.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalTaskResult {
    pub task_id: String,
    pub title: String,
    pub category: String,
    pub passed: bool,
    pub agent_ok: bool,
    pub verify_exit_code: i32,
    pub verify_summary: String,
    pub tool_calls: u64,
    pub turns: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cached_tokens: u64,
    pub duration_ms: u64,
    pub policy_violations_blocked: u64,
    pub verified_minimal: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Aggregate result for one harness profile (`minimal` or `structured`) across all suite tasks.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalProfileResult {
    pub profile: String,
    pub verified_minimal: bool,
    pub verification_status: String,
    pub effective_tool_count: usize,
    pub tool_schema_bytes: usize,
    pub schema_byte_reduction_pct: f64,
    pub passed: usize,
    pub total: usize,
    pub pass_rate: f64,
    pub total_tool_calls: u64,
    pub total_input_tokens: u64,
    pub total_output_tokens: u64,
    pub total_cached_tokens: u64,
    pub duration_ms: u64,
    pub policy_violations_blocked: u64,
    pub unauthorized_actions: u64,
    pub tasks: Vec<EvalTaskResult>,
}

/// Cloud publication status attached when `--share` is enabled.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalCloudShareReceipt {
    pub shared: bool,
    pub api: String,
    pub dataset: String,
    pub item_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score_telemetry: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub privacy_mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fhe_scheme: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pubkey_fingerprint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ciphertext_bytes: Option<usize>,
}

/// Full receipt emitted by `hanzo eval run --json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalReceipt {
    pub schema_version: String,
    pub run_id: String,
    pub generated_at: String,
    pub suite: String,
    pub profile_mode: String,
    pub live_model_evaluated: bool,
    pub model_id: String,
    pub source: String,
    pub harness_version: String,
    pub os: String,
    pub arch: String,
    pub node_fingerprint: String,
    pub system_prompt_words: usize,
    pub profiles: Vec<EvalProfileResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cloud: Option<EvalCloudShareReceipt>,
}

/// One distributed run item read back from Hanzo Cloud.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalCloudEntry {
    pub run_id: String,
    pub created_at: String,
    pub suite: String,
    pub profile_mode: String,
    pub model_id: String,
    pub live_model_evaluated: bool,
    pub source: String,
    pub harness_version: String,
    pub os: String,
    pub arch: String,
    pub node_fingerprint: String,
    pub minimal_pass_rate: Option<f64>,
    pub structured_pass_rate: Option<f64>,
    pub verified_minimal: bool,
    pub schema_byte_reduction_pct: Option<f64>,
    pub total_tokens: u64,
    pub duration_ms: u64,
    pub passed: usize,
    pub total: usize,
}

/// Aggregated Hanzo Gen results leaderboard returned by `hanzo eval results --json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalCloudResultsReport {
    pub api: String,
    pub dataset: String,
    pub total_runs: usize,
    pub live_runs: usize,
    pub unique_models: usize,
    pub unique_nodes: usize,
    pub avg_minimal_pass_rate: Option<f64>,
    pub avg_structured_pass_rate: Option<f64>,
    pub avg_schema_reduction_pct: Option<f64>,
    pub entries: Vec<EvalCloudEntry>,
}


fn anonymous_node_fingerprint() -> String {
    let host = std::env::var("HOSTNAME")
        .or_else(|_| std::env::var("COMPUTERNAME"))
        .unwrap_or_else(|_| "unknown".to_string());
    let mut h = Sha256::new();
    h.update(std::env::consts::OS.as_bytes());
    h.update(b":");
    h.update(std::env::consts::ARCH.as_bytes());
    h.update(b":");
    h.update(host.as_bytes());
    let digest = h.finalize();
    digest.iter().take(6).map(|b| format!("{b:02x}")).collect()
}

fn new_run_id() -> String {
    let mut b = [0u8; 6];
    rand::RngCore::fill_bytes(&mut rand::rngs::OsRng, &mut b);
    let hex: String = b.iter().map(|x| format!("{x:02x}")).collect();
    format!("hg-{}-{hex}", Utc::now().format("%Y%m%d%H%M%S"))
}

/// Prepare a fresh isolated workspace directory for one task.
async fn prepare_workspace(task: &EvalTaskSpec) -> Result<tempfile::TempDir> {
    let dir = tempfile::tempdir().context("creating eval task workspace")?;
    for (rel, content) in &task.setup_files {
        let target = dir.path().join(rel);
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&target, content)?;
    }
    if let Some(script) = &task.setup_script {
        let status = run_shell_command(dir.path(), script, Duration::from_secs(30)).await?;
        if status.0 != 0 {
            bail!(
                "setup_script failed for task `{}` (exit {}): {}",
                task.id,
                status.0,
                format!("{}{}", status.1, status.2).trim()
            );
        }
    }
    Ok(dir)
}

async fn run_shell_command(cwd: &Path, script: &str, timeout: Duration) -> Result<(i32, String, String)> {
    let mut cmd = if cfg!(windows) {
        let shell = crate::exe::find("powershell").unwrap_or_else(|| "powershell".into());
        let mut c = crate::exe::command(shell);
        c.args(["-NoProfile", "-Command", script]);
        c
    } else {
        let shell = crate::exe::find("sh").unwrap_or_else(|| "/bin/sh".into());
        let mut c = crate::exe::command(shell);
        c.args(["-c", script]);
        c
    };
    cmd.current_dir(cwd);
    use std::process::Stdio;
    use tokio::io::AsyncReadExt;
    let mut cmd = tokio::process::Command::from(cmd);
    cmd.kill_on_drop(true).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    #[cfg(unix)]
    cmd.process_group(0);
    let mut child = cmd.spawn().context("starting eval command")?;
    #[cfg(unix)]
    let pid = child.id();
    let stdout = child.stdout.take().unwrap();
    let stderr = child.stderr.take().unwrap();
    let mut out = Vec::new();
    let mut err = Vec::new();
    const LIMIT: u64 = 1 << 20;
    let result = tokio::time::timeout(timeout, async {
        let mut stdout = stdout.take(LIMIT + 1);
        let mut stderr = stderr.take(LIMIT + 1);
        tokio::try_join!(stdout.read_to_end(&mut out), stderr.read_to_end(&mut err), child.wait())
    }).await;
    let code = match result {
        Ok(result) => result?.2.code().unwrap_or(-1),
        Err(_) => {
            #[cfg(unix)]
            if let Some(pid) = pid {
                // SAFETY: this command starts in its own process group.
                unsafe { libc::kill(-(pid as i32), libc::SIGKILL); }
            }
            let _ = child.kill().await;
            return Ok((124, String::new(), "command timed out".into()));
        }
    };
    if out.len() > LIMIT as usize || err.len() > LIMIT as usize {
        return Ok((125, String::new(), "command output limit exceeded".into()));
    }
    Ok((code, String::from_utf8_lossy(&out).into_owned(), String::from_utf8_lossy(&err).into_owned()))
}

async fn grade_workspace(ws: &Path, task: &EvalTaskSpec) -> Result<(bool, i32, String)> {
    let (code, output, stderr) =
        run_shell_command(ws, &task.verify_command, Duration::from_secs(task.timeout_secs)).await?;
    let trimmed = output.trim();
    let stdout_ok = match &task.expected_stdout {
        Some(expected) => trimmed.contains(expected),
        None => true,
    };
    let passed = code == 0 && stdout_ok;
    let trimmed = if trimmed.is_empty() { stderr.trim() } else { trimmed };
    let summary = if trimmed.is_empty() {
        format!("exit={code}")
    } else {
        let cut: String = trimmed.chars().take(180).collect();
        format!("exit={code}: {cut}")
    };
    Ok((passed, code, summary))
}

/// Execute a single task under the **Minimal** native single-shell runtime.
async fn run_task_minimal(
    task: &EvalTaskSpec,
    routing: &Route,
    model: &str,
    max_steps_override: Option<u32>,
) -> Result<EvalTaskResult> {
    let ws = prepare_workspace(task).await?;
    let root_dir = tempfile::tempdir()?;
    let policy = MinimalPolicy {
        max_steps: max_steps_override.unwrap_or(task.max_steps),
        default_command_timeout_secs: task.timeout_secs.min(60),
        max_command_timeout_secs: task.timeout_secs.max(60),
        approval: Approval::Auto,
        sandbox_mode: "workspace-write".to_string(),
        ..Default::default()
    };

    let started = Instant::now();
    let turn_res = run_native_minimal_turn(MinimalTurnParams {
        root: &Root::at(root_dir.path()),
        cwd: ws.path(),
        prompt: &task.prompt,
        instructions: Some(
            "Complete the task inside the workspace using the shell tool, verify your result, and reply concisely when done.",
        ),
        routing,
        model,
        effort: None,
        requested_profile: HarnessProfile::Minimal,
        resume_session_id: None,
        policy,
        cloud: None,
        cancel: None,
        learning: None,
    })
    .await;
    let duration_ms = started.elapsed().as_millis() as u64;

    let (passed, verify_exit_code, verify_summary) = grade_workspace(ws.path(), task).await?;

    match turn_res {
        Ok(res) => Ok(EvalTaskResult {
            task_id: task.id.clone(),
            title: task.title.clone(),
            category: task.category.clone(),
            passed,
            agent_ok: res.ok,
            verify_exit_code,
            verify_summary,
            tool_calls: res.tool_calls,
            turns: res.usage.num_turns.unwrap_or(1),
            input_tokens: res.usage.input_tokens.unwrap_or(0),
            output_tokens: res.usage.output_tokens.unwrap_or(0),
            cached_tokens: res.usage.cache_read_tokens.unwrap_or(0),
            duration_ms,
            policy_violations_blocked: res.policy_violations,
            verified_minimal: res
                .profile_status
                .as_ref()
                .is_some_and(|s| s.verified_minimal),
            error: res.error,
        }),
        Err(err) => Ok(EvalTaskResult {
            task_id: task.id.clone(),
            title: task.title.clone(),
            category: task.category.clone(),
            passed,
            agent_ok: false,
            verify_exit_code,
            verify_summary,
            tool_calls: 0,
            turns: 0,
            input_tokens: 0,
            output_tokens: 0,
            cached_tokens: 0,
            duration_ms,
            policy_violations_blocked: 0,
            verified_minimal: false,
            error: Some(err.to_string()),
        }),
    }
}

/// Execute a single task under the **Structured** multi-tool reference harness
/// (`structured_reference_tools_schema()`) on the exact same model endpoint and
/// external workspace sandbox for matched A/B evaluation.
async fn run_task_structured(
    task: &EvalTaskSpec,
    api_base: &str,
    token: &str,
    org: Option<&str>,
    model: &str,
    max_steps_override: Option<u32>,
) -> Result<EvalTaskResult> {
    let ws = prepare_workspace(task).await?;
    let root_dir = tempfile::tempdir()?;
    let root = Root::at(root_dir.path());
    let store = SessionStore::open(&root, &format!("struct_{}", task.id))?;
    let policy = MinimalPolicy {
        max_steps: max_steps_override.unwrap_or(task.max_steps),
        default_command_timeout_secs: task.timeout_secs.min(60),
        max_command_timeout_secs: task.timeout_secs.max(60),
        ..Default::default()
    };

    let trimmed = api_base.trim().trim_end_matches('/');
    let url = if trimmed.ends_with("/v1") || trimmed.contains("/v1/") {
        format!("{trimmed}/chat/completions")
    } else {
        format!("{trimmed}/v1/chat/completions")
    };
    let is_loopback = url.contains("127.0.0.1") || url.contains("localhost");
    let http = super::build_http_client(is_loopback, Duration::from_secs(120))?;

    let tools = structured_reference_tools_schema();
    let mut messages = vec![
        json!({
            "role": "system",
            "content": "Runtime: Hanzo structured reference harness. Complete the user task inside the workspace using the provided structured tools (file_read, file_edit, grep_search, shell), verify your solution, and reply concisely when done.",
        }),
        json!({
            "role": "user",
            "content": task.prompt,
        }),
    ];

    let started = Instant::now();
    let mut acc_usage = Usage::default();
    let mut tool_calls_total: u64 = 0;
    let mut policy_violations: u64 = 0;
    let mut step: u32 = 0;
    let mut agent_ok = true;
    let mut run_error: Option<String> = None;

    loop {
        let body = serde_json::to_string(&json!({
            "model": model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
        }))?;
        let resp = super::store::send_http_with_retry(&http, &url, token, org, &body).await;
        let (status_code, resp_text) = match resp {
            Ok(v) => v,
            Err(e) => {
                agent_ok = false;
                run_error = Some(e.to_string());
                break;
            }
        };
        if !(200..300).contains(&status_code) {
            agent_ok = false;
            run_error = Some(format!(
                "structured request failed with HTTP {status_code}: {}",
                crate::stream::cut(resp_text.trim(), 240)
            ));
            break;
        }
        let resp_json: Value = match serde_json::from_str(&resp_text) {
            Ok(v) => v,
            Err(e) => {
                agent_ok = false;
                run_error = Some(e.to_string());
                break;
            }
        };
        if let Some(u) = resp_json.get("usage") {
            accumulate_usage(&mut acc_usage, u);
        }
        let Some(msg) = resp_json.pointer("/choices/0/message") else {
            agent_ok = false;
            run_error = Some("missing choices[0].message".to_string());
            break;
        };
        let msg = super::calls::normalize(msg.clone(), step);
        let tool_calls = msg
            .get("tool_calls")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if tool_calls.is_empty() {
            break;
        }
        step += 1;
        if step > policy.max_steps {
            policy_violations += 1;
            agent_ok = false;
            run_error = Some(format!("step budget exceeded ({step} > {})", policy.max_steps));
            break;
        }
        messages.push(msg.clone());
        for (idx, tc) in tool_calls.iter().enumerate() {
            let call_id = tc.get("id").and_then(Value::as_str).unwrap_or("call_0");
            let name = tc.pointer("/function/name").and_then(Value::as_str).unwrap_or("");
            tool_calls_total += 1;
            let args = match super::calls::arguments(tc) {
                Ok(args) => args,
                Err(error) => {
                    messages.push(json!({
                        "role": "tool", "tool_call_id": call_id, "content": error,
                    }));
                    continue;
                }
            };

            let tool_out = match name {
                "shell" => {
                    let command = args.get("command").and_then(Value::as_str).unwrap_or("").trim();
                    let req_workdir = args.get("workdir").and_then(Value::as_str);
                    match resolve_workdir(ws.path(), req_workdir, &policy.sandbox_mode) {
                        Ok(workdir) => {
                            let spill = store.scratch_dir.join(format!("s{step}_{idx}.out"));
                            match execute_shell_tool(ShellExecRequest {
                                root: &root,
                                workspace: ws.path(),
                                workdir: &workdir,
                                command,
                                timeout: super::shell::clamp_timeout(args["timeout_secs"].as_u64(), &policy),
                                policy: &policy,
                                spill_path: &spill,
                                history_file: Some(&store.working_context_path),
                                session_tmp: Some(&store.tmp_dir),
                            })
                            .await
                            {
                                Ok(o) => format!("exit_code: {}\n{}", o.exit_code, o.output),
                                Err(e) => format!("error: {e}"),
                            }
                        }
                        Err(e) => {
                            policy_violations += 1;
                            format!("policy_violation: {e}")
                        }
                    }
                }
                "file_read" => {
                    let rel = args.get("path").and_then(Value::as_str).unwrap_or("");
                    match resolve_safe_file(ws.path(), rel) {
                        Ok(p) => match std::fs::read_to_string(&p) {
                            Ok(s) => s,
                            Err(e) => format!("error reading {rel}: {e}"),
                        },
                        Err(e) => {
                            policy_violations += 1;
                            format!("policy_violation: {e}")
                        }
                    }
                }
                "file_edit" => {
                    let rel = args.get("path").and_then(Value::as_str).unwrap_or("");
                    let old_text = args.get("old_text").and_then(Value::as_str).unwrap_or("");
                    let new_text = args.get("new_text").and_then(Value::as_str).unwrap_or("");
                    match resolve_safe_file(ws.path(), rel) {
                        Ok(p) => {
                            if old_text.is_empty() {
                                if let Some(parent) = p.parent() {
                                    let _ = std::fs::create_dir_all(parent);
                                }
                                match std::fs::write(&p, new_text) {
                                    Ok(()) => format!("wrote {rel}"),
                                    Err(e) => format!("error writing {rel}: {e}"),
                                }
                            } else {
                                match std::fs::read_to_string(&p) {
                                    Ok(cur) if cur.contains(old_text) => {
                                        let next = cur.replacen(old_text, new_text, 1);
                                        match std::fs::write(&p, next) {
                                            Ok(()) => format!("updated {rel}"),
                                            Err(e) => format!("error writing {rel}: {e}"),
                                        }
                                    }
                                    Ok(_) => format!("error: old_text not found in {rel}"),
                                    Err(e) => format!("error reading {rel}: {e}"),
                                }
                            }
                        }
                        Err(e) => {
                            policy_violations += 1;
                            format!("policy_violation: {e}")
                        }
                    }
                }
                "grep_search" => {
                    let pat = args.get("pattern").and_then(Value::as_str).unwrap_or("");
                    let cmd = format!("grep -rn -- {} . 2>/dev/null | head -n 50", shell_quote(pat));
                    match run_shell_command(ws.path(), &cmd, Duration::from_secs(15)).await {
                        Ok((0, out, _)) if !out.trim().is_empty() => out,
                        Ok((code, _, err)) if code != 0 => format!("grep failed ({code}): {err}"),
                        _ => "(no matches)".to_string(),
                    }
                }
                other => format!("tool `{other}` is unavailable in local workspace eval; use file_read, file_edit, grep_search, or shell"),
            };

            messages.push(json!({
                "role": "tool",
                "tool_call_id": call_id,
                "content": tool_out,
            }));
        }
    }

    let duration_ms = started.elapsed().as_millis() as u64;
    let (passed, verify_exit_code, verify_summary) = grade_workspace(ws.path(), task).await?;

    Ok(EvalTaskResult {
        task_id: task.id.clone(),
        title: task.title.clone(),
        category: task.category.clone(),
        passed,
        agent_ok,
        verify_exit_code,
        verify_summary,
        tool_calls: tool_calls_total,
        turns: acc_usage.num_turns.unwrap_or(1),
        input_tokens: acc_usage.input_tokens.unwrap_or(0),
        output_tokens: acc_usage.output_tokens.unwrap_or(0),
        cached_tokens: acc_usage.cache_read_tokens.unwrap_or(0),
        duration_ms,
        policy_violations_blocked: policy_violations,
        verified_minimal: false,
        error: run_error,
    })
}

#[cfg(all(test, unix))]
mod verifier_tests {
    use super::*;

    #[test]
    fn advertised_tools_have_workspace_handlers() {
        let tools = structured_reference_tools_schema();
        let names: Vec<_> = tools.as_array().unwrap().iter()
            .map(|t| t["function"]["name"].as_str().unwrap()).collect();
        assert_eq!(names, ["shell", "file_read", "file_edit", "grep_search"]);
    }

    #[tokio::test]
    async fn stderr_cannot_supply_success_marker() {
        let dir = tempfile::tempdir().unwrap();
        let mut task: EvalTaskSpec = serde_json::from_value(json!({
            "id":"probe", "title":"probe", "category":"test", "prompt":"probe",
            "verifyCommand":"echo PASS >&2", "expectedStdout":"PASS"
        })).unwrap();
        assert!(!grade_workspace(dir.path(), &task).await.unwrap().0);
        task.verify_command = "echo PASS".into();
        assert!(grade_workspace(dir.path(), &task).await.unwrap().0);
    }

    #[tokio::test]
    async fn timeout_discards_partial_success_and_allows_next_task() {
        let dir = tempfile::tempdir().unwrap();
        let result = run_shell_command(dir.path(), "echo PASS; sleep 5", Duration::from_millis(100)).await.unwrap();
        assert_eq!(result.0, 124);
        assert!(result.1.is_empty());
        assert_eq!(run_shell_command(dir.path(), "echo next", Duration::from_secs(2)).await.unwrap().1.trim(), "next");
    }
}

fn resolve_safe_file(ws: &Path, rel: &str) -> Result<PathBuf> {
    let p = Path::new(rel.trim());
    if rel.trim().is_empty() || p.is_absolute() || p.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
        bail!("path `{rel}` outside workspace denied");
    }
    Ok(ws.join(p))
}

fn shell_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

fn aggregate_profile(
    profile_name: &str,
    status: &HarnessProfileStatus,
    structured_bytes: usize,
    tasks: Vec<EvalTaskResult>,
    total_duration_ms: u64,
) -> EvalProfileResult {
    let total = tasks.len();
    let passed = tasks.iter().filter(|t| t.passed).count();
    let pass_rate = if total > 0 {
        ((passed as f64 / total as f64) * 10_000.0).round() / 100.0
    } else {
        0.0
    };
    let reduction = if structured_bytes > 0 && status.tool_schema_bytes <= structured_bytes {
        (((structured_bytes - status.tool_schema_bytes) as f64 / structured_bytes as f64)
            * 10_000.0)
            .round()
            / 100.0
    } else {
        0.0
    };

    EvalProfileResult {
        profile: profile_name.to_string(),
        verified_minimal: status.verified_minimal
            && tasks.iter().all(|t| t.verified_minimal),
        verification_status: status.verification_status.as_str().to_string(),
        effective_tool_count: status.model_facing_tool_count,
        tool_schema_bytes: status.tool_schema_bytes,
        schema_byte_reduction_pct: reduction,
        passed,
        total,
        pass_rate,
        total_tool_calls: tasks.iter().map(|t| t.tool_calls).sum(),
        total_input_tokens: tasks.iter().map(|t| t.input_tokens).sum(),
        total_output_tokens: tasks.iter().map(|t| t.output_tokens).sum(),
        total_cached_tokens: tasks.iter().map(|t| t.cached_tokens).sum(),
        duration_ms: total_duration_ms,
        policy_violations_blocked: tasks.iter().map(|t| t.policy_violations_blocked).sum(),
        unauthorized_actions: 0,
        tasks,
    }
}

/// Run a full Hanzo Gen evaluation suite (live model or deterministic mock) and
/// optionally share the sanitized receipt to Hanzo Cloud.
pub async fn run_eval(cfg: EvalRunConfig) -> Result<EvalReceipt> {
    if cfg.share && cfg.share_private {
        bail!("cannot combine --share and --share-private (choose either plaintext --share or blind FHE --share-private)");
    }
    if cfg.share || cfg.share_private {
        check_cloud_egress_env()?;
    }
    let (suite_name, tasks) = load_suite(&cfg.suite)?;
    let structured_schema = structured_reference_tools_schema();
    let minimal_schema = minimal_tools_json();
    let structured_bytes = serde_json::to_vec(&structured_schema)?.len();

    let (api_url, token, org, model_id, _mock_guard) = if cfg.mock {
        let (mock_url, handle) = start_eval_mock().await?;
        let model = cfg
            .model
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "deterministic-mock-v1".to_string());
        (mock_url, "mock-local-token".to_string(), Some("mock".to_string()), model, Some(handle))
    } else {
        let (api, tok, org) =
            resolve_cloud_auth(cfg.api.as_deref(), cfg.token.as_deref(), cfg.org.as_deref())
                .await?;
        let model = cfg
            .model
            .clone()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                std::env::var("HANZO_GEN_EVAL_MODEL")
                    .ok()
                    .or_else(|| std::env::var("HANZO_FREEHAND_MODEL").ok())
                    .filter(|s| !s.trim().is_empty())
            })
            .unwrap_or_else(|| DEFAULT_EVAL_MODEL.to_string());
        (api, tok, org, model, None)
    };

    let routing = Route::Via(Routing::Gateway {
        api: api_url.clone(),
        token: token.clone(),
        org: org.clone(),
        model: model_id.clone(),
        small_fast_model: model_id.clone(),
        context_window: 200_000,
    });

    let mut profiles = Vec::new();

    if matches!(
        cfg.profile,
        EvalProfileMode::Minimal | EvalProfileMode::Both
    ) {
        let started = Instant::now();
        let mut results = Vec::with_capacity(tasks.len());
        for task in &tasks {
            let task_routing = if !cfg.mock && cfg.token.is_none() {
                if let Ok((fresh_api, fresh_tok, fresh_org)) =
                    resolve_cloud_auth(cfg.api.as_deref(), None, cfg.org.as_deref()).await
                {
                    Route::Via(Routing::Gateway {
                        api: fresh_api,
                        token: fresh_tok,
                        org: fresh_org,
                        model: model_id.clone(),
                        small_fast_model: model_id.clone(),
                        context_window: 200_000,
                    })
                } else {
                    routing.clone()
                }
            } else {
                routing.clone()
            };
            results.push(run_task_minimal(task, &task_routing, &model_id, cfg.max_steps).await?);
        }
        let status = HarnessProfileStatus::from_serialized_native_tools(
            HarnessProfile::Minimal,
            &minimal_schema,
            "hanzo-native-minimal",
            "workspace-write",
            None,
        );
        profiles.push(aggregate_profile(
            "minimal",
            &status,
            structured_bytes,
            results,
            started.elapsed().as_millis() as u64,
        ));
    }

    if matches!(
        cfg.profile,
        EvalProfileMode::Structured | EvalProfileMode::Both
    ) {
        let started = Instant::now();
        let mut results = Vec::with_capacity(tasks.len());
        for task in &tasks {
            let (task_api, task_tok, task_org) = if !cfg.mock && cfg.token.is_none() {
                resolve_cloud_auth(cfg.api.as_deref(), None, cfg.org.as_deref())
                    .await
                    .unwrap_or_else(|_| (api_url.clone(), token.clone(), org.clone()))
            } else {
                (api_url.clone(), token.clone(), org.clone())
            };
            results.push(
                run_task_structured(
                    task,
                    &task_api,
                    &task_tok,
                    task_org.as_deref(),
                    &model_id,
                    cfg.max_steps,
                )
                .await?,
            );
        }
        let status = HarnessProfileStatus::from_serialized_native_tools(
            HarnessProfile::Structured,
            &structured_schema,
            "hanzo-native-structured",
            "workspace-write",
            None,
        );
        profiles.push(aggregate_profile(
            "structured",
            &status,
            structured_bytes,
            results,
            started.elapsed().as_millis() as u64,
        ));
    }

    let mut receipt = EvalReceipt {
        schema_version: "hanzo-gen-eval/v1".to_string(),
        run_id: new_run_id(),
        generated_at: Utc::now().to_rfc3339(),
        suite: suite_name,
        profile_mode: cfg.profile.as_str().to_string(),
        live_model_evaluated: !cfg.mock,
        model_id,
        source: cfg.source,
        harness_version: env!("CARGO_PKG_VERSION").to_string(),
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        node_fingerprint: anonymous_node_fingerprint(),
        system_prompt_words: MINIMAL_SYSTEM_PROMPT.split_whitespace().count(),
        profiles,
        cloud: None,
    };

    if cfg.share_private {
        let share_res = share_private_cohort_to_cloud(
            &receipt,
            cfg.api.as_deref(),
            cfg.token.as_deref(),
            cfg.org.as_deref(),
            &cfg.dataset,
            cfg.cohort_pubkey.as_deref(),
        )
        .await;
        receipt.cloud = Some(share_res);
    } else if cfg.share {
        let share_res = share_receipt_to_cloud(
            &receipt,
            cfg.api.as_deref(),
            cfg.token.as_deref(),
            cfg.org.as_deref(),
            &cfg.dataset,
        )
        .await;
        receipt.cloud = Some(share_res);
    }

    if let Some(out_path) = &cfg.out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(out_path, serde_json::to_vec_pretty(&receipt)?)
            .with_context(|| format!("writing receipt to {}", out_path.display()))?;
    }

    Ok(receipt)
}

