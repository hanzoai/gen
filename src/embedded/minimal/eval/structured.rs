//! The Structured multi-tool reference harness: the same model endpoint, the
//! same workspace sandbox and the same verifier as the Minimal runtime, with
//! `file_read` / `file_edit` / `grep_search` / `shell` instead of one shell.

use anyhow::{bail, Result};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use super::provenance::Stamp;
use super::super::confined::run_confined;
use super::{prepare_workspace, verdict, EvalTaskResult, EvalTaskSpec, TaskOutcome};
use crate::event::Usage;
use crate::policy::InferencePolicy;
use crate::root::Root;
use super::super::shell::{
    execute_shell_tool, resolve_workdir, structured_reference_tools_schema, MinimalPolicy,
    ShellExecRequest,
};
use super::super::{accumulate_usage, budget, SessionStore};

/// Execute a single task under the **Structured** multi-tool reference harness
/// (`structured_reference_tools_schema()`) on the exact same model endpoint and
/// external workspace sandbox for matched A/B evaluation.
#[allow(clippy::too_many_arguments)]
pub(super) async fn run_task_structured(
    task: &EvalTaskSpec,
    api_base: &str,
    token: &str,
    org: Option<&str>,
    model: &str,
    max_steps_override: Option<u32>,
    stamp: &Stamp,
    inference_policy: Option<&InferencePolicy>,
) -> Result<EvalTaskResult> {
    let host_before = Stamp::host_before();
    let root_dir = tempfile::tempdir()?;
    let root = Root::at(root_dir.path());
    let ws = prepare_workspace(task, stamp.sandbox).await?;
    let store = SessionStore::open(&root, &format!("struct_{}", task.id))?;
    let max_steps = max_steps_override.or(task.max_steps);
    let sandbox_mode = if stamp.sandbox == super::super::confined::Sandbox::Host {
        "danger-full-access"
    } else {
        "workspace-write"
    };
    let policy = MinimalPolicy {
        max_steps,
        default_command_timeout_secs: super::super::shell::DEFAULT_COMMAND_TIMEOUT_SECS,
        max_command_timeout_secs: super::super::shell::DEFAULT_MAX_COMMAND_TIMEOUT_SECS,
        sandbox_mode: sandbox_mode.to_string(),
        ..Default::default()
    };

    let trimmed = api_base.trim().trim_end_matches('/');
    let url = if trimmed.ends_with("/v1") || trimmed.contains("/v1/") {
        format!("{trimmed}/chat/completions")
    } else {
        format!("{trimmed}/v1/chat/completions")
    };
    let is_loopback = url.contains("127.0.0.1") || url.contains("localhost");
    let http = super::super::build_http_client(is_loopback, Duration::from_secs(120))?;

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
    let mut repeat = budget::RepeatGuard::default();
    let mut transport_error = false;

    loop {
        if let Some(msg) = budget::wall_exceeded(started.elapsed().as_secs(), policy.max_wall_secs) {
            agent_ok = false;
            run_error = Some(msg);
            break;
        }
        let mut req_body = json!({
            "model": model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
        });
        if let Some(pol) = inference_policy {
            pol.attach_to_request(&mut req_body)?;
        }
        let body = serde_json::to_string(&req_body)?;
        let resp = super::super::store::send_http_with_retry(&http, &url, token, org, &body).await;
        let (status_code, resp_text) = match resp {
            Ok(v) => v,
            Err(e) => {
                agent_ok = false;
                transport_error = true;
                run_error = Some(e.to_string());
                break;
            }
        };
        if !(200..300).contains(&status_code) {
            agent_ok = false;
            transport_error = true;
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
                transport_error = true;
                run_error = Some(e.to_string());
                break;
            }
        };
        if let Some(pinned) = stamp.pinned_model.as_deref() {
            crate::learning::engine_identity::ensure_response_model(
                pinned,
                resp_json.get("model").and_then(Value::as_str),
            )?;
        }
        acc_usage
            .request_ids
            .extend(super::super::protocol::request_id(&[], &resp_json));
        if let Some(u) = resp_json.get("usage") {
            accumulate_usage(&mut acc_usage, u);
        }
        let Some(msg) = resp_json.pointer("/choices/0/message") else {
            agent_ok = false;
            run_error = Some("missing choices[0].message".to_string());
            break;
        };
        let msg = super::super::calls::normalize(msg.clone(), step);
        let tool_calls = msg
            .get("tool_calls")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if tool_calls.is_empty() {
            break;
        }
        step += 1;
        let stop = budget::exceeded(step, policy.max_steps)
            .then(|| format!("step limit exceeded ({step} > {})", policy.max_steps.unwrap_or_default()));
        if let Some(msg) = stop {
            policy_violations += 1;
            agent_ok = false;
            run_error = Some(msg);
            break;
        }
        messages.push(msg.clone());
        for (idx, tc) in tool_calls.iter().enumerate() {
            let call_id = tc.get("id").and_then(Value::as_str).unwrap_or("call_0");
            let name = tc.pointer("/function/name").and_then(Value::as_str).unwrap_or("");
            tool_calls_total += 1;
            let args = match super::super::calls::arguments(tc) {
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
                                timeout: super::super::shell::clamp_timeout(args["timeout_secs"].as_u64(), &policy),
                                policy: &policy,
                                spill_path: &spill,
                                history_file: Some(&store.working_context_path),
                                session_tmp: Some(&store.tmp_dir),
                                call: "eval",
                                cancel: None,
                            })
                            .await
                            {
                                Ok(o) => {
                                    repeat.observe(command, o.exit_code != 0 || o.timed_out);
                                    let note = repeat.nudge().map(|n| format!("\n{n}")).unwrap_or_default();
                                    format!("exit_code: {}\n{}{note}", o.exit_code, o.output)
                                }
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
                    match run_confined(ws.path(), &cmd, Duration::from_secs(15), None, stamp.sandbox).await {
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
    let graded = verdict(ws.path(), task, stamp.sandbox).await?;
    let (passed, verify_exit_code, verify_summary) = (graded.passed, graded.exit_code, graded.summary);

    let stamped = stamp.measure(
        passed,
        acc_usage.request_ids.clone(),
        acc_usage.total_cost_usd,
        transport_error || graded.not_measured.is_some(),
        &host_before,
    );
    Ok(EvalTaskResult {
        task_id: task.id.clone(),
        title: task.title.clone(),
        category: task.category.clone(),
        passed: stamped.outcome == TaskOutcome::Pass,
        agent_ok,
        verify_exit_code,
        verify_summary,
        tool_calls: tool_calls_total,
        turns: acc_usage.num_turns.unwrap_or(1),
        steps: step,
        input_tokens: acc_usage.input_tokens.unwrap_or(0),
        output_tokens: acc_usage.output_tokens.unwrap_or(0),
        cached_tokens: acc_usage.cache_read_tokens.unwrap_or(0),
        duration_ms,
        policy_violations_blocked: policy_violations,
        verified_minimal: false,
        max_steps,
        error: run_error.or(graded.not_measured),
        stamped,
    })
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

