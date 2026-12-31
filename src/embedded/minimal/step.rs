//! The tool calls of one model reply: decide whether each may run, run it, and write what it did
//! into the conversation, the audit log and the cloud session.

use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use serde_json::{json, Value};
use tokio::sync::watch;

use crate::backend::Approval;
use crate::contract::{PLATFORM_REPL_TOOL_NAME, PLATFORM_SHELL_TOOL_NAME};
use crate::event::{Kind, Usage};
use crate::root::Root;
use crate::session::SessionClient;
use crate::stream::cut;

use super::budget::RepeatGuard;
use super::protocol::{self, NativeTurnEvent};
use super::repl::{ReplExecOutcome, ReplExecRequest, ReplLang, ReplPool};
use super::shell::{self, clamp_timeout, MinimalPolicy, ShellExecRequest};
use super::store::{SessionStore, WorkingContext};
use super::toolkit::{self, ToolCtx, ToolkitSpec, MOUNT_TOOL_NAME};
use super::{calls, cancelled, EmbeddedAction};

/// What a reply's calls run with, and the parts of the turn they change.
pub(super) struct Step<'a> {
    pub root: &'a Root,
    pub cwd: &'a Path,
    pub policy: &'a MinimalPolicy,
    pub cloud: Option<(&'a SessionClient, &'a str)>,
    pub cancel: &'a Option<watch::Receiver<bool>>,
    pub store: &'a SessionStore,
    pub usage: &'a Usage,
    /// When the turn began.
    pub since: Instant,
    /// Which of the turn's replies this is, from 1.
    pub number: u32,
    pub ctx: &'a mut WorkingContext,
    pub actions: &'a mut Vec<EmbeddedAction>,
    pub toolkit: &'a mut ToolkitSpec,
    pub repeat: &'a mut RepeatGuard,
    pub repls: &'a mut ReplPool,
    pub violations: &'a mut u64,
}

/// A call the screen has been told about and is waiting on.
struct Running<'a> {
    id: &'a str,
    command: &'a str,
    workdir: String,
    since: Instant,
}

/// What a finished call leaves to be written down.
struct Done<'a> {
    tool: &'a str,
    /// What counts as the same call when it keeps failing.
    command: &'a str,
    summary: &'a str,
    exit_code: i32,
    failed: bool,
    /// The call as the cloud session keeps it.
    input: Value,
    /// The result as the model reads it.
    payload: Value,
    kind: &'a str,
    audit: Value,
}

impl Step<'_> {
    /// Runs the calls in order. Returns how many were let through.
    pub async fn run(&mut self, asked: &[Value]) -> Result<u64> {
        let mut ran = 0;
        for (index, call) in asked.iter().enumerate() {
            let id = call.get("id").and_then(Value::as_str).unwrap_or("call_0");
            let tool = call.pointer("/function/name").and_then(Value::as_str).unwrap_or("");
            if !self.toolkit.allows_tool(tool) {
                let why = self.refusal(tool);
                self.deny(id, tool, "denied: non-minimal tool", why)?;
                continue;
            }
            if self.cancel.as_ref().is_some_and(|rx| *rx.borrow()) {
                self.reply(id, "interrupted by the user".into());
                continue;
            }
            ran += 1;
            let args = match calls::arguments(call) {
                Ok(args) => args,
                Err(error) => {
                    self.reply(id, error.clone());
                    self.act(tool, error, true);
                    continue;
                }
            };
            if tool == MOUNT_TOOL_NAME {
                self.mount(id, &args)?;
            } else if toolkit::is_domain_tool(tool) {
                self.domain(id, tool, &args).await?;
            } else if tool == PLATFORM_REPL_TOOL_NAME {
                self.repl(id, index, &args).await?;
            } else {
                self.shell(id, index, &args).await?;
            }
        }
        Ok(ran)
    }

    fn mount(&mut self, id: &str, args: &Value) -> Result<()> {
        let target = args.get("name").and_then(Value::as_str).unwrap_or("");
        let (failed, mut payload) = answer(MOUNT_TOOL_NAME, self.toolkit.mount(target));
        payload["meter"] = json!(self.meter());
        let tools = self.toolkit.tool_names();
        self.audit(
            "mount-tool",
            id,
            json!({ "target": target, "ok": !failed, "active_tools": tools }),
        )?;
        self.act(MOUNT_TOOL_NAME, format!("mount_tool({target})"), failed);
        self.reply(id, payload.to_string());
        Ok(())
    }

    async fn domain(&mut self, id: &str, tool: &str, args: &Value) -> Result<()> {
        let op = args.get("op").and_then(Value::as_str).unwrap_or("op");
        let label = format!("{tool}.{op}");
        let running = self.begin(id, &label, self.cwd);
        let ctx = ToolCtx {
            workspace: self.cwd,
            sandbox_mode: &self.policy.sandbox_mode,
            toolkit: self.toolkit,
            checkpoint_sha256: self.policy.pinned_model.as_deref(),
        };
        let (failed, payload) = answer(tool, toolkit::execute_domain_tool(&ctx, tool, args));
        let exit_code = i32::from(failed);
        let took = self.end(running, payload.to_string(), exit_code, false);
        self.finish(
            id,
            Done {
                tool,
                command: &label,
                summary: &label,
                exit_code,
                failed,
                input: args.clone(),
                payload,
                kind: "toolkit-exec",
                audit: json!({ "tool": tool, "op": op, "ok": !failed, "duration_ms": took }),
            },
        )
        .await
    }

    async fn repl(&mut self, id: &str, index: usize, args: &Value) -> Result<()> {
        let code = args["code"].as_str().unwrap_or_default().trim();
        let lang = ReplLang::parse(args.get("lang").and_then(Value::as_str))?;
        let reset = args.get("reset").and_then(Value::as_bool).unwrap_or(false);
        let requested = args.get("timeout_secs").and_then(Value::as_u64);
        if !self.allowed(id, PLATFORM_REPL_TOOL_NAME, code).await? {
            return Ok(());
        }

        let timeout = clamp_timeout(requested, self.policy);
        let spill = self.store.spill_path(self.ctx.turn, self.number, index);
        let before = self.store.snapshot_context(self.ctx)?;
        let first = cut(code.lines().next().unwrap_or(""), 160);
        let label = format!("repl({}): {first}", lang.as_str());
        let running = self.begin(id, &label, self.cwd);
        let run = self.repls.execute(ReplExecRequest {
            root: self.root,
            workspace: self.cwd,
            lang,
            code,
            reset,
            timeout,
            policy: self.policy,
            spill_path: &spill,
            history_file: Some(&self.store.working_context_path),
            session_tmp: Some(&self.store.tmp_dir),
        });
        let exec = tokio::select! {
            exec = run => exec?,
            _ = cancelled(self.cancel.clone()) => ReplExecOutcome {
                lang,
                exit_code: 130,
                timed_out: false,
                output: "interrupted by the user".into(),
                spill_path: None,
                raw_bytes: 0,
                pid: None,
                reset_applied: false,
            },
        };
        self.end(running, exec.output.clone(), exec.exit_code, exec.timed_out);

        let secs = timeout.as_secs();
        let spilled = exec.spill_path.as_ref().map(|p| p.display().to_string());
        let mut payload = json!({
            "lang": lang.as_str(),
            "pid": exec.pid,
            "reset": exec.reset_applied,
            "exit_code": exec.exit_code,
            "timed_out": exec.timed_out,
            "timeout_secs": secs,
            "raw_bytes": exec.raw_bytes,
            "spill_path": spilled,
            "output": exec.output,
        });
        self.reread(&before, &mut payload)?;
        self.finish(
            id,
            Done {
                tool: PLATFORM_REPL_TOOL_NAME,
                command: &label,
                summary: &label,
                exit_code: exec.exit_code,
                failed: exec.exit_code != 0 || exec.timed_out,
                input: json!({
                    "lang": lang.as_str(),
                    "code": code,
                    "reset": reset,
                    "timeout_secs": secs,
                }),
                payload,
                kind: "repl-exec",
                audit: json!({
                    "lang": lang.as_str(),
                    "reset": reset,
                    "pid": exec.pid,
                    "code": code,
                    "requested_timeout_secs": requested,
                    "effective_timeout_secs": secs,
                    "exit_code": exec.exit_code,
                    "timed_out": exec.timed_out,
                    "raw_bytes": exec.raw_bytes,
                    "spill_path": spilled,
                }),
            },
        )
        .await
    }

    async fn shell(&mut self, id: &str, index: usize, args: &Value) -> Result<()> {
        let command = args["command"].as_str().unwrap_or_default().trim();
        let requested = args.get("timeout_secs").and_then(Value::as_u64);
        if !self.allowed(id, PLATFORM_SHELL_TOOL_NAME, command).await? {
            return Ok(());
        }
        let folder = args.get("workdir").and_then(Value::as_str);
        let workdir = match shell::resolve_workdir(self.cwd, folder, &self.policy.sandbox_mode) {
            Ok(dir) => dir,
            Err(e) => {
                let why = format!("policy_violation: {e}");
                return self.deny(id, PLATFORM_SHELL_TOOL_NAME, &cut(command, 160), why);
            }
        };

        let timeout = clamp_timeout(requested, self.policy);
        let spill = self.store.spill_path(self.ctx.turn, self.number, index);
        let before = self.store.snapshot_context(self.ctx)?;
        let running = self.begin(id, command, &workdir);
        let exec = shell::execute_shell_tool(ShellExecRequest {
            root: self.root,
            workspace: self.cwd,
            workdir: &workdir,
            command,
            timeout,
            policy: self.policy,
            spill_path: &spill,
            history_file: Some(&self.store.working_context_path),
            session_tmp: Some(&self.store.tmp_dir),
            call: id,
            cancel: self.cancel.clone(),
        })
        .await?;
        self.end(running, exec.output.clone(), exec.exit_code, exec.timed_out);

        let secs = timeout.as_secs();
        let spilled = exec.spill_path.as_ref().map(|p| p.display().to_string());
        let mut payload = json!({
            "exit_code": exec.exit_code,
            "timed_out": exec.timed_out,
            "timeout_secs": secs,
            "raw_bytes": exec.raw_bytes,
            "spill_path": spilled,
            "output": exec.output,
        });
        self.reread(&before, &mut payload)?;
        self.finish(
            id,
            Done {
                tool: PLATFORM_SHELL_TOOL_NAME,
                command,
                summary: command.lines().next().unwrap_or(""),
                exit_code: exec.exit_code,
                failed: exec.exit_code != 0 || exec.timed_out,
                input: json!({ "command": command, "timeout_secs": secs }),
                payload,
                kind: "shell-exec",
                audit: json!({
                    "command": command,
                    "requested_timeout_secs": requested,
                    "effective_timeout_secs": secs,
                    "exit_code": exec.exit_code,
                    "timed_out": exec.timed_out,
                    "raw_bytes": exec.raw_bytes,
                    "spill_path": spilled,
                }),
            },
        )
        .await
    }

    /// Asks the person, then the guard, whether this code may run. A refusal is written down.
    async fn allowed(&mut self, id: &str, tool: &str, code: &str) -> Result<bool> {
        let policy = self.policy;
        let refused = if policy.approval == Approval::Ask
            && !policy.approved(id, code, self.cwd).await
        {
            Some("execution denied by external approval policy (--ask)".to_string())
        } else {
            let guard = policy.command_guard.as_ref();
            guard.and_then(|guard| guard(code).err()).map(|why| format!("blocked by guard: {why}"))
        };
        let Some(why) = refused else {
            return Ok(true);
        };
        self.deny(id, tool, &cut(code, 160), format!("policy_violation: {tool} {why}"))?;
        Ok(false)
    }

    /// Why a tool that isn't in the toolkit can't be called.
    fn refusal(&self, tool: &str) -> String {
        if self.toolkit.is_default_minimal() {
            format!("policy_violation: tool '{tool}' is not permitted in minimal profile; only 'shell' and 'repl' are allowed")
        } else if self.toolkit.is_lazy() && self.toolkit.mountable_tools().contains(&tool) {
            format!("policy_violation: tool '{tool}' is lazy and not mounted yet; call mount_tool({{\"name\":\"{tool}\"}}) first")
        } else {
            format!(
                "policy_violation: tool '{tool}' is not permitted in toolkit '{}'; allowed: {:?}",
                self.toolkit.canonical_expr(),
                self.toolkit.tool_names()
            )
        }
    }

    fn deny(&mut self, id: &str, tool: &str, summary: &str, why: String) -> Result<()> {
        *self.violations += 1;
        self.audit("policy-violation", id, json!({ "tool": tool, "reason": why }))?;
        self.reply(id, why);
        self.act(tool, summary.to_string(), true);
        Ok(())
    }

    fn begin<'c>(&self, id: &'c str, command: &'c str, workdir: &Path) -> Running<'c> {
        let workdir = workdir.display().to_string();
        self.emit(NativeTurnEvent::ToolStarted {
            id: id.to_string(),
            command: command.to_string(),
            workdir: workdir.clone(),
        });
        Running { id, command, workdir, since: Instant::now() }
    }

    /// Returns how many milliseconds the call took.
    fn end(&self, call: Running<'_>, output: String, exit_code: i32, timed_out: bool) -> u64 {
        let duration_ms = call.since.elapsed().as_millis() as u64;
        self.emit(NativeTurnEvent::ToolCompleted {
            id: call.id.to_string(),
            command: call.command.to_string(),
            workdir: call.workdir,
            output,
            exit_code,
            timed_out,
            duration_ms,
        });
        duration_ms
    }

    /// Takes the model's own edit of its history, or tells it why the edit was refused.
    fn reread(&mut self, before: &[u8], payload: &mut Value) -> Result<()> {
        match self.store.sync_model_history_edit(self.ctx, before) {
            Ok(true) => self.store.append_audit(&json!({
                "kind": "context-edited-by-model",
                "turn": self.ctx.turn,
                "step": self.number,
                "messages_after": self.ctx.messages.len(),
            }))?,
            Ok(false) => {}
            Err(why) => payload["context_edit_error"] = json!(why),
        }
        Ok(())
    }

    async fn finish(&mut self, id: &str, done: Done<'_>) -> Result<()> {
        self.repeat.observe(done.command, done.failed);
        let mut payload = done.payload;
        payload["meter"] = json!(self.meter());
        if let Some(note) = self.repeat.nudge() {
            payload["note"] = json!(note);
        }
        self.audit(done.kind, id, done.audit)?;
        if let Some((client, sid)) = self.cloud {
            let event = json!({
                "name": done.tool,
                "id": id,
                "input": done.input,
                "exitCode": done.exit_code,
                "isError": done.failed,
            });
            let _ = client.event(sid, Kind::ToolCall, event).await;
        }
        self.act(done.tool, cut(done.summary, 240), done.failed);
        self.reply(id, payload.to_string());
        Ok(())
    }

    fn audit(&self, kind: &str, id: &str, mut entry: Value) -> Result<()> {
        entry["kind"] = json!(kind);
        entry["turn"] = json!(self.ctx.turn);
        entry["step"] = json!(self.number);
        entry["call_id"] = json!(id);
        self.store.append_audit(&entry)
    }

    fn act(&mut self, tool: &str, summary: String, failed: bool) {
        self.actions.push(EmbeddedAction {
            kind: "tool_call".to_string(),
            name: tool.to_string(),
            summary,
            failed,
        });
    }

    fn reply(&mut self, id: &str, content: String) {
        self.ctx
            .messages
            .push(json!({ "role": "tool", "tool_call_id": id, "content": content }));
    }

    fn emit(&self, event: NativeTurnEvent) {
        protocol::emit(self.policy.event_sink.as_ref(), event);
    }

    fn meter(&self) -> String {
        protocol::format_live_meter_with_cost(
            self.ctx.turn,
            self.usage.input_tokens.unwrap_or(0),
            self.usage.output_tokens.unwrap_or(0),
            self.usage.cache_read_tokens.unwrap_or(0),
            self.ctx.estimated_bytes(),
            self.policy.compaction_trigger_bytes,
            self.since.elapsed().as_secs(),
            self.usage.total_cost_usd,
        )
    }
}

/// A toolkit's result as the model reads it, after whether it failed.
fn answer(tool: &str, result: Result<Value>) -> (bool, Value) {
    match result {
        Ok(v) => (false, json!({ "ok": true, "tool": tool, "result": v })),
        Err(e) => (true, json!({ "ok": false, "tool": tool, "error": e.to_string() })),
    }
}
