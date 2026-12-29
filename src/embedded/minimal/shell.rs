//! Platform shell tool schema, external policy boundaries, bounded execution
//! timeout clamping, deterministic output truncation & spill-to-file, and
//! credential-stripped subprocess execution for the Native Minimal Harness.

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::path::{Component, Path, PathBuf};
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex, PoisonError};
use tokio::io::{AsyncRead, AsyncReadExt};

use super::protocol::{emit, EventSink, NativeTurnEvent};
use std::time::Duration;

use crate::backend::{Approval, Launch, Scratch};
use crate::contract::PLATFORM_SHELL_TOOL_NAME;
use crate::root::Root;

/// Default per-command timeout when the model omits `timeout_secs` (no 30s cap).
pub const DEFAULT_COMMAND_TIMEOUT_SECS: u64 = 120;

/// Default ceiling on model-requested `timeout_secs` (24 hours; model chooses per command).
pub const DEFAULT_MAX_COMMAND_TIMEOUT_SECS: u64 = 86_400;

/// Absolute hard ceiling that no policy override may exceed (24 hours).
pub const HARD_MAX_COMMAND_TIMEOUT_SECS: u64 = 86_400;

/// Default combined stdout+stderr byte budget before deterministic spill-to-file.
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 16 * 1024;

/// Default working-context byte threshold triggering automatic compaction (`0` = disabled;
/// the model manages its own context via `$GEN_HISTORY_FILE`, with provider overflow recovery).
pub const DEFAULT_COMPACTION_TRIGGER_BYTES: usize = 0;

/// External command approval callback (`true` = approved, `false` = denied).
pub type ApprovalFn = Arc<dyn Fn(Ask) -> Pin<Box<dyn Future<Output = bool> + Send>> + Send + Sync>;

/// A command the model wants run, put to the person first.
#[derive(Debug, Clone)]
pub struct Ask {
    pub id: String,
    pub command: String,
    pub cwd: String,
}

/// External command policy guard (`Ok(())` = allowed, `Err(reason)` = denied).
pub type CommandGuardFn = Arc<dyn Fn(&str) -> Result<(), String> + Send + Sync>;

/// External policy boundaries enforced strictly outside model control.
#[derive(Clone)]
pub struct MinimalPolicy {
    pub default_command_timeout_secs: u64,
    pub max_command_timeout_secs: u64,
    pub max_output_bytes: usize,
    /// Most model rounds in the turn. `None` is no limit, and it is the default.
    pub max_steps: Option<u32>,
    /// Most dollars the turn may spend (when the route reports cost). `None`: no limit.
    pub max_cost_usd: Option<f64>,
    /// Most seconds the turn may run. `None`: no limit.
    pub max_wall_secs: Option<u64>,
    /// Most tokens the turn may use, input and output. `None`: no limit.
    pub max_tokens: Option<u64>,
    /// A run pinned to a verified engine: every response must name exactly this model.
    pub pinned_model: Option<String>,
    pub sandbox_mode: String,
    pub read_only: bool,
    pub approval: Approval,
    pub compaction_trigger_bytes: usize,
    pub force_compact: bool,
    pub offline_fail_closed: bool,
    pub approval_hook: Option<ApprovalFn>,
    pub command_guard: Option<CommandGuardFn>,
    /// Optional OpenAI base URL override (used for testing direct OpenAI routes).
    pub openai_base_url: Option<String>,
    /// Optional explicit native ZAP endpoint (`zap://` TCP or `zap+unix://` socket)
    /// for `gen ↔ hanzod` / `gen ↔ Enso` binary transport.
    pub zap_addr: Option<crate::zap::ZapAddr>,
    /// Omit all model tools (`--no-tools`) for pure text/JSON completions.
    pub no_tools: bool,
    /// Optional JSON Schema enforced on the assistant's final response via
    /// `response_format: { type: "json_schema", ... }` and bounded client validation.
    pub output_schema: Option<Value>,
    /// Optional custom HTTP retry backoff schedule (ms); defaults to `HTTP_RETRY_BACKOFFS_MS`.
    pub retry_backoffs_ms: Option<Vec<u64>>,
    /// Optional live event sink notified as thread/turn/tool/message events occur.
    pub event_sink: Option<super::protocol::EventSink>,
    /// Optional per-request inference policy knobs forwarded to the engine when non-empty.
    pub inference_policy: Option<crate::policy::InferencePolicy>,
    /// Active composable domain toolkit (`solve` default = `["shell", "repl"]`).
    pub toolkit: super::toolkit::ToolkitSpec,
    /// What the person types while the turn runs; the turn takes it before its next model call.
    pub steer: Option<Arc<Mutex<Vec<Value>>>>,
    /// Images sent with the turn's prompt, as URLs.
    pub images: Vec<String>,
}

impl std::fmt::Debug for MinimalPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MinimalPolicy")
            .field(
                "default_command_timeout_secs",
                &self.default_command_timeout_secs,
            )
            .field("max_command_timeout_secs", &self.max_command_timeout_secs)
            .field("max_output_bytes", &self.max_output_bytes)
            .field("max_steps", &self.max_steps)
            .field("max_cost_usd", &self.max_cost_usd)
            .field("max_wall_secs", &self.max_wall_secs)
            .field("max_tokens", &self.max_tokens)
            .field("pinned_model", &self.pinned_model)
            .field("sandbox_mode", &self.sandbox_mode)
            .field("read_only", &self.read_only)
            .field("approval", &self.approval)
            .field("compaction_trigger_bytes", &self.compaction_trigger_bytes)
            .field("force_compact", &self.force_compact)
            .field("offline_fail_closed", &self.offline_fail_closed)
            .field("no_tools", &self.no_tools)
            .field("has_output_schema", &self.output_schema.is_some())
            .field("inference_policy", &self.inference_policy)
            .field("toolkit", &self.toolkit)
            .finish()
    }
}

impl Default for MinimalPolicy {
    fn default() -> Self {
        Self {
            default_command_timeout_secs: DEFAULT_COMMAND_TIMEOUT_SECS,
            max_command_timeout_secs: DEFAULT_MAX_COMMAND_TIMEOUT_SECS,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            max_steps: None,
            max_cost_usd: None,
            max_wall_secs: None,
            max_tokens: None,
            pinned_model: None,
            sandbox_mode: "workspace-write".to_string(),
            read_only: false,
            approval: Approval::Auto,
            compaction_trigger_bytes: DEFAULT_COMPACTION_TRIGGER_BYTES,
            force_compact: false,
            offline_fail_closed: true,
            approval_hook: None,
            command_guard: None,
            openai_base_url: None,
            zap_addr: None,
            no_tools: false,
            output_schema: None,
            retry_backoffs_ms: None,
            event_sink: None,
            steer: None,
            images: Vec::new(),
            inference_policy: None,
            toolkit: super::toolkit::ToolkitSpec::solve(),
        }
    }
}

impl MinimalPolicy {
    /// Effective upper bound on command timeout seconds (always `1..=HARD_MAX_COMMAND_TIMEOUT_SECS`).
    pub fn effective_max_timeout_secs(&self) -> u64 {
        self.max_command_timeout_secs
            .clamp(1, HARD_MAX_COMMAND_TIMEOUT_SECS)
    }

    /// Whether read-only containment is required.
    /// Whether the command may run, by the approval hook; no hook is a refusal.
    pub(super) async fn approved(&self, id: &str, command: &str, cwd: &Path) -> bool {
        let Some(hook) = &self.approval_hook else {
            return false;
        };
        hook(Ask { id: id.to_string(), command: command.to_string(), cwd: cwd.display().to_string() }).await
    }

    pub(super) fn steered(&self) -> bool {
        self.steer.as_ref().is_some_and(|q| !q.lock().unwrap_or_else(PoisonError::into_inner).is_empty())
    }

    pub(super) fn take_steers(&self) -> Vec<Value> {
        self.steer
            .as_ref()
            .map(|q| std::mem::take(&mut *q.lock().unwrap_or_else(PoisonError::into_inner)))
            .unwrap_or_default()
    }

    pub fn is_read_only(&self) -> bool {
        self.read_only || self.sandbox_mode.eq_ignore_ascii_case("read-only")
    }
}

/// Clamp a model-requested timeout (in seconds) to the external policy ceiling.
pub fn clamp_timeout(requested_secs: Option<u64>, policy: &MinimalPolicy) -> Duration {
    let max_secs = policy.effective_max_timeout_secs();
    let default_secs = policy.default_command_timeout_secs.clamp(1, max_secs);
    let secs = requested_secs.unwrap_or(default_secs).clamp(1, max_secs);
    Duration::from_secs(secs)
}

/// The single platform shell tool schema exposed in native minimal mode.
pub fn platform_shell_tool_schema() -> Value {
    let shell_hint = if cfg!(windows) {
        "powershell"
    } else {
        "bash/sh"
    };
    json!({
        "type": "function",
        "function": {
            "name": PLATFORM_SHELL_TOOL_NAME,
            "description": format!(
                "Run a command in the workspace via the platform shell ({shell_hint}). \
                 Returns exit code and bounded stdout/stderr (large outputs spill to a file)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to execute."
                    },
                    "timeout_secs": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Per-command timeout in seconds (default 120, up to 86400 for long jobs)."
                    },
                    "workdir": {
                        "type": "string",
                        "description": "Optional working directory relative to the workspace root."
                    }
                },
                "required": ["command"],
                "additionalProperties": false
            }
        }
    })
}

/// Compact native minimal tool pair: platform `shell` + persistent stateful `repl`.
pub fn minimal_tools_json() -> Value {
    Value::Array(vec![
        platform_shell_tool_schema(),
        super::repl::platform_repl_tool_schema(),
    ])
}

/// Reference structured multi-tool schema manifest for deterministic
/// `tool_schema_bytes` comparison against [`minimal_tools_json`].
pub fn structured_reference_tools_schema() -> Value {
    json!([
        platform_shell_tool_schema(),
        {
            "type": "function",
            "function": {
                "name": "file_read",
                "description": "Read a workspace file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" }
                    },
                    "required": ["path"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "file_edit",
                "description": "Replace the first exact old_text match. Empty old_text writes the whole file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "old_text": { "type": "string" },
                        "new_text": { "type": "string" }
                    },
                    "required": ["path", "old_text", "new_text"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "grep_search",
                "description": "Search workspace files with a regular expression.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": { "type": "string" }
                    },
                    "required": ["pattern"]
                }
            }
        }
    ])
}

/// Bound command output to `max_bytes`; when exceeded, deterministically write
/// the full raw output to `spill_path` and return a UTF-8-safe head/tail excerpt
/// referencing the spill path and exact byte count.
pub fn bound_and_spill_output(
    raw: &[u8],
    max_bytes: usize,
    spill_path: &Path,
) -> Result<(String, Option<PathBuf>)> {
    let max_bytes = max_bytes.max(128);
    if raw.len() <= max_bytes {
        return Ok((String::from_utf8_lossy(raw).into_owned(), None));
    }

    if let Some(parent) = spill_path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating spill directory {}", parent.display()))?;
    }
    crate::private::write(spill_path, raw)
        .with_context(|| format!("writing spill file {}", spill_path.display()))?;

    let text = String::from_utf8_lossy(raw);
    let head_budget = max_bytes / 2;
    let tail_budget = max_bytes - head_budget;

    let head = take_utf8_prefix(&text, head_budget);
    let tail = take_utf8_suffix(&text, tail_budget);
    let omitted = raw.len().saturating_sub(head.len() + tail.len());
    let bounded = format!(
        "{head}\n... [truncated {omitted} of {} bytes; full output spilled to {}] ...\n{tail}",
        raw.len(),
        spill_path.display()
    );
    Ok((bounded, Some(spill_path.to_path_buf())))
}

pub(super) fn take_utf8_prefix(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn take_utf8_suffix(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut start = s.len() - max_bytes;
    while start < s.len() && !s.is_char_boundary(start) {
        start += 1;
    }
    &s[start..]
}

/// Sensitive credential env vars stripped from every model-invoked shell subprocess
/// so shell execution never inherits model-routing secrets.
pub(crate) const STRIPPED_SHELL_ENV: &[&str] = &[
    "HANZO_USER_KEY",
    "HANZO_API_KEY",
    "HANZO_MCP_TOKEN",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    // The engine's admin token and the gateway secrets: a model that read them
    // could call the engine's admin routes or speak as the gateway.
    "HANZO_ENGINE_TOKEN",
    "HANZO_LOCAL_ENGINE_TOKEN",
    "ENGINE_GATEWAY_SHARED_SECRET",
    "HANZO_GATEWAY_SHARED_SECRET",
];

/// Take every [`STRIPPED_SHELL_ENV`] variable out of what `cmd` inherits.
pub(crate) fn strip_secrets(cmd: &mut std::process::Command) {
    for var in STRIPPED_SHELL_ENV {
        cmd.env_remove(var);
    }
}

pub(super) fn resolve_workdir(
    workspace: &Path,
    rel: Option<&str>,
    sandbox_mode: &str,
) -> Result<PathBuf> {
    let ws = std::fs::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf());
    let Some(raw) = rel.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(ws);
    };
    let candidate = Path::new(raw);
    let allow_escape = sandbox_mode.eq_ignore_ascii_case("danger-full-access");
    if !allow_escape {
        if candidate.is_absolute() {
            bail!(
                "workdir '{raw}' denied: absolute paths outside workspace are forbidden by sandbox"
            );
        }
        if candidate
            .components()
            .any(|c| matches!(c, Component::ParentDir))
        {
            bail!("workdir '{raw}' denied: path traversal ('..') is forbidden by sandbox");
        }
    }
    let joined = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        ws.join(candidate)
    };
    if !joined.is_dir() {
        bail!(
            "workdir '{}' does not exist or is not a directory",
            joined.display()
        );
    }
    if !allow_escape {
        let canon = std::fs::canonicalize(&joined).unwrap_or_else(|_| joined.clone());
        if !canon.starts_with(&ws) {
            bail!(
                "workdir '{raw}' resolves outside workspace '{}' (sandbox violation)",
                ws.display()
            );
        }
    }
    Ok(joined)
}

#[derive(Debug)]
pub(super) struct ShellExecOutcome {
    pub exit_code: i32,
    pub timed_out: bool,
    pub output: String,
    pub spill_path: Option<PathBuf>,
    pub raw_bytes: usize,
}

pub(super) struct ShellExecRequest<'a> {
    pub root: &'a Root,
    pub workspace: &'a Path,
    pub workdir: &'a Path,
    pub command: &'a str,
    pub timeout: Duration,
    pub policy: &'a MinimalPolicy,
    pub spill_path: &'a Path,
    pub history_file: Option<&'a Path>,
    pub session_tmp: Option<&'a Path>,
    /// The tool call's id, which names its live output.
    pub call: &'a str,
    pub cancel: Option<tokio::sync::watch::Receiver<bool>>,
}

/// Read a pipe to its end, showing each chunk as it arrives.
async fn drain(pipe: Option<impl AsyncRead + Unpin>, sink: Option<&EventSink>, call: &str) -> std::io::Result<Vec<u8>> {
    let mut all = Vec::new();
    let Some(mut pipe) = pipe else {
        return Ok(all);
    };
    let mut chunk = [0u8; 4096];
    loop {
        let n = pipe.read(&mut chunk).await?;
        if n == 0 {
            return Ok(all);
        }
        all.extend_from_slice(&chunk[..n]);
        emit(sink, NativeTurnEvent::Output { id: call.to_string(), delta: String::from_utf8_lossy(&chunk[..n]).into_owned() });
    }
}

pub(super) async fn execute_shell_tool(req: ShellExecRequest<'_>) -> Result<ShellExecOutcome> {
    let ShellExecRequest {
        root,
        workspace,
        workdir,
        command,
        timeout,
        policy,
        spill_path,
        history_file,
        session_tmp,
        call,
        cancel,
    } = req;
    let mut cmd = if cfg!(windows) {
        let mut c = tokio::process::Command::from(crate::exe::command("powershell"));
        c.args(["-NoProfile", "-NonInteractive", "-Command", command]);
        c
    } else {
        let sh = crate::exe::find("bash")
            .or_else(|| crate::exe::find("sh"))
            .unwrap_or_else(|| PathBuf::from("/bin/sh"));
        let mut c = tokio::process::Command::from(crate::exe::command(sh));
        c.args(["-c", command]);
        c
    };
    cmd.current_dir(workdir);
    cmd.stdin(std::process::Stdio::null());
    cmd.stdout(std::process::Stdio::piped());
    cmd.stderr(std::process::Stdio::piped());
    cmd.kill_on_drop(true);
    strip_secrets(cmd.as_std_mut());
    let tag = super::reap::tag(workspace);
    cmd.env(super::reap::VAR, &tag);
    if let Some(hist) = history_file {
        cmd.env("GEN_HISTORY_FILE", hist);
    }

    let mut launch = Launch {
        command: cmd,
        cleanup: Scratch::default(),
        readonly: None,
    };
    if policy.is_read_only() {
        let recipe = crate::runner::readonly::Recipe {
            workspace: workspace.to_path_buf(),
            root: root.clone(),
        };
        recipe.guard(&mut launch)?;
        // `Recipe::guard` wraps `launch.command` in a fresh `Command` whose stdio
        // defaults to Inherit; re-apply piped stdio and `kill_on_drop` so tool
        // output is always captured and never leaked to the parent terminal.
        launch.command.stdin(std::process::Stdio::null());
        launch.command.stdout(std::process::Stdio::piped());
        launch.command.stderr(std::process::Stdio::piped());
        launch.command.kill_on_drop(true);
    } else if !policy
        .sandbox_mode
        .eq_ignore_ascii_case("danger-full-access")
    {
        guard_workspace_write(&mut launch, root, workspace, history_file, session_tmp);
    }

    #[cfg(unix)]
    launch.command.process_group(0);

    let mut child = launch
        .command
        .spawn()
        .context("spawning native minimal shell tool")?;
    #[cfg(unix)]
    let child_pid = child.id();

    let (stdout, stderr) = (child.stdout.take(), child.stderr.take());
    let sink = policy.event_sink.as_ref();
    let ran = async {
        let (status, stdout, stderr) =
            tokio::join!(child.wait(), drain(stdout, sink, call), drain(stderr, sink, call));
        Ok::<_, std::io::Error>(std::process::Output { status: status?, stdout: stdout?, stderr: stderr? })
    };
    // `None` is an interrupt; `Some(Err)` is the time limit.
    let timed = tokio::select! {
        timed = tokio::time::timeout(timeout, ran) => Some(timed),
        _ = super::cancelled(cancel) => None,
    };
    drop(child);
    // Nothing a command started outlives it, except where the policy says the command is trusted.
    let confined = !policy
        .sandbox_mode
        .eq_ignore_ascii_case("danger-full-access");
    if !matches!(timed, Some(Ok(_))) || confined {
        #[cfg(unix)]
        if let Some(pid) = child_pid {
            // SAFETY: kill the fresh process group created via process_group(0) so
            // descendant processes (e.g. `sleep`) cannot outlive the shell.
            unsafe {
                libc::kill(-(pid as libc::pid_t), libc::SIGKILL);
            }
        }
    }
    drop(launch.cleanup);
    if confined {
        let left = super::reap::sweep(&tag).await;
        if left > 0 {
            bail!(
                "{left} process(es) the command started are still running and could not be stopped"
            );
        }
    }

    let Some(timed) = timed else {
        return Ok(ShellExecOutcome {
            exit_code: 130,
            timed_out: false,
            output: "interrupted by the user".into(),
            spill_path: None,
            raw_bytes: 0,
        });
    };
    match timed {
        Ok(Ok(out)) => {
            let mut combined = out.stdout;
            if !out.stderr.is_empty() {
                if !combined.is_empty() && !combined.ends_with(b"\n") {
                    combined.push(b'\n');
                }
                combined.extend_from_slice(&out.stderr);
            }
            let raw_bytes = combined.len();
            let (output, spilled) =
                bound_and_spill_output(&combined, policy.max_output_bytes, spill_path)?;
            let exit_code = out.status.code().unwrap_or(-1);
            Ok(ShellExecOutcome {
                exit_code,
                timed_out: false,
                output,
                spill_path: spilled,
                raw_bytes,
            })
        }
        Ok(Err(e)) => Err(e).context("waiting for shell tool output"),
        Err(_) => Ok(ShellExecOutcome {
            exit_code: 124,
            timed_out: true,
            output: format!(
                "command timed out after {}s (enforced by external policy ceiling)",
                timeout.as_secs()
            ),
            spill_path: None,
            raw_bytes: 0,
        }),
    }
}

/// Apply kernel-enforced workspace-write confinement (native Linux Landlock LSM
/// via direct syscalls — zero `bwrap` — or `sandbox-exec` on macOS) so writes
/// outside `workspace`, its resolved git worktree metadata, the dedicated
/// `$GEN_HISTORY_FILE` context directory, per-session scratch tmp, and existing
/// user toolchain caches are denied by the OS kernel. Gracefully falls back only
/// when the host kernel lacks Landlock / Seatbelt support.
pub(crate) fn guard_workspace_write(
    launch: &mut Launch,
    root: &Root,
    workspace: &Path,
    history_file: Option<&Path>,
    session_tmp: Option<&Path>,
) {
    #[cfg(target_os = "linux")]
    {
        if !super::landlock::supported() {
            return;
        }
        let ws = std::fs::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf());
        let mut rw_dirs: Vec<PathBuf> = vec![ws.clone()];
        rw_dirs.extend(resolve_git_worktree_dirs(&ws));
        rw_dirs.extend(toolchain_cache_dirs(root));
        if let Some(tmp) = session_tmp.filter(|p| p.is_dir()) {
            let t = std::fs::canonicalize(tmp).unwrap_or_else(|_| tmp.to_path_buf());
            rw_dirs.push(t.clone());
            launch.command.env("TMPDIR", t);
        } else {
            let sys_tmp = PathBuf::from("/tmp");
            if sys_tmp.is_dir() {
                rw_dirs.push(sys_tmp);
            }
            let var_tmp = PathBuf::from("/var/tmp");
            if var_tmp.is_dir() {
                rw_dirs.push(var_tmp);
            }
        }
        if let Some(hist) = history_file {
            if let Some(ctx_dir) = editable_history_dir(hist) {
                rw_dirs.push(ctx_dir);
            } else if hist.exists() {
                let h = std::fs::canonicalize(hist).unwrap_or_else(|_| hist.to_path_buf());
                rw_dirs.push(h);
            }
        }
        dedup_paths(&mut rw_dirs);
        let _ = super::landlock::apply_rw_allowlist(&mut launch.command, &rw_dirs);
    }

    #[cfg(target_os = "macos")]
    {
        let Some(sb) = crate::exe::find("sandbox-exec") else {
            return;
        };
        let ws_canon = std::fs::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf());
        let mut rw_dirs: Vec<PathBuf> = vec![ws_canon.clone()];
        if workspace != ws_canon {
            rw_dirs.push(workspace.to_path_buf());
        }
        rw_dirs.extend(resolve_git_worktree_dirs(&ws_canon));
        rw_dirs.extend(toolchain_cache_dirs(root));

        let mut tmp_override: Option<PathBuf> = None;
        if let Some(tmp) = session_tmp.filter(|p| p.is_dir()) {
            let t = std::fs::canonicalize(tmp).unwrap_or_else(|_| tmp.to_path_buf());
            rw_dirs.push(t.clone());
            if tmp != t {
                rw_dirs.push(tmp.to_path_buf());
            }
            tmp_override = Some(t);
        } else {
            rw_dirs.push(PathBuf::from("/tmp"));
            rw_dirs.push(PathBuf::from("/private/tmp"));
        }

        let mut rw_files: Vec<PathBuf> = Vec::new();
        if let Some(hist) = history_file {
            if let Some(ctx_dir) = editable_history_dir(hist) {
                rw_dirs.push(ctx_dir);
            } else {
                let h = std::fs::canonicalize(hist).unwrap_or_else(|_| hist.to_path_buf());
                rw_files.push(h);
            }
        }
        dedup_paths(&mut rw_dirs);
        dedup_paths(&mut rw_files);

        let mut allow = String::new();
        for dir in &rw_dirs {
            allow.push_str(&format!(
                "  (subpath \"{}\")\n",
                sbpl_escape(&dir.to_string_lossy())
            ));
        }
        for file in &rw_files {
            allow.push_str(&format!(
                "  (literal \"{}\")\n",
                sbpl_escape(&file.to_string_lossy())
            ));
        }
        let profile = format!(
            concat!(
                "(version 1)\n(allow default)\n(deny file-write*)\n(allow file-write*\n",
                "  (literal \"/dev/null\")\n",
                "  (literal \"/dev/zero\")\n",
                "  (literal \"/dev/tty\")\n",
                "  (literal \"/dev/stdout\")\n",
                "  (literal \"/dev/stderr\")\n",
                "  (literal \"/dev/ptmx\")\n",
                "  (subpath \"/dev/fd\")\n",
                "  (regex #\"^/dev/ttys[0-9]+$\")\n",
                "{})\n"
            ),
            allow
        );
        if let Ok(tmp) = tempfile::NamedTempFile::new() {
            let path = tmp.path().to_path_buf();
            if crate::private::write(&path, profile.as_bytes()).is_ok() {
                let prefix: Vec<std::ffi::OsString> =
                    vec!["-f".into(), path.into_os_string(), "--".into()];
                wrap_launch_command(launch, &sb, &prefix, tmp_override.as_deref());
                launch.cleanup.files.push(tmp.into_temp_path());
            }
        }
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = (launch, root, workspace, history_file, session_tmp);
    }
}

/// Return the dedicated parent directory for `$GEN_HISTORY_FILE` when it is
/// isolated from the immutable `audit_transcript.jsonl` log, so atomic editors
/// (`sed -i`, temp-file + `mv`, `os.replace`) succeed without touching the audit log.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn editable_history_dir(hist: &Path) -> Option<PathBuf> {
    let parent = hist.parent()?;
    if !parent.is_dir() {
        return None;
    }
    if parent.join("audit_transcript.jsonl").exists() {
        return None;
    }
    Some(std::fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf()))
}

/// If `workspace/.git` is a git-worktree pointer file (`gitdir: ...`), return the
/// canonicalized worktree gitdir and its `commondir` (if any) so `git add`,
/// `git commit`, and index updates work inside git worktrees.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn resolve_git_worktree_dirs(workspace: &Path) -> Vec<PathBuf> {
    let dot_git = workspace.join(".git");
    if !dot_git.is_file() {
        return Vec::new();
    }
    let Ok(raw) = std::fs::read_to_string(&dot_git) else {
        return Vec::new();
    };
    let Some(rest) = raw
        .lines()
        .find_map(|line| line.trim().strip_prefix("gitdir:"))
    else {
        return Vec::new();
    };
    let gitdir_raw = PathBuf::from(rest.trim());
    let gitdir = if gitdir_raw.is_absolute() {
        gitdir_raw
    } else {
        workspace.join(gitdir_raw)
    };
    let Ok(gitdir_canon) = std::fs::canonicalize(&gitdir) else {
        return Vec::new();
    };
    let mut out = vec![gitdir_canon.clone()];
    let common_file = gitdir_canon.join("commondir");
    if let Ok(common_raw) = std::fs::read_to_string(&common_file) {
        let common_rel = common_raw.trim();
        if !common_rel.is_empty() {
            let common_path = if Path::new(common_rel).is_absolute() {
                PathBuf::from(common_rel)
            } else {
                gitdir_canon.join(common_rel)
            };
            if let Ok(common_canon) = std::fs::canonicalize(&common_path) {
                out.push(common_canon);
            }
        }
    }
    out
}

/// Return existing standard developer toolchain & package cache directories so
/// `cargo`, `go`, `npm`/`pnpm`, `uv`/`pip`, and `clang` work inside the
/// workspace-write sandbox without exposing `$HOME`, credentials, or sibling repos.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn toolchain_cache_dirs(root: &Root) -> Vec<PathBuf> {
    let home = root.home();
    [
        ".cache",
        ".cargo",
        "go/pkg",
        ".npm",
        ".pnpm-store",
        ".local/share/uv",
        "Library/Caches",
    ]
    .into_iter()
    .map(|rel| home.join(rel))
    .filter(|p| p.is_dir())
    .map(|p| std::fs::canonicalize(&p).unwrap_or(p))
    .collect()
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn dedup_paths(paths: &mut Vec<PathBuf>) {
    let mut seen = std::collections::HashSet::new();
    paths.retain(|p| seen.insert(p.clone()));
}

#[cfg(target_os = "macos")]
fn sbpl_escape(raw: &str) -> String {
    raw.replace('\\', "\\\\").replace('"', "\\\"")
}

#[cfg(target_os = "macos")]
fn wrap_launch_command(
    launch: &mut Launch,
    wrapper: &Path,
    prefix: &[std::ffi::OsString],
    tmpdir_override: Option<&Path>,
) {
    let (program, args, cwd, envs) = {
        let s = launch.command.as_std();
        (
            s.get_program().to_os_string(),
            s.get_args().map(|a| a.to_os_string()).collect::<Vec<_>>(),
            s.get_current_dir().map(Path::to_path_buf),
            s.get_envs()
                .map(|(k, v)| (k.to_os_string(), v.map(|v| v.to_os_string())))
                .collect::<Vec<_>>(),
        )
    };
    let mut next: tokio::process::Command = crate::exe::command(wrapper).into();
    {
        let s = next.as_std_mut();
        s.args(prefix);
        s.arg(program);
        s.args(args);
        if let Some(dir) = cwd {
            s.current_dir(dir);
        }
        for (k, v) in envs {
            match v {
                Some(val) => {
                    s.env(k, val);
                }
                None => {
                    s.env_remove(k);
                }
            }
        }
        if let Some(tmp) = tmpdir_override {
            s.env("TMPDIR", tmp);
        }
    }
    next.stdin(std::process::Stdio::null());
    next.stdout(std::process::Stdio::piped());
    next.stderr(std::process::Stdio::piped());
    next.kill_on_drop(true);
    launch.command = next;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedded::minimal::reap;
    use crate::embedded::minimal::MinimalPolicy;

    #[test]
    fn every_token_the_runtime_reads_is_taken_out_of_the_model_shell() {
        let held = [
            "HANZO_USER_KEY",
            "HANZO_API_KEY",
            "HANZO_MCP_TOKEN",
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_AUTH_TOKEN",
            "HANZO_ENGINE_TOKEN",
            "HANZO_LOCAL_ENGINE_TOKEN",
            "ENGINE_GATEWAY_SHARED_SECRET",
            "HANZO_GATEWAY_SHARED_SECRET",
        ];
        let mut cmd = crate::exe::command("true");
        for var in held {
            cmd.env(var, "secret");
        }
        strip_secrets(&mut cmd);
        for var in held {
            let seen = cmd.get_envs().find(|(k, _)| *k == var).map(|(_, v)| v);
            assert_eq!(
                seen,
                Some(None),
                "{var} must be removed from what the model's shell inherits"
            );
        }
    }

    /// A command that starts a process in a session of its own, and ends. It is not in the command's
    /// process group, so killing the group does not reach it.
    const DETACH: &str = "python3 -c \"import subprocess; subprocess.Popen(['sleep', '300'], start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\"; echo started";

    async fn run(ws: &Path, mode: &str, command: &str) -> ShellExecOutcome {
        let (root, spill) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let policy = MinimalPolicy {
            sandbox_mode: mode.to_string(),
            ..Default::default()
        };
        execute_shell_tool(ShellExecRequest {
            root: &Root::at(root.path()),
            workspace: ws,
            workdir: ws,
            command,
            timeout: Duration::from_secs(30),
            policy: &policy,
            spill_path: &spill.path().join("out"),
            history_file: None,
            session_tmp: None,
            call: "test",
            cancel: None,
        })
        .await
        .unwrap()
    }

    #[tokio::test]
    async fn nothing_a_command_started_outlives_it_in_whatever_session() {
        let ws = tempfile::tempdir().unwrap();
        let out = run(ws.path(), "workspace-write", DETACH).await;
        assert!(out.output.contains("started"), "{}", out.output);
        let left = reap::carriers(&reap::tag(ws.path()));
        let _ = reap::sweep(&reap::tag(ws.path())).await;
        assert!(
            left.is_empty(),
            "{left:?} outlived the command that started it"
        );
    }

    /// The policy that trusts the command (the user's own machine, no sandbox) is the one that may leave a server running.
    #[tokio::test]
    async fn a_command_the_policy_trusts_may_leave_a_process_running() {
        let ws = tempfile::tempdir().unwrap();
        let out = run(ws.path(), "danger-full-access", DETACH).await;
        assert!(out.output.contains("started"), "{}", out.output);
        let found = reap::carriers(&reap::tag(ws.path()));
        let left = reap::sweep(&reap::tag(ws.path())).await;
        assert_eq!(
            found.len(),
            1,
            "the trusted command's process is still there"
        );
        assert_eq!(left, 0, "and is found and stopped when the tag is swept");
    }
}
