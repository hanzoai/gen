//! Platform shell tool schema, external policy boundaries, bounded execution
//! timeout clamping, deterministic output truncation & spill-to-file, and
//! credential-stripped subprocess execution for the Native Minimal Harness.

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use crate::backend::{Approval, Launch, Scratch};
use crate::contract::PLATFORM_SHELL_TOOL_NAME;
use crate::root::Root;

/// Default per-command timeout when the model omits `timeout_secs` (no 30s cap).
pub const DEFAULT_COMMAND_TIMEOUT_SECS: u64 = 120;

/// Default external ceiling on model-requested `timeout_secs`.
pub const DEFAULT_MAX_COMMAND_TIMEOUT_SECS: u64 = 600;

/// Absolute hard ceiling that no policy override may exceed.
pub const HARD_MAX_COMMAND_TIMEOUT_SECS: u64 = 1800;

/// Default combined stdout+stderr byte budget before deterministic spill-to-file.
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 16 * 1024;

/// Default maximum model/tool iterations per turn.
pub const DEFAULT_MAX_STEPS: u32 = 32;

/// Default working-context byte threshold triggering automatic compaction.
pub const DEFAULT_COMPACTION_TRIGGER_BYTES: usize = 200 * 1024;

/// External command approval callback (`true` = approved, `false` = denied).
pub type ApprovalFn = Arc<dyn Fn(&str) -> bool + Send + Sync>;

/// External command policy guard (`Ok(())` = allowed, `Err(reason)` = denied).
pub type CommandGuardFn = Arc<dyn Fn(&str) -> Result<(), String> + Send + Sync>;

/// External policy boundaries enforced strictly outside model control.
#[derive(Clone)]
pub struct MinimalPolicy {
    pub default_command_timeout_secs: u64,
    pub max_command_timeout_secs: u64,
    pub max_output_bytes: usize,
    pub max_steps: u32,
    pub max_cost_usd: Option<f64>,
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
}

impl std::fmt::Debug for MinimalPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MinimalPolicy")
            .field("default_command_timeout_secs", &self.default_command_timeout_secs)
            .field("max_command_timeout_secs", &self.max_command_timeout_secs)
            .field("max_output_bytes", &self.max_output_bytes)
            .field("max_steps", &self.max_steps)
            .field("max_cost_usd", &self.max_cost_usd)
            .field("sandbox_mode", &self.sandbox_mode)
            .field("read_only", &self.read_only)
            .field("approval", &self.approval)
            .field("compaction_trigger_bytes", &self.compaction_trigger_bytes)
            .field("force_compact", &self.force_compact)
            .field("offline_fail_closed", &self.offline_fail_closed)
            .field("no_tools", &self.no_tools)
            .field("has_output_schema", &self.output_schema.is_some())
            .finish()
    }
}

impl Default for MinimalPolicy {
    fn default() -> Self {
        Self {
            default_command_timeout_secs: DEFAULT_COMMAND_TIMEOUT_SECS,
            max_command_timeout_secs: DEFAULT_MAX_COMMAND_TIMEOUT_SECS,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            max_steps: DEFAULT_MAX_STEPS,
            max_cost_usd: None,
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
    let shell_hint = if cfg!(windows) { "powershell" } else { "bash/sh" };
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
                        "description": "Per-command timeout in seconds (model-controlled up to the runtime ceiling)."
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

/// Single-element JSON array containing ONLY the platform shell tool.
pub fn minimal_tools_json() -> Value {
    Value::Array(vec![platform_shell_tool_schema()])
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
                "description": "Read a file or line range from the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "start_line": { "type": "integer" },
                        "end_line": { "type": "integer" }
                    },
                    "required": ["path"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "file_edit",
                "description": "Apply a targeted search-and-replace patch to a workspace file.",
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
                        "pattern": { "type": "string" },
                        "path": { "type": "string" },
                        "glob": { "type": "string" }
                    },
                    "required": ["pattern"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "plan_update",
                "description": "Record or update structured step plans for the session.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "steps": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "title": { "type": "string" },
                                    "status": { "type": "string" }
                                },
                                "required": ["title", "status"]
                            }
                        }
                    },
                    "required": ["steps"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "browser_navigate",
                "description": "Drive a headless browser session for web inspection.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": { "type": "string" },
                        "action": { "type": "string" }
                    },
                    "required": ["url"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "parallel_spawn",
                "description": "Spawn parallel sub-agents across tasks.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "tasks": { "type": "array", "items": { "type": "string" } }
                    },
                    "required": ["tasks"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "render_ui",
                "description": "Emit an interactive A2UI 1.0 surface.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "surfaceId": { "type": "string" },
                        "root": { "type": "string" },
                        "components": { "type": "array", "items": { "type": "object" } }
                    },
                    "required": ["surfaceId", "root", "components"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "mcp_call",
                "description": "Invoke an attached MCP server tool.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "server": { "type": "string" },
                        "tool": { "type": "string" },
                        "arguments": { "type": "object" }
                    },
                    "required": ["server", "tool"]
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
];

pub(super) fn resolve_workdir(workspace: &Path, rel: Option<&str>, sandbox_mode: &str) -> Result<PathBuf> {
    let ws = std::fs::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf());
    let Some(raw) = rel.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(ws);
    };
    let candidate = Path::new(raw);
    let allow_escape = sandbox_mode.eq_ignore_ascii_case("danger-full-access");
    if !allow_escape {
        if candidate.is_absolute() {
            bail!("workdir '{raw}' denied: absolute paths outside workspace are forbidden by sandbox");
        }
        if candidate.components().any(|c| matches!(c, Component::ParentDir)) {
            bail!("workdir '{raw}' denied: path traversal ('..') is forbidden by sandbox");
        }
    }
    let joined = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        ws.join(candidate)
    };
    if !joined.is_dir() {
        bail!("workdir '{}' does not exist or is not a directory", joined.display());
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
    for var in STRIPPED_SHELL_ENV {
        cmd.env_remove(var);
    }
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
    } else if !policy.sandbox_mode.eq_ignore_ascii_case("danger-full-access") {
        guard_workspace_write(&mut launch, root, workspace, history_file, session_tmp);
    }

    #[cfg(unix)]
    launch.command.process_group(0);

    let child = launch
        .command
        .spawn()
        .context("spawning native minimal shell tool")?;
    #[cfg(unix)]
    let child_pid = child.id();

    let timed = tokio::time::timeout(timeout, child.wait_with_output()).await;
    if timed.is_err() {
        #[cfg(unix)]
        if let Some(pid) = child_pid {
            // SAFETY: kill the fresh process group created via process_group(0) so
            // descendant processes (e.g. `sleep`) cannot outlive the timed-out shell.
            unsafe {
                libc::kill(-(pid as libc::pid_t), libc::SIGKILL);
            }
        }
    }
    drop(launch.cleanup);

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

/// Apply kernel-enforced workspace-write confinement (`bwrap` on Linux,
/// `sandbox-exec` on macOS) so writes outside `workspace`, its resolved git
/// worktree metadata, the dedicated `$GEN_HISTORY_FILE` context directory,
/// per-session scratch tmp, and existing user toolchain caches are denied by
/// the OS kernel. Gracefully falls back only when no working OS sandbox binary
/// is available.
pub(crate) fn guard_workspace_write(
    launch: &mut Launch,
    root: &Root,
    workspace: &Path,
    history_file: Option<&Path>,
    session_tmp: Option<&Path>,
) {
    #[cfg(target_os = "linux")]
    {
        if !bwrap_workspace_supported() {
            return;
        }
        let Some(bwrap) = crate::exe::find("bwrap") else {
            return;
        };
        let ws = std::fs::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf());
        let mut prefix: Vec<std::ffi::OsString> = vec![
            "--ro-bind".into(),
            "/".into(),
            "/".into(),
            "--dev".into(),
            "/dev".into(),
            "--proc".into(),
            "/proc".into(),
        ];
        if let Some(tmp) = session_tmp.filter(|p| p.is_dir()) {
            let t = std::fs::canonicalize(tmp).unwrap_or_else(|_| tmp.to_path_buf());
            prefix.extend(["--bind".into(), t.clone().into(), "/tmp".into()]);
            if Path::new("/var/tmp").is_dir() {
                prefix.extend(["--bind".into(), t.into(), "/var/tmp".into()]);
            }
        } else {
            prefix.extend(["--tmpfs".into(), "/tmp".into()]);
            if Path::new("/var/tmp").is_dir() {
                prefix.extend(["--tmpfs".into(), "/var/tmp".into()]);
            }
        }
        let mut rw_dirs: Vec<PathBuf> = vec![ws.clone()];
        rw_dirs.extend(resolve_git_worktree_dirs(&ws));
        rw_dirs.extend(toolchain_cache_dirs(root));
        if let Some(hist) = history_file {
            if let Some(ctx_dir) = editable_history_dir(hist) {
                rw_dirs.push(ctx_dir);
            } else if hist.exists() {
                let h = std::fs::canonicalize(hist).unwrap_or_else(|_| hist.to_path_buf());
                rw_dirs.push(h);
            }
        }
        dedup_paths(&mut rw_dirs);
        for dir in rw_dirs {
            prefix.extend(["--bind".into(), dir.clone().into(), dir.into()]);
        }
        prefix.extend(["--die-with-parent".into(), "--".into()]);
        wrap_launch_command(launch, &bwrap, &prefix, Some(Path::new("/tmp")));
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

#[cfg(target_os = "linux")]
fn bwrap_workspace_supported() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
        let Some(bwrap) = crate::exe::find("bwrap") else {
            return false;
        };
        let probe = crate::exe::find("true").unwrap_or_else(|| PathBuf::from("/bin/true"));
        crate::exe::command(&bwrap)
            .args([
                "--ro-bind",
                "/",
                "/",
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--tmpfs",
                "/tmp",
                "--die-with-parent",
                "--",
            ])
            .arg(probe)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    })
}

#[cfg(target_os = "macos")]
fn sbpl_escape(raw: &str) -> String {
    raw.replace('\\', "\\\\").replace('"', "\\\"")
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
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
