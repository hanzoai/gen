//! Direct program execution for routed runs (`tool: "python" | "sh"`), with no
//! model in the path.
//!
//! Runs the exact command carried in `RoutedRun::prompt` inside the granted
//! folder (or checkout) under the same OS sandbox containment used by the
//! agent's shell tool (`readonly::Recipe` for read-only runs,
//! `embedded::minimal::shell::guard_workspace_write` for workspace-write runs).

use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::backend::{Launch, Scratch};
use crate::embedded::minimal::shell::{guard_workspace_write, STRIPPED_SHELL_ENV};
use crate::root::Root;
use crate::runner::{clamp_bytes, readonly, RoutedRun, DEFAULT_RUN_TIMEOUT, MAX_TEXT_BYTES};

/// Refusal code reported when a routed run asks for a tool this runner does not support.
pub const UNKNOWN_TOOL: &str = "unknown_tool";

/// Direct program tools supported by this runner without a model in the path.
pub const SUPPORTED_TOOLS: &[&str] = &["python", "sh"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectTool {
    Python,
    Sh,
}

impl DirectTool {
    /// Parse `RoutedRun::tool`. Empty string means normal agent execution (`Ok(None)`).
    /// Any non-empty unrecognized name fails closed with `unknown_tool` naming it.
    pub fn parse(raw: &str) -> Result<Option<Self>> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        match trimmed.to_ascii_lowercase().as_str() {
            "python" => Ok(Some(Self::Python)),
            "sh" => Ok(Some(Self::Sh)),
            _ => bail!(
                "{UNKNOWN_TOOL}: unsupported tool '{trimmed}' (supported: {})",
                SUPPORTED_TOOLS.join(", ")
            ),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Python => "python",
            Self::Sh => "sh",
        }
    }

    fn build_command(self, program: &str) -> Result<tokio::process::Command> {
        match self {
            Self::Python => {
                let exe = if cfg!(windows) {
                    crate::exe::find("python").or_else(|| crate::exe::find("python3"))
                } else {
                    crate::exe::find("python3").or_else(|| crate::exe::find("python"))
                }
                .context("python executable not found on PATH")?;
                let mut cmd = tokio::process::Command::from(crate::exe::command(exe));
                cmd.args(["-c", program]);
                Ok(cmd)
            }
            Self::Sh => {
                if cfg!(windows) {
                    let mut cmd = tokio::process::Command::from(crate::exe::command("powershell"));
                    cmd.args(["-NoProfile", "-NonInteractive", "-Command", program]);
                    Ok(cmd)
                } else {
                    let sh = crate::exe::find("sh").unwrap_or_else(|| PathBuf::from("/bin/sh"));
                    let mut cmd = tokio::process::Command::from(crate::exe::command(sh));
                    cmd.args(["-c", program]);
                    Ok(cmd)
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgramOutcome {
    pub ok: bool,
    pub output: String,
    pub error: String,
}

/// Execute `tool` with `run.prompt` as the exact program in `cwd`, subject to
/// `run`'s timeout and OS sandbox mode. Never invokes a model.
pub async fn execute(tool: DirectTool, run: &RoutedRun, root: &Root, cwd: &Path) -> ProgramOutcome {
    let mut cmd = match tool.build_command(&run.prompt) {
        Ok(c) => c,
        Err(e) => {
            return ProgramOutcome {
                ok: false,
                output: String::new(),
                error: clamp_bytes(&format!("{e:#}"), MAX_TEXT_BYTES),
            };
        }
    };

    cmd.current_dir(cwd);
    cmd.stdin(std::process::Stdio::null());
    cmd.stdout(std::process::Stdio::piped());
    cmd.stderr(std::process::Stdio::piped());
    cmd.kill_on_drop(true);
    for var in STRIPPED_SHELL_ENV {
        cmd.env_remove(var);
    }

    let mut launch = Launch {
        command: cmd,
        cleanup: Scratch::default(),
        readonly: None,
    };

    let sandbox = run.effective_sandbox();
    if run.read_only || sandbox == Some("read-only") {
        let recipe = readonly::Recipe {
            workspace: cwd.to_path_buf(),
            root: root.clone(),
        };
        if let Err(e) = recipe.guard(&mut launch) {
            return ProgramOutcome {
                ok: false,
                output: String::new(),
                error: clamp_bytes(&format!("{e:#}"), MAX_TEXT_BYTES),
            };
        }
    } else if sandbox != Some("danger-full-access") {
        let _ = std::fs::create_dir_all(root.data());
        let scratch = tempfile::Builder::new()
            .prefix("program-tmp-")
            .tempdir_in(root.data())
            .ok();
        let tmp_path = scratch.as_ref().map(|d| d.path().to_path_buf());
        guard_workspace_write(&mut launch, root, cwd, None, tmp_path.as_deref());
        if let Some(dir) = scratch {
            launch.cleanup.dirs.push(dir);
        }
    }

    #[cfg(unix)]
    launch.command.process_group(0);

    let child = match launch.command.spawn() {
        Ok(c) => c,
        Err(e) => {
            return ProgramOutcome {
                ok: false,
                output: String::new(),
                error: clamp_bytes(
                    &format!("spawning direct tool '{}': {e}", tool.as_str()),
                    MAX_TEXT_BYTES,
                ),
            };
        }
    };
    #[cfg(unix)]
    let child_pid = child.id();

    let timeout = if run.timeout_seconds > 0 {
        Duration::from_secs(run.timeout_seconds)
    } else {
        DEFAULT_RUN_TIMEOUT
    };

    let timed = tokio::time::timeout(timeout, child.wait_with_output()).await;
    if timed.is_err() {
        #[cfg(unix)]
        if let Some(pid) = child_pid {
            // SAFETY: kill the fresh process group created via process_group(0) so
            // descendant processes cannot outlive a timed-out program run.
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
            let raw = String::from_utf8_lossy(&combined);
            let redacted = crate::stream::redact_tokens(&raw);
            let output = clamp_bytes(redacted.trim_end_matches(['\r', '\n']), MAX_TEXT_BYTES);
            if out.status.success() {
                ProgramOutcome {
                    ok: true,
                    output,
                    error: String::new(),
                }
            } else {
                let code = out.status.code().map_or_else(
                    || "signal".to_string(),
                    |c| c.to_string(),
                );
                let error = if output.is_empty() {
                    format!("tool '{}' exited with status {code}", tool.as_str())
                } else {
                    format!("tool '{}' exited with status {code}: {output}", tool.as_str())
                };
                ProgramOutcome {
                    ok: false,
                    output,
                    error: clamp_bytes(&error, MAX_TEXT_BYTES),
                }
            }
        }
        Ok(Err(e)) => ProgramOutcome {
            ok: false,
            output: String::new(),
            error: clamp_bytes(
                &format!("waiting for direct tool '{}': {e}", tool.as_str()),
                MAX_TEXT_BYTES,
            ),
        },
        Err(_) => ProgramOutcome {
            ok: false,
            output: String::new(),
            error: format!(
                "tool '{}' timed out after {}s",
                tool.as_str(),
                timeout.as_secs()
            ),
        },
    }
}
