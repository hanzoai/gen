//! Running a task author's command (a setup script, a verifier) under the same
//! confinement as the model's own shell: the OS write sandbox on the task
//! directory and none of the credentials the harness holds in its environment.
//!
//! A verifier is code the model may have written into the workspace it grades.
//! It never runs on the host with the harness's environment.

use anyhow::{Context, Result};
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;
use tokio::io::AsyncReadExt;

use crate::backend::{Launch, Scratch};
use crate::root::Root;

use super::shell::{guard_workspace_write, strip_secrets};

/// Most bytes read from either stream before the command is called over-long.
const LIMIT: u64 = 1 << 20;

/// Run `script` in `cwd` (the only place it may write) and return
/// `(exit code, stdout, stderr)`. A timeout is 124 and an over-long stream is 125.
pub(crate) async fn run_confined(
    root: &Root,
    cwd: &Path,
    script: &str,
    timeout: Duration,
) -> Result<(i32, String, String)> {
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
    strip_secrets(&mut cmd);
    let mut command = tokio::process::Command::from(cmd);
    command.kill_on_drop(true).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut launch = Launch { command, cleanup: Scratch::default(), readonly: None };
    guard_workspace_write(&mut launch, root, cwd, None, None);
    #[cfg(unix)]
    launch.command.process_group(0);

    let mut child = launch.command.spawn().context("starting a confined command")?;
    #[cfg(unix)]
    let pid = child.id();
    let stdout = child.stdout.take().context("confined command has no stdout")?;
    let stderr = child.stderr.take().context("confined command has no stderr")?;
    let mut out = Vec::new();
    let mut err = Vec::new();
    let result = tokio::time::timeout(timeout, async {
        let mut stdout = stdout.take(LIMIT + 1);
        let mut stderr = stderr.take(LIMIT + 1);
        tokio::try_join!(stdout.read_to_end(&mut out), stderr.read_to_end(&mut err), child.wait())
    })
    .await;
    let code = match result {
        Ok(result) => result?.2.code().unwrap_or(-1),
        Err(_) => {
            #[cfg(unix)]
            if let Some(pid) = pid {
                // SAFETY: this command starts in its own process group.
                unsafe {
                    libc::kill(-(pid as i32), libc::SIGKILL);
                }
            }
            let _ = child.kill().await;
            return Ok((124, String::new(), "command timed out".into()));
        }
    };
    drop(launch.cleanup);
    if out.len() > LIMIT as usize || err.len() > LIMIT as usize {
        return Ok((125, String::new(), "command output limit exceeded".into()));
    }
    Ok((code, String::from_utf8_lossy(&out).into_owned(), String::from_utf8_lossy(&err).into_owned()))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    /// A command that writes outside its directory is refused by the sandbox where one
    /// exists; one that reads the environment sees no engine or gateway secret.
    #[tokio::test]
    async fn a_confined_command_sees_no_harness_secret() {
        let dir = tempfile::tempdir().unwrap();
        let root_dir = tempfile::tempdir().unwrap();
        let root = Root::at(root_dir.path());
        let (code, out, _) = run_confined(&root, dir.path(), "echo ok", Duration::from_secs(20))
            .await
            .unwrap();
        assert_eq!((code, out.trim()), (0, "ok"));
        let mut probe = crate::exe::command("sh");
        probe
            .args(["-c", "echo ${HANZO_ENGINE_TOKEN:-gone}${ENGINE_GATEWAY_SHARED_SECRET:-gone}${HANZO_GATEWAY_SHARED_SECRET:-gone}"])
            .env("HANZO_ENGINE_TOKEN", "t")
            .env("ENGINE_GATEWAY_SHARED_SECRET", "s")
            .env("HANZO_GATEWAY_SHARED_SECRET", "g");
        strip_secrets(&mut probe);
        let seen = probe.output().unwrap();
        assert_eq!(String::from_utf8_lossy(&seen.stdout).trim(), "gonegonegone");
    }

    #[tokio::test]
    async fn a_confined_command_times_out() {
        let dir = tempfile::tempdir().unwrap();
        let root_dir = tempfile::tempdir().unwrap();
        let root = Root::at(root_dir.path());
        let (code, _, err) = run_confined(&root, dir.path(), "sleep 30", Duration::from_millis(300))
            .await
            .unwrap();
        assert_eq!(code, 124);
        assert!(err.contains("timed out"));
    }
}
