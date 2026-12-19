//! Task workspace setup, bounded command execution and verifier grading.

use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::time::Duration;

use super::EvalTaskSpec;

/// Prepare a fresh isolated workspace directory for one task.
pub(super) async fn prepare_workspace(task: &EvalTaskSpec) -> Result<tempfile::TempDir> {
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

pub(super) async fn run_shell_command(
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
    use std::process::Stdio;
    use tokio::io::AsyncReadExt;
    let mut cmd = tokio::process::Command::from(cmd);
    cmd.kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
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
        tokio::try_join!(
            stdout.read_to_end(&mut out),
            stderr.read_to_end(&mut err),
            child.wait()
        )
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
    if out.len() > LIMIT as usize || err.len() > LIMIT as usize {
        return Ok((125, String::new(), "command output limit exceeded".into()));
    }
    Ok((
        code,
        String::from_utf8_lossy(&out).into_owned(),
        String::from_utf8_lossy(&err).into_owned(),
    ))
}

pub(super) async fn grade_workspace(ws: &Path, task: &EvalTaskSpec) -> Result<(bool, i32, String)> {
    let (code, output, stderr) = run_shell_command(
        ws,
        &task.verify_command,
        Duration::from_secs(task.timeout_secs),
    )
    .await?;
    let trimmed = output.trim();
    let stdout_ok = match &task.expected_stdout {
        Some(expected) => trimmed.contains(expected),
        None => true,
    };
    let passed = code == 0 && stdout_ok;
    let trimmed = if trimmed.is_empty() {
        stderr.trim()
    } else {
        trimmed
    };
    let summary = if trimmed.is_empty() {
        format!("exit={code}")
    } else {
        let cut: String = trimmed.chars().take(180).collect();
        format!("exit={code}: {cut}")
    };
    Ok((passed, code, summary))
}

pub(super) fn resolve_safe_file(ws: &Path, rel: &str) -> Result<PathBuf> {
    let p = Path::new(rel.trim());
    if rel.trim().is_empty()
        || p.is_absolute()
        || p.components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        bail!("path `{rel}` outside workspace denied");
    }
    Ok(ws.join(p))
}

pub(super) fn shell_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}
