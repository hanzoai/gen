//! `command/exec`, buffered: the interface's own reads of the workspace (git status, diff,
//! branch), run as the person and answered whole.

use serde_json::{json, Value};
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt};

use super::{failed, invalid, param, Fault, Reply};

const TIMEOUT: Duration = Duration::from_secs(10);
const CAP: usize = 1024 * 1024;

/// Drain a stream to its end, keeping the first `cap` bytes.
async fn keep(stream: Option<impl AsyncRead + Unpin>, cap: usize) -> std::io::Result<String> {
    let mut kept = Vec::new();
    if let Some(mut stream) = stream {
        let mut chunk = [0; 8192];
        loop {
            let n = stream.read(&mut chunk).await?;
            if n == 0 {
                break;
            }
            let room = cap.saturating_sub(kept.len()).min(n);
            kept.extend_from_slice(&chunk[..room]);
        }
    }
    Ok(String::from_utf8_lossy(&kept).into_owned())
}

pub(super) async fn exec(default_cwd: &Path, params: &Value) -> Reply {
    let streamed = ["tty", "streamStdin", "streamStdoutStderr"];
    if streamed.iter().any(|key| params[*key].as_bool() == Some(true)) {
        return Err(invalid("command/exec answers buffered commands only: no tty or streaming"));
    }
    let argv: Vec<&str> = params["command"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
    let Some((program, args)) = argv.split_first() else {
        return Err(invalid("command/exec requires a non-empty `command`"));
    };
    let cwd = param(params, "cwd").map_or(default_cwd, Path::new);
    let mut command = crate::exe::tokio_command(program);
    command.args(args).current_dir(cwd).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    command.kill_on_drop(true);
    #[cfg(unix)]
    command.process_group(0);
    for (name, value) in params["env"].as_object().into_iter().flatten() {
        match value.as_str() {
            Some(value) => command.env(name, value),
            None => command.env_remove(name),
        };
    }
    let cap = match params["disableOutputCap"].as_bool() {
        Some(true) => usize::MAX,
        _ => params["outputBytesCap"].as_u64().map_or(CAP, |n| n as usize),
    };
    let limit = match params["disableTimeout"].as_bool() {
        Some(true) => Duration::MAX,
        _ => params["timeoutMs"].as_u64().map_or(TIMEOUT, Duration::from_millis),
    };
    let broken = |e: std::io::Error| failed(format!("{program}: {e}"));
    let mut child = command.spawn().map_err(broken)?;
    let group = child.id();
    let (stdout, stderr) = (child.stdout.take(), child.stderr.take());
    let finished = async { tokio::join!(child.wait(), keep(stdout, cap), keep(stderr, cap)) };
    match tokio::time::timeout(limit, finished).await {
        Ok((status, stdout, stderr)) => Ok::<_, Fault>(json!({
            "exitCode": status.map_err(broken)?.code().unwrap_or(-1),
            "stdout": stdout.map_err(broken)?,
            "stderr": stderr.map_err(broken)?,
        })),
        Err(_) => {
            #[cfg(unix)]
            if let Some(group) = group {
                // SAFETY: signals only the process group this command was started in.
                unsafe { libc::kill(-(group as libc::pid_t), libc::SIGKILL) };
            }
            #[cfg(not(unix))]
            let _ = group;
            Ok(json!({ "exitCode": 124, "stdout": "", "stderr": "command timed out" }))
        }
    }
}
