//! Persistent stateful confined workspace REPL tool (`repl`) for the Native Minimal Harness.
//!
//! Exposes a single compact multi-language REPL tool (`lang: "py" | "ts" | "js" | "rs" | "go" | "cpp" | "sh"`,
//! default `"py"`, never `"p"`) backed by [`ReplPool`]:
//! - `py`: persistent in-memory Python kernel with NDJSON framing, workspace `sys.path`,
//!   stdout/stderr capture, last-expression `repr`, and structured tracebacks without crashing.
//! - `ts` / `js`: persistent in-memory Node.js/Bun `vm.createContext` kernel keeping
//!   `const`/`let`/`var` bindings and workspace `require` warm across turns.
//! - `sh`: persistent `/bin/sh` subshell keeping working directory and exported env vars warm
//!   with per-call randomized sentinel framing.
//! - `rs` / `go` / `cpp`: cached incremental scratch runners under session tmp (`Cargo.toml`
//!   with cached `target/`, `go.mod` with `GOCACHE`, or content-hashed `clang++`/`g++` binaries).
//!
//! Enforces the exact same external security boundaries as `shell.rs`:
//! - Secret-stripped environment (`strip_secrets`)
//! - OS workspace confinement (`guard_workspace_write` / `readonly::Recipe::guard`)
//! - Bounded per-call timeout clamping (killing the entire process group on timeout)
//! - Deterministic output truncation & spill-to-file (`bound_and_spill_output`)
//! - Zero orphan processes via process-group reaping on `Drop`, `reset`, and timeout.

use anyhow::{anyhow, bail, Context, Result};
use rand::RngCore;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout};

use crate::backend::Scratch;
use crate::contract::PLATFORM_REPL_TOOL_NAME;
use crate::root::Root;

use super::shell::{bound_and_spill_output, MinimalPolicy};

mod compiled;
mod launch;
#[cfg(test)]
mod tests;

use launch::{build_js_command, build_python_command, build_sh_command, confine_launch};

const FRAME_PREFIX: &str = "__HANZO_REPL_FRAME_7f3a__:";
const STDERR_RING_CAP: usize = 16 * 1024;

/// Supported REPL language identifiers (strict enum; `"p"` is explicitly rejected).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReplLang {
    Py,
    Ts,
    Js,
    Rs,
    Go,
    Cpp,
    Sh,
}

impl ReplLang {
    /// All canonical wire language identifiers.
    pub const ALL: &'static [&'static str] = &["py", "ts", "js", "rs", "go", "cpp", "sh"];

    /// Canonical wire string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Py => "py",
            Self::Ts => "ts",
            Self::Js => "js",
            Self::Rs => "rs",
            Self::Go => "go",
            Self::Cpp => "cpp",
            Self::Sh => "sh",
        }
    }

    /// Parse an optional `lang` parameter; defaults to `py` when omitted.
    /// Rejects `"p"` and any unknown identifier.
    pub fn parse(raw: Option<&str>) -> Result<Self> {
        match raw.map(str::trim) {
            None => Ok(Self::Py),
            Some("py") => Ok(Self::Py),
            Some("ts") => Ok(Self::Ts),
            Some("js") => Ok(Self::Js),
            Some("rs") => Ok(Self::Rs),
            Some("go") => Ok(Self::Go),
            Some("cpp") => Ok(Self::Cpp),
            Some("sh") => Ok(Self::Sh),
            Some(other) => bail!(
                "invalid repl lang '{other}' (expected one of: {})",
                Self::ALL.join(", ")
            ),
        }
    }

    const fn is_persistent_process(self) -> bool {
        matches!(self, Self::Py | Self::Ts | Self::Js | Self::Sh)
    }
}

/// Compact OpenAI-compatible function tool schema for the native `repl` tool.
pub fn platform_repl_tool_schema() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": PLATFORM_REPL_TOOL_NAME,
            "description": "Run stateful code in a persistent confined workspace REPL (py default; ts, js, rs, go, cpp, sh).",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": { "type": "string" },
                    "lang": {
                        "type": "string",
                        "enum": ["py", "ts", "js", "rs", "go", "cpp", "sh"]
                    },
                    "reset": { "type": "boolean" },
                    "timeout_secs": { "type": "integer", "minimum": 1 }
                },
                "required": ["code"],
                "additionalProperties": false
            }
        }
    })
}

/// Execution parameters for one `repl` tool invocation.
pub struct ReplExecRequest<'a> {
    pub root: &'a Root,
    pub workspace: &'a Path,
    pub lang: ReplLang,
    pub code: &'a str,
    pub reset: bool,
    pub timeout: Duration,
    pub policy: &'a MinimalPolicy,
    pub spill_path: &'a Path,
    pub history_file: Option<&'a Path>,
    pub session_tmp: Option<&'a Path>,
}

/// Result of one `repl` tool invocation.
#[derive(Debug, Clone)]
pub struct ReplExecOutcome {
    pub lang: ReplLang,
    pub exit_code: i32,
    pub timed_out: bool,
    pub output: String,
    pub spill_path: Option<PathBuf>,
    pub raw_bytes: usize,
    pub pid: Option<u32>,
    pub reset_applied: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct KernelKey {
    workspace: PathBuf,
    lang: ReplLang,
}

struct PersistentKernel {
    child: Child,
    pid: Option<u32>,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    stderr_buf: Arc<Mutex<Vec<u8>>>,
    _stderr_drain: tokio::task::JoinHandle<()>,
    _cleanup: Scratch,
}

impl PersistentKernel {
    fn kill_now(&mut self) {
        #[cfg(unix)]
        if let Some(pid) = self.pid {
            // SAFETY: every kernel is spawned with process_group(0), so signaling
            // `-pid` terminates the kernel and all descendants cleanly.
            unsafe {
                libc::kill(-(pid as libc::pid_t), libc::SIGKILL);
            }
        }
        let _ = self.child.start_kill();
        for _ in 0..25 {
            if matches!(self.child.try_wait(), Ok(Some(_)) | Err(_)) {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        self._stderr_drain.abort();
    }

    fn take_stderr(&self) -> String {
        let mut guard = self.stderr_buf.lock().unwrap_or_else(|e| e.into_inner());
        let text = String::from_utf8_lossy(&guard).into_owned();
        guard.clear();
        text
    }
}

impl Drop for PersistentKernel {
    fn drop(&mut self) {
        self.kill_now();
    }
}

/// Persistent confined REPL kernel pool keyed by `(workspace_root, lang)`.
/// Automatically reaps every spawned kernel process group on `Drop`.
#[derive(Default)]
pub struct ReplPool {
    kernels: HashMap<KernelKey, PersistentKernel>,
    fallback_tmp: Option<tempfile::TempDir>,
}

impl ReplPool {
    /// Create an empty pool.
    pub fn new() -> Self {
        Self::default()
    }

    /// Kill and reap all active persistent kernels immediately.
    pub fn shutdown_all(&mut self) {
        self.kernels.clear();
    }

    /// Execute one stateful REPL evaluation in the confined workspace.
    pub async fn execute(&mut self, req: ReplExecRequest<'_>) -> Result<ReplExecOutcome> {
        let ws =
            std::fs::canonicalize(req.workspace).unwrap_or_else(|_| req.workspace.to_path_buf());
        let key = KernelKey {
            workspace: ws.clone(),
            lang: req.lang,
        };

        let tmp_dir = self.ensure_session_tmp(req.session_tmp)?;
        let mut reset_applied = false;
        if req.reset {
            if self.kernels.remove(&key).is_some() {
                reset_applied = true;
            }
            if !req.lang.is_persistent_process() {
                let host_scratch = compiled::scratch(&tmp_dir, &ws, req.lang);
                if host_scratch.exists() {
                    let _ = std::fs::remove_dir_all(&host_scratch);
                    reset_applied = true;
                }
            }
        }

        if req.lang.is_persistent_process() {
            self.execute_persistent(key, &ws, &tmp_dir, req, reset_applied)
                .await
        } else {
            compiled::run(&req, &ws, &tmp_dir, reset_applied).await
        }
    }

    fn ensure_session_tmp(&mut self, provided: Option<&Path>) -> Result<PathBuf> {
        if let Some(dir) = provided {
            std::fs::create_dir_all(dir)
                .with_context(|| format!("creating repl session tmp {}", dir.display()))?;
            return Ok(dir.to_path_buf());
        }
        if self.fallback_tmp.is_none() {
            let td = tempfile::Builder::new()
                .prefix("hanzo-repl-")
                .tempdir()
                .context("creating fallback repl tmpdir")?;
            self.fallback_tmp = Some(td);
        }
        Ok(self.fallback_tmp.as_ref().unwrap().path().to_path_buf())
    }

    async fn execute_persistent(
        &mut self,
        key: KernelKey,
        ws: &Path,
        session_tmp: &Path,
        req: ReplExecRequest<'_>,
        reset_applied: bool,
    ) -> Result<ReplExecOutcome> {
        // Drop dead kernel before reusing.
        if let Some(existing) = self.kernels.get_mut(&key) {
            if existing.child.try_wait().ok().flatten().is_some() {
                self.kernels.remove(&key);
            }
        }
        if !self.kernels.contains_key(&key) {
            let kernel = spawn_persistent_kernel(
                req.root,
                ws,
                req.lang,
                req.policy,
                req.history_file,
                Some(session_tmp),
            )
            .await?;
            self.kernels.insert(key.clone(), kernel);
        }

        let pid = self.kernels.get(&key).and_then(|k| k.pid);
        let eval_res = {
            let kernel = self.kernels.get_mut(&key).unwrap();
            match req.lang {
                ReplLang::Py | ReplLang::Ts | ReplLang::Js => {
                    tokio::time::timeout(req.timeout, eval_ndjson_turn(kernel, req.code)).await
                }
                ReplLang::Sh => {
                    tokio::time::timeout(req.timeout, eval_sh_turn(kernel, req.code)).await
                }
                _ => unreachable!(),
            }
        };

        match eval_res {
            Err(_) => {
                // Hard kill wedged process group so next call recovers with a fresh kernel.
                self.kernels.remove(&key);
                Ok(ReplExecOutcome {
                    lang: req.lang,
                    exit_code: 124,
                    timed_out: true,
                    output: format!(
                        "repl ({}) timed out after {}s (enforced by external policy ceiling; kernel reset)",
                        req.lang.as_str(),
                        req.timeout.as_secs()
                    ),
                    spill_path: None,
                    raw_bytes: 0,
                    pid,
                    reset_applied,
                })
            }
            Ok(Ok(TurnResult::Alive { exit_code, raw })) => {
                let raw_bytes = raw.len();
                let (output, spill_path) =
                    bound_and_spill_output(&raw, req.policy.max_output_bytes, req.spill_path)?;
                Ok(ReplExecOutcome {
                    lang: req.lang,
                    exit_code,
                    timed_out: false,
                    output,
                    spill_path,
                    raw_bytes,
                    pid,
                    reset_applied,
                })
            }
            Ok(Ok(TurnResult::Exited { exit_code, raw })) => {
                self.kernels.remove(&key);
                let raw_bytes = raw.len();
                let (output, spill_path) =
                    bound_and_spill_output(&raw, req.policy.max_output_bytes, req.spill_path)?;
                Ok(ReplExecOutcome {
                    lang: req.lang,
                    exit_code,
                    timed_out: false,
                    output,
                    spill_path,
                    raw_bytes,
                    pid,
                    reset_applied,
                })
            }
            Ok(Err(err)) => {
                self.kernels.remove(&key);
                let msg = format!("repl ({}) kernel error: {err}", req.lang.as_str());
                let raw_bytes = msg.len();
                let (output, spill_path) = bound_and_spill_output(
                    msg.as_bytes(),
                    req.policy.max_output_bytes,
                    req.spill_path,
                )?;
                Ok(ReplExecOutcome {
                    lang: req.lang,
                    exit_code: 1,
                    timed_out: false,
                    output,
                    spill_path,
                    raw_bytes,
                    pid,
                    reset_applied,
                })
            }
        }
    }
}

enum TurnResult {
    Alive { exit_code: i32, raw: Vec<u8> },
    Exited { exit_code: i32, raw: Vec<u8> },
}

#[derive(Deserialize)]
struct NdjsonFrame {
    ok: bool,
    #[serde(default)]
    stdout: String,
    #[serde(default)]
    stderr: String,
    #[serde(default)]
    result: Option<String>,
    #[serde(default)]
    error: Option<String>,
}

async fn eval_ndjson_turn(kernel: &mut PersistentKernel, code: &str) -> Result<TurnResult> {
    let mut line = serde_json::to_string(&json!({ "code": code }))?;
    line.push('\n');
    kernel
        .stdin
        .write_all(line.as_bytes())
        .await
        .context("writing to repl stdin")?;
    kernel.stdin.flush().await.context("flushing repl stdin")?;

    let mut extra_stdout = Vec::<u8>::new();
    let mut buf = String::new();
    loop {
        buf.clear();
        let n = kernel
            .stdout
            .read_line(&mut buf)
            .await
            .context("reading from repl stdout")?;
        if n == 0 {
            let status_code = kernel
                .child
                .try_wait()
                .ok()
                .flatten()
                .and_then(|s| s.code())
                .unwrap_or(1);
            let mut raw = extra_stdout;
            let err_tail = kernel.take_stderr();
            if !err_tail.is_empty() {
                if !raw.is_empty() && !raw.ends_with(b"\n") {
                    raw.push(b'\n');
                }
                raw.extend_from_slice(err_tail.as_bytes());
            }
            if raw.is_empty() {
                raw.extend_from_slice(
                    b"repl kernel exited unexpectedly (will restart on next call)",
                );
            }
            return Ok(TurnResult::Exited {
                exit_code: if status_code == 0 { 1 } else { status_code },
                raw,
            });
        }
        if let Some(rest) = buf.strip_prefix(FRAME_PREFIX) {
            let frame: NdjsonFrame =
                serde_json::from_str(rest.trim_end()).context("decoding repl frame JSON")?;
            let mut combined = String::from_utf8_lossy(&extra_stdout).into_owned();
            append_section(&mut combined, &frame.stdout);
            append_section(&mut combined, &frame.stderr);
            if let Some(res) = frame.result.as_deref() {
                append_section(&mut combined, res);
            }
            if let Some(err) = frame.error.as_deref() {
                append_section(&mut combined, err);
            }
            // Also surface any C-extension / fd-2 output captured during this turn.
            let fd2 = kernel.take_stderr();
            if !fd2.trim().is_empty() {
                append_section(&mut combined, &fd2);
            }
            return Ok(TurnResult::Alive {
                exit_code: if frame.ok { 0 } else { 1 },
                raw: combined.into_bytes(),
            });
        }
        extra_stdout.extend_from_slice(buf.as_bytes());
    }
}

async fn eval_sh_turn(kernel: &mut PersistentKernel, code: &str) -> Result<TurnResult> {
    let mut nonce_bytes = [0u8; 8];
    rand::rngs::OsRng.fill_bytes(&mut nonce_bytes);
    let nonce: String = nonce_bytes.iter().map(|b| format!("{b:02x}")).collect();
    let sentinel = format!("__HANZO_SH_DONE_{nonce}__");

    let mut payload = String::with_capacity(code.len() + 96);
    payload.push_str(code);
    if !payload.ends_with('\n') {
        payload.push('\n');
    }
    payload.push_str(&format!(
        "__hz_rc=$?\nprintf '\\n%s:%d\\n' '{sentinel}' \"$__hz_rc\"\n"
    ));

    kernel
        .stdin
        .write_all(payload.as_bytes())
        .await
        .context("writing to sh repl stdin")?;
    kernel
        .stdin
        .flush()
        .await
        .context("flushing sh repl stdin")?;

    let prefix = format!("{sentinel}:");
    let mut raw = Vec::<u8>::new();
    let mut line = Vec::<u8>::new();
    loop {
        line.clear();
        let n = kernel
            .stdout
            .read_until(b'\n', &mut line)
            .await
            .context("reading from sh repl stdout")?;
        if n == 0 {
            let status_code = kernel
                .child
                .try_wait()
                .ok()
                .flatten()
                .and_then(|s| s.code())
                .unwrap_or(1);
            let err_tail = kernel.take_stderr();
            if !err_tail.is_empty() {
                if !raw.is_empty() && !raw.ends_with(b"\n") {
                    raw.push(b'\n');
                }
                raw.extend_from_slice(err_tail.as_bytes());
            }
            return Ok(TurnResult::Exited {
                exit_code: if status_code == 0 { 1 } else { status_code },
                raw,
            });
        }
        if let Ok(text) = std::str::from_utf8(&line) {
            if let Some(rc_str) = text.strip_prefix(&prefix) {
                let exit_code = rc_str.trim().parse::<i32>().unwrap_or(0);
                // Strip the single leading newline emitted before the sentinel.
                if raw.ends_with(b"\n") {
                    raw.pop();
                }
                return Ok(TurnResult::Alive { exit_code, raw });
            }
        }
        raw.extend_from_slice(&line);
    }
}

fn append_section(dst: &mut String, part: &str) {
    if part.is_empty() {
        return;
    }
    if !dst.is_empty() && !dst.ends_with('\n') {
        dst.push('\n');
    }
    dst.push_str(part);
}

async fn spawn_persistent_kernel(
    root: &Root,
    workspace: &Path,
    lang: ReplLang,
    policy: &MinimalPolicy,
    history_file: Option<&Path>,
    session_tmp: Option<&Path>,
) -> Result<PersistentKernel> {
    let cmd = match lang {
        ReplLang::Py => build_python_command(root, workspace, policy)?,
        ReplLang::Js => build_js_command(root, false)?,
        ReplLang::Ts => build_js_command(root, true)?,
        ReplLang::Sh => build_sh_command()?,
        _ => bail!(
            "language {} is not a persistent process kernel",
            lang.as_str()
        ),
    };

    let mut launch = confine_launch(
        cmd,
        root,
        workspace,
        policy,
        history_file,
        session_tmp,
        true,
    )?;

    let mut child = launch
        .command
        .spawn()
        .with_context(|| format!("spawning persistent {} repl kernel", lang.as_str()))?;
    let pid = child.id();
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| anyhow!("repl child missing stdin"))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("repl child missing stdout"))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| anyhow!("repl child missing stderr"))?;

    if lang == ReplLang::Sh {
        // Merge stderr into stdout synchronously so all output arrives before the sentinel.
        stdin
            .write_all(b"exec 2>&1\n")
            .await
            .context("initializing sh repl stderr merge")?;
        stdin.flush().await.context("flushing sh repl init")?;
    }

    let stderr_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let buf_ref = Arc::clone(&stderr_buf);
    let stderr_drain = tokio::spawn(async move {
        let mut reader = stderr;
        let mut chunk = [0u8; 4096];
        loop {
            match reader.read(&mut chunk).await {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let mut guard = buf_ref.lock().unwrap_or_else(|e| e.into_inner());
                    if guard.len() + n > STDERR_RING_CAP {
                        let drop_n = (guard.len() + n).saturating_sub(STDERR_RING_CAP);
                        let drain_end = drop_n.min(guard.len());
                        guard.drain(..drain_end);
                    }
                    let take = n.min(STDERR_RING_CAP);
                    guard.extend_from_slice(&chunk[n - take..n]);
                }
            }
        }
    });

    Ok(PersistentKernel {
        child,
        pid,
        stdin,
        stdout: BufReader::new(stdout),
        stderr_buf,
        _stderr_drain: stderr_drain,
        _cleanup: launch.cleanup,
    })
}
