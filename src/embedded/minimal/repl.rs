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
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout};

use crate::backend::{Launch, Scratch};
use crate::contract::PLATFORM_REPL_TOOL_NAME;
use crate::root::Root;

use super::shell::{bound_and_spill_output, guard_workspace_write, strip_secrets, MinimalPolicy};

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
                let host_scratch = scratch_subdir(&tmp_dir, &ws, req.lang);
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
            self.execute_compiled(&ws, &tmp_dir, req, reset_applied)
                .await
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

    async fn execute_compiled(
        &mut self,
        ws: &Path,
        session_tmp: &Path,
        req: ReplExecRequest<'_>,
        reset_applied: bool,
    ) -> Result<ReplExecOutcome> {
        let host_scratch = scratch_subdir(session_tmp, ws, req.lang);
        std::fs::create_dir_all(&host_scratch)
            .with_context(|| format!("creating repl scratch dir {}", host_scratch.display()))?;
        let sandbox_scratch = sandbox_scratch_path(session_tmp, &host_scratch, req.policy);
        let deadline = Instant::now() + req.timeout;

        let bin_sandbox_path = match req.lang {
            ReplLang::Rs => {
                let Some(cargo) = find_tool(req.root, "cargo", &[".cargo/bin"]) else {
                    return tool_missing_outcome(req.lang, "cargo", reset_applied);
                };
                let manifest_host = host_scratch.join("Cargo.toml");
                if !manifest_host.is_file() {
                    crate::private::write(
                        &manifest_host,
                        b"[package]\nname = \"hanzo_repl\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
                    )?;
                }
                let src_dir = host_scratch.join("src");
                std::fs::create_dir_all(&src_dir)?;
                let wrapped = wrap_rust_source(req.code);
                crate::private::write(&src_dir.join("main.rs"), wrapped.as_bytes())?;

                let mut build = crate::exe::tokio_command(cargo);
                build.args(["build", "--quiet", "--offline", "--manifest-path"]);
                build.arg(sandbox_scratch.join("Cargo.toml"));
                build.arg("--target-dir");
                build.arg(sandbox_scratch.join("target"));

                let res = run_oneshot_confined(
                    build,
                    req.root,
                    ws,
                    req.policy,
                    req.history_file,
                    Some(session_tmp),
                    remaining(deadline),
                )
                .await?;
                if res.timed_out || res.exit_code != 0 {
                    return finish_oneshot(req, res, reset_applied);
                }
                let bin_name = if cfg!(windows) {
                    "hanzo_repl.exe"
                } else {
                    "hanzo_repl"
                };
                sandbox_scratch.join("target").join("debug").join(bin_name)
            }
            ReplLang::Go => {
                let Some(go_bin) = find_tool(req.root, "go", &["go/bin"]) else {
                    return tool_missing_outcome(req.lang, "go", reset_applied);
                };
                let mod_host = host_scratch.join("go.mod");
                if !mod_host.is_file() {
                    crate::private::write(&mod_host, b"module hanzo_repl\n\ngo 1.21\n")?;
                }
                let wrapped = wrap_go_source(req.code);
                crate::private::write(&host_scratch.join("main.go"), wrapped.as_bytes())?;
                let gocache_host = host_scratch.join("gocache");
                let gotmp_host = host_scratch.join("gotmp");
                std::fs::create_dir_all(&gocache_host)?;
                std::fs::create_dir_all(&gotmp_host)?;

                let bin_name = if cfg!(windows) {
                    "repl_bin.exe"
                } else {
                    "repl_bin"
                };
                let bin_sb = sandbox_scratch.join(bin_name);
                let mut build = crate::exe::tokio_command(go_bin);
                build.arg("build");
                build.arg("-C");
                build.arg(&sandbox_scratch);
                build.arg("-o");
                build.arg(&bin_sb);
                build.arg(".");
                build.env("GOCACHE", sandbox_scratch.join("gocache"));
                build.env("GOPATH", sandbox_scratch.join("gopath"));
                build.env("GOTMPDIR", sandbox_scratch.join("gotmp"));

                let res = run_oneshot_confined(
                    build,
                    req.root,
                    ws,
                    req.policy,
                    req.history_file,
                    Some(session_tmp),
                    remaining(deadline),
                )
                .await?;
                if res.timed_out || res.exit_code != 0 {
                    return finish_oneshot(req, res, reset_applied);
                }
                bin_sb
            }
            ReplLang::Cpp => {
                let Some(cxx) =
                    find_tool(req.root, "clang++", &[]).or_else(|| find_tool(req.root, "g++", &[]))
                else {
                    return tool_missing_outcome(req.lang, "clang++ or g++", reset_applied);
                };
                let wrapped = wrap_cpp_source(req.code);
                let hash = short_sha256(wrapped.as_bytes());
                let bin_name = if cfg!(windows) {
                    format!("bin_{hash}.exe")
                } else {
                    format!("bin_{hash}")
                };
                let bin_host = host_scratch.join(&bin_name);
                let bin_sb = sandbox_scratch.join(&bin_name);
                if !bin_host.is_file() {
                    crate::private::write(&host_scratch.join("main.cpp"), wrapped.as_bytes())?;
                    let mut build = crate::exe::tokio_command(cxx);
                    build.args(["-std=c++20", "-O1"]);
                    build.arg(sandbox_scratch.join("main.cpp"));
                    build.arg("-o");
                    build.arg(&bin_sb);

                    let res = run_oneshot_confined(
                        build,
                        req.root,
                        ws,
                        req.policy,
                        req.history_file,
                        Some(session_tmp),
                        remaining(deadline),
                    )
                    .await?;
                    if res.timed_out || res.exit_code != 0 {
                        return finish_oneshot(req, res, reset_applied);
                    }
                }
                bin_sb
            }
            _ => unreachable!(),
        };

        let run_cmd = crate::exe::tokio_command(&bin_sandbox_path);
        let res = run_oneshot_confined(
            run_cmd,
            req.root,
            ws,
            req.policy,
            req.history_file,
            Some(session_tmp),
            remaining(deadline),
        )
        .await?;
        finish_oneshot(req, res, reset_applied)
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

fn confine_launch(
    mut cmd: tokio::process::Command,
    root: &Root,
    workspace: &Path,
    policy: &MinimalPolicy,
    history_file: Option<&Path>,
    session_tmp: Option<&Path>,
    pipe_stdin: bool,
) -> Result<Launch> {
    cmd.current_dir(workspace);
    strip_secrets(cmd.as_std_mut());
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
    } else if !policy
        .sandbox_mode
        .eq_ignore_ascii_case("danger-full-access")
    {
        guard_workspace_write(&mut launch, root, workspace, history_file, session_tmp);
    }

    launch.command.stdin(if pipe_stdin {
        Stdio::piped()
    } else {
        Stdio::null()
    });
    launch.command.stdout(Stdio::piped());
    launch.command.stderr(Stdio::piped());
    launch.command.kill_on_drop(true);
    #[cfg(unix)]
    launch.command.process_group(0);

    Ok(launch)
}

fn build_python_command(
    root: &Root,
    workspace: &Path,
    policy: &MinimalPolicy,
) -> Result<tokio::process::Command> {
    let venv_dir = workspace.join(".venv");
    let venv_py = if cfg!(windows) {
        venv_dir.join("Scripts").join("python.exe")
    } else {
        venv_dir.join("bin").join("python")
    };
    let has_pyproject = workspace.join("pyproject.toml").is_file();

    if !policy.is_read_only() && (venv_dir.is_dir() || has_pyproject) {
        if let Some(uv) = find_tool(root, "uv", &[".local/bin", ".cargo/bin"]) {
            let mut cmd = crate::exe::tokio_command(uv);
            cmd.args(["run", "--no-sync", "python3", "-u", "-c", PY_REPL_DRIVER]);
            return Ok(cmd);
        }
    }
    if venv_py.is_file() {
        let mut cmd = crate::exe::tokio_command(venv_py);
        cmd.args(["-u", "-c", PY_REPL_DRIVER]);
        return Ok(cmd);
    }
    let py = find_tool(root, "python3", &[])
        .or_else(|| find_tool(root, "python", &[]))
        .ok_or_else(|| anyhow!("python3 not found on PATH"))?;
    let mut cmd = crate::exe::tokio_command(py);
    cmd.args(["-u", "-c", PY_REPL_DRIVER]);
    Ok(cmd)
}

fn node_supports_ts_strip(node: &Path) -> bool {
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        crate::exe::command(node)
            .args([
                "--no-warnings",
                "-e",
                "process.exit(typeof require('node:module').stripTypeScriptTypes === 'function' ? 0 : 1)",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    })
}

fn build_js_command(root: &Root, is_ts: bool) -> Result<tokio::process::Command> {
    let node = find_tool(root, "node", &[]);
    let bun = find_tool(root, "bun", &[".bun/bin"]);
    let tsx = find_tool(root, "tsx", &[".local/bin"]);

    if is_ts {
        if let Some(n) = &node {
            if node_supports_ts_strip(n) {
                let mut cmd = crate::exe::tokio_command(n);
                cmd.args([
                    "--no-warnings",
                    "-e",
                    JS_REPL_DRIVER,
                    "--",
                    "--hanzo-repl-ts",
                ]);
                return Ok(cmd);
            }
        }
        if let Some(b) = bun {
            let mut cmd = crate::exe::tokio_command(b);
            cmd.args(["-e", JS_REPL_DRIVER, "--", "--hanzo-repl-ts"]);
            return Ok(cmd);
        }
        if let Some(t) = tsx {
            let mut cmd = crate::exe::tokio_command(t);
            cmd.args(["-e", JS_REPL_DRIVER, "--", "--hanzo-repl-ts"]);
            return Ok(cmd);
        }
    }

    if let Some(n) = node {
        let mut cmd = crate::exe::tokio_command(n);
        cmd.args(["--no-warnings", "-e", JS_REPL_DRIVER]);
        if is_ts {
            cmd.args(["--", "--hanzo-repl-ts"]);
        }
        return Ok(cmd);
    }
    if let Some(b) = bun {
        let mut cmd = crate::exe::tokio_command(b);
        cmd.args(["-e", JS_REPL_DRIVER]);
        if is_ts {
            cmd.args(["--", "--hanzo-repl-ts"]);
        }
        return Ok(cmd);
    }
    bail!(
        "neither node nor bun found on PATH for {} repl",
        if is_ts { "ts" } else { "js" }
    )
}

fn build_sh_command() -> Result<tokio::process::Command> {
    let sh = crate::exe::find("sh").unwrap_or_else(|| PathBuf::from("/bin/sh"));
    let mut cmd = crate::exe::tokio_command(sh);
    cmd.args(["-s"]);
    Ok(cmd)
}

struct OneshotResult {
    exit_code: i32,
    timed_out: bool,
    raw: Vec<u8>,
    pid: Option<u32>,
}

async fn run_oneshot_confined(
    cmd: tokio::process::Command,
    root: &Root,
    workspace: &Path,
    policy: &MinimalPolicy,
    history_file: Option<&Path>,
    session_tmp: Option<&Path>,
    timeout: Duration,
) -> Result<OneshotResult> {
    let mut launch = confine_launch(
        cmd,
        root,
        workspace,
        policy,
        history_file,
        session_tmp,
        false,
    )?;
    let child = launch.command.spawn().context("spawning repl runner")?;
    let pid = child.id();

    let timed = tokio::time::timeout(timeout, child.wait_with_output()).await;
    let confined = !policy
        .sandbox_mode
        .eq_ignore_ascii_case("danger-full-access");
    if timed.is_err() || confined {
        #[cfg(unix)]
        if let Some(p) = pid {
            // SAFETY: spawned with process_group(0).
            unsafe {
                libc::kill(-(p as libc::pid_t), libc::SIGKILL);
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
            Ok(OneshotResult {
                exit_code: out.status.code().unwrap_or(-1),
                timed_out: false,
                raw: combined,
                pid,
            })
        }
        Ok(Err(e)) => Err(e).context("waiting for repl runner output"),
        Err(_) => Ok(OneshotResult {
            exit_code: 124,
            timed_out: true,
            raw: Vec::new(),
            pid,
        }),
    }
}

fn finish_oneshot(
    req: ReplExecRequest<'_>,
    res: OneshotResult,
    reset_applied: bool,
) -> Result<ReplExecOutcome> {
    if res.timed_out {
        return Ok(ReplExecOutcome {
            lang: req.lang,
            exit_code: 124,
            timed_out: true,
            output: format!(
                "repl ({}) timed out after {}s (enforced by external policy ceiling)",
                req.lang.as_str(),
                req.timeout.as_secs()
            ),
            spill_path: None,
            raw_bytes: 0,
            pid: res.pid,
            reset_applied,
        });
    }
    let raw_bytes = res.raw.len();
    let (output, spill_path) =
        bound_and_spill_output(&res.raw, req.policy.max_output_bytes, req.spill_path)?;
    Ok(ReplExecOutcome {
        lang: req.lang,
        exit_code: res.exit_code,
        timed_out: false,
        output,
        spill_path,
        raw_bytes,
        pid: res.pid,
        reset_applied,
    })
}

fn tool_missing_outcome(
    lang: ReplLang,
    tool: &str,
    reset_applied: bool,
) -> Result<ReplExecOutcome> {
    let output = format!(
        "repl ({}) toolchain unavailable: '{tool}' not found on PATH",
        lang.as_str()
    );
    let raw_bytes = output.len();
    Ok(ReplExecOutcome {
        lang,
        exit_code: 127,
        timed_out: false,
        output,
        spill_path: None,
        raw_bytes,
        pid: None,
        reset_applied,
    })
}

fn find_tool(root: &Root, name: &str, extra_rel_dirs: &[&str]) -> Option<PathBuf> {
    if let Some(found) = crate::exe::find_for_root(root, name) {
        return Some(found);
    }
    for home in [Some(root.home().to_path_buf()), crate::root::host_home()]
        .into_iter()
        .flatten()
    {
        for rel in extra_rel_dirs {
            let candidate = home.join(rel).join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn scratch_subdir(session_tmp: &Path, workspace: &Path, lang: ReplLang) -> PathBuf {
    let ws_hash = short_sha256(workspace.to_string_lossy().as_bytes());
    session_tmp.join(format!("repl-{}-{ws_hash}", lang.as_str()))
}

fn sandbox_scratch_path(
    _session_tmp: &Path,
    host_scratch: &Path,
    _policy: &MinimalPolicy,
) -> PathBuf {
    host_scratch.to_path_buf()
}

fn short_sha256(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(16);
    for b in &digest[..8] {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn remaining(deadline: Instant) -> Duration {
    deadline
        .saturating_duration_since(Instant::now())
        .max(Duration::from_millis(50))
}

fn wrap_rust_source(code: &str) -> String {
    if code.contains("fn main(") || code.contains("fn main (") {
        code.to_string()
    } else {
        format!("fn main() {{\n{code}\n}}\n")
    }
}

fn wrap_go_source(code: &str) -> String {
    if code.contains("package ") {
        code.to_string()
    } else if code.contains("func main(") || code.contains("func main (") {
        format!("package main\n\n{code}\n")
    } else {
        format!(
            "package main\n\nimport \"fmt\"\n\nvar _ = fmt.Print\n\nfunc main() {{\n{code}\n}}\n"
        )
    }
}

fn wrap_cpp_source(code: &str) -> String {
    if code.contains("int main(") || code.contains("int main (") || code.contains("auto main(") {
        code.to_string()
    } else {
        format!(
            "#include <algorithm>\n#include <cmath>\n#include <iostream>\n#include <map>\n#include <string>\n#include <unordered_map>\n#include <vector>\nint main() {{\n{code}\nreturn 0;\n}}\n"
        )
    }
}

const PY_REPL_DRIVER: &str = r#"import ast, contextlib, io, json, os, sys, traceback
_FRAME = "__HANZO_REPL_FRAME_7f3a__:"
_in = sys.stdin
_out = sys.stdout
_cwd = os.getcwd()
if _cwd not in sys.path:
    sys.path.insert(0, _cwd)
_ns = {"__name__": "__main__", "__doc__": None, "__package__": None}
for _line in _in:
    _line = _line.strip()
    if not _line:
        continue
    _code = json.loads(_line).get("code", "")
    _ob = io.StringIO()
    _eb = io.StringIO()
    _ok = True
    _res = None
    _err = None
    try:
        _tree = ast.parse(_code, "<repl>", "exec")
        with contextlib.redirect_stdout(_ob), contextlib.redirect_stderr(_eb):
            if _tree.body and isinstance(_tree.body[-1], ast.Expr):
                _last = ast.Expression(_tree.body.pop().value)
                ast.fix_missing_locations(_last)
                if _tree.body:
                    exec(compile(_tree, "<repl>", "exec"), _ns)
                _val = eval(compile(_last, "<repl>", "eval"), _ns)
                if _val is not None:
                    _ns["_"] = _val
                    _res = repr(_val)
            else:
                exec(compile(_tree, "<repl>", "exec"), _ns)
    except SystemExit as _e:
        if _e.code not in (None, 0):
            _ok = False
            _err = f"SystemExit: {_e.code}\n"
    except BaseException:
        _ok = False
        _err = traceback.format_exc()
    _out.write(_FRAME + json.dumps({
        "ok": _ok,
        "stdout": _ob.getvalue(),
        "stderr": _eb.getvalue(),
        "result": _res,
        "error": _err,
    }) + "\n")
    _out.flush()
"#;

const JS_REPL_DRIVER: &str = r#"const vm = require("node:vm");
const mod = require("node:module");
const util = require("node:util");
const path = require("node:path");
const readline = require("node:readline");
const { Writable } = require("node:stream");
const { Console } = require("node:console");

const FRAME = "__HANZO_REPL_FRAME_7f3a__:";
const IS_TS = process.argv.includes("--hanzo-repl-ts");
const rawOutWrite = process.stdout.write.bind(process.stdout);
const rawErrWrite = process.stderr.write.bind(process.stderr);

const outChunks = [];
const errChunks = [];
const makeStream = (buf) => new Writable({
  write(chunk, _enc, cb) {
    buf.push(typeof chunk === "string" ? chunk : chunk.toString("utf8"));
    cb();
  }
});
const replConsole = new Console({
  stdout: makeStream(outChunks),
  stderr: makeStream(errChunks),
  colorMode: false,
});
const localRequire = mod.createRequire(path.join(process.cwd(), "repl.js"));

const ctx = vm.createContext({
  console: replConsole,
  require: localRequire,
  process,
  Buffer,
  URL,
  URLSearchParams,
  TextEncoder,
  TextDecoder,
  setTimeout,
  clearTimeout,
  setInterval,
  clearInterval,
  queueMicrotask,
  structuredClone,
  fetch: globalThis.fetch,
  __dirname: process.cwd(),
  __filename: path.join(process.cwd(), IS_TS ? "repl.ts" : "repl.js"),
});

function stripTs(code) {
  if (!IS_TS) return code;
  if (typeof mod.stripTypeScriptTypes === "function") {
    return mod.stripTypeScriptTypes(code);
  }
  if (typeof Bun !== "undefined" && Bun.Transpiler) {
    return new Bun.Transpiler({ loader: "ts" }).transformSync(code);
  }
  return code;
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
(async () => {
  for await (const line of rl) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const code = JSON.parse(trimmed).code || "";
    outChunks.length = 0;
    errChunks.length = 0;
    let ok = true;
    let result = null;
    let error = null;
    process.stdout.write = (chunk, enc, cb) => {
      outChunks.push(typeof chunk === "string" ? chunk : Buffer.from(chunk, enc).toString("utf8"));
      if (typeof enc === "function") enc();
      else if (typeof cb === "function") cb();
      return true;
    };
    process.stderr.write = (chunk, enc, cb) => {
      errChunks.push(typeof chunk === "string" ? chunk : Buffer.from(chunk, enc).toString("utf8"));
      if (typeof enc === "function") enc();
      else if (typeof cb === "function") cb();
      return true;
    };
    try {
      const js = stripTs(code);
      let val = vm.runInContext(js, ctx, { filename: IS_TS ? "repl.ts" : "repl.js" });
      if (val && typeof val.then === "function") {
        val = await val;
      }
      if (val !== undefined) {
        ctx._ = val;
        result = typeof val === "string"
          ? JSON.stringify(val)
          : util.inspect(val, { depth: 4, colors: false });
      }
    } catch (e) {
      ok = false;
      error = e && e.stack ? String(e.stack) : String(e);
    } finally {
      process.stdout.write = rawOutWrite;
      process.stderr.write = rawErrWrite;
    }
    rawOutWrite(FRAME + JSON.stringify({
      ok,
      stdout: outChunks.join(""),
      stderr: errChunks.join(""),
      result,
      error,
    }) + "\n");
  }
})();
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    fn test_req<'a>(
        root: &'a Root,
        ws: &'a Path,
        lang: ReplLang,
        code: &'a str,
        reset: bool,
        timeout: Duration,
        policy: &'a MinimalPolicy,
        spill: &'a Path,
    ) -> ReplExecRequest<'a> {
        ReplExecRequest {
            root,
            workspace: ws,
            lang,
            code,
            reset,
            timeout,
            policy,
            spill_path: spill,
            history_file: None,
            session_tmp: None,
        }
    }

    #[test]
    fn lang_parser_defaults_to_py_and_rejects_p_and_invalid_values() {
        assert_eq!(ReplLang::parse(None).unwrap(), ReplLang::Py);
        for (raw, expected) in [
            ("py", ReplLang::Py),
            ("ts", ReplLang::Ts),
            ("js", ReplLang::Js),
            ("rs", ReplLang::Rs),
            ("go", ReplLang::Go),
            ("cpp", ReplLang::Cpp),
            ("sh", ReplLang::Sh),
        ] {
            assert_eq!(ReplLang::parse(Some(raw)).unwrap(), expected);
        }
        for bad in ["p", "python", "javascript", "rust", "bash", "", "PY"] {
            assert!(
                ReplLang::parse(Some(bad)).is_err(),
                "lang '{bad}' must be rejected"
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn py_persistence_same_pid_reset_clears_state_and_drop_reaps_process() {
        let root_dir = tempfile::tempdir().unwrap();
        let ws = tempfile::tempdir().unwrap();
        let spill = tempfile::tempdir().unwrap();
        let root = Root::at(root_dir.path());
        let policy = MinimalPolicy::default();
        let mut pool = ReplPool::new();

        // Turn 1: define x and import math.
        let r1 = pool
            .execute(test_req(
                &root,
                ws.path(),
                ReplLang::Py,
                "x = 21\nimport math",
                false,
                Duration::from_secs(15),
                &policy,
                &spill.path().join("s1.log"),
            ))
            .await
            .unwrap();
        assert_eq!(r1.exit_code, 0, "turn 1 failed: {r1:?}");
        let pid1 = r1.pid.expect("py kernel must report PID");

        // Turn 2: evaluate x * 2 -> 42 on the EXACT same warm PID!
        let r2 = pool
            .execute(test_req(
                &root,
                ws.path(),
                ReplLang::Py,
                "x * 2",
                false,
                Duration::from_secs(15),
                &policy,
                &spill.path().join("s2.log"),
            ))
            .await
            .unwrap();
        assert_eq!(r2.exit_code, 0, "turn 2 failed: {r2:?}");
        assert_eq!(r2.output.trim(), "42");
        assert_eq!(r2.pid, Some(pid1), "turn 2 must reuse warm PID");

        // Error inside turn 2b does not crash the warm kernel.
        let r_err = pool
            .execute(test_req(
                &root,
                ws.path(),
                ReplLang::Py,
                "1 / 0",
                false,
                Duration::from_secs(15),
                &policy,
                &spill.path().join("s2b.log"),
            ))
            .await
            .unwrap();
        assert_eq!(r_err.exit_code, 1);
        assert!(r_err.output.contains("ZeroDivisionError"), "{r_err:?}");
        assert_eq!(r_err.pid, Some(pid1));

        // Still alive with math & x intact!
        let r_still = pool
            .execute(test_req(
                &root,
                ws.path(),
                ReplLang::Py,
                "int(math.sqrt(16)) + x",
                false,
                Duration::from_secs(15),
                &policy,
                &spill.path().join("s2c.log"),
            ))
            .await
            .unwrap();
        assert_eq!(r_still.exit_code, 0, "{r_still:?}");
        assert_eq!(r_still.output.trim(), "25");
        assert_eq!(r_still.pid, Some(pid1));

        // Turn 3 with reset: true -> fresh PID and NameError for x!
        let r3 = pool
            .execute(test_req(
                &root,
                ws.path(),
                ReplLang::Py,
                "x",
                true,
                Duration::from_secs(15),
                &policy,
                &spill.path().join("s3.log"),
            ))
            .await
            .unwrap();
        assert_eq!(r3.exit_code, 1, "x must be cleared after reset: {r3:?}");
        assert!(r3.reset_applied);
        assert!(r3.output.contains("NameError"), "{r3:?}");
        let pid3 = r3.pid.expect("fresh kernel must report PID");
        assert_ne!(pid3, pid1, "reset must spawn a new kernel PID");

        // Drop pool and verify the kernel process is reaped (no orphan).
        drop(pool);
        tokio::time::sleep(Duration::from_millis(80)).await;
        // SAFETY: kill(pid, 0) checks existence without sending a signal.
        let alive = unsafe { libc::kill(pid3 as libc::pid_t, 0) == 0 };
        assert!(!alive, "kernel PID {pid3} must be reaped on ReplPool Drop");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn py_workspace_module_import_works_interactively() {
        let root_dir = tempfile::tempdir().unwrap();
        let ws = tempfile::tempdir().unwrap();
        let spill = tempfile::tempdir().unwrap();
        std::fs::write(
            ws.path().join("ws_helper.py"),
            "def double_add(a, b):\n    return (a + b) * 2\n",
        )
        .unwrap();

        let root = Root::at(root_dir.path());
        let policy = MinimalPolicy::default();
        let mut pool = ReplPool::new();

        let r1 = pool
            .execute(test_req(
                &root,
                ws.path(),
                ReplLang::Py,
                "import ws_helper\nval = ws_helper.double_add(10, 11)",
                false,
                Duration::from_secs(15),
                &policy,
                &spill.path().join("m1.log"),
            ))
            .await
            .unwrap();
        assert_eq!(r1.exit_code, 0, "{r1:?}");

        let r2 = pool
            .execute(test_req(
                &root,
                ws.path(),
                ReplLang::Py,
                "val",
                false,
                Duration::from_secs(15),
                &policy,
                &spill.path().join("m2.log"),
            ))
            .await
            .unwrap();
        assert_eq!(r2.exit_code, 0, "{r2:?}");
        assert_eq!(r2.output.trim(), "42");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn py_timeout_kills_wedged_kernel_and_recovers_cleanly() {
        let root_dir = tempfile::tempdir().unwrap();
        let ws = tempfile::tempdir().unwrap();
        let spill = tempfile::tempdir().unwrap();
        let root = Root::at(root_dir.path());
        let policy = MinimalPolicy::default();
        let mut pool = ReplPool::new();

        let started = Instant::now();
        let r_to = pool
            .execute(test_req(
                &root,
                ws.path(),
                ReplLang::Py,
                "import time; time.sleep(30)",
                false,
                Duration::from_secs(1),
                &policy,
                &spill.path().join("t1.log"),
            ))
            .await
            .unwrap();
        assert!(started.elapsed() < Duration::from_secs(5));
        assert!(r_to.timed_out);
        assert_eq!(r_to.exit_code, 124);

        let r_rec = pool
            .execute(test_req(
                &root,
                ws.path(),
                ReplLang::Py,
                "6 * 7",
                false,
                Duration::from_secs(15),
                &policy,
                &spill.path().join("t2.log"),
            ))
            .await
            .unwrap();
        assert!(!r_rec.timed_out);
        assert_eq!(r_rec.exit_code, 0, "{r_rec:?}");
        assert_eq!(r_rec.output.trim(), "42");
        assert_ne!(r_rec.pid, r_to.pid);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn py_strips_api_secrets_from_os_environ() {
        // Test env stripping explicitly even when process env has secrets set.
        // We check the launched subprocess command via strip_secrets + live py os.environ check.
        let root_dir = tempfile::tempdir().unwrap();
        let ws = tempfile::tempdir().unwrap();
        let spill = tempfile::tempdir().unwrap();
        let root = Root::at(root_dir.path());
        let policy = MinimalPolicy::default();
        let mut pool = ReplPool::new();

        let r = pool
            .execute(test_req(
                &root,
                ws.path(),
                ReplLang::Py,
                "import os; (os.environ.get('HANZO_API_KEY'), os.environ.get('OPENAI_API_KEY'), os.environ.get('HANZO_USER_KEY'))",
                false,
                Duration::from_secs(15),
                &policy,
                &spill.path().join("sec.log"),
            ))
            .await
            .unwrap();
        assert_eq!(r.exit_code, 0, "{r:?}");
        assert_eq!(r.output.trim(), "(None, None, None)");

        // Also assert confine_launch explicitly removes all STRIPPED_SHELL_ENV keys.
        let mut cmd = crate::exe::tokio_command("true");
        for k in [
            "HANZO_API_KEY",
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "HANZO_ENGINE_TOKEN",
        ] {
            cmd.env(k, "super-secret-token");
        }
        let launch = confine_launch(cmd, &root, ws.path(), &policy, None, None, true).unwrap();
        for k in [
            "HANZO_API_KEY",
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "HANZO_ENGINE_TOKEN",
        ] {
            let entry = launch
                .command
                .as_std()
                .get_envs()
                .find(|(ek, _)| *ek == k)
                .map(|(_, ev)| ev);
            assert_eq!(
                entry,
                Some(None),
                "{k} must be stripped from repl subprocess"
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn js_and_ts_persistence_keep_bindings_warm_across_turns() {
        if crate::exe::find("node").is_none() {
            return;
        }
        let root_dir = tempfile::tempdir().unwrap();
        let ws = tempfile::tempdir().unwrap();
        let spill = tempfile::tempdir().unwrap();
        let root = Root::at(root_dir.path());
        let policy = MinimalPolicy::default();
        let mut pool = ReplPool::new();

        let j1 = pool
            .execute(test_req(
                &root,
                ws.path(),
                ReplLang::Js,
                "const x = 21; let y = 2;",
                false,
                Duration::from_secs(15),
                &policy,
                &spill.path().join("j1.log"),
            ))
            .await
            .unwrap();
        assert_eq!(j1.exit_code, 0, "{j1:?}");

        let j2 = pool
            .execute(test_req(
                &root,
                ws.path(),
                ReplLang::Js,
                "x * y",
                false,
                Duration::from_secs(15),
                &policy,
                &spill.path().join("j2.log"),
            ))
            .await
            .unwrap();
        assert_eq!(j2.exit_code, 0, "{j2:?}");
        assert_eq!(j2.output.trim(), "42");
        assert_eq!(j2.pid, j1.pid);

        let j3 = pool
            .execute(test_req(
                &root,
                ws.path(),
                ReplLang::Js,
                "x",
                true,
                Duration::from_secs(15),
                &policy,
                &spill.path().join("j3.log"),
            ))
            .await
            .unwrap();
        assert_eq!(j3.exit_code, 1, "{j3:?}");
        assert!(j3.output.contains("ReferenceError"), "{j3:?}");
        assert_ne!(j3.pid, j1.pid);

        // TypeScript persistence when Node strips types or Bun is installed.
        let t1 = pool
            .execute(test_req(
                &root,
                ws.path(),
                ReplLang::Ts,
                "const answer: number = 21;",
                false,
                Duration::from_secs(15),
                &policy,
                &spill.path().join("ts1.log"),
            ))
            .await
            .unwrap();
        assert_eq!(t1.exit_code, 0, "{t1:?}");
        let t2 = pool
            .execute(test_req(
                &root,
                ws.path(),
                ReplLang::Ts,
                "answer * 2",
                false,
                Duration::from_secs(15),
                &policy,
                &spill.path().join("ts2.log"),
            ))
            .await
            .unwrap();
        assert_eq!(t2.exit_code, 0, "{t2:?}");
        assert_eq!(t2.output.trim(), "42");
        assert_eq!(t2.pid, t1.pid);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn sh_persistence_keeps_cwd_and_exports_warm_until_reset() {
        let root_dir = tempfile::tempdir().unwrap();
        let ws = tempfile::tempdir().unwrap();
        let sub = ws.path().join("nested");
        std::fs::create_dir_all(&sub).unwrap();
        let spill = tempfile::tempdir().unwrap();
        let root = Root::at(root_dir.path());
        let policy = MinimalPolicy::default();
        let mut pool = ReplPool::new();

        let s1 = pool
            .execute(test_req(
                &root,
                ws.path(),
                ReplLang::Sh,
                "cd nested && export REPL_MARK=warm-42",
                false,
                Duration::from_secs(15),
                &policy,
                &spill.path().join("sh1.log"),
            ))
            .await
            .unwrap();
        assert_eq!(s1.exit_code, 0, "{s1:?}");

        let s2 = pool
            .execute(test_req(
                &root,
                ws.path(),
                ReplLang::Sh,
                "printf '%s|%s' \"$(basename \"$PWD\")\" \"$REPL_MARK\"",
                false,
                Duration::from_secs(15),
                &policy,
                &spill.path().join("sh2.log"),
            ))
            .await
            .unwrap();
        assert_eq!(s2.exit_code, 0, "{s2:?}");
        assert_eq!(s2.output, "nested|warm-42");
        assert_eq!(s2.pid, s1.pid);

        let s3 = pool
            .execute(test_req(
                &root,
                ws.path(),
                ReplLang::Sh,
                "printf '%s|%s' \"$(basename \"$PWD\")\" \"${REPL_MARK:-UNSET}\"",
                true,
                Duration::from_secs(15),
                &policy,
                &spill.path().join("sh3.log"),
            ))
            .await
            .unwrap();
        assert_eq!(s3.exit_code, 0, "{s3:?}");
        assert!(s3.output.ends_with("|UNSET"), "{s3:?}");
        assert_ne!(s3.pid, s1.pid);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn compiled_cpp_and_go_scratch_runners_execute_incrementally() {
        let root_dir = tempfile::tempdir().unwrap();
        let ws = tempfile::tempdir().unwrap();
        let spill = tempfile::tempdir().unwrap();
        let root = Root::at(root_dir.path());
        let policy = MinimalPolicy::default();
        let mut pool = ReplPool::new();

        if find_tool(&root, "clang++", &[]).is_some() || find_tool(&root, "g++", &[]).is_some() {
            let c1 = pool
                .execute(test_req(
                    &root,
                    ws.path(),
                    ReplLang::Cpp,
                    r#"std::cout << (21 * 2) << "\n";"#,
                    false,
                    Duration::from_secs(30),
                    &policy,
                    &spill.path().join("cpp1.log"),
                ))
                .await
                .unwrap();
            assert_eq!(c1.exit_code, 0, "{c1:?}");
            assert_eq!(c1.output.trim(), "42");

            // Identical code hits binary cache directly.
            let c2 = pool
                .execute(test_req(
                    &root,
                    ws.path(),
                    ReplLang::Cpp,
                    r#"std::cout << (21 * 2) << "\n";"#,
                    false,
                    Duration::from_secs(30),
                    &policy,
                    &spill.path().join("cpp2.log"),
                ))
                .await
                .unwrap();
            assert_eq!(c2.exit_code, 0, "{c2:?}");
            assert_eq!(c2.output.trim(), "42");
        }

        if find_tool(&root, "go", &["go/bin"]).is_some() {
            let g1 = pool
                .execute(test_req(
                    &root,
                    ws.path(),
                    ReplLang::Go,
                    "fmt.Println(21 * 2)",
                    false,
                    Duration::from_secs(30),
                    &policy,
                    &spill.path().join("go1.log"),
                ))
                .await
                .unwrap();
            assert_eq!(g1.exit_code, 0, "{g1:?}");
            assert_eq!(g1.output.trim(), "42");
        }
    }
}
