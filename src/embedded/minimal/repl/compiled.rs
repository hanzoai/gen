//! `rs`, `go` and `cpp`: the code is written to the session's scratch folder, built there and run.
//! The folder keeps the build, so the next call is quick.

use std::env::consts::EXE_SUFFIX;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use sha2::{Digest, Sha256};
use tokio::process::Command;

use super::launch::{confine_launch, find_tool};
use super::{bound_and_spill_output, ReplExecOutcome, ReplExecRequest, ReplLang};

/// How one language's code becomes a program.
struct Build {
    /// Absent when this very code is built already.
    command: Option<Command>,
    program: PathBuf,
}

/// What a finished build or program left.
struct Ran {
    exit_code: i32,
    timed_out: bool,
    raw: Vec<u8>,
    pid: Option<u32>,
}

/// Builds the call's code and runs it, both within the call's one timeout.
pub(super) async fn run(
    req: &ReplExecRequest<'_>,
    ws: &Path,
    tmp: &Path,
    reset_applied: bool,
) -> Result<ReplExecOutcome> {
    let dir = scratch(tmp, ws, req.lang);
    std::fs::create_dir_all(&dir)
        .with_context(|| format!("creating repl scratch dir {}", dir.display()))?;
    let deadline = Instant::now() + req.timeout;

    let (tool, build) = match req.lang {
        ReplLang::Rs => ("cargo", rust(req, &dir)?),
        ReplLang::Go => ("go", go(req, &dir)?),
        ReplLang::Cpp => ("clang++ or g++", cpp(req, &dir)?),
        _ => unreachable!("{} runs in a persistent kernel", req.lang.as_str()),
    };
    let Some(Build { command, program }) = build else {
        return Ok(missing(req.lang, tool, reset_applied));
    };
    if let Some(command) = command {
        let built = execute(command, req, ws, tmp, deadline).await?;
        if built.timed_out || built.exit_code != 0 {
            return finish(req, built, reset_applied);
        }
    }
    let ran = execute(crate::exe::tokio_command(&program), req, ws, tmp, deadline).await?;
    finish(req, ran, reset_applied)
}

/// The folder one workspace and language build in.
pub(super) fn scratch(tmp: &Path, ws: &Path, lang: ReplLang) -> PathBuf {
    tmp.join(format!("repl-{}-{}", lang.as_str(), short_sha256(ws.to_string_lossy().as_bytes())))
}

fn rust(req: &ReplExecRequest<'_>, dir: &Path) -> Result<Option<Build>> {
    let Some(cargo) = find_tool(req.root, "cargo", &[".cargo/bin"]) else {
        return Ok(None);
    };
    let manifest = dir.join("Cargo.toml");
    if !manifest.is_file() {
        crate::private::write(
            &manifest,
            b"[package]\nname = \"hanzo_repl\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )?;
    }
    let src = dir.join("src");
    std::fs::create_dir_all(&src)?;
    crate::private::write(&src.join("main.rs"), wrap_rust(req.code).as_bytes())?;

    let target = dir.join("target");
    let mut command = crate::exe::tokio_command(cargo);
    command.args(["build", "--quiet", "--offline", "--manifest-path"]);
    command.arg(&manifest).arg("--target-dir").arg(&target);
    let program = target.join("debug").join(format!("hanzo_repl{EXE_SUFFIX}"));
    Ok(Some(Build { command: Some(command), program }))
}

fn go(req: &ReplExecRequest<'_>, dir: &Path) -> Result<Option<Build>> {
    let Some(go) = find_tool(req.root, "go", &["go/bin"]) else {
        return Ok(None);
    };
    let module = dir.join("go.mod");
    if !module.is_file() {
        crate::private::write(&module, b"module hanzo_repl\n\ngo 1.21\n")?;
    }
    crate::private::write(&dir.join("main.go"), wrap_go(req.code).as_bytes())?;
    let (cache, tmp) = (dir.join("gocache"), dir.join("gotmp"));
    std::fs::create_dir_all(&cache)?;
    std::fs::create_dir_all(&tmp)?;

    let program = dir.join(format!("repl_bin{EXE_SUFFIX}"));
    let mut command = crate::exe::tokio_command(go);
    command.args(["build", "-C"]).arg(dir).arg("-o").arg(&program).arg(".");
    command.env("GOCACHE", &cache);
    command.env("GOPATH", dir.join("gopath"));
    command.env("GOTMPDIR", &tmp);
    Ok(Some(Build { command: Some(command), program }))
}

fn cpp(req: &ReplExecRequest<'_>, dir: &Path) -> Result<Option<Build>> {
    let compiler = find_tool(req.root, "clang++", &[]).or_else(|| find_tool(req.root, "g++", &[]));
    let Some(compiler) = compiler else {
        return Ok(None);
    };
    let code = wrap_cpp(req.code);
    let program = dir.join(format!("bin_{}{EXE_SUFFIX}", short_sha256(code.as_bytes())));
    if program.is_file() {
        return Ok(Some(Build { command: None, program }));
    }
    let main = dir.join("main.cpp");
    crate::private::write(&main, code.as_bytes())?;
    let mut command = crate::exe::tokio_command(compiler);
    command.args(["-std=c++20", "-O1"]).arg(&main).arg("-o").arg(&program);
    Ok(Some(Build { command: Some(command), program }))
}

/// Runs one confined command to its end or to the deadline, and leaves none of its processes.
async fn execute(
    command: Command,
    req: &ReplExecRequest<'_>,
    ws: &Path,
    tmp: &Path,
    deadline: Instant,
) -> Result<Ran> {
    let policy = req.policy;
    let mut launch =
        confine_launch(command, req.root, ws, policy, req.history_file, Some(tmp), false)?;
    let child = launch.command.spawn().context("spawning repl runner")?;
    let pid = child.id();

    let left = deadline
        .saturating_duration_since(Instant::now())
        .max(Duration::from_millis(50));
    let timed = tokio::time::timeout(left, child.wait_with_output()).await;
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

    let Ok(done) = timed else {
        return Ok(Ran { exit_code: 124, timed_out: true, raw: Vec::new(), pid });
    };
    let done = done.context("waiting for repl runner output")?;
    let mut raw = done.stdout;
    if !done.stderr.is_empty() {
        if !raw.is_empty() && !raw.ends_with(b"\n") {
            raw.push(b'\n');
        }
        raw.extend_from_slice(&done.stderr);
    }
    Ok(Ran { exit_code: done.status.code().unwrap_or(-1), timed_out: false, raw, pid })
}

fn finish(req: &ReplExecRequest<'_>, ran: Ran, reset_applied: bool) -> Result<ReplExecOutcome> {
    let (raw_bytes, output, spill_path) = if ran.timed_out {
        let why = format!(
            "repl ({}) timed out after {}s (enforced by external policy ceiling)",
            req.lang.as_str(),
            req.timeout.as_secs()
        );
        (0, why, None)
    } else {
        let (output, spill_path) =
            bound_and_spill_output(&ran.raw, req.policy.max_output_bytes, req.spill_path)?;
        (ran.raw.len(), output, spill_path)
    };
    Ok(ReplExecOutcome {
        lang: req.lang,
        exit_code: ran.exit_code,
        timed_out: ran.timed_out,
        output,
        spill_path,
        raw_bytes,
        pid: ran.pid,
        reset_applied,
    })
}

fn missing(lang: ReplLang, tool: &str, reset_applied: bool) -> ReplExecOutcome {
    let output =
        format!("repl ({}) toolchain unavailable: '{tool}' not found on PATH", lang.as_str());
    ReplExecOutcome {
        lang,
        exit_code: 127,
        timed_out: false,
        raw_bytes: output.len(),
        output,
        spill_path: None,
        pid: None,
        reset_applied,
    }
}

fn short_sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)[..8].iter().map(|b| format!("{b:02x}")).collect()
}

fn wrap_rust(code: &str) -> String {
    if code.contains("fn main(") || code.contains("fn main (") {
        code.to_string()
    } else {
        format!("fn main() {{\n{code}\n}}\n")
    }
}

fn wrap_go(code: &str) -> String {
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

fn wrap_cpp(code: &str) -> String {
    if code.contains("int main(") || code.contains("int main (") || code.contains("auto main(") {
        code.to_string()
    } else {
        format!(
            "#include <algorithm>\n#include <cmath>\n#include <iostream>\n#include <map>\n#include <string>\n#include <unordered_map>\n#include <vector>\nint main() {{\n{code}\nreturn 0;\n}}\n"
        )
    }
}
