//! OS-enforced read-only containment for ONE routed run.
//!
//! A prompt line is not containment: the agent is a program with shell tools and
//! can ignore prose. Here the workspace is mounted read-only for the child process
//! by the OS — macOS Seatbelt (`sandbox-exec`) or Linux bubblewrap (`bwrap`) — and
//! a write probe must FAIL before the agent is started. No tool, no containment:
//! the run is refused with `read_only_unsupported`, never run writable.
//!
//! This contains the harness for one run on a machine the owner controls. It is
//! NOT a security boundary against the machine's owner, and it makes no promise
//! about writes to paths outside the workspace that the harness is otherwise
//! allowed to use (its own config home, scratch, the network).

use anyhow::{anyhow, bail, Context, Result};
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use crate::backend::Launch;
use crate::root::Root;

/// The refusal code cloud uses when a target cannot honour a read-only run.
pub const READ_ONLY_UNSUPPORTED: &str = "read_only_unsupported";

/// What a launch needs to become a read-only child. Kept on [`Launch`] so every
/// turn of a supervised run (steers, continuations) is guarded, not just the first.
#[derive(Debug, Clone)]
pub struct Recipe {
    pub workspace: PathBuf,
    pub root: Root,
}

/// Whether this machine has an OS sandbox to try. A true is only a claim that a
/// guard can be BUILT; the guard itself still probes a real denied write before
/// it lets any agent start.
pub fn supported() -> bool {
    #[cfg(target_os = "macos")]
    {
        crate::exe::find("sandbox-exec").is_some()
    }
    #[cfg(target_os = "linux")]
    {
        crate::exe::find("bwrap").is_some()
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        false
    }
}

impl Recipe {
    /// Wrap `launch`'s command in the OS sandbox and keep its profile alive until
    /// the child is reaped. Fail closed: any error here prevents the run.
    pub fn guard(&self, launch: &mut Launch) -> Result<()> {
        let workspace = std::fs::canonicalize(&self.workspace)
            .with_context(|| format!("read-only workspace {} is not on disk", self.workspace.display()))?;
        if !workspace.is_dir() {
            bail!("read-only workspace {} is not a directory", workspace.display());
        }
        std::fs::create_dir_all(self.root.data())
            .context("creating the scratch root for a read-only run")?;
        let scratch = tempfile::Builder::new()
            .prefix("readonly-")
            .tempdir_in(self.root.data())
            .context("making scratch for a read-only run")?;

        #[cfg(target_os = "macos")]
        self.guard_macos(launch, &workspace, scratch.path())?;
        #[cfg(target_os = "linux")]
        self.guard_linux(launch, &workspace, scratch.path())?;
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        bail!("{}: this platform has no read-only workspace sandbox", READ_ONLY_UNSUPPORTED);

        launch.cleanup.dirs.push(scratch);
        Ok(())
    }

    #[cfg(target_os = "macos")]
    fn guard_macos(&self, launch: &mut Launch, workspace: &Path, scratch: &Path) -> Result<()> {
        let tool = crate::exe::find("sandbox-exec")
            .ok_or_else(|| anyhow!("{}: sandbox-exec not found", READ_ONLY_UNSUPPORTED))?;
        let profile = format!(
            "(version 1)\n(allow default)\n(deny file-write* (subpath \"{}\"))\n",
            sbpl_quote(&workspace.to_string_lossy())
        );
        let holder = tempfile::NamedTempFile::new_in(scratch).context("making a sandbox profile")?;
        let path = holder.path().to_path_buf();
        crate::private::write(&path, profile.as_bytes()).context("writing a sandbox profile")?;
        let temp = holder.into_temp_path();
        // Prove the profile DENIES a write before trusting it. Without this a
        // typo in an SBPL path would look like a read-only run that wrote freely.
        denied(
            &tool,
            &["-f".into(), path.clone().into_os_string(), "--".into(), shell().into(), "-c".into(),
              format!("printf x > {}", shell_quote(&workspace.join(".hanzo-readonly-probe"))).into()],
            &workspace.join(".hanzo-readonly-probe"),
        )?;
        replace_command(launch, &tool, &[
            OsString::from("-f"), path.into_os_string(), OsString::from("--"),
        ])?;
        launch.cleanup.files.push(temp);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    fn guard_linux(&self, launch: &mut Launch, workspace: &Path, scratch: &Path) -> Result<()> {
        let tool = crate::exe::find("bwrap")
            .ok_or_else(|| anyhow!("{}: bwrap not found", READ_ONLY_UNSUPPORTED))?;
        let prefix = linux_prefix(workspace, scratch, self.root.home());
        probe_linux(&tool, &prefix, workspace, scratch)?;
        replace_command(launch, &tool, &prefix)?;
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn linux_prefix(workspace: &Path, scratch: &Path, home: &Path) -> Vec<OsString> {
    // Every bind takes a source and a destination, even for identical paths.
    let mut args = Vec::new();
    let mut bind = |kind: &str, path: &Path| {
        args.extend([OsString::from(kind), path.into(), path.into()]);
    };
    bind("--ro-bind", Path::new("/"));
    bind("--bind", scratch);
    bind("--bind", home);
    if Path::new("/tmp").is_dir() {
        bind("--bind", Path::new("/tmp"));
    }
    // A workspace under the home or /tmp must stay read-only.
    bind("--ro-bind", workspace);
    args.extend([OsString::from("--die-with-parent"), OsString::from("--")]);
    args
}

#[cfg(target_os = "linux")]
fn probe_linux(tool: &Path, prefix: &[OsString], workspace: &Path, scratch: &Path) -> Result<()> {
    // The scratch directory is unique per launch. Never unlink a preexisting
    // workspace file and never mistake a failure to exec the shell for a denial.
    let suffix = scratch
        .file_name()
        .context("missing scratch directory name")?;
    let probe = workspace.join(format!(".hanzo-probe-{}", suffix.to_string_lossy()));
    if probe.try_exists()? {
        bail!("{}: probe path already exists", READ_ONLY_UNSUPPORTED);
    }
    // Pass paths as arguments, including paths with spaces or non-UTF8 bytes.
    // A failed redirection can abort a POSIX shell, so isolate it in a child.
    let script = r#"cd "$1" && test -r . && test -x . || exit 10
test ! -e "$2" && test ! -L "$2" || exit 11
if (set -C; printf x > "$2"); then exit 12; fi
printf read-only-ok"#;
    let output = crate::exe::command(tool)
        .args(prefix)
        .arg(shell())
        .args(["-c", script, "probe"])
        .arg(workspace)
        .arg(&probe)
        .output()
        .with_context(|| format!("probing the read-only sandbox {}", tool.display()))?;
    let wrote = probe.try_exists()?;
    if wrote && output.status.code() == Some(12) {
        let _ = std::fs::remove_file(&probe);
    }
    if wrote || !output.status.success() || output.stdout != b"read-only-ok" {
        bail!(
            "{}: read-only probe failed for {} ({})",
            READ_ONLY_UNSUPPORTED,
            workspace.display(),
            output.status
        );
    }
    Ok(())
}

#[cfg(target_os = "macos")]
/// Run a command that must NOT be able to write `probe`, and confirm it did not.
fn denied(tool: &Path, args: &[OsString], probe: &Path) -> Result<()> {
    let _ = std::fs::remove_file(probe);
    let status = crate::exe::command(tool)
        .args(args)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .with_context(|| format!("probing the read-only sandbox {}", tool.display()))?;
    let wrote = probe.exists();
    let _ = std::fs::remove_file(probe);
    if status.success() || wrote {
        bail!("{}: the read-only sandbox allowed a write to {}", READ_ONLY_UNSUPPORTED, probe.display());
    }
    Ok(())
}

/// Put `prefix` in front of the launch's program and args, preserving cwd + env.
fn replace_command(launch: &mut Launch, tool: &Path, prefix: &[OsString]) -> Result<()> {
    let (program, args, cwd, env) = {
        let s = launch.command.as_std();
        (s.get_program().to_os_string(), s.get_args().map(|a| a.to_os_string()).collect::<Vec<_>>(),
         s.get_current_dir().map(Path::to_path_buf),
         s.get_envs().map(|(k, v)| (k.to_os_string(), v.map(|v| v.to_os_string()))).collect::<Vec<_>>())
    };
    let mut next: tokio::process::Command = crate::exe::command(tool).into();
    {
        let s = next.as_std_mut();
        s.args(prefix);
        s.arg(program);
        s.args(args);
        if let Some(dir) = cwd {
            s.current_dir(dir);
        }
        for (k, v) in env {
            match v {
                Some(v) => { s.env(k, v); }
                None => { s.env_remove(k); }
            }
        }
    }
    launch.command = next;
    Ok(())
}

#[cfg(unix)]
fn shell() -> PathBuf {
    crate::exe::find("sh").unwrap_or_else(|| PathBuf::from("/bin/sh"))
}

#[cfg(not(unix))]
fn shell() -> PathBuf {
    PathBuf::from("cmd.exe")
}

#[cfg(any(test, target_os = "macos"))]
fn shell_quote(s: &Path) -> String {
    let s = s.to_string_lossy().replace('\'', "'\\''");
    format!("'{s}'")
}

#[cfg(target_os = "macos")]
fn sbpl_quote(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_read_only_run_requires_a_tool_on_this_platform() {
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            // The probe is a claim about the platform, never about a particular
            // workspace: a machine without the tool must not advertise it.
            let _ = supported();
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        assert!(!supported());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn a_seatbelt_profile_denies_writes_and_allows_reads_in_the_workspace() {
        if !supported() { return; }
        let dir = tempfile::tempdir().expect("a workspace");
        let real = std::fs::canonicalize(dir.path()).expect("a real workspace");
        let file = real.join("tracked.txt");
        std::fs::write(&file, "unchanged").unwrap();
        let scratch = tempfile::tempdir().expect("scratch");
        let holder = tempfile::NamedTempFile::new_in(scratch.path()).unwrap();
        let profile = holder.path().to_path_buf();
        crate::private::write(&profile,
            format!("(version 1)\n(allow default)\n(deny file-write* (subpath \"{}\"))\n",
                    sbpl_quote(&real.to_string_lossy())).as_bytes()).unwrap();
        let tool = crate::exe::find("sandbox-exec").unwrap();
        let denied = crate::exe::command(&tool).args([
            OsString::from("-f"), profile.clone().into_os_string(), OsString::from("--"),
            shell().into(), OsString::from("-c"),
            format!("printf x > {}", shell_quote(&file)).into(),
        ]).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).status().unwrap();
        assert!(!denied.success(), "the sandbox let a child write into the read-only workspace");
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "unchanged");
        let read = crate::exe::command(&tool).args([
            OsString::from("-f"), profile.into_os_string(), OsString::from("--"),
            shell().into(), OsString::from("-c"),
            format!("cat {}", shell_quote(&file)).into(),
        ]).output().unwrap();
        assert!(read.status.success() && read.stdout == b"unchanged", "the sandbox denied a read: {read:?}");
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn a_recipe_wraps_every_launch_and_keeps_its_program_and_args() {
        if !supported() { return; }
        let root = crate::root::scratch();
        let dir = tempfile::tempdir().unwrap();
        let real = std::fs::canonicalize(dir.path()).unwrap();
        let mut cmd = crate::exe::command(shell());
        cmd.arg("-c").arg("true").current_dir(&real).env("HANZO_READONLY_TEST", "1");
        let mut launch = Launch { command: cmd.into(), cleanup: Default::default(), readonly: None };
        Recipe { workspace: dir.path().to_path_buf(), root }.guard(&mut launch).unwrap();
        let s = launch.command.as_std();
        assert_ne!(s.get_program(), shell().as_os_str(), "the child was not wrapped in the sandbox");
        let args = s.get_args().map(|a| a.to_string_lossy().into_owned()).collect::<Vec<_>>();
        assert!(args.iter().any(|a| a == "true"), "the original argv was lost: {args:?}");
        assert_eq!(s.get_current_dir(), Some(real.as_path()));
        assert_eq!(s.get_envs().find(|(k, _)| *k == "HANZO_READONLY_TEST").unwrap().1.unwrap(), "1");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_binds_are_paired_and_workspace_is_last() {
        let home = Path::new("/home/operator");
        let scratch = home.join("readonly-test");
        let ws = home.join("some project");
        let args = linux_prefix(&ws, &scratch, home);
        let mut expected = vec![
            "--ro-bind",
            "/",
            "/",
            "--bind",
            "/home/operator/readonly-test",
            "/home/operator/readonly-test",
            "--bind",
            "/home/operator",
            "/home/operator",
        ];
        if Path::new("/tmp").is_dir() {
            expected.extend(["--bind", "/tmp", "/tmp"]);
        }
        expected.extend([
            "--ro-bind",
            "/home/operator/some project",
            "/home/operator/some project",
            "--die-with-parent",
            "--",
        ]);
        assert_eq!(
            args,
            expected.into_iter().map(OsString::from).collect::<Vec<_>>()
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_rejects_launcher_failures_and_unconfined_writes() {
        let ws = tempfile::tempdir().unwrap();
        let scratch = tempfile::tempdir().unwrap();
        for script in ["exit 1", "exit 0", r#"exec "$@""#] {
            let args = ["-c", script, "launcher"].map(OsString::from);
            assert!(probe_linux(&shell(), &args, ws.path(), scratch.path()).is_err());
        }
        assert_eq!(std::fs::read_dir(ws.path()).unwrap().count(), 0);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_allows_workspace_reads_and_denies_child_writes() {
        if !supported() {
            return;
        }
        let home = tempfile::tempdir().unwrap();
        let ws = home.path().join("project with spaces");
        std::fs::create_dir(&ws).unwrap();
        let file = ws.join("tracked.txt");
        std::fs::write(&file, "unchanged").unwrap();
        let scratch = tempfile::tempdir_in(home.path()).unwrap();
        let tool = crate::exe::find("bwrap").unwrap();
        let args = linux_prefix(&ws, scratch.path(), home.path());
        probe_linux(&tool, &args, &ws, scratch.path()).unwrap();
        let out = crate::exe::command(&tool)
            .args(&args)
            .arg(shell())
            .args(["-c", r#"cat "$1" && ! (printf changed > "$1")"#, "probe"])
            .arg(&file)
            .output()
            .unwrap();
        assert!(out.status.success());
        assert_eq!(out.stdout, b"unchanged");
        assert_eq!(std::fs::read_to_string(file).unwrap(), "unchanged");
    }

    #[test]
    fn shell_quotes_a_path_with_spaces_and_quotes() {
        let p = Path::new("/tmp/a b's");
        assert_eq!(shell_quote(p), "'/tmp/a b'\\''s'");
    }
}
