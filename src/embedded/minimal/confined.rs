//! Running a task author's command (a setup script, a grader) in the kernel sandbox.
//!
//! A grader is code, and the model has had the workspace it grades. It runs on a copy of
//! the workspace and sees only what it needs of the machine:
//!
//! - Linux: bubblewrap with every namespace unshared (no network), `/usr` and the system
//!   libraries read-only, a fresh `/tmp`, and the one directory it may write. No home
//!   directory exists in it: not `~/.hanzo`, not `~/.kube`, not `~/.ssh`. Programs the host keeps
//!   elsewhere (NixOS) are bound read-only from the directories of the host's `PATH`.
//! - macOS: `sandbox-exec` with the network denied, writes allowed only in the one
//!   directory, and reads denied under the user's home and the temporary directory.
//!
//! Its environment is `PATH`, `HOME` (the directory it is graded in) and `LANG`, and
//! nothing else; no credential of the harness is in a list to be forgotten from. Where the
//! host has neither sandbox ([`Sandbox::Absent`]) the same command runs with the same
//! environment and no kernel confinement, and a run that measures an engine refuses that.

use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// Most bytes read from either stream before the command is called over-long.
const LIMIT: u64 = 1 << 20;

/// What a command is run in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Sandbox {
    /// The kernel sandbox of this host, described above.
    Kernel,
    /// Nothing but a cleared environment.
    Absent,
    /// Full host toolchain environment (`--no-sandbox`) with API/engine secrets stripped.
    /// `is_kernel()` is false, so receipts record `confined: false`, `trainable: false`,
    /// and sealed `--engine-url` runs refuse it.
    Host,
}

impl Sandbox {
    /// What this host has: the kernel sandbox when a trial command runs in it, else nothing.
    pub(crate) fn detect() -> Self {
        static KERNEL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *KERNEL.get_or_init(kernel_works) {
            Self::Kernel
        } else {
            Self::Absent
        }
    }

    pub(crate) fn is_kernel(self) -> bool {
        self == Self::Kernel
    }

    /// Refuse unless the kernel sandbox is in force: a run that measures an engine, or could
    /// feed training, is not made on a host where the model's code cannot be confined.
    pub(crate) fn require_kernel(self) -> Result<()> {
        if self.is_kernel() {
            return Ok(());
        }
        bail!(
            "this host has no kernel sandbox the graders can run in (bubblewrap with unprivileged user namespaces on Linux, sandbox-exec on macOS); a run against an engine does not go on without one"
        )
    }
}

/// The directories of `path` a command inside the sandbox must also find its programs in, and
/// that are not already in it: absolute, existing, not under `covered` (what the sandbox binds
/// anyway) or `hidden` (where it is kept out), each once. A host that keeps its programs outside
/// `/usr` (NixOS: `/run/current-system/sw/bin`) is found through this, not through a bind of `/run`.
fn host_tool_dirs(path: &std::ffi::OsStr, covered: &[&Path], hidden: &[PathBuf]) -> Vec<PathBuf> {
    let mut seen: Vec<PathBuf> = Vec::new();
    let mut out = Vec::new();
    for dir in std::env::split_paths(path).filter(|d| d.is_absolute()) {
        let Ok(real) = std::fs::canonicalize(&dir) else {
            continue;
        };
        let under = |root: &Path| real.starts_with(root) || dir.starts_with(root);
        if !real.is_dir() || seen.contains(&real) || covered.iter().any(|r| under(r)) || hidden.iter().any(|r| under(r)) {
            continue;
        }
        seen.push(real);
        out.push(dir);
    }
    out
}

/// A command of the sandbox, with the files it needs kept alive until it ends.
struct Wrapped {
    command: std::process::Command,
    _keep: Vec<tempfile::TempPath>,
}

/// The command, wrapped in the kernel sandbox of this host, or `None` where there is none.
fn kernel_command(cwd: &Path, script: &str) -> Option<Wrapped> {
    #[cfg(target_os = "linux")]
    {
        linux::wrap(cwd, script)
    }
    #[cfg(target_os = "macos")]
    {
        macos::wrap(cwd, script)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = (cwd, script);
        None
    }
}

/// A trial: the grader's own sandbox runs a shell, and so does the model's.
fn kernel_works() -> bool {
    #[cfg(target_os = "linux")]
    if !super::shell::bwrap_workspace_supported() {
        return false;
    }
    let Ok(dir) = tempfile::tempdir() else {
        return false;
    };
    let Some(mut wrapped) = kernel_command(dir.path(), "exit 0") else {
        return false;
    };
    wrapped
        .command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

#[cfg(target_os = "linux")]
mod linux {
    use super::{host_tool_dirs, Wrapped};
    use std::ffi::OsString;
    use std::path::{Path, PathBuf};

    /// Where the system's programs and libraries are on every layout this runs on; each one that
    /// is a link on this host (`/bin` to `usr/bin`) is made the same link inside.
    const SYSTEM: [&str; 6] = ["/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32"];
    /// The few files of `/etc` a dynamic loader and an interpreter read.
    const ETC: [&str; 8] = [
        "/etc/ld.so.cache",
        "/etc/ld.so.conf",
        "/etc/ld.so.conf.d",
        "/etc/alternatives",
        "/etc/passwd",
        "/etc/group",
        "/etc/nsswitch.conf",
        "/etc/localtime",
    ];

    pub(super) fn wrap(cwd: &Path, script: &str) -> Option<Wrapped> {
        let bwrap = crate::exe::find("bwrap")?;
        let cwd = std::fs::canonicalize(cwd).ok()?;
        // bwrap passes the environment it is started with to the command: that is the three
        // variables `exe::confined` gives it, and nothing else.
        let mut args: Vec<OsString> = ["--unshare-all", "--die-with-parent", "--new-session"]
            .into_iter()
            .map(OsString::from)
            .collect();
        args.extend(["--ro-bind".into(), "/usr".into(), "/usr".into()]);
        for dir in SYSTEM {
            let dir = Path::new(dir);
            match std::fs::read_link(dir) {
                Ok(target) => {
                    args.extend(["--symlink".into(), target.into_os_string(), dir.as_os_str().to_owned()]);
                }
                Err(_) if dir.is_dir() => args.extend(["--ro-bind".into(), dir.into(), dir.into()]),
                Err(_) => {}
            }
        }
        for file in ETC.iter().map(Path::new).chain([Path::new("/nix")]).filter(|p| p.exists()) {
            args.extend(["--ro-bind".into(), file.into(), file.into()]);
        }
        // The programs the host keeps outside what is bound above, found where the host's PATH says.
        let hidden: Vec<PathBuf> = ["/home", "/root", "/run/user", "/var/tmp", "/tmp"]
            .into_iter()
            .map(PathBuf::from)
            .chain(crate::root::host_home())
            .chain(std::env::temp_dir().canonicalize().ok())
            .collect();
        let covered: Vec<&Path> = ["/usr", "/nix"].into_iter().chain(SYSTEM).map(Path::new).collect();
        let extra = host_tool_dirs(&crate::exe::search_path(), &covered, &hidden);
        for dir in &extra {
            args.extend(["--ro-bind".into(), dir.into(), dir.into()]);
        }
        let mut path: Vec<PathBuf> = ["/usr/local/bin", "/usr/bin", "/bin"].map(PathBuf::from).into();
        path.extend(extra);
        let path = std::env::join_paths(path).ok()?;
        args.extend(["--dev".into(), "/dev".into(), "--proc".into(), "/proc".into(), "--tmpfs".into(), "/tmp".into()]);
        args.extend(["--bind".into(), cwd.clone().into_os_string(), cwd.clone().into_os_string()]);
        args.extend(["--chdir".into(), cwd.clone().into_os_string()]);
        args.extend(["--".into(), "/bin/sh".into(), "-c".into(), script.into()]);
        let mut command = crate::exe::confined(bwrap, &path, &cwd);
        command.args(args).current_dir(&cwd);
        Some(Wrapped { command, _keep: Vec::new() })
    }
}

#[cfg(target_os = "macos")]
mod macos {
    use super::Wrapped;
    use std::path::{Path, PathBuf};

    fn escape(raw: &str) -> String {
        raw.replace('\\', "\\\\").replace('"', "\\\"")
    }

    /// The Seatbelt profile: no network; writes only in `cwd` (and the null and tty devices);
    /// no reading of data under `hidden`, except in `cwd` itself. A path there can still be stat'ed,
    /// because a program that looks for its repository does it for every parent of the directory it
    /// is in.
    pub(super) fn profile(cwd: &Path, hidden: &[PathBuf]) -> String {
        let mut out = String::from("(version 1)\n(allow default)\n(deny network*)\n(deny file-write*)\n");
        out.push_str("(allow file-write*\n  (literal \"/dev/null\")\n  (literal \"/dev/zero\")\n  (literal \"/dev/tty\")\n  (literal \"/dev/stdout\")\n  (literal \"/dev/stderr\")\n  (subpath \"/dev/fd\")\n");
        out.push_str(&format!("  (subpath \"{}\"))\n", escape(&cwd.to_string_lossy())));
        for dir in hidden {
            out.push_str(&format!("(deny file-read-data (subpath \"{}\"))\n", escape(&dir.to_string_lossy())));
        }
        // The operation named in the deny, not `file-read*`: a rule for the operation itself wins.
        out.push_str(&format!("(allow file-read-data (subpath \"{}\"))\n", escape(&cwd.to_string_lossy())));
        out
    }

    /// Where a grader may not read: the user's home, every home, and the temporary directory
    /// (which holds the other tasks' workspaces and the harness's own scratch).
    fn hidden() -> Vec<PathBuf> {
        let mut dirs = vec![PathBuf::from("/Users"), PathBuf::from("/private/var/root")];
        dirs.extend(crate::root::host_home());
        dirs.push(std::env::temp_dir());
        dirs.into_iter().filter_map(|d| std::fs::canonicalize(d).ok()).collect()
    }

    pub(super) fn wrap_hiding(cwd: &Path, script: &str, hidden: &[PathBuf]) -> Option<Wrapped> {
        let sandbox_exec = crate::exe::find("sandbox-exec")?;
        let cwd = std::fs::canonicalize(cwd).ok()?;
        let file = tempfile::NamedTempFile::new().ok()?;
        crate::private::write(file.path(), profile(&cwd, hidden).as_bytes()).ok()?;
        let path = file.into_temp_path();
        // Programs are found where the host keeps them, less what is under the home it hides.
        let host_path = crate::exe::search_path();
        let kept = super::host_tool_dirs(&host_path, &[], hidden);
        let mut command = crate::exe::confined(sandbox_exec, &std::env::join_paths(kept).ok()?, &cwd);
        command
            .arg("-f")
            .arg(&path)
            .args(["/bin/sh", "-c", script])
            .current_dir(&cwd);
        Some(Wrapped { command, _keep: vec![path] })
    }

    pub(super) fn wrap(cwd: &Path, script: &str) -> Option<Wrapped> {
        wrap_hiding(cwd, script, &hidden())
    }
}

/// Run `script` in `cwd` (the only place it may write) with `stdin` on its standard input,
/// and return `(exit code, stdout, stderr)`. A timeout is 124 and an over-long stream is 125.
pub(crate) async fn run_confined(
    cwd: &Path,
    script: &str,
    timeout: Duration,
    stdin: Option<&str>,
    sandbox: Sandbox,
) -> Result<(i32, String, String)> {
    let wrapped = match sandbox {
        Sandbox::Kernel => kernel_command(cwd, script).context("the kernel sandbox of this host could not be set up")?,
        Sandbox::Absent => Wrapped { command: unconfined(cwd, script), _keep: Vec::new() },
        Sandbox::Host => Wrapped { command: host_unconfined(cwd, script), _keep: Vec::new() },
    };
    run(wrapped, stdin, timeout).await
}

fn host_unconfined(cwd: &Path, script: &str) -> std::process::Command {
    let (shell, flag) = if cfg!(windows) {
        (crate::exe::find("powershell").unwrap_or_else(|| "powershell".into()), "-Command")
    } else {
        (
            crate::exe::find("bash")
                .or_else(|| crate::exe::find("sh"))
                .unwrap_or_else(|| "/bin/sh".into()),
            "-c",
        )
    };
    let mut cmd = crate::exe::command(shell);
    super::shell::strip_secrets(&mut cmd);
    if cfg!(windows) {
        cmd.arg("-NoProfile");
    }
    cmd.args([flag, script]).current_dir(cwd);
    cmd
}

fn unconfined(cwd: &Path, script: &str) -> std::process::Command {
    let (shell, flag) = if cfg!(windows) {
        (crate::exe::find("powershell").unwrap_or_else(|| "powershell".into()), "-Command")
    } else {
        (crate::exe::find("sh").unwrap_or_else(|| "/bin/sh".into()), "-c")
    };
    let mut cmd = crate::exe::confined(shell, &crate::exe::search_path(), cwd);
    if cfg!(windows) {
        cmd.arg("-NoProfile");
    }
    cmd.args([flag, script]).current_dir(cwd);
    cmd
}

async fn run(wrapped: Wrapped, stdin: Option<&str>, timeout: Duration) -> Result<(i32, String, String)> {
    let mut command = tokio::process::Command::from(wrapped.command);
    command
        .kill_on_drop(true)
        .stdin(if stdin.is_some() { Stdio::piped() } else { Stdio::null() })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    command.process_group(0);

    let mut child = command.spawn().context("starting a confined command")?;
    #[cfg(unix)]
    let pid = child.id();
    if let (Some(text), Some(mut pipe)) = (stdin, child.stdin.take()) {
        // A command that ends without reading its input is not an error of ours.
        let _ = pipe.write_all(format!("{text}\n").as_bytes()).await;
    }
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
    #[cfg(unix)]
    if let Some(pid) = pid {
        // SAFETY: this command started in its own process group; what it left in it ends with it.
        unsafe {
            libc::kill(-(pid as i32), libc::SIGKILL);
        }
    }
    drop(wrapped._keep);
    if out.len() > LIMIT as usize || err.len() > LIMIT as usize {
        return Ok((125, String::new(), "command output limit exceeded".into()));
    }
    Ok((code, String::from_utf8_lossy(&out).into_owned(), String::from_utf8_lossy(&err).into_owned()))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    async fn run_in(dir: &Path, script: &str, sandbox: Sandbox) -> (i32, String, String) {
        run_confined(dir, script, Duration::from_secs(20), None, sandbox).await.unwrap()
    }

    /// Nothing the harness holds is in a confined command's environment, whether or not a sandbox
    /// is: it is cleared, and only `PATH`, `HOME` and `LANG` are put back.
    #[tokio::test]
    async fn a_confined_command_gets_only_path_home_and_lang() {
        let dir = tempfile::tempdir().unwrap();
        for sandbox in [Sandbox::Absent, Sandbox::detect()] {
            let (code, out, _) = run_in(dir.path(), "env | sed 's/=.*//' | sort | tr '\\n' ' '", sandbox).await;
            assert_eq!(code, 0, "{sandbox:?}");
            let names: Vec<&str> = out.split_whitespace().filter(|n| !matches!(*n, "PWD" | "SHLVL" | "_" | "OLDPWD")).collect();
            assert_eq!(names.join(" "), "HOME LANG PATH", "{sandbox:?}: {out}");
        }
    }

    /// A host that keeps its programs outside `/usr` (NixOS) is found through its `PATH`: the
    /// directories that exist, are absolute, are not bound already and are not where the sandbox
    /// keeps a command out of, each once.
    #[test]
    fn the_directories_of_the_hosts_path_a_command_may_find_programs_in() {
        let root = tempfile::tempdir().unwrap();
        let dir = |name: &str| {
            let d = root.path().join(name);
            std::fs::create_dir_all(&d).unwrap();
            d
        };
        let (sw, bound, home, opt) = (dir("sw/bin"), dir("usr/bin"), dir("home/z/.cargo/bin"), dir("opt/bin"));
        let path = std::env::join_paths([
            sw.clone(),
            PathBuf::from("bin"),
            bound,
            home,
            root.path().join("gone"),
            sw.clone(),
            opt.clone(),
        ])
        .unwrap();
        let got = host_tool_dirs(&path, &[&root.path().join("usr")], &[root.path().join("home")]);
        assert_eq!(got, [sw, opt]);
    }

    #[tokio::test]
    async fn the_input_reaches_the_command_and_a_command_that_ignores_it_is_no_error() {
        let dir = tempfile::tempdir().unwrap();
        let (code, out, _) = run_confined(dir.path(), "read x; echo got:$x", Duration::from_secs(20), Some("abc"), Sandbox::detect())
            .await
            .unwrap();
        assert_eq!((code, out.trim()), (0, "got:abc"));
        let (code, _, _) = run_confined(dir.path(), "true", Duration::from_secs(20), Some("abc"), Sandbox::detect())
            .await
            .unwrap();
        assert_eq!(code, 0);
    }

    #[tokio::test]
    async fn a_confined_command_times_out() {
        let dir = tempfile::tempdir().unwrap();
        let (code, _, err) = run_confined(dir.path(), "sleep 30", Duration::from_millis(300), None, Sandbox::detect())
            .await
            .unwrap();
        assert_eq!(code, 124);
        assert!(err.contains("timed out"));
    }

    #[test]
    fn only_the_kernel_sandbox_passes_the_requirement() {
        assert!(Sandbox::Kernel.require_kernel().is_ok());
        for s in [Sandbox::Absent, Sandbox::Host] {
            let why = s.require_kernel().unwrap_err().to_string();
            assert!(why.contains("no kernel sandbox"), "{s:?}: {why}");
        }
    }

    #[tokio::test]
    async fn host_sandbox_preserves_host_home_and_strips_secrets() {
        let dir = tempfile::tempdir().unwrap();
        let (code, out, _) = run_in(
            dir.path(),
            "printf '%s|%s' \"$HOME\" \"${HANZO_API_KEY:-}\"",
            Sandbox::Host,
        )
        .await;
        assert_eq!(code, 0);
        let (home, secret) = out.split_once('|').unwrap();
        assert_eq!(secret, "", "secrets must stay stripped in Host sandbox");
        if let Some(expected_home) = crate::root::host_home() {
            assert_eq!(home, expected_home.to_string_lossy(), "Host sandbox preserves host HOME for user toolchains");
        }
    }

    /// Where the host has a kernel sandbox: a command writes in its own directory and nowhere
    /// else, reads nothing of another temporary directory, and cannot open a connection.
    #[tokio::test]
    async fn the_kernel_sandbox_keeps_a_command_to_its_directory_and_off_the_network() {
        if !Sandbox::detect().is_kernel() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let elsewhere = tempfile::tempdir().unwrap();
        std::fs::write(elsewhere.path().join("secret"), "token").unwrap();
        let outside = elsewhere.path().join("written");

        let (code, _, _) = run_in(dir.path(), "echo mine > mine", Sandbox::Kernel).await;
        assert_eq!(code, 0);
        assert!(dir.path().join("mine").is_file());

        let (code, _, _) = run_in(dir.path(), &format!("echo x > {}", outside.display()), Sandbox::Kernel).await;
        assert_ne!(code, 0, "a write outside the directory must be refused");
        assert!(!outside.exists());

        let (code, out, _) = run_in(dir.path(), &format!("cat {}/secret", elsewhere.path().display()), Sandbox::Kernel).await;
        assert!(code != 0 && !out.contains("token"), "another temporary directory must not be readable: {out}");
        // The same command, with no sandbox, reads it: the refusal above is the sandbox's.
        let (code, out, _) = run_in(dir.path(), &format!("cat {}/secret", elsewhere.path().display()), Sandbox::Absent).await;
        assert_eq!((code, out.trim()), (0, "token"));

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let dial = format!(
            "python3 -I -c \"import socket; socket.create_connection(('127.0.0.1', {port}), 3)\""
        );
        let (code, _, _) = run_in(dir.path(), &dial, Sandbox::Absent).await;
        assert_eq!(code, 0, "the control: with no sandbox the connection is made");
        let (code, _, _) = run_in(dir.path(), &dial, Sandbox::Kernel).await;
        assert_ne!(code, 0, "no connection may be made from the kernel sandbox");
    }

    /// The home directory is not in the sandbox: a file there is out of reach.
    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn the_seatbelt_profile_hides_what_it_is_told_to_hide() {
        let dir = tempfile::tempdir().unwrap();
        let home = tempfile::tempdir().unwrap();
        std::fs::create_dir(home.path().join(".hanzo")).unwrap();
        std::fs::write(home.path().join(".hanzo/token"), "secret").unwrap();
        let hidden = [std::fs::canonicalize(home.path()).unwrap()];
        let mut wrapped = macos::wrap_hiding(dir.path(), &format!("cat {}/.hanzo/token", home.path().display()), &hidden).unwrap();
        let out = wrapped.command.output().unwrap();
        assert!(!out.status.success() && !String::from_utf8_lossy(&out.stdout).contains("secret"), "{out:?}");
        let mut wrapped = macos::wrap_hiding(dir.path(), &format!("cat {}/.hanzo/token", home.path().display()), &[]).unwrap();
        let out = wrapped.command.output().unwrap();
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "secret");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn a_command_inside_a_hidden_directory_knows_where_it_is_and_cannot_read_its_neighbours() {
        let parent = tempfile::tempdir().unwrap();
        let cwd = parent.path().join("work");
        std::fs::create_dir(&cwd).unwrap();
        std::fs::write(parent.path().join("neighbour"), "secret").unwrap();
        let hidden = [std::fs::canonicalize(parent.path()).unwrap()];
        let mut wrapped = macos::wrap_hiding(&cwd, "/bin/pwd -P; cat ../neighbour", &hidden).unwrap();
        let out = wrapped.command.output().unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert_eq!(stdout.trim(), std::fs::canonicalize(&cwd).unwrap().to_string_lossy(), "{out:?}");
        assert!(!stdout.contains("secret"));
    }
}
