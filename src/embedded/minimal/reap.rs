//! Nothing a command of the model's started outlives it.
//!
//! A process of the model's that is still running when its workspace is graded is code of the
//! model's next to the grader. Every shell command of the model runs with `GEN_COMMAND_OF=<workspace>`
//! in its environment, which what it starts inherits. At the end of each command, and again before
//! the workspace is graded, each process that still carries it is killed and the process table is
//! read again; a process that cannot be stopped means the model was not measured.
//!
//! On Linux the command also runs in a pid namespace of its own, which ends with it
//! (`shell::guard_workspace_write`): after such a command nothing is read, because nothing can be
//! left, and the read before grading is the check that it was. Elsewhere the table is read after
//! every command, and only for processes younger than the command. macOS has no pid namespaces and
//! shows the environment only of what is not Apple's own, so there a process is also taken for the
//! model's when its working directory is in the workspace; one that cleared its environment and left
//! the directory is not found, and only the grader's refusal to be attached to (`graders/common.py`)
//! stands between it and the grader.

use std::path::Path;
use std::time::Duration;

/// The environment variable that names the workspace a command ran for.
pub(crate) const VAR: &str = "GEN_COMMAND_OF";

/// How many times the table is read, and killed from, before a process is called unstoppable.
const ROUNDS: usize = 50;

/// Whole seconds since the epoch: the clock a command's start is told by, and a process's start is read against.
pub(crate) fn now_secs() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// The tag of the commands run for `workspace`.
pub(crate) fn tag(workspace: &Path) -> String {
    std::fs::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf()).to_string_lossy().into_owned()
}

/// The processes, other than this one, whose environment carries `tag`. `since` is what macOS
/// narrows the table by; /proc is read whole.
#[cfg(target_os = "linux")]
pub(crate) fn carriers(tag: &str, _since: u64) -> Vec<u32> {
    let wanted = format!("{VAR}={tag}").into_bytes();
    let me = std::process::id();
    let Ok(procs) = std::fs::read_dir("/proc") else {
        return Vec::new();
    };
    procs
        .flatten()
        .filter_map(|e| e.file_name().to_str()?.parse::<u32>().ok())
        .filter(|pid| *pid != me)
        .filter(|pid| {
            std::fs::read(format!("/proc/{pid}/environ")).is_ok_and(|env| env.split(|b| *b == 0).any(|entry| entry == wanted))
        })
        .collect()
}

/// The processes, other than this one, whose environment carries `tag` (`KERN_PROCARGS2` of each).
/// Only a process that started at or after `since` (epoch seconds; 0 is all of them) is read: what a
/// command starts is younger than the command, and reading every process of the machine for one
/// command is most of what a step costs.
#[cfg(target_os = "macos")]
pub(crate) fn carriers(tag: &str, since: u64) -> Vec<u32> {
    let wanted = format!("{VAR}={tag}").into_bytes();
    let me = std::process::id();
    // SAFETY: a null buffer asks libproc how many processes there are.
    let count = unsafe { libc::proc_listallpids(std::ptr::null_mut(), 0) };
    let mut pids = vec![0 as libc::c_int; usize::try_from(count).unwrap_or(0) + 256];
    // SAFETY: `pids` holds exactly the bytes named.
    let got = unsafe { libc::proc_listallpids(pids.as_mut_ptr().cast(), (pids.len() * std::mem::size_of::<libc::c_int>()) as libc::c_int) };
    pids.truncate(usize::try_from(got).unwrap_or(0));
    let workspace = Path::new(tag);
    pids.into_iter()
        .filter(|pid| *pid > 0 && *pid as u32 != me)
        .filter(|pid| since == 0 || started(*pid).is_none_or(|at| at >= since))
        .filter(|pid| {
            // Its environment, which the kernel shows only for what is not Apple's own, or the
            // directory it is in, which it shows for everything.
            environment(*pid).is_some_and(|env| env.contains(&wanted))
                || directory(*pid).is_some_and(|dir| dir.starts_with(workspace))
        })
        .map(|pid| pid as u32)
        .collect()
}

/// When `pid` started, in epoch seconds.
#[cfg(target_os = "macos")]
fn started(pid: libc::c_int) -> Option<u64> {
    // SAFETY: a plain-data struct the kernel fills in, of the size named.
    let mut info: libc::proc_bsdinfo = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of::<libc::proc_bsdinfo>() as libc::c_int;
    // SAFETY: `info` is `size` bytes long.
    let got = unsafe { libc::proc_pidinfo(pid, libc::PROC_PIDTBSDINFO, 0, (&mut info as *mut libc::proc_bsdinfo).cast(), size) };
    (got == size).then_some(info.pbi_start_tvsec)
}

/// The working directory of `pid`.
#[cfg(target_os = "macos")]
fn directory(pid: libc::c_int) -> Option<std::path::PathBuf> {
    use std::os::unix::ffi::OsStrExt;
    // SAFETY: a plain-data struct the kernel fills in, of the size named.
    let mut info: libc::proc_vnodepathinfo = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of::<libc::proc_vnodepathinfo>() as libc::c_int;
    // SAFETY: `info` is `size` bytes long.
    let got = unsafe { libc::proc_pidinfo(pid, libc::PROC_PIDVNODEPATHINFO, 0, (&mut info as *mut libc::proc_vnodepathinfo).cast(), size) };
    if got != size {
        return None;
    }
    let path: Vec<u8> = info.pvi_cdir.vip_path.iter().flatten().map(|c| *c as u8).take_while(|c| *c != 0).collect();
    (!path.is_empty()).then(|| std::path::PathBuf::from(std::ffi::OsStr::from_bytes(&path)))
}

/// The environment `pid` was started with, as the kernel keeps it after its arguments.
#[cfg(target_os = "macos")]
fn environment(pid: libc::c_int) -> Option<Vec<Vec<u8>>> {
    let mut mib = [libc::CTL_KERN, libc::KERN_PROCARGS2, pid];
    let mut size = 0usize;
    // SAFETY: the first call only asks how large the answer is.
    if unsafe { libc::sysctl(mib.as_mut_ptr(), 3, std::ptr::null_mut(), &mut size, std::ptr::null_mut(), 0) } != 0 || size < 4 {
        return None;
    }
    let mut buf = vec![0u8; size];
    // SAFETY: `buf` is `size` bytes long.
    if unsafe { libc::sysctl(mib.as_mut_ptr(), 3, buf.as_mut_ptr().cast(), &mut size, std::ptr::null_mut(), 0) } != 0 {
        return None;
    }
    buf.truncate(size);
    let argc = i32::from_ne_bytes(buf[..4].try_into().ok()?).max(0) as usize;
    // The path it was run from, the NULs that pad it, `argc` arguments, then the environment.
    let mut parts = buf[4..].split(|b| *b == 0);
    parts.next()?;
    let mut rest = parts.skip_while(|p| p.is_empty()).skip(argc);
    let mut env = Vec::new();
    for entry in rest.by_ref() {
        if entry.is_empty() {
            break;
        }
        env.push(entry.to_vec());
    }
    Some(env)
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub(crate) fn carriers(_tag: &str, _since: u64) -> Vec<u32> {
    Vec::new()
}

/// Kill every process that carries `tag` and read the table until none does. How many are left
/// when the rounds run out: zero is a workspace nothing of the model's is running in.
#[cfg(unix)]
pub(crate) async fn sweep(tag: &str, since: u64) -> usize {
    let tag = tag.to_string();
    tokio::task::spawn_blocking(move || {
        for _ in 0..ROUNDS {
            let left = carriers(&tag, since);
            if left.is_empty() {
                return 0;
            }
            for pid in left {
                // SAFETY: SIGKILL to a process that carried the tag a moment ago; if it ended and its
                // number was reused the signal fails or ends a stranger of this user, which a pid table cannot rule out.
                unsafe {
                    libc::kill(pid as libc::pid_t, libc::SIGKILL);
                }
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        carriers(&tag, since).len()
    })
    .await
    .unwrap_or(usize::MAX)
}

#[cfg(not(unix))]
pub(crate) async fn sweep(_tag: &str, _since: u64) -> usize {
    0
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    /// Start `argv` in a session of its own, from `ws`, as a model's `setsid` does, with `tag` in its
    /// environment or with an environment of nothing, and let the starter end.
    fn leave_one_behind(ws: &Path, tag: Option<&str>, argv: &[&str]) {
        let python = crate::exe::find("python3").expect("python3");
        let script = "import subprocess, sys; subprocess.Popen(sys.argv[2:], env=None if sys.argv[1] == 'keep' else {}, start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)";
        let mut cmd = crate::exe::command(python);
        cmd.args(["-c", script, if tag.is_some() { "keep" } else { "clear" }]).args(argv).current_dir(ws);
        if let Some(tag) = tag {
            cmd.env(VAR, tag);
        }
        assert!(cmd.status().unwrap().success());
    }

    #[tokio::test]
    async fn a_process_in_a_session_of_its_own_is_found_and_stopped() {
        let ws = tempfile::tempdir().unwrap();
        let tag = tag(ws.path());
        assert!(carriers(&tag, 0).is_empty());
        // One that carries the tag and has left the directory (a program that is not the system's own).
        let away = "import os, time; os.chdir('/'); time.sleep(300)";
        let python = crate::exe::find("python3").unwrap();
        leave_one_behind(ws.path(), Some(&tag), &[python.to_str().unwrap(), "-c", away]);
        let found = carriers(&tag, 0);
        assert_eq!(found.len(), 1, "found by what it inherited, not by its group or its directory");
        assert!(carriers(&format!("{tag}x"), 0).is_empty(), "another workspace's tag is not this one's");
        assert_eq!(sweep(&tag, 0).await, 0);
        assert!(carriers(&tag, 0).is_empty());
    }

    /// Where the environment of a process is not shown, the directory it was left in is.
    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn a_process_with_no_environment_is_found_by_its_directory() {
        let ws = tempfile::tempdir().unwrap();
        let tag = tag(ws.path());
        leave_one_behind(ws.path(), None, &["/bin/sleep", "300"]);
        assert_eq!(carriers(&tag, 0).len(), 1);
        assert_eq!(sweep(&tag, 0).await, 0);
    }
}
