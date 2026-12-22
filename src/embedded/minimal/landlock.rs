//! Native Linux Landlock filesystem write-confinement (direct kernel syscalls).
//!
//! Zero external binaries (`bwrap`-free), zero user-namespace requirement, and
//! zero extra crate dependencies. Builds and populates the ruleset fd in the
//! parent process before `fork()` so the `pre_exec` hook performs only
//! async-signal-safe `prctl(PR_SET_NO_NEW_PRIVS)` + `landlock_restrict_self`.
//!
//! Only write/mutation rights are placed in `handled_access_fs`, keeping host
//! read/execute paths (`cargo`, `rustc`, `go`, `python3`, `node`, `git`) fast
//! and unrestricted while making every path outside the allow-list read-only
//! in the kernel.

#![cfg(target_os = "linux")]

use std::ffi::CString;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::process::Command;

const SYS_LANDLOCK_CREATE_RULESET: libc::c_long = 444;
const SYS_LANDLOCK_ADD_RULE: libc::c_long = 445;
const SYS_LANDLOCK_RESTRICT_SELF: libc::c_long = 446;

const LANDLOCK_CREATE_RULESET_VERSION: u32 = 1 << 0;
const LANDLOCK_RULE_PATH_BENEATH: u32 = 1;

// ABI v1 mutation rights (no READ_FILE / READ_DIR / EXECUTE so host toolchains work).
const ACCESS_FS_WRITE_FILE: u64 = 1 << 1;
const ACCESS_FS_REMOVE_DIR: u64 = 1 << 4;
const ACCESS_FS_REMOVE_FILE: u64 = 1 << 5;
const ACCESS_FS_MAKE_CHAR: u64 = 1 << 6;
const ACCESS_FS_MAKE_DIR: u64 = 1 << 7;
const ACCESS_FS_MAKE_REG: u64 = 1 << 8;
const ACCESS_FS_MAKE_SOCK: u64 = 1 << 9;
const ACCESS_FS_MAKE_FIFO: u64 = 1 << 10;
const ACCESS_FS_MAKE_BLOCK: u64 = 1 << 11;
const ACCESS_FS_MAKE_SYM: u64 = 1 << 12;
// ABI v2+ / v3+ mutation rights.
const ACCESS_FS_REFER: u64 = 1 << 13;
const ACCESS_FS_TRUNCATE: u64 = 1 << 14;

const WRITE_RIGHTS_V1: u64 = ACCESS_FS_WRITE_FILE
    | ACCESS_FS_REMOVE_DIR
    | ACCESS_FS_REMOVE_FILE
    | ACCESS_FS_MAKE_CHAR
    | ACCESS_FS_MAKE_DIR
    | ACCESS_FS_MAKE_REG
    | ACCESS_FS_MAKE_SOCK
    | ACCESS_FS_MAKE_FIFO
    | ACCESS_FS_MAKE_BLOCK
    | ACCESS_FS_MAKE_SYM;

const FILE_WRITE_RIGHTS_V1: u64 = ACCESS_FS_WRITE_FILE;

#[repr(C)]
struct RulesetAttr {
    handled_access_fs: u64,
}

#[repr(C, packed)]
struct PathBeneathAttr {
    allowed_access: u64,
    parent_fd: i32,
}

/// Returns the host kernel's supported Landlock ABI version, or `None` if unavailable.
pub(crate) fn abi_version() -> Option<u32> {
    // SAFETY: passing (NULL, 0, VERSION) queries kernel ABI without allocating state.
    let rc = unsafe {
        libc::syscall(
            SYS_LANDLOCK_CREATE_RULESET,
            std::ptr::null::<RulesetAttr>(),
            0usize,
            LANDLOCK_CREATE_RULESET_VERSION,
        )
    };
    if rc >= 1 {
        Some(rc as u32)
    } else {
        None
    }
}

/// Whether kernel Landlock write-confinement is supported on this Linux host.
pub(crate) fn supported() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| abi_version().is_some())
}

fn handled_write_rights(abi: u32) -> (u64, u64) {
    let mut dir = WRITE_RIGHTS_V1;
    let mut file = FILE_WRITE_RIGHTS_V1;
    if abi >= 2 {
        dir |= ACCESS_FS_REFER;
    }
    if abi >= 3 {
        dir |= ACCESS_FS_TRUNCATE;
        file |= ACCESS_FS_TRUNCATE;
    }
    (dir, file)
}

fn create_ruleset(rw_paths: &[PathBuf]) -> io::Result<OwnedFd> {
    let abi = abi_version().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::Unsupported,
            "Linux Landlock LSM is not supported on this kernel",
        )
    })?;
    let (dir_rights, file_rights) = handled_write_rights(abi);
    let attr = RulesetAttr {
        handled_access_fs: dir_rights,
    };
    // SAFETY: `attr` is initialized and valid for the duration of the syscall.
    let raw_fd = unsafe {
        libc::syscall(
            SYS_LANDLOCK_CREATE_RULESET,
            &attr as *const RulesetAttr,
            std::mem::size_of::<RulesetAttr>(),
            0u32,
        )
    };
    if raw_fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: kernel returned a freshly allocated owned fd.
    let ruleset = unsafe { OwnedFd::from_raw_fd(raw_fd as i32) };

    // Always allow writes to standard sink/tty device nodes and PTYs so shell redirection works.
    let mut all_paths: Vec<PathBuf> = rw_paths.to_vec();
    for dev in [
        "/dev/null",
        "/dev/zero",
        "/dev/full",
        "/dev/tty",
        "/dev/pts",
    ] {
        let p = PathBuf::from(dev);
        if p.exists() {
            all_paths.push(p);
        }
    }

    let mut seen = std::collections::HashSet::new();
    for path in all_paths {
        let Ok(meta) = std::fs::metadata(&path) else {
            continue;
        };
        let canon = std::fs::canonicalize(&path).unwrap_or(path);
        if !seen.insert(canon.clone()) {
            continue;
        }
        let Ok(cpath) = CString::new(canon.as_os_str().as_bytes()) else {
            continue;
        };
        // SAFETY: `cpath` is NUL-terminated; O_PATH | O_CLOEXEC opens without data access.
        let fd = unsafe { libc::open(cpath.as_ptr(), libc::O_PATH | libc::O_CLOEXEC) };
        if fd < 0 {
            continue;
        }
        // SAFETY: newly returned valid fd.
        let parent_fd = unsafe { OwnedFd::from_raw_fd(fd) };
        let allowed_access = if meta.is_dir() {
            dir_rights
        } else {
            file_rights
        };
        let rule = PathBeneathAttr {
            allowed_access,
            parent_fd: parent_fd.as_raw_fd(),
        };
        // SAFETY: `ruleset` and `parent_fd` are valid open fds; `rule` matches kernel ABI.
        let rc = unsafe {
            libc::syscall(
                SYS_LANDLOCK_ADD_RULE,
                ruleset.as_raw_fd(),
                LANDLOCK_RULE_PATH_BENEATH,
                &rule as *const PathBeneathAttr,
                0u32,
            )
        };
        if rc < 0 {
            let err = io::Error::last_os_error();
            // Skip unsupported pseudo-filesystems silently, surface real errors.
            if err.raw_os_error() != Some(libc::EINVAL) && err.raw_os_error() != Some(libc::EBADFD)
            {
                return Err(err);
            }
        }
    }
    Ok(ruleset)
}

/// Attach a kernel-enforced Landlock write allow-list to `command`.
///
/// The ruleset is fully constructed in the parent process before `fork()`. The
/// `pre_exec` hook only calls `prctl(PR_SET_NO_NEW_PRIVS, 1)` and
/// `landlock_restrict_self(fd, 0)` (both async-signal-safe). `OwnedFd` is held
/// in an `Arc` moved into the closure so it stays open until `Command` drops.
pub(crate) fn apply_rw_allowlist(command: &mut Command, rw_paths: &[PathBuf]) -> io::Result<()> {
    let ruleset = Arc::new(create_ruleset(rw_paths)?);
    let raw_fd = ruleset.as_raw_fd();
    // SAFETY: closure invokes only async-signal-safe syscalls (`prctl`, `syscall`).
    // `ruleset` keeps `raw_fd` alive in the parent across `fork()`, and `O_CLOEXEC`
    // closes it automatically on `exec`.
    unsafe {
        command.as_std_mut().pre_exec(move || {
            let _keep = &ruleset;
            if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
                return Err(io::Error::last_os_error());
            }
            if libc::syscall(SYS_LANDLOCK_RESTRICT_SELF, raw_fd, 0u32) != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }
    Ok(())
}

/// Expand `root` into sibling paths that exclude `readonly` (and its subtree).
///
/// Landlock rules are purely additive (allow-list only), so denying writes to a
/// directory that lies inside an allowed root (e.g. `/tmp/ws` inside `/tmp`)
/// means allowing every sibling entry along the descent from `root` to `readonly`.
pub(crate) fn carve_readonly(roots: &[PathBuf], readonly: &Path) -> Vec<PathBuf> {
    let ro = std::fs::canonicalize(readonly).unwrap_or_else(|_| readonly.to_path_buf());
    let mut out = Vec::new();
    for root in roots {
        let root_c = std::fs::canonicalize(root).unwrap_or_else(|_| root.clone());
        if !root_c.exists() || ro == root_c {
            continue;
        }
        if !ro.starts_with(&root_c) {
            out.push(root_c);
            continue;
        }
        let Ok(rel) = ro.strip_prefix(&root_c) else {
            continue;
        };
        let mut cursor = root_c;
        for comp in rel.components() {
            let target = comp.as_os_str();
            if let Ok(entries) = std::fs::read_dir(&cursor) {
                for entry in entries.flatten() {
                    if entry.file_name() != target {
                        out.push(entry.path());
                    }
                }
            }
            cursor.push(target);
        }
    }
    out
}
