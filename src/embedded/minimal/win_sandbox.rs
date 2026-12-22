//! Native Windows kernel isolation using AppContainer + Job Objects.
//!
//! Zero Docker, zero WSL, zero Hyper-V requirement, and zero external binaries:
//! - AppContainer with `CapabilityCount = 0` denies all network sockets (including
//!   loopback) and denies filesystem writes everywhere outside explicitly granted
//!   DACL paths.
//! - `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` + `TerminateJobObject` guarantees no
//!   descendant child process survives timeout or exit.
//! - Grants are reverted (original DACL restored) and the temporary AppContainer
//!   profile is deleted on drop.

#![cfg(target_os = "windows")]

use anyhow::{bail, Context, Result};
use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::{
    CloseHandle, GetLastError, LocalFree, ERROR_ALREADY_EXISTS, HANDLE, HANDLE_FLAG_INHERIT,
    INVALID_HANDLE_VALUE, NO_ERROR, WAIT_OBJECT_0, WAIT_TIMEOUT,
};
use windows_sys::Win32::Security::Authorization::{
    GetNamedSecurityInfoW, SetEntriesInAclW, SetNamedSecurityInfoW, EXPLICIT_ACCESS_W,
    NO_MULTIPLE_TRUSTEE, SET_ACCESS, SE_FILE_OBJECT, TRUSTEE_IS_SID, TRUSTEE_IS_UNKNOWN, TRUSTEE_W,
};
use windows_sys::Win32::Security::Isolation::{
    CreateAppContainerProfile, DeleteAppContainerProfile, DeriveAppContainerSidFromAppContainerName,
};
use windows_sys::Win32::Security::{
    FreeSid, ACL, DACL_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR, PSID, SECURITY_ATTRIBUTES,
    SECURITY_CAPABILITIES, SUB_CONTAINERS_AND_OBJECTS_INHERIT,
};
use windows_sys::Win32::Storage::FileSystem::{ReadFile, WriteFile, FILE_ALL_ACCESS};
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
    SetInformationJobObject, TerminateJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
};
use windows_sys::Win32::System::Pipes::CreatePipe;
use windows_sys::Win32::System::Threading::{
    CreateProcessW, DeleteProcThreadAttributeList, GetExitCodeProcess,
    InitializeProcThreadAttributeList, UpdateProcThreadAttribute, WaitForSingleObject,
    CREATE_NO_WINDOW, CREATE_UNICODE_ENVIRONMENT, EXTENDED_STARTUPINFO_PRESENT,
    LPPROC_THREAD_ATTRIBUTE_LIST, PROCESS_INFORMATION, PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES,
    STARTF_USESTDHANDLES, STARTUPINFOEXW,
};

fn to_wide_null(s: &str) -> Vec<u16> {
    OsStr::new(s).encode_wide().chain(Some(0)).collect()
}

fn path_to_wide_null(p: &Path) -> Vec<u16> {
    p.as_os_str().encode_wide().chain(Some(0)).collect()
}

fn quote_win_arg(arg: &str) -> String {
    if !arg.is_empty() && !arg.contains([' ', '\t', '"']) {
        return arg.to_string();
    }
    let mut out = String::from("\"");
    let mut backslashes = 0usize;
    for ch in arg.chars() {
        match ch {
            '\\' => backslashes += 1,
            '"' => {
                out.extend(std::iter::repeat_n('\\', backslashes * 2 + 1));
                out.push('"');
                backslashes = 0;
            }
            c => {
                out.extend(std::iter::repeat_n('\\', backslashes));
                backslashes = 0;
                out.push(c);
            }
        }
    }
    out.extend(std::iter::repeat_n('\\', backslashes * 2));
    out.push('"');
    out
}

fn build_env_block(vars: &BTreeMap<String, String>) -> Vec<u16> {
    let mut block = Vec::new();
    for (k, v) in vars {
        let entry = format!("{k}={v}");
        block.extend(OsStr::new(&entry).encode_wide());
        block.push(0);
    }
    block.push(0);
    block
}

struct OwnedHandle(HANDLE);
impl Drop for OwnedHandle {
    fn drop(&mut self) {
        if !self.0.is_null() && self.0 != INVALID_HANDLE_VALUE {
            // SAFETY: owned valid Win32 handle.
            unsafe { CloseHandle(self.0) };
        }
    }
}

struct AppContainerProfile {
    name_w: Vec<u16>,
    sid: PSID,
}

impl AppContainerProfile {
    fn create_ephemeral(prefix: &str) -> Result<Self> {
        let nonce: u64 = rand::random();
        let name = format!("HanzoGen.{prefix}.{}.{nonce:016x}", std::process::id());
        let name_w = to_wide_null(&name);
        let disp_w = to_wide_null("Hanzo Gen Sandbox");
        let desc_w = to_wide_null("Zero-network ephemeral AppContainer for confined execution");
        let mut sid: PSID = std::ptr::null_mut();
        // SAFETY: valid NUL-terminated UTF-16 strings; CapabilityCount=0 blocks all network.
        let hr = unsafe {
            CreateAppContainerProfile(
                name_w.as_ptr(),
                disp_w.as_ptr(),
                desc_w.as_ptr(),
                std::ptr::null(),
                0,
                &mut sid,
            )
        };
        if hr < 0 {
            let already = hr == ((0x8007_0000u32 | ERROR_ALREADY_EXISTS) as i32);
            if already {
                // SAFETY: derive SID for the existing profile name.
                let dhr =
                    unsafe { DeriveAppContainerSidFromAppContainerName(name_w.as_ptr(), &mut sid) };
                if dhr < 0 || sid.is_null() {
                    bail!("DeriveAppContainerSidFromAppContainerName failed: 0x{dhr:08x}");
                }
            } else {
                bail!("CreateAppContainerProfile failed: 0x{hr:08x}");
            }
        }
        Ok(Self { name_w, sid })
    }
}

impl Drop for AppContainerProfile {
    fn drop(&mut self) {
        if !self.sid.is_null() {
            // SAFETY: SID allocated by CreateAppContainerProfile / DeriveAppContainerSid*.
            unsafe { FreeSid(self.sid) };
        }
        // SAFETY: best-effort cleanup of ephemeral profile.
        unsafe { DeleteAppContainerProfile(self.name_w.as_ptr()) };
    }
}

struct AclGuard {
    path_w: Vec<u16>,
    old_sd: PSECURITY_DESCRIPTOR,
    old_dacl: *mut ACL,
}

impl AclGuard {
    fn grant_rw(path: &Path, sid: PSID) -> Result<Self> {
        let path_w = path_to_wide_null(path);
        let mut old_dacl: *mut ACL = std::ptr::null_mut();
        let mut old_sd: PSECURITY_DESCRIPTOR = std::ptr::null_mut();
        // SAFETY: querying existing DACL of an existing directory.
        let rc = unsafe {
            GetNamedSecurityInfoW(
                path_w.as_ptr(),
                SE_FILE_OBJECT,
                DACL_SECURITY_INFORMATION,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut old_dacl,
                std::ptr::null_mut(),
                &mut old_sd,
            )
        };
        if rc != NO_ERROR {
            bail!(
                "GetNamedSecurityInfoW({}) failed: win32={rc}",
                path.display()
            );
        }

        let ea = EXPLICIT_ACCESS_W {
            grfAccessPermissions: FILE_ALL_ACCESS,
            grfAccessMode: SET_ACCESS,
            grfInheritance: SUB_CONTAINERS_AND_OBJECTS_INHERIT,
            Trustee: TRUSTEE_W {
                pMultipleTrustee: std::ptr::null_mut(),
                MultipleTrusteeOperation: NO_MULTIPLE_TRUSTEE,
                TrusteeForm: TRUSTEE_IS_SID,
                TrusteeType: TRUSTEE_IS_UNKNOWN,
                ptstrName: sid.cast(),
            },
        };
        let mut new_dacl: *mut ACL = std::ptr::null_mut();
        // SAFETY: `ea` and `old_dacl` are valid for this call.
        let arc = unsafe { SetEntriesInAclW(1, &ea, old_dacl, &mut new_dacl) };
        if arc != NO_ERROR {
            unsafe { LocalFree(old_sd.cast()) };
            bail!("SetEntriesInAclW({}) failed: win32={arc}", path.display());
        }
        // SAFETY: applying merged DACL to `path`.
        let src = unsafe {
            SetNamedSecurityInfoW(
                path_w.as_ptr(),
                SE_FILE_OBJECT,
                DACL_SECURITY_INFORMATION,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                new_dacl,
                std::ptr::null(),
            )
        };
        unsafe { LocalFree(new_dacl.cast()) };
        if src != NO_ERROR {
            unsafe { LocalFree(old_sd.cast()) };
            bail!(
                "SetNamedSecurityInfoW({}) failed: win32={src}",
                path.display()
            );
        }
        Ok(Self {
            path_w,
            old_sd,
            old_dacl,
        })
    }
}

impl Drop for AclGuard {
    fn drop(&mut self) {
        if !self.old_sd.is_null() {
            // SAFETY: restore the original DACL before freeing the descriptor.
            unsafe {
                SetNamedSecurityInfoW(
                    self.path_w.as_ptr(),
                    SE_FILE_OBJECT,
                    DACL_SECURITY_INFORMATION,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    self.old_dacl,
                    std::ptr::null(),
                );
                LocalFree(self.old_sd.cast());
            }
        }
    }
}

fn create_kill_on_close_job() -> Result<OwnedHandle> {
    // SAFETY: creates anonymous Job Object with KILL_ON_JOB_CLOSE.
    let job = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
    if job.is_null() {
        bail!("CreateJobObjectW failed: win32={}", unsafe {
            GetLastError()
        });
    }
    let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    let ok = unsafe {
        SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            (&info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        )
    };
    if ok == 0 {
        unsafe { CloseHandle(job) };
        bail!("SetInformationJobObject failed: win32={}", unsafe {
            GetLastError()
        });
    }
    Ok(OwnedHandle(job))
}

fn make_pipe() -> Result<(OwnedHandle, OwnedHandle)> {
    let sa = SECURITY_ATTRIBUTES {
        nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
        lpSecurityDescriptor: std::ptr::null_mut(),
        bInheritHandle: 1,
    };
    let mut read_h: HANDLE = std::ptr::null_mut();
    let mut write_h: HANDLE = std::ptr::null_mut();
    if unsafe { CreatePipe(&mut read_h, &mut write_h, &sa, 0) } == 0 {
        bail!("CreatePipe failed: win32={}", unsafe { GetLastError() });
    }
    Ok((OwnedHandle(read_h), OwnedHandle(write_h)))
}

fn drain_pipe(handle_raw: usize, limit: usize) -> (Vec<u8>, bool) {
    let handle = handle_raw as HANDLE;
    let mut out = Vec::new();
    let mut buf = [0u8; 8192];
    let mut overflow = false;
    loop {
        let mut read_n = 0u32;
        let ok = unsafe {
            ReadFile(
                handle,
                buf.as_mut_ptr(),
                buf.len() as u32,
                &mut read_n,
                std::ptr::null_mut(),
            )
        };
        if ok == 0 || read_n == 0 {
            break;
        }
        let chunk = &buf[..read_n as usize];
        if out.len() + chunk.len() > limit {
            overflow = true;
            break;
        }
        out.extend_from_slice(chunk);
    }
    unsafe { CloseHandle(handle) };
    (out, overflow)
}

/// Whether native Windows AppContainer + Job Object isolation works on this host.
pub(crate) fn supported() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| AppContainerProfile::create_ephemeral("probe").is_ok())
}

/// Run a command inside an ephemeral zero-network Windows AppContainer bound to a
/// `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` Job Object with DACL write access only to `rw_dirs`.
pub(crate) async fn run_in_appcontainer(
    cwd: PathBuf,
    rw_dirs: Vec<PathBuf>,
    env: BTreeMap<String, String>,
    script: String,
    timeout: Duration,
    stdin: Option<String>,
    limit_bytes: usize,
) -> Result<(i32, String, String)> {
    tokio::task::spawn_blocking(move || {
        run_blocking(cwd, rw_dirs, env, script, timeout, stdin, limit_bytes)
    })
    .await
    .context("joining Windows AppContainer task")?
}

fn run_blocking(
    cwd: PathBuf,
    rw_dirs: Vec<PathBuf>,
    env: BTreeMap<String, String>,
    script: String,
    timeout: Duration,
    stdin: Option<String>,
    limit_bytes: usize,
) -> Result<(i32, String, String)> {
    let profile = AppContainerProfile::create_ephemeral("run")?;
    let mut guards = Vec::with_capacity(rw_dirs.len());
    for dir in &rw_dirs {
        if dir.exists() {
            guards.push(AclGuard::grant_rw(dir, profile.sid)?);
        }
    }
    let job = create_kill_on_close_job()?;

    let (stdin_r, stdin_w) = make_pipe()?;
    let (stdout_r, stdout_w) = make_pipe()?;
    let (stderr_r, stderr_w) = make_pipe()?;
    unsafe {
        windows_sys::Win32::Foundation::SetHandleInformation(stdin_w.0, HANDLE_FLAG_INHERIT, 0);
        windows_sys::Win32::Foundation::SetHandleInformation(stdout_r.0, HANDLE_FLAG_INHERIT, 0);
        windows_sys::Win32::Foundation::SetHandleInformation(stderr_r.0, HANDLE_FLAG_INHERIT, 0);
    }

    let mut sec_caps = SECURITY_CAPABILITIES {
        AppContainerSid: profile.sid,
        Capabilities: std::ptr::null_mut(),
        CapabilityCount: 0,
        Reserved: 0,
    };

    let mut attr_size = 0usize;
    unsafe {
        InitializeProcThreadAttributeList(std::ptr::null_mut(), 1, 0, &mut attr_size);
    }
    let mut attr_buf = vec![0u8; attr_size.max(64)];
    let attr_list = attr_buf.as_mut_ptr() as LPPROC_THREAD_ATTRIBUTE_LIST;
    if unsafe { InitializeProcThreadAttributeList(attr_list, 1, 0, &mut attr_size) } == 0 {
        bail!(
            "InitializeProcThreadAttributeList failed: win32={}",
            unsafe { GetLastError() }
        );
    }
    struct AttrGuard(LPPROC_THREAD_ATTRIBUTE_LIST);
    impl Drop for AttrGuard {
        fn drop(&mut self) {
            unsafe { DeleteProcThreadAttributeList(self.0) };
        }
    }
    let _attr_guard = AttrGuard(attr_list);

    if unsafe {
        UpdateProcThreadAttribute(
            attr_list,
            0,
            PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES as usize,
            (&mut sec_caps as *mut SECURITY_CAPABILITIES).cast(),
            std::mem::size_of::<SECURITY_CAPABILITIES>(),
            std::ptr::null_mut(),
            std::ptr::null(),
        )
    } == 0
    {
        bail!("UpdateProcThreadAttribute failed: win32={}", unsafe {
            GetLastError()
        });
    }

    let mut si: STARTUPINFOEXW = unsafe { std::mem::zeroed() };
    si.StartupInfo.cb = std::mem::size_of::<STARTUPINFOEXW>() as u32;
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput = stdin_r.0;
    si.StartupInfo.hStdOutput = stdout_w.0;
    si.StartupInfo.hStdError = stderr_w.0;
    si.lpAttributeList = attr_list;

    let ps = crate::exe::find("powershell")
        .or_else(|| crate::exe::find("pwsh"))
        .unwrap_or_else(|| PathBuf::from("powershell.exe"));
    let cmd_str = format!(
        "{} -NoProfile -NonInteractive -Command {}",
        quote_win_arg(&ps.to_string_lossy()),
        quote_win_arg(&script),
    );
    let mut cmd_w = to_wide_null(&cmd_str);
    let cwd_w = path_to_wide_null(&cwd);
    let env_block = build_env_block(&env);
    let mut pi: PROCESS_INFORMATION = unsafe { std::mem::zeroed() };

    let ok = unsafe {
        CreateProcessW(
            std::ptr::null(),
            cmd_w.as_mut_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            1,
            EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT | CREATE_NO_WINDOW,
            env_block.as_ptr().cast(),
            cwd_w.as_ptr(),
            &si.StartupInfo,
            &mut pi,
        )
    };
    if ok == 0 {
        bail!("CreateProcessW(AppContainer) failed: win32={}", unsafe {
            GetLastError()
        });
    }
    let proc_h = OwnedHandle(pi.hProcess);
    let _thread_h = OwnedHandle(pi.hThread);
    // Attach immediately to kill-on-close job object so timeouts/drops reap descendants.
    if unsafe { AssignProcessToJobObject(job.0, proc_h.0) } == 0 {
        unsafe { TerminateJobObject(job.0, 1) };
        bail!("AssignProcessToJobObject failed: win32={}", unsafe {
            GetLastError()
        });
    }

    // Drop child ends of pipes so readers observe EOF when the process exits.
    drop(stdin_r);
    drop(stdout_w);
    drop(stderr_w);

    if let Some(text) = stdin {
        let data = format!("{text}\n").into_bytes();
        let mut offset = 0usize;
        while offset < data.len() {
            let mut written = 0u32;
            let chunk = &data[offset..];
            let wok = unsafe {
                WriteFile(
                    stdin_w.0,
                    chunk.as_ptr(),
                    chunk.len() as u32,
                    &mut written,
                    std::ptr::null_mut(),
                )
            };
            if wok == 0 || written == 0 {
                break;
            }
            offset += written as usize;
        }
    }
    drop(stdin_w);

    let out_raw = stdout_r.0 as usize;
    let err_raw = stderr_r.0 as usize;
    std::mem::forget(stdout_r);
    std::mem::forget(stderr_r);
    let out_t = std::thread::spawn(move || drain_pipe(out_raw, limit_bytes));
    let err_t = std::thread::spawn(move || drain_pipe(err_raw, limit_bytes));

    let deadline = Instant::now() + timeout;
    let wait_ms = deadline
        .saturating_duration_since(Instant::now())
        .as_millis()
        .min(u32::MAX as u128) as u32;
    let w = unsafe { WaitForSingleObject(proc_h.0, wait_ms) };
    let timed_out = w == WAIT_TIMEOUT;
    if timed_out || w != WAIT_OBJECT_0 {
        unsafe { TerminateJobObject(job.0, 124) };
    } else {
        // Ensure any detached grandchildren in the job are terminated before restoring ACLs.
        unsafe { TerminateJobObject(job.0, 0) };
    }
    let _ = unsafe { WaitForSingleObject(proc_h.0, 5_000) };

    let mut exit_code = 0u32;
    unsafe { GetExitCodeProcess(proc_h.0, &mut exit_code) };
    let (out_bytes, out_overflow) = out_t.join().unwrap_or_default();
    let (err_bytes, err_overflow) = err_t.join().unwrap_or_default();
    drop(guards);

    if timed_out {
        return Ok((124, String::new(), "command timed out".into()));
    }
    if out_overflow || err_overflow {
        return Ok((125, String::new(), "command output limit exceeded".into()));
    }
    Ok((
        exit_code as i32,
        String::from_utf8_lossy(&out_bytes).into_owned(),
        String::from_utf8_lossy(&err_bytes).into_owned(),
    ))
}
