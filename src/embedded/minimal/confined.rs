//! Running untrusted task setup, agent shell turns, and graders inside a native
//! `hanzo-vm` microVM (`vm-core` — zero `bwrap`, zero `sandbox-exec`, zero Docker).
//!
//! Every `Sandbox::Kernel` execution boots a disposable hardware-isolated guest
//! kernel (KVM on Linux arm64, cloud-hypervisor on Linux x86_64, Apple
//! Virtualization.framework on macOS) with:
//! - Zero network device attached (guest loopback `lo` only).
//! - Zero host directory mounts (files enter and exit strictly over token-gated vsock).
//! - Native writable `/app` workspace and isolated `/tmp`, discarded on drop.
//! - Extend-only SHA-384 launch measurement (`vm-measure`) over kernel, cmdline,
//!   and rootfs for Science Ledger provenance.
//!
//! Where the host lacks virtualization support or `~/.hanzo/vm` assets
//! ([`Sandbox::Absent`]), commands run with a cleared environment only, and
//! [`Sandbox::require_kernel`] refuses measured/trainable runs fail-closed.

use anyhow::{bail, Context, Result};
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// Most bytes read from either stream before the command is called over-long.
const LIMIT: u64 = 1 << 20;

/// Workspace transfer bounds matching `eval/workspace.rs`.
const MAX_COPY_BYTES: u64 = 256 << 20;
const MAX_COPY_ENTRIES: usize = 100_000;

/// What a command is run in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Sandbox {
    /// Native `hanzo-vm` hardware-isolated microVM (zero network, zero host mounts).
    Kernel,
    /// Nothing but a cleared environment.
    Absent,
    /// Full host toolchain environment (`--no-sandbox`) with API/engine secrets stripped.
    /// `is_kernel()` is false, so receipts record `confined: false`, `trainable: false`,
    /// and sealed `--engine-url` runs refuse it.
    Host,
}

impl Sandbox {
    /// What this host has: native `hanzo-vm` microVM when virtualization and guest
    /// assets are ready, else nothing.
    pub(crate) fn detect() -> Self {
        #[cfg(any(
            target_os = "macos",
            all(
                target_os = "linux",
                any(target_arch = "aarch64", target_arch = "x86_64")
            )
        ))]
        {
            if microvm::supported() {
                return Self::Kernel;
            }
        }
        #[cfg(target_os = "windows")]
        {
            if super::win_sandbox::supported() {
                return Self::Kernel;
            }
        }
        Self::Absent
    }

    pub(crate) fn is_kernel(self) -> bool {
        self == Self::Kernel
    }

    /// Refuse unless native kernel isolation is in force (`hanzo-vm` microVM on
    /// Linux/macOS or AppContainer + Job Object on Windows).
    pub(crate) fn require_kernel(self) -> Result<()> {
        if self.is_kernel() {
            return Ok(());
        }
        bail!(
            "this host has no native hanzo-vm microVM sandbox or Windows AppContainer sandbox (requires /dev/kvm and /dev/vhost-vsock on Linux arm64, /dev/kvm on Linux x86_64, Virtualization.framework on macOS with ~/.hanzo/vm assets from `hanzo-vm init`, or Windows AppContainer); a run against an engine does not go on without one"
        )
    }
}

/// Persistent native `hanzo-vm` microVM handle for a single task (multi-turn agent
/// execution + deterministic verifier inside the same isolated `/app` and `/tmp`).
#[cfg(any(
    target_os = "macos",
    all(
        target_os = "linux",
        any(target_arch = "aarch64", target_arch = "x86_64")
    )
))]
pub(crate) use microvm::TaskVm;

#[cfg(not(any(
    target_os = "macos",
    all(
        target_os = "linux",
        any(target_arch = "aarch64", target_arch = "x86_64")
    )
)))]
pub(crate) struct TaskVm {
    pub measurement_sha384: String,
}

#[cfg(not(any(
    target_os = "macos",
    all(
        target_os = "linux",
        any(target_arch = "aarch64", target_arch = "x86_64")
    )
)))]
impl TaskVm {
    pub(crate) async fn boot_default() -> Result<Self> {
        let _ = &Self::stop_now;
        bail!("CONFINEMENT_REQUIRED: POSIX /app terminal-bench microVM tasks require a Linux or macOS hanzo-vm host")
    }

    pub(crate) async fn write_file(&self, _guest_path: &str, _content: &[u8]) -> Result<()> {
        bail!("hanzo-vm microVM unavailable on this target")
    }

    pub(crate) async fn exec(
        &self,
        _script: &str,
        _cwd: &str,
        _timeout: Duration,
        _stdin: Option<&str>,
    ) -> Result<(i32, String, String)> {
        bail!("hanzo-vm microVM unavailable on this target")
    }

    pub(crate) fn stop_now(&self) {
        let _ = &self.measurement_sha384;
    }
}

#[cfg(any(
    target_os = "macos",
    all(
        target_os = "linux",
        any(target_arch = "aarch64", target_arch = "x86_64")
    )
))]
mod microvm {
    use super::{LIMIT, MAX_COPY_BYTES, MAX_COPY_ENTRIES};
    use anyhow::{bail, Context, Result};
    use std::collections::HashMap;
    use std::io::Write;
    use std::os::unix::fs::PermissionsExt;
    use std::path::{Component, Path, PathBuf};
    use std::sync::Arc;
    use std::time::{Duration, Instant};
    use vm_core::{frame, Sandbox as VmSandbox, VirtualMachine, VmState};

    const GUEST_PATH_ENV: &str = "/usr/local/bin:/usr/bin:/bin";
    const DEFAULT_CPUS: usize = 1;
    const DEFAULT_MEMORY_MB: u64 = 512;

    #[derive(Debug, Clone)]
    struct VmAssets {
        data_dir: PathBuf,
        kernel: PathBuf,
        initrd: Option<PathBuf>,
        rootfs: PathBuf,
    }

    fn resolve_assets() -> Result<VmAssets> {
        let data_dir = PathBuf::from(vm_core::default_data_dir());
        let kernel = data_dir.join("Image");
        if !kernel.is_file() {
            bail!(
                "hanzo-vm kernel not found at {} (run `hanzo-vm init`)",
                kernel.display()
            );
        }
        let initrd = {
            let p = data_dir.join("initramfs.cpio.gz");
            p.is_file().then_some(p)
        };
        let rootfs = if let Ok(ckpt) = std::env::var("HANZO_VM_CHECKPOINT") {
            let ckpt = ckpt.trim();
            if !ckpt.is_empty() {
                vm_core::validate_checkpoint_name(ckpt).map_err(|e| anyhow::anyhow!("{e}"))?;
                let p = data_dir.join("checkpoints").join(format!("{ckpt}.ext4"));
                if !p.is_file() {
                    bail!("hanzo-vm checkpoint `{ckpt}` not found at {}", p.display());
                }
                p
            } else {
                default_rootfs(&data_dir)?
            }
        } else {
            default_rootfs(&data_dir)?
        };
        Ok(VmAssets {
            data_dir,
            kernel,
            initrd,
            rootfs,
        })
    }

    fn default_rootfs(data_dir: &Path) -> Result<PathBuf> {
        let tbench = data_dir.join("checkpoints").join("tbench-base.ext4");
        if tbench.is_file() {
            return Ok(tbench);
        }
        let base = data_dir.join("rootfs.ext4");
        if base.is_file() {
            return Ok(base);
        }
        bail!(
            "hanzo-vm rootfs not found at {} (run `hanzo-vm init`)",
            base.display()
        )
    }

    fn host_devices_ready() -> bool {
        if !VirtualMachine::supported() {
            return false;
        }
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        {
            use std::fs::OpenOptions;
            let kvm_ok = OpenOptions::new()
                .read(true)
                .write(true)
                .open("/dev/kvm")
                .is_ok();
            let vsock_ok = OpenOptions::new()
                .read(true)
                .write(true)
                .open("/dev/vhost-vsock")
                .is_ok();
            kvm_ok && vsock_ok
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open("/dev/kvm")
                .is_ok()
        }
        #[cfg(target_os = "macos")]
        {
            true
        }
    }

    pub(super) fn supported() -> bool {
        host_devices_ready() && resolve_assets().is_ok()
    }

    fn measure_launch(assets: &VmAssets, cmdline: &str) -> Result<String> {
        let mut cache = vm_measure::Cache::open(assets.data_dir.join("digests.json"));
        let mut log = vm_measure::Log::default();
        log.file("kernel", &assets.kernel, &mut cache)?;
        log.text("cmdline", cmdline);
        log.file("root", &assets.rootfs, &mut cache)?;
        cache.save();
        Ok(log.register().hex())
    }

    fn clone_rootfs(src: &Path, dst: &Path) -> Result<()> {
        let src_s = src.to_string_lossy();
        let dst_s = dst.to_string_lossy();
        #[cfg(target_os = "linux")]
        {
            vm_core::clone_file(&src_s, &dst_s)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (src_s, dst_s);
            std::fs::copy(src, dst).with_context(|| {
                format!("cloning rootfs {} -> {}", src.display(), dst.display())
            })?;
            Ok(())
        }
    }

    fn guest_join(base: &str, rel: &Path) -> Result<String> {
        let mut out = PathBuf::from(base);
        for c in rel.components() {
            match c {
                Component::Normal(s) => out.push(s),
                Component::CurDir => {}
                _ => bail!("unsafe relative path `{}`", rel.display()),
            }
        }
        Ok(out.to_string_lossy().into_owned())
    }

    fn validate_guest_abs_path(path: &str) -> Result<()> {
        let p = Path::new(path);
        if !p.is_absolute() || p.components().any(|c| matches!(c, Component::ParentDir)) {
            bail!("unsafe guest path `{path}`");
        }
        Ok(())
    }

    /// Persistent disposable `hanzo-vm` microVM owning one CoW rootfs clone.
    pub(crate) struct TaskVm {
        vm: Arc<VmSandbox>,
        _instance_dir: tempfile::TempDir,
        pub measurement_sha384: String,
    }

    impl TaskVm {
        /// Boot a fresh isolated microVM with zero network and zero host mounts.
        pub(crate) async fn boot(cpus: usize, memory_mb: u64) -> Result<Self> {
            tokio::task::spawn_blocking(move || Self::boot_blocking(cpus, memory_mb))
                .await
                .context("joining hanzo-vm boot task")?
        }

        pub(crate) async fn boot_default() -> Result<Self> {
            Self::boot(DEFAULT_CPUS, DEFAULT_MEMORY_MB).await
        }

        fn boot_blocking(cpus: usize, memory_mb: u64) -> Result<Self> {
            let assets = resolve_assets()?;
            let cmdline = vm_core::command_line(false, false);
            let measurement_sha384 = measure_launch(&assets, &cmdline)
                .context("computing hanzo-vm SHA-384 launch measurement")?;

            let instances_root = assets.data_dir.join("instances");
            std::fs::create_dir_all(&instances_root)
                .with_context(|| format!("creating {}", instances_root.display()))?;
            let instance_dir = tempfile::Builder::new()
                .prefix("gen-vm-")
                .tempdir_in(&instances_root)
                .context("creating disposable hanzo-vm instance directory")?;
            let work_rootfs = instance_dir.path().join("rootfs.ext4");
            clone_rootfs(&assets.rootfs, &work_rootfs)?;

            let mut builder = VmSandbox::builder()
                .kernel(assets.kernel.to_string_lossy().into_owned())
                .rootfs(work_rootfs.to_string_lossy().into_owned())
                .cpus(cpus.max(1))
                .memory_mb(memory_mb.max(256))
                .console(false)
                .verbose(false)
                .sync_disk(false);
            if let Some(ref initrd) = assets.initrd {
                builder = builder.initrd(initrd.to_string_lossy().into_owned());
            }

            let vm = builder.build().context("building hanzo-vm sandbox")?;
            vm.start().context("starting hanzo-vm microVM")?;
            if let Err(e) = vm.wait_ready() {
                let _ = vm.stop();
                return Err(e).context("waiting for hanzo-vm guest vsock readiness");
            }
            vm.mkdir("/app", true)
                .context("creating /app inside hanzo-vm guest")?;
            vm.mkdir("/tmp", true)
                .context("ensuring /tmp inside hanzo-vm guest")?;
            let _ = vm.chmod("/tmp", 0o1777);

            Ok(Self {
                vm: Arc::new(vm),
                _instance_dir: instance_dir,
                measurement_sha384,
            })
        }

        /// Write a single file inside the guest microVM, creating parent directories.
        pub(crate) async fn write_file(&self, guest_path: &str, content: &[u8]) -> Result<()> {
            validate_guest_abs_path(guest_path)?;
            let vm = self.vm.clone();
            let path = guest_path.to_string();
            let data = content.to_vec();
            tokio::task::spawn_blocking(move || {
                if let Some(parent) = Path::new(&path).parent() {
                    let ps = parent.to_string_lossy();
                    if !ps.is_empty() && ps != "/" {
                        vm.mkdir(&ps, true)?;
                    }
                }
                vm.write_file(&path, &data)
            })
            .await
            .context("joining hanzo-vm write_file task")?
        }

        /// Copy regular files and directories from `host_dir` into `guest_dir` (never
        /// following symlinks).
        pub(crate) async fn copy_tree_in(&self, host_dir: &Path, guest_dir: &str) -> Result<()> {
            let vm = self.vm.clone();
            let host = host_dir.to_path_buf();
            let guest = guest_dir.to_string();
            tokio::task::spawn_blocking(move || {
                let mut bytes = 0u64;
                let mut entries = 0usize;
                upload_dir(&vm, &host, &host, &guest, &mut bytes, &mut entries)
            })
            .await
            .context("joining hanzo-vm copy_tree_in task")?
        }

        /// Copy regular files and directories from `guest_dir` back to `host_dir`
        /// (skipping symlinks and enforcing copy caps).
        pub(crate) async fn copy_tree_out(&self, guest_dir: &str, host_dir: &Path) -> Result<()> {
            let vm = self.vm.clone();
            let guest = guest_dir.to_string();
            let host = host_dir.to_path_buf();
            tokio::task::spawn_blocking(move || {
                let mut bytes = 0u64;
                let mut entries = 0usize;
                download_dir(&vm, &guest, &host, &mut bytes, &mut entries)
            })
            .await
            .context("joining hanzo-vm copy_tree_out task")?
        }

        /// Execute `script` inside the microVM at `cwd` with a strictly cleared
        /// environment (`PATH`, `HOME`, `LANG` only), optional `stdin`, hard timeout
        /// (exit 124), and 1 MiB per-stream cap (exit 125).
        pub(crate) async fn exec(
            &self,
            script: &str,
            cwd: &str,
            timeout: Duration,
            stdin: Option<&str>,
        ) -> Result<(i32, String, String)> {
            let vm = self.vm.clone();
            let script = script.to_string();
            let cwd = cwd.to_string();
            let stdin = stdin.map(str::to_string);
            tokio::task::spawn_blocking(move || {
                exec_blocking(&vm, &script, &cwd, timeout, stdin.as_deref())
            })
            .await
            .context("joining hanzo-vm exec task")?
        }

        /// Terminate the guest microVM immediately (hardware-level process kill).
        pub(crate) fn stop_now(&self) {
            if self.vm.state() == VmState::Running || self.vm.state() == VmState::Paused {
                let _ = self.vm.stop();
            }
        }
    }

    impl Drop for TaskVm {
        fn drop(&mut self) {
            let _ = self.vm.stop();
        }
    }

    fn upload_dir(
        vm: &VmSandbox,
        root: &Path,
        current: &Path,
        guest_root: &str,
        bytes: &mut u64,
        entries: &mut usize,
    ) -> Result<()> {
        for entry in std::fs::read_dir(current)
            .with_context(|| format!("reading host dir {}", current.display()))?
        {
            let entry = entry?;
            *entries += 1;
            if *entries > MAX_COPY_ENTRIES {
                bail!("workspace has more than {MAX_COPY_ENTRIES} entries");
            }
            let kind = entry.file_type()?;
            let path = entry.path();
            let rel = path.strip_prefix(root)?;
            let guest_path = guest_join(guest_root, rel)?;
            if kind.is_dir() {
                vm.mkdir(&guest_path, true)?;
                upload_dir(vm, root, &path, guest_root, bytes, entries)?;
            } else if kind.is_file() {
                let meta = entry.metadata()?;
                *bytes += meta.len();
                if *bytes > MAX_COPY_BYTES {
                    bail!("workspace is larger than {} MiB", MAX_COPY_BYTES >> 20);
                }
                let data = std::fs::read(&path)?;
                vm.write_file(&guest_path, &data)?;
                let mode = meta.permissions().mode() & 0o777;
                if mode & 0o111 != 0 {
                    let _ = vm.chmod(&guest_path, mode);
                }
            }
        }
        Ok(())
    }

    fn download_dir(
        vm: &VmSandbox,
        guest_dir: &str,
        host_dir: &Path,
        bytes: &mut u64,
        entries: &mut usize,
    ) -> Result<()> {
        std::fs::create_dir_all(host_dir)?;
        let resp = vm.read_dir(guest_dir)?;
        for entry in resp.entries {
            if entry.name == "." || entry.name == ".." {
                continue;
            }
            *entries += 1;
            if *entries > MAX_COPY_ENTRIES {
                bail!("guest workspace has more than {MAX_COPY_ENTRIES} entries");
            }
            let child_guest = format!("{}/{}", guest_dir.trim_end_matches('/'), entry.name);
            let child_host = host_dir.join(&entry.name);
            match entry.entry_type.as_str() {
                "dir" => {
                    download_dir(vm, &child_guest, &child_host, bytes, entries)?;
                }
                "file" => {
                    *bytes += entry.size;
                    if *bytes > MAX_COPY_BYTES {
                        bail!(
                            "guest workspace is larger than {} MiB",
                            MAX_COPY_BYTES >> 20
                        );
                    }
                    let data = vm.read_file(&child_guest)?;
                    std::fs::write(&child_host, data)?;
                }
                _ => {
                    // Never copy symlinks out of the guest microVM.
                }
            }
        }
        Ok(())
    }

    fn exec_blocking(
        vm: &VmSandbox,
        script: &str,
        cwd: &str,
        timeout: Duration,
        stdin: Option<&str>,
    ) -> Result<(i32, String, String)> {
        let stdin_path = if let Some(text) = stdin {
            let nonce: u64 = rand::random();
            let path = format!("/tmp/.hanzo-stdin-{nonce:016x}");
            vm.write_file(&path, format!("{text}\n").as_bytes())?;
            Some(path)
        } else {
            None
        };

        let home_val = format!("HOME={cwd}");
        let path_val = format!("PATH={GUEST_PATH_ENV}");
        let argv: Vec<&str> = if let Some(ref sp) = stdin_path {
            vec![
                "/usr/bin/env",
                "-i",
                &path_val,
                &home_val,
                "LANG=C.UTF-8",
                "/bin/sh",
                "-c",
                "rc=0; /bin/sh -c \"$1\" < \"$2\" || rc=$?; rm -f \"$2\"; exit $rc",
                "_",
                script,
                sp,
            ]
        } else {
            vec![
                "/usr/bin/env",
                "-i",
                &path_val,
                &home_val,
                "LANG=C.UTF-8",
                "/bin/sh",
                "-c",
                script,
            ]
        };

        let stream = vm
            .open_exec(&argv, &HashMap::new(), Some(cwd))
            .context("opening vsock exec inside hanzo-vm")?;
        let mut writer = stream.try_clone()?;
        let mut reader = stream;

        let deadline = Instant::now() + timeout;
        let mut out = Vec::<u8>::new();
        let mut err = Vec::<u8>::new();
        let mut exit_code = 0i32;

        loop {
            let now = Instant::now();
            if now >= deadline {
                let _ = frame::write_frame(&mut writer, frame::KILL, &[]);
                let _ = writer.flush();
                if let Some(ref sp) = stdin_path {
                    let _ = vm.remove(sp, false);
                }
                return Ok((124, String::new(), "command timed out".into()));
            }
            let slice = (deadline - now).min(Duration::from_millis(50));
            let _ = reader.set_read_timeout(Some(slice.max(Duration::from_millis(1))));
            match frame::read_frame(&mut reader) {
                Ok(Some((frame::STDOUT, payload))) => {
                    if out.len() as u64 + payload.len() as u64 > LIMIT {
                        let _ = frame::write_frame(&mut writer, frame::KILL, &[]);
                        let _ = writer.flush();
                        return Ok((125, String::new(), "command output limit exceeded".into()));
                    }
                    out.extend_from_slice(&payload);
                }
                Ok(Some((frame::STDERR, payload))) => {
                    if err.len() as u64 + payload.len() as u64 > LIMIT {
                        let _ = frame::write_frame(&mut writer, frame::KILL, &[]);
                        let _ = writer.flush();
                        return Ok((125, String::new(), "command output limit exceeded".into()));
                    }
                    err.extend_from_slice(&payload);
                }
                Ok(Some((frame::EXIT, payload))) => {
                    exit_code = frame::parse_exit_code(&payload).unwrap_or(0);
                    break;
                }
                Ok(Some((frame::ERROR, payload))) => {
                    err.extend_from_slice(&payload);
                    exit_code = 1;
                    break;
                }
                Ok(Some(_)) => {}
                Ok(None) => break,
                Err(e) => {
                    let is_timeout = matches!(
                        e.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    );
                    if is_timeout {
                        continue;
                    }
                    return Err(e).context("reading vsock exec frame from hanzo-vm");
                }
            }
        }

        Ok((
            exit_code,
            String::from_utf8_lossy(&out).into_owned(),
            String::from_utf8_lossy(&err).into_owned(),
        ))
    }
}

/// Run `script` in `cwd` (the only directory it may affect) with `stdin` on its
/// standard input, returning `(exit code, stdout, stderr)`. A timeout is 124 and
/// an over-long stream is 125.
pub(crate) async fn run_confined(
    cwd: &Path,
    script: &str,
    timeout: Duration,
    stdin: Option<&str>,
    sandbox: Sandbox,
) -> Result<(i32, String, String)> {
    match sandbox {
        Sandbox::Kernel => {
            #[cfg(any(
                target_os = "macos",
                all(
                    target_os = "linux",
                    any(target_arch = "aarch64", target_arch = "x86_64")
                )
            ))]
            {
                let vm = TaskVm::boot_default().await?;
                vm.copy_tree_in(cwd, "/app").await?;
                let res = vm.exec(script, "/app", timeout, stdin).await?;
                if res.0 != 124 {
                    vm.copy_tree_out("/app", cwd).await?;
                }
                vm.stop_now();
                Ok(res)
            }
            #[cfg(target_os = "windows")]
            {
                let mut env = std::collections::BTreeMap::new();
                env.insert(
                    crate::root::ENV_HOME.to_string(),
                    cwd.to_string_lossy().into_owned(),
                );
                env.insert(
                    crate::root::ENV_USERPROFILE.to_string(),
                    cwd.to_string_lossy().into_owned(),
                );
                env.insert("LANG".to_string(), "C.UTF-8".to_string());
                env.insert(
                    crate::exe::ENV_PATH.to_string(),
                    crate::exe::search_path().to_string_lossy().into_owned(),
                );
                for sys_var in ["SYSTEMROOT", "COMSPEC"] {
                    if let Ok(v) = std::env::var(sys_var) {
                        env.insert(sys_var.to_string(), v);
                    }
                }
                env.insert("TEMP".to_string(), cwd.to_string_lossy().into_owned());
                env.insert("TMP".to_string(), cwd.to_string_lossy().into_owned());
                super::win_sandbox::run_in_appcontainer(
                    cwd.to_path_buf(),
                    vec![cwd.to_path_buf()],
                    env,
                    script.to_string(),
                    timeout,
                    stdin.map(str::to_string),
                    LIMIT as usize,
                )
                .await
            }
            #[cfg(all(
                not(target_os = "windows"),
                not(any(
                    target_os = "macos",
                    all(
                        target_os = "linux",
                        any(target_arch = "aarch64", target_arch = "x86_64")
                    )
                ))
            ))]
            {
                let _ = (cwd, script, timeout, stdin);
                bail!("native sandbox backend is unavailable on this target")
            }
        }
        Sandbox::Absent => run_host_cmd(unconfined(cwd, script), stdin, timeout).await,
        Sandbox::Host => run_host_cmd(host_unconfined(cwd, script), stdin, timeout).await,
    }
}

fn host_unconfined(cwd: &Path, script: &str) -> std::process::Command {
    let (shell, flag) = if cfg!(windows) {
        (
            crate::exe::find("powershell").unwrap_or_else(|| "powershell".into()),
            "-Command",
        )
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
        (
            crate::exe::find("powershell").unwrap_or_else(|| "powershell".into()),
            "-Command",
        )
    } else {
        (
            crate::exe::find("sh").unwrap_or_else(|| "/bin/sh".into()),
            "-c",
        )
    };
    let mut cmd = crate::exe::confined(shell, &crate::exe::search_path(), cwd);
    if cfg!(windows) {
        cmd.arg("-NoProfile");
    }
    cmd.args([flag, script]).current_dir(cwd);
    cmd
}

async fn run_host_cmd(
    std_cmd: std::process::Command,
    stdin: Option<&str>,
    timeout: Duration,
) -> Result<(i32, String, String)> {
    let mut command = tokio::process::Command::from(std_cmd);
    command
        .kill_on_drop(true)
        .stdin(if stdin.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    command.process_group(0);

    let mut child = command.spawn().context("starting a confined command")?;
    #[cfg(unix)]
    let pid = child.id();
    if let (Some(text), Some(mut pipe)) = (stdin, child.stdin.take()) {
        let _ = pipe.write_all(format!("{text}\n").as_bytes()).await;
    }
    let stdout = child
        .stdout
        .take()
        .context("confined command has no stdout")?;
    let stderr = child
        .stderr
        .take()
        .context("confined command has no stderr")?;
    let mut out = Vec::new();
    let mut err = Vec::new();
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
    #[cfg(unix)]
    if let Some(pid) = pid {
        // SAFETY: this command started in its own process group; what it left in it ends with it.
        unsafe {
            libc::kill(-(pid as i32), libc::SIGKILL);
        }
    }
    if out.len() > LIMIT as usize || err.len() > LIMIT as usize {
        return Ok((125, String::new(), "command output limit exceeded".into()));
    }
    Ok((
        code,
        String::from_utf8_lossy(&out).into_owned(),
        String::from_utf8_lossy(&err).into_owned(),
    ))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    async fn run_in(dir: &Path, script: &str, sandbox: Sandbox) -> (i32, String, String) {
        run_confined(dir, script, Duration::from_secs(20), None, sandbox)
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn a_confined_command_gets_only_path_home_and_lang() {
        let dir = tempfile::tempdir().unwrap();
        for sandbox in [Sandbox::Absent, Sandbox::detect()] {
            let (code, out, _) = run_in(
                dir.path(),
                "env | sed 's/=.*//' | sort | tr '\\n' ' '",
                sandbox,
            )
            .await;
            assert_eq!(code, 0, "{sandbox:?}");
            let names: Vec<&str> = out
                .split_whitespace()
                .filter(|n| !matches!(*n, "PWD" | "SHLVL" | "_" | "OLDPWD"))
                .collect();
            assert_eq!(names.join(" "), "HOME LANG PATH", "{sandbox:?}: {out}");
        }
    }

    #[tokio::test]
    async fn the_input_reaches_the_command_and_a_command_that_ignores_it_is_no_error() {
        let dir = tempfile::tempdir().unwrap();
        let (code, out, _) = run_confined(
            dir.path(),
            "read x; echo got:$x",
            Duration::from_secs(20),
            Some("abc"),
            Sandbox::detect(),
        )
        .await
        .unwrap();
        assert_eq!((code, out.trim()), (0, "got:abc"));
        let (code, _, _) = run_confined(
            dir.path(),
            "true",
            Duration::from_secs(20),
            Some("abc"),
            Sandbox::detect(),
        )
        .await
        .unwrap();
        assert_eq!(code, 0);
    }

    #[tokio::test]
    async fn a_confined_command_times_out() {
        let dir = tempfile::tempdir().unwrap();
        let (code, _, err) = run_confined(
            dir.path(),
            "sleep 30",
            Duration::from_millis(300),
            None,
            Sandbox::detect(),
        )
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
            assert!(why.contains("no native hanzo-vm"), "{s:?}: {why}");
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
            assert_eq!(
                home,
                expected_home.to_string_lossy(),
                "Host sandbox preserves host HOME for user toolchains"
            );
        }
    }

    /// Where native `hanzo-vm` is available: commands execute inside a hardware-isolated
    /// guest kernel at `/app`, cannot touch host directories, cannot read other temporary
    /// directories, and cannot reach host loopback listeners.
    #[tokio::test]
    async fn hanzo_vm_keeps_a_command_to_its_directory_and_off_the_network() {
        if !Sandbox::detect().is_kernel() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let elsewhere = tempfile::tempdir().unwrap();
        std::fs::write(elsewhere.path().join("secret"), "token").unwrap();
        let outside = elsewhere.path().join("written");

        let (code, out, _) = run_in(dir.path(), "pwd; echo mine > mine", Sandbox::Kernel).await;
        assert_eq!(code, 0);
        assert_eq!(out.trim(), "/app");
        assert!(dir.path().join("mine").is_file());

        let (code, _, _) = run_in(
            dir.path(),
            &format!("echo x > {}", outside.display()),
            Sandbox::Kernel,
        )
        .await;
        assert_ne!(code, 0, "a write outside /app must fail");
        assert!(!outside.exists());

        let (code, out, _) = run_in(
            dir.path(),
            &format!("cat {}/secret", elsewhere.path().display()),
            Sandbox::Kernel,
        )
        .await;
        assert!(
            code != 0 && !out.contains("token"),
            "another host temporary directory must not be readable: {out}"
        );
        // Control: unconfined reads the host secret.
        let (code, out, _) = run_in(
            dir.path(),
            &format!("cat {}/secret", elsewhere.path().display()),
            Sandbox::Absent,
        )
        .await;
        assert_eq!((code, out.trim()), (0, "token"));

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let dial = format!(
            "python3 -I -c \"import socket; socket.create_connection(('127.0.0.1', {port}), 3)\""
        );
        let (code, _, _) = run_in(dir.path(), &dial, Sandbox::Absent).await;
        assert_eq!(code, 0, "control: unconfined reaches host listener");
        let (code, _, _) = run_in(dir.path(), &dial, Sandbox::Kernel).await;
        assert_ne!(code, 0, "hanzo-vm guest must not reach host listener");
    }
}
