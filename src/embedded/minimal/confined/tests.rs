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
