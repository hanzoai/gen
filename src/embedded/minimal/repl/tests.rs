#[cfg(unix)]
use std::time::Instant;

#[cfg(unix)]
use super::launch::find_tool;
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
