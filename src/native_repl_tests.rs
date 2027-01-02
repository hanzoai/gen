use super::*;
use crate::host::{Pending, Provider};
use crate::testmock::MockCloud;

struct StubHost {
    profile: Profile,
    account: Option<Account>,
}

impl Host for StubHost {
    fn profile(&self) -> Pending<'_, Profile> {
        Box::pin(async move { self.profile.clone() })
    }

    fn account<'a>(&'a self, _brand: &'a str) -> Pending<'a, Result<Option<Account>>> {
        Box::pin(async move { Ok(self.account.clone()) })
    }

    fn refresh(&self, _brand: &str) -> Vec<String> {
        Vec::new()
    }

    fn key(&self, _provider: Provider) -> Result<Option<String>> {
        Ok(None)
    }

    fn meter<'a>(
        &'a self,
        _brand: &'a str,
        _query: &'a [String],
    ) -> Pending<'a, std::result::Result<serde_json::Value, String>> {
        Box::pin(async move { Err("unused in test".to_string()) })
    }
}

fn test_options(root: Root, link: bool, no_link: bool) -> Options {
    Options {
        backend: BackendKind::Dev,
        link,
        no_link,
        cloud: false,
        mcp: false,
        no_tools: true,
        output_schema: None,
        project_mcp: false,
        ask: false,
        no_sandbox: false,
        resume: None,
        brand: crate::host::BRAND.to_string(),
        theme: None,
        model: None,
        learn: false,
        skip_project_memory: true,
        effort: None,
        profile: None,
        toolkit: crate::embedded::minimal::ToolkitSpec::default(),
        limits: crate::embedded::minimal::Limits::default(),
        inference_policy: crate::policy::InferencePolicy::default(),
        zen8_overlay: None,
        task: None,
        passthrough: Vec::new(),
        root,
    }
}

fn test_profile(api: String, link: bool) -> Profile {
    Profile {
        api,
        local: true,
        org: None,
        provider: None,
        identities: vec![("hanzo".into(), "z".into())],
        link,
        theme: "auto".into(),
    }
}

fn test_account() -> Account {
    Account {
        owner: "hanzo".into(),
        name: "z".into(),
        token: "test-bearer-token".into(),
    }
}

#[test]
fn dev_help_supports_remote_classifies_compatible_old_and_stub_outputs() {
    let modern = concat!(
        "Usage: dev [OPTIONS]\n\n",
        "Options:\n",
        "      --remote <ADDR>  Connect to a running app server\n",
        "  -h, --help           Print help\n",
    );
    assert_eq!(dev_help_supports_remote(modern), Some(true));
    assert_eq!(dev_help_supports_remote("Usage: dev [--remote=ADDR]\n"), Some(true));

    let old = concat!(
        "Usage: dev [OPTIONS]\n\n",
        "Options:\n",
        "      --remote-control  Enable remote control\n",
        "  -m, --model <MODEL>   Model id\n",
        "  -h, --help            Print help\n",
    );
    assert_eq!(dev_help_supports_remote(old), Some(false));

    // Minimal shell stubs that echo args rather than real help are left alone.
    assert_eq!(dev_help_supports_remote("--help\n"), None);
}

#[cfg(unix)]
#[tokio::test]
async fn incompatible_dev_fails_fast_with_version_and_upgrade_guidance_before_cloud_register() {
    let mock = MockCloud::start().await;
    let tmp = tempfile::tempdir().unwrap();
    let root = Root::at(tmp.path());
    let bin = root.home().join(".local/bin");
    std::fs::create_dir_all(&bin).unwrap();
    let dev_path = crate::exe::stub(
        &bin,
        "dev",
        concat!(
            "case \"$1\" in\n",
            "  --help) printf 'Usage: dev [OPTIONS]\\n\\nOptions:\\n  -m, --model <MODEL>\\n  -h, --help\\n'; exit 0 ;;\n",
            "  --version) printf 'dev 0.7.26\\n'; exit 0 ;;\n",
            "  *) exit 2 ;;\n",
            "esac\n",
        ),
    );

    let profile = test_profile(mock.base_url(), true);
    let account = test_account();
    let host: Arc<dyn Host> = Arc::new(StubHost {
        profile: profile.clone(),
        account: Some(account.clone()),
    });
    let opts = test_options(root.clone(), true, false);
    let settings = Settings::default();
    let err = run_native_session_with_timing(
        NativeRunContext {
            host,
            opts: &opts,
            mode: Mode::Interactive,
            root: &root,
            cwd: tmp.path(),
            api: &profile.api,
            profile: &profile,
            identity: Some(&account),
            bearer: Some(&account.token),
            who: "hanzo/z",
            do_link: true,
            resume_handle: None,
            resume_from: None,
            settings: &settings,
            routing: Route::Inherit,
            mcp: None,
            effort: None,
            harness_profile: HarnessProfile::Adaptive,
            approval: Approval::Auto,
            sandbox_mode: "workspace-write".into(),
            session_learning: None,
            learning_engine_hint: None,
            defer_learning: false,
        },
        Duration::from_secs(5),
        Duration::from_millis(20),
    )
    .await
    .expect_err("old dev missing --remote must fail pre-flight");

    let msg = format!("{err:#}");
    assert!(msg.contains(&dev_path.display().to_string()), "missing path: {msg}");
    assert!(msg.contains("0.7.26"), "missing version: {msg}");
    assert!(msg.contains("--remote"), "missing --remote detail: {msg}");
    assert!(msg.contains("hanzo upgrade dev"), "missing upgrade guidance: {msg}");
    assert!(
        mock.requests().is_empty(),
        "cloud registration must not run before dev pre-flight: {:?}",
        mock.requests()
    );
}

#[cfg(unix)]
#[tokio::test]
async fn offline_no_link_interactive_startup_makes_zero_network_requests() {
    let mock = MockCloud::start().await;
    let tmp = tempfile::tempdir().unwrap();
    let root = Root::at(tmp.path());
    let bin = root.home().join(".local/bin");
    std::fs::create_dir_all(&bin).unwrap();
    crate::exe::stub(
        &bin,
        "dev",
        concat!(
            "if [ \"$1\" = \"--help\" ]; then\n",
            "  printf 'Usage: dev [OPTIONS]\\n  --remote <ADDR>\\n'\n",
            "  exit 0\n",
            "fi\n",
            "exit 0\n",
        ),
    );

    let profile = test_profile(mock.base_url(), true);
    let account = test_account();
    let host: Arc<dyn Host> = Arc::new(StubHost {
        profile: profile.clone(),
        account: Some(account.clone()),
    });
    let opts = test_options(root.clone(), false, true);
    let settings = Settings::default();

    run_native_session_with_timing(
        NativeRunContext {
            host,
            opts: &opts,
            mode: Mode::Interactive,
            root: &root,
            cwd: tmp.path(),
            api: &profile.api,
            profile: &profile,
            identity: Some(&account),
            bearer: Some(&account.token),
            who: "hanzo/z",
            do_link: crate::effective_link(opts.link, opts.no_link, profile.link),
            resume_handle: None,
            resume_from: None,
            settings: &settings,
            routing: Route::Inherit,
            mcp: None,
            effort: None,
            harness_profile: HarnessProfile::Adaptive,
            approval: Approval::Auto,
            sandbox_mode: "workspace-write".into(),
            session_learning: None,
            learning_engine_hint: None,
            defer_learning: false,
        },
        Duration::from_secs(5),
        Duration::from_millis(20),
    )
    .await
    .expect("--no-link interactive launch should succeed");

    assert!(
        mock.requests().is_empty(),
        "--no-link must make zero cloud requests: {:?}",
        mock.requests()
    );
}

#[cfg(unix)]
#[tokio::test]
async fn interactive_link_is_nonblocking_even_with_link_true_while_headless_link_is_strict() {
    let down = MockCloud::start_status(503).await;
    let tmp = tempfile::tempdir().unwrap();
    let root = Root::at(tmp.path());
    let bin = root.home().join(".local/bin");
    std::fs::create_dir_all(&bin).unwrap();
    let ran_marker = tmp.path().join("dev_ran");
    crate::exe::stub(
        &bin,
        "dev",
        &format!(
            "case \"$1\" in\n  --help) printf 'Usage: dev [OPTIONS]\\n  --remote <ADDR>\\n'; exit 0 ;;\n  --remote) touch '{}'; exit 0 ;;\n  *) exit 0 ;;\nesac\n",
            ran_marker.display()
        ),
    );
    let _ = std::fs::remove_file(&ran_marker);

    let profile = test_profile(down.base_url(), true);
    let account = test_account();
    let host: Arc<dyn Host> = Arc::new(StubHost {
        profile: profile.clone(),
        account: Some(account.clone()),
    });
    let settings = Settings::default();

    // 1. Interactive TUI with `opts.link = true` (as `hanzoai/cli` passes on bare
    // `hanzo`) MUST NOT block 30s or fail when cloud returns 503.
    let interactive_opts = test_options(root.clone(), true, false);
    let started = std::time::Instant::now();
    run_native_session_with_timing(
        NativeRunContext {
            host: host.clone(),
            opts: &interactive_opts,
            mode: Mode::Interactive,
            root: &root,
            cwd: tmp.path(),
            api: &profile.api,
            profile: &profile,
            identity: Some(&account),
            bearer: Some(&account.token),
            who: "hanzo/z",
            do_link: true,
            resume_handle: None,
            resume_from: None,
            settings: &settings,
            routing: Route::Inherit,
            mcp: None,
            effort: None,
            harness_profile: HarnessProfile::Adaptive,
            approval: Approval::Auto,
            sandbox_mode: "workspace-write".into(),
            session_learning: None,
            learning_engine_hint: None,
            defer_learning: false,
        },
        Duration::from_secs(30),
        Duration::from_millis(500),
    )
    .await
    .expect("interactive link must remain non-blocking when cloud returns 503");
    assert!(ran_marker.is_file(), "interactive launch should spawn dev immediately");
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "interactive link should not stall startup: {:?}",
        started.elapsed()
    );

    // 2. Headless run with `do_link = true` retains strict fail-closed registration.
    let mut headless_opts = test_options(root.clone(), true, false);
    headless_opts.task = Some("check".into());
    let err = run_native_session_with_timing(
        NativeRunContext {
            host,
            opts: &headless_opts,
            mode: Mode::Headless,
            root: &root,
            cwd: tmp.path(),
            api: &profile.api,
            profile: &profile,
            identity: Some(&account),
            bearer: Some(&account.token),
            who: "hanzo/z",
            do_link: true,
            resume_handle: None,
            resume_from: None,
            settings: &settings,
            routing: Route::Inherit,
            mcp: None,
            effort: None,
            harness_profile: HarnessProfile::Adaptive,
            approval: Approval::Auto,
            sandbox_mode: "workspace-write".into(),
            session_learning: None,
            learning_engine_hint: None,
            defer_learning: false,
        },
        Duration::from_millis(200),
        Duration::from_millis(20),
    )
    .await
    .expect_err("headless linked run must fail closed when cloud returns 503");
    let msg = format!("{err:#}");
    assert!(msg.contains("did not register") && msg.contains("--no-link"), "{msg}");
}

#[cfg(unix)]
#[tokio::test]
async fn compatible_dev_exiting_2_reports_arg_mismatch_not_missing_remote() {
    let tmp = tempfile::tempdir().unwrap();
    let root = Root::at(tmp.path());
    let bin = root.home().join(".local/bin");
    std::fs::create_dir_all(&bin).unwrap();
    let dev_path = crate::exe::stub(
        &bin,
        "dev",
        concat!(
            "case \"$1\" in\n",
            "  --help) printf 'Usage: dev [OPTIONS]\\n  --remote <ADDR>\\n'; exit 0 ;;\n",
            "  --version) printf 'dev 0.9.0\\n'; exit 0 ;;\n",
            "  *) exit 2 ;;\n",
            "esac\n",
        ),
    );

    let profile = test_profile("http://127.0.0.1:9".into(), false);
    let host: Arc<dyn Host> = Arc::new(StubHost {
        profile: profile.clone(),
        account: None,
    });
    let opts = test_options(root.clone(), false, true);
    let settings = Settings::default();
    let err = run_native_session_with_timing(
        NativeRunContext {
            host,
            opts: &opts,
            mode: Mode::Interactive,
            root: &root,
            cwd: tmp.path(),
            api: &profile.api,
            profile: &profile,
            identity: None,
            bearer: None,
            who: "",
            do_link: false,
            resume_handle: None,
            resume_from: None,
            settings: &settings,
            routing: Route::Inherit,
            mcp: None,
            effort: None,
            harness_profile: HarnessProfile::Adaptive,
            approval: Approval::Auto,
            sandbox_mode: "workspace-write".into(),
            session_learning: None,
            learning_engine_hint: None,
            defer_learning: false,
        },
        Duration::from_secs(5),
        Duration::from_millis(20),
    )
    .await
    .expect_err("exit 2 from dev must error");

    let msg = format!("{err:#}");
    assert!(msg.contains(&dev_path.display().to_string()), "missing path: {msg}");
    assert!(msg.contains("0.9.0"), "missing version: {msg}");
    assert!(msg.contains("hanzo upgrade dev"), "missing upgrade hint: {msg}");
    assert!(
        !msg.contains("does not support `--remote`"),
        "confirmed --remote binary should not claim --remote is unsupported: {msg}"
    );
}
