use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use crate::host::Host;
use crate::runner::program::{DirectTool, UNKNOWN_TOOL};
use crate::runner::{
    execute_folder_run_with_root, serve_with, Executor, RoutedRun, Secret, FOLDER_NOT_GRANTED,
};
use crate::target;
use crate::testmock::MockCloud;

struct StubHost {
    api: String,
    org: Option<String>,
}

impl Host for StubHost {
    fn profile(&self) -> crate::host::Pending<'_, crate::Profile> {
        let mut p = crate::Profile::unread();
        p.api = self.api.clone();
        p.org = self.org.clone();
        Box::pin(async move { p })
    }
    fn account<'a>(
        &'a self,
        _: &'a str,
    ) -> crate::host::Pending<'a, anyhow::Result<Option<crate::Account>>> {
        Box::pin(async {
            Ok(Some(crate::Account {
                owner: "shop".into(),
                name: "owner".into(),
                token: "TOK".into(),
            }))
        })
    }
    fn refresh(&self, _: &str) -> Vec<String> {
        Vec::new()
    }
    fn key(&self, _: crate::Provider) -> anyhow::Result<Option<String>> {
        Ok(None)
    }
    fn meter<'a>(
        &'a self,
        _: &'a str,
        _: &'a [String],
    ) -> crate::host::Pending<'a, std::result::Result<serde_json::Value, String>> {
        Box::pin(async { Err("no meter".into()) })
    }
}

async fn until(what: &str, f: impl Fn() -> bool) {
    for _ in 0..3000 {
        if f() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("timed out waiting for {what}");
}

fn direct_run(session_id: &str, tool: &str, prompt: &str, dir: &Path) -> RoutedRun {
    RoutedRun {
        session_id: session_id.into(),
        repo: String::new(),
        project: String::new(),
        base: String::new(),
        branch: String::new(),
        prompt: prompt.into(),
        clone_url: String::new(),
        timeout_seconds: 30,
        model: String::new(),
        effort: String::new(),
        instructions: String::new(),
        deploy_key: Secret::default(),
        known_hosts: String::new(),
        dir: dir.to_string_lossy().into_owned(),
        sandbox: None,
        read_only: false,
        clone_token: Secret::default(),
        tool: tool.into(),
    }
}

#[test]
fn parse_direct_tool_accepts_empty_python_sh_and_refuses_unknown_by_name() {
    assert_eq!(DirectTool::parse("").unwrap(), None);
    assert_eq!(DirectTool::parse("  ").unwrap(), None);
    assert_eq!(DirectTool::parse("python").unwrap(), Some(DirectTool::Python));
    assert_eq!(DirectTool::parse("sh").unwrap(), Some(DirectTool::Sh));
    let err = DirectTool::parse("ruby").unwrap_err().to_string();
    assert!(err.starts_with(UNKNOWN_TOOL), "{err}");
    assert!(err.contains("ruby"), "{err}");
}

#[tokio::test]
async fn routed_python_tool_runs_in_granted_folder_with_no_model_call() {
    let tmp = tempfile::tempdir().unwrap();
    let granted = tmp.path().join("shop");
    let ungranted = tmp.path().join("other");
    std::fs::create_dir_all(&granted).unwrap();
    std::fs::create_dir_all(&ungranted).unwrap();

    let ok_run = direct_run("sess_py_ok", "python", "print(6*7)", &granted);
    let denied_run = direct_run("sess_py_denied", "python", "print(6*7)", &ungranted);
    let unknown_run = direct_run("sess_tool_unknown", "ruby", "puts 42", &granted);

    let mock = MockCloud::start_with_routed_runs(vec![ok_run, denied_run, unknown_run], false).await;
    mock.grant(&[&granted.to_string_lossy()]);

    let root = crate::root::Root::at(tmp.path().join("hanzo-root"));
    let host = Arc::new(StubHost {
        api: mock.base_url(),
        org: None,
    });
    let agent_calls = Arc::new(AtomicUsize::new(0));
    let counter = agent_calls.clone();
    let exec: Executor = Arc::new(move |_run, _cwd| {
        let counter = counter.clone();
        Box::pin(async move {
            counter.fetch_add(1, Ordering::SeqCst);
            Ok(None)
        })
    });

    let held = serve_with(
        host,
        &root,
        "hanzo",
        &mock.base_url(),
        "mach_1",
        "mac-mini",
        target::grants(),
        exec,
    );

    let report = |id: &str| {
        let path = format!("/v1/agent/targets/tgt_mock/runs/{id}/report");
        mock.requests()
            .into_iter()
            .find(|r| r.path == path)
            .map(|r| r.json())
    };
    until("all three reports", || {
        report("sess_py_ok").is_some()
            && report("sess_py_denied").is_some()
            && report("sess_tool_unknown").is_some()
    })
    .await;
    drop(held);

    assert_eq!(
        agent_calls.load(Ordering::SeqCst),
        0,
        "direct program runs must never invoke the coding agent"
    );
    let model_calls = mock
        .requests()
        .into_iter()
        .filter(|r| {
            r.path.contains("/chat/completions")
                || r.path.contains("/responses")
                || r.path.contains("/messages")
        })
        .count();
    assert_eq!(model_calls, 0, "mock must observe zero model calls");

    let ok = report("sess_py_ok").unwrap();
    assert_eq!(ok["ok"], true, "{ok}");
    assert_eq!(ok["output"], "42", "{ok}");

    let denied = report("sess_py_denied").unwrap();
    assert_eq!(denied["ok"], false, "{denied}");
    assert!(
        denied["error"]
            .as_str()
            .unwrap_or_default()
            .starts_with(FOLDER_NOT_GRANTED),
        "{denied}"
    );

    let unknown = report("sess_tool_unknown").unwrap();
    assert_eq!(unknown["ok"], false, "{unknown}");
    let err = unknown["error"].as_str().unwrap_or_default();
    assert!(err.starts_with(UNKNOWN_TOOL) && err.contains("ruby"), "{unknown}");
}

#[tokio::test]
async fn routed_sh_tool_captures_output_nonzero_exit_and_timeout() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("work");
    std::fs::create_dir_all(&dir).unwrap();
    let root = crate::root::Root::at(tmp.path().join("hanzo-root"));
    let grants = target::grants();
    grants.send_replace(Some(vec![dir.to_string_lossy().into_owned()]));
    let exec: Executor = Arc::new(|_, _| Box::pin(async { panic!("agent must not be invoked") }));

    let ok_run = direct_run("sess_sh_ok", "sh", "printf 'orders-ok\\n'", &dir);
    let ok = execute_folder_run_with_root(&ok_run, &grants, &root, exec.clone()).await;
    assert!(ok.ok, "{}", ok.error);
    assert_eq!(ok.output, "orders-ok");

    let fail_run = direct_run("sess_sh_fail", "sh", "echo 'boom' >&2; exit 7", &dir);
    let fail = execute_folder_run_with_root(&fail_run, &grants, &root, exec.clone()).await;
    assert!(!fail.ok);
    assert_eq!(fail.output, "boom");
    assert!(fail.error.contains("7"), "{}", fail.error);

    let mut slow_run = direct_run("sess_sh_timeout", "sh", "sleep 10", &dir);
    slow_run.timeout_seconds = 1;
    let timed = execute_folder_run_with_root(&slow_run, &grants, &root, exec).await;
    assert!(!timed.ok);
    assert!(timed.error.contains("timed out"), "{}", timed.error);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[tokio::test]
async fn routed_direct_tool_read_only_blocks_writes_inside_granted_folder() {
    if !crate::runner::readonly::supported() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("ro");
    std::fs::create_dir_all(&dir).unwrap();
    let root = crate::root::Root::at(tmp.path().join("hanzo-root"));
    let grants = target::grants();
    grants.send_replace(Some(vec![dir.to_string_lossy().into_owned()]));
    let exec: Executor = Arc::new(|_, _| Box::pin(async { panic!("agent must not be invoked") }));

    let mut run = direct_run("sess_ro", "sh", "printf x > blocked.txt", &dir);
    run.read_only = true;
    let report = execute_folder_run_with_root(&run, &grants, &root, exec).await;
    assert!(!report.ok, "read-only direct tool must not write to granted folder");
    assert!(!dir.join("blocked.txt").exists(), "write escaped read-only sandbox");
}
