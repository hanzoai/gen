//! An outside coding agent on the eval's tasks. It gets the model endpoint, the
//! workspace and the verifier Gen's own loop gets, so a difference in score is the
//! harness's. Its prompt, tools, loop and sandbox are its own, and its settings
//! folder is empty.

use anyhow::{Context, Result};
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, BufReader};

use super::super::confined::Sandbox;
use super::super::reap;
use super::provenance::Stamp;
use super::relay::{Endpoint, Relay};
use super::{prepare_workspace, verdict, EvalTaskResult, EvalTaskSpec, TaskOutcome};
use crate::backend::{self, Approval, Backend, BackendKind, Launch, Mode, Route, Routing, Spec};
use crate::contract::HarnessProfile;
use crate::event::{Kind, Mapped, Usage};
use crate::learning::engine_identity::ensure_response_model;
use crate::reasoning::ReasoningEffort;
use crate::root::Root;

/// What the agent said about its run.
#[derive(Default)]
struct Said {
    usage: Usage,
    tool_calls: u64,
    error: Option<String>,
}

impl Said {
    fn take(&mut self, event: Mapped) {
        match event {
            Mapped::Usage(usage) => self.usage.merge(usage),
            Mapped::Event { kind: Kind::ToolCall, .. } => self.tool_calls += 1,
            Mapped::Terminal { ok: false, summary } => {
                self.error = Some(summary.unwrap_or_else(|| "the agent failed".to_string()));
            }
            _ => {}
        }
    }
}

/// Work on `task` with the agent `kind`, found and configured under `root`, and
/// grade the workspace it leaves. `limit` is the longest it may take.
#[allow(clippy::too_many_arguments)]
pub(super) async fn run_task_agent(
    task: &EvalTaskSpec,
    kind: BackendKind,
    root: &Root,
    to: Endpoint,
    model: &str,
    effort: Option<ReasoningEffort>,
    limit: Option<Duration>,
    stamp: &Stamp,
) -> Result<EvalTaskResult> {
    let host_before = Stamp::host_before();
    let ws = prepare_workspace(task, stamp.sandbox).await?;
    let relay = Relay::open(to).await?;
    let agent = backend::resolve(kind);
    let mut launch = agent.build(&Spec {
        mode: Mode::Headless,
        task: Some(task.prompt.clone()),
        cwd: ws.path().to_path_buf(),
        // The relay holds the credential; an agent wants some key before it calls.
        routing: Route::Via(Routing::Gateway {
            api: relay.url.clone(),
            token: "relay".to_string(),
            org: None,
            model: model.to_string(),
            small_fast_model: model.to_string(),
            context_window: super::CONTEXT_WINDOW,
        }),
        effort,
        approval: Approval::Auto,
        mcp: None,
        remote: None,
        structured: true,
        preset_session: None,
        trust_project: false,
        resume: None,
        // The agent as its maker ships it, without the advice Gen gives a task run.
        passthrough: vec!["-c".to_string(), "developer_instructions=\"\"".to_string()],
        refresh: Vec::new(),
        root: root.clone(),
        sandbox: Some(if stamp.sandbox == Sandbox::Host { "danger-full-access" } else { "workspace-write" }.to_string()),
        skip_git_repo_check: true,
        no_tools: false,
        output_schema: None,
        profile: HarnessProfile::Structured,
    })?;
    launch
        .command
        .env_remove("HANZO_API_KEY")
        .env("CODEX_HOME", root.home())
        .env("DEV_HOME", root.home())
        .env(reap::VAR, reap::tag(ws.path()));

    let started = Instant::now();
    let mut said = Said::default();
    let ended = {
        let work = follow(&mut launch, agent.as_ref(), root, &mut said);
        match limit {
            Some(limit) => tokio::time::timeout(limit, work)
                .await
                .unwrap_or_else(|_| Err(anyhow::anyhow!("stopped after {} s", limit.as_secs()))),
            None => work.await,
        }
    };
    let duration_ms = started.elapsed().as_millis() as u64;

    let graded = verdict(ws.path(), task, stamp.sandbox).await?;
    let calls = relay.calls();
    if let Some(pinned) = stamp.pinned_model.as_deref() {
        for call in &calls {
            ensure_response_model(pinned, Some(&call.model))?;
        }
    }
    let steps = u32::try_from(calls.len()).unwrap_or(u32::MAX);
    let error = said.error.or_else(|| ended.err().map(|error| format!("{error:#}")));
    // No answered call is no measurement, whatever the agent left behind.
    let stamped = stamp.measure(
        graded.passed,
        calls.into_iter().map(|call| call.id).collect(),
        said.usage.total_cost_usd,
        graded.not_measured.is_some(),
        &host_before,
    );
    Ok(EvalTaskResult {
        task_id: task.id.clone(),
        title: task.title.clone(),
        category: task.category.clone(),
        passed: stamped.outcome == TaskOutcome::Pass,
        agent_ok: error.is_none(),
        verify_exit_code: graded.exit_code,
        verify_summary: graded.summary,
        tool_calls: said.tool_calls,
        turns: 1,
        steps,
        input_tokens: said.usage.input_tokens.unwrap_or(0),
        output_tokens: said.usage.output_tokens.unwrap_or(0),
        cached_tokens: said.usage.cache_read_tokens.unwrap_or(0),
        duration_ms,
        policy_violations_blocked: 0,
        verified_minimal: false,
        max_steps: None,
        error: error.or(graded.not_measured),
        stamped,
    })
}

/// Run the agent to its end, taking in what it reports. Its last words on stderr
/// are the reason when it fails.
async fn follow(launch: &mut Launch, agent: &dyn Backend, root: &Root, said: &mut Said) -> Result<()> {
    let log = root.home().join("stderr");
    let mut child = launch
        .command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(std::fs::File::create(&log)?)
        .kill_on_drop(true)
        .spawn()
        .with_context(|| format!("starting `{}`", agent.label()))?;
    let stdout = child.stdout.take().context("the agent has no output")?;
    let mut lines = BufReader::new(stdout).lines();
    while let Some(line) = lines.next_line().await? {
        agent.parse(&line).into_iter().for_each(|event| said.take(event));
    }
    let status = child.wait().await?;
    if status.success() {
        return Ok(());
    }
    let log = String::from_utf8_lossy(&std::fs::read(&log).unwrap_or_default()).into_owned();
    let last = log.lines().rev().find(|line| !line.trim().is_empty()).unwrap_or_default();
    anyhow::bail!("`{}` ended with {status}: {}", agent.label(), crate::stream::cut(last.trim(), 240))
}

#[cfg(all(test, unix))]
mod tests {
    use super::super::relay::tests::{endpoint, STREAM};
    use super::*;
    use crate::learning::eval_receipt_v2::HostContentionThresholds;
    use std::os::unix::fs::PermissionsExt;

    /// A `codex` that runs `body`, in a home of its own.
    fn codex(body: &str) -> tempfile::TempDir {
        let home = tempfile::tempdir().expect("a home");
        let bin = home.path().join(".local/bin");
        std::fs::create_dir_all(&bin).expect("its programs");
        let program = bin.join("codex");
        std::fs::write(&program, format!("#!/bin/sh\n{body}\n")).expect("a program");
        std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).expect("executable");
        home
    }

    async fn run(body: &str, pinned: Option<&str>, limit: Option<Duration>) -> Result<EvalTaskResult> {
        let home = codex(body);
        let (api, _) = endpoint(STREAM).await;
        let task: EvalTaskSpec = serde_json::from_value(serde_json::json!({
            "id": "t", "title": "t", "category": "c", "prompt": "write done",
            "verifyCommand": "grep -qx done answer.txt",
        }))
        .expect("a task");
        let stamp = Stamp {
            checkpoint_sha256: None,
            engine_build: None,
            trainable: false,
            pinned_model: pinned.map(str::to_string),
            thresholds: HostContentionThresholds::functional_mock(),
            sandbox: Sandbox::Host,
        };
        let to = Endpoint { api, token: "withheld-credential".into(), org: None };
        run_task_agent(&task, BackendKind::Codex, &Root::at(home.path()), to, "m", None, limit, &stamp).await
    }

    const CALL: &str = "python3 -c 'import os, urllib.request as u; \
        u.urlopen(os.environ[\"HANZO_API_URL\"] + \"/v1/responses\", b\"{}\").read()'";
    const REPORT: &str = r#"echo '{"type":"item.completed","item":{"id":"1","type":"command_execution","command":"x"}}'
echo '{"type":"turn.completed","usage":{"input_tokens":9,"cached_input_tokens":4,"output_tokens":3}}'"#;

    #[tokio::test]
    async fn an_agent_is_graded_on_the_workspace_it_leaves() {
        let done = run(&format!("{CALL}\necho done > answer.txt\n{REPORT}"), Some("m"), None).await.expect("a result");
        assert_eq!(done.stamped.outcome, TaskOutcome::Pass, "{done:?}");
        assert_eq!(done.stamped.request_ids, ["resp_1"]);
        assert_eq!((done.steps, done.tool_calls, done.input_tokens, done.output_tokens, done.cached_tokens), (1, 1, 9, 3, 4));
        assert!(done.agent_ok && done.error.is_none());

        let left = run(&format!("{CALL}\n{REPORT}"), Some("m"), None).await.expect("a result");
        assert_eq!(left.stamped.outcome, TaskOutcome::Fail, "{left:?}");
    }

    #[tokio::test]
    async fn an_agent_that_never_reached_the_model_is_not_measured() {
        let result = run("echo done > answer.txt; echo no network >&2; exit 1", None, None).await.expect("a result");
        assert_eq!(result.stamped.outcome, TaskOutcome::InfraError);
        assert!(!result.passed && !result.agent_ok);
        assert!(result.error.as_deref().is_some_and(|error| error.contains("no network")), "{:?}", result.error);
    }

    #[tokio::test]
    async fn another_models_answer_ends_the_run() {
        assert!(run(CALL, Some("other"), None).await.is_err());
    }

    #[tokio::test]
    async fn an_agent_that_does_not_end_is_stopped() {
        let result = run(&format!("{CALL}\nexec sleep 600"), None, Some(Duration::from_secs(10))).await.expect("a result");
        assert!(result.error.as_deref().is_some_and(|error| error.contains("stopped after 10 s")), "{:?}", result.error);
        assert_eq!(result.stamped.outcome, TaskOutcome::Fail);
    }

    #[tokio::test]
    async fn the_agent_holds_no_credential_and_no_settings_of_the_persons() {
        let body = format!(
            "{CALL}\nenv | grep -q withheld-credential && exit 3\n[ \"$CODEX_HOME\" = \"$(dirname \"$(dirname \"$(dirname \"$0\")\")\")\" ] || exit 4\necho done > answer.txt"
        );
        let result = run(&body, None, None).await.expect("a result");
        assert_eq!(result.stamped.outcome, TaskOutcome::Pass, "{result:?}");
    }
}
