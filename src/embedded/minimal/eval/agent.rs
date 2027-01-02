//! An outside coding agent on the eval's tasks. It gets the model endpoint, the
//! workspace and the verifier Gen's own loop gets, so a difference in score is the
//! harness's. Its prompt, tools, loop and sandbox are its own. It starts in an empty
//! home with nothing of the session's environment but PATH, so it is handed none of the
//! person's settings and no credential.

use anyhow::{Context, Result};
use std::io::{Read, Seek};
use std::path::Path;
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, BufReader};

use super::super::confined::Sandbox;
use super::super::reap;
use super::provenance::Stamp;
use super::relay::{Endpoint, Heard, Relay};
use super::{prepare_workspace, verdict, EvalTaskResult, EvalTaskSpec, TaskOutcome};
use crate::backend::{self, Approval, Backend, BackendKind, Launch, Mode, Route, Routing, Spec};
use crate::contract::HarnessProfile;
use crate::event::{Kind, Mapped, Usage};
use crate::learning::engine_identity::ensure_response_model;
use crate::reasoning::ReasoningEffort;
use crate::root::Root;

/// How long the output of an agent that has ended is still read. Something it left
/// running may hold the pipe open, so it is not read to its end.
const LAST_WORDS: Duration = Duration::from_secs(1);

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

/// Work on `task` with the agent `kind`, as installed for the home `host` or on PATH, and
/// grade the workspace it leaves. `limit` is the longest it may take.
#[allow(clippy::too_many_arguments)]
pub(super) async fn run_task_agent(
    task: &EvalTaskSpec,
    kind: BackendKind,
    host: Option<&Root>,
    to: Endpoint,
    model: &str,
    effort: Option<ReasoningEffort>,
    limit: Option<Duration>,
    stamp: &Stamp,
) -> Result<EvalTaskResult> {
    let agent = backend::resolve(kind);
    let program = match host {
        Some(host) => crate::exe::find_for_root(host, agent.label()),
        None => crate::exe::find(agent.label()),
    }
    .with_context(|| format!("`{}` is not installed", agent.label()))?;
    let host_before = Stamp::host_before();
    let ws = prepare_workspace(task, stamp.sandbox).await?;
    let home = tempfile::tempdir()?;
    let relay = Relay::open(to).await?;
    let launch = agent.build(&Spec {
        mode: Mode::Headless,
        task: Some(task.prompt.clone()),
        cwd: ws.path().to_path_buf(),
        routing: Route::Via(Routing::Gateway {
            api: relay.url.clone(),
            token: relay.key.clone(),
            org: None,
            model: model.to_string(),
            small_fast_model: model.to_string(),
            context_window: super::CONTEXT_WINDOW,
        }),
        effort,
        model: None,
        approval: Approval::Auto,
        mcp: None,
        remote: None,
        structured: true,
        preset_session: None,
        trust_project: false,
        resume: None,
        // The agent as its maker ships it, without the advice Gen gives a task run, and
        // told the window Gen's own loop works in.
        passthrough: ["developer_instructions=\"\"".to_string(), format!("model_context_window={}", super::CONTEXT_WINDOW)]
            .into_iter()
            .flat_map(|setting| ["-c".to_string(), setting])
            .collect(),
        refresh: Vec::new(),
        root: Root::at(home.path()),
        sandbox: Some(if stamp.sandbox == Sandbox::Host { "danger-full-access" } else { "workspace-write" }.to_string()),
        skip_git_repo_check: true,
        no_tools: false,
        output_schema: None,
        profile: HarnessProfile::Structured,
    })?;
    let mut command = alone(&launch, &program, home.path());
    command.current_dir(ws.path()).env(reap::VAR, reap::tag(ws.path()));

    let started = Instant::now();
    let mut said = Said::default();
    let ended = {
        let work = follow(&mut command, agent.as_ref(), &mut said);
        match limit {
            Some(limit) => tokio::time::timeout(limit, work)
                .await
                .unwrap_or_else(|_| Err(anyhow::anyhow!("stopped after {} s", limit.as_secs()))),
            None => work.await,
        }
    };
    let duration_ms = started.elapsed().as_millis() as u64;

    let graded = verdict(ws.path(), task, stamp.sandbox).await?;
    let Heard { calls, unnamed } = relay.heard();
    let mut not_measured = graded.not_measured;
    if let Some(pinned) = stamp.pinned_model.as_deref() {
        for call in &calls {
            ensure_response_model(pinned, Some(&call.model))?;
        }
        if unnamed > 0 && not_measured.is_none() {
            not_measured = Some(format!("{unnamed} answer(s) did not say which model gave them"));
        }
    }
    let steps = u32::try_from(calls.len()).unwrap_or(u32::MAX);
    let error = said.error.or_else(|| ended.err().map(|error| format!("{error:#}")));
    // No answered call is no measurement, whatever the agent left behind.
    let stamped = stamp.measure(
        graded.passed,
        calls.into_iter().map(|call| call.id).collect(),
        said.usage.total_cost_usd,
        not_measured.is_some(),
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
        error: error.or(not_measured),
        stamped,
    })
}

/// `program` run as `launch` says, with only what `launch` sets in its environment and
/// `home` as its home.
fn alone(launch: &Launch, program: &Path, home: &Path) -> tokio::process::Command {
    let built = launch.command.as_std();
    let mut command = crate::exe::confined(program, &crate::exe::search_path(), home);
    command.args(built.get_args());
    for (name, value) in built.get_envs() {
        if let Some(value) = value {
            command.env(name, value);
        }
    }
    command.env("CODEX_HOME", home).env("DEV_HOME", home);
    command.into()
}

/// Run the agent to its end, taking in what it reports. Its last words on stderr
/// are the reason when it fails.
async fn follow(command: &mut tokio::process::Command, agent: &dyn Backend, said: &mut Said) -> Result<()> {
    let mut log = tempfile::tempfile()?;
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(log.try_clone()?)
        .kill_on_drop(true)
        .spawn()
        .with_context(|| format!("starting `{}`", agent.label()))?;
    let stdout = child.stdout.take().context("the agent has no output")?;
    let mut lines = BufReader::new(stdout).lines();
    let mut take = |line: String| agent.parse(&line).into_iter().for_each(|event| said.take(event));
    let status = loop {
        tokio::select! {
            line = lines.next_line() => match line? {
                Some(line) => take(line),
                None => break child.wait().await?,
            },
            status = child.wait() => break status?,
        }
    };
    let rest = async {
        while let Ok(Some(line)) = lines.next_line().await {
            take(line);
        }
    };
    let _ = tokio::time::timeout(LAST_WORDS, rest).await;
    if status.success() {
        return Ok(());
    }
    let mut words = Vec::new();
    log.rewind()?;
    log.read_to_end(&mut words)?;
    let last = String::from_utf8_lossy(&words);
    let last = last.lines().rev().find(|line| !line.trim().is_empty()).unwrap_or_default();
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
        answered(STREAM, body, pinned, limit).await
    }

    async fn answered(
        answer: &'static str,
        body: &str,
        pinned: Option<&str>,
        limit: Option<Duration>,
    ) -> Result<EvalTaskResult> {
        let home = codex(body);
        let (api, _) = endpoint(answer).await;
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
        run_task_agent(&task, BackendKind::Codex, Some(&Root::at(home.path())), to, "m", None, limit, &stamp).await
    }

    const CALL: &str = "python3 -c 'import os, urllib.request as u; e = os.environ; \
        u.urlopen(u.Request(e[\"HANZO_API_URL\"] + \"/v1/responses\", b\"{}\", \
        {\"Authorization\": \"Bearer \" + e[\"HANZO_USER_KEY\"]})).read()'";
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
    async fn an_answer_from_nobody_known_is_not_measured_when_the_model_is_pinned() {
        let answer = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
        let body = format!("{CALL}\necho done > answer.txt");
        let result = answered(answer, &body, Some("m"), None).await.expect("a result");
        assert_eq!(result.stamped.outcome, TaskOutcome::InfraError, "{result:?}");
        assert!(result.error.as_deref().is_some_and(|error| error.contains("which model")), "{:?}", result.error);
    }

    #[tokio::test]
    async fn an_agent_ends_when_it_ends_whatever_it_left_running() {
        let body = format!("{CALL}\nsleep 600 &\necho done > answer.txt\n{REPORT}");
        let result = run(&body, None, Some(Duration::from_secs(60))).await.expect("a result");
        assert_eq!(result.stamped.outcome, TaskOutcome::Pass, "{result:?}");
        assert!(result.error.is_none() && result.output_tokens == 3, "{result:?}");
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
            "{CALL}\nenv | grep -q withheld-credential && exit 3\n[ \"$CODEX_HOME\" = \"$HOME\" ] || exit 4\n[ -z \"$(ls -A \"$HOME\")\" ] || exit 5\n[ -z \"${{CARGO_MANIFEST_DIR+set}}\" ] || exit 6\necho done > answer.txt"
        );
        let result = run(&body, None, None).await.expect("a result");
        assert_eq!(result.stamped.outcome, TaskOutcome::Pass, "{result:?}");
    }
}
