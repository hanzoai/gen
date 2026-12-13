//! Universal cloud-linked process supervisor (`run_command`) and in-process
//! daemon session guard (`SessionLink`).
//!
//! Any local CLI subprocess (`hanzo run -- make test`, `hanzo engine serve`,
//! `hanzo bot`, `hanzo runner`, `hanzo chain`) or in-process server (`hanzo serve`,
//! `hanzo dev --serve`) registers on `/v1/agents/sessions` + `/v1/agent/targets`,
//! streams ANSI-stripped, secret-redacted `Kind::Log` chunks, and obeys remote
//! `pause`, `resume`, `stop`, and `message` commands from `/control`.

use anyhow::{Context, Result};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::{mpsc, watch};

use crate::context::Snapshot;
use crate::control::{self, Command};
use crate::event::{clamp, Kind, Status};
use crate::host::Host;
use crate::root::Root;
use crate::session::SessionClient;
use crate::stream::{cut, format_stderr_tail, how, interrupted, redact_tokens, strip_ansi, REASON_MAX};
use crate::target::{self, Beat};
use crate::{effective_link, links_target};

const LOG_BATCH_LINES: usize = 24;
const LOG_FLUSH_INTERVAL: Duration = Duration::from_millis(400);

pub struct ProcOpts {
    pub brand: String,
    pub root: Root,
    pub agent: String,
    pub title: String,
    pub program: PathBuf,
    pub args: Vec<String>,
    pub envs: Vec<(String, String)>,
    pub cwd: Option<PathBuf>,
    pub link: bool,
    pub no_link: bool,
    pub forward_local_stdin: bool,
}

/// Active cloud session + machine heartbeat + remote `/control` listener for
/// long-lived in-process Rust daemons (`hanzo serve`, `hanzo dev --serve`).
pub struct SessionLink {
    id: String,
    client: SessionClient,
    _beat: Beat,
    stop_poll: Arc<AtomicBool>,
    stop_rx: watch::Receiver<bool>,
    msg_rx: mpsc::Receiver<String>,
}

impl SessionLink {
    #[allow(clippy::too_many_arguments)]
    pub async fn start(
        host: Arc<dyn Host>,
        root: &Root,
        brand: &str,
        agent: &str,
        title: &str,
        cwd: &Path,
        link: bool,
        no_link: bool,
    ) -> Option<Self> {
        let profile = host.profile().await;
        let identity = host.account(brand).await.ok().flatten()?;
        if !effective_link(link, no_link, profile.link) {
            return None;
        }
        let client = SessionClient::new(&profile.api, &identity.token)
            .ok()?
            .with_org(profile.org.as_deref())
            .with_host(host.clone(), brand);
        let snapshot = Snapshot::capture(root, cwd, agent, None);
        let cwd_str = cwd.display().to_string();
        let reg = client
            .register(agent, title, &snapshot.host, &cwd_str)
            .await
            .ok()?;
        let id = reg.id;
        let _ = client.event(&id, Kind::Status, snapshot.context_payload(None)).await;
        let _ = client
            .event(
                &id,
                Kind::Status,
                json!({ "type": "progress", "phase": "running", "text": title }),
            )
            .await;

        let beat = target::beat(
            host,
            root,
            brand,
            &profile.api,
            &snapshot.machine_id,
            &snapshot.host,
        );
        let stop_poll = Arc::new(AtomicBool::new(false));
        let mut ctrl_rx = control::drain(client.clone(), id.clone(), stop_poll.clone());
        let (stop_tx, stop_rx) = watch::channel(false);
        let (msg_tx, msg_rx) = mpsc::channel(32);
        let ctrl_client = client.clone();
        let ctrl_id = id.clone();
        let ctrl_title = title.to_string();
        tokio::spawn(async move {
            while let Some(cmd) = ctrl_rx.recv().await {
                match cmd {
                    Command::Stop => {
                        let _ = stop_tx.send(true);
                        break;
                    }
                    Command::Pause => {
                        let _ = ctrl_client.set_status(&ctrl_id, Status::Paused).await;
                        let _ = ctrl_client
                            .event(
                                &ctrl_id,
                                Kind::Status,
                                json!({ "type": "progress", "phase": "blocked", "text": "Paused remotely" }),
                            )
                            .await;
                    }
                    Command::Resume => {
                        let _ = ctrl_client.set_status(&ctrl_id, Status::Running).await;
                        let _ = ctrl_client
                            .event(
                                &ctrl_id,
                                Kind::Status,
                                json!({ "type": "progress", "phase": "running", "text": ctrl_title }),
                            )
                            .await;
                    }
                    Command::Message(text) => {
                        let clean = redact_tokens(&strip_ansi(text.trim()));
                        if !clean.is_empty() {
                            let _ = ctrl_client
                                .event(&ctrl_id, Kind::Message, json!({ "role": "user", "text": clean }))
                                .await;
                            let _ = msg_tx.send(text).await;
                        }
                    }
                }
            }
        });

        Some(Self {
            id,
            client,
            _beat: beat,
            stop_poll,
            stop_rx,
            msg_rx,
        })
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub async fn wait_stop(&mut self) {
        while !*self.stop_rx.borrow_and_update() {
            if self.stop_rx.changed().await.is_err() {
                std::future::pending::<()>().await;
            }
        }
    }

    pub async fn recv_message(&mut self) -> Option<String> {
        self.msg_rx.recv().await
    }

    pub async fn log(&self, text: &str) {
        let clean = redact_tokens(&strip_ansi(text.trim()));
        if !clean.is_empty() {
            let _ = self
                .client
                .event(&self.id, Kind::Log, json!({ "type": "stdout", "text": clamp(clean) }))
                .await;
        }
    }

    pub async fn close(self, ok: bool, err_reason: Option<&str>) {
        self.stop_poll.store(true, Ordering::Relaxed);
        if ok {
            let _ = self.client.set_status(&self.id, Status::Done).await;
        } else {
            let why = err_reason.unwrap_or("process exited with an error");
            let _ = self.client.fail(&self.id, &cut(why, REASON_MAX)).await;
        }
    }
}

/// Run an arbitrary external command, linking it to Hanzo Cloud when signed in
/// (unless `no_link` is set), streaming redacted stdout/stderr logs, and obeying
/// remote `pause`, `resume`, `stop`, and `message` (piped to child `stdin`).
pub async fn run_command(host: Arc<dyn Host>, opts: ProcOpts) -> Result<i32> {
    let cwd = match &opts.cwd {
        Some(dir) => dir.clone(),
        None => std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
    };
    let profile = host.profile().await;
    let identity = host.account(&opts.brand).await.ok().flatten();
    let want_link = effective_link(opts.link, opts.no_link, profile.link);
    let bearer = identity.as_ref().map(|a| a.token.clone());

    let linked = if want_link {
        if let Some(tok) = bearer.as_deref() {
            match SessionClient::new(&profile.api, tok)
                .map(|c| c.with_org(profile.org.as_deref()).with_host(host.clone(), &opts.brand))
            {
                Ok(client) => {
                    let snapshot = Snapshot::capture(&opts.root, &cwd, &opts.agent, None);
                    let cwd_str = cwd.display().to_string();
                    match client
                        .register(&opts.agent, &opts.title, &snapshot.host, &cwd_str)
                        .await
                    {
                        Ok(reg) => {
                            let _ = client
                                .event(&reg.id, Kind::Status, snapshot.context_payload(None))
                                .await;
                            let _ = client
                                .event(
                                    &reg.id,
                                    Kind::Status,
                                    json!({ "type": "progress", "phase": "running", "text": opts.title }),
                                )
                                .await;
                            let beat = links_target(true, true).then(|| {
                                target::beat(
                                    host.clone(),
                                    &opts.root,
                                    &opts.brand,
                                    &profile.api,
                                    &snapshot.machine_id,
                                    &snapshot.host,
                                )
                            });
                            Some((client, reg.id, beat))
                        }
                        Err(e) => {
                            crate::warn(&format!(
                                "could not register cloud session ({}); running locally.",
                                crate::session::said(&e)
                            ));
                            None
                        }
                    }
                }
                Err(_) => None,
            }
        } else {
            if opts.link {
                crate::warn(&format!(
                    "{} with `hanzo auth login` to link this process. Running locally.",
                    crate::host::SIGNED_OUT
                ));
            }
            None
        }
    } else {
        None
    };

    let Some((client, session_id, _beat)) = linked else {
        let mut cmd = tokio::process::Command::new(&opts.program);
        cmd.args(&opts.args)
            .envs(opts.envs.iter().map(|(k, v)| (k.as_str(), v.as_str())))
            .current_dir(&cwd)
            .stdin(Stdio::inherit())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit());
        control::hear(&mut cmd);
        let mut relay = control::relay();
        let mut child = cmd
            .spawn()
            .with_context(|| format!("launching {}", opts.program.display()))?;
        relay.to(child.id());
        let status = child.wait().await.context("waiting for child process")?;
        drop(relay);
        return Ok(status.code().unwrap_or(1));
    };

    let mut cmd = tokio::process::Command::new(&opts.program);
    cmd.args(&opts.args)
        .envs(opts.envs.iter().map(|(k, v)| (k.as_str(), v.as_str())))
        .current_dir(&cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    control::hear(&mut cmd);

    let mut relay = control::relay();
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            let msg = format!("failed to launch {}: {e}", opts.program.display());
            let _ = client.fail(&session_id, &cut(&msg, REASON_MAX)).await;
            return Err(anyhow::anyhow!(msg));
        }
    };
    let pid = child.id();
    relay.to(pid);

    let child_stdin = child.stdin.take();
    let child_stdout = child.stdout.take();
    let child_stderr = child.stderr.take();

    let stdin_done = Arc::new(AtomicBool::new(false));
    let (stdin_tx, mut stdin_rx) = mpsc::channel::<Vec<u8>>(64);
    if let Some(mut sink) = child_stdin {
        tokio::spawn(async move {
            while let Some(bytes) = stdin_rx.recv().await {
                if sink.write_all(&bytes).await.is_err() || sink.flush().await.is_err() {
                    break;
                }
            }
        });
        if opts.forward_local_stdin {
            spawn_local_stdin_forwarder(stdin_tx.clone(), stdin_done.clone());
        }
    }

    let (log_tx, mut log_rx) = mpsc::channel::<(&'static str, String)>(256);
    let stdout_task = child_stdout.map(|out| spawn_pipe_tee(out, true, "stdout", log_tx.clone()));
    let stderr_task = child_stderr.map(|err| spawn_pipe_tee(err, false, "stderr", log_tx.clone()));
    drop(log_tx);

    let log_client = client.clone();
    let log_sid = session_id.clone();
    let log_flusher = tokio::spawn(async move {
        let mut pending: Vec<String> = Vec::new();
        let mut stream_tag = "stdout";
        let mut ticker = tokio::time::interval(LOG_FLUSH_INTERVAL);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                item = log_rx.recv() => {
                    match item {
                        Some((tag, line)) => {
                            if !pending.is_empty() && tag != stream_tag {
                                flush_logs(&log_client, &log_sid, stream_tag, &mut pending).await;
                            }
                            stream_tag = tag;
                            pending.push(line);
                            if pending.len() >= LOG_BATCH_LINES {
                                flush_logs(&log_client, &log_sid, stream_tag, &mut pending).await;
                            }
                        }
                        None => {
                            flush_logs(&log_client, &log_sid, stream_tag, &mut pending).await;
                            break;
                        }
                    }
                }
                _ = ticker.tick() => {
                    flush_logs(&log_client, &log_sid, stream_tag, &mut pending).await;
                }
            }
        }
    });

    let stop_poll = Arc::new(AtomicBool::new(false));
    let mut ctrl_rx = control::drain(client.clone(), session_id.clone(), stop_poll.clone());
    let mut stopped_remotely = false;

    let status = loop {
        tokio::select! {
            waited = child.wait() => break waited.context("waiting for child process")?,
            Some(cmd) = ctrl_rx.recv() => {
                match cmd {
                    Command::Stop => {
                        stopped_remotely = true;
                        #[cfg(unix)]
                        if let Some(p) = pid {
                            let _ = control::send(p, control::Signal::Term);
                        }
                        #[cfg(not(unix))]
                        {
                            let _ = child.start_kill();
                        }
                    }
                    Command::Pause => {
                        if let Some(p) = pid {
                            let _ = control::suspend(p, false);
                        }
                        let _ = client.set_status(&session_id, Status::Paused).await;
                        let _ = client.event(
                            &session_id,
                            Kind::Status,
                            json!({ "type": "progress", "phase": "blocked", "text": "Paused remotely" }),
                        ).await;
                    }
                    Command::Resume => {
                        if let Some(p) = pid {
                            let _ = control::suspend(p, true);
                        }
                        let _ = client.set_status(&session_id, Status::Running).await;
                        let _ = client.event(
                            &session_id,
                            Kind::Status,
                            json!({ "type": "progress", "phase": "running", "text": opts.title }),
                        ).await;
                    }
                    Command::Message(text) => {
                        let clean = redact_tokens(&strip_ansi(text.trim()));
                        if !clean.is_empty() {
                            let _ = client.event(
                                &session_id,
                                Kind::Message,
                                json!({ "role": "user", "text": clean }),
                            ).await;
                            let mut line = text;
                            if !line.ends_with('\n') {
                                line.push('\n');
                            }
                            let _ = stdin_tx.send(line.into_bytes()).await;
                        }
                    }
                }
            }
        }
    };

    drop(relay);
    stdin_done.store(true, Ordering::Relaxed);
    drop(stdin_tx);
    stop_poll.store(true, Ordering::Relaxed);

    if let Some(h) = stdout_task {
        let _ = h.await;
    }
    let stderr_tail = match stderr_task {
        Some(h) => h.await.ok().flatten(),
        None => None,
    };
    let _ = log_flusher.await;

    if stopped_remotely || status.success() || interrupted(&status) {
        let _ = client.set_status(&session_id, Status::Done).await;
        return Ok(if stopped_remotely { 0 } else { status.code().unwrap_or(0) });
    }

    let how_str = how(&status).unwrap_or_else(|| "exited with an error".to_string());
    let reason = match stderr_tail {
        Some(tail) => format!("{} {}: {}", opts.agent, how_str, tail),
        None => format!("{} {}", opts.agent, how_str),
    };
    let _ = client.fail(&session_id, &cut(&reason, REASON_MAX)).await;
    Ok(status.code().unwrap_or(1))
}

#[cfg(unix)]
fn spawn_local_stdin_forwarder(tx: mpsc::Sender<Vec<u8>>, done: Arc<AtomicBool>) {
    std::thread::spawn(move || {
        let dup_raw = unsafe { libc::dup(libc::STDIN_FILENO) };
        if dup_raw < 0 {
            return;
        }
        let mut buf = [0u8; 1024];
        while !done.load(Ordering::Relaxed) {
            let mut pfd = libc::pollfd {
                fd: dup_raw,
                events: libc::POLLIN,
                revents: 0,
            };
            let rc = unsafe { libc::poll(&mut pfd, 1, 150) };
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                break;
            }
            if rc == 0 {
                continue;
            }
            if (pfd.revents & libc::POLLIN) != 0 {
                let n = unsafe { libc::read(dup_raw, buf.as_mut_ptr().cast(), buf.len()) };
                if n <= 0 {
                    break;
                }
                if tx.blocking_send(buf[..n as usize].to_vec()).is_err() {
                    break;
                }
            } else if (pfd.revents & (libc::POLLHUP | libc::POLLERR | libc::POLLNVAL)) != 0 {
                break;
            }
        }
        unsafe {
            libc::close(dup_raw);
        }
    });
}

#[cfg(not(unix))]
fn spawn_local_stdin_forwarder(tx: mpsc::Sender<Vec<u8>>, done: Arc<AtomicBool>) {
    std::thread::spawn(move || {
        use std::io::Read;
        let mut stdin = std::io::stdin();
        let mut buf = [0u8; 1024];
        while !done.load(Ordering::Relaxed) {
            match stdin.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if tx.blocking_send(buf[..n].to_vec()).is_err() {
                        break;
                    }
                }
            }
        }
    });
}

async fn flush_logs(
    client: &SessionClient,
    session_id: &str,
    stream_tag: &str,
    pending: &mut Vec<String>,
) {
    if pending.is_empty() {
        return;
    }
    let joined = clamp(pending.drain(..).collect::<Vec<_>>().join("\n"));
    let _ = client
        .event(session_id, Kind::Log, json!({ "type": stream_tag, "text": joined }))
        .await;
}

fn spawn_pipe_tee<R: tokio::io::AsyncRead + Unpin + Send + 'static>(
    mut reader: R,
    to_stdout: bool,
    tag: &'static str,
    log_tx: mpsc::Sender<(&'static str, String)>,
) -> tokio::task::JoinHandle<Option<String>> {
    tokio::spawn(async move {
        let mut tail_raw: Vec<u8> = Vec::new();
        let mut line_buf: Vec<u8> = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            match reader.read(&mut chunk).await {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let slice = &chunk[..n];
                    if to_stdout {
                        let _ = tokio::io::stdout().write_all(slice).await;
                        let _ = tokio::io::stdout().flush().await;
                    } else {
                        let _ = tokio::io::stderr().write_all(slice).await;
                        let _ = tokio::io::stderr().flush().await;
                    }
                    if !to_stdout {
                        tail_raw.extend_from_slice(slice);
                        if tail_raw.len() > 4096 {
                            let drop_n = tail_raw.len() - 4096;
                            tail_raw.drain(..drop_n);
                        }
                    }
                    line_buf.extend_from_slice(slice);
                    while let Some(nl) = line_buf.iter().position(|&b| b == b'\n') {
                        let raw_line: Vec<u8> = line_buf.drain(..=nl).collect();
                        let s = strip_ansi(&String::from_utf8_lossy(&raw_line));
                        let clean = redact_tokens(s.trim_end());
                        if !clean.is_empty() {
                            let _ = log_tx.try_send((tag, clean));
                        }
                    }
                    if line_buf.len() > 64 * 1024 {
                        line_buf.clear();
                    }
                }
            }
        }
        if !line_buf.is_empty() {
            let s = strip_ansi(&String::from_utf8_lossy(&line_buf));
            let clean = redact_tokens(s.trim_end());
            if !clean.is_empty() {
                let _ = log_tx.send((tag, clean)).await;
            }
        }
        if to_stdout {
            None
        } else {
            format_stderr_tail(&tail_raw)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::{Account, Pending, Profile, Provider};
    use crate::testmock::MockCloud;

    struct FakeHost {
        api: String,
        token: Option<String>,
    }

    impl Host for FakeHost {
        fn profile(&self) -> Pending<'_, Profile> {
            let api = self.api.clone();
            Box::pin(async move {
                Profile {
                    api,
                    local: true,
                    link: true,
                    theme: "auto".into(),
                    org: None,
                    provider: None,
                    identities: Vec::new(),
                }
            })
        }

        fn account<'a>(&'a self, _brand: &'a str) -> Pending<'a, Result<Option<Account>>> {
            let tok = self.token.clone();
            Box::pin(async move {
                Ok(tok.map(|token| Account {
                    owner: "hanzo".into(),
                    name: "dev".into(),
                    token,
                }))
            })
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
            _sessions: &'a [String],
        ) -> Pending<'a, std::result::Result<serde_json::Value, String>> {
            Box::pin(async { Err("none".into()) })
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn run_command_streams_redacted_logs_accepts_remote_stdin_and_finishes_done() {
        let mock = MockCloud::start_with_control(&[(1, "message", "hello-from-cloud")]).await;
        let host = Arc::new(FakeHost {
            api: mock.base_url(),
            token: Some("TOK".into()),
        });
        let root = crate::root::scratch();

        let code = run_command(
            host,
            ProcOpts {
                brand: "hanzo".into(),
                root,
                agent: "process".into(),
                title: "make test".into(),
                program: PathBuf::from("/bin/sh"),
                args: vec![
                    "-c".into(),
                    "read line; echo \"got:$line token:hk-1234567890abcdef\"".into(),
                ],
                envs: Vec::new(),
                cwd: None,
                link: true,
                no_link: false,
                forward_local_stdin: false,
            },
        )
        .await
        .unwrap();
        assert_eq!(code, 0);

        let reqs = mock.requests();
        assert!(reqs.iter().any(|r| r.method == "POST" && r.path == "/v1/agents/sessions"));
        assert!(reqs.iter().any(|r| {
            r.path.ends_with("/events")
                && r.json()["kind"] == "log"
                && r.json()["payload"]["text"]
                    .as_str()
                    .is_some_and(|t| t.contains("got:hello-from-cloud") && t.contains("<redacted>") && !t.contains("hk-123"))
        }));
        assert!(reqs.iter().any(|r| {
            r.method == "PATCH"
                && r.path == "/v1/agents/sessions/sess_mock"
                && r.json()["status"] == "done"
        }));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn run_command_obeys_remote_stop_and_finalizes_done() {
        let mock = MockCloud::start_with_control(&[(1, "stop", "")]).await;
        let host = Arc::new(FakeHost {
            api: mock.base_url(),
            token: Some("TOK".into()),
        });
        let root = crate::root::scratch();

        let code = run_command(
            host,
            ProcOpts {
                brand: "hanzo".into(),
                root,
                agent: "process".into(),
                title: "sleep 60".into(),
                program: PathBuf::from("/bin/sleep"),
                args: vec!["60".into()],
                envs: Vec::new(),
                cwd: None,
                link: true,
                no_link: false,
                forward_local_stdin: false,
            },
        )
        .await
        .unwrap();
        assert_eq!(code, 0);

        let reqs = mock.requests();
        assert!(reqs.iter().any(|r| {
            r.method == "PATCH"
                && r.path == "/v1/agents/sessions/sess_mock"
                && r.json()["status"] == "done"
        }));
    }

    #[tokio::test]
    async fn session_link_registers_and_signals_remote_stop() {
        let mock = MockCloud::start_with_control(&[(1, "stop", "")]).await;
        let host = Arc::new(FakeHost {
            api: mock.base_url(),
            token: Some("TOK".into()),
        });
        let root = crate::root::scratch();
        let cwd = std::env::current_dir().unwrap();

        let mut link = SessionLink::start(
            host,
            &root,
            "hanzo",
            "serve",
            "hanzo serve :8080",
            &cwd,
            true,
            false,
        )
        .await
        .expect("linked");
        tokio::time::timeout(Duration::from_secs(5), link.wait_stop())
            .await
            .expect("remote stop received");
        link.close(true, None).await;

        let reqs = mock.requests();
        assert!(reqs.iter().any(|r| {
            r.method == "PATCH"
                && r.path == "/v1/agents/sessions/sess_mock"
                && r.json()["status"] == "done"
        }));
    }
}
