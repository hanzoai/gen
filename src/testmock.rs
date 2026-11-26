//! A tiny in-process HTTP mock of cloud's `/v1/agents/sessions` control plane,
//! used to prove the session client + orchestration end-to-end without a live
//! cloud. Hand-rolled over TCP (same approach as `iam::oauth`'s loopback test)
//! so no test-only HTTP dependency is pulled in.

#![cfg(test)]

use serde_json::Value;
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// One request the mock observed, captured for assertions.
#[derive(Debug, Clone)]
pub struct Recorded {
    pub at: std::time::Instant,
    pub method: String,
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: String,
}

impl Recorded {
    /// Case-insensitive header lookup.
    pub fn header(&self, name: &str) -> Option<String> {
        let name = name.to_ascii_lowercase();
        self.headers
            .iter()
            .find(|(k, _)| k.to_ascii_lowercase() == name)
            .map(|(_, v)| v.clone())
    }

    pub fn json(&self) -> Value {
        serde_json::from_str(&self.body).unwrap_or(Value::Null)
    }
}

#[derive(Clone)]
struct Config {
    /// If set, every request gets this status (to prove non-2xx handling).
    force_status: Option<u16>,
    /// Status string returned by GET /v1/agents/sessions/:id.
    get_status: String,
    /// When true, GET/PATCH on a target id returns 404 (target gone / other org),
    /// so the run-target sync's register fallback can be proven.
    targets_missing: bool,
    /// If set, GET /v1/agents/sessions/:id returns this status while register
    /// still succeeds — the shape of a real 403 (another org), 404 (gone) or 5xx.
    session_get_code: Option<u16>,
    /// Steering commands this mock hands back on the control drain, as
    /// `(seq, command, message)`. A drain returns those with `seq > after`,
    /// oldest first — the same cursor contract as cloud's `drainControl`.
    control: Vec<(i64, String, String)>,
    /// The ONE session id this mock admits to owning. `None` means "every id is
    /// ours" (the ordinary single-tenant fixture). `Some(id)` makes every OTHER
    /// id a 404 on both the detail read and the control drain — which is exactly
    /// what cloud does for a session belonging to another org, and what the
    /// cross-org test needs in order to be adversarial rather than decorative.
    owned: Option<String>,
    /// Withhold the control queue for this many polls before serving it. Real
    /// steering races the backend's start-up: a command that lands before the
    /// backend has disclosed its session id is applied to a run with no resume
    /// handle. Both orderings are legitimate and both are exercised — this knob
    /// pins WHICH one a given test asserts, so the suite cannot pass or fail on
    /// scheduler luck.
    control_delay_polls: usize,
    /// Polls observed so far, shared across connections.
    polls: Arc<std::sync::atomic::AtomicUsize>,
    /// The body `GET /v1/tool/kit` answers. `None` is a cloud that serves no kit
    /// yet: a 404, as any unregistered `/v1` route is.
    kit: Option<String>,
    /// Optional `GET /api/skills?search=...` JSON payload (`None` => 404).
    hanzoskills_api: Option<String>,
    /// Optional `GET /search.json` JSON payload (`None` => 404).
    hanzoskills_index: Option<String>,
    /// Optional `GET /skills/<slug>/SKILL.md` documents.
    hanzoskills_docs: Vec<(String, String)>,
    routed_runs: Arc<Mutex<std::collections::VecDeque<crate::runner::RoutedRun>>>,
    key_mints: Arc<std::sync::atomic::AtomicUsize>,
    reject_first_key: bool,
    /// Every routed-run claim answers 403, whatever key it carries.
    refuse_claims: bool,
    /// Optional server-side long-poll hold on `/claim` before answering.
    claim_hold: std::time::Duration,
    /// Answer 503 to the requests whose position is `true`, then serve normally
    /// past the end: a cloud that is ready except for the moments named here.
    refuse_schedule: Vec<bool>,
    /// The position of the next request in the schedule, shared across connections.
    refused: Arc<std::sync::atomic::AtomicUsize>,
    /// The folders every target answer carries as granted; a test changes them
    /// with [`MockCloud::grant`].
    folders: Arc<Mutex<Vec<String>>>,
}

/// The ordinary control plane: everything succeeds. Each constructor below
/// states ONLY the one thing it varies.
impl Default for Config {
    fn default() -> Self {
        Config {
            force_status: None,
            get_status: "paused".into(),
            targets_missing: false,
            session_get_code: None,
            control: Vec::new(),
            owned: None,
            control_delay_polls: 0,
            polls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            kit: None,
            hanzoskills_api: None,
            hanzoskills_index: None,
            hanzoskills_docs: Vec::new(),
            routed_runs: Arc::new(Mutex::new(std::collections::VecDeque::new())),
            key_mints: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            reject_first_key: false,
            refuse_claims: false,
            claim_hold: std::time::Duration::ZERO,
            refuse_schedule: Vec::new(),
            refused: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            folders: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

pub struct MockCloud {
    port: u16,
    requests: Arc<Mutex<Vec<Recorded>>>,
    folders: Arc<Mutex<Vec<String>>>,
    routed_runs: Arc<Mutex<std::collections::VecDeque<crate::runner::RoutedRun>>>,
}

impl MockCloud {
    pub async fn start() -> MockCloud {
        Self::with(Config::default()).await
    }

    /// A mock whose GET returns the given session status (resume tests).
    pub async fn start_get_status(status: &str) -> MockCloud {
        Self::with(Config { get_status: status.into(), ..Config::default() }).await
    }

    /// A mock that answers every request with `code` (error-path tests).
    pub async fn start_status(code: u16) -> MockCloud {
        Self::with(Config { force_status: Some(code), ..Config::default() }).await
    }

    /// A mock that 404s a target by id (register still works) — proves the
    /// run-target sync heartbeat→register fallback.
    pub async fn start_target_missing() -> MockCloud {
        Self::with(Config { targets_missing: true, ..Config::default() }).await
    }

    /// A mock that answers 503 to its first `n` requests and then serves normally:
    /// a cloud that is briefly not ready. Exactly the schedule of `n` refusals.
    pub async fn start_refusing_first(n: usize) -> MockCloud {
        Self::start_refusing(&vec![true; n]).await
    }

    /// A mock that answers 503 at each position that is `true` and serves every
    /// other request — and everything past the end of the schedule. Bursts can be
    /// placed on the turns a test means them for, instead of only at the start.
    pub async fn start_refusing(schedule: &[bool]) -> MockCloud {
        Self::with(Config { refuse_schedule: schedule.to_vec(), ..Config::default() }).await
    }

    /// A mock that fails GET on a session id with `code` while register still
    /// works: exactly what the CLI sees for another org's session (403), a
    /// deleted one (404), or a control-plane blip (5xx).
    pub async fn start_session_get_failing(code: u16) -> MockCloud {
        Self::with(Config { session_get_code: Some(code), ..Config::default() }).await
    }

    /// A mock whose control drain hands back `cmds` as `(seq, command, message)`.
    pub async fn start_with_control(cmds: &[(i64, &str, &str)]) -> MockCloud {
        let control =
            cmds.iter().map(|(s, c, m)| (*s, (*c).to_string(), (*m).to_string())).collect();
        Self::with(Config { control, ..Config::default() }).await
    }

    /// A mock that withholds `cmds` until after `delay` polls — so the backend
    /// has certainly disclosed its session id before the command lands.
    pub async fn start_with_delayed_control(delay: usize, cmds: &[(i64, &str, &str)]) -> MockCloud {
        let control =
            cmds.iter().map(|(s, c, m)| (*s, (*c).to_string(), (*m).to_string())).collect();
        Self::with(Config { control, control_delay_polls: delay, ..Config::default() }).await
    }

    /// A mock that owns exactly ONE session id and 404s every other — cloud's
    /// cross-org behaviour, so a poller aimed at a foreign session gets nothing
    /// but a refusal.
    pub async fn start_org_scoped(owner: &str, cmds: &[(i64, &str, &str)]) -> MockCloud {
        let control =
            cmds.iter().map(|(s, c, m)| (*s, (*c).to_string(), (*m).to_string())).collect();
        Self::with(Config { control, owned: Some(owner.to_string()), ..Config::default() }).await
    }

    /// A cloud serving `kit` at `GET /v1/tool/kit`, and an MCP server at
    /// `POST /v1/mcp` that answers only a caller with a bearer.
    pub async fn start_kit(kit: &str) -> MockCloud {
        Self::with(Config { kit: Some(kit.to_string()), ..Config::default() }).await
    }

    /// A mock `hanzoskills` REST server answering `GET /api/skills?search=...`.
    pub async fn start_hanzoskills_api(api_body: &str, docs: &[(&str, &str)]) -> MockCloud {
        Self::with(Config {
            hanzoskills_api: Some(api_body.to_string()),
            hanzoskills_docs: docs.iter().map(|(k, v)| ((*k).to_string(), (*v).to_string())).collect(),
            ..Config::default()
        })
        .await
    }

    /// A mock `hanzoskills.com` static site (`GET /search.json` + `/skills/<slug>/SKILL.md`),
    /// optionally paired with an org kit (`GET /v1/tool/kit`).
    pub async fn start_hanzoskills_site(
        kit: Option<&str>,
        search_json: &str,
        docs: &[(&str, &str)],
    ) -> MockCloud {
        Self::with(Config {
            kit: kit.map(String::from),
            hanzoskills_index: Some(search_json.to_string()),
            hanzoskills_docs: docs.iter().map(|(k, v)| ((*k).to_string(), (*v).to_string())).collect(),
            ..Config::default()
        })
        .await
    }

    async fn with(cfg: Config) -> MockCloud {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let reqs = requests.clone();
        let folders = cfg.folders.clone();
        let routed_runs = cfg.routed_runs.clone();
        tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else { break };
                let reqs = reqs.clone();
                let cfg = cfg.clone();
                tokio::spawn(async move { serve_conn(stream, reqs, cfg).await });
            }
        });
        MockCloud { port, requests, folders, routed_runs }
    }


    /// A mock serving routed-run key minting, long-poll claim, and completion report.
    pub async fn start_with_routed_runs(
        runs: Vec<crate::runner::RoutedRun>,
        reject_first_key: bool,
    ) -> MockCloud {
        Self::with(Config {
            routed_runs: Arc::new(Mutex::new(runs.into())),
            reject_first_key,
            ..Config::default()
        })
        .await
    }

    /// A mock whose claim endpoint answers 403 every time, though key minting succeeds.
    pub async fn start_refusing_claims() -> MockCloud {
        Self::with(Config { refuse_claims: true, ..Config::default() }).await
    }

    /// A mock whose claim endpoint holds each poll for `hold` before answering 204.
    pub async fn start_holding_claims(hold: std::time::Duration) -> MockCloud {
        Self::with(Config { claim_hold: hold, ..Config::default() }).await
    }

    pub fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    pub fn requests(&self) -> Vec<Recorded> {
        self.requests.lock().unwrap().clone()
    }

    /// Queue a routed run for the runner's next claim.
    pub fn queue(&self, run: crate::runner::RoutedRun) {
        self.routed_runs.lock().unwrap().push_back(run);
    }

    /// Set the folders the machine's owner has granted, as the next target answer says.
    pub fn grant(&self, folders: &[&str]) {
        *self.folders.lock().unwrap() = folders.iter().map(|f| f.to_string()).collect();
    }
}

async fn serve_conn(
    mut stream: tokio::net::TcpStream,
    reqs: Arc<Mutex<Vec<Recorded>>>,
    cfg: Config,
) {
    let mut buf: Vec<u8> = Vec::new();
    loop {
        // Read until we have a full header block.
        let head_end = loop {
            if let Some(pos) = find(&buf, b"\r\n\r\n") {
                break pos;
            }
            let mut chunk = [0u8; 4096];
            match stream.read(&mut chunk).await {
                Ok(0) => return,
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
                Err(_) => return,
            }
        };

        let header_text = String::from_utf8_lossy(&buf[..head_end]).to_string();
        let mut lines = header_text.split("\r\n");
        let request_line = lines.next().unwrap_or_default().to_string();
        let mut parts = request_line.split_whitespace();
        let method = parts.next().unwrap_or_default().to_string();
        let path = parts.next().unwrap_or_default().to_string();

        let mut headers = Vec::new();
        let mut content_length = 0usize;
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                let k = k.trim().to_string();
                let v = v.trim().to_string();
                if k.eq_ignore_ascii_case("content-length") {
                    content_length = v.parse().unwrap_or(0);
                }
                headers.push((k, v));
            }
        }

        // Read the body (exactly content_length bytes past the header block).
        let body_start = head_end + 4;
        while buf.len() < body_start + content_length {
            let mut chunk = [0u8; 4096];
            match stream.read(&mut chunk).await {
                Ok(0) => break,
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
                Err(_) => return,
            }
        }
        let body = String::from_utf8_lossy(&buf[body_start..(body_start + content_length).min(buf.len())])
            .to_string();

        let bearer = headers
            .iter()
            .any(|(k, v)| k.eq_ignore_ascii_case("authorization") && v.starts_with("Bearer ") && v.len() > 7);
        reqs.lock().unwrap().push(Recorded {
            at: std::time::Instant::now(),
            method: method.clone(),
            path: path.clone(),
            headers,
            body,
        });

        let claim_key = reqs
            .lock()
            .unwrap()
            .last()
            .and_then(|r| r.header("x-target-key"));
        if method == "POST" && path.ends_with("/claim") && !cfg.claim_hold.is_zero() {
            tokio::time::sleep(cfg.claim_hold).await;
        }
        let (status, payload) = respond(&cfg, &method, &path, bearer, claim_key.as_deref());
        let resp = format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{payload}",
            payload.len()
        );
        if stream.write_all(resp.as_bytes()).await.is_err() {
            return;
        }
        let _ = stream.flush().await;

        // Drop the consumed request; keep any pipelined remainder.
        let consumed = body_start + content_length;
        buf.drain(..consumed.min(buf.len()));
    }
}

fn respond(cfg: &Config, method: &str, path: &str, bearer: bool, claim_key: Option<&str>) -> (String, String) {
    if let Some(code) = cfg.force_status {
        return (format!("{code} Error"), r#"{"error":"forced"}"#.to_string());
    }
    // Past the end of the schedule, a position is served normally: a short
    // schedule names a burst, not a cloud that never recovers.
    if cfg
        .refuse_schedule
        .get(cfg.refused.fetch_add(1, std::sync::atomic::Ordering::SeqCst))
        .copied()
        .unwrap_or(false)
    {
        return ("503 Service Unavailable".into(), r#"{"error":"not ready"}"#.to_string());
    }
    // The org's kit, as the caller reads it.
    if method == "GET" && path == "/v1/tool/kit" {
        return match &cfg.kit {
            Some(body) => ("200 OK".into(), body.clone()),
            None => ("404 Not Found".into(), r#"{"error":"not found"}"#.to_string()),
        };
    }
    // hanzoskills REST search endpoint (`GET /api/skills?search=...`).
    if method == "GET" && (path == "/api/skills" || path.starts_with("/api/skills?")) {
        return match &cfg.hanzoskills_api {
            Some(body) => ("200 OK".into(), body.clone()),
            None => ("404 Not Found".into(), r#"{"error":"not found"}"#.to_string()),
        };
    }
    // hanzoskills.com Tier-1 static search index (`GET /search.json`).
    if method == "GET" && path == "/search.json" {
        return match &cfg.hanzoskills_index {
            Some(body) => ("200 OK".into(), body.clone()),
            None => ("404 Not Found".into(), r#"{"error":"not found"}"#.to_string()),
        };
    }
    // hanzoskills.com Tier-2 skill markdown (`GET /skills/<slug>/SKILL.md`).
    if method == "GET" && path.starts_with("/skills/") && path.ends_with("/SKILL.md") {
        let slug = path.trim_start_matches("/skills/").trim_end_matches("/SKILL.md");
        return match cfg.hanzoskills_docs.iter().find(|(k, _)| k == slug) {
            Some((_, md)) => ("200 OK".into(), md.clone()),
            None => ("404 Not Found".into(), r#"{"error":"not found"}"#.to_string()),
        };
    }
    // The caller's MCP server: an `initialize` answered for a bearer, refused
    // without one, the way the edge challenges an anonymous call.
    if method == "POST" && path == "/v1/mcp" {
        if !bearer {
            return ("401 Unauthorized".into(), r#"{"error":"a bearer is required"}"#.to_string());
        }
        return (
            "200 OK".into(),
            r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-06-18","capabilities":{"tools":{}},"serverInfo":{"name":"mock","version":"0"}}}"#.to_string(),
        );
    }
    // register -> 201 with a minted id
    if method == "POST" && path == "/v1/agents/sessions" {
        let id = "sess_mock";
        return (
            "201 Created".into(),
            format!(r#"{{"id":"{id}","rootSessionId":"{id}","status":"running"}}"#),
        );
    }
    // run-target register (upsert-by-host) -> a targetView with an id.
    let folders = serde_json::to_string(&*cfg.folders.lock().unwrap()).unwrap();
    if method == "POST" && path == "/v1/agent/targets" {
        return (
            "201 Created".into(),
            format!(r#"{{"id":"tgt_mock","label":"evo","kind":"gpu","status":"online","sessions":0,"running":0,"folders":{folders}}}"#),
        );
    }
    // target claim-key mint -> 200 {"targetId", "claimKey"}
    if method == "POST" && path.starts_with("/v1/agent/targets/") && path.ends_with("/key") {
        let id = path.trim_start_matches("/v1/agent/targets/").trim_end_matches("/key");
        let n = cfg.key_mints.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let key = if cfg.reject_first_key && n == 0 { "ck_stale" } else { "ck_fresh" };
        return (
            "200 OK".into(),
            format!(r#"{{"targetId":"{id}","claimKey":"{key}"}}"#),
        );
    }
    // target routed-run claim -> 403 on wrong key, 200 on queued run, 204 when empty
    if method == "POST" && path.starts_with("/v1/agent/targets/") && path.ends_with("/claim") {
        if cfg.refuse_claims || claim_key != Some("ck_fresh") {
            return ("403 Forbidden".into(), r#"{"error":"forbidden"}"#.to_string());
        }
        if let Some(run) = cfg.routed_runs.lock().unwrap().pop_front() {
            return ("200 OK".into(), serde_json::to_string(&run).unwrap());
        }
        return ("204 No Content".into(), String::new());
    }
    // target routed-run report -> 403 on wrong key, else 200 {"delivered": true}
    if method == "POST" && path.starts_with("/v1/agent/targets/") && path.contains("/runs/") && path.ends_with("/report") {
        if claim_key != Some("ck_fresh") {
            return ("403 Forbidden".into(), r#"{"error":"forbidden"}"#.to_string());
        }
        return ("200 OK".into(), r#"{"delivered":true}"#.to_string());
    }
    // target folder grants -> 200 {"folders":[{"folder":...,"grantedBy":...,"grantedAt":...}]}
    if method == "GET" && path.starts_with("/v1/agent/targets/") && path.ends_with("/folders") {
        let items: Vec<Value> = cfg
            .folders
            .lock()
            .unwrap()
            .iter()
            .map(|f| {
                serde_json::json!({
                    "folder": f,
                    "grantedBy": "mock",
                    "grantedAt": "2026-11-25T00:00:00Z"
                })
            })
            .collect();
        return ("200 OK".into(), serde_json::json!({ "folders": items }).to_string());
    }
    // run-target detail / heartbeat -> 404 when the target is "gone", else echo id.
    if (method == "PATCH" || method == "GET") && path.starts_with("/v1/agent/targets/") {
        if cfg.targets_missing {
            return ("404 Not Found".into(), r#"{"error":"target not found"}"#.to_string());
        }
        let id = path.trim_start_matches("/v1/agent/targets/");
        return (
            "200 OK".into(),
            format!(r#"{{"id":"{id}","label":"evo","kind":"gpu","status":"online","sessions":0,"running":0,"folders":{folders}}}"#),
        );
    }
    // Control drain -> the commands newer than ?after=, oldest first, plus the
    // cursor to poll from next. MUST precede the detail branch below: this path
    // also starts with "/v1/agents/sessions/".
    if method == "GET" && path.contains("/control") && path.starts_with("/v1/agents/sessions/") {
        let (target, query) = path.split_once('?').unwrap_or((path, ""));
        let id = target
            .trim_start_matches("/v1/agents/sessions/")
            .trim_end_matches("/control");
        // Org scoping: a session this tenant does not own is a 404 — never a 200
        // carrying another org's commands.
        if let Some(owner) = &cfg.owned {
            if owner != id {
                return ("404 Not Found".into(), r#"{"error":"session not found"}"#.to_string());
            }
        }
        // Withhold the queue for the configured number of polls.
        let seen = cfg.polls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let after_raw: i64 = query
            .split('&')
            .find_map(|kv| kv.strip_prefix("after="))
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        if seen < cfg.control_delay_polls {
            return ("200 OK".into(), format!(r#"{{"commands":[],"cursor":{after_raw}}}"#));
        }
        let after: i64 = query
            .split('&')
            .find_map(|kv| kv.strip_prefix("after="))
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let mut cursor = after;
        let mut items: Vec<String> = Vec::new();
        for (seq, command, message) in cfg.control.iter().filter(|(s, _, _)| *s > after) {
            cursor = cursor.max(*seq);
            items.push(format!(
                r#"{{"seq":{seq},"command":"{command}","message":"{message}"}}"#
            ));
        }
        return (
            "200 OK".into(),
            format!(r#"{{"commands":[{}],"cursor":{cursor}}}"#, items.join(",")),
        );
    }
    // GET detail -> configured status
    if method == "GET" && path.starts_with("/v1/agents/sessions/") {
        // Same org gate as the drain: a foreign id is never readable.
        if let Some(owner) = &cfg.owned {
            let id = path.trim_start_matches("/v1/agents/sessions/");
            if owner != id {
                return ("404 Not Found".into(), r#"{"error":"session not found"}"#.to_string());
            }
        }
        if let Some(code) = cfg.session_get_code {
            let line = match code {
                403 => "403 Forbidden",
                404 => "404 Not Found",
                _ => "500 Internal Server Error",
            };
            return (line.into(), r#"{"error":"refused"}"#.to_string());
        }
        let id = path.trim_start_matches("/v1/agents/sessions/");
        return (
            "200 OK".into(),
            format!(
                r#"{{"id":"{id}","status":"{}","rootSessionId":"{id}"}}"#,
                cfg.get_status
            ),
        );
    }
    // ---- the KMS secret plane: /v1/kms/orgs/{org}/secrets ------------------
    // Enough shape to prove the wire contract (org in path, bearer, env in
    // query, value out of argv); the real store is cloud's.
    if let Some(rest) = kms_secrets(path) {
        let (target, query) = match rest.split_once('?') {
            Some((t, q)) => (t, q),
            None => (rest, ""),
        };
        let env = query
            .split('&')
            .find_map(|kv| kv.strip_prefix("env="))
            .unwrap_or("default")
            .to_string();
        if method == "POST" {
            return ("200 OK".into(), r#"{"stored":true,"name":"mock","env":"prod"}"#.to_string());
        }
        if method == "DELETE" {
            return ("200 OK".into(), r#"{"deleted":true,"name":"mock","env":"prod"}"#.to_string());
        }
        if target.is_empty() {
            // list: metadata only — this response CANNOT carry a value.
            return (
                "200 OK".into(),
                format!(
                    r#"{{"secrets":[{{"path":"/orgs/hanzo","name":"DB","env":"{env}","version":1}},{{"path":"/orgs/hanzo/ci","name":"TOKEN","env":"{env}","version":2}}],"total":2}}"#
                ),
            );
        }
        let name = target.rsplit('/').next().unwrap_or(target);
        return (
            "200 OK".into(),
            format!(r#"{{"name":"{name}","env":"{env}","value":"s3cr3t"}}"#),
        );
    }

    // ---- the money plane -------------------------------------------------
    // GET balance -> the {balance,holds,available} CENTS wire cloud answers
    // (clients/billing/billing.go `balance`; co-resident it carries no currency).
    if method == "GET" && path.starts_with("/v1/billing/balance") {
        return (
            "200 OK".into(),
            r#"{"balance":125000,"holds":0,"available":125000}"#.to_string(),
        );
    }
    // events -> 201, patch/control -> 200
    if method == "POST" && path.ends_with("/events") {
        return ("201 Created".into(), r#"{"id":"evt_mock"}"#.to_string());
    }
    ("200 OK".into(), "{}".to_string())
}

/// The `secrets` sub-path (+ query) of a /v1/kms/orgs/{org}/secrets route, or
/// None when the path is not one. Mirrors the route's own shape so a request
/// that misses the org segment simply does not match.
fn kms_secrets(path: &str) -> Option<&str> {
    let rest = path.strip_prefix("/v1/kms/orgs/")?;
    let (_org, rest) = rest.split_once('/')?;
    let rest = rest.strip_prefix("secrets")?;
    Some(rest.strip_prefix('/').unwrap_or(rest))
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}
