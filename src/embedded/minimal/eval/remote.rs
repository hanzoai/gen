//! `hanzo eval run <benchmark> --model <m>` and `hanzo eval show <id>`: the whole
//! client of the cloud's scored runs.
//!
//! A score is made by the cloud and read here. `run` names a benchmark and a
//! model, and the server picks the items, dispatches them, grades them with the
//! grader it pinned, and writes the result to the ledger. Nothing on this side
//! computes, takes or files a score, an item, an answer or a time: the request
//! has the six fields below and no other, and an argument that would carry one is
//! refused as an unknown argument.
//!
//!   POST /v1/eval/runs      {benchmark, model, arms?, n?, candidate?, hypothesis?}  -> 202 {id, status, ...}
//!   GET  /v1/eval/runs/{id} the run as the server holds it
//!
//! `model` is the matched baseline arm (a); `arms` are catalog model names, the first that is not
//! `model` the contrast arm (b) and the rest ablations. The server's route table picks who serves each. `--wait` polls
//! the second until the run is `done`, `partial` or `failed`. A refusal (401, 404, 501, ...) prints
//! the server's reason and nothing else.

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Map, Value};
use std::time::Duration;

use super::cloud::{check_cloud_egress_env, resolve_cloud_auth};

const RUNS: &str = "/v1/eval/runs";
const TERMINAL: [&str; 3] = ["done", "partial", "failed"];
const POLL: Duration = Duration::from_secs(3);
/// Consecutive failed polls (connection, 429, 5xx) before the wait gives up. It bounds a
/// dead server, never how long a run may take.
const FLAKY: u32 = 8;

/// What a caller may say about a run, and all of it: which benchmark, which models, how many
/// items (never which), and the ids of the candidate and hypothesis the run is about.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Ask {
    pub benchmark: String,
    pub model: String,
    /// Catalog model names of the extra arms of a paired run.
    pub arms: Vec<String>,
    pub n: Option<u32>,
    pub candidate: Option<String>,
    pub hypothesis: Option<String>,
    pub study: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct Opts {
    pub wait: Option<bool>,
    pub key: Option<String>,
    pub json: bool,
    pub api: Option<String>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Cmd {
    Run(Ask, Opts),
    Show(String, Opts),
}

fn word(s: &str, what: &str, extra: &str) -> Result<String> {
    let ok = s.starts_with(|c: char| c.is_ascii_alphanumeric())
        && s.len() <= 128
        && s.chars().all(|c| c.is_ascii_alphanumeric() || extra.contains(c));
    if !ok {
        bail!("{what} `{s}` is not a name (letters, digits and `{extra}`)");
    }
    Ok(s.to_string())
}

/// A study is named by a lowercase slug of 3 to 63 characters.
fn slug(s: &str, what: &str) -> Result<String> {
    let ok = (3..=63).contains(&s.len())
        && s.starts_with(|c: char| c.is_ascii_lowercase() || c.is_ascii_digit())
        && s.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-');
    if !ok {
        bail!("{what} is a lowercase slug of 3 to 63 characters (a-z, 0-9, `-`), got `{s}`");
    }
    Ok(s.to_string())
}

fn digest(s: &str, what: &str) -> Result<String> {
    let hex = s.strip_prefix("sha256:").unwrap_or("");
    if hex.len() != 64 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        bail!("{what} is an id of the form sha256:<64 lowercase hex>, got `{s}`");
    }
    Ok(s.to_string())
}

/// Read `hanzo eval run|show` arguments. Anything not named here, `--items`, `--score`,
/// `--gold`, `--when` and the rest included, is an unknown argument.
pub(crate) fn parse(verb: &str, args: &[String]) -> Result<Cmd> {
    let mut opts = Opts::default();
    let mut pos: Vec<String> = Vec::new();
    let mut model = None;
    let mut arms = Vec::new();
    let mut n = None;
    let mut candidate = None;
    let mut hypothesis = None;
    let mut study = None;
    let mut i = 0;
    while i < args.len() {
        let raw = args[i].as_str();
        let (flag, inline) = match raw.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f, Some(v.to_string())),
            _ => (raw, None),
        };
        let value = |i: &mut usize| -> Result<String> {
            if let Some(v) = inline.clone() {
                return Ok(v);
            }
            *i += 1;
            args.get(*i).cloned().ok_or_else(|| anyhow!("{flag} requires a value"))
        };
        match flag {
            "--json" | "--wait" | "--no-wait" if inline.is_some() => bail!("{flag} takes no value"),
            "--json" => opts.json = true,
            "--wait" => opts.wait = Some(true),
            "--no-wait" => opts.wait = Some(false),
            "--idempotency-key" if verb == "run" => {
                let key = value(&mut i)?;
                if key.is_empty() || key.len() > 200 || key.trim() != key
                    || !key.bytes().all(|b| b.is_ascii_graphic() || b == b' ')
                    || opts.key.is_some()
                {
                    bail!("supply one nonempty Idempotency-Key of at most 200 ASCII bytes");
                }
                opts.key = Some(key);
            }
            "--api" => opts.api = Some(value(&mut i)?),
            "--model" if verb == "run" => model = Some(value(&mut i)?),
            "--arm" if verb == "run" => arms.push(word(&value(&mut i)?, "--arm", "._:/+-")?),
            "--n" if verb == "run" => {
                let v = value(&mut i)?;
                n = Some(v.parse::<u32>().ok().filter(|n| *n >= 1).ok_or_else(|| anyhow!("--n must be an integer of at least 1"))?);
            }
            "--candidate" if verb == "run" => candidate = Some(digest(&value(&mut i)?, "--candidate")?),
            "--hypothesis" if verb == "run" => hypothesis = Some(digest(&value(&mut i)?, "--hypothesis")?),
            "--study" if verb == "run" => study = Some(slug(&value(&mut i)?, "--study")?),
            f if f.starts_with('-') => bail!("unexpected argument `{raw}` to `hanzo eval {verb}`"),
            _ => pos.push(raw.to_string()),
        }
        i += 1;
    }
    match (verb, pos.as_slice()) {
        ("run", [b]) => Ok(Cmd::Run(
            Ask {
                benchmark: word(b, "benchmark", "._-")?,
                model: word(&model.ok_or_else(|| anyhow!("--model <model> is required"))?, "--model", "._:/+-")?,
                arms,
                n,
                candidate,
                hypothesis,
                study,
            },
            opts,
        )),
        ("run", _) => bail!("usage: hanzo eval run <benchmark> --model <model> [--arm <model>]... [--n <count>] [--candidate sha256:<hex>] [--hypothesis sha256:<hex>] [--study <slug>] [--idempotency-key <key>] [--wait|--no-wait] [--api <url>] [--json]"),
        ("show", [id]) => Ok(Cmd::Show(word(id, "run id", "._-")?, opts)),
        _ => bail!("usage: hanzo eval show <run id> [--api <url>] [--json]"),
    }
}

/// The request body: the fields of [`Ask`] that are set, and nothing else.
pub(crate) fn body(a: &Ask) -> Value {
    let mut m = Map::new();
    m.insert("benchmark".into(), json!(a.benchmark));
    m.insert("model".into(), json!(a.model));
    if !a.arms.is_empty() {
        m.insert("arms".into(), json!(a.arms));
    }
    if let Some(n) = a.n {
        m.insert("n".into(), json!(n));
    }
    if let Some(c) = &a.candidate {
        m.insert("candidate".into(), json!(c));
    }
    if let Some(h) = &a.hypothesis {
        m.insert("hypothesis".into(), json!(h));
    }
    if let Some(st) = &a.study {
        m.insert("study".into(), json!(st));
    }
    Value::Object(m)
}

pub(crate) fn terminal(run: &Value) -> bool {
    run.get("status").and_then(Value::as_str).is_some_and(|s| TERMINAL.contains(&s))
}

fn valid_status(run: &Value) -> bool {
    terminal(run) || matches!(run.get("status").and_then(Value::as_str), Some("queued" | "running"))
}

struct Cloud {
    http: reqwest::Client,
    api: String,
    token: String,
    org: Option<String>,
    key: Option<String>,
}

impl Cloud {
    async fn open(api: Option<&str>) -> Result<Self> {
        check_cloud_egress_env()?;
        let (api, token, org) = resolve_cloud_auth(api, None, None).await?;
        let mut cloud = Self::with(api, token)?;
        cloud.org = org;
        Ok(cloud)
    }

    fn with(api: String, token: String) -> Result<Self> {
        let url = reqwest::Url::parse(&api).map_err(|e| anyhow!("the api `{api}` is not a URL: {e}"))?;
        let loopback = matches!(url.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"));
        if !loopback && url.scheme() != "https" {
            bail!("the api `{api}` is not https: a token is never sent in the clear off this host");
        }
        let http = super::super::transport::http_builder(loopback, Duration::from_secs(30))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .context("building Eval client")?;
        Ok(Self { http, api, token, org: None, key: None })
    }

    fn authorized(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        let request = request.bearer_auth(&self.token);
        match &self.org {
            Some(org) => request.header("X-Org-Id", org.as_str()),
            None => request,
        }
    }

    async fn start(&self, a: &Ask) -> Result<Value> {
        let url = format!("{}{RUNS}", self.api);
        let mut request = self.authorized(self.http.post(&url)).json(&body(a));
        if let Some(key) = &self.key {
            request = request.header("Idempotency-Key", key.as_str());
        }
        let resp = request.send().await.with_context(|| {
            format!("POST {url} outcome unknown, reconcile the original request before retry")
        })?;
        let status = resp.status().as_u16();
        let text = resp.text().await.unwrap_or_default();
        if !(200..300).contains(&status) {
            return Err(refusal(status, reason(&text)));
        }
        let run: Value = serde_json::from_str(&text)
            .context("invalid start response, reconcile the original request before retry")?;
        if !valid_status(&run) {
            bail!("invalid start status, reconcile the original request before retry");
        }
        Ok(run)
    }

    /// The run as the server holds it, or the status and the server's own reason.
    async fn read(&self, id: &str) -> Result<(u16, Value)> {
        word(id, "run id", "._-")?;
        let url = format!("{}{RUNS}/{id}", self.api);
        let resp = self.authorized(self.http.get(&url)).send().await.with_context(|| format!("GET {url}"))?;
        let status = resp.status().as_u16();
        let text = resp.text().await.unwrap_or_default();
        if status == 200 {
            let run: Value = serde_json::from_str(&text).context("decoding the run")?;
            if run.get("id").and_then(Value::as_str) != Some(id)
                || !valid_status(&run)
            {
                bail!("invalid or mismatched Eval receipt for {id}");
            }
            return Ok((200, run));
        }
        Ok((status, json!({"reason": reason(&text)})))
    }
}

/// The server's own words for a refusal: its `reason`, else its `error`, else the body.
fn reason(text: &str) -> String {
    let v: Value = serde_json::from_str(text).unwrap_or(Value::Null);
    let said = ["reason", "error"].iter().find_map(|k| v.get(*k).and_then(Value::as_str)).map(str::to_string);
    plain(said.unwrap_or_else(|| crate::stream::cut(text.trim(), 200).to_string()).trim())
}

/// An HTTP refusal prints the server's reason and nothing else; with no reason, the status.
fn refusal(code: u16, why: String) -> anyhow::Error {
    anyhow!("{}", if why.is_empty() { format!("HTTP {code}") } else { why })
}

/// A status the server may recover from: too many requests, or a server error that is not a
/// refusal (501 says the deployment has no registry, and it will not have one in a second).
fn transient(code: u16) -> bool {
    code == 429 || ((500..600).contains(&code) && code != 501)
}

/// Poll `id` until the server says it is finished. A refusal (a 4xx other than 429, or 501) ends the
/// wait at once; a connection failure, 429 or another 5xx is retried up to [`FLAKY`] times in a row.
async fn wait(cloud: &Cloud, id: &str, every: Duration, mut on: impl FnMut(&Value)) -> Result<Value> {
    let mut flaky = 0;
    let mut last = String::new();
    loop {
        match cloud.read(id).await {
            Ok((200, run)) => {
                flaky = 0;
                let status = run.get("status").and_then(Value::as_str).unwrap_or("").to_string();
                if status.is_empty() {
                    bail!("the server answered a run with no status");
                }
                if status != last {
                    on(&run);
                    last = status;
                }
                if terminal(&run) {
                    return Ok(run);
                }
            }
            Ok((code, body)) if transient(code) => {
                flaky += 1;
                if flaky >= FLAKY {
                    bail!("HTTP {code} {FLAKY} times in a row: {}", body["reason"].as_str().unwrap_or(""));
                }
            }
            Ok((code, body)) => return Err(refusal(code, body["reason"].as_str().unwrap_or("").to_string())),
            Err(e) => {
                flaky += 1;
                if flaky >= FLAKY {
                    return Err(e.context(format!("polling {RUNS}/{id} failed {FLAKY} times in a row")));
                }
            }
        }
        tokio::time::sleep(every).await;
    }
}

fn cell(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => "-".into(),
        Some(Value::String(s)) => plain(s),
        Some(Value::Number(n)) => match n.as_f64() {
            Some(f) if n.is_f64() => format!("{f:.4}"),
            _ => n.to_string(),
        },
        Some(other) => plain(&other.to_string()),
    }
}

/// Text from the server with no control character in it: a terminal never reads an escape from a reply.
fn plain(s: &str) -> String {
    s.chars().map(|c| if c.is_control() { '?' } else { c }).collect()
}

/// Who served an arm: the first twelve digits of the digest the server sent, `-` when it sent none.
/// The model behind the digest is never sent to a customer, and nothing here asks for it.
fn served(a: &Value) -> String {
    match a.get("served") {
        Some(Value::String(d)) => plain(&d.chars().take(12).collect::<String>()),
        _ => "-".into(),
    }
}

/// The run as a short table. A field the server did not send reads `-`, never 0.
pub(crate) fn render(run: &Value) -> String {
    let mut out = format!(
        "{} {}  benchmark={} items={}\n",
        cell(run.get("id")),
        cell(run.get("status")),
        cell(run.get("benchmark")),
        cell(run.get("items"))
    );
    if run.get("created").is_some() || run.get("updated").is_some() {
        out.push_str(&format!("  created={} updated={}\n", cell(run.get("created")), cell(run.get("updated"))));
    }
    if let Some(why) = run.get("reason").filter(|r| !r.is_null()) {
        out.push_str(&format!("  reason: {}\n", cell(Some(why))));
    }
    if let Some(arms) = run.get("arms").and_then(Value::as_array) {
        out.push_str(&format!("  {:<10} {:<24} {:<8} {:>8} {:>7} {:>8} {:>17}  served\n", "arm", "model", "kind", "answered", "correct", "accuracy", "95% interval"));
        for a in arms {
            let interval = format!("[{}, {}]", cell(a.get("lo")), cell(a.get("hi")));
            out.push_str(&format!(
                "  {:<10} {:<24} {:<8} {:>8} {:>7} {:>8} {:>17}  {}\n",
                cell(a.get("name")),
                cell(a.get("model")),
                cell(a.get("kind")),
                cell(a.get("answered")),
                cell(a.get("correct")),
                cell(a.get("accuracy")),
                interval,
                served(a)
            ));
            if a.get("run").is_some() || a.get("receipt").is_some() {
                out.push_str(&format!("    run={} receipt={}\n", cell(a.get("run")), cell(a.get("receipt"))));
            }
        }
    }
    if let Some(p) = run.get("pair").filter(|p| p.is_object()) {
        out.push_str(&format!(
            "  pair: both={} a_only={} b_only={} neither={} p={} delta={} [{}, {}]\n",
            cell(p.get("both")),
            cell(p.get("a_only")),
            cell(p.get("b_only")),
            cell(p.get("neither")),
            cell(p.get("p")),
            cell(p.get("delta")),
            cell(p.get("lo")),
            cell(p.get("hi"))
        ));
    }
    out
}

/// What the server holds, printed as the server sent it (`--json`) or as a table.
fn show(run: &Value, json: bool) -> Result<()> {
    if json {
        println!("{}", serde_json::to_string_pretty(run)?);
    } else {
        print!("{}", render(run));
    }
    Ok(())
}

async fn run_ask(cloud: &Cloud, a: &Ask, wait_for: bool, every: Duration, json: bool) -> Result<Value> {
    let started = cloud.start(a).await?;
    let id = started.get("id").and_then(Value::as_str).ok_or_else(|| anyhow!("the server answered no run id"))?.to_string();
    word(&id, "the server's run id", "._-")?;
    if !wait_for || terminal(&started) {
        return Ok(started);
    }
    wait(cloud, &id, every, |r| {
        if !json {
            eprintln!("{} {}", cell(r.get("id")), cell(r.get("status")));
        }
    })
    .await
}

/// `hanzo eval run|show` entry: parse, call, print.
pub async fn dispatch(verb: &str, args: &[String]) -> Result<()> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{HELP}");
        return Ok(());
    }
    match parse(verb, args)? {
        Cmd::Run(a, o) => {
            let mut cloud = Cloud::open(o.api.as_deref()).await?;
            cloud.key = o.key;
            let wait_for = o.wait.unwrap_or(false);
            let run = run_ask(&cloud, &a, wait_for, POLL, o.json).await?;
            show(&run, o.json)
        }
        Cmd::Show(id, o) => {
            let cloud = Cloud::open(o.api.as_deref()).await?;
            let (code, run) = cloud.read(&id).await?;
            if code != 200 {
                return Err(refusal(code, run["reason"].as_str().unwrap_or("").to_string()));
            }
            show(&run, o.json)
        }
    }
}

pub(crate) const HELP: &str = "\
hanzo eval run <benchmark> --model <model> [--arm <model>]... [--n <count>]
               [--candidate sha256:<hex>] [--hypothesis sha256:<hex>] [--study <slug>] [--idempotency-key <key>] [--wait | --no-wait] [--api <url>] [--json]
hanzo eval show <run id> [--api <url>] [--json]

The cloud runs the benchmark, grades it and records the result. This command names the benchmark and
the models, then reads the answer: it takes no score, item, answer or time, and sends none.
--n is how many items, never which. --model is the matched baseline (a); the first --arm is the
contrast (b) and the rest are ablations, each a catalog model run on the same items, served by
whoever the cloud's route table picks.";

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn a(s: &[&str]) -> Vec<String> {
        s.iter().map(|x| x.to_string()).collect()
    }

    fn sha() -> String {
        format!("sha256:{}", "ab".repeat(32))
    }

    #[test]
    fn run_names_a_benchmark_and_a_model_and_nothing_else_is_a_flag() {
        let Cmd::Run(ask, opts) = parse("run", &a(&["gpqa-diamond", "--model", "zen7", "--arm", "sonnet-5.5", "--arm=opus", "--n", "40", "--json", "--no-wait"])).unwrap() else { panic!() };
        assert_eq!(ask.benchmark, "gpqa-diamond");
        assert_eq!(ask.model, "zen7");
        assert_eq!(ask.arms, vec!["sonnet-5.5".to_string(), "opus".to_string()]);
        assert_eq!(ask.n, Some(40));
        assert!(opts.json);
        assert_eq!(opts.wait, Some(false));
    }

    #[test]
    fn idempotency_key_is_a_single_start_header() {
        let Cmd::Run(ask, opts) = parse("run", &a(&[
            "gpqa-diamond", "--model", "zen7", "--idempotency-key=trial-1",
        ])).unwrap() else { panic!() };
        assert_eq!(opts.key.as_deref(), Some("trial-1"));
        assert_eq!(body(&ask), json!({"benchmark":"gpqa-diamond","model":"zen7"}));
        for invalid in ["", " bad", "bad\nkey", &"a".repeat(201)] {
            assert!(parse("run", &a(&["gpqa-diamond", "--model", "zen7", "--idempotency-key", invalid])).is_err());
        }
        assert!(parse("run", &a(&[
            "gpqa-diamond", "--model", "zen7", "--idempotency-key=a", "--idempotency-key=b",
        ])).is_err());
        assert!(parse("show", &a(&["ev_1", "--idempotency-key=a"])).is_err());
    }

    #[test]
    fn no_flag_takes_a_score_an_item_an_answer_or_a_time() {
        for flag in ["--items", "--item", "--prompts", "--score", "--scores", "--metrics", "--gold", "--answers", "--completions", "--when", "--ended", "--created-at", "--seq", "--receipt", "--measures", "--accuracy", "--suite", "--share", "--mock", "--engine-url", "--checkpoint-sha256"] {
            for form in [vec![flag.to_string(), "x".into()], vec![format!("{flag}=x")]] {
                let mut argv = a(&["gpqa-diamond", "--model", "zen7"]);
                argv.extend(form);
                let err = parse("run", &argv).unwrap_err().to_string();
                assert!(err.contains("unexpected argument"), "{flag}: {err}");
            }
        }
        assert!(parse("show", &a(&["ev_1", "--score", "1"])).is_err());
        assert!(parse("show", &a(&["ev_1", "--model", "zen7"])).is_err());
        assert!(parse("show", &a(&["ev_1", "--study", "my-study"])).is_err(), "--study is a field of a run, not of a read");
    }

    #[test]
    fn a_model_is_required_and_ids_are_checked() {
        assert!(parse("run", &a(&["gpqa-diamond"])).is_err());
        assert!(parse("run", &a(&["--model", "zen7"])).is_err());
        assert!(parse("run", &a(&["x", "y", "--model", "zen7"])).is_err());
        assert!(parse("run", &a(&["gpqa-diamond", "--model", "zen7", "--n", "0"])).is_err());
        for study in ["ab", "Study", "my_study", "-study", "a".repeat(64).as_str(), "my study", ""] {
            assert!(parse("run", &a(&["gpqa-diamond", "--model", "zen7", "--study", study])).is_err(), "--study {study:?}");
        }
        for study in ["abc", "zen7-qualification", "a".repeat(63).as_str(), "7b-eval"] {
            assert!(parse("run", &a(&["gpqa-diamond", "--model", "zen7", "--study", study])).is_ok(), "--study {study:?}");
        }
        for arm in ["m@p", "m@", "@p", "", "-x", "a b", "../m"] {
            assert!(parse("run", &a(&["gpqa-diamond", "--model", "zen7", "--arm", arm])).is_err(), "--arm {arm:?}: a catalog name, no provider");
        }
        assert!(parse("run", &a(&["gpqa-diamond", "--model", "zen7", "--candidate", "abc"])).is_err());
        assert!(parse("run", &a(&["gpqa-diamond", "--model", "zen7", "--hypothesis", "sha256:ABCD"])).is_err());
        assert!(parse("run", &a(&["../x", "--model", "zen7"])).is_err());
        assert!(parse("show", &a(&["../../v1/research/runs"])).is_err());
        assert!(parse("show", &a(&[])).is_err());
    }

    #[test]
    fn the_request_body_is_exactly_the_fields_that_were_set() {
        let Cmd::Run(ask, _) = parse("run", &a(&["gpqa-diamond", "--model", "zen7"])).unwrap() else { panic!() };
        assert_eq!(body(&ask), json!({"benchmark": "gpqa-diamond", "model": "zen7"}));
        let Cmd::Run(ask, _) = parse("run", &a(&["gpqa-diamond", "--model", "zen7", "--arm", "m", "--n", "9", "--candidate", &sha(), "--hypothesis", &sha(), "--study", "zen7-qualification"])).unwrap() else { panic!() };
        let b = body(&ask);
        assert_eq!(b, json!({"benchmark": "gpqa-diamond", "model": "zen7", "arms": ["m"], "n": 9, "candidate": sha(), "hypothesis": sha(), "study": "zen7-qualification"}));
        let mut keys: Vec<&str> = b.as_object().unwrap().keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(keys, ["arms", "benchmark", "candidate", "hypothesis", "model", "n", "study"]);
    }

    #[test]
    fn a_missing_field_reads_dash_and_never_zero() {
        let text = render(&json!({"id": "ev_1", "status": "running", "benchmark": "gpqa-diamond", "items": 198, "arms": [{"name": "a", "model": "zen7", "kind": "engine", "correct": 0, "accuracy": 0.0}, {"name": "b", "model": "m", "kind": "provider"}]}));
        assert!(text.contains("ev_1 running  benchmark=gpqa-diamond items=198"), "{text}");
        assert!(text.contains("0.0000"), "a graded zero is a zero: {text}");
        let row = text.lines().find(|l| l.trim_start().starts_with("a ")).unwrap();
        assert!(row.contains(" - "), "answered and the interval are absent, not zero: {row}");
        let ungraded = text.lines().find(|l| l.trim_start().starts_with("b ")).unwrap();
        assert!(!ungraded.contains('0'), "an arm not graded yet shows no number: {ungraded}");
        assert!(ungraded.trim_end().ends_with("-"), "no served digest reads `-`: {ungraded}");
        assert!(!text.contains("pair"), "{text}");
        assert!(!text.contains("reason"), "{text}");
        assert!(!text.contains("receipt"), "{text}");
        let pair = render(&json!({"id": "ev_1", "status": "done", "pair": {"both": 3, "a_only": 2, "b_only": 1, "neither": 4, "p": 1.0}}));
        assert!(pair.contains("pair: both=3 a_only=2 b_only=1 neither=4 p=1.0000 delta=- [-, -]"), "{pair}");
        let pair = render(&json!({"id": "ev_1", "status": "done", "pair": {"both": 3, "a_only": 2, "b_only": 1, "neither": 4, "p": 1.0, "delta": -0.0123, "lo": -0.05, "hi": 0.0254}}));
        assert!(pair.contains("p=1.0000 delta=-0.0123 [-0.0500, 0.0254]"), "{pair}");
        let partial = render(&json!({"id": "ev_1", "status": "partial", "reason": "arm b: provider refused"}));
        assert!(partial.contains("reason: arm b: provider refused"), "{partial}");
    }

    #[test]
    fn an_id_is_one_path_segment_never_a_dot_segment() {
        for id in ["..", ".", ".hidden", "-x", "a/b", "a%2f", "a b", ""] {
            assert!(parse("show", &a(&[id])).is_err(), "show {id:?}");
            assert!(parse("run", &a(&[id, "--model", "zen7"])).is_err(), "run {id:?}");
        }
        assert!(parse("show", &a(&["ev_1.2-x"])).is_ok());
    }

    #[test]
    fn a_token_goes_only_to_https_or_to_this_host() {
        for api in ["http://api.hanzo.ai", "http://evil.example/?127.0.0.1", "ftp://api.hanzo.ai", "api.hanzo.ai"] {
            assert!(Cloud::with(api.into(), "t".into()).is_err(), "{api}");
        }
        for api in ["https://api.hanzo.ai", "http://127.0.0.1:9", "http://localhost:9", "http://[::1]:9"] {
            assert!(Cloud::with(api.into(), "t".into()).is_ok(), "{api}");
        }
    }

    #[test]
    fn served_is_the_first_twelve_hex_digits_and_a_terminal_never_reads_an_escape() {
        let digest = "ab".repeat(32);
        let text = render(&json!({"id": "ev_1", "status": "done", "arms": [{"name": "a", "model": "zen7", "kind": "engine", "served": digest, "run": "r_9", "receipt": "cd".repeat(32)}]}));
        assert!(text.lines().any(|l| l.trim_end().ends_with("  abababababab")), "{text}");
        assert!(!text.contains(&digest), "only twelve digits: {text}");
        assert!(text.contains("run=r_9 receipt="), "{text}");
        let odd = render(&json!({"id": "ev_1", "status": "done", "arms": [{"name": "a", "served": {"kind": "engine", "digest": digest}}]}));
        assert!(!odd.contains("abab"), "an object is not a digest, and none of it is printed: {odd}");
        let hostile = render(&json!({"id": "ev_\u{1b}[2J", "status": "done", "arms": [{"name": "a", "served": "\u{1b}[31mred"}]}));
        assert!(!hostile.contains('\u{1b}'), "{hostile:?}");
    }

    /// An in-process server that answers its script in order and records each request.
    async fn stub(script: Vec<(u16, String)>) -> (String, Arc<Mutex<Vec<(String, String, String)>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let seen: Arc<Mutex<Vec<(String, String, String)>>> = Arc::default();
        let log = seen.clone();
        tokio::spawn(async move {
            let mut script = script.into_iter();
            while let Ok((mut s, _)) = listener.accept().await {
                let mut buf = vec![0u8; 16384];
                let n = s.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]).to_string();
                let line = req.lines().next().unwrap_or("").to_string();
                let auth = req.lines().find(|l| l.to_ascii_lowercase().starts_with("authorization:")).unwrap_or("").to_string();
                let payload = req.split("\r\n\r\n").nth(1).unwrap_or("").to_string();
                let mut line = line;
                for header in req.lines().take_while(|h| !h.is_empty()) {
                    let lower = header.to_ascii_lowercase();
                    if lower.starts_with("x-org-id:") || lower.starts_with("idempotency-key:") {
                        line.push_str(&lower);
                    }
                }
                log.lock().unwrap().push((line, auth, payload));
                let (code, body) = script.next().unwrap_or((500, "{\"error\":\"script ended\"}".into()));
                if code == 0 { continue; }
                let location = if code == 307 { "Location: /replayed\r\n" } else { "" };
                let resp = format!("HTTP/1.1 {code} X\r\n{location}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                let _ = s.write_all(resp.as_bytes()).await;
            }
        });
        (format!("http://127.0.0.1:{}", addr.port()), seen)
    }

    fn ask() -> Ask {
        Ask { benchmark: "gpqa-diamond".into(), model: "zen7".into(), arms: vec![], n: None, candidate: None, hypothesis: None, study: None }
    }

    #[tokio::test]
    async fn redirect_does_not_replay_a_start() {
        let (api, seen) = stub(vec![(307, String::new())]).await;
        let cloud = Cloud::with(api, "token".into()).unwrap();
        assert!(cloud.start(&ask()).await.is_err());
        assert_eq!(seen.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn lost_start_never_posts_again_and_readback_checks_identity() {
        let (api, seen) = stub(vec![
            (0, String::new()),
            (200, json!({"id":"ev_wrong","status":"done"}).to_string()),
            (200, json!({"status":"done"}).to_string()),
            (200, json!({"id":"ev_real","status":"done"}).to_string()),
        ]).await;
        let mut cloud = Cloud::with(api, "token".into()).unwrap();
        cloud.org = Some("hanzo".into());
        cloud.key = Some("trial-1".into());
        assert!(cloud.start(&ask()).await.is_err());
        assert!(cloud.read("ev_real").await.is_err());
        assert!(cloud.read("ev_real").await.is_err());
        assert_eq!(cloud.read("ev_real").await.unwrap().1["id"], "ev_real");
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 4);
        assert!(seen[0].0.starts_with("POST "));
        assert!(seen[0].0.contains("idempotency-key: trial-1"));
        assert!(seen.iter().all(|r| r.0.contains("x-org-id: hanzo")));
        assert!(seen[1..].iter().all(|r| r.0.starts_with("GET ") && !r.0.contains("idempotency-key:")));
    }

    #[tokio::test]
    async fn run_posts_the_body_with_the_callers_token_and_polls_to_a_terminal_status() {
        let (api, seen) = stub(vec![
            (202, r#"{"id":"ev_1","status":"queued"}"#.into()),
            (200, r#"{"id":"ev_1","status":"queued"}"#.into()),
            (200, r#"{"id":"ev_1","status":"running"}"#.into()),
            (200, r#"{"id":"ev_1","status":"done","items":2,"arms":[{"name":"a","answered":2,"correct":1}]}"#.into()),
        ])
        .await;
        let cloud = Cloud::with(api, "tok-1".into()).unwrap();
        let run = run_ask(&cloud, &ask(), true, Duration::from_millis(5), true).await.unwrap();
        assert_eq!(run["status"], "done");
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 4);
        assert!(seen[0].0.starts_with("POST /v1/eval/runs "));
        assert_eq!(serde_json::from_str::<Value>(&seen[0].2).unwrap(), json!({"benchmark": "gpqa-diamond", "model": "zen7"}));
        assert!(seen.iter().all(|r| r.1.ends_with("Bearer tok-1")));
        assert!(seen[1..].iter().all(|r| r.0.starts_with("GET /v1/eval/runs/ev_1 ")));
    }

    #[tokio::test]
    async fn partial_and_failed_are_terminal_and_no_wait_stops_after_the_post() {
        for status in ["partial", "failed"] {
            let (api, seen) = stub(vec![(202, r#"{"id":"ev_2","status":"queued"}"#.into()), (200, format!(r#"{{"id":"ev_2","status":"{status}"}}"#))]).await;
            let cloud = Cloud::with(api, "t".into()).unwrap();
            let run = run_ask(&cloud, &ask(), true, Duration::from_millis(5), true).await.unwrap();
            assert_eq!(run["status"], status);
            assert_eq!(seen.lock().unwrap().len(), 2);
        }
        let (api, seen) = stub(vec![(202, r#"{"id":"ev_3","status":"queued"}"#.into())]).await;
        let cloud = Cloud::with(api, "t".into()).unwrap();
        let run = run_ask(&cloud, &ask(), false, Duration::from_millis(5), true).await.unwrap();
        assert_eq!(run["status"], "queued");
        assert_eq!(seen.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn a_refusal_prints_the_servers_reason_and_nothing_else_and_ends_the_wait() {
        // 404 for another org's run, mid-wait.
        let (api, seen) = stub(vec![(202, r#"{"id":"ev_4","status":"queued"}"#.into()), (404, r#"{"reason":"no such run"}"#.into())]).await;
        let cloud = Cloud::with(api, "t".into()).unwrap();
        let err = run_ask(&cloud, &ask(), true, Duration::from_millis(5), true).await.unwrap_err().to_string();
        assert_eq!(err, "no such run");
        assert_eq!(seen.lock().unwrap().len(), 2);

        // 401 and 501 on the POST, by `reason`, by `error`, and with no JSON at all.
        for (code, body, want) in [
            (401, r#"{"reason":"a bearer token is required"}"#, "a bearer token is required"),
            (501, r#"{"error":"this deployment holds no registry"}"#, "this deployment holds no registry"),
            (501, "no registry here\n", "no registry here"),
            (401, "", "HTTP 401"),
        ] {
            let (api, seen) = stub(vec![(code, body.into())]).await;
            let cloud = Cloud::with(api, "t".into()).unwrap();
            let err = run_ask(&cloud, &ask(), true, Duration::from_millis(5), true).await.unwrap_err().to_string();
            assert_eq!(err, want, "{code} {body}");
            assert_eq!(seen.lock().unwrap().len(), 1, "a refusal is not retried");
        }

        // 501 on a poll is a refusal too, not a flaky server.
        let (api, seen) = stub(vec![(202, r#"{"id":"ev_6","status":"queued"}"#.into()), (501, r#"{"reason":"no registry"}"#.into())]).await;
        let cloud = Cloud::with(api, "t".into()).unwrap();
        assert_eq!(run_ask(&cloud, &ask(), true, Duration::from_millis(5), true).await.unwrap_err().to_string(), "no registry");
        assert_eq!(seen.lock().unwrap().len(), 2);

        // A reply that is no run id is not followed.
        let (api, _) = stub(vec![(202, r#"{"eval":"ev_7","status":"queued"}"#.into())]).await;
        let cloud = Cloud::with(api, "t".into()).unwrap();
        assert!(run_ask(&cloud, &ask(), true, Duration::from_millis(5), true).await.is_err());
        let (api, _) = stub(vec![(202, r#"{"id":"../x","status":"queued"}"#.into())]).await;
        let cloud = Cloud::with(api, "t".into()).unwrap();
        assert!(run_ask(&cloud, &ask(), true, Duration::from_millis(5), true).await.is_err());
    }

    #[tokio::test]
    async fn a_flaky_server_is_retried_and_done_is_the_end_of_a_wait() {
        let (api, seen) = stub(vec![
            (202, r#"{"id":"ev_5","status":"queued"}"#.into()),
            (503, r#"{"reason":"busy"}"#.into()),
            (429, r#"{"reason":"slow"}"#.into()),
            (200, r#"{"id":"ev_5","status":"done"}"#.into()),
        ])
        .await;
        let cloud = Cloud::with(api, "t".into()).unwrap();
        let run = run_ask(&cloud, &ask(), true, Duration::from_millis(5), true).await.unwrap();
        assert_eq!(run["status"], "done");
        assert_eq!(seen.lock().unwrap().len(), 4);

        // `complete` is not a status of this server: it is not the end of a wait.
        assert!(!terminal(&json!({"status": "complete"})));
        for status in ["done", "partial", "failed"] {
            assert!(terminal(&json!({"status": status})), "{status}");
        }
        for status in ["queued", "running", ""] {
            assert!(!terminal(&json!({"status": status})), "{status}");
        }

        let (api, _) = stub(vec![(400, r#"{"reason":"unknown field items"}"#.into())]).await;
        let cloud = Cloud::with(api, "t".into()).unwrap();
        let err = run_ask(&cloud, &ask(), true, Duration::from_millis(5), true).await.unwrap_err().to_string();
        assert_eq!(err, "unknown field items");
    }
}
