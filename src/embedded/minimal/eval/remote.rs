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
//!   POST /v1/eval/runs      {benchmark, model, arms?, n?, candidate?, hypothesis?}  -> 202 {id, status}
//!   GET  /v1/eval/runs/{id} the run as the server holds it
//!
//! `--wait` polls the second until the run is `complete`, `partial` or `failed`.

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Map, Value};
use std::io::IsTerminal;
use std::time::Duration;

use super::cloud::{check_cloud_egress_env, resolve_cloud_auth};

const RUNS: &str = "/v1/eval/runs";
const TERMINAL: [&str; 3] = ["complete", "partial", "failed"];
const POLL: Duration = Duration::from_secs(3);
/// Consecutive failed polls (connection, 429, 5xx) before the wait gives up. It bounds a
/// dead server, never how long a run may take.
const FLAKY: u32 = 8;

/// One extra arm of a paired run: another model, optionally through a named provider.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Arm {
    pub model: String,
    pub provider: Option<String>,
}

/// What a caller may say about a run, and all of it: which benchmark, which models, how many
/// items (never which), and the ids of the candidate and hypothesis the run is about.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Ask {
    pub benchmark: String,
    pub model: String,
    pub arms: Vec<Arm>,
    pub n: Option<u32>,
    pub candidate: Option<String>,
    pub hypothesis: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct Opts {
    pub wait: Option<bool>,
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

fn digest(s: &str, what: &str) -> Result<String> {
    let hex = s.strip_prefix("sha256:").unwrap_or("");
    if hex.len() != 64 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        bail!("{what} is an id of the form sha256:<64 lowercase hex>, got `{s}`");
    }
    Ok(s.to_string())
}

fn arm(s: &str) -> Result<Arm> {
    let (model, provider) = match s.rsplit_once('@') {
        Some((m, p)) => (m, Some(p)),
        None => (s, None),
    };
    Ok(Arm {
        model: word(model, "--arm model", "._:/+-")?,
        provider: provider.map(|p| word(p, "--arm provider", "._-")).transpose()?,
    })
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
            "--api" => opts.api = Some(value(&mut i)?),
            "--model" if verb == "run" => model = Some(value(&mut i)?),
            "--arm" if verb == "run" => arms.push(arm(&value(&mut i)?)?),
            "--n" if verb == "run" => {
                let v = value(&mut i)?;
                n = Some(v.parse::<u32>().ok().filter(|n| *n >= 1).ok_or_else(|| anyhow!("--n must be an integer of at least 1"))?);
            }
            "--candidate" if verb == "run" => candidate = Some(digest(&value(&mut i)?, "--candidate")?),
            "--hypothesis" if verb == "run" => hypothesis = Some(digest(&value(&mut i)?, "--hypothesis")?),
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
            },
            opts,
        )),
        ("run", _) => bail!("usage: hanzo eval run <benchmark> --model <model> [--arm <model>[@provider]]... [--n <count>] [--candidate sha256:<hex>] [--hypothesis sha256:<hex>] [--wait|--no-wait] [--api <url>] [--json]"),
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
        let arms: Vec<Value> = a
            .arms
            .iter()
            .map(|x| match &x.provider {
                Some(p) => json!({"model": x.model, "provider": p}),
                None => json!({"model": x.model}),
            })
            .collect();
        m.insert("arms".into(), Value::Array(arms));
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
    Value::Object(m)
}

pub(crate) fn terminal(run: &Value) -> bool {
    run.get("status").and_then(Value::as_str).is_some_and(|s| TERMINAL.contains(&s))
}

struct Cloud {
    http: reqwest::Client,
    api: String,
    token: String,
}

impl Cloud {
    async fn open(api: Option<&str>) -> Result<Self> {
        check_cloud_egress_env()?;
        let (api, token, _org) = resolve_cloud_auth(api, None, None).await?;
        Self::with(api, token)
    }

    fn with(api: String, token: String) -> Result<Self> {
        let url = reqwest::Url::parse(&api).map_err(|e| anyhow!("the api `{api}` is not a URL: {e}"))?;
        let loopback = matches!(url.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"));
        if !loopback && url.scheme() != "https" {
            bail!("the api `{api}` is not https: a token is never sent in the clear off this host");
        }
        let http = super::super::build_http_client(loopback, Duration::from_secs(30))?;
        Ok(Self { http, api, token })
    }

    async fn send(&self, req: reqwest::RequestBuilder, what: &str) -> Result<(u16, Value)> {
        let resp = req.bearer_auth(&self.token).send().await.with_context(|| what.to_string())?;
        let status = resp.status().as_u16();
        let text = resp.text().await.unwrap_or_default();
        let body = serde_json::from_str(&text).unwrap_or(Value::Null);
        if !(200..300).contains(&status) {
            let why = body.get("error").and_then(Value::as_str).map(str::to_string).unwrap_or_else(|| crate::stream::cut(text.trim(), 200).to_string());
            bail!("{what}: HTTP {status}: {why}");
        }
        Ok((status, body))
    }

    async fn start(&self, a: &Ask) -> Result<Value> {
        let url = format!("{}{RUNS}", self.api);
        Ok(self.send(self.http.post(&url).json(&body(a)), &format!("POST {url}")).await?.1)
    }

    async fn read(&self, id: &str) -> Result<(u16, Value)> {
        let url = format!("{}{RUNS}/{id}", self.api);
        let resp = self.http.get(&url).bearer_auth(&self.token).send().await.with_context(|| format!("GET {url}"))?;
        let status = resp.status().as_u16();
        let text = resp.text().await.unwrap_or_default();
        if status == 200 {
            return Ok((200, serde_json::from_str(&text).context("decoding the run")?));
        }
        Ok((status, json!({"error": crate::stream::cut(text.trim(), 200)})))
    }
}

/// Poll `id` until the server says it is finished. A 4xx other than 429 ends the wait at once;
/// a connection failure, 429 or 5xx is retried up to [`FLAKY`] times in a row.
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
            Ok((code, body)) if code == 429 || code >= 500 => {
                flaky += 1;
                if flaky >= FLAKY {
                    bail!("GET {RUNS}/{id}: HTTP {code} {FLAKY} times in a row: {}", body["error"].as_str().unwrap_or(""));
                }
            }
            Ok((code, body)) => bail!("GET {RUNS}/{id}: HTTP {code}: {}", body["error"].as_str().unwrap_or("")),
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

/// Who served an arm, as far as the server says: `kind`, the first twelve digits of `digest`, and an
/// `identity` only when the server sent one (a customer is not sent it).
fn served(a: &Value) -> Option<String> {
    let s = a.get("served").filter(|s| s.is_object())?;
    let digest = s.get("digest").and_then(Value::as_str).map(|d| plain(&d.chars().take(12).collect::<String>()));
    let mut line = format!("    served: kind={} digest={}", cell(s.get("kind")), digest.as_deref().unwrap_or("-"));
    if let Some(identity) = s.get("identity").filter(|i| !i.is_null()) {
        line.push_str(&format!(" identity={}", cell(Some(identity))));
    }
    Some(line)
}

/// The run as a short table. A field the server did not send reads `-`, never 0.
pub(crate) fn render(run: &Value) -> String {
    let mut out = format!(
        "{} {}  benchmark={} n={}\n",
        cell(run.get("id")),
        cell(run.get("status")),
        cell(run.get("benchmark")),
        cell(run.get("n"))
    );
    if let Some(arms) = run.get("arms").and_then(Value::as_array) {
        out.push_str(&format!("  {:<10} {:<24} {:<8} {:>5} {:>8} {:>5} {:>8} {:>17}  attested\n", "arm", "model", "kind", "n", "answered", "k", "accuracy", "95% interval"));
        for a in arms {
            let interval = format!("[{}, {}]", cell(a.get("lo")), cell(a.get("hi")));
            out.push_str(&format!(
                "  {:<10} {:<24} {:<8} {:>5} {:>8} {:>5} {:>8} {:>17}  {}\n",
                cell(a.get("name")),
                cell(a.get("model")),
                cell(a.get("kind")),
                cell(a.get("n")),
                cell(a.get("answered")),
                cell(a.get("k")),
                cell(a.get("accuracy")),
                interval,
                cell(a.get("attested"))
            ));
            if let Some(line) = served(a) {
                out.push_str(&line);
                out.push('\n');
            }
        }
    }
    if let Some(p) = run.get("paired").filter(|p| p.is_object()) {
        out.push_str(&format!(
            "  paired {} vs {}: both={} a_only={} b_only={} neither={} mcnemar_p={}\n",
            cell(p.get("a")),
            cell(p.get("b")),
            cell(p.get("both_correct")),
            cell(p.get("a_only")),
            cell(p.get("b_only")),
            cell(p.get("neither")),
            cell(p.get("mcnemar_p"))
        ));
    }
    if let Some(f) = run.get("flags").filter(|f| f.is_object()) {
        let flags: Vec<String> = f.as_object().into_iter().flatten().map(|(k, v)| format!("{k}={}", cell(Some(v)))).collect();
        out.push_str(&format!("  flags: {}\n", flags.join(" ")));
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
            let cloud = Cloud::open(o.api.as_deref()).await?;
            let wait_for = o.wait.unwrap_or_else(|| std::io::stdout().is_terminal());
            let run = run_ask(&cloud, &a, wait_for, POLL, o.json).await?;
            show(&run, o.json)
        }
        Cmd::Show(id, o) => {
            let cloud = Cloud::open(o.api.as_deref()).await?;
            let (code, run) = cloud.read(&id).await?;
            if code != 200 {
                bail!("GET {RUNS}/{id}: HTTP {code}: {}", run["error"].as_str().unwrap_or(""));
            }
            show(&run, o.json)
        }
    }
}

pub(crate) const HELP: &str = "\
hanzo eval run <benchmark> --model <model> [--arm <model>[@provider]]... [--n <count>]
               [--candidate sha256:<hex>] [--hypothesis sha256:<hex>] [--wait | --no-wait] [--api <url>] [--json]
hanzo eval show <run id> [--api <url>] [--json]

The cloud runs the benchmark, grades it and records the result. This command names the benchmark and
the models, then reads the answer: it takes no score, item, answer or time, and sends none.
--n is how many items, never which. Each --arm is a paired baseline run on the same items.";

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
        let Cmd::Run(ask, opts) = parse("run", &a(&["gpqa-diamond", "--model", "zen7", "--arm", "sonnet-5.5@anthropic", "--arm=opus", "--n", "40", "--json", "--no-wait"])).unwrap() else { panic!() };
        assert_eq!(ask.benchmark, "gpqa-diamond");
        assert_eq!(ask.model, "zen7");
        assert_eq!(ask.arms, vec![Arm { model: "sonnet-5.5".into(), provider: Some("anthropic".into()) }, Arm { model: "opus".into(), provider: None }]);
        assert_eq!(ask.n, Some(40));
        assert!(opts.json);
        assert_eq!(opts.wait, Some(false));
    }

    #[test]
    fn no_flag_takes_a_score_an_item_an_answer_or_a_time() {
        for flag in ["--items", "--item", "--prompts", "--score", "--scores", "--metrics", "--gold", "--answers", "--completions", "--when", "--ended", "--created-at", "--seq", "--receipt", "--measures", "--accuracy", "--study", "--suite", "--share", "--mock", "--engine-url", "--checkpoint-sha256"] {
            for form in [vec![flag.to_string(), "x".into()], vec![format!("{flag}=x")]] {
                let mut argv = a(&["gpqa-diamond", "--model", "zen7"]);
                argv.extend(form);
                let err = parse("run", &argv).unwrap_err().to_string();
                assert!(err.contains("unexpected argument"), "{flag}: {err}");
            }
        }
        assert!(parse("show", &a(&["ev_1", "--score", "1"])).is_err());
        assert!(parse("show", &a(&["ev_1", "--model", "zen7"])).is_err());
    }

    #[test]
    fn a_model_is_required_and_ids_are_checked() {
        assert!(parse("run", &a(&["gpqa-diamond"])).is_err());
        assert!(parse("run", &a(&["--model", "zen7"])).is_err());
        assert!(parse("run", &a(&["x", "y", "--model", "zen7"])).is_err());
        assert!(parse("run", &a(&["gpqa-diamond", "--model", "zen7", "--n", "0"])).is_err());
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
        let Cmd::Run(ask, _) = parse("run", &a(&["gpqa-diamond", "--model", "zen7", "--arm", "m@p", "--n", "9", "--candidate", &sha(), "--hypothesis", &sha()])).unwrap() else { panic!() };
        let b = body(&ask);
        assert_eq!(b, json!({"benchmark": "gpqa-diamond", "model": "zen7", "arms": [{"model": "m", "provider": "p"}], "n": 9, "candidate": sha(), "hypothesis": sha()}));
        let mut keys: Vec<&str> = b.as_object().unwrap().keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(keys, ["arms", "benchmark", "candidate", "hypothesis", "model", "n"]);
    }

    #[test]
    fn a_missing_field_reads_dash_and_never_zero() {
        let text = render(&json!({"id": "ev_1", "status": "running", "benchmark": "gpqa-diamond", "arms": [{"name": "a", "model": "zen7", "kind": "engine", "n": 198, "k": 0, "accuracy": 0.0}]}));
        assert!(text.contains("ev_1 running"));
        assert!(text.contains("0.0000"));
        let row = text.lines().find(|l| l.trim_start().starts_with("a ")).unwrap();
        assert!(row.contains(" - "), "answered and the interval are absent, not zero: {row}");
        assert!(!text.contains("paired"));
        assert!(!text.contains("served"), "an arm with no served block prints none");
        assert!(render(&json!({"id": "ev_1", "status": "complete", "paired": {"a": "a", "b": "b", "both_correct": 3, "a_only": 2, "b_only": 1, "neither": 4, "mcnemar_p": 1.0}})).contains("mcnemar_p=1.0000"));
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
    fn served_prints_what_is_present_and_a_terminal_never_reads_an_escape() {
        let digest = "ab".repeat(32);
        let customer = render(&json!({"id": "ev_1", "status": "complete", "arms": [{"name": "a", "model": "zen7", "kind": "engine", "served": {"kind": "engine", "digest": digest}}]}));
        assert!(customer.contains("served: kind=engine digest=abababababab\n"), "{customer}");
        assert!(!customer.contains("identity="), "no identity was sent: {customer}");
        let internal = render(&json!({"id": "ev_1", "status": "complete", "arms": [{"name": "a", "served": {"kind": "provider", "identity": {"provider": "p", "model": "m"}}}]}));
        assert!(internal.contains("digest=- identity="), "{internal}");
        let hostile = render(&json!({"id": "ev_\u{1b}[2J", "status": "complete"}));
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
                log.lock().unwrap().push((line, auth, payload));
                let (code, body) = script.next().unwrap_or((500, "{\"error\":\"script ended\"}".into()));
                let resp = format!("HTTP/1.1 {code} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                let _ = s.write_all(resp.as_bytes()).await;
            }
        });
        (format!("http://127.0.0.1:{}", addr.port()), seen)
    }

    fn ask() -> Ask {
        Ask { benchmark: "gpqa-diamond".into(), model: "zen7".into(), arms: vec![], n: None, candidate: None, hypothesis: None }
    }

    #[tokio::test]
    async fn run_posts_the_body_with_the_callers_token_and_polls_to_a_terminal_status() {
        let (api, seen) = stub(vec![
            (202, r#"{"id":"ev_1","status":"queued"}"#.into()),
            (200, r#"{"id":"ev_1","status":"queued"}"#.into()),
            (200, r#"{"id":"ev_1","status":"running"}"#.into()),
            (200, r#"{"id":"ev_1","status":"complete","n":2,"arms":[{"name":"a","k":1,"n":2}]}"#.into()),
        ])
        .await;
        let cloud = Cloud::with(api, "tok-1".into()).unwrap();
        let run = run_ask(&cloud, &ask(), true, Duration::from_millis(5), true).await.unwrap();
        assert_eq!(run["status"], "complete");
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
    async fn a_refusal_ends_the_wait_and_a_flaky_server_is_retried() {
        let (api, seen) = stub(vec![(202, r#"{"id":"ev_4","status":"queued"}"#.into()), (404, r#"{"error":"not found"}"#.into())]).await;
        let cloud = Cloud::with(api, "t".into()).unwrap();
        let err = run_ask(&cloud, &ask(), true, Duration::from_millis(5), true).await.unwrap_err().to_string();
        assert!(err.contains("HTTP 404") && err.contains("not found"), "{err}");
        assert_eq!(seen.lock().unwrap().len(), 2);

        let (api, seen) = stub(vec![
            (202, r#"{"id":"ev_5","status":"queued"}"#.into()),
            (503, r#"{"error":"busy"}"#.into()),
            (429, r#"{"error":"slow"}"#.into()),
            (200, r#"{"id":"ev_5","status":"complete"}"#.into()),
        ])
        .await;
        let cloud = Cloud::with(api, "t".into()).unwrap();
        let run = run_ask(&cloud, &ask(), true, Duration::from_millis(5), true).await.unwrap();
        assert_eq!(run["status"], "complete");
        assert_eq!(seen.lock().unwrap().len(), 4);

        let (api, _) = stub(vec![(400, r#"{"error":"unknown field items"}"#.into())]).await;
        let cloud = Cloud::with(api, "t".into()).unwrap();
        let err = run_ask(&cloud, &ask(), true, Duration::from_millis(5), true).await.unwrap_err().to_string();
        assert!(err.contains("HTTP 400") && err.contains("unknown field items"), "{err}");
    }
}
