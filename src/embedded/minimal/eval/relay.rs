//! The door between an outside agent and the model endpoint.
//!
//! A sample names every model call behind it and the model that answered, and no
//! outside agent reports either. The agent is pointed here instead: a request and
//! its answer pass through as they are, and each call's id and model are kept. The
//! agent holds a key to this door alone: the endpoint's credential is put on past it,
//! and only a request with that key, for a model call, goes further.

use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::{JoinHandle, JoinSet};

use super::super::build_http_client;
use super::super::protocol::request_id;

/// Longest silence of the model before a call is given up, as in Gen's own loop.
const SILENCE: Duration = Duration::from_secs(180);
/// Largest request taken from the agent.
const LARGEST: usize = 256 << 20;
/// What an agent may ask for.
const OPEN: [&str; 3] = ["/v1/responses", "/v1/chat/completions", "/v1/models"];
/// Headers that belong to one connection, or say who asks.
const OURS: [&str; 7] =
    ["host", "connection", "content-length", "transfer-encoding", "accept-encoding", "authorization", "x-org-id"];

/// One answered model call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Call {
    pub id: String,
    pub model: String,
}

/// What came back so far.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct Heard {
    /// The answered calls, in the order their answers began.
    pub calls: Vec<Call>,
    /// Answers to a call that did not say who gave them.
    pub unnamed: usize,
}

/// Where the relay sends, and as whom.
#[derive(Clone)]
pub(super) struct Endpoint {
    pub api: String,
    pub token: String,
    pub org: Option<String>,
}

pub(super) struct Relay {
    pub url: String,
    /// What opens this door, and nothing else.
    pub key: String,
    heard: Arc<Mutex<Heard>>,
    door: JoinHandle<()>,
}

impl Relay {
    pub(super) async fn open(to: Endpoint) -> Result<Relay> {
        let api = reqwest::Url::parse(&to.api).with_context(|| format!("the model endpoint `{}`", to.api))?;
        let loopback = matches!(api.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"));
        let http = build_http_client(loopback, SILENCE)?;
        let listener = TcpListener::bind("127.0.0.1:0").await.context("opening the relay")?;
        let url = format!("http://{}", listener.local_addr()?);
        let key = format!("{:032x}", rand::random::<u128>());
        let heard = Arc::new(Mutex::new(Heard::default()));
        let (asked, kept) = (format!("Bearer {key}"), Arc::clone(&heard));
        let door = tokio::spawn(async move {
            // Dropped with this task, so nothing of a closed relay is left running.
            let mut open = JoinSet::new();
            while let Ok((agent, _)) = listener.accept().await {
                while open.try_join_next().is_some() {}
                let (asked, kept) = (asked.clone(), Arc::clone(&kept));
                let (api, to, http) = (api.clone(), to.clone(), http.clone());
                open.spawn(async move {
                    // A connection either side drops ends that call and no other.
                    let _ = pass(agent, &asked, api, &to, &http, &kept).await;
                });
            }
        });
        Ok(Relay { url, key, heard, door })
    }

    pub(super) fn heard(&self) -> Heard {
        self.heard.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }
}

impl Drop for Relay {
    fn drop(&mut self) {
        self.door.abort();
    }
}

/// Send the one request on `agent`, when it is `asked` for rightly, to `api` and its answer back.
async fn pass(
    mut agent: TcpStream,
    asked: &str,
    mut api: reqwest::Url,
    to: &Endpoint,
    http: &reqwest::Client,
    heard: &Mutex<Heard>,
) -> Result<()> {
    let (head, begun) = head(&mut agent).await?;
    if field(&head, "authorization") != Some(asked) {
        return refuse(&mut agent, "401 Unauthorized").await;
    }
    let body = body(&mut agent, &head, begun).await?;
    let mut lines = head.split("\r\n");
    let mut first = lines.next().unwrap_or_default().split(' ');
    let (method, target) = (first.next().unwrap_or_default(), first.next().unwrap_or_default());
    // Only the path is the agent's to choose; the host is the endpoint's.
    let (path, query) = target.split_once('?').map_or((target, None), |(path, query)| (path, Some(query)));
    if !OPEN.contains(&path) {
        return refuse(&mut agent, "404 Not Found").await;
    }
    api.set_path(path);
    api.set_query(query);
    let mut request = http.request(method.parse()?, api);
    for (name, value) in lines.filter_map(|line| line.split_once(':')).filter(|(name, _)| !ours(name)) {
        request = request.header(name.trim(), value.trim());
    }
    if !to.token.is_empty() {
        request = request.bearer_auth(&to.token);
    }
    if let Some(org) = to.org.as_deref().filter(|org| !org.is_empty()) {
        request = request.header("X-Org-Id", org);
    }
    let mut answer = match request.body(body).send().await {
        Ok(answer) => answer,
        Err(error) => {
            refuse(&mut agent, "502 Bad Gateway").await?;
            return Err(error.into());
        }
    };

    let headers: Vec<(String, String)> = answer
        .headers()
        .iter()
        .filter(|(name, _)| !ours(name.as_str()))
        .filter_map(|(name, value)| Some((name.to_string(), value.to_str().ok()?.to_string())))
        .collect();
    let mut head = format!("HTTP/1.1 {}\r\n", answer.status());
    for (name, value) in &headers {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    head.push_str("Connection: close\r\n\r\n");
    agent.write_all(head.as_bytes()).await?;

    let mut unread = (method == "POST" && answer.status().is_success()).then(Vec::new);
    if unread.is_some() {
        heard.lock().unwrap_or_else(PoisonError::into_inner).unnamed += 1;
    }
    while let Some(piece) = answer.chunk().await? {
        // Kept before it is passed on: an agent may leave on the last piece.
        if let Some(text) = &mut unread {
            text.extend_from_slice(&piece);
            if let Some(call) = call(&headers, text) {
                let mut heard = heard.lock().unwrap_or_else(PoisonError::into_inner);
                heard.unnamed -= 1;
                heard.calls.push(call);
                unread = None;
            }
        }
        agent.write_all(&piece).await?;
    }
    agent.shutdown().await?;
    Ok(())
}

async fn refuse(agent: &mut TcpStream, why: &str) -> Result<()> {
    let answer = format!("HTTP/1.1 {why}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
    Ok(agent.write_all(answer.as_bytes()).await?)
}

/// The value of the header `name` in `head`.
fn field<'a>(head: &'a str, name: &str) -> Option<&'a str> {
    let named = |line: &'a str| line.split_once(':').filter(|(had, _)| had.trim().eq_ignore_ascii_case(name));
    head.split("\r\n").find_map(named).map(|(_, value)| value.trim())
}

fn ours(name: &str) -> bool {
    OURS.iter().any(|ours| name.trim().eq_ignore_ascii_case(ours))
}

/// The head of the request on `agent`, and what of its body came with it.
async fn head(agent: &mut TcpStream) -> Result<(String, Vec<u8>)> {
    let mut read = Vec::new();
    let end = loop {
        if let Some(end) = read.windows(4).position(|four| four == b"\r\n\r\n") {
            break end;
        }
        if read.len() > 1 << 20 || agent.read_buf(&mut read).await? == 0 {
            bail!("not a request");
        }
    };
    let begun = read.split_off(end + 4);
    read.truncate(end);
    Ok((String::from_utf8(read)?, begun))
}

/// The whole body of the request with this `head`, of which `body` has come.
async fn body(agent: &mut TcpStream, head: &str, mut body: Vec<u8>) -> Result<Vec<u8>> {
    let length = field(head, "content-length").map_or(Ok(0), str::parse::<usize>)?;
    if length > LARGEST {
        bail!("a request of {length} bytes");
    }
    while body.len() < length {
        if agent.read_buf(&mut body).await? == 0 {
            bail!("the request ended early");
        }
    }
    Ok(body)
}

/// The call an answer begins with: a JSON body, or the first event of a stream that
/// says who answers. Responses events hold it under `response`, chat chunks at the top.
fn call(headers: &[(String, String)], text: &[u8]) -> Option<Call> {
    let text = String::from_utf8_lossy(text);
    let whole = serde_json::from_str::<Value>(&text).ok();
    let events = text
        .lines()
        .filter_map(|line| line.strip_prefix("data:"))
        .filter_map(|data| serde_json::from_str::<Value>(data.trim()).ok());
    whole.into_iter().chain(events).find_map(|said| {
        let said = said.get("response").unwrap_or(&said);
        Some(Call {
            model: said.get("model")?.as_str()?.to_string(),
            id: request_id(headers, said)?,
        })
    })
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// An endpoint that answers every call the same way, and what it was sent.
    pub(crate) async fn endpoint(answer: &'static str) -> (String, Arc<Mutex<Vec<(String, Vec<u8>)>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
        let url = format!("http://{}", listener.local_addr().expect("its address"));
        let sent = Arc::new(Mutex::new(Vec::new()));
        let kept = Arc::clone(&sent);
        tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let Ok((head, begun)) = head(&mut stream).await else { continue };
                let Ok(body) = body(&mut stream, &head, begun).await else { continue };
                kept.lock().expect("the list").push((head, body));
                let _ = stream.write_all(answer.as_bytes()).await;
            }
        });
        (url, sent)
    }

    pub(crate) const STREAM: &str = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n\
        event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"m\"}}\n\n\
        event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"model\":\"m\"}}\n\n";

    #[tokio::test]
    async fn a_call_passes_through_and_is_kept_once() {
        let (api, sent) = endpoint(STREAM).await;
        let to = Endpoint { api: format!("{api}/v1"), token: "secret".into(), org: Some("hanzo".into()) };
        let relay = Relay::open(to).await.expect("a relay");
        let answer = reqwest::Client::new()
            .post(format!("{}/v1/responses?a=b", relay.url))
            .bearer_auth(&relay.key)
            .header("X-Mine", "1")
            .header("X-Org-Id", "another")
            .body("{\"input\":\"hi\"}")
            .send()
            .await
            .expect("an answer");
        assert_eq!(answer.headers()["content-type"], "text/event-stream");
        let text = answer.text().await.expect("the whole answer");
        assert!(STREAM.ends_with(&text) && text.contains("response.completed"), "{text}");
        assert_eq!(relay.heard(), Heard { calls: vec![Call { id: "resp_1".into(), model: "m".into() }], unnamed: 0 });

        let sent = sent.lock().expect("the list");
        let (head, body) = &sent[0];
        let head = head.to_ascii_lowercase();
        assert!(head.starts_with("post /v1/responses?a=b http/1.1"), "{head}");
        for line in ["authorization: bearer secret", "x-org-id: hanzo", "x-mine: 1"] {
            assert!(head.lines().any(|had| had == line), "{line} in {head}");
        }
        assert!(!head.contains(&relay.key) && !head.contains("another"), "{head}");
        assert_eq!(body, b"{\"input\":\"hi\"}");
    }

    #[tokio::test]
    async fn an_answer_that_names_no_model_is_counted_and_a_refusal_is_not() {
        for (answer, unnamed) in [
            ("HTTP/1.1 200 OK\r\nContent-Length: 11\r\nConnection: close\r\n\r\n{\"data\":[]}", 1),
            ("HTTP/1.1 500 Internal Server Error\r\nContent-Length: 22\r\nConnection: close\r\n\r\n{\"id\":\"e\",\"model\":\"m\"}", 0),
        ] {
            let (api, _) = endpoint(answer).await;
            let relay = Relay::open(Endpoint { api, token: String::new(), org: None }).await.expect("a relay");
            let call = reqwest::Client::new().post(format!("{}/v1/responses", relay.url)).bearer_auth(&relay.key);
            let reply = call.body("{}").send().await.expect("an answer");
            assert!(answer.contains(reply.status().as_str()));
            reply.bytes().await.expect("the whole answer");
            assert_eq!(relay.heard(), Heard { calls: Vec::new(), unnamed });
        }
    }

    #[tokio::test]
    async fn only_the_agent_and_only_a_model_call_get_past_the_door() {
        let (api, sent) = endpoint(STREAM).await;
        let relay = Relay::open(Endpoint { api, token: "secret".into(), org: None }).await.expect("a relay");
        for (path, key, status) in [
            ("/v1/responses", "", 401),
            ("/v1/responses", "guess", 401),
            ("/v1/learning/identity", relay.key.as_str(), 404),
            ("/v1/responses/../keys", relay.key.as_str(), 404),
        ] {
            let mut door = TcpStream::connect(relay.url.trim_start_matches("http://")).await.expect("the door");
            let asked = format!("POST {path} HTTP/1.1\r\nAuthorization: Bearer {key}\r\nContent-Length: 0\r\n\r\n");
            door.write_all(asked.as_bytes()).await.expect("asked");
            let mut answer = String::new();
            door.read_to_string(&mut answer).await.expect("an answer");
            assert!(answer.starts_with(&format!("HTTP/1.1 {status} ")), "{path} {key}: {answer}");
        }
        assert!(sent.lock().expect("the list").is_empty());
        assert_eq!(relay.heard(), Heard::default());
    }

    #[test]
    fn a_call_is_read_from_each_shape_of_answer() {
        let ids = [("X-Request-Id".to_string(), "r-9".to_string())];
        let named = |id: &str| Some(Call { id: id.into(), model: "m".into() });
        assert_eq!(call(&[], b"{\"id\":\"c1\",\"model\":\"m\"}"), named("c1"));
        assert_eq!(call(&ids, b"data: {\"id\":\"c1\",\"model\":\"m\"}\n\n"), named("r-9"));
        assert_eq!(call(&[], b": wait\n\ndata: {\"id\":\"c1\",\"mod"), None);
        assert_eq!(call(&[], b"data: [DONE]\n\n"), None);
    }
}
