//! The door between an outside agent and the model endpoint.
//!
//! A sample names every model call behind it and the model that answered, and no
//! outside agent reports either. The agent is pointed here instead: a request and
//! its answer pass through as they are, and each call's id and model are kept. The
//! endpoint's credential is added on the way, so the agent never holds it.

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
/// Headers that belong to one connection, or to the credential added here.
const OURS: [&str; 6] =
    ["host", "connection", "content-length", "transfer-encoding", "accept-encoding", "authorization"];

/// One answered model call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Call {
    pub id: String,
    pub model: String,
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
    calls: Arc<Mutex<Vec<Call>>>,
    door: JoinHandle<()>,
}

impl Relay {
    pub(super) async fn open(to: Endpoint) -> Result<Relay> {
        let api = reqwest::Url::parse(&to.api).with_context(|| format!("the model endpoint `{}`", to.api))?;
        let loopback = matches!(api.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"));
        let http = build_http_client(loopback, SILENCE)?;
        let listener = TcpListener::bind("127.0.0.1:0").await.context("opening the relay")?;
        let url = format!("http://{}", listener.local_addr()?);
        let calls = Arc::new(Mutex::new(Vec::new()));
        let kept = Arc::clone(&calls);
        let door = tokio::spawn(async move {
            // Dropped with this task, so nothing of a closed relay is left running.
            let mut open = JoinSet::new();
            while let Ok((agent, _)) = listener.accept().await {
                while open.try_join_next().is_some() {}
                let (api, to, http, kept) = (api.clone(), to.clone(), http.clone(), Arc::clone(&kept));
                open.spawn(async move {
                    // A connection either side drops ends that call and no other.
                    let _ = pass(agent, api, &to, &http, &kept).await;
                });
            }
        });
        Ok(Relay { url, calls, door })
    }

    /// The calls answered so far, in the order their answers began.
    pub(super) fn calls(&self) -> Vec<Call> {
        self.calls.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }
}

impl Drop for Relay {
    fn drop(&mut self) {
        self.door.abort();
    }
}

/// Send the one request on `agent` to `api` and its answer back.
async fn pass(
    mut agent: TcpStream,
    mut api: reqwest::Url,
    to: &Endpoint,
    http: &reqwest::Client,
    calls: &Mutex<Vec<Call>>,
) -> Result<()> {
    let (head, body) = take(&mut agent).await?;
    let mut lines = head.split("\r\n");
    let mut first = lines.next().unwrap_or_default().split(' ');
    let (method, target) = (first.next().unwrap_or_default(), first.next().unwrap_or_default());
    // Only the path is the agent's to choose; the host is the endpoint's.
    let (path, query) = target.split_once('?').map_or((target, None), |(path, query)| (path, Some(query)));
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
            agent.write_all(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await?;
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

    let mut unread = answer.status().is_success().then(Vec::new);
    while let Some(piece) = answer.chunk().await? {
        // Kept before it is passed on: an agent may leave on the last piece.
        if let Some(text) = &mut unread {
            text.extend_from_slice(&piece);
            if let Some(call) = call(&headers, text) {
                calls.lock().unwrap_or_else(PoisonError::into_inner).push(call);
                unread = None;
            }
        }
        agent.write_all(&piece).await?;
    }
    agent.shutdown().await?;
    Ok(())
}

fn ours(name: &str) -> bool {
    OURS.iter().any(|ours| name.trim().eq_ignore_ascii_case(ours))
}

/// The head and the body of the request on `agent`.
async fn take(agent: &mut TcpStream) -> Result<(String, Vec<u8>)> {
    let mut read = Vec::new();
    let end = loop {
        if let Some(end) = read.windows(4).position(|four| four == b"\r\n\r\n") {
            break end;
        }
        if read.len() > 1 << 20 || agent.read_buf(&mut read).await? == 0 {
            bail!("not a request");
        }
    };
    let mut body = read.split_off(end + 4);
    read.truncate(end);
    let head = String::from_utf8(read)?;
    let length = head
        .split("\r\n")
        .filter_map(|line| line.split_once(':'))
        .find(|(name, _)| name.trim().eq_ignore_ascii_case("content-length"))
        .map_or(Ok(0), |(_, value)| value.trim().parse::<usize>())?;
    if length > LARGEST {
        bail!("a request of {length} bytes");
    }
    while body.len() < length {
        if agent.read_buf(&mut body).await? == 0 {
            bail!("the request ended early");
        }
    }
    Ok((head, body))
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
                if let Ok(request) = take(&mut stream).await {
                    kept.lock().expect("the list").push(request);
                    let _ = stream.write_all(answer.as_bytes()).await;
                }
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
            .header("Authorization", "Bearer agent")
            .header("X-Mine", "1")
            .body("{\"input\":\"hi\"}")
            .send()
            .await
            .expect("an answer");
        assert_eq!(answer.headers()["content-type"], "text/event-stream");
        let text = answer.text().await.expect("the whole answer");
        assert!(STREAM.ends_with(&text) && text.contains("response.completed"), "{text}");
        assert_eq!(relay.calls(), [Call { id: "resp_1".into(), model: "m".into() }]);

        let sent = sent.lock().expect("the list");
        let (head, body) = &sent[0];
        let head = head.to_ascii_lowercase();
        assert!(head.starts_with("post /v1/responses?a=b http/1.1"), "{head}");
        for line in ["authorization: bearer secret", "x-org-id: hanzo", "x-mine: 1"] {
            assert!(head.lines().any(|had| had == line), "{line} in {head}");
        }
        assert!(!head.contains("bearer agent"), "{head}");
        assert_eq!(body, b"{\"input\":\"hi\"}");
    }

    #[tokio::test]
    async fn an_answer_that_is_not_a_call_is_not_kept() {
        for answer in [
            "HTTP/1.1 200 OK\r\nContent-Length: 11\r\nConnection: close\r\n\r\n{\"data\":[]}",
            "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 23\r\nConnection: close\r\n\r\n{\"id\":\"e\",\"model\":\"m\"} ",
        ] {
            let (api, _) = endpoint(answer).await;
            let relay = Relay::open(Endpoint { api, token: String::new(), org: None }).await.expect("a relay");
            let status = reqwest::get(format!("{}/v1/models", relay.url)).await.expect("an answer").status();
            assert!(answer.contains(status.as_str()));
            assert!(relay.calls().is_empty(), "{:?}", relay.calls());
        }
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
