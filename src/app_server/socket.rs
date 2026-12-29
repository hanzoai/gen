//! The session's own socket: a WebSocket in front of [`run_io`](super::run_io), one message a
//! text frame. On Unix it is a socket file in a directory only this user can enter; on Windows
//! a loopback port that wants the run's bearer token.

use anyhow::{Context, Result};
use futures_util::{SinkExt, StreamExt};
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};
use tokio_tungstenite::tungstenite::Message;

use super::{run_io, AppServerConfig};
use crate::host::Host;
use crate::root::Root;

/// A listening app server. Dropping it stops it and removes the socket.
pub struct Listening {
    /// What `dev --remote` takes.
    pub address: String,
    /// The bearer token the client must send, where the socket is a port.
    pub token: Option<String>,
    accept: tokio::task::JoinHandle<()>,
    #[cfg(unix)]
    _dir: tempfile::TempDir,
}

impl Drop for Listening {
    fn drop(&mut self) {
        self.accept.abort();
    }
}

/// Carry one connection: frames become lines into the server, its lines become frames.
async fn serve<S>(stream: S, cfg: AppServerConfig, root: Root, host: Arc<dyn Host>, token: Option<String>)
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    use tokio_tungstenite::tungstenite::handshake::server::{ErrorResponse, Request, Response};
    #[allow(clippy::result_large_err)]
    let check = move |request: &Request, response: Response| {
        let given = request.headers().get("authorization").and_then(|v| v.to_str().ok());
        match &token {
            Some(token) if given != Some(format!("Bearer {token}").as_str()) => {
                let mut refused = ErrorResponse::new(None);
                *refused.status_mut() = tokio_tungstenite::tungstenite::http::StatusCode::UNAUTHORIZED;
                Err(refused)
            }
            _ => Ok(response),
        }
    };
    let Ok(socket) = tokio_tungstenite::accept_hdr_async(stream, check).await else {
        return;
    };
    let (mut sink, mut frames) = socket.split();
    let (mut to_server, server_in) = tokio::io::duplex(64 * 1024);
    let (server_out, from_server) = tokio::io::duplex(64 * 1024);
    let server = tokio::spawn(run_io(cfg, root, host, BufReader::new(server_in), server_out));
    let outward = tokio::spawn(async move {
        let mut lines = BufReader::new(from_server).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            if sink.send(Message::text(line)).await.is_err() {
                break;
            }
        }
        let _ = sink.close().await;
    });
    while let Some(Ok(frame)) = frames.next().await {
        let Message::Text(text) = frame else {
            continue;
        };
        // A frame is one message: any newline in it is whitespace between JSON tokens.
        let line = text.as_str().replace('\n', " ") + "\n";
        if to_server.write_all(line.as_bytes()).await.is_err() {
            break;
        }
    }
    drop(to_server);
    let _ = server.await;
    let _ = outward.await;
}

/// Listen on a new private socket and serve whoever connects to it.
#[cfg(unix)]
pub async fn listen(cfg: AppServerConfig, root: Root, host: Arc<dyn Host>) -> Result<Listening> {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::Builder::new()
        .prefix("gen-")
        .permissions(std::fs::Permissions::from_mode(0o700))
        .tempdir()
        .context("creating the session socket's directory")?;
    let path = dir.path().join("app.sock");
    let listener = tokio::net::UnixListener::bind(&path)
        .with_context(|| format!("listening on {}", path.display()))?;
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))?;
    let accept = tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            tokio::spawn(serve(stream, cfg.clone(), root.clone(), host.clone(), None));
        }
    });
    Ok(Listening { address: format!("unix://{}", path.display()), token: None, accept, _dir: dir })
}

/// Listen on a loopback port, for a client that sends the run's token.
#[cfg(windows)]
pub async fn listen(cfg: AppServerConfig, root: Root, host: Arc<dyn Host>) -> Result<Listening> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .context("listening on a loopback port")?;
    let address = format!("ws://{}", listener.local_addr()?);
    let mut secret = [0u8; 32];
    rand::RngCore::fill_bytes(&mut rand::rngs::OsRng, &mut secret);
    let token: String = secret.iter().map(|b| format!("{b:02x}")).collect();
    let expected = token.clone();
    let accept = tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            tokio::spawn(serve(stream, cfg.clone(), root.clone(), host.clone(), Some(expected.clone())));
        }
    });
    Ok(Listening { address, token: Some(token), accept })
}
