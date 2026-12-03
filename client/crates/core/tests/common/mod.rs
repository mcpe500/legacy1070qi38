//! A tiny fake engine server for `doctor` tests: `/health` ok, `/v1/models` with a
//! context, or a 401. One connection per request, connection closed after each answer.

use std::net::SocketAddr;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;

pub enum Mode {
    /// Everything answers normally.
    Healthy,
    /// `/health` ok, `/v1/models` answers 401.
    Auth,
}

pub struct Mock {
    pub addr: SocketAddr,
    pub handle: JoinHandle<()>,
}

pub async fn spawn(mode: Mode) -> Mock {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let handle = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let mut buf = [0u8; 8192];
            let n = match sock.read(&mut buf).await {
                Ok(n) => n,
                Err(_) => break,
            };
            if n == 0 {
                break;
            }
            let head = String::from_utf8_lossy(&buf[..n]).to_string();
            let path = head
                .lines()
                .next()
                .and_then(|line| line.split_whitespace().nth(1))
                .unwrap_or("")
                .to_string();
            let _ = sock.write_all(&route(&mode, &path)).await;
            let _ = sock.flush().await;
            let _ = sock.shutdown().await;
        }
    });
    Mock { addr, handle }
}

fn route(mode: &Mode, path: &str) -> Vec<u8> {
    match path {
        "/health" => reply("200 OK", r#"{"status":"ok","busy":false}"#),
        "/v1/models" => match mode {
            Mode::Healthy => reply(
                "200 OK",
                r#"{"object":"list","data":[{"id":"Bonsai-2.5-27B","object":"model","owned_by":"qwen38-engine","created":0,"meta":{"n_ctx":126976,"n_vocab":151936}}]}"#,
            ),
            Mode::Auth => reply(
                "401 Unauthorized",
                r#"{"error":{"message":"unauthorized","type":"authentication_error"}}"#,
            ),
        },
        _ => reply("404 Not Found", r#"{"error":{"message":"no route"}}"#),
    }
}

fn reply(status: &str, body: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .into_bytes()
}
