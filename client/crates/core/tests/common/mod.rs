//! A tiny fake engine server for `doctor` tests: `/health` ok, `/v1/models` with a
//! context, or a 401. One connection per request, connection closed after each answer.

use std::net::SocketAddr;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;

/// Each test binary uses a subset of the modes, so unused variants are expected here.
#[allow(
    dead_code,
    reason = "shared helper: every test binary uses only the modes it needs"
)]
pub enum Mode {
    /// Everything answers normally.
    Healthy,
    /// `/health` ok, `/v1/models` answers 401.
    Auth,
    /// `POST /v1/chat/completions` streams the engine's chunk shapes.
    Stream,
    /// The engine was started with `--state-save` and `--state-load`: both endpoints answer 200.
    State,
    /// The engine runs without the state flags: both endpoints answer 400.
    StateOff,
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
            Mode::Healthy | Mode::Stream | Mode::State | Mode::StateOff => reply(
                "200 OK",
                r#"{"object":"list","data":[{"id":"Bonsai-2.5-27B","object":"model","owned_by":"qwen38-engine","created":0,"meta":{"n_ctx":126976,"n_vocab":151936}}]}"#,
            ),
            Mode::Auth => reply(
                "401 Unauthorized",
                r#"{"error":{"message":"unauthorized","type":"authentication_error"}}"#,
            ),
        },
        "/v1/chat/completions" => match mode {
            Mode::Stream => stream_reply(),
            Mode::Auth => reply(
                "401 Unauthorized",
                r#"{"error":{"message":"unauthorized","type":"authentication_error"}}"#,
            ),
            Mode::Healthy | Mode::State | Mode::StateOff => {
                reply("404 Not Found", r#"{"error":{"message":"no route"}}"#)
            }
        },
        "/v1/state/save" => match mode {
            Mode::State => reply(
                "200 OK",
                r#"{"status":"ok","tokens":29927,"bytes":33554432,"seconds":28.4,"path":"/home/gpu/engine.state"}"#,
            ),
            Mode::Auth => reply(
                "401 Unauthorized",
                r#"{"error":{"message":"unauthorized","type":"authentication_error"}}"#,
            ),
            _ => reply(
                "400 Bad Request",
                r#"{"error":{"message":"the server was started without --state-save","type":"invalid_request_error"}}"#,
            ),
        },
        "/v1/state/load" => match mode {
            Mode::State => reply(
                "200 OK",
                r#"{"status":"ok","tokens":29927,"bytes":33554432,"seconds":22.1,"path":"/home/gpu/engine.state"}"#,
            ),
            Mode::Auth => reply(
                "401 Unauthorized",
                r#"{"error":{"message":"unauthorized","type":"authentication_error"}}"#,
            ),
            _ => reply(
                "400 Bad Request",
                r#"{"error":{"message":"the server was started without --state-load","type":"invalid_request_error"}}"#,
            ),
        },
        _ => reply("404 Not Found", r#"{"error":{"message":"no route"}}"#),
    }
}

/// Chunked SSE, the same three phases the engine emits: role chunk, prefill progress,
/// decode with live telemetry, final chunk with usage, then `data: [DONE]`.
fn stream_reply() -> Vec<u8> {
    fn chunk(payload: &str) -> String {
        format!("data: {payload}\n\n")
    }
    let base = r#"{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"Bonsai-2.5-27B","choices":["#;
    let mut body = String::new();
    body += &chunk(&format!(
        r#"{base}{{"index":0,"delta":{{"role":"assistant","content":""}},"finish_reason":null}}]}}"#
    ));
    body += &chunk(&format!(
        r#"{base}{{"index":0,"delta":{{}},"finish_reason":null}}],"x_stats":{{"phase":"prefill","prefill_done":1024,"prefill_total":4100}}}}"#
    ));
    for i in 1..=3u32 {
        body += &chunk(&format!(
            r#"{base}{{"index":0,"delta":{{"content":"t{i} "}},"finish_reason":null}}],"x_stats":{{"phase":"decode","completion_tokens":{i},"tg_tok_s":16.4,"ttft_ms":1839.0}}}}"#
        ));
    }
    body += &chunk(&format!(
        r#"{base}{{"index":0,"delta":{{}},"finish_reason":"stop"}}],"usage":{{"prompt_tokens":41,"completion_tokens":3,"total_tokens":44}},"x_stats":{{"reused_tokens":39,"reuse":0.951,"prefill_s":0.5,"phase":"done","vram_mib":7262.2}}}}"#
    ));
    body += "data: [DONE]\n\n";

    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nX-Accel-Buffering: no\r\n\r\n";
    format!("{head}{:x}\r\n{body}\r\n0\r\n\r\n", body.len()).into_bytes()
}

fn reply(status: &str, body: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .into_bytes()
}
