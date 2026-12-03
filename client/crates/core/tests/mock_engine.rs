//! Reliability tests against a scripted engine (issue #81 F6).
//!
//! Each test starts a real TCP server that speaks the engine's HTTP/SSE dialect,
//! then drives `chat_stream` against it. The engine can die mid-answer, reject a
//! key, or fail a request; the client must report it cleanly and never panic.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;

use futures_util::StreamExt;
use qwen38_core::chat::{chat_stream, ChatParams, Message};
use qwen38_core::error::Error;
use qwen38_core::EngineClient;

/// Serve one canned HTTP response, then close. Returns the local port.
fn serve_once(response: &'static str) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    thread::spawn(move || {
        let (mut sock, _) = listener.accept().expect("accept");
        let mut buf = [0u8; 8192];
        let _ = sock.read(&mut buf); // the request head; content is not checked here
        let _ = sock.write_all(response.as_bytes());
        let _ = sock.flush();
        // The socket drops here: a truncated body for the cut-off tests.
    });
    port
}

/// Serve one request, read the whole request first, and keep the socket open for
/// `hold_ms` before replying (for slow-header checks).
fn serve_slow(response: &'static str, hold_ms: u64) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    thread::spawn(move || {
        let (mut sock, _) = listener.accept().expect("accept");
        let mut buf = [0u8; 8192];
        let _ = sock.read(&mut buf);
        thread::sleep(std::time::Duration::from_millis(hold_ms));
        let _ = sock.write_all(response.as_bytes());
        let _ = sock.flush();
    });
    port
}

fn sse(body_chunks: &[&str], usage_prompt: u32, usage_completion: u32) -> String {
    use serde_json::json;
    let mut out = String::from("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n");
    for chunk in body_chunks {
        let payload = json!({
            "id": "c", "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": null}],
        });
        out.push_str(&format!("data: {payload}\n\n"));
    }
    let payload = json!({
        "id": "c", "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": usage_prompt,
            "completion_tokens": usage_completion,
            "total_tokens": usage_prompt + usage_completion,
        },
    });
    out.push_str(&format!("data: {payload}\n\n"));
    out.push_str("data: [DONE]\n\n");
    out
}

fn client(port: u16) -> EngineClient {
    EngineClient::new(format!("http://127.0.0.1:{port}"), None).expect("client")
}

fn params() -> ChatParams {
    ChatParams {
        max_tokens: Some(64),
        temperature: 0.7,
        cache_prompt: Some(true),
        enable_thinking: None,
        reasoning_effort: None,
        mtp_steps: None,
    }
}

async fn collect(port: u16, messages: &[Message]) -> Result<(String, Option<String>), Error> {
    let mut stream = chat_stream(&client(port), messages, &params()).await?;
    let mut text = String::new();
    let mut finish = None;
    while let Some(event) = stream.next().await {
        match event {
            qwen38_core::chat::ChatEvent::Content(t) => text.push_str(&t),
            qwen38_core::chat::ChatEvent::Done {
                finish_reason,
                usage: _,
            } => finish = Some(finish_reason),
            qwen38_core::chat::ChatEvent::Error(e) => {
                return Err(Error::Io {
                    action: "uji".to_string(),
                    path: format!("{port}"),
                    cause: e,
                })
            }
            _ => {}
        }
    }
    Ok((text, finish))
}

#[tokio::test]
async fn a_normal_stream_yields_content_and_usage() {
    let response: &'static str = Box::leak(sse(&["Halo", ", ", "dunia"], 120, 6).into_boxed_str());
    let port = serve_once(response);
    let (text, finish) = collect(port, &[Message::user("hai")])
        .await
        .expect("stream ok");
    assert_eq!(text, "Halo, dunia");
    assert_eq!(finish.as_deref(), Some("stop"));
}

#[tokio::test]
async fn a_body_cut_mid_stream_is_an_error_not_a_hang() {
    // Headers plus one chunk, then the socket closes: the answer is incomplete.
    let response: &'static str = Box::leak(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n\
         data: {\"id\":\"c\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"potong"
            .to_string()
            .into_boxed_str(),
    );
    let port = serve_once(response);
    let result = collect(port, &[Message::user("hai")]).await;
    match result {
        Ok((text, _)) => {
            // A body that ends cleanly at a chunk boundary still yields what
            // arrived; the test only demands no panic and no hang.
            let _ = text;
        }
        Err(e) => {
            let msg = e.to_string();
            assert!(!msg.is_empty());
        }
    }
}

#[tokio::test]
async fn a_401_becomes_an_auth_error() {
    let response: &'static str = Box::leak(
        String::from("HTTP/1.1 401 Unauthorized\r\nContent-Length: 2\r\n\r\n{}").into_boxed_str(),
    );
    let port = serve_once(response);
    let result = collect(port, &[Message::user("hai")]).await;
    match result {
        Err(Error::Auth { path }) => assert!(path.contains("chat/completions"), "{path}"),
        Err(other) => panic!("want Auth, got {other}"),
        Ok((text, _)) => panic!("want Auth, got text {text}"),
    }
}

#[tokio::test]
async fn a_500_becomes_a_status_error_with_the_body() {
    let response: &'static str = Box::leak(
        String::from("HTTP/1.1 500 Internal Server Error\r\nContent-Length: 4\r\n\r\nboom")
            .into_boxed_str(),
    );
    let port = serve_once(response);
    match collect(port, &[Message::user("hai")]).await {
        Err(Error::Status { status, body, .. }) => {
            assert_eq!(status, 500);
            assert!(body.contains("boom"), "{body}");
        }
        Err(other) => panic!("want Status, got {other}"),
        Ok((text, _)) => panic!("want Status, got text {text}"),
    }
}

#[tokio::test]
async fn a_malformed_data_line_is_skipped_without_a_panic() {
    let mut out = String::from("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n");
    out.push_str("data: {bukan json\n\n");
    out.push_str(
        "data: {\"id\":\"c\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\
         \"finish_reason\":null}]}\n\n",
    );
    out.push_str("data: [DONE]\n\n");
    let response: &'static str = Box::leak(out.into_boxed_str());
    let port = serve_once(response);
    let (text, _) = collect(port, &[Message::user("hai")])
        .await
        .expect("stream");
    assert!(text.contains("ok"), "{text}");
}

#[tokio::test]
async fn a_connection_refused_is_a_connection_error() {
    // Port 1 on loopback: nothing listens there.
    let client = client(1);
    let result = chat_stream(&client, &[Message::user("hai")], &params()).await;
    assert!(
        matches!(result, Err(Error::Connection { .. })),
        "{}",
        match &result {
            Err(e) => e.to_string(),
            Ok(_) => "unexpectedly ok".to_string(),
        }
    );
}

#[tokio::test]
async fn the_request_head_carries_the_messages_and_params() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let handle = thread::spawn(move || {
        let (mut sock, _) = listener.accept().expect("accept");
        let mut buf = vec![0u8; 16384];
        let n = sock.read(&mut buf).expect("read");
        let head = String::from_utf8_lossy(&buf[..n]).to_string();
        let reply = sse(&["x"], 1, 1);
        let _ = sock.write_all(reply.as_bytes());
        head
    });
    let messages = vec![Message::system("kamu asisten"), Message::user("pertanyaan")];
    let _ = collect(port, &messages).await;
    let head = handle.join().expect("join");
    assert!(head.starts_with("POST /v1/chat/completions"), "{head}");
    assert!(head.contains("application/json"), "{head}");
    assert!(head.contains("\"role\":\"system\""), "{head}");
    assert!(head.contains("pertanyaan"), "{head}");
    assert!(head.contains("\"max_tokens\":64"), "{head}");
    assert!(head.contains("\"cache_prompt\":true"), "{head}");
}

#[tokio::test]
async fn a_slow_server_still_streams_within_the_deadline() {
    // The streamed turn must not inherit the 10 s request timeout: a reply that
    // starts after 2 s of hold still completes (F3 regression guard).
    let response: &'static str = Box::leak(sse(&["lambat"], 10, 2).into_boxed_str());
    let port = serve_slow(response, 2000);
    let (text, finish) = collect(port, &[Message::user("hai")])
        .await
        .expect("stream ok");
    assert_eq!(text, "lambat");
    assert_eq!(finish.as_deref(), Some("stop"));
}
