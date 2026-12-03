//! Streaming chat against the fake engine server: the whole event sequence, in order.

mod common;

use futures_util::StreamExt;
use qwen38_core::chat::{chat_stream, ChatEvent, ChatParams, Message};

fn url(addr: std::net::SocketAddr) -> String {
    format!("http://{addr}")
}

#[tokio::test]
async fn stream_carries_prefill_content_and_final_usage() {
    let mock = common::spawn(common::Mode::Stream).await;
    let client = qwen38_core::EngineClient::new(url(mock.addr), None).expect("client");
    let messages = vec![Message::user("hai")];

    let mut stream = chat_stream(&client, &messages, &ChatParams::default())
        .await
        .expect("stream");
    let mut text = String::new();
    let mut events: Vec<ChatEvent> = Vec::new();
    while let Some(event) = stream.next().await {
        match &event {
            ChatEvent::Content(t) => text.push_str(t),
            ChatEvent::Reasoning(t) => text.push_str(t),
            _ => {}
        }
        let terminal = matches!(event, ChatEvent::Done { .. } | ChatEvent::Error(_));
        events.push(event);
        if terminal {
            break;
        }
    }

    assert!(
        events.iter().any(|e| matches!(
            e,
            ChatEvent::Prefill {
                done: 1024,
                total: 4100
            }
        )),
        "prefill progress missing: {events:?}"
    );
    assert!(
        events.iter().any(|e| matches!(e, ChatEvent::Live { .. })),
        "live telemetry missing"
    );
    assert_eq!(text, "t1 t2 t3 ");
    match events.last().expect("done event") {
        ChatEvent::Done {
            finish_reason,
            usage,
        } => {
            assert_eq!(finish_reason, "stop");
            assert_eq!(usage.prompt_tokens, 41);
            assert_eq!(usage.reused_tokens, 39);
            assert_eq!(usage.fresh_prompt_tokens(), 2);
            assert!((usage.reuse - 0.951).abs() < 1e-9);
            assert_eq!(usage.vram_mib, Some(7262.2));
        }
        other => panic!("expected done, got {other:?}"),
    }
    mock.handle.abort();
}

#[tokio::test]
async fn wrong_key_is_rejected_before_the_stream_starts() {
    let mock = common::spawn(common::Mode::Auth).await;
    let client =
        qwen38_core::EngineClient::new(url(mock.addr), Some("wrong".to_string())).expect("client");
    let err = chat_stream(&client, &[Message::user("hai")], &ChatParams::default())
        .await
        .err()
        .expect("auth error");
    assert!(matches!(err, qwen38_core::Error::Auth { .. }), "{err:?}");
    assert_eq!(err.exit_code(), 2);
    mock.handle.abort();
}
