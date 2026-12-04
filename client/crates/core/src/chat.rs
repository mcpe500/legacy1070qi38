//! Streaming chat over `/v1/chat/completions` (OpenAI-compatible body).
//!
//! The engine emits SSE chunks with `choices[0].delta.content`, a progress chunk
//! while prefill runs (`x_stats.phase == "prefill"`), live telemetry during decode
//! (`phase == "decode"`), and a final chunk carrying `usage` plus the full `x_stats`.

use std::pin::Pin;

use futures_util::StreamExt;
use serde_json::{json, Value};

use crate::engine::EngineClient;
use crate::error::Error;
use crate::sse::{Event, SseParser};

/// How long one streamed turn may take. Effectively no limit: the connect timeout of
/// the client still applies, and a stalled server shows up as a body error instead.
pub const STREAM_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(24 * 3600);

#[derive(Debug, Clone, PartialEq)]
pub struct Message {
    pub role: String,
    pub content: String,
}

impl Message {
    /// Any role, for saved transcripts. The engine only accepts system,
    /// developer, user, and assistant; the caller must not feed others back.
    pub fn new(role: &str, content: &str) -> Self {
        Message {
            role: role.to_string(),
            content: content.to_string(),
        }
    }

    pub fn system(content: impl Into<String>) -> Self {
        Message {
            role: "system".to_string(),
            content: content.into(),
        }
    }
    pub fn user(content: impl Into<String>) -> Self {
        Message {
            role: "user".to_string(),
            content: content.into(),
        }
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        Message {
            role: "assistant".to_string(),
            content: content.into(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChatParams {
    pub max_tokens: Option<u32>,
    pub temperature: f32,
    /// Leave `None` for the server default.
    pub cache_prompt: Option<bool>,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<String>,
    pub mtp_steps: Option<i32>,
}

impl Default for ChatParams {
    fn default() -> Self {
        ChatParams {
            max_tokens: None,
            temperature: 0.7,
            cache_prompt: None,
            enable_thinking: None,
            reasoning_effort: None,
            mtp_steps: None,
        }
    }
}

/// Token counts from the final chunk. `prompt_tokens` is exact; `reused_tokens` is
/// how much of it the server still had cached.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub reused_tokens: u32,
    pub reuse: f64,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub ttft_ms: f64,
    pub vram_mib: Option<f64>,
    pub rss_mib: Option<f64>,
}

impl Usage {
    /// Tokens that had to be prefilled fresh this turn.
    pub fn fresh_prompt_tokens(&self) -> u32 {
        self.prompt_tokens.saturating_sub(self.reused_tokens)
    }
}

#[derive(Debug, Clone)]
pub enum ChatEvent {
    /// Reasoning ("thinking") text.
    Reasoning(String),
    /// Answer text.
    Content(String),
    /// Prefill progress: `done` of `total` tokens.
    Prefill { done: u64, total: u64 },
    /// Live decode telemetry, roughly four times per second.
    Live {
        tokens: u32,
        tok_s: f64,
        ttft_ms: f64,
    },
    /// The stream ended. `finish_reason` is `stop` or `length`.
    Done { finish_reason: String, usage: Usage },
    /// The server sent an error body inside the stream.
    Error(String),
}

pub type ChatStream = Pin<Box<dyn futures_util::Stream<Item = ChatEvent> + Send>>;

/// POST the messages and return the event stream. Dropping the stream closes the
/// connection, which stops the engine's generation.
pub async fn chat_stream(
    client: &EngineClient,
    messages: &[Message],
    params: &ChatParams,
) -> Result<ChatStream, Error> {
    let url = format!("{}/v1/chat/completions", client.base_url());
    let mut body = json!({
        "messages": messages.iter().map(|m| json!({"role": m.role, "content": m.content})).collect::<Vec<_>>(),
        "stream": true,
        "temperature": params.temperature,
    });
    if let Some(n) = params.max_tokens {
        body["max_tokens"] = json!(n);
    }
    if let Some(v) = params.cache_prompt {
        body["cache_prompt"] = json!(v);
    }
    if let Some(v) = params.enable_thinking {
        body["enable_thinking"] = json!(v);
    }
    if let Some(s) = &params.reasoning_effort {
        body["reasoning_effort"] = json!(s);
    }
    if let Some(n) = params.mtp_steps {
        body["mtp_steps"] = json!(n);
    }

    // The 10 s request timeout of the client would cut a long answer in half: a streamed
    // reply must be allowed to run for as long as the model needs.
    let req = client.post(&url).json(&body).timeout(STREAM_TIMEOUT);
    let resp = req.send().await.map_err(|e| Error::Connection {
        url: url.clone(),
        cause: format!("{e}"),
    })?;
    if resp.status() == reqwest::StatusCode::UNAUTHORIZED {
        return Err(Error::Auth {
            path: "/v1/chat/completions".to_string(),
        });
    }
    if !resp.status().is_success() {
        let status = resp.status().as_u16();
        let body = resp.text().await.unwrap_or_default();
        return Err(Error::Status {
            status,
            path: "/v1/chat/completions".to_string(),
            body,
        });
    }

    let stream = byte_events(resp.bytes_stream());
    Ok(Box::pin(stream))
}

/// Turn a byte stream into events, parsing SSE as bytes arrive.
/// `B` is `bytes::Bytes`; any `AsRef<[u8]>` body chunk works.
fn byte_events<S, B>(bytes: S) -> impl futures_util::Stream<Item = ChatEvent> + Send
where
    S: futures_util::Stream<Item = reqwest::Result<B>> + Send + 'static,
    B: AsRef<[u8]> + Send + 'static,
{
    let state = (Box::pin(bytes), SseParser::new(), Vec::new(), false);
    futures_util::stream::unfold(
        state,
        |(mut bytes, mut parser, mut queue, mut done)| async move {
            loop {
                if let Some(event) = queue.pop() {
                    return Some((event, (bytes, parser, queue, done)));
                }
                if done {
                    return None;
                }
                match bytes.next().await {
                    Some(Ok(chunk)) => {
                        for event in parser.push(chunk.as_ref()).iter() {
                            for mapped in map_event(event.clone()) {
                                let terminal =
                                    matches!(mapped, ChatEvent::Done { .. } | ChatEvent::Error(_));
                                queue.push(mapped);
                                done |= terminal;
                            }
                        }
                        queue.reverse();
                    }
                    Some(Err(e)) => {
                        done = true;
                        queue.push(ChatEvent::Error(format!("Stream interrupted: {e}")));
                    }
                    None => {
                        done = true;
                        for event in parser.finish().iter() {
                            for mapped in map_event(event.clone()) {
                                queue.push(mapped);
                            }
                        }
                        queue.reverse();
                    }
                }
            }
        },
    )
}

/// One SSE payload becomes zero, one, or two events: the engine sends live telemetry
/// and text in the same chunk, so both must survive.
fn map_event(event: Event) -> Vec<ChatEvent> {
    match event {
        Event::Done => Vec::new(),
        Event::Data(payload) => {
            let v: Value = match serde_json::from_str(&payload) {
                Ok(v) => v,
                Err(e) => {
                    tracing::warn!(
                        "SSE chunk is not valid JSON ({e}): {}",
                        &payload[..payload.len().min(120)]
                    );
                    return Vec::new();
                }
            };
            if let Some(err) = v.get("error") {
                let msg = err
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("error from server");
                return vec![ChatEvent::Error(msg.to_string())];
            }
            let x = v.get("x_stats");
            let telemetry = x
                .and_then(|s| s.get("phase"))
                .and_then(Value::as_str)
                .and_then(|phase| match phase {
                    "prefill" => {
                        let done = x
                            .and_then(|s| s.get("prefill_done"))
                            .and_then(Value::as_u64)
                            .unwrap_or(0);
                        let total = x
                            .and_then(|s| s.get("prefill_total"))
                            .and_then(Value::as_u64)
                            .unwrap_or(0);
                        Some(ChatEvent::Prefill { done, total })
                    }
                    "decode" => {
                        let tokens = x
                            .and_then(|s| s.get("completion_tokens"))
                            .and_then(Value::as_u64)
                            .unwrap_or(0) as u32;
                        let tok_s = x
                            .and_then(|s| s.get("tg_tok_s"))
                            .and_then(Value::as_f64)
                            .unwrap_or(0.0);
                        let ttft_ms = x
                            .and_then(|s| s.get("ttft_ms"))
                            .and_then(Value::as_f64)
                            .unwrap_or(0.0);
                        Some(ChatEvent::Live {
                            tokens,
                            tok_s,
                            ttft_ms,
                        })
                    }
                    _ => None,
                });

            let choice = v.pointer("/choices/0");
            let delta = choice.and_then(|c| c.get("delta"));
            let content = delta
                .and_then(|d| d.get("content"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let reasoning = delta
                .and_then(|d| d.get("reasoning_content"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let finish = choice
                .and_then(|c| c.get("finish_reason"))
                .and_then(Value::as_str);

            let mut events = Vec::new();
            if !reasoning.is_empty() {
                events.push(ChatEvent::Reasoning(reasoning.to_string()));
            } else if !content.is_empty() {
                events.push(ChatEvent::Content(content.to_string()));
            }
            if let Some(finish_reason) = finish {
                events.push(ChatEvent::Done {
                    finish_reason: finish_reason.to_string(),
                    usage: usage_of(&v),
                });
                return events;
            }
            if let Some(t) = telemetry {
                events.push(t);
            }
            events
        }
    }
}

fn usage_of(v: &Value) -> Usage {
    let x = v.get("x_stats");
    let usage = v.get("usage");
    let top = |key: &str| usage.and_then(|u| u.get(key)).and_then(Value::as_u64);
    let xs = |key: &str| x.and_then(|s| s.get(key)).and_then(Value::as_u64);
    let ssf = |key: &str| x.and_then(|s| s.get(key)).and_then(Value::as_f64);
    Usage {
        prompt_tokens: top("prompt_tokens")
            .or_else(|| xs("prompt_tokens"))
            .unwrap_or(0) as u32,
        completion_tokens: top("completion_tokens")
            .or_else(|| xs("completion_tokens"))
            .unwrap_or(0) as u32,
        reused_tokens: xs("reused_tokens").unwrap_or(0) as u32,
        reuse: ssf("reuse").unwrap_or(0.0),
        prefill_s: ssf("prefill_s").unwrap_or(0.0),
        decode_s: x
            .and_then(|s| s.get("decode_s"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
        ttft_ms: top("ttft_ms")
            .or_else(|| {
                x.and_then(|s| s.get("ttft_ms"))
                    .and_then(Value::as_f64)
                    .map(|f| f as u64)
            })
            .unwrap_or(0) as f64,
        vram_mib: ssf("vram_mib"),
        rss_mib: ssf("rss_mib"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(payload: &str) -> Event {
        Event::Data(payload.to_string())
    }

    #[test]
    fn role_chunk_and_content_map_to_events() {
        let role = r#"{"choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}"#;
        assert!(
            map_event(chunk(role)).is_empty(),
            "role-only chunk carries no event"
        );

        let text = r#"{"choices":[{"index":0,"delta":{"content":"Halo"},"finish_reason":null}]}"#;
        let events = map_event(chunk(text));
        assert_eq!(events.len(), 1);
        assert!(matches!(&events[0], ChatEvent::Content(s) if s == "Halo"));
    }

    #[test]
    fn text_and_live_telemetry_in_one_chunk_both_survive() {
        // The engine sends delta.content and x_stats in the same chunk.
        let both = r#"{"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}],"x_stats":{"phase":"decode","completion_tokens":5,"tg_tok_s":16.4}}"#;
        let events = map_event(chunk(both));
        assert_eq!(events.len(), 2, "{events:?}");
        assert!(matches!(&events[0], ChatEvent::Content(s) if s == "hi"));
        assert!(matches!(&events[1], ChatEvent::Live { tokens: 5, .. }));
    }

    #[test]
    fn prefill_progress_and_live_telemetry_map() {
        let p = r#"{"x_stats":{"phase":"prefill","prefill_done":120,"prefill_total":4000}}"#;
        let events = map_event(chunk(p));
        assert!(
            matches!(
                &events[0],
                ChatEvent::Prefill {
                    done: 120,
                    total: 4000
                }
            ),
            "{events:?}"
        );

        let l = r#"{"x_stats":{"phase":"decode","completion_tokens":37,"tg_tok_s":16.4,"ttft_ms":1839.7}}"#;
        let events = map_event(chunk(l));
        assert!(
            matches!(&events[0], ChatEvent::Live { tokens: 37, tok_s, .. } if (*tok_s - 16.4).abs() < 1e-9),
            "{events:?}"
        );
    }

    #[test]
    fn final_chunk_carries_usage_and_finish_reason() {
        let f = r#"{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],
                   "usage":{"prompt_tokens":41000,"completion_tokens":256,"total_tokens":41256},
                   "x_stats":{"reused_tokens":39950,"reuse":0.974,"prefill_s":117.0,"vram_mib":7262.2}}"#;
        let events = map_event(chunk(f));
        match events.last().expect("done") {
            ChatEvent::Done {
                finish_reason,
                usage,
            } => {
                assert_eq!(finish_reason, "stop");
                assert_eq!(usage.prompt_tokens, 41000);
                assert_eq!(usage.completion_tokens, 256);
                assert_eq!(usage.reused_tokens, 39950);
                assert_eq!(usage.fresh_prompt_tokens(), 1050);
                assert!((usage.reuse - 0.974).abs() < 1e-9);
                assert_eq!(usage.vram_mib, Some(7262.2));
            }
            other => panic!("expected done, got {other:?}"),
        }
    }

    #[test]
    fn server_error_inside_the_stream_becomes_an_event() {
        let e = r#"{"error":{"message":"context_length_exceeded","type":"invalid_request_error"}}"#;
        let events = map_event(chunk(e));
        assert!(
            matches!(&events[0], ChatEvent::Error(m) if m == "context_length_exceeded"),
            "{events:?}"
        );
    }

    #[test]
    fn missing_usage_fields_do_not_panic() {
        let f = r#"{"choices":[{"index":0,"delta":{},"finish_reason":"length"}],"usage":{}}"#;
        match map_event(chunk(f)).last().expect("done") {
            ChatEvent::Done {
                finish_reason,
                usage,
            } => {
                assert_eq!(finish_reason, "length");
                assert_eq!(usage.prompt_tokens, 0);
            }
            other => panic!("expected done, got {other:?}"),
        }
    }
}
#[cfg(test)]
mod stream_tests {
    use super::*;
    use futures_util::stream;
    use futures_util::StreamExt;

    fn events_from(parts: Vec<Vec<u8>>) -> Vec<ChatEvent> {
        let src = stream::iter(parts.into_iter().map(Ok::<_, reqwest::Error>));
        let mut out = Vec::new();
        let mut s = Box::pin(byte_events(src));
        // drive with a trivial runtime-less poll loop is not available; use futures executor
        let waker = futures_util::task::noop_waker();
        let mut cx = std::task::Context::from_waker(&waker);
        loop {
            match s.as_mut().poll_next_unpin(&mut cx) {
                std::task::Poll::Ready(Some(e)) => out.push(e),
                std::task::Poll::Ready(None) => break,
                std::task::Poll::Pending => panic!("noop waker cannot make progress"),
            }
        }
        out
    }

    #[test]
    fn byte_stream_becomes_events_in_order() {
        let body = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"},\"finish_reason\":null}]}\n\n\
                    data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":1}}\n\n\
                    data: [DONE]\n\n";
        let events = events_from(vec![body.as_bytes().to_vec()]);
        let texts: Vec<String> = events
            .iter()
            .filter_map(|e| match e {
                ChatEvent::Content(t) => Some(t.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(texts, vec!["a".to_string()]);
        assert!(events.iter().any(|e| matches!(e, ChatEvent::Done { .. })));
    }

    #[test]
    fn body_split_at_arbitrary_points() {
        let body = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ab\"},\"finish_reason\":null}]}\n\ndata: [DONE]\n\n";
        let bytes = body.as_bytes();
        let parts: Vec<Vec<u8>> = bytes.chunks(5).map(|c| c.to_vec()).collect();
        let events = events_from(parts);
        assert_eq!(events.len(), 1);
        assert!(matches!(&events[0], ChatEvent::Content(t) if t == "ab"));
    }
}
