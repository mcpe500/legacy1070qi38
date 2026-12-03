//! Server-Sent Events parser for the `/v1/chat/completions` stream.
//!
//! The engine writes `data: <json>\n\n` per chunk and ends with `data: [DONE]`.
//! A chunk boundary can split a UTF-8 character, so only whole lines are decoded.

#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// One `data:` payload, without the `data:` prefix or the newlines.
    Data(String),
    /// The terminal `data: [DONE]`.
    Done,
}

#[derive(Debug, Default)]
pub struct SseParser {
    line: Vec<u8>,
    events: Vec<Event>,
}

impl SseParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed raw bytes; returns events completed by this call.
    pub fn push(&mut self, bytes: &[u8]) -> &[Event] {
        self.events.clear();
        for &b in bytes {
            if b == b'\n' {
                self.take_line();
            } else if b != b'\r' {
                self.line.push(b);
            }
        }
        &self.events
    }

    /// Call when the body ends, to flush a final line without a trailing newline.
    pub fn finish(&mut self) -> &[Event] {
        self.events.clear();
        if !self.line.is_empty() {
            self.take_line();
        }
        &self.events
    }

    fn take_line(&mut self) {
        let line = std::mem::take(&mut self.line);
        let text = String::from_utf8_lossy(&line);
        let text = text.trim_end_matches(['\r', '\n']);
        if text.is_empty() {
            return;
        }
        if let Some(rest) = text.strip_prefix("data:") {
            let payload = rest.trim_start().to_string();
            if payload == "[DONE]" {
                self.events.push(Event::Done);
            } else {
                self.events.push(Event::Data(payload));
            }
        }
        // Lines without a `data:` prefix (comments, `event:` names) are dropped.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_whole_events() {
        let mut p = SseParser::new();
        let body = b"data: {\"a\":1}\n\ndata: {\"b\":2}\n\ndata: [DONE]\n\n";
        let events = p.push(body);
        assert_eq!(
            events,
            &[
                Event::Data("{\"a\":1}".to_string()),
                Event::Data("{\"b\":2}".to_string()),
                Event::Done,
            ]
        );
    }

    #[test]
    fn bytes_may_arrive_split_anywhere() {
        let body = "data: {\"t\":\"\u{4f60}\u{597d}\"}\n\ndata: [DONE]\n\n".as_bytes();
        let mut p = SseParser::new();
        let mut got: Vec<Event> = Vec::new();
        for chunk in body.chunks(3) {
            got.extend(p.push(chunk).iter().cloned());
        }
        got.extend(p.finish().iter().cloned());
        assert_eq!(got.len(), 2, "{got:?}");
        assert_eq!(
            got[0],
            Event::Data("{\"t\":\"\u{4f60}\u{597d}\"}".to_string())
        );
        assert_eq!(got[1], Event::Done);
    }

    #[test]
    fn split_multibyte_character_survives() {
        let body = "data: \u{1f600}\n\n".as_bytes();
        let cut = body.iter().position(|&b| b == 0xF0).unwrap() + 2; // inside the emoji
        let mut p = SseParser::new();
        let first = p.push(&body[..cut]).to_vec();
        assert!(first.is_empty(), "no event before the newline: {first:?}");
        let rest = p.push(&body[cut..]).to_vec();
        assert_eq!(rest, vec![Event::Data("\u{1f600}".to_string())]);
    }

    #[test]
    fn comments_and_event_lines_are_dropped() {
        let mut p = SseParser::new();
        let events = p.push(b": keep-alive\n\nevent: ping\ndata: x\n\n").to_vec();
        assert_eq!(events, vec![Event::Data("x".to_string())]);
    }

    #[test]
    fn crlf_line_endings() {
        let mut p = SseParser::new();
        let events = p.push(b"data: x\r\n\r\n").to_vec();
        assert_eq!(events, vec![Event::Data("x".to_string())]);
    }
}
