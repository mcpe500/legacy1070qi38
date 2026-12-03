//! Text protocol for tool calls.
//!
//! One call looks like a JSON object wrapped in an open and a close tag. The tags are
//! built with concat! so no source file in this crate contains them literally, and the
//! system prompt reuses these constants.

use serde_json::Value;

pub const OPEN: &str = concat!("<", "tool", "_call", ">");
pub const CLOSE: &str = concat!("</", "tool", "_call", ">");

#[derive(Debug, Clone)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Value,
    /// The exact block text, kept so the history can be rebuilt.
    #[expect(dead_code, reason = "used when the session replays raw turns in F3")]
    pub raw: String,
    pub valid: bool,
    /// Why the block is unusable: cut off by max_tokens, or not valid JSON.
    pub error: Option<String>,
}

/// Parse every call block in `text`. `finish_reason` is the engine's reason; when it is
/// `length`, an unterminated block counts as truncated, never as something to run.
pub fn parse_tool_calls(text: &str, finish_reason: Option<&str>) -> Vec<ToolCall> {
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find(OPEN) {
        let after_open = &rest[start + OPEN.len()..];
        match after_open.find(CLOSE) {
            Some(end) => {
                let inner = &after_open[..end];
                let raw = format!("{OPEN}{inner}{CLOSE}");
                calls.push(decode(inner, raw));
                rest = &after_open[end + CLOSE.len()..];
            }
            None => {
                // No close tag: the answer was cut. The engine silently trims max_tokens,
                // so the CLI must never act on a half-written call.
                let truncated = finish_reason == Some("length") || !after_open.trim().is_empty();
                calls.push(ToolCall {
                    name: String::new(),
                    arguments: Value::Null,
                    raw: format!("{OPEN}{after_open}"),
                    valid: false,
                    error: Some(if truncated {
                        "potongan tool call terpotong (finish_reason=length) — tidak dijalankan"
                            .to_string()
                    } else {
                        "tag tool call tanpa penutup — tidak dijalankan".to_string()
                    }),
                });
                break;
            }
        }
    }
    calls
}

fn decode(inner: &str, raw: String) -> ToolCall {
    match serde_json::from_str::<Value>(inner.trim()) {
        Ok(v) => {
            let name = v
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            if name.is_empty() {
                return bad(raw, "tool call tanpa nama".to_string());
            }
            let arguments = v.get("arguments").cloned().unwrap_or(Value::Null);
            ToolCall {
                name,
                arguments,
                raw,
                valid: true,
                error: None,
            }
        }
        Err(e) => bad(raw, format!("JSON tool call tidak sah: {e}")),
    }
}

fn bad(raw: String, error: String) -> ToolCall {
    ToolCall {
        name: String::new(),
        arguments: Value::Null,
        raw,
        valid: false,
        error: Some(error),
    }
}

/// Text shown to the user: the answer with the call blocks removed. An unterminated
/// block is a truncated call: its fragment is dropped from the display too.
pub fn strip_tool_calls(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(start) = rest.find(OPEN) {
        out.push_str(&rest[..start]);
        let after = &rest[start + OPEN.len()..];
        match after.find(CLOSE) {
            Some(end) => rest = &after[end + CLOSE.len()..],
            None => {
                rest = "";
                break;
            }
        }
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(name: &str, args: &str) -> String {
        format!("{OPEN}{{\"name\":\"{name}\",\"arguments\":{args}}}{CLOSE}")
    }

    #[test]
    fn parses_one_call() {
        let text = format!(
            "sebentar{}",
            call("read_file", "{\"path\":\"a.rs\",\"limit\":10}")
        );
        let calls = parse_tool_calls(&text, Some("stop"));
        assert_eq!(calls.len(), 1);
        assert!(calls[0].valid);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments["limit"], 10);
        assert_eq!(strip_tool_calls(&text), "sebentar");
    }

    #[test]
    fn parses_many_calls_in_order() {
        let text = format!(
            "a{}b{}c",
            call("glob", "{}"),
            call("grep", "{\"pattern\":\"x\"}")
        );
        let calls = parse_tool_calls(&text, Some("stop"));
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "glob");
        assert_eq!(calls[1].name, "grep");
    }

    #[test]
    fn truncated_block_is_never_valid() {
        // no close tag, engine cut the answer at max_tokens
        let text = format!("mulai{OPEN}{{\"name\":\"run_command\",\"arguments\":{{\"comma");
        let calls = parse_tool_calls(&text, Some("length"));
        assert_eq!(calls.len(), 1);
        assert!(!calls[0].valid);
        assert!(calls[0]
            .error
            .as_deref()
            .is_some_and(|e| e.contains("terpotong")));
    }

    #[test]
    fn malformed_json_is_invalid_not_a_panic() {
        let text = format!("x{OPEN}{{oops{CLOSE}y");
        let calls = parse_tool_calls(&text, Some("stop"));
        assert_eq!(calls.len(), 1);
        assert!(!calls[0].valid);
    }

    #[test]
    fn no_calls_means_no_vector() {
        assert!(parse_tool_calls("jawaban biasa", Some("stop")).is_empty());
        assert!(parse_tool_calls("", None).is_empty());
    }

    #[test]
    fn name_missing_is_invalid() {
        let text = format!("{OPEN}{{\"arguments\":{{}}}}{CLOSE}");
        let calls = parse_tool_calls(&text, Some("stop"));
        assert_eq!(calls.len(), 1);
        assert!(!calls[0].valid);
        assert!(calls[0]
            .error
            .as_deref()
            .is_some_and(|e| e.contains("tanpa nama")));
    }

    #[test]
    fn strip_keeps_text_around_the_blocks() {
        let text = format!("sebelum {} sesudah", call("glob", "{}"));
        assert_eq!(strip_tool_calls(&text), "sebelum  sesudah");
    }

    #[test]
    fn strip_drops_a_truncated_block() {
        let text = format!("mulai {OPEN}{{\"name\":\"run_comma");
        assert_eq!(strip_tool_calls(&text), "mulai ");
    }
}
