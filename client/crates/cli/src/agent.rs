//! Agent turn driver: parse the calls, decide permission, plan the work.
//!
//! The engine has no native tool calling, so the assistant writes call blocks in its
//! answer. After the stream ends, this module turns that answer into a plan: which
//! calls run now, which need the user, and which are rejected with a reason the model
//! can read on the next turn. Both the TUI and the plain REPL drive the same plan.

use kiro_core::chat::Message;

use crate::tools::policy::{self, Decision, Mode};
use crate::tools::protocol::{self, ToolCall};
use crate::tools::registry::{self, Ctx};

/// Tag around a tool result, built without a literal in any source file.
pub const RESULT_OPEN: &str = concat!("<", "tool", "_result", ">");
pub const RESULT_CLOSE: &str = concat!("</", "tool", "_result", ">");

/// A broken or unlisted call is reported back and asked again, at most this many times.
pub const MAX_TOOL_RETRIES: usize = 2;

pub struct Agent {
    pub mode: Mode,
    pub ctx: Ctx,
    /// How many times a broken call has been pushed back this turn.
    pub retries: usize,
}

/// One planned action.
#[derive(Clone)]
pub struct Planned {
    pub call: ToolCall,
    /// Set when the call may run: the tool runs after approval.
    pub needs_approval: bool,
    /// Diff or preview text shown with the prompt, when there is one.
    pub preview: Option<String>,
    /// Set when the call is refused outright: this text goes back to the model.
    pub denial: Option<String>,
}

/// What the UI should do after a stream ends.
pub enum Plan {
    /// No calls: the answer was the whole reply.
    Finished,
    /// Some calls run without asking (mode auto, read-only tools).
    Run(Vec<Planned>),
    /// The first call that needs approval is at this index in `calls`.
    Ask { calls: Vec<Planned>, index: usize },
}

impl Agent {
    pub fn new(mode: Mode, ctx: Ctx) -> Self {
        Agent {
            mode,
            ctx,
            retries: 0,
        }
    }

    /// Turn a finished answer into a plan.
    pub fn plan(&mut self, finish_reason: &str, assistant_text: &str) -> Plan {
        let calls = protocol::parse_tool_calls(assistant_text, Some(finish_reason));
        if calls.is_empty() {
            return Plan::Finished;
        }
        let mut planned: Vec<Planned> = Vec::with_capacity(calls.len());
        let mut first_ask: Option<usize> = None;
        for call in calls {
            if !call.valid {
                let error = call
                    .error
                    .clone()
                    .unwrap_or_else(|| "tidak sah".to_string());
                self.retries += 1;
                planned.push(Planned {
                    call,
                    needs_approval: false,
                    preview: None,
                    denial: Some(format!(
                        "{error}. Ulangi dengan satu blok tool call yang lengkap dan JSON sah."
                    )),
                });
                continue;
            }
            match policy::decide(self.mode, &call.name, &call.arguments, &self.ctx.workdir) {
                Decision::Allow => planned.push(Planned {
                    call,
                    needs_approval: false,
                    preview: None,
                    denial: None,
                }),
                Decision::Deny(msg) if msg == "__ASK__" => {
                    let preview = self.preview_for(&call);
                    if first_ask.is_none() {
                        first_ask = Some(planned.len());
                    }
                    planned.push(Planned {
                        call,
                        needs_approval: true,
                        preview,
                        denial: None,
                    });
                }
                Decision::Deny(msg) => planned.push(Planned {
                    call,
                    needs_approval: false,
                    preview: None,
                    denial: Some(msg),
                }),
            }
        }
        match first_ask {
            Some(index) => Plan::Ask {
                calls: planned,
                index,
            },
            None => Plan::Run(planned),
        }
    }

    /// Too many broken calls in a row: stop and let the user look.
    pub fn retries_exhausted(&self) -> bool {
        self.retries > MAX_TOOL_RETRIES
    }

    pub fn reset_retries(&mut self) {
        self.retries = 0;
    }

    fn preview_for(&self, call: &ToolCall) -> Option<String> {
        if call.name != "edit_file" {
            return None;
        }
        let path = call
            .arguments
            .get("path")
            .and_then(serde_json::Value::as_str)?;
        let start = call
            .arguments
            .get("start_line")
            .and_then(serde_json::Value::as_u64)? as usize;
        let end = call
            .arguments
            .get("end_line")
            .and_then(serde_json::Value::as_u64)
            .map(|n| n as usize)
            .unwrap_or(start);
        let new_text = call
            .arguments
            .get("new_text")
            .and_then(serde_json::Value::as_str)?;
        let full = registry_resolve(path);
        Some(registry::edit_preview(&full, start, end, new_text))
    }
}

fn registry_resolve(path: &str) -> std::path::PathBuf {
    let p = std::path::Path::new(path);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| ".".into())
            .join(p)
    }
}

/// Execute one planned call: the plain tool output, no wrapper tags. The caller wraps
/// it once, so the history carries exactly one tool_result message.
pub async fn run_planned(agent: &Agent, planned: &Planned) -> (String, bool) {
    match &planned.denial {
        Some(reason) => (format!("DITOLAK: {reason}"), false),
        None => {
            let result =
                registry::execute_with_mcp(&planned.call.name, &planned.call.arguments, &agent.ctx)
                    .await;
            (result.text, result.ok)
        }
    }
}

/// The tool result as a user-visible message for the history (the engine only accepts
/// user, system, developer, and assistant roles, so a result is a user turn).
pub fn result_message(name: &str, text: &str) -> Message {
    Message::user(format!(
        "{RESULT_OPEN} name=\"{name}\"\n{text}\n{RESULT_CLOSE}"
    ))
}

/// Strip the tool-result wrapper tags from a result body, for echo paths that
/// show the raw text to the user.
pub fn strip_result_tags_public(text: &str) -> String {
    text.replace(RESULT_OPEN, "").replace(RESULT_CLOSE, "")
}

/// Message pushed back when the model wrote a broken call.
pub fn denial_message(reason: &str) -> Message {
    Message::user(format!("{RESULT_OPEN}\nDITOLAK: {reason}\n{RESULT_CLOSE}"))
}
