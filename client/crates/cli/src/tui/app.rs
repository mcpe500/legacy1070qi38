//! TUI state: transcript entries, the streaming row, status numbers, and the key
//! handler. The event stream is driven here; drawing reads this struct only.

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use kiro_core::chat::{ChatEvent, Usage};
use tokio::sync::mpsc::UnboundedSender;
use tokio::task::JoinHandle;

use crate::session::Session;
use crate::tui::ui::input::Input;

/// One rendered row in the transcript.
#[derive(Debug, Clone)]
pub enum Row {
    User(String),
    Assistant(String),
    Reasoning(String),
    /// dim system note: prefill progress, cancellations, diagnostics
    Note(String),
    /// measured numbers after a turn
    Summary(String),
}

/// What the stream task sends back.
pub enum StreamEvent {
    /// The user pressed enter: start the turn in the async loop.
    Submit,
    Chat(ChatEvent),
    StreamEnd,
}

pub fn is_terminal_event(event: &ChatEvent) -> bool {
    matches!(event, ChatEvent::Done { .. } | ChatEvent::Error(_))
}

pub struct App {
    pub session: Session,
    pub rows: Vec<Row>,
    pub input: Input,
    /// set by submit(); the async loop starts the turn when it sees this
    pub pending_send: bool,
    pub stream_task: Option<JoinHandle<()>>,
    pub streaming: bool,
    /// measured decode tok/s of the running turn
    pub live_tok_s: Option<f64>,
    pub prefill: Option<(u64, u64)>,
    pub last_usage: Option<Usage>,
    pub first_token_at: Option<std::time::Instant>,
    pub turn_started: std::time::Instant,
    pub scroll_to_end: bool,
    pub scroll_offset: u16,
    pub should_quit: bool,
}

impl App {
    pub fn new(session: Session) -> Self {
        App {
            session,
            rows: Vec::new(),
            input: Input::new(),
            pending_send: false,
            stream_task: None,
            streaming: false,
            live_tok_s: None,
            prefill: None,
            last_usage: None,
            first_token_at: None,
            turn_started: std::time::Instant::now(),
            scroll_to_end: true,
            scroll_offset: 0,
            should_quit: false,
        }
    }

    pub fn note(&mut self, text: impl Into<String>) {
        self.rows.push(Row::Note(text.into()));
    }

    /// Handle one key. Returns true when the app should quit.
    pub async fn on_key(
        &mut self,
        key: KeyEvent,
        tx: &UnboundedSender<StreamEvent>,
    ) -> std::io::Result<bool> {
        // While streaming, Esc and Ctrl+C cancel the generation, never the session.
        if self.streaming {
            if super::is_cancel(&key) {
                self.cancel_stream();
                return Ok(false);
            }
            // Ignore typing while the answer streams.
            return Ok(false);
        }

        match key.code {
            KeyCode::Esc => {
                self.cancel_stream();
            }
            KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                if self.input.is_empty() {
                    return Ok(true);
                }
                self.input.clear();
            }
            KeyCode::Char('d') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                if self.input.is_empty() {
                    return Ok(true);
                }
            }
            _ => {
                if super::is_submit(&key) {
                    self.submit(tx);
                } else {
                    self.input.on_key(key);
                }
            }
        }
        Ok(self.should_quit)
    }

    fn submit(&mut self, tx: &UnboundedSender<StreamEvent>) {
        let line = self.input.take();
        let line = line.trim().to_string();
        if line.is_empty() {
            return;
        }
        match line.as_str() {
            "/quit" | "/exit" => {
                self.should_quit = true;
                return;
            }
            "/clear" => {
                self.session.clear();
                self.rows.clear();
                self.note("riwayat dibuang");
                return;
            }
            _ => {}
        }
        self.rows.push(Row::User(line.clone()));
        self.session.push_user(&line);
        // The request is started here and awaited by the caller (async context), so the
        // stream task is spawned in run(). If the send fails we never leave the ground.
        self.pending_send = true;
        self.turn_started = std::time::Instant::now();
        self.first_token_at = None;
        self.live_tok_s = None;
        self.prefill = None;
        self.scroll_to_end = true;
        let _ = tx.send(StreamEvent::Submit);
    }

    pub fn on_chat_event(&mut self, event: ChatEvent) {
        match event {
            ChatEvent::Content(text) => {
                if self.first_token_at.is_none() {
                    self.first_token_at = Some(std::time::Instant::now());
                }
                self.append_streaming(Row::Assistant(text));
            }
            ChatEvent::Reasoning(text) => {
                if self.first_token_at.is_none() {
                    self.first_token_at = Some(std::time::Instant::now());
                }
                self.append_streaming(Row::Reasoning(text));
            }
            ChatEvent::Prefill { done, total } => {
                self.prefill = Some((done, total));
            }
            ChatEvent::Live { tok_s, .. } => {
                self.live_tok_s = Some(tok_s);
            }
            ChatEvent::Done {
                finish_reason,
                usage,
            } => {
                self.finish_turn(finish_reason, usage);
            }
            ChatEvent::Error(msg) => {
                self.note(format!("server: {msg}"));
                self.note("langkah: periksa panjang konteks (kiro-client doctor), lalu ulangi.");
            }
        }
    }

    fn append_streaming(&mut self, row: Row) {
        // Merge into the last row of the same kind so one answer is one block.
        let last_kind = self.rows.last().and_then(|r| match r {
            Row::Assistant(_) => Some("assistant"),
            Row::Reasoning(_) => Some("reasoning"),
            _ => None,
        });
        let this_kind = match row {
            Row::Assistant(_) => "assistant",
            Row::Reasoning(_) => "reasoning",
            _ => "",
        };
        if last_kind == Some(this_kind) {
            if let (Some(Row::Assistant(prev)), Row::Assistant(text)) = (self.rows.last_mut(), &row)
            {
                prev.push_str(text);
                return;
            }
            if let (Some(Row::Reasoning(prev)), Row::Reasoning(text)) = (self.rows.last_mut(), &row)
            {
                prev.push_str(text);
                return;
            }
        }
        self.rows.push(row);
    }

    fn finish_turn(&mut self, finish_reason: String, usage: Usage) {
        self.streaming = false;
        self.live_tok_s = None;
        self.prefill = None;
        let tok_s = self
            .first_token_at
            .map(|first| {
                let decode_s = first.elapsed().as_secs_f64();
                if decode_s > 0.0 {
                    usage.completion_tokens as f64 / decode_s
                } else {
                    0.0
                }
            })
            .unwrap_or(0.0);
        let fresh = usage.fresh_prompt_tokens();
        let total = usage.reused_tokens + fresh;
        let reuse = if total > 0 {
            100.0 * usage.reused_tokens as f64 / total as f64
        } else {
            0.0
        };
        let summary = format!(
            "{tok_s:.1} tok/s · prefill {fresh} token baru dalam {:.1} s · TTFT {:.1} s · kv dipakai ulang {reuse:.0}% · selesai: {finish_reason}",
            usage.prefill_s,
            usage.ttft_ms / 1000.0,
        );
        self.rows.push(Row::Summary(summary));
        self.session.calibrate(&usage);
        self.last_usage = Some(usage);
        self.rebuild_assistant_history();
    }

    /// Keep the session history append-only: the streamed text becomes the assistant turn.
    fn rebuild_assistant_history(&mut self) {
        let text: String = self
            .rows
            .iter()
            .rev()
            .take_while(|r| !matches!(r, Row::User(_) | Row::Summary(_)))
            .filter_map(|r| match r {
                Row::Assistant(t) => Some(t.clone()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        // The streamed text is the model's answer; reasoning is not re-sent.
        let reasoning: String = self
            .rows
            .iter()
            .rev()
            .take_while(|r| !matches!(r, Row::User(_) | Row::Summary(_)))
            .filter_map(|r| match r {
                Row::Reasoning(t) => Some(t.clone()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let _ = reasoning;
        self.session.push_assistant(&text);
    }

    pub fn on_stream_end(&mut self) {
        if self.streaming {
            // Cancelled: keep the partial answer so the next turn builds on it.
            let text: String = self
                .rows
                .iter()
                .rev()
                .take_while(|r| !matches!(r, Row::User(_) | Row::Summary(_)))
                .filter_map(|r| match r {
                    Row::Assistant(t) => Some(t.clone()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            self.session.push_assistant(&text);
            self.note("dibatalkan — sesi tetap jalan, ketik lagi");
        }
        self.streaming = false;
        if let Some(handle) = self.stream_task.take() {
            handle.abort();
        }
    }

    pub fn cancel_stream(&mut self) {
        // Stop the network task first, then close out the turn while `streaming` is
        // still true, so the partial answer and the note are kept.
        if let Some(handle) = self.stream_task.take() {
            handle.abort();
        }
        self.on_stream_end();
    }

    /// Context usage for the status bar: estimated tokens over n_ctx.
    pub fn context_used(&self) -> usize {
        self.session.context_used_estimate()
    }

    pub fn ctx_total(&self) -> Option<u64> {
        self.session.n_ctx()
    }
}
