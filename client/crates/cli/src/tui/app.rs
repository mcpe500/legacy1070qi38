//! TUI state: transcript rows, streaming, the permission prompt, and the tool plan.

use std::time::Instant;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use kiro_core::chat::{ChatEvent, Message, Usage};
use tokio::sync::mpsc::UnboundedSender;
use tokio::task::JoinHandle;

use crate::agent::{self, Agent, Plan, Planned};
use crate::attach;
use crate::session::Session;
use crate::tools::policy::Mode;
use crate::tools::registry::Ctx;
use crate::tui::ui::input::Input;

/// One rendered row in the transcript.
#[derive(Debug, Clone)]
pub enum Row {
    User(String),
    Assistant(String),
    Reasoning(String),
    /// dim note: prefill progress, cancellations, diagnostics
    Note(String),
    /// measured numbers after a turn
    Summary(String),
    /// a tool call block: name, short args, status, duration
    Tool {
        name: String,
        args: String,
        status: ToolStatus,
        duration_s: f64,
    },
    /// the permission prompt
    Prompt {
        name: String,
        args: String,
        preview: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolStatus {
    Running,
    Ok,
    Failed,
}

/// What the stream task sends back. Every event carries the stream generation it
/// belongs to, so an old stream's end cannot cancel the turn that replaced it.
pub enum StreamEvent {
    Chat {
        gen: u64,
        event: ChatEvent,
    },
    StreamEnd {
        gen: u64,
    },
    ToolDone {
        gen: u64,
        name: String,
        ok: bool,
        message: Message,
        index: usize,
    },
}

pub fn is_terminal_event(event: &ChatEvent) -> bool {
    matches!(event, ChatEvent::Done { .. } | ChatEvent::Error(_))
}

pub struct App {
    pub session: Session,
    pub agent: Agent,
    pub rows: Vec<Row>,
    pub input: Input,
    /// set by submit(); the async loop starts the turn when it sees this
    pub pending_send: bool,
    /// tool work waiting to start, with the next index to run
    pub pending_plan: Option<(Vec<Planned>, usize)>,
    /// set when the history grew past the compaction threshold
    pub pending_compact: bool,
    /// set by /state save: the main loop calls the engine endpoint
    pub pending_state_save: bool,
    /// `/mcp` asked for the server status; printed in the UI loop.
    pub pending_mcp: bool,
    /// `/quit` was asked: the report is on screen, the next key closes the app.
    /// Without this the screen is torn down before the report is ever drawn.
    pub quit_pending: bool,
    /// `/server <url>` was asked: the main loop reconnects with it.
    pub pending_server: Option<String>,
    /// Custom slash commands of this folder, for `/help` and the submit path.
    pub commands: Vec<attach::CustomCommand>,
    pub streaming: bool,
    pub live_tok_s: Option<f64>,
    pub prefill: Option<(u64, u64)>,
    pub last_usage: Option<Usage>,
    pub first_token_at: Option<Instant>,
    pub stream_task: Option<JoinHandle<()>>,
    /// Which stream generation is current; older events are dropped.
    pub stream_gen: u64,
    /// when the running tool started, so the row shows a real duration
    pub tool_started: Option<Instant>,
    /// the running tool task; Esc aborts it mid-flight
    pub tool_task: Option<JoinHandle<()>>,
    pub approve_all: bool,
    pub should_quit: bool,
}

impl App {
    pub fn new(session: Session) -> Self {
        let workdir = session.workdir.clone();
        let out_dir = kiro_core::profile::config_dir().unwrap_or_else(|_| workdir.clone());
        let ctx = Ctx {
            workdir,
            out_dir,
            skills: session.skills.clone(),
            mcp: Some(session.mcp.clone()),
        };
        let agent = Agent::new(Mode::Ask, ctx);
        let session_workdir = session.workdir.clone();
        let mut session = session;
        session.report.start_clock();
        App {
            session,
            agent,
            rows: Vec::new(),
            input: Input::new(),
            pending_send: false,
            pending_plan: None,
            pending_compact: false,
            pending_state_save: false,
            pending_mcp: false,
            quit_pending: false,
            pending_server: None,
            commands: crate::attach::discover_commands(&session_workdir),
            streaming: false,
            live_tok_s: None,
            prefill: None,
            last_usage: None,
            first_token_at: None,
            stream_task: None,
            stream_gen: 0,
            tool_started: None,
            tool_task: None,
            approve_all: false,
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
        // After /quit the report is on screen: any key closes, so it stays readable.
        if self.quit_pending {
            self.should_quit = true;
            return Ok(true);
        }
        // While a permission prompt is up, y/n/a answer it.
        if let Some((calls, index)) = self.pending_plan.clone() {
            if calls.get(index).is_some_and(|p| p.needs_approval) {
                match key.code {
                    KeyCode::Char('y') => {
                        self.rows.retain(|r| !matches!(r, Row::Prompt { .. }));
                        // Remember the answer on the plan, or the same call would ask again.
                        if let Some((calls, _)) = self.pending_plan.as_mut() {
                            if let Some(planned) = calls.get_mut(index) {
                                planned.needs_approval = false;
                            }
                        }
                        self.advance_plan(index, tx).await;
                        return Ok(false);
                    }
                    KeyCode::Char('n') => {
                        self.rows.retain(|r| !matches!(r, Row::Prompt { .. }));
                        self.deny_current(index, tx).await;
                        return Ok(false);
                    }
                    KeyCode::Char('a') => {
                        self.approve_all = true;
                        self.rows.retain(|r| !matches!(r, Row::Prompt { .. }));
                        self.note("semua tool call sesi ini disetujui");
                        self.advance_plan(index, tx).await;
                        return Ok(false);
                    }
                    _ => return Ok(false),
                }
            }
        }

        if self.streaming {
            if super::is_cancel(&key) {
                self.cancel_stream();
                return Ok(false);
            }
            return Ok(false);
        }
        // Esc while a tool runs: abort it, leave a denial the model can read,
        // and let the turn continue from there.
        if let Some(handle) = self.tool_task.take() {
            handle.abort();
            self.tool_started = None;
            self.pending_plan = None;
            for row in self.rows.iter_mut().rev() {
                if let Row::Tool { status, .. } = row {
                    if *status == ToolStatus::Running {
                        *status = ToolStatus::Failed;
                        break;
                    }
                }
            }
            self.session.push_tool_result(agent::denial_message(
                "dibatalkan oleh pengguna (esc) sebelum selesai",
            ));
            self.session.report.note_denial();
            self.note("tool dibatalkan — hasil parsial tidak dikirim ke model");
            self.pending_send = true;
            return Ok(false);
        }

        match key.code {
            KeyCode::Esc => self.cancel_stream(),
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
            KeyCode::Tab => {
                self.complete_attachment();
            }
            _ => {
                if super::is_submit(&key) {
                    self.submit();
                } else {
                    self.input.on_key(key);
                }
            }
        }
        Ok(self.should_quit)
    }

    fn submit(&mut self) {
        let line = self.input.take();
        let line = line.trim().to_string();
        if line.is_empty() {
            return;
        }
        match line.as_str() {
            "/quit" | "/exit" => {
                match self.session.save_to_disk() {
                    Ok(path) => self.note(format!("sesi disimpan ke {}", path.display())),
                    Err(_) => {
                        self.note("sesi tidak disimpan (folder konfigurasi tidak bisa ditulis)")
                    }
                }
                self.rows.push(Row::Summary(self.session.report.line()));
                self.quit_pending = true;
                self.note("tekan tombol apa pun untuk keluar");
                return;
            }
            "/resume" => {
                match self.session.load_from_disk() {
                    Ok(count) => {
                        let wait = self
                            .session
                            .prefill_estimate_seconds()
                            .map(|s| format!(", estimasi prefill ulang ~{s} s"))
                            .unwrap_or_default();
                        self.note(format!("sesi dimuat: {count} pesan{wait}"));
                    }
                    Err(e) => {
                        self.note(format!("resume gagal: {e}"));
                        self.note(format!("langkah: {}", e.next_step()));
                    }
                }
                return;
            }
            "/clear" => {
                self.session.clear();
                self.rows.clear();
                self.note("riwayat dibuang");
                return;
            }
            "/permission ask" => {
                self.agent.mode = Mode::Ask;
                self.note("mode izin: tanya dulu");
                return;
            }
            "/permission auto" => {
                self.agent.mode = Mode::Auto;
                self.note("mode izin: auto (perintah merusak tetap ditanya)");
                return;
            }
            "/permission read-only" => {
                self.agent.mode = Mode::ReadOnly;
                self.note("mode izin: baca-saja");
                return;
            }
            "/compact" => {
                self.pending_compact = true;
                return;
            }
            "/report" => {
                self.rows.push(Row::Summary(self.session.report.line()));
                return;
            }
            "/state save" => {
                self.pending_state_save = true;
                return;
            }
            "/mcp" => {
                self.pending_mcp = true;
                return;
            }
            "/help" => {
                for line in self.help_lines() {
                    self.note(line);
                }
                return;
            }
            "/context" => {
                for line in self.session.context_breakdown() {
                    self.note(line);
                }
                return;
            }
            "/init" => {
                let path = self.session.workdir.join("AGENTS.md");
                if path.exists() {
                    self.note(format!("{} sudah ada; tidak ditimpa", path.display()));
                    return;
                }
                let template = "# Instruksi proyek\n\n                    Tulis aturan untuk agen coding di folder ini: gaya kode, cara menjalankan                     tes, dan apa yang tidak boleh disentuh.\n";
                match std::fs::write(&path, template) {
                    Ok(()) => {
                        self.session.memory = crate::memory::load(&self.session.workdir);
                        self.note(format!(
                            "{} dibuat; muat ulang sesi untuk memakainya",
                            path.display()
                        ));
                    }
                    Err(e) => self.note(format!("tidak bisa menulis {}: {e}", path.display())),
                }
                return;
            }
            "/skills" => {
                let lines: Vec<String> = if self.session.skills.is_empty() {
                    vec!["tidak ada skill yang terdaftar di folder ini".to_string()]
                } else {
                    self.session
                        .skills
                        .iter()
                        .map(|skill| {
                            let desc: String = skill.description.chars().take(90).collect();
                            format!("{}: {desc}", skill.name)
                        })
                        .collect()
                };
                for line in lines {
                    self.note(line);
                }
                return;
            }
            _ => {}
        }
        if let Some(url) = line.strip_prefix("/server ") {
            let url = url.trim().to_string();
            if url.starts_with("http://") || url.starts_with("https://") {
                self.pending_server = Some(url);
            } else {
                self.note("pakai format /server http://ip:port");
            }
            return;
        }
        // A custom slash command replaces the line with the body of its markdown file.
        if let Some(rest) = line.strip_prefix('/') {
            let (name, args) = match rest.split_once(char::is_whitespace) {
                Some((name, args)) => (name, args.trim()),
                None => (rest, ""),
            };
            if let Some(command) = self.commands.iter().find(|c| c.name == name) {
                let expanded = attach::render(command, args);
                self.note(format!("perintah /{name} dari {}", command.path.display()));
                self.send_expanded(expanded);
                return;
            }
        }
        self.send_expanded(line);
    }

    /// Tab on an `@token`: complete to the entries of the working directory.
    /// One match is inserted (a folder keeps its trailing slash); several matches
    /// extend to the common prefix and the rest show up as notes.
    fn complete_attachment(&mut self) {
        let Some(stem) = self.input.attachment_token() else {
            self.note("letakkan kursor di token @berkas, lalu Tab");
            return;
        };
        let (ends_with_slash, dir_part, leaf) = match stem.rsplit_once('/') {
            Some((dir, leaf)) => (true, dir.to_string(), leaf.to_string()),
            None => (false, String::new(), stem.clone()),
        };
        let base = if dir_part.is_empty() {
            self.session.workdir.clone()
        } else {
            self.session.workdir.join(&dir_part)
        };
        let Ok(entries) = std::fs::read_dir(&base) else {
            self.note(format!("@{dir_part} tidak bisa dibaca"));
            return;
        };
        let mut names: Vec<String> = entries
            .flatten()
            .filter_map(|e| e.file_name().to_str().map(str::to_string))
            .filter(|n| n.starts_with(&leaf))
            .collect();
        names.sort();
        if names.is_empty() {
            self.note(format!("tidak ada yang cocok dengan @{stem}"));
            return;
        }
        let finish = |name: &str, is_dir: bool| -> String {
            let mut out = name.to_string();
            if is_dir && !ends_with_slash {
                out.push('/');
            }
            out
        };
        let only_dir = |name: &str| base.join(name).is_dir();
        if names.len() == 1 {
            let name = &names[0];
            let done = finish(name, only_dir(name));
            let _ = self.input.replace_attachment_token(&done);
            return;
        }
        // Common prefix, then show what is left.
        let mut prefix = names[0].clone();
        for n in &names[1..] {
            while !n.starts_with(&prefix) {
                prefix.pop();
            }
        }
        if prefix.chars().count() > leaf.chars().count() {
            let _ = self.input.replace_attachment_token(&prefix);
        }
        let shown: Vec<String> = names
            .iter()
            .take(8)
            .map(|n| format!("@{}{}", dir_part, finish(n, only_dir(n))))
            .collect();
        self.note(format!("kandidat: {}", shown.join("  ")));
    }

    /// The `/help` text, including this project's custom commands.
    fn help_lines(&self) -> Vec<String> {
        let mut out = vec![
            "/help — daftar perintah ini".to_string(),
            "/quit, /exit — keluar, cetak laporan sesi".to_string(),
            "/clear — buang riwayat giliran".to_string(),
            "/context — rincian pemakaian token".to_string(),
            "/compact — pangkas konteks sekarang".to_string(),
            "/report — laporan sesi".to_string(),
            "/state save — simpan state di engine".to_string(),
            "/permission ask|auto|read-only — mode izin tool".to_string(),
            "/skills — daftar skill terdaftar".to_string(),
            "/mcp — status server MCP dan tool-nya".to_string(),
            "/server http://ip:port — ganti server".to_string(),
            "/init — buat AGENTS.md di folder ini".to_string(),
            "!perintah — jalankan shell, output masuk konteks".to_string(),
            "@berkas — lampirkan berkas atau folder ke prompt".to_string(),
        ];
        for command in &self.commands {
            out.push(attach::help_line(command));
        }
        if self.commands.is_empty() {
            out.push("tidak ada slash command kustom (.agents/commands/*.md)".to_string());
        }
        out
    }

    /// Shell escapes, `@` attachments, then send. The user sees the notes, the
    /// model sees the same text the terminal showed.
    fn send_expanded(&mut self, line: String) {
        if let Some(command) = line.strip_prefix('!') {
            let command = command.trim();
            if command.is_empty() {
                self.note("! butuh perintah shell, misalnya !git status");
                return;
            }
            let (text, ok) = attach::run_shell(command, &self.session.workdir);
            for l in text.lines().take(30) {
                self.note(l.to_string());
            }
            self.session.push_user(&text);
            if ok {
                self.pending_send = true;
                self.agent.reset_retries();
            }
            return;
        }
        let (text, attachments, notes) = attach::expand_attachments(&line, &self.session.workdir);
        self.session.note_attachments(&attachments);
        for note in notes {
            self.note(note);
        }
        let mut message = text.clone();
        for a in &attachments {
            message.push_str(&format!("\n\n{}", a.text));
        }
        self.rows.push(Row::User(line.clone()));
        self.session.push_user(&message);
        self.pending_send = true;
        self.agent.reset_retries();
    }

    pub fn on_chat_event(&mut self, event: ChatEvent) {
        match event {
            ChatEvent::Content(text) => {
                if self.first_token_at.is_none() {
                    self.first_token_at = Some(Instant::now());
                }
                self.append_streaming(Row::Assistant(text));
            }
            ChatEvent::Reasoning(text) => {
                if self.first_token_at.is_none() {
                    self.first_token_at = Some(Instant::now());
                }
                self.append_streaming(Row::Reasoning(text));
            }
            ChatEvent::Prefill { done, total } => self.prefill = Some((done, total)),
            ChatEvent::Live { tok_s, .. } => self.live_tok_s = Some(tok_s),
            ChatEvent::Done {
                finish_reason,
                usage,
            } => self.finish_turn(finish_reason, usage),
            ChatEvent::Error(msg) => {
                self.note(format!("server: {msg}"));
                self.note("langkah: periksa panjang konteks (kiro-client doctor), lalu ulangi.");
                self.streaming = false;
            }
        }
    }

    fn append_streaming(&mut self, row: Row) {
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

        // Read the streamed text first: any row pushed below ends the scan.
        let text = self.streamed_text();
        // The engine sees the raw text, call blocks included, so its KV prefix stays
        // valid; the transcript shows the prose only, with tool rows underneath.
        self.session.push_assistant_raw(&text);
        let visible = crate::tools::protocol::strip_tool_calls(&text);
        if visible.trim() != text.trim() && !visible.trim().is_empty() {
            self.replace_streamed_rows(&visible);
        }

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
        self.rows.push(Row::Summary(format!(
            "{tok_s:.1} tok/s · prefill {fresh} token baru dalam {:.1} s · TTFT {:.1} s · kv dipakai ulang {reuse:.0}% · selesai: {finish_reason}",
            usage.prefill_s,
            usage.ttft_ms / 1000.0,
        )));
        self.session.calibrate(&usage);
        self.last_usage = Some(usage);

        let plan = self.agent.plan(&finish_reason, &text);
        let idle = matches!(plan, Plan::Finished);
        match plan {
            Plan::Finished => {}
            Plan::Run(calls) => self.start_plan(calls, 0),
            Plan::Ask { calls, index } => self.start_plan(calls, index),
        }
        // No tool work pending and the context is full: summarize before the next turn.
        if idle && self.session.budget().should_compact() {
            self.pending_compact = true;
        }
    }

    /// Run the compaction the main loop scheduled, and report what it dropped.
    pub async fn run_compaction(&mut self) {
        let budget = self.session.budget();
        let before = budget.used;
        let kept = crate::context::plan(&self.session.messages, &self.session.estimator, &budget)
            .map(|p| p.kept_tokens)
            .unwrap_or(before);
        match self.session.compact_now().await {
            Ok(Some(dropped)) => {
                let after = self.session.context_used_estimate();
                self.note(format!(
                    "konteks diringkas: {before} → {after} token ({kept} token terakhir \
                     dipertahankan, {dropped} token lama jadi satu ringkasan). Prefix \
                     berubah, jadi giliran berikutnya memuat ulang KV dari awal."
                ));
            }
            Ok(None) => self.note("tidak ada yang perlu diringkas (sesi terlalu pendek)"),
            Err(e) => self.note(format!("ringkasan gagal: {e}")),
        }
        self.pending_compact = false;
    }

    fn start_plan(&mut self, calls: Vec<Planned>, index: usize) {
        self.pending_plan = Some((calls, index));
    }

    /// Move the plan forward when the turn ends: a read tool runs at once, a write or
    /// command waits at the prompt row.
    pub async fn resume_plan(&mut self, tx: &UnboundedSender<StreamEvent>) {
        if self.streaming {
            return;
        }
        if let Some((_, index)) = self.pending_plan.clone() {
            self.advance_plan(index, tx).await;
        }
    }

    /// Run the plan from `index`, asking when a call needs approval.
    pub async fn advance_plan(&mut self, mut index: usize, tx: &UnboundedSender<StreamEvent>) {
        loop {
            let Some((calls, _)) = self.pending_plan.clone() else {
                return;
            };
            if index >= calls.len() {
                self.pending_plan = None;
                if self.agent.retries_exhausted() {
                    self.note(
                        "tool call rusak berkali-kali — berhenti, ketik ulang permintaan Anda.",
                    );
                    self.agent.reset_retries();
                    return;
                }
                // Tool results are in the history; the model continues from there.
                self.pending_send = true;
                return;
            }
            let planned = calls[index].clone();
            self.pending_plan = Some((calls, index));
            // A broken block never reaches a tool: the reason goes back to the model.
            if !planned.call.valid {
                let reason = planned
                    .denial
                    .clone()
                    .unwrap_or_else(|| "tool call tidak sah".to_string());
                self.note(format!("tool call dilewati: {reason}"));
                self.session
                    .push_tool_result(agent::denial_message(&reason));
                index += 1;
                continue;
            }
            if planned.needs_approval && !self.approve_all {
                self.rows.push(Row::Prompt {
                    name: planned.call.name.clone(),
                    args: short_args(&planned.call.arguments),
                    preview: planned.preview.clone().unwrap_or_default(),
                });
                return;
            }
            self.spawn_tool(planned, index, tx);
            return;
        }
    }

    fn spawn_tool(&mut self, planned: Planned, index: usize, tx: &UnboundedSender<StreamEvent>) {
        self.rows.push(Row::Tool {
            name: planned.call.name.clone(),
            args: short_args(&planned.call.arguments),
            status: ToolStatus::Running,
            duration_s: 0.0,
        });
        self.tool_started = Some(Instant::now());
        let gen = self.stream_gen;
        let agent = Agent::new(self.agent.mode, self.agent.ctx.clone());
        let tx = tx.clone();
        self.tool_task = Some(tokio::spawn(async move {
            let (text, ok) = agent::run_planned(&agent, &planned).await;
            let message = if ok {
                agent::result_message(&planned.call.name, &strip_result_tags(&text))
            } else {
                agent::denial_message(&strip_result_tags(&text))
            };
            let _ = tx.send(StreamEvent::ToolDone {
                gen,
                name: planned.call.name.clone(),
                ok,
                message,
                index,
            });
        }));
    }

    pub async fn on_tool_done(
        &mut self,
        name: String,
        ok: bool,
        message: Message,
        tx: &UnboundedSender<StreamEvent>,
    ) {
        let duration_s = self
            .tool_started
            .map(|t| t.elapsed().as_secs_f64())
            .unwrap_or(0.0);
        self.tool_started = None;
        self.tool_task = None;
        for row in self.rows.iter_mut().rev() {
            if let Row::Tool {
                name: n,
                args: _,
                status,
                duration_s: d,
            } = row
            {
                if *n == name && *status == ToolStatus::Running {
                    *status = if ok {
                        ToolStatus::Ok
                    } else {
                        ToolStatus::Failed
                    };
                    *d = duration_s;
                    break;
                }
            }
        }
        self.session.push_tool_result(message);
        self.session.report.note_tool(ok);
        let index = self.pending_plan.as_ref().map(|(_, i)| *i + 1).unwrap_or(0);
        self.advance_plan(index, tx).await;
    }

    /// Swap the streamed rows for the visible text once the call blocks are known.
    fn replace_streamed_rows(&mut self, visible: &str) {
        while matches!(
            self.rows.last(),
            Some(Row::Assistant(_)) | Some(Row::Reasoning(_))
        ) {
            self.rows.pop();
        }
        if !visible.trim().is_empty() {
            self.rows.push(Row::Assistant(visible.to_string()));
        }
    }

    async fn deny_current(&mut self, index: usize, tx: &UnboundedSender<StreamEvent>) {
        self.session
            .push_tool_result(agent::denial_message("ditolak oleh pengguna"));
        self.session.report.note_denial();
        self.note("ditolak — permintaan tool dibatalkan");
        self.advance_plan(index + 1, tx).await;
    }

    fn streamed_text(&self) -> String {
        self.rows
            .iter()
            .rev()
            .take_while(|r| !matches!(r, Row::User(_) | Row::Summary(_)))
            .filter_map(|r| match r {
                Row::Assistant(t) => Some(t.clone()),
                Row::Reasoning(t) => Some(t.clone()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join("")
    }

    pub fn on_stream_end(&mut self, gen: u64) {
        if gen != self.stream_gen {
            return;
        }
        if self.streaming {
            let text = self.streamed_text();
            self.session.push_assistant(&text);
            self.note("dibatalkan — sesi tetap jalan, ketik lagi");
        }
        self.streaming = false;
        if let Some(handle) = self.stream_task.take() {
            handle.abort();
        }
    }

    pub fn cancel_stream(&mut self) {
        if let Some(handle) = self.stream_task.take() {
            handle.abort();
        }
        // Retire the generation: anything the aborted task already queued is stale.
        self.stream_gen += 1;
        if self.streaming {
            let text = self.streamed_text();
            self.session.push_assistant(&text);
            self.note("dibatalkan — sesi tetap jalan, ketik lagi");
        }
        self.streaming = false;
    }

    pub fn context_used(&self) -> usize {
        self.session.context_used_estimate()
    }

    pub fn ctx_total(&self) -> Option<u64> {
        self.session.n_ctx()
    }
}

fn short_args(args: &serde_json::Value) -> String {
    let s = args.to_string();
    if s.chars().count() > 60 {
        format!("{}…", s.chars().take(60).collect::<String>())
    } else {
        s
    }
}

/// Remove the result tags for the row display.
fn strip_result_tags(text: &str) -> String {
    text.replace(agent::RESULT_OPEN, "")
        .replace(agent::RESULT_CLOSE, "")
}
