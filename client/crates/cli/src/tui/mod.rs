//! Full-screen TUI (ratatui): transcript, input, status bar.
//!
//! The stream runs in a task that pushes events into a channel; the UI loop renders and
//! handles keys. Esc and Ctrl+C cancel the running generation without losing the session.

pub mod app;
pub mod ui;

use crossterm::cursor;
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use futures_util::StreamExt;
use ratatui::backend::CrosstermBackend;
use ratatui::Terminal;
use tokio::sync::mpsc;

use app::{App, StreamEvent};

/// Run the TUI until the user quits. Returns the process exit code.
pub async fn run(mut app: App) -> std::io::Result<i32> {
    enable_raw_mode()?;
    let mut stdout = std::io::stdout();
    execute!(stdout, EnterAlternateScreen, cursor::Hide)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;
    terminal.clear()?;

    let (tx, mut rx) = mpsc::unbounded_channel::<StreamEvent>();
    // A blocking read on its own thread: the UI loop must never wait for a key, or it
    // falls behind the stream and the turn appears to stall.
    let (key_tx, mut key_rx) = mpsc::unbounded_channel::<KeyEvent>();
    std::thread::spawn(move || {
        while let Ok(event) = event::read() {
            if let Event::Key(key) = event {
                if key_tx.send(key).is_err() {
                    break;
                }
            }
        }
    });
    let result = loop {
        // Compaction runs between turns, never while a stream is live.
        if app.pending_compact && !app.streaming {
            app.pending_compact = false;
            app.run_compaction().await;
        }
        // A submitted turn starts here: awaiting the request cannot happen in the key
        // handler, so the flag set there is picked up next.
        if app.pending_state_save {
            app.pending_state_save = false;
            match app.session.client.save_state().await {
                Ok(line) => app.note(line),
                Err(e) => {
                    app.note(format!("simpan state gagal: {e}"));
                    app.note(format!("langkah: {}", e.next_step()));
                }
            }
        }
        if let Some(url) = app.pending_server.take() {
            match crate::session::Session::connect(&url, None).await {
                Ok(mut fresh) => {
                    let keep_messages = std::mem::take(&mut fresh.messages);
                    let report = std::mem::take(&mut fresh.report);
                    app.session.messages = keep_messages;
                    app.session.report = report;
                    app.session.info = fresh.info.clone();
                    app.session.client = fresh.client;
                    app.session.seed_system_prompt().await;
                    app.rows.clear();
                    app.note(format!("server sekarang {url}"));
                }
                Err(e) => {
                    app.note(format!("ganti server gagal: {e}"));
                    app.note(format!("langkah: {}", e.next_step()));
                }
            }
        }
        if app.pending_mcp {
            app.pending_mcp = false;
            for line in app.session.mcp_status().await {
                app.note(line);
            }
            let names = app.session.mcp.tool_names().await;
            if names.is_empty() {
                app.note("tidak ada tool MCP yang siap dipakai");
            } else {
                app.note(format!("tool MCP siap: {}", names.join(", ")));
            }
        }
        if app.pending_send {
            app.pending_send = false;
            match app.session.send().await {
                Ok(stream) => {
                    app.streaming = true;
                    app.stream_gen += 1;
                    let gen = app.stream_gen;
                    let tx = tx.clone();
                    let handle = tokio::spawn(async move {
                        let mut stream = stream;
                        while let Some(event) = stream.next().await {
                            let terminal = app::is_terminal_event(&event);
                            if tx.send(StreamEvent::Chat { gen, event }).is_err() {
                                break;
                            }
                            if terminal {
                                break;
                            }
                        }
                        let _ = tx.send(StreamEvent::StreamEnd { gen });
                    });
                    app.stream_task = Some(handle);
                }
                Err(e) => {
                    app.session.pop_user();
                    app.streaming = false;
                    app.note(format!("permintaan gagal: {e}"));
                    app.note(format!("langkah: {}", e.next_step()));
                    let gen = app.stream_gen;
                    let _ = tx.send(StreamEvent::StreamEnd { gen });
                }
            }
        }

        terminal.draw(|f| ui::draw(f, &mut app))?;

        tokio::select! {
            maybe = rx.recv() => match maybe {
                Some(StreamEvent::Chat { gen, event }) => {
                    if gen == app.stream_gen {
                        app.on_chat_event(event);
                        app.resume_plan(&tx).await;
                    }
                }
                Some(StreamEvent::StreamEnd { gen }) => app.on_stream_end(gen),
                Some(StreamEvent::ToolDone { gen, name, ok, message, index }) => {
                    let _ = index;
                    if gen == app.stream_gen {
                        app.on_tool_done(name, ok, message, &tx).await;
                    }
                }
                None => {}
            },
            key = key_rx.recv() => {
                if let Some(k) = key {
                    if app.on_key(k, &tx).await? {
                        break 0;
                    }
                }
            }
        }
    };

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen, cursor::Show)?;
    terminal.show_cursor()?;
    Ok(result)
}

pub fn is_submit(key: &KeyEvent) -> bool {
    key.code == KeyCode::Enter && key.modifiers.is_empty()
}

pub fn is_cancel(key: &KeyEvent) -> bool {
    matches!(key.code, KeyCode::Esc)
        || (key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL))
}
