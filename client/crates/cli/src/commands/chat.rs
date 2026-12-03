//! `qwen38-client chat`: streaming REPL against the engine.
//!
//! One line in, the answer streams out token by token, then one summary line with the
//! measured numbers. History is append-only (issue #81, context management). Multi-line
//! input and diff rendering arrive in F5.

use std::time::Instant;

use futures_util::StreamExt;
use qwen38_core::chat::{chat_stream, ChatEvent, ChatParams, Message, Usage};
use qwen38_core::{profile, tokens::TokenEstimator, EngineClient};

use crate::session::Session;
use crate::ui;

pub struct Options {
    pub temperature: f32,
    pub max_tokens: u32,
    pub reuse_cache: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            temperature: 0.7,
            max_tokens: 4096,
            reuse_cache: true,
        }
    }
}

struct TurnSummary {
    tok_s: f64,
    fresh_tokens: u32,
    reused_tokens: u32,
    prefill_s: f64,
    ttft_ms: f64,
    estimate_bytes: usize,
    finish_reason: String,
}

/// Build the session for the TUI: saved profile, or ask for the URL once.
pub async fn session_for_tui(options: &Options) -> Result<Session, i32> {
    match Session::from_saved_profile().await {
        Ok(s) => Ok(s),
        Err(_) => {
            let url = ask_url_plain().await;
            match Session::connect(&url, None).await {
                Ok(mut s) => {
                    let _ = profile::save(&profile::Profile::new(&url, None));
                    s.params = ChatParams {
                        max_tokens: Some(options.max_tokens),
                        temperature: options.temperature,
                        cache_prompt: Some(options.reuse_cache),
                        enable_thinking: None,
                        reasoning_effort: None,
                        mtp_steps: None,
                    };
                    Ok(s)
                }
                Err(e) => {
                    println!("{}", ui::fault(&format!("permintaan gagal: {e}")));
                    println!("{}", ui::silk_dim(&format!("langkah: {}", e.next_step())));
                    Err(e.exit_code())
                }
            }
        }
    }
}

/// Ask for the URL in plain mode (the TUI asks inside its own input box).
async fn ask_url_plain() -> String {
    println!(
        "{}",
        ui::silk_dim("Belum ada server. Tempel URL engine (contoh http://192.168.1.10:8080):")
    );
    let mut line_editor = reedline::Reedline::create();
    match line_editor.read_line(&reedline::DefaultPrompt::default()) {
        Ok(reedline::Signal::Success(line)) => line.trim().to_string(),
        _ => String::new(),
    }
}

/// Enter the REPL. Returns the process exit code.
pub async fn run(options: Options, first_url: Option<String>) -> i32 {
    // EASY TO SETUP: no saved server, ask for the URL once, then start chatting.
    let client = match first_url {
        Some(url) => match EngineClient::new(&url, None) {
            Ok(c) => c,
            Err(e) => return fail(&format!("URL tidak dipakai: {e}"), &e.next_step()),
        },
        None => {
            match profile::load() {
                Ok(Some(p)) => match EngineClient::new(p.base_url, p.api_key) {
                    Ok(c) => c,
                    Err(e) => return fail(&format!("profil rusak: {e}"), &e.next_step()),
                },
                Ok(None) => {
                    println!("{}", ui::silk_dim("Belum ada server. Tempel URL engine (contoh http://192.168.1.10:8080):"));
                    let mut line_editor = reedline::Reedline::create();
                    let url = match line_editor.read_line(&reedline::DefaultPrompt::default()) {
                        Ok(reedline::Signal::Success(line)) => line.trim().to_string(),
                        _ => return 130,
                    };
                    if url.is_empty() {
                        return fail(
                            "URL kosong",
                            "Tempel URL engine saat diminta, contoh http://192.168.1.10:8080.",
                        );
                    }
                    match EngineClient::new(&url, None) {
                        Ok(c) => {
                            let path = match profile::save(&profile::Profile::new(&url, None)) {
                                Ok(p) => p,
                                Err(e) => return fail(&e.to_string(), &e.next_step()),
                            };
                            println!(
                                "{}",
                                ui::silk_dim(&format!("server disimpan di {}", path.display()))
                            );
                            c
                        }
                        Err(e) => return fail(&format!("URL tidak dipakai: {e}"), &e.next_step()),
                    }
                }
                Err(e) => return fail(&format!("profil rusak: {e}"), &e.next_step()),
            }
        }
    };

    let info = client
        .probe()
        .await
        .unwrap_or_else(|_| qwen38_core::EngineInfo {
            base_url: client.base_url().to_string(),
            healthy: false,
            busy: false,
            model: None,
            n_ctx: None,
        });
    print_header(&info);

    let mut messages: Vec<Message> = Vec::new();
    let mut estimator = TokenEstimator::new();
    let mut line_editor = reedline::Reedline::create();
    let params = ChatParams {
        max_tokens: Some(options.max_tokens),
        temperature: options.temperature,
        cache_prompt: Some(options.reuse_cache),
        enable_thinking: None,
        reasoning_effort: None,
        mtp_steps: None,
    };

    loop {
        let input = match line_editor.read_line(&reedline::DefaultPrompt::default()) {
            Ok(reedline::Signal::Success(line)) => line,
            Ok(reedline::Signal::CtrlC) => continue,
            Ok(reedline::Signal::CtrlD) | Err(_) => break,
        };
        let input = input.trim();
        if input.is_empty() {
            continue;
        }
        if input == "/quit" || input == "/exit" {
            break;
        }
        if input == "/clear" {
            messages.clear();
            println!("{}", ui::silk_dim("riwayat dibuang"));
            continue;
        }

        messages.push(Message::user(input.to_string()));
        let estimate_bytes: usize = messages.iter().map(|m| m.content.len()).sum();

        let mut stream = match chat_stream(&client, &messages, &params).await {
            Ok(s) => s,
            Err(e) => {
                messages.pop();
                return fail(&format!("permintaan gagal: {e}"), &e.next_step());
            }
        };

        let started = Instant::now();
        let mut answer = String::new();
        let mut reasoning = String::new();
        let mut summary: Option<TurnSummary> = None;
        let mut stream_error: Option<String> = None;
        let mut cancelled = false;
        let mut first_token: Option<Instant> = None;

        loop {
            tokio::select! {
                biased;
                _ = tokio::signal::ctrl_c() => {
                    cancelled = true;
                    clear_status();
                    println!();
                    println!("{}", ui::silk_dim("dibatalkan — sesi tetap jalan, ketik lagi"));
                    break;
                }
                event = stream.next() => match event {
                    None => break,
                    Some(ChatEvent::Content(text)) => {
                        clear_status();
                        print!("{text}");
                        flush();
                        answer.push_str(&text);
                        if first_token.is_none() {
                            first_token = Some(Instant::now());
                        }
                    }
                    Some(ChatEvent::Reasoning(text)) => {
                        clear_status();
                        print!("{}", ui::silk_dim(&text));
                        flush();
                        reasoning.push_str(&text);
                    }
                    Some(ChatEvent::Prefill { done, total }) => {
                        println!(
                            "{}",
                            ui::silk_dim(&format!(
                                "prefill {done}/{total} token ({:.0} s)",
                                started.elapsed().as_secs_f64()
                            ))
                        );
                    }
                    Some(ChatEvent::Live { tok_s, .. }) => {
                        print!("\r\x1b[2K{}", ui::amber(format!("{tok_s:.1} tok/s")));
                        flush();
                    }
                    Some(ChatEvent::Done { finish_reason, mut usage }) => {
                        clear_status();
                        // The engine does not report decode_s; measure it here instead.
                        if let Some(first) = first_token {
                            usage.decode_s = first.elapsed().as_secs_f64();
                        }
                        summary = Some(summarize(usage, finish_reason.clone(), estimate_bytes));
                        break;
                    }
                    Some(ChatEvent::Error(msg)) => {
                        clear_status();
                        stream_error = Some(msg);
                        break;
                    }
                }
            }
        }

        if let Some(msg) = stream_error {
            println!("{}", ui::fault(&format!("server: {msg}")));
            println!(
                "{}",
                ui::silk_dim("langkah: periksa panjang konteks (qwen38-client doctor), lalu ulangi.")
            );
            continue;
        }
        if cancelled {
            // Keep the partial answer so the next turn builds on it.
            if !answer.is_empty() {
                messages.push(Message::assistant(answer.clone()));
            }
            continue;
        }

        println!();
        if let Some(s) = &summary {
            let reuse = if s.fresh_tokens + s.reused_tokens > 0 {
                100.0 * s.reused_tokens as f64 / (s.fresh_tokens + s.reused_tokens) as f64
            } else {
                0.0
            };
            let tail = format!(
                "{:.1} tok/s · prefill {:.0} token baru dalam {:.1} s · TTFT {:.1} s · kv dipakai ulang {reuse:.0}% · selesai: {}",
                s.tok_s,
                s.fresh_tokens,
                s.prefill_s,
                s.ttft_ms / 1000.0,
                s.finish_reason
            );
            println!("{}", ui::amber(&tail));
            if let Some(text) = estimator_hint(&mut estimator, s) {
                println!("{}", ui::silk_dim(&text));
            }
        }
        println!();

        // The engine applies its own stop filter, so the answer is what the model emitted.
        let assistant_text = if reasoning.is_empty() {
            answer.clone()
        } else {
            format!("\n{reasoning}\n\n{answer}")
        };
        messages.push(Message::assistant(assistant_text));
    }

    0
}

fn print_header(info: &qwen38_core::EngineInfo) {
    let model = info.model.clone().unwrap_or_else(|| "-".to_string());
    let ctx = info
        .n_ctx
        .map(|n| n.to_string())
        .unwrap_or_else(|| "?".to_string());
    println!(
        "{}",
        ui::silk_dim(&format!(
            "server {} · model {model} · konteks {ctx} token · /quit keluar",
            info.base_url
        ))
    );
}

fn summarize(usage: Usage, finish_reason: String, estimate_bytes: usize) -> TurnSummary {
    let tok_s = if usage.decode_s > 0.0 {
        usage.completion_tokens as f64 / usage.decode_s
    } else {
        0.0
    };
    TurnSummary {
        tok_s,
        fresh_tokens: usage.fresh_prompt_tokens(),
        reused_tokens: usage.reused_tokens,
        prefill_s: usage.prefill_s,
        ttft_ms: usage.ttft_ms,
        estimate_bytes,
        finish_reason,
    }
}

fn estimator_hint(estimator: &mut TokenEstimator, s: &TurnSummary) -> Option<String> {
    let actual = s.fresh_tokens + s.reused_tokens;
    if actual == 0 {
        return None;
    }
    let before = estimator.estimate("");
    let _ = before;
    let estimated = (s.estimate_bytes as f64 / 4.0).ceil() as usize;
    estimator.observe(s.estimate_bytes, actual as usize);
    if estimator.observations() <= 1 {
        return None;
    }
    let diff = estimated as i64 - actual as i64;
    if diff.abs() < 64 {
        return None;
    }
    Some(format!(
        "estimasi token {estimated}, aktual {actual} (selisih {diff:+}, garis kalibrasi {:.1} byte/token)",
        (s.estimate_bytes as f64) / (actual as f64)
    ))
}

fn flush() {
    use std::io::Write;
    let _ = std::io::stdout().flush();
}

/// Erase the in-place status line (live tok/s) before writing text on the same row.
fn clear_status() {
    print!("\r\x1b[2K");
}

fn fail(problem: &str, next_step: &str) -> i32 {
    println!("{}", ui::fault(problem));
    println!("{}", ui::silk_dim(&format!("langkah: {next_step}")));
    1
}
