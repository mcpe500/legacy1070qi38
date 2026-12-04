//! `qwen38-client chat`: the line-based REPL, used with `--plain` and whenever stdout is
//! not a terminal. Same session and agent rules as the TUI; the only difference is the
//! renderer and how a permission prompt is answered.

use std::io::Write;
use std::time::Instant;

use futures_util::StreamExt;
use qwen38_core::chat::{ChatEvent, ChatParams, Usage};
use qwen38_core::{profile, Error};

use crate::agent::{self, Agent, Plan, Planned};
use crate::attach;
use crate::session::Session;
use crate::tools::policy::Mode;
use crate::tools::registry::Ctx;
use crate::ui;

pub struct Options {
    pub temperature: f32,
    pub max_tokens: u32,
    pub reuse_cache: bool,
    /// Load `sessions/latest.json` (and the engine state when it matches) at start (issue #101).
    pub resume: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            temperature: 0.7,
            max_tokens: 4096,
            reuse_cache: true,
            resume: false,
        }
    }
}

struct TurnSummary {
    usage: Usage,
    tok_s: f64,
    fresh_tokens: u32,
    reused_tokens: u32,
    prefill_s: f64,
    ttft_ms: f64,
    finish_reason: String,
}

/// Build the session for the TUI: saved profile, or ask for the URL once.
pub async fn session_for_tui(options: &Options) -> Result<Session, i32> {
    match Session::from_saved_profile().await {
        Ok(mut session) => {
            apply_options(&mut session, options);
            Ok(session)
        }
        Err(_) => {
            let url = ask_url_plain().await;
            match Session::connect(&url, None).await {
                Ok(mut session) => {
                    let _ = profile::save(&profile::Profile::new(&url, None));
                    apply_options(&mut session, options);
                    Ok(session)
                }
                Err(e) => Err(fail(&format!("Invalid server URL: {e}"), &e.next_step())),
            }
        }
    }
}

fn apply_options(session: &mut Session, options: &Options) {
    session.params = ChatParams {
        max_tokens: Some(options.max_tokens),
        temperature: options.temperature,
        cache_prompt: Some(options.reuse_cache),
        enable_thinking: None,
        reasoning_effort: None,
        mtp_steps: None,
    };
}

async fn ask_url_plain() -> String {
    println!(
        "{}",
        ui::silk_dim(
            "No server configured. Paste the engine URL (for example, http://192.168.1.10:8080):"
        )
    );
    let mut line_editor = reedline::Reedline::create();
    match line_editor.read_line(&reedline::DefaultPrompt::default()) {
        Ok(reedline::Signal::Success(line)) => line.trim().to_string(),
        _ => String::new(),
    }
}

/// Enter the REPL. Returns the process exit code.
pub async fn run(options: Options, first_url: Option<String>) -> i32 {
    let mut session = match first_url {
        Some(url) => match Session::connect(&url, None).await {
            Ok(s) => s,
            Err(e) => return fail(&format!("Invalid server URL: {e}"), &e.next_step()),
        },
        None => match Session::from_saved_profile().await {
            Ok(s) => s,
            Err(_) => {
                let url = ask_url_plain().await;
                if url.is_empty() {
                    return fail(
                        "Empty URL",
                        "Paste the engine URL when prompted, example http://192.168.1.10:8080.",
                    );
                }
                match Session::connect(&url, None).await {
                    Ok(s) => {
                        let path = match profile::save(&profile::Profile::new(&url, None)) {
                            Ok(p) => p,
                            Err(e) => return fail(&e.to_string(), &e.next_step()),
                        };
                        println!(
                            "{}",
                            ui::silk_dim(&format!("Server profile saved to {}", path.display()))
                        );
                        s
                    }
                    Err(e) => return fail(&format!("Invalid server URL: {e}"), &e.next_step()),
                }
            }
        },
    };
    apply_options(&mut session, &options);
    session.start_mcp().await;
    session.seed_system_prompt().await;
    session.report.start_clock();

    if options.resume {
        match session.load_from_disk() {
            Ok(count) => match session.try_resume_state().await {
                Some(line) => {
                    println!(
                        "{}",
                        ui::silk_dim(&format!("Session loaded: {count} messages"))
                    );
                    println!("{}", ui::silk_dim(&line));
                    println!(
                        "{}",
                        ui::silk_dim("Resumed from engine state — no re-prefill on the next turn")
                    );
                }
                None => {
                    let wait = session
                        .prefill_estimate_seconds()
                        .map(|s| format!(", estimated prefill ~{s} s"))
                        .unwrap_or_default();
                    println!(
                        "{}",
                        ui::silk_dim(&format!(
                            "Session loaded: {count} messages{wait} (resumed from transcript)"
                        ))
                    );
                }
            },
            Err(e) => {
                println!("{}", ui::fault(&format!("resume failed: {e}")));
                println!("{}", ui::silk_dim(&format!("Next step: {}", e.next_step())));
            }
        }
    }

    let info = session.info.clone();
    println!(
        "{}",
        ui::silk_dim(&format!(
            "server {} · model {} · context {} tokens · /quit to exit · /permission ask|auto|read-only",
            session.client.base_url(),
            info.model.clone().unwrap_or_else(|| "-".to_string()),
            info.n_ctx.map(|n| n.to_string()).unwrap_or_else(|| "?".to_string())
        ))
    );

    let workdir = session.workdir.clone();
    let mut agent = Agent::new(
        Mode::Ask,
        Ctx {
            out_dir: qwen38_core::profile::config_dir().unwrap_or_else(|_| ".".into()),
            skills: session.skills.clone(),
            mcp: Some(session.mcp.clone()),
            workdir,
        },
    );
    let mut line_editor = reedline::Reedline::create();
    let mut approve_all = false;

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
            // State save on exit (issue #101): bounded; the transcript alone is the fallback.
            let state_saved = if session.messages.is_empty() {
                false
            } else {
                match tokio::time::timeout(
                    std::time::Duration::from_secs(60),
                    session.client.save_state(),
                )
                .await
                {
                    Ok(Ok(line)) => {
                        println!("{}", ui::silk_dim(&line));
                        true
                    }
                    Ok(Err(e)) => {
                        println!("{}", ui::fault(&format!("state not saved: {e}")));
                        false
                    }
                    Err(_) => {
                        println!(
                            "{}",
                            ui::silk_dim("State save exceeded 60 s — saved transcript only")
                        );
                        false
                    }
                }
            };
            match session.save_to_disk(state_saved) {
                Ok(path) => println!(
                    "{}",
                    ui::silk_dim(&format!("Session saved to {}", path.display()))
                ),
                Err(_) => println!(
                    "{}",
                    ui::silk_dim("Session not saved: configuration directory is not writable")
                ),
            }
            break;
        }
        if input == "/resume" {
            match session.load_from_disk() {
                Ok(count) => match session.try_resume_state().await {
                    Some(line) => {
                        println!(
                            "{}",
                            ui::silk_dim(&format!("Session loaded: {count} messages"))
                        );
                        println!("{}", ui::silk_dim(&line));
                        println!(
                            "{}",
                            ui::silk_dim(
                                "Resumed from engine state — no re-prefill on the next turn"
                            )
                        );
                    }
                    None => {
                        let wait = session
                            .prefill_estimate_seconds()
                            .map(|s| format!(", estimated prefill ~{s} s"))
                            .unwrap_or_default();
                        println!(
                            "{}",
                            ui::silk_dim(&format!(
                                "Session loaded: {count} messages{wait} (resumed from transcript)"
                            ))
                        );
                    }
                },
                Err(e) => {
                    println!("{}", ui::fault(&format!("resume failed: {e}")));
                    println!("{}", ui::silk_dim(&format!("Next step: {}", e.next_step())));
                }
            }
            continue;
        }
        if input == "/clear" {
            session.clear();
            session.start_mcp().await;
            session.seed_system_prompt().await;
            println!("{}", ui::silk_dim("history discarded"));
            continue;
        }
        if input == "/compact" {
            match session.compact_now().await {
                Ok(Some(dropped)) => println!(
                    "{}",
                    ui::silk_dim(&format!(
                        "Context compacted ({dropped} tokens replaced by a summary); the next turn rebuilds the KV cache"
                    ))
                ),
                Ok(None) => println!("{}", ui::silk_dim("Nothing to summarize")),
                Err(e) => {
                    println!("{}", ui::fault(&format!("Summarization failed: {e}")));
                    println!("{}", ui::silk_dim(&format!("Next step: {}", e.next_step())));
                }
            }
            continue;
        }
        if input == "/skills" {
            if session.skills.is_empty() {
                println!(
                    "{}",
                    ui::silk_dim("there are no skills listed in this folder")
                );
            }
            for skill in &session.skills {
                println!(
                    "{}",
                    ui::silk_dim(&format!(
                        "{}: {}",
                        skill.name,
                        skill.description.chars().take(90).collect::<String>()
                    ))
                );
            }
            continue;
        }
        if input == "/mcp" {
            for line in session.mcp_status().await {
                println!("{}", ui::silk_dim(&line));
            }
            let names = session.mcp.tool_names().await;
            if names.is_empty() {
                println!("{}", ui::silk_dim("there is no MCP tool ready to use"));
            } else {
                let joined = names.join(", ");
                println!("{}", ui::silk_dim(&format!("MCP tools ready: {joined}")));
            }
            continue;
        }
        if input == "/report" {
            println!("{}", ui::silk_dim(&session.report.line()));
            continue;
        }
        if input == "/help" {
            for line in help_lines() {
                println!("{}", ui::silk_dim(&line));
            }
            continue;
        }
        if input == "/context" {
            for line in session.context_breakdown() {
                println!("{}", ui::silk_dim(&line));
            }
            continue;
        }
        if input == "/init" {
            let path = session.workdir.join("AGENTS.md");
            if path.exists() {
                println!(
                    "{}",
                    ui::silk_dim(&format!(
                        "{} already exists; not overwritten",
                        path.display()
                    ))
                );
                continue;
            }
            let template = "# Project instructions\n\nWrite the rules for the coding agent in this folder: code style, how to run tests, and what not to touch.\n";
            match std::fs::write(&path, template) {
                Ok(()) => {
                    session.memory = crate::memory::load(&session.workdir);
                    session.seed_system_prompt().await;
                    println!(
                        "{}",
                        ui::silk_dim(&format!(
                            "{} created and added to the prompt",
                            path.display()
                        ))
                    );
                }
                Err(e) => println!(
                    "{}",
                    ui::fault(&format!("cannot write {}: {e}", path.display()))
                ),
            }
            continue;
        }
        if input == "/state save" {
            match session.client.save_state().await {
                Ok(line) => println!("{}", ui::silk_dim(&line)),
                Err(e) => {
                    println!("{}", ui::fault(&format!("Could not save state: {e}")));
                    println!("{}", ui::silk_dim(&format!("Next step: {}", e.next_step())));
                }
            }
            continue;
        }
        if let Some(mode) = permission_command(input) {
            agent.mode = mode;
            println!(
                "{}",
                ui::silk_dim(&format!("permission mode: {}", mode.label()))
            );
            continue;
        }

        // What actually goes to the model: a shell escape, a custom command body, or the
        // typed line with its `@` attachments folded in.
        let mut message: String;
        let mut echoed: Vec<String> = Vec::new();
        if let Some(command) = input.strip_prefix('!') {
            let command = command.trim();
            if command.is_empty() {
                println!(
                    "{}",
                    ui::silk_dim("! requires a shell command, for example !git status")
                );
                continue;
            }
            let (text, ok) = attach::run_shell(command, &session.workdir);
            echoed = text.lines().take(30).map(str::to_string).collect();
            if !ok {
                for line in &echoed {
                    println!("{}", ui::silk_dim(line));
                }
                println!(
                    "{}",
                    ui::silk_dim("command exited nonzero; not sent to the model")
                );
                continue;
            }
            message = text;
        } else {
            let commands = attach::discover_commands(&session.workdir);
            let mut line: String = input.to_string();
            if let Some(rest) = line.strip_prefix('/') {
                let (name, args) = match rest.split_once(char::is_whitespace) {
                    Some((name, args)) => (name, args.trim()),
                    None => (rest, ""),
                };
                if let Some(command) = commands.iter().find(|c| c.name == name) {
                    echoed.push(format!("command /{name} from {}", command.path.display()));
                    line = attach::render(command, args);
                }
            }
            let (expanded, attachments, notes) =
                attach::expand_attachments(&line, &session.workdir);
            session.note_attachments(&attachments);
            echoed.extend(notes);
            if expanded.trim().is_empty() && attachments.is_empty() {
                continue;
            }
            message = expanded.clone();
            for a in &attachments {
                message.push_str(&format!("\n\n{}", a.text));
            }
        }
        for line in echoed {
            println!("{}", ui::silk_dim(&line));
        }

        session.push_user(&message);
        let mut answer = String::new();
        let mut reasoning = String::new();
        let mut summary: Option<TurnSummary> = None;
        let mut first_token: Option<Instant> = None;
        let mut filter = VisibleFilter::new();

        let mut stream = match session.send().await {
            Ok(s) => s,
            Err(e) => {
                session.pop_user();
                println!("{}", ui::fault(&format!("request failed: {e}")));
                println!("{}", ui::silk_dim(&format!("Next step: {}", e.next_step())));
                continue;
            }
        };

        let mut cancelled = false;
        loop {
            tokio::select! {
                biased;
                _ = tokio::signal::ctrl_c() => {
                    cancelled = true;
                    println!();
                    println!("{}", ui::silk_dim("Cancelled — the session is still active"));
                    break;
                }
                event = stream.next() => match event {
                    None => break,
                    Some(ChatEvent::Content(text)) => {
                        let printable = filter.visible(&text);
                        if !printable.is_empty() {
                            clear_status();
                            print!("{printable}");
                            flush();
                        }
                        answer.push_str(&text);
                        if first_token.is_none() {
                            first_token = Some(Instant::now());
                        }
                    }
                    Some(ChatEvent::Reasoning(text)) => {
                        print!("{}", ui::silk_dim(&text));
                        let _ = std::io::stdout().flush();
                        reasoning.push_str(&text);
                    }
                    Some(ChatEvent::Prefill { done, total }) => {
                        println!(
                            "{}",
                            ui::silk_dim(&format!("prefill {done}/{total} token"))
                        );
                    }
                    Some(ChatEvent::Live { tok_s, .. }) => {
                        print!("\r\x1b[2K{}", ui::amber(format!("{tok_s:.1} tok/s")));
                        flush();
                    }
                    Some(ChatEvent::Done { finish_reason, usage }) => {
                        clear_status();
                        flush();
                        let decode_s = first_token.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
                        summary = Some(summarize(usage, finish_reason.clone(), decode_s));
                        break;
                    }
                    Some(ChatEvent::Error(msg)) => {
                        println!();
                        println!("{}", ui::fault(&format!("server: {msg}")));
                        println!("{}", ui::silk_dim("Next step: check context length with `qwen38-client doctor`, then retry."));
                        break;
                    }
                }
            }
        }

        if cancelled {
            if !answer.is_empty() {
                session.push_assistant(&answer);
            }
            continue;
        }

        println!();
        if let Some(s) = &summary {
            let reuse = reuse_pct(s);
            let tail = format!(
                "{:.1} tok/s · prefilled {:.0} new tokens in {:.1} s · TTFT {:.1} s · KV reuse {reuse:.0}% · finish: {}",
                s.tok_s,
                s.fresh_tokens,
                s.prefill_s,
                s.ttft_ms / 1000.0,
                s.finish_reason
            );
            println!("{}", ui::amber(&tail));
        }
        println!();

        let mut assistant_text = if reasoning.is_empty() {
            answer.clone()
        } else {
            format!("\n{reasoning}\n\n{answer}")
        };
        session.push_assistant_raw(&assistant_text);
        if let Some(s) = &summary {
            session.calibrate(&s.usage);
        }

        // Tool loop: plan, run (asking when needed), then one more turn with the results.
        let mut guard = 0;
        loop {
            guard += 1;
            if guard > 12 {
                println!("{}", ui::silk_dim("too many tool steps — stop"));
                break;
            }
            let finish = summary
                .as_ref()
                .map(|s| s.finish_reason.clone())
                .unwrap_or_else(|| "stop".to_string());
            let plan = agent.plan(&finish, &assistant_text);
            match plan {
                Plan::Finished => break,
                Plan::Run(calls) => {
                    if let Err(e) = run_plain_calls_from(
                        &mut session,
                        &agent,
                        calls,
                        0,
                        &mut approve_all,
                        &mut line_editor,
                    )
                    .await
                    {
                        fail(&e.to_string(), &e.next_step());
                        break;
                    }
                }
                Plan::Ask { calls, index } => {
                    if let Err(e) = run_plain_calls_from(
                        &mut session,
                        &agent,
                        calls,
                        index,
                        &mut approve_all,
                        &mut line_editor,
                    )
                    .await
                    {
                        fail(&e.to_string(), &e.next_step());
                        break;
                    }
                }
            }
            match continue_after_tools(&mut session).await {
                Ok((text, sum)) => {
                    assistant_text = text;
                    summary = Some(sum);
                    println!();
                }
                Err(code) => return code,
            }
        }
        if session.budget().should_compact() {
            match session.compact_now().await {
                Ok(Some(dropped)) => println!(
                    "{}",
                    ui::silk_dim(&format!(
                        "Context compacted ({dropped} tokens replaced by a summary); the next turn rebuilds the KV cache"
                    ))
                ),
                Ok(None) => {}
                Err(e) => println!("{}", ui::silk_dim(&format!("summary skipped: {e}"))),
            }
        }
    }

    println!("{}", ui::silk_dim(&session.report.line()));
    0
}

/// Hides tool-call blocks from the terminal as the tokens arrive, so the JSON never
/// shows. The raw text still goes to the engine unchanged, KV prefix intact.
struct VisibleFilter {
    in_call: bool,
    carry: String,
}

impl VisibleFilter {
    fn new() -> Self {
        VisibleFilter {
            in_call: false,
            carry: String::new(),
        }
    }

    fn visible(&mut self, text: &str) -> String {
        let open = crate::tools::protocol::OPEN;
        let close = crate::tools::protocol::CLOSE;
        let mut buf = std::mem::take(&mut self.carry);
        buf.push_str(text);
        let mut out = String::new();
        loop {
            let (tag, found) = if self.in_call {
                (close, buf.find(close))
            } else {
                (open, buf.find(open))
            };
            match found {
                Some(at) => {
                    if self.in_call {
                        buf.drain(..at + tag.len());
                        self.in_call = false;
                    } else {
                        out.push_str(&buf[..at]);
                        buf.drain(..at + tag.len());
                        self.in_call = true;
                    }
                }
                None => {
                    // Flush everything, except a tail that really starts the next tag.
                    let mut hold = 0;
                    for k in (1..tag.len()).rev() {
                        if buf.ends_with(&tag[..k]) {
                            hold = k;
                            break;
                        }
                    }
                    let cut = buf.len() - hold;
                    if !self.in_call {
                        out.push_str(&buf[..cut]);
                    }
                    buf.drain(..cut);
                    break;
                }
            }
        }
        self.carry = buf;
        out
    }
}

/// Ask for the calls from `index` on, then keep going until the plan ends.
async fn run_plain_calls_from(
    session: &mut Session,
    agent: &Agent,
    calls: Vec<Planned>,
    mut index: usize,
    approve_all: &mut bool,
    line_editor: &mut reedline::Reedline,
) -> Result<(), Error> {
    while index < calls.len() {
        let planned = &calls[index];
        if planned.needs_approval && !*approve_all {
            println!(
                "{}",
                ui::gold(&format!(
                    "Allow {} {}?",
                    planned.call.name,
                    short_args(&planned.call.arguments)
                ))
            );
            if let Some(preview) = &planned.preview {
                for line in preview.lines().take(12) {
                    println!("{}", ui::silk_dim(&format!("    {line}")));
                }
            }
            println!(
                "{}",
                ui::silk_dim("[y] Allow  [n] Deny  [a] Allow all for this session")
            );
            let answer = match line_editor.read_line(&reedline::DefaultPrompt::default()) {
                Ok(reedline::Signal::Success(line)) => line.trim().to_lowercase(),
                _ => "n".to_string(),
            };
            match answer.as_str() {
                "y" | "ya" => {}
                "a" | "semua" => *approve_all = true,
                _ => {
                    session.push_tool_result(agent::denial_message("denied by the user"));
                    session.report.note_denial();
                    println!("{}", ui::silk_dim("rejected"));
                    index += 1;
                    continue;
                }
            }
        }
        let (text, ok) = agent::run_planned(agent, planned).await;
        session.report.note_tool(ok);
        if ok {
            session.push_tool_result(agent::result_message(
                &planned.call.name,
                &strip_result_tags(&text),
            ));
        } else {
            session.push_tool_result(agent::denial_message(&strip_result_tags(&text)));
        }
        println!(
            "{}",
            ui::silk_dim(&format!(
                "Tool {} finished ({})",
                planned.call.name,
                if ok { "ok" } else { "failed" }
            ))
        );
        index += 1;
    }
    Ok(())
}

/// The `/help` text of the plain REPL.
fn help_lines() -> Vec<String> {
    vec![
        "/help — lists these commands".to_string(),
        "/quit, /exit — exit, print session report".to_string(),
        "/clear — clear conversation history".to_string(),
        "/context — rincian pemakaian token".to_string(),
        "/compact — summarize the current context".to_string(),
        "/report — session report".to_string(),
        "/state save — save engine state".to_string(),
        "/permission ask|auto|read-only — tool permission mode".to_string(),
        "/skills — list available skills".to_string(),
        "/mcp — status of the MCP server and its tools".to_string(),
        "/server http://ip:port — change server (run qwen38-client set-server)".to_string(),
        "/init — create AGENTS.md in this workspace".to_string(),
        "!command — run a shell command and add its output to the prompt".to_string(),
        "@file — attach a file or folder to the prompt".to_string(),
        "no custom slash command? put .md in .agents/commands/".to_string(),
    ]
}

/// One more turn after tool results. Returns the assistant text and the summary.
async fn continue_after_tools(session: &mut Session) -> Result<(String, TurnSummary), i32> {
    let mut stream = match session.send().await {
        Ok(s) => s,
        Err(e) => {
            println!("{}", ui::fault(&format!("request failed: {e}")));
            println!("{}", ui::silk_dim(&format!("Next step: {}", e.next_step())));
            return Err(e.exit_code());
        }
    };
    let mut answer = String::new();
    let mut summary: Option<TurnSummary> = None;
    let mut filter = VisibleFilter::new();
    let mut first_token: Option<Instant> = None;
    while let Some(event) = stream.next().await {
        match event {
            ChatEvent::Content(text) => {
                let printable = filter.visible(&text);
                if !printable.is_empty() {
                    clear_status();
                    print!("{printable}");
                    flush();
                }
                answer.push_str(&text);
                if first_token.is_none() {
                    first_token = Some(Instant::now());
                }
            }
            ChatEvent::Reasoning(text) => {
                print!("{}", ui::silk_dim(&text));
                let _ = std::io::stdout().flush();
            }
            ChatEvent::Prefill { done, total } => {
                println!("{}", ui::silk_dim(&format!("prefill {done}/{total} token")));
            }
            ChatEvent::Live { tok_s, .. } => {
                println!("{}", ui::amber(format!("{tok_s:.1} tok/s")));
            }
            ChatEvent::Done {
                finish_reason,
                usage,
            } => {
                clear_status();
                flush();
                let decode_s = first_token
                    .map(|t| t.elapsed().as_secs_f64())
                    .unwrap_or(0.0);
                summary = Some(summarize(usage, finish_reason.clone(), decode_s));
                break;
            }
            ChatEvent::Error(msg) => {
                println!("{}", ui::fault(&format!("server: {msg}")));
                break;
            }
        }
    }
    match summary {
        Some(s) => {
            let reuse = reuse_pct(&s);
            println!();
            println!(
                "{}",
                ui::amber(format!(
                    "{:.1} tok/s · prefilled {:.0} new tokens in {:.1} s · TTFT {:.1} s · KV reuse {reuse:.0}% · finish: {}",
                    s.tok_s, s.fresh_tokens, s.prefill_s, s.ttft_ms / 1000.0, s.finish_reason
                ))
            );
            Ok((answer, s))
        }
        None => Ok((
            answer,
            TurnSummary {
                usage: Usage::default(),
                tok_s: 0.0,
                fresh_tokens: 0,
                reused_tokens: 0,
                prefill_s: 0.0,
                ttft_ms: 0.0,
                finish_reason: "stop".to_string(),
            },
        )),
    }
}

fn permission_command(input: &str) -> Option<Mode> {
    match input {
        "/permission ask" | "/permission tanya" => Some(Mode::Ask),
        "/permission auto" => Some(Mode::Auto),
        "/permission read-only" | "/permission baca-saja" => Some(Mode::ReadOnly),
        _ => None,
    }
}

fn summarize(usage: Usage, finish_reason: String, decode_s: f64) -> TurnSummary {
    let tok_s = if decode_s > 0.0 {
        usage.completion_tokens as f64 / decode_s
    } else {
        0.0
    };
    let fresh_tokens = usage.fresh_prompt_tokens();
    let reused_tokens = usage.reused_tokens;
    let prefill_s = usage.prefill_s;
    let ttft_ms = usage.ttft_ms;
    TurnSummary {
        usage,
        tok_s,
        fresh_tokens,
        reused_tokens,
        prefill_s,
        ttft_ms,
        finish_reason,
    }
}

fn reuse_pct(s: &TurnSummary) -> f64 {
    let total = s.reused_tokens + s.fresh_tokens;
    if total > 0 {
        100.0 * s.reused_tokens as f64 / total as f64
    } else {
        0.0
    }
}

fn flush() {
    let _ = std::io::stdout().flush();
}

/// Erase the in-place status line (live tok/s) before writing text on the same row.
fn clear_status() {
    print!("\r\x1b[2K");
}

fn fail(problem: &str, next_step: &str) -> i32 {
    println!("{}", ui::fault(problem));
    println!("{}", ui::silk_dim(&format!("Next step: {next_step}")));
    1
}

fn short_args(args: &serde_json::Value) -> String {
    let s = args.to_string();
    if s.chars().count() > 60 {
        format!("{}…", s.chars().take(60).collect::<String>())
    } else {
        s
    }
}

/// Remove the result tags for display.
fn strip_result_tags(text: &str) -> String {
    text.replace(agent::RESULT_OPEN, "")
        .replace(agent::RESULT_CLOSE, "")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_filter_hides_blocks_split_across_chunks() {
        let open = crate::tools::protocol::OPEN;
        let close = crate::tools::protocol::CLOSE;
        let call = format!("{open}{{\"name\":\"glob\",\"arguments\":{{}}}}{close}");
        // One character at a time, the worst case for a tag split across chunks.
        let mut filter = VisibleFilter::new();
        let mut shown = String::new();
        for ch in format!("sebelum {call} sesudah").chars() {
            shown.push_str(&filter.visible(&ch.to_string()));
        }
        assert_eq!(shown, "sebelum  sesudah");
    }

    #[test]
    fn the_filter_keeps_an_unterminated_block_hidden() {
        let open = crate::tools::protocol::OPEN;
        let mut filter = VisibleFilter::new();
        assert_eq!(
            filter.visible(&format!("mulai {open}{{\"name\":\"run")),
            "mulai "
        );
        assert_eq!(filter.visible("_command"), "");
    }
}
