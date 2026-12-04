//! `qwen38-client -p "<prompt>"`: one prompt, one answer, exit (issue #81 F6).
//!
//! Same session and agent rules as the interactive session: project memory,
//! skills, MCP, and the tool loop all apply. Permission prompts cannot happen,
//! so the agent runs in auto mode — reads and writes run, destructive commands
//! are still denied, and a call that would ask is skipped with a reason the
//! JSON output carries.

use std::time::Instant;

use futures_util::StreamExt;
use qwen38_core::chat::{ChatEvent, ChatParams};

use crate::agent::{self, Agent, Plan};
use crate::attach;
use crate::session::Session;
use crate::tools::policy::Mode;
use crate::tools::registry::Ctx;
use crate::ui;

/// How many tool rounds `-p` may run before it stops and reports.
const MAX_ROUNDS: usize = 4;

pub struct Options {
    pub temperature: f32,
    pub max_tokens: u32,
    pub reuse_cache: bool,
    pub json: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            temperature: 0.7,
            max_tokens: 4096,
            reuse_cache: true,
            json: false,
        }
    }
}

struct TurnOutcome {
    /// The visible text: tool-call blocks stripped.
    answer: String,
    /// The raw text, with the tool-call blocks still in it: this is what the
    /// agent plans from.
    raw: String,
    finish_reason: String,
    prompt_tokens: u32,
    completion_tokens: u32,
    reused_tokens: u32,
}

pub async fn run(prompt: &str, options: &Options) -> i32 {
    let started = Instant::now();
    let mut session = match Session::from_saved_profile().await {
        Ok(s) => s,
        Err(e) => return fail(&e),
    };
    apply_options(&mut session, options);
    session.report.start_clock();
    session.start_mcp().await;
    session.seed_system_prompt().await;

    let workdir = session.workdir.clone();
    let mut agent = Agent::new(
        Mode::Auto,
        Ctx {
            out_dir: qwen38_core::profile::config_dir().unwrap_or_else(|_| ".".into()),
            skills: session.skills.clone(),
            mcp: Some(session.mcp.clone()),
            workdir,
        },
    );

    // The prompt goes through the same expansions as the interactive input:
    // custom slash commands, then `@` attachments.
    let commands = attach::discover_commands(&session.workdir);
    let mut line = prompt.to_string();
    if let Some(rest) = line.strip_prefix('/') {
        let (name, args) = match rest.split_once(char::is_whitespace) {
            Some((name, args)) => (name, args.trim()),
            None => (rest, ""),
        };
        if let Some(command) = commands.iter().find(|c| c.name == name) {
            line = attach::render(command, args);
        }
    }
    let (expanded, attachments, notes) = attach::expand_attachments(&line, &session.workdir);
    session.note_attachments(&attachments);
    if expanded.trim().is_empty() && attachments.is_empty() {
        return fail(&qwen38_core::Error::Io {
            action: "prepare prompt".to_string(),
            path: "-".to_string(),
            cause: "Prompt is empty after expanding attachments".to_string(),
        });
    }
    let mut message = expanded.clone();
    for a in &attachments {
        message.push_str(&format!("\n\n{}", a.text));
    }
    let _ = notes;

    enum Step {
        User(String),
        Continue,
    }
    let mut step = Step::User(message);
    let mut last: Option<TurnOutcome> = None;
    let mut tool_ok = 0usize;
    let mut tool_failed = 0usize;
    let mut tool_denied = 0usize;
    let mut rounds = 0usize;
    let mut fatal: Option<qwen38_core::Error> = None;
    let mut denied_note = false;

    loop {
        let pushed_user = matches!(step, Step::User(_));
        if let Step::User(user_text) = &step {
            session.push_user(user_text);
        }
        let outcome = match one_turn(&mut session).await {
            Ok(o) => o,
            Err(e) => {
                if pushed_user {
                    session.pop_user();
                }
                fatal = Some(e);
                break;
            }
        };
        last = Some(outcome.clone_for_report());
        rounds += 1;
        let plan = agent.plan(&outcome.finish_reason, &outcome.raw);
        match plan {
            Plan::Finished => break,
            Plan::Ask { calls, .. } | Plan::Run(calls) => {
                if rounds >= MAX_ROUNDS || calls.is_empty() {
                    break;
                }
                let mut results = Vec::new();
                for planned in &calls {
                    if planned.needs_approval {
                        tool_denied += 1;
                        denied_note = true;
                        results.push(agent::denial_message(
                            "non-interactive mode (-p) cannot ask for permission; a call that needs \
                             approval is skipped. Run without -p to approve calls one by \
                             one.",
                        ));
                        continue;
                    }
                    match &planned.denial {
                        Some(reason) => {
                            tool_denied += 1;
                            results.push(agent::denial_message(reason));
                        }
                        None => {
                            let (text, ok) = agent::run_planned(&agent, planned).await;
                            if ok {
                                tool_ok += 1;
                                results.push(agent::result_message(
                                    &planned.call.name,
                                    &agent::strip_result_tags_public(&text),
                                ));
                            } else {
                                tool_failed += 1;
                                results.push(agent::denial_message(
                                    &agent::strip_result_tags_public(&text),
                                ));
                            }
                        }
                    }
                }
                for message in results {
                    session.push_tool_result(message);
                }
                step = Step::Continue;
            }
        }
    }

    let elapsed = started.elapsed();
    if let Some(e) = fatal {
        return fail(&e);
    }
    let outcome = last.unwrap_or(TurnOutcome {
        answer: String::new(),
        raw: String::new(),
        finish_reason: "none".to_string(),
        prompt_tokens: 0,
        completion_tokens: 0,
        reused_tokens: 0,
    });

    if denied_note {
        eprintln!(
            "Some tool calls were skipped because they require permission (see the JSON output)."
        );
    }
    if options.json {
        let attached: Vec<serde_json::Value> = session
            .attachments
            .iter()
            .map(|a| {
                serde_json::json!({
                    "label": a.label,
                    "bytes": a.bytes,
                    "clipped": a.clipped,
                })
            })
            .collect();
        let value = serde_json::json!({
            "answer": outcome.answer,
            "attachments": attached,
            "finish_reason": outcome.finish_reason,
            "usage": {
                "prompt_tokens": outcome.prompt_tokens,
                "completion_tokens": outcome.completion_tokens,
                "reused_tokens": outcome.reused_tokens,
            },
            "rounds": rounds,
            "tools": {"ok": tool_ok, "failed": tool_failed, "denied": tool_denied},
            "seconds": (elapsed.as_secs_f64() * 10.0).round() / 10.0,
            "server": session.client.base_url(),
            "model": session.model(),
        });
        println!("{value}");
    } else {
        println!("{}", outcome.answer.trim());
    }
    0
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

fn fail(e: &qwen38_core::Error) -> i32 {
    if !ui::plain() {
        println!("{}", ui::fault(&e.to_string()));
        println!("{}", ui::silk_dim(&format!("Next step: {}", e.next_step())));
    } else {
        eprintln!("{}", e);
        eprintln!("Next step: {}", e.next_step());
    }
    e.exit_code()
}

/// One streamed turn, collected whole. Streaming matters for the interactive
/// UIs; here it only bounds memory.
async fn one_turn(session: &mut Session) -> Result<TurnOutcome, qwen38_core::Error> {
    let mut stream = session.send().await?;
    let mut answer = String::new();
    let mut finish_reason = String::from("stop");
    let mut usage: Option<qwen38_core::chat::Usage> = None;
    while let Some(event) = stream.next().await {
        match event {
            ChatEvent::Content(text) => answer.push_str(&text),
            ChatEvent::Reasoning(_) => {}
            ChatEvent::Prefill { .. } => {}
            ChatEvent::Live { .. } => {}
            ChatEvent::Done {
                finish_reason: f,
                usage: u,
            } => {
                finish_reason = f;
                usage = Some(u);
            }
            ChatEvent::Error(msg) => {
                return Err(qwen38_core::Error::Io {
                    action: "menerima jawaban".to_string(),
                    path: session.client.base_url().to_string(),
                    cause: msg,
                });
            }
        }
    }
    if let Some(u) = &usage {
        session.calibrate(u);
    }
    let visible = crate::tools::protocol::strip_tool_calls(&answer);
    Ok(TurnOutcome {
        answer: visible,
        raw: answer,
        finish_reason,
        prompt_tokens: usage.as_ref().map(|u| u.prompt_tokens).unwrap_or(0),
        completion_tokens: usage.as_ref().map(|u| u.completion_tokens).unwrap_or(0),
        reused_tokens: usage.as_ref().map(|u| u.reused_tokens).unwrap_or(0),
    })
}

impl TurnOutcome {
    fn clone_for_report(&self) -> TurnOutcome {
        TurnOutcome {
            answer: self.answer.clone(),
            raw: self.raw.clone(),
            finish_reason: self.finish_reason.clone(),
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            reused_tokens: self.reused_tokens,
        }
    }
}
