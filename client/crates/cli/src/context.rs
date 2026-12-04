//! Context budget, compaction, and the end-of-session report.
//!
//! The engine keeps one KV cache per prefix, so the history is append-only: a message
//! that changes breaks the prefix and the next turn pays the full prefill for what is
//! left. That makes compaction a real trade, so it happens late (at 75% of n_ctx) and
//! lands low (35%), and the report at exit shows what the session cost.

use std::time::Instant;

use qwen38_core::chat::Message;
use qwen38_core::TokenEstimator;

/// Compact when the estimate plus the reply margin reaches this share of n_ctx.
pub const COMPACT_AT_PCT: u64 = 75;
/// Land here: what stays after compaction, as a share of n_ctx.
pub const COMPACT_TARGET_PCT: u64 = 35;

/// The reply needs room: the bigger of 2048 tokens and 2% of the context.
pub fn reply_margin(n_ctx: u64) -> usize {
    (n_ctx / 50).max(2048) as usize
}

pub struct Budget {
    pub used: usize,
    pub total: Option<u64>,
}

impl Budget {
    pub fn new(used: usize, total: Option<u64>) -> Self {
        Budget { used, total }
    }

    /// Share of the context in use, 0.0 when the server did not say how big it is.
    pub fn pct(&self) -> f64 {
        match self.total {
            Some(total) if total > 0 => 100.0 * self.used as f64 / total as f64,
            _ => 0.0,
        }
    }

    /// The share that would be used once the reply margin is added.
    pub fn pct_with_reply(&self) -> f64 {
        match self.total {
            Some(total) if total > 0 => {
                100.0 * (self.used + reply_margin(total)) as f64 / total as f64
            }
            _ => 0.0,
        }
    }

    pub fn should_compact(&self) -> bool {
        match self.total {
            Some(total) if total > 0 => {
                self.used + reply_margin(total) >= ((total * COMPACT_AT_PCT) / 100) as usize
            }
            _ => false,
        }
    }
}

/// What compaction will replace: the messages from `start` to `end` (exclusive) become
/// one summary. The system prompt at index 0 and the newest turns always stay.
pub struct Plan {
    pub start: usize,
    pub end: usize,
    /// Tokens the kept part is estimated at, before the summary is added.
    pub kept_tokens: usize,
    /// Tokens the range being summarized is estimated at.
    pub dropped_tokens: usize,
}

/// A tool result is a user turn too, but it belongs to the turn before it.
fn is_tool_result(m: &Message) -> bool {
    m.role == "user" && m.content.starts_with(crate::agent::RESULT_OPEN)
}

/// Where each real turn starts (a user message that is not a tool result).
fn turn_starts(messages: &[Message]) -> Vec<usize> {
    messages
        .iter()
        .enumerate()
        .filter(|(i, m)| *i > 0 && m.role == "user" && !is_tool_result(m))
        .map(|(i, _)| i)
        .collect()
}

/// Choose the range to summarize, or None when there is nothing worth compacting.
pub fn plan(messages: &[Message], estimator: &TokenEstimator, budget: &Budget) -> Option<Plan> {
    let total = budget.total?;
    if total == 0 || messages.len() < 3 {
        return None;
    }
    let starts = turn_starts(messages);
    if starts.len() < 3 {
        // Two turns or fewer: the whole session is the recent part already.
        return None;
    }
    let target = ((total * COMPACT_TARGET_PCT) / 100) as usize;
    // Walk the turns from newest to oldest until the kept part fits the target.
    let mut kept = messages.len();
    let mut kept_tokens = 0usize;
    for (k, start) in starts.iter().enumerate().rev() {
        let seg: usize = messages[*start..kept]
            .iter()
            .map(|m| estimator.estimate(&m.content))
            .sum();
        if kept_tokens + seg > target {
            // Keep this turn and everything after it; compact older turns.
            let first_kept = starts[k];
            if first_kept <= 1 {
                return None;
            }
            let dropped: usize = messages[1..first_kept]
                .iter()
                .map(|m| estimator.estimate(&m.content))
                .sum();
            if dropped < target / 4 {
                // Too small a gain to break the prefix for.
                return None;
            }
            return Some(Plan {
                start: 1,
                end: first_kept,
                kept_tokens,
                dropped_tokens: dropped,
            });
        }
        kept_tokens += seg;
        kept = *start;
    }
    None
}

/// Replace the planned range with one summary message.
pub fn apply(messages: &mut Vec<Message>, plan: &Plan, summary: &str) {
    let start = plan.start.min(messages.len());
    let end = plan.end.clamp(start, messages.len());
    messages.splice(start..end, [summary_message(summary)]);
}

/// The summary is one user turn, tagged so the model knows what it is. The tag pieces
/// are assembled, never written literally (the tool parser must not see them).
pub fn summary_message(summary: &str) -> Message {
    let open = concat!("<", "session_summary", ">");
    let close = concat!("</", "session_summary", ">");
    Message::user(format!(
        "{open}\nsummary of the earlier session:\n{summary}\n{close}"
    ))
}

/// The messages for the summarizer turn: the instruction plus the transcript it must
/// compress. The compaction itself never enters the main history.
pub fn summarizer_messages(messages: &[Message], plan: &Plan) -> Vec<Message> {
    let mut transcript = String::new();
    for m in &messages[plan.start..plan.end] {
        transcript.push_str(&format!("{}: {}\n", m.role, m.content));
    }
    vec![
        Message::system(
            "You summarize a coding conversation so the session can continue. \
             Answer in the language of the transcript."
                .to_string(),
        ),
        Message::user(format!(
            "Summarize the transcript below in 300 words or fewer. Keep: the user's \
             goal, decisions already taken, files touched and why, important \
             commands, and what is still open. Transcript:\n\n\
             {transcript}"
        )),
    ]
}

/// Numbers the UI adds up during a session, printed at exit.
#[derive(Default)]
pub struct Report {
    pub turns: u32,
    pub tool_ok: u32,
    pub tool_failed: u32,
    pub denials: u32,
    pub compactions: u32,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub reused_tokens: u64,
    pub started: Option<Instant>,
    /// How the session was resumed: "state engine" (KV restored, no real prefill) or
    /// "transkrip" (history reloaded, first turn prefills) — issue #101.
    pub resume_source: Option<&'static str>,
}

impl Report {
    pub fn note_turn(&mut self, prompt_tokens: u64, completion_tokens: u64, reused: u64) {
        self.turns += 1;
        self.prompt_tokens += prompt_tokens;
        self.completion_tokens += completion_tokens;
        self.reused_tokens += reused;
    }

    pub fn note_tool(&mut self, ok: bool) {
        if ok {
            self.tool_ok += 1;
        } else {
            self.tool_failed += 1;
        }
    }

    pub fn note_denial(&mut self) {
        self.denials += 1;
    }

    /// Record how the session came back from disk (issue #101).
    pub fn note_resume(&mut self, source: &'static str) {
        self.resume_source = Some(source);
    }

    pub fn note_compaction(&mut self) {
        self.compactions += 1;
    }

    pub fn elapsed_s(&self) -> f64 {
        self.started
            .map(|t| t.elapsed().as_secs_f64())
            .unwrap_or(0.0)
    }

    /// Seconds since the session started; the TUI seeds this at startup.
    pub fn start_clock(&mut self) {
        self.started = Some(Instant::now());
    }

    /// One dim line: what the session cost. No numbers that were not measured.
    pub fn line(&self) -> String {
        let reuse = if self.prompt_tokens > 0 {
            100.0 * self.reused_tokens as f64 / self.prompt_tokens as f64
        } else {
            0.0
        };
        let resume = self
            .resume_source
            .map(|s| format!(" · resume {s}"))
            .unwrap_or_default();
        format!(
            "sesi: {} giliran · {} token dikirim, {} dijawab · kv dipakai ulang {:.0}% · \
             tool {} ok / {} gagal / {} ditolak · kompaksi {} · {:.0}s{}",
            self.turns,
            self.prompt_tokens,
            self.completion_tokens,
            reuse,
            self.tool_ok,
            self.tool_failed,
            self.denials,
            self.compactions,
            self.elapsed_s(),
            resume,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn est() -> TokenEstimator {
        let mut e = TokenEstimator::new();
        e.observe(400, 100); // 4 bytes per token, a plain guess the tests can rely on
        e
    }

    fn assistant(n: usize) -> Message {
        Message::assistant("a".repeat(n))
    }

    fn user(n: usize) -> Message {
        Message::user("u".repeat(n))
    }

    fn session_turns() -> Vec<Message> {
        // system + twelve turns, each user 400 bytes plus an assistant reply of 1200
        // bytes: 100 + 300 = 400 estimated tokens per turn, 4800 in total.
        let mut m = vec![Message::system("s".repeat(400))];
        for _ in 0..12 {
            m.push(user(400));
            m.push(assistant(1200));
        }
        m
    }

    const N_CTX: u64 = 10_000;

    #[test]
    fn the_margin_never_drops_below_two_thousand() {
        assert_eq!(reply_margin(126_976), 2539);
        assert_eq!(reply_margin(4096), 2048);
    }

    #[test]
    fn a_full_budget_asks_for_compaction() {
        let total = 10_000u64;
        let budget = Budget::new((total * 75 / 100) as usize, Some(total));
        assert!(budget.should_compact());
        let small = Budget::new(1000, Some(total));
        assert!(!small.should_compact());
    }

    #[test]
    fn no_ctx_means_no_compaction_decision() {
        let budget = Budget::new(500_000, None);
        assert!(!budget.should_compact());
        assert_eq!(budget.pct(), 0.0);
    }

    #[test]
    fn a_short_session_is_left_alone() {
        let e = est();
        let m = vec![Message::system("s"), user(400), assistant(400)];
        let budget = Budget::new(1000, Some(100_000));
        assert!(plan(&m, &e, &budget).is_none());
    }

    #[test]
    fn the_plan_keeps_the_system_prompt_and_the_newest_turns() {
        let e = est();
        let m = session_turns();
        let budget = Budget::new(90_000, Some(N_CTX));
        let plan = plan(&m, &e, &budget).expect("five turns must compact");
        assert_eq!(plan.start, 1);
        // Newest turns stay: turn 4 starts at index 7 (system + three turns).
        assert_eq!(plan.end, 7);
        assert!(plan.kept_tokens <= N_CTX as usize * 35 / 100);
        assert!(plan.dropped_tokens >= 875);
    }

    #[test]
    fn apply_replaces_the_range_with_one_summary() {
        let e = est();
        let mut m = session_turns();
        let budget = Budget::new(90_000, Some(N_CTX));
        let plan = plan(&m, &e, &budget).unwrap();
        let before = m.len();
        apply(&mut m, &plan, "pengguna memperbaiki klie");
        assert_eq!(m.len(), before - (plan.end - plan.start) + 1);
        assert_eq!(m[0].role, "system");
        assert!(m[1].content.contains("summary of the earlier session"));
    }

    #[test]
    fn the_summarizer_gets_the_range_and_not_the_system_prompt() {
        let e = est();
        let m = session_turns();
        let budget = Budget::new(90_000, Some(N_CTX));
        let plan = plan(&m, &e, &budget).unwrap();
        let msgs = summarizer_messages(&m, &plan);
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].role, "system");
        assert!(msgs[1].content.contains("user: "));
        assert!(!msgs[1].content.contains(&m[0].content));
    }

    #[test]
    fn the_report_line_shows_measured_numbers() {
        let mut r = Report::default();
        r.note_turn(1000, 200, 750);
        r.note_turn(1000, 100, 500);
        r.note_tool(true);
        r.note_tool(false);
        r.note_denial();
        let line = r.line();
        assert!(line.contains("2 giliran"), "{line}");
        assert!(line.contains("2000 token dikirim"), "{line}");
        assert!(line.contains("kv dipakai ulang 62%"), "{line}");
        assert!(line.contains("tool 1 ok / 1 gagal / 1 ditolak"), "{line}");
    }
}
