//! Drawing: header, transcript, status bar, input. Colours from branding/BRAND.md:
//! silkscreen text, gold for the one primary action, amber for live numbers only,
//! red for errors. Markdown rendering arrives with the tool blocks (F2b).

pub mod input;

use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Block, Borders, Paragraph, Wrap};
use ratatui::Frame;

use super::app::{App, Row, ToolStatus};

const SILK: Color = Color::Rgb(0xE6, 0xE8, 0xDE);
const SILK_DIM: Color = Color::Rgb(0x9D, 0xA3, 0x99);
const GOLD: Color = Color::Rgb(0xCF, 0xA4, 0x4C);
const AMBER: Color = Color::Rgb(0xE8, 0x86, 0x3A);
/// Errors only.
const FAULT: Color = Color::Rgb(0xE4, 0x54, 0x4B);

pub fn draw(f: &mut Frame, app: &mut App) {
    let area = f.area();
    let chunks = Layout::vertical([
        Constraint::Length(1),
        Constraint::Min(3),
        Constraint::Length(1),
        Constraint::Length(5),
    ])
    .split(area);

    draw_header(f, app, chunks[0]);
    draw_transcript(f, app, chunks[1]);
    draw_status(f, app, chunks[2]);
    draw_input(f, app, chunks[3]);
}

fn draw_header(f: &mut Frame, app: &App, area: Rect) {
    let model = app.session.model();
    let server = app.session.client.base_url().to_string();
    let text = Line::from(vec![
        Span::styled(
            "kiro-client",
            Style::default().fg(GOLD).add_modifier(Modifier::BOLD),
        ),
        Span::raw("  "),
        Span::styled(server, Style::default().fg(SILK_DIM)),
        Span::raw("  "),
        Span::styled(model, Style::default().fg(SILK)),
        Span::raw("  "),
        Span::styled("mode izin: tanya", Style::default().fg(SILK_DIM)),
    ]);
    f.render_widget(Paragraph::new(text), area);
}

fn draw_transcript(f: &mut Frame, app: &mut App, area: Rect) {
    let mut lines: Vec<Line> = Vec::new();
    for row in &app.rows {
        match row {
            Row::User(text) => {
                lines.push(Line::from(vec![
                    Span::styled("> ", Style::default().fg(GOLD)),
                    Span::styled(text.clone(), Style::default().fg(SILK)),
                ]));
            }
            Row::Assistant(text) => {
                for (i, l) in text_wrap(text, area.width.saturating_sub(2) as usize)
                    .into_iter()
                    .enumerate()
                {
                    let prefix = if i == 0 { "" } else { "  " };
                    lines.push(Line::from(Span::styled(
                        format!("{prefix}{l}"),
                        Style::default().fg(SILK),
                    )));
                }
            }
            Row::Reasoning(text) => {
                for (i, l) in text_wrap(text, area.width.saturating_sub(2) as usize)
                    .into_iter()
                    .enumerate()
                {
                    let prefix = if i == 0 { "pikir " } else { "     " };
                    lines.push(Line::from(Span::styled(
                        format!("{prefix}{l}"),
                        Style::default().fg(SILK_DIM).add_modifier(Modifier::ITALIC),
                    )));
                }
            }
            Row::Note(text) => lines.push(Line::from(Span::styled(
                text.clone(),
                Style::default().fg(SILK_DIM),
            ))),
            Row::Tool {
                name,
                args,
                status,
                duration_s,
            } => {
                let mark = match status {
                    ToolStatus::Running => "…".to_string(),
                    ToolStatus::Ok => "ok".to_string(),
                    ToolStatus::Failed => "gagal".to_string(),
                };
                let color = match status {
                    ToolStatus::Running => SILK_DIM,
                    ToolStatus::Ok => SILK,
                    ToolStatus::Failed => FAULT,
                };
                lines.push(Line::from(Span::styled(
                    format!("  tool {name} {args}  [{mark} {duration_s:.1}s]"),
                    Style::default().fg(color),
                )));
            }
            Row::Prompt {
                name,
                args,
                preview,
            } => {
                lines.push(Line::from(Span::styled(
                    format!("  izin {name} {args}?"),
                    Style::default().fg(GOLD),
                )));
                for l in text_wrap(preview, area.width.saturating_sub(4) as usize)
                    .into_iter()
                    .take(12)
                {
                    lines.push(Line::from(Span::styled(
                        format!("    {l}"),
                        Style::default().fg(SILK_DIM),
                    )));
                }
                lines.push(Line::from(Span::styled(
                    "  [y] terima  [n] tolak  [a] terima semua sesi ini",
                    Style::default().fg(GOLD),
                )));
            }
            Row::Summary(text) => lines.push(Line::from(Span::styled(
                text.clone(),
                Style::default().fg(AMBER),
            ))),
        }
        lines.push(Line::raw(""));
    }

    // Live numbers live in the status bar only, never duplicated in the transcript.

    let height = area.height as usize;
    let visible = lines.len().saturating_sub(height);
    let offset = visible as u16;
    let paragraph = Paragraph::new(Text::from(lines))
        .block(Block::default().borders(Borders::NONE))
        .wrap(Wrap { trim: false })
        .scroll((offset, 0));
    f.render_widget(paragraph, area);
}

fn draw_status(f: &mut Frame, app: &App, area: Rect) {
    let used = app.context_used();
    let budget = app.session.budget();
    let ctx_text = match app.ctx_total() {
        Some(total) => {
            let frac = budget.pct();
            let with_reply = budget.pct_with_reply();
            let pct = if frac < 10.0 {
                format!("{frac:.1}")
            } else {
                format!("{frac:.0}")
            };
            let reply = if with_reply - frac >= 1.0 {
                format!(" (+{:.0}% untuk jawaban)", with_reply - frac)
            } else {
                String::new()
            };
            format!("{used}/{total} token · {pct}%{reply}")
        }
        None => format!("{used} token"),
    };
    let reuse = app
        .last_usage
        .as_ref()
        .map(|u| {
            let total = u.reused_tokens + u.fresh_prompt_tokens();
            if total > 0 {
                format!("{:.0}%", 100.0 * u.reused_tokens as f64 / total as f64)
            } else {
                "-".to_string()
            }
        })
        .unwrap_or_else(|| "-".to_string());
    let tok_s = if app.streaming {
        match (app.prefill, app.live_tok_s) {
            (Some((done, total)), _) => format!("prefill {done}/{total}"),
            (None, Some(t)) => format!("{t:.1} tok/s"),
            (None, None) => "menghubungkan".to_string(),
        }
    } else {
        "siap".to_string()
    };
    let text = Line::from(vec![
        Span::styled(ctx_text, Style::default().fg(AMBER)),
        Span::raw("  "),
        Span::styled(format!("kv {reuse}"), Style::default().fg(SILK_DIM)),
        Span::raw("  "),
        Span::styled(tok_s, Style::default().fg(AMBER)),
        Span::raw("  "),
        Span::styled("tanya dulu", Style::default().fg(SILK_DIM)),
        Span::raw("  "),
        Span::styled(
            "esc hentikan · ctrl+c keluar",
            Style::default().fg(SILK_DIM),
        ),
    ]);
    f.render_widget(Paragraph::new(text), area);
}

fn draw_input(f: &mut Frame, app: &mut App, area: Rect) {
    let title = if app.streaming {
        "menjawab (esc untuk berhenti)"
    } else {
        "pesan"
    };
    let block = Block::default()
        .borders(Borders::TOP)
        .title(Span::styled(title, Style::default().fg(SILK_DIM)));
    let inner = block.inner(area);
    f.render_widget(block, area);
    let paragraph =
        Paragraph::new(Text::from(app.input.lines().join("\n"))).style(Style::default().fg(SILK));
    f.render_widget(paragraph, inner);
}

/// Wrap a long string into display rows of `width` characters.
pub fn text_wrap(text: &str, width: usize) -> Vec<String> {
    let width = width.max(8);
    let mut out = Vec::new();
    for hard_line in text.split('\n') {
        if hard_line.is_empty() {
            out.push(String::new());
            continue;
        }
        let mut current = String::new();
        for word in hard_line.split_inclusive(' ') {
            if current.chars().count() + word.chars().count() > width && !current.is_empty() {
                out.push(current.trim_end().to_string());
                current = String::new();
            }
            current.push_str(word);
        }
        if !current.is_empty() {
            out.push(current.trim_end().to_string());
        }
    }
    out
}
