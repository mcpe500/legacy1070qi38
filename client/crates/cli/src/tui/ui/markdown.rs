//! Markdown rendering for the transcript (issue #81 F5).
//!
//! The engine writes markdown: headings, lists, tables, code blocks. The
//! renderer keeps the text and drops the fancier layout: no images, no nested
//! structure deeper than a table, no syntax highlighting beyond the code block
//! box. Colour stays inside `branding/BRAND.md`: headings and the code frame use
//! gold and silkscreen dim, never a rainbow.

use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};

use super::{GOLD, SILK, SILK_DIM};

/// Render one markdown answer into transcript lines.
pub fn render(text: &str, width: usize) -> Vec<Line<'static>> {
    let width = width.clamp(20, 240);
    let mut out: Vec<Line<'static>> = Vec::new();
    let mut in_code = false;
    let mut code_lines: Vec<String> = Vec::new();
    let mut code_lang = String::new();
    let mut table: Vec<Vec<String>> = Vec::new();

    for raw in text.lines() {
        if let Some(rest) = raw.trim_start().strip_prefix("```") {
            if in_code {
                out.extend(code_block(&code_lines, &code_lang, width));
                in_code = false;
                code_lines.clear();
                code_lang.clear();
            } else {
                in_code = true;
                code_lang = rest.trim().to_string();
                if !table.is_empty() {
                    out.push(table_block(&table, width));
                    table.clear();
                }
            }
            continue;
        }
        if in_code {
            code_lines.push(raw.to_string());
            continue;
        }
        let line = raw.trim_end();
        if line.trim_start().starts_with('|') {
            let cells: Vec<String> = split_table_row(line);
            // A separator row (`---|---`) ends the header of a table.
            if cells
                .iter()
                .all(|c| c.chars().all(|ch| matches!(ch, '-' | ':' | ' ')))
            {
                continue;
            }
            table.push(cells);
            continue;
        }
        if !table.is_empty() {
            out.push(table_block(&table, width));
            table.clear();
        }
        if line.trim().is_empty() {
            out.push(Line::raw(""));
            continue;
        }
        if let Some(title) = heading(line) {
            out.push(Line::from(Span::styled(
                title,
                Style::default().fg(GOLD).add_modifier(Modifier::BOLD),
            )));
            continue;
        }
        if line.trim() == "---" || line.trim() == "***" {
            out.push(Line::from(Span::styled(
                "─".repeat(width.min(40)),
                Style::default().fg(SILK_DIM),
            )));
            continue;
        }
        if let Some(body) = line.trim_start().strip_prefix("> ") {
            out.push(blockquote(body, width));
            continue;
        }
        if let Some((indent, marker, body)) = list_item(line) {
            out.extend(list_block(indent, marker, body, width));
            continue;
        }
        out.extend(paragraph(line, width));
    }
    if in_code && !code_lines.is_empty() {
        // The answer was cut mid code block: still show what arrived.
        out.extend(code_block(&code_lines, &code_lang, width));
    }
    if !table.is_empty() {
        out.push(table_block(&table, width));
    }
    out
}

fn heading(line: &str) -> Option<String> {
    let trimmed = line.trim_start();
    let hashes = trimmed.chars().take_while(|c| *c == '#').count();
    if hashes == 0 || hashes > 6 {
        return None;
    }
    let after = &trimmed[hashes..];
    // A `#tag` in the middle of a line is not a heading: what follows the leading
    // hashes must be a space or the end of the line.
    if !(after.is_empty() || after.starts_with(' ')) {
        return None;
    }
    let rest = after.trim();
    if rest.is_empty() {
        return None;
    }
    let prefix = "#".repeat(hashes.min(3));
    Some(format!("{prefix} {}", plain(rest)))
}

fn blockquote(body: &str, width: usize) -> Line<'static> {
    let text = format!(
        "  {}",
        wrap_plain(body, width.saturating_sub(4)).join("\n  ")
    );
    Line::from(Span::styled(
        text,
        Style::default().fg(SILK_DIM).add_modifier(Modifier::ITALIC),
    ))
}

/// `(indent, marker, body)` of a list item, or None when the line is not one.
fn list_item(line: &str) -> Option<(usize, &str, &str)> {
    let indent = line.len() - line.trim_start().len();
    let body = line.trim_start();
    for bullet in ['-', '*', '+'] {
        if let Some(rest) = body.strip_prefix(bullet) {
            return Some((indent, "•", rest.trim_start()));
        }
    }
    let digits = body.chars().take_while(|c| c.is_ascii_digit()).count();
    if digits > 0 {
        if let Some(rest) = body[digits..].strip_prefix(". ") {
            // The number stays: it says the order the engine meant.
            return Some((indent, &body[..digits + 1], rest.trim_start()));
        }
    }
    None
}

fn list_block(indent: usize, marker: &str, body: &str, width: usize) -> Vec<Line<'static>> {
    let pad = " ".repeat(indent + 2);
    let mut out: Vec<Line<'static>> = Vec::new();
    let wrapped = wrap_plain(body, width.saturating_sub(indent + 2));
    for (i, l) in wrapped.into_iter().enumerate() {
        let mut spans = vec![if i == 0 {
            Span::styled(format!("{pad}{marker} "), Style::default().fg(SILK))
        } else {
            Span::raw(pad.clone())
        }];
        spans.extend(inline(&l));
        out.push(Line::from(spans));
    }
    out
}

fn paragraph(line: &str, width: usize) -> Vec<Line<'static>> {
    let mut out = Vec::new();
    for l in wrap_plain(line, width) {
        out.push(Line::from(inline(&l)));
    }
    out
}

fn code_block(lines: &[String], lang: &str, width: usize) -> Vec<Line<'static>> {
    let inner = width.saturating_sub(4);
    let label = if lang.is_empty() {
        String::new()
    } else {
        format!(" {lang} ")
    };
    let title: String = if label.is_empty() {
        String::new()
    } else {
        let keep = inner.saturating_sub(label.len() + 2);
        label.chars().take(keep).collect()
    };
    let mut out: Vec<Line<'static>> = Vec::new();
    let dashes = "─".repeat(inner.saturating_sub(title.chars().count()));
    out.push(Line::from(Span::styled(
        format!("  ┌{title}{dashes}"),
        Style::default().fg(SILK_DIM),
    )));
    for line in lines {
        let clipped: String = line.chars().take(inner).collect();
        out.push(Line::from(vec![
            Span::styled("  │ ", Style::default().fg(SILK_DIM)),
            Span::styled(clipped, Style::default().fg(SILK)),
        ]));
    }
    out.push(Line::from(Span::styled(
        format!("  └{}", "─".repeat(inner)),
        Style::default().fg(SILK_DIM),
    )));
    out
}

fn split_table_row(line: &str) -> Vec<String> {
    let trimmed = line.trim().trim_matches('|');
    trimmed.split('|').map(|c| c.trim().to_string()).collect()
}

/// A table, drawn with aligned columns and no inner borders.
fn table_block(rows: &[Vec<String>], width: usize) -> Line<'static> {
    let cols = rows.iter().map(|r| r.len()).max().unwrap_or(1);
    let mut widths: Vec<usize> = vec![0; cols];
    for row in rows {
        for (i, cell) in row.iter().enumerate() {
            widths[i] = widths[i].max(cell.chars().count());
        }
    }
    // The width budget decides which columns survive.
    let budget = width.saturating_sub(2 * cols);
    let mut keep = vec![true; cols];
    loop {
        let total: usize = widths
            .iter()
            .enumerate()
            .filter(|(i, _)| keep[*i])
            .map(|(_i, w)| w + 2)
            .sum();
        if total <= budget || keep.iter().all(|k| !k) {
            break;
        }
        // Drop the widest column until the table fits.
        let Some(widest) = widths
            .iter()
            .enumerate()
            .filter(|(i, _)| keep[*i])
            .max_by_key(|(_, w)| **w)
            .map(|(i, _)| i)
        else {
            break;
        };
        keep[widest] = false;
    }
    let row: Vec<String> = rows
        .iter()
        .map(|r| {
            let cells: Vec<String> = r
                .iter()
                .enumerate()
                .map(|(i, cell)| {
                    if !keep[i] {
                        return String::new();
                    }
                    let shown: String = cell.chars().take(widths[i]).collect();
                    format!("{shown}{}", " ".repeat(widths[i] - shown.chars().count()))
                })
                .collect();
            cells.join("  ")
        })
        .collect();
    let text = row.join("\n");
    Line::from(Span::styled(format!("  {text}"), Style::default().fg(SILK)))
}

/// Split `**bold**`, `*italic*`, and `` `code` `` into styled spans.
fn inline(text: &str) -> Vec<Span<'static>> {
    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut plain = String::new();
    let bytes: Vec<char> = text.chars().collect();
    let mut i = 0;
    let push_plain = |spans: &mut Vec<Span<'static>>, plain: &mut String| {
        if !plain.is_empty() {
            spans.push(Span::raw(std::mem::take(plain)));
        }
    };
    while i < bytes.len() {
        let c = bytes[i];
        if c == '`' {
            if let Some(end) = find_from(&bytes, i + 1, '`') {
                let inner: String = bytes[i + 1..end].iter().collect();
                push_plain(&mut spans, &mut plain);
                spans.push(Span::styled(
                    inner,
                    Style::default().fg(SILK).add_modifier(Modifier::UNDERLINED),
                ));
                i = end + 1;
                continue;
            }
        }
        if c == '*' && i + 1 < bytes.len() && bytes[i + 1] == '*' {
            if let Some(end) = find_pair(&bytes, i + 2, "**") {
                let inner: String = bytes[i + 2..end].iter().collect();
                push_plain(&mut spans, &mut plain);
                spans.push(Span::styled(
                    inner,
                    Style::default().fg(SILK).add_modifier(Modifier::BOLD),
                ));
                i = end + 2;
                continue;
            }
        }
        if c == '*' {
            if let Some(end) = find_from(&bytes, i + 1, '*') {
                let inner: String = bytes[i + 1..end].iter().collect();
                push_plain(&mut spans, &mut plain);
                spans.push(Span::styled(
                    inner,
                    Style::default().fg(SILK).add_modifier(Modifier::ITALIC),
                ));
                i = end + 1;
                continue;
            }
        }
        plain.push(c);
        i += 1;
    }
    push_plain(&mut spans, &mut plain);
    if spans.is_empty() {
        spans.push(Span::raw(String::new()));
    }
    spans
}

fn find_from(chars: &[char], from: usize, needle: char) -> Option<usize> {
    (from..chars.len()).find(|i| chars[*i] == needle)
}

fn find_pair(chars: &[char], from: usize, needle: &str) -> Option<usize> {
    let pattern: Vec<char> = needle.chars().collect();
    (from..chars.len().saturating_sub(pattern.len() - 1))
        .find(|i| chars[*i..*i + pattern.len()] == pattern[..])
}

/// Strip markdown markers, for the plain REPL echo of a row.
pub fn plain(text: &str) -> String {
    text.replace("**", "").replace('`', "").trim().to_string()
}

/// Wrap by words, on character counts (multibyte safe).
fn wrap_plain(text: &str, width: usize) -> Vec<String> {
    let width = width.max(8);
    let mut out = Vec::new();
    for hard in text.split('\n') {
        if hard.is_empty() {
            out.push(String::new());
            continue;
        }
        let mut current = String::new();
        for word in hard.split_inclusive(' ') {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn text_of(line: &Line<'static>) -> String {
        line.spans.iter().map(|s| s.content.as_ref()).collect()
    }

    #[test]
    fn headings_are_gold_and_keep_their_level() {
        let out = render("# Judul\n\n## Bagian", 60);
        assert_eq!(text_of(&out[0]), "# Judul");
        assert_eq!(text_of(&out[2]), "## Bagian");
        assert!(out[2].spans[0].style.fg == Some(GOLD));
    }

    #[test]
    fn a_hash_in_the_middle_is_not_a_heading() {
        let out = render("nilai #12 tetap", 60);
        assert_eq!(text_of(&out[0]), "nilai #12 tetap");
    }

    #[test]
    fn code_blocks_are_boxed_with_their_language() {
        let out = render("```rust\nfn main() {}\n```", 60);
        let joined: Vec<String> = out.iter().map(text_of).collect();
        assert!(joined[0].contains('┌'));
        assert!(joined[1].contains("fn main() {}"));
        assert!(joined[2].contains('└'));
        assert!(joined[0].contains("rust"), "{joined:?}");
    }

    #[test]
    fn a_cut_code_block_still_shows_its_lines() {
        let out = render("```\nbaris\n", 60);
        let joined: Vec<String> = out.iter().map(text_of).collect();
        assert!(joined.iter().any(|l| l.contains("baris")), "{joined:?}");
    }

    #[test]
    fn lists_keep_order_and_indent() {
        let out = render("- satu\n- dua\n  - dalam", 60);
        let joined: Vec<String> = out.iter().map(text_of).collect();
        assert!(joined[0].contains("• satu"), "{joined:?}");
        assert!(joined[1].contains("• dua"), "{joined:?}");
        assert!(joined[2].contains("    • dalam"), "{joined:?}");
    }

    #[test]
    fn ordered_lists_keep_their_numbers() {
        let out = render("1. pertama\n2. kedua", 60);
        let joined: Vec<String> = out.iter().map(text_of).collect();
        assert_eq!(joined[0], "  1. pertama");
        assert_eq!(joined[1], "  2. kedua");
    }

    #[test]
    fn tables_skip_the_separator_row() {
        let out = render("| a | b |\n|---|---|\n| 1 | 2 |", 60);
        let joined: Vec<String> = out.iter().map(text_of).collect();
        assert!(joined.iter().any(|l| l.contains('a') && l.contains('b')));
        assert!(!joined.iter().any(|l| l.contains("---")), "{joined:?}");
        assert!(joined.iter().any(|l| l.contains("1") && l.contains("2")));
    }

    #[test]
    fn inline_markers_become_styles() {
        let out = render("teks **tebal** dan `kode`", 60);
        let line = &out[0];
        assert!(line.spans.iter().any(|s| s.content.contains("tebal")));
        assert!(line
            .spans
            .iter()
            .any(|s| s.style.add_modifier.contains(Modifier::BOLD)));
        assert!(line
            .spans
            .iter()
            .any(|s| s.style.add_modifier.contains(Modifier::UNDERLINED)));
    }

    #[test]
    fn quotes_are_dim_italic() {
        let out = render("> kutipan", 60);
        assert!(out[0].spans[0]
            .style
            .add_modifier
            .contains(Modifier::ITALIC));
        assert_eq!(out[0].spans[0].style.fg, Some(SILK_DIM));
    }

    #[test]
    fn a_tiny_width_still_renders() {
        let out = render("teks panjang sekali untuk lebar dua puluh karakter", 20);
        assert!(!out.is_empty());
    }

    #[test]
    fn amber_is_available_for_live_numbers_only() {
        // Guard: the renderer never paints prose with the live-number colour.
        let out = render("angka hidup", 60);
        assert_ne!(out[0].spans[0].style.fg, Some(super::super::AMBER));
    }
}
