//! Multi-line input with history, driven by crossterm keys.
//!
//! Enter submits; Alt+Enter (or Shift+Enter where the terminal reports it) inserts a
//! newline. Arrows move the cursor; PageUp/PageDown scroll the transcript later.

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

pub struct Input {
    lines: Vec<String>,
    cursor_row: usize,
    cursor_col: usize,
    history: Vec<String>,
    history_index: Option<usize>,
}

impl Default for Input {
    fn default() -> Self {
        Self::new()
    }
}

impl Input {
    pub fn new() -> Self {
        Input {
            lines: vec![String::new()],
            cursor_row: 0,
            cursor_col: 0,
            history: Vec::new(),
            history_index: None,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.lines.iter().all(|l| l.is_empty())
    }

    pub fn clear(&mut self) {
        self.lines = vec![String::new()];
        self.cursor_row = 0;
        self.cursor_col = 0;
        self.history_index = None;
    }

    /// Take the buffer for submission and reset it.
    pub fn take(&mut self) -> String {
        let text = self.lines.join("\n");
        if !text.trim().is_empty() {
            self.history.push(text.clone());
        }
        self.lines = vec![String::new()];
        self.cursor_row = 0;
        self.cursor_col = 0;
        self.history_index = None;
        text
    }

    /// The lines as owned Strings for rendering.
    pub fn lines(&self) -> Vec<String> {
        self.lines.clone()
    }

    pub fn on_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Char(c) => self.insert(c),
            KeyCode::Enter => {
                if key.modifiers.contains(KeyModifiers::ALT)
                    || key.modifiers.contains(KeyModifiers::SHIFT)
                {
                    self.newline();
                }
                // plain Enter is handled as submit by the caller
            }
            KeyCode::Backspace => self.backspace(),
            KeyCode::Delete => self.delete(),
            KeyCode::Left => self.move_left(),
            KeyCode::Right => self.move_right(),
            KeyCode::Up => {
                if self.cursor_row == 0 {
                    self.history_up();
                } else {
                    self.cursor_row -= 1;
                    self.clamp_col();
                }
            }
            KeyCode::Down => {
                if self.cursor_row + 1 < self.lines.len() {
                    self.cursor_row += 1;
                    self.clamp_col();
                } else {
                    self.history_down();
                }
            }
            KeyCode::Home => {
                self.cursor_col = 0;
            }
            KeyCode::End => {
                self.cursor_col = self.line().chars().count();
            }
            _ => {}
        }
    }

    fn insert(&mut self, c: char) {
        let byte = self.byte_index();
        self.lines[self.cursor_row].insert(byte, c);
        self.cursor_col += 1;
    }

    fn newline(&mut self) {
        let byte = self.byte_index();
        let rest = self.line()[byte..].to_string();
        self.lines[self.cursor_row].truncate(byte);
        self.lines.insert(self.cursor_row + 1, rest);
        self.cursor_row += 1;
        self.cursor_col = 0;
    }

    fn backspace(&mut self) {
        if self.cursor_col == 0 {
            if self.cursor_row > 0 {
                let line = self.lines.remove(self.cursor_row);
                self.cursor_row -= 1;
                self.cursor_col = self.line().chars().count();
                self.lines[self.cursor_row].push_str(&line);
            }
            return;
        }
        // Delete the character before the cursor, not the byte before it: multibyte
        // characters must go whole.
        let before = self
            .line()
            .char_indices()
            .nth(self.cursor_col.saturating_sub(1))
            .map(|(b, c)| (b, c.len_utf8()))
            .unwrap_or((0, 0));
        self.lines[self.cursor_row].replace_range(before.0..before.0 + before.1, "");
        self.cursor_col -= 1;
    }

    fn delete(&mut self) {
        if self.cursor_col >= self.line().chars().count() {
            if self.cursor_row + 1 < self.lines.len() {
                let next = self.lines.remove(self.cursor_row + 1);
                self.lines[self.cursor_row].push_str(&next);
            }
            return;
        }
        let byte = self.byte_index();
        self.lines[self.cursor_row].remove(byte);
    }

    fn move_left(&mut self) {
        if self.cursor_col > 0 {
            self.cursor_col -= 1;
        } else if self.cursor_row > 0 {
            self.cursor_row -= 1;
            self.cursor_col = self.line().chars().count();
        }
    }

    fn move_right(&mut self) {
        if self.cursor_col < self.line().chars().count() {
            self.cursor_col += 1;
        } else if self.cursor_row + 1 < self.lines.len() {
            self.cursor_row += 1;
            self.cursor_col = 0;
        }
    }

    fn history_up(&mut self) {
        if self.history.is_empty() {
            return;
        }
        let idx = match self.history_index {
            Some(i) => i.saturating_sub(1),
            None => self.history.len() - 1,
        };
        self.history_index = Some(idx);
        let entry = self.history[idx].clone();
        self.lines = entry.split('\n').map(str::to_string).collect();
        self.cursor_row = 0;
        self.cursor_col = 0;
    }

    fn history_down(&mut self) {
        match self.history_index {
            Some(idx) if idx + 1 < self.history.len() => {
                let idx = idx + 1;
                self.history_index = Some(idx);
                let entry = self.history[idx].clone();
                self.lines = entry.split('\n').map(str::to_string).collect();
                self.cursor_row = 0;
                self.cursor_col = 0;
            }
            _ => {
                self.history_index = None;
                self.lines = vec![String::new()];
                self.cursor_row = 0;
                self.cursor_col = 0;
            }
        }
    }

    fn line(&self) -> &str {
        &self.lines[self.cursor_row]
    }

    /// The `@token` under (or right before) the cursor, without the `@`.
    /// None when the cursor is not on an attachment token.
    pub fn attachment_token(&self) -> Option<String> {
        let line = &self.lines[self.cursor_row];
        let up_to = line
            .char_indices()
            .nth(self.cursor_col)
            .map(|(b, _)| b)
            .unwrap_or(line.len());
        let before = &line[..up_to];
        let token = before.split_whitespace().next_back()?;
        let stem = token.strip_prefix('@')?;
        if stem.is_empty() {
            None
        } else {
            Some(stem.to_string())
        }
    }

    /// Replace the `@token` before the cursor with `replacement` (the stem only;
    /// the `@` stays). Returns true when something was replaced.
    pub fn replace_attachment_token(&mut self, replacement: &str) -> bool {
        let line = &self.lines[self.cursor_row];
        let up_to = line
            .char_indices()
            .nth(self.cursor_col)
            .map(|(b, _)| b)
            .unwrap_or(line.len());
        let before = &line[..up_to];
        let Some(start) = before.rfind('@') else {
            return false;
        };
        let after = &line[up_to..];
        let new_line = format!("{}{}{}", &line[..start + 1], replacement, after);
        let grown = replacement.chars().count() - line[start + 1..up_to].chars().count();
        self.lines[self.cursor_row] = new_line;
        self.cursor_col = (self.cursor_col as isize + grown as isize).max(0) as usize;
        true
    }

    fn byte_index(&self) -> usize {
        self.line()
            .char_indices()
            .nth(self.cursor_col)
            .map(|(b, _)| b)
            .unwrap_or_else(|| self.line().len())
    }

    fn clamp_col(&mut self) {
        self.cursor_col = self.cursor_col.min(self.line().chars().count());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    #[test]
    fn typing_and_take() {
        let mut input = Input::new();
        for c in "halo".chars() {
            input.on_key(key(KeyCode::Char(c)));
        }
        assert_eq!(input.take(), "halo");
        assert!(input.is_empty());
    }

    #[test]
    fn newline_and_backspace_across_lines() {
        let mut input = Input::new();
        for c in "satu".chars() {
            input.on_key(key(KeyCode::Char(c)));
        }
        input.on_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::ALT));
        for c in "dua".chars() {
            input.on_key(key(KeyCode::Char(c)));
        }
        assert_eq!(input.take(), "satu\ndua");

        // backspace at column 0 merges the lines back
        let mut input = Input::new();
        for c in "ab".chars() {
            input.on_key(key(KeyCode::Char(c)));
        }
        input.on_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::ALT));
        for c in "cd".chars() {
            input.on_key(key(KeyCode::Char(c)));
        }
        input.on_key(key(KeyCode::Home));
        input.on_key(key(KeyCode::Backspace));
        assert_eq!(input.take(), "abcd");
    }

    #[test]
    fn history_recalls_last_entries() {
        let mut input = Input::new();
        for c in "pesan satu".chars() {
            input.on_key(key(KeyCode::Char(c)));
        }
        input.on_key(key(KeyCode::Enter)); // submit handled by caller; take below
        let _ = input.take();
        for c in "pesan dua".chars() {
            input.on_key(key(KeyCode::Char(c)));
        }
        let _ = input.take();
        input.on_key(key(KeyCode::Up));
        assert_eq!(input.lines().join("\n"), "pesan dua");
        input.on_key(key(KeyCode::Up));
        assert_eq!(input.lines().join("\n"), "pesan satu");
    }

    #[test]
    fn unicode_is_counted_by_character_not_byte() {
        let mut input = Input::new();
        for c in "hài".chars() {
            input.on_key(key(KeyCode::Char(c)));
        }
        // cursor sits before "i"; backspace must remove the whole "à", not a slice of it
        input.on_key(key(KeyCode::Left));
        input.on_key(key(KeyCode::Backspace));
        assert_eq!(input.take(), "hi");
    }
}
