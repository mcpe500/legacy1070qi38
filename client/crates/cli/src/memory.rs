//! Project memory: `AGENTS.md`, `CLAUDE.md`, and `.agents/steering/*.md`.
//!
//! Read once at session start and frozen: the prefix must not change during a
//! session (issue #81). The whole set has a budget; what does not fit is cut with
//! a visible note, never silently.

use std::path::{Path, PathBuf};

/// Tokens allowed for project memory. Above it, the text is cut, not summarized
/// on the fly: a summary would need a turn of its own before the session starts.
pub const MEMORY_BUDGET_TOKENS: usize = 2048;

/// Four characters per token, the same rule of thumb the estimator uses.
fn estimate_tokens(text: &str) -> usize {
    text.len() / 4
}

/// The memory text plus where it came from, for the status bar and the doctor.
#[derive(Debug, Default, Clone)]
pub struct Memory {
    pub text: String,
    pub files: Vec<PathBuf>,
    pub cut: bool,
}

impl Memory {
    pub fn is_empty(&self) -> bool {
        self.text.trim().is_empty()
    }

    /// One line for the doctor and the startup banner.
    pub fn summary(&self) -> String {
        if self.files.is_empty() {
            return "tidak ada berkas instruksi".to_string();
        }
        let names: Vec<String> = self.files.iter().map(|p| p.display().to_string()).collect();
        let cut = if self.cut {
            " (dipotong, melewati batas)"
        } else {
            ""
        };
        format!("{} berkas{cut}: {}", self.files.len(), names.join(", "))
    }
}

/// Read the memory files of this project, oldest source first.
pub fn load(workdir: &Path) -> Memory {
    let mut files: Vec<PathBuf> = Vec::new();
    for name in ["AGENTS.md", "CLAUDE.md"] {
        let path = workdir.join(name);
        if path.is_file() {
            files.push(path);
        }
    }
    let steering = workdir.join(".agents").join("steering");
    if steering.is_dir() {
        if let Ok(entries) = std::fs::read_dir(&steering) {
            let mut more: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("md"))
                .collect();
            more.sort();
            files.extend(more);
        }
    }

    let mut out = Memory {
        text: String::new(),
        files,
        cut: false,
    };
    let mut budget = MEMORY_BUDGET_TOKENS;
    for path in &out.files.clone() {
        let Ok(text) = std::fs::read_to_string(path) else {
            continue;
        };
        if text.trim().is_empty() {
            continue;
        }
        let cost = estimate_tokens(&text);
        if cost > budget {
            // Keep the head of this file (the instructions that matter most) and
            // say so.
            let keep = budget.saturating_mul(4);
            let clipped: String = text.chars().take(keep).collect();
            out.text.push_str(&clipped);
            out.text.push_str(&format!(
                "\n…dipotong di sini: instruksi proyek melewati batas {MEMORY_BUDGET_TOKENS} token.\n"
            ));
            out.cut = true;
            break;
        }
        out.text
            .push_str(&format!("\n--- {} ---\n", path.display()));
        out.text.push_str(&text);
        budget -= cost;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(path: &Path, text: &str) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }

    #[test]
    fn reads_agents_and_claude_and_steering() {
        let dir = std::env::temp_dir().join(format!("qwen38-mem-{}", std::process::id()));
        write(&dir.join("AGENTS.md"), "aturan proyek\n");
        write(&dir.join(".agents/steering/style.md"), "gaya\n");
        let mem = load(&dir);
        assert_eq!(mem.files.len(), 2);
        assert!(mem.text.contains("aturan proyek"));
        assert!(mem.text.contains("gaya"));
        assert!(!mem.cut);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_huge_file_is_cut_with_a_note() {
        let dir = std::env::temp_dir().join(format!("qwen38-mem2-{}", std::process::id()));
        write(
            &dir.join("AGENTS.md"),
            &"x".repeat(MEMORY_BUDGET_TOKENS * 12),
        );
        let mem = load(&dir);
        assert!(mem.cut);
        assert!(mem.text.contains("dipotong"));
        assert!(estimate_tokens(&mem.text) <= MEMORY_BUDGET_TOKENS + 64);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_empty_project_has_no_memory() {
        let dir = std::env::temp_dir().join(format!("qwen38-mem3-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let mem = load(&dir);
        assert!(mem.is_empty());
        assert!(mem.summary().contains("tidak ada"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
