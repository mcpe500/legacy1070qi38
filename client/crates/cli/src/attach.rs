//! What a typed line becomes before it is sent: attachments, shell escapes, and
//! custom slash commands (issue #81 F5).
//!
//! Three expansions, in this order, so they compose:
//! 1. `!command` runs a shell command in the working directory; its output becomes
//!    a user message, so the model sees exactly what the terminal showed.
//! 2. `@path` attaches a file or a folder listing to the prompt.
//! 3. `/name args` that is not a built-in slash command is looked up as a custom
//!    command (a markdown file); its body replaces the line.
//!
//! Nothing here touches the network or the session state, so it is pure and tested.

use std::path::{Path, PathBuf};
use std::process::Command;

/// How big an attached file may be before it is cut. The same budget the tool
/// results use, so one paste cannot eat a turn.
pub const MAX_ATTACH_BYTES: usize = 64 * 1024;
/// How many files one folder attachment may name.
pub const MAX_FOLDER_ENTRIES: usize = 40;

/// One attachment: the label shown to the user and the text sent to the model.
#[derive(Debug, Clone, PartialEq)]
pub struct Attachment {
    pub label: String,
    pub text: String,
}

fn clip(text: &str) -> String {
    if text.len() <= MAX_ATTACH_BYTES {
        return text.to_string();
    }
    let head: String = text.chars().take(MAX_ATTACH_BYTES / 2).collect();
    let tail: String = text
        .chars()
        .rev()
        .take(MAX_ATTACH_BYTES / 4)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    format!("{head}\n…dipotong: lampiran melebihi {MAX_ATTACH_BYTES} byte.…\n{tail}")
}

/// Resolve `@token` inside a line into attachments. A token is text that starts
/// with `@` and holds no whitespace. A missing file is a note, never a panic.
pub fn expand_attachments(line: &str, workdir: &Path) -> (String, Vec<Attachment>, Vec<String>) {
    let mut out: Vec<&str> = Vec::new();
    let mut attachments: Vec<Attachment> = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    for token in line.split_whitespace() {
        if let Some(path) = token.strip_prefix('@') {
            if path.is_empty() {
                out.push(token);
                continue;
            }
            let full = resolve(workdir, path);
            match std::fs::metadata(&full) {
                Ok(meta) if meta.is_dir() => {
                    let listing = folder_listing(&full);
                    attachments.push(Attachment {
                        label: format!("@{path}"),
                        text: format!("Isi folder {}:\n{listing}", full.display()),
                    });
                    notes.push(format!("melampirkan folder {path}"));
                }
                Ok(_) => match std::fs::read_to_string(&full) {
                    Ok(text) => {
                        attachments.push(Attachment {
                            label: format!("@{path}"),
                            text: format!("--- {} ---\n{}", full.display(), clip(&text)),
                        });
                        notes.push(format!("melampirkan berkas {path}"));
                    }
                    Err(e) => notes.push(format!("{path} bukan berkas teks: {e}")),
                },
                Err(e) => notes.push(format!("{path} tidak ditemukan: {e}")),
            }
            continue;
        }
        out.push(token);
    }
    (out.join(" "), attachments, notes)
}

/// The files of a folder, one per line, capped.
fn folder_listing(dir: &Path) -> String {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return "(tidak bisa dibaca)".to_string();
    };
    let mut names: Vec<String> = entries
        .flatten()
        .map(|e| {
            let name = e.file_name().to_string_lossy().to_string();
            if e.path().is_dir() {
                format!("{name}/")
            } else {
                name
            }
        })
        .collect();
    names.sort();
    let shown: Vec<String> = names.iter().take(MAX_FOLDER_ENTRIES).cloned().collect();
    let mut out = shown.join("\n");
    if names.len() > shown.len() {
        out.push_str(&format!("\n… dan {} lagi", names.len() - shown.len()));
    }
    out
}

fn resolve(workdir: &Path, path: &str) -> PathBuf {
    let p = Path::new(path);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        workdir.join(p)
    }
}

/// Run one shell command in the working directory. The output is folded into a
/// user message, exactly as typed and answered.
pub fn run_shell(command: &str, workdir: &Path) -> (String, bool) {
    let started = std::time::Instant::now();
    let out = Command::new("sh")
        .arg("-c")
        .arg(command)
        .current_dir(workdir)
        .output();
    match out {
        Ok(out) => {
            let mut text = String::from_utf8_lossy(&out.stdout).to_string();
            let stderr = String::from_utf8_lossy(&out.stderr);
            if !stderr.trim().is_empty() {
                if !text.is_empty() {
                    text.push('\n');
                }
                text.push_str(&format!("[stderr] {stderr}"));
            }
            let took = started.elapsed().as_secs_f64();
            let header = format!(
                "$ {command}\n(keluar {} dalam {took:.1}s)\n",
                out.status.code().unwrap_or(-1)
            );
            (format!("{header}{}", clip(&text)), out.status.success())
        }
        Err(e) => (
            format!("$ {command}\nperintah tidak bisa dijalankan: {e}"),
            false,
        ),
    }
}

/// One custom slash command: a markdown file whose body is the prompt.
#[derive(Debug, Clone)]
pub struct CustomCommand {
    pub name: String,
    pub description: String,
    pub path: PathBuf,
    pub body: String,
}

/// Folders searched for custom slash commands, project first.
pub fn command_dirs(workdir: &Path) -> Vec<PathBuf> {
    let mut dirs = vec![
        workdir.join(".agents").join("commands"),
        workdir.join(".kiro").join("commands"),
    ];
    if let Ok(dir) = kiro_core::profile::config_dir() {
        dirs.push(dir.join("commands"));
    }
    dirs.retain(|d| d.is_dir());
    dirs
}

/// Every `*.md` under the command folders. A front-matter `description` becomes
/// the one-line help; the body is the prompt, with `{{args}}` for arguments.
pub fn discover_commands(workdir: &Path) -> Vec<CustomCommand> {
    let mut out: Vec<CustomCommand> = Vec::new();
    for dir in command_dirs(workdir) {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("md") {
                continue;
            }
            let Some(stem) = path.file_stem().map(|s| s.to_string_lossy().to_string()) else {
                continue;
            };
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            let (description, body) = split_front_matter(&text);
            if out.iter().any(|c| c.name == stem) {
                continue;
            }
            out.push(CustomCommand {
                name: stem,
                description,
                path,
                body,
            });
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

/// `(description, body)` from `---\nkey: value\n---\n` front matter.
fn split_front_matter(text: &str) -> (String, String) {
    let mut description = String::new();
    let body = if let Some(rest) = text.strip_prefix("---") {
        if let Some(end) = rest.find("\n---") {
            for line in rest[..end].lines() {
                if let Some((key, value)) = line.split_once(':') {
                    if key.trim() == "description" {
                        description = value.trim().trim_matches('"').to_string();
                    }
                }
            }
            rest[end + 4..].trim_start().to_string()
        } else {
            text.to_string()
        }
    } else {
        text.to_string()
    };
    (description, body)
}

/// Render one custom command: the body, with `{{args}}` and `$ARGUMENTS` filled.
pub fn render(command: &CustomCommand, args: &str) -> String {
    command
        .body
        .replace("{{args}}", args)
        .replace("$ARGUMENTS", args)
        .trim()
        .to_string()
}

/// One line of `/help` for a custom command.
pub fn help_line(command: &CustomCommand) -> String {
    let desc = command.description.trim();
    if desc.is_empty() {
        format!("/{}", command.name)
    } else {
        format!("/{} — {}", command.name, desc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("kiro-attach-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::create_dir_all(&dir);
        dir
    }

    #[test]
    fn at_file_becomes_an_attachment_and_leaves_the_text() {
        let d = dir("file");
        std::fs::write(d.join("a.rs"), "fn main() {}\n").unwrap();
        let (text, attachments, notes) = expand_attachments("jelaskan @a.rs ya", &d);
        assert_eq!(text, "jelaskan ya");
        assert_eq!(attachments.len(), 1);
        assert!(
            attachments[0].text.contains("fn main()"),
            "{:?}",
            attachments
        );
        assert!(notes[0].contains("a.rs"), "{notes:?}");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_missing_file_is_a_note_not_a_panic() {
        let d = dir("missing");
        let (text, attachments, notes) = expand_attachments("baca @nope.rs", &d);
        assert_eq!(text, "baca");
        assert!(attachments.is_empty());
        assert!(notes[0].contains("tidak ditemukan"), "{notes:?}");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_folder_attachment_lists_its_files() {
        let d = dir("folder");
        std::fs::create_dir_all(d.join("sub")).unwrap();
        std::fs::write(d.join("sub/b.txt"), "x").unwrap();
        let (_, attachments, _) = expand_attachments("lihat @sub", &d);
        assert_eq!(attachments.len(), 1);
        assert!(attachments[0].text.contains("b.txt"), "{:?}", attachments);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_huge_file_is_clipped_with_a_note() {
        let d = dir("huge");
        std::fs::write(d.join("big.txt"), "y".repeat(MAX_ATTACH_BYTES * 2)).unwrap();
        let (_, attachments, _) = expand_attachments("baca @big.txt", &d);
        assert!(attachments[0].text.len() < MAX_ATTACH_BYTES * 2);
        assert!(
            attachments[0].text.contains("dipotong"),
            "{:?}",
            attachments
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn shell_output_comes_back_with_the_exit_code() {
        let d = dir("shell");
        let (text, ok) = run_shell("echo hai", &d);
        assert!(ok);
        assert!(text.starts_with("$ echo hai"), "{text}");
        assert!(text.contains("keluar 0"), "{text}");
        assert!(text.contains("hai"), "{text}");
        let (_, failed) = run_shell("exit 3", &d);
        assert!(!failed);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn custom_commands_are_found_and_rendered() {
        let d = dir("cmd");
        std::fs::create_dir_all(d.join(".agents/commands")).unwrap();
        std::fs::write(
            d.join(".agents/commands/review.md"),
            "---\ndescription: Review diff ini\n---\nTinjau {{args}} dengan teliti.\n",
        )
        .unwrap();
        let commands = discover_commands(&d);
        assert_eq!(commands.len(), 1);
        assert_eq!(commands[0].name, "review");
        assert_eq!(commands[0].description, "Review diff ini");
        let rendered = render(&commands[0], "src/main.rs");
        assert_eq!(rendered, "Tinjau src/main.rs dengan teliti.");
        assert_eq!(help_line(&commands[0]), "/review — Review diff ini");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_command_without_front_matter_still_works() {
        let d = dir("cmd2");
        std::fs::create_dir_all(d.join(".kiro/commands")).unwrap();
        std::fs::write(d.join(".kiro/commands/notes.md"), "Tulis catatan.\n").unwrap();
        let commands = discover_commands(&d);
        assert_eq!(commands.len(), 1);
        assert_eq!(render(&commands[0], ""), "Tulis catatan.");
        assert_eq!(help_line(&commands[0]), "/notes");
        let _ = std::fs::remove_dir_all(&d);
    }
}
