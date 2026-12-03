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
/// How many files one wildcard `@src/**` attachment may fetch.
pub const MAX_GLOB_MATCHES: usize = 20;

/// One attachment: the label shown to the user and the text sent to the model.
#[derive(Debug, Clone, PartialEq)]
pub struct Attachment {
    pub label: String,
    pub text: String,
    /// The raw size of the attached text before clipping.
    pub bytes: usize,
    /// Whether the text was cut to stay inside `MAX_ATTACH_BYTES`.
    pub clipped: bool,
}

/// Clip to the budget; the second return says whether a cut happened.
fn clip(text: &str) -> (String, bool) {
    if text.len() <= MAX_ATTACH_BYTES {
        return (text.to_string(), false);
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
    (
        format!("{head}\n…dipotong: lampiran melebihi {MAX_ATTACH_BYTES} byte.…\n{tail}"),
        true,
    )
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
            if path.contains('*') || path.contains('?') {
                let (found, clipped, bytes) = glob_attachments(&full, workdir);
                notes.push(if found.is_empty() {
                    format!("tidak ada berkas yang cocok dengan @{path}")
                } else {
                    format!(
                        "melampirkan {} berkas cocok @{path} ({}); {clipped} dipotong",
                        found.len(),
                        fit_bytes(bytes)
                    )
                });
                attachments.extend(found);
                continue;
            }
            match std::fs::metadata(&full) {
                Ok(meta) if meta.is_dir() => {
                    let listing = folder_listing(&full);
                    let text = format!("Isi folder {}:\n{listing}", full.display());
                    let (text, clipped) = clip(&text);
                    attachments.push(Attachment {
                        bytes: text.len(),
                        label: format!("@{path}"),
                        clipped,
                        text,
                    });
                    notes.push(format!("melampirkan folder {path}"));
                }
                Ok(_) => match std::fs::read_to_string(&full) {
                    Ok(text) => {
                        let (body, clipped) = clip(&text);
                        attachments.push(Attachment {
                            bytes: text.len(),
                            label: format!("@{path}"),
                            clipped,
                            text: format!("--- {} ---\n{body}", full.display()),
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

/// Every file matching a wildcard `@token`, sorted, capped, each clipped like a
/// plain `@file`. A matched folder comes back as its listing, one attachment.
fn glob_attachments(pattern: &Path, workdir: &Path) -> (Vec<Attachment>, usize, usize) {
    let mut paths: Vec<PathBuf> = glob::glob(&pattern.to_string_lossy())
        .map(|it| it.filter_map(Result::ok).collect())
        .unwrap_or_default();
    paths.sort();
    let mut out = Vec::new();
    let mut clipped = 0usize;
    let mut bytes = 0usize;
    for full in paths.iter().take(MAX_GLOB_MATCHES) {
        let rel = full
            .strip_prefix(workdir)
            .unwrap_or(full)
            .to_string_lossy()
            .to_string();
        let raw: usize;
        let text = if full.is_dir() {
            let listing = folder_listing(full);
            raw = listing.len();
            format!("Isi folder {}:\n{listing}", full.display())
        } else {
            match std::fs::read_to_string(full) {
                Ok(t) => {
                    raw = t.len();
                    format!("--- {} ---\n{t}", full.display())
                }
                Err(_) => continue,
            }
        };
        let (text, was_clipped) = clip(&text);
        bytes += raw;
        if was_clipped {
            clipped += 1;
        }
        out.push(Attachment {
            bytes: raw,
            label: format!("@{rel}"),
            clipped: was_clipped,
            text,
        });
    }
    (out, clipped, bytes)
}

/// `1.2 KB` style, for the note line. Kept coarse: context is precious.
pub fn fit_bytes(n: usize) -> String {
    if n < 1024 {
        format!("{n} B")
    } else if n < 1024 * 1024 {
        format!("{:.1} KB", n as f64 / 1024.0)
    } else {
        format!("{:.1} MB", n as f64 / (1024.0 * 1024.0))
    }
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
            let (body, _) = clip(&text);
            (format!("{header}{body}"), out.status.success())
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
    fn a_wildcard_attaches_matching_files_sorted() {
        let d = dir("glob");
        std::fs::write(d.join("a.rs"), "AAA").unwrap();
        std::fs::write(d.join("b.rs"), "BBB").unwrap();
        std::fs::write(d.join("c.md"), "CCC").unwrap();
        let (text, attachments, notes) = expand_attachments("lihat @*.rs", &d);
        assert_eq!(text, "lihat");
        assert_eq!(attachments.len(), 2, "{attachments:?}");
        assert!(attachments[0].text.contains("AAA"), "{attachments:?}");
        assert!(attachments[1].text.contains("BBB"), "{attachments:?}");
        assert_eq!(attachments[0].bytes, 3);
        assert!(!attachments[0].clipped);
        assert!(notes[0].contains("2 berkas cocok"), "{notes:?}");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_wildcard_without_matches_is_a_note_not_a_panic() {
        let d = dir("globmiss");
        std::fs::write(d.join("x.md"), "x").unwrap();
        let (_, attachments, notes) = expand_attachments("lihat @*.rs", &d);
        assert!(attachments.is_empty());
        assert!(
            notes[0].contains("tidak ada berkas yang cocok"),
            "{notes:?}"
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_wildcard_stops_at_the_cap() {
        let d = dir("globcap");
        for i in 0..(MAX_GLOB_MATCHES + 5) {
            std::fs::write(d.join(format!("f{i}.md")), "x").unwrap();
        }
        let (_, attachments, notes) = expand_attachments("lihat @*.md", &d);
        assert_eq!(attachments.len(), MAX_GLOB_MATCHES);
        assert!(
            notes[0].contains(&MAX_GLOB_MATCHES.to_string()),
            "{notes:?}"
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_clipped_flag_is_set_only_when_text_was_cut() {
        let d = dir("clipflag");
        std::fs::write(d.join("big.txt"), "z".repeat(MAX_ATTACH_BYTES * 2)).unwrap();
        std::fs::write(d.join("ok.txt"), "kecil").unwrap();
        let (_, a, _) = expand_attachments("baca @big.txt @ok.txt", &d);
        assert_eq!(a.len(), 2);
        let big = a.iter().find(|x| x.label == "@big.txt").unwrap();
        let ok = a.iter().find(|x| x.label == "@ok.txt").unwrap();
        assert!(big.clipped);
        assert_eq!(big.bytes, MAX_ATTACH_BYTES * 2);
        assert!(!ok.clipped);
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
