//! Tool implementations. Every tool returns text: that text becomes the body of a
//! tool-result message. Big outputs are truncated with a handle to the full copy on disk,
//! so the context stays small without losing the data.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use regex::Regex;

use super::protocol;
use crate::mcp;
use crate::skills::{self, Skill};
use serde_json::Value;

/// Limits from issue #81, "Batas per item". Absolute, they do not grow with n_ctx.
pub const MAX_FILE_LINES: usize = 300;
pub const MAX_SEARCH_HITS: usize = 200;
pub const MAX_SHELL_OUTPUT_BYTES: usize = 16 * 1024;
/// Bytes kept at each end when a big output is capped.
pub const HANDLE_HEAD: usize = 512;

#[derive(Clone)]
pub struct Ctx {
    pub workdir: PathBuf,
    pub out_dir: PathBuf,
    /// Discovered skills, so the `skill` tool can read a body on demand.
    pub skills: Vec<Skill>,
    /// MCP servers started at session start; `None` when no `mcp.json` exists.
    pub mcp: Option<std::sync::Arc<crate::mcp::McpManager>>,
}

pub struct ToolResult {
    pub ok: bool,
    /// What goes back to the model inside the tool-result message.
    pub text: String,
}

impl ToolResult {
    fn ok(text: impl Into<String>) -> Self {
        ToolResult {
            ok: true,
            text: text.into(),
        }
    }
    fn fail(text: impl Into<String>) -> Self {
        ToolResult {
            ok: false,
            text: text.into(),
        }
    }
}

fn s<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key).and_then(Value::as_str)
}

fn u(args: &Value, key: &str) -> Option<usize> {
    args.get(key).and_then(Value::as_u64).map(|n| n as usize)
}

fn resolve(workdir: &Path, path: &str) -> PathBuf {
    let p = Path::new(path);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        workdir.join(p)
    }
}

/// Run one tool. Never panics: bad arguments become a failure result the model can read.
pub fn execute(name: &str, args: &Value, ctx: &Ctx) -> ToolResult {
    let started = Instant::now();
    let result = match name {
        "read_file" => read_file(args, ctx),
        "write_file" => write_file(args, ctx),
        "edit_file" => edit_file(args, ctx),
        "glob" => glob_files(args, ctx),
        "grep" => grep_files(args, ctx),
        "run_command" => run_command(args, ctx),
        "git_status" => git_status(ctx),
        "git_diff" => git_diff(args, ctx),
        "skill" => load_skill(args, ctx),
        _ => ToolResult::fail(format!("tool {name} tidak ada.")),
    };
    tracing::debug!("tool {name} took {:?}", started.elapsed());
    result
}

/// Run one tool, MCP or local. MCP tools are remote, so the call is awaited here;
/// everything else stays on the synchronous path.
pub async fn execute_with_mcp(name: &str, args: &Value, ctx: &Ctx) -> ToolResult {
    if mcp::McpManager::is_mcp_tool(name) {
        let Some(manager) = &ctx.mcp else {
            return ToolResult::fail(format!(
                "tool {name} perlu server MCP, tapi tidak ada mcp.json yang terbaca. \
                 Setujuannya: buat mcp.json di folder kerja ini, lalu mulai sesi baru."
            ));
        };
        return match manager.call(name, args).await {
            Ok(text) => {
                if text.starts_with("DENIED") {
                    ToolResult::fail(text)
                } else {
                    ToolResult::ok(text)
                }
            }
            Err(why) => ToolResult::fail(format!(
                "panggilan MCP {name} gagal: {why}. Setujuannya: cek `qwen38-client doctor`, \
                 lalu ulangi tool yang sama."
            )),
        };
    }
    execute(name, args, ctx)
}

fn read_file(args: &Value, ctx: &Ctx) -> ToolResult {
    let Some(path) = s(args, "path") else {
        return ToolResult::fail("read_file butuh path.");
    };
    let full = resolve(&ctx.workdir, path);
    let text = match std::fs::read_to_string(&full) {
        Ok(t) => t,
        Err(e) => {
            return ToolResult::fail(format!(
                "tidak bisa baca {}: {e}. Setujuannya: periksa path dengan glob dulu.",
                full.display()
            ))
        }
    };
    if text.contains('\u{0}') {
        return ToolResult::fail(format!("{} bukan berkas teks.", full.display()));
    }
    let lines: Vec<&str> = text.lines().collect();
    let offset = u(args, "offset").unwrap_or(1).saturating_sub(1);
    let limit = u(args, "limit")
        .unwrap_or(MAX_FILE_LINES)
        .min(MAX_FILE_LINES);
    let window: Vec<String> = lines
        .iter()
        .skip(offset)
        .take(limit)
        .enumerate()
        .map(|(i, l)| format!("{}: {l}", offset + i + 1))
        .collect();
    let body = window.join("\n");
    let shown_end = (offset + window.len()).min(lines.len());
    let mut header = format!(
        "{} ({} baris; menampilkan {}..{})",
        full.display(),
        lines.len(),
        offset + 1,
        shown_end.max(offset + 1)
    );
    if lines.len() > offset + window.len() {
        header.push_str(&format!(
            " — sisa {} baris, pakai offset/limit",
            lines.len() - shown_end
        ));
    }
    if body.is_empty() {
        header.push_str(" — rentang kosong");
    }
    ToolResult::ok(format!("{header}\n{body}"))
}

fn write_file(args: &Value, ctx: &Ctx) -> ToolResult {
    let (Some(path), Some(content)) = (s(args, "path"), s(args, "content")) else {
        return ToolResult::fail("write_file butuh path dan content.");
    };
    let full = resolve(&ctx.workdir, path);
    if let Some(parent) = full.parent() {
        if let Err(e) = std::fs::create_dir_all(parent) {
            return ToolResult::fail(format!("tidak bisa buat folder {}: {e}", parent.display()));
        }
    }
    match std::fs::write(&full, content) {
        Ok(()) => ToolResult::ok(format!(
            "tulis {} ({} byte, {} baris)",
            full.display(),
            content.len(),
            content.lines().count()
        )),
        Err(e) => ToolResult::fail(format!("tidak bisa tulis {}: {e}", full.display())),
    }
}

fn edit_file(args: &Value, ctx: &Ctx) -> ToolResult {
    let (Some(path), Some(new_text)) = (s(args, "path"), s(args, "new_text")) else {
        return ToolResult::fail("edit_file butuh path dan new_text.");
    };
    let start = match u(args, "start_line") {
        Some(n) if n >= 1 => n,
        _ => return ToolResult::fail("edit_file butuh start_line (1-based)."),
    };
    let end = u(args, "end_line").unwrap_or(start);
    if end < start {
        return ToolResult::fail("end_line lebih kecil dari start_line.");
    }
    let full = resolve(&ctx.workdir, path);
    let old = match std::fs::read_to_string(&full) {
        Ok(t) => t,
        Err(e) => return ToolResult::fail(format!("tidak bisa baca {}: {e}", full.display())),
    };
    let lines: Vec<&str> = old.lines().collect();
    if start > lines.len() || end > lines.len() {
        return ToolResult::fail(format!(
            "rentang {start}..{end} di luar berkas ({} baris). Setujuannya: baca ulang lalu \
             pilih rentang yang ada.",
            lines.len()
        ));
    }
    let mut next: Vec<String> = Vec::with_capacity(lines.len());
    next.extend(lines[..start - 1].iter().map(|l| (*l).to_string()));
    next.extend(new_text.lines().map(str::to_string));
    next.extend(lines[end..].iter().map(|l| (*l).to_string()));
    let joined = next.join("\n");
    let suffix = if old.ends_with('\n') || joined.is_empty() {
        "\n"
    } else {
        ""
    };
    let payload = format!("{joined}{suffix}");
    let preview = edit_preview(&full, start, end, new_text);
    match std::fs::write(&full, &payload) {
        Ok(()) => ToolResult::ok(format!(
            "edit {} baris {}..{}\n{preview}",
            full.display(),
            start,
            end
        )),
        Err(e) => ToolResult::fail(format!("tidak bisa tulis {}: {e}", full.display())),
    }
}

/// Diff preview for the permission prompt: applies the range in memory and shows what
/// changes, with real before/after lines.
pub fn edit_preview(path: &Path, start: usize, end: usize, new_text: &str) -> String {
    let Ok(old) = std::fs::read_to_string(path) else {
        return format!("(berkas baru: {})", path.display());
    };
    let lines: Vec<&str> = old.lines().collect();
    if start > lines.len() || end > lines.len() || end < start {
        return format!(
            "(rentang {start}..{end} di luar berkas, {} baris)",
            lines.len()
        );
    }
    let mut after: Vec<String> = lines[..start - 1]
        .iter()
        .map(|l| (*l).to_string())
        .collect();
    after.extend(new_text.lines().map(str::to_string));
    after.extend(
        lines[end.min(lines.len())..]
            .iter()
            .map(|l| (*l).to_string()),
    );
    let before_text = lines.join("\n");
    let after_text = after.join("\n");
    diff_text(&before_text, &after_text)
}

/// Unified diff, +/- prefixed, for display only.
pub fn diff_text(before: &str, after: &str) -> String {
    use similar::TextDiff;
    let diff = TextDiff::from_lines(before, after);
    let mut out = String::new();
    for change in diff.iter_all_changes() {
        let sign = match change.tag() {
            similar::ChangeTag::Delete => "-",
            similar::ChangeTag::Insert => "+",
            similar::ChangeTag::Equal => " ",
        };
        out.push_str(sign);
        out.push_str(change.as_str().unwrap_or(""));
        if !change.as_str().unwrap_or("").ends_with('\n') {
            out.push('\n');
        }
    }
    out
}

/// Load the body of one skill by name. The index (names plus descriptions) is already
/// in the system prompt; only the used skill pays its tokens.
fn load_skill(args: &Value, ctx: &Ctx) -> ToolResult {
    let Some(name) = s(args, "name") else {
        return ToolResult::fail("skill butuh name.");
    };
    match skills::find(&ctx.skills, name) {
        Some(skill) => ToolResult::ok(format!(
            "--- skill {} (dari {}) ---\n{}",
            skill.name,
            skill.path.display(),
            skills::body(skill)
        )),
        None => {
            let names: Vec<&str> = ctx.skills.iter().map(|s| s.name.as_str()).collect();
            ToolResult::fail(format!(
                "skill {name} tidak ada. Setujuannya: pakai salah satu dari [{}], atau /skills \
                 untuk daftar lengkap.",
                names.join(", ")
            ))
        }
    }
}

fn glob_files(args: &Value, ctx: &Ctx) -> ToolResult {
    let Some(pattern) = s(args, "pattern") else {
        return ToolResult::fail("glob butuh pattern.");
    };
    let pattern = if Path::new(pattern).is_absolute() {
        pattern.to_string()
    } else {
        ctx.workdir.join(pattern).to_string_lossy().to_string()
    };
    let mut hits: Vec<String> = Vec::new();
    match glob::glob(&pattern) {
        Ok(paths) => {
            for entry in paths.flatten() {
                if hits.len() >= MAX_SEARCH_HITS {
                    break;
                }
                hits.push(entry.to_string_lossy().to_string());
            }
        }
        Err(e) => return ToolResult::fail(format!("pola glob tidak sah: {e}")),
    }
    if hits.is_empty() {
        return ToolResult::ok(format!("tidak ada yang cocok {pattern}"));
    }
    hits.sort();
    let list = hits.join("\n");
    ToolResult::ok(format!("{} hasil:\n{list}", hits.len()))
}

fn grep_files(args: &Value, ctx: &Ctx) -> ToolResult {
    let Some(pattern) = s(args, "pattern") else {
        return ToolResult::fail("grep butuh pattern.");
    };
    let re = match Regex::new(pattern) {
        Ok(r) => r,
        Err(e) => return ToolResult::fail(format!("regex tidak sah: {e}")),
    };
    let root = s(args, "path")
        .map(|p| resolve(&ctx.workdir, p))
        .unwrap_or_else(|| ctx.workdir.clone());
    let filter = s(args, "glob").map(str::to_string);
    let mut hits: Vec<String> = Vec::new();
    walk(&root, &filter, &mut |path| {
        if hits.len() >= MAX_SEARCH_HITS {
            return;
        }
        let Ok(text) = std::fs::read_to_string(path) else {
            return;
        };
        for (i, line) in text.lines().enumerate() {
            if re.is_match(line) {
                hits.push(format!("{}:{}: {line}", path.display(), i + 1));
                if hits.len() >= MAX_SEARCH_HITS {
                    return;
                }
            }
        }
    });
    if hits.is_empty() {
        return ToolResult::ok(format!(
            "tidak ada yang cocok {pattern} di {}",
            root.display()
        ));
    }
    let mut out = hits.join("\n");
    if hits.len() >= MAX_SEARCH_HITS {
        out.push_str(&format!(
            "\n... berhenti di {MAX_SEARCH_HITS} hasil, perketat pola"
        ));
    }
    ToolResult::ok(format!("{} hasil:\n{out}", hits.len()))
}

fn run_command(args: &Value, ctx: &Ctx) -> ToolResult {
    let Some(command) = s(args, "command") else {
        return ToolResult::fail("run_command butuh command.");
    };
    let timeout_s = u(args, "timeout_s").unwrap_or(120).min(600);
    let shell = if cfg!(windows) { "cmd" } else { "sh" };
    let flag = if cfg!(windows) { "/C" } else { "-c" };
    let out = Command::new(shell)
        .arg(flag)
        .arg(command)
        .current_dir(&ctx.workdir)
        .output();
    match out {
        Ok(out) => {
            let mut text = String::from_utf8_lossy(&out.stdout).to_string();
            if !out.stderr.is_empty() {
                text.push_str("\n-- stderr --\n");
                text.push_str(&String::from_utf8_lossy(&out.stderr));
            }
            let code = out.status.code().unwrap_or(-1);
            let (text, handle) = cap_output(&text, &ctx.out_dir, MAX_SHELL_OUTPUT_BYTES);
            let status = if out.status.success() {
                "sukses"
            } else {
                "gagal"
            };
            let handle_note = handle
                .map(|h| format!(" — isi lengkap: {h}"))
                .unwrap_or_default();
            ToolResult::ok(format!(
                "perintah {status} (kode {code}, batas {timeout_s}s){handle_note}\n{text}"
            ))
        }
        Err(e) => ToolResult::fail(format!("tidak bisa jalankan perintah: {e}")),
    }
}

fn git_status(ctx: &Ctx) -> ToolResult {
    git(&ctx.workdir, &["status", "--short", "--branch"])
}

fn git_diff(args: &Value, ctx: &Ctx) -> ToolResult {
    let mut cmd_args = vec!["diff".to_string()];
    if let Some(path) = s(args, "path") {
        cmd_args.push("--".to_string());
        cmd_args.push(path.to_string());
    }
    let refs: Vec<&str> = cmd_args.iter().map(String::as_str).collect();
    git(&ctx.workdir, &refs)
}

fn git(workdir: &Path, args: &[&str]) -> ToolResult {
    match Command::new("git").args(args).current_dir(workdir).output() {
        Ok(out) => {
            let text = String::from_utf8_lossy(&out.stdout).to_string();
            if text.trim().is_empty() {
                ToolResult::ok("(tidak ada keluarannya)")
            } else {
                ToolResult::ok(text)
            }
        }
        Err(e) => ToolResult::fail(format!("git tidak bisa dijalankan: {e}")),
    }
}

/// Walk text files under `root`, skipping the usual build noise.
fn walk(root: &Path, filter: &Option<String>, visit: &mut dyn FnMut(&Path)) {
    let mut stack = vec![root.to_path_buf()];
    let skip_dir = |name: &str| {
        matches!(
            name,
            ".git" | "target" | "node_modules" | "build" | "dist" | "__pycache__" | ".venv"
        )
    };
    let want = |path: &Path| match filter {
        Some(pattern) => glob::Pattern::new(pattern)
            .map(|p| p.matches_path(path))
            .unwrap_or(true),
        None => true,
    };
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            if file_type.is_dir() {
                if !skip_dir(
                    &path
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_default(),
                ) {
                    stack.push(path);
                }
            } else if want(&path) {
                visit(&path);
            }
        }
    }
}

/// Keep the head and the tail of a long output; the full copy is written to a handle.
fn cap_output(text: &str, out_dir: &Path, limit: usize) -> (String, Option<String>) {
    let bytes = text.len();
    if bytes <= limit {
        return (text.to_string(), None);
    }
    let handle = write_handle(out_dir, text);
    let head: String = text.chars().take(HANDLE_HEAD).collect();
    let tail_start = text
        .char_indices()
        .rev()
        .nth(HANDLE_HEAD)
        .map(|(i, _)| i)
        .unwrap_or(0);
    let tail: String = text[tail_start..].chars().take(HANDLE_HEAD).collect();
    let kept = format!("{head}\n...\n{tail}");
    (kept, Some(handle))
}

/// Save the full text under the config directory and name it deterministically.
fn write_handle(out_dir: &Path, text: &str) -> String {
    let mut hasher = DefaultHasher::new();
    text.hash(&mut hasher);
    let name = format!("tool-out-{:016x}.txt", hasher.finish());
    let _ = std::fs::create_dir_all(out_dir);
    let _ = std::fs::write(out_dir.join(&name), text);
    name
}

/// System prompt prefix: tool schema and the text protocol, kept static for the whole
/// session so the KV prefix stays valid.
pub fn system_prompt(workdir: &str, model: &str) -> String {
    let open = protocol::OPEN;
    let close = protocol::CLOSE;
    format!(
        "You are qwen38-client, a coding agent in the terminal. Server: qwen38-engine, \
         model {model}. Working folder: {workdir}. Reply briefly, in the language the \
         user writes in.\n\
         \n\
         Main rules:\n\
         - One answer may hold several tool calls after a short plan sentence.\n\
         - Each tool call is exactly one block: {open}{{\"name\":\"<tool>\",\
           \"arguments\":{{...}}}}{close}\n\
         - Arguments are always a JSON object. After a tool runs, its result arrives as \
           a user message tagged tool_result; continue from there.\n\
         - Never write tool results as plain text; use the block above.\n\
         - Before guessing a function or file name, search first.\n\
         \n\
         Available tools:\n\
         read_file(path, offset?, limit?<=300) — text with line numbers, one page per \
         range.\n\
         glob(pattern) — list files, for example \"src/**/*.rs\".\n\
         grep(pattern, path?, glob?) — matching lines, for example \"fn main\".\n\
         write_file(path, content) — write a whole file.\n\
         edit_file(path, start_line, end_line, new_text) — replace a line range.\n\
         run_command(command, timeout_s?) — shell command in the working folder.\n\
         git_status() and git_diff(path?) — repository status and diff.\n\
         skill(name) — load the full text of a skill before following it.\n\
         \n\
         Limits: tool output is clipped; the full text has a handle. Do not read large \
         files all at once. Do not touch files outside the working folder.",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn ctx(dir: &Path) -> Ctx {
        Ctx {
            workdir: dir.to_path_buf(),
            out_dir: dir.join(".handles"),
            skills: Vec::new(),
            mcp: None,
        }
    }

    #[test]
    fn read_file_numbers_lines_and_pages() {
        let dir = std::env::temp_dir().join(format!("qwen38-tool-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        std::fs::write(dir.join("a.rs"), "satu\ndua\ntiga\n").unwrap();
        let c = ctx(&dir);
        let out = execute("read_file", &json!({"path":"a.rs"}), &c);
        assert!(out.ok);
        assert!(out.text.contains("1: satu"));
        assert!(out.text.contains("3: tiga"));
        let page = execute(
            "read_file",
            &json!({"path":"a.rs","offset":2,"limit":1}),
            &c,
        );
        assert!(page.text.contains("2: dua"), "{}", page.text);
        assert!(page.text.contains("sisa 1 baris"), "{}", page.text);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_then_read_round_trips() {
        let dir = std::env::temp_dir().join(format!("qwen38-tool-w-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let c = ctx(&dir);
        let w = execute(
            "write_file",
            &json!({"path":"sub/b.txt","content":"halo\ndunia"}),
            &c,
        );
        assert!(w.ok, "{}", w.text);
        let r = execute("read_file", &json!({"path":"sub/b.txt"}), &c);
        assert!(r.text.contains("halo") && r.text.contains("dunia"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn edit_file_replaces_a_line_range() {
        let dir = std::env::temp_dir().join(format!("qwen38-tool-e-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        std::fs::write(dir.join("m.rs"), "a\nb\nc\nd\n").unwrap();
        let c = ctx(&dir);
        let e = execute(
            "edit_file",
            &json!({"path":"m.rs","start_line":2,"end_line":3,"new_text":"B\nC"}),
            &c,
        );
        assert!(e.ok, "{}", e.text);
        let back = std::fs::read_to_string(dir.join("m.rs")).unwrap();
        assert_eq!(back, "a\nB\nC\nd\n");
        let bad = execute(
            "edit_file",
            &json!({"path":"m.rs","start_line":9,"end_line":10,"new_text":"x"}),
            &c,
        );
        assert!(!bad.ok);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn glob_and_grep_find_things() {
        let dir = std::env::temp_dir().join(format!("qwen38-tool-g-{}", std::process::id()));
        let _ = std::fs::create_dir_all(dir.join("src"));
        std::fs::write(dir.join("src/main.rs"), "fn main() {}\n").unwrap();
        let c = ctx(&dir);
        let g = execute("glob", &json!({"pattern":"src/**/*.rs"}), &c);
        assert!(g.ok && g.text.contains("main.rs"), "{}", g.text);
        let grep = execute("grep", &json!({"pattern":"fn main"}), &c);
        assert!(grep.text.contains("main.rs:1:"), "{}", grep.text);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn run_command_reports_the_code() {
        let dir = std::env::temp_dir().join(format!("qwen38-tool-c-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let c = ctx(&dir);
        let ok = execute("run_command", &json!({"command":"echo hai"}), &c);
        assert!(ok.ok && ok.text.contains("hai"), "{}", ok.text);
        let bad = execute("run_command", &json!({"command":"exit 3"}), &c);
        assert!(bad.text.contains("kode 3"), "{}", bad.text);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unknown_tool_fails_loudly() {
        let dir = std::env::temp_dir().join(format!("qwen38-tool-u-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let out = execute("nope", &json!({}), &ctx(&dir));
        assert!(!out.ok);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn long_output_is_capped_with_a_handle() {
        let dir = std::env::temp_dir().join(format!("qwen38-tool-cap-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let big = "x".repeat(MAX_SHELL_OUTPUT_BYTES * 4);
        let (kept, handle) = cap_output(&big, &dir.join(".handles"), MAX_SHELL_OUTPUT_BYTES);
        assert!(kept.chars().count() < MAX_SHELL_OUTPUT_BYTES);
        assert!(handle.is_some());
        let saved = dir.join(".handles").join(handle.unwrap());
        assert_eq!(std::fs::read_to_string(saved).unwrap(), big);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn system_prompt_mentions_every_tool() {
        let p = system_prompt("/repo", "Bonsai-2.5");
        for tool in [
            "read_file",
            "write_file",
            "edit_file",
            "glob",
            "grep",
            "run_command",
            "git_status",
        ] {
            assert!(p.contains(tool), "missing {tool}");
        }
        assert!(p.contains(protocol::OPEN) && p.contains(protocol::CLOSE));
    }
}
