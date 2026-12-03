//! Permission policy: which tool may run without asking.
//!
//! Modes: ask (default), auto, read-only. Destructive shell commands are always asked
//! for, even in auto. Writes and edits cannot leave the working directory.

use std::path::{Path, PathBuf};

use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Read tools run; writes and commands ask first.
    Ask,
    /// Writes and edits run; destructive commands still ask.
    Auto,
    /// Only read tools run.
    ReadOnly,
}

impl Mode {
    pub fn label(self) -> &'static str {
        match self {
            Mode::Ask => "tanya dulu",
            Mode::Auto => "auto",
            Mode::ReadOnly => "baca-saja",
        }
    }
}

#[derive(Debug, Clone)]
pub enum Decision {
    Allow,
    Deny(String),
}

const READ_TOOLS: &[&str] = &[
    "read_file",
    "glob",
    "grep",
    "git_status",
    "git_diff",
    "skill",
];
const WRITE_TOOLS: &[&str] = &["write_file", "edit_file", "run_command"];

pub fn is_read_tool(name: &str) -> bool {
    READ_TOOLS.contains(&name)
}

pub fn is_write_tool(name: &str) -> bool {
    WRITE_TOOLS.contains(&name)
}

/// Commands that can destroy work. Always asked for, in every mode.
const DESTRUCTIVE: &[&str] = &[
    "rm -rf",
    "rm -r",
    "rmdir",
    "del /",
    "format ",
    "mkfs",
    "dd if=",
    "shutdown",
    "reboot",
    "> /dev/",
    "git push --force",
    "git push -f",
    "git reset --hard",
    "git clean",
    "sudo ",
    "chmod -r",
    "chown -r",
    "kill -9",
    ":(){",
    "curl|sh",
    "wget|sh",
];

/// The destructive pattern this command matches, if any.
pub fn destructive_pattern(command: &str) -> Option<&'static str> {
    let lowered = command.to_lowercase();
    DESTRUCTIVE.iter().copied().find(|p| lowered.contains(p))
}

/// True when `path` resolves outside `workdir` (using lexical normalization; the file
/// need not exist).
pub fn path_escapes_workdir(path: &Path, workdir: &Path) -> bool {
    let mut base = workdir.to_path_buf();
    if let Ok(canonical) = workdir.canonicalize() {
        base = canonical;
    }
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        base.join(path)
    };
    let mut normalized = PathBuf::new();
    for part in joined.components() {
        match part {
            std::path::Component::ParentDir => {
                if !normalized.pop() {
                    return true;
                }
            }
            std::path::Component::CurDir => {}
            other => normalized.push(other),
        }
    }
    !normalized.starts_with(&base)
}

/// Decide whether one call may run without asking.
pub fn decide(mode: Mode, name: &str, arguments: &Value, workdir: &Path) -> Decision {
    // MCP tools are unknown by nature: the client cannot know what they touch, so
    // they ask in ask mode, run in auto mode, and never run in read-only.
    if name.starts_with("mcp_") {
        if mode == Mode::ReadOnly {
            return Decision::Deny(format!(
                "mode baca-saja menolak tool MCP {name}. Setujuannya: ganti mode dengan \
                 /permission tanya dulu atau auto, lalu ulangi."
            ));
        }
        if mode == Mode::Ask {
            return Decision::Deny("__ASK__".to_string());
        }
        return Decision::Allow;
    }
    if !is_read_tool(name) && !is_write_tool(name) {
        return Decision::Deny(format!(
            "tool {name} tidak ada di daftar. Setujuannya: pakai salah satu dari \
             read_file, glob, grep, write_file, edit_file, run_command, git_status, git_diff, \
             skill, atau tool mcp_<server>_<tool> dari mcp.json."
        ));
    }
    if is_read_tool(name) {
        return Decision::Allow;
    }
    if mode == Mode::ReadOnly {
        return Decision::Deny(format!(
            "mode baca-saja menolak {name}. Setujuannya: ganti mode dengan \
             /permission auto atau tanya dulu, lalu ulangi."
        ));
    }
    if name == "run_command" {
        let command = arguments
            .get("command")
            .and_then(Value::as_str)
            .unwrap_or("");
        if command.trim().is_empty() {
            return Decision::Deny("run_command needs a command.".to_string());
        }
        if let Some(pattern) = destructive_pattern(command) {
            return Decision::Deny(format!(
                "This command can be destructive (matches \"{pattern}\"). Next step: run it \
                 yourself in the terminal if that is intended, then send the result back \
                 to the session."
            ));
        }
        if mode == Mode::Ask {
            return Decision::Deny("__ASK__".to_string());
        }
        return Decision::Allow;
    }
    // write_file and edit_file: never outside the working directory
    let path = arguments.get("path").and_then(Value::as_str).unwrap_or("");
    if path.is_empty() {
        return Decision::Deny(format!("{name} butuh path."));
    }
    if path_escapes_workdir(Path::new(path), workdir) {
        return Decision::Deny(format!(
            "{name} menolak path di luar folder kerja: {path}. Setujuannya: pakai path \
             relatif di dalam folder ini."
        ));
    }
    if mode == Mode::Ask {
        return Decision::Deny("__ASK__".to_string());
    }
    Decision::Allow
}

impl Decision {
    #[cfg(test)]
    pub(crate) fn denied(&self) -> bool {
        matches!(self, Decision::Deny(_))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn read_tools_are_allowed_in_every_mode() {
        let wd = Path::new("/tmp");
        for mode in [Mode::Ask, Mode::Auto, Mode::ReadOnly] {
            assert!(!decide(mode, "read_file", &json!({"path":"a"}), wd).denied());
        }
    }

    #[test]
    fn writes_ask_in_ask_mode_and_run_in_auto() {
        let wd = Path::new("/tmp");
        let args = json!({"path":"a.rs","content":"x"});
        assert!(decide(Mode::Ask, "write_file", &args, wd).denied());
        assert!(!decide(Mode::Auto, "write_file", &args, wd).denied());
    }

    #[test]
    fn read_only_denies_writes_with_a_next_step() {
        let wd = Path::new("/tmp");
        match decide(
            Mode::ReadOnly,
            "write_file",
            &json!({"path":"a","content":"x"}),
            wd,
        ) {
            Decision::Deny(msg) => assert!(msg.contains("/permission"), "{msg}"),
            Decision::Allow => panic!("read-only must deny"),
        }
    }

    #[test]
    fn escaping_the_workdir_is_denied_even_in_auto() {
        let wd = std::env::temp_dir();
        let args = json!({"path":"../../etc/passwd","content":"x"});
        assert!(decide(Mode::Auto, "write_file", &args, &wd).denied());
    }

    #[test]
    fn destructive_commands_are_named_even_in_auto_mode() {
        let wd = Path::new("/tmp");
        let args = json!({"command":"rm -rf target"});
        match decide(Mode::Auto, "run_command", &args, wd) {
            Decision::Deny(msg) => assert!(msg.contains("rm -rf"), "{msg}"),
            Decision::Allow => panic!("auto must still ask for rm -rf"),
        }
    }

    #[test]
    fn ordinary_command_asks_only_in_ask_mode() {
        let wd = Path::new("/tmp");
        let args = json!({"command":"cargo test"});
        assert!(decide(Mode::Ask, "run_command", &args, wd).denied());
        assert!(!decide(Mode::Auto, "run_command", &args, wd).denied());
    }

    #[test]
    fn mcp_tools_ask_then_run_and_never_run_in_read_only() {
        let wd = Path::new("/tmp");
        let args = json!({"path": "a"});
        assert!(decide(Mode::Ask, "mcp_fs_read_file", &args, wd).denied());
        assert!(!decide(Mode::Auto, "mcp_fs_read_file", &args, wd).denied());
        match decide(Mode::ReadOnly, "mcp_fs_read_file", &args, wd) {
            Decision::Deny(msg) => assert!(msg.contains("/permission"), "{msg}"),
            Decision::Allow => panic!("read-only must deny MCP tools"),
        }
    }

    #[test]
    fn unknown_tool_is_denied_with_the_list() {
        let wd = Path::new("/tmp");
        match decide(Mode::Auto, "delete_everything", &json!({}), wd) {
            Decision::Deny(msg) => {
                assert!(msg.contains("read_file"), "{msg}");
                assert!(msg.contains("mcp_"), "{msg}");
            }
            Decision::Allow => panic!("unknown tool must not run"),
        }
    }
}
