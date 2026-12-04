# qwen38-client

Terminal client for `qwen38-engine` (Bonsai 2.5 27B on a GTX 1070 Ti). One binary, no
runtime, no config file to edit.

## EASY TO SETUP

1. Start the engine (release tarball: `./start.sh`; from source: `scripts/serve.sh`).
2. Download one file from
   [`releases/latest/download`](https://github.com/mcpe500/legacy1070qi38/releases/latest):

   | OS | Asset |
   |---|---|
   | Windows x86_64 | `qwen38-client-x86_64-pc-windows-msvc.exe` |
   | Linux x86_64 (static) | `qwen38-client-x86_64-unknown-linux-musl` |
   | macOS Apple Silicon | `qwen38-client-aarch64-apple-darwin` |
   | macOS Intel | `qwen38-client-x86_64-apple-darwin` |

   Verify against `SHA256SUMS` in the release.

3. `qwen38-client` — paste the server URL when asked, then chat.

The binaries are not signed: Windows SmartScreen and macOS Gatekeeper will warn the
first time. Choose "Run anyway" / the matching Open With. There is no installer.

## Commands

| Command | What it does |
|---|---|
| `qwen38-client` | chat session; if no server is saved yet, asks for the URL once and stores it |
| `qwen38-client -p "question" [--output json]` | one prompt, one answer, exit; exit 0 success, 1 connection/config, 2 auth; `--output json` adds the answer + usage + tool count + attachment list |
| `qwen38-client chat [--temp T] [--max-tokens N] [--no-reuse]` | streaming REPL; Ctrl+C cancels the generation, the session stays open |
| `qwen38-client set-server URL [--api-key K]` | tests the connection, then saves the profile |
| `qwen38-client stats [--watch]` | table from `/v1/stats`; `--watch` refreshes every 2 seconds, Ctrl+C stops |
| `qwen38-client doctor [URL] [--api-key K]` | checks URL, server, key, model, context; exit 0 READY, 1 connection/config, 2 auth |

Slash commands in the REPL and TUI:

| Slash | What it does |
|---|---|
| `/quit`, `/exit` | exit, print the session report |
| `/clear` | drop the turn history |
| `/permission ask` / `/permission auto` / `/permission read-only` | tool permission mode |
| `/compact` | compact the context now (75% → 35% of `n_ctx`) |
| `/report` | session report: turns, tokens, KV reuse, tools, compaction, seconds |
| `/help` | list commands, including custom commands from this folder |
| `/context` | token usage breakdown: system prompt, history, session attachments, reply reserve, remaining |
| `/init` | create `AGENTS.md` in the working folder if it does not exist |
| `/server http://ip:port` | change server without leaving the session |
| `/resume` | load the last saved session on exit; report the estimated prefill cost |
| `/state save` | `POST /v1/state/save` on the engine (needs `--state-save`) |
| `/skills` | list registered skills (name + description) |
| `/mcp` | status of the MCP servers and the `mcp_<server>_<tool>` tool list |

Skills are read from `.agents/skills/<name>/SKILL.md` and `.claude/skills/` in the project
folder, then `~/.config/qwen38-client/skills/` (OS equivalent). Only the name and description
enter the context; the skill body is read when the `skill(name)` tool is called.

MCP servers come from `mcp.json` (`mcpServers` format, stdio or HTTP) in the project folder
and in the user configuration folder:

```json
{"mcpServers": {"file": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "."]},
                "web": {"url": "https://example.test/mcp", "headers": {"Authorization": "Bearer x"}}},
 "limits": {"toolSchemaTokens": 1000}}
```

Servers load once when the session starts: the short tool list enters the system prompt, and a
server that fails to start does not take the CLI down (the reason shows in `doctor` and `/mcp`).
The token budget for the tool list is set through `limits.toolSchemaTokens`.

In the REPL: prefill prints as `prefill done/total token (s)`, the live tok/s number is amber at
the end of the answer line, then one summary line per turn (measured tok/s, new prefill tokens,
TTFT, KV reuse percent, finish reason).

Profiles are stored in the standard OS location: `~/.config/qwen38-client/` (Linux),
`%APPDATA%\qwen38-client\` (Windows), `~/Library/Application Support/qwen38-client/` (macOS).
Mode 0600, no daemon.

Colors follow `branding/BRAND.md`: silkscreen text, gold for primary actions, amber only for
live numbers, red only for errors. `--plain` or `NO_COLOR` disables color.

## Build

```bash
cargo build --release --manifest-path client/Cargo.toml          # host
cargo build --release --target x86_64-unknown-linux-musl --manifest-path client/Cargo.toml
cargo test --manifest-path client/Cargo.toml --workspace
cargo clippy --manifest-path client/Cargo.toml --workspace --all-targets -- -D warnings
```

The toolchain is pinned in `client/rust-toolchain.toml`. Release profile: `lto=fat`,
`codegen-units=1`, `panic=abort`, `strip`. No UPX.

## Phase status

- F0: scaffold, CI on 4 targets, `doctor` — PR #92.
- F1: chat streaming, profiles, REPL, `stats --watch`, token estimation + usage calibration.
- F2a: full TUI (transcript, cancel-safe streaming, status bar) — PR #94.
- F2b: agentic coding tools (text protocol, permission policy, 8 tools, output limits + handle)
  — PR #95.
- F3: context budget, compaction 75% → 35%, session report, `/state save` — PR #96.
- F4: `SKILL.md` skills (progressive disclosure, project + user folders), `AGENTS.md`
  as project memory, stdio + HTTP MCP client from `mcp.json`.
- F5–F6: UX polish (markdown rendering, @file, !cmd), the non-interactive `-p` mode.

See issue #81 for the full criteria list.
