# TUI captures

What you see when you run `qwen38-client chat` — real captures against the live engine
(model `qwen3.8-27b`, context 4096, 4 Dec 2026):

**Main screen** (`client/docs/tui/tui-main.png`): header line (client · server · model · permission mode), the streamed answer including the `<think>` block, the per-turn stats line (`tok/s · prefilled N new tokens · TTFT · KV reuse · finish`), the summarizer note, the status bar (context %, reply reserve, kv reuse, `ready`, mode, cancel hints), and the `message` input line.

**`/help`** (`client/docs/tui/tui-help.png`): every slash command, `!command` shell escapes, `@file` attachments, and custom project commands.

Plain terminal alternative: `qwen38-client chat --plain` prints the same transcript as text (streaming, tok/s line, notes) without the full-screen UI. One prompt without a session: `qwen38-client -p "..."` or `--output json` for scripts.
