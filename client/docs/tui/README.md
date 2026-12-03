what you see when you run `qwen38-client chat` — real captures against a scripted engine (numbers in the mock rows are the mock's, not the engine's):

**Main screen** (`client/docs/tui/tui-main.png`): header line (client · server · model · permission mode), the streamed answer, the per-turn stats line (`tok/s · prefill N token baru · TTFT · kv dipakai ulang · selesai`), tool rows with status (`[ok 5.0s]`), `/context` breakdown including the attachment line, the status bar (context %, kv reuse, `siap`, mode, cancel hints), and the input line with a typed `@f` token before Tab completion.

**Approval prompt** (`client/docs/tui/tui-ask.png`): a tool call that needs permission shows `izin <tool> <args>?` with `[y] terima  [n] tolak  [a] terima semua sesi ini`. Esc cancels a running tool instead.

**`/help`** (`client/docs/tui/tui-help.png`): every slash command, `!perintah` shell escapes, `@berkas` attachments, and custom project commands (here `/ping` from `.agents/commands/ping.md`).

Plain terminal alternative: `qwen38-client chat --plain` prints the same transcript as text (streaming, tok/s line, notes) without the full-screen UI. One prompt without a session: `qwen38-client -p "..."` or `--output json` for scripts.
