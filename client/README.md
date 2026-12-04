# qwen38-client

Terminal client for `qwen38-engine` (Bonsai 2.5 27B on a GTX 1070 Ti). One binary, no
runtime, no config file to edit.

## EASY TO SETUP

1. Start the engine (tarball rilis: `./start.sh`; dari source: `scripts/serve.sh`).
2. Unduh satu file dari
   [`releases/latest/download`](https://github.com/mcpe500/legacy1070qi38/releases/latest):

   | OS | Asset |
   |---|---|
   | Windows x86_64 | `qwen38-client-x86_64-pc-windows-msvc.exe` |
   | Linux x86_64 (static) | `qwen38-client-x86_64-unknown-linux-musl` |
   | macOS Apple Silicon | `qwen38-client-aarch64-apple-darwin` |
   | macOS Intel | `qwen38-client-x86_64-apple-darwin` |

   Cek dengan `SHA256SUMS` di rilis.

3. `qwen38-client` — tempel URL server saat diminta, lalu chat.

Binary belum ditandatangan: Windows SmartScreen dan macOS Gatekeeper akan memperingatkan
pada kali pertama. Pilih "Run anyway" / Open With yang sesuai. Tidak ada installer.

## Perintah

| Perintah | Fungsi |
|---|---|
| `qwen38-client` | sesi chat; kalau belum ada server, minta URL sekali lalu simpan |
| `qwen38-client -p "pertanyaan" [--output json]` | satu prompt, satu jawaban, keluar; exit 0 sukses, 1 koneksi/config, 2 auth; `--output json` beri jawaban + usage + hitungan tool + daftar lampiran |
| `qwen38-client chat [--temp T] [--max-tokens N] [--no-reuse]` | REPL streaming; Ctrl+C batalkan generasi, sesi jalan terus |
| `qwen38-client set-server URL [--api-key K] [--admin-key A]` | tes koneksi lalu simpan profil; admin key untuk endpoint state (issue #89); URL `http://` ke mesin lain memunculkan peringatan |
| `qwen38-client stats [--watch]` | tabel `/v1/stats`; `--watch` segarkan tiap 2 detik, Ctrl+C berhenti |
| `qwen38-client doctor [URL] [--api-key K]` | cek URL, server, key, model, konteks; exit 0 SIAP, 1 koneksi/config, 2 auth |

Slash di REPL dan TUI:

| Slash | Fungsi |
|---|---|
| `/quit`, `/exit` | keluar, cetak laporan sesi |
| `/clear` | buang riwayat giliran |
| `/permission ask` / `/permission auto` / `/permission read-only` | mode izin tool |
| `/compact` | pangkas konteks sekarang (75% → 35% dari `n_ctx`) |
| `/report` | laporan sesi: giliran, token, reuse KV, tool, kompaksi, detik |
| `/help` | daftar perintah, termasuk perintah kustom folder ini |
| `/context` | rincian pemakaian token: prompt sistem, riwayat, lampiran sesi, cadangan jawaban, sisa |
| `/init` | buat `AGENTS.md` di folder kerja kalau belum ada |
| `/server http://ip:port` | ganti server tanpa keluar sesi |
| `/resume` | muat sesi terakhir yang tersimpan saat keluar; lapor estimasi prefill ulang |
| `/state save` | `POST /v1/state/save` di engine (butuh `--state-save`) |
| `/skills` | daftar skill yang terdaftar (nama + keterangan) |
| `/mcp` | status server MCP dan daftar tool `mcp_<server>_<tool>` |

Skills dibaca dari `.agents/skills/<nama>/SKILL.md` dan `.claude/skills/` di folder
proyek, lalu `~/.config/qwen38-client/skills/` (padanan per OS). Hanya nama + keterangan
yang masuk konteks; isi skill dibaca saat tool `skill(name)` dipanggil.

Server MCP dari `mcp.json` (format `mcpServers`, stdio atau HTTP) di folder proyek dan
di folder konfigurasi pengguna:

```json
{"mcpServers": {"file": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "."]},
                "web": {"url": "https://contoh.test/mcp", "headers": {"Authorization": "Bearer x"}}},
 "limits": {"toolSchemaTokens": 1000}}
```

Server dimuat sekali saat sesi mulai: daftar tool pendek masuk system prompt, server
yang gagal start tidak menjatuhkan CLI (penyebabnya ada di `doctor` dan `/mcp`). Batas
token untuk daftar tool diatur lewat `limits.toolSchemaTokens`.

Di REPL: prefill tampil sebagai `prefill done/total token (s)`, angka tok/s live berwarna
amber di ujung barisan jawaban, lalu satu baris ringkasan per turn (tok/s terukur,
token prefill baru, TTFT, persen KV dipakai ulang, alasan berhenti).

Profil disimpan di lokasi standar OS: `~/.config/qwen38-client/` (Linux),
`%APPDATA%\qwen38-client\` (Windows), `~/Library/Application Support/qwen38-client/` (macOS).
Mode 0600, tanpa daemon.

Warna mengikuti `branding/BRAND.md`: teks silkscreen, gold untuk aksi utama, amber hanya
angka live, merah hanya untuk error. `--plain` atau `NO_COLOR` mematikan warna.

## Build

```bash
cargo build --release --manifest-path client/Cargo.toml          # host
cargo build --release --target x86_64-unknown-linux-musl --manifest-path client/Cargo.toml
cargo test --manifest-path client/Cargo.toml --workspace
cargo clippy --manifest-path client/Cargo.toml --workspace --all-targets -- -D warnings
```

Toolchain di-pin di `client/rust-toolchain.toml`. Profil release: `lto=fat`,
`codegen-units=1`, `panic=abort`, `strip`. Tanpa UPX.

## Status fase

- F0: scaffold, CI 4 target, `doctor` — PR #92.
- F1: chat streaming, profil, REPL, `stats --watch`, estimasi token + kalibrasi usage.
- F2a: TUI penuh (transkrip, streaming cancel-safe, status bar) — PR #94.
- F2b: alat coding agen (protokol teks, kebijakan izin, 8 tool, batas keluaran + handle)
  — PR #95.
- F3: anggaran konteks, kompaksi 75% → 35%, laporan sesi, `/state save` — PR #96.
- F4: skills `SKILL.md` (progressive disclosure, folder proyek + pengguna), `AGENTS.md`
  sebagai memori proyek, client MCP stdio + HTTP dari `mcp.json`.
- F5–F6: rasa pakai (render markdown, @file, !cmd), mode non-interaktif `-p`.

Lihat issue #81 untuk daftar kriteria lengkap.