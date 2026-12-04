# legacy1070qi38

![legacy1070qi38: Old Hardware, New Intelligence](branding/logo.svg)

*Old Hardware, New Intelligence.* Proyek Kiroween 2026 (tema **Resurrection**): model **27B** dijalankan di
**GTX 1070 Ti 8 GB** (GP104, Pascal 2017, SM 6.1, tanpa Tensor Core) + Ryzen 5 2400G + 16 GB DDR4,
melalui PCIe 3.0 x1 (~0,9 GB/s, terukur). Isinya tiga hal yang saling menumpuk: engine inference
`qwen38-engine` (C++/CUDA), server HTTP/SSE di atasnya, dan **`qwen38-client`** — CLI agen coding
terminal (TUI) yang membuat engine itu bisa dipakai seperti alat kerja sehari-hari.

[![License](https://img.shields.io/badge/license-Apache--2.0-F07A1E?labelColor=171717)](LICENSE) · [![klien](https://img.shields.io/github/v/release/mcpe500/legacy1070qi38?filter=client-v*&label=klien&color=F07A1E&labelColor=171717)](https://github.com/mcpe500/legacy1070qi38/releases/tag/client-v0.7.0)
· [webapp /admin & landing page: issue #91](https://github.com/mcpe500/legacy1070qi38/issues/91)

## Install

**Klien (satu berkas, tanpa runtime).** Unduh dari
[release `client-v0.7.0`](https://github.com/mcpe500/legacy1070qi38/releases/tag/client-v0.7.0)
dan cocokkan dengan `SHA256SUMS` yang ikut terbit:

| OS | Aset |
|---|---|
| Windows x64 | `qwen38-client-x86_64-pc-windows-msvc.exe` (5,53 MB) |
| Linux x64 (static musl) | `qwen38-client-x86_64-unknown-linux-musl` (6,42 MB) |
| macOS Apple Silicon | `qwen38-client-aarch64-apple-darwin` (4,84 MB) |
| macOS Intel | `qwen38-client-x86_64-apple-darwin` (5,59 MB) |

```bash
chmod +x qwen38-client-x86_64-unknown-linux-musl
mv qwen38-client-x86_64-unknown-linux-musl ~/.local/bin/qwen38-client
qwen38-client            # interaktif: tempel URL engine sekali → chat
```

**Install lewat git (butuh Rust 1.100+)** — build dari source, satu lingkungan:

```bash
git clone --depth 1 https://github.com/mcpe500/legacy1070qi38.git
cd legacy1070qi38
cargo install --path client/crates/cli --bin qwen38-client   # → ~/.cargo/bin/qwen38-client
```

Perintah ini sudah diuji: clone dangkal cukup (tidak perlu submodule engine), hasil biner sama dengan aset rilis.
Distribusi gaya `npm i -g` (paket npm yang mengunduh biner per platform) belum ada — dicatat sebagai opsi kalau
pemilik repo mau jalur itu; rilis biner + git adalah jalur yang hidup sekarang.

**Engine + model.** Butuh CUDA Toolkit 12.x (`sm_61`), driver NVIDIA, CMake ≥ 3.20, Ninja, g++ ≥ 11, Python 3.8+
(tabel versi acuan: [`qwen38-engine/README.md`](qwen38-engine/README.md#prasyarat)):

```bash
git clone --recurse-submodules --shallow-submodules https://github.com/mcpe500/legacy1070qi38.git
cd legacy1070qi38

cmake -S engine/llama.cpp -B engine/llama.cpp/build-iso3 \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build engine/llama.cpp/build-iso3 -j4

cd qwen38-engine
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_SRC="$PWD/../engine/llama.cpp" -DLLAMA_BUILD="$PWD/../engine/llama.cpp/build-iso3"
ninja -C build -j4                      # wajib ninja -j4
scripts/sass_gate.sh                    # harus PASS
scripts/get_models.sh                   # Bonsai 2.5 (5,99 GB) + sha256
```

## Yang ada sekarang

| Komponen | Status |
|---|---|
| `qwen38-engine` (server) | Stage 1–5 selesai: loader GGUF sendiri, kernel CUDA SM 6.1, KV `iso3`, MTP/rollback, sampler, server HTTP/SSE + WebUI ([#87 rilis tarball open](https://github.com/mcpe500/legacy1070qi38/issues/87)) |
| `qwen38-client` (CLI) | **v0.7.0 terbit**: interaktif by default (TUI + REPL `--plain`), agen coding (tools, izin, skills, MCP), `/resume`, lampiran (`@file`, `@folder`, `@*.rs`, `!cmd`); opsional `-p` sekali-jalan untuk skrip |
| WebUI | `GET /` mobile-first + `/admin` (issue #80, open) |
| Desktop app (Tauri 2) | issue #82, open |
| Landing page unduhan | issue #91, open |
| Auth engine (`--api-key`) | issue #78/#90, open — klien sudah siap `--api-key` |

## Memakai server

```bash
cd qwen38-engine
MODEL="$HOME/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf" scripts/serve.sh --gpu-layers auto --ctx 4096
# buka http://127.0.0.1:8080/
```

Server memproses satu permintaan pada satu waktu (`gen_mtx`). Endpoint: `GET /health`, `GET /v1/models`
(`meta.n_ctx`), `POST /v1/chat/completions` (OpenAI-compatible, SSE), `GET /v1/stats`, `POST /v1/state/save`
+ `POST /v1/state/load`, `DELETE /v1/cache/clear`. Telemetri, cache prefix, stop string, MTP adaptif, dan PLD:
[`qwen38-engine/README.md`](qwen38-engine/README.md). CLI proyek untuk pengukuran: `python3 tools/legacy.py budget estimate ...`
(daftar subcommand: [`tools/README.md`](tools/README.md)).

## Memakai CLI (qwen38-client)

Kirim sekali, lalu langsung ngobrol — profil tersimpan di lokasi standar OS
(`~/.config/qwen38-client/`, `%APPDATA%`, `~/Library/Application Support`):

```bash
qwen38-client doctor                     # gate kesiapan: exit 0 SIAP, 1 koneksi/config, 2 auth
qwen38-client chat                       # TUI (Esc batal tool, Ctrl+C stop jawaban)
qwen38-client chat --plain               # REPL teks, tetap streaming
qwen38-client -p "ringkas repo ini" --output json   # sekali jalan untuk skrip
```

- **Agen coding**: tool baca/tulis/edit/glob/grep/shell/git, mode izin `tanya` (default) / `auto` / `read-only`
  (`/permission ...`), perintah merusak selalu ditanya.
- **Konteks sampai 126.976 token**: status bar + `/context` memecah prompt sistem, riwayat, lampiran, cadangan jawaban; kompaksi
  dicatat; `/report` meringkas giliran, reuse KV, TTFT, tok/s.
- **Lampiran**: `@berkas`, `@folder`, pola glob `@*.rs` (maks 20), `!perintah` shell, custom slash `.agents/commands/*.md`,
  Tab melengkapi `@path`.
- **Skills**: `SKILL.md` dari `.agents/skills/`, `.claude/skills/`, `~/.config/qwen38-client/skills/` — hanya nama +
  deskripsi masuk konteks, isi dimuat tool `skill(name)`.
- **MCP**: `mcp.json` (stdio + HTTP) di folder kerja; server gagal tidak menjatuhkan CLI, terlihat di `/mcp` dan `doctor`.
- **Sesi**: `/resume` memuat transkrip terakhir + estimasi prefill ulang; keluar otomatis menyimpan.
- **Interaktif dulu**: `qwen38-client` (tanpa argumen) langsung masuk TUI — pola yang sama seperti opencode/claude-code.
  `-p "prompt"` hanya untuk sekali jalan (`opencode run` / `codex exec` punya pola sama); semuanya tetap satu binary.

Tampilan asli (capture dari client yang jalan): [`client/docs/tui/`](client/docs/tui/) — `tui-main.png`,
`tui-ask.png` (prompt izin `[y] terima [n] tolak [a] terima semua`), `tui-help.png`. Daftar perintah lengkap:
[`client/README.md`](client/README.md).

## Angka terukur

Semua angka diukur di mesin acuan (GTX 1070 Ti, driver 580.178.04, CUDA 12.6, Ryzen 5 2400G, 16 GB),
`temperature=0`, `seed=42`, satu proses GPU, batas 7373 MiB VRAM.

| Skenario | Hasil |
|---|---|
| Decode Bonsai 2.5 `PTQ1_0`, 4K, tanpa MTP / MTP 2 draft | 30,09 / 55,79 tok/s (MTP lossless) |
| Decode request 102,021 token | 19,39 tok/s, token identik 256/256 dengan referensi |
| Decode di kedalaman 32K / 102K | 24,62 / 18,76 tok/s |
| Prefill 102K | 55,4 tok/s (belum diukur ulang) |
| Klien: prefill token baru di konteks 6K → 26K | 108 → 71 tok/s (menurun seiring konteks) |
| Klien: decode di konteks 26K | 22,1 tok/s |
| Klien: reuse KV per turn | token baru = berkas baru saja; tanpa prefill ulang penuh di sesi normal |
| Klien: overhead render/parsing | < 1% dari waktu per turn |
| Klien: TTFT turn ~1K token di konteks 26K | 19,8 s — **target ≤15 s belum tercapai** |
| Klien: ukuran binary per target | 4,84–6,42 MB (≤ 15 MB) |

Bukti: [`qwen38-engine/bench/max_tps/RESULTS.md`](qwen38-engine/bench/max_tps/RESULTS.md),
log mentah di release [`evidence-2026-11-30`](https://github.com/mcpe500/legacy1070qi38/releases/tag/evidence-2026-11-30),
transkrip pengukuran klien dan buku besar kriteria: [issue #81](https://github.com/mcpe500/legacy1070qi38/issues/81).
Angka yang belum terbukti ditulis apa adanya di halaman itu; tidak ada angka rekaan di README ini.

## Visi fleet

Target skala yang sedang dikejar: **100 milyar token** (10^11 token keluaran) dan **1000 auto-continue**
(1000 putaran lanjutan otomatis tanpa manusia, konteks ~60K token). Status: visi, bukan komitmen.

Aritmetika dari laju terukur di mesin acuan (sumber: `qwen38-engine/bench/max_tps/RESULTS.md`):

| Skenario | Hasil hitung |
|---|---|
| 10^11 token @ 30,35 tok/s (tanpa MTP, konteks 4K) | **104,4 GPU-years** |
| 10^11 token @ 57,28 tok/s (MTP 2 draft, model + head `b25_head_blk64.gguf`) | **55,4 GPU-years** |
| 10^11 token @ 18,76 tok/s (konteks 102K) | **168,9 GPU-years** |
| 1000 auto-continue @ konteks 60K, prefill ulang tiap putaran | **7,7–12,5 hari** |
| 1000 auto-continue @ konteks 60K, dengan reuse KV (#100), 1000 token keluaran per putaran | **11–15 jam** |
| 1000 auto-continue @ konteks 60K, dengan reuse KV (#100), 5000 token keluaran per putaran | **2,3–3,0 hari** |

Jadi 100 milyar token butuh **55–169 GPU** berjalan penuh waktu; di satu GTX 1070 Ti butuh 104 tahun
kontinu. 1000 auto-continue masuk hitungan jam–hari **setelah** fitur auto-continue ada — bagian itu
belum dibangun. Prasyarat yang sudah selesai: reuse KV setelah balasan terpotong (#100), resume lewat
state engine (#101), akses jaringan dengan API key (#89). Rincian, asumsi, dan langkah yang belum:
[`spec/specs/SPEC-000-project-charter.md`](spec/specs/SPEC-000-project-charter.md), bagian "Visi Fleet".

## Peta repo

```text
client/               qwen38-client: crates/core (protokol+angka) + crates/cli (REPL, TUI, tools, skills, MCP)
client/docs/tui/      screenshot TUI asli (png + txt)
qwen38-engine/        engine khusus: CUDA/CPU, loader, sampler, server, WebUI, tests, bench
qwen38-engine/scripts/  serve.sh, get_models.sh, sass_gate.sh
qwen38-engine/bench/   max_tps (RESULTS.md), repro/, looped_bonsai25/, e45..e47
engine/llama.cpp     fork llama.cpp (submodule, iso3)
spec/                 SPEC-RFC, CLAIMS.md (C-nn), aturan agen, handoff log
branding/             logo, favicon, theme.css; generator src/make_brand.py
tools/legacy.py       CLI satu file: budget, hardware, GGUF, benchmark, kualitas
tools/agent/          pemantau GitHub untuk komentar /kiro
```

## Cara berkontribusi

- Satu tugas, satu PR. Deskripsi PR memuat bukti tes dan daftar "yang belum"; aturan lengkap:
  [`spec/AGENTS/MASTER.md`](spec/AGENTS/MASTER.md).
- Klaim faktual baru wajib punya baris di [`spec/research/CLAIMS.md`](spec/research/CLAIMS.md).
- `main` dilindungi; merge hanya oleh pemilik repo. Semua shell repo memakai RTK; build engine `ninja -j4`.

## Tim

Dibangun bersama untuk Kiroween 2026 (kategori Resurrection): [@mcpe500](https://github.com/mcpe500) (submitter Devpost), [Nico (@nicostap)](https://github.com/nicostap), dan [Ibrahim (@ibrahimmuh26)](https://github.com/ibrahimmuh26). Proyek ini kerja tiga orang; kontribusi masing-masing tercatat di riwayat commit dan `spec/AGENTS/KIRO-USAGE.md`.

## Lisensi

Apache 2.0. Submodule dan dependensi mengikuti lisensinya masing-masing (llama.cpp MIT, ratatui MIT).

## About

Eksperimen Kiroween 2026: menjalankan model 27B di kartu Pascal 8 GB dengan PCIe x1 — engine inference
sendiri, server, dan CLI agen coding. Topik: `cuda`, `llm-inference`, `gguf`, `quantization`, `rust`,
`terminal-ui`, `coding-agent`, `kiroween`.