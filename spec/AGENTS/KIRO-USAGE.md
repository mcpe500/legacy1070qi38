# Penggunaan Kiro dalam Proyek legacy1070qi38

Dokumen ini mencatat apa yang **benar-benar dilakukan Kiro** dalam proyek ini, untuk
menjawab syarat submission: *"Name each product you used and what it does in your project
(Kiro tools, custom agents, hooks, specs, steering, MCP, PBT, powers)."*

> Prinsip dokumen ini: hanya mencatat fitur yang benar-benar dipakai. Fitur yang belum
> dipakai ditandai jelas pada bagian "Belum Digunakan". Update dokumen ini setiap kali
> ada fitur Kiro baru yang dipakai.

---

## Ringkasan

| Fitur Kiro | Dipakai? | Peran di proyek |
|---|---|---|
| Kiro CLI (`kiro-cli chat`) | ✅ Ya | Antarmuka utama seluruh sesi kerja |
| Knowledge base (`knowledge` tool) | ✅ Ya | Folder `spec/` diindeks (38 berkas, BM25) lalu dicari dengan pertanyaan bahasa Indonesia; lihat bagian 10 |
| Planning agent (plan → handoff ke execution) | ✅ Ya | Requirements gathering + rencana implementasi sebelum menulis file |
| Sub-agent `context-gatherer` | ✅ Ya | Riset teknis hardware/model, dan menulis file spec secara paralel |
| Built-in tools (read/list/search file) | ✅ Ya | Membaca dan memverifikasi isi workspace |
| Live steering | ✅ Ya | User menyisipkan instruksi saat sub-agent sedang berjalan |
| Web search dan web fetch | ✅ Ya | Memverifikasi model dan arsitektur; menangkap kesalahan asumsi awal |
| Headless mode (`--no-interactive`) | ✅ Ya | Menjalankan Kiro dari skrip pemantau GitHub tanpa sesi interaktif |
| Custom agent + permissions (`~/.kiro/agents/legacy-bot*.json`) | ✅ Ya | Profil agent bot dengan aturan izin per path dan tool; diuji menolak akses terlarang |
| Spec-driven development (requirements → design → tasks) | ✅ Ya (struktur) | Format `SPEC-NNN-*/` mengikuti pola requirements/design/tasks |
| Hooks | ✅ Ya | `.kiro/hooks/spec-validate-on-save.json` (`PostFileSave`, pola `spec/.*\.md$`) menjalankan `legacy.py spec validate`; dibuat lewat tool `createHook` |
| Steering files (`.kiro/steering/`) | ❌ Belum | — |
| Skills (`.kiro/skills/`) | ❌ Belum | — |
| MCP servers | ✅ Ya | Sequential Thinking MCP (`@modelcontextprotocol/server-sequential-thinking` 2.1.1) dipakai agent GitHub `/kiro` untuk menguraikan maksud permintaan sebelum bertindak |
| Workflow `/goal` (wf-coder, repeat + max iterations) | ✅ Ya | Mengeksekusi issue #31 dan directive AFK 8 jam secara berulang; dipakai untuk fase berat, lalu diabaikan setelah berulang kali "waiting input" (lihat Riwayat Sesi, fase 3–4) |
| Autonomous mode | ✅ Ya | Maraton AFK 8–10 jam tanpa bertanya; keterbatasan terukur: sandbox-nya tanpa akses GPU sehingga `ncu`/`nvprof` gagal — profiling manual oleh user, hasilnya dianalisa Kiro |
| Property-based testing (PBT) | ⚠️ Sebagian | `BudgetProperties` di `tools/test_legacy.py`: properti diuji pada 300 kasus acak (seed tetap), **tanpa library PBT** seperti Hypothesis |
| Powers | ❌ Belum | — |

---

## Detail Penggunaan

### 1. Kiro CLI (`kiro-cli chat`)
Seluruh sesi bootstrap proyek dijalankan lewat `kiro-cli chat` di terminal Linux.
Workspace: `$HOME/kiroween-2026/legacy1070qi38`.

### 2. Planning agent
Sesi dimulai dalam mode perencanaan (read-only): Kiro menanyakan klarifikasi
terstruktur (maks. 3 pertanyaan per giliran), merangkum requirement, lalu menyusun
rencana bertahap (Task 1–8). Setelah user menyetujui, rencana diserahkan ke mode
eksekusi untuk menulis file.

Keputusan yang lahir dari tahap ini (dijawab user):
- Format spec: hybrid (feature spec + RFC)
- AGENTS: hirarkis (`MASTER.md` + `roles/` + `phases/`)
- Handoff: session-based + continuous log
- Penamaan: `SPEC-NNN-nama`
- Kedalaman: dianalisis dulu, karena angka performa belum terukur

### 3. Sub-agent `context-gatherer`
Dipanggil lewat tool `invoke_sub_agent`. Dipakai untuk dua hal:
- **Riset**: analisis kelayakan awal (dengan asumsi model yang kemudian terbukti salah) pada GTX 1070 Ti (Pascal SM 6.1) + 16GB RAM —
  memory footprint, kuantisasi, estimasi TPS, bottleneck. Hasilnya menjadi dasar
  `RFC-001-quantization-strategy.md` dan tabel memory budget di `MASTER.md`.
- **Penulisan file**: membuat file di `spec/` secara paralel (roles, phases, specs, handoff).

Catatan kejujuran: sub-agent ini adalah agent bawaan Kiro, bukan custom agent yang
didefinisikan sendiri oleh proyek ini. Hasil risetnya berbasis pengetahuan model;
angka Qwen3 adalah **asumsi** yang belum diverifikasi (lihat Open Questions di `MASTER.md`).

### 4. Built-in tools
`read_file`, `list_directory`, `file_search`, `grep_search` — dipakai untuk membaca
LICENSE, memeriksa struktur workspace, dan memverifikasi file yang dibuat sub-agent.

### 5. Live steering
Saat sub-agent sedang menulis file, user mengirim pesan tambahan (ID
`steer-be120d5b-77b5-46fb-8eaf-9ae9a2d3a6cc`) agar penggunaan Kiro didokumentasikan.
Pesan itu diterima tanpa menghentikan sesi dan menghasilkan dokumen ini.

### 6. Spec-driven development
Struktur `spec/specs/SPEC-NNN-*/{requirements,design,tasks}.md` mengikuti pola spec
Kiro. Tambahan khas proyek ini (bukan bawaan Kiro): RFC untuk keputusan arsitektur,
`spec/AGENTS/` untuk instruksi agent, dan `spec/handoff/` untuk transisi antar sesi.

---

### 7. Web search dan web fetch
Dipakai setelah bootstrap untuk memeriksa nama model "Qwen 3.8 27B" yang disebut user. Hasilnya menunjukkan
bahwa riset awal sub-agent (berbasis pengetahuan model, tanpa sumber) memakai arsitektur yang salah:
bukan transformer biasa 52 layer, melainkan hibrida 64 layer (16 full attention + 48 Gated DeltaNet).
Dokumen `MASTER.md`, `RFC-001`, `SPEC-000`, `SPEC-002`, `SPEC-004`, `SPEC-005` dikoreksi dengan sumber model card.
Riwayat koreksi ada di `spec/handoff/HANDOFF-LOG.md`.

Pelajaran: klaim faktual wajib bersumber. Pencarian kedua (2026-11-13) mengambil kartu resmi `Qwen/Qwen3.8-27B`,
diskusi dan issue llama.cpp, serta dokumentasi vLLM; hasilnya ada di `spec/research/CLAIMS.md` (49 klaim, tiap baris punya jenis sumber).
Hasil penting: "Qwen3.8-9B" ternyata distilasi komunitas, dan fork kita tidak punya MTP.

### 8. Headless mode dan custom agent (agen GitHub `/kiro`)
`tools/agent/kiro_gh_agent.py` memantau issue GitHub. Perintah `/kiro` dari tiga ID yang diizinkan menjalankan
`kiro-cli chat --v3 --no-interactive --agent legacy-bot-noshell` memakai login Kiro yang ada.

- **Custom agent:** dua profil (`legacy-bot`, `legacy-bot-noshell`) ditulis oleh `install-agent` ke `~/.kiro/agents/`.
  Memuat daftar tool (`read`, `write`, `web`, dan `shell` hanya di profil bersandbox) dan `permissions.rules`.
- **Permissions:** `deny` untuk menulis ke `tools/agent`, `.github`, `.kiro`, `.git`; `deny` untuk membaca `~/.ssh`,
  `~/.config/gh`, folder status; tulis hanya di worktree.
- **Bukti uji nyata** (RFC-003): pembacaan token `gh` ditolak, perubahan `tools/agent/config.json` ditolak,
  penulisan ke `/tmp` tidak terjadi, perintah dari ID yang sah menghasilkan balasan dan PR.
- Kode dan aturan ditulis dengan bantuan Kiro (sesi ini). Uji coba memakai issue #13 sampai #15 dan PR #16, #17 (sudah ditutup).

### 9. MCP: Sequential Thinking untuk agent `/kiro`
Server MCP resmi `@modelcontextprotocol/server-sequential-thinking` (versi dikunci 2.1.1) dipasang lewat
`tools/agent/install-sequential-thinking.sh` dan didaftarkan di profil agent bot (`mcpServers`), bukan di
konfigurasi global. Agent diwajibkan memakainya sebelum bertindak, lalu menulis bagian "Pemahaman" di jawabannya.

![Alur berpikir bertahap agent /kiro](../specs/assets/rfc-003-sequential-thinking.svg)

- **Bukti uji:** agent memuat dan memanggil tool dua kali tanpa meminta izin (`thoughtHistoryLength` = 2); satu
  perintah `/kiro` nyata di issue menghasilkan jawaban dengan "Pemahaman" dan keputusan "tidak perlu PR" tanpa PR.
- **Pengaman:** izin `mcp` hanya untuk `sequential-thinking/*`; `--require-mcp-startup` membuat run gagal jelas bila
  server tidak naik, bukan diam-diam berjalan tanpa tool itu.
- **Catatan:** Kiro melarang agent menulis ke `~/.kiro/settings/`, jadi pendaftaran global untuk sesi interaktif
  dilakukan manual dengan `kiro-cli mcp add` (perintahnya dicetak oleh skrip pemasangan).

### 10. Hooks dan Knowledge base
- **Hook:** `.kiro/hooks/spec-validate-on-save.json` memicu `python3 tools/legacy.py spec validate` setiap berkas
  `spec/**/*.md` disimpan. Perintah yang sama sudah dijalankan tangan (`ok: True`). **Belum diamati terpicu**; hook
  aktif pada sesi berikutnya.
- **Knowledge base:** `knowledge add` pada `spec/` (indeks `fast`/BM25, 38 berkas) lalu `knowledge search`
  "berapa KV cache per token Qwen3.8-27B". Hasil pertama benar (`SPEC-004/design.md`), tetapi peringkat BM25
  kasar: hasil kedua dan ketiga hanya `HANDOFF-LOG.md`. Untuk tanya-jawab dokumen yang presisi, indeks
  semantik (`best`) belum dicoba.

---

## Belum Digunakan (rencana)

- **Hooks tambahan**: kandidat — auto-update `HANDOFF-LOG.md` setelah task selesai, atau
  pengingat memeriksa daftar approach terlarang saat file spec disimpan. (Satu hook sudah dipakai: lihat bagian 10.)
- **Steering files**: kandidat — memindahkan hardware constraints dari `MASTER.md`
  ke `.kiro/steering/` agar otomatis dimuat di setiap sesi.
- **PBT**: kandidat saat ada kode, mis. properti "estimasi VRAM selalu ≥ ukuran weights".
- **MCP kustom (buatan sendiri)**: opsional. Jalur utama adalah CLI `tools/legacy.py` (RFC-002; sudah ada,
  lihat PR #18). Pembungkus MCP baru dibuat jika diperlukan. Diskusi di GitHub issue #1.
- **Powers / Skills**: skills direncanakan (`vram-budget`, `run-benchmark`, `update-handoff`);
  powers belum ada kebutuhan konkret.

Hooks (`.kiro/hooks`) dan steering files di dalam repo sengaja dilarang untuk agen bot, karena menentukan perilaku agent pada run berikutnya.

Saat salah satu dipakai, pindahkan ke bagian "Detail Penggunaan" beserta buktinya.

---

*Dokumen ini ditulis ulang agar akurat. Versi sebelumnya memuat klaim tool yang tidak
benar-benar dipakai.*

---

## Riwayat Sesi Kiro (reasoning & decision log, 13–28 Nov 2026)

Dua sesi transkripnya dibaca ulang dari `~/.kiro/sessions/` dan diringkas di sini
agar history keputusan proyek lengkap. Sumber: `sess_1933586b-…` (sesi utama, 685
entri user, 2.530 tool call, 35 MB) dan `sess_e36bda6e-…` (sesi lanjutan 28 Nov).

### Sesi utama — `sess_1933586b-60a4-426b-bb33-e8de4f643e88` (13 Nov 17:25 → 28 Nov 05:10)

**Fase 1 — Bootstrap spec-driven framework (13 Nov).** Planning mode mengajukan
klarifikasi terstruktur; keputusan user: spec hybrid (feature spec + RFC), AGENTS
hirarkis, handoff session-based + continuous log, kedalaman dokumen dianalisis dulu
(karena angka performa belum terukur). Live steering menghasilkan dokumen ini
(KIRO-USAGE). Riset awal sub-agent memakai arsitektur model yang salah; web search
mengoreksinya (hibrida 64 layer: 16 attention + 48 Gated DeltaNet) — pelajaran
"klaim faktual wajib bersumber" melahirkan `spec/research/CLAIMS.md`.

**Fase 2 — Agen GitHub `/kiro` (14 Nov).** Keputusan arah: kebutuhan tooling dicatat
sebagai issue + SVG visual (bukan teks panjang), tool dibuat sebagai **CLI Python
satu file, bukan MCP daemon** (hemat RAM — nanti dikunci jadi aturan Zero-MCP di
`setup.sh`), Sequential Thinking MCP hanya untuk bot, `/kiro` hanya dari 3 username
(mcpe500, ibrahimmuh26, nicostap), batas 12 run/jam, branch protection main aktif.
PR #18/#19 diperbaiki jadi satu (menjadi PR #22) dengan konvensi baru: **deskripsi
PR/issue sebisa mungkin divisualkan SVG** — konvensi ini dipakai semua PR sesudahnya.

**Fase 3 — Issue #31 sebagai workflow `/goal` (14–15 Nov).** Qwen3.8-27B pertama
kali jalan di mesin: server 9B dimatikan (blokir pengaman Kiro terhadap `kill` —
user mengeksekusi sendiri), GGUF 27B diunduh, llama.cpp baru dipasang. Hasil
terukur: **2,85 tok/s** (Q4_K_M + `-ot` ffn 17..64), ctx 16K + KV iso3 = 2,61;
MTP komunitas = 2,2 tok/s. `iso3` di-port ke llama.cpp utama secara TDD (regresi
5041/5041, backend-ops 28/28) dan digabung dengan MTP — jadi PR #37/#38 (merged,
landasan `docs/ref_pr38_iso3_mtp.diff`). Workflow terhenti berulang di "waiting
input"; pelajaran operasional: `/goal` + subagent (`wf-coder`) rapuh untuk kerja
berjam-jam, screen/tmux tidak menolong karena workflow memang butuh sesi hidup.

**Fase 4 — Workspace engine + 8 jam AFK Stage 2→5 (15–16 Nov).** `prompt1.md`
dieksekusi: `scripts/setup.sh` (zero-MCP, nvcc sm_61, znver1/AVX2, ninja -j4,
taskset 0-3), **5 SKILL.md** domain (pascal-sm61-cuda, qwen38-hybrid-arch,
iso3-kv-and-mtp, memory-budget-24gb, webui-and-parity-bench), `AGENTS.md` +
roadmap 5 stage. Keputusan tetap yang dikunci user (kini menjadi konflik-dokumen
di AGENTS.md): IsoQuant quaternion untuk iso3, FP32 murni (jangan tiru jalur FP16
llama.cpp), cap VRAM 7,2 GB, mmap tanpa mlock penuh, text-only (vision diabaikan),
cpp-httplib, tanpa Node/Playwright. Saat dua `wf-coder` saling menulis folder
`qwen38-engine`, **keputusan kanonik**: pohon kode milik sesi utama adalah satu-satunya
kanonik, folder dikunci dari sesi lain, sisa file sesi penantang dibersihkan; sisa
Stage dikerjakan sebagai chat biasa **tanpa `/goal` dan tanpa subagent**. Stage 3
mengaudit tipe kuantisasi per layer dulu (Unsloth Dynamic = campuran) baru menulis
kernel; SASS gate (`IDP.4A` hadir, `HFMA2`/`HMUL2` nol) jadi gerbang wajib. Baseline
di-push dengan `.gitignore` biner + catatan gaya "coba A (alasan) → output A".

**Fase 5 — Serving, RTK, dan pergantian arah (17 Nov).** RTK dipasang dan dijadikan
**aturan WAJIB** semua shell (tercatat di AGENTS.md). Eksperimen knapsack layer +
ctx 16K di-revert (keputusan: kembali contiguous 32 GPU layer, ctx 4096) — analisa
menunjukkan keputusan tadi terlalu berisiko untuk kernel yang sudah stabil. Branch
`exp/ternary-bonsai-27b-eval`: evaluasi Ternary Bonsai 2 27B (PTQ1_0/Q2_0), 27
langkah eksperimen termasuk yang gagal beserta root cause, lalu PR #50 diperbaiki
(conflict + SVG + kedalaman analisa).

**Fase 6 — Context 128K, Colab, maraton serving (18–20 Nov).** `exp/bonsai-128k-context`
(pra-kondisi PR #51 yang sudah merged), lalu Colab notebook `tools/bonsai_mtp_train/`
(PR #53 dst.), maraton 10 jam `exp/bonsai-local-10h-opt-serving`: decode 17,4 tok/s
tanpa MTP → **26,7 tok/s** dengan r3 MTP (lossless), prefill 128K terukur, state
save/load round-trip PASS. PR-PR ini yang kemudian menjadi fondasi jalur T4
(PR #64/#65 dikerjakan OpenCode, bukan sesi Kiro).

**Fase 7 — Riset, Bonsai 2.5 vs 2, dan perburuan 100 TPS @ 100K (25–28 Nov).**
Issue #67 (riset engine ekstrem: Strata/Maya/peers) dan issue serving multi-user
à la vLLM dibuat. `exp/bonsai-2.5-vs-2` (PR #69): benchmark adil Bonsai 2.5 vs 2 —
kesimpulan jujur: **B2.5 tidak lebih cepat** (128K decode 3,3 tok/s vs 8,9 karena LM
head jatuh ke CPU; chat-tuned jadi raw prompt langsung berhenti), keunggulannya
di tuning chat/inteligensi, bukan kecepatan; tabel kecerdasan (PPL/KLD/HellaSwag/
Winogrande/ARC/MMLU) direkam. Analisa llm.asm ditinjau (tidak diadopsi). Issue
DFly2 (speculative decoding reuse sparse KV) + target user **100 TPS @ 100K ctx**;
Kiro menjawab jujur tidak realistis tanpa ubah hardware; user memaksa jalur
"matematika lowest-level di CUDA" → tiga optimisasi diterapkan dan diukur:
**lane-per-group PTQ1_0 decode GEMV (17,9 → 26,7 tok/s; MTP 29,1 → 44,1 @ 4K)**,
**LPG prefill GEMV (prefill 69,7 → 112,6 tok/s @ 4K)**, **pair-code table attention
decode (-20% @ 102K)**. `ncu`/`nvprof` gagal dijalankan dari mode Autonomous
(sandbox tanpa GPU); user menjalankan profiler manual dan hasilnya dianalisa Kiro
(prompt8–prompt12). Workflow `/goal` terakhir di-abort user 25 Nov; sesi berakhir
28 Nov 05:10 dalam keadaan sehat/idle.

### Sesi lanjutan — `sess_e36bda6e-4482-442a-81a1-4573e80befdc` (28 Nov 05:15 → 06:08)

**Analisa resume gagal.** Kiro mengaudit `~/.kiro/sessions/5b1192a7…`: `messages.jsonl`
35 MB / 14.434 baris semuanya JSON valid, turn terakhir idle normal, tidak ada lease
sisa, disk/RAM lega; uji coba `--resume-id` selama 20 detik **berhasil memuat sesi**.
Penyebab kegagalan awal user tidak tertinggal di log; dugaan: resume workspace-scoped
(harus dari `cwd` yang sama) atau timeout telemetry — kalau terjadi lagi, jalankan
dari `/home/ivan/kiroween-2026/legacy1070qi38`.

**Melanjutkan isi sesi lama — rantai penelitian penuh (perf attention decode iso3 @ 102K, 28 Nov 05:20–06:11).**
Di bawah ini log eksperimen utuh: hipotesis → aksi → angka → keputusan. Metodologi dasar:
microbenchmark standalone di luar CMake + harness timing `op_attention` (T=1, CUDA events,
checksum float + hash bit-level), dan ablation dengan mem-patch salinan `ops.cu` lalu mem-link
object pengganti ke sisa objek `libgpu_cuda` (percobaan yang gagal karena izin/mount `/tmp`
dan profiler CUDA tidak dicatat — itu keterbatasan device, bukan hasil penelitian).

- **E1 · pola load iso3 (05:21).** `bench/attn_load_bench.cu` (nvcc standalone). n=102400,
  nsl=100, useful bytes 78,1 MiB/layer: v1 loop consume-at-once **0,567 ms = 144,4 GB/s**;
  v2 16 posisi in-flight **0,502 ms = 163,3 GB/s**; v3 32 posisi 0,695 ms = 117,8 GB/s;
  v4 uint4 contiguous (plafon) **0,374 ms = 219,2 GB/s**; nsl=112 v2 175,1 GB/s.
  → Pola load kernel sendiri 144–175 GB/s, jauh di atas throughput efektif kernel
  (29 GB/s pada 2,77 ms/layer) → **bukan memori**.
- **E2 · audit SASS (05:22).** `cuobjdump -sass`: REG:168 STACK:80 (spill), 6.211 baris.
  Estimasi ~3.000 instruksi per 16 posisi → utilisasi scheduler GP104 hanya ~23 % →
  **stall-bound, bukan issue-bound**.
- **E3 · harness ablation (05:23–05:24).** `bench/attn_dec_bench.cu`; varian: base
  **2,784 ms**, noV (compute V jadi konstanta) **1,618 ms**, nomem **1,412 ms**
  (checksum base 0,037185). → Separuh waktu compute murni; memori ~1,4 ms dan
  **tidak tumpang-tindih** dengan compute.
- **E4 · sweep jumlah slice (05:25).** kVerifySlices 112/228/456 vs 100:
  2,773 / 2,818 / 3,114 ms → jumlah slice tak memengaruhi waktu → throughput-bound
  per warp pada konfigurasi lama, bukan wave scheduling.
- **E5 · sweep `__launch_bounds__` minBlocks (05:25–05:26).** minBlocks 1 → 0 spill,
  **3,928 ms**; 2 → 0 spill, 3,918 ms; base 3 (REG 168, STACK 80) → **2,78 ms**.
  → Occupancy mengalahkan biaya spill: **latency/occupancy-bound**, bukan spill-bound.
- **E6 · instrumentasi clock64 (05:27).** Per warp: K+scores 1,509M siklus, softmax
  0,182M, V 0,916M (total ~2,6M ≈ 1,6 ms @ ~1,6–1,7 GHz); 400 warp per launch, 228
  resident (19 SM × 12 warp) ≈ 1,75 gelombang → cocok dengan hasil terukur. Fase
  **K+scores = 58 %**, softmax 7 %, V 35 %.
- **E7 · pair-code table float2 LDS (05:28).** Ganti 2 LDS scalar per elemen dengan 1
  LDS.64: 2,334 ms, varian terbaik **2,190 ms (-21 %)**, checksum identik 0,037185.
  Varian minBlocks lain lebih buruk → tetap 3 blok/SM. Inilah fix yang di-commit.
- **E8 · unroll 8 posisi (05:29).** Spill naik (STACK 88, spill 148/172), 2,310–2,996 ms
  → ~156+ live values melampaui register → **dibuang**.
- **E9 · patch ke `ops.cu` + verifikasi penuh (05:30–05:57).** ninja -j4 OK;
  `attn_long_test 131072` semua PASS vs FP64 (max_abs ≤ 4e-6, needle identik);
  `verify_t17_test` 32/32; SASS gate HFMA2=0 (IDP=0 wajar — dp4a bukan jalur kernel ini).
  Timing + **hash bit-level identik** `9e2d2cc1…` base vs pair pada nsl=100: n=102400
  **2,346 vs 3,155 ms**; n=4097 0,218 vs 0,255 ms; n=100 0,071 vs 0,072 ms. Decode step
  82 ms hemat ~10 ms → **12,17 → 13,5 tok/s @ 102K**. **Commit `f6590f0`** (ops.cu +
  `bench/attn_load_bench.cu` + `bench/attn_dec_bench.cu`) — eksekusi pesan "commit dulu saja".
- **E10 · V prefetch dalam warp depth 1/2/3 (06:01).** 2,294 / 2,314 / ~2,3 ms; angka
  spill identik di semua depth → compiler mendedup pola; prefetch tak menolong →
  hipotesis latensi melemah.
- **E11 · hitung instruksi SASS dinamis (06:01–06:02).** ~3.500 instruksi/warp-iterasi
  (~250 di antaranya SHFL) vs siklus terukur → **IPC ≈ 0,26** → masalah bukan jumlah
  instruksi melainkan IPC rendah.
- **E12 · split 3 kepala/warp, minBlocks 4/5 (06:02).** 96 register, spill turun
  (STACK 64), **2,942 / 2,804 ms** — bit-identical tapi kalah dari 2,2 ms 6-kepala →
  duplikasi decode menelan untung occupancy. **Dibuang.**
- **E13 · sweep nsl dengan patch (06:04).** nsl 20 (80 warp) **5,511 ms**; 40 (160 warp)
  2,664 ms; **56 (224 warp) 1,926 ms**; 76 (304 warp) 2,996 ms (tail gelombang kedua
  timpang). Model "SM tersibuk" konsisten (W ≈ 35–37) → **latency-bound**; wave
  quantization faktor kedua. Catatan jujur: bits hash berubah lintas nsl
  (`237df3…`/`2395ef…`/`05c1dd…`/`ed9e10…`) — urutan akumulasi ikut berubah; bits
  nsl=56 `05c1dd08…` konsisten dengan build pair nsl=56.
- **E14 · split-heads + nsl dicocokkan (06:06).** minBlocks 4 nsl 36/72 → 2,749/2,751 ms;
  mb5 nsl44 → 2,406 ms; mb6 nsl56 → 2,760 ms. Semua kalah dari baseline 1,926 ms →
  **split-heads final dibuang**; perubahan murah `kVerifySlices`/`kDecSlices = 56`
  (buffer alokasi tetap 100; nsl di-clamp terhadap ctx; rencana portabilitas: derive
  dari jumlah SM runtime, 3×SM dibulatkan ke kelipatan 4 — di T4 nilainya beda) —
  **belum di-commit**, perlu regresi lintas n/ctx.
- **E15 · set ablation di nsl=56 (06:07).** base **2,101 ms** (noise 1,9–2,1); nomem
  **1,077 ms**; varian V/shuffle/reduce berturut-turut 1,068 / 0,988 / 0,702 / 0,736 ms →
  compute-only ≈ 1,08 ms (V ≈ 0,38 ms, K-dot FMA ≈ 0,34 ms, shuffle nyaris nol biaya).
- **E16 · `prefetch.global.L2` PD=1..4 tile (06:09).** 2,262–2,270 ms — **nol efek** →
  latensi DRAM/L2 dibantah.
- **E17 · `prefetch.global.L1` PD=1/2 (06:10).** 2,243 / 2,269 ms — **nol efek**; grep
  SASS tak menemukan opcode prefetch di sm_61 (mungkin disembunyikan di mnemonic
  cache-control seperti CCTL) → instruksinya mungkin tidak diekmit Pascal.
- **E18 · ablation uniform-index (06:11).** Load asli dipertahankan, indeks tabel LDS
  dipaksa lane-uniform: **1,878 ms** vs base ~2,1 ms → **bank conflict ≈ 0,22 ms**,
  paparan memori tersisa ≈ 0,8 ms. Keputusan: keduanya nyata, prefetch tidak
  menyelesaikannya → dugaan berikutnya: throughput L1 / biaya sektor LDG (load kecil
  per lane bisa melintang dua sektor 32B) dan branching berat `BRK/SSY` di loop.
  Rencana terakhir yang tercatat: ekstrak body loop jadi lambda dengan cabang
  full-unroll compile-time untuk memisahkan efek unroll vs runtime-loop — **sesi
  terputus di sini, belum dieksekusi**.
- **E19 · jalur tile penuh tanpa cabang + unroll V (28 Nov, setelah sesi dilanjutkan).**
  Hipotesis: `if (j < je)` per posisi (SSY/SYNC/BRK di SASS) menserialkan load K, dan
  loop V runtime tidak bisa dibatch. Aksi: body loop diekstrak jadi lambda
  `tile(j0, FULL)`; tile penuh (16 posisi) memakai instansiasi tanpa cabang, hanya tile
  ekor yang dijaga; unroll V diuji 1/2/4/16 (nsl=56, `bench/attn_dec_bench`, n=102400).
  Hasil: **1,892 / 1,824 / 1,730 / 2,557 ms** vs referensi nsl=56 **2,102 ms**; spill
  u1 156/220 B, u16 172/284 B. Hash bit keluaran = referensi nsl=56 (`05c1dd08be724870`).
  Keputusan: tile penuh + unroll 4 (unroll 16 meledakkan register). Sumber: keluaran
  `rtk bypass` langsung, log di sesi.
- **E20 · unroll V 8 dan ulangan.** u8 = **2,215 ms** (lebih buruk dari u4). Ulangan
  u4 vs base nsl=56: 1,571 / 1,731 vs 1,909 / 2,104 ms — noise antar-run ±0,15 ms,
  urutannya konsisten (u4 ≈ -18 %).
- **E21 · reduksi skor per 4 posisi (`reduce_scatter4`).** Hipotesis: `pv` 48 → 24
  register membuka minBlocks 4. Hasil: minBlocks 3 = **2,047 ms** (masih 168 register,
  stack 128 B), minBlocks 4 = **5,434 ms** (128 register, 760 B spill). Ditolak:
  register tidak didorong oleh `pv`, dan jumlah shuffle per posisi naik.
- **E22 · sapuan n (kernel E19 vs commit `f6590f0`, ctx_max 131072).** n=4097: **0,147**
  vs 0,217 ms; n=8192: **0,204** vs 0,317; n=32768: **0,598** vs 0,828; n=102400:
  **1,57–1,73** vs 2,12–2,35. Hash bit berbeda selain di n=102400 karena partisi slice
  baru (urutan akumulasi), masih dalam toleransi tes FP64.
- **E23 · diterapkan ke `ops.cu` (commit `4b3193e`).** `kDecSlices = 56` terpisah dari
  `kVerifySlices` (buffer part & prefill tidak berubah). Gate: `attn_long_test` PASS
  (0 gagal; decode T=1 v2 2,033 ms, T=5 **9,109 ms** dari 11,163, prefill T=64 98,48 ms
  tak berubah), `verify_t17_test` 32/32 (drift identitas 4,1e-8), `sass_gate` PASS.
  Total sejak awal rantai: 2,78 ms → **1,57–1,73 ms** per layer di 102K (~-38 %);
  bit-identik terhadap commit sebelumnya hanya di n=102400. **Belum dijalankan:** engine
  penuh (tok/s 102K dan cek greedy ids MTP) — harness e2e butuh ~30 menit prefill.
- **E24 · request 102K penuh tanpa MTP, engine commit `4b3193e` (28 Nov 06:34–07:06).**
  Hipotesis: -38 % di kernel attention (E23) menaikkan decode 102K dari 12,17 tok/s.
  Aksi: `~/kiro-tmp/real102k_new/run.sh` → `bench/bonsai_ctx_run.sh new_b25_s0_c102400 -m
  Ternary-Bonsai-2.5-27B-PTQ1_0.gguf --gpu-layers auto --ctx 102400 --parse-special -f
  real102400.txt -n 256 --temp 0 --seed 42 --gen-mtp-steps 0` (taskset 0-3). Hasil
  (`new_b25_s0_c102400.txt`): 102.021 token prompt, 256 token keluar, **decode 15,6485
  tok/s** (decode_s 16,36), prefill 1891,4 s (53,9 tok/s), wall 1947 s, peak VRAM 7263
  MiB (cap 7373), RSS 801.760 KB. Pembanding `lpg_kernels.md`: decode 12,17, prefill
  54,8, TTFT 1862,6 → **decode +28,6 %**; prefill/TTFT +1,5 % lebih lambat, wajar noise
  (kernel prefill tidak diubah). Ids tidak dibandingkan dengan file `raw/real_b25_s0`
  (itu hasil pra-LPG, 9,36 tok/s). Keputusan: klaim decode 102K ≈ 15,6 tok/s berlaku;
  cek lossless MTP menunggu run `new_b25mtp_s2_c102400` (E25).
- **E25 · request 102K dengan MTP (07:06–08:56, `new_b25mtp_s2_c102400.txt`).** Aksi:
  sama dengan E24 tetapi `-m Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf --mtp-adaptive 1
  --gen-mtp-steps 2`. Hasil: decode **5,23 tok/s** (decode_s 48,94), prefill utama 1720,4
  s + prefill blok MTP di CPU 4761,0 s → TTFT 6481,5 s, wall 6571 s, 117 siklus, draft
  174 / diterima 140, peak VRAM 7411 MiB (**melewati cap 7373**, `vram_cap_ok:false`).
  Blok MTP berjalan di CPU karena tak muat anggaran VRAM. Kesimpulan: di 102K MTP **kalah
  telak** dari tanpa MTP (15,65 tok/s) dan melanggar cap; MTP hanya layak di konteks pendek.
  Ids run ini berbeda dari E24 mulai token 31, tetapi itu bukan tes lossless (lihat E26).
- **E26 · tes lossless MTP yang adil di 4K (GGUF `-mtp.gguf` yang sama, 08:56+).**
  Hipotesis: beda ids di E25 berasal dari beda file GGUF (run lama pun beda di token 24
  antara GGUF polos vs `-mtp`), bukan dari MTP. Aksi: `build/qwen38-engine -m ...-mtp.gguf
  --gpu-layers auto --ctx 4096 --parse-special -f prompts/coding_chat.txt -n 256 --temp 0
  --seed 42 --mtp-adaptive 1 --gen-mtp-steps {0,2}` (`~/kiro-tmp/lossless4k/s0.txt`,
  `s2.txt`). Hasil: **ids identik 256/256**; decode 26,71 → **42,90 tok/s** (+61 %), draft
  204 / diterima 183, prefill 113,3 vs 111,6 tok/s. Keputusan: kernel attention baru
  tetap lossless untuk MTP (bukti 4K + `verify_t17_test` 32/32); bukti 102K dengan GGUF
  `-mtp` + `--gen-mtp-steps 0` belum dijalankan (~35 menit).
- **E27 · go/no-go producer–consumer: batas atas compute murni (28 Nov, GPU kosong).** Hipotesis:
  1 warp loader + 4 warp compute per blok hanya layak jika compute-only pada okupansi yang
  tersisa lebih cepat dari kernel sekarang (1,57–1,73 ms). Aksi: varian "nomem" (load diganti
  aritmetika, indeks tabel berbeda per lane) pada `bench/attn_dec_bench`, 3 blok/SM vs 2 blok/SM
  (shared memory dinamis 40 KB memaksa 2 blok). Hasil: nomem 3 blok **1,218 ms**, nomem 2 blok
  **1,842 ms**, kernel asli 2 blok **3,070 ms**. Simulasi 5 warp/blok (1 warp menganggur) dengan
  `__launch_bounds__(160,3)` → register terpaksa 128: **1,123 ms** (spill 1328/1368 B).
  Keputusan sementara: lanjut mencoba, karena 128 register tampak masih cepat — ternyata
  simulasi ini menyesatkan (lihat E29).
- **E28 · prototipe producer–consumer (`/tmp/abl/pc.cu`, tidak dimasukkan ke repo).** Desain:
  blok 160 thread; warp 0–3 konsumen (satu slice tiap warp, kode attention sekarang), warp 4
  produsen; ring 2 stage × 3200 B per konsumen (16 baris K + 16 baris V, 100 B/baris, disalin
  persis dari memori global dengan 25 `LDG.32` + 25 `STS.32` per lane); sinkronisasi named
  barrier `bar.arrive`/`bar.sync` (16 id: full/empty × 4 warp × 2 stage); konsumen membaca
  `LDS.U16/U8` (SASS memastikan LDS, bukan load generik). Hasil: **bit-identik** (hash
  `05c1dd08be724870`), tetapi **4,772 ms** vs 1,731 ms (kernel sekarang, `QWEN_ATTN_PC=0`).
  ptxas: 128 register, spill 972/1480 B, 16 barrier, smem 26.112 B; `cudaOccupancy…` = 3 blok/SM.
  Ring 1 stage (8 id logis): 4,390 ms. Sumber: `rtk bypass` langsung.
- **E29 · ablation prototipe.** (a) produsen tanpa lalu-lintas memori global (hanya protokol +
  STS): **3,310 ms** → global load bukan penyebab. (b) `minBlocks 2` (168 register, spill 96 B,
  2 blok/SM = 8 warp konsumen): **3,822 ms**. (c) konsumen saja, tanpa barrier dan tanpa
  produsen, membaca smem berisi sampah: **2,467 ms** (128 register, spill 920/1432 B).
  Kesimpulan: kernel konsumen butuh ~168 register (q 48 + o 48 + pv 48 + sementara). Warp
  specialization memberi semua warp jumlah register yang sama, jadi 5 warp × 3 blok memaksa
  128 register → spill berat (2,47 ms bahkan tanpa protokol), dan 168 register → hanya 2 blok
  (8 warp konsumen; kernel ini berskala ~1/jumlah warp, E13). Simulasi E27 (1,12 ms) salah
  karena tak menanggung dependensi data/spill sungguhan.
- **E30 · keputusan: producer–consumer ditolak untuk GP104.** Akar masalah: register file,
  bukan latensi memori. Prototipe tidak dimasukkan ke `ops.cu`. Satu-satunya arah yang tersisa
  dan belum diuji: memindahkan `q` (48 register) ke shared memory (LDS.128 broadcast per grup 4
  dimensi) untuk turun ke ~120 register dan 4 blok/SM tanpa warp tambahan; biaya +~25 %
  instruksi fase K.
- **E31 · throughput instruksi GTX 1070 Ti (sm_61) terukur (28 Nov).** Hipotesis dari
  pertanyaan user: operasi bit/logika bisa menggantikan penjumlahan dan lebih cepat? Aksi:
  `bench/instr_throughput_bench.cu` (8 rantai independen per thread, 4 blok × 512 thread/SM,
  PTX inline, `taskset 0-3`, keluaran `rtk bypass`). Hasil, warp-instr/clk/SM (4,0 = 128 lane/clk):
  `ffma` 4,0; `fadd` 4,0; `iadd` 4,0; `lop3` 4,0; **`dp4a` waktu sama dengan ffma (0,336 ms) →
  4,0 = 512 MAC int8/clk/SM, 4× MAC FFMA**; `dp2a` waktu sama (0,336 ms) = 256 MAC/clk/SM; `shf`
  2,0; `prmt` 2,1; `bfe` 2,0; `imad` 1,5; `popc` ≈1,1 (termasuk 1 add); `cvt s32→f32` 1,0;
  `ex2` (MUFU) 1,1. Catatan: kolom clock dp4a salah baca (0,94 GHz) — pakai waktu; baris
  `and`/`shl` dibuang karena ptxas melipat rantai idempoten. Kesimpulan: add/FMA/logika setara
  (128 lane/clk) sehingga mengganti `a+b` dengan gerbang tidak mempercepat; keuntungan nyata
  datang dari *mengemas banyak operasi per instruksi*: `dp4a` (4 MAC), `lop3` (fungsi boolean 3
  input), `prmt` (lookup 4 byte, setengah laju).
- **E32 · prototipe attention int8 dp4a, K saja (prompt13, 28 Nov).** Hipotesis (E31): kerja K per
  posisi turun 48 FFMA → 12 dp4a, register q 48 → 12, kernel 1,65 → 0,9–1,1 ms. Aksi: file baru
  `bench/attn_int8_bench.cu` (tidak menyentuh `ops.cu`): tabel smem 4096 entri (8 bit kode + 4
  bit tanda → 4 nilai int8), `q' = Mᵀq` dikuantisasi int8 sekali (satu skala per head, reduksi
  maks 5 shuffle), 2 `__dp4a`/head/posisi, reduce-scatter **int32 dalam setengah warp** (8 shuffle),
  konversi float + norma K + skala head hanya sekali per 8 posisi, lalu jumlah dua setengah (1
  shuffle). Build: `nvcc -std=c++17 -arch=sm_61 -O3 -Isrc/cuda -Isrc/common bench/attn_int8_bench.cu
  build/libgpu_cuda.a build/libiso3_ref.a build/libgguf_index.a libggml*.so -lcublas`; run
  `taskset -c 0-3 attn_int8_bench 102400 20`. Referensi: FP64 dari byte iso3 terdekuantisasi dan FP64
  dari float K/V ASLI. Hasil (best ms, FP32 kernel sekarang → int8 K + V FP32, CB_A=127): n=100
  0,046 → 0,041; n=4097 0,133 → 0,104; n=102400 **1,731 → 1,329 (-23 %)**. ptxas: 168 register,
  **0 B spill**, smem 16.928 B, 3 blok/SM (sama dengan kernel FP32: tak ada keuntungan okupansi
  karena `launch_bounds` min 3 menahan register di 168). Galat int8 vs FP64(deq), rel = maks|Δ|/rms:
  n=100 6,29e-2, n=4097 5,06e-2, n=102400 5,55e-2 (kernel FP32: 1,2e-6 … 4,9e-6).
- **E33 · skala codebook int8.** Sumber galat sistematik: T = round(cb/cbmax·127) = {14,44,78,127}
  memberi galat relatif rms pembulatan 1,1 %. Pindai offline (python) skala a: **a = 124,75 →
  T = {14,43,77,125}, rms 0,18 %, maks 0,28 %**. Hasil dengan `CB_A=124.75`: galat n=102400
  5,55e-2 → **4,69e-2**, n=4097 3,82e-2, n=100 4,65e-2; waktu tetap (1,584 → 1,187 ms). Sisa galat
  didominasi kuantisasi q (satu skala per head, langkah amax/127).
- **E34 · q dengan suku residu (`-DQRES`).** q = s·qa + (s/256)·qb (qb = residu terkuantisasi),
  akumulator gabungan `256·d1 + d2` (1 int32, reduksi sama), 4 dp4a/head/posisi (24 per posisi,
  masih setengah dari 48 FFMA). Hasil: galat n=102400 **6,76e-3** (maks_abs 1,86e-5), n=4097 8,14e-3,
  n=100 1,02e-2; waktu **1,570 (FP32) → 1,211 ms (-23 %)**, 0 B spill; vs FP64 float ASLI: kernel FP32
  rel 1,637, int8 rel 1,635 → galat KV iso3 3-bit (~164 % dari rms pada data acak) menutup galat int8.
  Cek SASS: IDP.4A hadir (768 statis di kernel K8+V32), HFMA2/HMUL2 = 0, FFMA statis 2028 → 726.
- **E35 · V int8 (bobot softmax int8 + kode V ditranspos PRMT 4×4 + dp4a) — HASIL BURUK.** Aksi:
  bobot w = p·nm_v dikuantisasi dengan trik bilangan ajaib (FFMA + 12582912, byte rendah = int8),
  skala = p maks tile × nm_v maks tile, 4 posisi per kata via 3 PRMT, kode V ditranspos (8 PRMT per
  blok 4 dim), akumulator int32 per tile, dikonversi ke float satu kali per tile. Hasil 102K: tanpa
  QRES FP32 1,705 vs int8-V **1,495 ms** (tapi K8+V32 = 1,320 → V int8 +0,175 ms *lebih lambat*),
  galat 6,85e-2 (V menambah galat); dengan QRES: 1,572 vs **2,026 ms (+29 %)**, spill 152/188 B,
  galat 4,45e-2 (kuantisasi bobot V mendominasi). n=4097: 0,141 / 0,150 ms vs FP32 0,133. Dugaan
  penyebab (belum diisolasi ablation): 96 shuffle bobot + 12 op kuantisasi/posisi, 4,5 PRMT/posisi
  untuk pengemasan + 4/posisi transpose (PRMT setengah laju, E31), konversi int→float seperempat
  laju, dan tekanan register (acc int 48 + o float 48 sekaligus) → spill. Kesimpulan: V int8 ditolak;
  yang layak hanya K int8.
- **E36 · estimasi vs ukur dan batas atas.** Proposal: instruksi/posisi ~200 → ~110, kernel
  1,65 → 0,9–1,1 ms, decode 102K 15,65 → 18–19 tok/s. Ukur: K int8 + V FP32 + QRES **1,57 → 1,21
  ms per layer (-23 %)** → 16 layer × 0,36 ms = **5,8 ms** per token → 63,9 → ~58,1 ms ≈ **17,2
  tok/s** (+10 %), di bawah estimasi (belum diukur end-to-end). Batas atas jujur: GEMV ~28,9 ms +
  attention ~26 ms + lain ~9 ms = 63,9 ms; attention di batas bandwidth (~6 ms) → ~44 ms ≈ 22 tok/s;
  100 tok/s tak mungkin tanpa mengurangi byte yang dibaca (sparse attention / speculative decoding
  berbasis KV, lossy). Keputusan ambang akurasi (opsi A/B/C) **menunggu user**; tidak ada gate yang
  diubah dan `ops.cu` tidak disentuh.
- **E37 · "int8 gagal 1e-4, pasti ada yang salah?" — simulasi CPU sumber galat (28 Nov).** Hipotesis user:
  galat int8 tak wajar. Aksi: simulasi numpy murni (`CUDA_VISIBLE_DEVICES=""`, N=200.000 skor, D=256,
  kode = codebook iso3 persis, q acak) per sumber galat; ukuran = std(galat skor)/std(skor). Hasil:
  q int8 1 suku **6,98e-3**; q int8 + residu 2,75e-5; codebook int8 A=127 **5,46e-3**, A=124,75
  **1,51e-3**; kombinasi terbaik (A=124,75 + residu) 1,51e-3; codebook 12-bit 3,8e-4, 16-bit 3,3e-5.
  Kesimpulan: kernel tidak salah — galat sesuai matematika int8. Batasnya **codebook**: nilai
  iso3 {±0,0215, ±0,0657, ±0,1178, ±0,1907} tidak terwakili tepat oleh int8 (rasio tak bulat); 1e-4
  butuh ≥16 bit untuk codebook, dan dp4a hanya 8 bit. Ukuran tes `maks|Δ|/rms` juga ~4× std,
  sehingga 1,5e-3 std ≈ 6e-3 rel — cocok dengan 6,76e-3 terukur di kernel (E34).
- **E38 · opsi C diukur: KLD teacher-forced decode di engine (Bonsai 2.5, 4K).** Aksi: alat baru
  `bench/kld_decode.cpp` (pakai `Engine`, CUDA graph off, prefill P token lalu M langkah `forward(1)`
  dengan token benar teks; log-softmax penuh 248.320 kosakata per langkah; KL(P_ref‖P_mode)); kernel
  int8 (K int8 + residu q + A=124,75, V FP32) dipasang di **salinan** `/tmp/i8/ops_i8.cu` di balik
  `op_attention_set_i8`, ditautkan dengan objek engine — `src/cuda/ops.cu` tidak berubah. Teks:
  `~/kiro-tmp/bonsai25/p/realfull102000.txt`, P=4000, M=128, ctx 12288 (48 slice), taskset 0-3.
  Hasil (`~/kiro-tmp/kld/kld_4k_noise.txt`) vs kernel FP32 sekarang:
  | mode | KLD mean | median | p95 | max | top-1 | PPL |
  |---|---|---|---|---|---|---|
  | fp32 (ulang) | 0 | 0 | 0 | 0 | 128/128 | 13,0281 |
  | **fp32 dengan 40 slice** (FP32 benar, beda urutan jumlah) | 9,26e-2 | 1,94e-4 | 5,54e-2 | 9,43 | 124/128 | 13,2688 |
  | split-K lama (FP32 benar) | 8,92e-2 | 1,68e-4 | 4,96e-2 | 10,06 | 126/128 | 14,0568 |
  | **int8** | 9,63e-2 | 1,70e-4 | 5,61e-2 | 10,42 | 126/128 | 13,3257 |
  Langkah terburuk sama untuk semua mode (pos 4093, NLL ref 9,32 → 13–14): titik chaos model, bukan
  kernel. Dengan split-K sebagai referensi, int8 malah lebih dekat (KLD mean 2,02e-2) daripada kernel
  FP32 sekarang (3,30e-2). dNLL int8 +0,023 ± 0,043 (tidak signifikan). Kesimpulan: **di tingkat model,
  galat int8 setara dengan noise urutan-penjumlahan FP32 yang sudah diterima**; gate rel<1e-4 per
  kernel tidak mengukur apa yang penting (kernel FP32 lain yang lolos 1e-4 sama "jauhnya").
- **E39 · KLD 32K (P=32000, M=128, ctx 36864 / 56 slice, `~/kiro-tmp/kld/kld_32k.txt`).** Ref = FP32
  sekarang (PPL 21,3721). FP32 40 slice: KLD mean **1,16e-2**, median 6,75e-5, p95 1,10e-2, max 1,19,
  top-1 124/128, dNLL −0,024 ± 0,026. **int8: KLD mean 3,78e-3**, median 9,45e-5, p95 1,74e-2, max
  **0,117**, top-1 124/128, dNLL −0,024 ± 0,037. Prefill 380–384 s/mode, decode 6,0–6,5 s/128 langkah.
  Kesimpulan: di 32K int8 kembali di dalam lantai noise FP32 (mean dan max bahkan lebih kecil);
  bukti opsi C konsisten di 4K dan 32K. Keputusan adopsi tetap di user.
- **E40 · float8 sebagai codebook (simulasi CPU).** Hipotesis user: float8 mewakili codebook lebih
  baik. Hasil: E4M3 → {0,02148, 0,0625, 0,1172, 0,1875} (galat nilai sampai 4,9 %), galat skor
  **2,37e-2**; E5M2 4,73e-2; int8 A=124,75 1,51e-3. Pascal tidak punya FP8 (perkalian float8 harus
  diemulasi via FP32 = tak ada percepatan). Ditolak. Alternatif yang lebih baik: codebook int8 dua
  suku c = sc·(T1 + T2/256) → galat nilai ≤ 3,6e-5, galat skor (dengan residu q, 3 pasang dp4a)
  **3,54e-5** — belum diimplementasikan di kernel.
- **E41 · codebook int8 dua suku di kernel (`-DCB2`, bench saja).** Aksi: tabel pasangan 64 entri (256 B
  smem, menggantikan tabel 4096 entri 16 KB): entri = byte [T1(el0), T1(el1), T2(el0), T2(el1)],
  c = cbmax/A·(T1 + T2/256), 4 LDS + 4 PRMT per 8 dimensi; 6 dp4a/head/posisi (T1·qa, T1·qb, T2·qa),
  akumulator `(d1 << 8) + d2`. ptxas: 168 register, 0 spill, smem 800 B. Hasil (proses sama, best ms,
  FP32 → CB2): n=100 0,049 → 0,042; n=4097 0,134 → 0,124; n=102400 **1,731 → 1,480 (-14 %)**. Galat vs
  FP64(deq) rel: **2,33e-4 / 2,03e-4 / 2,02e-4** (maks_abs 5,6e-7 di 102K) — 33× lebih kecil dari QRES
  (6,76e-3), hampir di gate 1e-4 (simulasi E40 memprediksi ~1,4e-4). QRES pada proses lain: 1,564 →
  1,215 ms (-22 %). Waktu FP32 antar-proses 1,56–1,73 ms (noise ±10 %). Keputusan: CB2 = pilihan
  "akurat" (-14 %), QRES = pilihan "cepat" (-22 %, KLD di lantai noise, E38/E39).
- **E42 · ide user "beberapa bobot di posisi bit berbeda dalam satu kata, satu operasi, hasil dibaca dari
  bit lain" (SWAR) diukur.** Aksi: `bench/swar_bench.cu` — bobot ternary × aktivasi int8, dua baris GEMV:
  (A) `dp4a` 4 bobot/instruksi; (B) SWAR IMAD: (w0+1) di bit 0–15, (w1+1) di bit 16–31, × (x+128), 1
  `mad.lo.u32` = 2 MAC, eksak sampai 128 input; (C) SWAR FFMA: field 12 bit di mantissa 24 bit, flush
  (F2I + 2 ekstrak + 2 add) tiap 8 input. Kebenaran: 200 percobaan acak + 1 kasus magnitudo maksimum,
  **0 mismatch** untuk ketiganya (idenya benar secara matematika). Throughput (wall time, 4 blok × 512
  thread/SM, 8 rantai): **A 15.139 G MAC/s; B 3.734 (4,1× lebih lambat); C 4.672 (3,2× lebih lambat)**.
  Kesalahan pengukuran yang diperbaiki di tengah jalan: versi pertama C memberi 25.941 G MAC/s (mustahil;
  batas FFMA 2 MAC × 128 lane/clk) karena ptxas melipat/mengangkat rantai FMA beroperan konstan — SASS
  hanya 16–25 FFMA; setelah operan berbeda per input dan reset akumulator dibuat bergantung data, SASS
  berisi 72 FFMA dan angka turun ke 4.672. Kolom "per clock" untuk B/C tak bisa dipercaya (clock64 blok 0
  terbaca 0,78–1,16 GHz); perbandingan memakai wall time. Penyebab: IMAD 32-bit di Pascal = 3 XMAD
  (264 XMAD di SASS), FFMA hanya muat 2 field + biaya flush; `dp4a` = 4 MAC dalam satu instruksi
  laju penuh. Kesimpulan: SWAR nyata dan benar, tetapi di GTX 1070 Ti `dp4a` adalah SWAR tercepat.
- **E43 · packing non-kontigu tanpa guard bit kosong ("emergent behavior"), analisis + benchmark.** Koreksi
  dari user: E42 menguji SWAR konvensional (lane rapi + guard bit); yang diminta adalah bit tersebar, tanpa
  guard kosong, hasil dibaca dari posisi lain. Analisis: (1) instruksi aritmetika (IADD/XMAD/IMAD/FFMA/dp4a)
  hanya melihat nilai Σ bit·2^pos — layout tersebar = pilihan koefisien lain; perkalian adalah konvolusi
  posisi (suku x_i·w_j jatuh di p_i+q_j) dan linear, jadi semua suku tersuperposisi; carry hanya naik.
  (2) LOP3/AND/OR/XOR per-posisi (tak ada interaksi antar-bit) → tak bisa membentuk perkalian multi-bit
  dalam 1 instruksi; satu-satunya pencampur posisi adalah carry dan shift/PRMT. (3) Celah tidak harus kosong:
  suku silang boleh jatuh ≥ bit 32 (terpotong mod 2^32, gratis) atau di bawah target dengan bias. Syarat
  untuk k dot dalam `mad.lo.u32`: target di bit T butuh 10 bit (|dot| ≤ 384) → T ≤ 22; suku silang atas
  T + (p_i − p_j) ≥ 32 → celah ≥ 32 − T; p_{k−1} ≤ T → (k−1)(32 − T) ≤ T → **k ≤ 3** (k = 4 butuh T ≥ 24).
  Layout terbaik: A = x0 + x1<<11 + x2<<22, B = w2 + w1<<11 + w0<<22, dot = (A·B + 2^21) >> 22 (suku silang
  di bit 0/11 dibias, di bit 33/44 terbuang). dp4a: lane input 8 bit penuh oleh aktivasi 8 bit; memuat 2
  baris bobot per lane butuh pengali K > 2·4·128 = 1024 padahal int8 ≤ 127 → mustahil tanpa aktivasi
  4 bit. Aksi: `bench/pack_bench.cu`, 1000 percobaan acak (+2 ekstrem) → **0 mismatch untuk semua varian**.
  Throughput (wall, 4×512 thread/SM, 8 rantai, operan berubah tiap iterasi): FFMA 3.052 G MAC/s (0,25×
  dp4a); **dp4a 12.208**; mad.lo trash 3-dot 2.125 (0,17×; 192 XMAD = 3 XMAD per mad.lo); dp4a 2 baris
  aktivasi 4 bit 3.684 G MAC4/s (0,15× dalam MAC 8 bit; decode I2F/FMUL/F2I per dp4a); bit-slice popcount
  1.981 (0,16×; 128 POPC + 127 LOP3 + 112 ISCADD per 8 bit-plane). Kesimpulan: secara matematis tidak ada
  packing yang lebih padat dari dp4a untuk bobot ternary × aktivasi int8 di Pascal; layout "trash can"
  terbaik (3 dot/perkalian) nyata dan eksak tetapi 5,7× lebih lambat karena IMAD 32-bit = 3 XMAD.
- **E44 · kelayakan 3 area (arahan user setelah E43) + urutan ROI.** Fakta format (dibaca dari
  `src/cuda/ternary_gemv.cu`): PTQ1_0 **sudah** base-3 — 5 digit ternary per byte (`c_ptq1_digits5`), 128 bobot =
  26 byte payload (1,625 bit) + 2 byte skala fp16 = 1,75 bit; batas teoretis log2(3) = 1,585 bit → payload sudah
  97,5 % efisien. Basis per token di 102K (E24): 63,9 ms = GEMV ~28,9 + attention ~26 + lain ~9.
  (A1) packing base-3: sudah ada; sisa = skala per 128 (butuh kuantisasi ulang model) dan efisiensi GEMV 89 % →
  ~95 % bandwidth: ≤ −2,3 ms (+3–4 % di 102K, +6 % di 4K), usaha tinggi (tuning kernel sudah berulang). (A2)
  multi-token: LPG T≤5 + MTP sudah ada (4K: 26,65 → 44,13 tok/s, terukur); di 102K MTP kalah (5,23 tok/s, E25)
  karena blok MTP di CPU (tak muat VRAM) dan attention verify tidak diamortisasi (T=5 9,11 ms vs T=1 2,03 ms per
  layer = 4,5×). Potensi terbesar (estimasi ~+40 % jika ~2,8 token/siklus, KV dibaca sekali untuk T baris, blok
  MTP di GPU), usaha besar dan bergantung acceptance. (A3) attention: kernel terukur QRES −22 % / CB2 −14 % →
  estimasi 102K 17,2 / 16,6 tok/s (+10 % / +6 %), KLD QRES di lantai noise (E38/E39); usaha rendah. Urutan ROI:
  A3 > A2 > A1 (dampak puncak: A2 > A3 > A1). Eksperimen #1 = A3 end-to-end 102K via `--state-save` prefix
  sekali lalu `--state-load` per varian. **Terblokir:** GPU dipakai sesi agen lain (opencode, PID 999620,
  `build/qwen38-engine` dari `/tmp/opencode`, 3200 MiB); run saya dihentikan, tidak ada angka.
- **E45 · optimasi algoritmik & sistem di 102K: profiling buta + 5 area + prototipe pemenang lossless (28 Nov 17:25–18:40).**
  *Isolasi.* Saat mulai, sesi opencode lain aktif di repo yang sama (branch dipindah ke `exp/dfly2-shared-kv`, `ops.cu` /
  `gpu_layers.cu` / `engine.cpp` diubah, `build/` di-rebuild 17:11, satu run GPU PID 999620 3.200 MiB di jam sebelumnya). Tidak ada
  proses yang dimatikan, tidak ada checkout/commit di working tree itu. Kode yang diukur = `git archive bb09b16` (kernel produksi
  `4b3193e`) ke `~/kiro-tmp/exp45/qwen38-engine`, build terpisah `build_exp/` (produksi, beku) dan `build_exp2/` (hook debug +
  fusi di balik env). Setiap run GPU didahului `nvidia-smi --query-compute-apps` (kosong). Protokol 102K: prompt
  `real102400.txt` dipotong di "End of the source listing" → `--state-save` prefix 101.957 token sekali (1.839,7 s, 1.394 MiB),
  lalu tiap varian `--state-load` + continuation 64 token + 256 token decode (`--temp 0 --seed 42`). Bukti: `bench/e45/`.
  *Fase 1.1 — baseline & "Lainnya".* Produksi (`build_exp`, CUDA graph): **16,06 tok/s = 62,3 ms/token** (2 run, ids identik).
  nsys (`--cuda-graph-trace=node`, run −n 129 dikurangi −n 1, /128; `bench/e45/kern_n*.csv`) per token: GEMV 29,68 ms (LPG
  401 launch + dense 48, LM head termasuk) · attention 25,49 (decode 16 + combine 16) · DeltaNet rec 2,11 (48 × 44 µs) · rotasi
  Hadamard + Q8 1,47 (257 × 5,7 µs) · **RMSNorm 1,42 (129 × 11 µs)** · DeltaNet conv/prep/permute 0,45 · residual add 0,24 ·
  SwiGLU 0,17 · KV store iso3 0,17 · QK norm + RoPE 0,06 → kernel 61,25 ms, 1.299 launch; sisa ~1,0 ms = celah GPU + head
  sampling CPU (decode_head_s 2,66 ms ada di GEMV) + salin x. "Lainnya" nyata = 6,08 ms kernel + ~1,0 ms, bukan 9 ms. CUDA graph
  sudah dipakai (T ≤ 5, posisi lewat `pos_dev`); forward T=1 tanpa graph 61,90 ms vs dengan graph 61,94 → overhead launch ≈ 0
  (GPU-bound). *Fase 1.2 — VRAM 102K* (log engine + `plan()` di `gpu_layers.cu`, t_max 512): proses 7.252,2 MiB = arena
  7.138,6 (bobot PTQ1_0 + head 5.440,4 · KV iso3 3-bit 1.250,0 = 16 layer × 2 × 102.400 × 400 B · state DeltaNet 149,6 · aktivasi
  184,4 · aktivasi terotasi + vektor tanda 56,1 · RoPE 25,0 · partial attention 12,1 · staging head 7,6 · alignment/kecil 13,4) +
  113,6 di luar arena (konteks CUDA + scratch Q8). Ruang di bawah budget 7.373: 120,8 MiB.
  *Fase 2.* **E (block-zero)**: `bench/e45/ptq1_zero_scan.py`, seluruh 209.920.000 grup: bobot nol 32,759 %, **0 grup all-zero**,
  0 grup ≥ 64 nol; histogram: 97,5 % grup tepat 42 nol, maksimum 42 (quantizer membatasi nol ≤ 42/128); decode independen 3 grup
  cocok → **coret**. **C (sparsitas aktivasi)**: hook pasca-SwiGLU, 16 langkah × 64 layer: |a| < 1e-2·max 47,6 %, < 1e-3·max
  9,4 %; neuron yang bisa dibuang dengan tetap 99 % energi L2 46,1 % (99,9 %: 24,8 %), tetapi blok 128 maupun blok 1024 yang
  seluruhnya bisa dibuang **0,0000 di semua layer**; aktivasi down_proj dirotasi Hadamard per 1024 (`quant_rot(..., 2)`) sebelum
  GEMV, jadi hanya blok 1024 utuh yang memetakan ke byte bobot yang bisa dilewati → **coret**. **D (self-speculative)**:
  update relatif residual per layer 0,13 (L4/L5/L8/L9) … 0,93 (L63); draft skip 4 layer (DeltaNet 4,5,8,9): top-1 = full 56/56,
  59,73 ms; skip 8: 54/56 (96,4 %), 57,57 ms; skip 16: 51/56 (91,1 %), 53,24 ms. Verifikasi terukur: T=1 61,90 · T=2 85,29 ·
  T=3 111,51 · T=4 140,54 · T=5 173,73 ms. Terbaik (k=1, skip 16): (53,24 + 85,29)/1,911 = 72,5 ms/token > 61,9 → **coret di
  102K** (attention tidak di-skip dan verify tidak teramortisasi). Kesalahan di tengah jalan: run pertama D memberi 100 % /
  61,94 ms karena jalur tanpa graph punya loop layer sendiri yang tidak membaca mask; diperbaiki, data A/C tidak terdampak (hook di
  `ffn()`/`attention()`). **A (page-sparse)**: q/K/V nyata 4 langkah × 16 layer × 24 head di ~102.085 posisi, softmax eksak vs
  hanya page terpilih (selalu page pertama + 2 terakhir): P=16, 10 %: oracle massa 0,869, galat relatif output 8,2e-2 (maks
  0,53); **Quest 0,661, 0,229 (maks 1,60)**; P=16, 20 %: oracle 0,932 / 4,2e-2, Quest 0,810 / 0,116; P=64 lebih buruk. Galat Quest
  10 % ≈ 34× galat int8 QRES (6,8e-3, KLD di lantai noise E38/E39). Estimasi hemat (belum diukur): attention ∝ posisi
  (0,147 / 0,598 / 1,6 ms di 4K / 32K / 102K) → 10 % page ≈ 0,22 ms/layer + skor metadata ~0,1 → ~5 ms vs 25,5 → ~42 ms/token
  ≈ 23,8 tok/s; metadata min/max P=64 int8 52 MiB (fp32 210 MiB tak muat 120,8 MiB). **B (graph + fusi)**: graph sudah ada;
  prototipe `bench/e45/fuse_bench.cu`: add + RMSNorm satu launch dengan 20 load per thread di udara, urutan elemen, add FP32,
  `block_sum`, ekspresi skala sama → **bit-identik 0/1.500 baris**, 128 batas per token di graph 1,025 → 0,322 ms. Dipasang di
  salinan (`bench/e45/exp45_hooks_and_fusion.patch`, env `QWEN_FUSE_NORM`): 102K 256 token, biner sama, 2×2 run: **61,87 / 62,01
  → 61,00 / 61,10 ms/token (16,15 → 16,38 tok/s, +1,4 %), ids identik dengan baseline produksi 256/256 di keempat run**; SASS gate
  biner `build_exp2` PASS (IDP.4A 9.541, half 0).
  *Fase 3 — keputusan.* (a) ROI tercepat & 100 % lossless: **B** (terukur −0,9 ms; kandidat lanjutan yang sama polanya: rotasi
  Q8 1,47 ms dan DeltaNet rec 2,11 ms, latensi-bound, belum dicoba). (b) Dampak puncak di 102K: **A** (estimasi +48 %, lossy, bukti
  akurasi buruk: Quest 10 % menyisakan 66 % massa → wajib KLD sebelum adopsi). Temuan sampingan terukur: verify T=5 = 2,8× T=1 di
  102K, jadi spekulasi apa pun (MTP/PLD/D) di 102K terbentur attention yang dibaca ulang per baris. Kode produksi tidak berubah.
- **E46 · QRES/CB2 end-to-end di 102K + optimasi lossless lanjutan + analisis verify multi-baris (28 Nov 18:25–19:35).**
  Isolasi sama dengan E45 (salinan `~/kiro-tmp/exp45`, `build_exp2`, state 102K yang sama); `nvidia-smi` kosong sebelum setiap run;
  kode produksi tidak berubah. Patch lengkap salinan: `bench/e46/exp45_full.patch` (hook E45, fusi, kernel int8 sebagai TU
  `attn_i8_qres.cu` / `attn_i8_cb2.cu` dibangkitkan dari `bench/attn_int8_bench.cu` + `pos_dev`, pilih via `QWEN_ATTN_I8`,
  `rotate_q8_v2` via `QWEN_ROT_V2`). SASS gate biner `build_exp2` PASS.
  *(1) QRES / CB2 end-to-end* (256 token, `QWEN_FUSE_NORM=1`, 2 run per mode, `~/kiro-tmp/attn_e2e/e46_m*`): FP32 16,40 / 16,39 tok/s
  (61,0 ms), ids = baseline produksi 256/256; **QRES 18,09 / 18,08 tok/s (55,3 ms), ids = baseline 256/256**; CB2 17,45 / 17,44
  tok/s (57,3 ms), beda mulai token 133 (140/256 posisi cocok). KLD teacher-forced 102K (`bench/e46/kld102k.cpp`, 128 langkah pada
  ids baseline, `bench/e46/kld102k_result.txt`), ref FP32 (PPL 1,3292): lantai noise FP32 40 slice KLD mean 3,16e-4 (p95 1,40e-3,
  maks 4,31e-3, top-1 128/128), 48 slice 3,23e-4 (127/128); **QRES 3,65e-4 (p95 1,43e-3, maks 4,07e-3, top-1 128/128, dNLL +0,0004 ±
  0,0018)**; CB2 3,11e-4 (128/128). Kesimpulan: QRES di lantai noise FP32 pada 102K, cocok dengan E38/E39 (4K/32K); CB2 lebih akurat
  per kernel tetapi lebih lambat, dan divergensi greedy-nya di token 133 adalah titik near-tie (KLD-nya juga di lantai noise).
  *(2a) rotasi Hadamard + Q8 bit-exact* (`bench/e46/rot_bench.cu`): thread memegang 4 elemen berurutan; FWHT h=1,2 di register,
  h=4..64 `__shfl_xor` dengan a+b / a−b pasangan yang sama, h=128..512 lewat smem double-buffer (3 barrier, bukan 10); Q8 per 32
  elemen dengan amax/qsum 8 lane (max dan jumlah integer tak bergantung urutan). 720 kasus (lebar 5120/6144/17408, T=1..4, termasuk
  nol dan baris all-zero): y, qx, dx, sx **0 beda**; 20 register, 0 spill. 257 rotasi/token di graph: 0,834 → 0,450 ms. Dipasang
  (`QWEN_ROT_V2=1`): fusi saja 60,93 → fusi + rotasi 60,45 / 60,51 ms (16,41 → 16,54 / 16,53 tok/s), ids = baseline 256/256; **fusi +
  rotasi + QRES 54,78 / 54,81 ms = 18,26 / 18,24 tok/s (+13,6 % vs 16,06), ids = baseline 256/256**.
  *(2b) DeltaNet recurrence* (`bench/e46/dnrec_bench.cu`): produksi 1 blok × 128 thread per head (48 blok di 19 SM = 2,53/SM), kolom
  state 128 float per thread di register (182 register); 48 layer di graph 1,948 ms = 156 GB/s trafik state (batas 222,5 GB/s =
  1,357 ms). Varian split2 (2 blok × 64 kolom per head, `block_sum` produksi dibangun ulang dari 2 nilai per thread, RMSNorm keluaran
  di kernel kedua) **bit-exact 60/60** tetapi: launch_bounds(64) 255 register + spill 136 B → 1,978 ms (−0,028 ms lebih lambat);
  minBlocks 4: 1,926 ms (−0,022 ms); minBlocks 6: 168 register, spill 1.124 B → 4,537 ms. Akar: total thread tetap 6.144 (satu per
  kolom, register-bound), memecah kolom antar-thread mengubah urutan jumlah. **Dicoret** (sisa ≤ 0,6 ms butuh layout state baru =
  format file state + kernel rollback berubah).
  *(3) Analisis Multi-Row Verify (tanpa kode).* Data terukur 102K: forward T=1..5 = 61,90 / 85,29 / 111,51 / 140,54 / 173,73 ms
  (E45); attention decode T=5 = 4,48× T=1 per layer (9,109 / 2,033 ms di 131072, `attn_long_test` E23); KV iso3 per layer 78 MiB
  dibaca dalam 1,59 ms = 51 GB/s (23 % DRAM) → attention decode **bukan** bandwidth-bound, melainkan issue/latency-bound (E13/E15:
  waktu ∝ 1/warp residen; tanpa memori 1,08 ms dari 2,10). Kernel sekarang (`attention_kernel_decode_iso3`, grid T·NKV × nsl/4)
  membaca dan men-decode K/V sekali per baris. Desain multi-baris yang tetap **bit-identik per baris** (syarat MTP lossless:
  baris verify harus menjumlah persis seperti decode T=1, lihat komentar `op_attention`): blok = T warp untuk (grup KV, slice) yang
  sama; per tile 16 posisi, warp bergantian men-decode kode iso3 K dan V ke smem sebagai FP32 (16 × 256 × 2 × 4 B = 32 KB, muat
  48 KB; 3 blok/SM), `__syncthreads`, lalu tiap warp menjalankan urutan instruksi baris produksi persis (q', dot 8 dim, reduce-
  scatter, softmax online per 16, akumulasi V) tetapi membaca cv dari smem. Partisi slice, pemetaan lane, dan urutan posisi tak
  berubah → nilai identik. Yang dihemat hanya load + decode per baris (perkiraan 25–30 % instruksi per posisi); FMA q·k dan p·v
  (6 head × 8 dim × 2 per lane per posisi) tetap ∝ T. Register sama dengan kernel sekarang (q/o/m/l satu baris per warp). Estimasi
  (belum diukur): attention T=5 7,1 → ~5,4 ms/layer, verify T=5 173,7 → ~146 ms (−16 %), T=2 85,3 → ~80 ms — **tidak drastis**.
  Penurunan besar butuh memotong kerja per baris: K int8 (QRES, 24 dp4a vs 48 FFMA per lane per posisi) di jalur verify, atau
  KV dibaca lebih sedikit (sparse, ditunda E45). Ekonomi spekulasi di 102K (dari angka terukur): draft gratis (PLD) butuh rata-rata
  ≥ 85,3 / 61,9 = 1,38 token diterima per siklus T=2 untuk impas; blok MTP tak muat (≈240 MB Q4_0 + KV MTP 78 MiB vs ruang 120,8 MiB).
- **E47 · Multi-Row Verify (QRES, decode iso3 bersama) + jalur verify PLD-only di 102K (28–29 Nov).**
  Written while the main repo was off limits (opencode dump-kv63, GPU locked: during the build phase no CUDA binary ran); all code lives in
  `~/kiro-tmp/exp45/qwen38-engine` (`build_exp/`), evidence copied to `bench/e47/`. Not merged into production (decision E47 below).
  **Hypothesis.** E46 measured verify T=5 = 173,7 ms at 102K and estimated a multi-row FP32 kernel at ~146 ms (−16 %) because the
  decode attention is issue/latency bound, not bandwidth bound. Combining the shared decode with the QRES int8 K path should cut the
  per-row work (24 dp4a instead of 48 FFMA per lane per position for K) and move all global loads + K table lookups into one shared
  decode per tile, which E15 suggests is about half of the per-row time.
  **Action (code, exp45 copy only).** `src/cuda/attn_i8_qres.cu`: `attn_i8_mr<TT>` (TT = 2..5), one block = TT warps for one
  (KV group, slice); per 16-position tile the warps decode the tile together into shared memory (int8 K words via a global copy
  `g_c8_mr` of the s_c8 table, built once by `build_c8_mr` with the same expressions, raw V bits, K/V block norms; 6.912 B smem), then
  each warp runs the `attn_i8<0>` row sequence (same js/je from its own n, same tile order, per-row FULL/partial, same masks,
  reduce-scatter, online softmax, V loop) on the shared values; block walks the union of the rows' ranges. Launch bounds 6/4/3/2
  blocks for TT 2/3/4/5. `ops.cu`: `QWEN_ATTN_MR=1` routes QRES verify batches (2 ≤ T ≤ 5) to it; T = 1 untouched;
  `op_attention_combine_only` for tests. `gpu_layers.cu`: table init after the arena allocation (never inside a capture).
  `engine.cpp`: `QWEN_PLD_ROLL=1` enables the verify/rollback buffers without an MTP head; `generator.cpp`: speculative loop also
  when PLD is on and the engine has rollback buffers but no MTP head (no PLD candidate → verify_T = 1 = plain decode).
  **Audit (numbers from the compiler, `ptxas -v`, sm_61, same flags as CMake).** `attn_i8_mr<2..5>` 164 registers, 0 B stack,
  0 spill; `attn_i8` QRES/CB2 168 / 0 spill; `add_rmsnorm_v2` 40 / 0; `rotate_q8_v2` 20 / 0; `build_c8_mr` 9 / 0. Pre-existing
  spills are byte-for-byte those of pristine `bb09b16` (decode v2 140/208 B, dn_rec 64, prefill 8, LPG T=4/5 16/48, tile2 356/264,
  lpg_pf 40) — no new spill. Occupancy (register-bound): TT=2 6 blocks × 2 warps = 12 warps/SM, TT=5 2 × 5 = 10. SASS gate on
  `build_exp/qwen38-engine`: PASS (IDP.4A 14.533, half arithmetic 0); `attn_i8_mr<2..5>` present in the linked binary.
  **CPU unit test** `bench/e47/mr_tiling_test.cpp` (integer expressions copied from both kernels): 25.371 pos0 values (0..20.000 and
  ±6 around every chunk boundary up to 131.072) × nsl {56, 48, 40, 100} × T 2..5: **4.326.071.064 checks, 0 failures** (per-row tile
  list = production, decode coverage, causality j < n_t, exact partition of [0, n), masked-norm index in 0..15). Rows of one block
  with different chunks: 1,32 % of blocks in this boundary-heavy set; positions decoded once vs consumed per row: 9,83e9 vs 3,39e10
  (3,45 rows share each decode on average).
  **Static VRAM plan for PLD-only at 102K** (plan() constants, t_max 256, roll_t 5): rollback buffers 164,7 MiB; halving t_max frees
  120,2 MiB; headroom 120,8 → ~76,3 MiB. The state file fingerprint holds no t_max / roll fields, so the E45 state stays valid if
  all 64 layers stay on the GPU (the script checks it on every run).
  **Estimate, NOT measured** (from E45/E46 numbers: QRES T=1 1,21 ms/layer, FP32 T=1 1,59, E15 memory ≈ half of the per-row time):
  attention T=5 per layer ~3,9 ms (FP32 per-row 7,1) → verify T=5 ~122 ms, T=2 ~65 ms (FP32 85,3). PLD break-even against the
  E46 T=1 package (54,8 ms): about 65 / 54,8 = 1,19 tokens per T=2 cycle.
  **Prepared, not run:** `bench/e47/mr_test.cu` (bit-exact partials MR vs per-row QRES for n up to 102.400, T 2..5, + per-layer timing
  FP32 / QRES per-row / QRES MR) and `bench/e47/run_pld_verify_102k.sh` (preflight → mr_test gate → base → E46 → PLD max 1/2/4 ×
  {FP32, QRES, QRES-MR} with token match → KLD → SUMMARY.md).
  *Run 29 Nov 2026 02:04–02:30 (GPU free at start, `WAIT_MIN=240`), measured numbers.*
  **First run (02:04, `results_20261129_0204`) — bug.** mr_test, base, e46 and KLD ran; all 9 PLD runs stopped with
  `error: dn_snapshot: rollback buffers were not allocated`. Root cause: `Engine::dn_snapshot` still tested
  `cfg_.mtp_steps > 0 && mtp_ok_` instead of the buffers themselves. Fix (exp45 copy): `if (on && roll_t_ < 1)` — same result for the
  MTP path (roll_t_ > 0 exactly when MTP verify is on). A second start (02:16) used the old binary because `ninja ... kld102k` failed
  on an unknown target before building anything; it was stopped (its orphaned `base` engine, my own process, killed by PID) and its
  partial folder deleted. Final run: `results_20261129_0218`, binary rebuilt 02:17, SASS gate PASS.
  **mr_test (gate).** 32 (n, T) cases (n = 100, 4097, 32769, 50173/50176/50179, 102021, 102400; T = 2..5): multi-row partials ==
  per-row QRES partials, **0 differing**. One attention layer incl. combine at n = 102400 (best of 20, ms), FP32 decode v2 / QRES
  per-row / QRES multi-row: T=1 1,582 / 1,225 / –; T=2 2,916 / 2,312 / **2,794**; T=3 4,266 / 3,384 / **3,528**; T=4 5,612 / 4,442 /
  **3,933**; T=5 6,920 / 5,465 / **5,642**. The multi-row kernel only wins at T=4 (−11 % vs QRES per-row) and is slower at T=2
  (+21 %), T=3 (+4 %), T=5 (+3 %). Estimate of the plan (T=5 ~3,9 ms/layer) was wrong by 45 %. Likely cause (not yet isolated):
  the shared decode is load → barrier → compute → barrier per tile with no prefetch, so the global-load latency that 12 independent
  warps hide in the per-row kernel is exposed to all T warps of a block at once; T=5 also has 10 resident warps per SM (2 blocks)
  vs 12. Next step if pursued: software-pipeline the decode (issue tile k+1 loads before computing tile k, double-buffered smem).
  **End-to-end, 256 tokens from the 102K state (`SUMMARY.md`).** Production `bb09b16`: 16,161 tok/s (61,88 ms). E46 package (fusion +
  rotation v2 + QRES, T=1): **18,228 tok/s (54,86 ms), ids == base 256/256**. PLD only (QWEN_PLD_ROLL=1, --tmax 256, --verify-t 5,
  64 layers on the GPU in every run): pld-max 1: FP32 16,451 / QRES 18,172 / QRES-MR 18,072; pld-max 2: 16,427 / 18,168 / 18,147;
  pld-max 4: 16,133 / 17,869 / 17,848 tok/s. **All 9 PLD runs: ids identical to base and to e46 (256/256)** — speculation stays
  lossless with FP32, QRES per-row and QRES multi-row verify. PLD activity: 251 / 248 / 244 cycles, PLD hits 9 / 8 / 8 (3,2–3,6 % of
  cycles), drafts 9 / 16 / 32, accepted 4 / 7 / 11 (44 % / 44 % / 34 %), accept_hist pld4 [240, 1, 1, 0, 2]. On this request (an
  English explanation of a 100K source listing) the 3/4-gram matcher rarely fires, so PLD saves at most 11 forward passes and its
  failed verify batches cost more: no gain, pld-max 4 is −2 % vs E46.
  **KLD 102K** (128 teacher-forced steps on the ids of base): FP32 40-slice noise floor KLD mean 3,163e-4 (p95 1,398e-3, max 4,312e-3,
  top-1 128/128); QRES 3,652e-4 (p95 1,427e-3, max 4,071e-3, top-1 128/128, dNLL +0,00043 ± 0,00176) — same as E46.
  **Decision.** Best measured configuration at 102K stays the E46 package: 18,23 tok/s (+12,8 % vs 16,16 in the same session), ids
  identical, KLD at the FP32 noise floor. PLD and the multi-row verify kernel bring nothing on this workload; the multi-row kernel is
  correct (bit-exact) but needs pipelining before it can help even where speculation does pay (only T=4 is faster today).
- **E48 · merge paket E46 ke produksi (`exp/dfly2-shared-kv`, di atas `9eaaa53` opencode, 29 Nov 02:30–03:00).** Aksi: diterapkan
  langsung ke versi HEAD (perubahan DFly2 opencode utuh), tanpa hook E45, tanpa PLD rollback, tanpa kernel Multi-Row/CB2 E47:
  `ops.cu` `add_rmsnorm_v2_kernel` + `op_add_rmsnorm_rows`; `gpu_layers.cu` add residual ditunda ke RMSNorm berikutnya **hanya di dua
  loop layer** (`run_layers` dan loop forward tanpa graph, flush sebelum x dibaca/tap), pemanggil lain (`mtp_forward`, streaming
  prefill) tetap add biasa — default on, `QWEN_FUSE_NORM=0` mematikan; `ternary_gemv.cu` `rotate_q8_v2` default on, `QWEN_ROT_V2=0`
  mematikan; `src/cuda/attn_i8_qres.cu` (QRES, dari `bench/attn_int8_bench.cu`) opt-in `QWEN_ATTN_I8=1`, dan **tidak dipakai saat
  sideband block-max DFly2 aktif** (kernel int8 tak menulis sideband; flag host `g_blockmax_armed` di-set oleh
  `op_attention_arm_blockmax` / `op_attention_set_blockmax`, urut dengan enqueue sehingga benar juga di dalam capture); setter tes
  `op_attention_set_i8` / `op_attention_set_nsl`. Build `ninja -j4`: bersih. SASS gate: run pertama FAIL di `ops` karena komentar
  baru memuat string `__dp4a` (gate menghitung panggilan di source; `ops.cu` tak memanggil dp4a) → komentar diubah → **PASS** (biner
  IDP.4A 10.309, half 0); `add_rmsnorm_v2`, `rotate_q8_v2`, `attn_i8` 0 spill. Tes unit: verify_t17_test 32/32, ptq1_lpg_test 57/57,
  ternary_ab_test 180/180 bit-identik, dn_rollback_test 9/9, attn_long_test 131072 PASS. 102K dari state E45, 256 token, ids vs produksi
  lama `bb09b16` (`~/kiro-tmp/merge_e46/`): default **16,471 / 16,443 tok/s (60,71 / 60,82 ms), identik 256/256**;
  `QWEN_ATTN_I8=1` **18,194 / 18,221 tok/s (54,96 / 54,88 ms), identik 256/256**; opt-out `QWEN_FUSE_NORM=0 QWEN_ROT_V2=0` 16,036 tok/s
  (62,36 ms), identik — 64 layer di GPU, arena 7.138,6 MiB tak berubah.
- **Alternatif yang ditimbang dan ditolak tanpa eksekusi:** decode ALU/polinomial
  pengganti LDS, PRMT byte-select (biaya per-elemen setara), replikasi tabel lintas
  bank (matematika bank tak menyelesaikan), prefetch ke register (96 register untuk 32
  posisi — meledakkan budget), staging shared memory tanpa cp.async/TMA (Pascal tidak
  punya jalur satu-warp), dan **producer–consumer warp specialization** (1 warp loader +
  4 warp compute, ring buffer smem + named barrier; conflict-free terverifikasi untuk
  pola baca 100 B/row) — kandidat serius, belum dieksekusi.

**Status akhir rantai (diperbarui setelah E23):** fix ter-commit: `f6590f0` (pair-table,
E7/E9, -20 %) dan `4b3193e` (tile penuh tanpa cabang + 56 slice + unroll V 4, E13/E19/E23,
total ~-38 %). Terbukti: kernel dibatasi latensi (waktu ∝ 1/warp residen, E13), prefetch L1/L2
tidak berguna (E16/E17), pemisahan kepala dan reduksi per-4 tidak menolong (E12/E14/E21).
Terbuka: bank conflict tabel 64 entri ≈ 0,2 ms (E18), paparan memori sisa, dan satu-satunya
kandidat struktural yang belum dieksekusi — producer–consumer warp specialization (1 warp
loader + 4 warp compute, ring smem + named barrier). Wajib sebelum klaim tok/s: jalankan engine
penuh di 102K dan cek ids MTP identik dengan run tanpa MTP.

### Sesi max-tps (exp/max-tps-rust, 30 Nov 2026)

Rantai riset maksimalisasi tok/s Bonsai 2.5 (termasuk host Rust) dicatat di
`qwen38-engine/bench/max_tps/EXPERIMENT-LOG.md` (entri E-M*), hasil mentah di `qwen38-engine/bench/max_tps/results/`.

FEAT-003 (kernel/graph/prefill, E-M12..E-M24): temuan utama E-M20/E-M21 — kartu ada di link PCIe **x1** (gen3 x1, ~0,9 GB/s), sehingga
salinan logits 1 MB per token (1,2 ms) adalah ~3,3 % waktu token; argmax greedy di GPU (4 byte per baris) memberi +3,8 % (tanpa MTP) dan
+12,7 % / +19 % (MTP 2 tetap / adaptif), ids identik. Tambahan: satu launch GEMV untuk matriks yang berbagi input (+1,3 % bersama 3 blok/SM),
argmax AVX2 host (+0,4 %). Ditolak dengan alasan: silu dilipat ke rotasi, GEMV muat 16 byte, fork graph alpha/beta, prefetch bobot, staging aktivasi parsial,
exact-I2F prefill. Ringkasan angka: `bench/max_tps/EXPERIMENT-LOG.md` E-M24.

FEAT-RK (kernel GPU di Rust, E-RK1..E-RK10): GEMV PTQ1_0 T=1, attention decode iso3 dan dn_rec diport ke Rust (rustc NVPTX + patch PTX + ptxas; rute rust-cuda juga dicoba),
bit-identik di data model nyata (QWEN_RUST_CHECK), opt-in `QWEN_RUST`. Rust tidak lebih cepat dari C++ dengan tuning yang sama; tuning yang ditemukan saat porting
(konversi fp16 tanpa cabang di attention: 102K +11,1 %, prolog GEMV, tekanan register dn_rec, ukuran blok konstan) dibawa balik ke C++ dan menjadi default (lossless, ids identik):
4K +2,5 %, 32K +6,9 %, 102K +12,8 % dibanding FEAT-003. Ringkasan: `bench/max_tps/EXPERIMENT-LOG.md` E-RK10.

FEAT-005 (hasil akhir, E-M31): tabel sebelum/sesudah bd1a69b vs cabang (4K 28,02 -> 30,35; 32K 21,97 -> 24,62; 102K 16,36 -> 18,76; MTP 2 +17 %; Rust opt-in sama dengan C++ dalam +-0,4 %), regresi penuh lulus: `qwen38-engine/bench/max_tps/RESULTS.md`.

---

*Kisah di atas disusun ulang pada 28 Nov 2026 dengan membaca transkrip kedua sesi
(`~/.kiro/sessions/5b1192a7a7c672ca/…`) — tidak ada klaim yang ditulis dari ingatan.*
