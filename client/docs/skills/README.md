# Bukti kompatibilitas skill obra/superpowers (issue #102)

Kriteria #81 yang dijawab: *"Kompatibel dengan obra/superpowers (MIT). Bukti: library itu terpasang, dan
minimal satu skill-nya terbukti dipanggil dan diikuti di sesi nyata."*

Semua angka di bawah terukur di mesin acuan (GTX 1070 Ti, engine `Ternary-Bonsai-2.5-27B-PTQ1_0`,
konteks 16384). Tidak ada mock: model yang memanggil skill adalah model asli yang berjalan di engine.

## Yang dipasang

| Item | Nilai |
|---|---|
| Sumber | `https://github.com/obra/superpowers.git` (MIT) |
| Versi | v7.0.2, commit `22f0b463e7a5e579904dd6211a520321035526f7` |
| Cara pasang | `git clone --depth 1 https://github.com/obra/superpowers.git ~/skills/superpowers` lalu salin `skills/*` ke `~/.config/qwen38-client/skills/` |
| Jumlah skill | **15** (`brainstorming`, `writing-plans`, `executing-plans`, `systematic-debugging`, `test-driven-development`, `using-git-worktrees`, `verification-before-completion`, dan lainnya) |
| Verifikasi isi | `diff -rq ~/skills/superpowers/skills/brainstorming ~/.config/qwen38-client/skills/brainstorming` → tanpa beda |

Folder user mengikuti OS: `~/.config/qwen38-client/skills/` di Linux, padanannya di Windows/macOS.
Tiap skill adalah folder dengan `SKILL.md` (front-matter `name` + `description`) — persis format yang
dimuat mesin skill klien. Skill proyek dari `.agents/skills/` dan `.claude/skills/` juga tetap dipindai.

## Deteksi

`qwen38-client doctor` (keluarannya penuh: [`doctor-skills.txt`](doctor-skills.txt)):

```text
SIAP — qwen3.8-27b, konteks 16384 token
instruksi tidak ada berkas instruksi   skill 15 terdaftar
```

## Ukuran indeks (progressive disclosure)

Hanya nama + deskripsi skill yang masuk konteks; isi skill baru dimuat ketika tool `skill(name)` dipanggil.

| Run | `usage.prompt_tokens` |
|---|---|
| 15 skill terpasang | **903** |
| folder skill dikosongkan | **395** |
| selisih (indeks 15 skill) | **508 token** (≈ 34 token per skill) |

Cara ukur: dua request `-p` yang sama persis ("Balas dengan satu kata: siap", `--output json`) dari
folder kerja kosong; angka diambil dari `usage.prompt_tokens` yang dihitung tokenizer engine, bukan
estimator klien. Daftar tool di system prompt identik pada kedua run (blok tool bersifat statis), jadi
selisihnya hanya indeks skill.

## Sesi nyata: skill dipanggil dan diikuti

Prompt user (bahasa Indonesia, sesuai bahasa user):

```text
Brainstorm satu ide fitur untuk aplikasi catatan pribadi. Ikuti skill brainstorming yang tersedia sebelum menjawab.
```

Model memanggil tool skill pada giliran pertama — potongan mentah dari stream:

```json
{"name":"skill","arguments":{"name":"brainstorming"}}
```

Transkrip lengkap: [`session-brainstorming.txt`](session-brainstorming.txt), keluaran mentah klien:
[`session-brainstorming.json`](session-brainstorming.json).

Jawaban akhir (bagian yang dilihat user) mengikuti isi skill: satu pertanyaan terbuka tentang hal
terbesar yang belum jelas, beserta alasan kenapa jawabannya menentukan arah ide — persis aturan skill
`brainstorming` ("ask one open question ... explain why you're asking"), dan dalam bahasa user:

```text
Saya cek dulu: folder kerja kosong, jadi ini ide untuk awal baru — tidak ada kode yang perlu saya pertimbangkan.

Sebelum saya usulkan satu ide, satu pertanyaan: apa yang paling membuatmu frustrasi saat menggunakan
catatan pribadi sekarang, dan apa yang akan berubah kalau frustrasi itu hilang? Jawaban ini menentukan
arah ide yang saya tawarkan.
```

Angka run tersebut: 3 giliran, tool `ok` 2 / `ditolak` 2, `prompt_tokens` 4694, `completion_tokens` 924,
184,1 detik. Dua tool yang ditolak adalah percobaan `glob`/`run_command` tambahan dari model yang
ditegakkan kebijakan izin klien — bukan kegagalan skill.

## Yang belum ada (dinyatakan apa adanya)

- Klien **tidak** memasang superpowers otomatis; pemasangan di atas manual (satu `git clone` + salin).
- Biaya indeks tumbuh linear (± 34 token per skill). Dengan 15 skill nilainya 508 token; anggaran
  konteks per #81 ("indeks skill ≤ 1.024 token") masih aman, tapi tidak untuk ratusan skill.
- Bukti ini memakai model dan engine di mesin acuan; belum diuji di Windows.
- Sesi di atas memakai mode `-p` (satu prompt). Alur TUI interaktif memakai jalur skill yang sama
  (tool `skill` sama, pemanggilan sama).
