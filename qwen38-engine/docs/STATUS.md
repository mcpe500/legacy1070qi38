# Status qwen38-engine — 2026-11-29

Branch `exp/dfly2-shared-kv` (berisi semua pekerjaan `exp/bonsai-2.5-vs-2` + DFly2 issue #70 + paket E46).
Mesin acuan: GTX 1070 Ti 8 GB (Pascal SM 6.1, driver 580.178.04, CUDA 12.6.85), Ryzen 5 2400G (4 core fisik, AVX2),
16 GB DDR4. Semua angka: `taskset -c 0-3`, `--temp 0 --seed 42`, satu proses GPU pada satu waktu.
Rantai riset lengkap (hipotesis → aksi → angka → keputusan): [`../../spec/AGENTS/KIRO-USAGE.md`](../../spec/AGENTS/KIRO-USAGE.md)
§ Riwayat Sesi, entri E1–E48. Riwayat Stage 1–5: [`AFK_STATUS.md`](AFK_STATUS.md).

## 1. Posisi sekarang (angka terukur)

Model utama: **Ternary Bonsai 2.5 27B `PTQ1_0`** (5,99 GB, 1,75 bit/bobot), 64 layer di GPU.

| Skenario | Hasil | Sumber |
|---|---|---|
| Decode 102K (satu request ChatML 102.021 token, 256 token keluar), default, setelah sesi max-tps (2026-12-02) | **19,39 tok/s** (51,6 ms/token), ids identik | `bench/max_tps/RESULTS.md`, `bench/max_tps/results/final_repro102k_SUMMARY.md` |
| Decode 102K, `QWEN_ATTN_I8=1` (attention int8-K), setelah sesi max-tps | **19,20 tok/s** (52,1 ms/token) | idem |
| Decode 102K default / int8-K sebelum sesi max-tps | 16,46 / 18,2 tok/s (60,7 / 54,8 ms/token) | E48, `bench/repro/` |
| Decode 102K, kernel sebelum E46 (`bb09b16`) | 16,06 tok/s (62,3 ms/token) | E45 |
| Prefill 102K (101.957 token) | 55,4 tok/s (1.839,7 s) | E45 |
| Decode 4K, ChatML coding, tanpa MTP / MTP 2 (head bawaan 2.5), setelah sesi max-tps (2026-12-02) | 30,09 / 55,79 tok/s (MTP lossless) | `bench/max_tps/RESULTS.md` |
| Decode 4K, ChatML coding, tanpa MTP / MTP 2, sebelum sesi max-tps | 26,65 / 44,13 tok/s (MTP lossless) | `bench/results/bonsai25_vs_2/lpg_kernels.md` |
| Prefill prompt 4K nyata | 112,6 tok/s | idem |
| Needle 32K + round-trip state | prefill 83,6, decode 18,94 tok/s, PASS | idem |
| Kualitas (WikiText-2 PPL) | Bonsai 2.5 10,245 · Bonsai 2 8,000 · Qwen Q4_K_M 5,916 | `bench/results/bonsai25_vs_2/REPORT.md` |
| KLD 102K int8-K vs FP32 | 3,65e-4 (lantai noise FP32: 3,16e-4), top-1 128/128 | E46 |

Rincian waktu per token di 102K (nsys, E45): GEMV 29,7 ms (dekat batas bandwidth 25,7 ms) · attention 25,5 ms ·
DeltaNet 2,6 ms · rotasi Hadamard+Q8 1,5 ms · RMSNorm 1,4 ms · lainnya ~1 ms. VRAM 102K: 7.252 MiB (bobot 5.440,
KV iso3 1.250, state DeltaNet 150, aktivasi 240, RoPE/partial/staging/alignment 58, konteks CUDA + scratch 114) dari budget
7.373 MiB.

## 2. Kelengkapan

| Area | Status | Catatan |
|---|---|---|
| Stage 1–5 (loader, CPU ref, CUDA SM61, KV iso3, MTP + rollback, sampler, server, WebUI) | ✅ selesai | `AFK_STATUS.md` |
| Jalur Ternary Bonsai 2 / 2.5 (`Q2_0`, `PTQ1_0`), basis Hadamard, head MTP bawaan 2.5 | ✅ selesai | MTP lossless di 4K |
| Kernel PTQ1_0 LPG (decode T≤5, prefill) | ✅ selesai, default | GEMV ~89 % bandwidth DRAM |
| Attention iso3 decode v2 (tile penuh, 56 slice) | ✅ selesai, default | E19–E23 |
| Fusi residual add + RMSNorm, rotasi FWHT register | ✅ selesai, default, bit-identik | E45–E48 (`QWEN_FUSE_NORM=0`, `QWEN_ROT_V2=0` mematikan) |
| Attention int8-K (QRES) | ✅ tersedia, **opt-in** `QWEN_ATTN_I8=1` | tidak bit-identik (KLD di lantai noise); tidak aktif saat sideband DFly2 menyala |
| Konteks 102K–131K end-to-end (prefill nyata + state save/load) | ✅ terukur di 102K | 131072 hanya probe kedalaman |
| Reproduksi satu perintah | ✅ `scripts/get_models.sh` + `bench/repro/repro_102k.sh` | ids referensi dan prompt persis ikut di-commit |
| Drafter DFly2 shared-KV (issue #70, opencode) | ⚠ eksperimen | flag `QWEN_MTP_SHARED_KV`, `QWEN_MTP_SPARSE`; log `bench/dfly2/EXPERIMENT-LOG.md` |
| Looped Bonsai 2.5 (`--loop-passes N`, adapter Looped-Qwen3.8-27B v3.1/v3) | ✅ jalur nyata, teruji; **tidak jadi default** | oracle MLX tier A+B, invarian tier C (cache per-pass, rollback, MTP lossless dalam satu engine, state, server). Decode 4K: 27,99 / 21,18 / 17,31 tok/s (T=1/2/3), 32K: 22,41 / 17,06 / 13,97; +MTP T=2 30,6–39,6 tok/s; VRAM puncak 32K T=3 6959 MiB. AIME-2024 1..18 (4096 token): 9 / 7 / 5 benar, LoopCD 6–7: looping tidak membantu Bonsai 2.5 (E-L8..E-L10, `bench/looped_bonsai25/`) |
| Spekulasi di 102K | ⚠ belum menang | MTP: blok MTP tak muat VRAM di 102K; PLD-only: lossless tetapi hit 3 % (E47) |
| Kernel verify multi-baris | ⚠ prototipe, tidak di produksi | bit-exact, hanya T=4 lebih cepat (E47, `bench/e47/`) |
| Kualitas pada konteks panjang (retrieval > 32K) | ❌ belum diukur | needle 32K PASS saja |
| Format `PQ2_0`, state file portable, uji WebUI di browser | ❌ belum | |

## 3. Yang sudah dicoba dan dicoret (dengan bukti)

| Ide | Hasil | Entri |
|---|---|---|
| Trik aritmetika/bit-packing GEMV (SWAR, packing non-kontigu, float8, bit-slice) | dp4a tetap tercepat; GEMV sudah memory-bound | E31, E40, E42, E43 |
| Producer–consumer warp specialization attention | 2,7× lebih lambat (register) | E27–E30 |
| Sparsitas aktivasi down_proj | 0 blok 1024 yang bisa dilewati (rotasi Hadamard) | E45 |
| Block-zero PTQ1_0 | 0 grup all-zero; quantizer memaku nol ≤ 42/128 | E45 |
| Self-speculative layer skip di 102K | 72,5 ms/token > 61,9 | E45 |
| Page-sparse attention (Quest) 10 % | galat output 34× QRES; ditunda | E45 |
| V int8, CB2 untuk produksi | V int8 lebih lambat; CB2 lebih akurat tapi −14 % saja | E35, E41, E46 |
| Optimasi DeltaNet recurrence | ≤ 0,03 ms; dibatasi register | E46 |

## 4. Langkah berikutnya yang masuk akal

1. Verify multi-baris dengan decode ter-pipeline (prefetch tile berikut + double buffer) — hanya berguna bersama drafter
   ber-acceptance tinggi (E47).
2. Muatkan blok MTP di 102K (≈240 MB Q4_0 + 78 MiB KV) atau drafter DFly2 shared-KV, lalu ukur acceptance nyata.
3. Uji kualitas retrieval > 32K (needle 64K / 102K) sebelum mengklaim kemampuan konteks panjang.

## 5. Cara mereplikasi

Lihat README (`## Mulai dari nol`): instal prasyarat → `git clone --recurse-submodules` → build llama.cpp (submodule
`engine/llama.cpp`, fork iso3 `36dbad3`) → build engine `ninja -C build -j4` → `scripts/get_models.sh` →
`bench/repro/repro_102k.sh`. Hasil yang diharapkan ada di ringkasan skrip dan di tabel bagian 1.
