# qwen38-engine

Engine inferensi khusus (C++/CUDA, tanpa runtime llama.cpp saat inferensi) untuk **Qwen3.8-27B** dan **Ternary Bonsai 2 / 2.5
27B** pada GTX 1070 Ti 8 GB (Pascal SM 6.1), Ryzen 5 2400G (Zen 1, AVX2), dan 16 GB DDR4.

**Status 2026-11-29:** Stage 1–5 selesai; jalur Ternary Bonsai 2.5 dengan konteks **102K end-to-end** (prefill nyata + state
save/load) berjalan **19,4 tok/s** (default, ids identik dengan referensi; 16,5 sebelum sesi max-tps, ukuran 2026-12-02, `bench/max_tps/RESULTS.md`) atau **19,2 tok/s** dengan attention int8-K
(`QWEN_ATTN_I8=1`, KLD di lantai noise FP32). Posisi lengkap dan kelengkapan: [`docs/STATUS.md`](docs/STATUS.md). Rantai riset
(E1–E48): [`../spec/AGENTS/KIRO-USAGE.md`](../spec/AGENTS/KIRO-USAGE.md). Riwayat Stage 1–5: [`docs/AFK_STATUS.md`](docs/AFK_STATUS.md).

## Mulai dari nol (replikasi)

### Prasyarat

| Komponen | Versi acuan (yang dipakai untuk semua angka) | Minimum yang diharapkan |
|---|---|---|
| GPU | GTX 1070 Ti 8 GB (SM 6.1) | Pascal SM 6.1+; hasil angka hanya berlaku untuk kartu ini |
| Driver NVIDIA | 580.178.04 | yang mendukung CUDA 12.x |
| CUDA Toolkit | 12.6.85 (`/usr/local/cuda-12.6`) | 12.x dengan dukungan `sm_61` |
| OS | Ubuntu 22.04.5 LTS | Linux x86-64 |
| CPU | Ryzen 5 2400G, AVX2 + FMA | AVX2 |
| RAM | 16 GB | 16 GB (budget engine 14,2 GB) |
| Disk | — | ~8 GB untuk Bonsai 2.5 + state 102K 1,4 GB; 17 GB lagi untuk Qwen |
| Build | CMake 4.4, Ninja 1.13, g++ 11.4, git 2.34 | CMake ≥ 3.20, Ninja, g++ ≥ 11 |
| Python | 3.10 (skrip bench/test, tanpa paket pip) | 3.8+ |

```bash
sudo apt install build-essential cmake ninja-build git python3 curl   # CUDA Toolkit dipasang terpisah (developer.nvidia.com)
```

### 1. Clone dan build

```bash
git clone --recurse-submodules --shallow-submodules https://github.com/mcpe500/legacy1070qi38.git
cd legacy1070qi38                       # untuk hasil terbaru: git checkout exp/dfly2-shared-kv

# a) ggml dari submodule engine/llama.cpp (fork iso3, commit 36dbad3), sekali saja (~20 menit)
cmake -S engine/llama.cpp -B engine/llama.cpp/build-iso3 \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF   # tanpa unduhan aset WebUI llama.cpp (gagal di clone shallow)
cmake --build engine/llama.cpp/build-iso3 -j4

# b) engine
cd qwen38-engine
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_SRC="$PWD/../engine/llama.cpp" -DLLAMA_BUILD="$PWD/../engine/llama.cpp/build-iso3"
ninja -C build -j4                      # selalu -j4 (aturan proyek)
scripts/sass_gate.sh                    # wajib PASS: IDP.4A ada, 0 aritmetika half
```

`scripts/setup.sh` memeriksa lingkungan (CUDA, driver, CPU, RAM, tool) dan menulis laporan ke `docs/setup-report.md`.
Default CMake mencari `$HOME/llama.cpp` dan `$HOME/llama.cpp/build-iso3`; dua opsi `-D` di atas mengarahkannya ke submodule.

### 2. Unduh model

```bash
scripts/get_models.sh                   # Ternary Bonsai 2.5 27B PTQ1_0 (5,99 GB) + cek sha256
scripts/get_models.sh bonsai25-mtp      # Bonsai 2.5 dengan head MTP bawaan (6,23 GB), untuk MTP di konteks pendek
scripts/get_models.sh qwen              # Qwen3.8-27B UD-Q4_K_M (16,56 GB), model referensi hibrida CPU/GPU
```

Skrip bisa dilanjutkan bila terputus (curl `-C -`), menaruh berkas di `~/models/...` (`MODELS=` untuk lokasi lain), dan
memakai `HF_TOKEN` bila disetel.

### 3. Jalankan

```bash
M=$HOME/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf
P='<|im_start|>user
Explain what a hash map is in two sentences.<|im_end|>
<|im_start|>assistant
<think>

</think>

'
taskset -c 0-3 ./build/qwen38-engine -m "$M" --gpu-layers auto --ctx 4096 --parse-special -p "$P" -n 128 --temp 0 --seed 42
```

Bonsai 2.5 dilatih untuk chat: pakai template ChatML dan `--parse-special` (pada teks mentah ia sering langsung berhenti).
Engine mencetak teks ke stdout dan satu baris JSON statistik (`decode_tok_s`, `prefill_tok_s`, VRAM, ids) ke stdout di akhir.

Server + WebUI (OpenAI-compatible, SSE):

```bash
MODEL="$M" scripts/serve.sh --gpu-layers auto --ctx 32768
# buka http://127.0.0.1:8080/   atau   curl -N http://127.0.0.1:8080/v1/chat/completions -d '{"messages":[...],"stream":true}'
```

### 4. Reproduksi angka 102K

```bash
bench/repro/repro_102k.sh               # prefill 102K sekali ke state (~31 menit), lalu 3 konfigurasi decode (~1 menit/konfig)
KLD=1 bench/repro/repro_102k.sh         # + KLD teacher-forced attention int8 vs lantai noise FP32
```

Prompt yang dipakai ikut di repo (`bench/repro/prompt102k_*.txt`, dicek sha256), begitu pula ids keluaran referensi
(`expected_ids_102k.json`). Hasil di mesin acuan (`~/qwen38-repro/SUMMARY.md`):

| Konfigurasi | Decode | ids |
|---|---:|---|
| `fp32_ref` (`QWEN_FUSE_NORM=0 QWEN_ROT_V2=0`, kernel sebelum E46) | 18,55 tok/s (2026-12-02; 16,09 sebelum max-tps) | identik dengan referensi 256/256 |
| `default` | 19,39 tok/s (2026-12-02; 16,46 sebelum max-tps) | identik 256/256 |
| `int8` (`QWEN_ATTN_I8=1`) | 19,20 tok/s (2026-12-02; 18,25 sebelum max-tps) | identik 256/256 (KLD 3,65e-4 vs lantai noise 3,16e-4, diukur sebelum max-tps) |

## Yang diimplementasikan

- Loader GGUF read-only + tokenizer BPE dan chat template.
- Arsitektur hibrida Qwen3.8: 64 layer = 16 × (3 Gated DeltaNet + 1 Gated Attention).
- CPU AVX2/FP32 dan CUDA SM 6.1 dengan GEMV terkuantisasi, `__dp4a`, RMSNorm, SwiGLU, RoPE, Gated DeltaNet, rollback state,
  dan GQA dengan KV `iso3` (3 bit).
- Prefill bertahap, cache prefix multi-turn, sampler llama.cpp-like, MTP + rollback DeltaNet, adaptive MTP, dan PLD.
- Server HTTP/SSE OpenAI-compatible dan WebUI satu berkas.
- Mode Ternary Bonsai `Q2_0` / `PTQ1_0` (Bonsai 2 dan 2.5): kernel CUDA, rotasi Hadamard, permutasi grouped-V, deteksi
  otomatis dari metadata `prism.hadamard`; head MTP bawaan Bonsai 2.5 (`-mtp.gguf`) dan sidecar `--mtp-gguf`.
- Kernel PTQ1_0 lane-per-group (decode T ≤ 5 dan prefill), ~89 % bandwidth DRAM pada decode.
- Attention hingga **131072 posisi** (Bonsai): prefill query-tiled dengan K/V reuse, decode v2 per-slice (56 slice, tile penuh
  tanpa cabang); baris verify MTP menjumlah persis seperti decode 1 token (spekulasi tetap lossless).
- Fusi residual add + RMSNorm dan rotasi Hadamard + Q8 berbasis register (bit-identik, default) — E45/E46.
- Attention int8-K (QRES, `QWEN_ATTN_I8=1`) — E32–E46.
- Auto-fit layer GPU terhadap budget VRAM, arena host terukur, guard RAM 14,2 GB, `--state-save` / `--state-load`.
- Eksperimen drafter DFly2 shared-KV (issue #70): `QWEN_MTP_SHARED_KV`, `QWEN_MTP_SPARSE`, `--dump-kv63`; log di
  [`bench/dfly2/EXPERIMENT-LOG.md`](bench/dfly2/EXPERIMENT-LOG.md).
- Alat opsional `tools/bonsai_mtp_train/` (korpus, distilasi head MTP, injeksi `blk.64`).

## Saklar lingkungan (environment)

| Variabel | Default | Efek |
|---|---|---|
| `QWEN_FUSE_NORM` | 1 | residual add dilebur ke RMSNorm berikutnya (bit-identik); `0` = kernel terpisah |
| `QWEN_ROT_V2` | 1 | rotasi Hadamard + Q8 di register/shuffle (bit-identik); `0` = kernel lama |
| `QWEN_ATTN_I8` | 0 | `1` = attention decode int8-K (lebih cepat ~22 %/layer, tidak bit-identik, KLD di lantai noise) |
| `QWEN_ATTN_DEC` | 1 | `0` = kernel decode split-K lama |
| `QWEN_MTP_SHARED_KV`, `QWEN_MTP_SPARSE` | 0 | drafter DFly2 shared-KV (eksperimen issue #70) |
| `QWEN_MT_DOT` | 1 | `0` = jalur CPU multi-token dimatikan (dipakai `tests/server_test.py`) |

Saklar `QWEN_PTQ1_*` lain di `src/cuda/ternary_gemv.cu` hanya untuk tuning kernel.

## Opsi CLI penting

| Opsi | Arti |
|---|---|
| `-m MODEL.gguf` | path GGUF (wajib) |
| `-p TEKS` / `-f FILE`, `--parse-special` | prompt; `--parse-special` mengubah token ChatML menjadi token khusus |
| `-n N`, `--temp`, `--seed`, `--top-k`, `--top-p`, `--min-p` | generasi dan sampler |
| `--ctx N` | konteks; maks 8192 pada jalur Qwen K-quant, 131072 pada jalur Ternary |
| `--gpu-layers N\|auto` | jumlah layer GPU atau auto-fit terhadap `--vram-budget-mib` (default 7373) |
| `--kv iso3\|f32` | format KV GPU |
| `--tmax N` | batch prefill terbesar (default 512; lebih kecil = VRAM aktivasi lebih kecil) |
| `--mtp-steps 0..3`, `--mtp-adaptive 0\|1`, `--gen-mtp-steps 0..3`, `--mtp-gguf FILE` | MTP |
| `--pld 0\|1`, `--pld-max N` | prompt lookup decoding (butuh jalur draft MTP) |
| `--state-save FILE`, `--state-load FILE` | simpan prefill ke berkas / lanjutkan dari berkas (prompt berikutnya harus memperpanjang token tersimpan) |
| `--depth-bench N` | probe biaya decode pada posisi N dengan KV kosong (bukan prefill penuh) |
| `--gpu-head`, `--gpu-mtp`, `--fit-ctx-for-gpu-head 1` | penempatan LM head / blok MTP |
| `--loop-passes 1..4`, `--loop-adapter v3.1\|v3\|PATH`, `--loop-cd-omega W`, `--loop-cd-ref prev\|first`, `--loop-active K` | Looped Bonsai 2.5: inti layer 24..39 dijalankan N kali dengan adapter Looped-Qwen3.8-27B (butuh `--gpu-layers 64\|auto`, head di GPU, `scripts/get_models.sh looped`); 1 = jalur produksi, bit-identik. T tetap per proses (server: semua request memakai T yang sama). Terukur di 4K: 21,18 tok/s (T=2), 17,31 (T=3) vs 27,99; kualitas AIME tidak naik (`bench/looped_bonsai25/EXPERIMENT-LOG.md` E-L8..E-L10) |
| `--server --host H --port P` | server HTTP/SSE |
| `--rollback-test`, `--state-test FILE --cont-file FILE` | uji rollback DeltaNet dan round-trip state |

## Arsitektur dan memori

- `src/packer/`: pembaca GGUF dan ukuran baris format K-quant/ternary.
- `src/cpu/`: GEMV AVX2, Gated DeltaNet, LM head, tokenizer, dequantisasi ternary.
- `src/cuda/`: GEMV `__dp4a` (K-quant, PTQ1_0 LPG), operator FP32, KV `iso3`, DeltaNet GPU, attention (prefill tiled, decode
  v2, int8-K `attn_i8_qres.cu`), kernel DFly2.
- `src/engine/`: arena statis, orchestrator layer, generator (MTP/PLD/rollback), sampler, state file, CLI, server.
- `webui/`: satu `index.html`, tanpa CDN dan tanpa build step.

| Resource | Batas | Mekanisme |
|---|---:|---|
| Device memory | 7373 MiB | proyeksi sebelum alokasi + pemeriksaan setelah load |
| Host RAM | 14,2 GB desimal | arena + LM head/MTP ter-*mlock* + margin + resident layers |
| Shared memory SM 61 | 48 KiB | per blok |
| Token loop | tanpa alokasi heap | arena dibekukan setelah load |

Setiap `.cu` wajib lulus `scripts/sass_gate.sh` (IDP.4A ada, 0 `HFMA2/HMUL2`).

## Hasil terukur

### Bonsai 2.5 27B PTQ1_0 (2026-11-28/29)

| Skenario | Hasil | Sumber |
|---|---|---|
| 102K decode, default / int8-K (2026-12-02, setelah max-tps) | 19,39 / 19,20 tok/s | `bench/max_tps/RESULTS.md` |
| 102K decode, default / int8-K / sebelum E46 (sebelum max-tps) | 16,46 / 18,2 / 16,06 tok/s | `bench/repro/`, E45–E48 |
| 102K prefill (101.957 token) | 55,4 tok/s | E45 |
| 4K ChatML coding, tanpa MTP / MTP 2 (2026-12-02, setelah max-tps) | 30,09 / 55,79 tok/s, MTP lossless | `bench/max_tps/RESULTS.md` |
| 4K ChatML coding, tanpa MTP / MTP 2 (sebelum max-tps) | 26,65 / 44,13 tok/s, MTP lossless | [`bench/results/bonsai25_vs_2/lpg_kernels.md`](bench/results/bonsai25_vs_2/lpg_kernels.md) |
| Prompt 4K nyata, prefill | 112,6 tok/s | idem |
| Needle 32K + state round trip | prefill 83,6, decode 18,94 tok/s, PASS | idem |
| WikiText-2 PPL | 2.5: 10,245 · Bonsai 2: 8,000 · Qwen Q4_K_M: 5,916 | [`bench/results/bonsai25_vs_2/REPORT.md`](bench/results/bonsai25_vs_2/REPORT.md) |

Rincian per token di 102K, VRAM, dan semua ide yang dicoret: [`docs/STATUS.md`](docs/STATUS.md).

### Riwayat (2026-11-19, kernel ternary v2, sebelum LPG)

ID klaim di bawah ada di [`../spec/research/CLAIMS.md`](../spec/research/CLAIMS.md).

| Model | Konteks | Layer GPU | Decode probe (`--depth-bench`) | Puncak VRAM |
|---|---:|---:|---:|---:|
| Bonsai 2 `PTQ1_0` | 4096 | 64 | 8,5258 tok/s | 5983 MiB |
| Bonsai 2 `PTQ1_0` | 131072 | 64 | 4,5906 tok/s | 7349 MiB |
| Bonsai 2 `Q2_0` | 131072 | 53 | 0,4655 tok/s | 7295 MiB |

- Qwen Q4_K_M, MTP 0: 2,7191 tok/s; rollback DeltaNet PASS bit-identik (`keep=1..4`).
- Attention panjang: `attn_long_test` 28 kasus vs referensi double hingga 131072 posisi, galat relatif ≤ 2,581e-05 (C-77).
- Angka engine **tidak boleh dicampur** dengan Bonsai 17–20 tok/s dari llama.cpp/PrismML (runtime lain).

## Test

```bash
ninja -C build -j4
scripts/sass_gate.sh
./build/attn_long_test 131072          # attention vs referensi double
./build/verify_t17_test                # baris verify = baris decode (MTP lossless)
./build/ptq1_lpg_test                  # kernel PTQ1_0 LPG vs FP64
./build/ternary_ab_test                # kernel ternary bit-identik
./build/dn_rollback_test               # rollback DeltaNet
./build/ternary_test && ./build/stop_filter_test && ./build/mt_dot_test && ./build/foundation_test
python3 tests/webui_test.py
env QWEN_MT_DOT=0 python3 tests/server_test.py
python3 ../tools/test_legacy.py
```

`ternary_real_test` memerlukan fixture bobot nyata dari `bench/results/bonsai/ternary_real_ref/` (tidak disertakan).

## Batasan

- Prefill penuh 131072 dan kualitas retrieval > 32K belum diukur (yang ada: needle 32K, request 102K, probe 131072).
- Spekulasi di 102K belum menang: blok MTP tidak muat VRAM di 102K; PLD-only lossless tetapi jarang kena (E47).
- `PQ2_0`, state file portable antar konfigurasi, dan uji WebUI di browser sungguhan belum ada.
- Pada `temperature > 0` keluaran MTP/PLD dapat berbeda dari MTP 0; greedy stabil.
