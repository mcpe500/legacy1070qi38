# legacy1070qi38

![legacy1070qi38: Old Hardware, New Intelligence](branding/logo.svg)

*Old Hardware, New Intelligence.* Proyek Kiroween 2026 (tema **Resurrection**): model **27B** dijalankan di
**GTX 1070 Ti 8 GB** (GP104, Pascal 2017, SM 6.1, tanpa Tensor Core) + Ryzen 5 2400G + 16 GB DDR4. Di mesin ini kartunya
tersambung lewat **PCIe 3.0 x1** (sekitar 0,9 GB/s, terukur), seperti kartu di riser mining. Engine khusus
`qwen38-engine` (C++/CUDA, FP32 + `dp4a`) menjalankan Ternary Bonsai 2.5 27B seluruhnya di GPU dengan konteks sampai 102K
token. Target awal proyek, Qwen3.8-27B Q4_K_M, tetap didukung lewat jalur hybrid CPU/GPU.

| | |
|---|---|
| Decode, konteks 4K (tanpa MTP / dengan MTP) | **30,35 / 55,79 tok/s** |
| Decode, request 102K token | **19,39 tok/s**, token identik 256/256 dengan referensi |
| Bukti | [`bench/max_tps/RESULTS.md`](qwen38-engine/bench/max_tps/RESULTS.md), log mentah di release [`evidence-2026-11-30`](https://github.com/mcpe500/legacy1070qi38/releases/tag/evidence-2026-11-30) |
| Brand | [`branding/BRAND.md`](branding/BRAND.md): logo, warna, dan `theme.css` diambil dari papan kartunya sendiri |

Lisensi: Apache 2.0.

![Arsitektur qwen38-engine dan jalur konteks panjang](spec/specs/assets/qwen38-engine-128k-context.svg)

## Status terbaru (2026-12-01)

Model utama sekarang **Ternary Bonsai 2.5 27B `PTQ1_0`** (1,75 bit/bobot, 5,99 GB): seluruh 64 layer muat di GPU 8 GB.
Semua angka diukur di mesin acuan (GTX 1070 Ti, driver 580.178.04, CUDA 12.6, Ryzen 5 2400G, 16 GB), `temperature=0`,
`seed=42`, satu proses GPU. Posisi lengkap, kelengkapan, dan ide yang dicoret beserta buktinya:
[`qwen38-engine/docs/STATUS.md`](qwen38-engine/docs/STATUS.md). Tabel sebelum/sesudah optimasi terakhir (PR #85):
[`qwen38-engine/bench/max_tps/RESULTS.md`](qwen38-engine/bench/max_tps/RESULTS.md).

| Skenario (Bonsai 2.5, `qwen38-engine`) | Hasil |
|---|---|
| Request ChatML 102.021 token, decode 256 token, default | **19,39 tok/s** (sebelumnya 16,41), token identik 256/256 |
| idem, attention int8-K (`QWEN_ATTN_I8=1`, lossy, opt-in) | 19,20 tok/s; default lossless sekarang sama cepat |
| Prefill 102K | 55,4 tok/s (belum diukur ulang) |
| Konteks 4K, coding, tanpa MTP / dengan MTP head Bonsai 2.5 (2 draft) | **30,09 / 55,79 tok/s** (MTP lossless) |
| Decode di kedalaman 32K / 102K | 24,62 / 18,76 tok/s |
| Looped Bonsai 2.5 (`--loop-passes 2`, opsional) | 22,64 tok/s di 4K; tidak menaikkan skor, default tetap 1 |
| Needle 32K + round-trip state | PASS, decode 18,94 tok/s (pengukuran 2026-11-29) |

Log mentah semua kampanye ada di tag/release [`evidence-2026-11-30`](https://github.com/mcpe500/legacy1070qi38/releases/tag/evidence-2026-11-30)
(arsip dengan checksum sha256). Ringkasan dan tabel hasil tetap di repo.

Perbandingan: llama.cpp + Qwen3.8-27B Q4_K_M mencapai 2,85 tok/s pada konteks pendek (C-54). Bonsai 2.5 lebih jauh dari
referensi Qwen dalam perplexity (WikiText-2 10,245 vs Qwen Q4_K_M 5,916), jadi kecepatan ini dibayar dengan kualitas.

**Replikasi satu jalur:** build (bagian *Mulai cepat*), `qwen38-engine/scripts/get_models.sh`, lalu
`qwen38-engine/bench/repro/repro_102k.sh`. Prompt 102K dan ids keluaran referensi ikut di repo, jadi hasilnya bisa
dicek token per token.

Rantai riset lengkap setiap optimasi (hipotesis → aksi → angka → keputusan, E1–E48):
[`spec/AGENTS/KIRO-USAGE.md`](spec/AGENTS/KIRO-USAGE.md).

## Riwayat status (2026-11-19)

Repositori sekarang berisi **dua jalur eksekusi** yang saling melengkapi:

1. **Baseline llama.cpp** lewat `tools/legacy.py`: reproduksi, pengukuran, dan perbandingan model
   K-quant/GGUF yang sudah matang.
2. **Engine khusus `qwen38-engine`**: binary C++/CUDA yang mengimplementasikan sendiri loader GGUF,
   tokenizer, aritmetika CPU AVX2, kernel CUDA SM 6.1, KV `iso3`, MTP + rollback DeltaNet, sampler,
   prefill bertahap, server HTTP/SSE, dan WebUI satu berkas.

Semua angka di bawah diukur di GTX 1070 Ti 8 GB + Ryzen 5 2400G + 16 GB RAM, dengan empat core
fisik, `temperature=0`, `seed=42`, dan tepat satu runtime GPU pada satu waktu. Batas kerja yang
dipakai adalah **7373 MiB VRAM** dan **14,2 GB RAM host** (satuan desimal).

### Hasil utama yang sudah terukur

| Jalur / model | Decode | Bukti dan Interpretasi |
|---|---:|---|
| llama.cpp, Qwen3.8-27B UD-Q4_K_M | **2,85 tok/s** | konfigurasi terbaik lama, 32 layer GPU; C-54 |
| `qwen38-engine`, Qwen3.8-27B UD-Q4_K_M | **2,72 tok/s** | run regresi branch ini, MTP dimatikan; head-to-head Stage 5 mencatat 2,58 tok/s; C-80 |
| `qwen38-engine`, Qwen3.8-27B UD-Q4_K_M + adaptive MTP | **3,13 tok/s** | ronde eksperimen setelah Stage 5; bukan default saat MTP gagal diberi draft yang cukup; C-81 |
| llama.cpp, Ternary Bonsai 2 27B `Q2_0` / `PTQ1_0` | **17,13 / 19,64 tok/s** | runtime stock/PrismML, konteks pendek; C-79 |
| `qwen38-engine`, Bonsai `PTQ1_0` / `Q2_0`, prompt 4K tanpa MTP | **8,15 / 8,21 tok/s** | decode nyata pada prompt needle 4K dengan kernel ternary v2; C-85 |
| `qwen38-engine`, Bonsai `PTQ1_0` + head MTP uji (blk.64 Qwen) | **17,71 tok/s** | prompt 512 + 256 decode, MTP tetap 2; 158/198 draft diterima dan 256 token identik; C-84 |

### Kuantisasi dan intelligence terukur

| Kuantisasi / model | Decode tok/s | Konteks uji | Intelligence / catatan |
|---|---:|---|---|
| Qwen `Q4_K_M` stock + `-ot` FFN 17..64 | 2,85 | pendek | PPL WikiText-2 5,916 (referensi proyek); C-54/C-78 |
| Qwen `Q4_K_M` engine, MTP 0 / adaptive | 2,72 / 3,13 | 4K / 512 | run regresi dan ronde adaptive; C-80/C-81 |
| Qwen `Q4_0` stock | 2,39 | pendek | pembanding Q4; C-54 |
| Qwen `IQ4_XS` stock / 4K `-ot` | 2,29 / 2,87 | pendek / 4K | lebih baik dari IQ3 pada CPU ini; C-50/C-60 |
| Qwen `UD-IQ3_S` `-ngl` / `-ot` | 1,67 / 2,40 | 4K | minimum 2 tok/s hanya lewat `-ot`; C-60 |
| Qwen `UD-Q3_K_XL` `-ngl` / `-ot` | 1,85 / 2,25 | 4K | pengganti IQ3_M; C-60 |
| Qwen `IQ3_XXS` | 1,15 | pendek | quant lebih kecil tidak otomatis lebih cepat; C-50 |
| Qwen `Q3-DOWN-XS` CUDA / q4_0 KV / Vulkan | 5,54 / 6,51 / 7,05 | 4K | berkas nyata 7,91 GiB; PPL 8,4615 (+22%), KLD 0,2728; C-65/C-66/C-67/C-68 |
| Bonsai `PTQ1_0` external (PrismML fork) | 19,64 | 512 | 1,75 bpw, 5,54 GiB; C-79 |
| Bonsai `Q2_0` external (stock llama.cpp) | 17,13 | 512 | 2,25 bpw, 7,10 GiB; C-79 |
| Bonsai `PTQ1_0` / `Q2_0` engine tanpa MTP | 8,1536 / 8,2092 | 4K needle | kernel v2; menjawab needle MAGENTA-FALCON-42; C-87 |
| Bonsai `PTQ1_0` + blk.64 Qwen, MTP 2 | 17,7078 | 512 | plumbing saja, head belum dilatih pada Bonsai; C-84 |
| Bonsai `PQ2_0` | belum diukur | - | tidak diunduh; GGML type 142 belum didukung engine |

Intelligence Bonsai: PPL WikiText-2 **7,995/8,000** untuk `Q2_0`/`PTQ1_0`, versus **5,916** untuk
Qwen Q4_K_M; KLD 0,3561 dan same-top-1 76,48/76,45%. HellaSwag 72% versus 83% (p=0,001);
Winogrande, ARC-Challenge, dan MMLU tidak signifikan pada sampel tersebut. Rincian dan batasan: C-78.

### Matriks konteks terukur

| Model / runtime | 512 | 4K | 16K | 32K | 64K | 128K |
|---|---:|---:|---:|---:|---:|---:|
| Bonsai `Q2_0` stock/PrismML | 17,13 | 12,43 | 7,20 | 3,57 | 2,04 | 3,98 short-depth |
| Bonsai `PTQ1_0` PrismML fork | 19,64 | 15,19 | 11,70 | 7,51 | 3,36 | 2,24 short-depth |
| Qwen Q4_K_M `qwen38-engine` | 2,947 | 2,245 | limit 4K | - | - | - |
| Qwen Q4_K_M stock llama.cpp | 2,26 | 2,00 | 1,35 | - | - | - |

Angka 64K memakai prompt penuh; 128K adalah kapasitas dan speed pada kedalaman pendek, bukan prefill
penuh. Matriks ini berasal dari runtime lain dan `qwen38-engine` versi berbeda, sehingga jangan
digabung sebagai satu baseline (C-88).

### Konteks 128K pada engine khusus

- Attention CUDA memakai **tiled online-softmax** untuk prefill dan **split-K decode (64 slice)**
  di atas 8192 posisi, sehingga `--ctx 131072` dapat diuji pada jalur Ternary Bonsai.
- Auto-fit memilih **64 layer GPU** untuk `PTQ1_0` dan **53 layer GPU** untuk `Q2_0` pada konteks
  131072; puncak VRAM probe adalah **7349 MiB** dan **7295 MiB**.
- Probe biaya decode pada kedalaman 131072 menghasilkan **4,5906 tok/s** (`PTQ1_0`) dan
  **0,4655 tok/s** (`Q2_0`). Angka ini **bukan** hasil prefill 128K penuh: probe `--depth-bench`
  mengosongkan KV, melakukan satu warm-up di posisi `N-33`, lalu mengukur 32 langkah decode di
  posisi `N-32..N-1` tanpa memproses prompt sepanjang itu (C-76).
- Paritas attention lulus pada **28 kasus**, termasuk split-K dan tiled terhadap referensi
  double-precision pada 131072 posisi untuk KV FP32 dan `iso3`; galat relatif tertinggi
  2,581e-05 (C-77).

### Yang sudah ada

| Komponen | Status / bukti |
|---|---|
| `qwen38-engine` | Stage 1–5 selesai: loader, CPU reference, CUDA SM 61, KV `iso3`, MTP/rollback, sampler, server, WebUI; `docs/AFK_STATUS.md` |
| Jalur Ternary Bonsai | `Q2_0` dan `PTQ1_0` pada CPU/GPU, basis Hadamard `prism.hadamard`, kernel ternary v2 bit-identical, serta plumbing MTP dengan head `blk.64` yang bisa disuntikkan; commit `a89f467`, C-84/C-85 |
| Konteks panjang | kernel tiled + split-K hingga 131072 posisi, arena dinamis, auto-fit GPU, budget VRAM/RAM, state save/load; branch `exp/bonsai-128k-context`; batas konteks: C-83 |
| Alat MTP Bonsai | `qwen38-engine/tools/bonsai_mtp_train/`: korpus ChatML, distilasi head, dan penyuntikan `blk.64` ke GGUF |
| Server | `POST /v1/chat/completions` OpenAI-compatible, SSE, telemetry, cache prefix; WebUI tertanam di `webui/index.html` |
| CLI proyek | `tools/legacy.py`: budget, hardware, GGUF, llama, benchmark, kualitas, spec; 127 test unit lulus |
| Spesifikasi dan klaim | SPEC-000..008, RFC-001..004, `spec/research/CLAIMS.md` C-01..C-88; setiap klaim faktual baru harus punya ID |
| CLI untuk executable tunggal | SPEC-008/RFC-004 sudah dispesifikasikan; implementasi embed/mmap **belum** dikerjakan |

### Yang belum

| Batas | Alasan / status |
|---|---|
| Prefill penuh 128K | belum dijalankan; yang ada hanya probe kedalaman Attention, benchmark needle 4K, dan rencana antrian 32K/64K |
| Kualitas pada konteks 128K | belum diukur; `--depth-bench` tidak membuktikan kualitas retrieval |
| Kecepatan tanpa MTP | 8,15/8,21 tok/s pada prompt 4K, masih di bawah llama.cpp/PrismML 17–20 tok/s |
| `PQ2_0` | format GGML type 142 belum didukung; engine mendukung `Q2_0` dan `PTQ1_0` |
| State portable | file state terikat pada fingerprint tensor, jumlah layer GPU, dan format KV; round-trip sudah lulus pada konfigurasi yang sama, tetapi belum punya versi migrasi (C-74) |
| Browser WebUI | logika UI diuji dengan QuickJS, tetapi halaman belum pernah dibuka di browser sungguhan |
| Channel RAM | belum diketahui; perlu pemeriksaan fisik dengan `sudo dmidecode -t memory` |
| Single-file executable | SPEC-008/RFC-004 adalah desain; loader append + mmap belum diimplementasikan |

## Arsitektur ringkas

Qwen3.8-27B adalah model hibrida: 64 layer = 16 x (3 Gated DeltaNet + 1 Gated Attention). Hanya
16 layer yang memiliki KV cache; state DeltaNet berukuran tetap. Karena bobot K-quant terlalu
besar, jalur Qwen membagi 32 layer pertama ke GPU dan sisanya ke CPU. Sebaliknya, Ternary
Bonsai yang bobotnya 1,75–2,25 bit lebih dekat muat seluruh model di VRAM.

`qwen38-engine` menjaga semua buffer token-loop di arena statis, memakai `__dp4a` untuk dot
product integer, FP32 untuk aritmetika aktivasi, `iso3` untuk KV GPU, dan snapshot+replay untuk
rollback DeltaNet ketika draft MTP ditolak. Untuk konteks di atas 8192 posisi, skor attention tidak
lagi muat di shared memory; prefill mem-streaming K/V per 256 posisi dengan online softmax, dan
decode memakai split-K 64 slice yang digabung ulang. Kernel ternary v2 mempertahankan urutan FP32
dan terbukti byte-identical dengan kernel awal.
Detail arsitektur lengkap: [`qwen38-engine/docs/AFK_STATUS.md`](qwen38-engine/docs/AFK_STATUS.md)
dan diagram di atas.

## Mulai cepat

### 1. CLI dan pengukuran baseline

Butuh Python 3.8+ (3.10 yang diuji). Tidak ada dependensi pip.

```bash
git clone --recurse-submodules --shallow-submodules https://github.com/mcpe500/legacy1070qi38.git
cd legacy1070qi38

# Perkirakan budget tanpa memuat model
python3 tools/legacy.py budget estimate --file-gib 16.53 --vram-gib 8 --ctx 4096

# Periksa header GGUF
python3 tools/legacy.py gguf inspect path/to/model.gguf

# Jalankan unit test CLI
python3 tools/test_legacy.py
```

Daftar subcommand dan batasnya ada di [`tools/README.md`](tools/README.md).

### 2. Build engine khusus

Prasyarat: CUDA Toolkit 12.x (`sm_61`), driver NVIDIA, CMake ≥ 3.20, Ninja, g++ ≥ 11, Python 3.8+ (tabel versi acuan di
[`qwen38-engine/README.md`](qwen38-engine/README.md#prasyarat)). Engine memakai `libggml` dari submodule `engine/llama.cpp`
(fork iso3, commit `36dbad3`):

```bash
git clone --recurse-submodules --shallow-submodules https://github.com/mcpe500/legacy1070qi38.git
cd legacy1070qi38                       # hasil terbaru: git checkout exp/dfly2-shared-kv

cmake -S engine/llama.cpp -B engine/llama.cpp/build-iso3 \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF   # tanpa unduhan aset WebUI llama.cpp (gagal di clone shallow)
cmake --build engine/llama.cpp/build-iso3 -j4

cd qwen38-engine
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_SRC="$PWD/../engine/llama.cpp" -DLLAMA_BUILD="$PWD/../engine/llama.cpp/build-iso3"
ninja -C build -j4
scripts/sass_gate.sh                    # harus PASS
scripts/get_models.sh                   # Bonsai 2.5 (5,99 GB) + sha256; "qwen" untuk Qwen Q4_K_M
```

Build wajib memakai `ninja -j4`; `scripts/setup.sh` memeriksa CUDA, driver, CPU, RAM, dan tool yang dibutuhkan.

### 3. Jalankan Qwen atau Bonsai

```bash
cd qwen38-engine

# Ternary Bonsai 2.5 (model utama): template ChatML + --parse-special
taskset -c 0-3 ./build/qwen38-engine -m "$HOME/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf" \
  --gpu-layers auto --ctx 4096 --parse-special --temp 0 --seed 42 -n 128 \
  -p $'<|im_start|>user\nExplain what a hash map is in two sentences.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'

# Reproduksi angka 102K (prefill sekali ~31 menit, lalu 3 konfigurasi decode)
bench/repro/repro_102k.sh

# Qwen K-quant: hybrid CPU/GPU, auto-fit, KV iso3
taskset -c 0-3 ./build/qwen38-engine \
  -m "$HOME/models/27b/Qwen3.8-27B-UD-Q4_K_M.gguf" \
  --gpu-layers auto --ctx 4096 -p "The capital of France is" -n 32 --temp 0 --seed 42

# Ternary Bonsai, mode dekode real (tanpa MTP)
taskset -c 0-3 ./build/qwen38-engine \
  -m "$HOME/models/27b-bonsai/Ternary-Bonsai-2-27B-Q2_0.gguf" \
  --gpu-layers auto --ctx 4096 -p "The capital of France is" -n 16 --temp 0 --seed 42

# Probe biaya decode pada kedalaman 131072 (bukan prefill 128K!)
taskset -c 0-3 ./build/qwen38-engine \
  -m "$HOME/models/27b-bonsai/Ternary-Bonsai-2-27B-PTQ1_0.gguf" \
  --gpu-layers auto --ctx 131072 --depth-bench 131072 -n 33
```

### 4. Jalankan server + WebUI

```bash
cd qwen38-engine
MODEL="$HOME/models/27b/Qwen3.8-27B-UD-Q4_K_M.gguf" scripts/serve.sh --gpu-layers auto --ctx 4096
# buka http://127.0.0.1:8080/
```

Server hanya memproses satu permintaan pada satu waktu. API kompatibel OpenAI tersedia di
`POST /v1/chat/completions`; telemetri, cache prefix, stop string, MTP adaptif, dan PLD dijelaskan
di [`qwen38-engine/README.md`](qwen38-engine/README.md).

## Peta repo

```text
spec/AGENTS/       aturan agen: MASTER.md (baca dulu), roles/, phases/, KIRO-USAGE.md
spec/specs/        SPEC-NNN (requirements, design, tasks), RFC-NNN, assets/ (SVG)
spec/research/     CLAIMS.md: setiap klaim faktual dengan sumber dan status
spec/handoff/      HANDOFF-LOG.md (append-only), catatan sesi
qwen38-engine/     engine khusus: CUDA/CPU, loader, sampler, server, WebUI, tests, bench
qwen38-engine/tools/bonsai_mtp_train/  korpus, distilasi, dan injeksi head MTP Bonsai
qwen38-engine/docs/AFK_STATUS.md  status lengkap Stage 1–5 dan eksperimen
qwen38-engine/docs/STATUS.md      posisi terbaru + kelengkapan (2026-11-29)
qwen38-engine/bench/max_tps/      optimasi TPS terakhir (PR #85): RESULTS.md, EXPERIMENT-LOG.md, port Rust
qwen38-engine/bench/looped_bonsai25/  jalur looped Bonsai 2.5 (--loop-passes), uji dan hasil
branding/         logo, favicon, kartu sosial, theme.css; generator src/make_brand.py
qwen38-engine/scripts/get_models.sh  unduh + verifikasi model GGUF
qwen38-engine/bench/repro/        reproduksi 102K: prompt persis, ids referensi, skrip satu perintah
qwen38-engine/bench/e45..e47/     bukti eksperimen E45–E47 (profil nsys, KLD, kernel prototipe)
tools/legacy.py    CLI satu file, hanya library standar
tools/agent/       pemantau GitHub untuk komentar /kiro
engine/llama.cpp  fork llama.cpp sebagai submodule (iso3)
patches/          patch iso3 (riwayat); sumber utama sekarang engine/llama.cpp
```

## Cara berkontribusi

- Satu tugas, satu PR. Deskripsi PR memuat teks dan SVG, bukti test, serta daftar "yang belum".
  Aturan lengkap ada di [`spec/AGENTS/MASTER.md`](spec/AGENTS/MASTER.md).
- Klaim faktual baru wajib punya baris di [`spec/research/CLAIMS.md`](spec/research/CLAIMS.md).
- `main` dilindungi; merge hanya oleh pemilik repo.
- Semua operasi shell repo ini memakai RTK, dan build engine memakai `ninja -j4`.
- Komentar `/kiro ...` di issue atau PR dibalas agen, tetapi hanya dari pengguna terdaftar.
