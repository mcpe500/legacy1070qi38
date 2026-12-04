# SPEC-000: Project Charter — legacy1070qi38

> Status: **Active (direvisi: target model dikoreksi ke Qwen3.8-27B)**
> Lisensi: Apache 2.0

---

## Identitas Proyek

| Field | Value |
|---|---|
| Nama | `legacy1070qi38` |
| Tagline | *Old Hardware, New Intelligence* |
| Tema | Resurrection, Kiroween 2026 |
| Jenis | Open-source LLM inference engine / toolkit |
| Hardware | NVIDIA GTX 1070 Ti (8 GB, Pascal SM 6.1), RAM 16 GB DDR4 |
| Model target | **Qwen3.8-27B** (dense, hibrida Gated DeltaNet + full attention) |
| Backend utama | llama.cpp (CUDA, SM 61) |

---

## Latar Belakang

AI semakin bergantung pada GPU modern dengan memori besar yang tidak terjangkau semua orang. Banyak GPU
lama masih punya tenaga komputasi yang bisa dipakai. Pertanyaan proyek ini:

> *Seberapa jauh kita bisa mendorong batas hardware lama melalui rekayasa perangkat lunak?*

Fokus: optimasi inference, quantization, manajemen memori, dan strategi eksekusi CPU–GPU. Model 27B
dijalankan **tanpa mengasumsikan seluruh bobot muat di VRAM**.

---

## Model Target

Rincian lengkap dan sumber ada di `spec/AGENTS/MASTER.md`, bagian "Fakta Model".

| Properti | Nilai |
|---|---|
| Parameter | 27B teks (27.8B dengan vision tower) |
| Layer | 64 (16 full attention + 48 Gated DeltaNet) |
| KV cache | 64 KiB per token (4 head KV x 256 x 16 layer, FP16) |
| State DeltaNet | ≈ 0.146 GiB, tetap |
| Konteks native | 262,144 |
| MTP head | Ada (untuk speculative decoding) |

> Layer, KV, konteks, dan MTP sudah dicocokkan dengan kartu resmi (`spec/research/CLAIMS.md`, C-01..C-09). State DeltaNet adalah turunan. Verifikasi file GGUF dengan `gguf inspect`.

---

## Keterbatasan Hardware

| Fitur | Status | Implikasi |
|---|---|---|
| Tensor Cores | ❌ | Matmul lewat CUDA core |
| INT8 DP4A | ❌ | GPTQ/AWQ tidak berguna |
| BF16 | ❌ | Emulasi, lambat |
| FP16 fast path | ❌ (GP104) | FP16 ≈ FP32 |
| FlashAttention (library) | ❌ | FA bawaan llama.cpp perlu diuji |
| Bandwidth RAM | ⚠ ≥ 18.4 GB/s baca terukur; channel belum pasti | Menentukan TPS hybrid |

---

## Strategi

| | Strategi |
|---|---|
| A | Hybrid CPU+GPU dengan Q4_K_M sampai IQ3 |
| B | Muat penuh di 8 GB dengan quant ultra-rendah (~7.7 GiB) |
| C | Speculative decoding dengan MTP head |
| D | Vulkan sebagai pembanding CUDA |

Detail dan estimasi: `MASTER.md` dan `RFC-001`.

---

## Kriteria Keberhasilan

Dievaluasi dari penggunaan memori, kecepatan token, latency, stabilitas, dan kualitas output.

- [ ] Qwen3.8-27B berjalan dan menghasilkan output koheren di GTX 1070 Ti + 16 GB RAM
- [ ] TPS terukur memenuhi minimum di `MASTER.md` untuk minimal satu strategi
- [ ] RAM puncak ≤ 15 GiB tanpa swap
- [ ] Kualitas terukur (perplexity atau KL divergence) untuk quant terpilih
- [ ] Setup terdokumentasi dan bisa direproduksi

---

## Visi Fleet: 100 milyar token + 1000 auto-continue

Status: **visi, bukan komitmen.** Angka di bawah dihitung dari throughput yang terukur di mesin acuan
(GTX 1070 Ti, model Ternary-Bonsai-2.5-27B-PTQ1_0; sumber: `qwen38-engine/bench/max_tps/RESULTS.md`
dan issue #81). Tidak ada angka tebakan.

### Target

| Target | Arti |
|---|---|
| **100 milyar token** | 10^11 token keluaran model yang dihasilkan seluruh fleet, kontinu |
| **1000 auto-continue** | 1000 putaran lanjutan otomatis tanpa intervensi manusia, pada konteks ~60K token |

### Aritmetika (dengan asumsi tertulis)

1 GPU = 1 tahun = 31.557.600 detik.

**100 milyar token keluaran** pada laju decode terukur:

| Decode terukur | Konteks | GPU-years untuk 10^11 token |
|---|---|---|
| 30,35 tok/s (tanpa MTP) | 4K | **104,4** |
| 57,28 tok/s (MTP 2 draft + head `b25_head_blk64.gguf`) | 4K | **55,4** |
| 24,62 tok/s | 32K | **128,3** |
| 18,76 tok/s | 102K | **168,9** |

Jadi fleet yang berjalan penuh waktu butuh **55–169 GPU** (bukan 1). Di satu GTX 1070 Ti, 10^11 token
butuh 104 tahun kontinu.

**1000 auto-continue** pada konteks ~60K, dua skenario:

| Skenario | Asumsi | Per auto-continue | Total 1000 putaran |
|---|---|---|---|
| Tanpa reuse KV | prefill ulang 60.000 token tiap putaran, 55–90 tok/s (terukur: 90,3 tok/s di 32K, 55,4 tok/s di 102K) | 11–18 menit | **7,7–12,5 hari** |
| Dengan reuse KV (#100) | hanya token baru yang di-prefill; decode 19–25 tok/s di konteks 60K (di antara 24,62 @32K dan 18,76 @102K) | 1000 token keluaran → 40–53 detik | **11–15 jam** |
| Dengan reuse KV (#100) | sama, 5000 token keluaran per putaran | 200–263 detik | **2,3–3,0 hari** |

Perhitungan penuh: `10^11 / 30,35 = 3,29e9 s` (dan seterusnya) → dibagi 31.557.600 s/tahun.

### Prasyarat (yang sudah ada dan yang belum)

| Prasyarat | Status |
|---|---|
| Reuse KV bertahan setelah balasan terpotong (#100) | **selesai** (PR #109) |
| Resume sesi lewat state engine (#101) | **selesai** (PR #110 + #114) |
| Akses jaringan aman: API key, batas, antrean (#89) | kode selesai (PR #112); dokumen TLS Caddy menyusul |
| **Auto-continue**: 1000 putaran tanpa manusia | **belum ada** — ini bagian terbesar yang belum dibangun |
| MTP aktif per node (head `b25_head_blk64.gguf`) | tersedia; model ternary tanpa `--mtp-gguf` berjalan tanpa MTP |
| Scheduler + observability fleet | belum ada |
| Klien yang bisa menjalankan sesi panjang (#81) | sebagian (resume, budget token, skills) |

Kesimpulan jujur: 1000 auto-continue **bisa** dicapai di satu GPU dalam hitungan jam sampai beberapa hari
setelah fitur auto-continue dan reuse KV ada; 100 milyar token **tidak** bisa dicapai di satu GPU —
itu butuh puluhan hingga ratusan node, dan semua angka di atas adalah laju terukur satu node, bukan
perkiraan.

---

## Spec Roadmap

| Nomor | Nama | Status |
|---|---|---|
| SPEC-000 | Project Charter | Active |
| RFC-001 | Quantization dan Offload Strategy | Proposed (direvisi) |
| RFC-002 | CLI Tooling | Proposed |
| SPEC-002 | Inference Baseline (build dan model uji kecil) | Ready |
| SPEC-003 | Memory Manager | Skeleton |
| SPEC-004 | KV Cache dan State | Skeleton |
| SPEC-005 | CPU-GPU Offload untuk Qwen3.8-27B | Partial |
| SPEC-006 | Benchmark Suite | Skeleton |

---

## Spirit

> **"Old Hardware, New Intelligence"**

Inovasi tidak selalu soal hardware termahal. Proyek ini ingin membuktikan bahwa optimasi tingkat rendah dan
pemahaman arsitektur hardware tetap berharga, dan membuat inference AI modern lebih praktis, efisien,
terukur, dan dapat diakses pengguna hardware generasi lama.

---

*Lihat `spec/handoff/HANDOFF-LOG.md` untuk riwayat koreksi.*
