<!-- prompt13.md — 2026-11-28. Diberikan ke agent (Kiro/OpenCode) di branch exp/bonsai-2.5-vs-2.
     Konteks: lanjutan rantai penelitian attention decode iso3 @ 102K (log E1–E18 di
     spec/AGENTS/KIRO-USAGE.md; commit f6590f0 = pair-table). Kiro mengajukan proposal
     attention int8 dp4a (E31, belum di-commit) dan bertanya apakah boleh memprototipe dulu
     di bench terisolasi. Prompt ini adalah jawabannya: YA, prototipe dulu, dan ini
     aturan mainnya. -->

Lanjutkan rantai penelitian attention decode 102K. Kiro mengajukan ide **attention int8 dp4a**;
jawaban saya: **prototipe dulu di bench terisolasi, JANGAN menyentuh `src/cuda/ops.cu` sampai
saya memutuskan ambang akurasi baru.** Ikuti semua aturan AGENTS.md (rtk untuk semua shell,
`ninja -j4`, `taskset -c 0-3`, Python wajib `CUDA_VISIBLE_DEVICES=""`, uji GPU lewat
`scripts/gpu_isolate.sh` VRAM ≤ 7373 MiB, catat rantai penelitian sesuai Hard rule 11).

**0. Commit dulu pekerjaan yang menggantung.** E31 di `spec/AGENTS/KIRO-USAGE.md` (belum
di-commit) dan `bench/instr_throughput_bench.cu` (untracked) di-commit terlebih dahulu di
branch yang sama, sebelum eksperimen baru dimulai.

**1. Prototipe di bench terisolasi (file baru, tidak mengubah kernel lama).**
Buat `bench/attn_int8_bench.cu` (pola `bench/attn_dec_bench.cu`): kernel decode attention iso3
varian int8 pada n = 102400, 4097, dan 100, dengan:
- K: kode 3-bit iso3 didekode ke **int8 memakai PRMT**, q dikuantisasi on-the-fly ke int8
  (Q8_1-style, satu scale per kelompok), lalu dot 6 head lewat **`__dp4a`** — kerja K per
  posisi turun dari 48 FFMA menjadi 12 dp4a.
- V: bobot softmax dikuantisasi ke int8, kode V ditranspos antar posisi agar dp4a bisa jalan.
- Register: q turun dari 48 ke 12 register — laporkan `ptxas -v` (register/stack/spill) dan
  hitung blok/SM teoretis.
- Referensi kebenaran: tetap bandingkan terhadap **FP64 dan kernel FP32 yang sekarang**
  (maks_abs / rel per n), plus hash bit-level. Yang dicatat: waktu best/mean, error vs FP32,
  angka register — semuanya masuk log rantai (Hard rule 11), gagal maupun berhasil.

**2. Angka yang harus diukur, bukan diasumsikan.** Proposal mengestimasi instruksi per posisi
~200 → ~110, kernel 1,65 ms → 0,9–1,1 ms, decode 102K 15,65 → 18–19 tok/s. Ukur dan tulis
estimasi vs hasil berdampingan; kalau hasilnya lebih buruk, itu hasil yang sah — catat
penyebabnya (mis. biaya kuantisasi q on-the-fly, biaya transpose V, PRMT throughput).

**3. Soal akurasi — kumpulkan bukti, keputusan tetap di saya.**
Saya paham hasilnya **tidak akan bit-identik** dan gate `attn_long_test` (rel < 1e-4 vs FP64)
pasti gagal. Tugas kamu: ukur dan laporkan galat nyatanya (rel vs FP64 dan vs kernel FP32 di
n besar), lalu **ajukan opsi ambang baru** dengan konsekuensinya, minimal:
- opsi A: tetap gate rel < 1e-4 (artinya int8 ditolak);
- opsi B: gate baru untuk jalur int8 (mis. rel < 2e-2) + verifikasi **greedy ids sama** pada
  prompt nyata (kalau berubah, MTP lossless-nya hilang — sebut jelas);
- opsi C: adopsi lewat metrik model: PPL/KLD (llama-perplexity, perintah sama dengan
  bench/results/bonsai/intel) B2 sebelum vs sesudah kernel int8 — sebut biaya waktunya.
Jangan mengubah gate mana pun sebelum saya memilih.

**4. Batas atas jujur.** Satu token sekarang 63,9 ms (GEMV ~28,9 ms, attention ~26 ms, lain
~9 ms); attention kalau mencapai batas bandwidth (~6 ms) total ~44 ms ≈ 22 tok/s. Catat angka
ini di laporan supaya ekspektasi tidak meleset; 100 tok/s di kartu ini tetap tidak mungkin
tanpa mengurangi byte yang dibaca (sparse attention / speculative decoding berbasis KV —
beda arah, lossy).

**5. Laporan akhir** (di chat, ringkas + tabel): waktu per n (int8 vs FP32), error vs FP32/FP64,
register/spill, SASS gate (`IDP.4A` hadir pada jalur int8, `HFMA2` tetap 0), estimasi vs ukur,
dan rekomendasi opsi ambang. Commit hanya kalau saya suruh; hasil eksperimen dicatat dulu di
log rantai (E-berikutnya setelah E31).
