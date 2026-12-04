# KV reuse setelah balasan terpotong — EXPERIMENT-LOG (issue #100, branch `fix/engine-kv-reuse-after-length`)

Rantai penelitian: hipotesis → aksi (perintah/build nyata) → angka terukur → keputusan.
Angka hanya dari `rtk bypass` atau file hasil (`bench/kv_reuse/*.log`). Hard rule 10 & 11.
Mesin: GTX 1070 Ti 8 GB, model `~/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf`,
ctx 16384, `--gpu-layers 64`, `taskset -c 0-3`. Satu engine saja pada satu waktu.

## E-1 · Hipotesis pertama: render riwayat bukan byte-exact, jadi prefix reuse selalu nol

**Hipotesis.** Balasan yang terpotong (`finish_reason=length`) tidak kembali persis ke riwayat:
`trim()` membuang spasi akhir dan `split_think` merender ulang blok think, sehingga teks balasan
yang di-tokenisasi ulang berbeda dari token yang benar-benar dihasilkan model. `std::equal(cached_,
prompt)` gagal di batas itu → reuse 0 → prefill penuh.

**Aksi.**
- `src/engine/stop_filter.hpp`: kelas `ThinkTracker` (aman terhadap tag yang terbelah antar chunk)
  yang tahu apakah balasan berakhir di dalam blok think.
- `src/engine/server.cpp`: `build_pieces` merender balasan assistant **verbatim** (path "raw"):
  `"<|im_start|>assistant\n<think>\n"` + isi think + `"</think>"` + jawaban, tanpa `trim()`.
- `src/engine/server.cpp`: server menutup blok think yang terpotong (`</think>`) dan streamed tag
  penutup ke klien, sehingga balasan yang klien kirim balik adalah percakapan yang sama.
- `src/engine/generator.cpp`: flag diagnostik `QWEN38_DEBUG_REUSE` (env-gated) untuk mencatat
  `first-mismatch` antara token cache dan token prompt.

**Angka (4 Des 2026, streaming, `rtk bypass python3 /tmp/opencode/f100_long_stream.py`).**
- T2: reuse **2934/2952 = 99,4 %**, prefill 0,49 s (sebelum fix: reuse 0).
- T3: reuse **3054/3074 = 99,3 %**, prefill 0,50 s.
- Sumber: output `rtk bypass` sesi 2026-12-04 sebelum reboot; file log berada di `/tmp` dan terhapus
  saat reboot, skrip repro sudah disalin ke `bench/kv_reuse/repro_f100_long_stream.py`.

**Keputusan.** Arah benar: balasan verbatim + think tertutup mengembalikan reuse. Tapi E-3 menemukan
bahwa ini belum cukup untuk semua giliran.

## E-2 · Percobaan gagal: prefill dipecah (split-prefill checkpoint)

**Hipotesis.** Jika prompt dipecah menjadi beberapa prefill, checkpoint bisa menyimpan state
recurrent di tengah dan prefill berikutnya dilanjutkan dari sana → reuse lebih tinggi tanpa
mengubah bentuk prompt.

**Aksi.** `generator.cpp` dipecah: prompt di-prefill bertahap, state tiap tahap disimpan, prefill
lanjutan dilanjutkan dari checkpoint.

**Hasil.** Output model **berubah** (numerik FP32 berbeda karena prompt dipecah), jadi paritas
gagal: A/B (default vs cara lama) tidak menghasilkan token yang sama.

**Keputusan.** Ditolak. `generator.cpp` dikembalikan ke bentuk asli (`ck_[2]`, satu checkpoint untuk
prompt penuh). Perbaikan dipindah ke sisi render server, yang tidak menyentuh aritmetika model.

## E-3 · Akar masalah kedua: batas token, bukan teks

**Hipotesis.** Kalau balasan verbatim sudah pulihkan reuse, giliran berikutnya seharusnya juga reuse.
Ternyata tidak: giliran ke-3 turun ke mode checkpoint (88,2 %, 1029/1167, 138 token fresh).

**Aksi.** `QWEN38_DEBUG_REUSE=1` pada engine yang sama; log `engine8768.log` dibaca.

**Angka.** `first-mismatch=1078`, `cached-id=47` vs `prompt-id=198701` pada posisi yang sama;
cached `'Pemko Aceh'`, prompt `'Pemko Aceh),'`. Prefix reuse gagal **tepat di batas balasan**,
lalu checkpoint menutup sesi dengan 88,2 %.

**Analisis.** Teks hasil generasi model **bukan** segmentasi BPE kanonik dari teks itu. Model boleh
menghasilkan token yang lebih panjang (mis. `Aceh` sebagai satu token) sementara tokenizer ulang
memilih token lain untuk teks yang sama. Bytes sama ≠ token sama. Karena itu render teks tidak
pernah menjamin prefix token yang identik.

**Keputusan.** Histori harus memakai **token yang persis**, bukan teksnya.

## E-4 · Fix: splice token-exact (balasan memakai id aslinya)

**Hipotesis.** Kalau server menyimpan id token balasan yang baru saja ia hasilkan, dan prompt
berikutnya menyisipkan id itu apa adanya, maka prompt giliran berikutnya adalah **stream token
yang sama** dengan giliran sebelumnya → prefix reuse 100 % untuk seluruh riwayat.

**Aksi.** `src/engine/server.cpp`:
- `Piece` gaining `std::vector<int32_t> ids`: sebuah piece boleh sudah berupa token, bukan teks.
- `ReplyMap`: peta `teks balasan yang dilihat klien → {thinking, ids}`, maksimal 8 balasan terakhir.
- `build_pieces`: untuk pesan assistant yang teksnya persis ada di peta, emit prefix
  (`<|im_start|>assistant\n<think>\n` atau varian non-thinking) + piece berisi id asli +
  `<|im_end|>\n`, tanpa tokenisasi ulang.
- `remember_reply` dipanggil setelah generasi: id = `GenStats::ids` (+ id tag `</think>` bila server
  yang menutup blok think), **hanya** bila teks yang diterima klien persis sama dengan teks hasil
  dekode id itu. Kalau stop string memotong balasan, teks ≠ hasil dekode → balasan tidak disimpan
  dan giliran berikutnya kembali ke render teks (aman, tidak salah token).
- Pemeriksaan ulang: `cache_prompt=false` (prefill penuh) dengan prompt yang sama harus memberi
  jawaban yang sama.

**Angka (4 Des 2026, GPU, `rtk bypass python3 qwen38-engine/tests/kv_reuse_after_length.py --port 8766`;
sumber: `bench/kv_reuse/kv_reuse_after_length.log`).**

| giliran | prompt | reuse | fresh | prefill | reuse mode |
|---|---|---|---|---|---|
| T1 (cut, `finish=length`) | 881 | 0 | 881 | 7,76 s | none |
| T2 (setelah cut) | 1029 | **1000 = 97,2 %** | 29 | **0,49 s** | prefix |
| T3 (setelah T2) | 1167 | **1148 = 98,4 %** | 19 | **0,47 s** | prefix |

Sebelum splice (E-3): T3 = 1029/1167 = **88,2 %**, reuse mode `checkpoint`, 138 token fresh.
Sesudah splice: T3 = **98,4 %**, reuse mode `prefix`, 19 token fresh.
Checkpoint di `/v1/stats` = 1167 token.

**Angka paritas (sumber: `bench/kv_reuse/kv_reuse_parity.log`).**
- Prompt kedua run sama: **1005 vs 1005 token**.
- Run dengan cache: reuse 976/1005 = 97,1 %, prefill 0,50 s.
- Run tanpa cache (`cache_prompt=false`): reuse 0, prefill 8,67 s.
- **Jawaban identik** dengan dan tanpa cache → reuse KV tidak mengubah keluaran model.

**Keputusan.** Fix diterima: kriteria issue #100 (reuse ≥ 95 %, fresh ≤ 128 token) terpenuhi di
giliran setelah cut **dan** di giliran berikutnya, dengan paritas output yang terbukti.

## E-5 · Batas yang diketahui (dinyatakan, bukan disembunyikan)

- **Jalur non-stream** memecah `reasoning_content` dan `content`, jadi klien tidak memegang teks
  mentah; tidak ada yang bisa displice → giliran berikutnya kembali ke render teks dan reuse bisa
  turun ke checkpoint. Klien Rust dan WebUI memakai jalur streaming (satu blok `content`), dan di
  sana splice berlaku.
- Peta balasan menyimpan 8 balasan terakhir; lebih dari itu giliran lama kembali ke render teks.
- Balasan yang dipotong stop string tidak disimpan (teks ≠ hasil dekode id) → giliran berikutnya
  memakai render teks, reuse turun ke checkpoint. Tidak ada jawaban yang salah, hanya prefill lebih.
- Ukuran peta: 8 balasan × ≤ ctx token ≈ kecil dibanding RAM engine (16 GB); tidak diukur
  terpisah, jadi tidak diklaim angka.
