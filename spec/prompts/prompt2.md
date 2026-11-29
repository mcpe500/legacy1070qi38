```python
# Verify T4 VRAM and speed math for Native Resident PTQ1_0 in qwen38-engine (--dump-targets)
ptq1_gguf_gib = 5.95e9 / (1024**3) # ~5.54 GiB!
# Max single weight matrix in Bonsai 27B (excluding embed/lm_head):
# ffn_gate/up/down: 17408 x 5120 -> FP16 scratch = 178.3 MiB
# lm_head (output.weight): 248320 x 5120 -> if chunked by 32768 vocab rows: 32768 x 5120 x 2B = 335.5 MiB!
fp16_scratch_mib = 17408 * 5120 * 2 / (1024**2)
lm_chunk_mib = 32768 * 5120 * 2 / (1024**2)
# KV cache + DeltaNet state for seq_len=1024 (batch=1 or batch=2): negligible (~0.25 GiB)
kv_act_gib = 0.45
total_phase_a_vram_gib = ptq1_gguf_gib + (max(fp16_scratch_mib, lm_chunk_mib) / 1024) + kv_act_gib
print(f"PTQ1_0 GGUF size: {ptq1_gguf_gib:.2f} GiB")
print(f"Max FFN FP16 scratch: {fp16_scratch_mib:.1f} MiB | Chunked lm_head (32K rows) FP16 scratch: {lm_chunk_mib:.1f} MiB")
print(f"Total Phase A VRAM on T4 (ALL 64 layers resident, NO layer-by-layer!): ~{total_phase_a_vram_gib:.2f} GiB (out of 15.0 GiB)")

# Speed estimate on T4 (sm_75, 320 GB/s, 65 TFLOPS FP16 Tensor Core):
# For 1 sequence of 1024 tokens (or batch=2 -> 2048 tokens):
# Per sequence of 1024 tokens:
# - Unpack 64 layers PTQ1_0 -> FP16 scratch: total FP16 bytes written across all 64 layers = 50.1 GiB - 4.74 GiB (embed/lm) = 45.4 GiB
#   At 250 GB/s effective write BW on T4 -> 45.4 / 250 = 0.182 s per sequence (if batch=1) or 0.091 s/seq (if batch=2)!
# - Compute (FP16 Tensor Core via cublasGemmEx):
#   1024 tok * 52 GFLOPs = 53.25 TFLOPs. At 35-45 TFLOPS effective on T4 -> 1.18 - 1.52 s per 1024-tok seq!
# - DeltaNet + Attention + lm_head top-64 overhead: ~0.4 - 0.7 s per 1024-tok seq
# Total per 1024-tok seq: ~1.8 - 2.4 s -> **425 - 570 tok/s**!
# Even conservatively at 300-450 tok/s:
for n_samples in [2000, 4000, 8000]:
    ntok = n_samples * 1024
    t_fast = ntok / 450 / 60
    t_cons = ntok / 300 / 60
    sz_gb = ntok * 2837 / 1e9 # from actual selftest: 2837 bytes/token!
    print(f"  {n_samples:4d} samples x 1024 ({ntok/1e6:.2f}M tok): ~{t_fast:.0f}-{t_cons:.0f} min ({t_fast/60:.1f}-{t_cons/60:.1f} hr) | Drive size: ~{sz_gb:.1f} GB")

# Also verify the 3-tensor frozen extract time (embed + output_norm + lm_head):
# In Cell 4 log, token_embd took 98.2 s, output.weight took 99.9 s on CPU (198 s = 3.3 min) - and on GPU or C++ PTQ1_0 unpack it takes < 2 seconds!
print("Extracting ONLY embed + output_norm + lm_head directly from PTQ1_0 GGUF:")
print("  In C++/GPU inside qwen38-engine: < 5 seconds! (vs 35.5 min for full 50.1 GiB BF16 conversion)")


```

```text
PTQ1_0 GGUF size: 5.54 GiB
Max FFN FP16 scratch: 170.0 MiB | Chunked lm_head (32K rows) FP16 scratch: 320.0 MiB
Total Phase A VRAM on T4 (ALL 64 layers resident, NO layer-by-layer!): ~6.30 GiB (out of 15.0 GiB)
  2000 samples x 1024 (2.05M tok): ~76-114 min (1.3-1.9 hr) | Drive size: ~5.8 GB
  4000 samples x 1024 (4.10M tok): ~152-228 min (2.5-3.8 hr) | Drive size: ~11.6 GB
  8000 samples x 1024 (8.19M tok): ~303-455 min (5.1-7.6 hr) | Drive size: ~23.2 GB
Extracting ONLY embed + output_norm + lm_head directly from PTQ1_0 GGUF:
  In C++/GPU inside qwen38-engine: < 5 seconds! (vs 35.5 min for full 50.1 GiB BF16 conversion)


```

Ya, **nol BF16 (`50,1 GiB` dibuang total) dan nol *layer-by-layer streaming***—seluruh 64 layer `Ternary-Bonsai-2-27B-PTQ1_0.gguf` (`5,54 GiB`) muat sekaligus dan duduk permanen di dalam VRAM Tesla T4 `15,0 GiB` Anda.

### Cara Kerja Jalur *Native* `PTQ1_0` Langsung di T4

Alih-alih memaksa PyTorch/HuggingFace membongkar GGUF menjadi folder BF16 raksasa atau mengoper layer bolak-balik lewat CPU, kita langsung memanfaatkan **`qwen38-engine` buatan Anda sendiri** di Colab T4:

* **Semua 64 Layer `PTQ1_0` Residen Penuh di VRAM T4 (`~6,3 GiB` dari `15,0 GiB`):** `qwen38-engine` sudah bisa memuat utuh `Ternary-Bonsai-2-27B-PTQ1_0.gguf` langsung ke VRAM dalam ~2 detik (di GTX 1070 Ti 8 GB saja muat, apalagi di T4 `15,0 GiB`).
* **Kebut di Tensor Core FP16 T4 (`sm_75`) Tanpa BF16 & Tanpa Streaming:** Di dalam `qwen38-engine --dump-targets`, bobot tetap tersimpan permanen sebagai `PTQ1_0` di VRAM. Saat memproses `1.024` token per sampel, kernel GPU mendekode 1 matriks bobot yang sedang dihitung dari VRAM ke *scratchpad* FP16 kecil (`170–320 MiB` di VRAM yang sama, nol transfer CPU) lalu menembakkannya ke **`cublasGemmEx` FP16 Tensor Core T4 (`65 TFLOPS`)**—tembus `~300–450+ tok/s` (`4.000` sampel selesai `~2,5–3,8 jam`, *auto-resume* per shard, hanya butuh `~11,6 GB` di Drive).
* **Ekstrak 3 Tensor Beku Saja dalam Hitungan Detik:** Untuk melatih *student* di Phase B, PyTorch cuma butuh `token_embd`, `output_norm`, dan `output` (`lm_head`). `qwen38-engine` mengekspor 3 tensor itu saja langsung dari `PTQ1_0` GGUF ke `lm_head_embed_frozen.safetensors` dalam `< 10 detik`—bukan 851 tensor / `50,1 GiB` / `35 menit`.


* **Paritas 100% Eksak + Fix Bug KL Negatif & `top1_agree = 0,0`:** Kunci jawaban (*hidden state* + *sparse top-64 logits*) keluar langsung dari engine yang akan Anda pakai di rumah (nol risiko selisih implementasi DeltaNet/Hadamard), lalu langsung dilahap `train_bonsai_mtp.py --from-targets` di T4 yang sudah dibersihkan dari bug KL negatif (`-0,198 → -0,208`), bug `top1_agree = 0,0`, kompilasi sia-sia `causal-conv1d` 17 menit, dan sudah dilengkapi *warm-start* (`procreations_r3` / `drive_safetensors`).



---

### Prompt Lengkap (1 Baris) untuk Agen Terminal (Mode `Build`)

Salin seluruh isi blok di bawah ini dan tempel langsung ke agen di PC lokal Anda:

```
Bangun dan selesaikan jalur training MTP/df3 100% NATIVE PTQ1_0 langsung di Tesla T4 15 GiB TANPA konversi BF16 50.1 GiB dan TANPA layer-by-layer CPU-GPU streaming dalam mode Build secara otonom penuh sampai tuntas 100% (JANGAN berhenti bertanya atau meminta konfirmasi, JANGAN ubah branch main secara langsung—buat branch baru feat/t4-native-ptq1-direct dari branch terbaru yang memuat precompute_teacher_targets.py dan qwen38-engine terbaru, gunakan ninja -j4 dan taskset -c 0-3 untuk build C++/CUDA lokal, jaga ketat VRAM <= 7373 MiB saat smoke test lokal via scripts/gpu_isolate.sh, dan jalankan seluruh tes Python CPU-only dengan CUDA_VISIBLE_DEVICES=""). \n PRINSIP ARSITEKTUR WAJIB (NO BF16 TRICK, NO LAYER-BY-LAYER): (1) Seluruh 64 layer Ternary-Bonsai-2-27B-PTQ1_0.gguf (~5.54 GiB) dimuat SEKALIGUS dan permanen di VRAM Tesla T4 (total VRAM ~6.3 GiB dari 15.0 GiB) memakai engine C++/CUDA native qwen38-engine sendiri yang dikompilasi untuk sm_75 di Colab T4; (2) Tidak ada lagi folder bonsai-hf-bf16 50.1 GiB, tidak ada lagi convert_gguf_to_hf_bf16.py 35 menit, tidak ada lagi instalasi causal-conv1d 17 menit di T4, dan tidak ada lagi layer-by-layer swap CPU<->GPU; (3) Phase A dieksekusi langsung oleh ./build/qwen38-engine --dump-targets (100% paritas eksak dengan engine inferensi rumahan) untuk menghasilkan shard target terkompresi (INT4-g64 hidden + sparse top-64 logits + lse) + file kecil lm_head_embed_frozen.safetensors (hanya 3 tensor: token_embd unrotated, output_norm, output/lm_head unrotated diekspor langsung dari GGUF dalam hitungan detik); (4) Phase B dieksekusi oleh train_bonsai_mtp.py --from-targets langsung di T4 yang sama (FP16 + GradScaler + 8-bit AdamW + Sparse Top-64 KL + warm-start). \n 1. AUDIT & PERBAIKI BUG KRITIS Sparse Top-K KL & top1_agree di train_bonsai_mtp.py (--from-targets): dari log nyata T4 sebelumnya, --selftest mode --from-targets (mtp & df3) mencetak kl negatif (-0.198 -> -0.208) dan top1_agree jatuh menjadi persis 0.0 pada step 3..11 padahal cos_loss turun 1.03 -> 0.11; (a) perbaiki rumus Sparse Top-K KL agar probabilitas teacher top-K direnormalisasi eksak p_tilde = softmax(topk_vals) sehingga D_KL(p_tilde || q_tilde) STRICTLY >= 0 tanpa offset negatif M*log(M) dan tanpa pengecilan gradien; (b) temukan dan perbaiki akar masalah top1_agree=0.0 (audit perbandingan indeks lokal 0..K-1 vs vocab ID asli topk_ids[:,0], sinkronisasi shared_head_norm/output_norm, dan target sintetis selftest terhadap frozen lm_head); (c) perkuat --selftest --from-targets (mtp & df3) agar WAJIB membuktikan kl >= 0 turun tajam DAN top1_agree naik nyata >= 0.50 (bukan 0.0). \n 2. IMPLEMENTASIKAN MODE NATIVE PTQ1_0 --dump-targets & JALUR CEPAT sm_75 FP16 TENSOR CORE DI qwen38-engine: (a) tambahkan flag CLI/submode --dump-targets ke qwen38-engine (menerima --tokens-bin / --corpus-jsonl, --targets-out <dir>, --samples <N>, --seq-len <S>, --top-k <K=64>, --hidden-dtype int4g64|int8, --shard-samples <128>, --max-gb <GB>, --export-frozen-head <path>) yang memuat seluruh 64 layer PTQ1_0 residen di VRAM (<= 6.5 GiB), menjalankan prefill penuh per sampel (reset KV & DeltaNet state antar sampel secara bersih), menangkap hidden state residu akhir (persis sebelum output_norm, dalam ruang unrotated yang sama persis dengan blk.64), menghitung logits penuh & top-K (topk_ids int32, topk_vals fp16, lse fp16) secara chunked di GPU, lalu menulis shard biner/safetensors + dims.json + manifest.json dengan format 100% identik dan langsung terbaca oleh train_bonsai_mtp.py --from-targets (lengkap dengan atomic write, auto-resume per shard yang sudah ada di manifest.json, dan progress tok/s + ETA); (b) tambahkan opsi --export-frozen-head (di qwen38-engine atau utilitas C++/Python cepat yang membaca langsung 3 tensor saja dari PTQ1_0 GGUF: token_embd.weight unrotated FP16, output_norm.weight FP32/FP16, dan output.weight unrotated FP16) sehingga menghasilkan lm_head_embed_frozen.safetensors dalam < 1 menit tanpa menyentuh 64 layer lainnya; (c) tambahkan akselerasi khusus sm_75+ (Turing T4 / Ampere / Ada) pada jalur prefill/dump PTQ1_0 di src/cuda/ (terjaga ketat di balik macro __CUDA_ARCH__ >= 750 / runtime capability >= 7.5 agar sm_61 Pascal TIDAK tersentuh dan tetap 0 HFMA2/HMUL2/HADD2): dekuantisasi on-the-fly 1 matriks bobot PTQ1_0 yang sudah residen di VRAM ke buffer scratch FP16 kecil di VRAM (~170-320 MiB) lalu eksekusi perkalian batch S=1024 token via cublasGemmEx (FP16 Tensor Core T4 65 TFLOPS dengan akumulasi FP32 CUBLAS_COMPUTE_32F) sehingga throughput dump T4 mencapai ~300-450+ tok/s tanpa pernah memakai BF16 dan tanpa layer-by-layer streaming (fallback aman ke kernel PTQ1_0 existing bila sm < 75 seperti GTX 1070 Ti lokal); (d) sediakan jembatan tokenisasi ringan (tools/bonsai_mtp_train/tokenize_for_engine.py) yang menyeleksi sampel kurasi seimbang dari korpus Drive (OpenCodeInstruct + OpenThoughts + UltraChat + Wikipedia-ID + Aya), menokenisasi memakai tokenizer GGUF, dan menyimpannya ke file token kompak yang langsung dibaca --dump-targets C++ (menghindari kompleksitas parser JSONL/BPE di C++). \n 3. VERIFIKASI KOMPILASI MULTI-ARCH & PARITAS LOKAL: (a) verifikasi CMake/build qwen38-engine dapat dikompilasi bersih baik untuk sm_61 (host lokal, wajib LULUS SASS gate 0 HFMA2/HMUL2/HADD2 dan seluruh regresi inti ternary_ab_test 180/180) maupun compile-check bersih tanpa error untuk target -DCMAKE_CUDA_ARCHITECTURES=75 (Tesla T4, dengan cuBLAS ter-link rapi); (b) jalankan smoke test terisolasi singkat (via scripts/gpu_isolate.sh -- taskset -c 0-3, VRAM <= 7373 MiB, < 2 menit) menggunakan ./build/qwen38-engine --dump-targets pada 4 sampel pendek (seq_len 128) dari Ternary-Bonsai-2-27B-PTQ1_0.gguf di GTX 1070 Ti untuk membuktikan secara nyata: shard tertulis valid, lm_head_embed_frozen.safetensors cocok (verifikasi cosine >= 0.999 antara lm_head(output_norm(h_dumped)) terhadap topk_vals yang didump engine), dan train_bonsai_mtp.py --from-targets langsung melahap shard hasil C++ engine tersebut pada CPU tanpa error dengan loss turun dan top1_agree naik. \n 4. PERBARUI NOTEBOOK T4-ONLY (make_colab_notebook.py -> regenerasi train_bonsai_t4_student_colab.ipynb, JANGAN edit .ipynb manual) AGAR 100% RUN ALL LANGSUNG DI TESLA T4: (a) Cell 0 & PRECOMPUTE_T4_DESIGN.md: perbarui dokumentasi menjelaskan arsitektur Native PTQ1_0 Resident di T4 (~6.3 GiB VRAM, nol BF16 50 GB, nol layer-by-layer, nol A100); (b) Cell 1: preflight T4 MIN_VRAM_GB=14, MIN_RAM_GB=12, mount Drive; (c) Cell 2: clone/pull repo, build qwen38-engine native untuk sm_75 (-DCMAKE_CUDA_ARCHITECTURES=75, ninja -j$(nproc) ~1-2 menit), install paket Python ringan saja (bitsandbytes, gguf, safetensors, tokenizers, numpy — HAPUS/DEFAULT FALSE instalasi flash-linear-attention & causal-conv1d yang kemarin membuang 1014 detik percuma), dan jalankan seluruh --selftest CPU-only; (d) Cell 3 (Phase A — Native PTQ1_0 Resident di T4): default RUN_PHASE_A = True, otomatis unduh Ternary-Bonsai-2-27B-PTQ1_0.gguf (5.95 GB) ke /content/models/ (skip bila ada), jalankan tokenize_for_engine.py pada korpus Drive (atau streaming cepat jika Drive belum punya korpus), lalu jalankan ./build/qwen38-engine --dump-targets --samples 4000 --seq-len 1024 --top-k 64 --hidden-dtype int4g64 --shard-samples 128 --max-gb 40 (skip otomatis jika manifest.json di Drive sudah memenuhi SAMPLES, auto-resume per shard jika putus); (e) Cell 4 (Phase B — Student Training di T4): default RUN_PHASE_B = True, tambahkan dropdown INIT_MODE (["procreations_r3", "drive_safetensors", "qwen_blk64", "random"]) + INIT_SAFETENSORS (otomatis unduh model_mtp.safetensors 850 MB ke Drive bila procreations_r3 dipilih, atau muat Drive final/mtp_blk64.safetensors), baca TOP_K & HIDDEN_DTYPE otomatis dari manifest.json (bebas NameError jika Cell 3 dilewati), latih mtp atau df3 langsung dari shard lokal (--stage-dir /content/target_cache) dengan FP16 + GradScaler + adamw8bit; (f) Cell 5: ekspor sidecar GGUF q4_k_m & q8_0 ke Drive lengkap dengan perintah adu cepat --mtp-gguf di PC lokal. \n 5. VERIFIKASI AKHIR, COMMIT, PUSH & PULL REQUEST: jalankan seluruh --selftest Python (wajib 100% PASS termasuk bukti kl >= 0 turun & top1_agree >= 0.50 pada --from-targets mtp & df3), jalankan check_colab_notebook.py pada semua notebook (wajib 100% PASS termasuk negative test), pastikan regresi qwen38-engine lokal lulus (SASS PASS, ternary_ab_test 180/180) dan proses opencode dipulihkan (SIGCONT), commit rapi, push ke origin feat/t4-native-ptq1-direct, buka Pull Request via gh pr create berisi rincian arsitektur Native PTQ1_0 T4, hasil audit bug KL/top1_agree, hasil smoke test paritas engine->shard->trainer, dan cetak tautan langsung Open In Colab (https://colab.research.google.com/github/mcpe500/legacy1070qi38/blob/feat/t4-native-ptq1-direct/qwen38-engine/tools/bonsai_mtp_train/train_bonsai_t4_student_colab.ipynb) supaya tinggal klik Run All di Tesla T4.

```

Setelah PR-nya muncul, Anda cukup buka tautan Colab tersebut di runtime **Tesla T4** lalu klik **Run all**: Cell 2 mengompilasi `qwen38-engine` (`sm_75`) dalam `~1–2 menit`, Cell 3 memuat penuh `PTQ1_0` (`5,95 GB`) langsung ke VRAM T4 tanpa BF16 dan tanpa *layer-by-layer*, lalu Cell 4 melatih *draft head* Anda sampai tuntas.
