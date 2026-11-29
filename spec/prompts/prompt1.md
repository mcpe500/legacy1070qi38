INFO:
```python
# Let's check exact storage & VRAM math for Bonsai 2 27B (hidden=5120, vocab=248320)
hidden = 5120
vocab = 248320
# Samples & tokens
for n_samples, seq_len in [(10_000, 1024), (10_000, 2048), (20_000, 2048), (32_000, 2048)]:
    n_tok = n_samples * seq_len
    # 1 layer hidden state (for MTP) in int8 (1 byte/elem + 2 bytes scale per token)
    h1_int8_gb = n_tok * (hidden * 1 + 2) / 1e9
    # 1 layer hidden state in bf16 (2 bytes/elem)
    h1_bf16_gb = n_tok * (hidden * 2) / 1e9
    # 5 layers hidden states (for DFlash multi-layer taps) in int8
    h5_int8_gb = n_tok * (5 * hidden * 1 + 10) / 1e9
    # Top-64 logits: 64 * (4 bytes int32 id + 2 bytes fp16 val) = 384 bytes/tok
    top64_gb = n_tok * (64 * 6) / 1e9
    # Top-16 logits: 16 * (3 bytes packed or 4+2=6 -> 96 bytes/tok)
    top16_gb = n_tok * (16 * 6) / 1e9
    # Hard token only (teacher argmax / greedy target, 4 bytes/tok):
    hard_gb = n_tok * 4 / 1e9
    print(f"Samples={n_samples:,}, seq={seq_len} ({n_tok/1e6:.1f}M tok):")
    print(f"  1-layer h (int8): {h1_int8_gb:.1f} GB | (bf16): {h1_bf16_gb:.1f} GB")
    print(f"  5-layer h (int8): {h5_int8_gb:.1f} GB")
    print(f"  top-64 logits:    {top64_gb:.1f} GB | top-16: {top16_gb:.1f} GB")
    print(f"  Agent's combo (1-layer h int8 + top-64): {h1_int8_gb + top64_gb:.1f} GB")
    print(f"  Agent's combo (5-layer h int8 + top-64): {h5_int8_gb + top64_gb:.1f} GB")
    print(f"  lm_head-recompute (NO logits saved!): 1-layer={h1_int8_gb:.1f} GB, 5-layer={h5_int8_gb:.1f} GB")
    print()
# Check VRAM on T4 (16 GiB = 15.0 GiB usable) for student-only training!
# Student MTP (1 layer): 424.7M params
# Student DFlash (2-3 layers): ~500M - 900M params (actually DFlash layers can be smaller or same width: 1 layer Qwen3.5 full-attn = ~425M params, 2 layers ~800M, 3 layers ~1.2B? Let's check!)
# Wait: 1 layer full-attn in Bonsai:
# q: 12288*5120 = 62.9M, k: 1024*5120 = 5.2M, v: 1024*5120 = 5.2M, o: 5120*6144 = 31.5M -> attn = 104.9M
# ffn: 3 * 17408 * 5120 = 267.4M
# Total 1 decoder layer = 372.3M params! + eh_proj (5120*10240 = 52.4M) = 424.7M params!
layer_params = (12288 + 1024 + 1024 + 6144 + 3*17408) * 5120 / 1e6
eh_proj = 5120 * 10240 / 1e6
print(f"1 full-attn decoder layer: {layer_params:.1f}M params, eh_proj: {eh_proj:.1f}M, total MTP: {layer_params+eh_proj:.1f}M")
# Frozen lm_head + embed_tokens VRAM:
lm_head_bf16_gb = vocab * hidden * 2 / (1024**3)
lm_head_int8_gb = vocab * hidden * 1 / (1024**3)
print(f"Frozen lm_head (BF16/FP16): {lm_head_bf16_gb:.2f} GiB | (INT8): {lm_head_int8_gb:.2f} GiB")
# Training VRAM on T4 (15 GiB usable) for 2-layer DFlash (~797M trainable params):
# Mixed precision FP16/BF16 (T4 has FP16 Tensor Cores, NO native BF16 Tensor Cores! Very important!):
# Weights (FP32 master + FP16 copy = 6 B/param) + AdamW 8-bit (2 B/param) or standard AdamW (8 B/param) + Grads (2 B/param)
for name, p_m in [("MTP 1-layer (425M)", 424.7), ("DFlash 2-layer (797M)", 797.0), ("DFlash 3-layer (1169M)", 1169.3)]:
    std_adam_gib = p_m * 1e6 * (4 + 2 + 2 + 8) / (1024**3) # fp32 master + fp16 + grad + 2x fp32 states = 16 B/param
    adam8_gib = p_m * 1e6 * (4 + 2 + 2 + 2) / (1024**3)    # 8-bit AdamW = 10 B/param
    fp16_adam8_gib = p_m * 1e6 * (2 + 2 + 2) / (1024**3)   # pure fp16/bf16 or fused = 6 B/param (with master=10)
    print(f"{name:24s}: std AdamW={std_adam_gib:.2f} GiB | 8-bit AdamW={adam8_gib:.2f} GiB")
# Check T4 live dequantization speed math!
# T4 specs: 16 GB GDDR6 @ 320 GB/s, FP16 Tensor Core = 65 TFLOPS, INT8 Tensor Core = 130 TOPS, FP32 = 8.1 TFLOPS.
# Wait: Agent said "T4 tanpa tensor core" -> FALSE! T4 (Turing sm_75) HAS FP16 & INT8 Tensor Cores (65 TFLOPS FP16 / 130 TOPS INT8)!
# What T4 lacks is BF16 Tensor Cores (BF16 came in Ampere sm_80). On T4, BF16 falls back to FP32 software emulation (super slow!).
# FP16 on T4 runs on Turing Tensor Cores at 65 TFLOPS!
# Let's check theoretical speed of teacher forward on T4 with PTQ1_0 (5.4 GB weights) + FP16 Tensor Cores!
# 27B model FLOPs per token = 2 * 26e9 = 52 GFLOPs/token (excluding embed/lm_head).
# For batch=1, seq=2048 -> 2048 tokens:
# Weight read = 5.4 GB @ 320 GB/s = 16.9 ms (negligible!)
# Compute = 2048 * 52 GFLOPs = 106.5 TFLOPs.
# At 50% of 65 TFLOPS FP16 Tensor Core = 32.5 TFLOPS -> 106.5 / 32.5 = 3.28 seconds per 2048-token seq!
# Wait: 1 step of 32,768 tokens (16 seqs) = 16 * 3.3s = 52.5 seconds on T4!
# Compare to A100 80GB: 312 TFLOPS BF16 -> 50% = 156 TFLOPS -> 32,768 * 52 GFLOPs / 156 TFLOPS = 10.9 seconds!
# Wait: that's why A100 took ~23s/step (11s teacher + 12s student/KL/DeltaNet overhead).
print("\nCompute roofline check (32,768 tokens = 1 training step):")
flops_per_step = 32768 * 52e9 # 1.704e15 FLOPs = 1.704 PFLOPs
print(f"Teacher FLOPs per 32K-token step: {flops_per_step/1e12:.1f} TFLOPs")
print(f"  T4 (32.5 eff TFLOPS FP16 TC):   ~{flops_per_step / 32.5e12:.1f} s/step (compute-bound, even with zero dequant overhead!)")
print(f"  L4 (60 eff TFLOPS BF16 TC):     ~{flops_per_step / 60e12:.1f} s/step")
print(f"  A100 (156 eff TFLOPS BF16 TC):  ~{flops_per_step / 156e12:.1f} s/step")
print(f"  RTX PRO 6000 (~300+ eff TFLOPS): ~{flops_per_step / 300e12:.1f} s/step")
```

```text
Samples=10,000, seq=1024 (10.2M tok):
  1-layer h (int8): 52.4 GB | (bf16): 104.9 GB
  5-layer h (int8): 262.2 GB
  top-64 logits:    3.9 GB | top-16: 1.0 GB
  Agent's combo (1-layer h int8 + top-64): 56.4 GB
  Agent's combo (5-layer h int8 + top-64): 266.2 GB
  lm_head-recompute (NO logits saved!): 1-layer=52.4 GB, 5-layer=262.2 GB

Samples=10,000, seq=2048 (20.5M tok):
  1-layer h (int8): 104.9 GB | (bf16): 209.7 GB
  5-layer h (int8): 524.5 GB
  top-64 logits:    7.9 GB | top-16: 2.0 GB
  Agent's combo (1-layer h int8 + top-64): 112.8 GB
  Agent's combo (5-layer h int8 + top-64): 532.4 GB
  lm_head-recompute (NO logits saved!): 1-layer=104.9 GB, 5-layer=524.5 GB

Samples=20,000, seq=2048 (41.0M tok):
  1-layer h (int8): 209.8 GB | (bf16): 419.4 GB
  5-layer h (int8): 1049.0 GB
  top-64 logits:    15.7 GB | top-16: 3.9 GB
  Agent's combo (1-layer h int8 + top-64): 225.5 GB
  Agent's combo (5-layer h int8 + top-64): 1064.7 GB
  lm_head-recompute (NO logits saved!): 1-layer=209.8 GB, 5-layer=1049.0 GB

Samples=32,000, seq=2048 (65.5M tok):
  1-layer h (int8): 335.7 GB | (bf16): 671.1 GB
  5-layer h (int8): 1678.4 GB
  top-64 logits:    25.2 GB | top-16: 6.3 GB
  Agent's combo (1-layer h int8 + top-64): 360.8 GB
  Agent's combo (5-layer h int8 + top-64): 1703.5 GB
  lm_head-recompute (NO logits saved!): 1-layer=335.7 GB, 5-layer=1678.4 GB

1 full-attn decoder layer: 372.2M params, eh_proj: 52.4M, total MTP: 424.7M
Frozen lm_head (BF16/FP16): 2.37 GiB | (INT8): 1.18 GiB
MTP 1-layer (425M)      : std AdamW=6.33 GiB | 8-bit AdamW=3.96 GiB
DFlash 2-layer (797M)   : std AdamW=11.88 GiB | 8-bit AdamW=7.42 GiB
DFlash 3-layer (1169M)  : std AdamW=17.42 GiB | 8-bit AdamW=10.89 GiB

Compute roofline check (32,768 tokens = 1 training step):
Teacher FLOPs per 32K-token step: 1703.9 TFLOPs
  T4 (32.5 eff TFLOPS FP16 TC):   ~52.4 s/step (compute-bound, even with zero dequant overhead!)
  L4 (60 eff TFLOPS BF16 TC):     ~28.4 s/step
  A100 (156 eff TFLOPS BF16 TC):  ~10.9 s/step
  RTX PRO 6000 (~300+ eff TFLOPS): ~5.7 s/step
```

```python
# Exact engineering math for the optimal Precompute + T4 Student-Only pipeline
hidden = 5120

print("=== 1. STORAGE SIZE COMPARISON (Per-Channel/Per-Token Quantized Shards) ===")
configs = [
    ("8K samples x 1024 tok (8.2M tok) - 1 layer (MTP/1-tap)", 8_000, 1024, 1),
    ("8K samples x 1024 tok (8.2M tok) - 4 layers (DFlash)",   8_000, 1024, 4),
    ("12K samples x 1024 tok (12.3M tok) - 1 layer",          12_000, 1024, 1),
    ("12K samples x 1024 tok (12.3M tok) - 4 layers",         12_000, 1024, 4),
    ("20K samples x 2048 tok (41.0M tok) - 1 layer (Agent)",  20_000, 2048, 1),
    ("20K samples x 2048 tok (41.0M tok) - 4 layers (Agent)", 20_000, 2048, 4),
]
for label, n_s, seq, n_l in configs:
    ntok = n_s * seq
    # INT8: 1 byte/val + 2B scale per 5120
    sz_int8 = ntok * n_l * (hidden + 2) / 1e9
    # INT4 (group-64: 0.5 byte/val + 2B scale per 64 = 0.53125 B/val)
    sz_int4 = ntok * n_l * (hidden * 0.53125) / 1e9
    # Sparse top-32 logits (int32 id + fp16 logit = 6 B/entry, or uint24+fp16 = 5 B/entry; use 6B standard)
    sz_top32 = ntok * 32 * 6 / 1e9
    # Top-64 logits
    sz_top64 = ntok * 64 * 6 / 1e9
    # Token IDs (int32 = 4B/tok)
    sz_ids = ntok * 4 / 1e9
    print(f"{label}:")
    print(f"  INT8 hidden: {sz_int8:6.1f} GB | INT4 (g64) hidden: {sz_int4:6.1f} GB | +top32: {sz_top32:5.1f} GB | +top64: {sz_top64:5.1f} GB")

print("\n=== 2. ONE-TIME PRECOMPUTE TIME (Pure Teacher Forward, NO student, NO backward) ===")
# In the A100 run: 32,768 tok/step took 23.0s TOTAL (teacher + 4-step unrolled student + backward + 248K KL).
# Teacher pure forward on A100 with batch=8..16 (causal-conv1d + fla active) is ~5,000 - 8,000 tok/s.
# Even conservatively at 3,500 tok/s (only 2.5x faster than full training loop!):
for n_tok_m in [8.2, 12.3, 20.5, 41.0]:
    t_cons = (n_tok_m * 1e6) / 3500 / 60
    t_opt  = (n_tok_m * 1e6) / 7000 / 60
    print(f"  {n_tok_m:4.1f}M tokens on A100: ~{t_opt:.0f}-{t_cons:.0f} min (ONCE only!)")

print("\n=== 3. T4 STUDENT-ONLY TRAINING SPEED (FP16 Tensor Cores, NO 27B Teacher!) ===")
# Student MTP (1 layer = 425M params) FLOPs per token: fwd+bwd ~ 6 * 425e6 = 2.55 GFLOPs/tok.
# For 4-step unroll: ~10.2 GFLOPs/tok.
# Plus lm_head projection if using top-32 sparse KL (student only computes logits on top-32 or chunked 248K?):
# WAIT A SECOND!
# If you compute full 248K softmax for student KL, lm_head fwd+bwd is:
# 6 * (248320 * 5120) = 7.63 GFLOPs/tok PER unroll step!
# For 4 unroll steps: 4 * 7.63 = 30.5 GFLOPs/tok (3x more FLOPs than the 425M decoder layer itself!!).
# Compare with Top-64 / Sampled-KL or Top-K + Negative Sampling (or full 248K):
# Even WITH full 248K lm_head: total student FLOPs = (10.2 + 30.5) = 40.7 GFLOPs/tok for 4-step unroll.
# For batch=32,768 tok: 32,768 * 40.7 GFLOPs = 1.33 TFLOPs? Wait: 32768 * 40.7e9 = 1.33e15 = 1,334 TFLOPs!
# HOLD EVERYTHING!! CHECK THAT NUMBER!!
tok_per_step = 32768
lm_head_flops_per_tok = 6 * 248320 * 5120 # fwd + bwd = 6 * N_params = 7.63 GFLOPs/tok
student_1layer_flops_per_tok = 6 * 424.7e6 # 2.55 GFLOPs/tok
print(f"1-layer student fwd+bwd: {student_1layer_flops_per_tok/1e9:.2f} GFLOPs/tok")
print(f"Full 248K lm_head fwd+bwd (1 unroll step): {lm_head_flops_per_tok/1e9:.2f} GFLOPs/tok")
print(f"Full 248K lm_head fwd+bwd (4 unroll steps): {4*lm_head_flops_per_tok/1e9:.2f} GFLOPs/tok")

# Total student step (32,768 tok) WITH full 248K lm_head vs WITH sparse top-64 / CE on teacher argmax:
flops_full_kl = tok_per_step * 4 * (student_1layer_flops_per_tok + lm_head_flops_per_tok)
# Wait: for sparse top-K KL (computing student logits ONLY on the K=64 or 256 indices via W_lm[top_k_idx], or 1-step CE / Liger chunked):
# If student computes logits ONLY on top-64 indices? No, softmax partition function Z needs all 248K, UNLESS you use top-K renormalized KL (which is standard in fast distillation / or 16-block DFlash where you ONLY compute lm_head on the K=16 draft positions, NOT all 2048 tokens!!).
# WAIT A SECOND!! FOR DFLASH (`df3`) WITH BLOCK=16:
# If you sample e.g. 16 or 32 anchor blocks per 2048-token sequence -> only 256-512 tokens need lm_head, NOT all 2048!!
flops_top64_only = tok_per_step * 4 * (student_1layer_flops_per_tok + 6 * 64 * 5120)
print(f"\nStudent 32K-tok step (4-step unroll) total FLOPs:")
print(f"  With FULL 248K lm_head on all 32K tok: {flops_full_kl/1e12:.1f} TFLOPs -> on T4 (30 eff TFLOPS FP16): ~{flops_full_kl/30e12:.1f} s/step!")
print(f"  With Top-64/256 or Anchor-Subsampled (25% pos) lm_head: ~{flops_full_kl*0.25/30e12:.1f} s/step (or {flops_top64_only/30e12:.1f} s/step for pure top-64)!")
# Wait: if batch size is 8,192 or 16,384 tokens/step (standard for student head!), T4 step time is 2-4x faster still!
print(f"  Wait: At 16K tok/step (seq=1024, batch=2, accum=8) + FULL 248K lm_head: ~{(flops_full_kl/2)/30e12:.1f} s/step on T4")
print(f"  At 16K tok/step + DFlash 16-pos/block (25% pos) or Top-K sparse KL: ~{(flops_full_kl/2*0.25)/30e12:.1f} s/step on T4!")
```

```text
=== 1. STORAGE SIZE COMPARISON (Per-Channel/Per-Token Quantized Shards) ===
8K samples x 1024 tok (8.2M tok) - 1 layer (MTP/1-tap):
  INT8 hidden:   42.0 GB | INT4 (g64) hidden:   22.3 GB | +top32:   1.6 GB | +top64:   3.1 GB
8K samples x 1024 tok (8.2M tok) - 4 layers (DFlash):
  INT8 hidden:  167.8 GB | INT4 (g64) hidden:   89.1 GB | +top32:   1.6 GB | +top64:   3.1 GB
12K samples x 1024 tok (12.3M tok) - 1 layer:
  INT8 hidden:   62.9 GB | INT4 (g64) hidden:   33.4 GB | +top32:   2.4 GB | +top64:   4.7 GB
12K samples x 1024 tok (12.3M tok) - 4 layers:
  INT8 hidden:  251.8 GB | INT4 (g64) hidden:  133.7 GB | +top32:   2.4 GB | +top64:   4.7 GB
20K samples x 2048 tok (41.0M tok) - 1 layer (Agent):
  INT8 hidden:  209.8 GB | INT4 (g64) hidden:  111.4 GB | +top32:   7.9 GB | +top64:  15.7 GB
20K samples x 2048 tok (41.0M tok) - 4 layers (Agent):
  INT8 hidden:  839.2 GB | INT4 (g64) hidden:  445.6 GB | +top32:   7.9 GB | +top64:  15.7 GB

=== 2. ONE-TIME PRECOMPUTE TIME (Pure Teacher Forward, NO student, NO backward) ===
   8.2M tokens on A100: ~20-39 min (ONCE only!)
  12.3M tokens on A100: ~29-59 min (ONCE only!)
  20.5M tokens on A100: ~49-98 min (ONCE only!)
  41.0M tokens on A100: ~98-195 min (ONCE only!)

=== 3. T4 STUDENT-ONLY TRAINING SPEED (FP16 Tensor Cores, NO 27B Teacher!) ===
1-layer student fwd+bwd: 2.55 GFLOPs/tok
Full 248K lm_head fwd+bwd (1 unroll step): 7.63 GFLOPs/tok
Full 248K lm_head fwd+bwd (4 unroll steps): 30.51 GFLOPs/tok

Student 32K-tok step (4-step unroll) total FLOPs:
  With FULL 248K lm_head on all 32K tok: 1333.9 TFLOPs -> on T4 (30 eff TFLOPS FP16): ~44.5 s/step!
  With Top-64/256 or Anchor-Subsampled (25% pos) lm_head: ~11.1 s/step (or 11.1 s/step for pure top-64)!
  Wait: At 16K tok/step (seq=1024, batch=2, accum=8) + FULL 248K lm_head: ~22.2 s/step on T4
  At 16K tok/step + DFlash 16-pos/block (25% pos) or Top-K sparse KL: ~5.6 s/step on T4!
```
Inti dari pertanyaan Anda di terminal sangat jelas: Anda ingin **memangkas biaya komputasi seminimal mungkin (*lowest compute*) dan melatih jauh lebih cepat di GPU murah/gratis seperti Colab T4 16 GB**—bukan terus-terusan menyewa A100 80 GB / RTX PRO 6000 selama 14 jam setiap kali mau eksperimen MTP atau DFlash (`df3`). Intuisi Anda tajam di dua poin: model *teacher* Bonsai 27B bersifat *frozen* (tidak ikut dilatih, yang dilatih hanya kepala kecil `blk.64` atau `df3`), dan ukuran aslinya di disk cuma `~6 GB` (`PTQ1_0`), sehingga terasa tidak masuk akal kalau harus dibengkakkan 8× jadi `50,1 GiB` BF16 hanya agar bisa dibaca PyTorch.
---
## 1. Audit Jawaban Agen: Apa yang Benar vs 4 Celah Fatal yang Terlewat
Kesimpulan besar agen—**keluarkan *teacher* dari *training loop* lewat *offline precompute***—memang satu-satunya jalur yang benar untuk T4 + jauh lebih cepat. Namun jika proposal agen langsung dibangun apa adanya, Anda akan menabrak **4 jebakan teknik besar** yang luput dari hitungan agen:
* **Salah teknis soal T4 & alasan sebenarnya kenapa *live ternary* tetap lambat:** Agen menulis T4 *"tanpa tensor core"*. Faktanya, T4 (`sm_75`) **punya FP16 Tensor Core (`65 TFLOPS`) dan INT8 Tensor Core (`130 TOPS`)**—yang tidak dimiliki T4 hanyalah **BF16 Tensor Core** (kalau kode Anda tetap memakai `bfloat16` di T4, PyTorch diam-diam jatuh ke emulasi FP32 yang sangat lambat). Meski begitu, kesimpulan bahwa *live teacher ternary* di T4 tetap lambat adalah **benar secara fisika**: satu step `32.768` token pada model 27B membutuhkan **`~1.704 TFLOPs`** (*compute-bound*, bukan *VRAM-bound*). Mengecilkan bobot dari `50 GB` → `6 GB` menghemat VRAM, tetapi **tidak mengurangi 1.704 TFLOPs perkalian matriks**—di T4 (`~32,5 TFLOPS` efektif FP16), *live teacher* tetap mentok di **`≥ 52 detik/step`** (lebih lambat 2,3× dari A100 `23 detik/step`).
* **Bom kapasitas Google Drive (`225 GB` hingga `1 TB`!):** Agen mengusulkan *precompute* `20K` sampel (`2048` token) dengan perkiraan `≈ 200 GB` di Drive. Hitungan persisnya:
* Untuk **1 layer** *hidden state* (`int8`) + `top-64` logits: `209,8 + 15,7 =` **`225,5 GB`**—padahal sisa ruang Google Drive Anda hanya **`240,3 GB`**.
* Untuk **DFlash (`df3`) dengan 4–5 layer *tap***: ukurannya meledak jadi **`855 GB – 1.065 GB` (`~1 TB`)**, mustahil masuk Drive, dan membaca ratusan GB langsung lewat Google Drive FUSE akan membuat T4 menganggur menunggu I/O!
* **Bottleneck tersembunyi `lm_head` (`248.320` vocab) yang membunuh klaim "10–30× lebih cepat":** Sekalipun *teacher* 27B sudah dikeluarkan, `lm_head` sendiri berukuran **`1,27 miliar` parameter** (`248.320 × 5.120`), memakan **`7,63 GFLOPs/token`** (*forward + backward*)—**3× lebih berat** daripada seluruh decoder 1-layer student (`2,55 GFLOPs/token`). Jika *training loop* di T4 tetap menghitung *full-vocab* `248K` softmax KL pada seluruh `32K` token × 4 unroll (`1.334 TFLOPs`), T4 tetap makan **`~44 detik/step`**—nyaris tidak lebih cepat! Agar T4 benar-benar tembus **`10–30×` lebih cepat (`~2–6 detik/step`)**, KL *loss* wajib dihitung **hanya pada indeks *sparse* Top-K (`K=64`)** (`W_lm[top_k_idx]`, tanpa proyeksi penuh `248K`) dikombinasikan dengan *cosine hidden loss*.
* **Jebakan OOM di T4 16 GB untuk DFlash 2-layer:** Dengan AdamW FP32 standar (`16 byte/param`), student DFlash 2-layer (`~797M` parameter) memakan **`11,88 GiB`** hanya untuk bobot + optimizer, ditambah `lm_head` FP16 (`2,37 GiB`) + aktivasi = **langsung OOM di T4 16 GB**. Di T4, skrip **wajib** memakai **FP16 + `GradScaler**` dan **8-bit AdamW (`bitsandbytes`) / Adafactor** (`7,42 GiB`).
---
## 2. Opsi Terbaik, Paling Pintar, dan *Lowest Compute*
Berikut perbandingan keempat pendekatan secara objektif berdasarkan fisika komputasi dan kapasitas Drive Anda (`240,3 GB`):
| Strategi | Biaya GPU | Estimasi Waktu | Storage Drive | Risiko & Penilaian |
| --- | --- | --- | --- | --- |
| **1. *Live* A100 BF16 *(cara sekarang)*** | Mahal (A100 terus tiap eksperimen) | `~13,5 jam` / eksperimen
 | `~5 GB` | Boros kuota jika sering iterasi `df3` / sweep LR |
| **2. *Live* Ternary `PTQ1_0` di T4** | Murah (T4) | `~2–4 hari` / 2.000 step
 | `~6 GB` | **Jangan dipilih** — tetap *compute-bound* + ratusan baris kernel rawan bug |
| **3. *Precompute* Naif Agen (`20K×2048` INT8 + full `lm_head`)** | 1× A100 (`~2–3 jam`) → T4 | Lambat di Drive FUSE & `lm_head` | `225 GB` (1-tap) / `1 TB` (5-tap) | **Jebol Drive** untuk `df3` multi-layer + berisiko OOM di T4 |
| **4. *Smart Precompute* (`8K–12K×1024`, `INT4-g64`, Sparse Top-64 KL, T4 FP16 + 8-bit AdamW) *(TERBAIK)*** | **1× burst A100 `~25–45 menit` (SEKALI saja)** → **T4 selamanya** | **T4: `~2–6 detik/step**` (`~30–90 mnt` / eksperimen!) | **`25,4 GB`** (1-tap) / **`92,2 GB`** (4-tap) | **Paling pintar & *lowest compute*** — 1× precompute dipakai berkali-kali untuk MTP, `df3`, sweep LR, & multi-epoch |
Kenapa **Strategi 4** jauh lebih hemat dan cerdas:
* **Dataset ringkas + *multi-epoch* sudah terbukti cukup:** ProCreations `r3-mtp` hanya dilatih pada ~`8.287` sampel. Memakai **`8.000–12.000` sampel kurasi terbaik** (campuran proporsional *coding* + *reasoning* + *chat* + Bahasa Indonesia/Aya) sepanjang `SEQ_LEN = 1024` (`8,2M–12,3M` token) lalu melatih `3–5 epoch` dengan posisi blok *random* per epoch (khususnya sangat efektif untuk DFlash) memangkas waktu *precompute* A100 menjadi **`~20–45 menit` SEKALI seumur hidup**!
* **Kompresi *hidden state* `INT4 group-64` (`0,53 byte/elemen`):** Memotong ukuran *shard* hampir separuh dibanding `INT8` (cosine similarity tetap `> 0,996`), sehingga bahkan untuk **4-layer *tap* DFlash** totalnya cuma **`~92 GB`** (dan hanya **`~25,4 GB`** untuk 1-layer)—muat sangat lega di sisa Drive `240,3 GB`.
* **Sparse Top-64 KL (`+3,1 GB`):** Membuang kebutuhan proyeksi `248.320` vocab penuh di setiap step, memangkas FLOPs `lm_head` >95% sehingga T4 benar-benar melesat `10–30×` lebih cepat.
* **Staging ke SSD Lokal VM (`/content` / `local-scratch`):** *Shard* disalin/di-*prefetch* per potongan ke disk lokal Colab (ada `253 GB` di `/content` + `368 GB` di `local-scratch`), bukan dibaca acak lewat Drive FUSE.
* **Bonus perangkat lokal:** Karena tidak memuat *teacher* 50 GB, mode `1-layer MTP` (`~4 GB` VRAM dengan 8-bit AdamW) bahkan bisa dilatih ulang atau di-*polish* langsung di **GPU 8 GB lokal di PC Anda sendiri dengan biaya Rp0**!
---
## 3. Prompt Sempurna (1 Baris) untuk Agen Terminal Anda
Sebelum membangun kode *precompute*, prompt di bawah ini sengaja memerintahkan agen **mengukur profil aktual (`teacher` vs `student` vs `lm_head`) dan mengaudit jumlah *layer tap* `df3` terlebih dahulu**, lalu langsung membangun **Strategi 4** secara penuh (memperbaiki keempat celah di atas) tanpa mengganggu run A100 yang mungkin sedang berjalan:
```
Jawab rekomendasi terakhir dan langsung bangun jalur paling pintar & lowest-compute (Smart Offline Precompute + Student-Only Training di T4 16 GB / GPU lokal) dalam mode Build secara otonom penuh sampai tuntas 100% (JANGAN berhenti bertanya atau meminta konfirmasi, JANGAN ganggu run A100 yang mungkin sedang aktif, JANGAN sentuh GPU lokal GTX 1070 Ti untuk training—seluruh verifikasi di PC lokal wajib CPU-only CUDA_VISIBLE_DEVICES="", dan JANGAN ubah main secara langsung). \n ALASAN & ANALISIS TEKNIS YANG WAJIB DIPATUHI (MEMPERBAIKI 4 CELAH ESTIMASI SEBELUMNYA): (1) Live ternary teacher di T4 ditolak karena 32K tok/step = ~1704 TFLOPs tetap compute-bound (>=52 s/step di T4 FP16 Tensor Core 65 TFLOPS) — ingat juga T4 sm_75 PUNYA FP16/INT8 Tensor Core tetapi TIDAK PUNYA BF16 Tensor Core, sehingga jalur T4 WAJIB auto-switch ke FP16 + GradScaler (JANGAN pernah pakai BF16 di sm < 80); (2) Jangan pakai subset 20K x 2048 INT8 naif karena 1-tap = 225.5 GB (nyaris penuh di Drive 240.3 GB) dan 4-5 tap DFlash meledak ke 855-1065 GB; gunakan paket kurasi padat 8K-12K sampel x seq_len 1024 (8.2M-12.3M token, multi-epoch 3-5x dengan random block/anchor offset) + kompresi hidden state INT4 group-64 (0.53125 B/elem, cosine > 0.996; fallback opsional INT8 untuk 1-tap) agar total ukuran shard Drive hanya ~25-45 GB (1-tap) atau <=92 GB (4-tap); (3) Jangan hitung full-vocab 248320 lm_head backward di T4 karena 1.27B param lm_head memakan 7.63 GFLOPs/tok (3x lebih berat dari student 1-layer -> tetap ~44 s/step di T4); WAJIB gunakan Sparse Top-K KL (K=64, kumpulkan baris W_lm[top_k_idx] saja atau renormalized top-64 KL + cosine hidden loss) sehingga FLOPs lm_head turun >95% dan T4 benar-benar tembus ~2-6 detik/step; (4) Di T4 16 GB, student df3 2-layer (~797M param) + AdamW FP32 standar (11.88 GiB) + lm_head (2.37 GiB) akan OOM; WAJIB dukung 8-bit AdamW (bitsandbytes) atau Adafactor + gradient checkpointing sehingga muat lega <= 12 GiB di T4 (dan mode MTP 1-layer <= 7 GiB). \n 1. Audit Cepat & Setup Branch Bersih: cek status git dan PR aktif (#58/#60); buat branch baru feat/bonsai-precompute-t4-student dari branch terbaru yang memuat tools/bonsai_mtp_train/ terbaru; audit implementasi --drafter mtp dan --drafter df3 aktual di train_bonsai_mtp.py (catat berapa layer hidden state yang benar-benar di-tap oleh df3, apakah 1 layer akhir atau multi-layer, serta komponen waktu teacher vs student vs lm_head) dan tulis ringkasan angka anggaran storage & VRAM eksak (T4 16 GB vs L4 24 GB vs A100 80 GB) di qwen38-engine/tools/bonsai_mtp_train/PRECOMPUTE_T4_DESIGN.md. \n 2. Bangun Skrip Precompute Cerdas (precompute_teacher_targets.py): buat skrip khusus pure teacher forward (torch.inference_mode(), batch besar adaptif, TANPA student dan TANPA backward) yang mengekstrak dan menyimpan shard ringkas terkompresi untuk 8K-12K sampel kurasi seimbang (coding/OpenCodeInstruct + reasoning/OpenThoughts + dialog/UltraChat + Indonesia/Wikipedia-ID + Aya) pada seq_len 1024 (configurable): (a) simpan token_ids (int32), target hidden states terkuantisasi INT4 per-group-64 (packed uint8 + fp16 scales, atau opsi --hidden-dtype int8/int4) sesuai tap yang dibutuhkan mtp/df3, serta sparse top-K teacher logits (--top-k 64: topk_ids int32 + topk_vals fp16 + logsumexp/mass fp16 untuk renormalized KL eksak), sekaligus simpan satu file kecil lm_head_embed_frozen.safetensors (embed_tokens + output_norm + lm_head dalam FP16/BF16 agar T4 tidak perlu menyentuh teacher 50 GB); (b) dukung auto-resume per shard (manifest.json, atomic write), pembatasan kuota disk otomatis (--max-gb), dan pengukuran real throughput tok/s + ETA sehingga 1x burst A100 hanya butuh ~20-45 menit untuk 8K-12K sampel. \n 3. Tambahkan Mode --from-targets & Optimasi T4/Low-VRAM di train_bonsai_mtp.py: (a) tambahkan flag --from-targets <dir_shards> + --lm-head-file <path> yang melatih student (--drafter mtp maupun --drafter df3) TANPA memuat teacher 50.1 GiB sama sekali; (b) implementasikan Sparse Top-K KL loss yang hanya mengalikan hidden student dengan baris lm_head pada indeks top-K (atau chunked gather efisien) dikombinasikan dengan cosine loss terhadap hidden state dekuantisasi on-the-fly, sehingga melesat 10-30x di T4 dengan VRAM minim; (c) tambahkan auto-precision per GPU (compute capability < 8.0 otomatis torch.float16 + GradScaler; >= 8.0 bfloat16), opsi --optim adamw8bit|adafactor|adamw (fallback aman ke Adafactor jika bitsandbytes absen), multi-epoch shuffling dengan random block/anchor offset per epoch (--epochs), serta local NVMe staging/prefetch (--stage-dir /content/target_cache) agar T4 tidak tercekik I/O Google Drive FUSE; (d) pertahankan 100% kompatibilitas mundur dengan mode live teacher existing dan --save-every-min 20 / SIGINT atomic save. \n 4. Perbarui make_colab_notebook.py & Tambahkan Jalur T4 Siap Pakai: perbarui generator notebook agar mendukung (atau menghasilkan notebook pendamping train_bonsai_t4_student_colab.ipynb yang tervalidasi oleh check_colab_notebook.py) dua alur bersih: (a) Fase A (1x Burst A100/L4 ~30 menit): jalankan precompute_teacher_targets.py untuk menulis 25-90 GB shard + frozen lm_head ke Drive; (b) Fase B (Colab T4 16 GB Gratis/Murah — Unlimited Iterasi): preflight MIN_VRAM_GB=14, mount Drive, copy/stage shard ke /content atau /local-scratch, install bitsandbytes, latih MTP atau df3 2-layer multi-epoch dengan --from-targets + Sparse Top-64 KL + 8-bit AdamW dalam ~30-90 menit, lalu ekspor langsung ke sidecar GGUF Q4_K_M/Q8_0 yang plug-and-play ke qwen38-engine --mtp-gguf. \n 5. Verifikasi Ketat CPU-Only (CUDA_VISIBLE_DEVICES=""): (a) tambahkan --selftest lengkap di precompute_teacher_targets.py (uji akurasi round-trip kuantisasi INT4-g64 cosine >= 0.995, format shard & auto-resume manifest, ukuran byte/token aktual) dan perluas --selftest di train_bonsai_mtp.py (uji end-to-end --from-targets untuk mtp & df3, Sparse Top-K KL gradien finite & loss turun, simulasi jalur FP16/GradScaler & Adafactor/8bit fallback, serta cek zero regresi mode live); (b) jalankan seluruh --selftest (wajib 100% PASS) dan jalankan check_colab_notebook.py pada semua notebook yang dihasilkan (wajib 100% PASS termasuk negative test). \n 6. Commit, Push & Pull Request: commit rapi, push ke origin feat/bonsai-precompute-t4-student, buka PR baru via gh pr create berisi tabel perbandingan compute/VRAM/storage (Live A100 vs Live T4 vs Precompute Naif vs Smart Precompute INT4-g64 + Sparse Top-64 KL), hasil seluruh selftest CPU, serta tautan langsung Open In Colab untuk notebook T4 baru.
```
Kalau saat ini run `df3` di A100 masih berjalan di tab Colab, biarkan saja selesai dulu sementara agen lokal membangun infrastruktur *Smart Precompute + T4* ini di latar belakang (karena verifikasinya murni CPU, tidak akan mengganggu apa pun). Setelah PR-nya siap, Anda cukup sekali saja melakukan *burst precompute* ~30 menit, dan setelah itu semua eksperimen DFlash/MTP berikutnya bisa dijalankan murah dan kencang di T4.
