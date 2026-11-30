# Looped Qwen3.8-27B on Bonsai 2.5 (GTX 1070 Ti): can it run here, and how fast?

Branch `exp/looped-bonsai25` (off `main` 9246700). Source under test: `sliderforthewin/Looped-Qwen3.8-27B`, revision
`121768407da1c98dc883dc5b2390cfaa06d234a3` (2026-11-29), MIT; code in github `jasontitus/loopedqwen` (`looped_qwen38.py`).
Rules: one GPU program at a time, `taskset -c 0-3`, numbers only from files in `results/`.

## E-L0. What the release is (2026-11-30)

- A 62.85M-parameter adapter (`ckpt_final.safetensors` v3, `v3.1/ckpt_200.safetensors` v3.1, 240 MB each, 682 F32 tensors) on a
  **frozen** Qwen3.8-27B. Layers 24..39 (16 layers: 12 DeltaNet + 4 full attention, at 27/31/35/39) are the looped core,
  run T = 1..4 times; T=1 is claimed bit-identical to the base model.
- Adapter parts (read from the safetensors header with an HTTP range request): `core_steps.N.mixer` (rank 128, 16 layers,
  21M params), pass-conditioned gates `gamma/dkappa_pass/rem` shaped (7, 5120), rank-16 LoRA on every projection of the 16 core
  layers and of 12 "coda" layers (40..51), and `workspace_entry` (rank 128).
- Reference code (`looped_qwen38.py`, `make_loop_cache`): **every pass has its own cache** for the core layers, so T passes need
  T copies of the 4 core attention KV caches and the 12 core DeltaNet states.
- Also shipped: `model-mtp.safetensors` (849 MB, 15 BF16 tensors), a "calibrated" Qwen3.8 MTP head.
- Runtimes: an `mlx-serve` plugin (macOS arm64 `.dylib`) and a vLLM plugin. vLLM needs compute capability 7.0+ (7.5+ in recent
  versions, per docs.vllm.ai), so it does not run on the GTX 1070 Ti (6.1). The 1.76-bit Bonsai 2.5 support exists only in the
  macOS dylib. **Nothing in the release runs on this machine as is.**
- Card inconsistencies found: `ckpt_final.json` says `num_passes 4`, `step 250`, `stage v3_stage2_rlvr`; the SHA256 of
  `liblooped_qwen38.dylib` and `v3.1/ckpt_200.json` in `SHA256SUMS` differ from the table in the README. The checksum we used for
  `model-mtp.safetensors` matches both and the download verified (`sha256sum -c`: OK).
- The card's own Bonsai 1.76-bit numbers (M2 Max): T=1 20.36 tok/s, T=2 11.82 (−42 %), T=3+LoopCD 11.21; Hard-18 score 8/18 at
  T=1, 9/18 at T=2+LoopCD, 8/18 at T=3+LoopCD.

Feasibility on our side: qwen38-engine already runs Bonsai 2.5 27B, which has the same 64-layer Qwen3.8 shape the adapter was
trained on. A looped path needs: (1) a second/third pass over layers 24..39 with their own KV slots and DeltaNet states,
(2) the mixer/entry/LoRA math in FP32 on the GPU (rank 16/128 GEMV, small), (3) loading the adapter safetensors.

## E-L1. Speed proxy: layers 24..39 run T times (no adapter, shared caches)

Hypothesis: decode cost scales with layers executed: 64 → 80 → 96 → 112 layer passes for T = 1..4, i.e. 0.80×, 0.67×, 0.57×.
Action: `QWEN_LOOP_PROXY=24:40:T` in `src/cuda/gpu_layers.cu` (`run_layers` and the uncaptured loop) repeats the core layers,
reusing the same KV slot and DeltaNet state (tokens are not valid for T > 1). Build `build_loop` (Ninja `-j4`), SASS gate PASS.
Regression check: without the variable, `build_loop` and `build` give identical ids (128/128, `/tmp/lru_prompt.txt`, ctx 4096),
28.00 vs 28.01 tok/s. `bench/looped_bonsai25/run_proxy.sh`; ctx 4096 = real ChatML prompt (128 tokens), 32768/102400 =
`--depth-bench` (32 steps at the end of the context).

| ctx | T=1 tok/s | T=2 | T=3 | T=4 | peak VRAM MiB (T=1 → T=4) |
|---:|---:|---:|---:|---:|---|
| 4096 | 26.77 | 22.24 (0.83×) | 18.92 (0.71×) | 16.52 (0.62×) | 6037 → 6043 |
| 32768 | 21.76 | 17.79 (0.82×) | 14.97 (0.69×) | 13.32 (0.61×) | 6395 → 6401 |
| 102400 | 16.36 | 13.41 (0.82×) | 11.11 (0.68×) | 9.69 (0.59×) | 7261 → 7267 |

The measured ratios are slightly better than the layer count predicts (0.83 vs 0.80 at T=2), because the LM head and the
embedding are paid once. On this GPU T=2 costs −17 %, against −42 % in the card's own M2 Max Bonsai run.

Not in the proxy (estimates):
- Adapter math per extra pass: about 45M F32 params of `core_steps` (180 MB) read once per pass, plus about 64 MB of coda LoRA
  once per token. At about 200 GB/s that is about 0.9 ms per extra pass + 0.3 ms: **about 21.6 tok/s at T=2 and 18.2 at T=3**
  for ctx 4096 (about −3 to −4 % on top of the proxy).
- Memory per extra pass: KV of 4 attention layers = 4/16 of `gpu_kv_mib` (50 / 400 / 1250 MiB at 4K / 32K / 102K, so +12.5 /
  +100 / +312 MiB) + 12 DeltaNet states (48 heads × 128 × 128 × 4 B ≈ 3 MiB each, +37.5 MiB). Adapter in VRAM: +240 MiB.
  Against the 7373 MiB cap: T=2 fits up to about **70K** context, T=3 about **57K**, T=4 about **47K**; 102K does not fit with
  any T > 1 (T=2 at 102K ≈ 7850 MiB).

## E-L2. The calibrated MTP head on Bonsai 2.5 today (T=1, no loop)

Hypothesis: the card's "calibrated BF16 MTP" (3.57 accepted per round on M5 Max) might beat the MTP heads we already have.
Action: download `model-mtp.safetensors` (sha256 OK), convert with `tools/bonsai_mtp_train/inject_mtp_gguf.py --from-checkpoint
... --mtp-only-out` to Q4_K_M (272.9 MiB) and Q8_0 (430.4 MiB). Race with the #69 settings: `run_mtp_race.sh`, ChatML prompts
from `bench/results/bonsai25_vs_2/prompts`, ctx 4096, 256 tokens, temp 0, seed 42, `--mtp-adaptive 0 --mtp-steps 2`,
production `build/qwen38-engine`.

| Head | p512 tok/s (accept) | coding | Indonesian | lossless |
|---|---:|---:|---:|---|
| none | 26.67 [50 tok] | 27.46 | 26.82 | - |
| Looped-Qwen3.8 MTP, Q4_K_M | 38.86 (71.4 %) | 37.43 (64.3 %) | 29.86 (48.5 %) | yes, 3/3 |
| Looped-Qwen3.8 MTP, Q8_0 | 37.63 (71.4 %) | 37.01 (66.4 %) | 30.91 (50.0 %) | yes, 3/3 |
| Bonsai 2.5 own head (from the `-mtp` file) | **49.08 (97.1 %)** | **47.70 (92.8 %)** | **39.86 (70.3 %)** | yes, 3/3 |
| ProCreations r3, Q4_K_M | 42.33 (81.6 %) | 46.52 (88.2 %) | 38.47 (64.9 %) | yes, 3/3 |

Conclusion: the Looped head is lossless but the slowest of the three heads on Bonsai 2.5 (−23 % to −25 % vs Bonsai's own head).
It was calibrated on BF16 Qwen3.8 hidden states, which Bonsai's ternary trunk does not reproduce. Keep Bonsai 2.5's own head.

## Decision points (open, for issue)

1. Implement the looped path in qwen38-engine (per-pass KV/DeltaNet, adapter in FP32)? Expected 21.6 tok/s at T=2 and 18.2 at
   T=3 for ctx 4096, max context about 70K / 57K. Quality on Bonsai is the unknown: the card's own Bonsai Hard-18 gain is
   +1/18 at T=2+LoopCD, inside noise.
2. Quality has to be measured on our side before any default change (PPL/KLD and a task set, T=1 vs T=2/3).
3. MTP with a looped trunk: the draft head sees the post-loop hidden state; acceptance must be re-measured.
