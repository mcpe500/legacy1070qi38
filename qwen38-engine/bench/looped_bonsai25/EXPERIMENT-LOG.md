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

## E-L3. Real looped path, step 1: baseline, adapters, MLX CPU oracle, host loader, FP32 CUDA ops (Tier A)

Goal: replace the E-L1 proxy with the real Looped-Qwen3.8 path (entry, mixer, LoRA, LoopCD, per-pass caches) on Bonsai 2.5, and
prove every piece against the real reference classes before wiring it into `GpuLayers` (next steps). Branch `looped-bonsai25-engine`,
worktree `.worktrees/looped-engine`.

**Baseline (untouched tree).** `cmake -S . -B build_base -G Ninja && ninja -C build_base -j4`, then
`bench/looped_bonsai25/ids_run.sh build_base/qwen38-engine results/base_ids_{mtp,nomtp}.txt [--mtp-steps 0]`
(`/tmp/lru_prompt.txt`, ctx 4096, `--gpu-layers auto --temp 0 --seed 42 -n 128`). Result: 128 ids each, MTP on and off identical
(`cmp` equal). Existing executables on the base (`results/base_tests.txt`): foundation_test, stop_filter_test, dfly2_select_test,
dn_rollback_test, verify_t17_test, ptq1_lpg_test, gemv_f32_parity, head_topk_test, iso3_gpu_test, ternary_f16_test all PASS
(rc 0); ternary_real_test and gpu_layers_parity need model/reference arguments (rc 2 without them, not run here).

**Adapters.** `scripts/get_models.sh looped` (new set, revision 121768407da1c98dc883dc5b2390cfaa06d234a3, ~1.5 MB/s, 3 min each):
`v3.1/ckpt_200.safetensors` sha256 f2f8e31f... OK, `ckpt_final.safetensors` 0983e9d8... OK, both jsons match the revision's
SHA256SUMS (01e3d097...68d61fb and 6087606f...). The README table prints the v3.1 json hash as `...06801fb`, which is a typo: the
SHA256SUMS file and the downloaded bytes agree on `...068d61fb`. v3.1 json: version 2, `T_max` 4, step 200. v3 json: no `T_max`, step 250.
Both files have 682 FP32 tensors; the data block starts at 8 + 75350 bytes, which is NOT 4-byte aligned, so the loader copies it into
an aligned buffer instead of using the mmap directly.

**MLX CPU oracle.** `PYTHONPATH=$HOME/kiro-tmp/mlxsite:$HOME/kiro-tmp/looped_ref python3 -c "import looped_qwen38"` prints `import ok`
(mlx + mlx-cpu 0.32.5 wheels with `pip install --target ... --no-deps`; the plain `mlx` wheel alone lacks `libmlx.so`). Decision 1 holds:
a full-model reference is neither feasible (BF16 54 GB, 15 GB RAM) nor comparable (Bonsai is ternary), so the real classes run at full
dimensions on the real tensors, op by op. `tests/looped_oracle.py --selfcheck`: the pass-composition driver (p_idx = p-1,
rem_idx = T-1-p, t_max clamp, core LoRA off in pass 0, coda LoRA only when T > 1, LoopCD before the coda) equals the real
`LoopedQwen38.forward(cache=None)` on a synthetic base (hidden 64, 12 stub layers, core 4..8, random non-zero gates) for T = 1..5,
t_max none/3 and omega 0/0.25 prev/0.15 first: 30 comparisons, worst |d| 0, and T=3 differs from T=1 by 3.93 (so the check is not inert).
Mutation check: changing the driver to `p_idx = p` makes it fail at once (|d| 4.2).

**Host loader** (`src/cuda/loop_adapter.{hpp,cpp}`). Refuses anything but the exact published layout: json version 2, core 24..40,
`gated_workspace`, ranks 16/128, alpha 32, `routing_and_out`, coda 12 layers, `max_passes` 8 (7 slots), 682 tensors with the exact
names/shapes/F32, data tiling the file with no gap/overlap/trailing bytes, all values finite. `max_trained_slot` = min(6, T_max-2) when
T_max >= 2 else 6 (v3.1: 2, v3: 6). Head-order permutation (decision 6) at load: `in_proj_qkv.lora_b` v rows, `in_proj_a/b.lora_b`
rows, `out_proj.lora_a` columns, mapping engine head e -> adapter head 3*(e%16)+e/16; `HeadMap::Identity` keeps the raw layout for the
mapping experiment. `tests/loop_adapter_test`: 1360 checks PASS: presence/dims of all 28 x 6 LoRAs, 3421 values compared bit-exactly with a
fixture written by numpy (`tests/fixtures/loop_adapter_fixture.txt`, generated by `looped_oracle.py --make-fixture`), derived vs identity
rows, and 15 corrupted inputs refused (truncated, trailing bytes, missing json, NaN, F16 dtype, wrong shape, renamed tensor, absurd header
length, core_start 20, lora_rank 8, anchor_reset, out_only, version 1, malformed json, missing file); T_max 3/8 give slot 1/6.

**CUDA ops** (`src/cuda/loop_ops.{cuh,cu}`, FP32 only). Skinny GEMM with a fixed reduction order independent of T (so a token is
bit-identical alone or in a batch: checked for gemm, entry, mixer and LoRA at T = 1/3/17), entry (prep kernel + rank-128 GEMM + fused
gate epilogue), mixer (production RMSNorm + GEMM + fused epilogue), LoRA A split over K (partials summed in fixed order) + B/gate/add, and
LoopCD (row in shared memory, out may alias m). `tests/cuda/loop_ops_test`: 450 checks PASS (op_loop_gemm vs FP64 for 9 shapes x 5 T,
batch invariance, argument validation, aliasing). It dumps 208 cases per adapter (every projection of layers 24, 27, 38, 39, 40, 43, 51,
pass/remaining combinations for T_loop 2..6 so the v3.1 slot clamp is exercised, T = 1/3/17, residual-stream-like inputs with 40x outlier
channels). `looped_oracle.py --tier A`: 416 cases PASS against `WorkspaceEntry`, `CrossPassMixer`, `LoRALinear(fp32_eval=True)`
and `_apply_loop_cd`; worst relative max|d|/max|ref|: entry 6.4e-8, mixer 4.2e-8, lora 1.2e-7, cd 2.7e-6 (plan tolerance 2e-5, cos >= 0.999999).
Sensitivity: replacing the head permutation by the identity in the oracle fails 89 cases, dropping the t_max clamp fails 41.
`scripts/sass_gate.sh`: PASS (loop_ops: no half arithmetic). Default path: `build/qwen38-engine` ids == `build_base` ids (128/128, MTP on and off),
same existing executables pass.

Decisions 1-9 of the plan are unchanged by this step; decision 4 (adapter in VRAM as FP32, 251 MB per file, 240 MiB) and 7 (per-pass
LayerD copies) are exercised in the next steps. Evidence: `results/base_ids_*.txt`, `results/base_tests.txt`, test outputs above.


## E-L4. Real looped path, step 2: engine integration (GpuLayers, planner, CLI) and Tier B glue verification

**Hypothesis.** Wiring the Tier A ops into the layer stack as one routine (`run_stack`) is correct when (a) one active pass executes the
production kernel sequence unchanged, (b) every adapter op, fed with the tensors the engine itself produced on a real forward, equals the
real MLX classes, and (c) the pass composition (entry, mixer, LoRA context p/T, LoopCD, coda LoRA) matches the reference driver that
E-L3 already validated against `LoopedQwen38.forward`.

**What was built.** `GpuConfig{loop_passes, loop, loop_cd_omega, loop_cd_ref_first}`; `Impl::plan_loop` (count and real pass): the F32
adapter goes into the arena (240 MiB for either checkpoint), `(passes-1) x 16` `LayerD` copies share the weights of `L[24+i]` and own
kcache/vcache (attention layers) or conv/ssm state plus the rollback buffers (DeltaNet layers), plus anchor / m_prev (/ first pass output
when LoopCD ref=first and passes > 2) and one scratch buffer for the ops. Hooks: `lora_add` after the gemv of qkv, alpha, beta (before
`op_dn_prep` and the `sv_*` saves, so rollback replays the LoRA-modified inputs), wq/wk/wv/wo, ffn_up, ffn_down and ssm_out; `attn_gate`
and `ffn_gate` carry no LoRA. `run_stack` replaces `run_layers`, the uncaptured loop of `forward` and `QWEN_LOOP_PROXY` (removed, nothing
else read it): layers 0..23, anchor copy, layers 24..39 (pass 0, LoRA off), m_prev copy, then per pass p = 1..T-1 entry, per core layer
`flush_resid` + mixer + layer on the pass copy with the (p, layer) LoRA context, `m_prev = x` (not on the last pass, which keeps pass T-2
as the LoopCD reference), LoopCD, coda 40..63 with coda LoRA on 40..51. The CUDA graph key stays (T, snapshots); `set_loop_passes` drops
the graphs. reset/clear_kv/rollback/state_bytes/save_state/load_state cover the active pass copies (appended after the production
sections). Engine: `--loop-passes N` (1..4), `--loop-adapter v3.1|v3|PATH`, `--loop-cd-omega W`, `--loop-cd-ref prev|first`, plus
`--loop-active K` (allocate for N, run K; T=1 identity check and benchmarks). Looped mode refuses anything but `--gpu-layers 64|auto`,
forces the GPU head, and reuses the existing head/ctx search for the refusal and for `--fit-ctx-for-gpu-head 1`. The state identity hash
mixes (active passes, adapter fingerprint) only when passes > 1.

**Default path bit-identical.** `bench/looped_bonsai25/ids_run.sh build/qwen38-engine ...` after the change: 128/128 ids equal
`results/base_ids_mtp.txt` and `base_ids_nomtp.txt` (cmp).

**Tier B** (`tests/cuda/loop_glue_dump.cpp` + `tests/looped_oracle.py --tier B`, evidence `results/tierB.txt`). The tap
(`GpuLayers::set_loop_tap`) copies to the host, for a real 3-token forward of the real PTQ1_0 model, every tensor entering and leaving an
adapter op: anchor, m_prev, entry output, per core layer mixer input/output, per LoRA the input x, the base output y0 and the output y1,
each pass output, LoopCD in/ref/out, coda input. Runs: v3.1 and v3, active passes 2 and 3, LoopCD omega 0.15 with ref=first (passes 2, 3)
and ref=prev (pass 3). The oracle recomputes each op from the dumped inputs with the real `WorkspaceEntry`, `CrossPassMixer`,
`LoRALinear(fp32_eval)` and `_apply_loop_cd` (engine-order tensors converted to HF order), and also checks the glue chain bit for bit
(anchor constant, entry_out == mixer input of layer 24, m_prev(p+1) == pass_out(p), cd_in, cd_ref, coda_in) and that exactly the expected
event set exists (no missing or extra LoRA, 28 layers x 6 projections). Result: **1610 checks, 0 failed**; worst relative max|d|/max|ref|:
entry 2.9e-8, mixer 2.9e-8, LoRA 1.2e-7, LoopCD 1.0e-6 (tolerance 1e-4); largest LoRA delta seen 0.59 (not vacuous). Sensitivity: an identity
head map in the oracle fails 132 of 307 checks of one dump.

**A bug the test found.** First Tier B run: `cd_ref: not bit-identical` for LoopCD ref=first at 2 passes. The engine used the "first pass"
buffer whenever it was allocated, but it is only filled when more than 2 passes are active (at 2 passes pass 0 is the previous pass).
Fix: `ref = (lp_first && np > 2) ? lp_first : lp_prev`. Second find: the dump binary of the first run predated the `pass_out` tap, so
the completeness check reported it; rebuilt and rerun.

## E-L5. Tier C behavioural invariants on the real model

Script `tests/looped_invariants.sh` (summary `results/inv_summary.txt`, 0 failed), test executable `tests/cuda/loop_invariants_test.cpp`.

* **T=1 identity.** Ids of the 128-token LRU run equal the base ids for `--loop-passes 1`, for `--loop-passes 3 --loop-active 1` (pass
  copies allocated but idle) with default flags and with `--mtp-steps 0`, and for the loop engine with the Bonsai MTP head (2 drafts).
* **Cached decode vs prefill: a hypothesis that failed first.** I expected 1e-3 relative logit agreement between a prefill of 48 tokens
  and prefill 40 + 8 single decode steps. The *production* engine (passes 1) already shows 3.9e-2 (argmax identical): the engine has three
  kernel families by batch size (1..5 decode kernel, 8, 16+ prefill kernels), chunks 1 and 3 agree bit for bit, chunks 16 and 24 agree
  bit for bit with the 48-token prefill, chunk 8 differs from both by about 4e-2. This is existing behaviour of the base engine and not
  part of this feature (not investigated further here). The invariant was therefore restated per family: chunks 1/3 equal each other, chunks
  16/24 equal the one-shot prefill (1e-3), verification batches of 2 and 5 rows equal the same tokens one at a time (bit-identical, graph
  keys T=2 and T=5), and cached-vs-prefill (and chunk 8) at passes 2/3 must stay within twice the passes-1 difference with every argmax
  unchanged. A shared or stale per-pass cache would be O(1) off. Results (v3.1 and v3): passes 2: 1.8e-2, passes 3: 2.2e-2 against
  the 3.9e-2 of the base; 24 checks each, 0 failed (`results/inv_cached_*.txt`).
* **Rollback.** DeltaNet snapshot + a 5-row verification batch + `rollback(keep)` followed by two decode steps equals a run that only saw
  `keep` rows: bit-identical logits for keep 1 and 3, passes 1..3, both adapters (`results/inv_rollback_*.txt`). Mutation check: skipping
  the pass-copy rollback makes passes 2 fail (rel diff 1.4e-1, one argmax flip), so the test is not vacuous.
* **MTP lossless** (Bonsai head `b25_head_blk64.gguf`, 2 drafts, adaptive off): ids equal the no-MTP ids at T=2 and T=3; acceptance 79 of 98
  drafts at T=2 and 79 of 96 at T=3 (the head was calibrated for the T=1 model; no retraining). `heap_allocs_in_decode_forward` = 0 at
  both (alloc guard).
* **State.** `--state-test` round trip at T=2 (tokens identical, first logits row bit-identical, prefix fully reused); a base state is
  refused by a looped engine, a looped state by the base engine, a T=2 state by a T=3 engine; a T=2 state loads into a T=2 engine. State
  size at 91 tokens: 188 MiB.
* **Server** at `--loop-passes 2`: chat completion, multi-turn with prefix reuse (30 of 55 tokens reused, answer equals the
  `cache_prompt=false` full prefill), `POST /v1/state/save`, restart with `--state-load` and the same answer.
* **Planner.** `--loop-passes 2 --ctx 110000` exits non-zero with "largest context that fits: 86016"; `--fit-ctx-for-gpu-head 1` lowers
  110000 to 86016 and runs; `--gpu-layers 40`, a missing adapter file and `--loop-passes 9` are refused.

## E-L6. Mapping experiment (plan decision 6): derived head order vs identity

Hypothesis: the value-head permutation derived from the GGUF conversion (v = nk + 16 rep -> HF 3 (v % 16) + v / 16) is the right one, so a
2047-token negative log likelihood with it must not be worse than with the adapter's raw head order. Command: `build/loop_invariants_test
MODEL v3.1 nll 3 README.md 2048 {0,1}` (identity = test-only `EngineConfig::loop_map_identity`, no CLI flag), first 2048 tokens of
`README.md`, 8-token batches, FP64 log-sum-exp. Numbers from `results/nll_v3.1_id{0,1}.txt` (nats/token): passes 1: 1.97775 (both, as it
must be); passes 2: derived 1.98150, identity 1.98605; passes 3: derived 1.98310, identity 1.98703. The derived mapping is better at both
pass counts (by 0.0045 and 0.0039 nats), so decision 6 stands. Looping slightly raises plain-text NLL (+0.004 at T=2, +0.005 at T=3); the
adapter targets reasoning, not language modelling, and E-L7 measures quality where it matters.

## E-L7. Regression of the existing paths after the integration (FEAT-002 gate)

`scripts/sass_gate.sh`: PASS (loop_ops, gpu_layers: no packed-half arithmetic; the linked engine has 10309 IDP.4A and 0 half ops).
Existing executables (`results/final_tests.txt`): foundation_test, stop_filter_test (36), dfly2_select_test, dn_rollback_test (9),
verify_t17_test (32), ptq1_lpg_test (57), gemv_f32_parity, head_topk_test, iso3_gpu_test, ternary_f16_test, loop_adapter_test (1360),
loop_ops_test (450): all rc 0, same lines as the baseline `results/base_tests.txt`. Default path ids == `build_base` ids, MTP on and off
(cmp, 128/128). `tests/server_test.py` on the default path (Qwen3.8 Q4_K_M, `results/server_test_default.txt`): 65 of 69 pass. The four
failures are not caused by this change: three are the known `mt_dot` sampling-with-MTP checks documented in `docs/AFK_STATUS.md` (66/69
there, "same seed -> same sampled text with and without MTP", "penalties: output identical with mtp_steps 2", the adaptive variant), and
`pld_max out of range -> 400` is a stale test (it sends `pld_max=9`, the server accepts 1..16 since the T=17 extension; `server.cpp`
is not touched by this branch).

## E-L8. Measured speed and VRAM of the real looped path (FEAT-003)

Hypothesis (E-L1): the adapter costs about 3 to 4 % on top of the proxy, so about 21.6 tok/s at T=2 and 18.2 at T=3 for ctx 4096.
Command: `bench/looped_bonsai25/run_loop.sh speed` (ctx 4096: real ChatML LRU prompt, 37 prompt tokens, 128 generated; ctx 32768:
`--depth-bench 32768 -n 32`, decode at the end of the context), `run_loop.sh prefill` (`p4k_chat.txt`, 3936 prompt tokens, ctx 4096)
and `run_loop.sh prefill32k` (first 80000 bytes of `bench/repro/prompt102k_prefix.txt`, 27896 prompt tokens, ctx 32768). T=1 is
`--loop-passes 1` (production path), T=2/3 `--loop-passes T --loop-adapter v3.1`, `--gpu-layers auto --temp 0 --seed 42`, no MTP,
`taskset -c 0-3`, one GPU job at a time. Decode and prefill tok/s are the engine's own `decode_tok_s` / `prefill_tok_s`; peak VRAM is
the maximum of the 0.25 s `nvidia-smi` sampler (`results/loop_*.{json,txt,vram,cmd}`).

| ctx | T | decode tok/s | vs T=1 | E-L1 proxy | prefill tok/s (prompt) | peak VRAM MiB | KV MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 1 | 27.99 | 1.00 | 26.77 | 110.84 (3936 tok) | 6037 | 50.0 |
| 4096 | 2 | 21.18 | 0.76 | 22.24 | 88.89 | 6373 | 62.5 |
| 4096 | 3 | 17.31 | 0.62 | 18.92 | 73.21 | 6427 | 75.0 |
| 32768 | 1 | 22.41 | 1.00 | 21.76 | 87.19 (27896 tok) | 6395 | 400.0 |
| 32768 | 2 | 17.06 | 0.76 | 17.79 | 68.62 | 6817 | 500.0 |
| 32768 | 3 | 13.97 | 0.62 | 14.97 | 56.60 | 6959 | 600.0 |

Decode at the end of the 27896-token prefill (16 tokens, same runs): 24.05 / 18.37 / 15.03 tok/s for T=1/2/3. Prefill time of that
prompt: 319.96 s / 406.54 s / 492.88 s. `heap_allocs_in_decode_forward` = 0 in every run.

Result against the prediction: T=2 21.18 vs 21.6 predicted (−2 %), T=3 17.31 vs 18.2 (−5 %); relative to the proxy the adapter costs
4.8 % at T=2 and 8.5 % at T=3 (the prediction said 3 to 4 %; the coda LoRA and the per-layer mixer launches are a little dearer than the
bandwidth estimate). Peak VRAM at 32768 T=3 is 6959 MiB, 414 MiB below the 7373 MiB cap, so decision 4 (adapter in VRAM) stands.
Prefill loses 20 % at T=2 and 34 % at T=3 (prefill runs the core 16 of 64 layers once more per pass, plus the adapter). Max context per
T is the planner's (E-L5): T=2 refuses 110000 and fits 86016.

## E-L9. MTP with the looped trunk: acceptance and losslessness (FEAT-003)

Command: `run_loop.sh mtp`: for T=1 and T=2, the three ChatML prompts of `bench/results/bonsai25_vs_2/prompts` (ctx 4096, 256 tokens,
temp 0, seed 42), once with `--mtp-steps 0` (no head) and once with `--mtp-gguf ~/kiro-tmp/bonsai25/b25_head_blk64.gguf --mtp-steps 2
--mtp-adaptive 0` (`results/loop_mtp_T*_*_{base,mtp}.*`).

| T | prompt | no MTP tok/s | MTP tok/s | accepted / drafted | ids vs no-MTP run |
|---:|---|---:|---:|---:|---|
| 1 | p512 (50 tok) | 27.26 | 48.91 | 33/34 (97.1 %) | equal |
| 1 | coding | 27.80 | 47.74 | 167/180 (92.8 %) | equal |
| 1 | Indonesian | 27.86 | 40.30 | 149/212 (70.3 %) | equal |
| 2 | p512 (50 tok) | 20.63 | 39.56 | 34/34 (100 %) | equal |
| 2 | coding | 21.03 | 38.04 | 166/182 (91.2 %) | **differs from token 48** |
| 2 | Indonesian | 20.75 | 30.58 | 144/222 (64.9 %) | equal |

The head trained on the T=1 trunk keeps almost all of its acceptance at T=2 (92.8 → 91.2 % coding, 70.3 → 64.9 % Indonesian), and MTP
gives +81 to +92 % at T=2 on p512 and coding (T=2 + MTP 38 to 40 tok/s is faster than T=1 without MTP). Peak VRAM with the head:
6499 MiB at T=1, 6885 MiB at T=2.

**The coding row at T=2 is not equal; investigation.** Hypothesis A: a looped-path bug in the verification/rollback path. Commands
and results (all `build/loop_invariants_test`, v3.1, Bonsai head; plus CLI reruns with `/tmp` outputs):
1. Verification batches of 2, 3, 4, 5 rows vs the same tokens one at a time (`cached` mode extended with 3 and 4 rows): worst rel logit
   difference 0 at passes 1 and 2.
2. `rollback` mode extended: batches 5/3/2 with keep 1..3, the rejected rows now carry *other* tokens than those fed after the rollback
   (before, they were the same tokens, which could hide stale state), verification-row logits (snapshots on, logits + h rows as the
   generator requests them) compared too, and the MTP head's `mtp_prefill` / `mtp_forward` calls interleaved: 12 checks, all 0 difference.
3. New `replay` mode: the generator's verification loop (2/3-row batches, 0/1/2 right drafts in rotation, rollback, multi-row MTP
   catch-up) against greedy single-step decode over 248 tokens of the coding prompt: worst rel logit difference 0, 136 cycles, T=1 and 2.
4. New `gen` mode: the real `Generator` with `--mtp-steps 0`, 2 drafts and adaptive drafting inside one engine, 256 tokens, ctx 4096,
   passes 1/2/3, the three prompts (`results/inv_gen_{p512,coding,id}_chat.txt`): **ids identical in all 27 runs** (9 checks PASS).
5. The CLI greedy ids of the coding prompt at T=2 depend on the engine plan without any MTP: `--ctx 4096` (t_max 512) gives the base
   ids, `--ctx 512 --tmax 64` gives the MTP run's ids (first difference at token 48 in both comparisons), CUDA graphs on or off do not
   matter. Cause in the code: the prefill attention slice count is `min(want, kPrefillPartRows() / T)` with `kPrefillPartRows() =
   op_attention_verify_t() * kVerifySlices` (`src/cuda/ops.cu`), and the decode slice count follows `ctx_max`; the no-MTP engine plans
   `verify_t` 5, the MTP engine 17, so the two engines sum the prefill attention in a different order. This is production behaviour of
   the base engine (it applies at T=1 as well; there no prompt hit a near tie).
Decision: hypothesis A rejected; no engine change. MTP is lossless inside one engine plan at T=1, 2 and 3 (point 4, now part of
`tests/looped_invariants.sh`); the CLI no-MTP vs MTP comparison crosses two plans and can flip a near tie, at T=2 once in 3 x 256 tokens.

## E-L10. Quality and efficiency, T=1/2/3 (+ LoopCD), AIME-2024 problems 1..18

Set chosen on reading the card's script (plan decision 9): `scripts/eval_hard18_and_bonsai.py` of github `jasontitus/loopedqwen`
(fetched to `~/kiro-tmp/looped_ref/`) only holds indices into four local data files (LiveCodeBench v6 `test6.jsonl` [23, 25, 33, 35, 38,
39], HumanEval+ parquet [76, 95, 97, 101, 113, 132], GPQA Diamond [1, 31, 64, 119], AIME 2025 [15, 20]) and imports the prompt builders
and graders from `scripts/eval_public_coding.py` / `eval_public_mlx_serve.py` (LCB and HumanEval+ need a code sandbox). The 18 problems
and graders are therefore not in the file, so the fallback applies: AIME 2024, first 18 rows of `HuggingFaceH4/aime_2024` (ids 60..77),
integer answers graded by the last `\boxed{}` (in the answer, else anywhere in the reply). The problem texts are downloaded by the script,
not committed.

Command: `bench/looped_bonsai25/run_quality.py NAME PASSES [--omega W]`: one `--server` process per configuration (`--ctx 8192`, T fixed per
process, Bonsai MTP head with adaptive drafting, which is lossless inside one engine, E-L9), the 18 problems in order, chat request with
thinking on and `reasoning_effort` low, temp 0, seed 42, `max_tokens` 4096, `cache_prompt` false. A first try with the default effort
(xhigh) hit the 4096 cap on 3 of the first 4 problems at T=1 and was stopped. Numbers from `results/quality_q_*.json`:

| Config | correct / 18 | hit 4096 cap | mean tokens | tokens per correct | mean wall s / problem | total wall s | mean decode tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| T=1 (production) | **9** | 12 | 3380.8 | 6761.7 | 93.6 | 1685.3 | 37.30 |
| T=2, v3.1 | 7 | 12 | 3435.2 | 8833.4 | 115.3 | 2075.7 | 30.85 |
| T=3, v3.1 | 5 | 13 | 3444.4 | 12400.0 | 136.0 | 2447.8 | 26.38 |
| T=2, v3.1, LoopCD omega 0.25 (prev) | 6 | 12 | 3442.8 | 10328.3 | 114.9 | 2068.8 | 31.20 |
| T=3, v3.1, LoopCD omega 0.15 (prev) | 7 | 12 | 3403.1 | 8750.9 | 134.3 | 2418.1 | 26.43 |

Per problem: 60, 67, 69, 72, 75 are solved by every configuration, 61..66, 70, 73, 74 by none. The differences are 68 (T=3 and T=2+CD
miss it), 71 (T=3 misses it), 76 and 77 (only T=1 gets them: at T=1 both replies hit the cap but already contain the right `\boxed{}`).
Decision: on this set and budget looping does not help Bonsai 2.5. T=2 is −2 (outside the ±1 noise band of 18 items, but only two
problems), T=3 −4, the LoopCD rows −3 and −2; every looped row also needs 23 to 45 % more wall time per problem. This matches the
card's own Bonsai result (+1/18 at T=2 + LoopCD, inside noise) and the higher NLL of E-L6: the adapter was trained on the BF16
Qwen3.8 trunk, and Bonsai's ternary trunk does not reproduce those hidden states. 12 of 18 replies hit the cap in every configuration,
so the set measures "solved within 4096 thinking tokens"; a larger budget (about 3x the wall time) would be needed to separate the
configurations on the hard items. The production default stays `--loop-passes 1`.

## E-L11. Remaining limitations of the looped path

- T is fixed per process: `--loop-passes N` plans the pass copies at construction; the server has no per-request T (all requests of
  a `--server` run use the same T; `--loop-active K` and `Engine::set_loop_passes` change it only between sessions and clear the state).
- Needs all 64 layers and the LM head on the GPU (refused otherwise, no silent CPU offload), so it is a Bonsai 2.5 path; the Qwen3.8
  Q4_K_M hybrid CPU/GPU path cannot loop.
- Max context per T comes from the planner (VRAM cap 7373 MiB): T=2 fits 86016 and refuses 110000 (E-L5); 102K needs T=1.
- The adapter is BF16-trained on the Qwen3.8 trunk and applied zero-shot to the ternary Bonsai 2.5 trunk: speed is as predicted, but
  NLL is slightly worse (E-L6) and AIME accuracy does not improve (E-L10). No adapter fine-tuning on Bonsai was attempted.
- The MTP head is Bonsai's own T=1 head (not retrained for the looped trunk); acceptance drops a little at T=2 (E-L9).
- Bit equality between two engine plans (for example with and without an MTP head, or another `--ctx` / `--tmax`) is not guaranteed
  by the base engine (attention slice counts follow `verify_t` and `ctx_max`, E-L9); equality holds inside one plan.

## E-L12. Final regression (FEAT-003 gate)

- Clean build: `rm -rf build && cmake -S . -B build -G Ninja && ninja -C build -j4`: rc 0 (one pre-existing unused-function warning
  in `generator.cpp`).
- `scripts/sass_gate.sh`: PASS (linked engine: IDP.4A x10309, half arithmetic x0).
- Existing and loop executables (`results/feat3_tests.txt`): 12 of 12 rc 0, output lines identical to `results/final_tests.txt` (FEAT-002).
- Default path ids == `build_base` ids, 128/128, MTP on and `--mtp-steps 0` (`ids_run.sh` + `cmp`).
- `tests/looped_invariants.sh quick` (`results/inv_summary.txt`): 30 PASS, 0 failed (the 27 of E-L5 plus replay and the two
  same-engine Generator checks of E-L9; rollback now 18 checks per adapter).
- `tests/server_test.py` (default path, `results/server_test_feat3.txt`): 65 of 69, the same PASS/FAIL set as
  `results/server_test_default.txt` (the 4 pre-existing failures listed in E-L7).
- `bench/repro/repro_102k.sh` (default configuration, N=256, `WORK=~/qwen38-repro-feat3`, `results/repro_102k_feat3.md`): prefill of
  the 101957-token prefix 1832.72 s (55.63 tok/s); decode fp32_ref 15.860, default 16.419, int8 18.200 tok/s; all three identical
  256/256 to `expected_ids_102k.json`.

## E-L13. Cross-FEAT integration verification (FEAT-001/002/003 together)

Goal: run every gate of the three features on one tree and fix what falls between them. Evidence: `results/integ_tests.txt`,
`results/inv_full_run1.txt` (full Tier C before the fixes), `results/inv_summary.txt` (quick Tier C after the fixes),
`results/server_test_integ*.txt`.

Before the fixes (commit eb8c35b):
- Clean build (`ninja -t clean && ninja -C build -j4`): rc 0, 112 steps. Warnings are the pre-existing unused `entropy()` in
  `generator.cpp` and two unused constants in `attn_i8_qres.cu` / `dn_rollback_test.cu`.
- `scripts/sass_gate.sh`: PASS (linked engine IDP.4A x10309, half arithmetic x0).
- Executables of `tests/README.md` (rc 0, same lines as `results/feat3_tests.txt`): foundation_test, stop_filter_test (36),
  dfly2_select_test, dn_rollback_test (9), verify_t17_test (32), ptq1_lpg_test (57), gemv_f32_parity, head_topk_test, iso3_gpu_test,
  ternary_f16_test, loop_adapter_test (1360), loop_ops_test (450), mt_dot_test, ternary_test. layer01_parity and ssm_a_scan need a
  model and reference arguments (rc 2 without them), as for ternary_real_test and gpu_layers_parity in E-L7.
- `looped_oracle.py --selfcheck`: 30 comparisons, max|d| 0. `--tier A`: 416 cases PASS. `loop_glue_dump` (v3.1 and v3, ref first at
  passes 2 and 3, ref prev at 3, omega 0.15) + `--tier B`: 1610 checks, 0 failed (worst cd 1.02e-06, worst lora 1.18e-07).
- Default path ids == `build_base` ids, 128/128, with MTP and with `--mtp-steps 0` (`ids_run.sh` + `cmp`), and == the stored
  `results/base_ids_mtp.txt`.
- `tests/webui_test.py`: PASS (0 failed).
- `tests/server_test.py` (default path): 65 of 69, the four failures of E-L7.
- `tests/looped_invariants.sh` (full): 30 PASS, 0 FAIL, NLL lines as in E-L6.

Findings and fixes:
1. **The server `--state-load` check of Tier C did not test what it claimed.** It passed with `reused_tokens=0`. Cause: the server
   writes the `--state-save` file again at shutdown, after the multi-turn requests, so the reloaded state was the last multi-turn
   session, not the LRU prompt; and an identical prompt cannot reuse its own cached tokens anyway (the recurrent state needs a proper
   prefix). Fix (test only): the memo turn ("Remember the code word ORCHID-77") is the last request, `/v1/state/save` writes it, and after
   the restart with `--state-load` the next turn (memo + answer + question) must reuse every saved token and answer with the code word;
   the fresh LRU request must still equal the first answer. Result: reused 28 (prefix) of 55, saved 28, answer `ORCHID-77`: PASS.
   The engine and server behaviour is unchanged.
2. **Loop options were ignored silently at `--loop-passes 1`.** `--loop-active 2`, `--loop-cd-ref last` and a non-finite
   `--loop-cd-omega` were only validated when passes > 1, so a wrong flag at passes 1 ran the production path without a message.
   Fix (`engine.cpp`): `--loop-active` (0..passes), `--loop-cd-ref` (prev|first) and `--loop-cd-omega` (finite) are checked for every
   pass count. The default flags take the same path as before (ids == `build_base`, re-checked after the rebuild). Four refusal
   checks added to `looped_invariants.sh` section 7.
3. **Stale server test.** `pld_max out of range -> 400` sent `pld_max=9`, which the server accepts since the T=17 extension (1..16).
   It now sends 17 and 0 and expects 400 for both. `server_test.py`: 66 of 69; the three remaining failures are the `mt_dot` sampling
   checks of the Qwen3.8 hybrid CPU path (E-L7, `docs/AFK_STATUS.md`): with `QWEN_MT_DOT=0` the same file passes **69 of 69**
   (`results/server_test_integ_mtdot0.txt`). Not part of the looped path; not changed.

After the fixes: rebuild `ninja -C build -j4` rc 0; `scripts/sass_gate.sh` PASS; default ids == `build_base` (MTP on and off, 128/128);
`tests/looped_invariants.sh quick`: 35 PASS, 0 failed (`results/inv_summary.txt`).
