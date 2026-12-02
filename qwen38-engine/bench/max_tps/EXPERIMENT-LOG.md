# max-tps: how fast can Ternary Bonsai 2.5 27B go on the GTX 1070 Ti, including a Rust host?

Branch `exp/max-tps-rust` (base `bd1a69b`, worktree `.worktrees/max-tps`). Base binary for every before/after comparison:
`build_base/` (source = detached worktree `.worktrees/max-tps-base` at `bd1a69b`, build dir inside this worktree, never committed).
Branch binary: `build/`. Harness: `bench/max_tps/run.sh TAG [mode...]`; results in `bench/max_tps/results/`.

Rules (AGENTS.md 3-11): one GPU program at a time (nvidia-smi compute-apps empty, no llama-server), `taskset -c 0-3`,
`--temp 0 --seed 42`, `ninja -j4`, FP32 arithmetic only, SASS gate on every .cu change. Production changes must be
lossless against the `bd1a69b` ids (`bench/max_tps/results/base_ids_*.txt`), otherwise opt-in env switch or rejected.
Numbers are quoted only from result files. Every entry: hypothesis, command, numbers, decision; failures with root cause.

## E-M0. Setup and baseline plan (2026-11-30)

- Hypothesis: the branch at `bd1a69b` equals the reference 4K decode of 28.01 tok/s (looped_bonsai25 EXPERIMENT-LOG, T=1), within 3%.
- Actions: `git worktree add --detach .worktrees/max-tps-base bd1a69b`; `cmake -G Ninja -S <base>/qwen38-engine -B build_base
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_SRC=/home/ivan/llama.cpp -DLLAMA_BUILD=/home/ivan/llama.cpp/build-iso3`, same for `build/`
  from the branch; `ninja -j4` in both.
- Harness: `bench/max_tps/run.sh` (modes noise, depth, prefill, mtp, qres, looped).
- Entries below are appended as the runs happen.

## E-M1. Builds, SASS gate (2026-11-30)

- `ninja -C build_base -j4` (bd1a69b) and `ninja -C build -j4` (branch, still bd1a69b sources): both 112/112, rc=0.
- `scripts/sass_gate.sh` on `build/`: PASS (linked engine IDP.4A x10309, half arithmetic x0). Source: command output.
- Decision: base and branch are identical at this point, so any later difference between `build_base` and `build` comes from FEAT edits.

## E-M2. Noise floor and baseline at 4K (2026-11-30)

- Hypothesis: 4K decode of the LRU ChatML prompt reproduces 28.01 tok/s within +-3%, and run-to-run spread is small.
- Command: `bench/max_tps/run.sh base noise` (3 runs, `--ctx 4096 -p LRU --parse-special -n 128 --gpu-layers auto --temp 0 --seed 42`, `taskset -c 0-3`).
- Numbers (results/base_dec4k_r{1,2,3}.json): 28.0271, 28.0234, 28.0241 tok/s. Median 28.0241, spread 0.0037 tok/s (0.013 %). Peak VRAM 6037 MiB, 64/64 layers on GPU.
- Conclusion: 28.01 reproduced (+0.05 %). The decode noise floor with the machine otherwise idle is about 0.015 %, so a change of +0.5 % is already outside noise
  for same-config A/B pairs run back to back; thermal and clock state across hours is a larger risk than run-to-run noise, so later A/B pairs are interleaved with a base run.

## E-M3. Full baseline set on bd1a69b (2026-11-30)

- Command: `bench/max_tps/run.sh base depth prefill mtp qres looped` (all rc=0). Numbers from results/base_*.json, peak VRAM from results/base_*.vram.

| config | decode tok/s | prefill tok/s | peak VRAM MiB |
|---|---:|---:|---:|
| decode 4K (median of 3) | 28.024 | | 6037 |
| depth-bench 32768 (-n 32) | 21.967 | | 6395 |
| depth-bench 102400 (-n 32) | 16.355 | | 7261 |
| prefill 4K (3936 tok prompt, -n 16) | 26.842 | 110.048 | 6037 |
| prefill 32K (27896 tok prompt, ctx 32768, -n 16) | 24.147 | 87.827 | 6395 |
| MTP p512_chat (-n 256, stops at 50 tok) base / MTP | 26.992 / 48.917 | 110.5 / 107.3 | 6037 / 6499 |
| MTP coding_chat (256) base / MTP | 27.792 / 47.699 | 111.1 / 109.7 | 6037 / 6499 |
| MTP id_chat (256) base / MTP | 27.417 / 40.123 | 100.6 / 99.2 | 6037 / 6499 |
| QWEN_ATTN_I8=1 depth 32768 | 23.336 | | 6395 |
| QWEN_ATTN_I8=1 depth 102400 | 18.069 | | 7261 |
| looped T=2 4K (adapter v3.1) | 21.175 | 71.760 | 6373 |

- MTP draft acceptance (steps 2): p512_chat 33/34, coding_chat 167/180, id_chat 149/212; MTP ids equal the no-MTP ids in all three prompts (lossless).
- Note: the p512_chat prompt ends after 50 generated tokens (EOS), so its MTP figure covers a short decode.
- Prefill for the 4K-config runs with a 37-token prompt (`dec4k_*`) is not a prefill measurement; use prefill4k/prefill32k.
- Ids gate: `bench/looped_bonsai25/ids_run.sh build_base/qwen38-engine results/base_ids_nomtp.txt --mtp-steps 0` and `..._mtp.txt` (head, steps 2, adaptive 0): 128 ids each, `cmp` identical.

## E-M4. 102K reproduction on bd1a69b (2026-12-01)

- Command: `ENGINE=build_base/qwen38-engine N=256 taskset -c 0-3 bench/repro/repro_102k.sh` (prefix state in ~/qwen38-repro, kept for later A/B runs).
- Numbers (results/base_repro102k_*.json, base_repro102k_SUMMARY.md): prefill of 101957 tokens 1862.00 s = 54.757 tok/s (VRAM used 7252.2 MiB, 64/64 layers GPU).
  Decode from the state, 256 tokens: fp32_ref 15.979, default 16.413, int8 (QWEN_ATTN_I8=1) 18.198 tok/s. All three ids identical to expected_ids_102k.json and to each other (256/256).
- Conclusion: 102K default 16.41 tok/s (README 16.44-16.47, -0.2 %), int8 18.20 (README 18.19-18.22). Kept as the 102K regression reference:
  `results/base_expected_ids_102k.json` (copy of bench/repro/expected_ids_102k.json), any default-path change must keep `ids identical`.

## E-M5. Regression baselines (2026-12-01)

- Unit executables on build_base (foundation_test, mt_dot_test, dfly2_select_test, loop_adapter_test, stop_filter_test, ternary_ab_test, dn_rollback_test, attn_long_test): all rc=0 (results/base_unit_summary.txt).
- `tests/server_test.py` on bd1a69b: 66/69. Failing: the three same-seed sampling checks with MTP (sampled text differs with vs without MTP; mt_dot path). With `QWEN_MT_DOT=0`: 69/69.
- Main 9246700 (separate worktree `.worktrees/max-tps-main`, own build dir, `ninja -j4`): own server_test.py gives 65/69: the same 3 mt_dot failures plus `pld_max out of range -> 400`.
  Decision: the 3 mt_dot sampling failures are pre-existing on main, not caused by the looped branch. Later steps treat 66/69 (69/69 with QWEN_MT_DOT=0) as the server_test reference. Record: results/server_test_main.txt.

## E-M6. Acceptance of FEAT-001

- 28.01 tok/s at 4K reproduced: median 28.024 (+0.05 %), spread 0.013 %. Noise floor for later claims: any same-config A/B gain below about 0.1 % is noise; claim wins only above 0.5 % and confirm with an interleaved base run.
- Result files: `bench/max_tps/results/base_*`, summary lines `base_summary.txt`, ids `base_ids_nomtp.txt`, `base_ids_mtp.txt` (identical to each other).

## E-M7. Host-side share of token wall time, nsys (FEAT-002, 2026-12-01)

- Hypothesis: the decode loop is GPU bound (one CUDA graph replay of 64 layers per token), so the host share (time the GPU sits idle between tokens) is below 3 % and a Rust host driver cannot gain much.
- Setup: Rust installed user-local (`rustup` minimal profile: rustc 1.100.1, cargo 1.100.1, no sudo). Profiling on `build_base` (bd1a69b), `nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node`
  (`/tmp/nsys/run4k.sh`, raw .nsys-rep/.sqlite stay in /tmp/nsys and are not committed), GPU idle checked, `taskset -c 0-3`. Analysis: `bench/max_tps/nsys_host_share.py` over the exported sqlite.
  Window = first graph launch to the last GPU activity. busy = union of kernel, memcpy and memset intervals. Two gap classes: gaps >= 5 us (host caused: D2H, host argmax, launch, MTP host logic) and gaps < 5 us (kernel boundaries inside the graph, GPU side).
- Commands: 4K: `-p LRU --parse-special -n 128 --ctx 4096`; MTP: `-f coding_chat.txt -n 256 --mtp-gguf b25_head_blk64.gguf --mtp-adaptive 0 --mtp-steps 2`; 102K: `--ctx 102400 --depth-bench 102400 -n 33` (first launch skipped = capture).
- Numbers (results/host_overhead_*.txt, same text as `nsys_host_share.py` output):

| config | wall / token | GPU busy / token | host-caused gaps (>= 5 us) per token | host share | in-graph gaps (< 5 us) | wall-busy total |
|---|---:|---:|---:|---:|---:|---:|
| 4K decode, no MTP (127 launches) | 36.728 ms | 35.998 ms | 410.6 us | 1.118 % | 0.870 % | 1.989 % |
| 4K decode, MTP 2 (256 tokens, 90 graph launches) | 21.011 ms | 20.184 ms | 661.9 us | 3.150 % | 0.784 % | 3.936 % |
| 102K depth, no MTP (32 launches) | 61.748 ms | 60.370 ms | 1075.4 us | 1.742 % | 0.489 % | 2.232 % |

- Other facts from the same profiles: `cudaGraphLaunch` costs 1.70 ms of CPU per call (4K) but is asynchronous, so it overlaps the previous token's GPU work only when the next launch is issued before the GPU finishes; here the loop is
  sequential (token t+1 needs the argmax of token t), so the launch latency is exposed once per token inside the host-caused gap. `cudaMemcpy` (blocking D2H of x and of the logits) dominates the API time because it waits for the GPU (it hides GPU time, not host work).
  1172 kernels per token (about 0.73 ms of in-graph kernel-boundary gaps).
- Where the 411 us per token at 4K goes (no MTP): host argmax over 248320 FP32 logits (about 200 us scalar, see E-M8), the D2H copy and the graph launch latency. At 102K the larger gap (1075 us) is the same host work plus the longer launch of the bigger attention nodes.
- Decision gate: no-MTP host share is 1.1 % (4K) and 1.7 % (102K), both below 3 %, so a Rust driver can gain at most about 1.1-1.7 % there. With MTP 2 the host-caused share is 3.15 % (draft/verify bookkeeping in generator.cpp: logits D2H for 3 rows, argmax per draft, rollback), the only config above 3 %.
  The prototype is still built (next entries) to prove it with numbers, effort capped.

## E-M8. Rust prototype: design and parity (FEAT-002, 2026-12-01)

- Hypothesis: a Rust decode loop around the same engine objects gives the same ids and the same tok/s (GPU bound), and Rust sampler/tokenizer ports can be bit-identical to the C++ ones.
- What was built (`tools/rust_host`, no crates.io dependencies): `shim/shim.cpp` (C ABI: engine open/forward/clear, tokenizer-only handle, reference sampler), CMake target `qwen38_rust_ffi`
  (STATIC, EXCLUDE_FROM_ALL: `ninja -C build qwen38_rust_ffi`), `build.rs` linking `libqwen38_rust_ffi.a` + gpu_cuda + qmat + gguf_index + ggml + cudart/cublas, Rust: `decode` and `depth` loops (same
  `forward` call, CUDA graph replay untouched, `Vec::with_capacity` before the loop), `sampler.rs` (penalties, top-k/top-p/min-p, temperature, mt19937_64 + libstdc++ uniform_real_distribution reproduced), `tokenizer.rs` (pre-tokenizer, byte map, BPE merges, specials) with a GGUF metadata reader.
  Production change: `src/engine/main.cpp` depth bench prints the stepped ids only when `QWEN_DEPTH_IDS` is set (opt-in, default output unchanged) so Rust and C++ depth ids can be compared; `CMakeLists.txt` gets the optional target.
- Build: `cargo build --release -j 4` under `taskset -c 0-3` succeeds (rustc 1.100.1); `ninja -C build -j4` default target still builds the engine.
- No-GPU microbenches (`results/rust_tok_microbench.txt`, `results/rust_sampler_microbench.txt`, `taskset -c 0-3`, median of 5 for tokenizer):
  - Tokenizer ids identical to the C++ one on 6 prompts (special on and off) including multilingual/emoji/whitespace stress text (`testdata/mixed.txt`) and the 290 KB 102K prefix (101957 tokens): C++ 133.6 ms vs Rust 99.9 ms (special), 74.9 vs 53.9 ms (plain). Same algorithm, Rust is 25-30 % faster; irrelevant for tok/s (tokenizing 102K tokens costs 0.13 s against a 1862 s prefill).
  - Sampler ids identical in all 5 configs, 400 draws each, ties forced (greedy, temp 0.7/top-k 40/top-p 0.95, min-p, penalties): Rust sampling cost is 0-30 % above C++ (greedy 210 vs 154 us; stochastic 0.92-1.06 vs 0.75-0.91 ms: the C++ nth_element beats the Rust select_nth). Not an improvement.
  - Greedy argmax over 248320 logits: scalar 201.4 us, AVX2 14.2 us (same first-maximum tie rule, ids identical). The scalar loop costs 0.55 % of a 36 ms token, so an AVX2 argmax is worth about 0.5 % of decode tok/s.

## E-M9. Rust vs C++ head to head (FEAT-002, 2026-12-01)

- Command: `bench/max_tps/run_rust.sh 3` (interleaved cpp, rust scalar, rust avx2, 3 repeats per config, one GPU job at a time, `taskset -c 0-3`), summary `python3 bench/max_tps/rust_vs_cpp.py` -> `results/rust_vs_cpp.txt`.
  Configs: 4K decode of the LRU prompt, 128 tokens (`--mtp-steps 0`); depth bench 32768 and 102400 with `-n 32` (31 steps). C++ = `build/qwen38-engine` (branch), Rust = same engine objects, Rust loop.
- Numbers (median of 3 decode tok/s, `results/rust_vs_cpp.txt`):

| config | C++ | Rust scalar argmax | Rust AVX2 argmax | ids |
|---|---:|---:|---:|---|
| 4K decode, 128 tokens | 28.0165 | 28.0310 (+0.05 %) | 28.1380 (+0.43 %) | all 9 runs identical to each other and to `base_ids_nomtp.txt` |
| depth 32768 | 22.7776 | 22.7490 (-0.13 %) | 22.8358 (+0.26 %) | identical (`depth_ids`, 31 ids, 9 runs) |
| depth 102400 | 16.5930 | 16.5789 (-0.09 %) | 16.6368 (+0.26 %) | identical |

- Rust with the same scalar argmax equals C++ within noise (+0.05 %, -0.13 %, -0.09 %): the language of the host loop does not matter because the loop is GPU bound. The only measured gain is the AVX2 argmax, +0.26 to +0.43 %, equal to the 200 us scalar argmax it removes (0.55 % of a 36 ms token at 4K, 0.33 % at 61 ms);
  the same two-pass AVX2 argmax is available to C++ with intrinsics, so the gain is not Rust specific.
- First run of each depth config is slower (21.70, 16.45, 16.01 tok/s: warm clocks), the median ignores it.
- Side finding (`results/rv_basecheck_d32768.txt`): the depth-bench loop of `build_base` is 1.6 % slower than the branch `build` (22.41/22.41 vs 22.78/22.77 tok/s, alternating runs) with the same engine objects; only `main.cpp` differs (the new
  `QWEN_DEPTH_IDS` code), most likely different inlining/codegen of the scalar host argmax in `main.cpp`. It does not exist on the 4K generator path (base 28.024 vs branch 28.017). Depth numbers of `build_base` are therefore 1.6 % below what the same GPU work gives with a faster host argmax; compare depth results of later FEATs against the branch `build` baseline in `rv_*cpp*`.

## E-M10. CUDA kernels in Rust (FEAT-002, 2026-12-01, about 20 min)

- Hypothesis: the GEMV inner loop in Rust (NVPTX) cannot beat nvcc: both end in ptxas, which schedules `IDP.4A`; the loop is memory bound (ternary GEMV streams 256 GB/s GDDR5 weights).
- Test: `tools/rust_host/ptx_check/check.sh`: one-row int8 `dp4a` dot kernel in Rust (`core::arch::asm!("dp4a.s32.s32 ...")`, `--target nvptx64-nvidia-cuda`, `RUSTC_BOOTSTRAP=1`) vs `__dp4a` in CUDA C, both `ptxas -arch=sm_61 -O3`, SASS compared (`results/rust_kernel_sass_check.txt`):
  Rust 42 SASS instructions, 1x `IDP.4A`, 0 HFMA2/HMUL2; nvcc 54 instructions, 1x `IDP.4A`, 0 HFMA2/HMUL2 (the extra nvcc instructions are 64-bit index math, not the dot loop). Same `IDP.4A` loop body.
- Obstacles recorded: rustc 1.100.1's LLVM rejects `target-cpu=sm_61` ("known but unsupported"), so PTX must be emitted for sm_70 and the `.target` line patched to sm_61 before ptxas; no NVPTX std, no `dp4a` intrinsic in `core::arch::nvptx` (inline asm only); the engine's kernels would also need cuda-graph-capturable launches, cudart interop and the whole SASS gate re-done.
- Decision: no kernel port. Decode is 98.9 % GPU busy at 4K (E-M7); kernel quality is bounded by `ptxas` and memory bandwidth, both identical for Rust and nvcc, so a Rust kernel can at best tie. Effort stopped at the SASS equality proof.

## E-M11. Decision on tools/rust_host (FEAT-002, 2026-12-01)

- Numbers: host-caused share 1.1 % (4K), 3.15 % (4K + MTP 2), 1.7 % (102K); Rust driver with the C++ argmax = C++ (+0.05 / -0.13 / -0.09 %); the only gain is an AVX2 argmax (+0.26 .. +0.43 %), which C++ intrinsics give equally.
- Decision: keep `tools/rust_host` as an opt-in, documented tool (README, excluded from the default build, `target/` git-ignored): it is the bit-identical sampler/tokenizer cross-check and the head-to-head driver, not a speed-up. A Rust host rewrite of the engine is rejected: ceiling = host share (<= 1.7 % without MTP), measured gain 0 % at equal algorithm.
- Hand-off for later FEATs: (1) a lossless AVX2 first-maximum argmax in `src/engine/sampler.cpp` (greedy path) and `main.cpp` would give +0.3 .. +0.5 % decode tok/s at every depth (verified ids identical in Rust; port to C++ intrinsics is the production change, not done here);
  (2) with MTP 2 the host-caused share is 3.15 % (660 us per token), the largest host target: draft/verify bookkeeping, 3-row logits D2H and per-draft host argmax, see `results/host_overhead_4k_mtp2.txt`;
  (3) depth baselines: use the branch `build` (E-M9 side finding).


## E-M12. Kernel profile at 4K and 102K, achieved GB/s per kernel (FEAT-003, 2026-12-01)

- Rejected ideas read first (spec/AGENTS/KIRO-USAGE.md E19-E48, docs/STATUS.md section 3): producer-consumer attention (E27-E30), V int8 / CB2 (E35, E41), SWAR / float8 GEMV tricks (E31, E40, E42, E43), PLD rollback / multi-row verify (E45-E47), DeltaNet recurrence (E46). None of them is repeated here.
- Blocker (one line, not a result): `ncu` needs `ERR_NVGPUCTRPERM` (GPU performance counters need root or a modprobe option; no sudo here), so there are no DRAM-throughput or stall counters. Per-kernel GB/s are computed from nsys kernel times and the known weight bytes (GGUF tensor sizes), and the memory ceiling is measured with a streaming-read kernel.
- Ceiling: `/tmp/mt3/bw.cu` (int4 `__ldg` grid-stride read of 4 GiB, best of 5): 218.6 / 220.5 / 222.5 / 222.5 / 222.6 GB/s at 38 / 76 / 152 / 304 / 608 blocks of 256 threads (int32 loads: 129 / 194 / 215 GB/s). Practical read ceiling = 222.5 GB/s (87 % of the 256 GB/s datasheet).
- Profile source: nsys of `build_base` from FEAT-002 (`/tmp/nsys/n4k.sqlite`, 126 decode tokens after the first graph launch; `/tmp/nsys/n102k.sqlite`), kernel times per token (4K, ms): PTQ1_0 LPG GEMV 28.631 (369 launches, 77.6 us avg, 76 blocks x 256 threads, 61 regs) + 0.279 (32 small k/v launches), DeltaNet recurrence `dn_rec_kernel` 2.111 (48 x 44 us, 255 regs), `attention_kernel_decode_iso3` 0.679 (16 x 42 us), `gemv_dense_kernel` (alpha/beta pair) 0.669, `add_rmsnorm_v2` 0.668 (127 launches, 5.3 us), `rotate_q8_v2` 0.779 (257 launches, 2.7-3.6 us), `dn_conv` 0.218, `silu_mul` 0.171, `kv_store_iso3` 0.168, `dn_prep` 0.120, `gdn_v_permute` 0.112, `attention_combine` 0.083, `qk_prep` 0.060; kernel sum 34.77 ms of 36.73 ms wall (E-M7). At 102K: attention decode 1.559 ms x 16 = 24.9 ms of the 56.6 ms kernel time per token (GEMV 28.9 ms, same as 4K).
- GEMV weight bytes per token (GGUF tensor sizes, token_embd excluded: it is a row lookup): ffn_gate/up/down 3570 MiB, attn_qkv 525, attn_gate 315, ssm_out 315, output.weight (LM head) 265, attn_q 210, attn_output 105, attn_k + attn_v 35 = 5340 MiB = 5.60 GB. At the 28.91 ms measured by nsys that is **193.7 GB/s = 87 % of the 222.5 GB/s ceiling** (the minimum is 25.2 ms): headroom 3.7 ms per token, i.e. up to 10 % of the 36.7 ms token (28.0 -> 31.2 tok/s at 4K) if the GEMV were a pure stream. 25 % of the 4K token outside the GEMV is 6 ms (DeltaNet 2.1, attention 0.7, norms/rotations 1.5, small kernels 1.7).
- New micro benchmark `bench/max_tps/gemv_micro.cu` (target `gemv_micro`, same public GEMV entry points, graph-captured like the engine): per shape us and GB/s, then one emulated token (64 layers + LM head, T = 1) as one graph. Baseline `results/micro_base_T1.txt`: ffn_gate/up 95.5 / 94.6 us (204 / 206 GB/s), ffn_down 100.5 (194), ssm_qkv 57.3 (200), ssm_gate 35.8 (192), ssm_out 37.0 (186), attn_q 68.6 (201), attn_k/v 5.76 (199), lm_head 1306 (213), emulated token **28.07 ms = 199.5 GB/s** (the engine sees 28.9 ms: the micro token has no other kernels between the GEMVs).
- Reading: big matrices run at 92-95 % of the ceiling, the shortest ones (17-100 us) at 84-92 %; a lone 1306 us LM head reaches 96 %. The loss therefore scales with the number of kernel boundaries (about 400 GEMV launches per token): each boundary pays the prologue (activation staging into shared memory, `__syncthreads`), the ramp-up and the drain of the previous persistent grid. Candidates in payoff order: (1) fewer boundaries (fuse GEMVs that share an input), (2) grid shape (blocks per SM), (3) load pattern. Decode attention is only 0.7 ms at 4K but 24.9 ms at 102K (item 5).

## E-M13. Persistent blocks per SM for the T = 1 LPG GEMV (FEAT-003, 2026-12-01)

- Hypothesis: the persistent grid of `gemv_ptq1_0_kernel_lpg` is 19 SMs x 4 blocks (61 registers allow 4 blocks of 256 threads per SM). Tail quantisation and memory-system contention say a different block count may stream better. The existing `QWEN_PTQ1_BPS4` switch sets blocks per SM, so no code is needed for the sweep.
- Command: `QWEN_PTQ1_BPS4=<b> build/gemv_micro 1 30` for b = 2, 3, 4, 5, 6, 8 (`results/micro_bps4.txt`). Emulated token (ms): b2 28.432, **b3 27.756**, b4 (default) 28.068, b5 29.406, b6 28.455, b8 28.102. Per shape b3 wins everywhere (ffn_up 94.2 us vs 94.7, ffn_down 98.2 vs 100.5, ssm_out 35.7 vs 37.0). At T = 2 and 3 the occupancy-derived value is already 2 (shared memory for the activations) and b3 is much worse (T = 2: 32.5 vs 29.5 ms; T = 3: 41.6 vs 34.0 ms; `results/micro_bps_T23.txt`), so only T = 1 changes.
- Decision: T = 1 caps the persistent blocks at 3 per SM (`lpg_bps3_on`, default on, `QWEN_PTQ1_BPS3=0` restores 4). Grid size only: ids unchanged (see E-M16).
- Engine A/B (`bench/max_tps/ab.sh bps3 - QWEN_PTQ1_BPS4=3 3 noise`, `results/ab_summary_bps3.txt`): 4K decode **A 28.0161 -> B 28.2756 tok/s (+0.93 %)**, runs 28.016/28.017/28.013 vs 28.269/28.292/28.276.
- Rejected in the same step, prefetch of the first group's weights before the activation staging (`PF=1`) and software-pipelining the next group's weights (`PF=2`): added 11 registers (61 -> 72), the occupancy query then picked 3 blocks per SM by itself, so PF=1 (27.82 ms) was only the bps = 3 effect (PF=0 with bps 3: 27.76 ms) and forcing 4 blocks with PF=1 gave 29.64 ms (spill-free but oversubscribed); PF=2 28.07 ms = no gain (`results/micro_pf.txt`, `micro_pf_bps.txt`). Root cause: the kernel is DRAM-bound, not latency-bound at the first group; code reverted.

## E-M14. One launch for GEMVs that share an input: gate+up, qkv+z, q+k+v (FEAT-003, 2026-12-01)

- Hypothesis: each kernel boundary costs about 4 us of ramp, prologue and drain (E-M12). Matrices that read the same quantized activation (ffn_gate + ffn_up, DeltaNet attn_qkv + attn_gate, attention q + k + v) can run as one persistent launch over the concatenated rows: same row math, one prologue, one drain, finer tile quantisation. Probe with raw buffers before writing code (`results/micro_*` PROBE rows): gate+up as one 34816-row launch 184.96 us vs 2 x 95.5 = 190.98 us, qkv+z 89.09 vs 93.83, q+k+v 78.21 vs 80.1.
- Implementation: `gemv_ptq1_0_kernel_lpg<TT, SA, NM>` takes `LpgMats` (up to 3 matrices: W, y, out); the block's tile (32 rows) selects its matrix with constant-index selects (first version indexed the by-value parameter at run time: ptxas put it in local memory, STACK 64 B, and the fused token was 2.4 ms slower, 30.17 vs 27.73 ms; fixed by selects, STACK 0). New API `gemv_ptq1_0_dp4a_multi(_ok)`; `GpuLayers::gemv_multi` used by `ffn`, `deltanet`, `attention` (resident PTQ1_0, T <= 5, not f16 path; `QWEN_FUSE_GEMV=0` restores the separate launches). The single-matrix launch is the NM = 1 instance of the same kernel (56-61 registers).
- Micro: emulated token (`MICRO_FUSE=0/1`, `results/micro_fuse.txt`) 27.726 -> **27.248 ms (-1.7 %)**; 144 launches fewer per token.
- Engine A/B (A = `QWEN_FUSE_GEMV=0 QWEN_PTQ1_BPS3=0`, B = defaults), `results/ab_summary_fb.txt`: 4K decode A 28.0432 -> B **28.4150 tok/s (+1.33 %)** (3 interleaved rounds; each of the two parts alone: BPS3 +0.93 %, fusion alone `results/ab_summary_fo.txt` +1.00 % = 28.017 -> 28.300; they overlap, both remove tail/prologue loss). Depth bench (`ab_summary_fbd.txt`, 2 rounds): 32K 22.7580 -> 22.9767 (+0.96 %), 102K 16.5279 -> 16.6746 (+0.89 %). MTP 2 (`ab_summary_fbm.txt`, 2 rounds, decode tok/s): p512 48.96 -> 49.43 (+0.95 %), coding 47.14 -> 48.10 (+2.03 %), id 39.98 -> 40.41 (+1.09 %); no-MTP runs of the same prompts +1.9 .. +3.2 % (the A side of these paired runs was 0.5-1.5 % noisier than the B side, the prefill column shows the same warm-up pattern, so quote the 4K and depth numbers above, which have three or two tight rounds).
- New test `tests/cuda/ptq1_multi_test.cu` (CMake target `ptq1_multi_test`): multi launch == single launches bit for bit, T = 1..5, the three production combinations plus odd splits: **35 of 35 PASS**. First version of the test compared unwritten tail rows holding different memset patterns (28 false FAIL); fixed to compare only the T x out written entries.
- Decision: kept, default on (lossless, beyond the 0.5 % claim threshold at 4K, 32K and 102K).

## E-M15. silu(gate) * up folded into the ffn_down rotation (FEAT-003, 2026-12-01)

- Hypothesis: `silu_mul_kernel` (64 launches, 2.7 us each, a global read-modify-write of 17408 floats) can be folded into `rotate_q8_v2`, which reads the same vector next (17 blocks, latency bound): -64 launches, about 0.2 ms.
- Implementation (reverted): `rotate_q8_v2<SILU>` computing `(g / (1 + expf(-g))) * u` per element, called from `ffn()` for resident ternary ffn_down outside the looped path. ids on the LRU prompt equal to base (no MTP and MTP 2), so it was bit-exact.
- A/B (`ab.sh silu QWEN_FUSE_SILU=0 - 3 noise`, `results/ab_summary_silu.txt`): 4K decode A 28.4100 vs B 28.4179 tok/s (**+0.03 %**, runs 28.384/28.410/28.411 vs 28.435/28.417/28.418). Below the 0.5 % threshold.
- Likely cause (unverified: no ncu counters): the rotate kernel is latency-bound at 17 blocks, the added `expf` and second load lengthen its critical path by about as much as the removed 2.7 us launch. Decision: rejected, code reverted (no extra code path for zero gain).

## E-M16. AVX2 first-maximum argmax in the C++ host path (FEAT-003, 2026-12-01)

- Hypothesis (hand-off of E-M11): the scalar argmax over 248320 logits costs about 200 us per token (0.55 % of a 36 ms token); an AVX2 two-pass argmax with the same first-maximum rule takes 14 us (E-M8, Rust). The C++ host has three scalar copies: `Sampler::sample` (greedy branch), `argmax` in `generator.cpp` (MTP drafts) and `argmax` in `main.cpp` (depth bench and ref checks).
- Implementation: `src/engine/argmax.hpp` (`argmax_first`): pass 1 max of 16 floats per iteration with a NaN flag, pass 2 first lane equal to the max; any NaN falls back to the scalar loop, `QWEN_ARGMAX_SCALAR=1` selects the old loop (A/B). New test `tests/argmax_test.cpp` (CMake `argmax_test`): all n = 1..300 and n = 248320, random, forced ties, quantised ties, -inf, all -inf, +inf ties, +-0, NaN inside / first: **32580 cases, 0 fail**.
- A/B (`ab.sh amx QWEN_ARGMAX_SCALAR=1 - 3 noise`, `results/ab_summary_amx.txt`): 4K decode A 28.4149 -> B **28.5209 tok/s (+0.37 %)** (runs 28.422/28.415/28.393 vs 28.526/28.514/28.521). Depth (`ab_summary_amxd.txt`): 32K +0.22 % (22.9746 -> 23.0260), 102K +0.30 % (16.6775 -> 16.7276). MTP 2 (`ab_summary_amxm.txt`, 2 rounds): p512 49.3995 -> 49.9111 (+1.04 %), coding 48.1197 -> 48.5916 (+0.98 %), id 40.5559 -> 40.9470 (+0.96 %); no-MTP rows of the same prompts +0.31 .. +0.45 %.
- The no-MTP gain (+0.37 %) is below the 0.5 % claim threshold set in E-M6 but 25 times the measured 0.015 % run-to-run noise and matches the expected 186 us of 36 ms; with MTP, where three rows are sampled per cycle, it is +1 %. Decision: kept (lossless, default on).
- ids (`results/new_ids_nomtp.txt`, `new_ids_mtp.txt`): LRU 128 no MTP, MTP 2 non-adaptive and MTP 2 adaptive all `cmp` equal to `base_ids_nomtp.txt` / `base_ids_mtp.txt`.

## E-M17. 16-byte weight loads through shared memory for the LPG GEMV (FEAT-003, 2026-12-01)

- Hypothesis: the LPG kernel reads each 28-byte group as 7 `LDG.32` (lane stride 28 B), and a raw int32 streaming read reaches only 215 GB/s against 222.5 for int4 (E-M12), so 16-byte loads could lift the big matrices from 93-96 % of the ceiling. The 8 lanes of a row own 224 contiguous 16-byte aligned bytes (row stride 28 x G is a multiple of 16 for G = 40, 48, 136): lane l loads chunks l and l + 8 as `LDG.128`, writes them to a per-warp buffer, reads its 28 bytes back as 7 conflict-free `LDS.32` (banks 24 r + 7 l + j mod 32 distinct); the next block's chunks are loaded before the current one is consumed, also across tiles.
- Implementation (reverted): template flag `WL` on `gemv_ptq1_0_kernel_lpg` (76 / 96 registers, 0 spill; 7 KiB extra shared memory per block), `QWEN_PTQ1_WL=1`. `ptq1_multi_test` output hashes with WL = 0 and 1 are identical (35 cases, bit-identical).
- Micro (`MICRO_FUSE=1`, `results/micro_wl.txt`), emulated token: WL=0 **27.255 ms**, WL=1 27.415 ms (+0.6 % slower); ffn_up 94.72 vs 94.85 us, ffn_down 99.20 vs 97.15 us (the only shape that gains), ssm_qkv / ssm_out / lm_head equal.
- Decision: rejected, code reverted. The kernel is therefore not limited by load instruction count or L1 transactions: the remaining 7 % to the ceiling sits in kernel boundaries (prologue, ramp, drain), which the wide load does not touch.

## E-M18. Graph branch: alpha/beta GEMV pair + dn_prep beside the qkv/z GEMV (FEAT-003, 2026-12-01)

- Hypothesis: `gemv_dense_kernel` (the F32/BF16 ssm_alpha + ssm_beta pair, 48 launches x 14.0 us = 0.671 ms per token) and `dn_prep` (48 x 2.4 us) read only the normed input, so inside the captured graph they can run on a side stream (event fork/join) beside the big qkv+z GEMV and `dn_conv`, hiding about 0.7 ms (2 %) of the 35.9 ms token.
- Implementation (reverted): side stream + two events, `deltanet()` forks before the qkv/z launch when `in_graph` and no LoRA, runs pair + prep on the side stream, `dn_conv` on the main stream, join before the saving copies and `dn_rec`. `QWEN_GRAPH_FORK=1` switch. ids LRU 128 no MTP equal to base (`results/fork_ids_nomtp.txt`).
- Check that the overlap is real (nsys, `/tmp/nsys/fork4k`): the dense kernel's duration went from 14 us to 80.3 us and overlaps the PTQ1 GEMV for its whole duration (avg overlap 80.3 us), two streams (13, 16) in the graph.
- A/B (`ab.sh fork - QWEN_GRAPH_FORK=1 3 noise`, `results/ab_summary_fork.txt`): 4K decode A 28.5137 vs B 28.4802 tok/s (**-0.12 %**, runs 28.517/28.514/28.477 vs 28.517/28.480/28.480).
- Root cause: the GEMV phase is DRAM-bound, so a concurrent kernel does not run for free: the 2 MB of alpha/beta weights it streams (about 9 us at 222 GB/s) and its warps compete with the persistent GEMV blocks, and the GEMV stretches by what the dense kernel saves. Decision: rejected, code reverted.

## E-M19. Prefill: profile, chunk size, kernel switches, exact I2F (FEAT-003, 2026-12-01)

- Profile (nsys, `/tmp/nsys/pf4k`, 3936-token chat prompt, 4K ctx, 109.9 tok/s, branch build): kernel time 35.72 s: `gemv_ptq1_0_kernel_lpg_pf` 31.05 s = **86.9 %** (106272 launches, 292 us avg, 19 blocks x 256 threads, 255 registers), `dn_rec_kernel` 1.45 s (4.1 %, 3.35 ms per layer chunk), `attention_kernel_prefill` 1.12 + 0.23 s (3.8 %), `gemv_dense` 0.29, `silu_mul` 0.23, rotates 0.40, `add_rmsnorm` 0.18, canonicalize 0.20 (once at load). The prefill GEMV does 100.8 T MAC in 31.05 s = 3.25 T MAC/s (dp4a peak at 1.7 GHz: 16.5 T MAC/s, E31): it is bound by the ternary decode and the dot/accumulate issue slots of one 8-warp block per SM, not by DRAM (weights are re-read once per 16-token tile = 5.6 GB / 292 us-class launches).
- Chunk size: `--tmax 128 / 256 / 512 / 1024` on the 4K chat prompt (`bench/max_tps/pf_sweep.sh`, `results/pf_tm*_r*.json`): 111.178 / 110.211, 110.470 / 110.326, 108.711 / 112.887, 110.345 / 110.331 tok/s. Flat within 4 %: the weights are read once per 16 tokens inside the kernel regardless of the chunk. Decision: default 512 stays.
- Kernel switches (`results/pf_lpg0_r1`, `pf_tile6_r1`, `pf_def_r*`): `QWEN_PTQ1_PREFILL_LPG=0` (tile2 kernel) 66.478 tok/s, with `QWEN_PTQ1_TILE=2` 47.633, default 109.844 / 110.223. Default is the fastest.
- Hypothesis: the four `static_cast<float>(int)` per token-group in the prefill kernel are quarter-rate I2F (E31: cvt 1.0 vs 4.0 warp-instr/clk/SM); `__int_as_float(v + 0x4B400000) - 12582912.0f` gives the same exact float (|v| < 2^22, here |v| <= 8128) with two full-rate ops. `ptq1_lpg_test` 57/57 PASS (bit-exact rows), prefill 4K: 110.683 / 109.130 / 108.281 tok/s vs 109.844 / 110.223 default: **no change**. Root cause: the I2F runs in a pipe that is not the limiter of this kernel (no counters to prove more). Reverted.
- Result: the prefill GEMV kernel (87 % of prefill time) keeps its measured form; further gains would need a new kernel structure (the E40-E43 rejected list already covers SWAR, bit-slice, float8). No prefill change kept.

## E-M20. The PCIe link is x1: greedy argmax on the device instead of a 1 MB logits copy per token (FEAT-003, 2026-12-01)

- Observation (nsys of the branch build, `/tmp/nsys/new4k`, token window analysis): per decode token the logits `cudaMemcpy` D2H of 993280 bytes takes **1199.7 us** (pinned destination), a 20480-byte hidden-state D2H 20.9 us, while the 20480-byte H2D takes 1.7 us. `nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current` under load: **gen 3, width 1** (sysfs: current_link_width 1, max 16): the card sits on an x1 link, about 0.83-0.99 GB/s. The earlier host-share number (E-M7/E-M11: 1.1 %) counted that copy as GPU activity (the script unions kernels and memcpy), so it never showed up as a gap. A 1 MB logits row is 3.3 % of a 36 ms token; with MTP 2 a cycle copies 3 verify rows plus 2 draft rows (about 6 ms of PCIe per cycle).
- Hypothesis: greedy decoding (temperature 0, no repetition/presence penalty) only needs the index of the first maximum, so a device argmax over the logits row and a 4-byte copy replace the 1.2 ms copy, with the same tie rule (lowest index) and therefore the same ids.
- Implementation: `head_argmax` (`src/cuda/head_topk.cu`): grid (76, rows) of 256 threads, 64-bit order-preserving key (float key << 32 | 0xFFFFFFFF - index) reduced with `atomicMax`, so ties go to the lowest index; -0 = +0, NaN never wins; a tiny kernel turns the keys into int32 ids. `GpuLayers::head_ids` and `mtp_forward(..., ids)`; `Engine::forward_ex(..., ids)` / `Engine::mtp_forward(..., ids)` (host fallback computes the ids from the logits when the head is not on the GPU); `Generator`: no-MTP loop, MTP verify rows and non-adaptive drafts use the ids when the sampler is greedy without penalties (`QWEN_GPU_ARGMAX=0` restores the host sampler). Adaptive drafting needs the draft's softmax probability and keeps the host logits (next step).
- Test `tests/cuda/head_argmax_test.cu` (CMake `head_argmax_test`): 1100 random/tie/+-0/+-inf/all -inf/NaN rows, V from 1 to 248320, n = 1..8: **0 fail** (first version of the test compared against the plain scalar loop and showed 108 "failures": all rows with NaN at index 0, where the scalar loop never moves off 0 while the device skips NaN entries; real logits are never NaN, the reference in the test now skips NaN and the header says so).
- ids (`results/ga_ids_nomtp.txt`, `ga_ids_mtp.txt`, `ga_ids_mtp_adaptive.txt`): LRU 128 no MTP, MTP 2 (adaptive 0) and MTP 2 adaptive `cmp` equal to the base ids.
- A/B (`ab.sh ga QWEN_GPU_ARGMAX=0 - 3 noise`, `results/ab_summary_ga.txt`): 4K decode A 28.4985 -> B **29.5852 tok/s (+3.81 %)** (runs 28.507/28.478/28.498 vs 29.578/29.585/29.586). MTP 2, non-adaptive, 2 rounds (`ab_summary_gam.txt`): p512 49.8882 -> **56.2463 (+12.74 %)**, coding 48.5983 -> **54.7438 (+12.65 %)**, id 40.9290 -> **46.1051 (+12.65 %)**; the no-MTP rows of the same prompts +3.77 .. +3.90 %.
- Decision: kept, default on. This is the largest single gain of FEAT-003.

## E-M21. Adaptive MTP drafting without host logits (FEAT-003, 2026-12-01)

- Hypothesis: the engine default is adaptive MTP (`--mtp-adaptive 1`, up to 4 drafts, continue while the draft probability is high). Every draft step copied a 1 MB logits row over the x1 link (1.2 ms) and then summed `std::exp` over 248320 doubles on the host (`top1_prob`). The device can return the argmax id and the winner's softmax probability in one 64-byte copy.
- Implementation: `head_argmax_p` (`head_topk.cu`): `head_argmax` plus a second kernel, one block per row, `expf(z - zmax)` summed in double, `p = float(1 / sum)`. `mtp_forward(..., ids, top1p)` down to `GpuLayers`; the CPU-MTP fallback computes the same on the host (`top1_prob_host`, `argmax.hpp`). `generator.cpp` uses it for the first draft and for every continuation step when the sampler is greedy.
- Numerics: `head_argmax_test` compares p with the host double sum on 550 finite rows: worst relative difference **1.75e-07** (float expf vs double exp); the value only feeds the `p >= mtp_p_keep / mtp_p_cont` decision, so a draft decision can differ only for a probability within 2e-7 of a threshold; verification keeps the emitted ids independent of the drafts. Test total: 1100 rows, 0 fail.
- ids: LRU 128 with `--mtp-adaptive 1 --mtp-steps 2` equals `base_ids_mtp.txt` (`results/gpa_ids_mtp_adaptive.txt`); for the three bench prompts, A (host) and B (device) ids are identical in both rounds and equal the base no-MTP ids (md5 `1987d16d84e7` p512, `8b490a14160f` coding, `ec274b00ea1b` id).
- A/B (`bench/max_tps/ab_mtp_adaptive.sh gpa QWEN_GPU_ARGMAX=0 - 2`, `results/ab_summary_gpa.txt`), adaptive MTP decode tok/s: p512 A 45.4561 -> B **54.1042 (+19.03 %)**, coding 44.7152 -> **53.3438 (+19.30 %)**, id 40.0498 -> **46.8196 (+16.90 %)**.
- Decision: kept, default on (same switch `QWEN_GPU_ARGMAX=0`).

## E-M23. Verify widths T = 2..5: where the MTP cycle spends its GEMV time, partial activation staging (FEAT-003, 2026-12-01)

- Measurement (`results/micro_T2_5_sweep.txt`, `gemv_micro T`, emulated token with the fused launches): 28.72 / 33.22 / 41.47 / 51.06 ms for T = 2 / 3 / 4 / 5 against 27.25 ms at T = 1; per shape at T = 3: ffn_up 100.5 us (194 GB/s) but ffn_down 152 us (128 GB/s), at T = 5 ffn_up 146 us, ffn_down 247 us. Both matrices hold the same weight bytes and the same number of group iterations; ffn_down (in = 17408) is the one whose T-row activations do not fit 48 KiB of shared memory (`SA = false`: activations read from global memory, 128 registers, `STACK` 8-16 B at T = 4-5). Persistent blocks per SM (`QWEN_PTQ1_BPS4`, T = 3): 1 -> 248.6 us, 2 (the occupancy value) -> 157.3 us, 3 -> 188.7 us (19 blocks wait for residency), 4 -> 166.1 us for ffn_down.
- Hypothesis: the global-memory activation reads (LDG through L1) cost more than the shared-memory ones (LDS), so staging as many whole groups as fit (sg = 80 / 56 / 48 of 136 groups at T = 3 / 4 / 5, multiple of 8 so a warp never straddles the boundary) in shared memory and reading the rest from global recovers part of the 52 % gap. Implemented as template flag `PS` (outputs bit-identical by construction: same bytes, same arithmetic).
- Result (`QWEN_PTQ1_PS=0/1`, micro): ffn_down T = 3 161.5 -> 163.2 us, T = 4 206.3 -> 200.3 us, T = 5 245.5 -> 252.2 us; emulated token 33.00 -> 33.35, 40.91 -> 41.26, 50.42 -> 51.11 ms. **No gain.** Decision: rejected, code reverted.
- Root cause (no counters, inference from the numbers): the global-vs-shared source is not the limiter. ffn_down has 160 row tiles for 38 resident blocks (2 per SM at 128 registers): 4.2 tiles per block means 5 rounds, 84 % utilisation (ffn_up: 544 tiles, 14.3 -> 15 rounds, 95 %), and each block's prologue (activation sums for TT x 544 Q8 blocks, recomputed by all 38 blocks) is 3.4 times longer than at in = 5120. Candidates for FEAT-004 / later: precomputed integer block sums from the rotate kernel (removes the prologue loop), and a finer work unit than a 4-row warp task. Not attempted here (the verify GEMV path is shared with the lossless MTP contract and the gain would be at most about 3 ms of a 50 ms cycle).

## E-M24. FEAT-003 summary: what was kept, rejected, and the before/after table (2026-12-01)

Before = `build_base` (bd1a69b, `results/base_*`), after = branch build `results/new_*` (one `run.sh new all` pass, same harness, one GPU job at a time). Depth bench of the base build is 1.6 % slower for host-argmax codegen reasons (E-M9), so the 32K / 102K deltas include about 1.6 % of that.

| config | base tok/s | new tok/s | delta | VRAM MiB base/new |
|---|---:|---:|---:|---|
| 4K decode, no MTP (median of 3) | 28.024 | 29.593 | +5.60 % | 6037/6037 |
| 32K depth decode | 21.967 | 23.040 | +4.88 % | 6395/6395 |
| 102K depth decode | 16.355 | 16.727 | +2.27 % | 7261/7261 |
| MTP 2 p512 (adaptive 0) | 48.917 | 56.072 | +14.63 % | 6499/6499 |
| MTP 2 coding | 47.699 | 54.614 | +14.50 % | 6499/6499 |
| MTP 2 id | 40.123 | 46.003 | +14.65 % | 6499/6499 |
| QRES int8 32K | 23.336 | 23.806 | +2.02 % | 6395/6395 |
| QRES int8 102K | 18.069 | 18.313 | +1.35 % | 7261/7261 |
| looped T=2 4K | 21.175 | 22.026 | +4.02 % | 6373/6371 |
| prefill 4K (pp tok/s, one run, +-3 % run noise) | 110.05 | 113.36 | +3.0 % | 6037/6037 |
| prefill 32K (pp tok/s) | 87.83 | 84.75 | -3.5 % single run; paired rerun `pf32.sh` (2 rounds each, `results/pf32*`): base 86.427 / 85.110, new 85.236 / 84.964 = -0.8 % | 6395/6395 |

Prefill kernels (T > 5) were not changed by any kept experiment; the 32K prefill spread between the two builds is inside the run-to-run spread of that config (base alone: 87.83, 86.43, 85.11).
repro_102k N=256 (`results/new_repro102k_SUMMARY.md`, state reused): fp32_ref 16.422, **default 16.991 tok/s (base 16.413, +3.5 %)**, int8 18.885 (base 18.198, +3.8 %); ids identical to the expected ids (256/256) in all three.

Kept (all default on, each with an env switch that restores the bd1a69b behaviour, all lossless):
1. T = 1 LPG GEMV with 3 persistent blocks per SM (`QWEN_PTQ1_BPS3=0` off) + one launch for GEMVs that share an input (`QWEN_FUSE_GEMV=0` off): 4K +1.33 % (E-M13, E-M14).
2. AVX2 first-maximum argmax on the host (`QWEN_ARGMAX_SCALAR=1` off): +0.37 % no MTP, about +1 % MTP (E-M16).
3. Greedy argmax and the draft probability on the device (`QWEN_GPU_ARGMAX=0` off): +3.81 % no MTP, MTP 2 +12.7 %, adaptive MTP +17 .. +19 % (E-M20, E-M21). Largest gain: the logits copy over the x1 PCIe link cost 1.2 ms per token.
Rejected with numbers: silu folded into the rotation (+0.03 %), wide 16-byte weight loads (-0.6 %), graph branch for alpha/beta (-0.12 %), weight prefetch (no gain beyond the occupancy effect), partial activation staging at T >= 3 (no gain), exact-I2F in the prefill GEMV (no gain), prefill chunk size 128..1024 and `QWEN_PTQ1_PREFILL_LPG` / `QWEN_PTQ1_TILE` (flat or worse). Attention at depth: no lossless change found in the existing sweeps (E4-E23), QRES stays opt-in (lossy).

Regression gates on the final build: `scripts/sass_gate.sh` PASS (`results/new_sass_gate.txt`); unit tests (`results/new_unit_summary.txt`): ternary_ab_test 180/180, ptq1_lpg_test 57/57, ptq1_multi_test 35/35, head_argmax_test 1100 rows, argmax_test 32580, dn_rollback_test 9/9, attn_long_test PASS (131072), verify_t17_test 32/32, foundation / mt_dot / dfly2 / loop_adapter / stop_filter PASS; ids LRU 128 no MTP, MTP 2, adaptive MTP 2 equal to base (`results/final_ids_*.txt`); `tests/server_test.py` 66/69 (the 3 pre-existing mt_dot sampling checks) and 69/69 with `QWEN_MT_DOT=0` (`results/new_server_test*.txt`), identical to bd1a69b; `tests/looped_invariants.sh quick` 35 PASS, 0 FAIL (`results/new_looped_invariants_quick.txt`).
Open for FEAT-004 / later: the verify width GEMV at T >= 3 (E-M23), skipping the 20 KB hidden-state D2H when everything runs on the GPU (about 55 us per token, 0.16 %), rollback/snapshot copies (D2D 3 MB per DeltaNet layer, 2.7 % of an MTP cycle).


# FEAT-RK: the hot GPU kernels in Rust (user request: "kenapa kernel gpu nya nggak bisa di porting ke rust? ... coba semaximal mungkin")

## E-RK1. Profile of the decode token at 4K / 32K / 102K, build = branch head (FEAT-003 kept changes) (2026-12-02)

- Hypothesis (from E-M12): PTQ1_0 LPG GEMV dominates at 4K, iso3 decode attention takes over with depth; the GEMV runs at about 87 % of the measured 222.5 GB/s read ceiling, the attention far below it.
- Command: `bench/max_tps/nsys_kernels.sh NAME build/qwen38-engine ...` (nsys `--trace=cuda,nvtx,osrt --cuda-graph-trace=node`), tables by `bench/max_tps/kernel_table.py` (per decode token, launches after the first = capture). `ncu` is not available (ERR_NVGPUCTRPERM), so GB/s = bytes / nsys time. Result file: `results/rk_profile_kernels.txt`.
- Numbers (kernel ms per token / share): 4K: GEMV LPG 28.32 ms (T=1 NM=1/2/3 launches 16.58 + 10.43 + 1.32 = 82.8 %), dn_rec 2.11 (6.2 %), attention decode 0.68 (2.0 %), add_rmsnorm 0.76, rotate_q8 0.75, gemv_dense (alpha/beta) 0.67; kernel sum 34.2 ms. 32K: GEMV 28.33 (67 %), attention 8.67 (20.5 %, 541 us per layer), dn_rec 2.11; sum 42.3. 102K: attention 24.97 ms (42.6 %, 1560 us per layer), GEMV 28.33 (48 %), dn_rec 2.11; sum 58.6.
- Bandwidth: GEMV weights 5.6 GB / 28.3 ms = 198 GB/s (89 % of the 222.5 GB/s ceiling, 77 % of the 256 GB/s peak). Attention reads 800 B per position and layer (K + V, iso3 50-byte half blocks): 102K x 800 B x 16 layers = 1.31 GB per token in 24.97 ms = **52 GB/s (23 % of the ceiling)**; 32K: 419 MB / 8.67 ms = 48 GB/s; 4K: 52 MB / 0.68 ms = 77 GB/s. The attention is latency/issue bound, not DRAM bound: this is where a kernel rewrite can matter, the GEMV has at most 11 % headroom left.
- Decision: port (1) the T = 1 LPG GEMV (3 variants NM = 1, 2, 3, also covers the LM head), (2) the iso3 decode attention. Others (dn_rec 2.1 ms, norms 1.5 ms) are below 6 % each and are only considered afterwards.

## E-RK2. Rust GPU route: rustc NVPTX + a PTX patch + ptxas, loaded by the C++ engine through the driver API (2026-12-02)

- Routes considered: (a) rustc `nvptx64-nvidia-cuda` (nightly 1.102, `RUSTC_BOOTSTRAP=1`), (b) rust-cuda (`rustc_codegen_nvvm`, needs a pinned old nightly and LLVM 7 prebuilt, abandoned upstream for long periods), (c) cudarc/cust host crates only load PTX, they are not a kernel compiler. Chosen: (a), because FEAT-002 (E-M10) already proved ptxas input from rustc gives IDP.4A, and it needs no extra toolchain.
- Pipeline `tools/rust_kernels/build.sh`: `rustc --target nvptx64-nvidia-cuda -C target-cpu=sm_70 --emit=asm` -> `patch_ptx.py` (`.target sm_61`, `.version 8.5`, declare `.extern .shared rk_smem[]` because rustc has no way to declare dynamic shared memory, add `.maxntid` / `.minnctapersm` from `bounds.txt` because rustc has no launch bounds) -> `ptxas -arch=sm_61 -O3` -> `out/rk.cubin` (git-ignored). Everything device side is `no_std` Rust with inline `asm!` for what `core::arch::nvptx` lacks: `dp4a.s32.s32`, `prmt.b32`, `shfl.sync.*`, `cvt.f32.f16`, `ld.global.nc`, `ld/st.shared`, `bar.sync`, `fma.rn/rm`, `ex2.approx.ftz`, and the special registers.
- Engine side (default path untouched): `src/cuda/rust_kernels.{cu,cuh}`: `QWEN_RUST` bitmask (1 = GEMV T=1, 2 = decode attention; default 0), `QWEN_RUST_CUBIN` path, `cuModuleLoad` at `ternary_ptq1_init()` (module loading inside stream capture fails: first try died with "operation failed due to a previous error during capture"), `cuLaunchKernel` on the engine stream (graph-capturable). A requested kernel that fails to load aborts, no silent fallback. `QWEN_RUST_CHECK=1`: shadow mode, the C++ kernel writes the real output, the Rust kernel writes a scratch buffer and a device compare counts bitwise mismatches (printed at exit as `RK_CHECK gemv/attn mismatching_floats=.. compared_floats=..`).
- SASS gate for Rust code: cuobjdump of `out/rk.cubin`: IDP.4A x120, HFMA2/HMUL2/HADD2 x0 (ptxas input is FP32-only by construction).

## E-RK3. Rust T = 1 LPG GEMV: bit-identical, 0.5 % faster, and why (2026-12-02)

- Port: `tools/rust_kernels/src/gemv.rs`, line by line from `gemv_ptq1_0_kernel_lpg<1, true, NM>` (same group order per lane, same integer dot, same FP32 order). ptxas: 59-61 registers, 0 spills, the same as nvcc (61).
- Bit-identity on real model data: `QWEN_RUST=1 QWEN_RUST_CHECK=1`, Bonsai 2.5 PTQ1_0, LRU prompt 4K, 64 tokens: `RK_CHECK mismatching_floats=0 compared_floats=261554176` (every GEMV output of 64 layers + LM head, bitwise). `results/rk_check_*.txt`.
- Micro (`bench/max_tps/micro_ab.sh`, `gemv_micro 1`, 3 interleaved rounds, medians, `results/rk_micro_pro*.txt`): emulated token 27.723 ms (C++) -> 27.576 ms (Rust), -0.53 %. The gain is a constant 0.26 us per launch, the long LM head GEMV does not move (1311.2 vs 1311.2 us), the shortest kernels gain most (attn_k 5.63 -> 5.38 us).
- Root cause (SASS, not a guess): the C++ prologue staged the activations with `t = i / (G * 8); r = i % (G * 8)` and `i / nb, i % nb`, runtime integer divisions per element (85 XMAD vs 27 in the Rust SASS), which the Rust port did not need because it knew T = 1. Attribution: the same division-free prologue in CUDA C++ (`QWEN_LPG_PRO=1`) gives 27.563 ms = the Rust number; a fused prologue (`QWEN_LPG_PRO=2`: the int4 each thread stages also feeds the block sums, one shuffle instead of a second global read) gives 27.460 ms (-0.95 %); the same fused prologue in Rust (`QWEN_RUST_PRO=1`) gives 27.505 ms. **C++ with the tuning is as fast or 0.16 % faster than Rust with it: the gain comes from the tuning, not from Rust.**
- End-to-end 4K decode, 3 interleaved rounds (`results/rkg1_summary.txt`... `ab_summary`): C++ 29.620 -> Rust 29.817 tok/s (+0.66 %), ids identical.

## E-RK4. iso3 decode attention in Rust: bit-identical, 2x slower at first, then 23 % faster than C++ with one change, which C++ gets as well (2026-12-02)

- Port: `tools/rust_kernels/src/attn.rs`, `rk_attn_dec_iso3`, from `attention_kernel_decode_iso3<false>` (dense, any T <= 8; the DFly2 sideband stays on C++: the dispatcher uses Rust only when no sideband is armed). Getting the bits right needed the exact nvcc op structure, read from `nvcc -ptx` of ops.cu, not from the source: nvcc contracts `a0*b0 + a1*b1` into `fma(a0, b0, a1*b1)` (the LHS product is fused, not the RHS), the quaternion products are `mul` + `sub` pairs with `mul.f32` (no `.rn`) that ptxas may fuse, and `expf` is a 9-instruction `fma.rn / cvt.sat / fma.rm / ex2.approx.ftz / mul` sequence. rustc emits `mul.rn`/`add.rn`, which ptxas never contracts, so every op is written through `.rn`-less inline asm (`tools/rust_kernels/src/intr.rs`) in the order of nvcc's PTX. Result: the first build was bit-identical.
- Check on real data (`QWEN_RUST=3 QWEN_RUST_CHECK=1`, 4K LRU prompt, 32 decode tokens): `RK_CHECK attn mismatching_floats=0 compared_floats=49139712`; depth bench 32K, 8 tokens: 0 of 44384256. Micro (`attn_micro`, random but valid KV): output hash identical to C++ at 32K and 102K.
- Speed, first version (`bench/max_tps/attn_micro.cu`, 16 layers graph-captured, 32K): C++ 559.6 us per layer, Rust 1099 us (rustc unroll flags), 2379 us (default LLVM unrolling), 655 us (unroll threshold 2000), 763 us (macro-forced unrolling, rep2..rep8 in attn.rs). rustc/LLVM unrolling is a lottery for this register-bound kernel (168 registers, 3 blocks per SM, `.minnctapersm 3`): `.minnctapersm` 2 / 4 / 5 give 539 / 664 / 1472 us (228 / 128 / 96 registers, spills at 4 and 5). The kernel is issue and latency bound (52 GB/s of K+V at 102K), not DRAM bound.
- Root cause of the slowness (SASS): the integer fp16 conversion `f16_to_f32` for the per-position block scale has three data-dependent branches (zero/subnormal/inf), 163 BRK / 111 BRK in the Rust / C++ SASS. Every position in the K and V loops sits behind them, so the 16-position tile is cut into basic blocks and ptxas cannot issue the 16 K loads together. Replacing it with the hardware `cvt.f32.f16` (branch-free) in Rust: 432.0 us (-22.8 % vs C++).
- Attribution (port the tuning back to C++): `attention_kernel_decode_iso3<false, HW>` with `cvt.f32.f16` (`QWEN_ATTN_HWCVT=1`): **C++ 431.2 us = Rust 432.0 us** at 32K, same hash. The gain is the branch-free scale conversion, not the language. Equivalence: `tests/cuda/f16_cvt_exhaustive` (`results/rk_f16_cvt_exhaustive.txt`): all 63488 finite/inf fp16 patterns convert to identical bits; only the 2046 NaN payloads differ (a K/V block scale is a max-abs derived finite number, never NaN).
- End to end (build with `QWEN_ATTN_HWCVT=1` vs default, 3 interleaved rounds each, `results/rkh2_*`): 32K 23.059 -> 24.164 tok/s (+4.79 %), **102K 16.750 -> 18.607 tok/s (+11.09 %)**. (A first A/B showed +0.02 %: the engine binary was stale, `ninja attn_micro` does not relink `qwen38-engine`; rebuilt and repeated.)
- dn_rec (48 x 44 us, 255 registers, 2 blocks per SM so 48 blocks run in two waves): `__launch_bounds__(DH, 3)` (168 registers, 1116 B of spills): 4K decode 29.636 -> 27.786 tok/s (-6.24 %), rejected.

## E-RK5. GEMV prologue variants and DeltaNet register pressure (2026-12-02)

- GEMV T = 1 prologue (`gemv_micro 1`, 3 interleaved rounds, emulated token, `results/rk_micro_pro*.txt`): original 27.727 ms; PRO=1 division-free 27.563 (-0.59 %); **PRO=2 fused staging + block sums 27.445..27.460 (-0.95 %)**, kept as the default (`QWEN_LPG_PRO=0` restores the original, 1 = division-free); PRO=3 = PRO 2 plus the first group's 7 weight words requested before the staging barrier (hypothesis: overlap the first DRAM latency, 0.4 us per launch): 27.568 ms, worse than PRO 2 (-0.57 % vs original, +0.45 % vs PRO 2). Rejected, code removed (the extra live registers and the branch in the loop cost more than the overlap gains).
- dn_rec (DeltaNet recurrence, 48 blocks x 128 threads, 44 us per layer): 255 registers -> two blocks per SM -> 48 blocks in two waves (38 + 10). `__launch_bounds__(DH, 3)` alone spilled 1116 B and lost 6.2 % (E-RK4). Root cause of the 255 registers (ptxas, not a guess; PTX of `dn_rec_kernel`): `kn[i]` is read from shared memory in the dot loop and again in the update loop; with no store in between nvcc merges the two reads, so all 128 `kn` values stay live across the `delta` computation (128 state + 128 kn). Re-reading `kn` through a `volatile` pointer in the second loop (`dn_rec_kernel<VOL = true>`, `QWEN_DN_VOL=0` restores) gives 168 registers, 0 spills, three blocks per SM: 4K decode 29.619 -> 29.901 tok/s (+0.95 %, 3 interleaved rounds `results/dnv*`), prefill 4K 90.606 -> 91.862 (+1.4 %). `dn_rec_ab_test` (bit-identical to the reference kernel, T = 1..64) and `dn_rollback_test` pass.

## E-RK6. DeltaNet recurrence in Rust: bit-identical, 4.3 % faster in the engine than C++ at first, the cause is a compile-time constant (2026-12-02)

- Port `tools/rust_kernels/src/dnrec.rs` (`rk_dn_rec_vol` / `_plain`), op order read from `nvcc -ptx` (silu = `fma(ex2, scale, 1.0)` then `div.rn.f32`; `ms / 128 + eps` is contracted to `fma(ms, 1/128, eps)`; sqrt/rcp are `sqrt.rn` / `rcp.rn`; the `volatile` re-read of `kn` is `ld.volatile.shared`). Dispatcher: `QWEN_RUST=4` (T <= 8), check mode copies the state to a scratch first (the kernel updates it in place).
- Bit-identity: `dn_rec_ab_test` with `QWEN_RUST=4` (T = 1..8 through Rust, 64 through C++): state and output identical to the reference kernel. Real data, `QWEN_RUST=7 QWEN_RUST_CHECK=1` 4K LRU 64 tokens: `RK_CHECK dn_rec mismatching_floats=0 compared_floats=2396749824`; MTP 2 coding prompt (verify T = 3): 0 of 1814888448 (`results/rk_check_4k_all3.txt`, `rk_check_4k_mtp2_all3.txt`; gemv 0 of 261.5M / 22.1M, attn 0 of 99.9M / 226.2M).
- Registers: 255 (no VOL) -> 173 (VOL: 2 blocks per SM, no gain; micro 38.6 us) -> 168 with `.minnctapersm 3` and 36 B of spill (3 blocks per SM): micro 27.4 us per call vs C++ 25.4 us (back-to-back launches, state in L2).
- Engine, nsys per decode token at 4K (`bench/max_tps/nsys_kernels.sh`, `kernel_table.py`): dn_rec C++ original 43.9 us, C++ VOL 37.3 us, **Rust VOL 35.7 us**. A/B 4K decode (3 rounds, `results/rkc*`): C++ 30.204, Rust dn_rec +0.32 %.
- Root cause (read from the PTX, then tested): `block_sum` takes the warp count from `blockDim.x` at run time, so every one of the three block reductions per token runs a counted loop with remainder branches (`setp`, `bra` cascade visible in the PTX); the Rust port knew 128 threads = 4 warps and unrolled the four partial sums. Port back: `block_sum_c<NW>` (compile-time warp count, same left-to-right sum) in `dn_rec_kernel<VOL, CB>`: **C++ 35.1 us = faster than Rust 35.7 us**, micro T = 8 58.2 -> 52.3 us, `dn_rec_ab_test` identical. The same switch (`QWEN_DN_CB=0` restores) for `add_rmsnorm_v2_kernel<20, CB>` (256 threads): 5.6 -> 5.4 us per launch (127 per token). **The gain is the constant, not the language.**

## E-RK7. Rust kernels end to end vs the tuned C++ (2026-12-02)

- Three interleaved rounds, medians (`results/rkn*`, `results/rkc*`; A = FEAT-003 behaviour via env, B = FEAT-RK defaults, C = B with `QWEN_RUST=7 QWEN_RUST_PRO=1`), measured before the compile-time block sums: 4K 29.620 / 30.209 (+1.99 %) / 30.263 (+2.17 %); 32K 23.068 / 24.489 (+6.16 %) / 24.591 (+6.60 %); 102K 16.716 / 18.809 (+12.52 %) / 18.882 (+12.96 %) tok/s. Per component at 4K (C++ tuned = 30.204): Rust GEMV -0.17 %, Rust attention -0.12 %, Rust dn_rec +0.32 %. The lead of C over B is entirely dn_rec (E-RK6) and vanished after porting the constant back; the final table with the C++ block sums is in E-RK10.
- Reading: with the same algorithm and the same op order, ptxas turns rustc/NVPTX PTX and nvcc PTX into the same SASS-level speed (+-0.3 %); every difference found traced to a source-level choice (division-free prologue, branch-free fp16 conversion, compile-time block size) that C++ can express as well.

## E-RK8. The other Rust GPU route: rust-cuda (rustc_codegen_nvvm, NVVM 7 from CUDA 12.6) works on this machine (2026-12-02)

- Tried, because the rustc-NVPTX route needs a PTX patch step and does not give launch bounds or dynamic shared memory: Rust-GPU/rust-cuda `main`, `rust-toolchain.toml` = nightly-2026-04-02 (+ rustc-dev), `cuda_builder` with `NvvmArch::Compute61`. Obstacles, each solved without sudo (recipe `tools/rust_kernels/rustcuda_route/build.sh`): `bindgen` needs libclang (pip wheel `libclang`, `LIBCLANG_PATH`) and the gcc include dir (`BINDGEN_EXTRA_CLANG_ARGS=-I$(gcc -print-file-name=include)`); `openssl-sys` needs a dev tree (OpenSSL 3.0.15 built from source into /tmp, `OPENSSL_DIR`); linking the codegen needs `libz/libtinfo/libxml2 .so` (symlinks to the runtime `.so.N`, `LIBRARY_PATH`); the codegen loads `libnvvm.so.4` (`LD_LIBRARY_PATH=/usr/local/cuda-12.6/nvvm/lib64`); the kernel crate needs rust-cuda's `Cargo.lock` (glam 0.34 broke `cuda_std`), `#![feature(asm_experimental_arch)]`, and its own `[workspace]`. LLVM 7.1.0 is a prebuilt download. Result: PTX with `.target sm_61` natively (no patch), `dp4a` inline asm accepted (IDP.4A x1 in the probe), `cuda_std::shared::dynamic_shared_mem` for the dynamic shared memory.
- Same `gemv.rs` (`#[cuda_std::kernel]` instead of `extern "ptx-kernel"`): bit-identical on real data (`QWEN_RUST=1 QWEN_RUST_CHECK=1`: 0 of 128827392 floats, `results/rk_check_rustcuda_gemv.txt`). Speed: first build **274 ms per emulated token (10x slower)**: NVVM left the 32-word digit array `dg` in local memory (144 B stack, 40 LDL/STL in the SASS) because it does not unroll the `while` loops; forced unrolling with literal-index macros (also used by the NVPTX build now) removes the stack: 40-45 registers (C++ 61), **28.05 ms vs 27.45 ms C++ default (-2.2 % slower)**, 27.58 for rustc-NVPTX (`results/rk_micro_rustcuda_gemv.txt`, 3 interleaved pairs, spread 0.03 ms).
- Decision: rust-cuda is a working second route but no faster than rustc-NVPTX and needs a heavier toolchain; it stays a documented recipe (not built by default, nothing to commit but sources).

## E-RK9. Regression gates on the final tree (2026-12-02)

`bench/max_tps/rk_gates.sh rkf` on the exact tree of the final commit (`results/rkf_*`, summary `results/rkf_gates_summary.txt`): `scripts/sass_gate.sh` PASS (all `src/cuda/*.cu` incl. `rust_kernels.cu`, linked engine); `tools/rust_kernels/sass_gate.sh` on the Rust cubin PASS (IDP.4A x228, HFMA2/HMUL2/HADD2 x0, 9 kernels); unit tests all PASS: foundation, mt_dot, dfly2_select, loop_adapter 1360 checks, stop_filter 36, argmax 32580, ternary_ab 180/180 bit-identical, ptq1_lpg 57/57, ptq1_multi 35/35, head_argmax 1100 rows, head_topk, dn_rollback 9/9, dn_rec_ab (T = 1..64 bit-identical to the reference kernel), attn_long (131072 positions), verify_t17 32/32, f16_cvt_exhaustive; LRU 128 ids == base for no MTP, MTP 2 and adaptive MTP 2 (`cmp`); `tests/server_test.py` 66/69 (the 3 known mt_dot sampling checks) and 69/69 with `QWEN_MT_DOT=0`, identical to bd1a69b; `tests/looped_invariants.sh quick` 35 PASS, 0 FAIL; `N=256 bench/repro/repro_102k.sh` (state reused): fp32_ref, default and int8 all identical 256/256 to the expected ids (`results/rkf_repro102k_SUMMARY.md`): default 19.395 tok/s (FEAT-003: 16.991), int8 19.221 (18.885), fp32_ref 18.827. The lossy int8 (QRES) attention no longer pays at 102K: the lossless default is now faster (19.395 vs 19.221).

## E-RK10. FEAT-RK summary: what was ported, what it measured, and why (2026-12-02)

Final profile (`results/rk_profile_kernels_final.txt`, ms per decode token / share): 4K kernel sum 33.32 (was 34.21): GEMV 28.0 (84 %, 199 GB/s = 89.6 % of the 222.5 GB/s ceiling), dn_rec 1.68, attention 0.62, norms/rotations 1.4; 32K sum 39.45 (was 42.28): attention 6.65 ms (415.7 us per layer, was 541.5; 63 GB/s of K+V, was 48); 102K sum 51.76 (was 58.58): attention 18.96 ms (1185 us per layer, was 1560; **69 GB/s, was 52**, 31 % of the ceiling, still issue/latency bound).

| config (median of 3, 2 for the secondary rows) | FEAT-003 behaviour (env) | FEAT-RK default (C++) | Rust (QWEN_RUST=7) |
|---|---:|---:|---:|
| 4K decode | 29.618 | 30.353 (+2.48 %) | 30.262 (+2.18 %) |
| 32K depth decode | 23.064 | 24.651 (+6.88 %) | 24.637 (+6.82 %) |
| 102K depth decode | 16.754 | 18.897 (+12.79 %) | 18.894 (+12.77 %) |
| repro_102k N=256 default | 16.991 | 19.395 (+14.2 %) | |
| MTP 2: p512 / coding / id | 56.006 / 54.783 / 45.507 | 57.420 / 55.869 / 47.037 (+2.5 / +2.0 / +3.4 %) | |
| QRES int8 32K / 102K | 24.048 / 18.448 | 24.538 / 18.772 (+2.0 / +1.8 %) | |
| looped T = 2 4K | 22.099 | 22.591 (+2.2 %) | |
| prefill 4K / 32K (pp tok/s) | 110.30 / 87.12 | 114.45 / 88.25 (+3.8 / +1.3 %) | |
| vs bd1a69b (E-M24 base) | 28.024 / 21.967 / 16.355 | 30.353 / 24.651 / 18.897 (+8.3 / +12.2 / +15.5 %) | |

Kept as default (lossless, ids identical, every one has an env switch that restores the previous behaviour): (1) `QWEN_ATTN_HWCVT` hardware fp16 scale conversion in the decode attention (102K +11.1 %, 32K +4.8 %); (2) `QWEN_LPG_PRO` fused LPG prologue, T = 1 (-0.95 % emulated token); (3) `QWEN_DN_VOL` + `QWEN_DN_CB` dn_rec register pressure and compile-time block sums, and the same block sum in `add_rmsnorm_v2` (dn_rec 43.9 -> 35.1 us per layer = 0.42 ms per token; the VOL step alone gave 4K +0.95 %). Rejected: GEMV weight pre-issue (PRO 3), dn_rec `__launch_bounds__(DH, 3)` alone, Rust as the default for any kernel.
Rust: GEMV (T = 1, 3 variants incl. LM head), iso3 decode attention (T <= 8) and dn_rec (T <= 8) are ported (`tools/rust_kernels`), bit-identical on real data (0 mismatches of 261.5M / 99.9M / 2.40G floats at 4K, 22.1M / 226.2M / 1.81G with MTP 2), SASS gate clean, opt-in with `QWEN_RUST` + `QWEN_RUST_CUBIN`. Per kernel, Rust vs the C++ with the same tuning: GEMV 27.505 vs 27.460 ms (micro), attention 432.0 vs 431.2 us (32K) and 1228 vs 1225 us (102K), dn_rec 35.7 vs 35.1 us (engine); end to end the Rust build is 0.0 .. 0.3 % slower. **Every speed-up found while porting came from a source-level change that C++ can express (division-free prologue, branch-free fp16 conversion, a register-pressure fix, a compile-time block size); none from the language.** Rust is therefore not made default; the default kernels are the tuned C++ ones, and the Rust ports stay as a verified, documented alternative.

# FEAT-004: speculative decoding and configuration experiments (2026-12-02)

Build = branch head (FEAT-003 kept changes + FEAT-RK commits), model Ternary-Bonsai-2.5-27B-PTQ1_0, `taskset -c 0-3`, temp 0 seed 42, one GPU job at a time. GPU clocks during every config run (`results/cfg_*.clk`, 1 s poll): SM 1607 MHz steady (a few 1860-1885 MHz samples), 43 W, 64-65 C; throttle-reason bitmask 0 except one sample of 0x4 (SW power cap) and the idle sample; no thermal or HW slowdown. No sudo clock changes were made.

## E-M25. MTP sweep, 25 configs x 3 prompts (`bench/max_tps/mtp_sweep.sh f4`, `results/f4_table.txt`)

- Hypothesis: the default adaptive drafting (p_keep 0.5, p_cont 0.85, up to 4 drafts) is not the best point for every prompt; fixed steps 1/2/3, other thresholds, `--verify-t`, `--mtp-window`, `--pld 1`, `QWEN_MTP_SPARSE=1` and the Looped-Qwen3.8 heads (Q4_K_M, Q8_0) may be better.
- Command: ctx 4096, `-n 256`, prompts p512_chat (the model stops after 50 tokens, so only 13-17 cycles: too small a sample to tune on), coding_chat, id_chat, `--mtp-gguf b25_head_blk64.gguf` plus the flags of the row. Base = `--mtp-steps 0`: 29.67 / 30.10 / 30.20 tok/s.
- Lossless: **all 75 runs have ids equal to the `--mtp-steps 0` run of the same prompt** (`lossless=True` column).
- Results, tok/s (speed-up vs base), accepted/drafted:

| config | p512 (50 tok) | coding | id |
|---|---|---|---|
| default adaptive (k0.5 c0.85) | 55.54 (1.87x) 92.5 % | 54.42 (1.81x) 89.7 % | 47.80 (1.58x) 87.9 % |
| fixed 2 (E-M24 row) | 57.49 | 55.86 (1.86x) | 47.11 |
| fixed 1 / fixed 3 | 45.36 / 56.04 | 47.41 / 55.45 | 42.98 / 45.24 |
| adaptive k0.3 c0.95 | 57.77 | 54.67 | **48.91 (1.62x)** |
| adaptive k0.3 c0.70 | 53.73 | **56.56 (1.88x)** | 47.35 |
| adaptive k0.3 c0.85 | 54.54 | 55.90 | 48.37 |
| adaptive k0.7 c0.85 / c0.95 | 50.89 / 53.59 | 54.65 / 54.62 | 47.00 / 46.60 |
| `--mtp-window` 64 / 256 | 55.41 / 54.87 | 54.41 / 54.43 | 47.85 / 47.82 |
| `--verify-t` 3 / 5 (fixed 2) | 57.35 / 57.32 | 55.95 / 55.09 | 46.96 / 47.11 |
| `--pld 1` (adaptive / fixed 2) | 55.40 / 52.72 | 48.07 / 49.18 | 41.81 / 38.62 |
| `QWEN_MTP_SPARSE=1` (adaptive / fixed 2) | 55.36 / 57.37 | 54.35 / 55.85 | 47.82 / 47.13 |
| Looped head Q4_K_M / Q8_0 (fixed 2) | 46.19 / 44.13 (71 %) | 44.30 / 43.13 (64-66 %) | 36.59 / 36.18 (49-50 %) |

- Findings. (1) Best per prompt: p512 adaptive k0.3 c0.95 57.77 (+4.0 % vs default, 13 cycles), coding adaptive k0.3 c0.70 56.56 (+3.9 %), id adaptive k0.3 c0.95 48.91 (+2.3 %). The winners differ per prompt and the best-vs-default spread (2-4 %) is of the size of the draft-decision variance of a 256-token run (a different draft decision changes the cycle count by 1-3 of 70-100); the single setting with the best mean over the two long prompts is k0.3 c0.85 (+2.7 % coding, +1.2 % id, -1.8 % p512 on 50 tokens), a +1.5 % average. Below the bar for changing a default. **Default stays** (adaptive 0.5 / 0.85). (2) `--mtp-window`, `--verify-t`, `QWEN_MTP_SPARSE` change nothing beyond +-1 %. (3) `--pld 1` loses 10-20 % on chat prompts (acceptance 43-70 % vs 88-93 %: PLD candidates replace better MTP drafts). Rejected. (4) The Looped-Qwen3.8 heads (trained against another base) accept 49-71 % against 88-93 % for the Bonsai head: 20-25 % slower than no change. Rejected, as in `bench/looped_bonsai25` (#69). (5) A requantized (Q8/Q4) b25 head was not made: `inject_mtp_gguf.py --mtp-only-out` needs the BF16 safetensors of the b25 head which is not on this machine (only the already packed `b25_head_blk64.gguf`, 227.9 MiB, 15 tensors); the draft step is 0.9 s of a 5.1 s run (`mtp_draft_s` 0.899 vs `mtp_verify_s` 3.733 on coding), so even a free draft would give at most 17 %, and a lossy head would only lower acceptance. Not pursued.
- Cost split (coding, adaptive): draft 0.899 s, verify 3.733 s, rollback 0.072 s of 4.7 s: verify GEMV time (E-M23) dominates, the drafts are 19 %.

## E-M26. Multi-draft / tree at depth 1: estimate, not implemented (2026-12-02)

- Read first: E47 (spec/AGENTS/KIRO-USAGE.md) is the multi-row attention verify experiment, not a tree; its rejection reason (QRES verify at 102K, no net gain) does not decide this question. Relevant facts are the accept histograms of the sweep (`accept_hist`, accepted tokens per cycle; fixed 2): id_chat [24, 15, 67] of 106 cycles: the first draft misses in 23 % of the cycles, coding [2, 9, 79]: 2 %, p512 [0, 1, 16].
- Estimate for 2 candidates at depth 1 (top-2 of the head, one batched verify): it can only help in cycles where the first draft misses. Even if the second candidate were right in 40 % of those (generous for a head with 93-97 % top-1 acceptance on code), id_chat gains 0.4 x 24 = 10 tokens of 256 (+4 %), coding 0.4 x 2 = 1 (+0.4 %). The cost is certain: one more verify row (T 3 -> 4: 33.22 -> 41.47 ms emulated GEMV time, +25 % of the verify, E-M23) in every cycle, plus a second DeltaNet branch state (the recurrence is sequential, the two candidates need separate states, so the verify cannot be one T-row batch over a single state without per-row state forks and rollback of two paths) and tree attention masks. Expected net: loss on all three prompts. Decision: not implemented, expected gain below noise and below the cost of the extra row.

## E-M27. MTP at depth (32768; 102400 does not fit) (2026-12-02)

- 102400: with `--mtp-gguf` the plan puts the MTP block on the **CPU** ("MTP block: CPU (does not fit the VRAM budget)", arena 7233.9 MiB of 7373, prefill chunk lowered to 256); `~/qwen38-repro/prefix.state` was written without the MTP block and is refused by `--state-load` ("written by a different model or layout"). A GPU MTP at 102K is impossible in 7373 MiB (the no-MTP 102K run already needs 7261 MiB), a CPU MTP head would make every draft step a CPU matmul chain; a second 31 min prefill would not change that. Not measured, with the reason.
- 32768: state saved with the MTP head loaded (`--ctx 32768 --mtp-gguf ... --gen-mtp-steps 0`, 27896 prompt tokens, 5 m 48 s, 6866 MiB), then `--state-load`, 128 tokens of the continuation prompt, `results/f4_d32k_*.json`:

| attention | no MTP | MTP fixed 2 (acc) | MTP adaptive (acc) |
|---|---:|---:|---:|
| FP32 (default) | 25.880 | 31.393 (75/106 = 70.8 %) | 32.034 (73/88 = 83.0 %) |
| `QWEN_ATTN_I8=1` | 25.889 | 31.463 (76/106) | 32.115 (77/90) |

  MTP at 28K depth: 1.24x. QRES changes the output (ids differ from FP32 from token 13 on), its speed is the same here (+0.03 %): at 28K the attention is not the limiter (+2 % in the depth bench at 32768).
- ids: MTP ids differ from the no-MTP ids at token 98 (FP32) and token 104 (QRES). Cause: verify rows go through a different attention/GEMV T path than T = 1 and two logits are within float rounding. This is **not caused by the branch**: `build_base` (bd1a69b) on the same state gives MTP ids == branch MTP ids and no-MTP ids == branch no-MTP ids (`f4_d32k_basebuild_*`), and base MTP != base no-MTP. At 4K depth all 75 runs are exactly lossless. Base build at 28K: 23.27 no MTP / 26.92 MTP 2; branch 25.88 / 31.39 (+11.2 % / +16.6 %).

## E-M28. Configuration sweep, 4K decode and adaptive MTP (`bench/max_tps/cfg_sweep.sh`, `results/cfg_table.txt`) (2026-12-02)

- LRU prompt, 128 tokens, 2 rounds per config, default = `--cuda-graph 1`, `--threads` default, kv iso3, `taskset -c 0-3`. Core layout: 4 cores x 2 threads, siblings (0,4); 0-3 are four different cores.

| config | tok/s (2 runs) | vs def | ids |
|---|---|---:|---|
| default (first runs of the sweep, GPU still cold) | 30.124 / 30.308 | 1.000 | |
| `--cuda-graph 0` | 30.218 / 30.486 | +0.4 % | equal |
| `--kv f32` | 30.670 / 30.684 | +1.5 % | **differ** (not lossless) |
| `--threads` 1 / 2 / 8 | 30.330 / 30.339 / 30.350 | +0.4 % | equal |
| CPUs 0,2,4,6 / 0-7 / 0 only | 30.356 / 30.355 / 30.343 | +0.4 % | equal |
| `--stream-min-t 0` / `--pin-stream 0` | 30.319 / 30.362 | +0.4 % | equal |
| `--gpu-head 0` | 4.450 / 4.466 | 0.148x | equal |
| MTP default / `--cuda-graph 0` | 49.88 / 50.09 vs 50.69 / 50.74 | +1.4 % | equal |
| MTP `--threads 1` / CPUs 0,2,4,6 | 50.09-50.13 / 50.07-50.16 | +0.2 % | equal |

- Reading: everything that does not touch the GPU path (threads, pinning, sibling choice, stream settings; all layers are on the GPU so streaming options are inert) is equal to the 0.05 % spread; the "+0.4 %" of all later runs over the first default runs is GPU warm-up of the first two jobs, not a setting. `--gpu-head 0` puts the 1 MB-per-token logits matmul on the CPU: 6.8x slower. `--kv f32` fits at 4K and is 1.5 % faster but not lossless (and 4x KV bytes), opt-in only. Prefill `--tmax` 128..1024 was swept in E-M19 (flat).
- `--cuda-graph 0` with MTP, A/B interleaved, 3 rounds, adaptive MTP (`results/f4_graph*`): coding 54.42 / 54.60 / 54.49 -> **54.98 / 54.87 / 54.82 (+0.71 %)**, id 47.85 / 47.88 / 47.84 -> **48.16 / 48.09 / 48.08 (+0.54 %)**, ids equal in all 12 runs. Spread within a config 0.1-0.2 %, so the gain is real but tiny (a batch of 2-5 tokens replays a per-T graph, the eager path is slightly faster at those widths). Decision: default **not** changed (no-MTP T = 1 is unchanged, depth and server behaviour with graphs off were not re-verified); `--cuda-graph 0` recommended as a free opt-in with MTP.

## E-M29. Looped T = 2 at 4K and MTP + loop regression row (2026-12-02)

- `--loop-passes 2 --loop-adapter v3.1`, LRU prompt, 128 tokens, 3 runs: **22.566 / 22.546 / 22.634 tok/s (mean 22.582)** (bd1a69b 21.175, E-M24 22.026: +6.6 % over base). Regression row with the Bonsai head (`--mtp-gguf`, adaptive): 40.376 tok/s, 85/100 drafts accepted, ids equal to the no-MTP looped run.
- Gates: `ids_run.sh` ids of build (`--mtp-steps 0`), build with MTP, and `build_base` all `cmp` equal (`results/f4_ids_{nomtp,mtp,base}.txt`); `tests/looped_invariants.sh quick`: 0 failed.

## E-M30. FEAT-004 summary

No default changed: every candidate was either inside noise (thresholds, window, verify-t, sparse, threads, pinning), lossy (kv f32, QRES, other-model heads), or a loss (PLD, other heads, CPU head). Recommended opt-ins: `--cuda-graph 0` with MTP (+0.5-0.7 %, lossless), per-prompt thresholds k0.3/c0.95 for id-style prompts (+2.3 %, single prompt). Not implemented with reasons: tree/multi-draft (E-M26), MTP at 102K (E-M27), requantized b25 head (E-M25 point 5). Tables: `bench/max_tps/results/f4_table.txt`, `cfg_table.txt`.


# FEAT-005: final after-run, regression, RESULTS.md (2026-12-02)

## E-M31. Clean rebuild and final after-run (`bench/max_tps/run.sh final all`, `results/final_*`)

- Hypothesis: the branch head (FEAT-003 + FEAT-RK + FEAT-004 commits, c536b0c) is faster than bd1a69b at every config with the same harness, same prompts, same VRAM, and the numbers match the FEAT-RK/FEAT-004 interleaved measurements.
- Action: `ninja -C build clean && taskset -c 0-3 ninja -C build -j4` (125 steps, ok), then `bench/max_tps/run.sh final all` (noise x3, depth 32768/102400, prefill 4K/32K, MTP 3 prompts, QRES, looped T=2), one GPU job at a time. Then the same harness with `EXTRA_ENV="QWEN_RUST=7 QWEN_RUST_CUBIN=.../rk.cubin QWEN_RUST_PRO=1"` as tag `finalrust`.
- Numbers (`results/final_summary.txt`, `results/finalrust_summary.txt`, medians for 4K): 4K 30.352 (base 28.024, +8.31 %), 32K 24.624 (+12.09 %), 102K 18.758 (+14.69 %), MTP 2 p512/coding/id 57.276 / 55.789 / 47.039 (+17.1 / +17.0 / +17.2 %), looped T=2 22.639 (+6.91 %), prefill 4K 115.75 (+5.2 %), 32K 90.30 (+2.8 %), QRES 32K / 102K 24.534 / 18.776; peak VRAM unchanged from base (max 7261 MiB at 102K, cap 7373). Rust opt-in (`QWEN_RUST=7`): 30.238 / 24.608 / 18.903, MTP 57.154 / 55.684 / 46.977: within -0.4 .. +0.8 % of C++, i.e. noise (single 102K run +0.77 % against FEAT-RK median -0.02 %).
- Regression (`rk_gates.sh final`, `results/final_gates_summary.txt`): SASS gate PASS, 16 unit executables PASS, ids no MTP / MTP 2 / adaptive MTP 2 == base, server_test 66/69 (the 3 known mt_dot checks) and 69/69 with `QWEN_MT_DOT=0`, looped_invariants quick 0 failed. `repro_102k.sh N=256`: default 19.389, int8 19.200, fp32_ref 18.545 tok/s, ids identical 256/256 to the expected ids (`results/final_repro102k_SUMMARY.md`). Rust: ids no MTP and MTP 2 == base, RK_CHECK 0 mismatches (527007744 gemv, 201314304 attn, 4831543296 dn_rec floats), 102K repro identical 256/256 (default 19.330, `results/finalrust_repro102k_SUMMARY.md`).
- Failure: the first `rk_gates.sh final` run stopped with "GPU busy" right after the SASS gate. Cause: a leftover compute process held the GPU for a moment (none listed a minute later); the rerun passed. Not a code failure.
- Decision: no default changes in FEAT-005. Table and conclusions in `bench/max_tps/RESULTS.md`. Docs (README, docs/STATUS.md 102K and 4K rows, KIRO-USAGE pointer) updated only with numbers measured here.

## E-INT1: cross-FEAT integration verification at 3df1763 (convergence iteration 1)
Hypothesis: the FEAT-001..005/RK commits compose without seams. Action: `ninja -C build -j4` (no work, build is HEAD), `bench/max_tps/rk_gates.sh int1`, `WORK=~/qwen38-repro-int N=256 bench/repro/repro_102k.sh` (fresh prefill, 31 min).
Result (files results/int1_*): SASS gate PASS (IDP.4A x12617, zero HFMA2/HMUL2/HADD2); 16 unit executables PASS; ids no-MTP, MTP 2 and adaptive MTP 2 identical to bd1a69b ids (base_ids_*); server_test 66/69 (3 mt_dot failures, same as base) and 69/69 with QWEN_MT_DOT=0; looped_invariants quick 0 failed; repro_102k N=256: fp32_ref, default and int8 all identical 256/256 to expected ids, 19.33 tok/s default (int1_repro102k_SUMMARY.md).
Decision: no seams found, no code change.

## E-M32 rebase onto exp/looped-bonsai25 e6a285f, final gates (30 Nov 2026)
Rebase of the 17 branch commits onto e6a285f: the base tip differs from bd1a69b only by docs under .agents/tasks/looped-engine, so no engine source changed and the E-M31 tables stay valid. Clean-tree ninja -j4 build, then results/rebased_gates_summary.txt: sass_gate PASS, 16 unit executables PASS, ids nomtp / mtp2 / adaptive mtp2 cmp-equal to bd1a69b ids, server_test 66/69 (the same 3 mt_dot failures; main 9246700 gives 65/69, E-M-main entry above), QWEN_MT_DOT=0 69/69, looped_invariants quick 0 failed, N=256 repro_102k default 19.366 / fp32_ref 18.424 / int8 19.158 tok/s, ids identical 256/256 in all three (E-M31 default: 19.389).
Rust verdict (numbers in RESULTS.md): Rust opt-in is within -0.38 .. +0.77 % of C++ at every config (4K 30.238 vs 30.352, 32K 24.608 vs 24.624, 102K 18.903 vs 18.758 tok/s, MTP 2 -0.1 .. -0.2 %). Rust is kept in-tree as opt-in tooling only (tools/rust_host, tools/rust_kernels, QWEN_RUST), documented; every gain it found is ported to C++ and is default. Gain over bd1a69b is from C++ changes: 4K 28.024 -> 30.352 (+8.3 %), 32K +12.1 %, 102K +14.7 %, MTP 2 +17 %.
