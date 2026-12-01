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
