# Implementation Plan: max-tps (Bonsai 2.5 27B, GTX 1070 Ti, incl. Rust)

Worktree: /home/user/kiroween-2026/legacy1070qi38/.worktrees/max-tps (branch exp/max-tps-rust, base bd1a69b). Engine: qwen38-engine/.
Full step lists: features/FEAT-001..005.json; shared context: context.json. Build: `rtk err ninja -C build -j4`. Every GPU run: nvidia-smi compute-apps empty, no llama-server, `taskset -c 0-3`, temp 0 seed 42.

- [ ] 1. FEAT-001 Baseline. Log file bench/max_tps/EXPERIMENT-LOG.md + KIRO-USAGE pointer; build bd1a69b as build_base and branch as build; write bench/max_tps/run.sh; run all baseline configs (decode/prefill 4096/32768/102400, MTP, QRES, looped T=2, VRAM) 3x at 4K for noise; save base ids; server_test.py on base (66/69, 69/69 with QWEN_MT_DOT=0) and on main 9246700 (do the 3 mt_dot checks fail there?); repro_102k N=256.
      Verify: sass_gate.sh PASS; result files exist under bench/max_tps/results; 28.01 tok/s reproduced at 4K.
- [ ] 2. FEAT-002 Rust. Install rustup user-local; measure host share per token with nsys + engine timers (4K, 4K+MTP, 102K); Rust FFI/cudarc host driver, Rust sampler/tokenizer microbench vs C++ with identical ids; head-to-head table; keep tools/rust_host only if useful.
      Verify: cargo build --release -j 4; ids equal; numbers in results/rust_vs_cpp.txt.
- [ ] 3. FEAT-003 Kernels/graph/prefill. nsys/ncu profile, then sweep existing QWEN_PTQ1_* switches, GEMV loads/tiles, LM head, fusion, graph coverage, attention at depth, prefill chunking; keep only lossless wins beyond noise.
      Verify: sass_gate.sh, unit tests, ids_run.sh cmp vs base, run.sh A/B.
- [ ] 4. FEAT-004 Speculative + config. MTP steps/adaptive grid, draft head quant, multi-draft feasibility, MTP at depth with QRES, chunk/KV/graph/threads/clock config, looped T=2 re-measure.
      Verify: ids equal to --mtp-steps 0; looped_invariants quick.
- [ ] 5. FEAT-005 Final. After-run, RESULTS.md table before/after, full regression, docs, no forbidden files.
- [ ] 6. Convergence loop (fixer + reviewer), then finalize loop and PR step (kept from existing workflow).

## Digest
Verified in exploration: no cargo/rustc installed but network OK (sh.rustup.rs returns 200); nsys/ncu/nvprof at /usr/local/cuda-12.6/bin; 8 logical CPUs; CUDA graph in src/cuda/gpu_layers.cu:1076-1084 (flag --cuda-graph, engine.cpp:265); decode_tok_s printed at src/engine/main.cpp:502; existing harness templates bench/looped_bonsai25/{run_loop.sh,ids_run.sh,run_mtp_race.sh}; repro bench/repro/repro_102k.sh (needs ~/qwen38-repro, absent now, 31 min prefill); /tmp/lru_prompt.txt exists; MTP head ~/kiro-tmp/bonsai25/b25_head_blk64.gguf exists. Existing env switches: QWEN_ATTN_I8, FUSE_NORM, ROT_V2, PTQ1_{TILE,BPS*,R1,R3,RV,FAST,DEC,PREFILL_LPG,LPG_GA}, MTP_SPARSE, ATTN_DEC, ATTN_HPW, MT_DOT. Not run by planner (GPU/time): no builds or tests executed.
