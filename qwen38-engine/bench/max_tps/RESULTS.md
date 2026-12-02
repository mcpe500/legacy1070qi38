# max-tps: before / after results (branch exp/max-tps-rust)

Model Ternary-Bonsai-2.5-27B-PTQ1_0, GTX 1070 Ti, `taskset -c 0-3`, temp 0, seed 42, `--gpu-layers auto`, one GPU job at a time, same harness (`bench/max_tps/run.sh`) and same prompts for both builds.
**Before** = bd1a69b (`build_base`, tag `base`). **After** = clean rebuild of the branch head c536b0c (`ninja -C build clean && ninja -j4`, tag `final`, C++ defaults). **Rust** = same build with `QWEN_RUST=7 QWEN_RUST_PRO=1 QWEN_RUST_CUBIN=tools/rust_kernels/out/rk.cubin` (tag `finalrust`, opt-in, one `run.sh all` pass).
Every number below is read from the `.json` / summary files in `bench/max_tps/results/` (`base_summary.txt`, `final_summary.txt`, `finalrust_summary.txt`). Peak VRAM is the 0.25 s `nvidia-smi` poll; the cap is 7373 MiB (maximum seen: 7261 MiB at 102K).
Run-to-run spread of one config is 0.1-0.3 %; single-run rows (depth, MTP, prefill, QRES, looped) carry about +-0.5 % (prefill +-3 %), so the Rust-vs-C++ column is noise except where stated.

## Decode and prefill: before vs after

| config | base bd1a69b | final (C++ default) | delta | Rust opt-in (QWEN_RUST=7) | Rust vs C++ | VRAM MiB base/final/Rust | source files |
|---|---:|---:|---:|---:|---:|---|---|
| 4K decode, no MTP (median of 3) | 28.024 | 30.352 | +8.31 % | 30.238 | -0.38 % | 6037/6037/6037 | `results/base_/final_/finalrust_dec4k_r1..3.json` |
| 32K depth decode | 21.967 | 24.624 | +12.09 % | 24.608 | -0.07 % | 6395/6395/6395 | `results/base_/final_/finalrust_depth32768.json` |
| 102K depth decode | 16.355 | 18.758 | +14.69 % | 18.903 | +0.77 % | 7261/7261/7261 | `results/base_/final_/finalrust_depth102400.json` |
| MTP 2 p512 | 48.917 | 57.276 | +17.09 % | 57.154 | -0.21 % | 6499/6499/6499 | `results/base_/final_/finalrust_mtp_p512_chat_mtp.json` |
| MTP 2 coding | 47.699 | 55.789 | +16.96 % | 55.684 | -0.19 % | 6499/6499/6499 | `results/base_/final_/finalrust_mtp_coding_chat_mtp.json` |
| MTP 2 id | 40.123 | 47.039 | +17.24 % | 46.977 | -0.13 % | 6499/6499/6499 | `results/base_/final_/finalrust_mtp_id_chat_mtp.json` |
| no-MTP decode p512 prompt (256 tok) | 26.992 | 29.608 | +9.69 % | 29.517 | -0.31 % | 6037/6037/6037 | `results/base_/final_/finalrust_mtp_p512_chat_base.json` |
| no-MTP decode coding | 27.792 | 30.090 | +8.27 % | 30.014 | -0.25 % | 6037/6037/6037 | `results/base_/final_/finalrust_mtp_coding_chat_base.json` |
| no-MTP decode id | 27.417 | 30.135 | +9.91 % | 30.073 | -0.20 % | 6037/6037/6037 | `results/base_/final_/finalrust_mtp_id_chat_base.json` |
| QRES int8 32K (lossy, opt-in) | 23.336 | 24.534 | +5.14 % | 24.469 | -0.27 % | 6395/6395/6395 | `results/base_/final_/finalrust_qres_depth32768.json` |
| QRES int8 102K (lossy, opt-in) | 18.069 | 18.776 | +3.92 % | 18.739 | -0.20 % | 7261/7261/7261 | `results/base_/final_/finalrust_qres_depth102400.json` |
| looped T=2 4K | 21.175 | 22.639 | +6.91 % | 22.598 | -0.18 % | 6373/6371/6371 | `results/base_/final_/finalrust_looped_T2_4k.json` |
| prefill 4K (pp tok/s) | 110.048 | 115.754 | +5.19 % | 116.329 | +0.50 % | 6037/6037/6037 | `results/base_/final_/finalrust_prefill4k.json` |
| prefill 32K (pp tok/s) | 87.827 | 90.303 | +2.82 % | 90.457 | +0.17 % | 6395/6395/6395 | `results/base_/final_/finalrust_prefill32k.json` |

Notes: depth rows are `--depth-bench N -n 32` (decode at 32768 / 102400 positions). MTP rows use the Bonsai head (`b25_head_blk64.gguf`), fixed 2 drafts, `--mtp-adaptive 0`, 256 tokens; MTP ids are identical to the no-MTP ids. QRES (`QWEN_ATTN_I8=1`) is lossy and stays opt-in; at 102K the lossless default (18.758) is now as fast as QRES (18.776). The depth base build is about 1.6 % slower for a host-argmax codegen reason in `main.cpp` (E-M9), so depth deltas contain about 1.6 % of that. Prefill 102400 (101957 tokens, about 31 min) was not repeated: no prefill kernel (T > 5) was changed except by the shared switches measured at 4K / 32K above, and the reproduction run reuses the prefilled state; the last measured value is 55.4 tok/s (README, E45).

## 102K reproduction (`N=256 bench/repro/repro_102k.sh`, prefilled state reused)

| config | base bd1a69b (E-M24 `base`) | final C++ | Rust opt-in | ids vs expected |
|---|---:|---:|---:|---|
| fp32_ref | 16.04 (README, reference machine) | 18.545 | 18.835 | identical 256/256 |
| default | 16.413 | **19.389** (+18.1 %) | 19.330 | identical 256/256 |
| int8 (QRES) | 18.198 | 19.200 (+5.5 %) | 19.131 | identical 256/256 |

Files: `results/final_repro102k_SUMMARY.md`, `results/finalrust_repro102k_SUMMARY.md`; base values from `results/new_repro102k_SUMMARY.md` (E-M24 table, base column of E-M24 text). Ids of all three configs are identical to `bench/repro/expected_ids_102k.json` and to each other.

## Rust

The user asked to try Rust everywhere it might help. Four Rust items, all measured:

| item | what | result | decision |
|---|---|---|---|
| host loop, sampler, tokenizer (`tools/rust_host`, FEAT-002, E-M8..E-M11) | Rust decode loop around the same engine objects, tokenizer and sampler ports, ids bit-identical | 4K C++ 28.017 vs Rust 28.031 (+0.05 %), 32K -0.13 %, 102K -0.09 %; Rust AVX2 argmax +0.26..+0.43 % (the same two-pass AVX2 argmax in C++ gives it too); tokenizer 25-30 % faster but irrelevant (0.13 s against a 1862 s prefill) | opt-in tool only; the AVX2 argmax was ported to C++ (default) |
| Rust T=1 LPG GEMV (`tools/rust_kernels`, rustc NVPTX, E-RK3) | bit-identical, 0 of 261554176 floats (4K), 0 of 527007744 in the final regression | micro 27.576 ms vs 27.727 ms C++ original (-0.5 %); the gain was the division-free prologue, ported back to C++ (27.445 ms, `QWEN_LPG_PRO`, default) | Rust opt-in, C++ default |
| Rust iso3 decode attention (E-RK4) | bit-identical, 0 of 201314304 floats (final regression) | first port 1.4-4x slower, then branch-free hardware fp16 conversion: 432.0 us vs 559.2 us (32K), 1228 vs 1611 us (102K); the same change in C++ (`QWEN_ATTN_HWCVT`) gives 431.2 / 1224.8 us; end to end 32K +4.8 %, 102K +11.1 % | C++ HWCVT default, Rust opt-in |
| Rust dn_rec (E-RK6) | bit-identical, 0 of 4831543296 floats (final regression) | engine 35.7 us vs 43.9 us C++ original; ported back (`QWEN_DN_VOL`, `QWEN_DN_CB`, default) C++ 35.1 us | C++ default, Rust opt-in |
| rust-cuda route (E-RK8) | rustc_codegen_nvvm works on sm_61 after toolchain fixes, GEMV bit-identical | 28.05 ms vs 27.45 ms C++ (-2.2 %) | recipe only (`tools/rust_kernels/rustcuda_route`) |

End to end in this final run (table above): Rust opt-in is within -0.4 .. +0.8 % of the C++ default at every config (4K -0.38 %, 32K -0.07 %, 102K +0.77 % single run, MTP -0.1 .. -0.2 %); the FEAT-RK interleaved medians of 3 gave 4K -0.30 %, 32K -0.06 %, 102K -0.02 % (E-RK10). Conclusion (E-RK10): with the same algorithm and tuning, Rust equals C++ within +-0.3 %, because `ptxas` produces the SASS in both cases. Every speed-up the Rust ports uncovered came from a source-level change that C++ also expresses, and those changes are the defaults now. Rust is **not** the default for any kernel; it needs a nightly toolchain and a PTX patch step. SASS gate on the Rust cubin: IDP.4A x228, HFMA2/HMUL2/HADD2 x0.
Rust regression (`QWEN_RUST=7`): LRU ids no MTP and MTP 2 equal base ids (`results/finalrust_ids_*.txt`); `QWEN_RUST_CHECK=1` shadow compare 0 mismatches in 527007744 (gemv), 201314304 (attn), 4831543296 (dn_rec) floats (`results/finalrust_rk_check.txt`); 102K repro ids identical 256/256 in all three configs.

## Kept (default on, lossless, env switch restores bd1a69b behaviour)

| change | gain | source |
|---|---|---|
| greedy argmax and draft probability on the device (`QWEN_GPU_ARGMAX`); PCIe link is x1, the 1 MB logits copy cost 1.2 ms per token | +3.8 % no MTP, MTP 2 +12.7 %, adaptive +17..19 % | E-M20, E-M21 |
| T=1 GEMV 3 blocks/SM + one launch for GEMVs sharing an input (`QWEN_PTQ1_BPS3`, `QWEN_FUSE_GEMV`) | 4K +1.33 % | E-M13, E-M14 |
| AVX2 first-maximum host argmax (`QWEN_ARGMAX_SCALAR`) | +0.37 % | E-M16 |
| hardware fp16 scale conversion in decode attention (`QWEN_ATTN_HWCVT`) | 102K +11.1 %, 32K +4.8 % | E-RK4 |
| fused LPG prologue (`QWEN_LPG_PRO`) | -0.95 % emulated token | E-RK3, E-RK5 |
| dn_rec 168 registers / 3 blocks per SM and compile-time block sums (`QWEN_DN_VOL`, `QWEN_DN_CB`) | dn_rec 43.9 -> 35.1 us per layer, 4K +0.95 % | E-RK5, E-RK6 |

## Rejected or opt-in only, with reason

- Rust as default for any kernel or the host: equal to C++ within noise, heavier toolchain (E-M11, E-RK10).
- silu folded into the ffn_down rotation (+0.03 %), 16-byte wide weight loads (-0.6 %), graph branch for alpha/beta (-0.12 %), weight prefetch / pre-issue (no gain beyond occupancy; PRO 3 +0.45 % worse than PRO 2), partial activation staging at T >= 3, exact-I2F prefill, prefill chunk 128..1024 and `QWEN_PTQ1_PREFILL_LPG` / `TILE` (flat or worse): E-M15, E-M17, E-M18, E-M19, E-M23, E-RK5.
- dn_rec `__launch_bounds__(DH,3)` alone (-6.2 %, spills); attention min blocks 2/4/5 (slower); rust-cuda as primary route (-2.2 %).
- FEAT-004 speculative / config sweep (E-M25..E-M30): no default changed. MTP sweep of 25 configs x 3 prompts lossless at 4K, tree / multi-draft not implemented (expected net loss, E-M26), MTP at 102K impossible in 7373 MiB (E-M27), at 28K depth MTP 1.24x. `--cuda-graph 0` with MTP +0.5..0.7 % (opt-in recommendation), `--kv f32` +1.5 % but not lossless, `--gpu-head 0` 6.8x slower, threads / pinning / sibling choice equal within 0.05 %. PLD and other-model heads lost.
- QRES int8 attention stays opt-in (lossy); at 102K it no longer pays against the tuned lossless default.

## Regression (final tree, `bench/max_tps/rk_gates.sh final` -> `results/final_gates_summary.txt`)

- `scripts/sass_gate.sh` PASS (`results/final_sass_gate.txt`), Rust cubin gate PASS (`results/rk_rust_sass_gate.txt`, same cubin and sources as at FEAT-RK).
- Unit executables, all PASS (`results/final_unit_*.txt`): foundation, mt_dot, dfly2_select, loop_adapter (1360 checks), stop_filter (36), argmax (32580), ternary_ab 180/180 bit-identical, ptq1_lpg 57/57, ptq1_multi 35/35, head_argmax (1100 rows), head_topk, dn_rollback 9/9, dn_rec_ab, attn_long (131072), verify_t17 32/32, f16_cvt_exhaustive.
- LRU 128-token ids: no MTP, MTP 2 and adaptive MTP 2 are `cmp`-equal to the bd1a69b ids (`results/final_ids_*.txt` vs `results/base_ids_*.txt`).
- `tests/server_test.py`: 66/69, the 3 failures are the pre-existing mt_dot sampling checks (same three as bd1a69b); with `QWEN_MT_DOT=0` 69/69 (`results/final_server_test*.txt`).
- `tests/looped_invariants.sh quick`: 0 failed (`results/final_looped_invariants_quick.txt`). Looped T=2 4K 22.639 tok/s (base 21.175).
- `N=256 bench/repro/repro_102k.sh`: default, fp32_ref and int8 identical 256/256 to the expected ids.
- First `rk_gates.sh` attempt printed `GPU busy` right after the SASS gate (a transient compute process, nothing running afterwards); the rerun passed everything.

Research chain: `bench/max_tps/EXPERIMENT-LOG.md` (E-M1..E-M31, E-RK1..E-RK10).
