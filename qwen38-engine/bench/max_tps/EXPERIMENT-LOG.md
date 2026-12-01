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
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_SRC=/home/user/llama.cpp -DLLAMA_BUILD=/home/user/llama.cpp/build-iso3`, same for `build/`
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
