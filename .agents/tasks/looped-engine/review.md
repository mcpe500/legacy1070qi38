# Looped Bonsai 2.5 engine path (--loop-passes N)

The change adds a looped Ternary Bonsai 2.5 path to qwen38-engine. It has an adapter loader, FP32 CUDA ops, GpuLayers integration with per-pass caches, CLI and planner refusals, and an MLX-CPU oracle with Tier A, B and C tests. It also has measured speed, VRAM and quality tables. The default path (`--loop-passes 1`) is bit-identical to the base: 128/128 ids match with MTP on and off, in the final and the integration regression. Watch for: looping is worse than T=1 on the quality fallback. That is reported honestly and the default stays T=1 (confirmed, not blocking).

**Verdict**: APPROVED

## High-level view

Hard rules hold. The new code has no half or bf16 types (diff grep). No models, gguf, safetensors or cubin files are added, and no new logs are committed. The only added log-like files are results/*.txt, which are evidence. The untracked mlx wheel is not staged. There is no push, and the local branch is ahead only. The no-allocation-in-token-loop rule is covered by the alloc_guard check at T=2 and T=3. `tap_dev` allocates a vector, but it runs only when the test tap is set. The SASS gate passes.

Plan done-checks all have recorded evidence:
- T=1 identity: `--loop-passes 1` and `--loop-passes 3 --loop-active 1`, with default flags and `--mtp-steps 0`, all give ids equal to base.
- Oracle: Tier A passes 416 cases (worst rel 2.7e-6). Tier B passes 1610 checks (worst rel 1e-6), against the plan tolerances of 2e-5 for ops and 1e-4 for glue.
- Per-pass caches: cached equals one-shot prefill, with 30 checks per adapter at passes 1..3.
- State save/load: round trip works, and base, T=2 and T=3 states are refused across engines.
- MTP lossless: replay and Generator tests inside one engine pass at passes 1..3.
- Rollback: 18 checks per adapter.
- Chunk size invariance: covered by the cached/chunk/batch invariants.
- VRAM refusal: ctx 110000 is refused with "largest context that fits: 86016", and `--fit-ctx-for-gpu-head` lowers it.
- Measured tables exist in results/*.json and EXPERIMENT-LOG.md.
- Hard-18: the data is not in the reference script, so the AIME-2024 first-18 fallback is justified and logged.

The CLI-level MTP divergence at token 48 was traced to different verify_t between two CLI engines. The same flip occurs between two no-MTP runs, so it is not a looped bug. Same-engine losslessness is tested.

## Issues (non-blocking, informational)

1. **Quality fallback** (confirmed): the AIME-24 numbers (T=1 9/18, T=2 7, T=3 5) come with 12-13 of 18 answers hitting the token cap. The data is weak evidence, but the conclusion (keep T=1 default) is safe.
2. **Stray untracked wheel** (confirmed): `qwen38-engine/mlx-0.32.5-*.whl` is untracked. Do not `git add` it. Delete it or gitignore it before any commit that uses `-A`.
3. **server_test.py edit** (confirmed): the pld_max test was changed from 9 to 17 and 0. This is a justified fix of a stale test (kPldMax is 16), and the change is documented.
4. **server_test.py 65/69** (confirmed): 4 failures remain (3 documented mt_dot checks and a stale one); the same 4 fail on the base (base_tests.txt).
