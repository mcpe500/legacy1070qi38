# WebUI finish note and the server max_tokens clamp — EXPERIMENT-LOG (branch `feat/wip-user-webui-clamp`)

Port of the local WIP commit `dc2989d` ("WebUI finish-note, server max_tokens clamp, tests") onto `origin/main`
`9246700`, plus the pieces that were stale in the WIP. Format: hypothesis → action (the actual command/build) →
measured numbers → decision. Numbers only from the result files in `results/` or unfiltered `rtk bypass` output
(Hard rule 10). Every entry names its evidence source.

Base: `origin/main` 9246700. Worktree: `.worktrees/wip-user`. Model for the GPU test:
`~/models/27b/Qwen3.8-27B-UD-Q4_K_M.gguf`. Every GPU run: `scripts/gpu_isolate.sh` (VRAM budget 7373 MiB),
`taskset -c 0-3`, `CUDA_VISIBLE_DEVICES=0`, temperature 0, seed 42.

## E-W1. Which parts of the WIP are still needed (2026-12-01)

**Hypothesis.** The WIP commit `dc2989d` (16 Nov) was written against an older `main`. Its five engine-side hunks split
into two groups: the WebUI and server telemetry work, and a raise of the context ceiling. The second group is dead now
because `main` already carries a much higher ceiling.

**Action.** Read the WIP diff (`git show dc2989d`) and compared it with `origin/main`.

**Measured.** The WIP touched 8 files:
- `webui/index.html`, `src/engine/server.cpp`, `tests/webui_test.py`, `tests/server_test.py`, `scripts/serve.sh` — still
  needed: the finish note, the `max_tokens` clamp report, the `CTX=` environment variable and their tests.
- `src/engine/engine.cpp`, `src/engine/engine.hpp`, `src/cuda/gpu_layers.cu` — stale: they raised the hard context limit
  from 4096 to 8192 (`kMaxCtxStack`, the `ctx_max > 4096` guard). `origin/main` already allows 8192 for the Qwen path and
  131072 for the Ternary Bonsai path (`kMaxCtxQwen` / `kMaxCtxTernary`), so applying the WIP hunks would have lowered the
  Bonsai ceiling.

**Decision.** Port the five live files; drop the three stale files. `scripts/serve.sh` keeps the `CTX=` variable but the
comment now states the real per-path limits (Qwen 8192, Bonsai ternary up to 131072).

## E-W2. The finish note and the clamp report

**Hypothesis.** A reply that stops with `finish_reason = length` looks like a crash in the WebUI: the answer just ends and
the user cannot tell whether the context filled up or the model stopped on its own. The server already clamps `max_tokens`
to the room left in the context, but it never told the client about it.

**Action.**
- `src/engine/server.cpp`: `stats_of` takes the requested and the effective `max_tokens` and puts both into `x_stats` as
  `max_tokens_requested` and `max_tokens_effective`. The effective value is the same clamp the generator applies
  (`ctx_max - prompt - 1`), so the two call sites (non-stream answer, final stream chunk) report it.
- `webui/index.html`: new `finishNote(finish, x)` builds the status line ("stopped: context full - generated N tokens
  (asked for X, clamped to Y), context Z"); it returns `null` for a normal stop, so a clean reply stays silent. The WebUI
  also reads `meta.n_ctx` from `/v1/models` and caps the `max_tokens` input at `n_ctx - 1`.
- `tests/webui_test.py`: 5 new headless checks for `finishNote` (normal stop silent, abort silent, length without stats,
  length with clamp details, no clamp mention when nothing was clamped).
- `tests/server_test.py`: the telemetry field list now includes the two new keys, and one check asserts
  `max_tokens_requested == max_tokens_effective == 12` for a `max_tokens=12` request.

**Measured.** `CUDA_VISIBLE_DEVICES="" python3 tests/webui_test.py` → `result: PASS (0 failed)`, 66 checks, of which the
5 `finishNote` checks pass (`results/webui_test.txt`). Build: `cmake -DCMAKE_BUILD_TYPE=Release
-DCMAKE_CUDA_ARCHITECTURES=61` then `ninja -C build -j4` → exit 0; the embedded `build/webui_index.cpp` contains the new
`finishNote` (hex `0x66,0x69,0x6e,0x69,0x73,0x68,0x4e,0x6f,0x74,0x65`).

**Decision.** Keep. The server side is a pure reporting addition: the clamp itself was already there, only the numbers
are new.

## E-W3. Server test on the GPU (blocked, then run)

**Hypothesis.** The server change must not disturb the existing server behaviour: the whole `server_test.py` suite has to
pass exactly as on `main` (69 of 69 with `QWEN_MT_DOT=0`).

**Action (first attempt, 2026-12-01 ~18:45 UTC).**
`scripts/gpu_isolate.sh -- taskset -c 0-3 env CUDA_VISIBLE_DEVICES=0 QWEN_MT_DOT=0 python3 tests/server_test.py`
in `.worktrees/wip-user/qwen38-engine`.

**Measured.** Exit 3, no test ran:
`gpu_isolate: refuse to start: a GPU compute process is active: 1843485, .../.worktrees/max-tps/qwen38-engine/build/qwen38-engine`.
The other session's max-tps sweep held the GPU. This is a blocker, not a result; the same command is repeated below once
the GPU is free.

**Action (second attempt, 2026-12-01 ~21:10 UTC).** Same command, plus the log file
`results/server_test_mtdot0.txt` inside `bench/webui_clamp/` (run 1 of the suite, kept as
`results/server_test_mtdot0_run1.txt`).

**Measured** (`results/server_test_mtdot0_run1.txt`, 72 checks): **71 PASS, 1 FAIL** — `result: FAIL (1 failed of 72)`.
The new checks of this branch pass:
- `PASS x_stats.max_tokens_requested present : 12`
- `PASS x_stats.max_tokens_effective present : 12`
- `PASS x_stats max_tokens clamp report : requested 12 effective 12`

The single failure is `FAIL pld_max out of range -> 400` (line 53 of the same file). It is not caused by this branch: the
check was written before the T=17 extension, the server now accepts `pld_max` 1..16 (`kPldMax` in `server.cpp`), and the
stale check sends `pld_max=9`, which the server accepts. See E-W4.

VRAM of that run (from the `gpu_isolate` stdout, unfiltered): `VRAM plan: arena 7206.6 MiB, projected process total
7344.8 MiB (budget 7373)` and `device memory in use 7348.2 MiB` — inside the 7373 MiB budget.

**Decision.** The port itself is clean. One stale test on `main` has to be fixed before the branch can claim a green
suite (E-W4).

## E-W4. The stale `pld_max` check

**Hypothesis.** The failing check is a test bug that predates this branch: the server range for `pld_max` grew from 8 to
16 with the T=17 extension, but the check kept sending 9 and still expected a 400.

**Action.** Read the server validation (`src/engine/server.cpp`: `if (gp.pld_max < 1 || gp.pld_max > kPldMax) { fail(400,
"pld_max out of range 1..16"); return; }`) and compared it with the check in `tests/server_test.py`. Fixed the check the
same way the looped branch does it (PR #76, E-L12 fix 3): send `pld_max=17` and `pld_max=0` and expect 400 for both. No
server code touched.

**Measured** (`results/server_test_mtdot0.txt`, 72 checks): **72 PASS, 0 FAIL** — `result: PASS (0 failed of 72)`, exit 0.
The fixed check now passes: `PASS pld_max out of range -> 400 : (400, 400)` (line 53). The new telemetry checks pass too:
`PASS x_stats.max_tokens_requested present : 12`, `PASS x_stats.max_tokens_effective present : 12`,
`PASS x_stats max_tokens clamp report : requested 12 effective 12` (lines 26, 27, 29).

VRAM of run 2 (from the `gpu_isolate` stdout, unfiltered): `VRAM plan: arena 7206.6 MiB, projected process total 7344.8 MiB
(budget 7373)`, `loaded in 63.33 s`, `device memory in use 7348.2 MiB` — inside the 7373 MiB budget.

**Decision.** Keep. The suite is green with `QWEN_MT_DOT=0` (the documented setting for the three `mt_dot` sampling checks
of the Qwen3.8 hybrid CPU path, `docs/AFK_STATUS.md`), the SASS gate passes, the headless WebUI test passes, and the only
test change is the stale `pld_max` check, the same fix the looped branch carries (PR #76, E-L12 fix 3). The branch can go
to a pull request against `main`.
