ini kenapa:
```

ivan@ivanserver:~/kiroween-2026/legacy1070qi38/qwen38-engine$ 
  cd ~/kiroween-2026/legacy1070qi38/qwen38-engine
  bench/bonsai25_vs_2.sh

==================================================================
[2026-11-25 14:06:37] STAGE branch: exp/bonsai-2.5-vs-2 from origin/main
==================================================================
remote: Enumerating objects: 26, done.
remote: Counting objects: 100% (26/26), done.
remote: Compressing objects: 100% (6/6), done.
remote: Total 26 (delta 20), reused 25 (delta 20), pack-reused 0 (from 0)
Unpacking objects: 100% (26/26), 11.02 KiB | 135.00 KiB/s, done.
From https://github.com/mcpe500/legacy1070qi38
   fc251ed..1b8ccff  main                                 -> origin/main
 * [new branch]      fix/agent-rate-limit-retry           -> origin/fix/agent-rate-limit-retry
 * [new branch]      fix/mtp-hidden-state-reanchor        -> origin/fix/mtp-hidden-state-reanchor
 * [new branch]      fix/spec-validate-claims-enforcement -> origin/fix/spec-validate-claims-enforcement
Branch 'exp/bonsai-2.5-vs-2' set up to track remote branch 'main' from 'origin'.
Switched to a new branch 'exp/bonsai-2.5-vs-2'
[2026-11-25 14:06:39] now on exp/bonsai-2.5-vs-2 at 1b8ccff
[2026-11-25 14:06:39] bonsai25_vs_2 started, STAGES=[branch download probe build gates load depth needle mtp intel report pr] ROOT=/home/ivan/kiroween-2026/legacy1070qi38/qwen38-engine WORK=/home/ivan/kiro-tmp/bonsai25

==================================================================
[2026-11-25 14:06:39] STAGE download Bonsai 2.5 into /home/ivan/models/27b-bonsai-2.5
==================================================================
[2026-11-25 14:06:39] free disk: 597388 MiB
[2026-11-25 14:06:39] hf download prism-ml/Ternary-Bonsai-2.5-27B-GGUF Ternary-Bonsai-2.5-27B-PTQ1_0.gguf
Hint: A new version of huggingface_hub (2.4.0) is available! You are using version 1.33.0.
To update, run: hf update
Hint: The `hf-cli` skill is not installed. Run `hf skills add -g` to teach your AI agents how to use the `hf` CLI.
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
✓ Downloaded
  path: /home/ivan/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf
[2026-11-25 14:58:58] sha256sum Ternary-Bonsai-2.5-27B-PTQ1_0.gguf ...
[2026-11-25 14:59:22] Ternary-Bonsai-2.5-27B-PTQ1_0.gguf verified: 5993834848 bytes, sha256 929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe
[2026-11-25 14:59:22] hf download prism-ml/Ternary-Bonsai-2.5-27B-GGUF Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
✓ Downloaded
  path: /home/ivan/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf
[2026-11-25 15:54:26] sha256sum Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf ...
[2026-11-25 15:54:50] Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf verified: 6232818944 bytes, sha256 e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431
[2026-11-25 15:54:50] download: both files verified

==================================================================
[2026-11-25 15:54:50] STAGE probe: GGUF metadata and tensor names (blk.64 / nextn)
==================================================================
== Ternary-Bonsai-2-27B-PTQ1_0.gguf (5946648928 bytes)
  GGUFReader: np.uint32(143) is not a valid GGMLQuantizationType
== Ternary-Bonsai-2.5-27B-PTQ1_0.gguf (5993834848 bytes)
  GGUFReader: np.uint32(143) is not a valid GGMLQuantizationType
== Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf (6232818944 bytes)
  GGUFReader: np.uint32(143) is not a valid GGMLQuantizationType

[2026-11-25 15:55:34] probe: probe.json / probe.txt written
[2026-11-25 15:55:34] extracting the 2.5 head as a sidecar (CPU only)
[2026-11-25 15:55:35] head-extract: ok 238984352 bytes

==================================================================
[2026-11-25 15:55:35] STAGE build: taskset -c 0-3 ninja -C build -j4
==================================================================
ninja: Entering directory `build'
ninja: no work to do.
[2026-11-25 15:55:35] frozen engine copy: /home/ivan/kiro-tmp/bonsai25/qwen38-engine.frozen (1b8ccff)
[2026-11-25 15:55:35] build: ok
paused 124320 SCREEN -S opencode 
paused 145050 opencode --auto 
paused 457253 /home/ivan/.opencode/bin/opencode serve --service 
paused 457336 /home/ivan/.cache/opencode/bin/opencode-pty/0.6.0-3a781ac5ff8bc189/opencode-pty daemon --runtime-dir
paused 458275 opencode --auto 
gpu_isolate: safe: GPU 3/8192 MiB (budget 7373), host RAM 2250 MiB (budget 14541)

==================================================================
[2026-11-25 15:55:35] STAGE gates: SASS gate and ternary_ab_test
==================================================================
[PASS] ternary_gemv: IDP.4A x4005, half arithmetic x0
[PASS] build/qwen38-engine (linked): IDP.4A x6205, half arithmetic x0

SASS gate: PASS
[2026-11-25 15:56:12] sass_gate: PASS
canonicalize in=17408 out=1027: 360802 of 3631472 payload bytes rewritten
ternary_ab_test: 180 cases, 180 bit-identical, 0 differ -> PASS
[2026-11-25 15:56:13] ternary_ab_test: ternary_ab_test: 180 cases, 180 bit-identical, 0 differ -> PASS

==================================================================
[2026-11-25 15:56:13] STAGE load: does the engine load Bonsai 2.5 (greedy sanity versus Bonsai 2)
==================================================================
[2026-11-25 15:56:13] run b2_sanity
[2026-11-25 15:56:57] done b2_sanity rc=0: {"tag":"b2_sanity","rc":0,"wall_s":44,"peak_vram_mib":6003,"vram_cap_ok":true,"max_rss_kb":682012}
[2026-11-25 15:56:57] run b25_sanity
[2026-11-25 15:56:58] done b25_sanity rc=1: {"tag":"b25_sanity","rc":1,"wall_s":1,"peak_vram_mib":107,"vram_cap_ok":true,"max_rss_kb":338336}
[2026-11-25 15:56:58] run-failed: b25_sanity rc=1 (see raw/b25_sanity.fail.txt)
# Greedy sanity (prompt `The capital of France is`, 48 tokens, temp 0)

- Bonsai 2: 48 tokens, 19 distinct ids, decode 17.33 tok/s, text: ` Paris. The capital of Germany is Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of Portugal is Lisbon. The capital of the Un`
- Bonsai 2.5: **no result** (engine failed to load or run, see raw/*.fail.txt)
[2026-11-25 15:56:58] load-FAILED: Bonsai 2.5 did not load; dependent 2.5 stages are skipped, see raw/b25_sanity.fail.txt

==================================================================
[2026-11-25 15:56:58] STAGE depth: decode tok/s, VRAM, RSS versus context
==================================================================
[2026-11-25 15:56:58] run b2_d512_depth
[2026-11-25 15:57:39] done b2_d512_depth rc=0: {"tag":"b2_d512_depth","rc":0,"wall_s":41,"peak_vram_mib":5993,"vram_cap_ok":true,"max_rss_kb":681952}
[2026-11-25 15:57:39] run b2_d4096_depth
[2026-11-25 15:58:20] done b2_d4096_depth rc=0: {"tag":"b2_d4096_depth","rc":0,"wall_s":41,"peak_vram_mib":5993,"vram_cap_ok":true,"max_rss_kb":682000}
[2026-11-25 15:58:20] run b2_d16384_depth
[2026-11-25 15:59:01] done b2_d16384_depth rc=0: {"tag":"b2_d16384_depth","rc":0,"wall_s":41,"peak_vram_mib":6147,"vram_cap_ok":true,"max_rss_kb":685052}
[2026-11-25 15:59:01] run b2_d32768_depth
[2026-11-25 15:59:42] done b2_d32768_depth rc=0: {"tag":"b2_d32768_depth","rc":0,"wall_s":41,"peak_vram_mib":6351,"vram_cap_ok":true,"max_rss_kb":689276}
[2026-11-25 15:59:42] run b2_d65536_depth
[2026-11-25 16:00:23] done b2_d65536_depth rc=0: {"tag":"b2_d65536_depth","rc":0,"wall_s":41,"peak_vram_mib":6759,"vram_cap_ok":true,"max_rss_kb":697200}
[2026-11-25 16:00:23] run b2_d98304_depth
[2026-11-25 16:01:05] done b2_d98304_depth rc=0: {"tag":"b2_d98304_depth","rc":0,"wall_s":41,"peak_vram_mib":7167,"vram_cap_ok":true,"max_rss_kb":705384}
[2026-11-25 16:01:05] run b2_d114688_depth
[2026-11-25 16:01:48] done b2_d114688_depth rc=0: {"tag":"b2_d114688_depth","rc":0,"wall_s":42,"peak_vram_mib":7371,"vram_cap_ok":true,"max_rss_kb":709660}
[2026-11-25 16:01:48] run b2_d131072_depth
[2026-11-25 16:02:30] done b2_d131072_depth rc=0: {"tag":"b2_d131072_depth","rc":0,"wall_s":42,"peak_vram_mib":7349,"vram_cap_ok":true,"max_rss_kb":713624}
[2026-11-25 16:02:30] real 4K prompt, no MTP
[2026-11-25 16:02:30] run b2_p4k_s0
[2026-11-25 16:04:14] done b2_p4k_s0 rc=0: {"tag":"b2_p4k_s0","rc":0,"wall_s":104,"peak_vram_mib":6045,"vram_cap_ok":true,"max_rss_kb":712144}

==================================================================
[2026-11-25 16:04:14] STAGE needle: long prompts and state round trip
==================================================================
[2026-11-25 16:04:14] make_long_prompt 4032 tokens (tokenizer of Bonsai 2, shared by both models)
/home/ivan/kiro-tmp/bonsai25/p/p4032.txt: 4032 tokens (prefix 3989, question 43)
[2026-11-25 16:04:19] run b2_c4096_statetest
[2026-11-25 16:06:02] done b2_c4096_statetest rc=0: {"tag":"b2_c4096_statetest","rc":0,"wall_s":102,"peak_vram_mib":5993,"vram_cap_ok":true,"max_rss_kb":724848}
[2026-11-25 16:06:02] make_long_prompt 32704 tokens (tokenizer of Bonsai 2, shared by both models)
/home/ivan/kiro-tmp/bonsai25/p/p32704.txt: 32704 tokens (prefix 32661, question 43)
[2026-11-25 16:06:08] run b2_c32768_statetest
[2026-11-25 16:16:52] done b2_c32768_statetest rc=0: {"tag":"b2_c32768_statetest","rc":0,"wall_s":643,"peak_vram_mib":6351,"vram_cap_ok":true,"max_rss_kb":762536}
[2026-11-25 16:16:52] Bonsai 2 at ctx 65536: reusing the recorded run in bench/results/bonsai128k_v2 (B2_LONG=1 to rerun, about 1 h per 128K)
[2026-11-25 16:16:52] Bonsai 2 at ctx 131072: reusing the recorded run in bench/results/bonsai128k_v2 (B2_LONG=1 to rerun, about 1 h per 128K)

==================================================================
[2026-11-25 16:16:52] STAGE mtp: race (lossless: same ids as the no-draft baseline of the same model)
==================================================================
[2026-11-25 16:16:52] run race_b2_base_p512
[2026-11-25 16:17:53] done race_b2_base_p512 rc=0: {"tag":"race_b2_base_p512","rc":0,"wall_s":61,"peak_vram_mib":5993,"vram_cap_ok":true,"max_rss_kb":693680}
[2026-11-25 16:17:53] run race_b2_base_coding
[2026-11-25 16:18:49] done race_b2_base_coding rc=0: {"tag":"race_b2_base_coding","rc":0,"wall_s":55,"peak_vram_mib":5993,"vram_cap_ok":true,"max_rss_kb":681896}
[2026-11-25 16:18:49] run race_b2_base_id
[2026-11-25 16:19:43] done race_b2_base_id rc=0: {"tag":"race_b2_base_id","rc":0,"wall_s":54,"peak_vram_mib":5993,"vram_cap_ok":true,"max_rss_kb":682132}
[2026-11-25 16:19:43] run race_b2_r3_s2_p512
[2026-11-25 16:20:40] done race_b2_r3_s2_p512 rc=0: {"tag":"race_b2_r3_s2_p512","rc":0,"wall_s":57,"peak_vram_mib":6555,"vram_cap_ok":true,"max_rss_kb":1041544}
[2026-11-25 16:20:40] run race_b2_r3_s2_coding
[2026-11-25 16:21:30] done race_b2_r3_s2_coding rc=0: {"tag":"race_b2_r3_s2_coding","rc":0,"wall_s":50,"peak_vram_mib":6555,"vram_cap_ok":true,"max_rss_kb":1012436}
[2026-11-25 16:21:30] run race_b2_r3_s2_id
[2026-11-25 16:22:19] done race_b2_r3_s2_id rc=0: {"tag":"race_b2_r3_s2_id","rc":0,"wall_s":49,"peak_vram_mib":6555,"vram_cap_ok":true,"max_rss_kb":1009368}
[2026-11-25 16:22:19] run race_b2_uq4_s2_p512
[2026-11-25 16:23:16] done race_b2_uq4_s2_p512 rc=0: {"tag":"race_b2_uq4_s2_p512","rc":0,"wall_s":57,"peak_vram_mib":6555,"vram_cap_ok":true,"max_rss_kb":1041604}
[2026-11-25 16:23:16] run race_b2_uq4_s2_coding
[2026-11-25 16:24:05] done race_b2_uq4_s2_coding rc=0: {"tag":"race_b2_uq4_s2_coding","rc":0,"wall_s":49,"peak_vram_mib":6555,"vram_cap_ok":true,"max_rss_kb":1012596}
[2026-11-25 16:24:05] run race_b2_uq4_s2_id
[2026-11-25 16:24:55] done race_b2_uq4_s2_id rc=0: {"tag":"race_b2_uq4_s2_id","rc":0,"wall_s":50,"peak_vram_mib":6555,"vram_cap_ok":true,"max_rss_kb":1008668}

==================================================================
[2026-11-25 16:24:55] STAGE intel: llama-perplexity (never together with the engine)
==================================================================
[2026-11-25 16:24:56] intel b25_ppl (ppl n=40 ngl=99 bin=/home/ivan/llama-prism/llama-prism-b12128-d7b2896)
b25_ppl: task=ppl n=40 ngl=99 score=[PPL = 10.2445 +/- 0.30288] peak_vram=5749 MiB wall=396 s OK
[2026-11-25 16:31:32] intel-bin: Bonsai 2.5 evaluated with /home/ivan/llama-prism/llama-prism-b12128-d7b2896
[2026-11-25 16:31:32] skip b25_ppl (done)
[2026-11-25 16:31:32] intel b25_kld (kld n=40 ngl=99 bin=/home/ivan/llama-prism/llama-prism-b12128-d7b2896)
b25_kld: task=kld n=40 ngl=99 score=[Mean KLD: 0.547608 ± 0.008241;Same top p: 72.010 ± 0.445 %] peak_vram=5749 MiB wall=391 s OK
[2026-11-25 16:38:03] intel b25_hellaswag (hellaswag n=100 ngl=99 bin=/home/ivan/llama-prism/llama-prism-b12128-d7b2896)
b25_hellaswag: task=hellaswag n=100 ngl=99 score=[acc_norm 71.00000000% CI95 [61.4611%, 78.9852%]] peak_vram=6243 MiB wall=323 s OK
[2026-11-25 16:43:27] intel b25_winogrande (winogrande n=200 ngl=99 bin=/home/ivan/llama-prism/llama-prism-b12128-d7b2896)
b25_winogrande: task=winogrande n=200 ngl=99 score=[Final Winogrande score(200 tasks): 75.5000 +/- 3.0488] peak_vram=6243 MiB wall=124 s OK
[2026-11-25 16:45:31] intel b25_arc (arc n=100 ngl=99 bin=/home/ivan/llama-prism/llama-prism-b12128-d7b2896)
b25_arc: task=arc n=100 ngl=99 score=[Final result: 50.0000 +/- 5.0252] peak_vram=6409 MiB wall=110 s OK
[2026-11-25 16:47:21] intel b25_mmlu (mmlu n=150 ngl=99 bin=/home/ivan/llama-prism/llama-prism-b12128-d7b2896)
b25_mmlu: task=mmlu n=150 ngl=99 score=[Final result: 43.3333 +/- 4.0596] peak_vram=6243 MiB wall=260 s OK
[2026-11-25 16:51:41] intel b2_ptq1_arc (arc n=100 ngl=99 bin=/home/ivan/llama-prism/llama-prism-b12128-d7b2896)
b2_ptq1_arc: task=arc n=100 ngl=99 score=[Final result: 50.0000 +/- 5.0252] peak_vram=6351 MiB wall=139 s OK
[2026-11-25 16:54:00] intel b2_ptq1_mmlu (mmlu n=150 ngl=99 bin=/home/ivan/llama-prism/llama-prism-b12128-d7b2896)
b2_ptq1_mmlu: task=mmlu n=150 ngl=99 score=[Final result: 46.0000 +/- 4.0830] peak_vram=6185 MiB wall=257 s OK
resumed 124320
resumed 145050
resumed 457253
resumed 457336
resumed 458275

==================================================================
[2026-11-25 16:58:17] STAGE report
==================================================================
[2026-11-25 16:58:19] report: REPORT.md and figure written
# Ternary Bonsai 2.5 27B vs Ternary Bonsai 2 27B on the GTX 1070 Ti

Generated by `bench/bonsai25_vs_2.sh` (summary: `bench/bonsai25_vs_2_summary.py`). Engine runs: temp 0, seed 42, `taskset -c 0-3`, one GPU program at a time, VRAM cap 7373 MiB. Peak VRAM = highest `nvidia-smi` sample, RSS = max resident set of the engine process. A dagger marks a Bonsai 2 number taken from an earlier recorded run (other session) instead of this run.

## 1. Files and head tensors

| file | size (B) | block_count | tensors | tokenizer tokens | tokenizer sha256 (first 12) | blk.64/nextn tensors |
|---|---:|---|---:|---:|---|---:|
| `Ternary-Bonsai-2-27B-PTQ1_0.gguf` | 5,946,648,928 | - | - | - | - | 0 |
| `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` | 5,993,834,848 | - | - | - | - | 0 |
| `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` | 6,232,818,944 | - | - | - | - | 0 |

Full tensor names, types and shapes: `probe.txt`. Same tokenizer hash on both models means the shared long prompts are valid for both.

## 2. Gates and load check

- SASS gate: `SASS gate: PASS`
- ternary_ab_test: `ternary_ab_test: 180 cases, 180 bit-identical, 0 differ -> PASS`

- Bonsai 2: 48 tokens, 19 distinct ids, decode 17.33 tok/s, text: ` Paris. The capital of Germany is Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of Portugal is Lisbon. The capital of the Un`
- Bonsai 2.5: **no result** (engine failed to load or run, see raw/*.fail.txt)

## 3. Decode speed, VRAM and RSS versus context (depth probe, 32 steps at the end of the context)

| ctx | B2 tok/s | B2.5 tok/s | B2.5 / B2 | B2 VRAM MiB | B2.5 VRAM MiB | B2 RSS MiB | B2.5 RSS MiB | B2.5-mtp file (no MTP) tok/s / VRAM | B2.5-mtp file (MTP 2) tok/s / VRAM |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 512 | 16.88 | - | - | 5993 | - | 665 | - | - | - |
| 4096 | 16.00 | - | - | 5993 | - | 666 | - | - | - |
| 16384 | 14.81 | - | - | 6147 | - | 668 | - | - | - |
| 32768 | 13.96 | - | - | 6351 | - | 673 | - | - | - |
| 65536 | 11.82 | - | - | 6759 | - | 680 | - | - | - |
| 98304 | 10.13 | - | - | 7167 | - | 688 | - | - | - |
| 114688 | 9.46 | - | - | 7371 | - | 693 | - | - | - |
| 131072 | 8.90 | - | - | 7349 | - | 696 | - | - | - |

The probe measures the attention cost at depth, not a real prefill. A row `122880` is the fallback when 131072 was refused.

Real 4K prompt (`bench/prompt4k.txt`, 128 tokens, no MTP):

| model | prefill tok/s | decode tok/s | peak VRAM MiB | RSS MiB | load s |
|---|---:|---:|---:|---:|---:|
| Bonsai 2 | 67.4 | 16.66 | 6045 | 695 | 37.6 |
| Bonsai 2.5 | not run | | | | |

## 4. Needle and state round trip (prefill of the whole prompt, then the question from saved state)

| ctx | model | prefill tok/s | decode tok/s | peak VRAM MiB | RSS MiB | state MiB | answer | round trip |
|---:|---|---:|---:|---:|---:|---:|---|---|
| 4096 | Bonsai 2 | 66.2 | 15.50 | 5993 | 707 | 198 | yes | PASS |
| 32768 | Bonsai 2 | 54.5 | 12.86 | 6351 | 744 | 548 | yes | PASS |
| 65536 | Bonsai 2† | 45.5 | 6.40 | 6759 | 654 | 948 | yes | PASS |
| 131072 | Bonsai 2† | 34.7 | 4.54 | 7349 | 657 | 1748 | yes | PASS |

## 5. MTP race (256 tokens, ctx 4096; acceptance = draft_n_accepted / draft_n; lossless = same ids as the no-draft run)

| config | steps | prompt512 tok/s (accept) | coding (LRU cache) tok/s (accept) | Indonesian tok/s (accept) | lossless |
|---|---|---:|---:|---:|---|
| B2, no MTP | - | 17.18 | 17.36 | 17.39 | n/a |
| B2 + r3 sidecar | 2 | 27.70 (96.1 %) | 27.91 (90.1 %) | 25.85 (87.6 %) | yes |
| B2 + user head (uq4) | 2 | 28.26 (94.3 %) | 28.42 (90.7 %) | 24.91 (86.7 %) | yes |

==================================================================
[2026-11-25 16:58:19] STAGE pr: commit, push, gh pr create
==================================================================
[exp/bonsai-2.5-vs-2 5bae7ff] exp: Ternary Bonsai 2.5 27B vs Bonsai 2 on the GTX 1070 Ti (speed, VRAM, RAM, MTP, quality)
 49 files changed, 2677 insertions(+)
 create mode 100755 qwen38-engine/bench/bonsai25_vs_2.sh
 create mode 100755 qwen38-engine/bench/bonsai25_vs_2_summary.py
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/REPORT.md
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/engine_build.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/fig_decode_vs_ctx.svg
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/head_extract.log
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/intel/b25_arc.log
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/intel/b25_hellaswag.log
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/intel/b25_kld.log
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/intel/b25_mmlu.log
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/intel/b25_ppl.log
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/intel/b25_winogrande.log
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/intel/b2_ptq1_arc.log
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/intel/b2_ptq1_mmlu.log
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/intel/bin_choice.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/intel/run_lines.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/probe.json
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/probe.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/prompts/coding.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/prompts/id.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/prompts/p512.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25_sanity.fail.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25_sanity.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b2_c32768_statetest.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b2_c4096_statetest.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b2_d114688_depth.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b2_d131072_depth.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b2_d16384_depth.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b2_d32768_depth.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b2_d4096_depth.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b2_d512_depth.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b2_d65536_depth.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b2_d98304_depth.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b2_p4k_s0.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b2_sanity.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b2_base_coding.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b2_base_id.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b2_base_p512.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b2_r3_s2_coding.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b2_r3_s2_id.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b2_r3_s2_p512.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b2_uq4_s2_coding.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b2_uq4_s2_id.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b2_uq4_s2_p512.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/run.log
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/sanity.md
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/sass_gate.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/status.tsv
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/ternary_ab_test.txt
remote: 
remote: Create a pull request for 'exp/bonsai-2.5-vs-2' on GitHub by visiting:        
remote:      https://github.com/mcpe500/legacy1070qi38/pull/new/exp/bonsai-2.5-vs-2        
remote: 
To https://github.com/mcpe500/legacy1070qi38.git
 * [new branch]      exp/bonsai-2.5-vs-2 -> exp/bonsai-2.5-vs-2
Branch 'exp/bonsai-2.5-vs-2' set up to track remote branch 'exp/bonsai-2.5-vs-2' from 'origin'.
Warning: 7 uncommitted changes
https://github.com/mcpe500/legacy1070qi38/pull/69
[2026-11-25 16:58:30] finished. results: /home/ivan/kiroween-2026/legacy1070qi38/qwen38-engine/bench/results/bonsai25_vs_2
ivan@ivanserver:~/kiroween-2026/legacy1070qi38/qwen38-engine$ nano spec/prompts/prompt5.md
ivan@ivanserver:~/kiroween-2026/legacy1070qi38/qwen38-engine$ cd ..
ivan@ivanserver:~/kiroween-2026/legacy1070qi38$ nano spec/prompts/prompt5.md
ivan@ivanserver:~/kiroween-2026/legacy1070qi38$ 
  cd ~/kiroween-2026/legacy1070qi38/qwen38-engine
  build/gemv_f32_parity
  STAGES="probe load depth needle mtp report pr" bench/bonsai25_vs_2.sh
F32  T=1   mat=0 rel_rms=1.209e-07 pair_bit_identical=1 
F32  T=1   mat=1 rel_rms=1.330e-07 pair_bit_identical=1 
F32  T=3   mat=0 rel_rms=1.130e-07 pair_bit_identical=1 
F32  T=3   mat=1 rel_rms=1.158e-07 pair_bit_identical=1 
F32  T=8   mat=0 rel_rms=1.275e-07 pair_bit_identical=1 
F32  T=8   mat=1 rel_rms=1.261e-07 pair_bit_identical=1 
F32  T=11  mat=0 rel_rms=1.274e-07 pair_bit_identical=1 
F32  T=11  mat=1 rel_rms=1.303e-07 pair_bit_identical=1 
F32  T=64  mat=0 rel_rms=1.262e-07 pair_bit_identical=1 
F32  T=64  mat=1 rel_rms=1.286e-07 pair_bit_identical=1 
BF16 T=1   mat=0 rel_rms=1.240e-07 pair_bit_identical=1 
BF16 T=1   mat=1 rel_rms=8.378e-08 pair_bit_identical=1 
BF16 T=3   mat=0 rel_rms=1.200e-07 pair_bit_identical=1 
BF16 T=3   mat=1 rel_rms=1.240e-07 pair_bit_identical=1 
BF16 T=8   mat=0 rel_rms=1.194e-07 pair_bit_identical=1 
BF16 T=8   mat=1 rel_rms=1.289e-07 pair_bit_identical=1 
BF16 T=11  mat=0 rel_rms=1.316e-07 pair_bit_identical=1 
BF16 T=11  mat=1 rel_rms=1.254e-07 pair_bit_identical=1 
BF16 T=64  mat=0 rel_rms=1.249e-07 pair_bit_identical=1 
BF16 T=64  mat=1 rel_rms=1.262e-07 pair_bit_identical=1 
PASS
[2026-11-26 05:18:00] bonsai25_vs_2 started, STAGES=[probe load depth needle mtp report pr] ROOT=/home/ivan/kiroween-2026/legacy1070qi38/qwen38-engine WORK=/home/ivan/kiro-tmp/bonsai25

==================================================================
[2026-11-26 05:18:00] STAGE probe: GGUF metadata and tensor names (blk.64 / nextn)
==================================================================
== Ternary-Bonsai-2-27B-PTQ1_0.gguf (5946648928 bytes)
  general.architecture = qwen35
  general.basename = folded
  general.file_type = 143
  general.name = Hf
  general.quantization_version = 2
  prism.hadamard.inverse_weight_names = array[1]
  prism.hadamard.weight_names = array[401]
  qwen35.block_count = 64
  qwen35.context_length = 262144
  qwen35.embedding_length = 5120
  qwen35.full_attention_interval = 4
  qwen35.ssm.conv_kernel = 4
  qwen35.ssm.group_count = 16
  qwen35.ssm.inner_size = 6144
  qwen35.ssm.state_size = 128
  qwen35.ssm.time_step_rank = 48
  GGUF v3, block_count 64, tensors: 851, highest blk index 63, tokenizer 248320 tokens sha256 49930cc8a75188cf69a07c57914f0aabe383db11494aa03ed15629adee4c7e33
  ssm_alpha / ssm_beta (blk.0) types: {"blk.0.ssm_alpha.weight": "BF16", "blk.0.ssm_beta.weight": "BF16"}
  types: {"PTQ1_0": {"n": 402, "bytes": 7137280000}, "F32": {"n": 353, "bytes": 10582016}, "BF16": {"n": 96, "bytes": 47185920}}
  blk.64 / nextn / mtp tensors (0):
== Ternary-Bonsai-2.5-27B-PTQ1_0.gguf (5993834848 bytes)
  general.architecture = qwen35
  general.file_type = 143
  general.name = Ternary-Bonsai-2.5-27B
  general.quantization_version = 2
  prism.hadamard.inverse_weight_names = array[1]
  prism.hadamard.weight_names = array[401]
  qwen35.block_count = 64
  qwen35.context_length = 262144
  qwen35.embedding_length = 5120
  qwen35.full_attention_interval = 4
  qwen35.ssm.conv_kernel = 4
  qwen35.ssm.group_count = 16
  qwen35.ssm.inner_size = 6144
  qwen35.ssm.state_size = 128
  qwen35.ssm.time_step_rank = 48
  GGUF v3, block_count 64, tensors: 851, highest blk index 63, tokenizer 248320 tokens sha256 49930cc8a75188cf69a07c57914f0aabe383db11494aa03ed15629adee4c7e33
  ssm_alpha / ssm_beta (blk.0) types: {"blk.0.ssm_alpha.weight": "F32", "blk.0.ssm_beta.weight": "F32"}
  types: {"PTQ1_0": {"n": 402, "bytes": 7137280000}, "F32": {"n": 449, "bytes": 104953856}}
  blk.64 / nextn / mtp tensors (0):
  only_in_this_vs_bonsai2: []
  only_in_bonsai2_vs_this: []
  type diff vs Bonsai 2: 96 tensors differ
    BF16 -> F32: 96 tensors, e.g. blk.0.ssm_alpha.weight, blk.0.ssm_beta.weight, blk.1.ssm_alpha.weight, blk.1.ssm_beta.weight
== Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf (6232818944 bytes)
  general.architecture = qwen35
  general.file_type = 143
  general.name = Ternary-Bonsai-2.5-27B
  general.quantization_version = 2
  prism.hadamard.inverse_weight_names = array[1]
  prism.hadamard.weight_names = array[401]
  qwen35.block_count = 65
  qwen35.context_length = 262144
  qwen35.embedding_length = 5120
  qwen35.full_attention_interval = 4
  qwen35.nextn_predict_layers = 1
  qwen35.ssm.conv_kernel = 4
  qwen35.ssm.group_count = 16
  qwen35.ssm.inner_size = 6144
  qwen35.ssm.state_size = 128
  qwen35.ssm.time_step_rank = 48
  GGUF v3, block_count 65, tensors: 866, highest blk index 64, tokenizer 248320 tokens sha256 49930cc8a75188cf69a07c57914f0aabe383db11494aa03ed15629adee4c7e33
  ssm_alpha / ssm_beta (blk.0) types: {"blk.0.ssm_alpha.weight": "F32", "blk.0.ssm_beta.weight": "F32"}
  types: {"PTQ1_0": {"n": 402, "bytes": 7137280000}, "F32": {"n": 456, "bytes": 105058304}, "Q4_0": {"n": 8, "bytes": 238878720}}
  blk.64 / nextn / mtp tensors (15):
    blk.64.attn_k.weight                             Q4_0     [5120, 1024] 2949120 B
    blk.64.attn_k_norm.weight                        F32      [256] 1024 B
    blk.64.attn_norm.weight                          F32      [5120] 20480 B
    blk.64.attn_output.weight                        Q4_0     [6144, 5120] 17694720 B
    blk.64.attn_q.weight                             Q4_0     [5120, 12288] 35389440 B
    blk.64.attn_q_norm.weight                        F32      [256] 1024 B
    blk.64.attn_v.weight                             Q4_0     [5120, 1024] 2949120 B
    blk.64.ffn_down.weight                           Q4_0     [17408, 5120] 50135040 B
    blk.64.ffn_gate.weight                           Q4_0     [5120, 17408] 50135040 B
    blk.64.ffn_up.weight                             Q4_0     [5120, 17408] 50135040 B
    blk.64.nextn.eh_proj.weight                      Q4_0     [10240, 5120] 29491200 B
    blk.64.nextn.enorm.weight                        F32      [5120] 20480 B
    blk.64.nextn.hnorm.weight                        F32      [5120] 20480 B
    blk.64.nextn.shared_head_norm.weight             F32      [5120] 20480 B
    blk.64.post_attention_norm.weight                F32      [5120] 20480 B
  only_in_this_vs_bonsai2: ['blk.64.attn_k.weight', 'blk.64.attn_k_norm.weight', 'blk.64.attn_norm.weight', 'blk.64.attn_output.weight', 'blk.64.attn_q.weight', 'blk.64.attn_q_norm.weight', 'blk.64.attn_v.weight', 'blk.64.ffn_down.weight', 'blk.64.ffn_gate.weight', 'blk.64.ffn_up.weight', 'blk.64.nextn.eh_proj.weight', 'blk.64.nextn.enorm.weight', 'blk.64.nextn.hnorm.weight', 'blk.64.nextn.shared_head_norm.weight', 'blk.64.post_attention_norm.weight']
  only_in_bonsai2_vs_this: []
  type diff vs Bonsai 2: 96 tensors differ
    BF16 -> F32: 96 tensors, e.g. blk.0.ssm_alpha.weight, blk.0.ssm_beta.weight, blk.1.ssm_alpha.weight, blk.1.ssm_beta.weight

[2026-11-26 05:18:01] probe: probe.json / probe.txt written
[2026-11-26 05:18:01] extracting the 2.5 head as a sidecar (CPU only)
[2026-11-26 05:18:04] head-extract: ok 238984352 bytes
[2026-11-26 05:18:04] engine sources are newer than the frozen copy /home/ivan/kiro-tmp/bonsai25/qwen38-engine.frozen: rebuilding
ninja: Entering directory `build'
ninja: no work to do.
[2026-11-26 05:18:04] build: frozen engine refreshed (sources changed)
paused 124320 SCREEN -S opencode 
paused 145050 opencode --auto 
paused 457253 /home/ivan/.opencode/bin/opencode serve --service 
paused 457336 /home/ivan/.cache/opencode/bin/opencode-pty/0.6.0-3a781ac5ff8bc189/opencode-pty daemon --runtime-dir
paused 458275 opencode --auto 
gpu_isolate: safe: GPU 3/8192 MiB (budget 7373), host RAM 2189 MiB (budget 14541)

==================================================================
[2026-11-26 05:18:05] STAGE load: does the engine load Bonsai 2.5 (greedy sanity versus Bonsai 2)
==================================================================
[2026-11-26 05:18:05] skip b2_sanity (done)
[2026-11-26 05:18:05] run b25_sanity
[2026-11-26 05:18:41] done b25_sanity rc=0: {"tag":"b25_sanity","rc":0,"wall_s":36,"peak_vram_mib":6049,"vram_cap_ok":true,"max_rss_kb":682184}
# Greedy sanity (prompt `The capital of France is`, 48 tokens, temp 0)

- Bonsai 2: 48 tokens, 19 distinct ids, decode 17.33 tok/s, text: ` Paris. The capital of Germany is Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of Portugal is Lisbon. The capital of the Un`
- Bonsai 2.5: 2 tokens, 2 distinct ids, decode 15.73 tok/s, text: ` Paris.`

First 2 of 48 generated ids are identical between the two models (different weights, so a divergence is expected).

Verdict: SUSPICIOUS output (degenerate or empty)
[2026-11-26 05:18:41] load: Bonsai 2.5 loads and generates

==================================================================
[2026-11-26 05:18:41] STAGE depth: decode tok/s, VRAM, RSS versus context
==================================================================
[2026-11-26 05:18:41] skip b2_d512_depth (done)
[2026-11-26 05:18:41] run b25_d512_depth
[2026-11-26 05:19:22] done b25_d512_depth rc=0: {"tag":"b25_d512_depth","rc":0,"wall_s":41,"peak_vram_mib":6039,"vram_cap_ok":true,"max_rss_kb":682008}
[2026-11-26 05:19:22] skip b2_d4096_depth (done)
[2026-11-26 05:19:22] run b25_d4096_depth
[2026-11-26 05:20:03] done b25_d4096_depth rc=0: {"tag":"b25_d4096_depth","rc":0,"wall_s":41,"peak_vram_mib":6039,"vram_cap_ok":true,"max_rss_kb":682096}
[2026-11-26 05:20:03] skip b2_d16384_depth (done)
[2026-11-26 05:20:03] run b25_d16384_depth
[2026-11-26 05:20:45] done b25_d16384_depth rc=0: {"tag":"b25_d16384_depth","rc":0,"wall_s":41,"peak_vram_mib":6191,"vram_cap_ok":true,"max_rss_kb":685344}
[2026-11-26 05:20:45] skip b2_d32768_depth (done)
[2026-11-26 05:20:45] run b25_d32768_depth
[2026-11-26 05:21:27] done b25_d32768_depth rc=0: {"tag":"b25_d32768_depth","rc":0,"wall_s":41,"peak_vram_mib":6395,"vram_cap_ok":true,"max_rss_kb":689296}
[2026-11-26 05:21:27] skip b2_d65536_depth (done)
[2026-11-26 05:21:27] run b25_d65536_depth
[2026-11-26 05:22:08] done b25_d65536_depth rc=0: {"tag":"b25_d65536_depth","rc":0,"wall_s":41,"peak_vram_mib":6803,"vram_cap_ok":true,"max_rss_kb":697484}
[2026-11-26 05:22:08] skip b2_d98304_depth (done)
[2026-11-26 05:22:08] run b25_d98304_depth
[2026-11-26 05:22:51] done b25_d98304_depth rc=0: {"tag":"b25_d98304_depth","rc":0,"wall_s":43,"peak_vram_mib":7211,"vram_cap_ok":true,"max_rss_kb":705644}
[2026-11-26 05:22:51] skip b2_d114688_depth (done)
[2026-11-26 05:22:51] run b25_d114688_depth
[2026-11-26 05:23:34] done b25_d114688_depth rc=0: {"tag":"b25_d114688_depth","rc":0,"wall_s":43,"peak_vram_mib":7287,"vram_cap_ok":true,"max_rss_kb":709764}
[2026-11-26 05:23:34] skip b2_d131072_depth (done)
[2026-11-26 05:23:34] run b25_d131072_depth
[2026-11-26 05:24:23] done b25_d131072_depth rc=0: {"tag":"b25_d131072_depth","rc":0,"wall_s":49,"peak_vram_mib":7347,"vram_cap_ok":true,"max_rss_kb":713820}
[2026-11-26 05:24:23] run b25mtp_d4096_depth
[2026-11-26 05:25:07] done b25mtp_d4096_depth rc=0: {"tag":"b25mtp_d4096_depth","rc":0,"wall_s":44,"peak_vram_mib":6039,"vram_cap_ok":true,"max_rss_kb":682084}
[2026-11-26 05:25:07] run b25mtpon_d4096_depth
[2026-11-26 05:25:07] done b25mtpon_d4096_depth rc=1: {"tag":"b25mtpon_d4096_depth","rc":1,"wall_s":0,"peak_vram_mib":107,"vram_cap_ok":true,"max_rss_kb":338160}
[2026-11-26 05:25:07] run-failed: b25mtpon_d4096_depth rc=1: error: unsupported quantization in blk.64.ffn_gate.weight: type 2
[2026-11-26 05:25:07] run b25mtp_d32768_depth
[2026-11-26 05:25:50] done b25mtp_d32768_depth rc=0: {"tag":"b25mtp_d32768_depth","rc":0,"wall_s":42,"peak_vram_mib":6395,"vram_cap_ok":true,"max_rss_kb":689312}
[2026-11-26 05:25:50] run b25mtpon_d32768_depth
[2026-11-26 05:25:51] done b25mtpon_d32768_depth rc=1: {"tag":"b25mtpon_d32768_depth","rc":1,"wall_s":1,"peak_vram_mib":107,"vram_cap_ok":true,"max_rss_kb":338392}
[2026-11-26 05:25:51] run-failed: b25mtpon_d32768_depth rc=1: error: unsupported quantization in blk.64.ffn_gate.weight: type 2
[2026-11-26 05:25:51] run b25mtp_d65536_depth
[2026-11-26 05:26:34] done b25mtp_d65536_depth rc=0: {"tag":"b25mtp_d65536_depth","rc":0,"wall_s":43,"peak_vram_mib":6803,"vram_cap_ok":true,"max_rss_kb":697496}
[2026-11-26 05:26:34] run b25mtpon_d65536_depth
[2026-11-26 05:26:35] done b25mtpon_d65536_depth rc=1: {"tag":"b25mtpon_d65536_depth","rc":1,"wall_s":1,"peak_vram_mib":107,"vram_cap_ok":true,"max_rss_kb":338392}
[2026-11-26 05:26:35] run-failed: b25mtpon_d65536_depth rc=1: error: unsupported quantization in blk.64.ffn_gate.weight: type 2
[2026-11-26 05:26:35] run b25mtp_d114688_depth
[2026-11-26 05:27:19] done b25mtp_d114688_depth rc=0: {"tag":"b25mtp_d114688_depth","rc":0,"wall_s":44,"peak_vram_mib":7287,"vram_cap_ok":true,"max_rss_kb":709936}
[2026-11-26 05:27:19] run b25mtpon_d114688_depth
[2026-11-26 05:27:19] done b25mtpon_d114688_depth rc=1: {"tag":"b25mtpon_d114688_depth","rc":1,"wall_s":0,"peak_vram_mib":107,"vram_cap_ok":true,"max_rss_kb":338156}
[2026-11-26 05:27:19] run-failed: b25mtpon_d114688_depth rc=1: error: unsupported quantization in blk.64.ffn_gate.weight: type 2
[2026-11-26 05:27:19] run b25mtp_d131072_depth
[2026-11-26 05:28:09] done b25mtp_d131072_depth rc=0: {"tag":"b25mtp_d131072_depth","rc":0,"wall_s":49,"peak_vram_mib":7347,"vram_cap_ok":true,"max_rss_kb":713892}
[2026-11-26 05:28:09] run b25mtpon_d131072_depth
[2026-11-26 05:29:01] done b25mtpon_d131072_depth rc=0: {"tag":"b25mtpon_d131072_depth","rc":0,"wall_s":52,"peak_vram_mib":7301,"vram_cap_ok":true,"max_rss_kb":1960404}
[2026-11-26 05:29:01] real 4K prompt, no MTP
[2026-11-26 05:29:01] skip b2_p4k_s0 (done)
[2026-11-26 05:29:01] run b25_p4k_s0
[2026-11-26 05:30:40] done b25_p4k_s0 rc=0: {"tag":"b25_p4k_s0","rc":0,"wall_s":99,"peak_vram_mib":6079,"vram_cap_ok":true,"max_rss_kb":700748}

==================================================================
[2026-11-26 05:30:40] STAGE needle: long prompts and state round trip
==================================================================
[2026-11-26 05:30:40] skip b2_c4096_statetest (done)
[2026-11-26 05:30:40] run b25_c4096_statetest
[2026-11-26 05:32:24] done b25_c4096_statetest rc=0: {"tag":"b25_c4096_statetest","rc":0,"wall_s":104,"peak_vram_mib":6039,"vram_cap_ok":true,"max_rss_kb":724900}
[2026-11-26 05:32:24] skip b2_c32768_statetest (done)
[2026-11-26 05:32:24] run b25_c32768_statetest
[2026-11-26 05:43:13] done b25_c32768_statetest rc=0: {"tag":"b25_c32768_statetest","rc":0,"wall_s":649,"peak_vram_mib":6395,"vram_cap_ok":true,"max_rss_kb":762556}
[2026-11-26 05:43:13] Bonsai 2 at ctx 65536: not rerun; the report shows an OLDER-BUILD recorded run (bench/results/bonsai_local_10h or bonsai128k_v2, decode not comparable). B2_LONG=1 reruns it with the current build, about 1 h per 128K
[2026-11-26 05:43:13] make_long_prompt 65472 tokens (tokenizer of Bonsai 2, shared by both models)
/home/ivan/kiro-tmp/bonsai25/p/p65472.txt: 65472 tokens (prefix 65429, question 43)
[2026-11-26 05:43:21] run b25_c65536_statetest
[2026-11-26 06:07:33] done b25_c65536_statetest rc=0: {"tag":"b25_c65536_statetest","rc":0,"wall_s":1452,"peak_vram_mib":6803,"vram_cap_ok":true,"max_rss_kb":791068}
[2026-11-26 06:07:33] Bonsai 2 at ctx 131072: not rerun; the report shows an OLDER-BUILD recorded run (bench/results/bonsai_local_10h or bonsai128k_v2, decode not comparable). B2_LONG=1 reruns it with the current build, about 1 h per 128K
[2026-11-26 06:07:33] make_long_prompt 131008 tokens (tokenizer of Bonsai 2, shared by both models)
/home/ivan/kiro-tmp/bonsai25/p/p131008.txt: 131008 tokens (prefix 130965, question 43)
[2026-11-26 06:07:43] run b25_c131072_statetest
[2026-11-26 07:08:36] done b25_c131072_statetest rc=0: {"tag":"b25_c131072_statetest","rc":0,"wall_s":3653,"peak_vram_mib":7347,"vram_cap_ok":true,"max_rss_kb":826076}

==================================================================
[2026-11-26 07:08:37] STAGE mtp: race (lossless: same ids as the no-draft baseline of the same model)
==================================================================
[2026-11-26 07:08:37] skip race_b2_base_p512 (done)
[2026-11-26 07:08:37] skip race_b2_base_coding (done)
[2026-11-26 07:08:37] skip race_b2_base_id (done)
[2026-11-26 07:08:37] skip race_b2_r3_s2_p512 (done)
[2026-11-26 07:08:37] skip race_b2_r3_s2_coding (done)
[2026-11-26 07:08:37] skip race_b2_r3_s2_id (done)
[2026-11-26 07:08:37] skip race_b2_uq4_s2_p512 (done)
[2026-11-26 07:08:37] skip race_b2_uq4_s2_coding (done)
[2026-11-26 07:08:37] skip race_b2_uq4_s2_id (done)
[2026-11-26 07:08:37] run race_b25_base_p512
[2026-11-26 07:09:27] done race_b25_base_p512 rc=0: {"tag":"race_b25_base_p512","rc":0,"wall_s":50,"peak_vram_mib":6039,"vram_cap_ok":true,"max_rss_kb":693964}
[2026-11-26 07:09:27] run race_b25_base_coding
[2026-11-26 07:10:07] done race_b25_base_coding rc=0: {"tag":"race_b25_base_coding","rc":0,"wall_s":40,"peak_vram_mib":6029,"vram_cap_ok":true,"max_rss_kb":682112}
[2026-11-26 07:10:07] run race_b25_base_id
[2026-11-26 07:10:47] done race_b25_base_id rc=0: {"tag":"race_b25_base_id","rc":0,"wall_s":40,"peak_vram_mib":6029,"vram_cap_ok":true,"max_rss_kb":682232}
[2026-11-26 07:10:47] run race_b25_r3_s2_p512
[2026-11-26 07:11:38] done race_b25_r3_s2_p512 rc=0: {"tag":"race_b25_r3_s2_p512","rc":0,"wall_s":50,"peak_vram_mib":6601,"vram_cap_ok":true,"max_rss_kb":1041996}
[2026-11-26 07:11:38] run race_b25_r3_s2_coding
[2026-11-26 07:12:20] done race_b25_r3_s2_coding rc=0: {"tag":"race_b25_r3_s2_coding","rc":0,"wall_s":42,"peak_vram_mib":6543,"vram_cap_ok":true,"max_rss_kb":968260}
[2026-11-26 07:12:20] run race_b25_r3_s2_id
[2026-11-26 07:13:00] done race_b25_r3_s2_id rc=0: {"tag":"race_b25_r3_s2_id","rc":0,"wall_s":40,"peak_vram_mib":6543,"vram_cap_ok":true,"max_rss_kb":964148}
[2026-11-26 07:13:00] run race_b25_uq4_s2_p512
[2026-11-26 07:13:52] done race_b25_uq4_s2_p512 rc=0: {"tag":"race_b25_uq4_s2_p512","rc":0,"wall_s":51,"peak_vram_mib":6601,"vram_cap_ok":true,"max_rss_kb":1041188}
[2026-11-26 07:13:52] run race_b25_uq4_s2_coding
[2026-11-26 07:14:33] done race_b25_uq4_s2_coding rc=0: {"tag":"race_b25_uq4_s2_coding","rc":0,"wall_s":41,"peak_vram_mib":6543,"vram_cap_ok":true,"max_rss_kb":968372}
[2026-11-26 07:14:33] run race_b25_uq4_s2_id
[2026-11-26 07:15:13] done race_b25_uq4_s2_id rc=0: {"tag":"race_b25_uq4_s2_id","rc":0,"wall_s":40,"peak_vram_mib":6543,"vram_cap_ok":true,"max_rss_kb":963872}
[2026-11-26 07:15:13] run race_b25mtp_base_p512
[2026-11-26 07:15:14] done race_b25mtp_base_p512 rc=1: {"tag":"race_b25mtp_base_p512","rc":1,"wall_s":1,"peak_vram_mib":107,"vram_cap_ok":true,"max_rss_kb":338104}
[2026-11-26 07:15:14] run-failed: race_b25mtp_base_p512 rc=1: error: unsupported quantization in blk.64.ffn_gate.weight: type 2
[2026-11-26 07:15:14] run race_b25mtp_base_coding
[2026-11-26 07:15:15] done race_b25mtp_base_coding rc=1: {"tag":"race_b25mtp_base_coding","rc":1,"wall_s":0,"peak_vram_mib":107,"vram_cap_ok":true,"max_rss_kb":338284}
[2026-11-26 07:15:15] run-failed: race_b25mtp_base_coding rc=1: error: unsupported quantization in blk.64.ffn_gate.weight: type 2
[2026-11-26 07:15:15] run race_b25mtp_base_id
[2026-11-26 07:15:15] done race_b25mtp_base_id rc=1: {"tag":"race_b25mtp_base_id","rc":1,"wall_s":0,"peak_vram_mib":107,"vram_cap_ok":true,"max_rss_kb":338412}
[2026-11-26 07:15:15] run-failed: race_b25mtp_base_id rc=1: error: unsupported quantization in blk.64.ffn_gate.weight: type 2
[2026-11-26 07:15:15] run race_b25mtp_builtin_s2_p512
[2026-11-26 07:15:16] done race_b25mtp_builtin_s2_p512 rc=1: {"tag":"race_b25mtp_builtin_s2_p512","rc":1,"wall_s":1,"peak_vram_mib":107,"vram_cap_ok":true,"max_rss_kb":338028}
[2026-11-26 07:15:16] run-failed: race_b25mtp_builtin_s2_p512 rc=1: error: unsupported quantization in blk.64.ffn_gate.weight: type 2
[2026-11-26 07:15:16] run race_b25mtp_builtin_s2_coding
[2026-11-26 07:15:17] done race_b25mtp_builtin_s2_coding rc=1: {"tag":"race_b25mtp_builtin_s2_coding","rc":1,"wall_s":1,"peak_vram_mib":107,"vram_cap_ok":true,"max_rss_kb":338520}
[2026-11-26 07:15:17] run-failed: race_b25mtp_builtin_s2_coding rc=1: error: unsupported quantization in blk.64.ffn_gate.weight: type 2
[2026-11-26 07:15:17] run race_b25mtp_builtin_s2_id
[2026-11-26 07:15:17] done race_b25mtp_builtin_s2_id rc=1: {"tag":"race_b25mtp_builtin_s2_id","rc":1,"wall_s":0,"peak_vram_mib":107,"vram_cap_ok":true,"max_rss_kb":338300}
[2026-11-26 07:15:17] run-failed: race_b25mtp_builtin_s2_id rc=1: error: unsupported quantization in blk.64.ffn_gate.weight: type 2
[2026-11-26 07:15:17] run race_b25head_s2_p512
[2026-11-26 07:15:18] done race_b25head_s2_p512 rc=1: {"tag":"race_b25head_s2_p512","rc":1,"wall_s":0,"peak_vram_mib":107,"vram_cap_ok":true,"max_rss_kb":338492}
[2026-11-26 07:15:18] run-failed: race_b25head_s2_p512 rc=1: error: unsupported quantization in blk.64.ffn_gate.weight: type 2
[2026-11-26 07:15:18] run race_b25head_s2_coding
[2026-11-26 07:15:19] done race_b25head_s2_coding rc=1: {"tag":"race_b25head_s2_coding","rc":1,"wall_s":1,"peak_vram_mib":107,"vram_cap_ok":true,"max_rss_kb":338516}
[2026-11-26 07:15:19] run-failed: race_b25head_s2_coding rc=1: error: unsupported quantization in blk.64.ffn_gate.weight: type 2
[2026-11-26 07:15:19] run race_b25head_s2_id
[2026-11-26 07:15:20] done race_b25head_s2_id rc=1: {"tag":"race_b25head_s2_id","rc":1,"wall_s":0,"peak_vram_mib":107,"vram_cap_ok":true,"max_rss_kb":338436}
[2026-11-26 07:15:20] run-failed: race_b25head_s2_id rc=1: error: unsupported quantization in blk.64.ffn_gate.weight: type 2
resumed 124320
resumed 145050
resumed 457253
resumed 457336
resumed 458275

==================================================================
[2026-11-26 07:15:20] STAGE report
==================================================================
[2026-11-26 07:15:20] report: REPORT.md and figure written
# Ternary Bonsai 2.5 27B vs Ternary Bonsai 2 27B on the GTX 1070 Ti

Generated by `bench/bonsai25_vs_2.sh` (summary: `bench/bonsai25_vs_2_summary.py`). Engine runs: temp 0, seed 42, `taskset -c 0-3`, one GPU program at a time, VRAM cap 7373 MiB. Peak VRAM = highest `nvidia-smi` sample, RSS = max resident set of the engine process. A dagger marks a Bonsai 2 number taken from an earlier recorded run (other session) instead of this run.

## 1. Files and head tensors

| file | size (B) | block_count | tensors | tokenizer tokens | tokenizer sha256 (first 12) | blk.64/nextn tensors | blk.0 ssm_alpha / ssm_beta |
|---|---:|---|---:|---:|---|---:|---|
| `Ternary-Bonsai-2-27B-PTQ1_0.gguf` | 5,946,648,928 | 64 | 851 | 248320 | 49930cc8a751 | 0 | BF16 / BF16 |
| `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` | 5,993,834,848 | 64 | 851 | 248320 | 49930cc8a751 | 0 | F32 / F32 |
| `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` | 6,232,818,944 | 65 | 866 | 248320 | 49930cc8a751 | 15 | F32 / F32 |

Full tensor names, types and shapes: `probe.txt`. Same tokenizer hash on both models means the shared long prompts are valid for both.

**Type diff, Bonsai 2 versus each Bonsai 2.5 file** (tensors present in both whose ggml type differs):

- `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf`: BF16 -> F32 for 96 tensors (e.g. `blk.0.ssm_alpha.weight`, `blk.0.ssm_beta.weight`)
- `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`: BF16 -> F32 for 96 tensors (e.g. `blk.0.ssm_alpha.weight`, `blk.0.ssm_beta.weight`)

## 2. Gates and load check

- SASS gate: `SASS gate: PASS`
- ternary_ab_test: `ternary_ab_test: 180 cases, 180 bit-identical, 0 differ -> PASS`

- Bonsai 2: 48 tokens, 19 distinct ids, decode 17.33 tok/s, text: ` Paris. The capital of Germany is Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of Portugal is Lisbon. The capital of the Un`
- Bonsai 2.5: 2 tokens, 2 distinct ids, decode 15.73 tok/s, text: ` Paris.`

First 2 of 48 generated ids are identical between the two models (different weights, so a divergence is expected).

Verdict: SUSPICIOUS output (degenerate or empty)

## 3. Decode speed, VRAM and RSS versus context (depth probe, 32 steps at the end of the context)

| ctx | B2 tok/s | B2.5 tok/s | B2.5 / B2 | B2 VRAM MiB | B2.5 VRAM MiB | B2 RSS MiB | B2.5 RSS MiB | B2.5-mtp file (no MTP) tok/s / VRAM | B2.5-mtp file (MTP 2) tok/s / VRAM |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 512 | 16.88 | 16.86 | 0.999 | 5993 | 6039 | 665 | 666 | - | - |
| 4096 | 16.00 | 15.54 | 0.971 | 5993 | 6039 | 666 | 666 | 15.33 / 6039 | FAILED: error: unsupported quantization in blk.64.ffn_gate.weight: type 2 |
| 16384 | 14.81 | 14.38 | 0.971 | 6147 | 6191 | 668 | 669 | - | - |
| 32768 | 13.96 | 13.72 | 0.983 | 6351 | 6395 | 673 | 673 | 13.33 / 6395 | FAILED: error: unsupported quantization in blk.64.ffn_gate.weight: type 2 |
| 65536 | 11.82 | 11.64 | 0.984 | 6759 | 6803 | 680 | 681 | 11.49 / 6803 | FAILED: error: unsupported quantization in blk.64.ffn_gate.weight: type 2 |
| 98304 | 10.13 | 9.96 | 0.983 | 7167 | 7211 | 688 | 689 | - | - |
| 114688 | 9.46 | 9.34 | 0.987 | 7371 | 7287 | 693 | 693 | 9.36 / 7287 | FAILED: error: unsupported quantization in blk.64.ffn_gate.weight: type 2 |
| 131072 | 8.90 | 3.32 | 0.373 | 7349 | 7347 | 696 | 697 | 3.32 / 7347 | 3.32 / 7301 |

The probe measures the attention cost at depth, not a real prefill. A row `122880` is the fallback when 131072 was refused.

Real 4K prompt (`bench/prompt4k.txt`, 128 tokens, no MTP):

| model | prefill tok/s | decode tok/s | peak VRAM MiB | RSS MiB | load s |
|---|---:|---:|---:|---:|---:|
| Bonsai 2 | 67.4 | 16.66 | 6045 | 695 | 37.6 |
| Bonsai 2.5 | 66.2 | 0.00 | 6079 | 684 | 38.8 |

## 4. Needle and state round trip (prefill of the whole prompt, then the question from saved state)

| ctx | model | prefill tok/s | decode tok/s | peak VRAM MiB | RSS MiB | state MiB | answer | round trip |
|---:|---|---:|---:|---:|---:|---:|---|---|
| 4096 | Bonsai 2 | 66.2 | 15.50 | 5993 | 707 | 198 | yes | PASS |
| 4096 | Bonsai 2.5 | 64.8 | 15.33 | 6039 | 707 | 198 | yes | PASS |
| 32768 | Bonsai 2 | 54.5 | 12.86 | 6351 | 744 | 548 | yes | PASS |

==================================================================
[2026-11-26 07:15:20] STAGE pr: commit, push, gh pr create
==================================================================
[exp/bonsai-2.5-vs-2 4793065] exp: Bonsai 2.5 vs 2 rerun results (speed, VRAM, RAM, MTP, quality)
 64 files changed, 1252 insertions(+), 40 deletions(-)
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25_c131072_statetest.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25_c32768_statetest.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25_c4096_statetest.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25_c65536_statetest.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25_d114688_depth.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25_d131072_depth.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25_d16384_depth.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25_d32768_depth.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25_d4096_depth.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25_d512_depth.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25_d65536_depth.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25_d98304_depth.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25_p4k_s0.txt
 delete mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25_sanity.fail.txt
 rewrite qwen38-engine/bench/results/bonsai25_vs_2/raw/b25_sanity.txt (100%)
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25mtp_d114688_depth.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25mtp_d131072_depth.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25mtp_d32768_depth.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25mtp_d4096_depth.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25mtp_d65536_depth.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25mtpon_d114688_depth.fail.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25mtpon_d114688_depth.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25mtpon_d131072_depth.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25mtpon_d32768_depth.fail.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25mtpon_d32768_depth.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25mtpon_d4096_depth.fail.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25mtpon_d4096_depth.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25mtpon_d65536_depth.fail.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/b25mtpon_d65536_depth.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b25_base_coding.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b25_base_id.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b25_base_p512.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b25_r3_s2_coding.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b25_r3_s2_id.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b25_r3_s2_p512.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b25_uq4_s2_coding.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b25_uq4_s2_id.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b25_uq4_s2_p512.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b25head_s2_coding.fail.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b25head_s2_coding.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b25head_s2_id.fail.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b25head_s2_id.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b25head_s2_p512.fail.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b25head_s2_p512.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b25mtp_base_coding.fail.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b25mtp_base_coding.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b25mtp_base_id.fail.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b25mtp_base_id.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b25mtp_base_p512.fail.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b25mtp_base_p512.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b25mtp_builtin_s2_coding.fail.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b25mtp_builtin_s2_coding.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b25mtp_builtin_s2_id.fail.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b25mtp_builtin_s2_id.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b25mtp_builtin_s2_p512.fail.txt
 create mode 100644 qwen38-engine/bench/results/bonsai25_vs_2/raw/race_b25mtp_builtin_s2_p512.txt
To https://github.com/mcpe500/legacy1070qi38.git
   5bae7ff..4793065  exp/bonsai-2.5-vs-2 -> exp/bonsai-2.5-vs-2
Branch 'exp/bonsai-2.5-vs-2' set up to track remote branch 'exp/bonsai-2.5-vs-2' from 'origin'.
[2026-11-26 07:15:24] PR already exists (https://github.com/mcpe500/legacy1070qi38/pull/69): updating its body with the new REPORT.md
GraphQL: Projects (classic) is being deprecated in favor of the new Projects experience, see: https://github.blog/changelog/2024-05-23-sunset-notice-projects-classic/. (repository.pullRequests.nodes.0.projectCards)
[2026-11-26 07:15:25] WARNING: gh pr edit failed (gh auth?); the branch is pushed
[2026-11-26 07:15:25] finished. results: /home/ivan/kiroween-2026/legacy1070qi38/qwen38-engine/bench/results/bonsai25_vs_2
ivan@ivanserver:~/kiroween-2026/legacy1070qi38/qwen38-engine$ 
```
maksud saya sekarang sudah itu, jadi seakrang gimana
