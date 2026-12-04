# Inkling 2 Mini (26B MoE, looped) on the GTX 1070 Ti: best quantization and layout

Branch `exp/inkling2-mini` (off `main` 9246700). Hardware: GTX 1070 Ti 8 GB (sm_61, 256 GB/s), Ryzen 5 2400G (4C/8T),
16 GB DDR4 (channel layout unknown), 4 GiB swap. Rules: one GPU program at a time, `taskset -c 0-3`, numbers only from
files in `results/`.

> **Raw results** (`results/*.json`, `.txt`, `.cmd`, `.vram`) are not in the repo tree. They are unchanged at the tag
> [`data-inkling2-mini-2026-11-30`](https://github.com/mcpe500/legacy1070qi38/tree/data-inkling2-mini-2026-11-30/qwen38-engine/bench/inkling2_mini/results)
> and in the [release of the same name](https://github.com/mcpe500/legacy1070qi38/releases/tag/data-inkling2-mini-2026-11-30)
> (tar.gz + per-file sha256). The scripts below write new results into `results/` locally, and git ignores them.

Model: `thinkingmachines/Inkling-2-Mini`, GGUF from `unsloth/Inkling-2-Mini-GGUF` revision `8078d149` (pinned in `manifest.tsv`,
sha256 = LFS oid, `fetch.sh` downloads and verifies).

## E-I0. Which runtime, and what the model looks like (2026-11-30)

**Runtime.** qwen38-engine is compile-time locked to the Qwen3.8-27B shape (`kHidden=5120`, `kLayers=64`), so it cannot load
Inkling. None of the local llama.cpp builds know the architecture either: `strings libllama.so | grep -ci inkling` = 0 for the
iso3 fork (36dbad3, 2026-11-14), `build-cuda`, and prism b12128. Upstream support landed in ggml-org/llama.cpp PR #32217
(merged 2026-11-14 23:51, after our fork point). Open follow-ups that matter here: #32695 (looped arch), #32777 (fit: prioritize
looped MoE layers in device memory), #33198, #33149 (CUDA software UE4M3/F8_E4M3 decode, used by NVFP4).
Action: shallow clone of upstream master `bf062c60` into `~/llama-upstream`, build `build-cuda61` (CUDA 12.6, arch 61, Release,
Ninja `-j4`, UI off).

**Architecture** (from `config.json` and the GGUF header of `UD-IQ3_XXS`, read with an HTTP range request, 25 MB):
- 24 blocks, hidden 2304, 24 query heads / 8 KV heads, head dim 128, vocab 201024.
- MoE in every block: 128 routed experts, 8 active, expert FFN 1152, no shared expert.
- **Looped core**: blocks 6–17 run 3 times (`loop.start 6`, `loop.end 18`, `loop.count 3`). Per token the model executes
  6 + 12×3 + 6 = **48 block passes** while storing 24 blocks of weights.
- Attention: 20 sliding-window blocks (window 1024) and 4 global blocks (5, 11, 17, 23). Two global blocks (11, 17) sit in the loop.
- No MTP tensors in the GGUF. The speculative drafter is a separate file (`dspark-Inkling-2-Mini-Q8_0.gguf`, 0.50 GB;
  llama.cpp `--spec-type draft-dspark`).

**Size breakdown, `UD-IQ3_XXS` (10.85 GiB):**

| Part | GiB | Types |
|---|---:|---|
| Routed experts (88 tensors) | 9.59 | NVFP4 3.56, IQ3_XXS 3.15, IQ2_S 1.82, IQ4_NL 0.71 |
| Attention, norms, short conv, loop gates | 0.69 | mostly Q8_0 |
| Embedding + output | 0.54 | Q5_K / Q4_K |
| Routers and biases | 0.03 | F32 |

Experts are 88 % of the file. Non-expert weights are 1.26 GiB and fit easily in VRAM.

**What decode has to read per token (estimate, before any measurement):**
- Experts: one block holds 9.59/24 = 0.40 GiB of experts. 8 of 128 are active, so about 25 MiB is read per block pass.
  Over 48 passes that is up to 1.2 GiB per token if every pass routes to different experts.
- Non-expert: 0.69/24 GiB per block × 48 passes + output head about 0.3 GiB = about 1.6 GiB per token, on the GPU.
- Global KV per token, if every loop pass keeps its own KV: (2 + 2×3) blocks × K+V × 8 × 128 × 2 B = 32 KiB (f16).
  32K context = 1 GiB, 128K = 4 GiB. Sliding-window KV is bounded by the 1024 window.

**Layout hypothesis.** 10.85 GiB does not fit 8 GB, so some experts must stay in system RAM (`-ot`/`--n-cpu-moe`). The 12 looped
blocks run 3 times, so their experts are 3× more valuable on the GPU than the 12 non-loop blocks. Putting exactly the looped
experts on the GPU costs 12 × 0.40 = 4.8 GiB (fits next to 1.26 GiB non-expert + KV + buffers in about 7.2 GiB) and leaves
12 × 25 MiB = 300 MiB per token for the CPU. llama.cpp's default `--n-cpu-moe N` moves the *first* N blocks, which are not
the best choice here (this is what PR #32777 is about). To test: default order vs loop-first order.

**Download.** The link gives about 1.2–1.6 MB/s (one curl stream 1.25 MB/s; a 50 MB Cloudflare test 0.44 MB/s while a download
ran). Order: `dspark` (0.50 GB), `UD-Q2_K_XL` (9.14 GB, about 2 h), `UD-IQ3_XXS` (11.66 GB, about 2.5 h).
Larger quants (Q3_K_XL 13.6, IQ4_XS 15.7, Q4_K_M 16.6 GB) need most of the 16 GB RAM for the CPU experts and hours more download.

## E-I1. CPU memory bandwidth (input for the layout model)

Hypothesis: the CPU-side experts are bound by DDR4 read bandwidth; the channel layout is unknown (AGENTS.md hardware table).
Action: `/tmp/bw.c` (AVX2 streaming read of a 2 GiB buffer, best of 5, `gcc -O3 -march=znver1 -fopenmp`), pinned `taskset -c 0-3`.
Measured: 32.1 GB/s with 4 threads, 22.0 GB/s with 1 thread.
Conclusion: 32 GB/s is above what one DDR4 channel can deliver (DDR4-3200 single channel peaks at 25.6 GB/s), so the RAM is very
likely dual channel. Ceiling for CPU experts with the loop-first layout: 300 MiB/token ÷ 32 GB/s ≈ 10 ms, about 100 tok/s.
The 4 Zen 1 cores dequantizing IQ/NVFP4 will probably be the real limit, not bandwidth.

## E-I2. Build and first run of UD-Q2_K_XL (9.14 GB)

Build: `~/llama-upstream/build-cuda61` (upstream `bf062c60`, `b1-bf062c6` in the banner) compiled without errors.
`UD-Q2_K_XL` sha256 verified. Header (`gguf` reader): experts 7.35 GiB (IQ2_S 2.23, NVFP4 1.96, Q2_0 1.07, IQ2_XXS 0.82,
IQ1_S 0.74, IQ2_XS 0.37, MXFP4 0.17), other 0.68 GiB, embed/output 0.47 GiB. Experts per block: blocks 0–4 0.213 GiB
(IQ1_S gate_up + Q2_0 down), the looped blocks 6–17 together 3.94 GiB, the non-loop blocks together 3.41 GiB.

Smoke test (`llama-cli -st`, loop-first layout, ctx 4096, temp 0): the answer to "Explain what a hash map is in two sentences"
is coherent (thinking mode on by default). The architecture loads and runs on sm_61, including the NVFP4 and MXFP4 experts.

## E-I3. Layout sweep, UD-Q2_K_XL (llama-bench, `-ngl 99 -fa on`, f16 KV, `results/q2kxl_*.json`)

"CPU blocks" = blocks whose routed experts (`ffn_*_exps`) stay in system RAM via `-ot ...=CPU`; everything else is on the GPU.
Peak VRAM source for every row: `results/<run>.txt` (`peak_vram_mib=`), cross-checked against the sampled series in
`results/<run>.vram` (max of the sampled MiB values; identical for all 18 llama-bench runs).

| Run | CPU blocks | pp512 tok/s | tg tok/s | peak VRAM MiB |
|---|---|---:|---:|---:|
| `q2kxl_cpuonly` (`-ngl 0`) | all, plus all non-expert weights | 11.41 (pp128) | 2.76 (tg32) | 4637 |
| `q2kxl_allcpuexp` | 0–23 | 48.87 | 3.17 | 5399 |
| `q2kxl_ncmoe12` (llama.cpp default order, `-ncmoe 12`) | 0–11 | 93.17 | 3.80 | 7445 |
| `q2kxl_loopfirst` | 0–5, 18–23 (all non-loop) | 94.06 | 5.83 | 6011 |
| `q2kxl_cpu6_0-5` (tg only) | 0–5 | - | 6.31 | 7409 |
| `q2kxl_cpu7_0_18-23` (tg only) | 0, 18–23 | - | 11.69 | 6603 |
| `q2kxl_cpu7_5_18-23` | 5, 18–23 | 125.10 | **15.99** | 7099 |
| `q2kxl_cpu6_18-23` | 18–23 | 139.94 | 16.79 | 7447 |
| `q2kxl_cpu7_down0-4` (tg only) | 5, 18–23, plus only `ffn_down` of 0–4 | - | 14.90 | 6015 |
| `q2kxl_cpu6_down0-4` (tg only) | 18–23, plus only `ffn_down` of 0–4 | - | 15.44 | 6365 |

What the numbers say:
1. **Loop-first beats the default order** at the same block count: 12 CPU blocks give 5.83 tok/s loop-first vs 3.80 with
   `-ncmoe 12` (+53 %). The default moves blocks 6–11, which run 3 times per token. This confirms the E-I0 hypothesis and the
   reason for upstream PR #32777.
2. **The quant type of the CPU experts matters more than their size.** Going from CPU {18–23} to {0, 18–23} adds block 0
   (0.213 GiB, IQ1_S gate_up + Q2_0 down): 59.6 → 85.5 ms/token (+26 ms). Adding block 5 instead (0.341 GiB, IQ2_XXS + NVFP4):
   59.6 → 62.5 ms (+3 ms). Moving only the Q2_0 `ffn_down` of blocks 0–4 to the CPU costs 62.5 → 67.1 ms for all five. So the
   **IQ1_S expert matmul is the slow path on the Zen 1 CPU** (about 25 ms per block); Q2_0, IQ2_S, NVFP4 and MXFP4 are cheap.
   Rule: IQ1_S experts stay on the GPU.
3. A profile of the loop-first run (`nsys`, CUDA graphs off, tg32) shows 1148 ms of GPU kernel time over about 33 tokens,
   about 35 ms per token, while a token takes 178 ms. The CPU experts were 80 % of the time in that layout.
4. Best speed that stays under the 7373 MiB project cap at small context: **CPU {5, 18–23}, 15.99 tok/s, pp512 125 tok/s,
   7099 MiB**. Best when VRAM is needed for context or a drafter: **CPU {18–23} + `ffn_down` of 0–4, 15.44 tok/s, 6365 MiB**.

## E-I4. Context and KV type, UD-Q2_K_XL

Peak VRAM source for every row: `results/<run>.txt` (`peak_vram_mib=`), cross-checked against `results/<run>.vram`.

| Run | Layout | Depth | KV | tg tok/s | peak VRAM MiB |
|---|---|---:|---|---:|---:|
| `q2kxl_cpu7_d16k_f16` | CPU {5, 18–23} | 16384 | f16 | 14.36 | 7763 |
| `q2kxl_cpu7_d16k_q8` | CPU {5, 18–23} | 16384 | q8_0 | 14.71 | 7413 |
| `q2kxl_cpu6_down0-4_d32k_q8` | CPU {18–23} + down 0–4 | 32768 | q8_0 | 13.75 | 7581 |

Decode drops only 8–11 % from depth 0 to 16K–32K, because 20 of 24 blocks use a 1024-token sliding window. VRAM is what
limits context: at 16K, f16 KV costs about 0.35 GiB more than q8_0, and q8_0 is not slower. Use `-ctk q8_0 -ctv q8_0`.
32K context goes over the 7373 MiB cap (7581) but stays under the 8105 MiB the card has. 16K with q8_0 is the safe setting.

Prefill: `-ub 1024` needs a 1.58 GiB compute buffer and runs out of memory with CPU {5, 18–23} (`q2kxl_cpu7_pp2048_ub`);
`-ub 512` gives 122.6 tok/s at pp2048.

## E-I5. Quality, UD-Q2_K_XL

`llama-perplexity`, WikiText-2 test, ctx 512, 100 chunks (`results/ppl_q2kxl.txt`): **PPL 7.4242 ± 0.11477**.
Inkling uses its own 201K-entry tokenizer, so this PPL cannot be compared with Qwen3.8 or Bonsai numbers (different token units).
It can be compared with the other Inkling quants.

## E-I6. Speculative decoding with the dspark drafter, UD-Q2_K_XL (llama-server, ctx 4096, q8_0 KV, CPU {5, 18–23})

`run_server.sh`, 3 chat prompts, 256 tokens, temp 0, seed 42.
Peak VRAM source for every row: `results/<run>.vram` (max of the sampled MiB series); the server runs have no `peak_vram_mib`
line, so the sampler file is the only source of the number.

| Run | code tok/s | explain tok/s | Indonesian tok/s | accepted / drafted | peak VRAM MiB |
|---|---:|---:|---:|---|---:|
| `srv_q2kxl_cpu7_nospec` | 15.69 | 15.64 | 15.70 | - | 6695 |
| `srv_q2kxl_cpu7_dspark` (`-ub 512`) | crash: CUDA OOM allocating a 337 MiB compute buffer | | | | 8073 |
| `srv_q2kxl_cpu7_dspark_ub128` (`-ub 128`) | 16.70 | 14.42 | 12.11 | 156/295, 141/342, 119/405 | 7461 |

dspark helps only on code (+6 %) and loses 8 % and 23 % on prose and Indonesian (acceptance 53 %, 41 %, 29 %). With experts on
the CPU, verifying 4 draft tokens routes each token to different experts, so the CPU side grows with the batch; the draft has to
be accepted often to pay for that. Output with dspark is **not identical** to the no-draft output (first difference at character
113, 410 and 247 of the reasoning text); batched verify changes the floating-point order. Decision: dspark stays off.
Note: all 256 tokens went into the thinking section for these prompts (Inkling thinks by default).

## E-I7. UD-IQ3_XXS (11.66 GB)

Header per block: blocks 0–8, 12, 18 use IQ2_S / IQ2_XS / IQ2_XXS gate_up; blocks 9–11, 13–17, 19–23 use IQ3_XXS gate_up.
`ffn_down` is NVFP4 in blocks 0–19 and IQ4_NL in 20–23. **No IQ1_S**, so no block is a slow CPU path. The looped experts total
4.88 GiB (Q2_K_XL: 3.94).
Peak VRAM source for every row: `results/<run>.txt` (`peak_vram_mib=`), cross-checked against `results/<run>.vram`.

| Run | Layout | Test | tok/s | peak VRAM MiB |
|---|---|---|---:|---:|
| `iq3xxs_loopfirst` | CPU {0–5, 18–23} | pp512 / tg64 | 71.91 / **12.57** | 7077 |
| `iq3xxs_ncmoe12` | `-ncmoe 12` (default order) | - | OOM: 2481 MiB compute buffer | 6233 |
| `iq3xxs_ncmoe13` | `-ncmoe 13` | - | OOM (same error) | 5895 |
| `iq3xxs_loopfirst_d16k_q8` | CPU {0–5, 18–23}, q8_0 KV | tg32 at depth 16384 | 11.60 | 7391 |

The loop-first layout is the only one that fits: all 12 non-loop blocks on the CPU, all 12 looped blocks on the GPU. Even with
12 CPU blocks, IQ3_XXS (12.57) is far faster than Q2_K_XL with 12 CPU blocks (5.83), because Q2_K_XL's CPU blocks 0–4 are IQ1_S.
No room is left for more experts on the GPU, and the default `-ncmoe` order cannot even create a context.

## E-I8. Quality, both quants

| Quant | File GB | WikiText-2 PPL (ctx 512, 100 chunks) | HellaSwag acc_norm, first 200 tasks |
|---|---:|---:|---:|
| UD-Q2_K_XL | 9.14 | 7.4242 ± 0.11477 | 77.0 % [70.7, 82.3] |
| UD-IQ3_XXS | 11.66 | **7.1826 ± 0.11058** | 79.0 % [72.8, 84.1] |

Sources: `ppl_q2kxl.txt`, `ppl_iq3xxs.txt`, `hs400_Q2_K_XL.txt` (row 200; that run was stopped at 225 of 400 by a tool timeout,
which does not change rows already printed), `hs200_IQ3_XXS.txt`.
PPL is 3.3 % lower with IQ3_XXS (both runs score the same text, so the difference is clearer than the error bars suggest).
The HellaSwag gap (+2 points) is inside the 95 % intervals of 200 tasks.

## E-I9. Server check at the recommended settings (llama-server, ctx 16384, q8_0 KV, 3 prompts × 256 tokens)

Peak VRAM source for every row: `results/<run>.vram` (max of the sampled MiB series).

| Run | Layout | code / explain / Indonesian tok/s | peak VRAM MiB |
|---|---|---|---:|
| `srv_q2kxl_cpu7_c16k` | Q2_K_XL, CPU {5, 18–23} | 15.85 / 15.64 / 15.84 | 6935 |
| `srv_iq3xxs_loopfirst_c16k` | IQ3_XXS, CPU {0–5, 18–23} | 12.34 / 12.28 / 12.37 | 7101 |

Both stay under the 7373 MiB cap with a 16K context.

## Conclusion (2026-11-30)

| Goal | Choice | Measured |
|---|---|---|
| Fastest | **UD-Q2_K_XL**, experts of blocks 5, 18–23 on the CPU, rest on the GPU, q8_0 KV, ctx 16K | 15.6–15.9 tok/s decode, pp512 125 tok/s, 6935 MiB, PPL 7.42 |
| Best quality that still fits | **UD-IQ3_XXS**, experts of all non-loop blocks (0–5, 18–23) on the CPU, q8_0 KV, ctx 16K | 12.3 tok/s decode, pp512 72 tok/s, 7101 MiB, PPL 7.18 |

Rules found for this model on this machine:
1. Put the **looped blocks 6–17 on the GPU first**; they run 3 times per token. llama.cpp's `-ncmoe N` takes blocks from 0
   upward and is 35 % slower (Q2_K_XL) or does not fit at all (IQ3_XXS).
2. Never leave **IQ1_S experts on the CPU** (about 25 ms per block per token on the Zen 1 cores); IQ2_S, IQ3_XXS, NVFP4, MXFP4,
   IQ4_NL and Q2_0 are cheap on the CPU.
3. Use **q8_0 KV**: same speed as f16, half the KV memory. Decode falls only 8–11 % at 16K–32K depth (sliding-window blocks).
4. **dspark speculative decoding does not pay off** with CPU experts (−23 % to +6 %, not identical output).
5. 32K context goes over the 7373 MiB cap; 16K is the safe maximum for both quants.

Not done (with reasons): KL divergence against a high-precision reference (Q8_K_XL is 22.9 GB, BF16 52 GB, about 4.5 h and 10 h at
the measured 1.3–1.8 MB/s; Q8_K_XL also needs more than 16 GB of RAM+VRAM); IQ4_XS and larger (15.7 GB or more, too close to
16 GB RAM for the CPU experts); porting qwen38-engine to this architecture (looped MoE + sliding-window attention + short conv, a
new engine path, not a parameter change).

## Reproduce

```bash
cd qwen38-engine/bench/inkling2_mini
./fetch.sh 'UD-Q2_K_XL|UD-IQ3_XXS'          # ~/models/inkling2-mini, sha256-checked
# llama.cpp upstream bf062c60, CUDA arch 61:
git clone https://github.com/ggml-org/llama.cpp ~/llama-upstream && git -C ~/llama-upstream checkout bf062c60187c94a50aa292ed79fda3e1f0e03ab1
cmake -G Ninja -S ~/llama-upstream -B ~/llama-upstream/build-cuda61 -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
taskset -c 0-3 ninja -C ~/llama-upstream/build-cuda61 -j4 llama-bench llama-server llama-cli llama-perplexity
./run_bench.sh q2kxl_cpu7_5_18-23 ~/models/inkling2-mini/Inkling-2-Mini-UD-Q2_K_XL.gguf -ngl 99 -fa on \
  -ot 'blk\.(5|1[89]|2[0-3])\.ffn_.*_exps\.=CPU' -p 512 -n 64 -r 2
./run_server.sh srv_q2kxl_cpu7_c16k ~/models/inkling2-mini/Inkling-2-Mini-UD-Q2_K_XL.gguf -ngl 99 -fa on -c 16384 \
  -ctk q8_0 -ctv q8_0 -ot 'blk\.(5|1[89]|2[0-3])\.ffn_.*_exps\.=CPU'
```
Every result file has a `.cmd` with the exact command line.
