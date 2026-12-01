# qwen38-rust-host

Opt-in Rust host prototype for qwen38-engine (max-tps FEAT-002). Not part of the default ninja build.

What it is: a Rust binary that links the engine's existing C++/CUDA objects through a small C ABI (`shim/shim.cpp`) and runs
the decode loop itself (same CUDA graph replay, same kernels), plus a bit-identical Rust port of the sampler
(`src/engine/sampler.cpp`, including mt19937_64) and of the byte-level BPE tokenizer (`src/engine/tokenizer.cpp`).

## Build

```
ninja -C build -j4 qwen38_rust_ffi                       # static lib: engine, tokenizer, sampler + shim (EXCLUDE_FROM_ALL)
cd tools/rust_host && taskset -c 0-3 cargo build --release -j 4
```
Needs rustc/cargo (`rustup`, user-local). Env: `QWEN_BUILD_DIR` (CMake build dir, default `../../build`), `LLAMA_BUILD` (ggml libs,
default `~/llama.cpp/build-iso3`), `CUDA_LIB`. `target/` is git-ignored.

## Run

```
B=target/release/qwen38-rust-host; M=~/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf
$B decode $M /tmp/lru_prompt.txt 128 4096 avx2     # greedy decode, prints ids + decode_tok_s (GPU; check nvidia-smi first)
$B depth  $M 102400 32 avx2                        # depth-bench loop, prints depth_ids (compare with QWEN_DEPTH_IDS=1 on the C++ binary)
$B sampler                                          # Rust vs C++ sampler on identical logits, 5 configs (no GPU)
$B tok $M file1 file2 ...                           # Rust vs C++ tokenizer, ids equality and timings (no GPU)
```
`scalar|avx2` selects the greedy argmax: scalar is the C++ loop, avx2 is an AVX2 two-pass first-maximum argmax (identical ids).

`ptx_check/check.sh` compiles the same int8 `__dp4a` row kernel with rustc (NVPTX, inline asm `dp4a`) and nvcc and compares the SASS.

## Results

`bench/max_tps/results/rust_vs_cpp.txt`, `rust_tok_microbench.txt`, `rust_sampler_microbench.txt`, `rust_kernel_sass_check.txt`,
`host_overhead_*.txt`; reasoning and decision in `bench/max_tps/EXPERIMENT-LOG.md` (E-M7 .. E-M11). Head-to-head harness: `bench/max_tps/run_rust.sh`, summary `bench/max_tps/rust_vs_cpp.py`.
