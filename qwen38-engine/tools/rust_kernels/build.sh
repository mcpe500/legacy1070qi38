#!/usr/bin/env bash
# Build the Rust GPU kernels: rustc (nightly, NVPTX) -> PTX -> patch (.target sm_61, extern shared symbol, launch bounds) -> ptxas sm_61 -> cubin.
# Usage: build.sh [OUTDIR]   (default tools/rust_kernels/out, git-ignored). Env: RK_FEATURES="--cfg x" extra rustc flags, RK_OPT=3.
set -eu
. "$HOME/.cargo/env"; cd "$(dirname "$0")"; out="${1:-out}"; mkdir -p "$out"; N=/usr/local/cuda-12.6/bin
RUSTC_BOOTSTRAP=1 rustc --edition 2021 --target nvptx64-nvidia-cuda -C target-cpu=sm_70 -Cunsafe-allow-abi-mismatch=target-cpu -C opt-level=${RK_OPT:-3} \
  -C panic=abort -C debuginfo=0 --crate-type cdylib --emit=asm ${RK_FLAGS:-} -o "$out/rk.raw.ptx" src/lib.rs
python3 patch_ptx.py "$out/rk.raw.ptx" "$out/rk.ptx"
$N/ptxas -arch=sm_61 -O3 -v "$out/rk.ptx" -o "$out/rk.cubin" 2> "$out/ptxas.txt" || { cat "$out/ptxas.txt"; exit 1; }
grep -E "Function properties|registers|Compiling" "$out/ptxas.txt" | paste - - - | head -20 || true
echo "built $out/rk.cubin"
