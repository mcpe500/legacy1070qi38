#!/usr/bin/env bash
# Is a Rust (NVPTX) __dp4a inner loop any better than nvcc's? Compile the same one-row int8 dot kernel both ways, ptxas for sm_61, compare SASS.
# rustc's LLVM no longer accepts target-cpu=sm_61: emit sm_70 PTX (scalar dp4a PTX is arch independent) and patch the .target line.
set -eu
. "$HOME/.cargo/env"; cd "$(dirname "$0")"; t="$(mktemp -d)"; N=/usr/local/cuda-12.6/bin
RUSTC_BOOTSTRAP=1 rustc --target nvptx64-nvidia-cuda -C target-cpu=sm_70 -Cunsafe-allow-abi-mismatch=target-cpu -C opt-level=3 --crate-type cdylib --emit=asm -o "$t/k.ptx" k.rs
sed -i 's/\.target sm_70/.target sm_61/' "$t/k.ptx"; $N/ptxas -arch=sm_61 -O3 "$t/k.ptx" -o "$t/rs.cubin"
$N/nvcc -arch=sm_61 -O3 -cubin k.cu -o "$t/cu.cubin"
for f in rs cu; do echo "== $f: $($N/cuobjdump -sass "$t/$f.cubin" | grep -cE '^\s+/\*[0-9a-f]{4}\*/') SASS instructions, IDP.4A x$($N/cuobjdump -sass "$t/$f.cubin" | grep -c 'IDP.4A'), HFMA2/HMUL2 x$($N/cuobjdump -sass "$t/$f.cubin" | grep -cE 'HFMA2|HMUL2')"; done
