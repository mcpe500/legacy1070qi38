#!/usr/bin/env bash
# rust-cuda route (FEAT-RK E-RK8): builds the GEMV kernels with rustc_codegen_nvvm (NVVM 7.0.1 from CUDA 12.6, `.target sm_61` natively, no PTX patching).
# Needs (no sudo): the pinned nightly (rust-toolchain.toml, with rustc-dev), a clone of https://github.com/Rust-GPU/rust-cuda at RUSTCUDA (default /tmp/rustcuda/rust-cuda,
# the Cargo.toml paths point there), libclang.so (pip download libclang; unzip the wheel; LIBCLANG_PATH), an OpenSSL dev tree (built from source into /tmp/openssl-inst),
# and libz/libtinfo/libxml2 .so symlinks in /tmp/libs (only the runtime .so.N exist). See EXPERIMENT-LOG E-RK8 for the full list of obstacles.
set -eu
. "$HOME/.cargo/env"; here="$(cd "$(dirname "$0")" && pwd)"; cd "$here"
export CUDA_PATH=/usr/local/cuda-12.6 LIBCLANG_PATH="${LIBCLANG_PATH:-/tmp/libclang/libclang-18.1.1.data/platlib/clang/native}" BINDGEN_EXTRA_CLANG_ARGS="-I$(gcc -print-file-name=include)"
export OPENSSL_DIR=/tmp/openssl-inst OPENSSL_LIB_DIR=/tmp/openssl-inst/lib64 OPENSSL_INCLUDE_DIR=/tmp/openssl-inst/include
export LD_LIBRARY_PATH=/usr/local/cuda-12.6/nvvm/lib64:/tmp/openssl-inst/lib64:${LD_LIBRARY_PATH:-} LIBRARY_PATH=/tmp/libs
python3 kernels/src/intr_smem.patch.py ../src kernels/src
cp "${RUSTCUDA:-/tmp/rustcuda/rust-cuda}/Cargo.lock" kernels/Cargo.lock; cp rust-toolchain.toml kernels/
nice cargo build -j 4
ptx="$(find target -name kernels.ptx | head -1)"; mkdir -p out; cp "$ptx" out/rkcuda.ptx
/usr/local/cuda-12.6/bin/ptxas -arch=sm_61 -O3 -v out/rkcuda.ptx -o out/rkcuda.cubin 2> out/ptxas.txt; grep -E "registers" out/ptxas.txt | head -3
echo "built $here/out/rkcuda.cubin"
