# tools/rust_kernels: Rust (NVPTX) ports of the hot decode kernels (opt-in, FEAT-RK)

Device code in Rust for the GTX 1070 Ti (sm_61): `no_std` crate compiled by `rustc --target nvptx64-nvidia-cuda`, patched PTX, `ptxas -arch=sm_61`,
loaded by the C++ engine through the driver API. Nothing here runs unless `QWEN_RUST` is set; the default engine path is unchanged.

| kernel (Rust) | C++ original | `QWEN_RUST` bit |
|---|---|---|
| `rk_lpg_t1_nm{1,2,3}` (+ `rk_lpg_t1f_*` fused prologue, `QWEN_RUST_PRO=1`) | `gemv_ptq1_0_kernel_lpg<1, true, NM>` (PTQ1_0 decode GEMV, LM head) | 1 |
| `rk_attn_dec_iso3` | `attention_kernel_decode_iso3<false>` (iso3 decode attention) | 2 |
| `rk_dn_rec_vol` / `rk_dn_rec_plain` | `dn_rec_kernel<VOL>` (DeltaNet recurrence) | 4 |

Build: `tools/rust_kernels/build.sh [OUTDIR]` (needs `rustup` nightly with the `nvptx64-nvidia-cuda` target: `rustup toolchain install nightly --profile minimal -t nvptx64-nvidia-cuda`; `RUSTC_BOOTSTRAP=1` is set by the script).
Output `out/rk.cubin` (git-ignored). Run: `QWEN_RUST=3 QWEN_RUST_CUBIN=$PWD/tools/rust_kernels/out/rk.cubin build/qwen38-engine ...`.
Bit-identity check on real model data: add `QWEN_RUST_CHECK=1` (the C++ kernel produces the output, the Rust kernel runs on scratch, a device compare prints
`RK_CHECK gemv|attn|dn_rec mismatching_floats=N compared_floats=M` at exit; N must be 0).

Why a patch step (`patch_ptx.py`): rustc's LLVM has no `sm_61` target (it is emitted for sm_70 and the `.target` line is rewritten), cannot declare dynamic shared
memory (`.extern .shared rk_smem[]` is inserted) and has no launch bounds (`bounds.txt` -> `.maxntid` / `.minnctapersm`). `src/intr.rs` holds the inline-asm
intrinsics (dp4a, prmt, shfl.sync, ld.global.nc, ld/st.shared, `.rn`-less FP32 ops, the nvcc `expf` sequence).
`--cfg swcvt` (attn) selects the integer fp16 conversion of the original C++ kernel; the default is the hardware `cvt.f32.f16` (E-RK4).
Results and the attribution of every gain: `bench/max_tps/EXPERIMENT-LOG.md` E-RK1 ..
