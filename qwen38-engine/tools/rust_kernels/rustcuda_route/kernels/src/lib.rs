//! rust-cuda (rustc_codegen_nvvm, NVVM 7 / LLVM 7) route for the same kernels: gemv.rs is shared with the rustc-NVPTX route (copied by build.sh),
//! intr.rs differs only in smem_base() (cuda_std dynamic shared memory instead of the patched `rk_smem` symbol).
#![feature(asm_experimental_arch)]
pub mod intr;
pub mod gemv;
