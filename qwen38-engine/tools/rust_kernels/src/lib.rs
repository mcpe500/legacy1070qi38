//! Rust (NVPTX) ports of the qwen38-engine hot decode kernels. Built by build.sh (rustc -> PTX -> patch -> ptxas sm_61).
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]
#![allow(unexpected_cfgs)]
#![allow(clippy::missing_safety_doc)]
pub mod intr;
pub mod gemv;
pub mod tables;
pub mod attn;
pub mod dnrec;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! { loop {} }
