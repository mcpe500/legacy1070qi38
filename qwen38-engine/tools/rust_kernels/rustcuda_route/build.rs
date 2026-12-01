use std::{env, path};
use cuda_builder::{CudaBuilder, NvvmArch};
fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=kernels");
    let out = path::PathBuf::from(env::var("OUT_DIR").unwrap());
    let dir = path::PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    CudaBuilder::new(dir.join("kernels")).arch(NvvmArch::Compute61).copy_to(out.join("kernels.ptx")).build().unwrap();
}
