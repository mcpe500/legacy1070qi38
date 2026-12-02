// Links the engine's existing C++/CUDA objects (libqwen38_rust_ffi.a and the libraries it needs) from the CMake build dir.
// QWEN_BUILD_DIR: CMake build dir that ran `ninja qwen38_rust_ffi` (default ../../build); LLAMA_BUILD: ggml shared libs dir.
use std::env;

fn main() {
    let manifest = env::var("CARGO_MANIFEST_DIR").unwrap();
    let build = env::var("QWEN_BUILD_DIR").unwrap_or_else(|_| format!("{manifest}/../../build"));
    let llama = env::var("LLAMA_BUILD").unwrap_or_else(|_| "/home/user/llama.cpp/build-iso3".to_string());
    let cuda = env::var("CUDA_LIB").unwrap_or_else(|_| "/usr/local/cuda-12.6/targets/x86_64-linux/lib".to_string());
    println!("cargo:rerun-if-env-changed=QWEN_BUILD_DIR");
    println!("cargo:rerun-if-changed={build}/libqwen38_rust_ffi.a");
    println!("cargo:rustc-link-search=native={build}");
    println!("cargo:rustc-link-search=native={llama}/bin");
    println!("cargo:rustc-link-search=native={cuda}");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{llama}/bin:{cuda}");
    for l in ["qwen38_rust_ffi", "gpu_cuda", "qmat", "gguf_index"] { println!("cargo:rustc-link-lib=static={l}"); }
    for l in ["ggml-cpu", "ggml", "ggml-base", "cudart", "cublas", "cublasLt"] { println!("cargo:rustc-link-lib=dylib={l}"); }
    println!("cargo:rustc-link-lib=static=culibos");
    for l in ["stdc++", "pthread", "dl", "rt"] { println!("cargo:rustc-link-lib=dylib={l}"); }
}
