cmake_minimum_required(VERSION 3.20)
# Default arch: the local GTX 1070 Ti (sm_61). An explicit -DCMAKE_CUDA_ARCHITECTURES (the T4/Colab
# notebook passes 75; CUDA 13 dropped sm_61, so the old hard set() broke every Colab configure) wins.
# Checked BEFORE project(): CUDA language enablement only seeds its own default into the cache when the
# variable is still undefined, so this guard runs ahead of it.
if(NOT DEFINED CACHE{CMAKE_CUDA_ARCHITECTURES})
    set(CMAKE_CUDA_ARCHITECTURES 61 CACHE STRING
        "CUDA architectures (61 = local GTX 1070 Ti; pass 75 for the T4 / Colab)" FORCE)
endif()
project(qwen38_engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
# Pascal GP104 only (GTX 1070 Ti). PTX fallbacks are not built.
# (the default CMAKE_CUDA_ARCHITECTURES is set above, guarded: -D overrides it)

# Host flags for the Ryzen 5 2400G (znver1, AVX2, FMA). CUDA host code gets the same flags via -Xcompiler.
foreach(flag -O3 -march=znver1 -mavx2 -mfma -Wall -Wextra)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:${flag}>)
endforeach()
add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-O3>)
foreach(flag -march=znver1 -mavx2 -mfma)
  add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${flag}>)
endforeach()

# Baseline llama.cpp tree: only ggml headers and libggml (quant dequantization, decision D1).
set(LLAMA_SRC "$ENV{HOME}/llama.cpp" CACHE PATH "llama.cpp source tree (ggml headers)")
set(LLAMA_BUILD "${LLAMA_SRC}/build-iso3" CACHE PATH "llama.cpp build tree with libggml")

find_library(GGML_LIB ggml PATHS "${LLAMA_BUILD}/bin" HINTS ENV LD_LIBRARY_PATH REQUIRED)
find_library(GGML_BASE_LIB ggml-base PATHS "${LLAMA_BUILD}/bin" HINTS ENV LD_LIBRARY_PATH REQUIRED)
find_library(GGML_CPU_LIB ggml-cpu PATHS "${LLAMA_BUILD}/bin" HINTS ENV LD_LIBRARY_PATH REQUIRED)
find_package(CUDAToolkit REQUIRED)

add_library(gguf_index STATIC src/packer/gguf_index.cpp)
target_include_directories(gguf_index PUBLIC src/packer src/common "${LLAMA_SRC}/ggml/include")
target_link_libraries(gguf_index PUBLIC ${GGML_LIB} ${GGML_BASE_LIB})

add_library(cpu_ref STATIC src/cpu/cpu_ops.cpp src/cpu/dn_layer.cpp src/cpu/ternary_cpu.cpp)
target_include_directories(cpu_ref PUBLIC src/cpu src/common src/packer "${LLAMA_SRC}/ggml/include")
target_link_libraries(cpu_ref PUBLIC gguf_index ${GGML_LIB} ${GGML_BASE_LIB})

add_executable(layer01_parity tests/layer01_parity.cpp)
target_link_libraries(layer01_parity PRIVATE cpu_ref pthread)
set_target_properties(layer01_parity PROPERTIES BUILD_RPATH "${LLAMA_BUILD}/bin")


# Reference tensor dumper (test tool, built against the baseline llama.cpp tree). An explicit
# -DLLAMA_LIB / -DLLAMA_COMMON_LIB (the T4/Colab notebook globs them out of ${LLAMA_BUILD}) wins over the
# search; the HINTS keep a plain configure working when the fork put the libs elsewhere in the tree.
find_library(LLAMA_LIB llama PATHS "${LLAMA_BUILD}/bin" HINTS ENV LD_LIBRARY_PATH REQUIRED)
find_library(LLAMA_COMMON_LIB llama-common PATHS "${LLAMA_BUILD}/bin" HINTS ENV LD_LIBRARY_PATH REQUIRED)
add_executable(dump_ref_tensors tests/tools/dump_ref_tensors.cpp)
target_include_directories(dump_ref_tensors PRIVATE "${LLAMA_SRC}/common" "${LLAMA_SRC}/include"
                           "${LLAMA_SRC}/ggml/include" "${LLAMA_SRC}/vendor")
target_link_libraries(dump_ref_tensors PRIVATE ${LLAMA_COMMON_LIB} ${LLAMA_LIB} ${GGML_LIB} ${GGML_BASE_LIB} pthread)
set_target_properties(dump_ref_tensors PROPERTIES BUILD_RPATH "${LLAMA_BUILD}/bin")

# Stage 2 engine: CPU forward, tokenizer, static arena, streaming residency.
add_library(qmat STATIC src/cpu/qmat.cpp src/cpu/mt_dot.cpp src/cpu/ternary_cpu.cpp)
target_include_directories(qmat PUBLIC src/cpu src/packer src/common "${LLAMA_SRC}/ggml/include")
target_link_libraries(qmat PUBLIC gguf_index ${GGML_CPU_LIB} ${GGML_LIB} ${GGML_BASE_LIB} pthread)

# Multi-token W4A8 kernel self-test (Point A): mt_dot vs ggml vec_dot on random quantized blocks.
add_executable(mt_dot_test tests/mt_dot_test.cpp src/cpu/mt_dot.cpp src/cpu/qmat.cpp src/cpu/ternary_cpu.cpp)
target_include_directories(mt_dot_test PRIVATE src/cpu src/common src/packer "${LLAMA_SRC}/ggml/include")
target_link_libraries(mt_dot_test PRIVATE gguf_index ${GGML_CPU_LIB} ${GGML_LIB} ${GGML_BASE_LIB} pthread)

# Point D evidence: scan every blk.<L>.ssm_a tensor and prove no head is -1.0 (identity invalid).
add_executable(ssm_a_scan tests/ssm_a_scan.cpp)
target_link_libraries(ssm_a_scan PRIVATE gguf_index)

# The WebUI is compiled into the binary as a byte array.
set(WEBUI_CPP "${CMAKE_BINARY_DIR}/webui_index.cpp")
add_custom_command(OUTPUT "${WEBUI_CPP}"
  COMMAND ${CMAKE_COMMAND} -DINPUT=${CMAKE_SOURCE_DIR}/webui/index.html -DOUTPUT=${WEBUI_CPP} -DSYMBOL=kWebuiIndex -P ${CMAKE_SOURCE_DIR}/cmake/embed.cmake
  DEPENDS webui/index.html cmake/embed.cmake VERBATIM)

# The admin dashboard is compiled into the binary as a byte array.
set(ADMIN_CPP "${CMAKE_BINARY_DIR}/webui_admin.cpp")
add_custom_command(OUTPUT "${ADMIN_CPP}"
  COMMAND ${CMAKE_COMMAND} -DINPUT=${CMAKE_SOURCE_DIR}/webui/admin.html -DOUTPUT=${ADMIN_CPP} -DSYMBOL=kAdminIndex -P ${CMAKE_SOURCE_DIR}/cmake/embed.cmake
  DEPENDS webui/admin.html cmake/embed.cmake VERBATIM)
# Temml LaTeX-to-MathML library (MIT), served at /assets/temml.js.
set(TEMML_CPP "${CMAKE_BINARY_DIR}/webui_temml.cpp")
add_custom_command(OUTPUT "${TEMML_CPP}"
  COMMAND ${CMAKE_COMMAND} -DINPUT=${CMAKE_SOURCE_DIR}/webui/temml.min.js -DOUTPUT=${TEMML_CPP} -DSYMBOL=kTemmlJs -P ${CMAKE_SOURCE_DIR}/cmake/embed.cmake
  DEPENDS webui/temml.min.js cmake/embed.cmake VERBATIM)
set_source_files_properties(third_party/cpp-httplib/httplib.cpp PROPERTIES COMPILE_OPTIONS "-w")

add_executable(qwen38-engine
  src/engine/main.cpp src/engine/engine.cpp src/engine/tokenizer.cpp src/engine/alloc_guard.cpp
  src/engine/sampler.cpp src/engine/generator.cpp src/engine/server.cpp src/engine/dump_targets.cpp
  third_party/cpp-httplib/httplib.cpp "${WEBUI_CPP}" "${ADMIN_CPP}" "${TEMML_CPP}"
  src/cpu/cpu_ops.cpp)
target_include_directories(qwen38-engine PRIVATE src/engine src/cpu src/packer src/cuda third_party third_party/cpp-httplib "${LLAMA_SRC}/ggml/include")
target_link_libraries(qwen38-engine PRIVATE gpu_cuda qmat gguf_index ${GGML_CPU_LIB} ${GGML_LIB} ${GGML_BASE_LIB} CUDA::cudart pthread)
# BUILD_RPATH finds the ggml libraries in the llama.cpp build tree during development. The install
# step skips the RPATH rewrite on purpose (SKIP_INSTALL_RPATH): cmake's RPATH_CHANGE rejects the
# multi-entry RUNPATH, and the release workflow (issue #87) points the binary at $ORIGIN/lib with
# patchelf after copying the versioned ggml libraries.
set_target_properties(qwen38-engine PROPERTIES BUILD_RPATH "${LLAMA_BUILD}/bin" SKIP_INSTALL_RPATH ON)

# Release tarball layout (issue #87): the binary at the root, the model downloader next to it.
# The binary is copied with install(FILES) on purpose: cmake's install-time RPATH_CHANGE rejects
# the multi-entry RUNPATH even with SKIP_INSTALL_RPATH, and the release workflow points the
# binary at $ORIGIN/lib with patchelf afterwards. The ggml libraries are copied with their
# version symlinks by the workflow too (install(FILES) would flatten them to unversioned names).
# install(PROGRAMS) keeps the executable bit on both files (install(FILES) strips it).
install(PROGRAMS "$<TARGET_FILE:qwen38-engine>" DESTINATION .)
install(PROGRAMS scripts/get_models.sh DESTINATION .)

# Optional Rust host prototype (tools/rust_host, max-tps FEAT-002): C ABI over Engine / Tokenizer / Sampler.
# Not part of the default build: `ninja -C build qwen38_rust_ffi`, then `cargo build --release -j 4` in tools/rust_host.
add_library(qwen38_rust_ffi STATIC EXCLUDE_FROM_ALL
  tools/rust_host/shim/shim.cpp src/engine/engine.cpp src/engine/tokenizer.cpp src/engine/alloc_guard.cpp src/engine/sampler.cpp src/cpu/cpu_ops.cpp)
target_include_directories(qwen38_rust_ffi PRIVATE src/engine src/cpu src/packer src/cuda third_party "${LLAMA_SRC}/ggml/include")
target_link_libraries(qwen38_rust_ffi PUBLIC gpu_cuda qmat gguf_index ${GGML_CPU_LIB} ${GGML_LIB} ${GGML_BASE_LIB} CUDA::cudart pthread)

# Stage 3 foundation: shared host code (iso3 reference, fp16 bit helpers) and its test.
add_library(iso3_ref STATIC src/common/iso3_ref.cpp)
target_include_directories(iso3_ref PUBLIC src/common)
target_compile_options(iso3_ref PRIVATE -ffp-contract=off)

# DFly2 shared-KV selection core (issue #70 E-D2b): pure-CPU test of the exact header the device kernel uses.
add_executable(dfly2_select_test tests/dfly2_select_test.cpp)
set_target_properties(dfly2_select_test PROPERTIES CXX_STANDARD 17)
target_compile_options(dfly2_select_test PRIVATE -DDFLY2_HOST_ONLY)
target_include_directories(dfly2_select_test PRIVATE src/cuda)

add_executable(argmax_test tests/argmax_test.cpp)
target_include_directories(argmax_test PRIVATE src/engine)

add_executable(think_tracker_test tests/think_tracker_test.cpp)
target_include_directories(think_tracker_test PRIVATE src/engine)

add_executable(foundation_test tests/foundation_test.cpp)
target_compile_options(foundation_test PRIVATE -mf16c)
target_include_directories(foundation_test PRIVATE src/common "${LLAMA_SRC}/ggml/include")
target_link_libraries(foundation_test PRIVATE iso3_ref ${GGML_LIB} ${GGML_BASE_LIB})
set_target_properties(foundation_test PROPERTIES BUILD_RPATH "${LLAMA_BUILD}/bin")

# Stage 3 CUDA kernels (sm_61): quantized GEMV, FP32 operators, iso3 KV store, and the GPU layer runner.
add_library(gpu_cuda STATIC
  src/cuda/gemv.cu src/cuda/dp4a_gemv.cu src/cuda/ops.cu src/cuda/iso3_quant.cu src/cuda/q8_gemv.cu src/cuda/gpu_layers.cu src/cuda/ternary_gemv.cu src/cuda/head_topk.cu
  src/cuda/rust_kernels.cu src/cuda/ternary_f16.cu src/cuda/attn_i8_qres.cu src/cuda/loop_ops.cu src/cuda/loop_adapter.cpp)
target_include_directories(gpu_cuda PUBLIC src/cuda src/common src/packer)
target_include_directories(gpu_cuda PRIVATE third_party)
target_link_libraries(gpu_cuda PUBLIC CUDA::cudart CUDA::cublas CUDA::cuda_driver)
# The iso3 quantizer must reproduce the CPU bytes exactly, so fused multiply-add contraction is off in that file only.
set_source_files_properties(src/cuda/iso3_quant.cu PROPERTIES COMPILE_OPTIONS "--fmad=false")

add_executable(q8_gemv_parity tests/cuda/q8_gemv_parity.cu)
target_include_directories(q8_gemv_parity PRIVATE "${LLAMA_SRC}/ggml/include")
target_link_libraries(q8_gemv_parity PRIVATE gpu_cuda gguf_index ${GGML_LIB} ${GGML_BASE_LIB} CUDA::cudart)
set_target_properties(q8_gemv_parity PROPERTIES BUILD_RPATH "${LLAMA_BUILD}/bin")

add_executable(gemv_parity tests/cuda/gemv_parity.cu)
target_include_directories(gemv_parity PRIVATE "${LLAMA_SRC}/ggml/include")
target_link_libraries(gemv_parity PRIVATE gpu_cuda qmat gguf_index ${GGML_CPU_LIB} ${GGML_LIB} ${GGML_BASE_LIB} CUDA::cudart pthread)
set_target_properties(gemv_parity PROPERTIES BUILD_RPATH "${LLAMA_BUILD}/bin")

# F32 / BF16 ssm_alpha and ssm_beta GEMV (Bonsai 2.5 / 2) against a double reference, synthetic weights, needs a GPU but no model.
add_executable(gemv_f32_parity tests/cuda/gemv_f32_parity.cu)
target_link_libraries(gemv_f32_parity PRIVATE gpu_cuda CUDA::cudart)

add_executable(gpu_layers_parity tests/cuda/gpu_layers_parity.cpp)
target_link_libraries(gpu_layers_parity PRIVATE gpu_cuda gguf_index CUDA::cudart)
set_target_properties(gpu_layers_parity PROPERTIES BUILD_RPATH "${LLAMA_BUILD}/bin")

# Regression for the dump lm_head corruption (beta accumulated stale buffer contents into chunks 1..N-1 of
# the 32768-row head GEMM): fills the output with garbage and requires idempotency + CPU-reference parity.
# Runs on any GPU through ternary_f16_gemm_pre (pure cublas); the >= 750 dequant/Tensor Core path is
# additionally exercised when the device supports it.
add_executable(ternary_f16_test tests/cuda/ternary_f16_test.cu)
target_link_libraries(ternary_f16_test PRIVATE gpu_cuda CUDA::cudart)

# head_topk kernel vs a CPU reference (max/lse/top-K descending, ties to the lower id): runs on sm_61 too.
add_executable(head_topk_test tests/cuda/head_topk_test.cu)
target_link_libraries(head_topk_test PRIVATE gpu_cuda CUDA::cudart)
add_executable(head_argmax_test tests/cuda/head_argmax_test.cu)
target_link_libraries(head_argmax_test PRIVATE gpu_cuda CUDA::cudart)

add_executable(iso3_gpu_test tests/cuda/iso3_gpu_test.cu)
target_link_libraries(iso3_gpu_test PRIVATE gpu_cuda iso3_ref CUDA::cudart)

# Long-context attention (fast vs tiled kernel, tiled vs double reference up to 131072 positions).
add_executable(dn_rec_ab_test tests/cuda/dn_rec_ab_test.cu)
target_link_libraries(dn_rec_ab_test PRIVATE gpu_cuda CUDA::cudart)
add_executable(ternary_bench tests/cuda/ternary_bench.cu)
target_link_libraries(ternary_bench PRIVATE gpu_cuda CUDA::cudart)
add_executable(quant_roofline_bench bench/quant_roofline_bench.cu)
target_link_libraries(quant_roofline_bench PRIVATE gpu_cuda CUDA::cudart)
add_executable(f16_cvt_exhaustive tests/cuda/f16_cvt_exhaustive.cu)
target_include_directories(f16_cvt_exhaustive PRIVATE src/common)
add_executable(attn_micro bench/max_tps/attn_micro.cu)
target_link_libraries(attn_micro PRIVATE gpu_cuda CUDA::cudart)
add_executable(gemv_micro bench/max_tps/gemv_micro.cu)
target_link_libraries(gemv_micro PRIVATE gpu_cuda CUDA::cudart)
add_executable(ptq1_multi_test tests/cuda/ptq1_multi_test.cu)
target_link_libraries(ptq1_multi_test PRIVATE gpu_cuda CUDA::cudart)
add_executable(ternary_ab_test tests/cuda/ternary_ab_test.cu)
target_link_libraries(ternary_ab_test PRIVATE gpu_cuda CUDA::cudart)

# Q2_K (ggml type 10) GPU GEMV parity against the libggml dequantizer, synthetic weights, T = 1/3/16/64.
add_executable(q2_k_parity tests/cuda/q2_k_parity.cu)
target_include_directories(q2_k_parity PRIVATE "${LLAMA_SRC}/ggml/include")
target_link_libraries(q2_k_parity PRIVATE gpu_cuda ${GGML_LIB} ${GGML_BASE_LIB} CUDA::cudart)
set_target_properties(q2_k_parity PROPERTIES BUILD_RPATH "${LLAMA_BUILD}/bin")

# Q4_0 (ggml type 2, Bonsai 2.5 built-in MTP head) GPU GEMV parity against the libggml dequantizer, T = 1/3/16/64.
add_executable(q4_0_parity tests/cuda/q4_0_parity.cu)
target_include_directories(q4_0_parity PRIVATE "${LLAMA_SRC}/ggml/include")
target_link_libraries(q4_0_parity PRIVATE gpu_cuda ${GGML_LIB} ${GGML_BASE_LIB} CUDA::cudart)
set_target_properties(q4_0_parity PROPERTIES BUILD_RPATH "${LLAMA_BUILD}/bin")

# Verification batch T = 17: lossless identity (T=17 vs T=5 vs single rows), FP64 parity, and latency.
add_executable(verify_t17_test tests/cuda/verify_t17_test.cu)
target_link_libraries(verify_t17_test PRIVATE gpu_cuda iso3_ref CUDA::cudart)

# DeltaNet rollback for a verification batch of 17 rows (snapshot + conv/recurrence replay, keep = 1..17).
add_executable(dn_rollback_test tests/cuda/dn_rollback_test.cu)
target_link_libraries(dn_rollback_test PRIVATE gpu_cuda CUDA::cudart)

# Numeric gate for the opt-in PTQ1_0 fast-prefill kernel (fast = true): cosine >= 0.99999 against an
# FP64 reference, and a greedy token identical to the default path at every prefill T.
add_executable(ptq1_fast_gate tests/cuda/ptq1_fast_gate.cu)
target_link_libraries(ptq1_fast_gate PRIVATE gpu_cuda CUDA::cudart)
# Gate of the default PTQ1_0 decode kernel (lane per group, T <= 5): FP64 reference and bit-identity across T.
add_executable(ptq1_lpg_test tests/cuda/ptq1_lpg_test.cu)
target_link_libraries(ptq1_lpg_test PRIVATE gpu_cuda CUDA::cudart)
add_executable(attn_long_test tests/cuda/attn_long_test.cu)
target_link_libraries(attn_long_test PRIVATE gpu_cuda iso3_ref CUDA::cudart)

# Prepared ternary path (Ternary Bonsai 2 27B, Q2_0 + Hadamard activations): kernel test against libggml and a double reference.
add_executable(ternary_test tests/cuda/ternary_test.cu)
target_include_directories(ternary_test PRIVATE "${LLAMA_SRC}/ggml/include")
target_link_libraries(ternary_test PRIVATE gpu_cuda ${GGML_LIB} ${GGML_BASE_LIB} CUDA::cudart)
set_target_properties(ternary_test PROPERTIES BUILD_RPATH "${LLAMA_BUILD}/bin")

add_executable(ternary_real_test tests/cuda/ternary_real_test.cu)
target_include_directories(ternary_real_test PRIVATE "${LLAMA_SRC}/ggml/include")
target_link_libraries(ternary_real_test PRIVATE gpu_cuda gguf_index ${GGML_LIB} ${GGML_BASE_LIB} CUDA::cudart)
set_target_properties(ternary_real_test PROPERTIES BUILD_RPATH "${LLAMA_BUILD}/bin")

# Looped-Qwen3.8 adapter: host loader (strict validation, head-order permutation) and the FP32 CUDA ops (Tier A tests).
add_executable(loop_adapter_test tests/loop_adapter_test.cpp)
target_compile_definitions(loop_adapter_test PRIVATE LOOP_FIXTURE="${CMAKE_SOURCE_DIR}/tests/fixtures/loop_adapter_fixture.txt")
target_link_libraries(loop_adapter_test PRIVATE gpu_cuda CUDA::cudart)
add_executable(loop_ops_test tests/cuda/loop_ops_test.cu)
target_link_libraries(loop_ops_test PRIVATE gpu_cuda CUDA::cudart)
# Tier B glue dump: a real forward of the looped path on the real model, every adapter op input/output tapped (needs a GPU and the model).
add_executable(loop_glue_dump tests/cuda/loop_glue_dump.cpp src/engine/engine.cpp src/engine/tokenizer.cpp src/cpu/cpu_ops.cpp)
target_include_directories(loop_glue_dump PRIVATE src/engine src/cpu src/packer src/cuda third_party "${LLAMA_SRC}/ggml/include")
target_link_libraries(loop_glue_dump PRIVATE gpu_cuda qmat gguf_index ${GGML_CPU_LIB} ${GGML_LIB} ${GGML_BASE_LIB} CUDA::cudart pthread)
set_target_properties(loop_glue_dump PROPERTIES BUILD_RPATH "${LLAMA_BUILD}/bin")
# Tier C invariants on the real model: cached decode == prefill, chunk invariance, rollback, NLL (mapping experiment).
add_executable(loop_invariants_test tests/cuda/loop_invariants_test.cpp src/engine/engine.cpp src/engine/generator.cpp src/engine/sampler.cpp src/engine/alloc_guard.cpp src/engine/tokenizer.cpp src/cpu/cpu_ops.cpp)
target_include_directories(loop_invariants_test PRIVATE src/engine src/cpu src/packer src/cuda third_party "${LLAMA_SRC}/ggml/include")
target_link_libraries(loop_invariants_test PRIVATE gpu_cuda qmat gguf_index ${GGML_CPU_LIB} ${GGML_LIB} ${GGML_BASE_LIB} CUDA::cudart pthread)
set_target_properties(loop_invariants_test PROPERTIES BUILD_RPATH "${LLAMA_BUILD}/bin")

# Stop-string filter of the server (header-only), unit test.
add_executable(stop_filter_test tests/stop_filter_test.cpp)
target_include_directories(stop_filter_test PRIVATE src/engine)
