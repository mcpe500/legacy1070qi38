// Ternary path for Ternary Bonsai 2 27B on sm_61 (wired into the engine since a89f467; v2 kernels since exp/bonsai-128k-context).
//
// Weights: GGUF Q2_0 (ggml type 42), blocks of 64 weights = fp16 scale d + 16 bytes of 2-bit codes (element j at bits 2j of the
// block; value = (code - 1) * d, codes 0..2 for ternary {-1, 0, +1}). Rows are 18-byte blocks, so loads are 2-byte aligned.
// Activations: the weights are stored in a Hadamard-rotated basis (prism.hadamard.*), so every input vector is first rotated:
//   x' = H_1024 (s * x) blockwise over the input dimension (normalized Sylvester-Walsh-Hadamard, block 1024, explicit signs s).
// GEMV: x' is quantized to Q8_1 (ActQ8, blocks of 32) and dotted with __dp4a. The 2-bit codes are unpacked with lop3.b32 into
// four int8x4 words whose lanes hold weights {k, k+4, k+8, k+12}; the matching activation lanes are gathered with prmt.b32
// (__byte_perm), so no table lookup and no per-lane shift is needed. Per activation block b of 32 values:
//   sum_j (code_j - 1) d q_j dx_b = d * (dx_b * sum_j code_j q_j - sx_b),  sx_b = dx_b * sum_j q_j.
// FP32 accumulation, fp16 scales decoded with integer bit operations: no half-precision arithmetic (SASS gate).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "dp4a_gemv.cuh"   // ActQ8

constexpr int kGtQ2_0 = 42;          // ggml type id of Q2_0
constexpr int kQ2_0BlockBytes = 18;  // fp16 + 64 x 2 bit

// y[t][i] = (1/32) * H_1024 (signs * x[t])  over each 1024-value block of a row of `width` values (width % 1024 == 0).
// signs: device [width] of +1/-1 (FP32). x may alias y.
cudaError_t ternary_rotate(const float * x, const float * signs, float * y, int width, int T, cudaStream_t s);

// y[t][o] = sum_i W[o][i] * x'[t][i] with x' quantized in `a` (in % 64 == 0).
cudaError_t gemv_q2_0_dp4a(const uint8_t * W, int64_t in, int64_t out, const ActQ8 & a, int64_t T, float * y, cudaStream_t s);

// y[t][o] = sum_i W[o][i] * x'[t][i] for the PTQ1_0 packing (type 143: one fp16 scale per 128 values at offset 26,
// 26 payload bytes of base-3 digits). `in` must be a multiple of 128. Needs ternary_ptq1_init() once.
// fast=false keeps the reference FP32 group order (bit-identical), and only decode (T <= 5) and the measured
// prefill tiles use it. Decode (T <= 5) defaults to the lane-per-group kernel (QWEN_PTQ1_DEC=4): its own fixed FP32
// order, gated by tests/cuda/ptq1_lpg_test.cu (FP64 reference, rows bit-identical across T = 1..5); QWEN_PTQ1_DEC=3
// selects the v3 kernel that ternary_ab_test pins bit-identical to the reference. fast=true is the relaxed-order variant (two independent FP32 group accumulators, tile picked
// by QWEN_PTQ1_FAST); it is exercised by tests/cuda/ptq1_fast_gate.cu only: on this card it is a measured loss
// (bench/quant_roofline_bench.cu --fast: 0.95x-1.00x on the GEMV, 0.76x on the engine prefill, greedy tokens diverge
// at step 16), so the engine never calls it.
cudaError_t gemv_ptq1_0_dp4a(const uint8_t * W, int64_t in, int64_t out, const ActQ8 & a, int64_t T, float * y,
                             cudaStream_t s, bool fast = false);
// Several PTQ1_0 matrices that share the input vector `a` (same `in`), one launch for T <= 5 (decode and MTP verify): y[i] = W[i] * x for
// n = 2 or 3 matrices of outs[i] rows (each a multiple of 32). Row results equal the single launches bit for bit (same kernel body, same
// FP32 order); only the persistent grid, the prologue and the drain are shared. _ok tells whether the combination is supported
// (QWEN_FUSE_GEMV=0 or QWEN_PTQ1_DEC != 4 make it false); the caller then keeps the separate gemv_ptq1_0_dp4a calls.
bool gemv_ptq1_0_dp4a_multi_ok(int n, const int64_t * outs, int64_t in, int64_t T);
cudaError_t gemv_ptq1_0_dp4a_multi(int n, const uint8_t * const * W, const int64_t * outs, float * const * y, int64_t in, const ActQ8 & a,
                                   int64_t T, cudaStream_t s);
// Uploads the byte -> digit tables the kernel reads through constant memory. Idempotent, thread-unsafe by design
// (call it once before the first GEMV, like qmat_init on the CPU side).
void ternary_ptq1_init();
// Rewrites the payload bytes of n_groups PTQ1_0 groups (28 bytes each, contiguous) that the digit tables decode as zero
// digits but the arithmetic decode of the v3 kernel would not (invalid codes; none in released files) to byte 0, which
// every decoder reads as zero digits. Adds the number of rewritten bytes to *d_changed (device memory).
cudaError_t ternary_ptq1_canonicalize(uint8_t * W, int64_t n_groups, unsigned long long * d_changed, cudaStream_t s);

// Fused: y = ternary_rotate(x) and `a` = actq8_quantize(y), in one launch. Bit-identical to the two separate calls.
cudaError_t ternary_rotate_q8(const float * x, const float * signs, float * y, int width, int T, const ActQ8 & a, cudaStream_t s);
// Reference kernels (the a89f467 versions, kept for tests/cuda/ternary_ab_test.cu). The public functions above run the v2
// kernels, which must produce bit-identical outputs.
cudaError_t gemv_q2_0_dp4a_ref(const uint8_t * W, int64_t in, int64_t out, const ActQ8 & a, int64_t T, float * y, cudaStream_t s);
cudaError_t gemv_ptq1_0_dp4a_ref(const uint8_t * W, int64_t in, int64_t out, const ActQ8 & a, int64_t T, float * y, cudaStream_t s);

// Occupancy diagnostic of the prefill tile kernels: how many 64-thread blocks per SM the driver keeps resident for
// <16,2>, <8,4>, <32,1> and <16,1>, plus the register and shared-memory cost of <16,2>. bench/quant_roofline_bench.cu
// uses it to tell an issue-bound prefill GEMV from an occupancy-bound one. Any pointer may be null.
void ptq1_prefill_occupancy(int * blocks_16_2, int * blocks_8_4, int * blocks_32_1, int * blocks_16_1,
                            int * regs_16_2, int * shared_bytes_16_2, int * max_threads);
