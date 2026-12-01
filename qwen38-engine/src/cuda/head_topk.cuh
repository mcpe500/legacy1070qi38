// GPU reduction of the dump-targets head output: per row of full-vocabulary FP32 logits, the stable FP32
// logsumexp and the top-K ids/vals (FP16, descending like torch.topk, ties broken toward the lower vocab
// id). Runs on the head's logits buffer directly in VRAM, so the D2H transfer shrinks from V*4 bytes per
// row to K*6+2 (~16 KB per row at K=64, V=248320) and the 2-vCPU heap of the old CPU path disappears.
// Pure FP32/integer math: compiles and runs on sm_61 too (arch_compile_check covers it).
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

// lg: [n][V] FP32 logits (MUTATED: processed entries are masked to -INF, the buffer is engine scratch);
// ids/vals: [n][K]; lse: [n] FP16. K <= 256.
cudaError_t head_topk(const float * lg, int64_t V, int n, int K, int32_t * ids, uint16_t * vals,
                      uint16_t * lse_out, cudaStream_t s);

// Greedy sampling on the device: per row of full-vocabulary FP32 logits the index of the first maximum (the lowest index among equal
// values, exactly the `v[i] > v[best]` scalar loop; NaN entries never win (the scalar loop differs only if v[0] is NaN), -0 equals +0), written to ids[n] (int32, device). `keys` is
// device scratch of n 64-bit words. Replaces the 4 * V byte logits copy of a greedy decode step (about 1.2 ms on the x1 PCIe link of the
// dev box) by n * 4 bytes.
cudaError_t head_argmax(const float * lg, int64_t V, int n, unsigned long long * keys, int32_t * ids, cudaStream_t s);

// head_argmax plus the softmax probability of the winner: p[row] = 1 / sum_i exp(z_i - z_max) (FP32 expf, double accumulation, like the
// logsumexp of head_topk; the host loop in generator.cpp sums std::exp in double: same value to ~1e-7, only used for a draft/no-draft threshold).
cudaError_t head_argmax_p(const float * lg, int64_t V, int n, unsigned long long * keys, int32_t * ids, float * p, cudaStream_t s);
