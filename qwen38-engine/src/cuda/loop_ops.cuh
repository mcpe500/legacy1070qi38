// FP32 CUDA operators of the Looped-Qwen3.8 adapter (sm_61): workspace entry, cross-pass mixer, LoRA with pass gates,
// LoopCD-Hidden. No half-precision arithmetic, no dp4a, no allocation: every scratch buffer comes from the caller
// (sizes from the *_scratch_floats helpers). All launchers enqueue on `s` and return a cudaError_t (cudaErrorInvalidValue
// for bad arguments). Activations are [T][5120] row-major FP32; weights are the adapter tensors as stored (row-major).
//
// Every reduction has a fixed order that does not depend on T, so the result of a token is bit-identical whether it is
// computed alone or inside a batch (needed for the lossless MTP verification batch and for chunked prefill).
//
// Reference math (looped_qwen38.py, FP32): see the comment of each launcher.
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

constexpr int LOOP_HIDDEN = 5120;
constexpr int LOOP_RANK = 16;       // LoRA rank
constexpr int LOOP_MIX_RANK = 128;  // mixer / entry rank
constexpr int LOOP_SLOTS = 7;       // rows of the per-pass tables
constexpr int LOOP_TT = 8;          // tokens per weight pass

// Device pointers into the uploaded adapter (same layout as loopad::Entry / loopad::Mixer).
struct LoopEntryDev {
  const float * norm_s, * norm_a;                         // [5120]
  const float * entry_a;                                  // [128][10240]
  const float * entry_b;                                  // [5120][128]
  const float * g_state_base, * g_state_pass, * g_state_rem;   // [5120], [7][5120], [7][5120]
  const float * g_mix_base, * g_mix_pass, * g_mix_rem;
};
struct LoopMixerDev {
  const float * norm_w;                                   // [5120]
  const float * mix_a;                                    // [128][5120]
  const float * mix_b;                                    // [5120][128]
  const float * gamma, * gamma_pass, * gamma_rem;
  const float * delta_kappa, * dkappa_pass, * dkappa_rem;
};

// y[t][n] = sum_k x[t][k] * W[n][k], x [T][K], W [N][K], y [T][N]. K % 4 == 0, 16-byte aligned x and W.
cudaError_t op_loop_gemm(const float * x, const float * W, float * y, int T, int K, int N, cudaStream_t s);

// Entry of pass p >= 1 (pi = clamp(p - 1), ri = clamp(T - 1 - p), already clamped by the caller to 0..6):
//   ns = rmsnorm(m_prev) * norm_s, na = rmsnorm(anchor) * norm_a   (eps 1e-5)
//   s_hat = ns * sqrt(mean(anchor^2) + 1e-6) / sqrt(mean(ns^2) + 1e-6)
//   delta = entry_b (entry_a [ns | na])
//   out = anchor + tanh(g_state_base + g_state_pass[pi] + g_state_rem[ri]) * (s_hat - anchor)
//         + (g_mix_base + g_mix_pass[pi] + g_mix_rem[ri]) * delta
// out must not alias anchor or m_prev.
size_t op_loop_entry_scratch_floats(int T);
cudaError_t op_loop_entry(const float * anchor, const float * m_prev, const LoopEntryDev & w, int pi, int ri, float * out,
                          float * scratch, int T, cudaStream_t s);

// Cross-pass mixer in front of core layer i of pass p >= 1, in place on x:
//   u = rmsnorm(m_prev) * norm_w (eps 1e-5), delta = mix_b (mix_a u)
//   x = x + dk * x + g * delta,  dk = delta_kappa + dkappa_pass[pi] + dkappa_rem[ri], g likewise from gamma*
// m_prev must not alias x.
size_t op_loop_mixer_scratch_floats(int T);
cudaError_t op_loop_mixer(float * x, const float * m_prev, const LoopMixerDev & w, int pi, int ri, float * scratch, int T,
                          cudaStream_t s);

// LoRA: y[t][n] += scale * sum_r B[n][r] * gate[r] * h[t][r],  h[t][r] = sum_k x[t][k] * A[r][k],
// gate[r] = 1 + pass_row[r] + rem_row[r] (both null: gate 1, the coda LoRA). The A product is split over K in
// op_loop_lora_splits(K) parts (partials in scratch) that op_loop_lora_b_add sums in a fixed order.
int op_loop_lora_splits(int K);
size_t op_loop_lora_scratch_floats(int T, int K);
cudaError_t op_loop_lora_a(const float * x, const float * A, float * part, int T, int K, cudaStream_t s);
cudaError_t op_loop_lora_b_add(const float * part, int splits, const float * pass_row, const float * rem_row, const float * B,
                               float * y, int T, int out, float scale, cudaStream_t s);

// LoopCD-Hidden: h = m + omega * (m - ref); out = h * sqrt(mean(m^2) + 1e-6) / sqrt(mean(h^2) + 1e-6). out may alias m.
cudaError_t op_loop_cd(const float * m, const float * ref, float * out, int T, float omega, cudaStream_t s);
