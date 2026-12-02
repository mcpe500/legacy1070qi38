#include <algorithm>

#include "loop_ops.cuh"
#include "ops.cuh"

namespace {

constexpr int kWarp = 32;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// sum over a block of `nthreads` (multiple of 32, <= 1024), result broadcast to all; deterministic order.
template <int NTHREADS>
__device__ __forceinline__ float block_sum(float v, float * sh) {
  constexpr int NW = NTHREADS / kWarp;
  v = warp_sum(v);
  const int w = threadIdx.x / kWarp, l = threadIdx.x % kWarp;
  if (l == 0) sh[w] = v;
  __syncthreads();
  float r = 0.f;
#pragma unroll
  for (int i = 0; i < NW; ++i) r += sh[i];
  __syncthreads();
  return r;
}

__device__ __forceinline__ float4 ld4(const float * p) { return *reinterpret_cast<const float4 *>(p); }
__device__ __forceinline__ float dot4(float4 a, float4 b, float acc) {
  acc = fmaf(a.x, b.x, acc);
  acc = fmaf(a.y, b.y, acc);
  acc = fmaf(a.z, b.z, acc);
  return fmaf(a.w, b.w, acc);
}

// ---------------------------------------------------------------------------------------------------------------------
// Skinny GEMM, one block per (output n, K segment, token tile): partial[s][t][n] over the K range of segment s.
// x [T][K], W [N][K]; seg = K elements per split (multiple of 4). Writes part[(s * T + t) * N + n].
constexpr int kGemmThreads = 128;
__global__ void __launch_bounds__(kGemmThreads) k_gemm_split(const float * __restrict__ x, const float * __restrict__ W,
                                                             float * __restrict__ part, int T, int K, int N, int seg) {
  __shared__ float sh[kGemmThreads / kWarp];
  const int n = blockIdx.x, sidx = blockIdx.y, t0 = blockIdx.z * LOOP_TT;
  const int k0 = sidx * seg, k1 = min(K, k0 + seg);
  float acc[LOOP_TT];
#pragma unroll
  for (int i = 0; i < LOOP_TT; ++i) acc[i] = 0.f;
  const float * wr = W + static_cast<size_t>(n) * K;
  for (int k = k0 + threadIdx.x * 4; k < k1; k += kGemmThreads * 4) {
    const float4 wv = ld4(wr + k);
#pragma unroll
    for (int i = 0; i < LOOP_TT; ++i)
      if (t0 + i < T) acc[i] = dot4(wv, ld4(x + static_cast<size_t>(t0 + i) * K + k), acc[i]);
  }
#pragma unroll
  for (int i = 0; i < LOOP_TT; ++i) {
    const float r = block_sum<kGemmThreads>(acc[i], sh);
    if (threadIdx.x == 0 && t0 + i < T) part[(static_cast<size_t>(sidx) * T + t0 + i) * N + n] = r;
  }
}

// One warp per output n (K small: lanes stride K with float4): y[t][n] = dot(W[n], x[t]).
__global__ void __launch_bounds__(256) k_gemm_warp(const float * __restrict__ x, const float * __restrict__ W,
                                                   float * __restrict__ y, int T, int K, int N) {
  const int warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp;
  const int n = blockIdx.x * 8 + warp, t0 = blockIdx.y * LOOP_TT;
  if (n >= N) return;
  float acc[LOOP_TT];
#pragma unroll
  for (int i = 0; i < LOOP_TT; ++i) acc[i] = 0.f;
  const float * wr = W + static_cast<size_t>(n) * K;
  for (int k = lane * 4; k < K; k += kWarp * 4) {
    const float4 wv = ld4(wr + k);
#pragma unroll
    for (int i = 0; i < LOOP_TT; ++i)
      if (t0 + i < T) acc[i] = dot4(wv, ld4(x + static_cast<size_t>(t0 + i) * K + k), acc[i]);
  }
#pragma unroll
  for (int i = 0; i < LOOP_TT; ++i) {
    const float r = warp_sum(acc[i]);
    if (lane == 0 && t0 + i < T) y[static_cast<size_t>(t0 + i) * N + n] = r;
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// Entry, step 1: one block per row. ns = rmsnorm(m_prev) * norm_s, na = rmsnorm(anchor) * norm_a into cat [T][10240],
// ratio[t] = sqrt(mean(anchor^2) + 1e-6) / sqrt(mean(ns^2) + 1e-6).
constexpr int kRowThreads = 256;
__global__ void __launch_bounds__(kRowThreads) k_entry_prep(const float * __restrict__ anchor, const float * __restrict__ m_prev,
                                                            const float * __restrict__ norm_s, const float * __restrict__ norm_a,
                                                            float * __restrict__ cat, float * __restrict__ ratio) {
  __shared__ float sh[kRowThreads / kWarp];
  const int t = blockIdx.x;
  const float * m = m_prev + static_cast<size_t>(t) * LOOP_HIDDEN;
  const float * a = anchor + static_cast<size_t>(t) * LOOP_HIDDEN;
  float * ns = cat + static_cast<size_t>(t) * 2 * LOOP_HIDDEN;
  float * na = ns + LOOP_HIDDEN;
  float sm = 0.f, sa = 0.f;
  for (int i = threadIdx.x; i < LOOP_HIDDEN; i += kRowThreads) { sm = fmaf(m[i], m[i], sm); sa = fmaf(a[i], a[i], sa); }
  const float tm = block_sum<kRowThreads>(sm, sh);
  const float ta = block_sum<kRowThreads>(sa, sh);
  const float inv_m = rsqrtf(tm / LOOP_HIDDEN + 1e-5f), inv_a = rsqrtf(ta / LOOP_HIDDEN + 1e-5f);
  float sn = 0.f;
  for (int i = threadIdx.x; i < LOOP_HIDDEN; i += kRowThreads) {
    const float v = m[i] * inv_m * norm_s[i];
    ns[i] = v;
    na[i] = a[i] * inv_a * norm_a[i];
    sn = fmaf(v, v, sn);
  }
  const float tn = block_sum<kRowThreads>(sn, sh);
  if (threadIdx.x == 0) ratio[t] = sqrtf(ta / LOOP_HIDDEN + 1e-6f) / sqrtf(tn / LOOP_HIDDEN + 1e-6f);
}

// Entry, step 3: delta = entry_b h (K = 128, one warp per output n, lanes hold one float4 each) fused with the gate epilogue.
__global__ void __launch_bounds__(256) k_entry_out(const float * __restrict__ anchor, const float * __restrict__ cat,
                                                   const float * __restrict__ ratio, const float * __restrict__ h,
                                                   LoopEntryDev w, int pi, int ri, float * __restrict__ out, int T) {
  const int warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp;
  const int n = blockIdx.x * 8 + warp, t0 = blockIdx.y * LOOP_TT;
  if (n >= LOOP_HIDDEN) return;
  const float4 wv = ld4(w.entry_b + static_cast<size_t>(n) * LOOP_MIX_RANK + lane * 4);
  const float gs = tanhf((w.g_state_base[n] + w.g_state_pass[pi * LOOP_HIDDEN + n]) + w.g_state_rem[ri * LOOP_HIDDEN + n]);
  const float gm = (w.g_mix_base[n] + w.g_mix_pass[pi * LOOP_HIDDEN + n]) + w.g_mix_rem[ri * LOOP_HIDDEN + n];
  float acc[LOOP_TT];
#pragma unroll
  for (int i = 0; i < LOOP_TT; ++i) acc[i] = 0.f;
#pragma unroll
  for (int i = 0; i < LOOP_TT; ++i)
    if (t0 + i < T) acc[i] = dot4(wv, ld4(h + static_cast<size_t>(t0 + i) * LOOP_MIX_RANK + lane * 4), 0.f);
#pragma unroll
  for (int i = 0; i < LOOP_TT; ++i) {
    const float delta = warp_sum(acc[i]);
    if (lane == 0 && t0 + i < T) {
      const int t = t0 + i;
      const float af = anchor[static_cast<size_t>(t) * LOOP_HIDDEN + n];
      const float s_hat = cat[static_cast<size_t>(t) * 2 * LOOP_HIDDEN + n] * ratio[t];
      out[static_cast<size_t>(t) * LOOP_HIDDEN + n] = (af + gs * (s_hat - af)) + gm * delta;
    }
  }
}

// Mixer, step 3: delta = mix_b h fused with x = x + dk * x + g * delta.
__global__ void __launch_bounds__(256) k_mixer_out(float * __restrict__ x, const float * __restrict__ h, LoopMixerDev w, int pi,
                                                   int ri, int T) {
  const int warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp;
  const int n = blockIdx.x * 8 + warp, t0 = blockIdx.y * LOOP_TT;
  if (n >= LOOP_HIDDEN) return;
  const float4 wv = ld4(w.mix_b + static_cast<size_t>(n) * LOOP_MIX_RANK + lane * 4);
  const float g = (w.gamma[n] + w.gamma_pass[pi * LOOP_HIDDEN + n]) + w.gamma_rem[ri * LOOP_HIDDEN + n];
  const float dk = (w.delta_kappa[n] + w.dkappa_pass[pi * LOOP_HIDDEN + n]) + w.dkappa_rem[ri * LOOP_HIDDEN + n];
  float acc[LOOP_TT];
#pragma unroll
  for (int i = 0; i < LOOP_TT; ++i) acc[i] = 0.f;
#pragma unroll
  for (int i = 0; i < LOOP_TT; ++i)
    if (t0 + i < T) acc[i] = dot4(wv, ld4(h + static_cast<size_t>(t0 + i) * LOOP_MIX_RANK + lane * 4), 0.f);
#pragma unroll
  for (int i = 0; i < LOOP_TT; ++i) {
    const float delta = warp_sum(acc[i]);
    if (lane == 0 && t0 + i < T) {
      float * p = x + static_cast<size_t>(t0 + i) * LOOP_HIDDEN + n;
      const float xv = *p;
      *p = (xv + dk * xv) + g * delta;
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// LoRA B: h[t][r] = gate[r] * sum_s part[s][t][r]; y[t][n] += scale * sum_r B[n][r] h[t][r]. One thread per output n.
constexpr int kLoraBThreads = 256;
__global__ void __launch_bounds__(kLoraBThreads) k_lora_b_add(const float * __restrict__ part, int splits, const float * __restrict__ pass_row,
                                                              const float * __restrict__ rem_row, const float * __restrict__ B,
                                                              float * __restrict__ y, int T, int out, float scale) {
  __shared__ float hs[LOOP_TT][LOOP_RANK];
  const int t0 = blockIdx.y * LOOP_TT;
  if (threadIdx.x < LOOP_TT * LOOP_RANK) {
    const int i = threadIdx.x / LOOP_RANK, r = threadIdx.x % LOOP_RANK;
    float v = 0.f;
    if (t0 + i < T) {
      for (int s = 0; s < splits; ++s) v += part[(static_cast<size_t>(s) * T + t0 + i) * LOOP_RANK + r];
      if (pass_row) v *= (1.0f + pass_row[r]) + rem_row[r];
    }
    hs[i][r] = v;
  }
  __syncthreads();
  const int n = blockIdx.x * kLoraBThreads + threadIdx.x;
  if (n >= out) return;
  float4 b[LOOP_RANK / 4];
#pragma unroll
  for (int q = 0; q < LOOP_RANK / 4; ++q) b[q] = ld4(B + static_cast<size_t>(n) * LOOP_RANK + q * 4);
#pragma unroll
  for (int i = 0; i < LOOP_TT; ++i) {
    if (t0 + i >= T) break;
    float acc = 0.f;
#pragma unroll
    for (int q = 0; q < LOOP_RANK / 4; ++q) {
      const float4 hv = *reinterpret_cast<const float4 *>(&hs[i][q * 4]);
      acc = dot4(b[q], hv, acc);
    }
    y[static_cast<size_t>(t0 + i) * out + n] += acc * scale;
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// LoopCD: one block per row; the row is kept in shared memory so out may alias m.
__global__ void __launch_bounds__(kRowThreads) k_loop_cd(const float * m, const float * ref, float * out, float omega) {
  extern __shared__ float row[];
  __shared__ float sh[kRowThreads / kWarp];
  const size_t base = static_cast<size_t>(blockIdx.x) * LOOP_HIDDEN;
  float sm = 0.f, sh2 = 0.f;
  for (int i = threadIdx.x; i < LOOP_HIDDEN; i += kRowThreads) {
    const float mv = m[base + i];
    const float h = mv + omega * (mv - ref[base + i]);
    row[i] = h;
    sm = fmaf(mv, mv, sm);
    sh2 = fmaf(h, h, sh2);
  }
  const float tm = block_sum<kRowThreads>(sm, sh);
  const float th = block_sum<kRowThreads>(sh2, sh);
  const float f = sqrtf(tm / LOOP_HIDDEN + 1e-6f) / sqrtf(th / LOOP_HIDDEN + 1e-6f);
  for (int i = threadIdx.x; i < LOOP_HIDDEN; i += kRowThreads) out[base + i] = row[i] * f;
}

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }
inline bool aligned16(const void * p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

// K segment per split for the A products: floats, multiple of 4.
int split_seg(int K, int splits) { return ((ceil_div(K, splits) + 3) / 4) * 4; }

// Public wrapper of the split GEMM: partials for `splits` K segments.
cudaError_t gemm_split(const float * x, const float * W, float * part, int T, int K, int N, int splits, cudaStream_t s) {
  const dim3 grid(N, splits, ceil_div(T, LOOP_TT));
  k_gemm_split<<<grid, kGemmThreads, 0, s>>>(x, W, part, T, K, N, split_seg(K, splits));
  return cudaGetLastError();
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------
cudaError_t op_loop_gemm(const float * x, const float * W, float * y, int T, int K, int N, cudaStream_t s) {
  if (T < 1 || K < 4 || (K % 4) != 0 || N < 1 || !aligned16(x) || !aligned16(W)) return cudaErrorInvalidValue;
  if (K <= 1024) {   // many outputs, short rows: one warp per output
    const dim3 grid(ceil_div(N, 8), ceil_div(T, LOOP_TT));
    k_gemm_warp<<<grid, 256, 0, s>>>(x, W, y, T, K, N);
    return cudaGetLastError();
  }
  return gemm_split(x, W, y, T, K, N, 1, s);   // one split: part == y
}

size_t op_loop_entry_scratch_floats(int T) {
  return static_cast<size_t>(T) * 2 * LOOP_HIDDEN + static_cast<size_t>(T) * LOOP_MIX_RANK + static_cast<size_t>(T);
}

cudaError_t op_loop_entry(const float * anchor, const float * m_prev, const LoopEntryDev & w, int pi, int ri, float * out,
                          float * scratch, int T, cudaStream_t s) {
  if (T < 1 || pi < 0 || pi >= LOOP_SLOTS || ri < 0 || ri >= LOOP_SLOTS || out == anchor || out == m_prev) return cudaErrorInvalidValue;
  if (!aligned16(anchor) || !aligned16(m_prev) || !aligned16(out) || !aligned16(scratch)) return cudaErrorInvalidValue;
  float * cat = scratch;
  float * h = cat + static_cast<size_t>(T) * 2 * LOOP_HIDDEN;
  float * ratio = h + static_cast<size_t>(T) * LOOP_MIX_RANK;
  k_entry_prep<<<T, kRowThreads, 0, s>>>(anchor, m_prev, w.norm_s, w.norm_a, cat, ratio);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return e;
  e = gemm_split(cat, w.entry_a, h, T, 2 * LOOP_HIDDEN, LOOP_MIX_RANK, 1, s);
  if (e != cudaSuccess) return e;
  const dim3 grid(LOOP_HIDDEN / 8, ceil_div(T, LOOP_TT));
  k_entry_out<<<grid, 256, 0, s>>>(anchor, cat, ratio, h, w, pi, ri, out, T);
  return cudaGetLastError();
}

size_t op_loop_mixer_scratch_floats(int T) { return static_cast<size_t>(T) * LOOP_HIDDEN + static_cast<size_t>(T) * LOOP_MIX_RANK; }

cudaError_t op_loop_mixer(float * x, const float * m_prev, const LoopMixerDev & w, int pi, int ri, float * scratch, int T,
                          cudaStream_t s) {
  if (T < 1 || pi < 0 || pi >= LOOP_SLOTS || ri < 0 || ri >= LOOP_SLOTS || x == m_prev) return cudaErrorInvalidValue;
  if (!aligned16(x) || !aligned16(m_prev) || !aligned16(scratch)) return cudaErrorInvalidValue;
  float * u = scratch;
  float * h = u + static_cast<size_t>(T) * LOOP_HIDDEN;
  // u = rmsnorm(m_prev) * norm_w: same kernel as the production RMSNorm (eps 1e-5)
  cudaError_t e = op_rmsnorm_rows(m_prev, w.norm_w, u, LOOP_HIDDEN, T, 1e-5f, s);
  if (e != cudaSuccess) return e;
  e = gemm_split(u, w.mix_a, h, T, LOOP_HIDDEN, LOOP_MIX_RANK, 1, s);
  if (e != cudaSuccess) return e;
  const dim3 grid(LOOP_HIDDEN / 8, ceil_div(T, LOOP_TT));
  k_mixer_out<<<grid, 256, 0, s>>>(x, h, w, pi, ri, T);
  return cudaGetLastError();
}

int op_loop_lora_splits(int K) { return std::max(1, ceil_div(K, 1536)); }

size_t op_loop_lora_scratch_floats(int T, int K) { return static_cast<size_t>(op_loop_lora_splits(K)) * T * LOOP_RANK; }

cudaError_t op_loop_lora_a(const float * x, const float * A, float * part, int T, int K, cudaStream_t s) {
  if (T < 1 || K < 4 || (K % 4) != 0 || !aligned16(x) || !aligned16(A) || !aligned16(part)) return cudaErrorInvalidValue;
  return gemm_split(x, A, part, T, K, LOOP_RANK, op_loop_lora_splits(K), s);
}

cudaError_t op_loop_lora_b_add(const float * part, int splits, const float * pass_row, const float * rem_row, const float * B,
                               float * y, int T, int out, float scale, cudaStream_t s) {
  if (T < 1 || out < 1 || splits < 1 || (pass_row == nullptr) != (rem_row == nullptr) || !aligned16(B)) return cudaErrorInvalidValue;
  const dim3 grid(ceil_div(out, kLoraBThreads), ceil_div(T, LOOP_TT));
  k_lora_b_add<<<grid, kLoraBThreads, 0, s>>>(part, splits, pass_row, rem_row, B, y, T, out, scale);
  return cudaGetLastError();
}

cudaError_t op_loop_cd(const float * m, const float * ref, float * out, int T, float omega, cudaStream_t s) {
  if (T < 1 || !aligned16(m) || !aligned16(ref) || !aligned16(out)) return cudaErrorInvalidValue;
  k_loop_cd<<<T, kRowThreads, LOOP_HIDDEN * sizeof(float), s>>>(m, ref, out, omega);
  return cudaGetLastError();
}
