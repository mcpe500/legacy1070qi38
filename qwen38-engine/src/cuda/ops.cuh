// FP32 CUDA operators of the Qwen3.8-27B layers (sm_61). Every activation, norm, gate, RoPE rotation, DeltaNet state
// update and attention score is computed in FP32. No half-precision arithmetic is used anywhere in these kernels.
// All launchers enqueue on the given stream and return cudaGetLastError().
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "dfly2_select.cuh"

// y[r] = x[r] / sqrt(mean(x[r]^2) + eps) * w   (w may be null). Rows are `n` floats; x may alias y.
cudaError_t op_rmsnorm_rows(const float * x, const float * w, float * y, int n, int rows, float eps, cudaStream_t s);
cudaError_t op_add_inplace(float * x, const float * y, int64_t n, cudaStream_t s);
// x += yadd (when not null), y = rmsnorm(x) * w for rows of 5120 floats; bit-identical to op_add_inplace + op_rmsnorm_rows
cudaError_t op_add_rmsnorm_rows(float * x, const float * yadd, const float * w, float * y, int n, int rows, float eps, cudaStream_t s);
// int8 K decode attention (QWEN_ATTN_I8=1, off by default) and the decode slice count (tests only, 0 = default)
void op_attention_set_i8(int mode);
void op_attention_set_nsl(int nsl);          // x += y
cudaError_t op_silu_mul(float * g, const float * u, int64_t n, cudaStream_t s);              // g = silu(g) * u
// ssm_out of a Gated DeltaNet layer (gdn_v_grouped=1): permute the value heads of attn_o [T][6144] from tiled
// order v into grouped order v' = 3 * (v % 16) + v / 16, in place into dst (src may not alias dst).
cudaError_t op_gdn_v_permute(const float * src, float * dst, int T, cudaStream_t s);

// Gated DeltaNet. T tokens, 48 value heads, 16 key heads, head size 128, conv kernel 4.
cudaError_t op_dn_prep(const float * alpha, const float * beta_raw, const float * dt_bias, const float * ssm_a,
                       float * gate, float * beta, int T, cudaStream_t s);
cudaError_t op_dn_conv(const float * qkv, const float * conv_w, float * conv_state, float * out, int T, cudaStream_t s);
// state_t holds, per value head, the transposed matrix Mt[i][j] = M[j][i] (j value index, i key index), 128 x 128.
cudaError_t op_dn_rec(const float * conv_out, const float * gate, const float * beta, const float * z,
                      const float * ssm_norm, float * state_t, float * attn_o, int T, float eps, cudaStream_t s);
// Reference version of op_dn_rec (state kept in global memory), for the A/B test only.
cudaError_t op_dn_rec_ref(const float * conv_out, const float * gate, const float * beta, const float * z,
                      const float * ssm_norm, float * state_t, float * attn_o, int T, float eps, cudaStream_t s);

// Gated Attention. qfull: [T][24 heads][q(256) | gate(256)]. kproj: [T][4][256].
// Writes qbuf [T][24][256] (RMSNorm + RoPE) and kout [T][4][256] (RMSNorm + RoPE). The RoPE angle tables
// [ctx_max][32] are generated once by op_rope_table on the device.
cudaError_t op_rope_table(float * cos_tab, float * sin_tab, int n_pos, float theta_scale, cudaStream_t s);
cudaError_t op_qk_prep(const float * qfull, const float * kproj, const float * qnorm, const float * knorm, float * qbuf,
                       float * kout, int T, int pos0, const float * rope_cos, const float * rope_sin, float eps, cudaStream_t s,
                       const int * pos_dev = nullptr);
// Stores T rows of [4][256] values at cache positions pos0.. . iso3: 8 blocks of 50 bytes per position, else FP32.
// pos_dev (optional): device pointer to the position, read by the kernel instead of pos0 (needed to replay a CUDA graph).
cudaError_t op_kv_store(const float * src, void * cache, int T, int pos0, bool iso3, cudaStream_t s, const int * pos_dev = nullptr);
// Reference iso3 store (one thread per 128-value block), for tests/cuda/iso3_gpu_test.cu.
cudaError_t op_kv_store_ref(const float * src, void * cache, int T, int pos0, cudaStream_t s);
// Causal GQA attention (24 query heads over 4 kv heads) with FP32 dequantization of the iso3 cache inside the kernel.
// ctx_max <= 8192: scores in shared memory; above: tiled online softmax (256 positions per tile), up to 131072.
cudaError_t op_attention(const float * qbuf, const float * qfull, const void * kcache, const void * vcache, float * attn_o,
                         int T, int pos0, bool iso3, int ctx_max, cudaStream_t s, const int * pos_dev = nullptr,
                         float * part = nullptr, bool long_kernels = false);
// Scratch for the split-K decode attention (ctx_max > 8192, T <= 8): floats `part` must hold. Without it the tiled kernel runs.
size_t op_attention_part_floats();
// Largest batch the partial-attention buffer (op_attention_part_floats) is sized for, and the setter the engine
// calls with the verification batch that fits its VRAM budget (5, 8 or 17). The split-K attention keeps its slice
// count independent of T up to this value, so a verification row stays lossless against the single-token decode.
void op_attention_set_verify_t(int verify_t);
int op_attention_verify_t();
// Prefill (ctx_max > 8192, T > 8) uses the query-tiled K/V-reuse kernel (one block per KV group and 8 query tokens).
// Tests and benchmarks can switch back to the per-(token, head) tiled reference kernel with this flag.
void op_attention_set_tiled_ref(bool on);
// Decode attention (T <= 8, long-context path, iso3): true = the v2 slice kernel (default), false = the split-K kernel.
void op_attention_set_dec2(bool on);
// Sideband block-max scores of the decode v2 kernel (issue #70 P0.a, default off): one float per 64-position block per KV
// group, laid out as (block * 4 + kv_group); size = ceil(positions/64) * 4 floats. Initialize every element to -infinity
// before each decoded position (the kernel only ever raises values with atomicMax). Null = the kernel runs unchanged.
void op_attention_set_blockmax(float * buf);
// Sparse decode attention (issue #70 E-D2b): each KV group reads only the positions of its list — dfly2::kStride ints at
// lists[group * pl_stride], length counts[group] (op_blockmax_select output). Rows keep dense causality: entries above
// pos0 + t + 1 are skipped. Falls back to the dense op_attention when the decode-v2 path is not what would run.
cudaError_t op_attention_sparse(const float * qbuf, const float * qfull, const void * kcache, const void * vcache, float * attn_o,
                                int T, int pos0, bool iso3, int ctx_max, cudaStream_t s, const int * pos_dev = nullptr,
                                float * part = nullptr, bool long_kernels = false, const int * plist = nullptr,
                                const int * plcount = nullptr, int pl_stride = dfly2::kStride);
// Selector over the sideband block-max scores: top-32 blocks + window 128 + sink block 0 per KV group, expanded to an
// ascending causal-clamped position list (lists) and its length (counts). nblocks = ceil((pos_max + 1) / 64); flags is
// scratch of nblocks * 4 ints (the rank phase's per-candidate verdicts). Two tiny kernels, both graph-capturable.
cudaError_t op_blockmax_select(const float * bmax, int nblocks, int pos_max, int * lists, int * counts, int * flags, cudaStream_t s);
// Stream-ordered arm/disarm of the sideband pointer slot (CUDA-graph capturable; buf = null disarms).
void op_attention_arm_blockmax(const float * buf, cudaStream_t s);
