// E46 Option 2: DeltaNet recurrence (dn_rec_kernel, 48 launches x ~44 us per decode token at 102K) - bit-exact variant.
// Production: one block of 128 threads per value head (48 blocks on 19 SMs: 2.53 per SM, uneven), thread j keeps column j of the
// 128 x 128 state in registers, q/k L2 norms and the output gated RMSNorm via block_sum over the 128 threads.
// split2: two blocks of 64 threads per head (96 blocks: 5.05 per SM). Each block loads all 128 q / k values (2 per thread) and
// rebuilds the production block_sum exactly: warp w of the split block reduces the values of production warps w and w + 2 with
// the same xor tree, then red[0] + red[1] + red[2] + red[3] in order. The recurrence of a column is unchanged (same loops). The
// output RMSNorm needs all 128 columns, so the pre-norm o goes to the output buffer and a second kernel (48 x 128 threads, the
// production block_sum) applies o * rs * ssm_norm * silu(z). State and output are compared byte for byte.
// Timing: 48 layers (48 distinct states, 151 MB, as in the decode stack) captured in one CUDA graph, T = 1.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "ops.cuh"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

constexpr int DH = 128, VH = 48, QKH = 16, CONV_CH = 10240, NL = 48;

__device__ __forceinline__ float warp_sum_(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ float silu_(float x) { return x / (1.0f + expf(-x)); }
// production block_sum over 128 threads, rebuilt by 64 threads that each hold the values of j = tid and j = tid + 64
__device__ __forceinline__ float block_sum_split(float va, float vb, float * red) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const float a = warp_sum_(va), b = warp_sum_(vb);
    __syncthreads();
    if (lane == 0) { red[w] = a; red[w + 2] = b; }
    __syncthreads();
    float r = 0.0f;
    for (int i = 0; i < 4; ++i) r += red[i];
    return r;
}
__device__ __forceinline__ float block_sum128(float v, float * red) {   // = block_sum of ops.cu with 128 threads
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum_(v);
    __syncthreads();
    if (lane == 0) red[w] = v;
    __syncthreads();
    float r = 0.0f;
    for (int i = 0; i < 4; ++i) r += red[i];
    return r;
}

__global__ void __launch_bounds__(64) dn_rec_split2(const float * conv_out, const float * gate, const float * beta, float * state_t, float * opre, int T, float eps) {
    __shared__ float qn[DH], kn[DH], red[8];
    const int h = blockIdx.x, c = blockIdx.y, tid = threadIdx.x, j = c * 64 + tid, hk = h % QKH;
    float * Mt = state_t + static_cast<int64_t>(h) * DH * DH;
    const float scale = 1.0f / sqrtf(static_cast<float>(DH));
    float col[DH];
#pragma unroll
    for (int i = 0; i < DH; ++i) col[i] = Mt[i * DH + j];
    for (int t = 0; t < T; ++t) {
        const float * row = conv_out + static_cast<int64_t>(t) * CONV_CH;
        const float qa = row[hk * DH + tid], qb = row[hk * DH + tid + 64];
        const float ka = row[QKH * DH + hk * DH + tid], kb = row[QKH * DH + hk * DH + tid + 64];
        const float vj = row[2 * QKH * DH + h * DH + j];
        const float sq = block_sum_split(qa * qa, qb * qb, red);
        const float sk = block_sum_split(ka * ka, kb * kb, red);
        const float iq = 1.0f / fmaxf(sqrtf(sq), eps);
        const float ik = 1.0f / fmaxf(sqrtf(sk), eps);
        qn[tid] = qa * iq; qn[tid + 64] = qb * iq;
        kn[tid] = ka * ik; kn[tid + 64] = kb * ik;
        __syncthreads();
        const float ex = expf(gate[t * VH + h]);
        const float b = beta[t * VH + h];
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < DH; ++i) { const float m = col[i] * ex; col[i] = m; dot += m * kn[i]; }
        const float delta = (vj - dot) * b;
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < DH; ++i) { const float m = col[i] + kn[i] * delta; col[i] = m; o += m * qn[i]; }
        o *= scale;
        opre[static_cast<int64_t>(t) * (VH * DH) + h * DH + j] = o;
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < DH; ++i) Mt[i * DH + j] = col[i];
}
__global__ void __launch_bounds__(DH) dn_out_norm(const float * z, const float * ssm_norm, float * attn_o, int T, float eps) {
    __shared__ float red[8];
    const int h = blockIdx.x, j = threadIdx.x;
    for (int t = 0; t < T; ++t) {
        const int64_t k = static_cast<int64_t>(t) * (VH * DH) + h * DH + j;
        const float o = attn_o[k];
        const float ms = block_sum128(o * o, red);
        const float rs = 1.0f / sqrtf(ms / static_cast<float>(DH) + eps);
        attn_o[k] = o * rs * ssm_norm[j] * silu_(z[k]);
        __syncthreads();
    }
}

int main(int argc, char ** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 100;
    const float eps = 1e-6f;
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const size_t sbytes = sizeof(float) * VH * DH * DH;
    float *conv, *gate, *beta, *z, *nrm, *o1, *o2, *st1, *st2;
    CK(cudaMalloc(&conv, sizeof(float) * 8 * CONV_CH)); CK(cudaMalloc(&gate, sizeof(float) * 8 * VH)); CK(cudaMalloc(&beta, sizeof(float) * 8 * VH));
    CK(cudaMalloc(&z, sizeof(float) * 8 * VH * DH)); CK(cudaMalloc(&nrm, sizeof(float) * DH));
    CK(cudaMalloc(&o1, sizeof(float) * 8 * VH * DH)); CK(cudaMalloc(&o2, sizeof(float) * 8 * VH * DH));
    CK(cudaMalloc(&st1, sbytes * NL)); CK(cudaMalloc(&st2, sbytes * NL));
    cudaStream_t s; CK(cudaStreamCreate(&s));
    int bad = 0, cases = 0;
    for (int T = 1; T <= 5; T += 2)
        for (int trial = 0; trial < 20; ++trial) {
            std::vector<float> hc(static_cast<size_t>(T) * CONV_CH), hg(T * VH), hb(T * VH), hz(static_cast<size_t>(T) * VH * DH), hn(DH), hs(VH * DH * DH);
            for (float & v : hc) v = nd(rng); for (float & v : hg) v = -std::fabs(nd(rng)) * 0.3f; for (float & v : hb) v = 1.0f / (1.0f + std::exp(-nd(rng)));
            for (float & v : hz) v = nd(rng); for (float & v : hn) v = 1.0f + 0.1f * nd(rng); for (float & v : hs) v = nd(rng) * 0.05f;
            CK(cudaMemcpy(conv, hc.data(), hc.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(gate, hg.data(), hg.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(beta, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(z, hz.data(), hz.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(nrm, hn.data(), DH * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(st1, hs.data(), sbytes, cudaMemcpyHostToDevice)); CK(cudaMemcpy(st2, hs.data(), sbytes, cudaMemcpyHostToDevice));
            CK(op_dn_rec(conv, gate, beta, z, nrm, st1, o1, T, eps, s));
            dn_rec_split2<<<dim3(VH, 2), 64, 0, s>>>(conv, gate, beta, st2, o2, T, eps);
            dn_out_norm<<<VH, DH, 0, s>>>(z, nrm, o2, T, eps);
            CK(cudaStreamSynchronize(s)); CK(cudaGetLastError());
            std::vector<uint8_t> a(sbytes), b(sbytes);
            CK(cudaMemcpy(a.data(), st1, sbytes, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), st2, sbytes, cudaMemcpyDeviceToHost));
            bool ok = a == b;
            const size_t ob = sizeof(float) * T * VH * DH;
            CK(cudaMemcpy(a.data(), o1, ob, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), o2, ob, cudaMemcpyDeviceToHost));
            ok &= std::memcmp(a.data(), b.data(), ob) == 0;
            bad += !ok; ++cases;
        }
    std::printf("bit-exactness: %d cases (T = 1, 3, 5; random state, q/k/v, gate, beta, z): state and output differ in %d\n", cases, bad);
    auto time_graph = [&](auto body) {
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal)); for (int l = 0; l < NL; ++l) body(l); CK(cudaStreamEndCapture(s, &g));
        CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0)); CK(cudaGraphLaunch(ge, s)); CK(cudaStreamSynchronize(s));
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        float best = 1e30f, tot = 0;
        for (int r = 0; r < reps; ++r) {
            CK(cudaEventRecord(e0, s)); CK(cudaGraphLaunch(ge, s)); CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1));
            float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); best = std::min(best, ms); tot += ms;
        }
        return std::make_pair(best, tot / reps);
    };
    const auto tp = time_graph([&](int l) { CK(op_dn_rec(conv, gate, beta, z, nrm, st1 + static_cast<size_t>(l) * VH * DH * DH, o1, 1, eps, s)); });
    const auto tv = time_graph([&](int l) {
        dn_rec_split2<<<dim3(VH, 2), 64, 0, s>>>(conv, gate, beta, st2 + static_cast<size_t>(l) * VH * DH * DH, o2, 1, eps);
        dn_out_norm<<<VH, DH, 0, s>>>(z, nrm, o2, 1, eps);
    });
    const double mb = 2.0 * sbytes * NL / 1e6;
    std::printf("48 layers per decode token in one graph (best / mean ms): production %.3f / %.3f (%.0f GB/s state traffic), split2 %.3f / %.3f (%.0f GB/s), saved %.3f ms\n",
                tp.first, tp.second, mb / tp.first, tv.first, tv.second, mb / tv.first, tp.second - tv.second);
    std::printf("state traffic floor at the measured 222.5 GB/s DRAM read ceiling: %.3f ms\n", mb / 222.5);
    return bad != 0;
}
