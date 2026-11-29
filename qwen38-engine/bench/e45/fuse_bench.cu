// Area B (E45) prototype: fused residual add + RMSNorm, bit-exact against the production kernels.
// Production decode (T = 1) runs, at every layer boundary (2 per layer, 128 per token):
//   op_add_inplace(x, proj)            add_kernel, 20 blocks x 256 threads over 5120 floats
//   op_rmsnorm_rows(x, w, xn)          rmsnorm_rows_kernel, 1 block x 256 threads (the next sub-layer's norm)
// The fused kernel does both in one launch with the SAME per-thread element order and the same block_sum, so x and xn must be
// bit-identical. Both sequences are captured 128 times in a CUDA graph (as the engine replays the decode layers) and timed.
// Usage: fuse_bench [reps=200]    Build: links libgpu_cuda.a (see the E45 log entry).
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "ops.cuh"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

constexpr int kH = 5120, kSteps = 128;

__device__ __forceinline__ float warp_sum_(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ float block_sum_(float v, float * red) {   // identical to block_sum in src/cuda/ops.cu
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum_(v);
    __syncthreads();
    if (lane == 0) red[w] = v;
    __syncthreads();
    float r = 0.0f;
    for (int i = 0; i < nw; ++i) r += red[i];
    return r;
}
// x += y, then y_out = rmsnorm(x) * w. Thread t owns elements t, t+256, ... exactly like rmsnorm_rows_kernel; the add is the same
// single FP32 add add_kernel performs, so the stored x and the squares see identical values.
__global__ void __launch_bounds__(256) add_rmsnorm_kernel(float * __restrict__ x, const float * __restrict__ y, const float * __restrict__ w,
                                                          float * __restrict__ out, int n, float eps) {
    __shared__ float red[8];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = x[i] + y[i]; x[i] = v; ss += v * v; }
    ss = block_sum_(ss, red);
    const float scale = 1.0f / sqrtf(ss / static_cast<float>(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = x[i] * scale * w[i];
}

// v2: same arithmetic and the same per-thread order, but the 20 x / y / w values of a thread are loaded before any is used
// (compile-time trip count), so the 20 dependent global loads of the production loop (about 11 us per call in nsys) overlap.
template <int PER>
__global__ void __launch_bounds__(256) add_rmsnorm_v2(float * __restrict__ x, const float * __restrict__ y, const float * __restrict__ w,
                                                      float * __restrict__ out, int n, float eps) {
    __shared__ float red[8];
    float v[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) v[k] = x[threadIdx.x + k * 256] + y[threadIdx.x + k * 256];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < PER; ++k) { x[threadIdx.x + k * 256] = v[k]; ss += v[k] * v[k]; }
    ss = block_sum_(ss, red);
    const float scale = 1.0f / sqrtf(ss / static_cast<float>(n) + eps);
#pragma unroll
    for (int k = 0; k < PER; ++k) out[threadIdx.x + k * 256] = v[k] * scale * w[threadIdx.x + k * 256];
}
// rmsnorm only (the boundary without a residual add: layer 0 input / final norm), same rules
template <int PER>
__global__ void __launch_bounds__(256) rmsnorm_v2(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ out, int n, float eps) {
    __shared__ float red[8];
    float v[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) v[k] = x[threadIdx.x + k * 256];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < PER; ++k) ss += v[k] * v[k];
    ss = block_sum_(ss, red);
    const float scale = 1.0f / sqrtf(ss / static_cast<float>(n) + eps);
#pragma unroll
    for (int k = 0; k < PER; ++k) out[threadIdx.x + k * 256] = v[k] * scale * w[threadIdx.x + k * 256];
}

int main(int argc, char ** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 200;
    const float eps = 1e-6f;
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> hx(kH), hy(kH), hw(kH);
    for (int i = 0; i < kH; ++i) { hx[i] = nd(rng) * 4.0f; hy[i] = nd(rng); hw[i] = 1.0f + 0.1f * nd(rng); }
    float *x1, *x2, *y, *w, *o1, *o2;
    for (float ** p : {&x1, &x2, &y, &w, &o1, &o2}) CK(cudaMalloc(p, kH * 4));
    CK(cudaMemcpy(y, hy.data(), kH * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(w, hw.data(), kH * 4, cudaMemcpyHostToDevice));
    cudaStream_t s; CK(cudaStreamCreate(&s));

    // ---- bit-exactness over 1000 random inputs (one application each)
    int bad = 0;
    for (int t = 0; t < 1000; ++t) {
        for (int i = 0; i < kH; ++i) { hx[i] = nd(rng) * (1.0f + t % 7); hy[i] = nd(rng) * 0.5f; }
        CK(cudaMemcpy(x1, hx.data(), kH * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(x2, hx.data(), kH * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(y, hy.data(), kH * 4, cudaMemcpyHostToDevice));
        CK(op_add_inplace(x1, y, kH, s)); CK(op_rmsnorm_rows(x1, w, o1, kH, 1, eps, s));
        if (t & 1) add_rmsnorm_v2<kH / 256><<<1, 256, 0, s>>>(x2, y, w, o2, kH, eps);
        else add_rmsnorm_kernel<<<1, 256, 0, s>>>(x2, y, w, o2, kH, eps);
        CK(cudaStreamSynchronize(s));
        std::vector<float> a(kH), b(kH), c(kH), d(kH);
        CK(cudaMemcpy(a.data(), x1, kH * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), x2, kH * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(c.data(), o1, kH * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(d.data(), o2, kH * 4, cudaMemcpyDeviceToHost));
        bad += std::memcmp(a.data(), b.data(), kH * 4) != 0 || std::memcmp(c.data(), d.data(), kH * 4) != 0;
    }
    std::printf("bit-exactness: 1000 random rows (500 fused v1, 500 fused v2), x and rmsnorm(x) vs add_kernel + rmsnorm_rows_kernel: %d differing\n", bad);
    int bad2 = 0;
    for (int t = 0; t < 500; ++t) {   // rmsnorm_v2 vs rmsnorm_rows_kernel
        for (int i = 0; i < kH; ++i) hx[i] = nd(rng) * (1.0f + t % 5);
        CK(cudaMemcpy(x1, hx.data(), kH * 4, cudaMemcpyHostToDevice));
        CK(op_rmsnorm_rows(x1, w, o1, kH, 1, eps, s)); rmsnorm_v2<kH / 256><<<1, 256, 0, s>>>(x1, w, o2, kH, eps);
        CK(cudaStreamSynchronize(s));
        std::vector<float> c(kH), d(kH);
        CK(cudaMemcpy(c.data(), o1, kH * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(d.data(), o2, kH * 4, cudaMemcpyDeviceToHost));
        bad2 += std::memcmp(c.data(), d.data(), kH * 4) != 0;
    }
    std::printf("bit-exactness: 500 random rows, rmsnorm_v2 vs rmsnorm_rows_kernel: %d differing\n", bad2);
    bad += bad2;

    // ---- timing: 128 layer boundaries per token, captured in a graph like the engine's decode replay
    auto time_graph = [&](auto body) {
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        for (int k = 0; k < kSteps; ++k) body();
        CK(cudaStreamEndCapture(s, &g));
        CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        CK(cudaGraphLaunch(ge, s)); CK(cudaStreamSynchronize(s));
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        float best = 1e30f, tot = 0;
        for (int r = 0; r < reps; ++r) {
            CK(cudaEventRecord(e0, s)); CK(cudaGraphLaunch(ge, s)); CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1));
            float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); best = std::min(best, ms); tot += ms;
        }
        return std::make_pair(best, tot / reps);
    };
    CK(cudaMemcpy(x1, hx.data(), kH * 4, cudaMemcpyHostToDevice));
    const auto ta = time_graph([&] { CK(op_add_inplace(x1, y, kH, s)); CK(op_rmsnorm_rows(x1, w, o1, kH, 1, eps, s)); });
    const auto tb = time_graph([&] { add_rmsnorm_kernel<<<1, 256, 0, s>>>(x2, y, w, o2, kH, eps); });
    const auto tc = time_graph([&] { add_rmsnorm_v2<kH / 256><<<1, 256, 0, s>>>(x2, y, w, o2, kH, eps); });
    const auto td = time_graph([&] { CK(op_rmsnorm_rows(x1, w, o1, kH, 1, eps, s)); });
    const auto te = time_graph([&] { rmsnorm_v2<kH / 256><<<1, 256, 0, s>>>(x1, w, o2, kH, eps); });
    std::printf("per token, %d layer boundaries in one CUDA graph (best / mean ms):\n", kSteps);
    std::printf("  production add_kernel + rmsnorm_rows_kernel : %.3f / %.3f\n", ta.first, ta.second);
    std::printf("  fused v1 (same loop)                        : %.3f / %.3f\n", tb.first, tb.second);
    std::printf("  fused v2 (20 loads in flight)               : %.3f / %.3f   saved vs production %.3f ms per token\n", tc.first, tc.second, ta.second - tc.second);
    std::printf("  production rmsnorm_rows_kernel only         : %.3f / %.3f\n", td.first, td.second);
    std::printf("  rmsnorm_v2 only                             : %.3f / %.3f\n", te.first, te.second);
    return bad != 0;
}
