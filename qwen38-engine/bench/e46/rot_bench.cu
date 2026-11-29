// E46 Option 2: bit-exact rewrite of rotate_q8_kernel (ternary Hadamard rotation of an activation row + Q8_1 quantization).
// Production (src/cuda/ternary_gemv.cu): per 1024-block, 256 threads, v[k] = x[k] * sign[k] in shared memory, 10 FWHT stages each
// followed by __syncthreads, then y = v / 32, Q8_1 blocks of 32 (amax over a warp, q = rint(r / dq), qsum over a warp).
// v2: thread t holds elements 4t .. 4t+3 in registers. Stages h = 1, 2 inside the thread, h = 4 .. 64 with __shfl_xor between the
// lanes t and t ^ (h / 4), h = 128, 256, 512 through shared memory (double buffered, 1 barrier per stage). Every stage computes the
// same a + b / a - b of the same pair (a = the lower index), so v is bit-identical; amax (fmaxf) and the integer qsum do not depend
// on the reduction order, and dq, inv, q, sx use the production expressions. y / qx / dx / sx are compared byte for byte.
// Timing: the 257 rotations of one decode token (64 x {5120, 6144} + 64 x {5120, 17408} + 1 x 5120) in one CUDA graph.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "dp4a_gemv.cuh"
#include "ternary_gemv.cuh"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

__global__ void __launch_bounds__(256) rotate_q8_v2(const float * __restrict__ x, const float * __restrict__ signs, float * __restrict__ y, int width,
                                                    int8_t * __restrict__ qx, float * __restrict__ dx, float * __restrict__ sx) {
    __shared__ float4 sb[2][256];
    const int t = blockIdx.y, blk = blockIdx.x, tid = threadIdx.x;
    const int64_t base = static_cast<int64_t>(t) * width + static_cast<int64_t>(blk) * 1024;
    const float4 xa = reinterpret_cast<const float4 *>(x + base)[tid];
    const float4 sa = reinterpret_cast<const float4 *>(signs + static_cast<int64_t>(blk) * 1024)[tid];
    float v0 = xa.x * sa.x, v1 = xa.y * sa.y, v2 = xa.z * sa.z, v3 = xa.w * sa.w;
    {   // h = 1: pairs (0,1), (2,3)
        const float a0 = v0, b0 = v1, a1 = v2, b1 = v3;
        v0 = a0 + b0; v1 = a0 - b0; v2 = a1 + b1; v3 = a1 - b1;
    }
    {   // h = 2: pairs (0,2), (1,3)
        const float a0 = v0, b0 = v2, a1 = v1, b1 = v3;
        v0 = a0 + b0; v2 = a0 - b0; v1 = a1 + b1; v3 = a1 - b1;
    }
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {   // h = 4 m: partner thread tid ^ m, same slot
        const bool lo = (tid & m) == 0;
        const float p0 = __shfl_xor_sync(0xffffffffu, v0, m), p1 = __shfl_xor_sync(0xffffffffu, v1, m);
        const float p2 = __shfl_xor_sync(0xffffffffu, v2, m), p3 = __shfl_xor_sync(0xffffffffu, v3, m);
        v0 = lo ? v0 + p0 : p0 - v0; v1 = lo ? v1 + p1 : p1 - v1;
        v2 = lo ? v2 + p2 : p2 - v2; v3 = lo ? v3 + p3 : p3 - v3;
    }
#pragma unroll
    for (int st = 0; st < 3; ++st) {   // h = 128, 256, 512: partner thread tid ^ (32 << st), through shared memory
        const int m = 32 << st;
        float4 * buf = sb[st & 1];
        buf[tid] = make_float4(v0, v1, v2, v3);
        __syncthreads();
        const float4 p = buf[tid ^ m];
        const bool lo = (tid & m) == 0;
        v0 = lo ? v0 + p.x : p.x - v0; v1 = lo ? v1 + p.y : p.y - v1;
        v2 = lo ? v2 + p.z : p.z - v2; v3 = lo ? v3 + p.w : p.w - v3;
    }
    const float r0 = v0 * 0.03125f, r1 = v1 * 0.03125f, r2 = v2 * 0.03125f, r3 = v3 * 0.03125f;
    reinterpret_cast<float4 *>(y + base)[tid] = make_float4(r0, r1, r2, r3);
    float amax = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float dq = amax / 127.0f;
    const float inv = dq > 0.0f ? 1.0f / dq : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(r0 * inv))), q1 = max(-127, min(127, __float2int_rn(r1 * inv)));
    const int q2 = max(-127, min(127, __float2int_rn(r2 * inv))), q3 = max(-127, min(127, __float2int_rn(r3 * inv)));
    reinterpret_cast<char4 *>(qx + base)[tid] = make_char4(static_cast<signed char>(q0), static_cast<signed char>(q1), static_cast<signed char>(q2), static_cast<signed char>(q3));
    int qsum = q0 + q1 + q2 + q3;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
    if ((tid & 7) == 0) {
        const int64_t b = static_cast<int64_t>(t) * (width / 32) + static_cast<int64_t>(blk) * 32 + (tid >> 3);
        dx[b] = dq;
        sx[b] = dq * static_cast<float>(qsum);
    }
}

static cudaError_t rot_v2(const float * x, const float * signs, float * y, int width, int T, const ActQ8 & a, cudaStream_t s) {
    rotate_q8_v2<<<dim3(static_cast<unsigned>(width / 1024), static_cast<unsigned>(T)), 256, 0, s>>>(x, signs, y, width, a.qx, a.dx, a.sx);
    return cudaGetLastError();
}

int main(int argc, char ** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 200;
    const int widths[3] = {5120, 6144, 17408};
    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    cudaStream_t s; CK(cudaStreamCreate(&s));
    ActQ8 a1, a2; CK(actq8_alloc(a1, 4, 17408)); CK(actq8_alloc(a2, 4, 17408));
    float *x, *sg, *y1, *y2;
    for (float ** p : {&x, &sg, &y1, &y2}) CK(cudaMalloc(p, sizeof(float) * 4 * 17408));
    int bad = 0, cases = 0;
    for (int w : widths)
        for (int T = 1; T <= 4; ++T)
            for (int trial = 0; trial < 60; ++trial) {
                std::vector<float> hx(static_cast<size_t>(T) * w), hs(w);
                const float sc = trial % 3 == 0 ? 1e-3f : trial % 3 == 1 ? 1.0f : 300.0f;
                for (float & v : hx) v = nd(rng) * sc;
                for (float & v : hs) v = (rng() & 1) ? 1.0f : -1.0f;
                if (trial == 5) for (size_t i = 0; i < hx.size(); i += 7) hx[i] = 0.0f;       // zeros (amax 0 blocks are possible)
                if (trial == 6) for (int i = 0; i < w; ++i) hx[i] = 0.0f;                     // an all-zero row: dq = 0, inv = 0
                CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(sg, hs.data(), w * 4, cudaMemcpyHostToDevice));
                CK(ternary_rotate_q8(x, sg, y1, w, T, a1, s)); CK(rot_v2(x, sg, y2, w, T, a2, s)); CK(cudaStreamSynchronize(s));
                const size_t n = static_cast<size_t>(T) * w, nb = n / 32;
                std::vector<uint8_t> b1(n * 4), b2(n * 4);
                bool ok = true;
                CK(cudaMemcpy(b1.data(), y1, n * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b2.data(), y2, n * 4, cudaMemcpyDeviceToHost)); ok &= b1 == b2;
                CK(cudaMemcpy(b1.data(), a1.qx, n, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b2.data(), a2.qx, n, cudaMemcpyDeviceToHost)); ok &= std::memcmp(b1.data(), b2.data(), n) == 0;
                CK(cudaMemcpy(b1.data(), a1.dx, nb * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b2.data(), a2.dx, nb * 4, cudaMemcpyDeviceToHost)); ok &= std::memcmp(b1.data(), b2.data(), nb * 4) == 0;
                CK(cudaMemcpy(b1.data(), a1.sx, nb * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b2.data(), a2.sx, nb * 4, cudaMemcpyDeviceToHost)); ok &= std::memcmp(b1.data(), b2.data(), nb * 4) == 0;
                bad += !ok; ++cases;
            }
    std::printf("bit-exactness: %d cases (widths 5120/6144/17408, T = 1..4, 60 inputs each, incl. zeros and an all-zero row): y, qx, dx, sx differ in %d\n", cases, bad);
    auto token = [&](auto f) {   // the 257 rotations of one decode token
        for (int l = 0; l < 64; ++l) { CK(f(x, sg, y1, 5120, 1, a1, s)); CK(f(x, sg, y1, l % 4 == 3 ? 6144 : 6144, 1, a1, s)); }
        for (int l = 0; l < 64; ++l) { CK(f(x, sg, y1, 5120, 1, a1, s)); CK(f(x, sg, y1, 17408, 1, a1, s)); }
        CK(f(x, sg, y1, 5120, 1, a1, s));
    };
    auto time_graph = [&](auto f) {
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal)); token(f); CK(cudaStreamEndCapture(s, &g));
        CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0)); CK(cudaGraphLaunch(ge, s)); CK(cudaStreamSynchronize(s));
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        float best = 1e30f, tot = 0;
        for (int r = 0; r < reps; ++r) {
            CK(cudaEventRecord(e0, s)); CK(cudaGraphLaunch(ge, s)); CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1));
            float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); best = std::min(best, ms); tot += ms;
        }
        return std::make_pair(best, tot / reps);
    };
    const auto tp = time_graph([&](const float * a, const float * b, float * c, int w, int T, const ActQ8 & q, cudaStream_t st) { return ternary_rotate_q8(a, b, c, w, T, q, st); });
    const auto tv = time_graph(rot_v2);
    std::printf("257 rotations per decode token in one graph (best / mean ms): production %.3f / %.3f, v2 %.3f / %.3f, saved %.3f ms\n", tp.first, tp.second,
                tv.first, tv.second, tp.second - tv.second);
    return bad != 0;
}
