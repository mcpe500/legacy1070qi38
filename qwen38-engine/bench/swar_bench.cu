// SWAR ("several weights in one word, one multiply, read the results from other bit positions") vs __dp4a on the GTX 1070 Ti.
// Workload: ternary weights w in {-1,0,1} (PTQ1_0 values) times int8 activations x, the GEMV inner product of 2 rows.
//   A  dp4a      : 4 weights as int8 lanes of one word, 4 activations in another, one __dp4a = 4 multiply-adds.
//   B  SWAR IMAD : the user's layout: (w0+1) in bits 0..15, (w1+1) in bits 16..31 of ONE word (weights of 2 rows for the same input),
//                  times the biased activation xb = x + 128 (0..255): one 32-bit integer multiply-add = 2 multiply-adds, the two row sums
//                  read back from bits 0..15 and 16..31 (exact for up to 128 inputs: 128 * 2 * 255 = 65280 < 65536). The +1 / +128 biases are
//                  removed at the end with per-row constants.
//   C  SWAR FFMA : the same in one FP32 FMA: (w0+1) + (w1+1) * 4096 as a float, fields of 12 bits inside the 24-bit mantissa (exact for
//                  8 inputs: 8 * 510 = 4080 < 4096), then a float->int conversion and 2 bit-field extracts move the fields to int accumulators.
// Part 1 checks all three against a CPU reference on random data. Part 2 measures multiply-adds per clock per SM with 8 independent chains
// per thread (enough to hide latency), 4 blocks x 512 threads per SM, clock from clock64.
// Build: nvcc -std=c++17 -arch=sm_61 -O3 bench/swar_bench.cu -o build/swar_bench      Usage: swar_bench
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

constexpr int N = 128;   // inputs per dot product (one PTQ1_0 group)

// ---------------------------------------------------------------------------------------------- part 1: correctness, one thread
__global__ void k_check(const int8_t * w0, const int8_t * w1, const int8_t * x, int * out) {
    // A: dp4a
    int a0 = 0, a1 = 0;
    for (int i = 0; i < N; i += 4) {
        const int xw = *reinterpret_cast<const int *>(x + i);
        a0 = __dp4a(*reinterpret_cast<const int *>(w0 + i), xw, a0);
        a1 = __dp4a(*reinterpret_cast<const int *>(w1 + i), xw, a1);
    }
    out[0] = a0; out[1] = a1;
    // B: SWAR IMAD, both rows in one word
    unsigned acc = 0; int sx = 0, sw0 = 0, sw1 = 0;
    for (int i = 0; i < N; ++i) {
        const unsigned W = static_cast<unsigned>(w0[i] + 1) | (static_cast<unsigned>(w1[i] + 1) << 16);
        const unsigned xb = static_cast<unsigned>(x[i] + 128);
        acc += W * xb;                                   // ONE multiply-add: two rows at once
        sx += x[i] + 128; sw0 += w0[i]; sw1 += w1[i];    // bias constants (precomputed once per row / per input in a real kernel)
    }
    // field k = sum (w_k + 1) * xb = sum w_k*xb + sum xb ; sum w_k*xb = sum w_k*x + 128 sum w_k
    out[2] = static_cast<int>(acc & 0xFFFFu) - sx - 128 * sw0;
    out[3] = static_cast<int>(acc >> 16) - sx - 128 * sw1;
    // C: SWAR FFMA, 12-bit fields, flushed every 8 inputs
    int c0 = 0, c1 = 0;
    for (int i0 = 0; i0 < N; i0 += 8) {
        float f = 0.0f;
        for (int i = i0; i < i0 + 8; ++i) f = fmaf(static_cast<float>(w0[i] + 1) + static_cast<float>(w1[i] + 1) * 4096.0f, static_cast<float>(x[i] + 128), f);
        const unsigned u = static_cast<unsigned>(f);
        c0 += u & 4095u; c1 += u >> 12;
    }
    out[4] = c0 - sx - 128 * sw0;
    out[5] = c1 - sx - 128 * sw1;
}

// ---------------------------------------------------------------------------------------------- part 2: throughput
constexpr int ITERS = 4096, CH = 8;

__global__ void __launch_bounds__(512) k_dp4a(unsigned * out, long long * clk, unsigned seed) {
    int acc[CH], w[8], x[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) { w[k] = static_cast<int>(seed * 0x01FF00FFu * (k + 1)); x[k] = static_cast<int>(seed * 0x7F017F01u * (k + 3) + threadIdx.x); }
#pragma unroll
    for (int c = 0; c < CH; ++c) acc[c] = c;
    const long long t0 = clock64();
    for (int it = 0; it < ITERS / 8; ++it)
#pragma unroll
        for (int k = 0; k < 8; ++k)
#pragma unroll
            for (int c = 0; c < CH; ++c) asm volatile("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(acc[c]) : "r"(w[k]), "r"(x[k]));
    const long long t1 = clock64();
    if (threadIdx.x == 0 && blockIdx.x == 0) *clk = t1 - t0;
    unsigned s = 0;
#pragma unroll
    for (int c = 0; c < CH; ++c) s ^= acc[c];
    if (s == 0x9e3779b9u) out[0] = s;
}

__global__ void __launch_bounds__(512) k_swar_imad(unsigned * out, long long * clk, unsigned seed) {
    unsigned acc[CH], W[8], xb[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) { W[k] = ((seed >> k) & 3u) | (((seed >> (k + 3)) & 3u) << 16); xb[k] = (seed * (k + 1) + threadIdx.x) & 255u; }
#pragma unroll
    for (int c = 0; c < CH; ++c) acc[c] = c;
    const long long t0 = clock64();
    for (int it = 0; it < ITERS / 8; ++it)
#pragma unroll
        for (int k = 0; k < 8; ++k)
#pragma unroll
            for (int c = 0; c < CH; ++c) asm volatile("mad.lo.u32 %0, %1, %2, %0;" : "+r"(acc[c]) : "r"(W[k]), "r"(xb[k]));
    const long long t1 = clock64();
    if (threadIdx.x == 0 && blockIdx.x == 0) *clk = t1 - t0;
    unsigned s = 0;
#pragma unroll
    for (int c = 0; c < CH; ++c) s ^= acc[c];
    if (s == 0x9e3779b9u) out[0] = s;
}

// 8 FMAs then the flush (cvt + 2 extracts + 2 adds), as part 1 does
__global__ void __launch_bounds__(512) k_swar_ffma(unsigned * out, long long * clk, unsigned seed) {
    float f[CH]; unsigned a0[CH], a1[CH];
    // 8 different packed weights and 8 different activations (one per input of the flush group), as in a real dot product:
    // with constant operands ptxas folds the FMA chain (first version: 25 FFMA in the SASS, an impossible 951 MAC/clk/SM)
    float W[8], xb[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        W[k] = static_cast<float>((seed >> k) & 3u) + static_cast<float>((seed >> (k + 3)) & 3u) * 4096.0f;
        xb[k] = static_cast<float>((seed * (k + 1) + threadIdx.x) & 255u);
    }
#pragma unroll
    for (int c = 0; c < CH; ++c) { f[c] = 0.0f; a0[c] = a1[c] = c; }
    const long long t0 = clock64();
    for (int it = 0; it < ITERS / 8; ++it) {
#pragma unroll
        for (int k = 0; k < 8; ++k)
#pragma unroll
            for (int c = 0; c < CH; ++c) asm volatile("fma.rn.f32 %0, %1, %2, %0;" : "+f"(f[c]) : "f"(W[k]), "f"(xb[k]));
#pragma unroll
        for (int c = 0; c < CH; ++c) {
            unsigned u;
            asm volatile("cvt.rzi.u32.f32 %0, %1;" : "=r"(u) : "f"(f[c]));
            a0[c] += u & 4095u; a1[c] += u >> 12;
            f[c] -= static_cast<float>(u);   // = 0 exactly, but data dependent: a constant reset let ptxas hoist the whole FMA chain
        }
    }
    const long long t1 = clock64();
    if (threadIdx.x == 0 && blockIdx.x == 0) *clk = t1 - t0;
    unsigned s = 0;
#pragma unroll
    for (int c = 0; c < CH; ++c) s ^= a0[c] ^ a1[c];
    if (s == 0x9e3779b9u) out[0] = s;
}

template <typename K>
void rate(const char * name, K kernel, double macs_per_thread) {
    unsigned * out; long long * clk;
    CK(cudaMalloc(&out, 64)); CK(cudaMalloc(&clk, 8));
    int nsm = 0; CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
    const int blocks = nsm * 4, thr = 512;
    kernel<<<blocks, thr>>>(out, clk, 5); CK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    float best = 1e30f; long long cyc = 0;
    for (int r = 0; r < 5; ++r) {
        CK(cudaEventRecord(e0)); kernel<<<blocks, thr>>>(out, clk, 5); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
        if (ms < best) { best = ms; CK(cudaMemcpy(&cyc, clk, 8, cudaMemcpyDeviceToHost)); }
    }
    const double macs = static_cast<double>(blocks) * thr * macs_per_thread;
    std::printf("%-44s %7.3f ms  %8.1f G multiply-adds/s  (%6.1f per clock per SM at %.2f GHz)\n", name, best, macs / (best * 1e6),
                macs / nsm / (static_cast<double>(cyc)), static_cast<double>(cyc) / (best * 1e6));
    CK(cudaFree(out)); CK(cudaFree(clk));
}

int main() {
    std::mt19937 rng(7);
    std::vector<int8_t> w0(N), w1(N), x(N);
    int fails = 0;
    for (int trial = 0; trial < 200; ++trial) {
        for (int i = 0; i < N; ++i) {
            w0[i] = static_cast<int8_t>(static_cast<int>(rng() % 3) - 1);
            w1[i] = static_cast<int8_t>(static_cast<int>(rng() % 3) - 1);
            x[i] = static_cast<int8_t>(trial == 0 ? 127 : static_cast<int>(rng() % 256) - 128);   // trial 0: worst-case magnitudes
            if (trial == 0) { w0[i] = 1; w1[i] = 1; }
        }
        int r0 = 0, r1 = 0;
        for (int i = 0; i < N; ++i) { r0 += w0[i] * x[i]; r1 += w1[i] * x[i]; }
        int8_t * d; int * o;
        CK(cudaMalloc(&d, 3 * N)); CK(cudaMalloc(&o, 6 * 4));
        CK(cudaMemcpy(d, w0.data(), N, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d + N, w1.data(), N, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d + 2 * N, x.data(), N, cudaMemcpyHostToDevice));
        k_check<<<1, 1>>>(d, d + N, d + 2 * N, o);
        int h[6]; CK(cudaMemcpy(h, o, sizeof(h), cudaMemcpyDeviceToHost));
        const bool ok = h[0] == r0 && h[1] == r1 && h[2] == r0 && h[3] == r1 && h[4] == r0 && h[5] == r1;
        fails += !ok;
        if (!ok || trial < 2) std::printf("trial %3d ref (%d, %d)  dp4a (%d, %d)  SWAR-IMAD (%d, %d)  SWAR-FFMA (%d, %d)  %s\n", trial, r0, r1, h[0], h[1], h[2], h[3], h[4], h[5], ok ? "OK" : "MISMATCH");
        CK(cudaFree(d)); CK(cudaFree(o));
    }
    std::printf("correctness: 200 random trials of two 128-input ternary x int8 dot products, %d mismatches\n\n", fails);
    rate("A dp4a (4 weights per instruction)", k_dp4a, static_cast<double>(ITERS) * CH * 4);
    rate("B SWAR IMAD (2 weights in bits 0-15/16-31)", k_swar_imad, static_cast<double>(ITERS) * CH * 2);
    rate("C SWAR FFMA (2 weights in 12-bit fields)", k_swar_ffma, static_cast<double>(ITERS) * CH * 2);
    return 0;
}
