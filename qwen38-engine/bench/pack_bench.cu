// Dense / non-contiguous bit packing vs __dp4a and plain FP32 on the GTX 1070 Ti (E43).
// Workload: ternary weights w in {-1,0,1} (PTQ1_0 values) x signed int8 activations x, dot products of GEMV rows.
//
// Variants (each one is checked bit-exactly against a CPU reference, then timed):
//  F  FFMA          plain FP32, 1 multiply-add per instruction (the "normal math" baseline)
//  D  dp4a          4 int8 lanes, 4 multiply-adds per instruction
//  K  mad.lo trash  ONE 32-bit multiply = 3 multiply-adds, no empty guard bits:
//                     A = x0 + x1<<11 + x2<<22          (activations at bits 0, 11, 22; signed, two's complement)
//                     B = w2 + w1<<11 + w0<<22          (weights reversed at bits 0, 11, 22)
//                     A*B mod 2^32 = sum_{i,j} x_i w_j 2^(11 i + 22 - 11 j):  i = j -> bit 22 (the dot product),
//                     i > j -> bit 33 / 44: falls off the 32-bit register (free trash can),
//                     i < j -> bits 0 / 11: the cross terms, |.| < 2^20, made non-negative by adding 2^21 so no borrow reaches bit 22.
//                     dot = (int)(A*B + 2^21) >> 22  (10-bit signed field, |dot| <= 384)
//  P  dp4a 2-row    two rows in one dp4a with 4-bit activations (the densest dp4a packing): byte = w_r + 121 w_r', x in 0..15:
//                     R = dot_r + 121 dot_r', |dot_r| <= 60  ->  dot_r' = rint(R / 121), dot_r = R - 121 dot_r'  (8 4-bit MACs)
//  S  bit-slice     32 inputs per register bit (no packing waste at all): rows = (P, N) masks, activations = 8 bit planes X_b,
//                     dot = sum_b 2^b (popc(P & X_b) - popc(N & X_b)), the int8 sign plane counted with -128
// Usage: pack_bench      Build: nvcc -std=c++17 -arch=sm_61 -O3 bench/pack_bench.cu -o build/pack_bench
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

constexpr int N = 96;   // inputs per dot product: divisible by 3 (K), 4 (D, P) and 32 (S)

__host__ __device__ inline uint32_t packA(int x0, int x1, int x2) { return static_cast<uint32_t>(x0) + (static_cast<uint32_t>(x1) << 11) + (static_cast<uint32_t>(x2) << 22); }
__host__ __device__ inline uint32_t packB(int w0, int w1, int w2) { return static_cast<uint32_t>(w2) + (static_cast<uint32_t>(w1) << 11) + (static_cast<uint32_t>(w0) << 22); }
__device__ __forceinline__ int trash_dot3(uint32_t A, uint32_t B) { return static_cast<int>(A * B + (1u << 21)) >> 22; }

// ---------------------------------------------------------------------------------------------- correctness (1 thread)
__global__ void k_check(const int8_t * w0, const int8_t * w1, const int8_t * x, const int8_t * x4, int * out) {
    float f = 0; int d = 0, k = 0, s = 0;
    for (int i = 0; i < N; ++i) f = fmaf(static_cast<float>(w0[i]), static_cast<float>(x[i]), f);
    for (int i = 0; i < N; i += 4) d = __dp4a(*reinterpret_cast<const int *>(w0 + i), *reinterpret_cast<const int *>(x + i), d);
    for (int i = 0; i < N; i += 3) k += trash_dot3(packA(x[i], x[i + 1], x[i + 2]), packB(w0[i], w0[i + 1], w0[i + 2]));
    for (int i0 = 0; i0 < N; i0 += 32) {   // bit-slice: lane bit = input
        uint32_t P = 0, Nm = 0, X[8] = {};
        for (int i = 0; i < 32; ++i) {
            P |= static_cast<uint32_t>(w0[i0 + i] == 1) << i; Nm |= static_cast<uint32_t>(w0[i0 + i] == -1) << i;
            for (int b = 0; b < 8; ++b) X[b] |= ((static_cast<uint32_t>(static_cast<uint8_t>(x[i0 + i])) >> b) & 1u) << i;
        }
        for (int b = 0; b < 8; ++b) s += (b == 7 ? -128 : (1 << b)) * (__popc(P & X[b]) - __popc(Nm & X[b]));
    }
    int pa = 0, pb = 0;   // two rows (w0, w1) with 4-bit activations x4 in 0..15
    for (int i = 0; i < N; i += 4) {
        uint32_t bw = 0;
        for (int l = 0; l < 4; ++l) bw |= (static_cast<uint32_t>(w0[i + l] + 121 * w1[i + l]) & 0xFFu) << (8 * l);
        const int R = __dp4a(static_cast<int>(bw), *reinterpret_cast<const int *>(x4 + i), 0);
        const int hi = __float2int_rn(static_cast<float>(R) * (1.0f / 121.0f));
        pa += R - 121 * hi; pb += hi;
    }
    out[0] = static_cast<int>(f); out[1] = d; out[2] = k; out[3] = s; out[4] = pa; out[5] = pb;
}

// ---------------------------------------------------------------------------------------------- throughput
// Every kernel: 8 independent chains (rows) per thread, operands that change every iteration (activations XORed with a per-iteration
// salt shared by all chains, so ptxas can neither hoist nor merge; the salt costs the same 1 op per 8 steps in every variant),
// 4 blocks x 512 threads per SM. Multiply-adds counted per variant.
constexpr int ITERS = 2048, CH = 8;

__global__ void __launch_bounds__(512) k_ffma(float * out, unsigned seed) {
    float acc[CH], w[CH];
#pragma unroll
    for (int c = 0; c < CH; ++c) { acc[c] = 0.f; w[c] = static_cast<float>(static_cast<int>((seed >> c) % 3) - 1); }
    uint32_t xb = 0x3f800000u + threadIdx.x;
    for (int it = 0; it < ITERS; ++it) {
        const float x = __uint_as_float(xb ^ (static_cast<uint32_t>(it) & 0xFFu));
#pragma unroll
        for (int c = 0; c < CH; ++c) acc[c] = fmaf(w[c], x, acc[c]);
    }
    float s = 0; for (int c = 0; c < CH; ++c) s += acc[c];
    if (s == 1234.5f) out[0] = s;
}
__global__ void __launch_bounds__(512) k_dp4a(int * out, unsigned seed) {
    int acc[CH], w[CH];
#pragma unroll
    for (int c = 0; c < CH; ++c) { acc[c] = 0; w[c] = static_cast<int>(seed * (c + 1) * 0x01FF00FFu); }
    const int xb = static_cast<int>(seed * 0x7F017F01u + threadIdx.x);
    for (int it = 0; it < ITERS; ++it) {
        const int x = xb ^ (it * 0x01010101);
#pragma unroll
        for (int c = 0; c < CH; ++c) acc[c] = __dp4a(w[c], x, acc[c]);
    }
    int s = 0; for (int c = 0; c < CH; ++c) s ^= acc[c];
    if (s == 0x12345) out[0] = s;
}
__global__ void __launch_bounds__(512) k_trash(int * out, unsigned seed) {
    int acc[CH]; uint32_t B[CH];
#pragma unroll
    for (int c = 0; c < CH; ++c) { acc[c] = 0; B[c] = packB(static_cast<int>((seed >> c) % 3) - 1, static_cast<int>((seed >> (c + 2)) % 3) - 1, static_cast<int>((seed >> (c + 4)) % 3) - 1); }
    const uint32_t xa = packA(static_cast<int>(threadIdx.x & 127), -5, 77);
    for (int it = 0; it < ITERS; ++it) {
        const uint32_t A = xa ^ (static_cast<uint32_t>(it) & 7u) * 0x00400801u;   // flips low bits of each activation field
#pragma unroll
        for (int c = 0; c < CH; ++c) acc[c] += trash_dot3(A, B[c]);
    }
    int s = 0; for (int c = 0; c < CH; ++c) s ^= acc[c];
    if (s == 0x12345) out[0] = s;
}
__global__ void __launch_bounds__(512) k_pair4(int * out, unsigned seed) {
    int pa[CH], pb[CH], bw[CH];
#pragma unroll
    for (int c = 0; c < CH; ++c) { pa[c] = pb[c] = 0; bw[c] = static_cast<int>(0x79870079u ^ (seed * (c + 1) & 0x01010101u)); }
    const int xb = static_cast<int>((seed + threadIdx.x) & 0x0F0F0F0Fu);
    for (int it = 0; it < ITERS; ++it) {
        const int x = xb ^ ((it & 7) * 0x01010101);
#pragma unroll
        for (int c = 0; c < CH; ++c) {
            const int R = __dp4a(bw[c], x, 0);
            const int hi = __float2int_rn(static_cast<float>(R) * (1.0f / 121.0f));
            pa[c] += R - 121 * hi; pb[c] += hi;
        }
    }
    int s = 0; for (int c = 0; c < CH; ++c) s ^= pa[c] ^ pb[c];
    if (s == 0x12345) out[0] = s;
}
__global__ void __launch_bounds__(512) k_slice(int * out, unsigned seed) {
    int pos[CH], neg[CH]; uint32_t P[CH], Nm[CH];
#pragma unroll
    for (int c = 0; c < CH; ++c) { pos[c] = neg[c] = 0; P[c] = seed * (c + 3) & 0x55555555u; Nm[c] = seed * (c + 5) & 0xAAAAAAAAu; }
    uint32_t X[8];
#pragma unroll
    for (int b = 0; b < 8; ++b) X[b] = seed * (b + 7) + threadIdx.x;
    for (int it = 0; it < ITERS; ++it) {
        const uint32_t salt = static_cast<uint32_t>(it);
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint32_t xb = X[b] ^ salt;
            const int wgt = b == 7 ? -128 : (1 << b);
#pragma unroll
            for (int c = 0; c < CH; ++c) { pos[c] += wgt * __popc(P[c] & xb); neg[c] += wgt * __popc(Nm[c] & xb); }
        }
    }
    int s = 0; for (int c = 0; c < CH; ++c) s ^= pos[c] - neg[c];
    if (s == 0x12345) out[0] = s;
}

template <typename K, typename T>
double rate(const char * name, K kernel, T * out, double macs_per_thread, const char * unit) {
    int nsm = 0; CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
    const int blocks = nsm * 4, thr = 512;
    kernel<<<blocks, thr>>>(out, 5u); CK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    float best = 1e30f;
    for (int r = 0; r < 7; ++r) {
        CK(cudaEventRecord(e0)); kernel<<<blocks, thr>>>(out, 5u); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); best = std::fmin(best, ms);
    }
    const double g = static_cast<double>(blocks) * thr * macs_per_thread / (best * 1e6);
    std::printf("%-52s %7.3f ms  %9.1f G %s/s\n", name, best, g, unit);
    return g;
}

int main() {
    std::mt19937 rng(11);
    std::vector<int8_t> w0(N), w1(N), x(N), x4(N);
    int fails = 0;
    for (int trial = 0; trial < 1000; ++trial) {
        for (int i = 0; i < N; ++i) {
            w0[i] = static_cast<int8_t>(static_cast<int>(rng() % 3) - 1); w1[i] = static_cast<int8_t>(static_cast<int>(rng() % 3) - 1);
            x[i] = static_cast<int8_t>(static_cast<int>(rng() % 256) - 128); x4[i] = static_cast<int8_t>(rng() % 16);
            if (trial == 0) { w0[i] = 1; w1[i] = -1; x[i] = -128; x4[i] = 15; }   // extreme values
            if (trial == 1) { w0[i] = -1; w1[i] = 1; x[i] = 127; x4[i] = 15; }
        }
        int r = 0, ra = 0, rb = 0;
        for (int i = 0; i < N; ++i) { r += w0[i] * x[i]; ra += w0[i] * x4[i]; rb += w1[i] * x4[i]; }
        int8_t * d; int * o;
        CK(cudaMalloc(&d, 4 * N)); CK(cudaMalloc(&o, 6 * 4));
        CK(cudaMemcpy(d, w0.data(), N, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d + N, w1.data(), N, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d + 2 * N, x.data(), N, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d + 3 * N, x4.data(), N, cudaMemcpyHostToDevice));
        k_check<<<1, 1>>>(d, d + N, d + 2 * N, d + 3 * N, o);
        int h[6]; CK(cudaMemcpy(h, o, sizeof(h), cudaMemcpyDeviceToHost));
        const bool ok = h[0] == r && h[1] == r && h[2] == r && h[3] == r && h[4] == ra && h[5] == rb;
        fails += !ok;
        if (!ok || trial < 3)
            std::printf("trial %4d  ref %6d | FFMA %6d dp4a %6d mad.lo-trash %6d bit-slice %6d | 4-bit 2-row ref (%d,%d) got (%d,%d)  %s\n", trial, r, h[0], h[1], h[2], h[3],
                        ra, rb, h[4], h[5], ok ? "OK" : "MISMATCH");
        CK(cudaFree(d)); CK(cudaFree(o));
    }
    std::printf("correctness: 1000 trials (2 with extreme values) of %d-input ternary x int8 dot products: %d mismatches\n\n", N, fails);
    float * of; int * oi;
    CK(cudaMalloc(&of, 64)); CK(cudaMalloc(&oi, 64));
    const double it = ITERS * CH;
    const double gF = rate("F  FFMA, plain FP32 (1 MAC / instr)", k_ffma, of, it, "MAC(8b)");
    const double gD = rate("D  dp4a (4 MAC / instr)", k_dp4a, oi, it * 4, "MAC(8b)");
    const double gK = rate("K  mad.lo trash layout 0/11/22 (3 MAC / multiply)", k_trash, oi, it * 3, "MAC(8b)");
    const double gP = rate("P  dp4a 2 rows, 4-bit activations (8 MAC / dp4a)", k_pair4, oi, it * 8, "MAC(4b)");
    const double gS = rate("S  bit-slice popcount, 32 inputs per word", k_slice, oi, static_cast<double>(ITERS) * CH * 32, "MAC(8b)");
    std::printf("\nrelative to dp4a: FFMA %.2fx, mad.lo trash %.2fx, 2-row 4-bit %.2fx (= %.2fx in 8-bit MAC: 2 dp4a per 8-bit activation), bit-slice %.2fx\n",
                gF / gD, gK / gD, gP / gD, gP / gD / 2, gS / gD);
    return fails != 0;
}
