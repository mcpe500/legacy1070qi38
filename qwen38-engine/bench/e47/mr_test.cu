// E47 GPU gate (prepared, run by bench/e47/run_pld_verify_102k.sh): the multi-row verify kernel against the per-row QRES kernel.
// For n in {100, 4097, 32769, 50176 +- 3, 102400, 102021} and T = 2..5 (pos0 = n - T, positions 0 .. n-1 in an iso3 cache filled
// through op_kv_store), runs launch_attn_i8_qres (grid T x NKV x nsl/4, one warp per (row, slice)) and launch_attn_i8_qres_mr
// (one block of T warps per slice) on the same q / cache and compares the partial buffers (per row / head / slice: m, l and the
// 256 output values) byte for byte. Then times, at n = 102400 and T = 1..5: production FP32 op_attention (decode v2 + combine),
// QRES per-row kernel + combine and multi-row kernel + combine.
// Usage: mr_test [reps=20]    Exit 0 only if every comparison is bit-identical.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "ops.cuh"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

cudaError_t attn_i8_mr_init();
cudaError_t launch_attn_i8_qres(const float *, const uint8_t *, const uint8_t *, float *, int, int, const int *, int, cudaStream_t);
cudaError_t launch_attn_i8_qres_mr(const float *, const uint8_t *, const uint8_t *, float *, int, int, const int *, int, cudaStream_t);
void op_attention_set_i8(int m);

int main(int argc, char ** argv) {
    constexpr int NH = 24, NKV = 4, HD = 256, KVW = NKV * HD, NSL = 56, MAXN = 102400;
    const int reps = argc > 1 ? std::atoi(argv[1]) : 20;
    CK(attn_i8_mr_init());
    std::mt19937 rng(77);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    float *q, *qf, *src, *p1, *p2, *out;
    void *kc, *vc;
    const size_t part_floats = static_cast<size_t>(5) * NH * NSL * (HD + 2);
    CK(cudaMalloc(&q, sizeof(float) * 5 * NH * HD)); CK(cudaMalloc(&qf, sizeof(float) * 5 * NH * 2 * HD));
    CK(cudaMalloc(&src, sizeof(float) * 512 * KVW)); CK(cudaMalloc(&p1, sizeof(float) * part_floats)); CK(cudaMalloc(&p2, sizeof(float) * part_floats));
    CK(cudaMalloc(&out, sizeof(float) * 5 * NH * HD));
    float * pprod; CK(cudaMalloc(&pprod, sizeof(float) * op_attention_part_floats()));
    CK(cudaMalloc(&kc, static_cast<size_t>(MAXN) * 400)); CK(cudaMalloc(&vc, static_cast<size_t>(MAXN) * 400));
    {
        std::vector<float> h(5 * NH * HD), hf(5 * NH * 2 * HD), blk(static_cast<size_t>(512) * KVW);
        for (float & v : h) v = nd(rng); for (float & v : hf) v = nd(rng);
        CK(cudaMemcpy(q, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(qf, hf.data(), hf.size() * 4, cudaMemcpyHostToDevice));
        for (int which = 0; which < 2; ++which)
            for (int p = 0; p < MAXN; p += 512) {
                const int m = std::min(512, MAXN - p);
                for (size_t i = 0; i < static_cast<size_t>(m) * KVW; ++i) blk[i] = nd(rng);
                CK(cudaMemcpy(src, blk.data(), sizeof(float) * m * KVW, cudaMemcpyHostToDevice));
                CK(op_kv_store(src, which ? vc : kc, m, p, true, 0));
            }
        CK(cudaDeviceSynchronize());
    }
    const uint8_t * k8 = static_cast<const uint8_t *>(kc), * v8 = static_cast<const uint8_t *>(vc);
    int bad = 0, cases = 0;
    for (int n : {100, 4097, 32769, 50173, 50176, 50179, 102021, 102400}) {
        for (int T = 2; T <= 5; ++T) {
            const int pos0 = n - T;
            CK(cudaMemset(p1, 0xA5, sizeof(float) * part_floats)); CK(cudaMemset(p2, 0x5A, sizeof(float) * part_floats));
            CK(launch_attn_i8_qres(q, k8, v8, p1, T, pos0, nullptr, NSL, 0));
            CK(launch_attn_i8_qres_mr(q, k8, v8, p2, T, pos0, nullptr, NSL, 0));
            CK(cudaDeviceSynchronize());
            const size_t nf = static_cast<size_t>(T) * NH * NSL * (HD + 2);
            std::vector<uint8_t> a(nf * 4), b(nf * 4);
            CK(cudaMemcpy(a.data(), p1, nf * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), p2, nf * 4, cudaMemcpyDeviceToHost));
            const bool ok = a == b;
            bad += !ok; ++cases;
            if (!ok) {
                size_t first = 0; while (first < a.size() && a[first] == b[first]) ++first;
                std::printf("MISMATCH n=%d T=%d: first differing byte %zu (float %zu)\n", n, T, first, first / 4);
            }
        }
    }
    std::printf("bit-exactness: %d (n, T) cases, multi-row partials vs per-row QRES partials: %d differing\n", cases, bad);
    // ---- timing at n = 102400: one attention layer (kernel + combine), T = 1..5
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto best = [&](auto f) {
        f(); CK(cudaDeviceSynchronize());
        float b = 1e30f;
        for (int r = 0; r < reps; ++r) { CK(cudaEventRecord(e0)); f(); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); b = std::min(b, ms); }
        return b;
    };
    std::printf("n=102400, one attention layer incl. combine (best of %d, ms):  T | FP32 decode v2 | QRES per-row | QRES multi-row\n", reps);
    for (int T = 1; T <= 5; ++T) {
        const int pos0 = MAXN - T;
        op_attention_set_i8(0);
        const float tf = best([&] { CK(op_attention(q, qf, kc, vc, out, T, pos0, true, 131072, 0, nullptr, pprod, true)); });
        op_attention_set_i8(1);
        const float tq = best([&] { CK(op_attention(q, qf, kc, vc, out, T, pos0, true, 131072, 0, nullptr, pprod, true)); });
        float tm = 0;
        if (T >= 2) tm = best([&] { CK(launch_attn_i8_qres_mr(q, k8, v8, pprod, T, pos0, nullptr, NSL, 0)); CK(op_attention_combine_only(pprod, qf, out, T, NSL, 0)); });
        std::printf("  %d | %8.3f | %8.3f | %s\n", T, tf, tq, T >= 2 ? (std::to_string(tm).substr(0, 6)).c_str() : "   -  ");
    }
    op_attention_set_i8(0);
    return bad != 0;
}
