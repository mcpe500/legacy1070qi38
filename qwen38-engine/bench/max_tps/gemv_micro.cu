// FEAT-003 micro benchmark of the PTQ1_0 decode GEMV (T = 1..5) on the real Bonsai 2.5 27B shapes.
// Per shape: back-to-back launches inside a CUDA graph (same launch pattern as the engine), us per call and GB/s of weight
// bytes. Then one emulated token (64 layers: 48 DeltaNet + 16 attention, plus the LM head) as one graph, timed over reps.
// Weights are random (kernel time does not depend on the values, except valid base-3 codes: bytes < 243 keep the digit
// decode on the normal path). The result is not checked here: tests/cuda/ptq1_lpg_test and ternary_ab_test do that.
// Usage: gemv_micro [T=1] [reps=40]   (env QWEN_PTQ1_* switches apply, so variants are A/B-able by environment)
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "dp4a_gemv.cuh"
#include "ternary_gemv.cuh"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

struct Shape { const char * name; int in, out, per_token; uint8_t * w; float * y; };

int main(int argc, char ** argv) {
    const int T = argc > 1 ? std::atoi(argv[1]) : 1;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 40;
    ternary_ptq1_init();
    // per_token = launches per decoded token (48 DeltaNet layers, 16 attention layers; attn_q includes the output gate)
    std::vector<Shape> sh = {
        {"ffn_gate 5120x17408", 5120, 17408, 64, nullptr, nullptr}, {"ffn_up 5120x17408", 5120, 17408, 64, nullptr, nullptr},
        {"ffn_down 17408x5120", 17408, 5120, 64, nullptr, nullptr}, {"ssm_qkv 5120x10240", 5120, 10240, 48, nullptr, nullptr},
        {"ssm_gate 5120x6144", 5120, 6144, 48, nullptr, nullptr}, {"ssm_out 6144x5120", 6144, 5120, 48, nullptr, nullptr},
        {"attn_q 5120x12288", 5120, 12288, 16, nullptr, nullptr}, {"attn_out 6144x5120", 6144, 5120, 16, nullptr, nullptr},
        {"attn_k 5120x1024", 5120, 1024, 16, nullptr, nullptr}, {"attn_v 5120x1024", 5120, 1024, 16, nullptr, nullptr},
        {"lm_head 5120x248320", 5120, 248320, 1, nullptr, nullptr},
        // fusion probes (not part of the token sum): one launch over the concatenated rows of matrices that share an input
        {"PROBE gate+up 5120x34816", 5120, 34816, 0, nullptr, nullptr}, {"PROBE ssm qkv+z 5120x16384", 5120, 16384, 0, nullptr, nullptr},
        {"PROBE attn q+k+v 5120x14336", 5120, 14336, 0, nullptr, nullptr}};
    ActQ8 a;
    CK(actq8_alloc(a, 8, 17408));
    std::mt19937 rng(3);
    std::vector<float> x(8 * 17408);
    std::normal_distribution<float> nd;
    for (float & v : x) v = nd(rng);
    float * dxin;
    CK(cudaMalloc(&dxin, x.size() * 4));
    CK(cudaMemcpy(dxin, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    CK(actq8_quantize(dxin, 17408, 8, a, 0));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    double tok_us = 0, tok_bytes = 0;
    for (Shape & s : sh) {
        const size_t bytes = static_cast<size_t>(s.in / 128) * 28 * s.out;
        std::vector<uint8_t> w(bytes);
        for (size_t i = 0; i < bytes; ++i) w[i] = static_cast<uint8_t>(rng() % 243);
        for (size_t g = 0; g < bytes / 28; ++g) { w[g * 28 + 26] = 0x00; w[g * 28 + 27] = 0x20; }
        CK(cudaMalloc(&s.w, bytes));
        CK(cudaMalloc(&s.y, sizeof(float) * 8 * s.out));
        CK(cudaMemcpy(s.w, w.data(), bytes, cudaMemcpyHostToDevice));
        cudaStream_t st;
        CK(cudaStreamCreate(&st));
        const int per = 8;   // launches per graph
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < per; ++i) CK(gemv_ptq1_0_dp4a(s.w, s.in, s.out, a, T, s.y, st));
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        CK(cudaGraphLaunch(ge, st));
        CK(cudaStreamSynchronize(st));
        std::vector<float> ts;
        const int nr = s.out > 100000 ? 5 : reps;
        for (int r = 0; r < nr; ++r) {
            CK(cudaEventRecord(e0, st));
            CK(cudaGraphLaunch(ge, st));
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            float ms;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            ts.push_back(ms * 1000.0f / per);
        }
        std::sort(ts.begin(), ts.end());
        const double us = ts[ts.size() / 2];
        std::printf("%-22s T=%d %9.2f us  %6.1f GB/s  (%d per token, %.2f ms/token)\n", s.name, T, us, bytes / (us * 1e3), s.per_token,
                    us * s.per_token / 1000.0);
        tok_us += us * s.per_token;
        tok_bytes += static_cast<double>(bytes) * s.per_token;
        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(g));
    }
    std::printf("sum of isolated kernels per token: %.3f ms, %.1f MiB -> %.1f GB/s\n", tok_us / 1000.0, tok_bytes / 1048576.0,
                tok_bytes / (tok_us * 1e3));
    // emulated token: layer sequence in one graph
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    cudaGraph_t g;
    cudaGraphExec_t ge;
    auto L = [&](int i) { return gemv_ptq1_0_dp4a(sh[i].w, sh[i].in, sh[i].out, a, T, sh[i].y, st); };
    const bool fuse = std::getenv("MICRO_FUSE") && std::atoi(std::getenv("MICRO_FUSE"));   // 1: gate+up, ssm qkv+z, attn q+k+v as one launch each
    auto M = [&](std::initializer_list<int> ids) {
        const uint8_t * W[3]; int64_t outs[3]; float * y[3]; int n = 0;
        for (int i : ids) { W[n] = sh[i].w; outs[n] = sh[i].out; y[n] = sh[i].y; ++n; }
        if (!fuse || !gemv_ptq1_0_dp4a_multi_ok(n, outs, sh[*ids.begin()].in, T)) { for (int i : ids) CK(L(i)); return; }
        CK(gemv_ptq1_0_dp4a_multi(n, W, outs, y, sh[*ids.begin()].in, a, T, st));
    };
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int layer = 0; layer < 64; ++layer) {
        if (layer % 4 == 3) { M({6, 8, 9}); CK(L(7)); }
        else { M({3, 4}); CK(L(5)); }
        M({0, 1}); CK(L(2));
    }
    CK(L(10));
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    CK(cudaGraphLaunch(ge, st));
    CK(cudaStreamSynchronize(st));
    std::vector<float> ts;
    for (int r = 0; r < 15; ++r) {
        CK(cudaEventRecord(e0, st));
        CK(cudaGraphLaunch(ge, st));
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float ms;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        ts.push_back(ms);
    }
    std::sort(ts.begin(), ts.end());
    std::printf("EMULATED_TOKEN T=%d median %.3f ms  min %.3f ms  max %.3f ms  -> %.1f GB/s\n", T, ts[ts.size() / 2], ts[0], ts.back(),
                tok_bytes / (ts[ts.size() / 2] * 1e6));
    return 0;
}
