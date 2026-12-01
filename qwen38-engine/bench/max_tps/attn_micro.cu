// FEAT-RK micro benchmark of the iso3 decode attention (op_attention, T = 1, graph-captured like the engine): 16 layers of K/V at depth n,
// us per call and GB/s of K+V bytes (800 bytes per position and layer), and an FNV hash of the attention output so two environments
// (QWEN_RUST=0 / 2, QWEN_ATTN_* switches) can be compared bit for bit. Data is random but valid (fp16 scale 1.0, random codes/signs).
// Usage: attn_micro [n=32768] [reps=30] [T=1]
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <random>
#include <vector>

#include "ops.cuh"
#include "rust_kernels.cuh"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

int main(int argc, char ** argv) {
    const int n = argc > 1 ? std::atoi(argv[1]) : 32768, reps = argc > 2 ? std::atoi(argv[2]) : 30, T = argc > 3 ? std::atoi(argv[3]) : 1;
    constexpr int NH = 24, HD = 256, LAYERS = 16;
    rk_init();
    const size_t kv_bytes = static_cast<size_t>(n) * 400;   // 8 half blocks of 50 bytes per position (4 KV heads x 2)
    std::mt19937 rng(7);
    std::vector<uint8_t> h(kv_bytes);
    uint8_t * kc[LAYERS], * vc[LAYERS];
    for (int l = 0; l < LAYERS; ++l)
        for (int w = 0; w < 2; ++w) {
            for (size_t i = 0; i < kv_bytes; ++i) h[i] = static_cast<uint8_t>(rng());
            for (size_t b = 0; b < kv_bytes / 50; ++b) { h[b * 50] = 0x00; h[b * 50 + 1] = 0x3C - (b & 3); }   // fp16 scale ~ 1.0, 0.5, ...
            uint8_t ** dst = w ? &vc[l] : &kc[l];
            CK(cudaMalloc(dst, kv_bytes));
            CK(cudaMemcpy(*dst, h.data(), kv_bytes, cudaMemcpyHostToDevice));
        }
    std::normal_distribution<float> nd;
    std::vector<float> q(static_cast<size_t>(T) * NH * HD), qf(static_cast<size_t>(T) * NH * 2 * HD);
    for (float & v : q) v = nd(rng);
    for (float & v : qf) v = nd(rng);
    float * dq, * dqf, * dout, * dpart;
    int * dpos;
    CK(cudaMalloc(&dq, q.size() * 4)); CK(cudaMalloc(&dqf, qf.size() * 4));
    CK(cudaMalloc(&dout, static_cast<size_t>(T) * NH * HD * 4)); CK(cudaMalloc(&dpart, op_attention_part_floats() * 4)); CK(cudaMalloc(&dpos, 4));
    CK(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dqf, qf.data(), qf.size() * 4, cudaMemcpyHostToDevice));
    const int pos0 = n - T;
    CK(cudaMemcpy(dpos, &pos0, 4, cudaMemcpyHostToDevice));
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int l = 0; l < LAYERS; ++l) CK(op_attention(dq, dqf, kc[l], vc[l], dout, T, pos0, true, n, s, dpos, dpart, true));
    CK(cudaStreamEndCapture(s, &g));
    CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    for (int i = 0; i < 3; ++i) CK(cudaGraphLaunch(ge, s));
    CK(cudaStreamSynchronize(s));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    std::vector<float> ms;
    for (int r = 0; r < reps; ++r) {
        CK(cudaEventRecord(e0, s)); CK(cudaGraphLaunch(ge, s)); CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1));
        float m; CK(cudaEventElapsedTime(&m, e0, e1)); ms.push_back(m);
    }
    std::sort(ms.begin(), ms.end());
    std::vector<float> out(static_cast<size_t>(T) * NH * HD);
    CK(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost));
    uint64_t hsh = 1469598103934665603ull;
    for (float v : out) { uint32_t u; std::memcpy(&u, &v, 4); hsh = (hsh ^ u) * 1099511628211ull; }
    const double us = ms[ms.size() / 2] * 1000.0 / LAYERS;
    std::printf("attn n=%d T=%d: median %.1f us per layer (min %.1f)  %.1f GB/s of K+V  hash %016llx\n", n, T, us, ms[0] * 1000.0 / LAYERS,
                static_cast<double>(n) * 800 / (us * 1e3), static_cast<unsigned long long>(hsh));
    return 0;
}
