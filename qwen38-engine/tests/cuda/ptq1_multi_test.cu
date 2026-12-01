// FEAT-003: gemv_ptq1_0_dp4a_multi (several PTQ1_0 matrices, one launch, T <= 5) must equal the single gemv_ptq1_0_dp4a launches bit for
// bit. Random valid weights (payload bytes < 243), the production combinations (ffn gate+up, ssm qkv+z, attn q+k+v) and odd splits.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "dp4a_gemv.cuh"
#include "ternary_gemv.cuh"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

int main() {
    ternary_ptq1_init();
    struct Case { const char * name; int in; int n; int64_t outs[3]; } cases[] = {
        {"ffn gate+up", 5120, 2, {17408, 17408, 0}}, {"ssm qkv+z", 5120, 2, {10240, 6144, 0}}, {"attn q+k+v", 5120, 3, {12288, 1024, 1024}},
        {"in=6144 pair", 6144, 2, {5120, 4096, 0}}, {"in=17408 pair", 17408, 2, {1024, 2048, 0}}, {"small triple", 5120, 3, {32, 64, 96}},
        {"in=17408 triple", 17408, 3, {4096, 32, 1024}}};
    ActQ8 a;
    CK(actq8_alloc(a, 8, 17408));
    std::mt19937 rng(11);
    std::normal_distribution<float> nd;
    std::vector<float> x(8 * 17408);
    for (float & v : x) v = nd(rng);
    float * dxin;
    CK(cudaMalloc(&dxin, x.size() * 4));
    CK(cudaMemcpy(dxin, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    int fail = 0, total = 0;
    for (const Case & c : cases) {
        CK(actq8_quantize(dxin, c.in, 8, a, 0));
        const uint8_t * W[3];
        float * ym[3], * ys[3];
        std::vector<size_t> yn(3);
        for (int i = 0; i < c.n; ++i) {
            const size_t bytes = static_cast<size_t>(c.in / 128) * 28 * c.outs[i];
            std::vector<uint8_t> w(bytes);
            for (auto & b : w) b = static_cast<uint8_t>(rng() % 243);
            for (size_t g = 0; g < bytes / 28; ++g) { w[g * 28 + 26] = static_cast<uint8_t>(rng()); w[g * 28 + 27] = 0x20 | (rng() & 7); }
            uint8_t * d;
            CK(cudaMalloc(&d, bytes));
            CK(cudaMemcpy(d, w.data(), bytes, cudaMemcpyHostToDevice));
            W[i] = d;
            yn[i] = static_cast<size_t>(5) * c.outs[i];
            CK(cudaMalloc(&ym[i], yn[i] * 4));
            CK(cudaMalloc(&ys[i], yn[i] * 4));
        }
        for (int T = 1; T <= 5; ++T) {
            if (!gemv_ptq1_0_dp4a_multi_ok(c.n, c.outs, c.in, T)) { std::printf("%s T=%d: multi not eligible (QWEN_FUSE_GEMV=0?)\n", c.name, T); ++fail; continue; }
            for (int i = 0; i < c.n; ++i) { CK(cudaMemset(ym[i], 0xFF, yn[i] * 4)); CK(cudaMemset(ys[i], 0xEE, yn[i] * 4)); }
            CK(gemv_ptq1_0_dp4a_multi(c.n, W, c.outs, ym, c.in, a, T, 0));
            for (int i = 0; i < c.n; ++i) CK(gemv_ptq1_0_dp4a(W[i], c.in, c.outs[i], a, T, ys[i], 0));
            CK(cudaDeviceSynchronize());
            bool ok = true;
            uint64_t h = 1469598103934665603ull;   // FNV-1a of the written outputs: equal across env settings (QWEN_PTQ1_WL=0/1) means bit-identical
            for (int i = 0; i < c.n; ++i) {
                std::vector<float> hm(yn[i]), hs(yn[i]);
                CK(cudaMemcpy(hm.data(), ym[i], yn[i] * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hs.data(), ys[i], yn[i] * 4, cudaMemcpyDeviceToHost));
                // only the T * out written entries are compared (the rest of the 5-row buffers keeps the two different memset patterns)
                if (std::memcmp(hm.data(), hs.data(), static_cast<size_t>(T) * c.outs[i] * 4) != 0) ok = false;
                for (size_t k = 0; k < static_cast<size_t>(T) * c.outs[i]; ++k) { uint32_t u; std::memcpy(&u, &hs[k], 4); h = (h ^ u) * 1099511628211ull; }
            }
            ++total;
            if (!ok) ++fail;
            std::printf("%s %-16s T=%d %s hash %016llx\n", ok ? "[PASS]" : "[FAIL]", c.name, T, ok ? "bit-identical" : "DIFFERS", static_cast<unsigned long long>(h));
        }
        for (int i = 0; i < c.n; ++i) { cudaFree(const_cast<uint8_t *>(W[i])); cudaFree(ym[i]); cudaFree(ys[i]); }
    }
    std::printf("ptq1_multi_test: %d cases, %d fail -> %s\n", total, fail, fail ? "FAIL" : "PASS");
    return fail ? 1 : 0;
}
