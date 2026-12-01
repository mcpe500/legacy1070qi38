// Loader and launch glue for the Rust (NVPTX) kernels, see rust_kernels.cuh. Driver API (cuModuleLoad + cuLaunchKernel): launches are
// stream-ordered and CUDA-graph capturable like <<<>>> launches.
#include "rust_kernels.cuh"

#include <cuda.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
void die(const char * what, CUresult r) {
    const char * m = nullptr;
    cuGetErrorString(r, &m);
    std::fprintf(stderr, "rust_kernels: %s failed: %s\n", what, m ? m : "?");
    std::abort();
}
#define CKD(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) die(#x, r_); } while (0)

CUmodule g_mod = nullptr;
CUmodule module() {
    if (g_mod) return g_mod;
    cudaFree(0);   // make sure the primary context exists and is current
    const char * p = std::getenv("QWEN_RUST_CUBIN");
    if (!p) p = "tools/rust_kernels/out/rk.cubin";
    CKD(cuModuleLoad(&g_mod, p));
    return g_mod;
}
CUfunction func(const char * name) {
    CUfunction f;
    CUresult r = cuModuleGetFunction(&f, module(), name);
    if (r != CUDA_SUCCESS) { std::fprintf(stderr, "rust_kernels: kernel %s\n", name); die("cuModuleGetFunction", r); }
    return f;
}

// check mode state
float * g_scratch[3] = {nullptr, nullptr, nullptr};
float * g_scratch_part = nullptr;
float * g_scratch_dn_state = nullptr, * g_scratch_dn_out = nullptr;
constexpr size_t kScratchPart = 4u << 20;   // floats (>= max partial-attention buffer, 12.6 MB)
unsigned long long * g_cnt = nullptr;   // [0] = mismatching floats, [1] = compared floats
void report() {
    if (!g_cnt) return;
    unsigned long long h[6] = {0, 0, 0, 0, 0, 0};
    cudaMemcpy(h, g_cnt, sizeof(h), cudaMemcpyDeviceToHost);
    std::fprintf(stderr, "RK_CHECK gemv mismatching_floats=%llu compared_floats=%llu\nRK_CHECK attn mismatching_floats=%llu compared_floats=%llu\nRK_CHECK dn_rec mismatching_floats=%llu compared_floats=%llu\n", h[0], h[1], h[2], h[3], h[4], h[5]);
}
void check_init() {
    if (g_cnt) return;
    for (int i = 0; i < 3; ++i) cudaMalloc(&g_scratch[i], 262144 * sizeof(float));
    cudaMalloc(&g_scratch_part, kScratchPart * sizeof(float));
    cudaMalloc(&g_scratch_dn_state, 48u * 128 * 128 * sizeof(float));
    cudaMalloc(&g_scratch_dn_out, 8u * 48 * 128 * sizeof(float));
    cudaMalloc(&g_cnt, 6 * sizeof(unsigned long long));
    cudaMemset(g_cnt, 0, 6 * sizeof(unsigned long long));
    std::atexit(report);
}
__global__ void cmp_kernel(const float * __restrict__ a, const float * __restrict__ b, int n, unsigned long long * cnt) {   // cnt points at the (mismatch, compared) pair
    unsigned bad = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        bad += __float_as_uint(a[i]) != __float_as_uint(b[i]);
    for (int off = 16; off > 0; off >>= 1) bad += __shfl_down_sync(0xffffffffu, bad, off);
    if ((threadIdx.x & 31) == 0) { if (bad) atomicAdd(&cnt[0], static_cast<unsigned long long>(bad)); }
    if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(&cnt[1], static_cast<unsigned long long>(n));
}
}  // namespace

int rk_mask() {
    static const int m = [] { const char * e = std::getenv("QWEN_RUST"); return e ? std::atoi(e) : 0; }();
    return m;
}
bool rk_check_mode() {
    static const bool c = [] { const char * e = std::getenv("QWEN_RUST_CHECK"); return e && std::atoi(e) != 0; }();
    return c;
}

void rk_init() {   // eager load (module loading is not allowed during stream capture); called from ternary_ptq1_init
    if (!rk_mask()) return;
    module();
    if (rk_check_mode()) check_init();
    if (rk_mask() & 4) rk_launch_dn(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0.0f, true, nullptr);
    if (rk_mask() & 2) rk_launch_attn(nullptr, nullptr, nullptr, nullptr, 0, nullptr, 0, dim3(0), nullptr);
    if (rk_mask() & 1) for (int nm = 1; nm <= 3; ++nm) rk_launch_lpg_t1(nm, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0, 0, nullptr);
}

cudaError_t rk_launch_lpg_t1(int nm, const uint8_t * const * W, float * const * y, const int * out, int in, const int8_t * qx, const float * dx,
                             unsigned grid, size_t smem, cudaStream_t s) {
    static CUfunction f[2][4] = {{nullptr, nullptr, nullptr, nullptr}, {nullptr, nullptr, nullptr, nullptr}};
    static const int fused = [] { const char * e = std::getenv("QWEN_RUST_PRO"); return e ? std::atoi(e) : 0; }();   // 1 = fused prologue (needs in / 128 % 4 == 0)
    const int fz = fused && (in == 0 || (in / 128) % 4 == 0) ? 1 : 0;
    if (!f[fz][nm]) { char nme[32]; std::snprintf(nme, sizeof(nme), fz ? "rk_lpg_t1f_nm%d" : "rk_lpg_t1_nm%d", nm); f[fz][nm] = func(nme); }
    if (!W) return cudaSuccess;   // rk_init: resolve the function only
    const bool chk = rk_check_mode();
    if (chk) check_init();
    const uint8_t * w[3]; float * yy[3]; int o[3];
    for (int i = 0; i < 3; ++i) {
        const int j = i < nm ? i : 0;
        w[i] = W[j]; o[i] = out[j];
        yy[i] = chk ? g_scratch[j] : y[j];
    }
    void * args[12] = {&w[0], &w[1], &w[2], &yy[0], &yy[1], &yy[2], &o[0], &o[1], &o[2], &in, &qx, &dx};
    CKD(cuLaunchKernel(f[fz][nm], grid, 1, 1, 256, 1, 1, static_cast<unsigned>(smem), reinterpret_cast<CUstream>(s), args, nullptr));
    return cudaSuccess;
}

void rk_check_lpg(int nm, float * const * y, const int * out, cudaStream_t s) {
    for (int i = 0; i < nm; ++i) cmp_kernel<<<(out[i] + 255) / 256 < 64 ? (out[i] + 255) / 256 : 64, 256, 0, s>>>(y[i], g_scratch[i], out[i], g_cnt);
}

cudaError_t rk_launch_attn(const float * qbuf, const uint8_t * kc, const uint8_t * vc, float * part, int pos0, const int * pos_dev, int nsl,
                           dim3 grid, cudaStream_t s) {
    static CUfunction f = nullptr;
    if (!f) f = func("rk_attn_dec_iso3");
    if (!qbuf) return cudaSuccess;   // rk_init: resolve only
    float * out = rk_check_mode() ? g_scratch_part : part;
    void * args[7] = {&qbuf, &kc, &vc, &out, &pos0, &pos_dev, &nsl};
    CKD(cuLaunchKernel(f, grid.x, grid.y, 1, 128, 1, 1, 512, reinterpret_cast<CUstream>(s), args, nullptr));
    return cudaSuccess;
}

void rk_check_attn(const float * part, size_t floats, cudaStream_t s) {
    if (floats > kScratchPart) { std::fprintf(stderr, "rust_kernels: partial buffer larger than the check scratch\n"); std::abort(); }
    cmp_kernel<<<64, 256, 0, s>>>(part, g_scratch_part, static_cast<int>(floats), g_cnt + 2);
}

void rk_dn_check_begin(const float * state_t, cudaStream_t s) {
    cudaMemcpyAsync(g_scratch_dn_state, state_t, 48u * 128 * 128 * sizeof(float), cudaMemcpyDeviceToDevice, s);
}
cudaError_t rk_launch_dn(const float * conv_out, const float * gate, const float * beta, const float * z, const float * ssm_norm, float * state_t,
                         float * attn_o, int T, float eps, bool vol, cudaStream_t s) {
    static CUfunction f[2] = {nullptr, nullptr};
    const int v = vol ? 1 : 0;
    if (!f[v]) f[v] = func(v ? "rk_dn_rec_vol" : "rk_dn_rec_plain");
    if (!conv_out) return cudaSuccess;   // rk_init: resolve only
    float * st = rk_check_mode() ? g_scratch_dn_state : state_t;
    float * out = rk_check_mode() ? g_scratch_dn_out : attn_o;
    void * args[9] = {&conv_out, &gate, &beta, &z, &ssm_norm, &st, &out, &T, &eps};
    CKD(cuLaunchKernel(f[v], 48, 1, 1, 128, 1, 1, 1056, reinterpret_cast<CUstream>(s), args, nullptr));
    return cudaSuccess;
}
void rk_dn_check_end(const float * state_t, const float * attn_o, int T, cudaStream_t s) {
    cmp_kernel<<<64, 256, 0, s>>>(state_t, g_scratch_dn_state, 48 * 128 * 128, g_cnt + 4);
    cmp_kernel<<<16, 256, 0, s>>>(attn_o, g_scratch_dn_out, T * 48 * 128, g_cnt + 4);
}
