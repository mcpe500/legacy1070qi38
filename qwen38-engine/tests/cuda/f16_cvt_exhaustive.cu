// FEAT-RK: the hardware cvt.f32.f16 used by the decode-attention HW variant (QWEN_ATTN_HWCVT) equals f16_to_f32 (src/common/f16bits.hpp,
// the integer conversion the kernels used before) for all 65536 fp16 bit patterns. NaN patterns are reported separately: the integer
// version keeps the payload, the hardware canonicalises it; a K/V block scale is amax / 7-ish and never NaN or Inf (engine invariant).
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>

#include "f16bits.hpp"

__global__ void k(float * out) {
    const uint32_t h = blockIdx.x * blockDim.x + threadIdx.x;
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(static_cast<unsigned short>(h)));
    out[h] = r;
}

int main() {
    float * d;
    cudaMalloc(&d, 65536 * 4);
    k<<<256, 256>>>(d);
    static float hw[65536];
    cudaMemcpy(hw, d, sizeof(hw), cudaMemcpyDeviceToHost);
    int diff_finite = 0, diff_nan = 0, nan_pat = 0;
    for (uint32_t h = 0; h < 65536; ++h) {
        const float sw = f16_to_f32(h);
        uint32_t a, b;
        std::memcpy(&a, &sw, 4); std::memcpy(&b, &hw[h], 4);
        const bool nan = ((h >> 10) & 31) == 31 && (h & 1023) != 0;
        nan_pat += nan;
        if (a != b) { if (nan) ++diff_nan; else { ++diff_finite; if (diff_finite < 5) std::printf("DIFF h=%04x sw=%08x hw=%08x\n", h, a, b); } }
    }
    std::printf("f16_cvt_exhaustive: %d finite/inf patterns differ (must be 0), NaN patterns %d of which %d differ in payload bits\n", diff_finite, nan_pat, diff_nan);
    std::printf(diff_finite == 0 ? "PASS\n" : "FAIL\n");
    return diff_finite != 0;
}
