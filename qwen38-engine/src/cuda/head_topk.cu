// See head_topk.cuh. One block of 256 threads per row.
// Pass 1: block max + sum(exp(z - max)) in FP32 math with a double accumulator -> FP16 lse.
// Pass 2: K sequential block-argmax passes; each winner is masked to -INF in the (scratch) logits row.
// The row (V floats, ~1 MB at V = 248320) stays L2-resident across the K passes, so the reduction reads
// ~K MB per row from L2 rather than DRAM.
#include "head_topk.cuh"

#include "../common/f16bits.hpp"

namespace {

constexpr int kThreads = 256;

__global__ void head_topk_kernel(float * __restrict__ lg, int V, int K, int32_t * __restrict__ ids,
                                 uint16_t * __restrict__ vals, uint16_t * __restrict__ lse_out) {
    const int row = blockIdx.x;
    float * z = lg + static_cast<int64_t>(row) * V;
    const int tid = threadIdx.x;
    __shared__ float red_f[kThreads];
    __shared__ double red_d[kThreads];
    __shared__ float w_v[kThreads / 32];
    __shared__ int w_i[kThreads / 32];

    // 1. row max (block reduce)
    float m = -INFINITY;
    for (int i = tid; i < V; i += kThreads) m = fmaxf(m, z[i]);
    red_f[tid] = m;
    __syncthreads();
    for (int off = kThreads / 2; off > 0; off >>= 1) {
        if (tid < off) red_f[tid] = fmaxf(red_f[tid], red_f[tid + off]);
        __syncthreads();
    }
    const float mx = red_f[0];
    __syncthreads();

    // 2. sum of exp in double accumulation (expf math, double adds: ~1e-6 relative on 248K terms)
    double s = 0.0;
    for (int i = tid; i < V; i += kThreads) s += static_cast<double>(expf(z[i] - mx));
    red_d[tid] = s;
    __syncthreads();
    for (int off = kThreads / 2; off > 0; off >>= 1) {
        if (tid < off) red_d[tid] += red_d[tid + off];
        __syncthreads();
    }
    if (tid == 0) lse_out[row] = f32_to_f16(mx + static_cast<float>(log(red_d[0])));

    // 3. top-K descending: K block-argmax passes, ties -> the lower vocab id (matches a stable CPU sort)
    for (int k = 0; k < K; ++k) {
        float bv = -INFINITY;
        int bi = -1;
        for (int i = tid; i < V; i += kThreads) {
            const float v = z[i];
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffff, bv, off);
            const int oi = __shfl_down_sync(0xffffffff, bi, off);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
        }
        if ((tid & 31) == 0) { w_v[tid / 32] = bv; w_i[tid / 32] = bi; }
        __syncthreads();
        if (tid == 0) {
            float fv = -INFINITY;
            int fi = -1;
            for (int w = 0; w < kThreads / 32; ++w)
                if (w_v[w] > fv || (w_v[w] == fv && w_i[w] >= 0 && (fi < 0 || w_i[w] < fi))) {
                    fv = w_v[w];
                    fi = w_i[w];
                }
            ids[static_cast<int64_t>(row) * K + k] = fi;
            vals[static_cast<int64_t>(row) * K + k] = f32_to_f16(fv);
            z[fi] = -INFINITY;   // mask the winner for the next pass (block-visible after the barrier below)
        }
        __syncthreads();
    }
}

// Order-preserving key of a float (larger float, larger key); NaN = 0 (lowest), -0 = +0.
__device__ __forceinline__ uint32_t ordered_key(float v) {
    const uint32_t b = __float_as_uint(v);
    if (v != v) return 0u;
    if (b == 0x80000000u) return 0x80000000u;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

constexpr int kArgThreads = 256;

__global__ void head_argmax_kernel(const float * __restrict__ lg, int V, unsigned long long * __restrict__ keys) {
    const float * z = lg + static_cast<int64_t>(blockIdx.y) * V;
    unsigned long long best = 0ull;
    for (int i = blockIdx.x * kArgThreads + threadIdx.x; i < V; i += gridDim.x * kArgThreads) {
        const unsigned long long key = (static_cast<unsigned long long>(ordered_key(z[i])) << 32) | (0xFFFFFFFFu - static_cast<uint32_t>(i));
        best = key > best ? key : best;   // equal values: the larger (0xFFFFFFFF - i) = the lower index wins
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const unsigned long long o = __shfl_down_sync(0xffffffffu, best, off);
        best = o > best ? o : best;
    }
    __shared__ unsigned long long wb[kArgThreads / 32];
    if ((threadIdx.x & 31) == 0) wb[threadIdx.x >> 5] = best;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long m = wb[0];
        for (int w = 1; w < kArgThreads / 32; ++w) m = wb[w] > m ? wb[w] : m;
        atomicMax(&keys[blockIdx.y], m);
    }
}

__global__ void head_argmax_ids_kernel(const unsigned long long * __restrict__ keys, int32_t * __restrict__ ids) {
    ids[threadIdx.x] = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(keys[threadIdx.x] & 0xFFFFFFFFull));
}

__global__ void head_top1p_kernel(const float * __restrict__ lg, int V, const int32_t * __restrict__ ids, float * __restrict__ p) {
    const float * z = lg + static_cast<int64_t>(blockIdx.x) * V;
    const float mx = z[ids[blockIdx.x]];
    double sum = 0.0;
    for (int i = threadIdx.x; i < V; i += kArgThreads) sum += static_cast<double>(expf(z[i] - mx));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    __shared__ double ws[kArgThreads / 32];
    if ((threadIdx.x & 31) == 0) ws[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0.0;
        for (int w = 0; w < kArgThreads / 32; ++w) t += ws[w];
        p[blockIdx.x] = static_cast<float>(1.0 / t);
    }
}

}  // namespace

cudaError_t head_argmax_p(const float * lg, int64_t V, int n, unsigned long long * keys, int32_t * ids, float * p, cudaStream_t s) {
    cudaError_t e = head_argmax(lg, V, n, keys, ids, s);
    if (e != cudaSuccess) return e;
    head_top1p_kernel<<<n, kArgThreads, 0, s>>>(lg, static_cast<int>(V), ids, p);
    return cudaGetLastError();
}

cudaError_t head_argmax(const float * lg, int64_t V, int n, unsigned long long * keys, int32_t * ids, cudaStream_t s) {
    if (!lg || !keys || !ids || V < 1 || V > 0x7FFFFFFF || n < 1 || n > 8) return cudaErrorInvalidValue;
    cudaError_t e = cudaMemsetAsync(keys, 0, sizeof(unsigned long long) * static_cast<size_t>(n), s);
    if (e != cudaSuccess) return e;
    head_argmax_kernel<<<dim3(76, static_cast<unsigned>(n)), kArgThreads, 0, s>>>(lg, static_cast<int>(V), keys);
    head_argmax_ids_kernel<<<1, n, 0, s>>>(keys, ids);
    return cudaGetLastError();
}

cudaError_t head_topk(const float * lg, int64_t V, int n, int K, int32_t * ids, uint16_t * vals,
                      uint16_t * lse_out, cudaStream_t s) {
    if (!lg || !ids || !vals || !lse_out) return cudaErrorInvalidValue;
    if (V < 1 || n < 1 || K < 1 || K > 256 || K > V) return cudaErrorInvalidValue;
    head_topk_kernel<<<n, kThreads, 0, s>>>(const_cast<float *>(lg), static_cast<int>(V), K, ids, vals,
                                            lse_out);
    return cudaGetLastError();
}
