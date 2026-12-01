// head_argmax (device greedy pick) == the host scalar first-maximum loop `v[i] > v[best]` (NaN skipped, see ref_argmax): random rows, ties (the lowest index wins), +-0,
// +-inf, all -inf, NaN entries never win, V = 248320 and odd sizes, n = 1..8 rows.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

#include "head_topk.cuh"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); return 2; } } while (0)

// The host scalar loop `v[i] > v[best]` with NaN entries skipped (it only differs from this when v[0] itself is NaN: the loop then never
// moves off index 0; real logits are never NaN). All NaN -> 0.
static int ref_argmax(const float * v, int64_t n) {
    int64_t best = -1;
    for (int64_t i = 0; i < n; ++i) if (v[i] == v[i] && (best < 0 || v[i] > v[best])) best = i;
    return best < 0 ? 0 : static_cast<int>(best);
}

int main() {
    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0.0f, 4.0f);
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    const int Vs[] = {1, 2, 7, 255, 256, 257, 1000, 65537, 248320};
    float * d;
    unsigned long long * keys;
    int32_t * ids;
    CK(cudaMalloc(&d, sizeof(float) * 8 * 248320));
    CK(cudaMalloc(&keys, 8 * 8));
    CK(cudaMalloc(&ids, 8 * 4));
    long cases = 0, fail = 0;
    for (int V : Vs) {
        for (int rep = 0; rep < 30; ++rep) {
            const int n = 1 + static_cast<int>(rng() % 8);
            std::vector<float> h(static_cast<size_t>(n) * V);
            for (int r = 0; r < n; ++r) {
                float * row = h.data() + static_cast<size_t>(r) * V;
                const int kind = static_cast<int>(rng() % 8);
                for (int i = 0; i < V; ++i) row[i] = nd(rng);
                if (kind == 1) for (int i = 0; i < V; ++i) row[i] = std::floor(row[i]);                       // many ties
                if (kind == 2) { row[rng() % V] = 50.0f; row[rng() % V] = 50.0f; row[rng() % V] = 50.0f; }       // forced ties on top
                if (kind == 3) for (int i = 0; i < V; ++i) row[i] = -inf;
                if (kind == 4) { for (int i = 0; i < V; ++i) row[i] = -inf; row[rng() % V] = inf; row[rng() % V] = inf; }
                if (kind == 5) { for (int i = 0; i < V; ++i) row[i] = -1.0f; row[rng() % V] = -0.0f; row[rng() % V] = 0.0f; }   // +-0 tie
                if (kind == 6) { row[rng() % V] = nan; row[rng() % V] = nan; }
                if (kind == 7) { for (int i = 0; i < V; ++i) row[i] = nan; row[rng() % V] = -3.0f; }              // only one real value
            }
            CK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
            CK(head_argmax(d, V, n, keys, ids, 0));
            int32_t got[8];
            CK(cudaMemcpy(got, ids, 4 * n, cudaMemcpyDeviceToHost));
            for (int r = 0; r < n; ++r) {
                ++cases;
                const int want = ref_argmax(h.data() + static_cast<size_t>(r) * V, V);
                if (got[r] != want) { ++fail; if (fail < 10) std::printf("[FAIL] V=%d row %d/%d device=%d host=%d\n", V, r, n, got[r], want); }
            }
        }
    }
    std::printf("head_argmax_test: %ld rows, %ld fail -> %s\n", cases, fail, fail ? "FAIL" : "PASS");
    return fail ? 1 : 0;
}
