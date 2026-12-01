// argmax_first (AVX2, src/engine/argmax.hpp) == the scalar first-maximum loop on random data, ties, +-inf and NaN, all tails n = 1..300 and vocab size.
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

#include "argmax.hpp"

int main() {
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 5.0f);
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    long cases = 0, fail = 0;
    auto check = [&](const std::vector<float> & v, const char * what) {
        ++cases;
        const int a = argmax_first(v.data(), static_cast<int64_t>(v.size())), b = argmax_scalar_ref(v.data(), static_cast<int64_t>(v.size()));
        if (a != b) { ++fail; std::printf("[FAIL] %s n=%zu avx2=%d scalar=%d\n", what, v.size(), a, b); }
    };
    std::vector<int> sizes;
    for (int n = 1; n <= 300; ++n) sizes.push_back(n);
    sizes.push_back(248320);
    for (int n : sizes) {
        for (int rep = 0; rep < (n == 248320 ? 20 : 12); ++rep) {
            std::vector<float> v(n);
            for (float & x : v) x = nd(rng);
            check(v, "random");
            const int a = static_cast<int>(rng() % n), b = static_cast<int>(rng() % n);
            const float top = 100.0f + static_cast<float>(rng() % 3);
            v[a] = top; v[b] = top;                     // tie: the lower index must win
            check(v, "tie");
            for (float & x : v) x = std::floor(x);      // many ties everywhere
            check(v, "quantized ties");
            v[b] = -inf; v[a] = -inf;
            check(v, "-inf entries");
            std::vector<float> w(n, -inf);
            check(w, "all -inf");
            w[static_cast<size_t>(rng() % n)] = inf; w[static_cast<size_t>(rng() % n)] = inf;
            check(w, "+inf ties");
            std::vector<float> z(n, 0.0f);
            z[static_cast<size_t>(rng() % n)] = -0.0f;
            check(z, "+-0");
            std::vector<float> q = v;
            q[static_cast<size_t>(rng() % n)] = nan;
            check(q, "NaN inside");
            q = v; q[0] = nan;
            check(q, "NaN first");
        }
    }
    std::printf("argmax_test: %ld cases, %ld fail -> %s\n", cases, fail, fail ? "FAIL" : "PASS");
    return fail ? 1 : 0;
}
