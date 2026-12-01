// First-maximum argmax over FP32 logits, AVX2 two-pass (FEAT-003 E-M16). Returns exactly what the scalar loop
//     best = 0; for (i = 1; i < n; ++i) if (v[i] > v[best]) best = i;
// returns, including ties (the lowest index wins) and +-inf. A NaN anywhere makes that loop order dependent, so any NaN falls back to
// the scalar loop. 248320 logits: 201 us scalar -> 14 us (bench/max_tps/results/rust_vs_cpp.txt, E-M8).
#pragma once
#include <immintrin.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>

inline int argmax_scalar_ref(const float * v, int64_t n) {
    int64_t best = 0;
    for (int64_t i = 1; i < n; ++i) if (v[i] > v[best]) best = i;
    return static_cast<int>(best);
}

inline int argmax_first(const float * v, int64_t n) {
#if defined(__AVX2__)
    static const bool scalar_only = std::getenv("QWEN_ARGMAX_SCALAR") != nullptr;   // A/B switch: the scalar loop of bd1a69b
    if (n < 32 || scalar_only) return argmax_scalar_ref(v, n);
    __m256 m0 = _mm256_set1_ps(-__builtin_inff()), m1 = m0, nan = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 a = _mm256_loadu_ps(v + i), b = _mm256_loadu_ps(v + i + 8);
        m0 = _mm256_max_ps(m0, a);
        m1 = _mm256_max_ps(m1, b);
        nan = _mm256_or_ps(nan, _mm256_or_ps(_mm256_cmp_ps(a, a, _CMP_UNORD_Q), _mm256_cmp_ps(b, b, _CMP_UNORD_Q)));
    }
    float lanes[8];
    _mm256_storeu_ps(lanes, _mm256_max_ps(m0, m1));
    float mx = lanes[0];
    for (int k = 1; k < 8; ++k) mx = lanes[k] > mx ? lanes[k] : mx;
    bool has_nan = _mm256_movemask_ps(nan) != 0;
    for (int64_t j = i; j < n; ++j) { has_nan |= v[j] != v[j]; mx = v[j] > mx ? v[j] : mx; }
    if (has_nan) return argmax_scalar_ref(v, n);
    const __m256 vm = _mm256_set1_ps(mx);
    int64_t j = 0;
    for (; j + 8 <= n; j += 8) {
        const int mask = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(v + j), vm, _CMP_EQ_OQ));
        if (mask) return static_cast<int>(j + __builtin_ctz(static_cast<unsigned>(mask)));
    }
    for (; j < n; ++j) if (v[j] == mx) return static_cast<int>(j);
    return 0;
#else
    return argmax_scalar_ref(v, n);
#endif
}

// Softmax probability of the winner `best` over n logits: 1 / sum_i exp(v_i - v_best) with double accumulation (the draft probability of the
// adaptive MTP drafter; same expression as top1_prob in generator.cpp).
inline float top1_prob_host(const float * v, int64_t n, int best) {
    const float mx = v[best];
    double s = 0;
    for (int64_t i = 0; i < n; ++i) s += std::exp(static_cast<double>(v[i] - mx));
    return static_cast<float>(1.0 / s);
}
