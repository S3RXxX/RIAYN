// Randomized Hadamard rotation + int8 scalar quantization (streamed block by block).
//
// y = (H D_rounds ... H D_1 x) / L^(rounds/2), with D_t random +-1 diagonals and H the
// unnormalized Walsh-Hadamard transform of size L = next power of two >= d (x zero-padded).
// The rotation is orthogonal, so dot products (and the gold standard) are unchanged, while
// the energy of outlier coordinates is spread over all L coordinates. Then
// q = clip(round(y / qscale), -127, 127). Cost O(L log L) per row instead of O(L^2).
#pragma once

#include "common.hpp"

#include <cmath>

namespace riayn {

inline void fwht(float* x, int L) {
    for (int h = 1; h < L; h <<= 1)
        for (int i = 0; i < L; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const float a = x[j], b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
}

// Rotate + quantize rows of X (m x d) into out (m x L int8). signs: rounds x L of +-1.
// Returns the number of clipped coordinates.
// AVX2 FWHT for L % 8 == 0: stages h = 1, 2, 4 inside a register (new = partner + v * sign),
// stages h >= 8 as 8-wide butterflies. Same result as fwht() up to float rounding order.
inline void fwht_avx2(float* x, int L) {
    const __m256 s1 = _mm256_setr_ps(1, -1, 1, -1, 1, -1, 1, -1);
    const __m256 s2 = _mm256_setr_ps(1, 1, -1, -1, 1, 1, -1, -1);
    const __m256 s4 = _mm256_setr_ps(1, 1, 1, 1, -1, -1, -1, -1);
    for (int i = 0; i < L; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        v = _mm256_add_ps(_mm256_permute_ps(v, 0xB1), _mm256_mul_ps(v, s1));
        v = _mm256_add_ps(_mm256_permute_ps(v, 0x4E), _mm256_mul_ps(v, s2));
        v = _mm256_add_ps(_mm256_permute2f128_ps(v, v, 1), _mm256_mul_ps(v, s4));
        _mm256_storeu_ps(x + i, v);
    }
    for (int h = 8; h < L; h <<= 1)
        for (int i = 0; i < L; i += 2 * h)
            for (int j = i; j < i + h; j += 8) {
                const __m256 a = _mm256_loadu_ps(x + j), b = _mm256_loadu_ps(x + j + h);
                _mm256_storeu_ps(x + j, _mm256_add_ps(a, b));
                _mm256_storeu_ps(x + j + h, _mm256_sub_ps(a, b));
            }
}

inline int64_t rotate_quantize(const Data& X, int L, const int8_t* signs, int rounds, float qscale, int8_t* out) {
    const float norm = (float)std::pow((double)L, -0.5 * rounds) / qscale;
    int64_t clipped = 0;
#pragma omp parallel reduction(+ : clipped)
    {
        std::vector<float> row(X.d), y(L);
#pragma omp for schedule(static)
        for (int i = 0; i < (int)X.n; ++i) {
            X.row(i, row.data());
            std::fill(y.begin(), y.end(), 0.0f);
            std::copy(row.begin(), row.end(), y.begin());
            const bool vec = (L % 32 == 0);
            for (int t = 0; t < rounds; ++t) {
                const int8_t* s = signs + (size_t)t * L;
                for (int k = 0; k < L; ++k) y[k] *= (float)s[k];
                if (vec) fwht_avx2(y.data(), L); else fwht(y.data(), L);
            }
            int8_t* o = out + (size_t)i * L;
            int k = 0;
            if (vec) {
                const __m256 nv = _mm256_set1_ps(norm);
                const __m256i hi = _mm256_set1_epi32(127), lo = _mm256_set1_epi32(-127);
                const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
                for (; k + 32 <= L; k += 32) {
                    __m256i q[4];
                    for (int u = 0; u < 4; ++u) {
                        __m256i v = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(y.data() + k + 8 * u), nv));
                        const __m256i over = _mm256_or_si256(_mm256_cmpgt_epi32(v, hi), _mm256_cmpgt_epi32(lo, v));
                        clipped += _mm_popcnt_u32((unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(over)));
                        q[u] = _mm256_max_epi32(_mm256_min_epi32(v, hi), lo);
                    }
                    const __m256i p01 = _mm256_packs_epi32(q[0], q[1]), p23 = _mm256_packs_epi32(q[2], q[3]);
                    const __m256i b = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(o + k), b);
                }
            }
            for (; k < L; ++k) {
                float v = std::nearbyint(y[k] * norm);
                if (v > 127.f) { v = 127.f; ++clipped; }
                if (v < -127.f) { v = -127.f; ++clipped; }
                o[k] = (int8_t)v;
            }
        }
    }
    return clipped;
}

}  // namespace riayn
