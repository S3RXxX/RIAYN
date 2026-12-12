// Common definitions: portable macros, data view with float16 -> float32 conversion.
#pragma once

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(_MSC_VER)
#define RIAYN_RESTRICT __restrict
#define RIAYN_INLINE __forceinline
#else
#define RIAYN_RESTRICT __restrict__
#define RIAYN_INLINE inline __attribute__((always_inline))
#endif

namespace riayn {

using id_t = int32_t;

// I8: int8 codes stored as raw integers. Products of int8 rows are computed exactly
// (|dot| <= 1024 * 127^2 < 2^24, exact in float32), the real-valued scale is applied by
// the caller (Python), so rankings and pools never need it.
enum DType : int { F32 = 0, F16 = 1, I8 = 2 };

// float16 (IEEE half, as stored in the HDF5 files) -> float32, 8 lanes at a time (F16C).
inline void f16_to_f32(const uint16_t* RIAYN_RESTRICT src, float* RIAYN_RESTRICT dst, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i))));
    if (i < n) {  // tail: convert a zero-padded block of 8
        alignas(16) uint16_t h[8] = {0};
        alignas(32) float f[8];
        std::memcpy(h, src + i, sizeof(uint16_t) * (n - i));
        _mm256_store_ps(f, _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(h))));
        std::memcpy(dst + i, f, sizeof(float) * (n - i));
    }
}

// Read-only view of the n x d data matrix, stored as float32 or float16.
// Distance kernels always work on float32 rows copied ("packed") into
// contiguous thread-local buffers: conversion costs O(d) per row, while the
// GEMM that follows costs O(m d) per row, so it is negligible.
struct Data {
    const void* ptr = nullptr;
    int dtype = F32;
    int64_t n = 0;
    int d = 0;

    RIAYN_INLINE void row(int64_t i, float* out) const {
        if (dtype == F32) {
            std::memcpy(out, static_cast<const float*>(ptr) + i * d, sizeof(float) * d);
        } else if (dtype == F16) {
            f16_to_f32(static_cast<const uint16_t*>(ptr) + i * d, out, d);
        } else {
            const int8_t* s = static_cast<const int8_t*>(ptr) + i * d;
            int k = 0;
            for (; k + 8 <= d; k += 8)
                _mm256_storeu_ps(out + k, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                                              _mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + k)))));
            for (; k < d; ++k) out[k] = (float)s[k];
        }
    }
    // int8 x int8 dot product, exact. |a| * sign(b, a) turns the signed x signed product into the
    // unsigned x signed form of vpmaddubsw: 32 bytes per step (pairs of products <= 2 * 127^2 fit
    // int16 because codes are clipped to +-127, never -128), then vpmaddwd with ones -> int32.
    // int8 dot over coordinates [k0, k1) (multiples of 32), exact int32
    int32_t dot_i8_range(int64_t i, int64_t j, int k0, int k1) const {
        const int8_t* a = static_cast<const int8_t*>(ptr) + i * d;
        const int8_t* b = static_cast<const int8_t*>(ptr) + j * d;
        const __m256i ones = _mm256_set1_epi16(1);
        __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
        int k = k0;
        for (; k + 64 <= k1; k += 64) {
            __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + k));
            __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + k));
            __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + k + 32));
            __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + k + 32));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(
                       _mm256_maddubs_epi16(_mm256_abs_epi8(x0), _mm256_sign_epi8(y0, x0)), ones));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(
                       _mm256_maddubs_epi16(_mm256_abs_epi8(x1), _mm256_sign_epi8(y1, x1)), ones));
        }
        for (; k + 32 <= k1; k += 32) {
            __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + k));
            __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + k));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(
                       _mm256_maddubs_epi16(_mm256_abs_epi8(x0), _mm256_sign_epi8(y0, x0)), ones));
        }
        __m256i acc = _mm256_add_epi32(acc0, acc1);
        __m128i v = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        v = _mm_hadd_epi32(v, v);
        v = _mm_hadd_epi32(v, v);
        int32_t t = _mm_cvtsi128_si32(v);
        for (; k < k1; ++k) t += (int32_t)a[k] * b[k];
        return t;
    }

    float dot_i8(int64_t i, int64_t j) const {
        const int8_t* a = static_cast<const int8_t*>(ptr) + i * d;
        const int8_t* b = static_cast<const int8_t*>(ptr) + j * d;
        const __m256i ones = _mm256_set1_epi16(1);
        __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
        int k = 0;
        for (; k + 64 <= d; k += 64) {
            __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + k));
            __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + k));
            __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + k + 32));
            __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + k + 32));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(
                       _mm256_maddubs_epi16(_mm256_abs_epi8(x0), _mm256_sign_epi8(y0, x0)), ones));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(
                       _mm256_maddubs_epi16(_mm256_abs_epi8(x1), _mm256_sign_epi8(y1, x1)), ones));
        }
        for (; k + 32 <= d; k += 32) {
            __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + k));
            __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + k));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(
                       _mm256_maddubs_epi16(_mm256_abs_epi8(x0), _mm256_sign_epi8(y0, x0)), ones));
        }
        __m256i acc = _mm256_add_epi32(acc0, acc1);
        __m128i v = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        v = _mm_hadd_epi32(v, v);
        v = _mm_hadd_epi32(v, v);
        int32_t t = _mm_cvtsi128_si32(v);
        for (; k < d; ++k) t += (int32_t)a[k] * b[k];
        return (float)t;
    }
    // Exact dot product of rows i and j, read in place (F16C conversion for float16).
    float dot(int64_t i, int64_t j) const {
        if (dtype == I8) return dot_i8(i, j);
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        int k = 0;
        float tail = 0.0f;
        if (dtype == F32) {
            const float* a = static_cast<const float*>(ptr) + i * d;
            const float* b = static_cast<const float*>(ptr) + j * d;
            for (; k + 16 <= d; k += 16) {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 8), _mm256_loadu_ps(b + k + 8), acc1);
            }
            for (; k < d; ++k) tail += a[k] * b[k];
        } else {
            const uint16_t* a = static_cast<const uint16_t*>(ptr) + i * d;
            const uint16_t* b = static_cast<const uint16_t*>(ptr) + j * d;
            for (; k + 16 <= d; k += 16) {
                acc0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(a + k))),
                                       _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(b + k))), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(a + k + 8))),
                                       _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(b + k + 8))), acc1);
            }
            if (k < d) {
                float fa[16], fb[16];
                f16_to_f32(a + k, fa, d - k);
                f16_to_f32(b + k, fb, d - k);
                for (int t = 0; t < d - k; ++t) tail += fa[t] * fb[t];
            }
        }
        __m256 acc = _mm256_add_ps(acc0, acc1);
        __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
        lo = _mm_add_ps(lo, hi);
        lo = _mm_hadd_ps(lo, lo);
        lo = _mm_hadd_ps(lo, lo);
        return _mm_cvtss_f32(lo) + tail;
    }

    // Pack rows ids[0..m) into out (m x d, row-major).
    void pack(const id_t* ids, int m, float* out) const {
        for (int r = 0; r < m; ++r) row(ids[r], out + (size_t)r * d);
    }
};

// Small, fast, seedable generator (splitmix64), one per thread / task.
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ^ 0x9E3779B97F4A7C15ull) {}
    RIAYN_INLINE uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    RIAYN_INLINE uint32_t below(uint32_t m) { return (uint32_t)((next() >> 32) * (uint64_t)m >> 32); }
    RIAYN_INLINE double uniform() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
};

inline uint64_t mix_seed(uint64_t a, uint64_t b) {
    Rng r(a * 0x100000001B3ull + b);
    return r.next();
}

}  // namespace riayn
