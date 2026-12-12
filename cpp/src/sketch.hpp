// Stochastic 1-bit sketches and Hamming kernels.
//
// Sketch r of point x is a bit vector b in {0,1}^d with
//     P(b_k = 1) = Phi(x_k / (tau * s))          (probit scheme)
// implemented as Gaussian dithering: b_k = [x_k + tau * s * g > 0], g ~ N(0, 1).
// tau = 0 gives the deterministic sign sketch. s is the global std of the
// coordinates (estimated from a row sample if not given).
//
// g is drawn from a table of 65536 standard-normal quantiles indexed by 16
// random bits (one 64-bit random number gives 4 coordinates). That is a
// discretised N(0,1) with 2^-16 probability resolution, at the cost of one
// table lookup, one FMA and one compare per coordinate.
//
// Two ways to draw the noise:
//   independent (shared = 0): a fresh g for every (point, sketch, coordinate). Two
//       neighbours near 0 on coordinate k disagree with probability ~1/2 even if they
//       are identical: the noise is pure error, it only buys variety between sketches.
//   shared (shared = 1): one g per (sketch, coordinate), the same for every point, i.e.
//       sketch r thresholds coordinate k at t_rk = -tau * s * g_rk. Two points disagree
//       on bit k only if t_rk falls between x_k and y_k:
//           P(disagree) = |Phi(x_k / tau s) - Phi(y_k / tau s)|
//       so identical points always collide and the expected Hamming distance is an L1
//       distance between Phi-squashed coordinates: a locality-sensitive hash. Each
//       sketch is a different, equally valid quantization (random thresholds): variety
//       without per-point error. tau -> 0 gives back the sign sketch.
//
// Layout: bits[(i * R + r) * W + w] with W = ceil(d / 64) words per sketch,
// so the R sketches of a point are contiguous. Hamming distance summed over
// all R sketches of two points is then one popcount over R * W words.
// Padding bits (d..64W) are 0 in every sketch, so they never count.
#pragma once

#include "common.hpp"

#include <algorithm>
#include <cmath>

namespace riayn {

// Inverse standard normal CDF (P. J. Acklam's rational approximation, rel. error < 1.2e-9).
inline double inv_norm_cdf(double p) {
    static const double a[] = {-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
                               1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00};
    static const double b[] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                               6.680131188771972e+01, -1.328068155288572e+01};
    static const double c[] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                               -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00};
    static const double d[] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
                               3.754408661907416e+00};
    const double plow = 0.02425;
    if (p < plow) {
        double q = std::sqrt(-2 * std::log(p));
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
    }
    if (p > 1 - plow) {
        double q = std::sqrt(-2 * std::log(1 - p));
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
    }
    double q = p - 0.5, r = q * q;
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
}

inline const std::vector<float>& normal_table() {
    static const std::vector<float> T = [] {
        std::vector<float> t(65536);
        for (int k = 0; k < 65536; ++k) t[k] = (float)inv_norm_cdf((k + 0.5) / 65536.0);
        return t;
    }();
    return T;
}

struct Sketches {
    int64_t n = 0;
    int d = 0, R = 0, W = 0;
    float tau = 0, scale = 0;
    std::vector<uint64_t> bits;
    std::vector<float> fnorm;  // ||x||_2^2 / ||x||_1 per point (asymmetric estimator, fastscan.hpp)

    RIAYN_INLINE const uint64_t* code(int64_t i, int r = 0) const { return bits.data() + ((size_t)i * R + r) * W; }
    int words_all() const { return R * W; }  // words of all R sketches of a point
    int bits_all() const { return R * d; }
};

// Global std of the coordinates from about 4096 sampled rows.
inline float coordinate_std(const Data& X) {
    const int64_t step = std::max<int64_t>(1, X.n / 4096);
    std::vector<float> row(X.d);
    double s = 0, s2 = 0;
    int64_t c = 0;
    for (int64_t i = 0; i < X.n; i += step) {
        X.row(i, row.data());
        for (float v : row) { s += v; s2 += (double)v * v; }
        c += X.d;
    }
    double mean = s / c;
    return (float)std::sqrt(std::max(1e-30, s2 / c - mean * mean));
}

inline void make_sketches(const Data& X, int R, float tau, float scale, uint64_t seed, Sketches& S,
                          bool shared = false) {
    S.n = X.n; S.d = X.d; S.R = R; S.W = (X.d + 63) / 64; S.tau = tau;
    S.scale = (tau > 0 && scale <= 0) ? coordinate_std(X) : scale;
    S.bits.assign((size_t)S.n * R * S.W, 0ull);
    S.fnorm.assign(S.n, 0.f);
    const std::vector<float>& T = normal_table();
    const float ts = tau * S.scale;
    const int d = X.d, W = S.W;
    std::vector<float> thr;  // shared thresholds, R x d
    if (shared && tau > 0) {
        thr.resize((size_t)R * d);
        for (int r = 0; r < R; ++r) {
            Rng g(mix_seed(seed, 0xC0FFEEull + r));
            for (int k = 0; k < d; ++k) thr[(size_t)r * d + k] = ts * T[g.next() & 0xFFFF];
        }
    }
    if (X.dtype == I8 && tau <= 0 && d % 64 == 0) {
        // fast path (sign sketch of int8 codes): bits = movemask(x > 0), fnorm = sum x^2 / sum |x|
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < X.n; ++i) {
            const int8_t* x = static_cast<const int8_t*>(X.ptr) + i * d;
            __m256i sq = _mm256_setzero_si256(), ab = _mm256_setzero_si256();
            const __m256i zero = _mm256_setzero_si256(), ones = _mm256_set1_epi16(1);
            uint64_t* out0 = S.bits.data() + (size_t)i * R * W;
            for (int k = 0; k < d; k += 64) {
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + k));
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + k + 32));
                const uint32_t m0 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(v0, zero));
                const uint32_t m1 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(v1, zero));
                out0[k >> 6] = (uint64_t)m0 | ((uint64_t)m1 << 32);
                const __m256i a0 = _mm256_abs_epi8(v0), a1 = _mm256_abs_epi8(v1);
                sq = _mm256_add_epi32(sq, _mm256_madd_epi16(_mm256_maddubs_epi16(a0, a0), ones));
                sq = _mm256_add_epi32(sq, _mm256_madd_epi16(_mm256_maddubs_epi16(a1, a1), ones));
                ab = _mm256_add_epi64(ab, _mm256_sad_epu8(a0, zero));
                ab = _mm256_add_epi64(ab, _mm256_sad_epu8(a1, zero));
            }
            alignas(32) int32_t s32[8];
            alignas(32) int64_t s64[4];
            _mm256_store_si256(reinterpret_cast<__m256i*>(s32), sq);
            _mm256_store_si256(reinterpret_cast<__m256i*>(s64), ab);
            const double n2 = (double)s32[0] + s32[1] + s32[2] + s32[3] + s32[4] + s32[5] + s32[6] + s32[7];
            const double n1 = (double)(s64[0] + s64[1] + s64[2] + s64[3]);
            S.fnorm[i] = n1 > 0 ? (float)(n2 / n1) : 0.f;
            for (int r = 1; r < R; ++r) std::memcpy(out0 + (size_t)r * W, out0, sizeof(uint64_t) * W);
        }
        return;
    }
#pragma omp parallel
    {
        std::vector<float> row(d);
#pragma omp for schedule(static)
        for (int i = 0; i < (int)X.n; ++i) {
            X.row(i, row.data());
            {
                double n1 = 0, n2 = 0;
                for (int k = 0; k < d; ++k) { n1 += std::fabs(row[k]); n2 += (double)row[k] * row[k]; }
                S.fnorm[i] = n1 > 0 ? (float)(n2 / n1) : 0.f;
            }
            for (int r = 0; r < R; ++r) {
                uint64_t* out = S.bits.data() + ((size_t)i * R + r) * W;
                if (tau <= 0) {
                    for (int k = 0; k < d; ++k)
                        if (row[k] > 0) out[k >> 6] |= 1ull << (k & 63);
                } else if (!thr.empty()) {
                    const float* t = thr.data() + (size_t)r * d;
                    for (int k = 0; k < d; ++k)
                        if (row[k] + t[k] > 0) out[k >> 6] |= 1ull << (k & 63);
                } else {
                    Rng g(mix_seed(seed, (uint64_t)i * (uint64_t)R + r + 1));
                    uint64_t rnd = 0;
                    for (int k = 0; k < d; ++k) {
                        if ((k & 3) == 0) rnd = g.next();
                        const float noise = ts * T[(rnd >> ((k & 3) * 16)) & 0xFFFF];
                        if (row[k] + noise > 0) out[k >> 6] |= 1ull << (k & 63);
                    }
                }
            }
        }
    }
}

RIAYN_INLINE int hamming(const uint64_t* RIAYN_RESTRICT a, const uint64_t* RIAYN_RESTRICT b, int W) {
    int s = 0;
    for (int w = 0; w < W; ++w) s += (int)_mm_popcnt_u64(a[w] ^ b[w]);
    return s;
}

// Byte-wise popcount of 256 bits (Mula's vpshufb nibble table): 2 shuffles per 256 bits,
// and vpshufb has twice the throughput of scalar POPCNT on this kind of core.
RIAYN_INLINE __m256i popcnt_bytes(__m256i v) {
    const __m256i lut = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
                                         0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    return _mm256_add_epi8(_mm256_shuffle_epi8(lut, _mm256_and_si256(v, m4)),
                           _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(v, 4), m4)));
}

RIAYN_INLINE int hsum_epi64(__m256i v) {
    __m128i s = _mm_add_epi64(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    return (int)(_mm_cvtsi128_si64(s) + _mm_extract_epi64(s, 1));
}

// H[i * ldh + j] = hamming(A_i, B_j) for packed codes A (ma x W), B (mb x W).
// Four B codes per step share every load of A (register-level reuse, like a GEMM tile).
// Words in chunks of 4 (256 bits) go through AVX2 (byte popcounts summed per pair with
// vpsadbw, at most 8 chunks accumulated in bytes = 64 per byte, no overflow); leftover
// words use scalar POPCNT.
inline void hamming_block(const uint64_t* A, int ma, const uint64_t* B, int mb, int W, int32_t* H, int ldh) {
    const int nch = W / 4, wt = nch * 4;
    const __m256i zero = _mm256_setzero_si256();
    for (int i = 0; i < ma; ++i) {
        const uint64_t* a = A + (size_t)i * W;
        int32_t* h = H + (size_t)i * ldh;
        int j = 0;
        for (; j + 4 <= mb; j += 4) {
            const uint64_t* b0 = B + (size_t)j * W;
            const uint64_t *b1 = b0 + W, *b2 = b1 + W, *b3 = b2 + W;
            __m256i s0 = zero, s1 = zero, s2 = zero, s3 = zero;
            for (int c0 = 0; c0 < nch; c0 += 8) {
                const int c1 = std::min(nch, c0 + 8);
                __m256i t0 = zero, t1 = zero, t2 = zero, t3 = zero;
                for (int c = c0; c < c1; ++c) {
                    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 4 * c));
                    t0 = _mm256_add_epi8(t0, popcnt_bytes(_mm256_xor_si256(x, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 4 * c)))));
                    t1 = _mm256_add_epi8(t1, popcnt_bytes(_mm256_xor_si256(x, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + 4 * c)))));
                    t2 = _mm256_add_epi8(t2, popcnt_bytes(_mm256_xor_si256(x, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2 + 4 * c)))));
                    t3 = _mm256_add_epi8(t3, popcnt_bytes(_mm256_xor_si256(x, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3 + 4 * c)))));
                }
                s0 = _mm256_add_epi64(s0, _mm256_sad_epu8(t0, zero));
                s1 = _mm256_add_epi64(s1, _mm256_sad_epu8(t1, zero));
                s2 = _mm256_add_epi64(s2, _mm256_sad_epu8(t2, zero));
                s3 = _mm256_add_epi64(s3, _mm256_sad_epu8(t3, zero));
            }
            int r0 = hsum_epi64(s0), r1 = hsum_epi64(s1), r2 = hsum_epi64(s2), r3 = hsum_epi64(s3);
            for (int w = wt; w < W; ++w) {
                const uint64_t x = a[w];
                r0 += (int)_mm_popcnt_u64(x ^ b0[w]);
                r1 += (int)_mm_popcnt_u64(x ^ b1[w]);
                r2 += (int)_mm_popcnt_u64(x ^ b2[w]);
                r3 += (int)_mm_popcnt_u64(x ^ b3[w]);
            }
            h[j] = r0; h[j + 1] = r1; h[j + 2] = r2; h[j + 3] = r3;
        }
        for (; j < mb; ++j) h[j] = hamming(a, B + (size_t)j * W, W);
    }
}

// Pack codes (words [off, off + W) of the sketch block of each listed point) contiguously.
inline void pack_codes(const Sketches& S, const id_t* ids, int m, int r_first, int nwords, uint64_t* out) {
    for (int t = 0; t < m; ++t)
        std::memcpy(out + (size_t)t * nwords, S.code(ids[t], r_first), sizeof(uint64_t) * nwords);
}

}  // namespace riayn
