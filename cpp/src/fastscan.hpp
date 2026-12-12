// Asymmetric distance estimation: one side exact (int8/float), the other side 1-bit,
// with 4-bit lookup tables evaluated by vpshufb ("fast scan", as in FAISS PQ4 / RaBitQ).
//
// For a query q and a 1-bit code s = sign(y) (+-1 per coordinate):
//     <q, y>  ~=  (sum_k q_k s_k) * f_y,     f_y = ||y||_2^2 / ||y||_1
// (RaBitQ: <q,y> ~ ||y|| <q, ybar> / <ybar, yhat> with ybar = s / sqrt(L)). Only y is
// quantized, so the error is much smaller than sign-vs-sign Hamming.
//
// Evaluation: q is quantized to +-31 (qq, per-query scale) so that a group of 4
// coordinates sums to |.| <= 124 and fits int8. For each group g of 4 coordinates, a
// 16-entry table T_g[p] = sum_t (bit t of p ? +qq : -qq)[4g + t]. The codes of 32 candidates
// are interleaved per group (16 bytes: candidate j in the low nibble of byte j, candidate
// j + 16 in the high nibble), so one vpshufb gives the partial sums of group g for all
// 32 candidates. Partial sums are accumulated in int16 (<= 256 groups x 124 < 2^15).
#pragma once

#include "common.hpp"
#include "sketch.hpp"

#include <cmath>

namespace riayn {

struct FSQuery {
    int G = 0;          // groups of 4 coordinates (= 16 x words of the code)
    float scale = 1.f;  // q ~= qq * scale
    std::vector<int8_t> lut;  // G x 16
    std::vector<int8_t> qq;

    void build(const float* q, int d, int G_) {
        G = G_;
        const int L = 4 * G;
        qq.assign(L, 0);
        float mx = 0.f;
        for (int k = 0; k < d; ++k) mx = std::max(mx, std::fabs(q[k]));
        scale = mx > 0 ? mx / 31.f : 1.f;
        const float inv = 1.f / scale;
        for (int k = 0; k < d; ++k) qq[k] = (int8_t)std::lrint(q[k] * inv);
        make_lut();
    }
    // int8 rows (the rotated representation): qq = round(q * 31 / 127), no float pass, fixed scale.
    void build_i8(const int8_t* q, int d, int G_) {
        G = G_;
        const int L = 4 * G;
        qq.resize(L);
        scale = 127.f / 31.f;
        const __m256i mul = _mm256_set1_epi16(7999);  // 31/127 in Q15
        int k = 0;
        for (; k + 16 <= d; k += 16) {
            __m256i v = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q + k)));
            v = _mm256_mulhrs_epi16(v, mul);
            __m128i pk = _mm_packs_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(qq.data() + k), pk);
        }
        for (; k < d; ++k) qq[k] = (int8_t)((q[k] * 7999 + 16384) >> 15);
        for (; k < L; ++k) qq[k] = 0;
        make_lut();
    }
    void from_row(const Data& X, int64_t i, std::vector<float>& tmp, int G_) {
        if (X.dtype == I8) { build_i8(static_cast<const int8_t*>(X.ptr) + i * X.d, X.d, G_); return; }
        tmp.resize(X.d);
        X.row(i, tmp.data());
        build(tmp.data(), X.d, G_);
    }
    void make_lut() {
        lut.resize((size_t)G * 16);
        static const __m128i S[4] = {
            _mm_setr_epi8(-1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1),
            _mm_setr_epi8(-1, -1, 1, 1, -1, -1, 1, 1, -1, -1, 1, 1, -1, -1, 1, 1),
            _mm_setr_epi8(-1, -1, -1, -1, 1, 1, 1, 1, -1, -1, -1, -1, 1, 1, 1, 1),
            _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1)};
        for (int g = 0; g < G; ++g) {
            const int8_t* v = qq.data() + 4 * g;
            __m128i t = _mm_sign_epi8(_mm_set1_epi8(v[0]), S[0]);
            t = _mm_add_epi8(t, _mm_sign_epi8(_mm_set1_epi8(v[1]), S[1]));
            t = _mm_add_epi8(t, _mm_sign_epi8(_mm_set1_epi8(v[2]), S[2]));
            t = _mm_add_epi8(t, _mm_sign_epi8(_mm_set1_epi8(v[3]), S[3]));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(lut.data() + (size_t)g * 16), t);
        }
    }
    // sum_k qq_k s_k for one code, scalar (for calibration)
    int raw(const uint64_t* code) const {
        int s = 0;
        for (int g = 0; g < G; ++g) s += lut[(size_t)g * 16 + ((code[g >> 4] >> ((g & 15) * 4)) & 0xF)];
        return s;
    }
};

inline int fs_groups(const Sketches& S) { return S.W * 16; }

// Interleave the codes (sketch r) of ids[0..m) into ceil(m/32) blocks of G x 16 bytes.
inline int fs_pack(const Sketches& S, int r, const id_t* ids, int m, std::vector<uint8_t>& out) {
    const int G = fs_groups(S), nb = (m + 31) / 32;
    out.assign((size_t)nb * G * 16, 0);
    for (int v = 0; v < m; ++v) {
        const uint64_t* code = S.code(ids[v], r);
        uint8_t* B = out.data() + (size_t)(v >> 5) * G * 16 + (v & 15);
        const int sh = (v & 16) ? 4 : 0;
        for (int w = 0; w < S.W; ++w) {
            uint64_t c = code[w];
            for (int t = 0; t < 16; ++t, c >>= 4) B[(size_t)(w * 16 + t) * 16] |= (uint8_t)((c & 0xF) << sh);
        }
    }
    return nb;
}

// acc[b * 32 + j] = sum_k qq_k s_k for candidate j of block b.
inline void fs_scan(const FSQuery& Q, const uint8_t* blocks, int nb, int32_t* acc) {
    const int G = Q.G;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    alignas(32) int16_t e[16], o[16];
    for (int b = 0; b < nb; ++b) {
        const uint8_t* B = blocks + (size_t)b * G * 16;
        int32_t* out = acc + (size_t)b * 32;
        for (int j = 0; j < 32; ++j) out[j] = 0;
        for (int g0 = 0; g0 < G; g0 += 256) {  // int16 accumulators: flush every 256 groups
            __m256i ae = _mm256_setzero_si256(), ao = _mm256_setzero_si256();
            const int g1 = std::min(G, g0 + 256);
            for (int g = g0; g < g1; ++g) {
                const __m256i x = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(B + (size_t)g * 16)));
                const __m256i idx = _mm256_blend_epi32(_mm256_and_si256(x, m4),
                                                       _mm256_and_si256(_mm256_srli_epi16(x, 4), m4), 0xF0);
                const __m256i T = _mm256_broadcastsi128_si256(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(Q.lut.data() + (size_t)g * 16)));
                const __m256i r = _mm256_shuffle_epi8(T, idx);
                ae = _mm256_add_epi16(ae, _mm256_srai_epi16(_mm256_slli_epi16(r, 8), 8));
                ao = _mm256_add_epi16(ao, _mm256_srai_epi16(r, 8));
            }
            _mm256_store_si256(reinterpret_cast<__m256i*>(e), ae);
            _mm256_store_si256(reinterpret_cast<__m256i*>(o), ao);
            // int16 element t of lane l covers bytes 16 l + 2 t (even) and + 1 (odd);
            // byte position p of lane 0 is candidate p, of lane 1 candidate 16 + p.
            for (int t = 0; t < 8; ++t) {
                out[2 * t] += e[t];
                out[2 * t + 1] += o[t];
                out[16 + 2 * t] += e[8 + t];
                out[16 + 2 * t + 1] += o[8 + t];
            }
        }
    }
}

}  // namespace riayn
