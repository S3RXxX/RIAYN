// Dot-product GEMM, C = A * B^T, with an AVX2/FMA 6x16 register-blocked micro-kernel.
//
// This is the only distance primitive of the native pipeline: leader
// assignment, leaf kNN and the NN-descent local joins are all expressed as
// small dense GEMMs over packed rows. That is the PiPNN lesson: the speed comes
// from doing many *regular* operations (contiguous loads, 12 FMA accumulators
// in registers, no branches) rather than few irregular ones (random gathers,
// one dot product at a time).
//
// Layout: A (ma x d) and B (mb x d) row-major float32. B is packed once into
// panels of NR=16 rows, transposed per KC-block, so the inner loop reads 16
// contiguous floats per k. A is packed on the fly into MR=6-row panels per
// KC-block (kept in L1 while it sweeps all B panels).
#pragma once

#include "common.hpp"

#include <algorithm>

namespace riayn {

constexpr int MR = 6;
constexpr int NR = 16;
constexpr int KC = 256;

inline int round_up(int x, int m) { return (x + m - 1) / m * m; }

struct PackedB {
    int mb = 0, d = 0, npanels = 0, nkb = 0;
    std::vector<float> buf;  // [kb][panel][KC][NR]

    void pack(const float* B, int mb_, int d_) {
        mb = mb_; d = d_;
        npanels = (mb + NR - 1) / NR;
        nkb = (d + KC - 1) / KC;
        buf.assign((size_t)nkb * npanels * KC * NR, 0.0f);
        for (int p = 0; p < npanels; ++p)
            for (int jj = 0; jj < NR; ++jj) {
                int j = p * NR + jj;
                if (j >= mb) break;
                const float* src = B + (size_t)j * d;
                for (int kb = 0; kb < nkb; ++kb) {
                    int k0 = kb * KC, kc = std::min(KC, d - k0);
                    float* dst = panel(kb, p) + jj;
                    for (int k = 0; k < kc; ++k) dst[(size_t)k * NR] = src[k0 + k];
                }
            }
    }
    RIAYN_INLINE float* panel(int kb, int p) { return buf.data() + ((size_t)kb * npanels + p) * KC * NR; }
    RIAYN_INLINE const float* panel(int kb, int p) const {
        return buf.data() + ((size_t)kb * npanels + p) * KC * NR;
    }
};

// 6x16 tile: C[0..6)[0..16) (+)= Ap (kc x 6) * Bp (kc x 16)
RIAYN_INLINE void micro_6x16(int kc, const float* RIAYN_RESTRICT Ap, const float* RIAYN_RESTRICT Bp,
                             float* RIAYN_RESTRICT C, int ldc, bool accumulate) {
    __m256 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
    if (accumulate) {
        c00 = _mm256_loadu_ps(C + 0 * ldc); c01 = _mm256_loadu_ps(C + 0 * ldc + 8);
        c10 = _mm256_loadu_ps(C + 1 * ldc); c11 = _mm256_loadu_ps(C + 1 * ldc + 8);
        c20 = _mm256_loadu_ps(C + 2 * ldc); c21 = _mm256_loadu_ps(C + 2 * ldc + 8);
        c30 = _mm256_loadu_ps(C + 3 * ldc); c31 = _mm256_loadu_ps(C + 3 * ldc + 8);
        c40 = _mm256_loadu_ps(C + 4 * ldc); c41 = _mm256_loadu_ps(C + 4 * ldc + 8);
        c50 = _mm256_loadu_ps(C + 5 * ldc); c51 = _mm256_loadu_ps(C + 5 * ldc + 8);
    } else {
        c00 = c01 = c10 = c11 = c20 = c21 = c30 = c31 = c40 = c41 = c50 = c51 = _mm256_setzero_ps();
    }
    for (int k = 0; k < kc; ++k) {
        const __m256 b0 = _mm256_loadu_ps(Bp);
        const __m256 b1 = _mm256_loadu_ps(Bp + 8);
        __m256 a;
        a = _mm256_broadcast_ss(Ap + 0); c00 = _mm256_fmadd_ps(a, b0, c00); c01 = _mm256_fmadd_ps(a, b1, c01);
        a = _mm256_broadcast_ss(Ap + 1); c10 = _mm256_fmadd_ps(a, b0, c10); c11 = _mm256_fmadd_ps(a, b1, c11);
        a = _mm256_broadcast_ss(Ap + 2); c20 = _mm256_fmadd_ps(a, b0, c20); c21 = _mm256_fmadd_ps(a, b1, c21);
        a = _mm256_broadcast_ss(Ap + 3); c30 = _mm256_fmadd_ps(a, b0, c30); c31 = _mm256_fmadd_ps(a, b1, c31);
        a = _mm256_broadcast_ss(Ap + 4); c40 = _mm256_fmadd_ps(a, b0, c40); c41 = _mm256_fmadd_ps(a, b1, c41);
        a = _mm256_broadcast_ss(Ap + 5); c50 = _mm256_fmadd_ps(a, b0, c50); c51 = _mm256_fmadd_ps(a, b1, c51);
        Ap += MR;
        Bp += NR;
    }
    _mm256_storeu_ps(C + 0 * ldc, c00); _mm256_storeu_ps(C + 0 * ldc + 8, c01);
    _mm256_storeu_ps(C + 1 * ldc, c10); _mm256_storeu_ps(C + 1 * ldc + 8, c11);
    _mm256_storeu_ps(C + 2 * ldc, c20); _mm256_storeu_ps(C + 2 * ldc + 8, c21);
    _mm256_storeu_ps(C + 3 * ldc, c30); _mm256_storeu_ps(C + 3 * ldc + 8, c31);
    _mm256_storeu_ps(C + 4 * ldc, c40); _mm256_storeu_ps(C + 4 * ldc + 8, c41);
    _mm256_storeu_ps(C + 5 * ldc, c50); _mm256_storeu_ps(C + 5 * ldc + 8, c51);
}

// Thread-local scratch for gemm_nt.
struct GemmScratch {
    std::vector<float> Ap;  // KC x MR
    GemmScratch() : Ap((size_t)KC * MR) {}
};

// C (round_up(ma, MR) x ldc, ldc >= round_up(mb, NR)) = A (ma x d) * B^T.
// Rows ma..round_up(ma) and columns mb..round_up(mb) of C hold garbage/zeros.
// symmetric = true (A and B are the same rows): only tiles on/above the
// diagonal are computed, and the lower part is mirrored afterwards.
inline void gemm_nt(const float* A, int ma, const PackedB& B, float* C, int ldc, GemmScratch& s,
                    bool symmetric = false) {
    const int d = B.d;
    const int npa = (ma + MR - 1) / MR;
    for (int kb = 0; kb < B.nkb; ++kb) {
        const int k0 = kb * KC, kc = std::min(KC, d - k0);
        for (int ip = 0; ip < npa; ++ip) {
            // pack A panel ip, k-block kb: [k][MR]
            float* ap = s.Ap.data();
            for (int r = 0; r < MR; ++r) {
                int i = ip * MR + r;
                if (i < ma) {
                    const float* src = A + (size_t)i * d + k0;
                    for (int k = 0; k < kc; ++k) ap[k * MR + r] = src[k];
                } else {
                    for (int k = 0; k < kc; ++k) ap[k * MR + r] = 0.0f;
                }
            }
            const int jp0 = symmetric ? (ip * MR) / NR : 0;
            for (int jp = jp0; jp < B.npanels; ++jp)
                micro_6x16(kc, ap, B.panel(kb, jp), C + (size_t)ip * MR * ldc + jp * NR, ldc, kb > 0);
        }
    }
    if (symmetric) {
        // row i was computed for columns >= start(i) = ((i / MR) * MR / NR) * NR; mirror the rest
        for (int i = 0; i < ma; ++i) {
            int start = ((i / MR) * MR / NR) * NR;
            float* Ci = C + (size_t)i * ldc;
            for (int j = 0; j < std::min(start, ma); ++j) Ci[j] = C[(size_t)j * ldc + i];
        }
    }
}

}  // namespace riayn
