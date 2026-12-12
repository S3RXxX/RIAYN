// NN-descent with local joins.
//
// Classic NN-descent (Dong et al., 2011): for every point u, the members of
// its neighbourhood (sampled forward + reverse neighbours, new/old rule) are
// compared with each other, and each pair (p, q) is offered to the pools of
// p and q. Two join kernels:
//
//   nnd_iteration       (PiPNN-style baseline) the neighbourhood is packed
//                       and joined with one float GEMM: new members x all members.
//   nnd_iteration_gate  (RIAYN) the join is first done in 1-bit space: one
//                       Hamming block (XOR/popcount) new x all on the rank
//                       codes. An exact dot product is computed only if the
//                       similarity predicted from the Hamming distance could
//                       beat the worst entry of p's or q's pool:
//                           a + b * cos(pi * h / D) + z * sigma > min(worst_p, worst_q)
//                       (a, b, sigma) are fitted at the start of each
//                       iteration on (Hamming, exact) pairs already in the pool.
//                       z trades recall for exact products.
#pragma once

#include "common.hpp"
#include "gemm.hpp"
#include "pool.hpp"
#include "fastscan.hpp"
#include "sketch.hpp"

#include <algorithm>
#include <cmath>

namespace riayn {

struct NNDParams {
    int sample = 12;   // max new (and max old) forward neighbours used per point
    int reverse = 12;  // max new (and max old) reverse neighbours added per point
    float gate_z = 2.0f;
    // RIAYN: rank-biased reverse sampling. 0 = uniform reservoir. > 0: weighted reservoir
    // (Efraimidis-Spirakis) with weight (1 + rank of v in u's sampled list)^(-rev_beta): a hub v keeps
    // the reverse edges from points that rank it near the top, not a uniform subset of its fans.
    float rev_beta = 0.0f;
};

struct NNDStats {
    int64_t updates = 0;
    int64_t pairs = 0;    // candidate pairs examined
    int64_t exact = 0;    // exact dot products computed
    int64_t hamming = 0;  // Hamming distances computed
    double calib_a = 0, calib_b = 0, calib_sigma = 0;
    int64_t partial = 0;  // exact products abandoned after the first half of the coordinates
};

// Sampled neighbourhoods of one iteration.
struct Samples {
    int s = 0, r = 0;
    std::vector<id_t> fnew, fold, rnew, rold;
    std::vector<int> nfn, nfo, cnew, cold;

    // members of u's neighbourhood: new ones first (mn of them), deduplicated
    void members(int u, std::vector<id_t>& mem, int& mn) const {
        mem.clear();
        auto add = [&](id_t v) {
            if (v < 0 || v == u) return;
            for (id_t w : mem)
                if (w == v) return;
            mem.push_back(v);
        };
        for (int t = 0; t < nfn[u]; ++t) add(fnew[(size_t)u * s + t]);
        for (int t = 0; t < std::min(cnew[u], r); ++t) add(rnew[(size_t)u * r + t]);
        mn = (int)mem.size();
        if (mn == 0) return;
        for (int t = 0; t < nfo[u]; ++t) add(fold[(size_t)u * s + t]);
        for (int t = 0; t < std::min(cold[u], r); ++t) add(rold[(size_t)u * r + t]);
    }
};

inline Samples sample_neighbourhoods(Pool& pool, const NNDParams& p, uint64_t seed) {
    const int n = (int)pool.n, K = pool.K;
    Samples S;
    S.s = std::min(p.sample, K);
    S.r = p.reverse;
    const int s = S.s, r = S.r;
    S.fnew.assign((size_t)n * s, -1); S.fold.assign((size_t)n * s, -1);
    S.nfn.assign(n, 0); S.nfo.assign(n, 0);
#pragma omp parallel for schedule(static)
    for (int u = 0; u < n; ++u) {  // rows are sorted best first on entry
        const id_t* I = pool.ids + (int64_t)u * K;
        uint8_t* F = pool.flags + (int64_t)u * K;
        int a = 0, b = 0;
        for (int j = 0; j < K; ++j) {
            if (I[j] < 0) continue;
            if (F[j]) {
                if (a < s) { S.fnew[(size_t)u * s + a++] = I[j]; F[j] = 0; }
            } else if (b < s) {
                S.fold[(size_t)u * s + b++] = I[j];
            }
        }
        S.nfn[u] = a;
        S.nfo[u] = b;
    }
    S.rnew.assign((size_t)n * r, -1); S.rold.assign((size_t)n * r, -1);
    S.cnew.assign(n, 0); S.cold.assign(n, 0);
    const bool wres = p.rev_beta > 0.f;
    std::vector<float> knew, kold;
    if (wres) { knew.assign((size_t)n * r, -std::numeric_limits<float>::infinity()); kold = knew; }
#pragma omp parallel
    {
#ifdef _OPENMP
        Rng rng(mix_seed(seed, 1000 + omp_get_thread_num()));
#else
        Rng rng(mix_seed(seed, 1000));
#endif
#pragma omp for schedule(static)
        for (int u = 0; u < n; ++u) {
            for (int t = 0; t < S.nfn[u] + S.nfo[u]; ++t) {  // reservoir sampling of reverse edges
                const bool isnew = t < S.nfn[u];
                const id_t v = isnew ? S.fnew[(size_t)u * s + t] : S.fold[(size_t)u * s + t - S.nfn[u]];
                std::vector<id_t>& R = isnew ? S.rnew : S.rold;
                std::vector<int>& cnt = isnew ? S.cnew : S.cold;
                if (wres) {
                    const int rank = isnew ? t : t - S.nfn[u];
                    const float key = (float)(std::log(rng.uniform() + 1e-300) * std::pow(1.0 + rank, p.rev_beta));
                    std::vector<float>& KK = isnew ? knew : kold;
                    pool.lock(v);
                    ++cnt[v];
                    float* kv = KK.data() + (size_t)v * r;
                    int lo = 0;
                    for (int q = 1; q < r; ++q)
                        if (kv[q] < kv[lo]) lo = q;
                    if (key > kv[lo]) { kv[lo] = key; R[(size_t)v * r + lo] = u; }
                    pool.unlock(v);
                    continue;
                }
                pool.lock(v);
                int c = cnt[v]++;
                if (c < r) R[(size_t)v * r + c] = u;
                else {
                    uint32_t j = rng.below((uint32_t)(c + 1));
                    if ((int)j < r) R[(size_t)v * r + j] = u;
                }
                pool.unlock(v);
            }
        }
    }
    return S;
}

// Baseline: GEMM local joins.
inline NNDStats nnd_iteration(const Data& X, Pool& pool, const NNDParams& p, uint64_t seed) {
    const int n = (int)pool.n, d = X.d;
    Samples S = sample_neighbourhoods(pool, p, seed);
    int64_t updates = 0, pairs = 0;
#pragma omp parallel reduction(+ : updates, pairs)
    {
        GemmScratch gs;
        PackedB PB;
        std::vector<id_t> mem;
        std::vector<float> A, C;
#pragma omp for schedule(dynamic, 64)
        for (int u = 0; u < n; ++u) {
            int mn = 0;
            S.members(u, mem, mn);
            const int m = (int)mem.size();
            if (mn == 0 || m < 2) continue;
            A.resize((size_t)m * d);
            X.pack(mem.data(), m, A.data());
            PB.pack(A.data(), m, d);
            const int ldc = round_up(m, NR);
            C.resize((size_t)round_up(mn, MR) * ldc);
            gemm_nt(A.data(), mn, PB, C.data(), ldc, gs);  // new x all
            for (int i = 0; i < mn; ++i) {
                const float* row = C.data() + (size_t)i * ldc;
                for (int j = i + 1; j < m; ++j) {  // new-new (upper half) and new-old
                    ++pairs;
                    updates += pool.insert(mem[i], mem[j], row[j]);
                    updates += pool.insert(mem[j], mem[i], row[j]);
                }
            }
        }
    }
    NNDStats st;
    st.updates = updates;
    st.pairs = pairs;
    st.exact = pairs;
    return st;
}

// Least-squares fit  sim ~ a + b * cos(pi * h / D)  on (Hamming, exact) pairs already in the pool.
inline void calibrate(const Pool& pool, const Sketches& rank, double& a, double& b, double& sigma) {
    const int64_t n = pool.n;
    const int K = pool.K, Wr = rank.words_all();
    const double D = rank.bits_all();
    const int64_t step = std::max<int64_t>(1, n / 4000);
    double sf = 0, ss = 0, sff = 0, sfs = 0, sss = 0;
    int64_t c = 0;
    for (int64_t i = 0; i < n; i += step)
        for (int j = 0; j < K; ++j) {
            const id_t q = pool.ids[i * K + j];
            if (q < 0) continue;
            const double f = std::cos(3.141592653589793 * hamming(rank.code(i), rank.code(q), Wr) / D);
            const double s = pool.sims[i * K + j];
            sf += f; ss += s; sff += f * f; sfs += f * s; sss += s * s;
            ++c;
        }
    if (c < 10) { a = 0; b = 1; sigma = 1; return; }
    const double mf = sf / c, ms = ss / c, vf = sff / c - mf * mf, cfs = sfs / c - mf * ms;
    b = vf > 1e-12 ? cfs / vf : 0.0;
    a = ms - b * mf;
    const double resid = sss / c - 2 * a * ms - 2 * b * (sfs / c) + a * a + 2 * a * b * mf + b * b * (sff / c);
    sigma = std::sqrt(std::max(0.0, resid));
}

// RIAYN: Hamming-gated local joins.
inline NNDStats nnd_iteration_gate(const Data& X, Pool& pool, const NNDParams& p, const Sketches& rank,
                                   uint64_t seed) {
    const int n = (int)pool.n, Wr = rank.words_all(), D = rank.bits_all();
    NNDStats st;
    calibrate(pool, rank, st.calib_a, st.calib_b, st.calib_sigma);
    // predicted similarity (+ margin) for every Hamming distance
    std::vector<float> pred(D + 1);
    for (int h = 0; h <= D; ++h)
        pred[h] = (float)(st.calib_a + st.calib_b * std::cos(3.141592653589793 * h / D) + p.gate_z * st.calib_sigma);
    Samples S = sample_neighbourhoods(pool, p, seed);
    int64_t updates = 0, pairs = 0, exact = 0;
#pragma omp parallel reduction(+ : updates, pairs, exact)
    {
        std::vector<id_t> mem;
        std::vector<uint64_t> A;
        std::vector<int32_t> H;
#pragma omp for schedule(dynamic, 64)
        for (int u = 0; u < n; ++u) {
            int mn = 0;
            S.members(u, mem, mn);
            const int m = (int)mem.size();
            if (mn == 0 || m < 2) continue;
            A.resize((size_t)m * Wr);
            pack_codes(rank, mem.data(), m, 0, Wr, A.data());
            H.resize((size_t)mn * m);
            hamming_block(A.data(), mn, A.data(), m, Wr, H.data(), m);  // new x all
            for (int i = 0; i < mn; ++i) {
                const id_t pi = mem[i];
                const int32_t* h = H.data() + (size_t)i * m;
                for (int j = i + 1; j < m; ++j) {
                    const id_t qj = mem[j];
                    ++pairs;
                    const float thr = std::min(pool.minv[pi].load(std::memory_order_relaxed),
                                               pool.minv[qj].load(std::memory_order_relaxed));
                    if (pred[h[j]] <= thr) continue;
                    const float sv = X.dot(pi, qj);
                    ++exact;
                    updates += pool.insert(pi, qj, sv);
                    updates += pool.insert(qj, pi, sv);
                }
            }
        }
    }
    st.updates = updates;
    st.pairs = pairs;
    st.exact = exact;
    st.hamming = pairs;
    return st;
}

// ---------------------------------------------------------------------------- chunked iteration
// RIAYN: one iteration split into random chunks of points. Each point u gets a uniform key
// frac(u) in [0, 1) from the iteration seed; a chunk [lo, hi) runs the local joins of the points
// whose key falls in it. Between chunks the caller can check a Monte Carlo recall estimate and stop
// as soon as the target is reached, so the last iteration is paid only in the fraction needed.
// Samples (and the gate calibration) are fixed when the session begins.
struct NNDSession {
    Samples S;
    std::vector<float> pred;   // empty: no gate (exact product for every pair)
    uint64_t seed = 0;
    NNDStats st;
    // weighted order (Efraimidis-Spirakis): key_u = U_u^(1 / w_u), w_u = new candidates of u,
    // processed by decreasing key; qs = sorted keys of 100k random points, for chunk thresholds
    std::vector<float> wkey, qs;
    std::vector<float> pred0;  // calibrated mean prediction a + b cos(pi h / D), no margin
    float sigma = 0.f;
    uint64_t join_calls = 0;
    float half_sd = -1.f;   // sd of (full - 2 x first-half) int8 dot on pool pairs, measured lazily
    float thr(double f) const {   // key value with a fraction f of the points above it
        if (f <= 0) return std::numeric_limits<float>::infinity();
        if (f >= 1) return -std::numeric_limits<float>::infinity();
        const size_t i = std::min(qs.size() - 1, (size_t)((1.0 - f) * qs.size()));
        return qs[i];
    }
};

inline double point_key(uint64_t seed, int u) {
    return (double)(mix_seed(seed, 0x51ED + (uint64_t)u) >> 11) * (1.0 / 9007199254740992.0);
}

inline void nnd_session_begin(NNDSession& ss, Pool& pool, const NNDParams& p, const Sketches* rank, uint64_t seed) {
    ss.seed = seed;
    ss.st = NNDStats{};
    ss.pred.clear();
    if (rank) {
        const int D = rank->bits_all();
        calibrate(pool, *rank, ss.st.calib_a, ss.st.calib_b, ss.st.calib_sigma);
        ss.pred.resize(D + 1);
        ss.pred0.resize(D + 1);
        ss.sigma = (float)std::max(ss.st.calib_sigma, 1e-6);
        for (int h = 0; h <= D; ++h) {
            ss.pred0[h] = (float)(ss.st.calib_a + ss.st.calib_b * std::cos(3.141592653589793 * h / D));
            ss.pred[h] = ss.pred0[h] + (float)(p.gate_z * ss.st.calib_sigma);
        }
    }
    ss.S = sample_neighbourhoods(pool, p, seed);
    ss.wkey.clear();
    ss.qs.clear();
}

inline void nnd_session_weight(NNDSession& ss) {
    const int n = (int)ss.S.nfn.size();
    ss.wkey.resize(n);
#pragma omp parallel for schedule(static)
    for (int u = 0; u < n; ++u) {
        const int w = ss.S.nfn[u] + std::min(ss.S.cnew[u], ss.S.r);
        const double U = point_key(ss.seed, u) + 1e-12;
        ss.wkey[u] = w > 0 ? (float)std::pow(U, 1.0 / w) : 0.0f;
    }
    Rng g(mix_seed(ss.seed, 0xA11CE));
    const int ns = std::min(n, 100000);
    ss.qs.resize(ns);
    for (int t = 0; t < ns; ++t) ss.qs[t] = ss.wkey[g.below((uint32_t)n)];
    std::sort(ss.qs.begin(), ss.qs.end());
}

// Gate modes for a join call (RIAYN):
//   z finite      deterministic margin z for this call (overrides gate_z): exact iff pred0 + z sigma > thr
//   mode 1        Bernoulli gate: exact with probability min(1, kappa * Phi((pred0 - thr) / sigma)),
//                 floored at pmin; Phi(u) = P(the pair improves a pool) under the calibrated model.
//                 Deterministic z thresholds that same probability at Phi(-z).
struct GateCall {
    double z = std::numeric_limits<double>::quiet_NaN();
    int mode = 0;
    float kappa = 1.f, pmin = 0.f;
    // Early abandon on random coordinates: after the rotation any half of the coordinates is a
    // random sample of them, so 2 x (first-half dot) estimates the full dot with sd half_sd
    // (measured on pool pairs). Skip the second half when 2 h + ea_z * half_sd <= threshold.
    float ea_z = 0.f;
};

inline float measure_half_sd(const Data& X, const Pool& pool) {
    const int64_t n = pool.n, step = std::max<int64_t>(1, n / 3000);
    const int K = pool.K, d2 = X.d / 2;
    double s = 0, s2 = 0;
    int64_t c = 0;
    for (int64_t i = 0; i < n; i += step)
        for (int j = 0; j < K; j += 4) {
            const id_t q = pool.ids[i * K + j];
            if (q < 0) continue;
            const double h = X.dot_i8_range(i, q, 0, d2), f = h + X.dot_i8_range(i, q, d2, X.d);
            const double e = f - 2 * h;
            s += e; s2 += e * e; ++c;
        }
    return c > 10 ? (float)std::sqrt(std::max(0.0, s2 / c - (s / c) * (s / c))) : 1e9f;
}

inline NNDStats nnd_session_join(NNDSession& ss, const Data& X, Pool& pool, const Sketches* rank, double lo, double hi,
                                 const GateCall& gc = GateCall{}) {
    const int n = (int)pool.n;
    const bool gate = rank && !ss.pred.empty();
    std::vector<float> predz;
    const float* pred = ss.pred.data();
    if (gate && std::isfinite(gc.z)) {
        predz.resize(ss.pred0.size());
        for (size_t h = 0; h < predz.size(); ++h) predz[h] = ss.pred0[h] + (float)gc.z * ss.sigma;
        pred = predz.data();
    }
    // Phi table on u in [-8, 8], step 1/64
    static const std::vector<float> PHI = [] {
        std::vector<float> t(1025);
        for (int i = 0; i <= 1024; ++i) t[i] = (float)(0.5 * std::erfc(-((i - 512) / 64.0) / std::sqrt(2.0)));
        return t;
    }();
    const bool bern = gate && gc.mode == 1;
    const bool ea = gc.ea_z > 0 && X.dtype == I8 && X.d % 64 == 0;
    if (ea && ss.half_sd < 0) ss.half_sd = measure_half_sd(X, pool);
    const float ea_margin = ea ? gc.ea_z * ss.half_sd : 0.f;
    const int d2 = X.d / 2;
    int64_t partial = 0;
    const float inv_sigma = gate ? 1.f / ss.sigma : 0.f;
    const uint64_t call_seed = mix_seed(ss.seed, 0xBE55 + ss.join_calls++);
    const int Wr = gate ? rank->words_all() : 0;
    const bool weighted = !ss.wkey.empty();
    const float t_lo = weighted ? ss.thr(lo) : 0.f, t_hi = weighted ? ss.thr(hi) : 0.f;
    int64_t updates = 0, pairs = 0, exact = 0;
#pragma omp parallel reduction(+ : updates, pairs, exact, partial)
    {
        std::vector<id_t> mem;
        std::vector<uint64_t> A;
        std::vector<int32_t> H;
#pragma omp for schedule(dynamic, 64)
        for (int u = 0; u < n; ++u) {
            if (weighted) {   // chunk [lo, hi) = keys in (thr(hi), thr(lo)]
                const float key = ss.wkey[u];
                if (!(key <= t_lo && key > t_hi)) continue;
            } else {
                const double key = point_key(ss.seed, u);
                if (key < lo || key >= hi) continue;
            }
            int mn = 0;
            ss.S.members(u, mem, mn);
            const int m = (int)mem.size();
            if (mn == 0 || m < 2) continue;
            if (gate) {
                A.resize((size_t)m * Wr);
                pack_codes(*rank, mem.data(), m, 0, Wr, A.data());
                H.resize((size_t)mn * m);
                hamming_block(A.data(), mn, A.data(), m, Wr, H.data(), m);
            }
            for (int i = 0; i < mn; ++i) {
                const id_t pi = mem[i];
                for (int j = i + 1; j < m; ++j) {
                    const id_t qj = mem[j];
                    ++pairs;
                    if (gate) {
                        const float thr = std::min(pool.minv[pi].load(std::memory_order_relaxed),
                                                   pool.minv[qj].load(std::memory_order_relaxed));
                        const int hh = H[(size_t)i * m + j];
                        if (bern) {
                            const float u = (ss.pred0[hh] - thr) * inv_sigma;
                            const int ti = (int)std::lround(std::clamp(u, -8.f, 8.f) * 64.f) + 512;
                            const float pr = std::max(gc.pmin, std::min(1.f, gc.kappa * PHI[ti]));
                            if (pr < 1.f) {
                                const uint64_t a = (uint64_t)std::min(pi, qj), b = (uint64_t)std::max(pi, qj);
                                const float r = (float)(mix_seed(call_seed, (a << 32) | b) >> 40) * (1.f / 16777216.f);
                                if (r >= pr) continue;
                            }
                        } else if (pred[hh] <= thr) {
                            continue;
                        }
                    }
                    float sv;
                    if (ea) {
                        const float thr2 = std::min(pool.minv[pi].load(std::memory_order_relaxed),
                                                    pool.minv[qj].load(std::memory_order_relaxed));
                        const int32_t h1 = X.dot_i8_range(pi, qj, 0, d2);
                        if (2.f * (float)h1 + ea_margin <= thr2) { ++partial; continue; }
                        sv = (float)(h1 + X.dot_i8_range(pi, qj, d2, X.d));
                    } else {
                        sv = X.dot(pi, qj);
                    }
                    ++exact;
                    updates += pool.insert(pi, qj, sv);
                    updates += pool.insert(qj, pi, sv);
                }
            }
        }
    }
    NNDStats st = ss.st;
    st.partial = partial;
    st.updates = updates;
    st.pairs = pairs;
    st.exact = exact;
    st.hamming = gate ? pairs : 0;
    return st;
}

// sim ~ a + b * est, est = asymmetric fast-scan estimate, fitted on pool pairs.
inline void calibrate_asym(const Data& X, const Pool& pool, const Sketches& S, double& a, double& b, double& sigma) {
    const int64_t n = pool.n;
    const int K = pool.K, G = fs_groups(S);
    const int64_t step = std::max<int64_t>(1, n / 4000);
    double sf = 0, ss = 0, sff = 0, sfs = 0, sss = 0;
    int64_t c = 0;
    FSQuery Q;
    std::vector<float> xr(X.d);
    for (int64_t i = 0; i < n; i += step) {
        Q.from_row(X, i, xr, G);
        for (int j = 0; j < K; ++j) {
            const id_t q = pool.ids[i * K + j];
            if (q < 0) continue;
            const double f = (double)Q.raw(S.code(q)) * Q.scale * S.fnorm[q];
            const double sv = pool.sims[i * K + j];
            sf += f; ss += sv; sff += f * f; sfs += f * sv; sss += sv * sv;
            ++c;
        }
    }
    if (c < 10) { a = 0; b = 1; sigma = 1e30; return; }
    const double mf = sf / c, ms = ss / c, vf = sff / c - mf * mf, cfs = sfs / c - mf * ms;
    b = vf > 1e-12 ? cfs / vf : 0.0;
    a = ms - b * mf;
    const double resid = sss / c - 2 * a * ms - 2 * b * (sfs / c) + a * a + 2 * a * b * mf + b * b * (sff / c);
    sigma = std::sqrt(std::max(0.0, resid));
}

// RIAYN: NN-descent with fast-scan-gated local joins (exact new member vs 1-bit codes of all members).
inline NNDStats nnd_iteration_fastscan(const Data& X, Pool& pool, const NNDParams& p, const Sketches& S,
                                       uint64_t seed) {
    const int n = (int)pool.n, G = fs_groups(S);
    NNDStats st;
    calibrate_asym(X, pool, S, st.calib_a, st.calib_b, st.calib_sigma);
    const float A = (float)(st.calib_a + p.gate_z * st.calib_sigma), Bc = (float)st.calib_b;
    Samples Sm = sample_neighbourhoods(pool, p, seed);
    int64_t updates = 0, pairs = 0, exact = 0;
#pragma omp parallel reduction(+ : updates, pairs, exact)
    {
        std::vector<id_t> mem;
        std::vector<uint8_t> B;
        std::vector<int32_t> acc;
        std::vector<float> xr(X.d), f;
        FSQuery Q;
#pragma omp for schedule(dynamic, 64)
        for (int u = 0; u < n; ++u) {
            int mn = 0;
            Sm.members(u, mem, mn);
            const int m = (int)mem.size();
            if (mn == 0 || m < 2) continue;
            const int nb = fs_pack(S, 0, mem.data(), m, B);
            acc.resize((size_t)nb * 32);
            f.resize(m);
            for (int j = 0; j < m; ++j) f[j] = S.fnorm[mem[j]];
            for (int i = 0; i < mn; ++i) {
                const id_t pi = mem[i];
                Q.from_row(X, pi, xr, G);
                fs_scan(Q, B.data(), nb, acc.data());
                const float qs = Q.scale * Bc;
                for (int j = i + 1; j < m; ++j) {
                    const id_t qj = mem[j];
                    ++pairs;
                    const float thr = std::min(pool.minv[pi].load(std::memory_order_relaxed),
                                               pool.minv[qj].load(std::memory_order_relaxed));
                    if (A + qs * (float)acc[j] * f[j] <= thr) continue;
                    const float sv = X.dot(pi, qj);
                    ++exact;
                    updates += pool.insert(pi, qj, sv);
                    updates += pool.insert(qj, pi, sv);
                }
            }
        }
    }
    st.updates = updates;
    st.pairs = pairs;
    st.exact = exact;
    st.hamming = pairs;
    return st;
}

}  // namespace riayn
