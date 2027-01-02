// Overlapping partitions by randomized ball carving (RBC), and kNN inside leaves.
//
// A node with m > leaf_size points picks nl random leaders and assigns every
// point to its `fanout` most similar leaders (one dense "product": points x
// leaders). Each leader's bucket becomes a child node. fanout > 1 replicates
// points into several buckets: the PiPNN way to keep neighbours together.
//
// The similarity space is a template parameter:
//   FloatSpace   exact dot products, AVX2/FMA GEMM          (PiPNN-style baseline)
//   BinarySpace  minus the Hamming distance between 1-bit sketches,
//                XOR/popcount "GEMM" over 16x fewer bytes   (RIAYN)
// With BinarySpace each replica partitions with its own *stochastic* sketch, so
// the variety between replicas comes from the quantization noise: points near
// a boundary fall together in some quantizations and apart in others.
//
// assign_temperature tau > 0 additionally samples the fanout leaders from
// softmax(sim / tau) (Gumbel-top-k) instead of taking them greedily.
//
// Leaves:
//   leaf_knn         exact Gram matrix (one symmetric GEMM), k_leaf best per row
//   leaf_knn_rerank  Hamming Gram matrix on 1-bit codes, then exact dot
//                    products only for the c_leaf Hamming-closest per row
#pragma once

#include "common.hpp"
#include "gemm.hpp"
#include "pool.hpp"
#include "fastscan.hpp"
#include "sketch.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <numeric>

namespace riayn {

// Optional counters of one partition (experiments only; nullptr = off). One row per depth.
struct PartitionTrace {
    enum Col { NODES, NODE_POINTS, BUCKETS, SMALL_BUCKETS, SMALL_POINTS, DUPLICATES, NODES_MERGING, NO_TARGET,
               LEAVES, LEAF_POINTS, COLS };
    static constexpr int DEPTHS = 66;
    int64_t v[DEPTHS][COLS] = {};
};

struct ForestParams {
    int leaf_size = 512;
    int min_leaf = 32;
    float leader_frac = 0.02f;
    int max_leaders = 1000;
    int fanout[8] = {2, 1, 1, 1, 1, 1, 1, 1};  // per depth; the last value repeats
    int n_fanout = 1;
    float assign_temperature = 0.0f;
    int k_leaf = 32;
    // RescoreSpace: Hamming shortlist of `shortlist` leaders, exact (int8) rescore of those.
    int shortlist = 0;
    int sub_words = 0;   // > 0: shortlist on a random subset of that many 64-bit words, new per node
    // Replication among the top `fanout` leaders of a point:
    //   0 fixed      all of them (PiPNN)
    //   1 margin     leader r kept while best - s_r <= rep_tau * |best| (winner's rule)
    //   2 thompson   best + the winners of rep_draws Gumbel-perturbed argmaxes,
    //                s_r + rep_tau * |best| * Gumbel: copies where the assignment is uncertain,
    //                different random copies in every replica (RIAYN)
    int rep_mode = 0;
    float rep_tau = 0.1f;
    int rep_draws = 4;
    // Random vantage-point tree (partition: vp): random pivot, split at the median Hamming distance
    // to it (random tie-breaks), recurse until <= leaf_size. vp_overlap o: ranks in
    // [(0.5 - o) m, (0.5 + o) m) go to both children.
    float vp_overlap = 0.0f;
    // Hard-core (Poisson-disk) leader sampling: draw 2 nl random candidates, visit them in random
    // order, keep one only if its similarity to every kept leader is below the (1 - hardcore)
    // quantile of all candidate pair similarities. 0 = plain uniform leaders.
    float hardcore = 0.0f;
    // Leader sampling distribution (RIAYN; candidates are 4 nl uniform random points of the node):
    //   0 uniform
    //   1 inverse density: candidate weight = (local density)^(-leader_alpha), density = mean Hamming
    //     similarity of the candidate to its 5 nearest other candidates (alpha 0 = uniform, 1 = flatten)
    //   2 D^2 (k-means++ seeding on the sketch): next leader drawn with prob ~ dist-to-kept^leader_alpha
    //   3 size-balanced: half the leaders uniform; probe points are assigned to them; the other half is
    //     drawn by choosing a bucket with prob ~ size^leader_alpha and a uniform point inside it
    //     (alpha 1 = uniform again, alpha 2 = extra leaders where the data piles up)
    int leader_dist = 0;
    float leader_alpha = 1.0f;
    // Two-stage random routing (shortlist partition only): when nl >= 4 route_top, route_top random
    // super-leaders; every leader is listed under its 2 nearest supers; a point is compared only with
    // the leaders listed under its route_probe nearest supers (Hamming), then shortlist + rescore.
    int route_top = 0;
    int route_probe = 3;
    // What happens to the buckets with fewer than min_leaf points. Targets are always the buckets that had at
    // least min_leaf points before merging:
    //   0 nearest         the whole bucket goes to the target with the most similar leader
    //   1 inverse         every point of every small bucket goes, independently, to a random target with
    //                     probability ~ 1 / size (sizes before merging): Guimera Roig & Sanchez Gala, SISAP 2026, 3.1
    //   2 inverse_bucket  the whole bucket goes to one random target, probability ~ 1 / current size
    int merge_rule = 0;
    PartitionTrace* trace = nullptr;
};

using Leaf = std::vector<id_t>;

inline int fanout_at(const ForestParams& p, int depth) {
    if (p.n_fanout <= 0) return 1;
    return p.fanout[std::min(depth, p.n_fanout - 1)];
}

// Indices of the f largest values of row[0..m) (+ optional Gumbel noise), unordered.
inline void top_f(const float* row, int m, int f, float tau, Rng& rng, std::vector<float>& tmp,
                  std::vector<int>& idx, int* out) {
    tmp.resize(m);
    idx.resize(m);
    for (int j = 0; j < m; ++j) {
        float v = row[j];
        if (tau > 0) v += -tau * (float)std::log(-std::log(rng.uniform() + 1e-300) + 1e-300);
        tmp[j] = v;
        idx[j] = j;
    }
    if (f < m)
        std::nth_element(idx.begin(), idx.begin() + f, idx.end(),
                         [&](int a, int b) { return tmp[a] > tmp[b]; });
    for (int t = 0; t < f; ++t) out[t] = idx[t];
}

// ---------------------------------------------------------------------------- spaces

struct FloatSpace {
    const Data& X;
    struct Leaders {
        std::vector<float> L;
        PackedB B;
        int nl = 0;
    };
    struct Scratch {
        GemmScratch gs;
        std::vector<float> A, C;
    };
    void make_leaders(const id_t* ids, int nl, Leaders& Ld) const {
        Ld.nl = nl;
        Ld.L.resize((size_t)nl * X.d);
        X.pack(ids, nl, Ld.L.data());
        Ld.B.pack(Ld.L.data(), nl, X.d);
    }
    // sims of bn points vs all leaders; returns row-major (bn x ldc) buffer
    const float* batch(const id_t* ids, int bn, const Leaders& Ld, Scratch& s, int& ldc) const {
        ldc = round_up(Ld.nl, NR);
        s.A.resize((size_t)bn * X.d);
        s.C.resize((size_t)round_up(bn, MR) * ldc);
        X.pack(ids, bn, s.A.data());
        gemm_nt(s.A.data(), bn, Ld.B, s.C.data(), ldc, s.gs);
        return s.C.data();
    }
    float leader_sim(const Leaders& Ld, int a, int b) const {
        const float *x = Ld.L.data() + (size_t)a * X.d, *y = Ld.L.data() + (size_t)b * X.d;
        float s = 0;
        for (int k = 0; k < X.d; ++k) s += x[k] * y[k];
        return s;
    }
};

struct BinarySpace {
    const Sketches& S;
    int r;  // which sketch (replica) to partition with
    struct Leaders {
        std::vector<uint64_t> L;
        int nl = 0;
    };
    struct Scratch {
        std::vector<uint64_t> A;
        std::vector<int32_t> H;
        std::vector<float> C;
    };
    void make_leaders(const id_t* ids, int nl, Leaders& Ld) const {
        Ld.nl = nl;
        Ld.L.resize((size_t)nl * S.W);
        pack_codes(S, ids, nl, r, S.W, Ld.L.data());
    }
    const float* batch(const id_t* ids, int bn, const Leaders& Ld, Scratch& s, int& ldc) const {
        ldc = Ld.nl;
        s.A.resize((size_t)bn * S.W);
        s.H.resize((size_t)bn * ldc);
        s.C.resize((size_t)bn * ldc);
        pack_codes(S, ids, bn, r, S.W, s.A.data());
        hamming_block(s.A.data(), bn, Ld.L.data(), Ld.nl, S.W, s.H.data(), ldc);
        for (size_t t = 0; t < (size_t)bn * ldc; ++t) s.C[t] = -(float)s.H[t];
        return s.C.data();
    }
    float leader_sim(const Leaders& Ld, int a, int b) const {
        return -(float)hamming(Ld.L.data() + (size_t)a * S.W, Ld.L.data() + (size_t)b * S.W, S.W);
    }
};

// Points exact (float/int8 rows), leaders 1-bit (sketch r): asymmetric fast-scan estimate.
struct AsymSpace {
    const Data& X;
    const Sketches& S;
    int r;
    struct Leaders {
        std::vector<uint8_t> B;      // fast-scan blocks
        std::vector<float> f;        // per-leader norm factor
        std::vector<uint64_t> codes; // for leader_sim
        int nl = 0, nb = 0;
    };
    struct Scratch {
        std::vector<float> row, C;
        std::vector<int32_t> acc;
        FSQuery Q;
    };
    void make_leaders(const id_t* ids, int nl, Leaders& Ld) const {
        Ld.nl = nl;
        Ld.nb = fs_pack(S, r, ids, nl, Ld.B);
        Ld.f.resize(nl);
        for (int t = 0; t < nl; ++t) Ld.f[t] = S.fnorm[ids[t]];
        Ld.codes.resize((size_t)nl * S.W);
        pack_codes(S, ids, nl, r, S.W, Ld.codes.data());
    }
    const float* batch(const id_t* ids, int bn, const Leaders& Ld, Scratch& s, int& ldc) const {
        ldc = Ld.nl;
        s.row.resize(X.d);
        s.acc.resize((size_t)Ld.nb * 32);
        s.C.resize((size_t)bn * ldc);
        for (int i = 0; i < bn; ++i) {
            s.Q.from_row(X, ids[i], s.row, fs_groups(S));
            fs_scan(s.Q, Ld.B.data(), Ld.nb, s.acc.data());
            float* c = s.C.data() + (size_t)i * ldc;
            for (int t = 0; t < Ld.nl; ++t) c[t] = (float)s.acc[t] * Ld.f[t];
        }
        return s.C.data();
    }
    float leader_sim(const Leaders& Ld, int a, int b) const {
        return -(float)hamming(Ld.codes.data() + (size_t)a * S.W, Ld.codes.data() + (size_t)b * S.W, S.W);
    }
};

// Hamming shortlist + exact rescore: Hamming to every leader (optionally on a random subset of
// the code's words, drawn anew for every node, i.e. a random 1-bit sub-sketch), exact dot
// products only for the `shortlist` closest leaders; the other leaders get -FLT_MAX.
struct RescoreSpace {
    const Data& X;
    const Sketches& S;
    int r;
    int shortlist;
    int sub_words;
    int route_top = 0, route_probe = 3;
    struct Leaders {
        std::vector<uint64_t> L;
        std::vector<id_t> ids;
        std::vector<int> words;
        int nl = 0, nw = 0;
        // routing: sup = super-leader indices (into the leader list), CSR lists of leaders per super
        std::vector<int> sup, off, lst;
    };
    struct Scratch {
        std::vector<uint64_t> A;
        std::vector<int32_t> H;
        std::vector<float> C;
        std::vector<uint32_t> key;
        std::vector<int32_t> hs;
        std::vector<int> cand;
        std::vector<uint8_t> mark;
    };
    void make_routes(Leaders& Ld) const {
        Ld.sup.clear();
        if (route_top <= 0 || Ld.nl < 4 * route_top) return;
        const int T = route_top, nl = Ld.nl, w = Ld.nw;
        Rng g(mix_seed((uint64_t)Ld.ids[0] * 7919ull + nl, 91 + r));
        std::vector<int> perm(nl);
        std::iota(perm.begin(), perm.end(), 0);
        for (int t = 0; t < T; ++t) std::swap(perm[t], perm[t + g.below((uint32_t)(nl - t))]);
        Ld.sup.assign(perm.begin(), perm.begin() + T);
        std::vector<std::vector<int>> L(T);
        for (int l = 0; l < nl; ++l) {
            int b0 = -1, b1 = -1, h0 = INT32_MAX, h1 = INT32_MAX;
            for (int t = 0; t < T; ++t) {
                const int h = hamming(Ld.L.data() + (size_t)l * w, Ld.L.data() + (size_t)Ld.sup[t] * w, w);
                if (h < h0) { h1 = h0; b1 = b0; h0 = h; b0 = t; }
                else if (h < h1) { h1 = h; b1 = t; }
            }
            L[b0].push_back(l);
            if (b1 >= 0) L[b1].push_back(l);
        }
        Ld.off.assign(T + 1, 0);
        for (int t = 0; t < T; ++t) Ld.off[t + 1] = Ld.off[t] + (int)L[t].size();
        Ld.lst.clear();
        for (auto& v : L) Ld.lst.insert(Ld.lst.end(), v.begin(), v.end());
    }
    void gather(const id_t* ids, int m, const Leaders& Ld, uint64_t* out) const {
        for (int t = 0; t < m; ++t) {
            const uint64_t* c = S.code(ids[t], r);
            for (int k = 0; k < Ld.nw; ++k) out[(size_t)t * Ld.nw + k] = c[Ld.words[k]];
        }
    }
    void make_leaders(const id_t* ids, int nl, Leaders& Ld) const {
        Ld.nl = nl;
        Ld.ids.assign(ids, ids + nl);
        Ld.words.resize(S.W);
        std::iota(Ld.words.begin(), Ld.words.end(), 0);
        if (sub_words > 0 && sub_words < S.W) {
            Rng g(mix_seed((uint64_t)ids[0] * 1000003ull + nl, 17 + r));
            for (int t = 0; t < sub_words; ++t) std::swap(Ld.words[t], Ld.words[t + g.below((uint32_t)(S.W - t))]);
            Ld.words.resize(sub_words);
            std::sort(Ld.words.begin(), Ld.words.end());
        }
        Ld.nw = (int)Ld.words.size();
        Ld.L.resize((size_t)nl * Ld.nw);
        gather(ids, nl, Ld, Ld.L.data());
        make_routes(Ld);
    }
    const float* batch(const id_t* ids, int bn, const Leaders& Ld, Scratch& s, int& ldc) const {
        ldc = Ld.nl;
        s.A.resize((size_t)bn * Ld.nw);
        s.C.assign((size_t)bn * ldc, -std::numeric_limits<float>::max());
        gather(ids, bn, Ld, s.A.data());
        if (!Ld.sup.empty()) {   // two-stage random routing
            const int T = (int)Ld.sup.size(), w = Ld.nw, pr = std::min(route_probe, T);
            s.hs.resize(T);
            s.mark.assign(Ld.nl, 0);
            std::vector<uint32_t> sk(T);
            for (int i = 0; i < bn; ++i) {
                const uint64_t* a = s.A.data() + (size_t)i * w;
                for (int t = 0; t < T; ++t)
                    sk[t] = ((uint32_t)hamming(a, Ld.L.data() + (size_t)Ld.sup[t] * w, w) << 16) | (uint32_t)t;
                std::partial_sort(sk.begin(), sk.begin() + pr, sk.end());
                s.cand.clear();
                for (int q = 0; q < pr; ++q) {
                    const int t = (int)(sk[q] & 0xFFFF);
                    for (int o = Ld.off[t]; o < Ld.off[t + 1]; ++o) {
                        const int l = Ld.lst[o];
                        if (!s.mark[l]) { s.mark[l] = 1; s.cand.push_back(l); }
                    }
                }
                s.key.resize(s.cand.size());
                for (size_t c = 0; c < s.cand.size(); ++c) {
                    const int l = s.cand[c];
                    s.mark[l] = 0;
                    s.key[c] = ((uint32_t)hamming(a, Ld.L.data() + (size_t)l * w, w) << 16) | (uint32_t)l;
                }
                const int sl = std::min((int)s.key.size(), std::max(1, shortlist));
                if (sl < (int)s.key.size()) std::nth_element(s.key.begin(), s.key.begin() + sl, s.key.end());
                float* c = s.C.data() + (size_t)i * ldc;
                for (int t = 0; t < sl; ++t) {
                    const int l = (int)(s.key[t] & 0xFFFF);
                    c[l] = X.dot(ids[i], Ld.ids[l]);
                }
            }
            return s.C.data();
        }
        s.H.resize((size_t)bn * ldc);
        hamming_block(s.A.data(), bn, Ld.L.data(), Ld.nl, Ld.nw, s.H.data(), ldc);
        const int sl = std::min(Ld.nl, std::max(1, shortlist));
        s.key.resize(Ld.nl);
        for (int i = 0; i < bn; ++i) {
            const int32_t* h = s.H.data() + (size_t)i * ldc;
            for (int l = 0; l < Ld.nl; ++l) s.key[l] = ((uint32_t)h[l] << 16) | (uint32_t)l;
            if (sl < Ld.nl) std::nth_element(s.key.begin(), s.key.begin() + sl, s.key.end());
            float* c = s.C.data() + (size_t)i * ldc;
            for (int t = 0; t < sl; ++t) {
                const int l = (int)(s.key[t] & 0xFFFF);
                c[l] = X.dot(ids[i], Ld.ids[l]);
            }
        }
        return s.C.data();
    }
    float leader_sim(const Leaders& Ld, int a, int b) const {
        return -(float)hamming(Ld.L.data() + (size_t)a * Ld.nw, Ld.L.data() + (size_t)b * Ld.nw, Ld.nw);
    }
};

// RIAYN: non-uniform random leader distributions (see ForestParams::leader_dist).
// pos is a random permutation of the node positions (first nl already shuffled).
template <class Space>
void choose_leaders_dist(const Space& sp, const Leaf& node, std::vector<int>& pos, int nl, const ForestParams& p,
                         Rng& rng, std::vector<id_t>& leaders) {
    const int m = (int)node.size();
    const int c = std::min(m, 4 * nl);
    for (int t = nl; t < c; ++t) std::swap(pos[t], pos[t + rng.below((uint32_t)(m - t))]);
    std::vector<id_t> cand(c);
    for (int t = 0; t < c; ++t) cand[t] = node[pos[t]];
    typename Space::Leaders Lc;
    sp.make_leaders(cand.data(), c, Lc);
    const double a = p.leader_alpha;
    auto weighted_pick = [&](const std::vector<double>& w, std::vector<char>& used) {
        // Efraimidis-Spirakis: top nl keys U^(1/w) without replacement
        std::vector<std::pair<double, int>> key;
        key.reserve(w.size());
        for (int t = 0; t < (int)w.size(); ++t)
            if (!used[t]) key.push_back({std::log(rng.uniform() + 1e-300) / std::max(w[t], 1e-300), t});
        return key;
    };
    if (p.leader_dist == 1) {  // inverse density
        std::vector<double> w(c);
        std::vector<float> row(c);
        for (int i = 0; i < c; ++i) {
            for (int j = 0; j < c; ++j) row[j] = j == i ? -std::numeric_limits<float>::max() : sp.leader_sim(Lc, i, j);
            const int kk = std::min(5, c - 1);
            std::nth_element(row.begin(), row.begin() + kk, row.end(), std::greater<float>());
            double dens = 0;
            for (int t = 0; t < kk; ++t) dens += row[t];
            dens /= kk;                                   // = -mean Hamming distance to 5 nearest
            w[i] = std::pow(std::max(1.0, -dens), a);     // weight ~ distance^a = density^(-a)
        }
        std::vector<char> used(c, 0);
        auto key = weighted_pick(w, used);
        std::nth_element(key.begin(), key.begin() + nl, key.end(), std::greater<>());
        for (int t = 0; t < nl; ++t) leaders[t] = cand[key[t].second];
    } else if (p.leader_dist == 2) {  // D^a seeding (k-means++ for a = 2)
        std::vector<double> d(c, std::numeric_limits<double>::max());
        std::vector<char> used(c, 0);
        int cur = 0;
        for (int t = 0; t < nl; ++t) {
            used[cur] = 1;
            leaders[t] = cand[cur];
            double tot = 0;
            for (int j = 0; j < c; ++j) {
                if (used[j]) { d[j] = 0; continue; }
                d[j] = std::min(d[j], (double)-sp.leader_sim(Lc, cur, j));
                tot += std::pow(d[j], a);
            }
            if (t + 1 == nl) break;
            double u = rng.uniform() * tot;
            int nxt = -1;
            for (int j = 0; j < c; ++j) {
                if (used[j]) continue;
                nxt = j;
                u -= std::pow(d[j], a);
                if (u <= 0) break;
            }
            cur = nxt < 0 ? 0 : nxt;
        }
    } else {  // 3: size-balanced
        const int h = std::max(1, nl / 2);
        std::vector<int> owner(c, 0), size(h, 0);
        for (int j = 0; j < c; ++j) {
            float bs = -std::numeric_limits<float>::max();
            for (int l = 0; l < h; ++l) {
                const float v = j == l ? std::numeric_limits<float>::max() : sp.leader_sim(Lc, j, l);
                if (v > bs) { bs = v; owner[j] = l; }
            }
            ++size[owner[j]];
        }
        std::vector<double> w(c);
        for (int j = 0; j < c; ++j) w[j] = std::pow((double)size[owner[j]], a - 1.0);  // bucket ~ size^a
        std::vector<char> used(c, 0);
        for (int l = 0; l < h; ++l) { used[l] = 1; leaders[l] = cand[l]; }
        auto key = weighted_pick(w, used);
        const int need = nl - h;
        std::nth_element(key.begin(), key.begin() + std::min<int>(need, (int)key.size()), key.end(), std::greater<>());
        for (int t = 0; t < need; ++t) leaders[h + t] = cand[key[t].second];
    }
}

// Pick the leaders of one point among its top f scores (see ForestParams::rep_mode).
// Unused slots of out[0..f) are set to -1. Leaders with score -FLT_MAX (not shortlisted) are never used.
inline void select_leaders(const float* row, int nl, int f, const ForestParams& p, Rng& rng, std::vector<float>& tmp,
                           std::vector<int>& idx, int* out) {
    top_f(row, nl, f, p.assign_temperature, rng, tmp, idx, out);
    const float NONE = -std::numeric_limits<float>::max();
    if (p.rep_mode != 0 && f > 1) {
        std::sort(out, out + f, [&](int a, int b) { return row[a] > row[b]; });
        const float best = row[out[0]];
        const float scale = p.rep_tau * std::max(std::fabs(best), 1e-12f);
        if (p.rep_mode == 1) {
            int r = 1;
            while (r < f && best - row[out[r]] <= scale) ++r;
            for (int t = r; t < f; ++t) out[t] = -1;
        } else {
            bool keep[64] = {false};
            keep[0] = true;
            const int ff = std::min(f, 64);
            for (int dr = 0; dr < p.rep_draws; ++dr) {
                int arg = 0;
                float bv = -std::numeric_limits<float>::infinity();
                for (int t = 0; t < ff; ++t) {
                    const float v = row[out[t]] - scale * (float)std::log(-std::log(rng.uniform() + 1e-300) + 1e-300);
                    if (v > bv) { bv = v; arg = t; }
                }
                keep[arg] = true;
            }
            for (int t = 0; t < f; ++t)
                if (t >= ff || !keep[t]) out[t] = -1;
        }
    }
    for (int t = 0; t < f; ++t)
        if (out[t] >= 0 && row[out[t]] == NONE) out[t] = -1;
}

// ---------------------------------------------------------------------------- partition

// RIAYN: random vantage-point tree on the 1-bit codes. ~1 Hamming distance per point per level, so a
// tree costs a few hundred ms at 6.35M points: many cheap random trees instead of one expensive one.
// Levels are processed breadth first; big segments use all threads for their distances.
inline std::vector<Leaf> vp_partition(const Sketches& S, int replica, int64_t n, const ForestParams& p, uint64_t seed,
                                      int threads) {
    const int W = S.W;
    std::vector<Leaf> leaves, level(1), next;
    level[0].resize(n);
    std::iota(level[0].begin(), level[0].end(), 0);
    const int64_t leaf = std::max(2, p.leaf_size);
    int depth = 0;
    auto split = [&](Leaf& seg, uint64_t sseed, bool inner_parallel, Leaf& left, Leaf& right) {
        const int64_t m = (int64_t)seg.size();
        Rng g(sseed);
        const id_t piv = seg[g.below((uint32_t)m)];
        const uint64_t* pc = S.code(piv, replica);
        std::vector<uint64_t> key(m);
        auto body = [&](int64_t i) {
            const uint64_t h = (uint64_t)hamming(S.code(seg[i], replica), pc, W);
            // high bits: distance; low 40 bits: random tie-break
            key[i] = (h << 40) | (mix_seed(sseed, (uint64_t)seg[i]) & 0xFFFFFFFFFFull);
        };
        if (inner_parallel) {
#pragma omp parallel for schedule(static) num_threads(threads)
            for (int64_t i = 0; i < m; ++i) body(i);
        } else {
            for (int64_t i = 0; i < m; ++i) body(i);
        }
        std::vector<int64_t> order(m);
        std::iota(order.begin(), order.end(), 0);
        const double o = std::clamp((double)p.vp_overlap, 0.0, 0.45);
        int64_t hiL = m / 2, loR = m / 2;   // no overlap: a plain median split
        if (o > 0) {
            hiL = std::min(m - 1, (int64_t)std::ceil((0.5 + o) * m));
            loR = std::max<int64_t>(1, (int64_t)std::floor((0.5 - o) * m));
        }
        auto cmp = [&](int64_t a, int64_t b) { return key[a] < key[b]; };
        std::nth_element(order.begin(), order.begin() + hiL - 1, order.end(), cmp);
        if (loR > 0) std::nth_element(order.begin(), order.begin() + loR, order.begin() + hiL, cmp);
        left.clear();
        right.clear();
        for (int64_t t = 0; t < hiL; ++t) left.push_back(seg[order[t]]);
        for (int64_t t = loR; t < m; ++t) right.push_back(seg[order[t]]);
    };
    while (!level.empty()) {
        next.clear();
        std::vector<char> is_leaf(level.size());
        for (size_t t = 0; t < level.size(); ++t) is_leaf[t] = (int64_t)level[t].size() <= leaf || depth >= 60;
        std::vector<Leaf> L(level.size()), R(level.size());
        if ((int)level.size() < threads) {
            for (size_t t = 0; t < level.size(); ++t)
                if (!is_leaf[t]) split(level[t], mix_seed(seed, ((uint64_t)depth << 32) + t), true, L[t], R[t]);
        } else {
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
            for (int64_t t = 0; t < (int64_t)level.size(); ++t)
                if (!is_leaf[t]) split(level[t], mix_seed(seed, ((uint64_t)depth << 32) + t), false, L[t], R[t]);
        }
        for (size_t t = 0; t < level.size(); ++t) {
            if (is_leaf[t]) {
                if (level[t].size() >= 2) leaves.push_back(std::move(level[t]));
            } else {
                next.push_back(std::move(L[t]));
                next.push_back(std::move(R[t]));
            }
        }
        level.swap(next);
        ++depth;
    }
    return leaves;
}


// Split one node into child buckets. `parallel` enables OpenMP over point batches
// (used when there are few, large nodes; small nodes are split in parallel instead).
template <class Space>
void split_node(const Space& sp, const Leaf& node, int depth, const ForestParams& p, uint64_t seed,
                bool parallel, std::vector<Leaf>& children) {
    const int m = (int)node.size();
    Rng rng(seed);
    int nl = std::max(2, std::min(p.max_leaders, (int)(p.leader_frac * m)));
    nl = std::max(nl, std::min(m / 2, (m + p.leaf_size - 1) / p.leaf_size * 2));  // enough leaders to shrink
    // ... but never more than max_leaders: a big node is split over several levels instead.
    // (Without this cap the root of an n-point set got 2n/leaf_size leaders and the
    // assignment cost n^2 / 256: 200 s at n = 6.35M.)
    nl = std::min({nl, p.max_leaders, m});
    nl = std::max(nl, 2);
    std::vector<int> pos(m);
    std::iota(pos.begin(), pos.end(), 0);
    for (int t = 0; t < nl; ++t) std::swap(pos[t], pos[t + rng.below((uint32_t)(m - t))]);
    std::vector<id_t> leaders(nl);
    typename Space::Leaders Ld;
    if (p.hardcore > 0.0f && nl < m) {
        // RIAYN: random leaders that repel each other (spread over the node, fewer near-duplicates)
        const int c = std::min(m, 2 * nl);
        for (int t = nl; t < c; ++t) std::swap(pos[t], pos[t + rng.below((uint32_t)(m - t))]);
        std::vector<id_t> cand(c);
        for (int t = 0; t < c; ++t) cand[t] = node[pos[t]];
        typename Space::Leaders Lc;
        sp.make_leaders(cand.data(), c, Lc);
        std::vector<float> S((size_t)c * c);
        std::vector<float> all;
        all.reserve((size_t)c * (c - 1) / 2);
        for (int a2 = 0; a2 < c; ++a2)
            for (int b2 = a2 + 1; b2 < c; ++b2) {
                const float v = sp.leader_sim(Lc, a2, b2);
                S[(size_t)a2 * c + b2] = S[(size_t)b2 * c + a2] = v;
                all.push_back(v);
            }
        const size_t qi = std::min(all.size() - 1, (size_t)((1.0 - p.hardcore) * all.size()));
        std::nth_element(all.begin(), all.begin() + qi, all.end());
        const float thr = all[qi];
        std::vector<int> kept, rejected;
        for (int a2 = 0; a2 < c && (int)kept.size() < nl; ++a2) {
            bool ok = true;
            for (int b2 : kept)
                if (S[(size_t)a2 * c + b2] >= thr) { ok = false; break; }
            (ok ? kept : rejected).push_back(a2);
        }
        for (size_t t = 0; (int)kept.size() < nl && t < rejected.size(); ++t) kept.push_back(rejected[t]);
        for (int t = 0; t < nl; ++t) leaders[t] = cand[kept[t]];
    } else if (p.leader_dist > 0 && 2 * nl < m) {
        choose_leaders_dist(sp, node, pos, nl, p, rng, leaders);
    } else {
        for (int t = 0; t < nl; ++t) leaders[t] = node[pos[t]];
    }
    sp.make_leaders(leaders.data(), nl, Ld);

    const int f = std::min(fanout_at(p, depth), nl);
    std::vector<int> assign((size_t)m * f, -1);
    const int BATCH = 16 * MR;
    const int nbatch = (m + BATCH - 1) / BATCH;
#pragma omp parallel if (parallel)
    {
        typename Space::Scratch sc;
        std::vector<float> tmp;
        std::vector<int> idx;
#pragma omp for schedule(dynamic, 4)
        for (int b = 0; b < nbatch; ++b) {
            const int i0 = b * BATCH, bn = std::min(BATCH, m - i0);
            int ldc = 0;
            const float* C = sp.batch(node.data() + i0, bn, Ld, sc, ldc);
            Rng r2(mix_seed(seed, (uint64_t)b + 1));
            for (int i = 0; i < bn; ++i)
                select_leaders(C + (size_t)i * ldc, nl, f, p, r2, tmp, idx, assign.data() + (size_t)(i0 + i) * f);
        }
    }

    std::vector<Leaf> buckets(nl);
    for (int i = 0; i < m; ++i)
        for (int t = 0; t < f; ++t) {
            const int l = assign[(size_t)i * f + t];
            if (l >= 0) buckets[l].push_back(node[i]);
        }

    int64_t before = 0;
    if (p.trace) {
        int64_t nonempty = 0, small = 0, small_pts = 0, ok = 0;
        for (const auto& b : buckets) {
            before += (int64_t)b.size();
            nonempty += !b.empty();
            if ((int)b.size() >= p.min_leaf) ++ok;
            else if (!b.empty()) { ++small; small_pts += (int64_t)b.size(); }
        }
        auto add = [&](int c, int64_t x) {
#pragma omp atomic
            p.trace->v[depth][c] += x;
        };
        add(PartitionTrace::NODES, 1);
        add(PartitionTrace::NODE_POINTS, before);  // copies handed out by this split
        add(PartitionTrace::BUCKETS, nonempty);
        if (ok == 0) add(PartitionTrace::NO_TARGET, 1);
        else {
            add(PartitionTrace::SMALL_BUCKETS, small);
            add(PartitionTrace::SMALL_POINTS, small_pts);
            add(PartitionTrace::NODES_MERGING, small > 0);
        }
    }

    // merge buckets smaller than min_leaf (default: into the bucket of the most similar valid leader)
    std::vector<int> valid;
    for (int l = 0; l < nl; ++l)
        if ((int)buckets[l].size() >= p.min_leaf) valid.push_back(l);
    if (valid.empty()) {  // everything tiny: random halves
        Leaf a, b;
        for (int i = 0; i < m; ++i) (rng.below(2) ? a : b).push_back(node[i]);
        if (!a.empty()) children.push_back(std::move(a));
        if (!b.empty()) children.push_back(std::move(b));
        return;
    }
    std::vector<int> merged_into;
    if (p.merge_rule != 0) {  // random targets, weight 1 / size
        std::vector<int> small;
        for (int l = 0; l < nl; ++l)
            if (!buckets[l].empty() && (int)buckets[l].size() < p.min_leaf) small.push_back(l);
        std::vector<double> cum(valid.size());
        auto weigh = [&] {
            double tot = 0;
            for (size_t j = 0; j < valid.size(); ++j) cum[j] = tot += 1.0 / (double)buckets[valid[j]].size();
        };
        auto draw = [&] {
            const size_t j = std::upper_bound(cum.begin(), cum.end(), rng.uniform() * cum.back()) - cum.begin();
            return valid[std::min(j, valid.size() - 1)];
        };
        if (!small.empty()) weigh();
        for (int l : small) {
            if (p.merge_rule == 1) {
                for (id_t q : buckets[l]) {
                    const int t = draw();
                    buckets[t].push_back(q);
                    merged_into.push_back(t);
                }
            } else {
                const int t = draw();
                buckets[t].insert(buckets[t].end(), buckets[l].begin(), buckets[l].end());
                merged_into.push_back(t);
                weigh();
            }
            buckets[l].clear();
        }
        std::sort(merged_into.begin(), merged_into.end());
        merged_into.erase(std::unique(merged_into.begin(), merged_into.end()), merged_into.end());
    }
    for (int l = 0; l < nl; ++l) {  // nearest (nothing is left to do here after a random merge)
        if ((int)buckets[l].size() >= p.min_leaf || buckets[l].empty()) continue;
        int best = valid[0];
        float bs = -std::numeric_limits<float>::max();
        for (int v : valid) {
            float s = sp.leader_sim(Ld, l, v);
            if (s > bs) { bs = s; best = v; }
        }
        auto& dst = buckets[best];
        dst.insert(dst.end(), buckets[l].begin(), buckets[l].end());
        buckets[l].clear();
        merged_into.push_back(best);
    }
    // with fanout > 1 a merged point may already be in the target bucket
    for (int t : merged_into) {
        auto& bk = buckets[t];
        std::sort(bk.begin(), bk.end());
        bk.erase(std::unique(bk.begin(), bk.end()), bk.end());
    }
    if (p.trace) {
        for (const auto& b : buckets) before -= (int64_t)b.size();
#pragma omp atomic
        p.trace->v[depth][PartitionTrace::DUPLICATES] += before;
    }
    for (auto& bk : buckets) {
        if (bk.empty()) continue;
        if ((int)bk.size() >= m) {  // no progress (duplicates / degenerate): random halves
            Leaf a, b;
            for (id_t q : bk) (rng.below(2) ? a : b).push_back(q);
            children.push_back(std::move(a));
            children.push_back(std::move(b));
        } else {
            children.push_back(std::move(bk));
        }
    }
}

// One overlapping partition of all n points into leaves of at most leaf_size points.
template <class Space>
std::vector<Leaf> partition(const Space& sp, int64_t n, const ForestParams& p, uint64_t seed, int threads) {
    std::vector<Leaf> leaves, level(1);
    level[0].resize(n);
    std::iota(level[0].begin(), level[0].end(), 0);
    std::mutex mu;
    for (int depth = 0; !level.empty(); ++depth) {
        std::vector<Leaf> next;
        std::vector<int> big;
        for (int i = 0; i < (int)level.size(); ++i) {
            if ((int)level[i].size() <= p.leaf_size) {
                if (p.trace) {
                    ++p.trace->v[depth][PartitionTrace::LEAVES];
                    p.trace->v[depth][PartitionTrace::LEAF_POINTS] += (int64_t)level[i].size();
                }
                leaves.push_back(std::move(level[i]));
            } else big.push_back(i);
        }
        if ((int)big.size() >= threads) {
#pragma omp parallel for schedule(dynamic, 1)
            for (int t = 0; t < (int)big.size(); ++t) {
                std::vector<Leaf> ch;
                split_node(sp, level[big[t]], depth, p, mix_seed(seed, ((uint64_t)depth << 32) + big[t]), false, ch);
                std::lock_guard<std::mutex> g(mu);
                for (auto& c : ch) next.push_back(std::move(c));
            }
        } else {
            for (int t = 0; t < (int)big.size(); ++t)
                split_node(sp, level[big[t]], depth, p, mix_seed(seed, ((uint64_t)depth << 32) + big[t]), true, next);
        }
        level.swap(next);
        if (depth > 64) {  // safety net, should never trigger
            for (auto& l : level) leaves.push_back(std::move(l));
            break;
        }
    }
    return leaves;
}

inline std::vector<int> by_size_desc(const std::vector<Leaf>& leaves) {
    std::vector<int> order(leaves.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return leaves[a].size() > leaves[b].size(); });
    return order;
}

struct LeafStats {
    int64_t inserted = 0;
    int64_t exact = 0;    // exact dot products
    int64_t hamming = 0;  // Hamming distances
};

// Exact kNN inside every leaf (full Gram matrix by GEMM), inserted into the pool.
inline LeafStats leaf_knn(const Data& X, std::vector<Leaf>& leaves, int k_leaf, Pool& pool) {
    const int d = X.d;
    const std::vector<int> order = by_size_desc(leaves);
    int64_t inserted = 0, exact = 0;
#pragma omp parallel reduction(+ : inserted, exact)
    {
        GemmScratch gs;
        PackedB PB;
        std::vector<float> A, C, tmp;
        std::vector<int> idx, top;
        std::vector<id_t> cid;
        std::vector<float> cs;
        Rng dummy(0);
#pragma omp for schedule(dynamic, 1)
        for (int t = 0; t < (int)order.size(); ++t) {
            const Leaf& leaf = leaves[order[t]];
            const int m = (int)leaf.size();
            if (m < 2) continue;
            A.resize((size_t)m * d);
            X.pack(leaf.data(), m, A.data());
            PB.pack(A.data(), m, d);
            const int ldc = round_up(m, NR);
            C.resize((size_t)round_up(m, MR) * ldc);
            gemm_nt(A.data(), m, PB, C.data(), ldc, gs, /*symmetric=*/true);
            exact += (int64_t)m * (m - 1) / 2;
            const int kk = std::min(k_leaf, m - 1);
            cid.resize(kk);
            cs.resize(kk);
            top.resize(kk);
            for (int i = 0; i < m; ++i) {
                float* row = C.data() + (size_t)i * ldc;
                row[i] = -std::numeric_limits<float>::max();  // exclude self
                top_f(row, m, kk, 0.0f, dummy, tmp, idx, top.data());
                int c = 0;
                for (int j : top)
                    if (pool.might_accept(leaf[i], row[j])) { cid[c] = leaf[j]; cs[c] = row[j]; ++c; }
                if (c) inserted += pool.insert_batch(leaf[i], cid.data(), cs.data(), c);
            }
        }
    }
    return LeafStats{inserted, exact, 0};
}

// kNN inside every leaf in 1-bit space: Hamming Gram matrix on the rank codes
// (all R sketches of `rank` joined), then exact dot products only for the c_leaf
// Hamming-closest of each row. The pool keeps the best of those.
//
// Kernel (all integer, per leaf in thread-local buffers):
//   * upper triangle only, by AVX2 hamming_block (row i vs rows i+1..m-1), written as
//     uint16 into row i and column i (no separate mirror pass; m = 512 -> 512 KB matrix);
//   * per row, the c smallest Hamming values by a counting pass: a histogram over
//     h >> shift (<= 256 bins), the bin holding the c-th value, then only the few
//     candidates up to that bin are ordered (nth_element on (h << 16 | j) keys).
//     No float conversion, no nth_element over the full row.
// leaf_words > 0 (RIAYN "random-view leaves"): every leaf ranks its pairs on its own random subset of
// leaf_words 64-bit words of the sketch. A point sits in ~8 leaves, each with an independent view, so
// the Hamming ranking errors of its copies are independent while each Gram costs leaf_words / W.
inline LeafStats leaf_knn_rerank(const Data& X, const Sketches& rank, std::vector<Leaf>& leaves, int c_leaf,
                                 Pool& pool, int leaf_words = 0, uint64_t seed = 0) {
    const int Wall = rank.words_all();
    const bool view = leaf_words > 0 && leaf_words < Wall;
    const int Wr = view ? leaf_words : Wall;
    const int Dbits = Wr * 64;
    int shift = 0;
    while ((Dbits >> shift) >= 256) ++shift;
    const int nbins = (Dbits >> shift) + 1;
    const std::vector<int> order = by_size_desc(leaves);
    int64_t inserted = 0, exact = 0, ham = 0;
#pragma omp parallel reduction(+ : inserted, exact, ham)
    {
        std::vector<uint64_t> A;
        std::vector<uint16_t> H;
        std::vector<int32_t> tmp;
        std::vector<int> cnt(nbins);
        std::vector<uint32_t> cand;
        std::vector<id_t> cid;
        std::vector<float> cs;
        std::vector<int> words(Wall);
#pragma omp for schedule(dynamic, 1)
        for (int t = 0; t < (int)order.size(); ++t) {
            const Leaf& leaf = leaves[order[t]];
            const int m = (int)leaf.size();
            if (m < 2) continue;
            A.resize((size_t)m * Wr);
            if (view) {
                Rng g(mix_seed(seed, (uint64_t)order[t] * 2654435761ull + 13));
                std::iota(words.begin(), words.end(), 0);
                for (int q = 0; q < Wr; ++q) std::swap(words[q], words[q + g.below((uint32_t)(Wall - q))]);
                for (int i = 0; i < m; ++i) {
                    const uint64_t* c = rank.code(leaf[i], 0);
                    for (int q = 0; q < Wr; ++q) A[(size_t)i * Wr + q] = c[words[q]];
                }
            } else {
                pack_codes(rank, leaf.data(), m, 0, Wr, A.data());
            }
            H.resize((size_t)m * m);
            tmp.resize(m);
            for (int i = 0; i < m; ++i) {
                const int rest = m - i - 1;
                if (rest > 0)
                    hamming_block(A.data() + (size_t)i * Wr, 1, A.data() + (size_t)(i + 1) * Wr, rest, Wr,
                                  tmp.data(), rest);
                uint16_t* hi = H.data() + (size_t)i * m;
                hi[i] = 0xFFFF;
                for (int u = 0; u < rest; ++u) {
                    const uint16_t v = (uint16_t)tmp[u];
                    hi[i + 1 + u] = v;
                    H[(size_t)(i + 1 + u) * m + i] = v;
                }
            }
            ham += (int64_t)m * (m - 1) / 2;
            const int cc = std::min(c_leaf, m - 1);
            cid.resize(cc);
            cs.resize(cc);
            for (int i = 0; i < m; ++i) {
                const uint16_t* h = H.data() + (size_t)i * m;
                std::fill(cnt.begin(), cnt.end(), 0);
                for (int j = 0; j < m; ++j)
                    if (j != i) ++cnt[h[j] >> shift];
                int bmax = 0;
                for (int cum = 0; bmax < nbins; ++bmax) {
                    cum += cnt[bmax];
                    if (cum >= cc) break;
                }
                cand.clear();
                for (int j = 0; j < m; ++j)
                    if (j != i && (h[j] >> shift) <= bmax) cand.push_back(((uint32_t)h[j] << 16) | (uint32_t)j);
                if ((int)cand.size() > cc) std::nth_element(cand.begin(), cand.begin() + cc, cand.end());
                int c = 0;
                for (int u = 0; u < cc; ++u) {
                    const int j = (int)(cand[u] & 0xFFFF);
                    const float sv = X.dot(leaf[i], leaf[j]);
                    ++exact;
                    if (pool.might_accept(leaf[i], sv)) { cid[c] = leaf[j]; cs[c] = sv; ++c; }
                    if (pool.might_accept(leaf[j], sv)) inserted += pool.insert(leaf[j], leaf[i], sv);
                }
                if (c) inserted += pool.insert_batch(leaf[i], cid.data(), cs.data(), c);
            }
        }
    }
    return LeafStats{inserted, exact, ham};
}

// RIAYN circulant random tournament inside every leaf: shuffle the leaf, then point i is compared (Hamming)
// only with the next w = rho (m - 1) points in cyclic order and exact-reranks its c_leaf best of those.
// rho = 0.5: every unordered pair is ranked exactly once (no m x m matrix, no column writes);
// rho < 0.5: a random sparsification; the ~8 independent leaves of a point cover what one leaf misses.
inline LeafStats leaf_knn_tournament(const Data& X, const Sketches& rank, std::vector<Leaf>& leaves, int c_leaf,
                                     Pool& pool, float rho, uint64_t seed) {
    const int Wr = rank.words_all();
    const std::vector<int> order = by_size_desc(leaves);
    int64_t inserted = 0, exact = 0, ham = 0;
#pragma omp parallel reduction(+ : inserted, exact, ham)
    {
        std::vector<uint64_t> A;
        std::vector<int32_t> tmp;
        std::vector<uint32_t> key;
        std::vector<id_t> perm, cid;
        std::vector<float> cs;
#pragma omp for schedule(dynamic, 1)
        for (int t = 0; t < (int)order.size(); ++t) {
            const Leaf& leaf = leaves[order[t]];
            const int m = (int)leaf.size();
            if (m < 2) continue;
            perm.assign(leaf.begin(), leaf.end());
            Rng g(mix_seed(seed, (uint64_t)order[t] * 0x9E3779B97F4A7C15ull + 5));
            for (int i = m - 1; i > 0; --i) std::swap(perm[i], perm[g.below((uint32_t)(i + 1))]);
            const int w = std::min(m - 1, std::max(1, (int)std::lround(rho * (m - 1))));
            A.resize((size_t)(m + w) * Wr);
            pack_codes(rank, perm.data(), m, 0, Wr, A.data());
            std::memcpy(A.data() + (size_t)m * Wr, A.data(), sizeof(uint64_t) * (size_t)w * Wr);  // cyclic tail
            tmp.resize(w);
            key.resize(w);
            const int cc = std::min(c_leaf, w);
            cid.resize(cc);
            cs.resize(cc);
            for (int i = 0; i < m; ++i) {
                hamming_block(A.data() + (size_t)i * Wr, 1, A.data() + (size_t)(i + 1) * Wr, w, Wr, tmp.data(), w);
                ham += w;
                for (int u = 0; u < w; ++u) key[u] = ((uint32_t)tmp[u] << 16) | (uint32_t)u;
                if (cc < w) std::nth_element(key.begin(), key.begin() + cc, key.end());
                const id_t a = perm[i];
                int c = 0;
                for (int u = 0; u < cc; ++u) {
                    const int jj = i + 1 + (int)(key[u] & 0xFFFF);
                    const id_t b = perm[jj >= m ? jj - m : jj];
                    const float sv = X.dot(a, b);
                    ++exact;
                    if (pool.might_accept(a, sv)) { cid[c] = b; cs[c] = sv; ++c; }
                    if (pool.might_accept(b, sv)) inserted += pool.insert(b, a, sv);
                }
                if (c) inserted += pool.insert_batch(a, cid.data(), cs.data(), c);
            }
        }
    }
    return LeafStats{inserted, exact, ham};
}

// kNN inside every leaf with the asymmetric estimate: each row (exact) against the 1-bit
// codes of the whole leaf by fast scan, exact dot products for the c_leaf best estimates.
inline LeafStats leaf_knn_fastscan(const Data& X, const Sketches& S, std::vector<Leaf>& leaves, int c_leaf,
                                   Pool& pool) {
    const std::vector<int> order = by_size_desc(leaves);
    const int G = fs_groups(S);
    int64_t inserted = 0, exact = 0, est = 0;
#pragma omp parallel reduction(+ : inserted, exact, est)
    {
        std::vector<uint8_t> B;
        std::vector<int32_t> acc;
        std::vector<float> row, xr, f, tmp;
        std::vector<int> idx, top;
        std::vector<id_t> cid;
        std::vector<float> cs;
        FSQuery Q;
        Rng dummy(0);
        xr.resize(X.d);
#pragma omp for schedule(dynamic, 1)
        for (int t = 0; t < (int)order.size(); ++t) {
            const Leaf& leaf = leaves[order[t]];
            const int m = (int)leaf.size();
            if (m < 2) continue;
            const int nb = fs_pack(S, 0, leaf.data(), m, B);
            acc.resize((size_t)nb * 32);
            f.resize(m);
            for (int j = 0; j < m; ++j) f[j] = S.fnorm[leaf[j]];
            const int cc = std::min(c_leaf, m - 1);
            row.resize(m);
            top.resize(cc);
            cid.resize(cc);
            cs.resize(cc);
            for (int i = 0; i < m; ++i) {
                Q.from_row(X, leaf[i], xr, G);
                fs_scan(Q, B.data(), nb, acc.data());
                est += m - 1;
                for (int j = 0; j < m; ++j) row[j] = (float)acc[j] * f[j];
                row[i] = -std::numeric_limits<float>::max();
                top_f(row.data(), m, cc, 0.0f, dummy, tmp, idx, top.data());
                int c = 0;
                for (int j : top) {
                    const float sv = X.dot(leaf[i], leaf[j]);
                    ++exact;
                    if (pool.might_accept(leaf[i], sv)) { cid[c] = leaf[j]; cs[c] = sv; ++c; }
                    if (pool.might_accept(leaf[j], sv)) inserted += pool.insert(leaf[j], leaf[i], sv);
                }
                if (c) inserted += pool.insert_batch(leaf[i], cid.data(), cs.data(), c);
            }
        }
    }
    return LeafStats{inserted, exact, est};
}

}  // namespace riayn
