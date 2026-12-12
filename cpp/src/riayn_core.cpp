// C ABI of the native RIAYN core, loaded from Python with ctypes (src/riayn/native.py).
//
// All arrays are owned by the caller (numpy, C-contiguous):
//   X      n x d, float32 (dtype 0) or float16 (dtype 1)
//   ids    n x K int32   (-1 = empty)        pools, without the point itself,
//   sims   n x K float32 (-inf = empty)      sorted best first after every call
//   flags  n x K uint8   (1 = new)
// Sketches are opaque handles (riayn_sketch_create / riayn_sketch_free).
// Functions return 0 (or a count) on success, a negative code on error.
//
// One forest call = `replicas` partitions + leaf kNN:
//   partition space : float GEMM (part == NULL)  or  Hamming on sketch `part`, replica r uses
//                     sketch (first_replica + r) of that handle
//   leaf kNN        : exact Gram (rank == NULL)  or  Hamming Gram on all sketches of `rank`
//                     + exact rerank of the c_leaf closest
// One NN-descent iteration: GEMM joins (rank == NULL) or Hamming-gated joins on `rank`.

#include <omp.h>
#include "common.hpp"
#include "forest.hpp"
#include "gemm.hpp"
#include "nndescent.hpp"
#include "pool.hpp"
#include "rotate.hpp"
#include "sketch.hpp"

#include <chrono>
#include <exception>

#if defined(_WIN32)
#define RIAYN_API extern "C" __declspec(dllexport)
#else
#define RIAYN_API extern "C" __attribute__((visibility("default")))
#endif

using namespace riayn;

extern "C" {
struct RiaynParams {
    int32_t threads;  // 0 = all
    uint64_t seed;
    // forest
    int32_t leaf_size;
    int32_t min_leaf;
    float leader_frac;
    int32_t max_leaders;
    int32_t fanout[8];
    int32_t n_fanout;
    float assign_temperature;
    int32_t k_leaf;
    int32_t c_leaf;  // exact reranks per row in the Hamming leaf mode
    // NN-descent
    int32_t sample;
    int32_t reverse;
    float gate_z;
    // asymmetric fast-scan (exact point vs 1-bit codes) instead of Hamming, per stage
    int32_t asym_part;
    int32_t asym_leaf;
    int32_t asym_nnd;
    // partition: Hamming shortlist + exact rescore, random word subsets, replication rule
    int32_t shortlist;
    int32_t sub_words;
    int32_t rep_mode;
    float rep_tau;
    int32_t rep_draws;
    int32_t vp_part;     // 1: random vantage-point tree on the partition sketch
    float vp_overlap;
    float hardcore;      // hard-core (repelling) random leaders, 0 = off
    int32_t chunk_weight;  // chunked NN-descent order: 0 uniform random, 1 weighted by new members
    int32_t leader_dist;   // leader distribution: 0 uniform, 1 inverse density, 2 D^a, 3 size-balanced
    float leader_alpha;
    int32_t route_top;     // two-stage random routing: number of super-leaders (0 = off)
    int32_t route_probe;
    float rev_beta;        // rank-biased weighted reverse sampling (0 = uniform reservoir)
    int32_t leaf_words;    // random-view leaves: words of the sketch per leaf (0 = all)
    float leaf_rho;        // > 0: circulant random tournament leaves with window rho (m - 1)
};

struct RiaynStats {
    double seconds_partition;
    double seconds_leaves;
    double seconds_nnd;
    int64_t n_leaves;
    int64_t leaf_points;  // sum of leaf sizes (= n x average replication)
    int64_t updates;
    int64_t pairs;
    int64_t exact;    // exact dot products
    int64_t hamming;  // Hamming distances
    double calib_a, calib_b, calib_sigma;
    int64_t partial;  // exact products abandoned after half the coordinates (early abandon)
};
}

namespace {

double now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

void set_threads(int t) {
#ifdef _OPENMP
    omp_set_num_threads(t > 0 ? t : omp_get_num_procs());
#else
    (void)t;
#endif
}

int threads_now() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

ForestParams forest_params(const RiaynParams& p) {
    ForestParams f;
    f.leaf_size = p.leaf_size;
    f.min_leaf = p.min_leaf;
    f.leader_frac = p.leader_frac;
    f.max_leaders = p.max_leaders;
    f.n_fanout = std::max(1, std::min(8, (int)p.n_fanout));
    for (int i = 0; i < 8; ++i) f.fanout[i] = std::max(1, (int)p.fanout[i]);
    f.assign_temperature = p.assign_temperature;
    f.k_leaf = p.k_leaf;
    f.shortlist = p.shortlist;
    f.sub_words = p.sub_words;
    f.rep_mode = p.rep_mode;
    f.rep_tau = p.rep_tau;
    f.rep_draws = p.rep_draws;
    f.vp_overlap = p.vp_overlap;
    f.hardcore = p.hardcore;
    f.leader_dist = p.leader_dist;
    f.leader_alpha = p.leader_alpha;
    f.route_top = p.route_top;
    f.route_probe = std::max(1, (int)p.route_probe);
    return f;
}

std::vector<Leaf> make_partition(const Data& D, const Sketches* part, int replica, const ForestParams& fp,
                                 uint64_t seed, bool asym, bool vp = false) {
    if (part && vp) return vp_partition(*part, replica, D.n, fp, seed, threads_now());
    if (part && fp.shortlist > 0)
        return partition(RescoreSpace{D, *part, replica, fp.shortlist, fp.sub_words, fp.route_top, fp.route_probe},
                         D.n, fp, seed, threads_now());
    if (part && asym) return partition(AsymSpace{D, *part, replica}, D.n, fp, seed, threads_now());
    if (part) return partition(BinarySpace{*part, replica}, D.n, fp, seed, threads_now());
    return partition(FloatSpace{D}, D.n, fp, seed, threads_now());
}

}  // namespace

RIAYN_API int riayn_version() { return 13; }

RIAYN_API void* riayn_sketch_create(const void* X, int dtype, int64_t n, int d, int R, float tau, float scale,
                                    int shared, uint64_t seed, int threads, double* seconds) {
    try {
        set_threads(threads);
        double t0 = now();
        auto* S = new Sketches();
        make_sketches(Data{X, dtype, n, d}, R, tau, scale, seed, *S, shared != 0);
        if (seconds) *seconds = now() - t0;
        return S;
    } catch (const std::exception&) {
        return nullptr;
    }
}

RIAYN_API void riayn_sketch_free(void* S) { delete static_cast<Sketches*>(S); }

// Copy the raw sketch bits (n x R x W uint64) out, e.g. for tests. Returns the word count.
RIAYN_API int64_t riayn_sketch_bits(const void* S, uint64_t* out, int64_t cap) {
    const auto* s = static_cast<const Sketches*>(S);
    if ((int64_t)s->bits.size() > cap) return -2;
    std::memcpy(out, s->bits.data(), sizeof(uint64_t) * s->bits.size());
    return (int64_t)s->bits.size();
}

RIAYN_API float riayn_sketch_scale(const void* S) { return static_cast<const Sketches*>(S)->scale; }

// Add `replicas` partitions' leaf kNN to the pool.
RIAYN_API int riayn_forest(const void* X, int dtype, int64_t n, int d, const RiaynParams* p, int replicas,
                           const void* part, int first_replica, const void* rank,
                           int32_t* ids, float* sims, uint8_t* flags, int K, RiaynStats* st) {
    try {
        set_threads(p->threads);
        Data D{X, dtype, n, d};
        const auto* P = static_cast<const Sketches*>(part);
        const auto* Rk = static_cast<const Sketches*>(rank);
        if (P && first_replica + replicas > P->R) return -3;
        if (Rk && (Rk->bits_all() >= 65535 || p->leaf_size >= 65535)) return -4;  // uint16 Hamming / ids in leaf kernel
        Pool pool(n, K, ids, sims, flags);
        ForestParams fp = forest_params(*p);
        RiaynStats s{};
        for (int rep = 0; rep < replicas; ++rep) {
            double t0 = now();
            std::vector<Leaf> leaves =
                make_partition(D, P, first_replica + rep, fp, mix_seed(p->seed, 7919 + rep), p->asym_part != 0,
                               p->vp_part != 0);
            double t1 = now();
            LeafStats ls = !Rk              ? leaf_knn(D, leaves, fp.k_leaf, pool)
                           : p->asym_leaf ? leaf_knn_fastscan(D, *Rk, leaves, p->c_leaf, pool)
                           : p->leaf_rho > 0 ? leaf_knn_tournament(D, *Rk, leaves, p->c_leaf, pool, p->leaf_rho,
                                                                   mix_seed(p->seed, 37 + rep))
                                          : leaf_knn_rerank(D, *Rk, leaves, p->c_leaf, pool, p->leaf_words,
                                                            mix_seed(p->seed, 31 + rep));
            double t2 = now();
            s.updates += ls.inserted;
            s.exact += ls.exact;
            s.hamming += ls.hamming;
            s.seconds_partition += t1 - t0;
            s.seconds_leaves += t2 - t1;
            s.n_leaves += (int64_t)leaves.size();
            for (auto& l : leaves) s.leaf_points += (int64_t)l.size();
        }
        pool.sort_rows();
        if (st) *st = s;
        return 0;
    } catch (const std::exception&) {
        return -1;
    }
}

// One NN-descent iteration on the pool: GEMM joins, or Hamming-gated joins if rank != NULL.
RIAYN_API int riayn_nnd_iteration(const void* X, int dtype, int64_t n, int d, const RiaynParams* p,
                                  uint64_t iter_seed, const void* rank, int32_t* ids, float* sims, uint8_t* flags,
                                  int K, RiaynStats* st) {
    try {
        set_threads(p->threads);
        Data D{X, dtype, n, d};
        Pool pool(n, K, ids, sims, flags);
        NNDParams np{p->sample, p->reverse, p->gate_z, p->rev_beta};
        double t0 = now();
        const auto* Rk = static_cast<const Sketches*>(rank);
        const uint64_t sd = mix_seed(p->seed, iter_seed);
        NNDStats ns = !Rk            ? nnd_iteration(D, pool, np, sd)
                      : p->asym_nnd ? nnd_iteration_fastscan(D, pool, np, *Rk, sd)
                                    : nnd_iteration_gate(D, pool, np, *Rk, sd);
        pool.sort_rows();
        if (st) {
            *st = RiaynStats{};
            st->seconds_nnd = now() - t0;
            st->updates = ns.updates;
            st->pairs = ns.pairs;
            st->exact = ns.exact;
            st->hamming = ns.hamming;
            st->calib_a = ns.calib_a;
            st->calib_b = ns.calib_b;
            st->calib_sigma = ns.calib_sigma;
        }
        return 0;
    } catch (const std::exception&) {
        return -1;
    }
}

// Chunked NN-descent iteration (see NNDSession): begin (sample + calibrate), join chunks, free.
RIAYN_API void* riayn_nnd_begin(const RiaynParams* p, uint64_t iter_seed, const void* rank, int64_t n,
                                int32_t* ids, float* sims, uint8_t* flags, int K) {
    try {
        set_threads(p->threads);
        Pool pool(n, K, ids, sims, flags);
        NNDParams np{p->sample, p->reverse, p->gate_z, p->rev_beta};
        auto* ss = new NNDSession;
        nnd_session_begin(*ss, pool, np, static_cast<const Sketches*>(rank), mix_seed(p->seed, iter_seed));
        if (p->chunk_weight == 1) nnd_session_weight(*ss);
        return ss;
    } catch (...) {
        return nullptr;
    }
}

RIAYN_API int riayn_nnd_join(void* session, const void* X, int dtype, int64_t n, int d, const RiaynParams* p,
                             const void* rank, double lo, double hi, int32_t* ids, float* sims, uint8_t* flags,
                             int K, RiaynStats* st, double gate_z, int gate_mode, float kappa, float pmin,
                             float ea_z) {
    try {
        set_threads(p->threads);
        Data D{X, dtype, n, d};
        Pool pool(n, K, ids, sims, flags);
        double t0 = now();
        GateCall gc;
        gc.z = gate_z;
        gc.mode = gate_mode;
        gc.kappa = kappa;
        gc.pmin = pmin;
        gc.ea_z = ea_z;
        NNDStats ns = nnd_session_join(*static_cast<NNDSession*>(session), D, pool, static_cast<const Sketches*>(rank),
                                       lo, hi, gc);
        pool.sort_rows();
        if (st) {
            *st = RiaynStats{};
            st->seconds_nnd = now() - t0;
            st->updates = ns.updates;
            st->pairs = ns.pairs;
            st->exact = ns.exact;
            st->hamming = ns.hamming;
            st->calib_a = ns.calib_a;
            st->calib_b = ns.calib_b;
            st->calib_sigma = ns.calib_sigma;
            st->partial = ns.partial;
        }
        return 0;
    } catch (...) {
        return -1;
    }
}

RIAYN_API void riayn_nnd_free(void* session) { delete static_cast<NNDSession*>(session); }

// Test hook: C = A A^T (m x m) with the GEMM kernel (symmetric path) and,
// if B is given, D = A B^T (m x mb) with the general path.
RIAYN_API int riayn_gemm_test(const float* A, int m, const float* B, int mb, int d, float* C, float* Dout) {
    try {
        GemmScratch gs;
        PackedB PA;
        PA.pack(A, m, d);
        int ldc = round_up(m, NR);
        std::vector<float> tmp((size_t)round_up(m, MR) * ldc);
        gemm_nt(A, m, PA, tmp.data(), ldc, gs, true);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j) C[(size_t)i * m + j] = tmp[(size_t)i * ldc + j];
        if (B && Dout) {
            PackedB PBb;
            PBb.pack(B, mb, d);
            int ld2 = round_up(mb, NR);
            std::vector<float> t2((size_t)round_up(m, MR) * ld2);
            gemm_nt(A, m, PBb, t2.data(), ld2, gs, false);
            for (int i = 0; i < m; ++i)
                for (int j = 0; j < mb; ++j) Dout[(size_t)i * mb + j] = t2[(size_t)i * ld2 + j];
        }
        return 0;
    } catch (const std::exception&) {
        return -1;
    }
}

// Test hook: Hamming block between all sketches of points A (ids) and B (ids) of a handle.
RIAYN_API int riayn_hamming_test(const void* S, const int32_t* a, int ma, const int32_t* b, int mb, int32_t* H) {
    const auto* s = static_cast<const Sketches*>(S);
    const int W = s->words_all();
    std::vector<uint64_t> A((size_t)ma * W), B((size_t)mb * W);
    pack_codes(*s, a, ma, 0, W, A.data());
    pack_codes(*s, b, mb, 0, W, B.data());
    hamming_block(A.data(), ma, B.data(), mb, W, H, mb);
    return 0;
}

// Exact k nearest neighbours (by dot product, self excluded) of m sample points against all n points.
// Used by the Monte Carlo stopping rule: recall of the graph on a random sample estimates its recall.
// Threads split the data rows; each keeps a sorted top-k per sample; lists are merged at the end.
RIAYN_API int riayn_exact_sample(const void* X, int dtype, int64_t n, int d, const int64_t* sample, int m, int k,
                                 int threads, int32_t* out_ids, float* out_sims) {
    try {
        set_threads(threads);
        Data D{X, dtype, n, d};
        const int T = threads_now();
        std::vector<float> ts((size_t)T * m * k, -std::numeric_limits<float>::max());
        std::vector<int32_t> ti((size_t)T * m * k, -1);
#pragma omp parallel num_threads(T)
        {
            const int t = omp_get_thread_num();
            float* S = ts.data() + (size_t)t * m * k;
            int32_t* I = ti.data() + (size_t)t * m * k;
            const int64_t B = 32;   // data rows per block: 32 KB of int8 rows stay in L1
            auto offer = [&](int q, int64_t j, float v) {
                float* sq = S + (size_t)q * k;
                int32_t* id = I + (size_t)q * k;
                if (j == sample[q] || v <= sq[k - 1]) return;
                int pos = k - 1;
                while (pos > 0 && sq[pos - 1] < v) { sq[pos] = sq[pos - 1]; id[pos] = id[pos - 1]; --pos; }
                sq[pos] = v;
                id[pos] = (int32_t)j;
            };
            // Plain per-pair dot products. A 2x4 register-tiled AVX2 version was 2.6x *slower* under
            // MSVC (55 vs 21 ns per dot, single thread), so it was removed.
#pragma omp for schedule(dynamic, 64)
            for (int64_t j0 = 0; j0 < n; j0 += B) {
                const int64_t j1 = std::min(n, j0 + B);
                for (int q = 0; q < m; ++q)
                    for (int64_t j = j0; j < j1; ++j) offer(q, j, D.dot(sample[q], j));
            }
        }
        std::vector<std::pair<float, int32_t>> all((size_t)T * k);
        for (int q = 0; q < m; ++q) {
            for (int t = 0; t < T; ++t)
                for (int r = 0; r < k; ++r) {
                    const size_t o = ((size_t)t * m + q) * k + r;
                    all[(size_t)t * k + r] = {ts[o], ti[o]};
                }
            std::partial_sort(all.begin(), all.begin() + k, all.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            for (int r = 0; r < k; ++r) {
                out_sims[(size_t)q * k + r] = all[r].first;
                out_ids[(size_t)q * k + r] = all[r].second;
            }
        }
        return 0;
    } catch (...) {
        return -1;
    }
}

// Same as riayn_exact_sample, but each sample point gets exact products only with its ~L nearest
// points by Hamming distance on the sign sketch (two passes: a per-sample histogram of distances
// gives the radius that holds >= L points, then exact int8 products inside that radius).
// A true neighbour outside the radius is replaced by a farther point in the "gold" list, which can
// only lower the estimated recall: the stopping rule stays conservative.
RIAYN_API int riayn_exact_sample_pf(const void* X, int dtype, int64_t n, int d, const void* sketch,
                                    const int64_t* sample, int m, int k, int L, int threads,
                                    int32_t* out_ids, float* out_sims) {
    try {
        set_threads(threads);
        Data D{X, dtype, n, d};
        const auto& S = *static_cast<const Sketches*>(sketch);
        const int W = S.W, Dm = S.W * 64;
        const int T = threads_now();
        // pass 1: histograms of Hamming distance per sample
        std::vector<int64_t> hist((size_t)T * m * (Dm + 1), 0);
        const int64_t B = 256;
#pragma omp parallel num_threads(T)
        {
            int64_t* Hh = hist.data() + (size_t)omp_get_thread_num() * m * (Dm + 1);
#pragma omp for schedule(dynamic, 64)
            for (int64_t j0 = 0; j0 < n; j0 += B) {
                const int64_t j1 = std::min(n, j0 + B);
                for (int q = 0; q < m; ++q) {
                    const uint64_t* a = S.code(sample[q], 0);
                    int64_t* h = Hh + (size_t)q * (Dm + 1);
                    for (int64_t j = j0; j < j1; ++j) ++h[hamming(a, S.code(j, 0), W)];
                }
            }
        }
        std::vector<int> radius(m);
        for (int q = 0; q < m; ++q) {
            int64_t c = 0;
            int r = 0;
            for (; r <= Dm; ++r) {
                for (int t = 0; t < T; ++t) c += hist[((size_t)t * m + q) * (Dm + 1) + r];
                if (c >= L + 1) break;   // +1: the sample point itself is at distance 0
            }
            radius[q] = std::min(r, Dm);
        }
        // pass 2: exact products inside the radius
        std::vector<float> ts((size_t)T * m * k, -std::numeric_limits<float>::max());
        std::vector<int32_t> ti((size_t)T * m * k, -1);
#pragma omp parallel num_threads(T)
        {
            const int t = omp_get_thread_num();
            float* Sv = ts.data() + (size_t)t * m * k;
            int32_t* Iv = ti.data() + (size_t)t * m * k;
#pragma omp for schedule(dynamic, 64)
            for (int64_t j0 = 0; j0 < n; j0 += B) {
                const int64_t j1 = std::min(n, j0 + B);
                for (int q = 0; q < m; ++q) {
                    const uint64_t* a = S.code(sample[q], 0);
                    float* sq = Sv + (size_t)q * k;
                    int32_t* id = Iv + (size_t)q * k;
                    for (int64_t j = j0; j < j1; ++j) {
                        if (j == sample[q] || hamming(a, S.code(j, 0), W) > radius[q]) continue;
                        const float v = D.dot(sample[q], j);
                        if (v <= sq[k - 1]) continue;
                        int pos = k - 1;
                        while (pos > 0 && sq[pos - 1] < v) { sq[pos] = sq[pos - 1]; id[pos] = id[pos - 1]; --pos; }
                        sq[pos] = v;
                        id[pos] = (int32_t)j;
                    }
                }
            }
        }
        std::vector<std::pair<float, int32_t>> all((size_t)T * k);
        for (int q = 0; q < m; ++q) {
            for (int t = 0; t < T; ++t)
                for (int r = 0; r < k; ++r) {
                    const size_t o = ((size_t)t * m + q) * k + r;
                    all[(size_t)t * k + r] = {ts[o], ti[o]};
                }
            std::partial_sort(all.begin(), all.begin() + k, all.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            for (int r = 0; r < k; ++r) {
                out_sims[(size_t)q * k + r] = all[r].first;
                out_ids[(size_t)q * k + r] = all[r].second;
            }
        }
        return 0;
    } catch (...) {
        return -1;
    }
}

// Test hook: X.dot(i, j)
RIAYN_API float riayn_dot_test(const void* X, int dtype, int64_t n, int d, int64_t i, int64_t j) {
    return Data{X, dtype, n, d}.dot(i, j);
}

// Test hook: one partition as (leaf id, point id) pairs; returns the pair count (-2 if cap too small).
RIAYN_API int64_t riayn_partition_test(const void* X, int dtype, int64_t n, int d, const RiaynParams* p,
                                       const void* part, int replica, int32_t* out_leaf, int32_t* out_point,
                                       int64_t cap) {
    try {
        set_threads(p->threads);
        Data D{X, dtype, n, d};
        std::vector<Leaf> leaves =
            make_partition(D, static_cast<const Sketches*>(part), replica, forest_params(*p), p->seed, p->asym_part != 0,
                           p->vp_part != 0);
        int64_t c = 0;
        for (size_t l = 0; l < leaves.size(); ++l)
            for (riayn::id_t q : leaves[l]) {
                if (c >= cap) return -2;
                out_leaf[c] = (int32_t)l;
                out_point[c] = q;
                ++c;
            }
        return c;
    } catch (const std::exception&) {
        return -1;
    }
}

// Rotate (randomized Hadamard, `rounds` sign diagonals of length L) and quantize a block of rows to int8.
// Returns the number of clipped coordinates, or < 0 on error.
RIAYN_API int64_t riayn_rotate_quantize(const void* X, int dtype, int64_t n, int d, int L, const int8_t* signs,
                                        int rounds, float qscale, int threads, int8_t* out) {
    try {
        if (L < d || (L & (L - 1)) != 0) return -2;
        set_threads(threads);
        return rotate_quantize(Data{X, dtype, n, d}, L, signs, rounds, qscale, out);
    } catch (const std::exception&) {
        return -1;
    }
}

// Test hook: fast-scan raw sums sum_k qq_k s_k of query row qi against points ids (sketch r = 0),
// plus the query scale; est = raw * scale * fnorm.
RIAYN_API int riayn_fastscan_test(const void* X, int dtype, int64_t n, int d, const void* S, int64_t qi,
                                  const int32_t* ids, int m, int32_t* raw, float* scale, float* fnorm) {
    const auto* s = static_cast<const Sketches*>(S);
    Data D{X, dtype, n, d};
    std::vector<float> xr(d);
    FSQuery Q;
    Q.from_row(D, qi, xr, fs_groups(*s));
    std::vector<uint8_t> B;
    const int nb = fs_pack(*s, 0, ids, m, B);
    std::vector<int32_t> acc((size_t)nb * 32);
    fs_scan(Q, B.data(), nb, acc.data());
    for (int j = 0; j < m; ++j) {
        raw[j] = acc[j];
        fnorm[j] = s->fnorm[ids[j]];
        if (Q.raw(s->code(ids[j])) != acc[j]) return -3;  // SIMD and scalar paths must agree
    }
    *scale = Q.scale;
    return 0;
}
