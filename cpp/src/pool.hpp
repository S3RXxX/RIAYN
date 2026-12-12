// Concurrent fixed-size neighbour pools.
//
// Arrays are owned by the caller (numpy): ids (n x K, -1 = empty), sims
// (n x K, -inf = empty), flags (n x K, 1 = "new" since it was last sampled by
// NN-descent). Rows are unsorted while building; sort_rows() orders them best first.
//
// Insertions from many threads are protected by one spin lock per point. A
// lock-free pre-check against the row's current minimum rejects most
// candidates without taking the lock (the minimum only ever increases, so a
// stale value only lets through a few extra candidates, which are then
// rejected under the lock).
#pragma once

#include "common.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>

namespace riayn {

struct Pool {
    int64_t n = 0;
    int K = 0;
    id_t* ids = nullptr;
    float* sims = nullptr;
    uint8_t* flags = nullptr;
    std::unique_ptr<std::atomic<float>[]> minv;
    std::unique_ptr<int[]> minpos;
    std::unique_ptr<std::atomic<uint8_t>[]> locks;

    Pool(int64_t n_, int K_, id_t* ids_, float* sims_, uint8_t* flags_)
        : n(n_), K(K_), ids(ids_), sims(sims_), flags(flags_),
          minv(new std::atomic<float>[n_]), minpos(new int[n_]), locks(new std::atomic<uint8_t>[n_]) {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < (int)n; ++i) {
            locks[i].store(0, std::memory_order_relaxed);
            recompute_min(i);
        }
    }

    RIAYN_INLINE void lock(int64_t i) {
        while (locks[i].exchange(1, std::memory_order_acquire)) _mm_pause();
    }
    RIAYN_INLINE void unlock(int64_t i) { locks[i].store(0, std::memory_order_release); }

    RIAYN_INLINE void recompute_min(int64_t i) {
        const float* s = sims + i * K;
        int mp = 0;
        for (int j = 1; j < K; ++j)
            if (s[j] < s[mp]) mp = j;
        minpos[i] = mp;
        minv[i].store(s[mp], std::memory_order_relaxed);
    }

    RIAYN_INLINE bool might_accept(int64_t i, float s) const {
        return s > minv[i].load(std::memory_order_relaxed);
    }

    // Insert (q, s) into row p if better than its worst entry and not present. Lock held by caller.
    RIAYN_INLINE bool insert_locked(int64_t p, id_t q, float s) {
        if (q == (id_t)p || !(s > sims[p * K + minpos[p]])) return false;
        const id_t* row = ids + p * K;
        for (int j = 0; j < K; ++j)
            if (row[j] == q) return false;
        const int mp = minpos[p];
        ids[p * K + mp] = q;
        sims[p * K + mp] = s;
        flags[p * K + mp] = 1;
        recompute_min(p);
        return true;
    }

    RIAYN_INLINE bool insert(int64_t p, id_t q, float s) {
        if (!might_accept(p, s)) return false;
        lock(p);
        bool ok = insert_locked(p, q, s);
        unlock(p);
        return ok;
    }

    // Insert m candidates into row p under one lock. Returns the number inserted.
    int insert_batch(int64_t p, const id_t* q, const float* s, int m) {
        lock(p);
        int c = 0;
        for (int t = 0; t < m; ++t) c += insert_locked(p, q[t], s[t]);
        unlock(p);
        return c;
    }

    // Sort every row best first (empty entries last).
    void sort_rows() {
#pragma omp parallel
        {
            std::vector<int> ord(K);
            std::vector<id_t> ti(K);
            std::vector<float> ts(K);
            std::vector<uint8_t> tf(K);
#pragma omp for schedule(static)
            for (int i = 0; i < (int)n; ++i) {
                id_t* I = ids + (int64_t)i * K;
                float* S = sims + (int64_t)i * K;
                uint8_t* F = flags + (int64_t)i * K;
                std::iota(ord.begin(), ord.end(), 0);
                std::sort(ord.begin(), ord.end(), [&](int a, int b) { return S[a] > S[b]; });
                for (int j = 0; j < K; ++j) { ti[j] = I[ord[j]]; ts[j] = S[ord[j]]; tf[j] = F[ord[j]]; }
                for (int j = 0; j < K; ++j) {
                    I[j] = std::isfinite(ts[j]) ? ti[j] : -1;
                    S[j] = ts[j];
                    F[j] = tf[j];
                }
                recompute_min(i);
            }
        }
    }
};

}  // namespace riayn
