"""Fixed-size neighbour pools: merging candidate lists, reverse neighbours, output format.

A *pool* is a pair (ids, sims) of shape (n, K): the K best neighbours found so
far for each point, best first, **without the point itself**, padded with
-1 / -inf. The challenge format, which puts the point itself first, is made
only at the end by ``with_self``.
"""

from __future__ import annotations

import numpy as np


def empty_pool(n: int, K: int) -> tuple[np.ndarray, np.ndarray]:
    return np.full((n, K), -1, dtype=np.int32), np.full((n, K), -np.inf, dtype=np.float32)


def merge_topk(ids: np.ndarray, sims: np.ndarray, new_ids: np.ndarray, new_sims: np.ndarray,
               K: int | None = None, offset: int = 0, block: int = 65_536, return_new: bool = False):
    """Merge new candidates (with exact similarities) into a pool, keeping the best K.

    Rows of ``ids`` correspond to points ``offset + row``; self-references,
    padding (-1) and duplicates are dropped. If the same id is in both lists,
    the old entry is kept. Returns (ids, sims, n_new), where n_new counts the
    entries in the result that were not in the old pool (NN-descent uses it to
    decide when to stop). With return_new=True, the (n, K) boolean mask of those
    entries is returned as a fourth value.
    """
    n, K_old = ids.shape
    K = K_old if K is None else K
    out_i = np.empty((n, K), dtype=np.int32)
    out_s = np.empty((n, K), dtype=np.float32)
    out_new = np.zeros((n, K), dtype=bool) if return_new else None
    n_new = 0
    for a in range(0, n, block):
        b = min(a + block, n)
        I = np.concatenate([ids[a:b], new_ids[a:b]], axis=1).astype(np.int32)
        S = np.concatenate([sims[a:b], new_sims[a:b]], axis=1).astype(np.float32)
        self_id = np.arange(offset + a, offset + b)[:, None]
        S[(I < 0) | (I == self_id)] = -np.inf
        # sort by id (stable: old entries first) and mask repeated ids
        order = np.argsort(I, axis=1, kind="stable")
        Is = np.take_along_axis(I, order, axis=1)
        Ss = np.take_along_axis(S, order, axis=1)
        Ss[:, 1:][Is[:, 1:] == Is[:, :-1]] = -np.inf
        kk = min(K, Is.shape[1])
        top = np.argpartition(-Ss, kk - 1, axis=1)[:, :kk]
        ts = np.take_along_axis(Ss, top, axis=1)
        o2 = np.argsort(-ts, axis=1, kind="stable")
        top = np.take_along_axis(top, o2, axis=1)
        ti = np.take_along_axis(Is, top, axis=1)
        ts = np.take_along_axis(ts, o2, axis=1)
        origin = np.take_along_axis(order, top, axis=1)          # column before sorting
        ok = np.isfinite(ts)
        fresh = ok & (origin >= K_old)
        n_new += int(fresh.sum())
        if return_new:
            out_new[a:b, :kk] = fresh
        ti[~ok] = -1
        out_i[a:b, :kk], out_s[a:b, :kk] = ti, ts
        if kk < K:
            out_i[a:b, kk:], out_s[a:b, kk:] = -1, -np.inf
    if return_new:
        return out_i, out_s, n_new, out_new
    return out_i, out_s, n_new


def reverse_sample(F: np.ndarray, r: int, rng: np.random.Generator,
                   flags: np.ndarray | None = None):
    """Up to r random *reverse* neighbours per point: j such that i is in F[j].
    F is (n, s) with -1 padding. Returns (n, r) int32, padded with -1.
    If ``flags`` (n, s) is given (e.g. "edge is new"), also returns the flag of
    each reverse edge, i.e. flags[j, position of i in F[j]], as an (n, r) bool array."""
    n, s = F.shape
    src = np.repeat(np.arange(n, dtype=np.int32), s)
    dst = F.ravel()
    fl = None if flags is None else flags.ravel()
    ok = dst >= 0
    src, dst = src[ok], dst[ok]
    perm = rng.permutation(len(dst))
    src, dst = src[perm], dst[perm]
    o = np.argsort(dst, kind="stable")
    src, dst = src[o], dst[o]
    rank = np.arange(len(dst)) - np.searchsorted(dst, dst, side="left")
    keep = rank < r
    R = np.full((n, r), -1, dtype=np.int32)
    R[dst[keep], rank[keep]] = src[keep]
    if flags is None:
        return R
    fl = fl[ok][perm][o]
    RF = np.zeros((n, r), dtype=bool)
    RF[dst[keep], rank[keep]] = fl[keep]
    return R, RF


def with_self(ids: np.ndarray, sims: np.ndarray, k: int, X: np.ndarray | None = None):
    """Challenge format: the point itself first, then its k-1 best neighbours."""
    n = ids.shape[0]
    self_s = (np.ones(n, np.float32) if X is None
              else np.einsum("ij,ij->i", X.astype(np.float32), X.astype(np.float32)))
    return (np.concatenate([np.arange(n, dtype=np.int32)[:, None], ids[:, :k - 1]], axis=1),
            np.concatenate([self_s[:, None], sims[:, :k - 1]], axis=1))
