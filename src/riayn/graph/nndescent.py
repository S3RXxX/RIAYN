"""NN-descent refinement with an optional 1-bit Hamming prefilter.

Each iteration, for every point i:
  1. N_i = its ``sample`` best neighbours + up to ``reverse`` random reverse
     neighbours (points that have i among their best ``sample``).
  2. Candidates = neighbours of the points in N_i, plus the reverse neighbours
     themselves, minus i and minus points already in i's pool.
     With ``new_only`` (the classic NN-descent "new/old" rule), a candidate v
     reached through u is kept only if edge i-u or edge u-v is new since the
     previous iteration. Pairs whose two edges are both old were already looked
     at, so later iterations, where few edges change, become much cheaper.
  3. With ``codes`` given (1-bit sketches, ``riayn.quantization.as_words``),
     only the ``keep`` candidates closest in Hamming distance get an exact dot
     product. Working in 1-bit space this way costs d/64 popcounts per candidate
     instead of a d-dimensional float product.
  4. Merge into the pool. Stop when fewer than ``delta * n * K`` entries change.

Each iteration reads a snapshot of the previous pool (synchronous updates), so
blocks of points are independent and run in parallel threads. The heavy numpy
operations (gathers, popcounts, einsum, sorts) release the GIL. The result does
not depend on the number of threads.

For speed, give X as float32: with float16 data every gather would be
converted again (this was ~40% of the run time on Wikipedia).
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from riayn.graph.pool import merge_topk, reverse_sample


def nn_descent(X: np.ndarray, ids: np.ndarray, sims: np.ndarray, iterations: int = 5,
               sample: int = 12, reverse: int = 12, codes: np.ndarray | None = None,
               keep: int = 48, delta: float = 0.001, seed: int = 0, new_only: bool = True,
               threads: int | None = None, mem_budget_mb: int = 2048, callback=None):
    """Refine a pool (ids, sims), each (n, K) without self. Returns the refined pool.

    callback(it, ids, sims, info) is called after every iteration with
    info = {"changed": fraction of pool entries replaced, "seconds": iteration time,
    "candidates": mean candidates per point, "exact": mean exact products per point}.
    """
    n, K = ids.shape
    d = X.shape[1]
    threads = threads or os.cpu_count() or 1
    rng = np.random.default_rng([seed, 23])
    s = min(sample, K)
    M = (s + reverse) * s + reverse                       # candidates per point (upper bound)
    P = M if codes is None else min(keep, M)              # exact products per point
    per_row = (M * (K + 16) + P * d * 4 * 2
               + (0 if codes is None else M * codes.shape[1] * 8))
    block = int(np.clip((mem_budget_mb << 20) // (threads * max(per_row, 1)), 64, 8192))
    is_new = np.ones((n, K), dtype=bool)                  # everything is new at the start
    ids, sims = ids.copy(), sims.copy()

    with ThreadPoolExecutor(max_workers=threads) as pool:
        for it in range(iterations):
            t0 = time.perf_counter()
            F = ids[:, :s].copy()                         # snapshot read by every block
            Fnew = is_new[:, :s].copy()
            R, Rnew = reverse_sample(F, reverse, rng, flags=Fnew)
            N = np.concatenate([F, R], axis=1)
            Nnew = np.concatenate([Fnew, Rnew], axis=1)
            old_ids, old_sims = ids.copy(), sims.copy()

            def work(a):
                b = min(a + block, n)
                cand = _candidates(F, Fnew, N[a:b], Nnew[a:b], R[a:b], Rnew[a:b],
                                   old_ids[a:b], a, new_only)
                nc = int((cand >= 0).sum())
                if codes is not None and P < cand.shape[1]:
                    cand = _compact(_hamming_filter(codes, cand, a, P))
                ne = int((cand >= 0).sum())
                cs = _exact(X, cand, a)
                bi, bs, nn, bnew = merge_topk(old_ids[a:b], old_sims[a:b], cand, cs, K,
                                              offset=a, return_new=True)
                ids[a:b], sims[a:b], is_new[a:b] = bi, bs, bnew
                return nn, nc, ne

            res = list(pool.map(work, range(0, n, block)))
            changed = sum(r[0] for r in res)
            info = {"changed": changed / (n * K), "seconds": time.perf_counter() - t0,
                    "candidates": sum(r[1] for r in res) / n, "exact": sum(r[2] for r in res) / n}
            if callback is not None:
                callback(it, ids, sims, info)
            if info["changed"] < delta:
                break
    return ids, sims


def _candidates(F, Fnew, Nb, Nnewb, Rb, Rnewb, pool_b, a, new_only):
    """Neighbours-of-neighbours for rows a..a+len(Nb): deduplicated, self and
    current pool members removed, valid entries first, width trimmed to the
    longest row."""
    b = a + len(Nb)
    valid = Nb >= 0
    Nc = np.where(valid, Nb, 0)
    C2 = F[Nc]                                            # (bs, s + r, s)
    keep = valid[:, :, None] & (C2 >= 0)
    if new_only:
        keep &= Nnewb[:, :, None] | Fnew[Nc]
        Rb = np.where(Rnewb, Rb, -1)
    C2 = np.where(keep, C2, -1)
    cand = np.concatenate([C2.reshape(len(Nb), -1), Rb], axis=1)
    cand[cand == np.arange(a, b)[:, None]] = -1
    # deduplicate: sort descending so -1 goes last, mask repeats
    cand = -np.sort(-cand, axis=1)
    cand[:, 1:][cand[:, 1:] == cand[:, :-1]] = -1
    cand = _compact(cand)
    if cand.shape[1] == 0:
        return cand
    in_pool = (cand[:, :, None] == pool_b[:, None, :]).any(axis=2)
    cand[in_pool] = -1
    return _compact(cand)


def _compact(cand):
    """Move valid (>= 0) entries to the front of each row, trim trailing -1 columns."""
    valid = cand >= 0
    width = int(valid.sum(axis=1).max()) if cand.size else 0
    if width == cand.shape[1]:
        return cand
    order = np.argsort(~valid, axis=1, kind="stable")[:, :width]
    return np.take_along_axis(cand, order, axis=1)


def _hamming_filter(codes, cand, a, P):
    """Keep the P candidates of each row with the smallest Hamming distance."""
    if P >= cand.shape[1]:
        return cand
    b = a + cand.shape[0]
    valid = cand >= 0
    h = np.bitwise_count(codes[a:b][:, None, :] ^ codes[np.where(valid, cand, 0)]).sum(axis=2, dtype=np.int32)
    big = np.iinfo(np.int32).max
    h[~valid] = big
    top = np.argpartition(h, P - 1, axis=1)[:, :P]
    out = np.take_along_axis(cand, top, axis=1)
    out[np.take_along_axis(h, top, axis=1) == big] = -1
    return out


def _exact(X, cand, a):
    """Exact dot products between rows a.. and their candidates (-inf for padding)."""
    b = a + cand.shape[0]
    if cand.shape[1] == 0:
        return np.zeros(cand.shape, np.float32)
    valid = cand >= 0
    Xa = X[a:b].astype(np.float32, copy=False)
    Xc = X[np.where(valid, cand, 0)].astype(np.float32, copy=False)
    s = np.einsum("id,icd->ic", Xa, Xc)
    s[~valid] = -np.inf
    return s.astype(np.float32, copy=False)
