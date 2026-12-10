"""Turn candidate lists into a kNN graph by computing exact similarities."""

from __future__ import annotations

import numpy as np


def rerank(X: np.ndarray, candidates: np.ndarray, k: int, block: int | None = None,
           mem_budget_mb: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Exact inner-product similarities between each point and its candidates,
    keeping the best k. ``candidates`` is (n, C), 0-based. Entries < 0 are padding
    and are ignored. Duplicates are allowed and collapse to one.
    Returns ids (n, k) int32 and similarities (n, k) float32, best first. A row
    with fewer than k valid candidates is padded with id -1 / similarity -inf.

    The gathered candidate vectors take block * C * d * 4 bytes. By default the
    block size is chosen to fit ``mem_budget_mb``, so high-dimensional data
    (e.g. the Wikipedia set) does not run out of memory. X may be float16; the
    arithmetic is always float32.
    """
    n, C = candidates.shape
    d = X.shape[1]
    if block is None:
        block = max(1, (mem_budget_mb << 20) // (4 * C * d))
    ids = np.full((n, k), -1, dtype=np.int32)
    sims = np.full((n, k), -np.inf, dtype=np.float32)
    for a in range(0, n, block):
        b = min(a + block, n)
        cand = candidates[a:b]
        valid = cand >= 0
        Xa = X[a:b].astype(np.float32, copy=False)
        Xc = X[np.where(valid, cand, 0)].astype(np.float32, copy=False)
        s = np.einsum("id,icd->ic", Xa, Xc)
        s = np.where(valid, s, -np.inf).astype(np.float32)
        # drop duplicate candidates: sort by id and mask repeats
        order = np.argsort(cand, axis=1, kind="stable")
        cs = np.take_along_axis(cand, order, axis=1)
        dup = np.zeros_like(valid)
        dup[:, 1:] = cs[:, 1:] == cs[:, :-1]
        s_sorted = np.where(dup, -np.inf, np.take_along_axis(s, order, axis=1))
        kk = min(k, C)
        top = np.argsort(-s_sorted, axis=1, kind="stable")[:, :kk]
        ids[a:b, :kk] = np.take_along_axis(cs, top, axis=1)
        sims[a:b, :kk] = np.take_along_axis(s_sorted, top, axis=1)
    ids[~np.isfinite(sims)] = -1
    return ids, sims
