"""Exact kNN graph by blocked brute force (inner-product similarity).

Meant for gold standards on subsamples and for checking results. It costs
O(n^2 d), so it is fine up to ~1e5 points, not for the full challenge data.
"""

from __future__ import annotations

import numpy as np


def topk_desc(S: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise top-k of a score matrix, highest first. Returns (ids, scores)."""
    k = min(k, S.shape[1])
    part = np.argpartition(-S, k - 1, axis=1)[:, :k]
    vals = np.take_along_axis(S, part, axis=1)
    order = np.argsort(-vals, axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1), np.take_along_axis(vals, order, axis=1)


def knn_bruteforce(X: np.ndarray, k: int, Y: np.ndarray | None = None,
                   block: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Top-k neighbours of every row of X among the rows of Y (default: X itself,
    self included, like the challenge gold standard). Returns 0-based ids (int32)
    and similarities (float32), both (n, k), best first."""
    Y = X if Y is None else Y
    n = X.shape[0]
    k = min(k, Y.shape[0])
    ids = np.empty((n, k), dtype=np.int32)
    sims = np.empty((n, k), dtype=np.float32)
    for a in range(0, n, block):
        b = min(a + block, n)
        S = X[a:b] @ Y.T
        if Y is X:  # make sure self ranks first even with float round-off
            S[np.arange(b - a), np.arange(a, b)] = np.inf
        i, s = topk_desc(S, k)
        ids[a:b], sims[a:b] = i, s
        if Y is X:
            sims[a:b, 0] = np.einsum("ij,ij->i", X[a:b], X[a:b])
    return ids, sims
