"""Initial kNN graph from a forest of random partition trees with *stochastic routing*.

Each tree splits the data recursively in two until a node holds at most
``leaf_size`` points. Inside every leaf, the exact kNN among its points is
computed (one small BLAS product). Leaves from all trees are merged into one
pool of K neighbours per point.

Split rule at a node (the 1-bit quantization step):
  v = <x, w> for a direction w:
        ``two_points``: w = x_a - x_b for two random points of the node (data-dependent,
                         as in random-projection / PiPNN-style partitioning)
        ``random``:     w ~ N(0, I) (data-independent)
  bit = [v > median(v)]                                 if temperature = 0
  bit = 1 with probability p((v - median) / (tau * std)) if temperature = tau > 0

With tau > 0, points near the splitting hyperplane go to either side at random,
so the same pair of points is together in some trees and apart in others. This
is the stochastic 1-bit idea applied where it matters: at the boundaries that
cut true neighbours apart. Far from the boundary routing stays deterministic,
which keeps the leaves coherent.

Why not data-independent hashing (``riayn.candidates.collision``)? Neighbours
here have cosine ~0.5-0.6, so a random hyperplane separates them with
probability ~0.3. Sharing a long key is then very unlikely (about 0.3% per
table for 18 bits). A tree of depth ~log2(n / leaf_size) needs far fewer
agreements, and two-point directions follow the data, which makes each
agreement more likely.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from riayn.graph.bruteforce import topk_desc
from riayn.graph.pool import empty_pool, merge_topk
from riayn.quantization.onebit import bit_probability


def partition(X: np.ndarray, leaf_size: int, rng: np.random.Generator, split: str = "two_points",
              temperature: float = 0.0, scheme: str = "probit", chunk: int = 65_536) -> list[np.ndarray]:
    """One random partition tree. Returns its leaves as arrays of point ids."""
    stack = [np.arange(X.shape[0])]
    leaves = []
    while stack:
        idx = stack.pop()
        m = len(idx)
        if m <= leaf_size:
            leaves.append(idx)
            continue
        w = _direction(X, idx, split, rng)
        if m == X.shape[0]:                               # root: no gather needed
            v = np.concatenate([X[c:c + chunk].astype(np.float32, copy=False) @ w for c in range(0, m, chunk)])
        else:
            v = np.concatenate([X[idx[c:c + chunk]].astype(np.float32, copy=False) @ w
                                for c in range(0, m, chunk)])
        med = np.median(v)
        if temperature > 0:
            right = rng.random(m) < bit_probability(v - med, temperature, scheme, float(v.std()) + 1e-12)
        else:
            right = v > med
        n_right = int(right.sum())
        if n_right == 0 or n_right == m:          # degenerate (duplicates): split at random
            right = rng.permutation(m) < m // 2
        stack.append(idx[~right])
        stack.append(idx[right])
    return leaves


def _direction(X, idx, split, rng):
    if split == "two_points":
        i, j = rng.integers(len(idx), size=2)             # O(1), unlike choice(replace=False)
        w = X[idx[i]].astype(np.float32) - X[idx[j]].astype(np.float32)
        if np.linalg.norm(w) > 0:
            return w
    elif split != "random":
        raise ValueError(f"unknown split {split!r}")
    return rng.standard_normal(X.shape[1], dtype=np.float32)


def leaf_knn(X: np.ndarray, leaves: list[np.ndarray], k: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact kNN of every point among the points of its own leaf (self excluded).
    Every point must be in exactly one leaf. Returns (n, k) ids / sims padded with -1 / -inf."""
    ids, sims = empty_pool(X.shape[0], k)
    for leaf in leaves:
        m = len(leaf)
        kk = min(k, m - 1)
        if kk <= 0:
            continue
        XL = X[leaf].astype(np.float32, copy=False)
        S = XL @ XL.T
        np.fill_diagonal(S, -np.inf)
        top, s = topk_desc(S, kk)
        ids[leaf, :kk] = leaf[top]
        sims[leaf, :kk] = s
    return ids, sims


def build_forest(X: np.ndarray, trees: int, leaf_size: int, k_leaf: int, pool: int,
                 split: str = "two_points", temperature: float = 0.0, scheme: str = "probit",
                 seed: int = 0, threads: int | None = None, callback=None) -> tuple[np.ndarray, np.ndarray]:
    """Pool of ``pool`` neighbours per point from ``trees`` stochastic partition trees.

    The partitions of all trees are built in parallel threads (they are
    independent and dominated by GIL-releasing gathers / mat-vec products).
    Leaf kNN (already multi-threaded BLAS) and merging run tree by tree.
    Results do not depend on ``threads``: each tree has its own seeded generator.

    callback(t, ids, sims), if given, is called after each tree is merged
    (e.g. to log recall as trees are added).
    """
    threads = min(threads or os.cpu_count() or 1, trees)

    def make(t):
        return partition(X, leaf_size, np.random.default_rng([seed, 11, t]), split, temperature, scheme)

    ids, sims = empty_pool(X.shape[0], pool)
    with ThreadPoolExecutor(max_workers=threads) as ex:
        for t, leaves in enumerate(ex.map(make, range(trees))):
            li, ls = leaf_knn(X, leaves, k_leaf)
            ids, sims, _ = merge_topk(ids, sims, li, ls, pool)
            if callback is not None:
                callback(t, ids, sims)
    return ids, sims
