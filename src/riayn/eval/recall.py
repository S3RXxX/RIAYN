"""Recall of an approximate kNN graph against the gold standard.

The default matches the challenge evaluation (and ``sisap_bench.cpp``): for each
point, ``|pred[:k] ∩ gold[:k]| / k``, averaged over points, where the gold list
includes the point itself at position 0.
"""

from __future__ import annotations

import numpy as np


def recall_per_point(pred: np.ndarray, gold: np.ndarray, k: int,
                     exclude_self: bool = False, block: int = 65536) -> np.ndarray:
    """Per-point recall@k (float array of length n). Ids are 0-based. Ids < 0 in
    ``pred`` (padding) never match, and a repeated id in ``pred`` counts once.

    exclude_self: drop the point itself from both lists before taking the top k.
    This is the stricter recall over the k *other* neighbours.
    """
    if exclude_self:
        pred, gold = _drop_self(pred, k), _drop_self(gold, k)
    n = pred.shape[0]
    out = np.empty(n, dtype=np.float64)
    for a in range(0, n, block):
        p, g = pred[a:a + block, :k], gold[a:a + block, :k]
        in_gold = (p[:, :, None] == g[:, None, :]).any(axis=2) & (p >= 0)
        first = ~np.triu(p[:, :, None] == p[:, None, :], k=1).any(axis=1)  # no earlier equal id
        out[a:a + block] = (in_gold & first).sum(axis=1) / k
    return out


def recall_at_k(pred: np.ndarray, gold: np.ndarray, k: int, exclude_self: bool = False) -> float:
    return float(recall_per_point(pred, gold, k, exclude_self).mean())


def drop_self(ids: np.ndarray, k: int, block: int = 262144) -> np.ndarray:
    """``_drop_self`` in row blocks (bounded temporary memory at millions of rows), int32 out."""
    out = np.empty((ids.shape[0], k), np.int32)
    for a in range(0, ids.shape[0], block):
        out[a:a + block] = _drop_self(ids[a:a + block], k, offset=a)
    return out


def _drop_self(ids: np.ndarray, k: int, offset: int = 0) -> np.ndarray:
    """Remove row i's own id (offset + i) from row i, keeping order. Returns (n, k), padded with -1."""
    n = ids.shape[0]
    is_self = ids == (offset + np.arange(n))[:, None]
    # stable sort pushes the (at most one) self entry to the end of each row
    order = np.argsort(is_self, axis=1, kind="stable")
    out = np.take_along_axis(np.where(is_self, -1, ids), order, axis=1)[:, :k]
    if out.shape[1] < k:
        out = np.pad(out, ((0, 0), (0, k - out.shape[1])), constant_values=-1)
    return out
