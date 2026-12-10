"""Candidate generation by counting collisions across many random tables.

For each table t, all points are sorted by their key (random tie-break). Two
points *collide* in table t if they are within ``window`` positions of each
other in that order. With ``same_bucket=True`` their keys must also be equal.

- ``same_bucket=True`` with small m is classic bucketing (LSH), but with a cap on
  how many bucket-mates each point looks at. Huge buckets cannot blow up.
- ``same_bucket=False`` with large m is a sort / prefix scheme (like LSH-Forest):
  points next to each other in key order share long key prefixes.

The collision count of a pair (i, j) is the number of tables in which they
collide. Each point keeps its C most frequent partners (random tie-break) as
candidates, which are then reranked with exact distances.

Cost: T sorts of n keys, plus n * 2 * window * T pair records, processed in
blocks of points so that peak memory stays at about ``max_pairs`` records.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from riayn.candidates.keys import KeyFamily


@dataclass
class SortedTables:
    order: np.ndarray            # (T, n) int32: point ids in key order
    rank: np.ndarray             # (T, n) int32: rank[t, order[t, p]] = p
    keys: np.ndarray | None      # (T, n) uint64 keys in sorted order (only kept if needed)

    @property
    def T(self) -> int:
        return self.order.shape[0]

    @property
    def n(self) -> int:
        return self.order.shape[1]


def build_tables(X: np.ndarray, family: KeyFamily, T: int, keep_keys: bool = False,
                 seed: int = 0, chunk: int = 65_536) -> SortedTables:
    """Compute keys for T tables and sort the points of each table by key."""
    n = X.shape[0]
    if family._sample is None:
        family.fit(X)
    order = np.empty((T, n), dtype=np.int32)
    rank = np.empty((T, n), dtype=np.int32)
    keys_sorted = np.empty((T, n), dtype=np.uint64) if keep_keys else None
    ar = np.arange(n, dtype=np.int32)
    for t in range(T):
        k = family.keys(X, t, chunk=chunk)
        tie = np.random.default_rng([seed, 31, t]).random(n)
        o = np.lexsort((tie, k)).astype(np.int32)
        order[t] = o
        rank[t, o] = ar
        if keep_keys:
            keys_sorted[t] = k[o]
    return SortedTables(order, rank, keys_sorted)


def collision_candidates(tables: SortedTables, C: int, window: int = 4, same_bucket: bool = False,
                         include_self: bool = True, max_pairs: int = 40_000_000,
                         seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Top-C candidates per point by collision count.

    Returns
      cand     (n, C) int32, most frequent partner first, padded with -1;
               if include_self, column 0 is the point itself (as in the gold standard)
      counts   (n, C) int32 collision counts (self gets T)
      distinct (n,)   int32 number of distinct partners before the C cut
    """
    T, n = tables.T, tables.n
    if same_bucket and tables.keys is None:
        raise ValueError("same_bucket=True needs build_tables(..., keep_keys=True)")
    offs = np.concatenate([-np.arange(window, 0, -1), np.arange(1, window + 1)]).astype(np.int64)
    block = max(1, max_pairs // (len(offs) * T))
    c0 = 1 if include_self else 0
    Ckeep = C - c0
    cand = np.full((n, C), -1, dtype=np.int32)
    counts = np.zeros((n, C), dtype=np.int32)
    distinct = np.zeros(n, dtype=np.int32)
    rng = np.random.default_rng([seed, 97])

    for a in range(0, n, block):
        b = min(a + block, n)
        ids = np.arange(a, b)
        src, dst = [], []
        for t in range(T):
            pos = tables.rank[t, a:b].astype(np.int64)
            q = pos[:, None] + offs[None, :]                       # (bs, 2w)
            ok = (q >= 0) & (q < n)
            qc = np.clip(q, 0, n - 1)
            if same_bucket:
                ok &= tables.keys[t][qc] == tables.keys[t][pos][:, None]
            j = tables.order[t][qc]
            src.append(np.broadcast_to((ids - a)[:, None], q.shape)[ok])
            dst.append(j[ok])
        src = np.concatenate(src).astype(np.int64)
        dst = np.concatenate(dst).astype(np.int64)
        if src.size == 0:
            continue
        uniq, cnt = np.unique(src * n + dst, return_counts=True)
        i_loc, j = uniq // n, uniq % n
        distinct[a:b] = np.bincount(i_loc, minlength=b - a)
        # order: by point, then count (desc), then random
        o = np.lexsort((rng.random(len(cnt)), -cnt, i_loc))
        i_loc, j, cnt = i_loc[o], j[o], cnt[o]
        starts = np.searchsorted(i_loc, i_loc, side="left")
        r = np.arange(len(i_loc)) - starts                         # rank within the point's list
        keep = r < Ckeep
        cand[a + i_loc[keep], c0 + r[keep]] = j[keep]
        counts[a + i_loc[keep], c0 + r[keep]] = cnt[keep]

    if include_self:
        cand[:, 0] = np.arange(n)
        counts[:, 0] = T
    return cand, counts, distinct
