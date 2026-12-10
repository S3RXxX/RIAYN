"""Hamming-space neighbour search over one or several 1-bit sketches.

With R sketches, the distance between two points is the **total Hamming
distance summed over the R sketches**. Equivalently, it is the Hamming distance
of the R sketches joined end to end. Its mean over R estimates the *expected*
number of disagreeing bits under the stochastic quantizer.

Implementation: for {-1,+1} codes, ``hamming(a, b) = (d - <a, b>) / 2``, so the
search is a BLAS matrix product, exact for these integer values. This is the
brute-force tool for experiments. Large-scale candidate generation will use
popcount / bucketing instead (to be written).
"""

from __future__ import annotations

import numpy as np

from riayn.graph.bruteforce import topk_desc
from riayn.quantization.onebit import unpack_pm1


def hamming_knn(codes: np.ndarray, d: int, k: int, block: int = 1024,
                rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """kNN by total Hamming distance.

    codes: packed sketches, (n, B) for one sketch or (R, n, B) for R sketches.
    Returns 0-based ids (n, k) int32 and total Hamming distances (n, k) int32,
    closest first. Ties are common with few sketches; by default a tiny random
    jitter breaks them randomly instead of in favour of low ids.
    """
    if codes.ndim == 2:
        codes = codes[None]
    R, n, _ = codes.shape
    k = min(k, n)
    pm = np.stack([unpack_pm1(codes[r], d, dtype=np.int8) for r in range(R)])  # (R, n, d)
    rng = np.random.default_rng(0) if rng is None else rng

    ids = np.empty((n, k), dtype=np.int32)
    dist = np.empty((n, k), dtype=np.int32)
    for a in range(0, n, block):
        b = min(a + block, n)
        dot = np.zeros((b - a, n), dtype=np.float32)
        for r in range(R):
            dot += pm[r, a:b].astype(np.float32) @ pm[r].astype(np.float32).T
        # similarity = -hamming = (dot - R*d)/2, plus jitter < 0.5 to break ties
        score = (dot - R * d) / 2 + rng.random(dot.shape, dtype=np.float32) * 0.49
        i, s = topk_desc(score, k)
        ids[a:b] = i
        dist[a:b] = -np.round(s - 0.245).astype(np.int32)  # undo jitter (jitter < 0.49)
    return ids, dist
