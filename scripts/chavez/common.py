"""Shared pieces of the Part III experiments (Chavez's indexes against RIAYN) on the 200k development set.

Everything runs on RIAYN's own representation (rotated int8 codes, sign sketch) with the setting `s321c8` of
configs/task1_portfolio.yaml. Two exact neighbour lists are used, both without the point itself:
  gold  the file's float ground truth: the official recall;
  gold8 exact top-15 on the int8 codes: what RIAYN's run-time sample sees (cached in data/processed/chavez/).

    python scripts/chavez/common.py      # build the gold8 cache once
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from riayn import native  # noqa: E402
from riayn_task1 import encode  # noqa: E402

DEV = ROOT / "data/raw/benchmark-dev-wikipedia-bge-m3-small.h5"
W2M = ROOT / "data/processed/compare/wiki2m/wiki2m.h5"
W2M_GOLD = W2M.with_name("gold_sample10k.h5")
CACHE = ROOT / "data/processed/chavez"
OUT = ROOT / "results/chavez"
K, THREADS, SEEDS = 15, 8, (42, 43, 44)
PF = yaml.safe_load((ROOT / "configs/task1_portfolio.yaml").read_text())
BASE = next(s for s in PF["settings"] if s["label"] == "s321c8")


def params(seed=42, threads=THREADS, **over):
    """(NativeParams, pool size, chunks) of the base setting with overrides."""
    s = {**BASE, **over}
    kw = {k: v for k, v in s.items() if k not in ("label", "pool", "iterations", "chunks", "replicas", "steps")}
    kw["fanout"] = [int(x) for x in str(kw["fanout"]).split(",")]
    kw.setdefault("reverse", kw["sample"])
    return native.NativeParams(threads=threads, seed=seed, **kw), s.get("pool", 20), int(s.get("chunks", 8))


def load():
    """Q (int8 codes), sign sketch, gold (n, 15) float ground truth without self, 0-based."""
    Q, _ = encode(str(DEV), "train", THREADS, rounds=PF.get("rotation_rounds", 3))
    sign = native.Sketch(Q, R=1, tau=0.0, threads=THREADS)
    with h5py.File(DEV) as f:
        G = f["allknn/knns"][:, :K + 2].astype(np.int64) - 1
    return Q, sign, drop_self(G)


def load_set(name):
    """(Q, sign sketch, query ids, their float gold) of `dev200k` (all points) or `wiki2m` (10,000 random points)."""
    if name == "dev200k":
        Q, sign, gold = load()
        return Q, sign, np.arange(len(Q)), gold
    Q, _ = encode(str(W2M), "train", THREADS, rounds=PF.get("rotation_rounds", 3))
    with h5py.File(W2M_GOLD) as f:
        return Q, native.Sketch(Q, R=1, tau=0.0, threads=THREADS), f["queries"][:], f["knns"][:].astype(np.int32)


def kmeans_cells(Q, L, m, iters=10, seed=0):
    """Dense's cover, on the int8 codes: L spherical k-means centres (Lloyd on max(200k, 50 L) random points, started
    from random points), then the m nearest centres of every point. iters = 0 leaves flat random leaders.
    Returns the memberships (n, m) and the seconds spent on (centres, assignment)."""
    rng = np.random.default_rng(seed)
    n = len(Q)
    s = np.sort(rng.choice(n, min(n, max(200_000, 50 * L)), replace=False))
    cen = Q[rng.choice(s, L, replace=False)].astype(np.float32)
    cen /= np.linalg.norm(cen, axis=1, keepdims=True)
    t0 = time.perf_counter()
    for _ in range(iters):
        acc = np.zeros_like(cen)
        for b in range(0, len(s), 16384):
            x = Q[s[b:b + 16384]].astype(np.float32)
            a = (x @ cen.T).argmax(1)
            o = np.argsort(a, kind="stable")
            u, first = np.unique(a[o], return_index=True)
            acc[u] += np.add.reduceat(x[o], first, axis=0)
        norm = np.linalg.norm(acc, axis=1, keepdims=True)
        cen = np.where(norm > 0, acc / np.maximum(norm, 1e-9), cen)
    t1 = time.perf_counter()
    M = np.empty((n, m), np.int32)
    for b in range(0, n, 16384):
        S = Q[b:b + 16384].astype(np.float32) @ cen.T
        top = np.argpartition(-S, m - 1, axis=1)[:, :m]            # sorted, so that M[:, :j] is the cover with j < m
        M[b:b + 16384] = np.take_along_axis(top, np.argsort(-np.take_along_axis(S, top, 1), axis=1), 1)
    return M, (t1 - t0, time.perf_counter() - t1)


def fast_kmeans_cells(Q, sign, L, m, iters=3, seed=0, per_centre=50, probe=0):
    """kmeans_cells with RIAYN's own leader routing (Hamming shortlist of 10, exact int8 products) and a Lloyd sample
    of per_centre * L points. Centres are stored as int8 codes. With probe > 0 the centres are grouped into sqrt(L)
    groups (k-means again) and a point only looks at its `probe` closest groups. Returns the same as kmeans_cells."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    s = np.sort(rng.choice(len(Q), min(len(Q), per_centre * L), replace=False))
    cen = Q[rng.choice(s, L, replace=False)]
    if iters:
        x = Q[s]

    def move(cen, x, a):
        o = np.argsort(a, kind="stable")
        u, first = np.unique(a[o], return_index=True)
        for c, b, e in zip(u, first, np.r_[first[1:], len(o)]):
            v = x[o[b:e]].sum(0, dtype=np.int32).astype(np.float32)
            cen[c] = np.clip(np.rint(v * (norm / max(np.linalg.norm(v), 1e-9))), -127, 127)

    def grouped(cen):
        """(centres reordered by group, groups argument of native.assign)"""
        if not probe:
            return cen, None
        T = round(np.sqrt(L))
        tops, sk = cen[rng.choice(L, T, replace=False)], native.Sketch(cen, R=1, tau=0.0, threads=THREADS)
        for _ in range(5):
            a = native.assign(cen, sk, tops, 1, T, None, THREADS)[:, 0]
            move(tops, cen, a)
        a = native.assign(cen, sk, tops, 1, T, None, THREADS)[:, 0]
        return cen[np.argsort(a, kind="stable")], (tops, np.r_[0, np.cumsum(np.bincount(a, minlength=T))], probe)

    norm = np.linalg.norm(Q[s[:1000]].astype(np.float32), axis=1).mean()
    for _ in range(iters):
        cen, g = grouped(cen)
        move(cen, x, native.assign(Q, sign, cen, 1, 10, s, THREADS, g)[:, 0])
    cen, g = grouped(cen)
    t1 = time.perf_counter()
    M = native.assign(Q, sign, cen, m, 10, None, THREADS, g)
    return M, (t1 - t0, time.perf_counter() - t1)


def csr_cells(M, L):
    """Cells (ptr, points) of a membership matrix, for native.leaves."""
    flat = M.ravel()
    o = np.argsort(flat, kind="stable")
    return np.r_[0, np.cumsum(np.bincount(flat, minlength=L))], (o // M.shape[1]).astype(np.int32)


def pairs_per_point(sizes, n):
    sizes = np.asarray(sizes, np.float64)
    return float((sizes * (sizes - 1) / 2).sum() / n)


def drop_self(G):
    keep = G != np.arange(len(G))[:, None]
    order = np.argsort(~keep, axis=1, kind="stable")
    return np.take_along_axis(G, order, 1)[:, :K].astype(np.int32)


def gold8(Q):
    f = CACHE / "dev200k_gold8.npy"
    if not f.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        parts = []
        for s in range(0, len(Q), 20000):
            parts.append(native.exact_sample(Q, np.arange(s, min(len(Q), s + 20000)), K, THREADS)[0])
            print(f"gold8 {s + len(parts[-1])} {time.perf_counter() - t0:.0f}s", flush=True)
        np.save(f, np.concatenate(parts))
    return np.load(f)


def found(P, G):
    """Boolean (n, 15): is each true neighbour G[i, j] in row i of P?"""
    out = np.empty(G.shape, bool)
    for s in range(0, len(G), 20000):
        out[s:s + 20000] = (G[s:s + 20000, :, None] == P[s:s + 20000, None, :]).any(2)
    return out


def mix_seed(a, b):
    """mix_seed of cpp/src/common.hpp."""
    M = (1 << 64) - 1
    z = (((a * 0x100000001B3 + b) & M) ^ 0x9E3779B97F4A7C15) + 0x9E3779B97F4A7C15 & M
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9 & M
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB & M
    return z ^ (z >> 31)


def leaves_of(Q, sign, seed, threads=THREADS, **over):
    """The leaves that native.forest(seed) really uses: it partitions with mix_seed(seed, 7919), while the
    partition_test hook takes its seed as given. Only with threads=1 is the partition the same in every run."""
    p, _, _ = params(mix_seed(seed, 7919), threads, **over)
    return native.partition_test(Q, p, part=sign)


def share_leaf(leaves, G, n):
    """Boolean (n, 15): do i and G[i, j] share at least one leaf? Also returns the mean leaves per point."""
    M = membership(leaves, n)
    return cover(M, np.arange(n), G), (M >= 0).sum(1).mean()


def membership(leaves, n):
    """(n, max copies) leaf ids of every point, padded with -1."""
    pt = np.concatenate(leaves)
    lf = np.repeat(np.arange(len(leaves), dtype=np.int32), [len(x) for x in leaves])
    o = np.argsort(pt, kind="stable")
    pt, lf = pt[o], lf[o]
    cnt = np.bincount(pt, minlength=n)
    slot = np.arange(len(pt)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    M = np.full((n, cnt.max()), -1, np.int32)
    M[pt, slot] = lf
    return M


def cover(M, q, G):
    """Boolean (len(q), 15): does point q[i] share a cell with G[i, j]?"""
    out = np.empty(G.shape, bool)
    for s in range(0, len(q), 5000):
        a, b = M[q[s:s + 5000]][:, None, :, None], M[G[s:s + 5000]][:, :, None, :]
        out[s:s + 5000] = ((a == b) & (a >= 0)).any((2, 3))
    return out


if __name__ == "__main__":
    Q, sign, gold = load()
    g8 = gold8(Q)
    print("int8-exact top-15 vs float gold:", found(g8, gold).mean())
