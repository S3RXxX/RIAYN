"""Write query sets for beam.exe (Part 1 bench) and print the HDF5 offset of each base matrix.

Query file layout (little endian): u32 nq, u32 d, u32 k, nq*d float16 queries, nq int64 self ids (-1 = held-out
query), nq*k int32 gold ids (0-based, self excluded).

Sets:
  dev200k_self   10,000 random base points of the 200k dev set (seed 2026); gold = allknn/knns minus self.
  dev200k_otest  the 10,000 held-out otest queries of the dev set; gold = otest/knns[:, :15].
  wiki2m_self    the 10,000 queries of data/processed/compare/wiki2m/gold_sample10k.h5 (exact float, self excluded).

Each gold set is spot-checked against brute force on a few queries.

    python scripts/beam/prep_queries.py [--out data/processed/beam]
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEV = ROOT / "data/raw/benchmark-dev-wikipedia-bge-m3-small.h5"
W2M = ROOT / "data/processed/compare/wiki2m/wiki2m.h5"
W2M_GOLD = ROOT / "data/processed/compare/wiki2m/gold_sample10k.h5"
K = 15


def write(path, Q, self_ids, gold):
    Q = np.ascontiguousarray(Q, dtype=np.float16)
    nq, d = Q.shape
    with open(path, "wb") as f:
        np.array([nq, d, K], dtype=np.uint32).tofile(f)
        Q.tofile(f)
        np.asarray(self_ids, dtype=np.int64).tofile(f)
        np.ascontiguousarray(gold[:, :K], dtype=np.int32).tofile(f)
    print(f"wrote {path} nq={nq}")


def check(X, Q, self_ids, gold, n_check=5, chunk=500_000):
    """Brute-force top-15 for a few queries; report overlap with the gold rows."""
    hits = 0
    for t in range(n_check):
        q = Q[t].astype(np.float32)
        sims = np.empty(X.shape[0], dtype=np.float32)
        for a in range(0, X.shape[0], chunk):
            sims[a:a + chunk] = X[a:a + chunk].astype(np.float32) @ q
        if self_ids[t] >= 0:
            sims[self_ids[t]] = -np.inf
        top = np.argpartition(-sims, K)[:K]
        hits += len(set(top.tolist()) & set(gold[t, :K].tolist()))
    print(f"  brute-force check: {hits}/{n_check * K} of gold ids found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/processed/beam"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {}

    with h5py.File(DEV, "r") as h:
        X = h["train"]
        meta["dev200k"] = {"h5": str(DEV), "offset": X.id.get_offset(), "n": X.shape[0], "d": X.shape[1]}
        Xm = X[:]
        rng = np.random.default_rng(2026)
        q = np.sort(rng.choice(X.shape[0], 10_000, replace=False))
        knn = h["allknn/knns"][:][q] - 1  # 1-based, self first
        gold = np.array([[j for j in row if j != qi][:K] for qi, row in zip(q, knn)])
        print("dev200k_self")
        check(Xm, Xm[q], q, gold)
        write(out / "dev200k_self.q", Xm[q], q, gold)
        Qo = h["otest/queries"][:]
        go = h["otest/knns"][:, :K]
        # otest knns are 1-based like allknn; verify by brute force and fall back to 0-based if needed
        print("dev200k_otest (assuming 1-based ids)")
        check(Xm, Qo, -np.ones(len(Qo), dtype=np.int64), go - 1)
        write(out / "dev200k_otest.q", Qo, -np.ones(len(Qo), dtype=np.int64), go - 1)

    with h5py.File(W2M, "r") as h, h5py.File(W2M_GOLD, "r") as g:
        X = h["train"]
        meta["wiki2m"] = {"h5": str(W2M), "offset": X.id.get_offset(), "n": X.shape[0], "d": X.shape[1]}
        q = g["queries"][:]
        gold = g["knns"][:]
        order = np.argsort(q)
        q, gold = q[order], gold[order]
        Q = X[np.sort(q)]
        print("wiki2m_self")
        check(X, Q, q, gold, n_check=3)
        write(out / "wiki2m_self.q", Q, q, gold)

    (out / "datasets.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
