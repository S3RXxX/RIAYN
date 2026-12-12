"""Score result files of any Task 1 method against data/processed/compare/<name>/gold_sample.h5.

Recall@15 on the sampled queries (self excluded, 0- or 1-based ids detected), plus the file's
buildtime/querytime attributes. Prints one row per file and the fastest file with recall >= 0.8.

    python scripts/eval_compare.py <gold_sample.h5> <result files or dirs>...
"""
import sys
from pathlib import Path

import h5py
import numpy as np


def attr(f, key):
    v = f.attrs.get(key)
    if isinstance(v, (bytes, np.bytes_)):
        return v.decode()
    if isinstance(v, np.ndarray):
        v = v.ravel()[0]
    return v


def main():
    gold_path, rest = sys.argv[1], sys.argv[2:]
    with h5py.File(gold_path, "r") as g:
        q, gold = g["queries"][:], g["knns"][:]
    K = gold.shape[1]
    files = []
    for r in rest:
        p = Path(r)
        files += sorted(p.rglob("*.h5")) if p.is_dir() else [p]
    rows = []
    for fp in files:
        with h5py.File(fp, "r") as f:
            if "knns" not in f:
                continue
            knns = f["knns"]
            n = knns.shape[0]
            sub = knns[np.sort(q)][np.argsort(np.argsort(q))].astype(np.int64)
            base = 1 if (knns[:min(n, 1000)].min() >= 1) else 0
            sub -= base
            hits = 0
            for r_, qi in enumerate(q):
                nb = [x for x in sub[r_] if x != qi][:K]
                hits += len(set(nb) & set(gold[r_].tolist()))
            rec = hits / (len(q) * K)
            bt, qt = float(attr(f, "buildtime") or np.nan), float(attr(f, "querytime") or np.nan)
            rows.append((fp.name, attr(f, "algo"), rec, bt, qt, bt + qt))
    rows.sort(key=lambda r: r[5])
    print(f"{'file':60s} {'algo':18s} {'recall':>7s} {'build':>8s} {'query':>8s} {'total':>8s}")
    for r in rows:
        print(f"{r[0][:60]:60s} {str(r[1])[:18]:18s} {r[2]:7.4f} {r[3]:8.2f} {r[4]:8.2f} {r[5]:8.2f}")
    ok = [r for r in rows if r[2] >= 0.8]
    if ok:
        b = ok[0]
        print(f"\nfastest with recall >= 0.8: {b[0]} ({b[1]}) total {b[5]:.2f}s recall {b[2]:.4f}")


if __name__ == "__main__":
    main()
