"""Shared input for the same-machine comparison with the top-2 Task 1 entries.

Writes data/processed/compare/<name>/<name>.h5 (``train``: a uniform random subset of the full
Wikipedia set, float16, original order kept), config.json in the SISAP/TIRA layout, and
gold_sample.h5: exact float32 top-k (dot product, self excluded) of ``n_gold`` random query rows,
used to score every method's output the same way (recall on the sample, se ~ 0.004).

    python scripts/make_compare_subset.py [n] [name] [n_gold]
"""
import json
import sys
import time

import h5py
import numpy as np

from riayn.utils.config import PROJECT_ROOT

n = int(sys.argv[1]) if len(sys.argv) > 1 else 2_000_000
name = sys.argv[2] if len(sys.argv) > 2 else "wiki2m"
n_gold = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
K = 15
src = PROJECT_ROOT / "data/raw/benchmark-dev-wikipedia-bge-m3.h5"
out = PROJECT_ROOT / "data/processed/compare" / name
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(2026)

t0 = time.perf_counter()
with h5py.File(src, "r") as f:
    N, d = f["train"].shape
    keep = np.sort(rng.choice(N, size=n, replace=False))
    done = False
    if (out / f"{name}.h5").exists():      # an earlier run already wrote exactly these rows (e.g. it died in the gold)
        with h5py.File(out / f"{name}.h5", "r") as g:
            done = bool(g.attrs.get("complete", False)) and np.array_equal(g["source_rows"][:], keep)
    if not done:
        with h5py.File(out / f"{name}.h5", "w") as g:
            dst = g.create_dataset("train", shape=(n, d), dtype=np.float16)
            g.attrs["source"] = src.name
            g.create_dataset("source_rows", data=keep.astype(np.int64))
            B, w = 1 << 18, 0
            for s in range(0, N, B):
                e = min(N, s + B)
                sel = keep[(keep >= s) & (keep < e)] - s
                if len(sel):
                    dst[w:w + len(sel)] = f["train"][s:e][sel]
                    w += len(sel)
            assert w == n
            g.attrs["complete"] = True
print(f"subset {n} x {d} written in {time.perf_counter() - t0:.1f}s")

(out / "config.json").write_text(json.dumps({"task": "task1", "data": "train", "k": K, "dataset_name": name,
                                             "filename": f"{name}.h5"}, indent=2))

t0 = time.perf_counter()
with h5py.File(out / f"{name}.h5", "r") as g:
    q_ids = np.sort(rng.choice(n, size=n_gold, replace=False))
    Q = g["train"][q_ids].astype(np.float32)
    best_s = np.full((n_gold, K + 1), -np.inf, np.float32)
    best_i = np.full((n_gold, K + 1), -1, np.int64)
    B = min(1 << 16, 100_000_000 // n_gold)   # keeps the score blocks under ~3 GB
    for s in range(0, n, B):
        X = g["train"][s:min(n, s + B)].astype(np.float32)
        S = Q @ X.T
        cand_s = np.concatenate([best_s, S], axis=1)
        cand_i = np.concatenate([best_i, np.broadcast_to(np.arange(s, s + len(X)), S.shape)], axis=1)
        top = np.argpartition(-cand_s, K, axis=1)[:, :K + 1]
        best_s = np.take_along_axis(cand_s, top, 1)
        best_i = np.take_along_axis(cand_i, top, 1)
order = np.argsort(-best_s, axis=1)
best_s, best_i = np.take_along_axis(best_s, order, 1), np.take_along_axis(best_i, order, 1)
gold = np.empty((n_gold, K), np.int64)
gsim = np.empty((n_gold, K), np.float32)
for r in range(n_gold):
    m = best_i[r] != q_ids[r]
    gold[r], gsim[r] = best_i[r][m][:K], best_s[r][m][:K]
with h5py.File(out / "gold_sample.h5", "w") as h:
    h["queries"] = q_ids
    h["knns"] = gold
    h["sims"] = gsim
print(f"gold for {n_gold} queries in {time.perf_counter() - t0:.1f}s -> {out}")
