"""Memory reordering study at 2M (RIAYN): relabel points so near points are adjacent in memory, run the
unchanged pipeline (base s421c8, honest stop) on the permuted int8 codes, map ids back, score on 10k gold.

Orderings: none | lsh (sort by the first 32 sketch bits) | leaf (leaves of one cheap fanout-1 random tree,
concatenated) | leaf2 (as leaf, leaves of each root child sorted by a second tree... = plain leaf order).
python scripts/reorder_study.py <out.csv> [--orders none,lsh,leaf,none] [--seeds 42,43]
"""
import argparse, sys, time
from pathlib import Path
import h5py, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from riayn_task1 import encode
from riayn import native
from partition_study import BASE, recall


def ordering(kind, Q, sign, T, seed):
    t0 = time.perf_counter()
    if kind == "none":
        perm = np.arange(len(Q))
    elif kind == "lsh":
        bits = sign.bits()[:, 0, 0]   # first 64 sketch bits of every point
        perm = np.argsort(bits >> np.uint64(32), kind="stable")
    elif kind.startswith("leaf"):
        p = native.NativeParams(threads=T, seed=seed, fanout=[1], shortlist=10, leaf_size=int(kind[4:] or 512),
                                min_leaf=32, leader_frac=0.005, max_leaders=1000)
        leaves = native.partition_test(Q, p, part=sign, cap_factor=2)
        perm = np.concatenate(leaves)
    else:
        raise ValueError(kind)
    return perm.astype(np.int64), time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--orders", default="none,lsh,leaf,leaf2048,none")
    ap.add_argument("--seeds", default="42,43"); ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    T = a.threads
    Q0, _ = encode("data/processed/compare/wiki2m/wiki2m.h5", "train", T, rounds=1)
    sign0 = native.Sketch(Q0, R=1, tau=0.0, threads=T)
    with h5py.File("data/processed/compare/wiki2m/gold_sample10k.h5") as g:
        gq, gold = g["queries"][:], g["knns"][:]
    rows = []
    for kind in a.orders.split(","):
        perm, t_order = ordering(kind, Q0, sign0, T, 99)
        assert len(np.unique(perm)) == len(Q0)
        t0 = time.perf_counter()
        Q = Q0[perm] if kind != "none" else Q0
        t_perm = time.perf_counter() - t0
        sign = native.Sketch(Q, R=1, tau=0.0, threads=T) if kind != "none" else sign0
        stop = native.SampleStop(Q, 15, m=300, z=1.645, seed=7, threads=T, sketch=sign, prefilter=2000)
        inv = np.empty_like(perm); inv[perm] = np.arange(len(perm))
        for seed in [int(x) for x in a.seeds.split(",")]:
            s = dict(BASE)
            kw = {k: x for k, x in s.items() if k not in ("pool", "iterations", "chunks")}
            kw["fanout"] = [int(x) for x in str(kw["fanout"]).split(",")]
            kw.setdefault("reverse", kw["sample"])
            p = native.NativeParams(threads=T, seed=seed, **kw)
            pool = native.new_pool(len(Q), s["pool"])
            t0 = time.perf_counter()
            st = native.forest(Q, pool, p, part=sign, rank=sign)
            t_forest = time.perf_counter() - t0
            t_nnd, steps, done = 0.0, 0.0, False
            for it in range(s["iterations"]):
                with native.NNDChunks(Q, pool, p, it, rank=sign) as sess:
                    for c in range(s["chunks"]):
                        t1 = time.perf_counter()
                        sess.join(c / s["chunks"], (c + 1) / s["chunks"])
                        ok, est, se = stop.ok(pool[0], 0.8, pool[1])
                        t_nnd += time.perf_counter() - t1
                        steps = it + (c + 1) / s["chunks"]
                        if ok:
                            done = True
                            break
                if done:
                    break
            ids = perm[np.maximum(pool[0][inv[gq]], 0)]          # rows of the gold queries, original ids
            r = float(np.mean([len(set(ids[i][:15]) & set(gold[i])) for i in range(len(gq))]) / 15)
            row = dict(order=kind, seed=seed, order_s=t_order, perm_s=t_perm, partition_s=st["seconds_partition"],
                       leaves_s=st["seconds_leaves"], nnd_s=t_nnd, steps=steps,
                       total_s=t_forest + t_nnd, total_with_reorder_s=t_forest + t_nnd + t_order + t_perm, recall=r)
            rows.append(row)
            print(" ".join(f"{k}={x:.3f}" if isinstance(x, float) else f"{k}={x}" for k, x in row.items()), flush=True)
            pd.DataFrame(rows).to_csv(a.out, index=False)
        sign.close() if kind != "none" else None
        del Q


if __name__ == "__main__":
    main()
