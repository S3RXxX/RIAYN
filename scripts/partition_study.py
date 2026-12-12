"""Partition-stage study at 2M (RIAYN): leader routing / sampling distributions, honest stop, 10k float gold.

python scripts/partition_study.py <variants.yaml> <out.csv> [--threads 8] [--seeds 42,43]
Each variant = overrides of the base setting. Records partition / leaves / NND seconds, recall after the
forest and at the stop (10k-query gold), and the sample estimate.
"""
import argparse, sys, time
from pathlib import Path
import h5py, numpy as np, pandas as pd, yaml
sys.path.insert(0, str(Path(__file__).parent))
from riayn_task1 import encode
from riayn import native

BASE = dict(fanout="4,2,1", c_leaf=8, shortlist=10, leaf_size=512, min_leaf=32, leader_frac=0.005, max_leaders=1000,
            k_leaf=16, sample=8, gate_z=2.0, pool=20, chunks=8, iterations=12)


def recall(ids, q, gold):
    return float(np.mean([len(set(ids[x][:15]) & set(gold[i])) for i, x in enumerate(q)]) / 15)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variants"); ap.add_argument("out")
    ap.add_argument("--threads", type=int, default=8); ap.add_argument("--seeds", default="42,43")
    ap.add_argument("--data", default="data/processed/compare/wiki2m/wiki2m.h5")
    ap.add_argument("--gold", default="data/processed/compare/wiki2m/gold_sample10k.h5")
    a = ap.parse_args()
    T = a.threads
    Q, _ = encode(a.data, "train", T, rounds=1)
    sign = native.Sketch(Q, R=1, tau=0.0, threads=T)
    stop = native.SampleStop(Q, 15, m=300, z=1.645, seed=7, threads=T, sketch=sign, prefilter=2000)
    with h5py.File(a.gold) as g:
        gq, gold = g["queries"][:], g["knns"][:]
    variants = yaml.safe_load(open(a.variants))
    rows = []
    for v in variants:
        for seed in [int(x) for x in a.seeds.split(",")]:
            s = dict(BASE, **{k: x for k, x in v.items() if k != "label"})
            kw = {k: x for k, x in s.items() if k not in ("pool", "iterations", "chunks")}
            kw["fanout"] = [int(x) for x in str(kw["fanout"]).split(",")]
            kw.setdefault("reverse", kw["sample"])
            p = native.NativeParams(threads=T, seed=seed, **kw)
            pool = native.new_pool(len(Q), s["pool"])
            t0 = time.perf_counter()
            st = native.forest(Q, pool, p, part=sign, rank=sign)
            t_forest = time.perf_counter() - t0
            r_forest = recall(pool[0], gq, gold)
            t_forest_eval = time.perf_counter()
            steps, t_nnd, done = 0.0, 0.0, False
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
            row = dict(label=v["label"], seed=seed, partition_s=st["seconds_partition"], leaves_s=st["seconds_leaves"],
                       forest_s=t_forest, copies=st["leaf_points"] / len(Q), recall_forest=r_forest, nnd_s=t_nnd,
                       steps=steps, total_s=t_forest + t_nnd, recall=recall(pool[0], gq, gold), est=est)
            rows.append(row)
            print(" ".join(f"{k}={x:.3f}" if isinstance(x, float) else f"{k}={x}" for k, x in row.items()), flush=True)
            pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
