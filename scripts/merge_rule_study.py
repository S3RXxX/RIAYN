"""Small buckets of the leader forest: nearest-leader merge (default) against inverse-size random merge.

    python scripts/merge_rule_study.py trace <out_prefix> --scale dev200k --seeds 42-51
    python scripts/merge_rule_study.py run   <out_prefix> --scale dev200k --seeds 42-51

trace: how often merging happens, per depth, and the leaf sizes (not timed). Writes <out_prefix>_trace.csv (one row
       per seed, rule and depth) and <out_prefix>_leaves.csv (one row per seed and rule).
run:   timings and recall through NN-descent. Writes <out_prefix>_runs.csv. Rules are paired by seed and their order
       rotates from seed to seed. ``nearest_again`` repeats the baseline with the same seed: its difference to
       ``nearest`` is the noise floor (threads make node order, hence deeper leaders, vary between equal runs).

Setting: the report's forest (BASE). Recall is measured against the gold standard after the forest and after every
1/8 iteration; that evaluation is not timed. Each run goes on until the Monte Carlo rule stops it (``*_stop``) and
the gold recall has passed 0.8 (``t80`` / ``steps80``: linear interpolation between the two nearest checks).
"""
import argparse
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from partition_study import BASE
from riayn_task1 import encode
from riayn import native

SCALES = {"dev200k": ("raw/benchmark-dev-wikipedia-bge-m3-small.h5", None),
          "wiki2m": ("processed/compare/wiki2m/wiki2m.h5", "processed/compare/wiki2m/gold_sample10k.h5")}
RULES = {"nearest": "nearest", "nearest_again": "nearest", "inverse": "inverse", "inverse_bucket": "inverse_bucket"}


def load(a):
    data, gold = SCALES[a.scale]
    Q, _ = encode(str(a.data / data), "train", a.threads, rounds=1)
    if gold is None:
        with h5py.File(a.data / data) as f:
            G = f["allknn/knns"][:, :16].astype(np.int64) - 1   # 1-based, the point itself first
        q = np.arange(len(G))
        assert (G[:, 0] == q).mean() > 0.99
        return Q, q, G[:, 1:]
    with h5py.File(a.data / gold) as f:
        return Q, f["queries"][:], f["knns"][:]


def recall(ids, q, gold):
    return float((ids[q, :15][:, :, None] == gold[:, None, :]).any(2).mean())


def params(a, seed, rule):
    kw = {k: x for k, x in BASE.items() if k not in ("pool", "iterations", "chunks")}
    kw.update(fanout=[int(x) for x in BASE["fanout"].split(",")], reverse=BASE["sample"], min_leaf=a.min_leaf)
    return native.NativeParams(threads=a.threads, seed=seed, merge_rule=RULES[rule], **kw)


def trace(a, Q, sign):
    rows, leaves = [], []
    for seed in a.seeds:
        for rule in a.rules:
            key = dict(scale=a.scale, min_leaf=a.min_leaf, seed=seed, rule=rule)
            tr, size = native.partition_trace(Q, params(a, seed, rule), part=sign)
            rows += [dict(key, **r) for r in tr]
            leaves.append(dict(key, leaves=len(size), max_depth=tr[-1]["depth"], copies=size.sum() / len(Q),
                               mean=size.mean(), std=size.std(), min=size.min(),
                               **{f"p{p}": np.percentile(size, p) for p in (5, 25, 50, 75, 95)}, max=size.max(),
                               pairs_per_point=(size.astype(float) * (size - 1) / 2).sum() / len(Q)))
    pd.DataFrame(rows).to_csv(f"{a.out}_trace.csv", index=False)
    L = pd.DataFrame(leaves)
    L.to_csv(f"{a.out}_leaves.csv", index=False)
    print(pd.DataFrame(rows).groupby(["rule", "depth"]).mean(numeric_only=True).drop(columns=["min_leaf", "seed"])
          .round(1).to_string())
    print(L.groupby("rule").mean(numeric_only=True).drop(columns=["min_leaf", "seed"]).round(3).T.to_string())


def one_run(a, Q, sign, stop, gq, gold, seed, rule):
    p = params(a, seed, rule)
    pool = native.new_pool(len(Q), BASE["pool"])
    for x in pool:
        x[:] = x[0, 0]          # touch the pages before the clock starts
    t0 = time.perf_counter()
    st = native.forest(Q, pool, p, part=sign, rank=sign)
    t = t_forest = time.perf_counter() - t0
    r = recall(pool[0], gq, gold)
    out = dict(partition_s=st["seconds_partition"], leaves_s=st["seconds_leaves"], forest_s=t_forest,
               n_leaves=st["n_leaves"], copies=st["leaf_points"] / len(Q), hamming=st["hamming"], recall_forest=r)
    last, hit, stopped, n = (t, 0.0, r), None, None, BASE["chunks"]
    for it in range(BASE["iterations"]):
        t0 = time.perf_counter()
        with native.NNDChunks(Q, pool, p, it, rank=sign) as sess:
            for c in range(n):
                sess.join(c / n, (c + 1) / n)
                ok, _, _ = stop.ok(pool[0], 0.8, pool[1])
                t += time.perf_counter() - t0
                r, steps = recall(pool[0], gq, gold), it + (c + 1) / n
                if hit is None and r >= 0.8:
                    w = (0.8 - last[2]) / (r - last[2])
                    hit = dict(t80=last[0] + w * (t - last[0]), steps80=last[1] + w * (steps - last[1]))
                if stopped is None and ok:
                    stopped = dict(t_stop=t, steps_stop=steps, recall_stop=r)
                if hit and stopped:
                    return dict(out, **hit, **stopped)
                last = (t, steps, r)
                t0 = time.perf_counter()
    raise RuntimeError("0.8 not reached")


def run(a, Q, sign, gq, gold):
    stop = native.SampleStop(Q, 15, m=300, z=1.645, seed=7, threads=a.threads, sketch=sign, prefilter=2000)
    one_run(a, Q, sign, stop, gq, gold, 1, "nearest")     # warm-up, discarded
    rows = []
    for i, seed in enumerate(a.seeds):
        for j in range(len(a.rules)):
            rule = a.rules[(i + j) % len(a.rules)]
            rows.append(dict(scale=a.scale, min_leaf=a.min_leaf, threads=a.threads, seed=seed, rule=rule, order=j,
                             **one_run(a, Q, sign, stop, gq, gold, seed, rule)))
            pd.DataFrame(rows).to_csv(f"{a.out}_runs.csv", index=False)
            x = rows[-1]
            print(seed, rule, " ".join(f"{k}={x[k]:.4f}" for k in ("partition_s", "leaves_s", "recall_forest", "t80",
                                                                  "steps80", "t_stop", "recall_stop")), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["trace", "run"])
    ap.add_argument("out")
    ap.add_argument("--scale", choices=SCALES, default="dev200k")
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--seeds", default="42-46", help="first-last")
    ap.add_argument("--rules", default="nearest,inverse,nearest_again,inverse_bucket")
    ap.add_argument("--min-leaf", type=int, default=BASE["min_leaf"])
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-"))
    a.seeds, a.rules = range(lo, hi + 1), a.rules.split(",")
    Q, gq, gold = load(a)
    sign = native.Sketch(Q, R=1, tau=0.0, threads=a.threads)
    if a.mode == "trace":
        a.rules = [r for r in a.rules if r != "nearest_again"]
        trace(a, Q, sign)
    else:
        run(a, Q, sign, gq, gold)


if __name__ == "__main__":
    main()
