"""RIAYN as a SISAP Task 1 submission: one index, a portfolio of settings, one result file per setting.

Same protocol as the winner's engine, so timings compare 1:1:
  buildtime = read + rotate/int8-encode + sign sketch + Monte Carlo sample (shared by all settings)
  querytime = graph construction of one setting (forest + NN-descent until the sample rule says 0.8)
Result files: knns (n, k+1) int32 1-based with self first, dists (n, k+1) float32 = 1 - dot,
attributes algo/dataset/task/params/buildtime/querytime. No ground truth is read.

    python scripts/riayn_task1.py --input X.h5 --config config.json --output outdir \
        [--portfolio configs/task1_portfolio.yaml] [--threads 8]
"""
import argparse
import json
import os
import time
from pathlib import Path

import h5py
import numpy as np
import yaml

from riayn import native


def encode(path: str, group: str, threads: int, block: int = 65536, rounds: int = 3):
    with h5py.File(path, "r") as f:
        ds = f[group]
        n, d = ds.shape
        rot = native.Rotation(d, rounds=rounds, seed=0)
        Q = np.empty((n, rot.L), np.int8)
        buf = np.empty((block, d), ds.dtype)
        for s in range(0, n, block):
            e = min(n, s + block)
            ds.read_direct(buf, np.s_[s:e], np.s_[0:e - s])
            rot(buf[:e - s], out=Q[s:e], threads=threads)
    return Q, rot.qscale


def run_setting(Q, part, stopper, s: dict, k: int, threads: int, seed: int):
    kw = {key: v for key, v in s.items() if key not in ("label", "pool", "iterations", "chunks", "replicas", "steps")}
    if "fanout" in kw:
        kw["fanout"] = [int(x) for x in str(kw["fanout"]).split(",")]
    kw.setdefault("reverse", kw.get("sample", 12))
    p = native.NativeParams(threads=threads, seed=seed, **kw)
    pool = native.new_pool(Q.shape[0], s.get("pool", 20))
    for rep in range(s.get("replicas", 1)):
        native.forest(Q, pool, native.NativeParams(threads=threads, seed=seed + 1000 * rep, **kw), part=part, rank=part)
    chunks, done, steps = int(s.get("chunks", 4)), False, 0.0
    fixed = s.get("steps")   # leaderboard protocol: a fixed number of iterations, no run-time stop
    for it in range(s.get("iterations", 10)):
        with native.NNDChunks(Q, pool, p, it, rank=part) as sess:
            for c in range(chunks):
                sess.join(c / chunks, (c + 1) / chunks)
                steps = it + (c + 1) / chunks
                if (fixed is not None and steps >= fixed - 1e-9) or (fixed is None and stopper.ok(pool[0], 0.8, pool[1])[0]):
                    done = True
                    break
        if done:
            break
    return pool, steps


def run_scheduled(Q, part, stopper, s: dict, k: int, threads: int, seed: int, log=None):
    """Monte Carlo scheduler (RIAYN): grow the forest only while it pays.

    Start from a small random tree (``fanout``), then at every iteration boundary choose between one more
    random tree (``tree_fanout``, new random leaders) and one more NN-descent iteration (``chunks`` random
    chunks, sample-rule check after each), by the recall gained per second each action last achieved on
    the Monte Carlo sample (paired per-point differences). A not-yet-tried action is tried once.
    """
    kw = {key: v for key, v in s.items() if key not in ("label", "pool", "iterations", "chunks", "replicas", "steps",
                                                        "schedule", "tree_fanout", "max_trees")}
    fan = lambda f: [int(x) for x in str(f).split(",")]
    kw["fanout"] = fan(kw["fanout"])
    kw.setdefault("reverse", kw.get("sample", 12))
    p = native.NativeParams(threads=threads, seed=seed, **kw)
    pool = native.new_pool(Q.shape[0], s.get("pool", 20))
    native.forest(Q, pool, p, part=part, rank=part)
    per = stopper.per_point(pool[0])
    chunks, it, trees = int(s.get("chunks", 8)), 0, 1
    rate = {"tree": None, "nnd": None}
    actions = []
    while it < s.get("iterations", 12):
        want_tree = trees < s.get("max_trees", 6) and (rate["tree"] is None and rate["nnd"] is not None
                                                        or (rate["tree"] or -1) > (rate["nnd"] or 0))
        if want_tree:
            tkw = dict(kw, fanout=fan(s.get("tree_fanout", "2,1")))
            t0 = time.perf_counter()
            native.forest(Q, pool, native.NativeParams(threads=threads, seed=seed + 7919 * trees, **tkw), part=part,
                          rank=part)
            dt = time.perf_counter() - t0
            now = stopper.per_point(pool[0])
            rate["tree"] = float((now - per).mean() / dt)
            per = now
            trees += 1
            actions.append("T")
            if stopper.ok(pool[0], 0.8, pool[1])[0]:
                return pool, it, actions
            continue
        gain, dt_sum, done = 0.0, 0.0, False
        with native.NNDChunks(Q, pool, p, it, rank=part) as sess:
            for c in range(chunks):
                t0 = time.perf_counter()
                sess.join(c / chunks, (c + 1) / chunks)
                dt_sum += time.perf_counter() - t0
                now = stopper.per_point(pool[0])
                gain += float((now - per).mean())
                per = now
                if stopper.ok(pool[0], 0.8, pool[1])[0]:
                    done = True
                    break
        rate["nnd"] = gain / max(dt_sum, 1e-9)
        actions.append("N" if not done else f"N{c + 1}/{chunks}")
        it += 1
        if done:
            break
    return pool, it, actions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--portfolio", default=str(Path(__file__).resolve().parents[1] / "configs/task1_portfolio.yaml"))
    ap.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "0") or 0))
    ap.add_argument("--only", default=None, help="comma-separated labels to run")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    k = int(cfg.get("k", 15))
    pf = yaml.safe_load(Path(a.portfolio).read_text())
    settings = pf["settings"]
    if a.only:
        settings = [s for s in settings if s["label"] in a.only.split(",")]
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    Q, rot_qscale = encode(a.input, cfg.get("data", "train"), a.threads, rounds=pf.get("rotation_rounds", 3))
    sign = native.Sketch(Q, R=1, tau=0.0, threads=a.threads)
    stopper = None
    if any(s.get("steps") is None for s in settings):   # the sample is only built if some setting stops by it
        stopper = native.SampleStop(Q, k, m=pf.get("sample_m", 300), z=pf.get("sample_z", 1.645), seed=7,
                                    threads=a.threads, sketch=sign, prefilter=pf.get("sample_prefilter", 0))
    buildtime = time.perf_counter() - t0
    print(f"INDEX n={Q.shape[0]} buildtime={buildtime:.2f}s (sample {stopper.seconds if stopper else 0:.2f}s)", flush=True)

    for s in settings:
        t1 = time.perf_counter()
        if s.get("schedule"):
            pool, steps, actions = run_scheduled(Q, sign, stopper, s, k, a.threads, seed=42)
            print(f"  schedule: {' '.join(actions)}", flush=True)
        else:
            pool, steps = run_setting(Q, sign, stopper, s, k, a.threads, seed=42)
        querytime = time.perf_counter() - t1
        est, se = stopper.estimate(pool[0], pool[1]) if stopper else (float("nan"), float("nan"))
        n = Q.shape[0]
        knns = np.concatenate([np.arange(n, dtype=np.int32)[:, None], pool[0][:, :k]], axis=1) + 1
        # pool sims are raw int8 dot products of the rotated codes: scale back to cosine for the dists
        sc = rot_qscale ** 2
        dists = 1.0 - np.concatenate([np.ones((n, 1), np.float32), pool[1][:, :k] * sc], axis=1)
        params = json.dumps({key: v for key, v in s.items()})
        with h5py.File(out / f"riayn-{cfg['dataset_name']}-{s['label']}.h5", "w") as h:
            h["knns"] = knns
            h["dists"] = dists.astype(np.float32)
            for key, v in (("algo", "RIAYN"), ("dataset", cfg["dataset_name"]), ("task", "task1"), ("params", params)):
                h.attrs[key] = v
            h.attrs["buildtime"] = buildtime
            h.attrs["querytime"] = querytime
        print(f"CONFIG {s['label']} querytime={querytime:.2f}s iterations={steps:.2f} sample_recall={est:.4f}+-{se:.4f}",
              flush=True)


if __name__ == "__main__":
    main()
