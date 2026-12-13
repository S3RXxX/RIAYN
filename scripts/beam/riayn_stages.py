"""Run RIAYN (Part 3) once and save its candidate pool at fixed stages, with cumulative times, so beam search can
be tested as a *refinement* step on RIAYN's own graphs (Part 1, construction experiments).

Stages: `forest` (after the random leader forest), `it1`, `it2` (after 1 and 2 full NN-descent iterations of 8
chunks) and `stop` (when the Monte Carlo rule says recall >= 0.8). The setting is `s321c8` from
configs/task1_portfolio.yaml. Times exclude reading; they include encode, sketch and the sample, as RIAYN's own runs.

    python scripts/beam/riayn_stages.py --dataset dev200k|wiki2m [--threads 8]

Writes data/processed/beam/<dataset>_riayn_<stage>.pool (u32 n, u32 P, n*P int32) and
results/beam/<dataset>_riayn_stages.csv.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from riayn import native  # noqa: E402

WORK = ROOT / "data/processed/beam"
RES = ROOT / "results/beam"


def save_pool(path, ids):
    ids = np.ascontiguousarray(ids, dtype=np.int32)
    with open(path, "wb") as f:
        np.array(ids.shape, dtype=np.uint32).tofile(f)
        ids.tofile(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--setting", default="s321c8")
    ap.add_argument("--extra", type=int, default=0,
                    help="keep iterating this many full iterations past the stop, snapshotting each (post1, post2..);"
                         " files then use the tag <dataset>_riaynlong_* so the main snapshots are untouched")
    a = ap.parse_args()
    meta = json.loads((WORK / "datasets.json").read_text())[a.dataset]
    pf = yaml.safe_load((ROOT / "configs/task1_portfolio.yaml").read_text())
    s = next(x for x in pf["settings"] if x["label"] == a.setting)
    T = a.threads

    with h5py.File(meta["h5"], "r") as f:
        X = f["train"][:]
    t0 = time.perf_counter()
    rot = native.Rotation(X.shape[1], rounds=pf.get("rotation_rounds", 1), seed=0)
    Q = np.empty((X.shape[0], rot.L), np.int8)
    for b in range(0, X.shape[0], 65536):
        rot(X[b:b + 65536], out=Q[b:b + 65536], threads=T)
    del X
    sign = native.Sketch(Q, R=1, tau=0.0, threads=T)
    stopper = native.SampleStop(Q, 15, m=pf.get("sample_m", 300), z=pf.get("sample_z", 1.645), seed=7, threads=T,
                                sketch=sign, prefilter=pf.get("sample_prefilter", 0))
    t_index = time.perf_counter() - t0

    kw = {k: v for k, v in s.items() if k not in ("label", "pool", "iterations", "chunks", "replicas", "steps")}
    kw["fanout"] = [int(x) for x in str(kw["fanout"]).split(",")]
    kw.setdefault("reverse", kw.get("sample", 12))
    p = native.NativeParams(threads=T, seed=42, **kw)
    pool = native.new_pool(Q.shape[0], s.get("pool", 20))
    tag = "riaynlong" if a.extra else "riayn"
    rows = []

    def snap(stage, steps):
        el = time.perf_counter() - t0
        est, se = stopper.estimate(pool[0], pool[1])
        save_pool(WORK / f"{a.dataset}_{tag}_{stage}.pool", pool[0])
        rows.append({"dataset": a.dataset, "stage": stage, "steps": steps, "cum_s": round(el, 3),
                     "index_s": round(t_index, 3), "sample_est": round(est, 4), "sample_se": round(se, 4)})
        print(rows[-1], flush=True)
        return time.perf_counter() - el - t0  # time spent writing, excluded from the clock below

    native.forest(Q, pool, p, part=sign, rank=sign)
    pause = snap("forest", 0.0)
    t0 += pause
    chunks, stopped, stop_it = int(s.get("chunks", 8)), False, None
    for it in range(s.get("iterations", 12) + a.extra):
        with native.NNDChunks(Q, pool, p, it, rank=sign) as sess:
            for c in range(chunks):
                sess.join(c / chunks, (c + 1) / chunks)
                steps = it + (c + 1) / chunks
                if not stopped and stopper.ok(pool[0], 0.8, pool[1])[0]:
                    t0 += snap("stop", steps)
                    stopped, stop_it = True, it
        if it + 1 in (1, 2):
            t0 += snap(f"it{it + 1}", float(it + 1))
        if stopped and it > stop_it:
            t0 += snap(f"post{it - stop_it}", float(it + 1))
        if stopped and it >= max(1, stop_it + a.extra):
            break
    RES.mkdir(parents=True, exist_ok=True)
    with open(RES / (f"{a.dataset}_riayn_stages_long.csv" if a.extra else f"{a.dataset}_riayn_stages.csv"),
              "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
