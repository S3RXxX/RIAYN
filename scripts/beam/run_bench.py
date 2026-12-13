"""Part 1 benchmark runner: every search strategy on a fixed graph, one process per (dataset, graph, query set).

    python scripts/beam/run_bench.py --dataset dev200k --graph hnsw --qset self [--threads 8] [--reps 3]
    python scripts/beam/run_bench.py --dataset wiki2m  --graph hnsw --qset self

Needs: scripts/beam/build/bin/beam.exe (cmake, see README), data/processed/beam/<dataset>.json from
prep_queries.py, and the graph data/processed/beam/<dataset>_<graph>.bgr (built with `beam build`, see README).
Appends rows to results/beam/<dataset>_<graph>_<qset>.csv. The baseline is run first and last (laptop heat drift).
A second process repeats the baseline and the best cheap-first strategy on a BFS-reordered copy (memory layout).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "scripts/beam/build/bin/beam.exe"
WORK = ROOT / "data/processed/beam"
OUT = ROOT / "results/beam"

L_SWEEP = "16,20,24,32,48,64,96,128"
L_WIDE = "L=16/24/32/48/64/96/128/192/256/384/512"   # for the 1-bit traversal, which needs wide beams
PATIENCE = [4, 6, 8, 12, 16, 24, 32, 48, 64]

STRATEGIES = [
    # baseline: HNSW hierarchy (or Vamana's medoid), fixed beam L, exact float16 products
    "name=base,mode=exact,entry=hier",
    # entry-point selection
    "name=entry_medoid,mode=exact,entry=medoid",
    "name=entry_rand1,mode=exact,entry=random,nentry=1",
    "name=entry_rand8,mode=exact,entry=random,nentry=8",
    "name=entry_pivot1,mode=exact,entry=pivot,nentry=1",
    "name=entry_pivot8,mode=exact,entry=pivot,nentry=8",
    # termination: patience rule on a wide beam (L = 256)
    *[f"name=term_pat{p},mode=exact,entry=hier,patience={p},L=256" for p in PATIENCE],
    # cheap-first pruning: 1-bit Hamming gate before the exact product (RIAYN-style), slack z residual sds
    *[f"name=gate_z{z},mode=gate,entry=hier,z={z}" for z in (0, 0.5, 1, 2)],
    # two-stage: traverse on int8 codes / on 1-bit estimates, exact re-rank of the final beam
    "name=int8_rerank,mode=int8,entry=hier",
    "name=gate8_z1,mode=gate8,entry=hier,z=1",
    "name=gate8_z0.5,mode=gate8,entry=hier,z=0.5",
    f"name=bit_rerank,mode=bit,entry=hier,{L_WIDE}",
    # memory: no software prefetch
    "name=noprefetch,mode=exact,entry=hier,prefetch=0",
    # baseline again (drift check)
    "name=base_end,mode=exact,entry=hier",
]
# stochastic beam search (Part 1, "randomness" study): Gumbel retention (Kool et al.), Gumbel-softmax expansion
# order, random out-edge subsampling; on exact and on the gate8 cascade. Baseline first and last.
STOCH = [
    "name=base,mode=exact,entry=hier",
    "name=gate8_z1,mode=gate8,entry=hier,z=1",
    *[f"name=keep{t},mode=exact,entry=hier,keep_tau={t}" for t in (0.005, 0.01, 0.02, 0.05)],
    *[f"name=sel{t},mode=exact,entry=hier,sel_tau={t}" for t in (0.005, 0.01, 0.02, 0.05)],
    *[f"name=drop{p},mode=exact,entry=hier,drop={p}" for p in (0.1, 0.25, 0.5)],
    *[f"name=gate8_keep{t},mode=gate8,entry=hier,z=1,keep_tau={t}" for t in (0.01, 0.02)],
    *[f"name=gate8_sel{t},mode=gate8,entry=hier,z=1,sel_tau={t}" for t in (0.01, 0.02)],
    *[f"name=gate8_drop{p},mode=gate8,entry=hier,z=1,drop={p}" for p in (0.1, 0.25)],
    "name=base_end,mode=exact,entry=hier",
]
REORDER = ["name=reorder_base,mode=exact,entry=hier", "name=reorder_gate_z1,mode=gate,entry=hier,z=1",
           "name=reorder_gate8_z1,mode=gate8,entry=hier,z=1"]


def run(dataset, graph, qset, strats, threads, reps, reorder, log, suffix="", exe=EXE):
    meta = json.loads((WORK / "datasets.json").read_text())[dataset]
    out = OUT / f"{dataset}_{graph}_{qset}{suffix}.csv"
    cmd = [str(exe), "search", "--h5", meta["h5"], "--offset", str(meta["offset"]), "--n", str(meta["n"]),
           "--d", str(meta["d"]), "--graph", str(WORK / f"{dataset}_{graph}.bgr"),
           "--queries", str(WORK / f"{dataset}_{qset}.q"), "--out", str(out), "--dataset", dataset,
           "--gname", graph, "--qset", qset, "--threads", str(threads), "--reps", str(reps), "--L", L_SWEEP,
           "--reorder", "1" if reorder else "0"]
    for s in strats:
        cmd += ["--strat", s]
    print(" ".join(cmd), file=log, flush=True)
    r = subprocess.run(cmd, stdout=log, stderr=log)
    if r.returncode:
        sys.exit(f"beam.exe failed ({r.returncode})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--graph", required=True)
    ap.add_argument("--qset", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--no-reorder", action="store_true")
    ap.add_argument("--set", default="main", choices=["main", "stoch"])
    ap.add_argument("--exe", default=str(EXE))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.set == "stoch":
        with open(OUT / f"{a.dataset}_{a.graph}_{a.qset}_stoch.log", "a") as log:
            run(a.dataset, a.graph, a.qset, STOCH, a.threads, a.reps, False, log, suffix="_stoch", exe=a.exe)
        return
    with open(OUT / f"{a.dataset}_{a.graph}_{a.qset}.log", "a") as log:
        run(a.dataset, a.graph, a.qset, STRATEGIES, a.threads, a.reps, False, log)
        if not a.no_reorder:
            run(a.dataset, a.graph, a.qset, REORDER, a.threads, a.reps, True, log)


if __name__ == "__main__":
    main()
