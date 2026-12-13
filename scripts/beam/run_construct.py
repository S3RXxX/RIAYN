"""Beam search for kNN-graph construction (Task 1), deterministic and stochastic.

Two experiments, both on all n points with 8 threads, recall@15 on the 10k gold queries:

  refine  RIAYN's own pool after a given stage (riayn_stages.py) becomes a kNN graph (forward + reverse edges,
          R = 40). Every point runs a beam search seeded with its current neighbours (the point itself
          excluded) and keeps the best kout = 20. Repeated for `rounds` rounds (Jacobi style: each round
          reads the previous round's graph).
  allknn  "Build an index, then query every point": the HNSW graph, entry from its hierarchy, one round.
          Add the HNSW build time (results/beam/builds.csv) for the total.

    python scripts/beam/run_construct.py --dataset dev200k --exp refine --stage forest
    python scripts/beam/run_construct.py --dataset dev200k --exp allknn

Appends to results/beam/<dataset>_construct.csv.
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

DET = ["name=exact,mode=exact", "name=gate8_z1,mode=gate8,z=1", "name=gate8_z2,mode=gate8,z=2"]
STOCH = [
    *[f"name=gate8_keep{t},mode=gate8,z=1,keep_tau={t}" for t in (0.005, 0.01, 0.02)],
    *[f"name=gate8_sel{t},mode=gate8,z=1,sel_tau={t}" for t in (0.005, 0.01, 0.02)],
    *[f"name=gate8_drop{p},mode=gate8,z=1,drop={p}" for p in (0.1, 0.25, 0.5)],
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--exp", choices=["refine", "allknn"], required=True)
    ap.add_argument("--stage", default="forest")
    ap.add_argument("--pool_tag", default="riayn", help="riaynlong: pools of riayn_stages.py --extra")
    ap.add_argument("--L", default="16,24,32")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--strats", default="all", choices=["all", "det", "stoch", "quick"])
    ap.add_argument("--exe", default=str(EXE))
    a = ap.parse_args()
    meta = json.loads((WORK / "datasets.json").read_text())[a.dataset]
    qset = "self"
    base = [a.exe, "construct", "--h5", meta["h5"], "--offset", str(meta["offset"]), "--n", str(meta["n"]),
            "--d", str(meta["d"]), "--queries", str(WORK / f"{a.dataset}_{qset}.q"),
            "--out", str(OUT / f"{a.dataset}_construct.csv"), "--dataset", a.dataset, "--qset", qset,
            "--threads", str(a.threads), "--L", a.L, "--R", "40", "--kout", "20"]
    strats = {"all": DET + STOCH, "det": DET, "stoch": STOCH,
              "quick": ["name=gate8_z1,mode=gate8,z=1", STOCH[1], STOCH[4], STOCH[7]]}[a.strats]
    if a.exp == "refine":
        cmd = base + ["--init_kind", "pool", "--init", str(WORK / f"{a.dataset}_{a.pool_tag}_{a.stage}.pool"),
                      "--gname", f"{a.pool_tag}_{a.stage}", "--seed", "self", "--rounds", str(a.rounds)]
    else:
        strats = ["name=allknn_exact,mode=exact,entry=hier", "name=allknn_gate8_z1,mode=gate8,entry=hier,z=1"]
        cmd = base + ["--init_kind", "bgr", "--init", str(WORK / f"{a.dataset}_hnsw.bgr"), "--gname", "hnsw",
                      "--seed", "entry", "--rounds", "1"]
    for s in strats:
        cmd += ["--strat", s]
    with open(OUT / f"{a.dataset}_construct.log", "a") as log:
        print(" ".join(cmd), file=log, flush=True)
        r = subprocess.run(cmd, stdout=log, stderr=log)
    if r.returncode:
        sys.exit(f"beam.exe failed ({r.returncode})")


if __name__ == "__main__":
    main()
