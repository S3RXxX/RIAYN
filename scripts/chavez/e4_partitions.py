"""E4: which partition covers most true neighbours for the same number of pairs?

Coverage (fraction of true pairs that share a cell) against pairs per point (all pairs of every cell, each counted
once) for RIAYN's random leader forest, Dense's k-means cover (L fixed, m nearest centres per point) and the same
flat cover with random leaders instead of k-means centres, which separates the effect of k-means from the effect of
a flat partition. `leader_products` is the exact products per point spent on finding the cells.

    python scripts/chavez/e4_partitions.py dev200k|wiki2m      # results/chavez/e4_partitions_<set>.csv
"""
import sys

import numpy as np
import pandas as pd

from common import OUT, SEEDS, cover, kmeans_cells, leaves_of, load_set, membership, pairs_per_point


def main(name):
    Q, sign, q, gold = load_set(name)
    n, rows = len(Q), []
    big = name == "wiki2m"
    for seed in SEEDS[:1] if big else SEEDS:
        for fo in ("1,1", "2,1", "3,2,1", "4,2,1", "5,3,1", "6,3,2")[:5 if big else 6]:   # 2M: a point of 6,3,2 is in 2,112 leaves
            lv = leaves_of(Q, sign, seed, fanout=fo)
            M = membership(lv, n)
            rows.append(dict(kind="forest", L=len(lv), m=round(float((M >= 0).sum(1).mean()), 2), label=fo, seed=seed,
                             pairs=pairs_per_point([len(x) for x in lv], n), coverage=cover(M, q, gold).mean(),
                             leader_products=np.nan, seconds=np.nan))
        for cell in (1400, 350):
            L = n // cell
            for kind, it in (("k-means", 10), ("random leaders", 0)):
                M, sec = kmeans_cells(Q, L, 5, it, seed)
                c = np.zeros(gold.shape, bool)
                for m in range(1, 6):
                    c = cover(M[:, :m], q, gold)
                    rows.append(dict(kind=kind, L=L, m=m, label=f"n/{cell}", seed=seed,
                                     pairs=pairs_per_point(np.bincount(M[:, :m].ravel(), minlength=L), n),
                                     coverage=c.mean(), leader_products=L * (1 + it * max(2e5, 50 * L) / n),
                                     seconds=sum(sec)))
        print(f"seed {seed} done", flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(OUT / f"e4_partitions_{name}.csv", index=False)
    print(df.groupby(["kind", "label", "m" if big else "L", "m"]).mean(numeric_only=True)[["pairs", "coverage", "seconds"]]
          .round(3).to_string() if big else
          df.assign(m=df.m.round(0)).groupby(["kind", "label", "m"]).mean(numeric_only=True)[["pairs", "coverage", "seconds"]]
          .round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
