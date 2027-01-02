"""Tables of scripts/merge_rule_study.py: how often merging happens, and paired differences to the nearest-leader rule.

    python scripts/merge_rule_summary.py results/merge_rule

Writes summary_trace.csv and summary_paired.csv next to the inputs and prints them. Interval: 95% Student t on the
paired differences (same seed). ``nearest_again`` is the baseline run twice, so it shows pure noise.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

T975 = {3: 4.303, 4: 3.182, 5: 2.776, 10: 2.262}   # by number of pairs
METRICS = ["partition_s", "leaves_s", "forest_s", "recall_forest", "t80", "steps80", "t_stop", "recall_stop",
           "n_leaves", "copies"]
SHAPE = ["leaves", "max_depth", "std", "p5", "p50", "p95", "pairs_per_point"]


def paired(d, metrics, key):
    out = []
    base = d[d.rule == "nearest"].set_index("seed")
    for rule in [r for r in d.rule.unique() if r != "nearest"]:
        other = d[d.rule == rule].set_index("seed")
        for m in metrics:
            x = (other[m] - base[m]).dropna()
            n, sd = len(x), x.std(ddof=1)
            half = T975[n] * sd / np.sqrt(n)
            out.append(dict(key, rule=rule, metric=m, pairs=n, nearest=base[m].mean(), nearest_sd=base[m].std(ddof=1),
                            other=other[m].mean(), other_sd=other[m].std(ddof=1), diff=x.mean(), diff_sd=sd,
                            lo95=x.mean() - half, hi95=x.mean() + half,
                            clear=bool(abs(x.mean()) > half), diff_pct=100 * x.mean() / base[m].mean()))
    return out


def main():
    root = Path(sys.argv[1])
    counts, pairs = [], []
    for f in sorted(root.glob("*_trace.csv")):
        if f.name.startswith("summary"):
            continue
        t = pd.read_csv(f)
        seeds = t.seed.nunique()
        s = t[t.rule == "nearest"].drop(columns=["scale", "rule", "seed", "min_leaf"]).groupby("depth").sum() / seeds
        s.loc["all"] = s.sum()
        s["pct_buckets"] = 100 * s.small_buckets / s.buckets
        s["pct_points"] = 100 * s.small_points / s.node_points
        s["pct_nodes"] = 100 * s.nodes_merging / s.nodes
        s = s.reset_index()
        s.insert(0, "min_leaf", t.min_leaf[0])
        s.insert(0, "scale", t.scale[0])
        counts.append(s)
    for suffix, metrics in (("_leaves.csv", SHAPE), ("_runs.csv", METRICS)):
        for f in sorted(root.glob("*" + suffix)):
            d = pd.read_csv(f)
            pairs += paired(d, metrics, dict(file=f.stem, scale=d.scale[0], min_leaf=d.min_leaf[0]))
    c, p = pd.concat(counts), pd.DataFrame(pairs)
    c.to_csv(root / "summary_trace.csv", index=False)
    p.to_csv(root / "summary_paired.csv", index=False)
    print(c.round(2).to_string(index=False))
    print(p.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
