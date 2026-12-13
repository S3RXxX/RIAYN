"""Summarize results/beam/<dataset>_<graph>_<qset>.csv into fixed-recall tables and a frontier figure.

For every strategy the (recall@15, QPS) points of its beam-width sweep (or patience sweep) are interpolated on the
Pareto frontier at each target recall (log-linear in QPS, linear in evaluations). A target outside a strategy's
range gives an empty cell.

    python scripts/beam/summarize.py [--targets 0.9,0.95,0.97,0.99] [--metric recall15]

Writes results/beam/summary_<metric>.csv and results/beam/fig_frontier_<dataset>_<graph>_<qset>.png.
"""
import argparse
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/beam"


def frontier(g, metric):
    """Upper-left Pareto points sorted by recall: drop points beaten in both recall and QPS."""
    g = g.sort_values(metric)
    pts = []
    for _, r in g.iterrows():
        while pts and pts[-1]["qps"] <= r["qps"]:
            pts.pop()
        pts.append(r)
    return pd.DataFrame(pts)


def interp(f, metric, t, col, log=False):
    f = f.sort_values(metric)
    x = f[metric].to_numpy()
    y = f[col].to_numpy(dtype=float)
    if len(x) == 0 or t < x[0] - 1e-9 or t > x[-1] + 1e-9:
        return float("nan")
    for i in range(len(x) - 1):
        if x[i] <= t <= x[i + 1]:
            if x[i + 1] == x[i]:
                return y[i]
            w = (t - x[i]) / (x[i + 1] - x[i])
            if log:
                return math.exp((1 - w) * math.log(y[i]) + w * math.log(y[i + 1]))
            return (1 - w) * y[i] + w * y[i + 1]
    return y[-1]


def family(name):
    for p, f in [("term_pat", "termination"), ("entry_", "entry"), ("gate8", "two-stage"), ("gate", "cheap-first"),
                 ("int8", "two-stage"), ("bit", "two-stage"), ("reorder", "memory"), ("noprefetch", "memory"),
                 ("base", "baseline")]:
        if name.startswith(p):
            return f
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="0.90,0.95,0.97,0.99")
    ap.add_argument("--metric", default="recall15")
    a = ap.parse_args()
    targets = [float(t) for t in a.targets.split(",")]
    rows = []
    for csv in sorted(RES.glob("*_*_*.csv")):
        if csv.name.startswith("summary"):
            continue
        try:
            df = pd.read_csv(csv)
        except pd.errors.EmptyDataError:
            continue
        if not {"strategy", "qps", "exact_per_q"} <= set(df.columns) or df.empty:
            continue  # stage, construction and prototype files have their own layouts
        key = csv.stem
        for name, g in df.groupby("strategy", sort=False):
            # patience strategies are one point each; pool them into one sweep
            sname = "term_patience" if name.startswith("term_pat") else name
            rows.append((key, sname, g))
        # make a figure per file
        try:
            plot(df, key, a.metric)
        except Exception as e:  # matplotlib missing etc.
            print("plot skipped:", e)
    pooled = {}
    for key, sname, g in rows:
        pooled.setdefault((key, sname), []).append(g)
    out = []
    for (key, sname), gs in pooled.items():
        g = pd.concat(gs)
        f = frontier(g, a.metric)
        rec = {"run": key, "dataset": g["dataset"].iloc[0], "graph": g["graph"].iloc[0], "qset": g["qset"].iloc[0],
               "strategy": sname, "family": family(sname), "recall_min": g[a.metric].min(),
               "recall_max": g[a.metric].max(), "peak_gb": g["peak_gb"].max()}
        for t in targets:
            rec[f"qps@{t}"] = interp(f, a.metric, t, "qps", log=True)
            rec[f"qps1t@{t}"] = interp(f, a.metric, t, "qps_1t", log=True)
            rec[f"exact@{t}"] = interp(f, a.metric, t, "exact_per_q")
            rec[f"cheap@{t}"] = interp(f, a.metric, t, "int8_per_q") + interp(f, a.metric, t, "ham_per_q")
            rec[f"hops@{t}"] = interp(f, a.metric, t, "hops_per_q")
        out.append(rec)
    S = pd.DataFrame(out)
    # speed-up over the baseline (mean of the first and last baseline sweeps) at each target
    for t in targets:
        base = S[S.strategy.isin(["base", "base_end"])].groupby("run")[f"qps@{t}"].mean()
        S[f"speedup@{t}"] = S.apply(lambda r: r[f"qps@{t}"] / base.get(r["run"], float("nan")), axis=1)
    S.to_csv(RES / f"summary_{a.metric}.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    cols = ["run", "strategy", "recall_min", "recall_max"] + [c for t in targets for c in (f"qps@{t}", f"speedup@{t}", f"exact@{t}")]
    print(S[cols].to_string(index=False, float_format=lambda v: f"{v:.3g}"))


def plot(df, key, metric):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # one colour per family, line style per variant, so no two curves share a look
    show = {"base": ("k", "-"), "noprefetch": ("k", ":"), "reorder_base": ("k", "-."),
            "entry_medoid": ("tab:gray", "--"), "entry_rand1": ("tab:gray", ":"), "entry_pivot1": ("tab:purple", "-"),
            "gate_z0": ("tab:cyan", "--"), "gate_z1": ("tab:blue", "-"), "int8_rerank": ("tab:orange", "-"),
            "bit_rerank": ("tab:olive", "-"), "gate8_z1": ("tab:red", "-"), "reorder_gate8_z1": ("tab:red", "-.")}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, (col, ls) in show.items():
        g = df[df.strategy == name].sort_values(metric)
        if g.empty:
            continue
        ax[0].plot(g[metric], g["qps"], color=col, ls=ls, marker="o", ms=3, label=name)
        ax[1].plot(g[metric], g["exact_per_q"], color=col, ls=ls, marker="o", ms=3, label=name)
    p = df[df.strategy.str.startswith("term_pat")].sort_values(metric)
    if not p.empty:
        ax[0].plot(p[metric], p["qps"], color="tab:green", marker="s", ms=3, ls="--", label="patience (L=256)")
        ax[1].plot(p[metric], p["exact_per_q"], color="tab:green", marker="s", ms=3, ls="--",
                   label="patience (L=256)")
    ax[0].set_yscale("log")
    ax[0].set_xlabel(metric)
    ax[0].set_ylabel("queries/s (8 threads)")
    ax[1].set_yscale("log")
    ax[1].set_xlabel(metric)
    ax[1].set_ylabel("exact products per query")
    lo = max(0.8, df[metric].min())
    for x in ax:
        x.set_xlim(lo, 1.0)
        x.grid(alpha=0.3)
    ax[1].legend(fontsize=7, ncol=2)
    fig.suptitle(key)
    fig.tight_layout()
    fig.savefig(RES / f"fig_frontier_{key}.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
