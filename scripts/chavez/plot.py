"""Figure of Part III from results/chavez/*.csv: (a) recall accounting (E1), (b) recall against update rate (E3c).

    python scripts/chavez/plot.py    # docs/report/figures/part3_accounting.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/chavez"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, AQUA, REST = "#257de0", "#f47230", "#00b894", "#e7e7e7"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})

fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.7), gridspec_kw={"width_ratios": [1, 1.15]})

d = pd.read_csv(RES / "e1_coverage.csv").groupby("fanout").mean(numeric_only=True)
parts = [("found in the leaves", d.after_leaves * d.kept, BLUE),
         ("in a leaf but filtered, recovered later", d.filter_loss * d.recovered_filtered, ORANGE),
         ("never in a leaf, recovered later", (1 - d.coverage) * d.recovered_uncovered, AQUA)]
parts.append(("missing", 1 - sum(p[1] for p in parts), REST))
left = 0
for name, v, col in parts:
    a.barh(d.index, v, left=left, color=col, label=name, height=0.55, edgecolor="white", linewidth=1.5)
    for y, (x0, w) in enumerate(zip(left if hasattr(left, "__len__") else [0] * len(v), v)):
        if w > 0.06:
            a.text(x0 + w / 2, y, f"{w:.2f}", ha="center", va="center", fontsize=8,
                   color=INK if col == REST else "white")
    left = left + v
a.set_xlim(0, 1)
a.set_xlabel("fraction of true neighbour pairs")
a.set_ylabel("forest fanout")
a.tick_params(length=0)
a.spines["left"].set_visible(False)
a.legend(loc="lower center", bbox_to_anchor=(0.45, 1.09), ncol=2, frameon=False, fontsize=7.5, handlelength=1)
a.set_title("(a) Where the recall comes from", loc="left", fontsize=9.5, y=1.0)

c = pd.read_csv(RES / "e3_converge.csv")
c = c[c.seed == 42]
for (fo, s), g in c.groupby(["fanout", "sample"]):
    if (fo, s) == ("1,1", 4):
        continue                      # overlaps "1,1", sample 8
    b.plot(g.update_rate, g.recall, color=BLUE, lw=1.6, marker="o", ms=3.5, mec="white", mew=0.5)
    y = {("3,2,1", 20): 0.95, ("4,2,1", 8): 0.905, ("3,2,1", 8): 0.865, ("2,1", 8): 0.825,
         ("3,2,1", 4): 0.785}.get((fo, s), g.recall.iloc[-1])
    b.text(4.5e-4, y, f"{fo}, sample {s}", va="center", fontsize=8)
b.axvline(1e-3, color=MUTED, lw=0.8, ls=(0, (4, 3)))
b.text(8.5e-4, 0.45, "update rate\n$10^{-3}$", fontsize=7.5, color=MUTED)
b.set_xscale("log")
b.set_xlim(0.7, 5e-5)
b.set_ylim(0.15, 1)
b.grid(color=GRID, lw=0.6)
b.set_axisbelow(True)
b.tick_params(length=0, which="both")
b.set_xlabel("pool updates per entry in the iteration (log scale, falling)")
b.set_ylabel("recall@15")
b.set_title("(b) Convergence does not tell the recall", loc="left", fontsize=9.5)
fig.tight_layout()
fig.savefig(ROOT / "docs/report/figures/part3_accounting.png", dpi=200)

# (E4) coverage against pairs, one line per kind of cell, at both sizes
files = [(n, RES / f"e4_partitions_{n}.csv") for n in ("dev200k", "wiki2m")]
files = [(n, f) for n, f in files if f.exists()]
fig, axes = plt.subplots(1, len(files), figsize=(4.6 * len(files), 3.4), sharey=True, squeeze=False)
names = {"dev200k": "200k points", "wiki2m": "2M points"}
for ax, tag, (n, f) in zip(axes[0], "ab", files):
    e = pd.read_csv(f)
    for kind, col, mk in (("k-means", BLUE, "o"), ("forest", ORANGE, "s"), ("random leaders", AQUA, "^")):
        g = e[(e.kind == kind) & ((e.kind == "forest") | (e.label == "n/350"))]
        g = g.assign(key=g.label if kind == "forest" else g.m).groupby("key")[["pairs", "coverage"]].mean().sort_values("pairs")
        lab = {"k-means": "k-means cells of 350", "forest": "RIAYN's forest", "random leaders": "random-leader cells of 350"}
        ax.plot(g.pairs, g.coverage, color=col, marker=mk, lw=2, ms=6, mec="white", mew=0.8, label=lab[kind])
        if kind == "forest":
            for k, r in g.iterrows():
                if k in ("1,1", "3,2,1", "6,3,2"):
                    ax.annotate(k, (r.pairs, r.coverage), xytext=(-6, 5) if k == "3,2,1" else (4, -11),
                                ha="right" if k == "3,2,1" else "left", textcoords="offset points", fontsize=7.5)
        elif kind == "k-means":
            for k, r in g.iterrows():
                if k <= 3:
                    ax.annotate(f"{int(k)} per point", (r.pairs, r.coverage), xytext=(-5, 6), ha="right",
                                textcoords="offset points", fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xlim(75, 12000)
    ax.set_ylim(0, 1)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, which="both")
    ax.set_xlabel("pairs compared per point (log scale)")
    ax.set_title(f"({tag}) {names[n]}", loc="left", fontsize=9.5)
axes[0][0].set_ylabel("coverage of true 15-NN pairs")
axes[0][0].legend(loc="lower right", frameon=False, fontsize=7.5)
fig.tight_layout()
fig.savefig(ROOT / "docs/report/figures/part3_partitions.png", dpi=200)
