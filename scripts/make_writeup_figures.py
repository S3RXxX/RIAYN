"""Figures for docs/paper/riayn_writeup.md (static PNGs for print; values from the saved results)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path("docs/paper/figures")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"     # categorical slots 1-3 (validated all-pairs)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})

# Fig 1: same-machine comparison (docs/related_work/fair_comparison.md; container, 8 CPUs, mean wall time)
rows = [("Winner, variant tuned on the subset", 23.5, 0.806, ORANGE),
        ("RIAYN, fixed iterations, tuned", 25.5, 0.808, BLUE),
        ("Winner, as submitted", 27.0, 0.839, ORANGE),
        ("RIAYN, self-stopping (no ground truth)", 27.3, 0.807, BLUE),
        ("Second place (plain local search)", 76.7, 0.819, AQUA)]
fig, ax = plt.subplots(figsize=(8.0, 3.0))
for i, (lab, t, r, c) in enumerate(rows):
    ax.barh(i, t, color=c, height=0.55)
    ax.text(t + 0.8, i, f"{t:.1f} s  (recall {r:.3f})", va="center", color=TEXT, fontsize=9)
ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=TEXT)
ax.invert_yaxis(); ax.set_xlim(0, 105); ax.grid(axis="y", visible=False)
ax.set_xlabel("wall time from load to exit, seconds")
fig.tight_layout(); fig.savefig(OUT / "fig1_fair_comparison.png", dpi=200); plt.close(fig)

# Fig 2: stop rule, risk vs stop time (research_log (c); 200k, 10,000 replays per point, m = 300 unless noted)
pts = [("plain", 1.0, 0.123, 3.09), ("plain", 1.645, 0.039, 3.25), ("stratified", 1.645, 0.028, 3.13),
       ("stratified", 2.0, 0.013, 3.19), ("regression", 1.645, 0.035, 3.13)]
col = {"plain": ORANGE, "stratified": BLUE, "regression": AQUA}
fig, ax = plt.subplots(figsize=(5.6, 3.4))
for est, z, risk, stop in pts:
    ax.scatter(stop, 100 * risk, s=60, color=col[est], edgecolor="white", linewidth=2, zorder=3)
    ax.annotate(f"z = {z:g}", (stop, 100 * risk), textcoords="offset points", xytext=(8, -3), color=TEXT2, fontsize=8)
for est, c in col.items():
    ax.scatter([], [], s=60, color=c, label=f"{est} estimate")
ax.axvline(2.875, color=TEXT2, linewidth=1, linestyle=(0, (3, 3)))
ax.text(2.885, 11.5, "true crossing\nof 0.8", color=TEXT2, fontsize=8)
ax.set_xlabel("mean stopping point, NN-descent iterations")
ax.set_ylabel("runs stopping below recall 0.8, %")
ax.set_xlim(2.8, 3.35); ax.set_ylim(0, 13.5)
ax.legend(frameon=False, fontsize=8, loc="upper right")
fig.tight_layout(); fig.savefig(OUT / "fig2_stop_rule.png", dpi=200); plt.close(fig)

# Fig 3: flat frontier at 2M (results/compare/forest_variants_2m_summary.csv)
s = pd.read_csv("results/compare/forest_variants_2m_summary.csv")
fam = lambda l: ("base" if l == "base" else "leader distribution" if l[:3] in ("den", "dpo", "bal")
                 else "routing / sub-sketch / fewer leaders" if l[:3] in ("rou", "sub", "ml3")
                 else "leaf sampling / reverse sampling")
s["family"] = s.label.map(fam)
fc = {"routing / sub-sketch / fewer leaders": ORANGE, "leader distribution": AQUA,
      "leaf sampling / reverse sampling": BLUE}
fig, ax = plt.subplots(figsize=(6.4, 4.6))
for f, c in fc.items():
    d = s[s.family == f]
    ax.scatter(d.r_forest, d.total, s=46, color=c, edgecolor="white", linewidth=2, label=f, zorder=3)
b = s[s.family == "base"].iloc[0]
ax.scatter(b.r_forest, b.total, s=110, marker="D", color=TEXT, edgecolor="white", linewidth=2, zorder=4,
           label="base (8 runs: 20.6 ± 0.7 s)")
ax.axhspan(b.total - b.sd, b.total + b.sd, color=GRID, alpha=0.6, zorder=1)
ax.set_xlabel("recall of the initial graph (after partition + leaves)")
ax.set_ylabel("time to recall 0.8, seconds\n(honest stop, mean of 2 seeds)")
ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
fig.tight_layout(); fig.savefig(OUT / "fig3_flat_frontier.png", dpi=200); plt.close(fig)
print("figures written")
