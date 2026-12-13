"""Figures and tables for the stochastic, construction and prototype experiments of Part 1.

    python scripts/beam/plot_extra.py

  fig_stoch_<run>.png         stochastic vs deterministic beam search on a fixed graph (QPS and exact products)
  fig_construct_<ds>.png      beam refinement of RIAYN's graphs: recall@15 against cumulative time, vs RIAYN
  fig_prototype_<ds>.png      the author's SISAP 2026 prototype vs this engine on the same graphs (separate on
                              purpose: a personal-improvement view, not part of the state-of-the-art comparison)
  construct_summary.csv, prototype_summary.csv
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/beam"


def stoch():
    for f in sorted(RES.glob("*_stoch.csv")):
        df = pd.read_csv(f)
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        groups = [("base", "k", "-"), ("gate8_z1", "tab:blue", "-")]
        for pre, col in [("keep", "tab:orange"), ("sel", "tab:green"), ("drop", "tab:red"),
                         ("gate8_keep", "tab:purple"), ("gate8_sel", "tab:olive"), ("gate8_drop", "tab:brown")]:
            names = sorted(n for n in df.strategy.unique() if n.startswith(pre) and not
                           (pre in ("keep", "sel", "drop") and n.startswith("gate8")))
            for i, n in enumerate(names):
                groups.append((n, col, ["--", ":", "-.", (0, (5, 1))][i % 4]))
        for n, col, ls in groups:
            g = df[df.strategy == n].sort_values("recall15")
            if g.empty:
                continue
            ax[0].plot(g.recall15, g.qps, color=col, ls=ls, marker=".", label=n)
            ax[1].plot(g.recall15, g.exact_per_q + g.int8_per_q, color=col, ls=ls, marker=".", label=n)
        for a, yl in zip(ax, ["queries/s (8 threads)", "exact + int8 products per query"]):
            a.set_yscale("log")
            a.set_xlabel("recall@15")
            a.set_ylabel(yl)
            a.grid(alpha=0.3)
            a.set_xlim(max(0.8, df.recall15.min()), 1.0)
        ax[1].legend(fontsize=6, ncol=2)
        fig.suptitle(f.stem)
        fig.tight_layout()
        fig.savefig(RES / f"fig_stoch_{f.stem[:-len('_stoch')]}.png", dpi=130)
        plt.close(fig)


def _riayn_curve(ds, df):
    """RIAYN's own trajectory: true recall of each stage's pool (construct 'init' rows) at its cumulative time."""
    pts = []
    for tag, fname in (("riayn", f"{ds}_riayn_stages.csv"), ("riaynlong", f"{ds}_riayn_stages_long.csv")):
        f = RES / fname
        if not f.exists():
            continue
        for _, s in pd.read_csv(f).iterrows():
            ini = df[(df.init == f"{tag}_{s.stage}") & (df.strategy == "init")]
            if len(ini):
                pts.append((float(s.cum_s), float(ini.recall15.iloc[0]), tag, s.stage))
    return sorted(pts)


def construct():
    rows = []
    for f in sorted(RES.glob("*_construct.csv")):
        df = pd.read_csv(f).drop_duplicates(["init", "strategy", "L", "round"], keep="last")
        ds = df.dataset.iloc[0]
        st = pd.read_csv(RES / f"{ds}_riayn_stages.csv")
        t_stage = {f"riayn_{r.stage}": float(r.cum_s) for _, r in st.iterrows()}
        bld = pd.read_csv(RES / "builds.csv")
        hb = bld[(bld.dataset == ds) & (bld.graph == "hnsw")]
        t_stage["hnsw"] = float(hb.build_s.iloc[0]) if len(hb) else float("nan")
        curve = _riayn_curve(ds, df)
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
        # (a) deterministic: where beam search helps building the graph
        a = ax[0]
        a.plot([p[0] for p in curve], [p[1] for p in curve], "k-s", lw=2, ms=5, label="RIAYN alone (NN-descent)")
        cols = {"riayn_forest": "tab:blue", "riayn_it1": "tab:orange", "riayn_it2": "tab:purple",
                "riayn_stop": "tab:green", "hnsw": "tab:red"}
        for init, col in cols.items():
            g0 = df[df.init == init]
            if g0.empty:
                continue
            t0 = t_stage.get(init, 0.0)
            r0 = g0[g0.strategy == "init"].recall15
            name = "allknn_gate8_z1" if init == "hnsw" else "gate8_z1"
            for L, ls in zip(sorted(g0[g0.strategy == name].L.unique()), ["-", "--", ":"]):
                g = g0[(g0.strategy == name) & (g0.L == L)].sort_values("round")
                xs = ([t0] if len(r0) and init != "hnsw" else []) + list(t0 + g.cum_s)
                ys = ([float(r0.iloc[0])] if len(r0) and init != "hnsw" else []) + list(g.recall15)
                lab = (f"HNSW build + gated search of all points, L={L}" if init == "hnsw"
                       else f"RIAYN to {init.split('_')[1]}, then gated beam rounds, L={L}")
                a.plot(xs, ys, color=col, ls=ls, marker="o", ms=3, label=lab)
        lf = RES / "legacy_full.csv"
        if lf.exists():
            L0 = pd.read_csv(lf)
            L0 = L0[L0.dataset == ds]
            if len(L0):
                a.plot(L0.total_s, L0.recall15, "r*", ms=14, label="SISAP'26 prototype, end to end")
        a.set_xscale("log")
        a.axhline(0.8, color="grey", lw=0.8, ls=":")
        a.set_xlabel("time from load to graph (s, 8 threads, log scale)")
        a.set_ylabel("recall@15 of the kNN graph")
        a.grid(alpha=0.3, which="both")
        a.legend(fontsize=6.5)
        a.set_title("(a) beam search in construction")
        # (b) stochastic beam variants refining the same graph
        b = ax[1]
        init = "riayn_forest" if (df.init == "riayn_forest").any() else df.init.iloc[0]
        g0 = df[df.init == init]
        for n, col in [("gate8_z1", "k"), ("gate8_keep0.01", "tab:orange"), ("gate8_sel0.01", "tab:green"),
                       ("gate8_drop0.25", "tab:red"), ("gate8_keep0.02", "tab:brown"),
                       ("gate8_sel0.02", "tab:olive"), ("gate8_drop0.1", "tab:pink")]:
            g = g0[g0.strategy == n].sort_values("cum_s")
            if g.empty:
                continue
            for r, mk in ((1, "o"), (2, "s")):
                h = g[g["round"] == r].sort_values("L")
                b.plot(h.cum_s, h.recall15, color=col, marker=mk, ms=4, ls="-",
                       label=f"{n}, {r} round{'s' if r > 1 else ''} (L sweep)")
        b.set_xlabel(f"beam time on top of RIAYN to {init.split('_')[1]} (s)")
        b.set_ylabel("recall@15")
        b.grid(alpha=0.3)
        b.legend(fontsize=6.5)
        b.set_title("(b) deterministic vs stochastic beams")
        fig.suptitle(f"{ds}")
        fig.tight_layout()
        fig.savefig(RES / f"fig_construct_{ds}.png", dpi=130)
        plt.close(fig)
        for _, r in df[df.strategy != "init"].iterrows():
            t0 = t_stage.get(r.init, 0.0)
            r0 = df[(df.init == r.init) & (df.strategy == "init")].recall15
            rows.append({"dataset": ds, "init": r.init, "strategy": r.strategy, "L": r.L, "round": r["round"],
                         "t_start_s": t0, "beam_s": r.cum_s, "total_s": t0 + r.cum_s,
                         "recall_start": float(r0.iloc[0]) if len(r0) else None, "recall15": r.recall15,
                         "exact_per_pt": r.exact_per_pt, "int8_per_pt": r.int8_per_pt,
                         "ham_per_pt": r.ham_per_pt})
        for t, rec, tag, stage in curve:
            rows.append({"dataset": ds, "init": f"{tag}_{stage}", "strategy": "riayn_alone", "total_s": t,
                         "recall15": rec})
    if rows:
        pd.DataFrame(rows).to_csv(RES / "construct_summary.csv", index=False, float_format="%.4g")


def prototype():
    f = RES / "legacy_search.csv"
    if not f.exists():
        return
    P = pd.read_csv(f)
    rows = []
    for (ds, gname, qset), g in P.groupby(["dataset", "graph", "qset"]):
        main = RES / f"{ds}_{gname}_{qset}.csv"
        if not main.exists():
            continue
        M = pd.read_csv(main)
        fig, ax = plt.subplots(figsize=(6, 4))
        g = g.sort_values("recall15")
        ax.plot(g.recall15, g.qps, "r-o", ms=3, label="SISAP'26 prototype beam search (pipnn_dot.hpp)")
        for n, c in [("base", "k"), ("gate8_z1", "tab:blue"), ("reorder_gate8_z1", "tab:green")]:
            h = M[M.strategy == n].sort_values("recall15")
            ax.plot(h.recall15, h.qps, "-o", color=c, ms=3, label=f"this engine: {n}")
        ax.set_yscale("log")
        ax.set_xlabel("recall@15")
        ax.set_ylabel("queries/s (8 threads)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        ax.set_title(f"same graph ({gname}), {ds} {qset}")
        fig.tight_layout()
        fig.savefig(RES / f"fig_prototype_{ds}_{gname}_{qset}.png", dpi=130)
        plt.close(fig)
        for _, r in g.iterrows():
            b = M[(M.strategy == "base") & (M.L == r.L)]
            q = M[(M.strategy == "gate8_z1") & (M.L == r.L)]
            rows.append({"dataset": ds, "graph": gname, "qset": qset, "L": r.L, "proto_recall15": r.recall15,
                         "proto_qps": r.qps, "proto_qps_1t": r.qps_1t,
                         "base_recall15": b.recall15.iloc[0] if len(b) else None,
                         "base_qps": b.qps.iloc[0] if len(b) else None,
                         "gate8_recall15": q.recall15.iloc[0] if len(q) else None,
                         "gate8_qps": q.qps.iloc[0] if len(q) else None})
    if rows:
        pd.DataFrame(rows).to_csv(RES / "prototype_summary.csv", index=False, float_format="%.4g")


if __name__ == "__main__":
    stoch()
    construct()
    prototype()
