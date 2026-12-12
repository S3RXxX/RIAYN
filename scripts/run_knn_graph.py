"""Full kNN-graph pipeline: stochastic partition forest -> NN-descent (1-bit prefilter).

    python scripts/run_knn_graph.py [configs/experiments/knn_graph_dev.yaml]

For each setting of the grid:
  1. build_forest: ``trees`` random partition trees with stochastic routing
     (forest_temperature), exact kNN inside leaves, merged into a pool of K;
  2. nn_descent: refinement with an optional Hamming prefilter
     (prefilter: none | sign | stochastic);
  3. output in the challenge format: the point itself + k-1 neighbours.

Recall@k (challenge definition) is logged after every tree and every
NN-descent iteration, together with elapsed time, so recall-vs-time curves can
be drawn. Settings that share the forest parameters reuse the same forest.

Outputs in results/runs/<name>/<timestamp>/:
  summary.csv  one row per setting (final recall, recall after the forest, times)
  trace.csv    one row per tree / iteration (recall, cumulative seconds)
  graph_<i>.h5 the final graph of setting i (only if save_graphs: true)
and figures/exploratory/<name>_<timestamp>.png.
"""

from __future__ import annotations

import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from riayn.data import load_dataset, save_knn_graph
from riayn.eval import recall_at_k
from riayn.graph.forest import build_forest
from riayn.graph.nndescent import nn_descent
from riayn.graph.pool import with_self
from riayn.quantization import as_words, sign_codes, stochastic_codes
from riayn.utils.config import PROJECT_ROOT, load_yaml, make_run_dir
from riayn.utils.grid import expand

FOREST_FIELDS = ("trees", "leaf_size", "k_leaf", "pool", "split", "forest_temperature", "forest_scheme")
PREFILTER_FIELDS = ("prefilter", "prefilter_repetitions", "prefilter_temperature")


def recall(ids, sims, ds):
    out_i, _ = with_self(ids, sims, ds.k)
    return recall_at_k(out_i, ds.gold, ds.k)


def make_codes(X, s, seed):
    kind = s.get("prefilter", "none")
    if kind == "none":
        return None
    if kind == "sign":
        return as_words(sign_codes(X))
    if kind == "stochastic":
        return as_words(stochastic_codes(X, s["prefilter_repetitions"], s["prefilter_temperature"],
                                         s.get("prefilter_scheme", "probit"), seed=seed))
    raise ValueError(f"unknown prefilter {kind!r}")


def main(cfg_path: str) -> None:
    cfg = load_yaml(cfg_path)
    seed = cfg["seed"]
    ds = load_dataset(cfg["dataset"]["config"], n=cfg["dataset"].get("subsample"), seed=seed)
    if ds.gold is None:
        raise SystemExit("dataset has no gold standard")
    if cfg.get("compute_dtype", "float32") == "float32" and ds.X.dtype != np.float32:
        # one float32 copy up front, instead of converting at every gather
        ds.X = ds.X.astype(np.float32)
    threads = cfg.get("threads")  # null = all cores
    print(f"{ds.name}: n={ds.n} d={ds.d} dtype={ds.X.dtype} k={ds.k}")
    run_dir = make_run_dir(cfg["name"], cfg)
    eval_trees = cfg.get("eval_every_tree", True)

    settings = [s for spec in cfg["methods"] for s in expand(spec, cfg.get("defaults"))]
    forests, code_cache, summary, trace = {}, {}, [], []

    for sid, s in enumerate(settings):
        print(f"\n== setting {sid}: {s}")
        fkey = tuple(s.get(f) for f in FOREST_FIELDS)

        # 1. forest (cached across settings with the same forest parameters)
        if fkey not in forests:
            ftrace, t0 = [], time.perf_counter()
            paused = [0.0]  # time spent evaluating, excluded from the build time

            def on_tree(t, ids, sims):
                if eval_trees or t == s["trees"] - 1:
                    te = time.perf_counter()
                    r = recall(ids, sims, ds)
                    paused[0] += time.perf_counter() - te
                    ftrace.append({"stage": "forest", "step": t + 1, "recall": r,
                                   "seconds": time.perf_counter() - t0 - paused[0]})
                    print(f"  tree {t + 1:3d}: recall={r:.4f}  t={ftrace[-1]['seconds']:.1f}s")

            ids, sims = build_forest(ds.X, s["trees"], s["leaf_size"], s["k_leaf"], s["pool"],
                                     s["split"], s["forest_temperature"], s.get("forest_scheme", "probit"),
                                     seed=seed, threads=threads, callback=on_tree)
            forests[fkey] = (ids, sims, ftrace)
        ids, sims, ftrace = forests[fkey]
        ids, sims = ids.copy(), sims.copy()
        t_forest = ftrace[-1]["seconds"]
        for row in ftrace:
            trace.append({"setting": sid, **row})

        # 2. NN-descent
        pkey = tuple(s.get(f) for f in PREFILTER_FIELDS)
        if pkey not in code_cache:
            tc = time.perf_counter()
            code_cache[pkey] = (make_codes(ds.X, s, seed), time.perf_counter() - tc)
        codes, t_codes = code_cache[pkey]
        elapsed = [t_forest + t_codes]

        def on_iter(it, ids_, sims_, info):
            elapsed[0] += info["seconds"]
            r = recall(ids_, sims_, ds)
            trace.append({"setting": sid, "stage": "nndescent", "step": it + 1, "recall": r,
                          "seconds": elapsed[0], **info})
            print(f"  iter {it + 1}: recall={r:.4f} changed={info['changed']:.4f} "
                  f"cand={info['candidates']:.0f} exact={info['exact']:.0f} t={elapsed[0]:.1f}s")

        if s["iterations"] > 0:
            ids, sims = nn_descent(ds.X, ids, sims, s["iterations"], s["sample"], s["reverse"],
                                   codes, s["prefilter_keep"], s["delta"], seed=seed,
                                   new_only=s.get("new_only", True), threads=threads, callback=on_iter)

        # 3. final graph
        out_i, out_s = with_self(ids, sims, ds.k)
        row = {"setting": sid, **s,
               "recall_forest": ftrace[-1]["recall"],
               "recall": recall_at_k(out_i, ds.gold, ds.k),
               "recall_excl_self": recall_at_k(out_i, ds.gold, ds.k, exclude_self=True),
               "time_forest_s": t_forest, "time_codes_s": t_codes, "time_total_s": elapsed[0]}
        summary.append(row)
        print(f"  final recall@{ds.k} = {row['recall']:.4f}  (excl. self {row['recall_excl_self']:.4f}), "
              f"total {elapsed[0]:.1f}s")
        if cfg.get("save_graphs", False):
            save_knn_graph(run_dir / f"graph_{sid}.h5", out_i, out_s, setting=str(s))
        pd.DataFrame(summary).to_csv(run_dir / "summary.csv", index=False)
        pd.DataFrame(trace).to_csv(run_dir / "trace.csv", index=False)

    plot(pd.DataFrame(trace), pd.DataFrame(summary),
         PROJECT_ROOT / "figures" / "exploratory" / f"{cfg['name']}_{run_dir.name}.png")
    print(f"\nresults: {run_dir}")


def plot(trace: pd.DataFrame, summary: pd.DataFrame, out):
    """Recall vs build time, one line per setting (forest part solid, NN-descent dashed)."""
    varying = [c for c in summary.columns
               if c in FOREST_FIELDS + PREFILTER_FIELDS + ("prefilter_keep", "iterations", "sample", "reverse", "new_only", "delta")
               and summary[c].astype(str).nunique() > 1]
    fig, ax = plt.subplots(figsize=(8, 5))
    for sid, g in trace.groupby("setting"):
        row = summary[summary.setting == sid].iloc[0]
        label = ", ".join(f"{c}={row[c]}" for c in varying) or f"setting {sid}"
        f, nd = g[g.stage == "forest"], g[g.stage == "nndescent"]
        line, = ax.plot(f.seconds, f.recall, marker=".", lw=1.2, label=label)
        if len(nd):
            ax.plot([f.seconds.iloc[-1], *nd.seconds], [f.recall.iloc[-1], *nd.recall],
                    ls="--", marker="o", ms=3, color=line.get_color())
    ax.set_xlabel("build time (s)")
    ax.set_ylabel("recall@k")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"figure: {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "configs/experiments/knn_graph_dev.yaml")
