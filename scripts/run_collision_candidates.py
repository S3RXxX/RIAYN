"""Collision-based candidate generation: stochastic 1-bit keys vs sign / SimHash keys.

    python scripts/run_collision_candidates.py [configs/experiments/collision_candidates.yaml]

For every key family in the config, T_max tables are built once. Each table
count T in the grid then uses the first T tables, so a sweep over T costs no
more than its largest value. Metrics per setting:

  count_recall        recall@k of the k most frequent partners (no exact distances)
  rerank_recall@C     recall@k after exact reranking of the top-C partners
  distinct_mean       mean number of distinct partners found (before the C cut)
  time_*              seconds per stage (keys+sort, collision counting, rerank)

Writes results/runs/<name>/<timestamp>/{config.yaml, env.json, results.csv}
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

from riayn.candidates import KeyFamily, build_tables, collision_candidates
from riayn.data import load_dataset
from riayn.eval import recall_at_k
from riayn.graph.rerank import rerank
from riayn.utils.config import PROJECT_ROOT, load_yaml, make_run_dir
from riayn.utils.grid import expand

FAMILY_FIELDS = ("quantizer", "basis", "bits", "positions", "scheme", "temperature", "scale")
COLLISION_FIELDS = ("tables", "window", "same_bucket")


def family_of(s: dict, seed: int) -> KeyFamily:
    return KeyFamily(**{f: s[f] for f in FAMILY_FIELDS if f in s}, seed=seed)


def main(cfg_path: str) -> None:
    cfg = load_yaml(cfg_path)
    seed = cfg["seed"]
    ds = load_dataset(cfg["dataset"]["config"], n=cfg["dataset"].get("subsample"), seed=seed)
    if ds.gold is None:
        raise SystemExit("dataset has no gold standard: set gold_key or use a subsample")
    k, Cs = ds.k, sorted(cfg["candidates_C"])
    print(f"{ds.name}: n={ds.n} d={ds.d} dtype={ds.X.dtype} k={k}")
    run_dir = make_run_dir(cfg["name"], cfg)

    # group settings by key family, so the tables are built once per family
    groups: dict[tuple, list[dict]] = {}
    for spec in cfg["methods"]:
        for s in expand(spec, cfg.get("defaults")):
            if s["quantizer"] == "sign":   # stochastic-only fields are meaningless for sign
                s = {**s, "scheme": "", "temperature": 0.0}
            fam_key = tuple((f, s.get(f)) for f in FAMILY_FIELDS)
            if s not in groups.setdefault(fam_key, []):
                groups[fam_key].append(s)

    rows = []
    for settings in groups.values():
        fam = family_of(settings[0], seed)
        T_max = max(s["tables"] for s in settings)
        keep_keys = any(s["same_bucket"] for s in settings)
        mem_gb = T_max * ds.n * (16 if keep_keys else 8) / 2**30
        print(f"\n== {fam.describe()} | T_max={T_max} (~{mem_gb:.2f} GB of tables)")
        t0 = time.perf_counter()
        tables = build_tables(ds.X, fam, T_max, keep_keys=keep_keys, seed=seed)
        t_keys_per_table = (time.perf_counter() - t0) / T_max

        for s in sorted(settings, key=lambda s: (s["tables"], s["window"], s["same_bucket"])):
            sub = type(tables)(tables.order[:s["tables"]], tables.rank[:s["tables"]],
                               None if tables.keys is None else tables.keys[:s["tables"]])
            t1 = time.perf_counter()
            cand, counts, distinct = collision_candidates(sub, max(Cs), s["window"],
                                                          s["same_bucket"], seed=seed)
            t_col = time.perf_counter() - t1
            row = {**s, "label": fam.describe(),
                   "time_keys_s": t_keys_per_table * s["tables"], "time_collide_s": t_col,
                   "distinct_mean": float(distinct.mean()),
                   "distinct_p05": float(np.percentile(distinct, 5)),
                   "count_recall": recall_at_k(cand, ds.gold, k)}
            t2 = time.perf_counter()
            for C in Cs:
                ids, _ = rerank(ds.X, cand[:, :C], k)
                row[f"rerank_recall@{C}"] = recall_at_k(ids, ds.gold, k)
            row["time_rerank_s"] = time.perf_counter() - t2
            rows.append(row)
            print({key: (round(v, 4) if isinstance(v, float) else v) for key, v in row.items()
                   if key not in FAMILY_FIELDS})
            pd.DataFrame(rows).to_csv(run_dir / "results.csv", index=False)  # save as we go

    plot(pd.DataFrame(rows), Cs, PROJECT_ROOT / "figures" / "exploratory" / f"{cfg['name']}_{run_dir.name}.png")
    print(f"\nresults: {run_dir / 'results.csv'}")


def plot(df: pd.DataFrame, Cs, out):
    """Recall after rerank vs number of tables. One panel per candidate budget C,
    one line per (family, window, same_bucket)."""
    fig, axes = plt.subplots(1, len(Cs), figsize=(4.2 * len(Cs), 3.8), sharey=True, squeeze=False)
    axes = axes[0]
    for (label, w, sb), g in df.groupby(["label", "window", "same_bucket"]):
        g = g.sort_values("tables")
        style = dict(marker="o", lw=1.2, ls="-" if "sign" not in label else ":")
        for ax, C in zip(axes, Cs):
            ax.plot(g.tables, g[f"rerank_recall@{C}"], label=f"{label} | w={w}{' | bucket' if sb else ''}", **style)
    for ax, C in zip(axes, Cs):
        ax.set_xscale("log", base=2)
        ax.set_title(f"C = {C}")
        ax.set_xlabel("tables T")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("recall@k after exact rerank")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.04 + 0.025 * ((len(labels) + 2) // 3), 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"figure: {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "configs/experiments/collision_candidates.yaml")
