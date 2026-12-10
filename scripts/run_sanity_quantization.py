"""Sanity experiment: neighbour quality of Hamming search over 1-bit sketches.

    python scripts/run_sanity_quantization.py [configs/experiments/sanity_quantization.yaml]

Writes results/runs/<name>/<timestamp>/{config.yaml, env.json, results.csv}
and a plot in figures/exploratory/.
"""

from __future__ import annotations

import itertools
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from riayn.candidates.hamming import hamming_knn
from riayn.data import load_dataset
from riayn.eval import recall_at_k
from riayn.graph.rerank import rerank
from riayn.quantization import sign_codes, simhash_codes, stochastic_codes
from riayn.utils.config import PROJECT_ROOT, load_yaml, make_run_dir


def expand(spec: dict):
    """Turn list-valued fields of a method spec into a grid of single settings."""
    keys = list(spec)
    values = [v if isinstance(v, list) else [v] for v in spec.values()]
    for combo in itertools.product(*values):
        yield dict(zip(keys, combo))


def make_codes(X, s: dict, seed: int):
    if s["method"] == "sign":
        return sign_codes(X)[None]
    if s["method"] == "stochastic":
        return stochastic_codes(X, s["repetitions"], s["temperature"], s["scheme"],
                                s.get("scale", "global"), seed=seed)
    if s["method"] == "simhash":
        return simhash_codes(X, s["repetitions"], seed=seed)
    raise ValueError(s["method"])


def main(cfg_path: str) -> None:
    cfg = load_yaml(cfg_path)
    ds = load_dataset(cfg["dataset"]["config"], n=cfg["dataset"].get("subsample"), seed=cfg["seed"])
    k, Cs = ds.k, sorted(cfg["candidates_C"])
    print(f"{ds.name}: n={ds.n} d={ds.d} k={k}")
    run_dir = make_run_dir(cfg["name"], cfg)

    rows = []
    for spec in cfg["methods"]:
        for s in expand(spec):
            t0 = time.perf_counter()
            codes = make_codes(ds.X, s, cfg["seed"])
            t_q = time.perf_counter() - t0
            cand, _ = hamming_knn(codes, codes.shape[2] * 8, max(Cs),
                                  rng=np.random.default_rng(cfg["seed"]))
            t_h = time.perf_counter() - t0 - t_q
            row = {**{"scheme": "", "scale": "", "temperature": np.nan, "repetitions": 1}, **s,
                   "bits_total": codes.shape[0] * codes.shape[2] * 8,
                   "hamming_recall": recall_at_k(cand, ds.gold, k),
                   "time_quantize_s": t_q, "time_hamming_s": t_h}
            for C in Cs:
                ids, _ = rerank(ds.X, cand[:, :C], k)
                row[f"rerank_recall@{C}"] = recall_at_k(ids, ds.gold, k)
            rows.append(row)
            print({key: (round(v, 4) if isinstance(v, float) else v) for key, v in row.items()})
            pd.DataFrame(rows).to_csv(run_dir / "results.csv", index=False)  # save as we go

    df = pd.DataFrame(rows)
    plot(df, Cs, PROJECT_ROOT / "figures" / "exploratory" / f"{cfg['name']}_{run_dir.name}.png")
    print(f"\nresults: {run_dir / 'results.csv'}")


def plot(df: pd.DataFrame, Cs, out):
    """Rerank recall vs number of sketches R, one panel per candidate budget C."""
    fig, axes = plt.subplots(1, len(Cs), figsize=(4 * len(Cs), 3.6), sharey=True)
    sign = df[df.method == "sign"]
    for ax, C in zip(axes, Cs):
        col = f"rerank_recall@{C}"
        for (scheme, temp), g in df[df.method == "stochastic"].groupby(["scheme", "temperature"]):
            ax.plot(g.repetitions, g[col], marker="o", lw=1,
                    ls="-" if scheme == "probit" else "--", label=f"{scheme} τ={temp:g}")
        sh = df[df.method == "simhash"]
        ax.plot(sh.repetitions, sh[col], marker="s", color="k", lw=2, label="SimHash")
        if len(sign):
            ax.axhline(sign[col].iloc[0], color="grey", ls=":", label="sign (R=1)")
        ax.set_xscale("log", base=2)
        ax.set_title(f"C = {C}")
        ax.set_xlabel("sketches R")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("recall@k after exact rerank")
    axes[-1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"figure: {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "configs/experiments/sanity_quantization.yaml")
