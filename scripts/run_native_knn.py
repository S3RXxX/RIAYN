"""Native (C++) kNN-graph pipelines: RIAYN (stochastic 1-bit sketches) vs the PiPNN-style baseline.

    python scripts/run_native_knn.py [configs/experiments/native_knn_wikipedia.yaml]

Needs the native library (see README: cmake -S cpp -B cpp/build && cmake --build
cpp/build --config Release). For each setting of the grid:
  1. `replicas` overlapping partitions (leaders + fanout), exact kNN in every leaf (GEMM);
  2. NN-descent with GEMM local joins, until fewer than delta * n * K pool entries change;
  3. challenge format: the point itself + k-1 neighbours.

Each stage can run in float space (PiPNN-style) or in 1-bit space (RIAYN); "fastscan"
means: 1-bit codes on one side, the exact (int8/float) point on the other (asymmetric).
  partition: float  | sketch  (replica r partitions with stochastic sketch r, tau = part_tau)
  leaf:      gemm   | hamming (Hamming Gram on the rank sketch + exact rerank of c_leaf)
  nnd:       gemm   | gate    (Hamming-gated local joins, margin gate_z)
  rank sketch: rank_R stochastic sketches at rank_tau (rank_tau = 0: one sign sketch)
Sketch time is charged to every setting that uses the sketch.

Recall is logged after every replica and every iteration; evaluation time is
excluded from the reported build times. Outputs as in run_knn_graph.py:
results/runs/<name>/<timestamp>/{summary.csv, trace.csv[, graph_<i>.h5]} and a
recall-vs-time figure in figures/exploratory/.
"""

from __future__ import annotations

import sys
import time

import numpy as np
import psutil
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from riayn import native
from riayn.data import load_dataset, save_knn_graph
from riayn.eval import recall_at_k
from riayn.eval.recall import drop_self
from riayn.graph.pool import with_self
from riayn.utils.config import PROJECT_ROOT, load_yaml, make_run_dir
from riayn.utils.grid import expand

PARAM_FIELDS = ("leaf_size", "min_leaf", "leader_frac", "max_leaders", "fanout", "assign_temperature",
                "k_leaf", "c_leaf", "sample", "reverse", "gate_z", "asym_part", "asym_leaf", "asym_nnd",
                "shortlist", "sub_words", "rep_mode", "rep_tau", "rep_draws", "vp_overlap", "hardcore", "chunk_weight",
                "leader_dist", "leader_alpha", "route_top", "route_probe", "rev_beta", "leaf_words", "leaf_rho")
STAGE_FIELDS = ("ea_z", "bandit", "bernoulli", "kappa", "pmin", "partition", "part_tau", "part_shared", "part_R", "leaf", "nnd", "rank_tau", "rank_R", "rank_shared", "chunks")


BANDIT_ARMS = {
    "z": [{"z": 0.5}, {"z": 1.0}, {"z": 2.0}, {"z": 3.0}],
    "zb": [{"z": 1.0}, {"z": 2.0}, {"bernoulli": True, "kappa": 1.0, "pmin": 0.0},
           {"bernoulli": True, "kappa": 4.0, "pmin": 0.0}],
}


def to_params(s: dict, seed: int, threads: int) -> native.NativeParams:
    kw = {f: s[f] for f in PARAM_FIELDS if f in s and s[f] is not None}
    # stage values "fastscan" = the sketch-based stage with the asymmetric estimator
    kw["asym_part"] = s.get("partition") == "fastscan"
    kw["vp_part"] = s.get("partition") == "vp"
    if s.get("partition") != "shortlist":   # shortlist only means something with partition: shortlist
        kw["shortlist"] = 0
    kw["asym_leaf"] = s.get("leaf") == "fastscan"
    kw["asym_nnd"] = s.get("nnd") == "fastscan"
    if "reverse" not in kw and "sample" in kw:  # reverse: null -> same as sample
        kw["reverse"] = kw["sample"]
    if "fanout" in kw:  # written as "3,1" in the config (a YAML list would be read as a sweep)
        kw["fanout"] = [int(x) for x in str(kw["fanout"]).split(",")]
    return native.NativeParams(threads=threads, seed=seed, **kw)


def main(cfg_path: str) -> None:
    cfg = load_yaml(cfg_path)
    seed, threads = cfg["seed"], cfg.get("threads") or 0
    dcfg = cfg["dataset"]
    ds = load_dataset(dcfg["config"], n=dcfg.get("subsample"), seed=seed,
                      representation=dcfg.get("representation", "float"), gold_cols=dcfg.get("gold_cols"),
                      gold_dists=dcfg.get("gold_dists", True))
    proc = psutil.Process()
    print(f"{ds.name}: n={ds.n} d={ds.d} dtype={ds.X.dtype} k={ds.k} load={ds.meta['load_seconds']:.2f}s "
          f"(native lib v{native.lib().riayn_version()})"
          + (f" clipped={ds.meta['clipped_fraction']:.2e}" if "clipped_fraction" in ds.meta else ""))
    run_dir = make_run_dir(cfg["name"], cfg)
    settings = [s for spec in cfg["methods"] for s in expand(spec, cfg.get("defaults"))]
    summary, trace = [], []
    sketches: dict[tuple, native.Sketch] = {}

    def sketch(R, tau, sk_seed, shared=False):
        if float(tau) == 0.0:  # the sign sketch is deterministic: one copy serves everything
            R, sk_seed, shared = 1, 0, False
        key = (int(R), float(tau), int(sk_seed), bool(shared))
        if key not in sketches:
            sketches[key] = native.Sketch(ds.X, R=int(R), tau=float(tau), seed=int(sk_seed), threads=threads,
                                          shared=bool(shared))
            print(f"  sketch R={R} tau={tau} shared={bool(shared)}: {sketches[key].seconds:.2f}s "
                  f"({ds.n * int(R) * sketches[key].W * 8 / 2**20:.0f} MB)")
        return sketches[key]

    # Official Task 1 recall: k neighbours *without* self (the pool never holds self).
    # recall_metric: with_self gives the older sisap_bench.cpp number (self + k-1 neighbours).
    official = cfg.get("recall_metric", "official") == "official"
    gold_ns = drop_self(ds.gold, ds.k) if official else None   # gold without self, once (blockwise)
    if official and cfg.get("drop_gold_with_self", False):
        ds.gold = None                                          # save memory at full scale

    def rec(pool):
        if official:
            return recall_at_k(pool[0][:, :ds.k], gold_ns, ds.k)
        return recall_at_k(with_self(pool[0], pool[1], ds.k)[0], ds.gold, ds.k)

    def mem_gb():
        mi = proc.memory_info()
        return mi.rss / 1e9, getattr(mi, "peak_wset", mi.rss) / 1e9

    target = cfg.get("target_recall")          # e.g. 0.8 (the Task 1 threshold)
    stop_at_target = cfg.get("stop_at_target", False)
    # stop_rule: gold (oracle, not deployable) | sample (Monte Carlo estimate on random points, deployable)
    stop_rule = cfg.get("stop_rule", "gold")
    stopper, strat = None, False
    if stop_rule == "sample":
        sc = cfg.get("sample_stop", {})
        stopper = native.SampleStop(ds.X, ds.k, m=sc.get("m", 300), z=sc.get("z", 1.0),
                                    seed=sc.get("seed", seed + 7), threads=threads)
        stop_margin = sc.get("margin", 0.0)
        strat = sc.get("stratified", False)   # older configs: plain estimator, as run then
        print(f"sample stop: m={len(stopper.sample)} z={stopper.z} margin={stop_margin} "
              f"({stopper.seconds:.2f}s, charged to every setting)")

    for sid, s in enumerate(settings):
        print(f"\n== setting {sid}: {s}")
        pool = native.new_pool(ds.n, s["pool"])
        elapsed, leaf_points, n_leaves, exact, ham = 0.0, 0, 0, 0, 0
        part = rank = None
        charged = set()
        if stopper is not None:
            elapsed += stopper.seconds     # built once per index; charged in full to every setting
        if s.get("partition", "float") in ("sketch", "fastscan", "shortlist", "vp"):
            # vp trees draw their randomness from pivots: one sign sketch serves every tree (part_R sketches
            # cycled if part_tau > 0); the other partitions use one sketch replica per tree
            part_R = s.get("part_R", 1) if s.get("partition") == "vp" else s["replicas"]
            part = sketch(part_R, s["part_tau"], seed + 1, s.get("part_shared", False))
            elapsed += part.seconds
            charged.add(id(part))
        if s.get("leaf", "gemm") in ("hamming", "fastscan") or s.get("nnd", "gemm") in ("gate", "fastscan"):
            rk = (1, 0.0) if float(s.get("rank_tau", 0.0)) == 0.0 else (s.get("rank_R", 1), s["rank_tau"])
            rank = sketch(rk[0], rk[1], seed + 2, s.get("rank_shared", False))
            if id(rank) not in charged:  # the same sign sketch may serve both stages
                elapsed += rank.seconds
        leaf_rank = rank if s.get("leaf", "gemm") in ("hamming", "fastscan") else None
        nnd_rank = rank if s.get("nnd", "gemm") in ("gate", "fastscan") else None
        for rep in range(s["replicas"]):
            t0 = time.perf_counter()
            st = native.forest(ds.X, pool, to_params(s, seed + 1000 * rep, threads), replicas=1,
                               part=part, first_replica=rep % part.R if part is not None and part.R > 1 else 0,
                               rank=leaf_rank)
            elapsed += time.perf_counter() - t0
            exact += st["exact"]
            ham += st["hamming"]
            leaf_points += st["leaf_points"]
            n_leaves += st["n_leaves"]
            r = rec(pool)
            trace.append({"setting": sid, "stage": "forest", "step": rep + 1, "recall": r, "seconds": elapsed,
                          "seconds_partition": st["seconds_partition"], "seconds_leaves": st["seconds_leaves"]})
            print(f"  replica {rep + 1}: recall={r:.4f} t={elapsed:.2f}s "
                  f"(partition {st['seconds_partition']:.2f}s, leaves {st['seconds_leaves']:.2f}s, "
                  f"{st['n_leaves']} leaves, x{st['leaf_points'] / ds.n:.2f} replication)")
        recall_forest, t_forest = trace[-1]["recall"], elapsed

        p = to_params(s, seed, threads)
        chunks = int(s.get("chunks", 1))   # > 1: iteration in random chunks, sample check after each
        done = False
        # Monte Carlo bandit: per chunk, Thompson sampling over gate arms, reward = paired recall gain / s
        bandit, arm_log = None, []
        partial_total = 0
        if s.get("bandit") and stopper is not None:
            from riayn.bandit import ThompsonBandit
            bandit = ThompsonBandit(BANDIT_ARMS[s["bandit"]], discount=s.get("bandit_discount", 0.7), seed=seed)
        per_prev = stopper.per_point(pool[0]) if stopper is not None else None
        for it in range(s["iterations"]):
            if chunks > 1 and nnd_rank is not None and not s.get("asym_nnd", False):
                parts = []
                sess = native.NNDChunks(ds.X, pool, p, it, rank=nnd_rank)
                try:
                    for c in range(chunks):
                        arm_i, arm = None, {}
                        if bandit is not None:
                            arm_i = bandit.choose()
                            arm = bandit.arms[arm_i]
                        elif s.get("bernoulli"):
                            arm = {"bernoulli": True, "kappa": s.get("kappa", 1.0), "pmin": s.get("pmin", 0.0)}
                        t0 = time.perf_counter()
                        parts.append(sess.join(c / chunks, (c + 1) / chunks, gate_z=arm.get("z"),
                                               bernoulli=arm.get("bernoulli", False), kappa=arm.get("kappa", 1.0),
                                               pmin=arm.get("pmin", 0.0), ea_z=s.get("ea_z", 0.0)))
                        dt_join = time.perf_counter() - t0
                        elapsed += dt_join
                        if stopper is not None and (bandit is not None or (stop_at_target and target)):
                            t0 = time.perf_counter()
                            per_now = stopper.per_point(pool[0])
                            if bandit is not None:
                                dlt = per_now - per_prev
                                bandit.update(arm_i, float(dlt.mean() / dt_join),
                                              float(dlt.std(ddof=1) / np.sqrt(len(dlt)) / dt_join + 1e-6))
                                arm_log.append((it + (c + 1) / chunks, arm_i, float(dlt.mean()), dt_join))
                            per_prev = per_now
                            ok_c, est_c, se_c = (stopper.ok(pool[0], target + stop_margin, pool[1] if strat else None)
                                                 if stop_at_target and target else (False, 0, 0))
                            elapsed += time.perf_counter() - t0
                            if ok_c:
                                r = rec(pool)
                                trace.append({"setting": sid, "stage": "nndescent", "step": it + (c + 1) / chunks,
                                              "recall": r, "seconds": elapsed, "sample_est": est_c, "sample_se": se_c})
                                print(f"  iter {it + (c + 1) / chunks:.3f}: recall={r:.4f} t={elapsed:.2f}s "
                                      f"sample={est_c:.4f}+-{se_c:.4f} (stopped mid-iteration)")
                                done = True
                                break
                finally:
                    sess.close()
                if done:
                    break
                st = {k: sum(q[k] for q in parts) for k in ("updates", "pairs", "exact", "hamming", "partial")}
                partial_total += st["partial"]
                st["calib_sigma"] = parts[0]["calib_sigma"]
            else:
                t0 = time.perf_counter()
                st = native.nnd_iteration(ds.X, pool, p, it, rank=nnd_rank)
                elapsed += time.perf_counter() - t0
            exact += st["exact"]
            ham += st["hamming"]
            changed = st["updates"] / (ds.n * s["pool"])
            r = rec(pool)
            est = se = float("nan")
            sample_ok = False
            if stopper is not None:
                t0 = time.perf_counter()
                sample_ok, est, se = stopper.ok(pool[0], target + stop_margin, pool[1] if strat else None)
                elapsed += time.perf_counter() - t0
            trace.append({"setting": sid, "stage": "nndescent", "step": it + 1, "recall": r, "seconds": elapsed,
                          "sample_est": est, "sample_se": se,
                          "changed": changed, "pairs_per_point": st["pairs"] / ds.n,
                          "exact_per_point": st["exact"] / ds.n, "calib_sigma": st["calib_sigma"]})
            print(f"  iter {it + 1}: recall={r:.4f} changed={changed:.4f} "
                  f"pairs/pt={st['pairs'] / ds.n:.0f} exact/pt={st['exact'] / ds.n:.0f} t={elapsed:.2f}s"
                  + (f" sample={est:.4f}+-{se:.4f}" if stopper is not None else ""))
            if changed < s["delta"]:
                break
            if stop_at_target and target:
                if stopper is not None and sample_ok:
                    break
                if stopper is None and r >= target:
                    break

        stop_row = next((tr for tr in reversed(trace) if tr["setting"] == sid), None)
        out_i, out_s = with_self(pool[0], pool[1], ds.k)
        hit = [tr for tr in trace if tr["setting"] == sid and target and tr["recall"] >= target]
        row = {"setting": sid, **s, "recall_forest": recall_forest,
               "time_at_target_s": hit[0]["seconds"] if hit else float("nan"),
               "recall_at_target": hit[0]["recall"] if hit else float("nan"),
               "iterations_at_target": (hit[0]["step"] if hit[0]["stage"] == "nndescent" else 0) if hit else -1,
               "recall": trace[-1]["recall"],  # metric chosen by recall_metric
               "recall_official": recall_at_k(pool[0][:, :ds.k], gold_ns, ds.k) if official else float("nan"),
               "partial_per_point": partial_total / ds.n,
               "arms": " ".join(str(a) for _, a, _, _ in arm_log) if arm_log else "",
               "stop_seconds": stop_row["seconds"], "stop_iterations": stop_row["step"] if stop_row["stage"] == "nndescent" else 0,
               "stop_sample_est": stop_row.get("sample_est", float("nan")),
               "recall_with_self": recall_at_k(out_i, ds.gold, ds.k) if ds.gold is not None else float("nan"),
               "rss_gb": mem_gb()[0], "peak_gb": mem_gb()[1], "load_s": ds.meta.get("load_seconds", 0.0),
               "replication": leaf_points / (ds.n * s["replicas"]), "n_leaves": n_leaves,
               "time_forest_s": t_forest, "time_total_s": elapsed,
               "exact_per_point": exact / ds.n, "hamming_per_point": ham / ds.n}
        summary.append(row)
        print(f"  final recall@{ds.k} = {row['recall_official']:.4f} (official, no self; with self {row['recall_with_self']:.4f}; rss {row['rss_gb']:.1f} GB, peak {row['peak_gb']:.1f} GB), "
              f"total {elapsed:.2f}s" + (f"; reached {target} at {row['time_at_target_s']:.2f}s" if target else ""))
        if cfg.get("save_graphs", False):
            save_knn_graph(run_dir / f"graph_{sid}.h5", out_i, out_s, setting=str(s))
        pd.DataFrame(summary).to_csv(run_dir / "summary.csv", index=False)
        pd.DataFrame(trace).to_csv(run_dir / "trace.csv", index=False)

    plot(pd.DataFrame(trace), pd.DataFrame(summary),
         PROJECT_ROOT / "figures" / "exploratory" / f"{cfg['name']}_{run_dir.name}.png")
    if target:
        df = pd.DataFrame(summary).sort_values("time_at_target_s")
        cols = [c for c in ("setting", "label", "time_at_target_s", "recall_at_target", "iterations_at_target",
                            "recall", "time_total_s") if c in df]
        print(f"\nfastest to recall {target}:\n" + df[cols].head(15).to_string(index=False))
    print(f"\nresults: {run_dir}")


def plot(trace, summary, out):
    varying = [c for c in summary.columns if c in PARAM_FIELDS + STAGE_FIELDS + ("replicas", "pool", "delta")
               and summary[c].astype(str).nunique() > 1]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for sid, g in trace.groupby("setting"):
        row = summary[summary.setting == sid].iloc[0]
        label = ", ".join(f"{c}={row[c]}" for c in varying) or f"setting {sid}"
        if "label" in row and isinstance(row["label"], str):
            label = f"{row['label']}: {label}" if label else row["label"]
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
    main(sys.argv[1] if len(sys.argv) > 1 else "configs/experiments/native_knn_wikipedia.yaml")
