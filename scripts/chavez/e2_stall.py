"""E2: why NN-descent stalls, and which points it misses.

1. Run NN-descent to convergence under four rules (gate on/off, neighbour samples 8 or 20) and classify each true
   neighbour still missing: could one more join have proposed it? NN-descent only ever compares two points that are
   both adjacent (either direction) to a common point, so a missing pair (p, q) is
     reachable    p and q have a common neighbour in the undirected top-20 graph: sampling or the gate skipped it
     unreachable  they have none: no local join on this graph can propose it
2. For the base rule, relate per-point recall to properties of the *true* 15-NN graph, by decile: local clustering
   (fraction of neighbour pairs that are linked, Dense's hardness measure), in-degree, similarity of the 15th
   neighbour. Spearman correlations are over all points.

3. The same test on the true graph itself (undirected 15-NN): the fraction of true pairs without a common neighbour
   even there, i.e. pairs that a perfect graph would not let a local join propose.

    python scripts/chavez/e2_stall.py           # results/chavez/e2_arms.csv, e2_deciles.csv, e2_corr.csv, e2_truth.csv
"""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr

from common import K, OUT, SEEDS, found, load, native, params

ARMS = {"base": (8, True), "no gate": (8, False), "sample 20": (20, True), "no gate, sample 20": (20, False)}
ITERS = 15


def graph(ids):
    n, k = ids.shape
    m = ids.ravel() >= 0
    A = sparse.csr_matrix((np.ones(m.sum(), np.int32), (np.repeat(np.arange(n), k)[m], ids.ravel()[m])), (n, n))
    A = A + A.T
    A.data[:] = 1
    return A


def common_neighbour(A, a, b):
    out = np.empty(len(a), bool)
    for s in range(0, len(a), 100000):
        out[s:s + 100000] = np.asarray(A[a[s:s + 100000]].multiply(A[b[s:s + 100000]]).sum(1)).ravel() > 0
    return out


def main():
    Q, sign, gold = load()
    n = len(Q)
    # hardness measures on the true graph
    links = np.zeros(n, np.int32)
    for j in range(K):                       # is gold[p, j] linked (either direction) to another neighbour of p?
        for l in range(j + 1, K):
            a, b = gold[:, j], gold[:, l]
            links += (gold[a] == b[:, None]).any(1) | (gold[b] == a[:, None]).any(1)
    s15 = np.empty(n, np.float32)
    for s in range(0, n, 20000):
        s15[s:s + 20000] = np.einsum("ij,ij->i", Q[s:s + 20000].astype(np.float32),
                                     Q[gold[s:s + 20000, -1]].astype(np.float32))
    X = {"clustering": links / (K * (K - 1) / 2), "in-degree": np.bincount(gold.ravel(), minlength=n),
         "similarity of 15th": s15}

    i = np.repeat(np.arange(n), K)
    no_tri = ~common_neighbour(graph(gold), i, gold.ravel())
    truth = dict(mean_clustering=X["clustering"].mean(), zero_clustering=(links == 0).mean(),
                 zero_in_degree=(X["in-degree"] == 0).mean(), true_pairs_without_common_neighbour=no_tri.mean())
    pd.DataFrame([truth]).to_csv(OUT / "e2_truth.csv", index=False)
    print(truth, flush=True)

    arms, dec, cor = [], [], []
    for arm, (smp, gate) in ARMS.items():
        for seed in SEEDS:
            p, P, _ = params(seed, sample=smp, reverse=smp)
            pool = native.new_pool(n, P)
            native.forest(Q, pool, p, part=sign, rank=sign)
            hist, exact, pairs = [], 0, 0
            for it in range(ITERS):
                st = native.nnd_iteration(Q, pool, p, it, rank=sign if gate else None)
                exact += st["exact"]
                pairs += st["pairs"]
                hist.append(st["updates"] / (n * P))
                if hist[-1] < 1e-4:
                    break
            f = found(pool[0][:, :K], gold)
            i, j = np.nonzero(~f)
            reach = common_neighbour(graph(pool[0]), i, gold[i, j])
            in20 = found(pool[0], gold)[i, j]
            r = f.mean(1)
            arms.append(dict(arm=arm, seed=seed, iterations=it + 1, last_update_rate=hist[-1], recall=f.mean(),
                             missing=1 - f.mean(), missing_reachable=(reach & ~in20).sum() / f.size,
                             missing_unreachable=(~reach & ~in20).sum() / f.size, missing_in_top20=in20.sum() / f.size,
                             pairs_per_point=pairs / n, exact_per_point=exact / n, points_below_half=(r < 0.5).mean()))
            print({k: round(v, 5) if isinstance(v, float) else v for k, v in arms[-1].items()}, flush=True)
            if arm == "base":
                for name, x in X.items():
                    cor.append(dict(seed=seed, measure=name, spearman=spearmanr(x, r)[0]))
                    d = np.argsort(np.argsort(x, kind="stable"), kind="stable") * 10 // n
                    for h in range(10):
                        dec.append(dict(seed=seed, measure=name, decile=h + 1, mean_x=x[d == h].mean(),
                                        recall=r[d == h].mean()))
    pd.DataFrame(arms).to_csv(OUT / "e2_arms.csv", index=False)
    pd.DataFrame(dec).to_csv(OUT / "e2_deciles.csv", index=False)
    pd.DataFrame(cor).to_csv(OUT / "e2_corr.csv", index=False)
    print(pd.DataFrame(cor).groupby("measure").spearman.agg(["mean", "std"]))
    print(pd.DataFrame(dec).groupby(["measure", "decile"]).recall.mean().unstack().round(3).to_string())


if __name__ == "__main__":
    main()
