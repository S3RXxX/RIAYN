"""E3: three ways to know a graph's recall without the ground truth of every point.

a) Certificate (SOLO): predict the leaf-stage recall from the partition alone, on a sample of points with exact
   neighbours. recall(all leaf pairs) = coverage, so the sample coverage predicts it before any leaf is computed.
b) Stopping rules, replayed offline on the real trajectory of the base setting (one checkpoint per 1/8 iteration).
   `z-rule` is RIAYN's (post-stratified mean - 1.645 se >= 0.8). `bet` is a finite-sample test: with x_i the recall
   of sample point i, stop when prod(1 + lam (x_i - 0.8)) >= 1 / alpha, for one lam fixed in advance. If the true
   recall is mu < 0.8 this product has mean <= 1 (Maclaurin's inequality covers sampling without replacement), so by
   Markov P(stop) <= alpha. Per-point recall against the int8-exact neighbours never decreases during NN-descent
   and the product increases with every x_i, so the last checkpoint below 0.8 dominates all earlier ones: the risk
   over the *whole run* is <= alpha, with no correction for repeated looks.
   `hoeffding` is the classical bound, valid by the same argument.
c) Convergence (GRAFT's patience, for a whole graph): NN-descent's own signal is its update rate. The recall at a
   given update rate is read for different forests and samples: a rule that knows recall would give one value.
d) Calibrated early termination (Chavez, Patella, Bartolini): posterior R / (R - (1 - R) ln(1 - F(d))) that a
   point's first neighbour is right, from the recall@1 R and the distance CDF F of a sample.

    python scripts/chavez/e3_knowing_recall.py  # results/chavez/e3_{certificate,stop,converge,posterior}.csv
    python scripts/chavez/e3_knowing_recall.py --cost   # e3_sample_cost.csv
"""
import sys

import numpy as np
import pandas as pd

from common import K, OUT, SEEDS, found, gold8, leaves_of, load, native, params, share_leaf

REPS, TARGET, ALPHA, ITERS = {300: 10000, 1000: 4000, 3000: 2000}, 0.8, 0.05, 6


def certificate(Q, sign, g8, rng):
    n, rows = len(Q), []
    for fo in ("1,1", "2,1", "3,2,1", "4,2,1"):
        for seed in SEEDS:
            p, P, _ = params(seed, fanout=fo, c_leaf=511)
            cov, _ = share_leaf(leaves_of(Q, sign, seed, fanout=fo), g8, n)
            pool = native.new_pool(n, P)
            native.forest(Q, pool, p, part=sign, rank=sign)
            real = found(pool[0][:, :K], g8).mean()
            c = cov.mean(1)
            for m in (300, 1000, 3000):
                est = np.array([c[rng.choice(n, m, replace=False)].mean() for _ in range(2000)])
                rows.append(dict(fanout=fo, seed=seed, m=m, measured_recall=real, coverage_all=c.mean(),
                                 mean_abs_error=np.abs(est - real).mean(), p95_abs_error=np.quantile(np.abs(est - real), .95)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "e3_certificate.csv", index=False)
    print(df.groupby(["fanout", "m"]).mean(numeric_only=True).drop(columns="seed").round(4).to_string(), flush=True)


def trajectory(Q, sign, g8, gold, seed):
    n = len(Q)
    p, P, CH = params(seed)
    pool = native.new_pool(n, P)
    native.forest(Q, pool, p, part=sign, rank=sign)
    R, F, S, step = [], [], [], []

    def snap(t):
        R.append(found(pool[0][:, :K], g8).sum(1).astype(np.uint8))
        F.append(found(pool[0][:, :K], gold).mean())
        S.append(pool[1][:, K - 1].copy())
        step.append(t)
    snap(0.0)
    for it in range(ITERS):
        with native.NNDChunks(Q, pool, p, it, rank=sign) as s:
            for c in range(CH):
                s.join(c / CH, (c + 1) / CH)
                snap(it + (c + 1) / CH)
    return np.array(R), np.array(F), np.array(S), np.array(step), pool


def stopping(traj, seed, rng):
    R, F, S, step, _ = traj
    w = R.mean(1) / K >= 0.74      # earlier checkpoints are too far below the target for any rule to fire
    R, F, S, step = R[w], F[w], S[w], step[w]
    T, n = R.shape
    mu8 = R.mean(1) / K
    drops = int((np.diff(R.astype(int), axis=0) < 0).sum())
    last_bad = np.flatnonzero(mu8 < TARGET).max()
    print(f"seed {seed}: per-point recall drops {drops} of {n * (T - 1)}; int8 recall crosses 0.8 at {step[last_bad + 1]},"
          f" float recall there {F[last_bad + 1]:.4f}; end {mu8[-1]:.4f} / {F[-1]:.4f}", flush=True)
    strata = np.empty(R.shape, np.uint8)
    for t in range(T):
        strata[t] = np.searchsorted(np.quantile(S[t], np.linspace(0, 1, 11)[1:-1]), S[t])
    rows = []
    for m in (300, 1000, 3000):
        reps = REPS[m]
        hit = {}
        for b in range(0, reps, 500):
            idx = np.stack([rng.choice(n, m, replace=False) for _ in range(500)])
            ok = {k: [] for k in ("z-rule", "hoeffding", "bet 0.5", "bet 0.75", "bet 1.0")}
            for t in range(T):
                x = R[t][idx].astype(np.float32) / K
                h = strata[t][idx]
                est = var = 0.0
                for q in range(10):
                    w = h == q
                    c = np.maximum(w.sum(1), 1)
                    mean = (x * w).sum(1) / c
                    est = est + 0.1 * mean
                    var = var + 0.01 * (((x - mean[:, None]) ** 2 * w).sum(1) / np.maximum(c - 1, 1)) / c
                ok["z-rule"].append(est - 1.645 * np.sqrt(var) >= TARGET)
                ok["hoeffding"].append(x.mean(1) - np.sqrt(np.log(1 / ALPHA) / (2 * m)) >= TARGET)
                for lam in (0.5, 0.75, 1.0):
                    ok[f"bet {lam}"].append(np.log1p(lam * (x - TARGET)).sum(1) >= np.log(1 / ALPHA))
            for k, v in ok.items():
                v = np.array(v)
                hit.setdefault(k, []).append(np.where(v.any(0), v.argmax(0), T))
        for k, v in hit.items():
            v = np.concatenate(v)
            fin = v[v < T]
            rows.append(dict(seed=seed, m=m, rule=k, reps=len(v), p_stop_below_int8=(mu8[fin] < TARGET).sum() / len(v),
                             p_stop_below_float=(F[fin] < TARGET).sum() / len(v), never=(v == T).mean(),
                             mean_step=step[fin].mean() if len(fin) else np.nan,
                             extra_steps=step[fin].mean() - step[last_bad + 1] if len(fin) else np.nan,
                             mean_float_recall=F[fin].mean() if len(fin) else np.nan))
    return rows


def converge(Q, sign, gold):
    rows = []
    for fo, smp in (("1,1", 4), ("1,1", 8), ("2,1", 8), ("3,2,1", 4), ("3,2,1", 8), ("4,2,1", 8), ("3,2,1", 20)):
        for seed in SEEDS:
            p, P, _ = params(seed, fanout=fo, sample=smp, reverse=smp)
            pool = native.new_pool(len(Q), P)
            native.forest(Q, pool, p, part=sign, rank=sign)
            for it in range(15):
                u = native.nnd_iteration(Q, pool, p, it, rank=sign)["updates"] / pool[0].size
                rows.append(dict(fanout=fo, sample=smp, seed=seed, iteration=it + 1, update_rate=u,
                                 recall=found(pool[0][:, :K], gold).mean()))
                if u < 1e-3:
                    break
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "e3_converge.csv", index=False)
    print(df.groupby(["fanout", "sample", "seed"]).tail(1).groupby(["fanout", "sample"]).mean().round(4).to_string(), flush=True)


def posterior(Q, g8, traj, seed, rng):
    """First neighbour only (k = 1), at several stages of the same run. F is the CDF of the true 1-NN distance."""
    R, _, _, step, pools = traj
    n = len(Q)
    dist = lambda a: -np.concatenate([np.einsum("ij,ij->i", Q[s:s + 20000].astype(np.float32),
                                      Q[a[s:s + 20000]].astype(np.float32)) for s in range(0, n, 20000)])
    d_true = dist(g8[:, 0])
    rows = []
    for stage, ids in pools.items():
        a = ids[:, 0]
        d = dist(a)
        ok = d <= d_true
        cal = rng.choice(n, 1000, replace=False)
        ev = np.setdiff1d(np.arange(n), cal)
        R1 = ok[cal].mean()
        Fd = np.searchsorted(np.sort(d_true[cal]), d[ev], side="right") / (len(cal) + 1)
        post = R1 / (R1 - (1 - R1) * np.log1p(-Fd))
        for lo, hi in ((0, .5), (.5, .7), (.7, .8), (.8, .9), (.9, .95), (.95, 1.01)):
            w = (post >= lo) & (post < hi)
            if w.sum() >= 100:
                rows.append(dict(seed=seed, stage=stage, recall1=R1, bin=f"{lo}-{min(hi, 1)}", share=w.mean(),
                                 predicted=post[w].mean(), actual=ok[ev][w].mean()))
    return rows


def sample_cost(Q, sign):
    """Seconds to build the exact sample, with and without RIAYN's Hamming prefilter (8 threads, best of 3)."""
    rows = []
    for m in (300, 1000, 3000):
        for L in (0, 2000):
            t = [native.SampleStop(Q, K, m=m, seed=s, threads=8, sketch=sign, prefilter=L).seconds for s in range(3)]
            rows.append(dict(m=m, prefilter=L, seconds=min(t)))
    pd.DataFrame(rows).to_csv(OUT / "e3_sample_cost.csv", index=False)
    print(pd.DataFrame(rows).to_string())


def main():
    Q, sign, gold = load()
    g8 = gold8(Q)
    rng = np.random.default_rng(0)
    if "--cost" in sys.argv:            # run alone: it is a timing
        return sample_cost(Q, sign)
    certificate(Q, sign, g8, rng)
    converge(Q, sign, gold)
    rows, post = [], []
    for seed in SEEDS:
        tr = trajectory(Q, sign, g8, gold, seed)
        rows += stopping(tr, seed, rng)
        p, P, _ = params(seed)
        pool = native.new_pool(len(Q), P)
        native.forest(Q, pool, p, part=sign, rank=sign)
        pools = {"forest": pool[0].copy()}
        for it in range(3):
            native.nnd_iteration(Q, pool, p, it, rank=sign)
            pools[f"iteration {it + 1}"] = pool[0].copy()
        post += posterior(Q, g8, (*tr[:4], pools), seed, rng)
        pd.DataFrame(rows).to_csv(OUT / "e3_stop.csv", index=False)
        pd.DataFrame(post).to_csv(OUT / "e3_posterior.csv", index=False)
    print(pd.DataFrame(rows).groupby(["m", "rule"]).mean(numeric_only=True).drop(columns="seed").round(4).to_string())
    print(pd.DataFrame(post).groupby(["stage", "bin"]).mean(numeric_only=True).drop(columns="seed").round(3).to_string())


if __name__ == "__main__":
    main()
