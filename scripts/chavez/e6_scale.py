"""E6: do the findings of E1-E3 hold at 2M points? (10,000 random query points with exact neighbours)

1. Accounting of the leaf stage: coverage and filter loss, for two forests.
2. The stall: NN-descent to convergence for three rules, and the share of missing pairs with no common neighbour.
3. The sample: seconds to compute it for m = 300/1000/3000, and the stopping rules replayed on the real trajectory
   (samples drawn from the 10,000 points, per-point recall against the int8-exact neighbours as in E3).

    python scripts/chavez/e6_scale.py [seed]  # default 42; other seeds skip the timing and add rows to results/chavez/e6_{account,arms,cost,stop}.csv
"""
import sys
import time

import numpy as np
import pandas as pd

from common import CACHE, K, OUT, THREADS, cover, found, leaves_of, load_set, membership, native, pairs_per_point, params

TARGET, ALPHA = 0.8, 0.05
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42


def save(rows, name):
    """Replace this seed's rows in results/chavez/e6_<name>.csv."""
    f = OUT / f"e6_{name}.csv"
    new = pd.DataFrame(rows).assign(seed=SEED)
    if f.exists():
        old = pd.read_csv(f)
        old = old if "seed" in old else old.assign(seed=42)
        new = pd.concat([old[old.seed != SEED], new])
    new.to_csv(f, index=False)


def neighbours(ids, need):
    """Undirected neighbour sets of the points `need` in the graph `ids` (n, P)."""
    slot = np.full(len(ids), -1, np.int64)
    slot[need] = np.arange(len(need))
    nb = [set(r[r >= 0].tolist()) for r in ids[need]]
    for s in range(0, len(ids), 200000):
        b = ids[s:s + 200000]
        t = np.where(b >= 0, slot[b], -1)
        i, j = np.nonzero(t >= 0)
        for a, c in zip((i + s).tolist(), t[i, j].tolist()):
            nb[c].add(a)
    return slot, nb


def stall(pool, q, gold):
    f = found(pool[0][q, :K], gold)
    i, j = np.nonzero(~f)
    slot, nb = neighbours(pool[0], np.unique(np.r_[q, gold[i, j]]))
    reach = np.array([not nb[slot[a]].isdisjoint(nb[slot[b]]) for a, b in zip(q[i], gold[i, j])])
    in20 = found(pool[0][q], gold)[i, j]
    return dict(recall=f.mean(), missing=1 - f.mean(), missing_reachable=(reach & ~in20).sum() / f.size,
                missing_unreachable=(~reach & ~in20).sum() / f.size, missing_in_top20=in20.sum() / f.size)


def replay(R, step, S, rng):
    T, n = R.shape
    mu = R.mean(1)
    print("recall at each checkpoint", dict(zip(step.tolist(), mu.round(4).tolist())))
    first = step[np.flatnonzero(mu >= TARGET).min()]
    strata = np.stack([np.searchsorted(np.quantile(s, np.linspace(0, 1, 11)[1:-1]), s) for s in S])
    rows = []
    for m, reps in ((300, 10000), (1000, 4000)):
        hit = {}
        for b in range(0, reps, 500):
            idx = np.stack([rng.choice(n, m, replace=False) for _ in range(500)])
            ok = {k: [] for k in ("z-rule", "bet 0.5", "bet 0.75")}
            for t in range(T):
                x, h = R[t][idx], strata[t][idx]
                est = var = 0.0
                for g in range(10):
                    w = h == g
                    c = np.maximum(w.sum(1), 1)
                    mean = (x * w).sum(1) / c
                    est = est + 0.1 * mean
                    var = var + 0.01 * (((x - mean[:, None]) ** 2 * w).sum(1) / np.maximum(c - 1, 1)) / c
                ok["z-rule"].append(est - 1.645 * np.sqrt(var) >= TARGET)
                for lam in (0.5, 0.75):
                    ok[f"bet {lam}"].append(np.log1p(lam * (x - TARGET)).sum(1) >= np.log(1 / ALPHA))
            for k, v in ok.items():
                v = np.array(v)
                hit.setdefault(k, []).append(np.where(v.any(0), v.argmax(0), T))
        for k, v in hit.items():
            v = np.concatenate(v)
            fin = v[v < T]
            rows.append(dict(m=m, rule=k, reps=len(v), p_stop_below=(mu[fin] < TARGET).sum() / len(v),
                             never=(v == T).mean(), mean_step=step[fin].mean(), first_good_step=first))
    return rows


def main():
    t0 = time.perf_counter()
    Q, sign, q, gold = load_set("wiki2m")
    n = len(Q)
    print(f"loaded {n} in {time.perf_counter() - t0:.0f}s", flush=True)

    cost = [] if SEED != 42 else [dict(m=m, prefilter=L, seconds=min(native.SampleStop(Q, K, m=m, seed=s, threads=THREADS, sketch=sign,
                                                                 prefilter=L).seconds for s in range(1 if L == 0 else 2)))
            for m in (300, 1000, 3000) for L in (2000, 0)]
    if cost:
        pd.DataFrame(cost).to_csv(OUT / "e6_cost.csv", index=False)
        print(pd.DataFrame(cost).to_string(), flush=True)

    f = CACHE / "wiki2m_gold8.npy"
    if not f.exists():
        np.save(f, native.exact_sample(Q, q, K, THREADS)[0])
    g8 = np.load(f)
    print(f"int8 neighbours ready, {time.perf_counter() - t0:.0f}s; int8 vs float {found(g8, gold).mean():.4f}", flush=True)

    acc = []
    for fo in ("3,2,1", "4,2,1"):
        M = membership(leaves_of(Q, sign, SEED, fanout=fo), n)
        cov = cover(M, q, gold).mean()
        p, P, _ = params(SEED, fanout=fo)
        pool = native.new_pool(n, P)
        native.forest(Q, pool, p, part=sign, rank=sign)
        r = found(pool[0][q, :K], gold).mean()
        acc.append(dict(fanout=fo, copies=(M >= 0).sum(1).mean(), coverage=cov, filter_loss=cov - r, after_leaves=r,
                        pairs=pairs_per_point(np.bincount(M[M >= 0]), n)))
        print(acc[-1], flush=True)
        del M, pool
    save(acc, "account")

    arms = []
    for arm, smp, gate in (("base", 8, True), ("no gate", 8, False), ("sample 20", 20, True)):
        p, P, CH = params(SEED, sample=smp, reverse=smp)
        pool = native.new_pool(n, P)
        native.forest(Q, pool, p, part=sign, rank=sign)
        R, S, step, exact = [], [], [], 0

        def snap(t):
            R.append(found(pool[0][q, :K], g8).mean(1))
            S.append(pool[1][q, K - 1].copy())
            step.append(t)
        for it in range(12):
            if arm == "base" and it < 6:
                snap(float(it))
                with native.NNDChunks(Q, pool, p, it, rank=sign) as s:
                    for c in range(CH):
                        s.join(c / CH, (c + 1) / CH)
                        if c + 1 < CH:
                            snap(it + (c + 1) / CH)
                continue
            st = native.nnd_iteration(Q, pool, p, it, rank=sign if gate else None)
            exact += st["exact"]
            if st["updates"] / (n * P) < 1e-3:
                break
        arms.append(dict(arm=arm, iterations=it + 1, **stall(pool, q, gold)))
        print({k: round(float(v), 4) if not isinstance(v, str) else v for k, v in arms[-1].items()},
              f"{time.perf_counter() - t0:.0f}s", flush=True)
        save(arms, "arms")
        if arm == "base":
            rows = replay(np.array(R), np.array(step), np.array(S), np.random.default_rng(0))
            save(rows, "stop")
            print(pd.DataFrame(rows).round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
