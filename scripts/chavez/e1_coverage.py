"""E1: where RIAYN's recall is won and lost, by SOLO's accounting (recall = coverage - filter loss + gain).

For each forest and seed:
  coverage     fraction of true (point, neighbour) pairs that share at least one leaf of the partition
  after leaves fraction of true pairs in the pool after the leaf stage; the difference is the filter loss
  final        after NN-descent has converged; split by the state of the pair after the forest
Controls: c_leaf = 511 computes every pair of every leaf, so its recall must equal the coverage up to the int8
ranking. The script also asserts that no pair is in the pool right after the forest without sharing a leaf.

    python scripts/chavez/e1_coverage.py        # results/chavez/e1_coverage.csv, e1_control.csv
"""
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from common import K, OUT, SEEDS, found, leaves_of, load, native, params, share_leaf

FORESTS = ("1,1", "2,1", "3,2,1", "4,2,1")
ITERS = 10


def one_seed(Q, sign, gold, seed):
    n, rows, ctrl = len(Q), [], []
    for name in FORESTS:
        p, P, _ = params(seed, 1, fanout=name)                    # one thread: the partition is reproducible
        leaves = leaves_of(Q, sign, seed, 1, fanout=name)
        cov, copies = share_leaf(leaves, gold, n)
        pairs = sum(len(x) * (len(x) - 1) // 2 for x in leaves) / n
        pool = native.new_pool(n, P)
        st = native.forest(Q, pool, p, part=sign, rank=sign)
        f0 = found(pool[0][:, :K], gold)
        assert not (f0 & ~cov).any(), "these are not the forest's leaves"
        if name == "3,2,1":
            for c in (8, 16, 32, 64, 511):
                pc, P, _ = params(seed, 1, fanout=name, c_leaf=c)
                q = native.new_pool(n, P)
                s2 = native.forest(Q, q, pc, part=sign, rank=sign)
                ctrl.append(dict(seed=seed, c_leaf=c, coverage=cov.mean(), recall=found(q[0][:, :K], gold).mean(),
                                 exact_per_point=s2["exact"] / n))
        pn, P, _ = params(seed, 6, fanout=name)
        for it in range(ITERS):
            native.nnd_iteration(Q, pool, pn, it, rank=sign)
            if it == 1:
                it2 = found(pool[0][:, :K], gold).mean()
        f1 = found(pool[0][:, :K], gold)
        rows.append(dict(fanout=name, seed=seed, copies=copies, leaf_pairs_per_point=pairs,
                         exact_per_point=st["exact"] / n, coverage=cov.mean(), after_leaves=f0.mean(),
                         filter_loss=(cov & ~f0).mean(), after_2_iters=it2, final=f1.mean(), kept=f1[f0].mean(),
                         recovered_filtered=f1[cov & ~f0].mean(), recovered_uncovered=f1[~cov].mean()))
    return rows, ctrl


def main():
    Q, sign, gold = load()
    with ThreadPoolExecutor(len(SEEDS)) as ex:
        res = list(ex.map(lambda s: one_seed(Q, sign, gold, s), SEEDS))
    rows = pd.DataFrame([r for x in res for r in x[0]])
    ctrl = pd.DataFrame([r for x in res for r in x[1]])
    rows.to_csv(OUT / "e1_coverage.csv", index=False)
    ctrl.to_csv(OUT / "e1_control.csv", index=False)
    print(rows.groupby("fanout").agg(["mean", "std"]).drop(columns="seed").round(4).T.to_string())
    print(ctrl.groupby("c_leaf").mean().round(4).to_string())


if __name__ == "__main__":
    main()
