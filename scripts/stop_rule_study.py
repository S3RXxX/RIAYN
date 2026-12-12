"""Monte Carlo study of the sample-based stopping rule (no ground truth at run time).

1. Build a graph on Wikipedia small dev (200k, int8) with chunked NN-descent and save, after every
   1/8 iteration, each point's recall against the int8-exact gold (what the run-time sample sees)
   and the official recall against the float gold (the truth), plus cheap per-point covariates
   known for *all* points at run time: the pool's 15th similarity and the 15th-20th gap.
2. Replay the rule offline with many random samples (fixed per replicate, as in a real run):
   stop at the first checkpoint with est - z se >= 0.8. Report P(true recall < 0.8 at stop) and
   the mean checkpoint, for sample sizes m, z values and three estimators:
     plain   sample mean
     strat   post-stratified on deciles of the 15th similarity (weights from all points)
     reg     regression estimator with both covariates (control variates)

    python scripts/stop_rule_study.py
"""
import time

import numpy as np

from riayn import native
from riayn.data.io import load_dataset
from riayn.eval.recall import drop_self, recall_per_point
from riayn.utils.config import PROJECT_ROOT

K, CH, ITERS, REPS = 15, 8, 5, 10000
ds = load_dataset(PROJECT_ROOT / "configs/datasets/wikipedia.yaml", representation="int8", gold_cols=16)
X, n = ds.X, ds.n
gold_f = drop_self(ds.gold, K)
t0 = time.perf_counter()
gold8, _ = native.exact_sample(X, np.arange(n), K)
print(f"int8-exact gold for all {n} points: {time.perf_counter() - t0:.1f}s")

sign = native.Sketch(X, R=1, tau=0.0)
p = native.NativeParams(fanout=[3, 1], c_leaf=16, shortlist=10, leaf_size=512, min_leaf=32, leader_frac=0.005,
                        max_leaders=1000, k_leaf=16, sample=8, reverse=8, gate_z=2.0, seed=42)
pool = native.new_pool(n, 20)
native.forest(X, pool, p, part=sign, rank=sign)
R8, TRUE, COV, STEP = [], [], [], []
def snap(step):
    ids, sims = pool[0], pool[1]
    R8.append(recall_per_point(ids[:, :K], gold8, K).astype(np.float32))
    TRUE.append(float(recall_per_point(ids[:, :K], gold_f, K).mean()))
    COV.append(np.stack([sims[:, K - 1], sims[:, K - 1] - sims[:, -1]], 1).astype(np.float32))
    STEP.append(step)
snap(0.0)
for it in range(ITERS):
    with native.NNDChunks(X, pool, p, it, rank=sign) as s:
        for c in range(CH):
            s.join(c / CH, (c + 1) / CH)
            snap(it + (c + 1) / CH)
R8, TRUE, COV, STEP = np.array(R8), np.array(TRUE), np.array(COV), np.array(STEP)
first_true = STEP[np.argmax(TRUE >= 0.8)]
print("checkpoints:", len(STEP), " true recall crosses 0.8 at step", first_true,
      " mean int8-gold recall - true recall at crossing:",
      round(float(R8[np.argmax(TRUE >= 0.8)].mean() - TRUE[np.argmax(TRUE >= 0.8)]), 4))

rng = np.random.default_rng(0)
T = len(STEP)
# stratification on the 15th similarity, deciles per checkpoint (known for all points at run time)
edges = [np.quantile(COV[t, :, 0], np.linspace(0, 1, 11)[1:-1]) for t in range(T)]
strata = np.stack([np.searchsorted(edges[t], COV[t, :, 0]) for t in range(T)])          # (T, n)
popmean_cov = COV.mean(axis=1)                                                            # (T, 2)

def estimates(idx):
    """idx (reps, m) -> est, se for each estimator, arrays (T, reps)."""
    y = R8[:, idx]                                    # (T, reps, m)
    m = idx.shape[1]
    out = {}
    out["plain"] = (y.mean(2), y.std(2, ddof=1) / np.sqrt(m))
    # post-stratification (10 strata, equal population weights 0.1)
    st = strata[:, idx]
    est = np.zeros(y.shape[:2]); var = np.zeros(y.shape[:2])
    for h in range(10):
        mask = st == h
        cnt = mask.sum(2)
        cnt_safe = np.maximum(cnt, 1)
        mh = (y * mask).sum(2) / cnt_safe
        vh = ((y - mh[..., None]) ** 2 * mask).sum(2) / np.maximum(cnt - 1, 1)
        est += 0.1 * mh
        var += 0.01 * vh / cnt_safe
    out["strat"] = (est, np.sqrt(var))
    # regression estimator with 2 covariates
    x = COV[:, idx, :]                                # (T, reps, m, 2)
    xc = x - x.mean(2, keepdims=True)
    yc = y - y.mean(2, keepdims=True)
    Sxx = np.einsum("trmi,trmj->trij", xc, xc) + 1e-9 * np.eye(2)
    Sxy = np.einsum("trmi,trm->tri", xc, yc)
    b = np.linalg.solve(Sxx, Sxy[..., None])[..., 0]  # (T, reps, 2)
    est = y.mean(2) + np.einsum("tri,tri->tr", b, popmean_cov[:, None, :] - x.mean(2))
    res = yc - np.einsum("trmi,tri->trm", xc, b)
    out["reg"] = (est, np.sqrt((res ** 2).sum(2) / (m - 3) / m))
    return out

print(f"\n{'m':>5} {'est':>6} {'z':>5} {'P(stop<0.8)':>12} {'mean stop':>10} {'mean true@stop':>15} {'never':>6}")
rows = []
for m in (100, 300, 1000):
    acc = {}
    for b0 in range(0, REPS, 1000):
        idx = np.stack([rng.choice(n, m, replace=False) for _ in range(1000)])
        for name, (est, se) in estimates(idx).items():
            for z in (0.0, 1.0, 1.645, 2.0):
                ok = est - z * se >= 0.8                      # (T, reps)
                hit = ok.any(0)
                first = np.where(hit, ok.argmax(0), T - 1)
                a = acc.setdefault((name, z), [[], [], []])
                a[0].append(TRUE[first][hit] < 0.8)
                a[1].append(STEP[first][hit])
                a[2].append(~hit)
    for (name, z), a in acc.items():
        bad = np.concatenate(a[0]); stp = np.concatenate(a[1]); never = np.concatenate(a[2])
        tr = TRUE[np.searchsorted(STEP, stp)]
        rows.append((m, name, z, bad.mean(), stp.mean(), tr.mean(), never.mean()))
        print(f"{m:>5} {name:>6} {z:>5} {bad.mean():>12.4f} {stp.mean():>10.3f} {tr.mean():>15.4f} {never.mean():>6.3f}",
              flush=True)
np.savez(PROJECT_ROOT / "results/logs/stop_rule_study.npz", STEP=STEP, TRUE=TRUE, rows=np.array(rows, dtype=object))
