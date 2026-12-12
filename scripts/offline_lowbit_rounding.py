"""Offline check: does *stochastic* rounding beat deterministic rounding for low-bit codes?

Exact kNN on b-bit codes of rotated vectors (global scale, clip at c standard deviations),
recall@15 without self against the float gold standard, on a subsample of Wikipedia dev.
Stochastic rounding: q = floor(y/s + u), u ~ U(0,1): unbiased, error independent of the value.
"""
import h5py
import numpy as np

from riayn import native
from riayn.eval.recall import recall_at_k
from riayn.graph.bruteforce import knn_bruteforce
from riayn.utils.config import PROJECT_ROOT

N, K = 20000, 15
with h5py.File(PROJECT_ROOT / "data/raw/benchmark-dev-wikipedia-bge-m3-small.h5") as f:
    X = f["train"][:N].astype(np.float32)
gold, _ = knn_bruteforce(X, K + 1)
gold = gold[:, 1:]
rot = native.Rotation(1024, seed=0)
Y = rot(X).astype(np.float32) * rot.qscale          # rotated (int8 grid is far finer than what we test)
sd = Y.std()
rng = np.random.default_rng(0)


def recall(Q):
    I, _ = knn_bruteforce(Q.astype(np.float32), K + 1)
    out = np.empty((N, K), np.int64)
    for i in range(N):
        out[i] = [j for j in I[i] if j != i][:K]
    return recall_at_k(out, gold, K)


print(f"{'bits':>4} {'clip':>5} {'deterministic':>14} {'stochastic':>11} {'stoch x2 avg':>13}")
for bits in (2, 3, 4):
    levels = 2 ** (bits - 1) - 1 if bits > 2 else 1     # symmetric levels -L..L (2 bits: -1, 0, 1)
    for clip in (1.5, 2.5, 3.5):
        s = clip * sd / max(levels, 1)
        Z = Y / s
        det = np.clip(np.round(Z), -levels, levels)
        sto = np.clip(np.floor(Z + rng.random(Z.shape)), -levels, levels)
        sto2 = sto + np.clip(np.floor(Z + rng.random(Z.shape)), -levels, levels)
        print(f"{bits:>4} {clip:>5} {recall(det):>14.4f} {recall(sto):>11.4f} {recall(sto2):>13.4f}", flush=True)
print("1-bit sign:", round(recall(np.sign(Y)), 4))
