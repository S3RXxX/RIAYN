"""Micro-benchmark of the forest stages (partition, leaf kNN) on a prefix of the full Wikipedia set.

No gold standard (a prefix's gold is not the full set's): quality proxy = mean similarity of the
15 best pool entries (higher is better), which must not drop when a kernel gets faster.
Usage: python scripts/bench_leaves.py [n] [fanout ...]
"""
import sys
import time

import h5py
import numpy as np

from riayn import native
from riayn.utils.config import PROJECT_ROOT

n = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
fanouts = sys.argv[2:] or ["3,2,1", "5,3,1"]
with h5py.File(PROJECT_ROOT / "data/raw/benchmark-dev-wikipedia-bge-m3.h5") as f:
    rot = native.Rotation(1024, seed=0)
    X = np.empty((n, 1024), np.int8)
    for a in range(0, n, 65536):
        b = min(n, a + 65536)
        rot(f["train"][a:b], out=X[a:b])
sign = native.Sketch(X, R=1, tau=0.0)
print(f"n={n} native v{native.lib().riayn_version()} sketch {sign.seconds:.2f}s")
for fo in fanouts:
    for c_leaf in (16, 8):
        p = native.NativeParams(leaf_size=512, fanout=[int(x) for x in fo.split(",")], leader_frac=0.005,
                                max_leaders=1000, c_leaf=c_leaf)
        pool = native.new_pool(n, 24)
        t = time.perf_counter()
        st = native.forest(X, pool, p, replicas=1, part=sign, rank=sign)
        dt = time.perf_counter() - t
        q = np.where(np.isfinite(pool[1][:, :15]), pool[1][:, :15], 0).mean() * rot.qscale ** 2
        print(f"fanout {fo:6s} c_leaf {c_leaf:2d}: total {dt:6.2f}s partition {st['seconds_partition']:6.2f}s "
              f"leaves {st['seconds_leaves']:6.2f}s  exact/pt {st['exact'] / n:5.0f}  mean top15 sim {q:.4f}",
              flush=True)
