"""E5: Dense's ideas as Task 1 builders, on the same machine with 8 threads.

dense   Chavez's own code (graft-ann, branch fgraft, commit e9f27ef, with dense_dump.patch): leaders, assignment and
        all pairs of every cell in float32; the best 15 candidates are read BEFORE the ending. Its own timers.
riayn   RIAYN's forest + NN-descent until the Monte Carlo rule stops (setting s321c8).
hybrid  Dense's k-means cells inside RIAYN: cells -> Hamming top-c + exact int8 -> gated NN-descent -> same rule.

`seconds` covers building the graph from vectors (dense) or codes (riayn, hybrid) already in memory; `encode_s` is the
extra time RIAYN needs for codes, sketch and sample. Recall is official (float ground truth).

    python scripts/chavez/e5_builders.py dev200k|wiki2m dense  [L:m[:iters[:top:probe]] ...]
    python scripts/chavez/e5_builders.py dev200k|wiki2m hybrid [L:m[:iters[:c_leaf[:probe]]] ...]  # also runs riayn
    FIRST_SEED=100 REPEATS=10 TAG=confirm python scripts/chavez/e5_builders.py ...   # settings fixed, new seeds
    python scripts/chavez/e5_builders.py dev200k ending L:m    # the finished graph: what the ending removes
"""
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from common import DEV, K, OUT, THREADS, W2M, cover, csr_cells, fast_kmeans_cells, found, load_set, native, params

FG = Path(os.environ.get("FG", Path.home() / "third_party/graft-ann/src/fg"))
WORK = Path.home() / "dense_work"               # large float32 .npy inputs, on the Linux disk
REPEATS = int(os.environ.get("REPEATS", 3))


def save(rows, name, tag):
    f = OUT / f"e5_{tag}_{name}.csv"
    pd.DataFrame(rows).to_csv(f, index=False)


def npy_inputs(name):
    WORK.mkdir(exist_ok=True)
    X = WORK / f"{name}.npy"
    if not X.exists():
        with h5py.File(DEV if name == "dev200k" else W2M) as f:
            d = f["train"]
            tmp = X.with_suffix(".part")
            with open(tmp, "wb") as out:
                np.lib.format.write_array_header_1_0(out, dict(descr="<f4", fortran_order=False, shape=d.shape))
                for s in range(0, len(d), 50000):
                    d[s:s + 50000].astype("<f4").tofile(out)
            tmp.rename(X)
    with h5py.File(DEV) as f:                   # fg insists on queries and gold; the dump exits before using them
        np.save(WORK / "q.npy", f["itest/queries"][:1000].astype("<f4"))
        np.save(WORK / "g.npy", (f["itest/knns"][:1000, :100] - 1).astype("<i4"))
    return X


def run_fg(name, L, m, it, top=0, probe=0, C=20, full=False, seed=None):
    X = npy_inputs(name)
    dump, graph = WORK / "cands.bin", WORK / "graph.bin"
    env = {**os.environ, "FG_DUMP_CANDS": str(dump), "FG_DUMP_K": str(K), "OMP_NUM_THREADS": str(THREADS)}
    if not full:
        env["FG_DUMP_EXIT"] = "1"
    cmd = [str(FG), "--data", str(X), "--queries", str(WORK / "q.npy"), "--gold", str(WORK / "g.npy"), "--dense", str(L),
           "--dense-m", str(m), "--dense-C", str(C), "--dense-kmeans", str(it), "--dense-prune", "1", "--threads",
           str(THREADS), "--ef", "64"] + (["--seed", str(seed)] if seed is not None else []) + (["--dense-top", str(top), "--dense-probe", str(probe)] if top else []) + (["--dump-graph", str(graph)] if full else [])
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stdout[-500:] + r.stderr[-500:])
    g = re.search(r"leaders\+assign ([\d.]+) s  all-pairs ([\d.]+) s  sort ([\d.]+) s  dist leaders (\d+)  dist pairs (\d+)", r.stdout)
    P = np.fromfile(dump, np.int32, offset=8).reshape(-1, K)
    return [float(x) for x in g.groups()], P, r.stdout, graph


def dense(name, grid):
    from common import drop_self
    if name == "dev200k":
        with h5py.File(DEV) as f:
            gold = drop_self(f["allknn/knns"][:, :K + 2].astype(np.int64) - 1)
        q = np.arange(len(gold))
    else:
        from common import W2M_GOLD
        with h5py.File(W2M_GOLD) as f:
            q, gold = f["queries"][:], f["knns"][:].astype(np.int32)
    rows = []
    for L, m, it, top, probe in grid:
        for rep in range(REPEATS if name == "dev200k" or "REPEATS" in os.environ else 1):
            (t1, t2, t3, d1, d2), P, _, _ = run_fg(name, L, m, it, top, probe,
                                                   seed=int(os.environ["FIRST_SEED"]) + rep if "FIRST_SEED" in os.environ else None)
            rows.append(dict(method="dense", L=L, m=m, iters=it, top=top, probe=probe, rep=rep, leaders_s=t1, pairs_s=t2, sort_s=t3,
                             seconds=t1 + t2 + t3, pairs=d2 / len(P), leader_products=d1 / len(P),
                             recall=found(P[q], gold).mean()))
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
            save(rows, name, os.environ.get("TAG", "dense"))


def ending(name, grid):
    L, m, it = grid[0][:3]
    with h5py.File(DEV) as f:
        from common import drop_self
        gold = drop_self(f["allknn/knns"][:, :K + 2].astype(np.int64) - 1)
    _, P, out, graph = run_fg(name, L, m, it, C=200, full=True)
    with open(graph, "rb") as f:
        n, _ = np.fromfile(f, np.uint32, 2)
        deg = np.fromfile(f, np.uint32, n).astype(np.int64)
        idx = np.fromfile(f, np.int32)
    assert len(idx) >= deg.sum()
    idx, start = idx[:deg.sum()], np.r_[0, np.cumsum(deg)]
    key = np.sort(np.repeat(np.arange(n, dtype=np.int64), deg) * n + idx)
    want = np.arange(n)[:, None] * np.int64(n) + gold
    pos = np.minimum(np.searchsorted(key, want), len(key) - 1)
    row = dict(L=L, m=m, iters=it, candidates_recall=found(P, gold).mean(), graph_recall=(key[pos] == want).mean(),
               graph_degree=deg.mean())
    save([row], name, "ending")
    print(row, "\n", "\n".join(out.splitlines()[-6:]))


def hybrid(name, grid):
    t0 = time.perf_counter()
    Q, sign, q, gold = load_set(name)
    t1 = time.perf_counter()
    stop = native.SampleStop(Q, K, m=300, z=1.645, seed=7, threads=THREADS, sketch=sign, prefilter=2000)
    print(f"load+encode+sketch {t1 - t0:.1f}s, sample {stop.seconds:.2f}s", flush=True)
    rows, n = [], len(Q)
    riayn_c = [8] + [g[3] for g in grid if g[0] == 0]      # 0:0:0:c = RIAYN's forest with another shortlist
    grid = [g for g in grid if g[0]]

    def refine(pool, p, CH, row, t_start):
        """NN-descent until the rule stops; the rule is also checked before the first join."""
        row["recall_cells"] = found(pool[0][q, :K], gold).mean()
        t0, steps, ok = time.perf_counter(), 0.0, stop.ok(pool[0], 0.8, pool[1])[0]
        for it in range(12):
            if ok:
                break
            with native.NNDChunks(Q, pool, p, it, rank=sign) as s:
                for c in range(CH):
                    s.join(c / CH, (c + 1) / CH)
                    steps = it + (c + 1) / CH
                    ok = stop.ok(pool[0], 0.8, pool[1])[0]
                    if ok:
                        break
        row.update(nnd_s=time.perf_counter() - t0, steps=steps, stopped=ok)
        row["seconds"] = t_start + row["nnd_s"]
        row["recall"] = found(pool[0][q, :K], gold).mean()
        rows.append(row)
        print({k: round(float(v), 3) if isinstance(v, (float, np.floating)) else v for k, v in row.items()}, flush=True)
        save(rows, name, os.environ.get("TAG", "hybrid"))

    first = int(os.environ.get("FIRST_SEED", 42))

    def run_riayn(rep):
        for c in riayn_c:
            p, P, CH = params(first + rep, c_leaf=c)
            pool = native.new_pool(n, P)
            t0 = time.perf_counter()
            st = native.forest(Q, pool, p, part=sign, rank=sign)
            t = time.perf_counter() - t0
            refine(pool, p, CH, dict(method="riayn", L=0, m=0, iters=0, c_leaf=c, probe=0, rep=rep, pairs=st["hamming"] / n,
                                     leaders_s=st["seconds_partition"], pairs_s=st["seconds_leaves"],
                                     exact=st["exact"] / n), t)

    def run_hybrid(rep):
        for L, m, it, c, pr in grid:
            p, P, CH = params(first + rep, c_leaf=c)
            t0 = time.perf_counter()
            M, sec = fast_kmeans_cells(Q, sign, L, m, it, first + rep, probe=pr)
            ptr, pts = csr_cells(M, L)
            t1 = time.perf_counter()
            pool = native.new_pool(n, P)
            t2 = time.perf_counter()
            st = native.leaves(Q, pool, p, ptr, pts, sign)
            t = (t1 - t0) + (time.perf_counter() - t2)
            refine(pool, p, CH, dict(method="hybrid", L=L, m=m, iters=it, c_leaf=c, probe=pr, rep=rep, leaders_s=t1 - t0,
                                     coverage=cover(M, q, gold).mean(),
                                     pairs_s=st["seconds_leaves"], pairs=st["hamming"] / n, exact=st["exact"] / n), t)

    for rep in range(REPEATS if name == "dev200k" or "REPEATS" in os.environ else 2):
        if "FIRST_SEED" in os.environ:             # confirmation runs: a new sample for every seed, alternating order
            stop = native.SampleStop(Q, K, m=300, z=1.645, seed=first + rep, threads=THREADS, sketch=sign, prefilter=2000)
        for run in (run_riayn, run_hybrid)[::-1 if "FIRST_SEED" in os.environ and rep % 2 else 1]:
            run(rep)
    df = pd.DataFrame(rows)
    print(df.groupby(["method", "L", "m", "iters", "c_leaf", "probe"]).mean(numeric_only=True).round(3).to_string())


if __name__ == "__main__":
    name, mode = sys.argv[1:3]
    grid = [tuple(int(x) for x in a.split(":")) for a in sys.argv[3:]]
    default = (0, 0, 3, 8, 0) if mode == "hybrid" else (0, 0, 10, 0, 0)
    grid = [(*g, *default[len(g):]) for g in grid]
    {"dense": dense, "hybrid": hybrid, "ending": ending}[mode](name, grid)
