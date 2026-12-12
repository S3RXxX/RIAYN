"""Time the index-build steps of scripts/riayn_task1.py: HDF5 read, rotation (1 or 3 rounds), sign sketch, sample."""
import sys
import time

import h5py
import numpy as np

from riayn import native

path, threads = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8
with h5py.File(path, "r") as f:
    ds = f["train"]
    n, d = ds.shape
    B = 65536
    t = time.perf_counter()
    for s in range(0, n, B):
        ds[s:min(n, s + B)]
    print(f"h5 read only: {time.perf_counter() - t:.2f}s")
    buf = np.empty((B, d), np.float16)
    t = time.perf_counter()
    for s in range(0, n, B):
        e = min(n, s + B)
        ds.read_direct(buf, np.s_[s:e], np.s_[0:e - s])
    print(f"h5 read_direct into one buffer: {time.perf_counter() - t:.2f}s")
    for rounds in (3, 1):
        rot = native.Rotation(d, rounds=rounds, seed=0)
        Q = np.empty((n, rot.L), np.int8)
        t = time.perf_counter()
        for s in range(0, n, B):
            e = min(n, s + B)
            ds.read_direct(buf, np.s_[s:e], np.s_[0:e - s])
            rot(buf[:e - s], out=Q[s:e], threads=threads)
        print(f"read + rotate ({rounds} rounds): {time.perf_counter() - t:.2f}s")
t = time.perf_counter(); sk = native.Sketch(Q, R=1, tau=0.0, threads=threads); print(f"sign sketch: {time.perf_counter() - t:.2f}s")
t = time.perf_counter(); st = native.SampleStop(Q, 15, m=300, threads=threads); print(f"sample 300: {time.perf_counter() - t:.2f}s")
