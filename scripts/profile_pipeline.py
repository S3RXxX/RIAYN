"""Profile the pipeline stages: where does the time go?

    python scripts/profile_pipeline.py [dataset_yaml] [trees] [iterations]

Runs a few trees and NN-descent iterations under cProfile and prints the top
functions by cumulative and by own time. No recall evaluation, so no gold
standard is needed.
"""

import cProfile
import pstats
import sys
import time

import numpy as np

from riayn.data import load_dataset
from riayn.graph.forest import build_forest
from riayn.graph.nndescent import nn_descent
from riayn.quantization import as_words, sign_codes


def main(cfg="configs/datasets/wikipedia.yaml", trees=2, iterations=1):
    t = time.perf_counter()
    ds = load_dataset(cfg)
    ds.X = ds.X.astype(np.float32)
    print(f"load: {time.perf_counter() - t:.1f}s  n={ds.n} d={ds.d} dtype={ds.X.dtype}")
    prof = cProfile.Profile()
    prof.enable()
    t = time.perf_counter()
    ids, sims = build_forest(ds.X, int(trees), 512, 32, 32, seed=0)
    t_f = time.perf_counter() - t
    t = time.perf_counter()
    codes = as_words(sign_codes(ds.X))
    ids, sims = nn_descent(ds.X, ids, sims, int(iterations), 12, 12, codes, 48, 0.0,
                           callback=lambda it, i, s, info: print("  nnd", it, info))
    t_n = time.perf_counter() - t
    prof.disable()
    print(f"forest: {t_f:.1f}s ({t_f / int(trees):.1f}s/tree)   nndescent: {t_n:.1f}s")
    st = pstats.Stats(prof)
    st.sort_stats("tottime").print_stats(18)


if __name__ == "__main__":
    main(*sys.argv[1:])
