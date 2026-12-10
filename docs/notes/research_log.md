# Research log

Dated entries: what was tried, the result (link to `results/runs/...`), and what to try next.

## 2026-12-10
- Project scaffolded.
- Loader, quantizers (sign / stochastic probit, logistic, inverse / SimHash), brute-force
  Hamming kNN, exact rerank and recall@k written and tested (16 tests). Reading of the dev
  file checked: brute force reproduces the official gold exactly.
- **Sanity experiment** (`results/runs/sanity_quantization/20261210-163756`, dev set 10k x 384, k=15).
  Recall@15 of the Hamming top-15 / after exact rerank of the Hamming top-64:
  - sign (R=1): 0.677 / 0.940
  - stochastic probit, tau=0.5: R=4 0.721 / 0.968, R=16 0.794 / 0.992, R=32 0.810 / 0.995
  - stochastic probit, tau=1.0: R=32 0.811 / 0.996 (worse than tau=0.5 for R <= 16)
  - stochastic inverse: only usable at tau <= 0.25 (at tau >= 1 nearly all bits are coin flips)
  - SimHash, same bit budget: R=4 0.793 / 0.991, R=16 0.891 / 1.000, R=32 0.921 / 1.000
  - Takeaways: averaging stochastic sketches clearly beats one sign sketch, but levels off
    (~0.81), because summed Hamming tends to a fixed *expected* Hamming, not to the angle.
    SimHash keeps improving with R. As a *ranking* signal, stochastic 1-bit loses to SimHash
    at equal bits. Its potential lies in the *collision structure* (different partitions in
    each repetition), which this experiment does not test.
- Next: bucket / collision-based candidate generation (sketch -> bucket keys, co-occurrence
  counts) compared with SimHash-LSH at equal cost; try stochastic quantization after a random rotation.
- Built collision-based candidate generation (`riayn.candidates.keys`, `.collision`) and
  `scripts/run_collision_candidates.py` with configs for the dev set and Wikipedia. **Not run
  yet** (the user will run it). Tests written in `tests/test_collision.py`, not run.
  - The official Task 1 test set is **Wikipedia** (higher d than gooaq's 384). Loader can
    store float16, rerank sizes its blocks from a memory budget, keys never materialise full sketches.
