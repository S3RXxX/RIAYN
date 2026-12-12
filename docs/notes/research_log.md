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

## 2026-12-12
- **Collision candidates: negative result** on both datasets (runs
  `collision_candidates/20261211-101939`, `collision_candidates_wikipedia/20261212-093806`, the latter run
  twice with identical results). Recall@15 after rerank of the top-128 at T=64:
  gooaq best 0.37 (SimHash w=8), sign coords 0.36, stochastic probit tau=0.25 0.32, tau=1 0.13;
  Wikipedia best 0.10 for every method, i.e. barely above the 1/15 = 0.067 floor that self alone gives.
  Stochastic keys are worse than sign keys in every comparison, and `fixed` positions are worst of all.
- Diagnosis: the drop on Wikipedia comes from **n, not d**. True 15-NN similarity is 0.60 (Wikipedia)
  vs 0.49 (gooaq), so per-bit agreement is ~0.70 vs ~0.66. But to be adjacent in a sorted
  table, neighbours must share ~log2(n) key bits: 17.6 for 200k vs 13.3 for 10k, so
  P = 0.0027 vs 0.0075 per table. At 64 tables a true neighbour collides ~0.17 times on average.
  Data-independent hashing cannot work at these similarity levels without thousands of tables.
  Also, counts are mostly 1, so ranking by count is close to random (count_recall ~ rerank@32).
- New pipeline (not run yet): data-dependent **partition forest with stochastic routing**
  (two-point split directions, median threshold, randomised near the boundary at tau > 0),
  exact kNN in leaves, then **NN-descent** with a **1-bit Hamming prefilter** (sign or stochastic
  sketches) before exact dot products. Configs `knn_graph_dev.yaml`, `knn_graph_wikipedia.yaml`.
- **Pipeline round 1** (runs `knn_graph_dev/20261212-135632`, `knn_graph_wikipedia/20261212-135748`):
  - Quality is good: recall@15 **0.948** on gooaq (5 s) and **0.891** on Wikipedia (261 s;
    89 s for 16 trees + 6 NN-descent iterations x 28 s).
  - Stochastic routing: no gain. tau=0.05 matches tau=0 (0.8906 vs 0.8906); tau=0.1 / 0.2 / 0.4
    give 0.8886 / 0.8825 / 0.8670. The initial forest gets worse with tau (0.635 -> 0.481), and
    NN-descent cannot fully recover.
  - The prefilter matters for speed, not recall: none 0.8912 in 788 s, sign 0.8906 in 261 s.
    Stochastic codes (R = 2 / 4) give the same recall as sign (0.8899 / 0.8910) and cost more.
  - two_points vs random directions: 0.891 vs 0.841 (forest alone 0.635 vs 0.326).
  - So far the stochastic 1-bit idea has not helped anywhere; the **deterministic** sign
    codes are useful (as a Hamming prefilter).
- **Speed-up** (profiled with `scripts/profile_pipeline.py`):
  - 38% of the time was float16 -> float32 conversion at every gather. Now one float32 copy
    up front.
  - Numpy gathers ran single-threaded. NN-descent blocks now run in a thread pool on a
    synchronous snapshot, so results do not depend on the thread count; tree partitions
    are also built in parallel.
  - Added the NN-descent new/old rule: candidates drop 130 -> 86 -> 61 per point in iterations 1-3.
  - Result on Wikipedia: **28.5 s -> ~6 s per iteration, 5.6 s -> 2.9 s per tree**.
  - Dev set: recall 0.9473 (unchanged within noise), NN-descent 4.3 s -> 0.65 s.
- **Native C++ core** (`cpp/`, ctypes bindings in `riayn.native`), designed on the PiPNN lesson:
  fast = *regular* operations, not few operations. Every similarity is computed by one AVX2/FMA
  6x16 register-blocked GEMM micro-kernel on packed rows:
  - overlapping **RBC partitions** (random leaders; each point goes to its `fanout` nearest leaders,
    one GEMM points x leaders), recursively down to leaves;
  - **leaf kNN** = one symmetric GEMM per leaf;
  - **NN-descent local joins** = one small GEMM per point (new members x all members of its
    neighbourhood) instead of gathered single dot products. New/old rule; lock-per-point pools
    with a lock-free reject against the row minimum;
  - float16 data is converted per packed row (F16C), so no float32 copy of X is needed.
  - Measured (i7-13700H, 20 threads, not part of a config run yet):
    gooaq recall **0.990** in **~0.2 s** (Python: 0.947 in ~1.2 s);
    Wikipedia recall **0.9575** in **6.3 s** (forest 2.2 s, 7 NN-descent iterations 4.1 s),
    vs Python 0.891 in 261 s (round 1) / ~60 s (after the numpy speed-ups).
  - The leader-based overlapping partition gives a much better starting graph than the
    two-point tree (Wikipedia forest recall 0.73 with 2 replicas x fanout 3 vs 0.64 with 16 trees).
  - Bug found by tests and fixed: merging small buckets could duplicate points inside a leaf when fanout > 1.
- Configs `native_knn_dev.yaml` / `native_knn_wikipedia.yaml` sweep fanout, replicas, leaf size,
  NN-descent fan-out, stochastic leader assignment (Gumbel-top-k, tau) and delta. Not run yet.
- Correction of direction (user): the C++ pipeline above is essentially PiPNN partitioning +
  NN-descent, so it becomes the **PiPNN-style baseline**. Built the RIAYN side in the same core
  (`cpp/src/sketch.hpp`, Hamming spaces in `forest.hpp`, gated joins in `nndescent.hpp`):
  stochastic sketches by Gaussian dithering (65536-entry quantile table, tested against Phi),
  partitions in Hamming space with one stochastic sketch per replica, Hamming-ranked leaves +
  exact rerank, Hamming-gated NN-descent with per-iteration calibration. 54 tests pass.
  Method summary: `docs/notes/riayn_method.md`.
- **Probe on Wikipedia** (one run each, `results/runs/probe_native_riayn/`):
  - PiPNN-style ("3,1" x 2): 0.9573 in 6.06 s.
  - RIAYN, sign sketches (tau = 0), fanout 1 x 6 replicas: **0.9530 in 4.63 s**.
  - RIAYN, tau 0.5: 0.9505 in 5.20 s; tau 1.0: 0.9475 in 5.71 s.
  - RIAYN, tau 0.5 + fanout "3,1" x 2: **0.9503 in 4.05 s**.
  - Per-partition quality drops with tau: forest recall after 6 replicas 0.669 / 0.566 / 0.297
    for tau 0 / 0.5 / 1. NN-descent recovers most of the gap.
  - The 1-bit stages are much cheaper: binary partition 0.23 s vs 0.55 s, Hamming leaves
    0.15 s vs 0.5 s, gated NN-descent ~1.9 s vs ~4 s in total. The gate at z=2 still computes
    ~75% of the exact products; the saving comes mostly from not packing rows for GEMMs.
- Full comparison configs `compare_riayn_pipnn_{dev,wikipedia}.yaml` (37 settings): baseline curve,
  RIAYN tau x replicas, RIAYN + fanout, single-stage ablations. Not run yet.

## 2026-12-12 — Objective is time to recall 0.8 (Task 1 rule)
- User reminder: Task 1 ranks by **speed at recall >= 0.8**; fast 0.9+ is a bonus, not the goal.
- Full comparison (`results/runs/compare_riayn_pipnn_wikipedia/20261212-154140`, 37 settings, run
  to convergence), time to 0.8 interpolated from the trace:
  - Fastest overall: RIAYN sign sketch, fanout "3,1", 1 replica: 0.8 at ~2.0 s (final 0.947 at 3.4 s).
  - Best PiPNN-style: "3,1" x 2: 0.8 at ~2.7 s (0.957 at 6.5 s).
  - At 0.95, RIAYN "3,1" x 2 reaches it at 3.7 s vs 5.8 s for PiPNN-style.
  - Stochastic tau > 0 is slower than sign at every replica count (both for 0.8 and 0.95).
    The forest recall drops with tau and NN-descent has to make up for it.
  - Ablations: the Hamming gate alone saves ~1.5 s of NN-descent at equal recall; Hamming
    partitions alone save ~0.9 s per 2 replicas; Hamming leaves alone save little at leaf 512.
- Script: `target_recall` / `stop_at_target` (stop at the first iteration with recall >= target,
  time = that step, no interpolation); `reverse: null` = sample; the sign sketch is shared
  between partition and rank stages and charged once.
- **Tuned for 0.8** (`configs/experiments/target80_wikipedia.yaml`, run 20261212-155147, single runs):
  - **RIAYN: 0.8007 in 1.40 s** (sign sketch, fanout "3,1", 1 replica, c_leaf 16, pool 20,
    sample = reverse = 8, gate z 2, 3 NN-descent iterations). Forest 0.62 s (sketch + partition
    0.23 + leaves 0.32), NN-descent 0.78 s.
  - **PiPNN-style tuned: 0.8 at 2.77 s** (k_leaf 16, pool 20, sample 12, 2 iterations).
  - => about **2x faster at the Task 1 target**. Smaller pool (20) and c_leaf 16 help; sample 8 is
    the sweet spot (6 needs 5 iterations); gate z 2 better than 0, 1, 3; leaf 512 better than
    256/1024; fanout "3,1" better than "2,1"/"4,1"; tau 0.1/0.25 ~0.5 s slower.
- Roadmap written: `docs/notes/roadmap.md`. Caveat recorded: the 0.8 stop uses gold; real runs need a fixed iteration count.

## 2026-12-12 — Challenge facts, memory budget, official metric
- Rules/data/winner summarised in `docs/related_work/sisap2026_task1.md`. Full set 6.35M x 1024
  float16 (13.0 GB as float16): does not fit our 12-14 GB budget with the rest -> int8 + sketch,
  streamed. Budget ~10.2 GB at n = 6.35M (table in `roadmap.md`).
- int8 check (20k subsample): rotation + global int8 keeps exact-kNN recall 0.993; without rotation 0.91-0.94.
- **Metric fix:** official recall excludes self; our old `recall_excl_self` was capped at 14/15
  (it dropped self from a list of 15 that included it). Scripts now default to the official metric.
- target80 rerun with the official metric (`results/runs/target80_wikipedia/20261212-161247`):
  RIAYN 0.803 in **1.51 s** (sample 6, c_leaf 16, pool 20, 5 iterations; sample 8 gives 0.832 in 1.61 s)
  vs PiPNN-style 0.810 in **2.83 s** (k_leaf 16, sample 12, pool 20, 2 iterations).

## 2026-12-12 — Shared-threshold stochastic sketches; rotated int8 data
- **Diagnosis of the stochastic failures:** our dithering drew *independent* noise per point, so
  two identical points near 0 on a coordinate disagree half the time: the noise was pure error.
  New mode `shared=True`: one random threshold per (sketch, coordinate), the same for all points.
  Then P(bits differ) = |Phi(x/ts) - Phi(y/ts)|: identical points always collide, every sketch is
  an equally valid quantization (an LSH), and summing R sketches per coordinate is a randomized
  (R+1)-level scalar quantizer. Tested (duplicates collide; disagreement matches the formula).
- **Rotated int8 representation:** randomized Hadamard (3 rounds) + int8 at +-4 sd, streamed from
  HDF5 in 64k-row blocks (200k: 0.49-0.68 s incl. reading); clipped 5e-5 of coordinates.
  Exact int8 dot (int16 madd), GEMM on int8 rows is exact in float32. 59 tests pass.
- Probe `stochastic_shared_wikipedia.yaml` (int8 data, official recall, stop at 0.8, single runs,
  `results/runs/stochastic_shared_wikipedia/20261212-162415`):
  - RIAYN sign: **0.828 in 1.34 s** (float16 data, same settings: 1.61 s; int8 halves memory traffic).
  - PiPNN-style tuned: 0.807 in 2.89 s.
  - Variety between partitions (fanout 1, 2 replicas): sign + new random leaders 1.68 s;
    **shared** thresholds 1.80 / 1.82 / 1.80 s (tau 0.1 / 0.25 / 0.5); independent 1.91 / 1.92 s.
    3 replicas: sign 1.86, shared 2.05, independent 2.18-2.22. Forest recall shared ~= sign
    (0.303 vs 0.304), independent lower (0.284 at tau 0.25).
    => shared noise removes most of the damage, but gives no more variety than random leaders,
    which are free; the extra cost is the R sketches (~0.1 s each).
  - Ranking with R summed shared sketches: exact products in NN-descent drop by up to 13%
    (R = 4, tau 1: 275 vs 316 per point), but Hamming over 4x the words costs as much as the
    saved int8 products (1024-d int8 dot ~ 64 madd vs 64 popcnt). Net slower (1.55-1.99 s).
  - Why the gate is weak: residual sigma of the Hamming -> dot fit ~0.027 (cosine units), the
    same order as the margin between the 15th neighbour and typical candidates, so ~65% of pairs
    pass. A filter only pays if its error is well below that margin, or if it is far cheaper
    than an exact product.
- Same probe on float16 data (`results/runs/stochastic_shared_wikipedia_float/`): same ordering; sign 1.62 s,
  rank-shared R=2 1.84-1.88 s, part-shared-f2 1.91-1.93 s, part-sign (2 replicas) 1.98 s, part-shared (2) 2.14 s.

## 2026-12-12 — Asymmetric fast scan (user idea: 1-bit codes read as bytes)
- Implemented `cpp/src/fastscan.hpp`: exact int8 point vs 1-bit sign codes of 32 candidates at a
  time; query quantized to +-31, 16-entry int8 table per group of 4 dims, `vpshufb` lookups,
  int16 accumulation; RaBitQ-style estimate raw * scale * ||y||^2/||y||_1. Used as a stage
  option: partition / leaf / nnd = `fastscan`. Direct int8 table build (`mulhrs`, no float pass).
  SIMD == scalar checked; 64 tests pass.
- Estimator error (5000 Wikipedia points, residual of the linear fit the gate uses):
  **fast scan 0.020-0.022 vs sign Hamming 0.032** (cosine units): ~1.5x more accurate.
- Probe (`configs/experiments/fastscan_wikipedia.yaml`, int8, official recall, stop at 0.8, single runs;
  final numbers from run `fastscan_wikipedia_v2`, with the fast int8 table build):
  - Hamming everywhere: **1.27 s** (forest recall 0.363).
  - fast-scan partitions: 1.29 s; forest recall **0.432** (closer to float GEMM partitions, 0.495),
    0.8 in 3 iterations instead of 4, but partition time 0.23 -> 0.38 s. A tie.
  - fast-scan leaves: 1.39-1.43 s (leaves 0.27 -> 0.36-0.40 s, no recall gain).
  - fast-scan NN-descent gate: exact products -21% to -38% (316 -> 250 / 195 per point), but
    1.78-1.82 s: the filter costs more than what it saves.
  - all stages: 1.86 s. PiPNN-style: 2.78 s.
- Why: at L = 1024 a code is 256 nibbles, so a block of 32 candidates costs ~256 shuffle
  steps whatever the block fill (~94 instructions per candidate, vs ~48 for a 16-word Hamming
  and ~256 for an exact int8 product whose rows are already in cache during a local join).
  NN-descent neighbourhoods are small (~40 members, mostly partial blocks) and each new member
  needs its own table, so the asymmetric gate is ~3x more expensive than the exact join it filters.
  FAISS fast scan wins with short PQ codes (16-64 sub-quantizers) and thousands of candidates
  per query; neither holds here.
- Where it could still pay: (1) at 6.35M, if exact products become cache-miss bound (rows
  scattered over 6.5 GB); (2) leader assignment at the top levels (many leaders per query):
  better partitions for the same cost if the scan gets cheaper, e.g. scanning only the first
  256-512 rotated dims (any subset of rotated dims is a random projection).

## 2026-12-12 — First runs on the full set (6.35M x 1024)
- Data: `data/raw/benchmark-dev-wikipedia-bge-m3.h5` (config `configs/datasets/wikipedia-full.yaml`).
  Streamed rotation + int8: **18.3 s load** (counts in the challenge time), 6.5 GB, clipped 5e-5.
- Run 1 (`results/logs/full_wikipedia_run1.log`): Hamming partition took **208 s**. Cause: the
  "enough leaders to shrink" rule overrode max_leaders, so the root got 2n/leaf_size = 24.8k leaders
  (assignment ~ n^2/256). Fixed in `forest.hpp` (max_leaders always caps; the tree gets deeper).
  Partition is now linear: 2M points 2.8 s Hamming / 7.6 s float (was 20.4 s Hamming). Dev numbers
  unchanged (at 200k the rule gave 782 < 1000 leaders).
- Run 2 (`results/runs/full_wikipedia/20261212-165516/`, 20 threads, stop at official 0.8 using gold, single runs):

  | setting | initial recall | partition | leaves | 0.8 reached | final recall |
  |---|---|---|---|---|---|
  | RIAYN, pool 16 | 0.214 | 11.2 s | 9.9 s | never (plateau 0.767, 66 s) | 0.767 |
  | **RIAYN, pool 24** | 0.214 | 10.8 s | 9.3 s | **77.9 s** (9 iterations) | 0.804 |
  | RIAYN fanout "3,2,1", pool 16 | 0.321 | 10.8 s | 19.6 s | never (0.795) | 0.795 |
  | RIAYN 2 replicas, pool 16 | 0.354 | 22.2 s | 17.2 s | never (0.797) | 0.797 |
  | RIAYN, fast-scan NN-descent gate, pool 24 | 0.214 | 10.4 s | 9.6 s | 104.5 s | 0.805 |
  | **PiPNN-style, pool 16** | 0.329 | 27.4 s | 16.1 s | **185.1 s** (6 iterations) | 0.808 |
  | PiPNN-style, pool 24 | 0.329 | 27.9 s | 16.4 s | 195.1 s (4 iterations) | 0.820 |

  With the 18.3 s load: RIAYN ~96 s vs PiPNN-style ~203 s (2.1x). Peak memory 10.9 GB (in the
  12-14 GB budget; the laptop had ~1.3 GB free at the end, so a little paging is possible).
- Observations:
  - NN-descent dominates at scale: 55 of 78 s; iterations cost 11, 11, 9, 6, 4.5, 3.4, 2.4, 1.7 s.
    0.8 is reached only in the slow tail of convergence: a better initial graph is worth a lot.
  - The Hamming partition loses more at scale (initial recall 0.214 vs float 0.329; on 200k 0.36 vs 0.49):
    with max_leaders 1000 the tree has more levels and fanout 3 only at the root.
    Fanout at level 1 ("3,2,1") or a second replica raise it to 0.32-0.35 cheaply, but pool 16 then
    plateaus below 0.8: pool >= 20-24 is needed at this n.
  - Fast-scan gate: still slower at full scale (104 vs 78 s): the cache-miss hypothesis did not hold.

## 2026-12-12 — Fanout schemes on the full set
Run `results/runs/full_wikipedia_fanout/20261212-172108` (config `full_wikipedia_fanout.yaml`;
20 threads, single runs, stop at official 0.8 using gold; load 18.3 s not included):

| setting | initial recall | partition | leaves | NN-descent (iters) | 0.8 at |
|---|---|---|---|---|---|
| RIAYN "3,1", pool 24 | 0.214 | 10.3 s | 9.0 s | 54.1 s (9) | 75.9 s |
| RIAYN "3,2,1", pool 24 | 0.321 | 10.6 s | 21.1 s | 38.0 s (5) | 72.2 s |
| **RIAYN "3,2,1", pool 20** | 0.322 | 11.0 s | 20.5 s | 35.7 s (6) | **69.6 s** |
| RIAYN "3,2,1", c_leaf 8 | 0.301 | 10.9 s | 17.9 s | 41.6 s (6) | 73.0 s |
| RIAYN "3,2,1", max_leaders 500 | 0.323 | 10.2 s | 20.3 s | 38.4 s (5) | 71.4 s |
| RIAYN "4,2,1" | 0.395 | 13.3 s | 28.2 s | 32.9 s (4) | 77.0 s |
| RIAYN "5,3,1" | 0.524 | 17.1 s | 49.2 s | 26.6 s (3) | 95.5 s |
| RIAYN "5,3,1", c_leaf 8 | 0.499 | 16.8 s | 42.5 s | 26.3 s (3) | 88.3 s |
| **PiPNN-style "3,2,1", pool 16** | 0.470 | 30.3 s | 34.2 s | 83.4 s (3) | **148.2 s** |

- More fanout buys initial recall (0.21 -> 0.52) and fewer NN-descent iterations (9 -> 3), but the
  leaf stage grows with the replication (9 -> 49 s), so RIAYN's total is flat at 70-77 s up to "4,2,1".
  Run-to-run noise is probably a few seconds: differences under ~5 s are not significant.
- The leaf stage is now the lever: with "5,3,1" it is 49 s of 96 while NN-descent needs only 27 s.
  c_leaf 16 -> 8 saves only 6 s, so the cost is the O(m^2) Hamming Gram + per-row selection
  (int32 matrix, mirrored, float conversion, nth_element), not the exact products.
- PiPNN-style also improves with "3,2,1" (185 -> 148 s). RIAYN best 69.6 s: ~2.1x faster; peak 11.2 GB.
- Next: a faster leaf kernel (no mirrored matrix; per-row histogram selection over integer Hamming
  values 0..1024 instead of float nth_element; tiles that stay in L1). If "5,3,1" leaves dropped
  to ~15 s, the total would be ~60 s.

## 2026-12-12 — Faster leaf kernel
- `leaf_knn_rerank` rewritten: AVX2 Hamming (`hamming_block`: vpshufb nibble popcount, vpsadbw,
  4 candidates per load; also used by partitions and the gate), upper triangle only written as
  uint16 into row and column, per-row selection by a <=256-bin histogram of Hamming values and
  nth_element only on the candidates up to the c-th bin. Raw kernel: 4.5 ns (~20 cycles) per
  1024-bit pair, single thread. 64 tests pass.
- Micro-benchmark, 1M-point prefix (`scripts/bench_leaves.py`, logs `results/logs/bench_leaves_*.log`),
  same quality proxy (mean top-15 similarity unchanged):
  leaves "3,2,1" 2.68 -> 1.83 s, "5,3,1" 6.37 -> 4.08 s (c_leaf 16); 2.31 -> 1.40 s, 5.69 -> 3.17 s (c_leaf 8).
  What is left in the leaf stage: per-row selection and exact products on scattered rows
  (c_leaf 16 -> 8 saves ~0.9 s per 1M points), not the Gram matrix.
- Full set (`results/runs/full_wikipedia_fanout_v2/20261212-175245`, single runs, gold stop, load excluded):

  | setting (pool 20) | initial recall | partition | leaves | NN-descent (iters) | 0.8 at |
  |---|---|---|---|---|---|
  | "3,2,1", c_leaf 16 | 0.321 | 10.9 s | 12.0 s (was 20.5) | 39.3 s (6) | 65.0 s |
  | "4,2,1", c_leaf 16 | 0.395 | 13.1 s | 18.1 s (was 28.2) | 34.0 s (5) | 67.9 s |
  | **"4,2,1", c_leaf 8** | 0.371 | 13.2 s | 14.1 s | 33.7 s (5) | **63.7 s** |
  | "5,3,1", c_leaf 16 | 0.524 | 17.1 s | 31.7 s (was 49.2) | 24.5 s (3) | 76.0 s |
  | "5,3,1", c_leaf 8 | 0.499 | 17.3 s | 24.6 s | 24.3 s (3) | 69.0 s |
  | "5,3,1", c_leaf 8, pool 24 | 0.499 | 17.4 s | 25.4 s | 28.3 s (3) | 74.0 s |

  Best RIAYN 69.6 -> **63.7 s** (PiPNN-style best 148.2 s: 2.3x). Peak 10.9 GB.
  Leaves are 1.5-1.6x faster, but "5,3,1" still does not win: its partition (17 s) also grows with
  the replication. The settings now sit on a plateau of 64-69 s (differences within noise).

## 2026-12-12 — Adopted tricks + stochastic variants
Implemented (native v5, 71 tests pass):
- **Trick, int8 dot**: `maddubs` abs/sign kernel (32 bytes per step instead of 16).
- **Trick, shortlist rescore** (`partition: shortlist`, `RescoreSpace`): Hamming to every leader, exact
  int8 dot for the `shortlist` closest, assignment on those scores.
- **Trick, margin replication** (`rep_mode: margin`): of the top `fanout` leaders keep r while
  best - s_r <= rep_tau |best|.
- **Stochastic, Thompson replication** (`rep_mode: thompson`): best leader + winners of `rep_draws`
  Gumbel-perturbed argmaxes (noise rep_tau |best|): copies where the assignment is uncertain,
  different random copies in every replica.
- **Stochastic, random 1-bit sub-sketch shortlist** (`sub_words`): the Hamming shortlist uses a
  random subset of the code's 64-bit words, drawn per node.
- **Offline, stochastic low-bit rounding** (`scripts/offline_lowbit_rounding.py`,
  `results/logs/offline_lowbit_rounding.log`; exact kNN on b-bit codes of 20k points, recall without self):

  | bits | clip | deterministic | stochastic | 2 stochastic draws summed |
  |---|---|---|---|---|
  | 2 | 1.5 sd | 0.690 | 0.575 | 0.688 |
  | 3 | 2.5 sd | 0.841 | 0.781 | 0.841 |
  | 4 | 2.5 sd | 0.918 | 0.895 | 0.917 |
  | 1 (sign) | | 0.581 | | |

  Stochastic rounding is worse at equal bits; two draws (one more bit) only recover the
  deterministic number. Unbiasedness does not help ranking: the extra variance hurts.
  Side result: a deterministic 2-bit code (0.69) is much better than sign (0.58) for 2x the bytes.
- 200k dev (`partition_rules_dev`, `partition_rules_dev_rep2`, int8, official recall, stop at 0.8, single runs):
  - Hamming "3,1": 1.09 s (initial recall 0.364) -> **shortlist 6/10 "3,1": 0.965-0.975 s** (0.43-0.45).
  - Margin "5,3,1" tau 0.1: 0.976 s (6.0 copies, 0.583); tau 0.075: 1.03 s (4.0, 0.506).
  - Thompson "5,3,1" tau 0.05, 4 draws: 1.01 s (3.4 copies, 0.442).
  - Initial recall vs copies per point, 1 tree: margin (2.5, 0.414), (6.0, 0.583); Thompson (2.3, 0.351),
    (3.4, 0.442); fixed "3,1" (3.0, 0.446). **Margin dominates Thompson; Thompson is not better than fixed.**
  - 2 trees: margin (1.70, 0.524), (2.54, 0.618); Thompson (1.70, 0.509), (2.36, 0.590), (3.41, 0.654);
    fixed "2,1" (2.0, 0.567), "3,1" (3.0, 0.651). Thompson closes most of the gap with 2 trees (its
    random copies differ per tree) but does not beat margin.
  - Random sub-sketch shortlist (4 or 8 of 16 words): partition 10-20% cheaper, worse initial graph,
    slower overall (1.09-1.23 s).
- **Full set** (`results/runs/full_wikipedia_rules/20261212-182825`, pool 20, single runs, gold stop, load excluded):

  | setting | copies/pt | initial recall | partition | leaves | NN-descent (iters) | 0.8 at |
  |---|---|---|---|---|---|---|
  | Hamming "4,2,1", c_leaf 8 (v2 best was 63.7 s; now with maddubs) | 8.0 | 0.370 | 13.7 s | 12.9 s | 28.8 s (5) | 58.2 s |
  | shortlist "3,1", c_leaf 16 | 3.0 | 0.304 | 10.9 s | 5.5 s | 40.8 s (12) | 59.9 s |
  | **shortlist "4,2,1", c_leaf 8** | 8.0 | 0.479 | 14.5 s | 12.7 s | 21.3 s (3) | **51.3 s** |
  | shortlist "4,2,1", c_leaf 16 | 8.0 | 0.516 | 16.1 s | 16.4 s | 20.3 s (3) | 55.5 s |
  | margin "5,3,1" tau 0.1 | 8.7 | 0.496 | 13.8 s | 17.3 s | 20.7 s (3) | 54.5 s |
  | margin "5,3,1" tau 0.075 | 6.4 | 0.419 | 12.0 s | 13.4 s | 28.1 s (5) | 56.2 s |
  | Thompson "5,3,1" tau 0.05 | 5.0 | 0.336 | 11.2 s | 10.7 s | 31.7 s (6) | 56.3 s |
  | Thompson, 2 trees, tau 0.03 | 3.6 x 2 | 0.451 | 20.7 s | 13.9 s | 24.6 s (4) | 62.1 s |

  Best **63.7 -> 51.3 s** (maddubs ~ -5.5 s, shortlist rescore ~ -7 s). PiPNN-style best 148.2 s: 2.9x.
  Margin and Thompson do not beat a fixed "4,2,1" fanout once leaders are rescored with int8;
  Thompson is again below margin at equal copies. Peak 11.0 GB.
- Status of stochasticity: randomness that helps = random leaders (free variety between trees) and
  randomized NN-descent sampling. Stochastic *quantization* (independent or shared dithering,
  stochastic rounding, multi-sketch ranking) and stochastic *replication* have each lost to their
  deterministic counterparts. That is a consistent negative result, with a clear mechanism: noise
  added to a code or a decision adds variance without information.

## 2026-12-12 (b) — Monte Carlo stopping, chunked iterations, random vantage-point trees
All stochastic, all RIAYN's own (absent from the winner and from plain-local-search).
- **Monte Carlo stop** (`stop_rule: sample`, `native.SampleStop`, `riayn_exact_sample`): exact int8 kNN of
  m random points (brute force), sample recall + standard error after each step, stop when est - z se >= 0.8.
  No gold needed: the first *deployable* stopping rule. Its cost is charged to every setting.
  - Accuracy (200k, m = 300, `sample_stop_dev`): estimate within 0.00-0.02 of the official recall, usually
    *below* it (int8 gold vs float gold), se 0.009-0.016.
  - Full set (m = 500, z = 1; `full_wikipedia_sample_stop`): shortlist "4,2,1" c8 stops at iteration 4,
    **64.5 s** including the 8.2 s sample (true recall 0.824; the gold-stop number was 51.3 s on an earlier run).
- **Chunked iterations** (`chunks: 4`, `NNDSession`/`NNDChunks`): one iteration = 4 random quarters of the
  points (random key per point and iteration), sample check after each quarter, stop mid-iteration.
  - 200k: 1.250 -> 1.205 s. Full set (`full_wikipedia_chunks`): 67.7 -> **63.1 s**, stopped at iteration 3.75
    (true recall 0.820), same run conditions.
- **Exact-sample kernel**: a 2x4 register-tiled AVX2 version was 2.6x *slower* than the plain loop under MSVC
  (55 vs 21 ns per dot, single thread). Plain loop over 32-row blocks: 2.45 ns per dot at 20 threads, so ~4.7 s for
  m = 300 at 6.35M. Next: a Hamming prefilter for the sample (top-L by 1-bit, then int8).
- **Random vantage-point trees** (`partition: vp`, inspired by 2nd place): random pivot, median Hamming split,
  leaves of 256/512, many trees, optional overlap. 200k (`vp_trees_dev`, honest stop + chunks):
  4 trees recall 0.09-0.13 vs 0.45 for one shortlist leader tree at similar cost; best vp 1.39 s vs **1.21 s**.
  With overlap 0.1 the copies explode (x13). **Negative**: median splits on 1-bit codes are much weaker cells
  than leader balls rescored with int8, and more random trees do not make up for it.
- Leaderboard numbers are now known (see `docs/related_work/implementations_comparison.md`): winner 187.6 s,
  2nd 202.9 s on wikipedia-eval, 8 vCPU, build + query.
- **Final setting, honest stop** (shortlist "4,2,1", c_leaf 8, pool 20, chunks 4, Monte Carlo stop m = 300, z = 1):
  - 20 threads (`full_wikipedia_final20/20261212-191524`): **55.5 s** (sample 4.7 s included), stop at 3.50 iterations,
    official recall 0.814; + 18.5 s load = 74.1 s.
  - **8 threads** (`full_wikipedia_final8/20261212-191728`): **89.2 s** (sample 6.8 s), stop at 3.25, recall 0.808;
    + 19.2 s load = **108.3 s**. Peak 10.0 GB.
  - Leaderboard, wikipedia-dev, 8 vCPU EPYC 7F72 (Zen 2): winner 172.9 s, 2nd 222.3 s (build + query).
    Our 8 threads run on i7-13700H cores (faster per core, more cache), so this is **not** a like-for-like
    comparison. It does put RIAYN in the same range as the top entries, with a stop rule that needs no gold standard.

## 2026-12-12 (c) — Stochastic stop study, random-selection variants, fair-comparison setup
- **Stop-rule Monte Carlo study** (`scripts/stop_rule_study.py`, `results/logs/stop_rule_study.log`):
  200k, graph recorded every 1/8 iteration (41 checkpoints), per-point recall vs int8-exact gold
  (what the run-time sample sees) and the official float recall (truth); rule replayed with 10,000
  random samples per (m, z, estimator). The int8 gold is unbiased here (+0.002 at the crossing).

  | m | estimator | z | P(true recall < 0.8 at stop) | mean stop (iterations) |
  |---|---|---|---|---|
  | 300 | plain | 1.0 (as used before) | **0.123** | 3.09 |
  | 300 | plain | 1.645 | 0.039 | 3.25 |
  | 300 | **stratified** | **1.645** | **0.028** | **3.13** |
  | 300 | stratified | 2.0 | 0.013 | 3.19 |
  | 300 | regression (2 covariates) | 1.645 | 0.035 | 3.13 |
  | 1000 | stratified | 1.645 | 0.016 | 2.99 |
  | 100 | stratified | 1.645 | 0.047 | 3.39 |
  (true crossing at 2.875 iterations)

  Post-stratifying the random sample on the pool's 15th similarity (known for every point at run
  time; deciles from 100k random rows) gives a lower risk *and* an earlier stop than the plain mean.
  New default: stratified, z = 1.645 (~3% risk), m = 300. The 2M smoke run of the old rule (z = 1, plain)
  stopped at true recall 0.799 with estimate 0.820, one of the expected 12%.
- **Repelling (hard-core) random leaders** (`hardcore`): 2 nl random candidates, keep in random order only
  those farther than the q-quantile of candidate pair similarities from all kept ones.
  200k, 2 seeds, honest stratified stop: no gain in initial recall (0.587 vs 0.585), extra cost:
  3-10% slower. **Negative.**
- **Weighted random chunk order** (`chunk_weight: 1`, Efraimidis-Spirakis keys U^(1/w), w = new candidates):
  1.209 vs 1.217 s ("4,2,1" c8), within noise. **Neutral.**
- Honest-stop recall over all 32 runs of this grid: min 0.802, mean 0.822.
- Fair comparison set up (`scripts/make_compare_subset.py`, `scripts/riayn_task1.py`, `scripts/eval_compare.py`,
  `docker/riayn.Dockerfile`, WSL `~/sisap_compare/compare.sh`): 2M uniform random rows of the full set,
  exact float gold for 2000 random queries; winner built from source (version pins removed: the pinned
  binutils/clang packages no longer exist), 2nd place built from its Dockerfile; one process per
  configuration, external wall clock, 8 CPUs / 9 GB / 8 threads, same daemon, same input file, page cache warmed.
- **Fair comparison results**: see `docs/related_work/fair_comparison.md`. Winner (tuned variant) 23.5 s, RIAYN
  fixed-iteration 25.5 s, winner as submitted 27.0 s, RIAYN self-stopping 27.3 s (no gold), PLS 76.7 s (2M points, 8 CPUs).
- Index build speed-ups: vectorized FWHT/int8 packing, 1 rotation round, movemask sign sketch, Hamming-prefiltered
  sample (`riayn_exact_sample_pf`), native lib v8. Linux build fix (`riayn::id_t`).
- Stop-rule check at 2M: on 12,000 random points the graph's recall was 0.805 +- 0.002 and the 31-seed mean of the
  stratified estimate 0.805: the rule is unbiased; the int8-vs-float gold gap is +0.002.

## (d) More stochastic mechanisms on top of the Monte Carlo stop (2026-12-12)
All honest-stop runs (stratified, 300 random points, z = 1.645), 8 chunks per iteration, 200k dev, seeds 42 and 43
(configs gate_bandit_dev*, early_abandon_dev*). Times = seconds to the stop.

| mechanism | idea | best setting | stop s | recall | vs deterministic gate z=2 (1.21-1.26 s) |
|---|---|---|---|---|---|
| Bernoulli gate | exact product with probability min(1, kappa * P(improve)); P from the calibrated Hamming model | kappa 4 | 1.35 | 0.821 | 7% slower |
| Thompson bandit over gate arms | per chunk, choose a gate (z in {0.5,1,2,3} or Bernoulli) by Thompson sampling on the paired sample-recall gain per second | arms zb | 1.31 | 0.818 | 4% slower |
| Random-coordinate early abandon | after rotation half the coordinates are a random sample: 2 x half-dot + ea_z sd <= threshold -> skip the rest | ea_z 1 | 1.22-1.25 | 0.816 | neutral (only 3-6 of ~90 products per point abandoned) |

At 2M (8 threads, Windows native, 10k-query gold) the Monte Carlo scheduler (start with a small random tree; at each
iteration boundary add another random tree or another NN-descent iteration, whichever last gave more sample-recall per
second) was also slower: mc_321_21 26.5 s (0.805) vs s321c8 25.3 s (0.803) and s421c8 25.4 s (0.809). It always
chose "one extra tree after the first iteration", which the fixed fanout already does more cheaply.
Stage profile at 2M (8 threads): encode 2.6 s, partition 6.1 s, leaves 5.2 s, NND iterations 1.8 / 3.9 / 2.9 s.
The partition (shortlist leader assignment, 8 copies per point) is now the largest single cost.

Reading: the deterministic gate is already close to the Bayes-optimal "evaluate if P(improve) > c" rule, so making it
random or adaptive only adds variance. The Monte Carlo sample is most valuable for *when to stop*, not for steering.
Kept as options (`bernoulli`, `bandit`, `ea_z`, `schedule`), off by default.

## (e) Randomness in leaders, partition and leaves, 2M points (2026-12-12)
Study runner `scripts/partition_study.py`, variants in `configs/studies/*.yaml`, raw CSVs and pooled summary in
`results/compare/` (`forest_variants_2m_summary.csv`). Base = s421c8, 8 threads, honest stratified stop, recall on
10k-query float gold, seeds 42 and 43. Base was repeated 8 times: 20.6 +- 0.7 s, recall 0.809 (min 0.799).
Later runs in a study run ~0.5-1 s slower (laptop heat), so differences under ~1 s are not significant.

| family | variants | initial graph recall | total s | reading |
|---|---|---|---|---|
| base | uniform leaders, full sketch, full leaf Gram | 0.498 | 20.6 | |
| leader distribution | inverse density (alpha 0.5, 1), D^alpha seeding (1, 2), size-balanced (0.5, 2) | 0.493-0.499 | 21.3-22.0 | **no effect** on graph quality; extra cost |
| fewer root leaders | max_leaders 300 | 0.506 | 20.4 | tie |
| random sub-sketch shortlist | 4 / 8 of 16 words | 0.37 / 0.45 | 23.1 / 22.1 | worse |
| two-stage random routing | 32 or 64 random super-leaders, probe 2-5 | 0.40-0.46 | 20.8-21.7 | partition 6.2 -> 3.9-4.9 s, paid back in NND |
| random-view leaves | 12 / 8 / 4 random words per leaf | 0.48 / 0.46 / 0.39 | 21.6-23.1 | leaves only 5.5 -> 4.9 s: Hamming is not the leaf cost |
| circulant random tournament | window rho = 0.5 / 0.35 / 0.25 of the shuffled leaf | 0.50 / 0.42 / 0.34 | 22.3-23.8 | slower than the symmetric Gram; sparse leaves lose more than 8 copies recover |
| rank-biased reverse sampling | weighted reservoir, weight (1 + rank)^-beta, beta 0.5-2 | 0.498 | 21.5-21.6 | neutral |

Findings:
1. The data bias question has a clear answer for BGE-M3 Wikipedia: with 1000 leaders per node and 512-point
   leaves, the leader *distribution* does not matter. Uniform random leaders are as good as density-corrected,
   k-means++-style or balanced ones, and cheaper. Uniform sampling is the right choice here.
2. Every way of making the forest cheaper by sampling less (routing, sub-sketches, sparse leaves) lowers the initial
   recall by about as much as NN-descent then needs to recover: the time-to-0.8 frontier is flat around 20-21 s.
   At this operating point a second of forest and a second of NN-descent buy about the same recall.
3. The leaf stage is bound by the exact products and pool inserts, not by Hamming distances.
Kept as options, off by default: `leader_dist`, `leader_alpha`, `route_top`, `route_probe`, `leaf_words`,
`leaf_rho`, `rev_beta` (native lib v13).

Literature checked for further stochastic ideas: rpForests (Yan et al. 2018, arXiv 1812.11689; recommends split directions
aligned with data spread; after the Hadamard rotation all coordinates have about the same spread, so nothing to gain);
LargeVis-style "few trees + neighbour exploration" (what RIAYN already does); EFANNA (trees + NN-descent).

## (f) Memory reordering, 2M points (2026-12-12)
`scripts/reorder_study.py`: relabel the points so near points sit together in memory, run the unchanged base
pipeline (s421c8, honest stop) on the permuted int8 codes and sketch, map ids back, score on the 10k gold.
Orderings: `lsh` (sort by the first 32 sign bits, 0.4 s), `leaf` / `leaf2048` (concatenated leaves of one cheap
fanout-1 random tree, 4.1 s). Copying 2M x 1024 int8 rows into the new order: 0.6-0.7 s.

| order | partition s | leaves s | NND s per iteration | total s (excl. reorder) | total incl. reorder | recall |
|---|---|---|---|---|---|---|
| none (run first / last) | 5.9 / 6.4 | 5.1 / 5.8 | 3.1 / 3.3 | 19.5 / 21.4 | same | 0.808 / 0.809 |
| lsh | 6.1 | 5.2 | 3.2 | 20.1 | 21.2 | 0.808 |
| leaf | 6.3 | 5.5 | 3.0 | 20.4 | 25.2 | 0.814 |
| leaf2048 | 6.3 | 5.5 | 2.9 | 19.7 | 24.3 | 0.804 |

Reading: no measurable gain in partition or leaves (a 512-point leaf is pulled into L2 once either way, and the
hardware prefetcher streams each 1 KB row), and ~10% per NND iteration with leaf order (~0.8 s per run), less than
the 0.7 s copy even if the ordering itself came free from the forest's first tree. At 8 threads on this laptop the
pipeline is compute-bound, not latency-bound. Not adopted; no native in-place relabel written.
