# RIAYN roadmap (written 2026-12-12)

Objective: Task 1 = fastest all-kNN graph (k = 15, dot product) with recall@15 >= 0.8,
on a **big dataset under a RAM limit**. Fast 0.9+ is a bonus. Goal 3 of the project is
to test stochastic 1-bit quantization; a well-supported negative result is acceptable.

Latest full set (6.35M, 2026-12-12), honest Monte Carlo stop (no gold): 55.5 s on 20 threads, 89.2 s on
8 threads (+~19 s load), recall 0.81, peak 10.0 GB (shortlist + int8 rescore, fanout "4,2,1", c_leaf 8, pool 20,
chunked iterations, sample m = 300). Leaderboard (8 vCPU Zen 2): winner 172.9 s, 2nd 222.3 s on wikipedia-dev.
Latest dev (200k, rotated int8 data): RIAYN sign 0.8 in 1.34 s vs PiPNN-style 2.89 s.
Earlier, float16 data (200k x 1024, 20 threads, i7-13700H), official recall (no self):
RIAYN (sign sketches, Hamming partitions + Hamming-ranked leaves + Hamming-gated
NN-descent) reaches 0.8 in 1.51 s vs 2.83 s for the tuned PiPNN-style baseline.
(With self counted, the older metric: 1.40 s vs 2.77 s.)
Stochastic sketches (tau > 0) have been slower than sign everywhere so far.

## Caveats to fix before trusting the numbers
- **Recall metric fixed:** the official recall excludes self. `run_native_knn.py` now uses it by
  default (`recall_metric: official`); runs before 2026-12-12 16:12 counted self.
- **The 0.8 stop uses the gold standard.** `stop_at_target` looks at recall, which a real
  submission cannot do. Pick a fixed iteration count (or a `delta` rule) on dev and report
  it on held-out data / a different subsample. Both pipelines currently get the same
  advantage, so the ratio is fair, but the absolute times are optimistic.
- Single runs: report the median of >= 3 seeds, with min and max.
- Thread count and CPU differ from the challenge machine: re-measure with its core count.
- The sketch time is included, but data loading is not. The challenge clock may include it:
  check the rules.

## Recommended order

### 1. Scaling and memory (do first)
Target: the full Wikipedia set, **n = 6.35M x 1024 float16 (14.9 GB file)**. The official container
has 24 GB / 8 vCPUs; our own budget is **12-14 GB** (16 GB laptop). Details: `docs/related_work/sisap2026_task1.md`.

**Memory budget at n = 6.35M** (GB = 1e9 bytes):

| Item | Bytes/point | Total |
|---|---|---|
| X float16 (as stored) | 2048 | **13.0 GB: does not fit with everything else** |
| X int8 (rotated scalar quantization) | 1024 | 6.5 GB |
| sign sketch of rotated X (1 x 1024 bits) | 128 | 0.81 GB |
| pool K = 20 (ids 4 + sims 4 + flag 1) | 180 | 1.14 GB |
| NN-descent samples, sample = reverse = 8 | ~144 | 0.91 GB |
| leaves, fanout 3 (int32 ids) | 12 | 0.08 GB |
| output n x 15 (ids + dists) | 120 | 0.76 GB |
| **total with int8 X** | | **~10.2 GB**, + per-thread scratch and Python (~0.5 GB) |

So 12-14 GB is not too harsh, but **float16 X cannot stay in RAM**: stream the HDF5 in blocks
straight into int8 + sketch, as the winner does (`-stream_quantize`).
The gold standard (32 x int32) is only needed for evaluation: read the first 16 columns
after the build (0.4 GB), outside the timed part.

**int8 recall check** (20k dev subsample, exact kNN on quantized vectors vs float gold, official metric aside):
plain global scale 0.909-0.938 (BGE-M3 has outlier dimensions); per-row scale 0.988;
**random rotation + global scale at 4 sd 0.993**, rotation + per-row 0.994.
=> rotate first (d = 1024 is a power of 2: a randomized Hadamard transform is O(d log d),
about 6.5e10 operations for the full set instead of 1.3e13 for a dense rotation).
Side effect worth testing: the sign sketch of rotated vectors is SimHash with orthogonal
projections, which beat sign-of-coordinates in the sanity experiment.

Steps:
1. DONE (Python h5py blocks + C++ rotation/quantization, `load_dataset(representation="int8")`):
   float16 block -> rotation -> int8 + sign sketch; never hold float16 X. Measure load time
   (it counts in the challenge time).
2. int8 exact products (AVX2 `vpmaddubsw`/`vpmaddwd`, or AVX-VNNI `vpdpbusd` on this CPU;
   the EPYC 7F72 is Zen 2: AVX2 only, so VNNI must stay optional). Int8 GEMM micro-kernel for
   the float-baseline stages.
3. Peak RSS logging in `run_native_knn.py` (psutil).
4. Scaling curve on subsamples 25k / 50k / 100k / 200k / 1M / 6.35M: time to 0.8 (official),
   iterations, peak memory, with 8 threads (challenge) and 20 threads (laptop).
   Gold for subsamples of the full file: the first 15 columns of `allknn/knns` are only valid for
   the full set. For subsamples use brute force on GPU (torch + CUDA; 1M^2 x 1024 is ~1e15 flops,
   minutes) or simply use prefixes whose gold we compute once.
5. Download the full file (14.9 GB, HuggingFace link in the related-work note; 389 GB free on C:).

### 0. Fair comparison DONE (2026-12-12): see docs/related_work/fair_comparison.md
Winner ~7% faster at equal tuning; RIAYN self-stopping = winner as submitted; PLS ~3x slower.
Next: close the graph-stage gap (~1 s of 21 s at 2M) and repeat at 3-4M rows if memory allows.

### 1a. Monte Carlo stopping: DONE (2026-12-12), with chunked iterations
Next on it: a Hamming prefilter for the sample's exact kNN (it still costs 4.7-6.8 s), and measuring how
often the rule stops below 0.8 over many seeds (z = 1 gives ~16% risk per check if the estimate sits on 0.8).
Then: run the winner's and plain-local-search's code on this laptop for a like-for-like comparison.

### 1a (old text). Stochastic idea with the best chance left: Monte Carlo stopping
The 0.8 stop still uses the gold standard. A deployable rule: exact kNN of a random sample of
~300 points (int8 brute force, ~2 s at 6.35M), recall of the current graph on that sample after
every iteration (standard error ~0.012), stop when its lower confidence bound passes 0.8. This
makes randomness essential to the submission (no gold needed) and lets each run stop at the
first sufficient iteration instead of a fixed count chosen with margin.

### 1b. Next at full scale (from the first 6.35M runs)
- Better initial graph at the same cost: fanout schemes per level ("3,2,1", "5,3,1" as the winner),
  top-level leaders 500-1000, pool 20-24; margin/instability-based replication instead of fanout.
- Cheaper NN-descent iterations (55 of 78 s): smaller samples late, skip converged points,
  fewer iterations by starting from a better graph.
- Fixed iteration count instead of gold-based stopping; 8-thread runs (challenge machine).
- Memory: peak 10.9 GB; drop the Python-side copies (gold) when not evaluating.

### 2. Stochastic quantization: a clean experiment (positive or negative)
Make the result defensible rather than anecdotal:
- Small noise only: tau in {0, 0.02, 0.05, 0.1}, 5 seeds, Wikipedia + gooaq, time to 0.8
  and to 0.9, and forest recall per replica. Same budget for every tau.
- Separate the two roles noise could play:
  1. **Diversity between partitions** (what we tested): compare with free diversity,
     i.e. different random leaders on the *same* sign sketch. If random leaders already give
     the same diversity, noise only adds error: this is the likely explanation.
  2. **Better ranking** (untested at the pipeline level): R dithered sketches summed estimate
     the angle more finely than one sign sketch (dithering keeps magnitude information).
     Try rank_tau in {0.05, 0.1, 0.25} with R in {2, 4} against a 2-4x longer *SimHash*
     (random projections), which is the honest baseline at equal bits. The early sanity
     experiment suggests SimHash wins; confirm it inside the pipeline.
- Targeted noise, where it could pay off:
  - **Boundary-only replication:** a point goes to a second leader only if its margin
    (best minus second-best Hamming) is small. Noise is one way to decide that; the margin
    itself is the deterministic version. Compare both with fanout 3.
  - Noise only in early tree levels (coarse splits), sign deeper down.
- Theory note: expected Hamming distance between two dithered codes vs angle and tau,
  per-bit agreement probability. Shows analytically that per-sketch neighbour preservation
  falls with tau, and how many repetitions R are needed to compensate.
- Write-up: "dithering adds independent per-code noise; it buys diversity that random
  leaders give for free" (if the experiments confirm it).

#### Status after the shared-threshold probe (2026-12-12)
Independent per-point noise was the wrong model (pure error). Shared thresholds make each
stochastic sketch a valid LSH, which removes most of the damage, but random leaders already give
the same variety for free. So "noise for variety between partitions" is a negative result
unless a cheaper source of variety is missing. Where stochasticity still has a distinct role
(none of these is in the winner's PiPNN):
- **Instability-driven replication:** assign a point under R shared-threshold sketches (top level
  only, cheap); replicate it only to the leaders it lands on in different sketches. Points with a
  stable assignment get one copy. This is a probabilistic version of the winner's deterministic
  margin rule (`assign_margin_tau`): compare at equal leaf_points.
- **Randomized multi-level codes from 1-bit sketches:** summing R shared sketches per coordinate is
  a dithered (R+1)-level quantizer, built only from bit operations. As a *symmetric* Hamming code
  it costs as much as int8 (see log). Its use is as the data side of an **asymmetric** estimator
  (next item), and for theory: subtractive dither makes the quantization error independent of
  the signal, so the Hamming -> dot calibration is unbiased for every pair (deterministic sign
  has data-dependent bias). Check whether that shrinks the gate's sigma.
- **Asymmetric "fast-scan" gate (user's idea: 1-bit codes read as bytes):** exact int8 q against
  1-bit codes of its candidates with 4-bit nibble lookup tables and `vpshufb` (32 lookups per
  instruction). Lower error than sign-vs-sign, and much cheaper than an exact product, which a
  gate needs. Details in `ideas.md`.
  **Done 2026-12-12 (research log):** 1.5x lower error than Hamming, but not cheaper than an exact
  int8 product at d = 1024 with ~40-member neighbourhoods: NN-descent gate 1.8 s vs 1.27 s total
  with Hamming; partitions a tie (better forest recall, slower assignment). Revisit at 6.35M
  (cache-miss-bound exact products) and with partial-dimension scans for leader assignment.

### 3. Speed (at the scale chosen in step 1)
Profile at the 0.8 setting: sketch 0.06 s, partition 0.23 s, leaves 0.32 s, NN-descent 0.78 s
(3 iterations).
- NN-descent (largest): the gate still computes ~65% of the exact products. Try a tighter gate
  per iteration (z large early, small late), a Hamming prefilter on samples before the join,
  and skipping old x old pairs (already done) plus pairs already seen (bloom or visited bits).
- Leaves: shorter codes for partitioning (256-512 bits from a random subset/projection),
  AVX2 popcount (vpshufb / Harley-Seal), prefetch for the random-access exact reranks.
- Exact products in int8 with AVX-VNNI (also helps memory, see step 1).
- Fewer passes over memory: fuse leaf kNN into the partition, sort pool rows lazily.
- First NN-descent iteration: the forest pool is already mostly "new"; try a smaller sample there.
- Ideas from the winner and other participants, and from Chávez (goal 2): add once
  `docs/related_work/` is filled.

### 4. Submission hygiene
- Fixed hyperparameters chosen on dev, no gold-based stopping.
- Output in the challenge format (1-based ids, self first): `save_knn_graph` already does this.
- Reproduce on the challenge hardware/container: thread count and memory limit.

## Answered (2026-12-12)
- Data: 6.35M x 1024 float16; official limits 24 GB / 8 vCPU / 8 h; own budget 12-14 GB.
- Loading counts in the time. Recall excludes self (now the default metric of the scripts).
- Winner: PiPNN engine with rotated int8 + 1-bit sign panel, Hamming assignment/leaves,
  margin replication, 0-2 NN-descent rounds (see related-work note).

## Still open
- Read the winner's algorithm sources (`engine/algorithms/`) and the final leaderboard times.
- Own submission: settings, score, why it underperformed.
