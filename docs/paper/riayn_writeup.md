# Random Is All You Need? Stochastic 1-bit kNN-graph construction with a Monte Carlo stopping rule

*Draft, 2026-12-12. Every number links back to a result file or a section of `docs/notes/research_log.md`
(cited as "log (x)").*

## Abstract

We study how far randomness can carry an all-kNN-graph builder for SISAP 2026 Task 1: the 15-NN graph,
by dot product, of 6.35M Wikipedia BGE-M3 embeddings (1024-d), ranked by time to recall@15 ≥ 0.8.
RIAYN stores rotated int8 codes plus a 1-bit sign sketch. It builds a starting graph from random
leader trees ranked in Hamming space, then refines it with Hamming-gated NN-descent run in random chunks.
Its main new piece is a **Monte Carlo stopping rule**. The exact neighbours of 300 random points are computed
once. After every chunk the graph's recall is estimated on them, post-stratified on a covariate every point
already carries. The run stops when the lower confidence bound passes 0.8. No ground truth and no portfolio of
pre-tuned settings is needed.

We compared RIAYN with the top two Task 1 entries, both built from source, on the same machine. The setting was
a 2M-point random subset with 8 CPUs, timed from load to exit. Self-stopping RIAYN ran in 27.3 s; the winner's
submitted configuration took 27.0 s and second place 76.7 s. When we tuned both on the subset, the winner was
about 7% faster (23.5 s vs 25.5 s).

We also report a systematic study of where randomness helps. It helps as *variety* (random leaders) and as
*sampling for estimation* (the stopping rule). It does not help as *noise* added to codes, assignments or
decisions. At the 0.8 operating point the time-to-target frontier is flat across 27 forest variants.

## 1. Introduction

Task 1 of the SISAP 2026 Indexing Challenge asks for the k = 15 nearest-neighbour graph of every point under the
dot product. Submissions are ranked by total time (build + query) among configurations reaching recall@15 ≥ 0.8.
The winning entry is a tuned PiPNN engine with a 14-configuration portfolio, from which the evaluator picks the
fastest one that passes (`docs/related_work/implementations_comparison.md`). Second place ("plain local search",
PLS) uses 1-bit vantage-point initialisation, Hamming neighbour-of-neighbour refinement and int8/fp16 re-ranking.

This project asks a different question: **can randomness be the organising principle?** That means random
quantization, random selection, random sampling and Monte Carlo estimation, rather than more engineering of a
deterministic pipeline. The constraint is a 16 GB laptop (≤ 12–14 GB in use).

Contributions:
1. A complete 1-bit/int8 pipeline (C++/AVX2, Python driver) that matches the Task 1 winner's submitted
   configuration on the same machine, at a fraction of the second-place time (§5.1).
2. A **Monte Carlo stopping rule** with post-stratification that makes the run self-terminating at a controlled
   risk: 2.8% of runs stop below 0.8, and the estimate is unbiased at 2M points (§3.5, §5.2). Neither top entry
   has an equivalent: both rely on a portfolio scored with ground truth.
3. A **map of where randomness pays** in kNN-graph construction: twenty-odd stochastic mechanisms, each measured
   against its deterministic counterpart with the honest stopping rule (§5.3). Most of the results are negative,
   for one consistent reason.
4. A same-machine comparison protocol and harness for Task 1 entries (§4, `scripts/compare/`).

## 2. Related work

- **PiPNN / the Task 1 winner** (github.com/TobiasRubel/sisap2026-task1-submit): random-leader partitions with
  replication (fanout), leaf-wise exact kNN, then a short refinement. Our own SISAP 2026 submission was also
  PiPNN-based and placed poorly; it motivated this project.
- **Plain local search, 2nd place** (github.com/henrixapp/sisap2026-plain-local-search): 1-bit sketches with
  random vantage-point trees and Hamming neighbour-of-neighbour search, re-ranked in int8 and fp16.
- **NN-descent** (Dong et al., 2011): local joins of neighbours' neighbours, with sampling and the new/old rule.
- **Random projection forests** (Yan et al., 2018, arXiv:1812.11689), **LargeVis**, **EFANNA**: a few random trees
  followed by neighbour exploration. That is the same two-phase shape we use.
- **RaBitQ**-style 1-bit estimators and asymmetric fast scan: we implemented an asymmetric scan (log, "Asymmetric
  fast scan") and found it slower than the exact int8 product at these candidate set sizes.

## 3. Method

### 3.1 Representation
Each vector is rotated by a randomized Hadamard transform (one round; one, two and three rounds give exact int8
kNN recall 0.9918 / 0.9920 / 0.9920). It is then quantized to int8 with a global scale (±4 sd, 5·10⁻⁵ of
coordinates clipped). The 1-bit sign sketch (1024 bits = 16 words) is computed from the int8 codes with an AVX2
compare-and-movemask. At 6.35M points this needs 6.5 GB of int8 data plus 0.8 GB of sketches, so the run fits in
~10 GB in total.

### 3.2 Random leader forest
Each node draws uniformly random leaders (≤ 1000, 0.5% of the node). Every point is ranked against all leaders
by Hamming distance, the 10 closest are re-scored with exact int8 products, and the point joins its f best
leaders, with fanout "4,2,1" by depth. Recursion stops at leaves of ≤ 512 points.

### 3.3 Leaves
Inside a leaf: a symmetric Hamming Gram (AVX2 popcount), then per row a histogram selection of the 8 Hamming-closest
points and exact int8 products for those, which are inserted into both points' pools (pool size 20).

### 3.4 Gated, chunked NN-descent
Local joins sample 8 new and 8 reverse neighbours. A pair gets an exact product only if a linear model of
similarity in cos(πh/D), plus z = 2 residual standard deviations, could beat the worse of the two points' pool
minima. The model is refitted each iteration on pool pairs. Each iteration runs as 8 random chunks: every point
gets a random key, and the stopping rule is checked between chunks.

### 3.5 Monte Carlo stopping rule
At index time, m = 300 points are drawn uniformly at random. Their exact int8 top-15 is found with a Hamming
prefilter: a two-pass radius holding ~2000 candidates, then exact products. This agrees with brute force on 99.93%
of neighbours and costs 1.3–1.8 s at 2M points. After each chunk the per-point recall of the sample is computed.
It is post-stratified on the pool's current 15th similarity, a quantity every point carries, using decile
boundaries from 100k random rows. The run stops when estimate − 1.645·se ≥ 0.8.

## 4. Experimental setup

- **Data.** The full Task 1 Wikipedia set (6.35M × 1024, float16), the 200k development file, and a 2M uniform
  random subset (seed 2026, `scripts/make_compare_subset.py`) used for the same-machine comparison. Ground truth
  is exact float top-15 without self, for 10,000 random queries (standard error ≈ 0.002 on recall).
- **Hardware.** Laptop, i7-13700H (6P + 8E cores, 20 threads), 16 GB. The comparison runs in WSL2 Docker with
  `--cpus=8 --memory=9g` and 8 threads per method.
- **Protocol** (`scripts/compare/README.md`). Each configuration runs as its own process. Time is measured
  externally from container start to exit (load, encode, build, write), with the page cache warmed. The winner was
  built from source (its pinned compiler packages no longer exist; only the pins were removed). PLS was built
  from its own Dockerfile. All three use the same input file.
- **Caveats.**
  - The 2M subset is used because PLS needs ~20 GB at 6.35M and WSL is capped at 10 GB.
  - PLS runs on AVX2 here (its VPOPCNTDQ path needs AVX-512).
  - Laptop heat makes consecutive runs 0.5–1 s slower at 2M, so the baseline is repeated at the start and end
    of each study.
  - The "winner, tuned" row comes from cheaper variants of its own settings that we tuned on the subset.

## 5. Results

### 5.1 Same-machine comparison

![Same-machine comparison](figures/fig1_fair_comparison.png)

*Figure 1. Fastest configuration with recall@15 ≥ 0.8 per method. Times are means of 4 runs except RIAYN fixed
(1 run) and PLS (1 run). Recall is on 10,000 random queries. Source: `docs/related_work/fair_comparison.md`,
`results/compare/eval_10k.txt`.*

- With equal tuning effort the winner is ~7% faster: 23.5 s vs 25.5 s.
- Self-stopping RIAYN (27.3 s) matches the winner's submitted configuration (27.0 s). It is the only entry that
  decides on its own when to stop.
- Second place is ~3× slower here.
- RIAYN's index build went from 7.4 s to 1–3 s in this phase: vectorized rotation and int8 packing, one rotation
  round, movemask sketch, prefiltered sample.
- The challenge's own timing (the build + query times each program records) gives the same ordering: winner
  tuned 22.2 s, winner as submitted 25.9 s, self-stopping RIAYN 25.1–26.3 s (`results/compare/eval_10k.txt`).
  The external wall clock adds 1–2 s per program (process start, imports, writing the graph).
- Run natively on Windows, self-stopping RIAYN records 25.3 s (recall 0.803), the same as in the container, so
  Docker adds no overhead.

### 5.2 The stopping rule

![Stop rule](figures/fig2_stop_rule.png)

*Figure 2. Risk vs speed of the stopping rule, replayed 10,000 times per point on recorded 200k-point graphs
(m = 300). Source: log (c), `scripts/stop_rule_study.py`.*

- The plain sample mean at z = 1 stops below 0.8 in 12.3% of runs.
- Post-stratifying on the 15th pool similarity lowers both the risk and the stopping time: 2.8% at 3.13
  iterations, vs 3.9% at 3.25 for the plain mean at the same z.
- Raising m to 1000 gives 1.6% at 2.99 iterations.
- At 2M points the rule is unbiased. On a saved graph whose recall on 12,000 random points is 0.805 ± 0.002, the
  mean estimate over 31 sample seeds is 0.805, with observed spread 0.0076 vs the reported se of 0.0087.
- The int8-vs-float ground-truth gap is +0.002.
- Over all honest-stop runs at 2M (§5.3) the final recall ranged from 0.797 to 0.824.

### 5.3 Where randomness helps

| Randomness used as | Mechanism | Outcome | Source |
|---|---|---|---|
| **Variety** | Random leaders per node and per tree | **Essential**: the cheapest source of different partitions | log 12-12 |
| **Sampling for estimation** | Monte Carlo stopping rule, post-stratified | **Key contribution**: deployable stopping without ground truth | §5.2 |
| **Sampling for work** | Random chunks per iteration | Small gain (full set 67.7 → 63.1 s) | log (b) |
| Noise in codes | Independent dithered 1-bit sketches (τ > 0) | Worse at every τ | log 12-12 |
| | Shared-threshold dithering, multi-sketch ranking | Same quality as sign, extra cost | log 12-12 |
| | Stochastic rounding (2–4 bits) | Worse than deterministic at every width | log "Adopted tricks" |
| Noise in decisions | Thompson (Gumbel) replication | Below the deterministic margin rule at equal copies | log "Adopted tricks" |
| | Bernoulli gate (P(improve) from the gate model) | 7% slower than the deterministic gate | log (d) |
| | Thompson bandit choosing the gate per chunk | 4% slower | log (d) |
| Random sub-structures | Random-word sub-sketch shortlist | Worse initial graph, slower | log (e) |
| | Random-view leaves, circulant random-tournament leaves | Slower (sparser leaves lose more than 8 copies recover) | log (e) |
| | Random vantage-point trees (as in PLS) | Much weaker cells (initial recall 0.09–0.13 vs 0.45) | log (b) |
| | Two-stage random routing via super-leaders | Partition −2 s, paid back in NN-descent | log (e) |
| Biased sampling | Leader distributions: inverse density, D^α, size-balanced; hard-core leaders | **No effect** on graph quality | log (c), (e) |
| | Rank-biased (hub-aware) reverse sampling; weighted chunk order | Neutral | log (c), (e) |
| Adaptive schedules | Random-coordinate early abandon; Monte Carlo tree-vs-iteration scheduler | Neutral / slower | log (d) |

![Flat frontier](figures/fig3_flat_frontier.png)

*Figure 3. Initial-graph recall vs time to recall 0.8 for 27 forest variants at 2M points (2 seeds each, honest
stop). The grey band is the baseline's mean ± 1 sd over 8 runs. Source:
`results/compare/forest_variants_2m_summary.csv`, log (e).*

Three findings stand out:
1. **Data bias.** On BGE-M3 Wikipedia embeddings the leader distribution does not matter: initial recall is
   0.493–0.499 for every distribution tried. Uniform sampling is right, and the cheapest.
2. **A flat frontier.** Cheapening the forest by sampling less lowers initial recall by just as much as
   NN-descent then has to recover. Times fall in 20.4–23.8 s whether initial recall is 0.33 or 0.52. At this
   point a second of forest and a second of refinement buy about the same recall.
3. **Compute, not memory.** Relabelling points so near points are adjacent in memory leaves the partition and
   leaf stages unchanged and makes NN-descent only ~10% faster per iteration, less than the cost of the
   permutation (log (f)).

### 5.4 Full set

On the full 6.35M set (20 threads, earlier stopping rule: plain estimate, z = 1, 4 chunks), RIAYN reaches
recall 0.814 in 55.5 s plus 18.5 s load (log (b)). On 8 threads it reaches 0.808 in 108.3 s including load, with a
10.0 GB peak.

The published leaderboard (8 vCPU EPYC Zen 2) has the winner at 172.9 s and second place at 222.3 s on
wikipedia-dev. The hardware differs, so this is a range check, not a comparison. The same-machine comparison of
§5.1 is the one to cite.

## 6. Discussion

**Why noise in codes and decisions hurts.** A stochastic quantizer or a randomised assignment is unbiased, but
ranking, which is all a kNN graph needs, is hurt by variance and not by bias. The deterministic Hamming gate
already approximates the optimal "evaluate if P(improve) > c" rule, so randomising it only adds variance.

**Why sampling for estimation helps.** The question "is the graph good enough yet?" is a population mean, and a
few hundred random points answer it to ±0.009. Post-stratifying on a quantity every point already carries (its
15th pool similarity) gives variance reduction for free. This is where randomness is irreplaceable: a
deterministic pipeline must either over-iterate or rely on a ground-truth-tuned portfolio, as both top entries do.

**Limitations.**
- The same-machine comparison uses 2M points, not the full 6.35M set.
- All runs are on one laptop with heat drift.
- Two of the five rows in Figure 1 are single runs.
- The winner's "tuned" variants were tuned by us, not its authors.
- We did not port RIAYN's stopping rule to the winner's engine. It would likely help it as much as it helps us,
  which would be a fair point in its favour as a contribution independent of the pipeline.

## 7. Future work
- Port the Monte Carlo stopping rule to the winner's PiPNN engine and measure time saved vs its portfolio.
- Re-run the comparison on a larger machine at the full 6.35M set (all three methods).
- Reduce the cost per exact comparison, which is the actual bottleneck: shorter codes for refinement, or a
  two-stage int4/int8 product.
- Sequential testing (e.g. an always-valid confidence sequence) so that checking after every chunk does not
  inflate the risk.

## Reproducibility
- Native core `cpp/` (library version 13), Python bindings `src/riayn/native.py`.
- Challenge-style runner `scripts/riayn_task1.py` with `configs/task1_portfolio.yaml`.
- Studies: `scripts/stop_rule_study.py`, `scripts/partition_study.py` (`configs/studies/*.yaml`),
  `scripts/reorder_study.py`, `scripts/run_native_knn.py` (`configs/experiments/*.yaml`).
- Comparison harness `scripts/compare/`; scoring `scripts/eval_compare.py`; figures
  `scripts/make_writeup_figures.py`.
- 94 tests: `python -m pytest -q -p no:anyio`.
