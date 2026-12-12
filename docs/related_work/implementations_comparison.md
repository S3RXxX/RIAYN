# RIAYN vs other implementations (written 2026-12-12)

Sources:
- **Winner**: T. Rubel, https://github.com/TobiasRubel/sisap2026-task1-submit (branch `master`). Read:
  `engine/algorithms/PipNN/{pipnn.h, neighbors.h, pipnn_utils.h}`, `quantization/{rotation.h,
  rsq_encoder.cc, processleaf_rsq.cc, pipnn_rsq-inl.h}`, `portfolio.task1.txt`. Not read: `pipnn_rsq.cc`,
  `assignleaders_rsq.cc`, `utils/graph.h`. No timings or recall in the repo. The leaderboard could not be parsed.
- **Own 2026 submission** (Guimerà Roig & Sánchez Gala, *PiPNN for k-NN Graph Construction: Inverse-Size
  Merging and Diversified Beam Search*, SISAP 2026 paper).
- **PiPNN-style baseline**: our own float re-implementation in the RIAYN core (`partition: float, leaf: gemm, nnd: gemm`).
- **RIAYN**: this repo, current best full-set setting (fanout "4,2,1", c_leaf 8, pool 20, Hamming everywhere).

## Stage by stage

| | Own submission | Winner (PiPNN + RSQ) | PiPNN-style baseline (ours) | RIAYN (current) |
|---|---|---|---|---|
| Data in RAM | float16 (int8 supported, not evaluated) | int8 "RSQ8" + 1-bit "RSQ1" panel; HDF5 **mmapped**, encoded in 64k chunks, pages dropped (`MADV_DONTNEED`) | float16 or int8 | int8 + 1-bit sign sketch; HDF5 read in 64k-row blocks by h5py |
| Rotation | none | per-vector normalise, random signs, **one** unnormalised FWHT (d = 1024 is a power of 2, so no extra random mixing) | — | randomized Hadamard, **3 rounds** |
| int8 scale | — | **per vector**: 127 / max\|y\|, plus a norm factor per vector | — | **global** (+-4 sd), exact integer products, no per-vector factor |
| 1-bit code | — | sign of the rotated int8 (derived, no float pass) | — | same: sign of rotated int8 |
| Exact product kernel | float FMA (F16C) | int8 `maddubs` abs/sign trick (32 bytes per instruction), or Highway | float FMA GEMM | int8 sign-extend + `madd` (16 bytes per instruction) |
| Hamming kernel | — | Highway popcount on bytes, byte accumulation up to 31 tiles | — | AVX2 `vpshufb` nibble popcount + `vpsadbw` (since today) |
| Leaders | random | random, 500-1000 at depth 0, 0.005 m below (cap 1500) | random, 0.005 m (cap 1000) | same as baseline |
| Assignment, depth 0 | float GEMM | **int8 dot** (exact on codes) | float GEMM | **Hamming** |
| Assignment, depth >= 1 | float GEMM | **Hamming shortlist of 10 leaders, then int8 rescore**, keep top `fanout` | float GEMM | **Hamming only** |
| Replication | fanout 10 / 3 | fanout scheme "5,3,1" ... "9,3,1" (x15-27) **trimmed by a margin rule**: keep leader r only while (best - score_r) <= 0.1 * best; clear winners get 1 copy (depth >= 1 only) | fanout scheme, fixed | fanout scheme, fixed ("4,2,1" = x8) |
| Small buckets | inverse-size weighted random merge (paper contribution) | merged into the last bucket that still fits | merged into the most similar valid leader | same as baseline |
| Depth control | — | max depth 3; deeper nodes split randomly | depth guard 64 | depth guard 64 |
| Leaf kNN | float GEMM all pairs, bi-directed k_l = 2 | Hamming all pairs, top `leaf_k` (10-15), **int8 rescore**, both directions | float GEMM all pairs, top k_leaf | Hamming all pairs, top `c_leaf` (8-16), **int8 rescore**, both directions |
| Leaves processed | after partition | **fused**: each leaf as soon as it is produced | after each partition | after each partition |
| Candidate store | HashPrune reservoirs (LSH bucket per direction, diversity) | heap of width k_build = 20 | pool K = 16-24 | pool K = 20 |
| Refinement | none: navigation graph (R = 64) + **beam search per point** (L = 32, 12 diverse entries) | **0-2 passes of 2-hop expansion**: for u, neighbours of its 12 closest neighbours, dedup, keep the 32 closest by **Hamming**, int8 exact for those, merge both ways; points in top-level-cell order | NN-descent (new/old flags, sampled forward + reverse lists), GEMM local joins, until 0.8 | same NN-descent, local joins **gated by a calibrated Hamming prediction** (a + b cos(pi h/D) + z sigma vs worst pool entries) |
| Iterations at 6.35M | — | 1-2 | 3-6 | 5-6 |
| Final list | beam search top 15 | first 15 of the heap | pool top 15 | pool top 15 |
| Settings per index | 1 | **14-config portfolio** on one encoded index | 1 | 1 |
| Parallelism | OpenMP | ParlayLib | OpenMP | OpenMP |

## What is the same
RIAYN converged to the winner's core design: rotated int8 + 1-bit sign codes, random leaders,
Hamming in the tree and in the leaves, int8 rescoring of a short Hamming list, both-direction
inserts, and a 1-bit filter before exact products in refinement. Our PiPNN-style baseline is
the float version of the same skeleton. It is closer to the original PiPNN than to the winner.

## Where RIAYN differs (and which side looks better)
1. **Assignment quality.** The winner rescores a Hamming shortlist with int8 (depth >= 1) and uses
   int8 at depth 0. RIAYN uses Hamming alone. Our initial graph is weak at scale (recall 0.32-0.40 vs
   0.47 for float partitions at the same fanout), which costs 3-6 NN-descent iterations.
   -> **Adopt**: Hamming top-10 shortlist + int8 rescore. It is cheap (10 exact products per point per level).
2. **Replication.** The winner uses large fanouts trimmed per point by a score margin. RIAYN uses a
   fixed fanout. Margin trimming puts copies where a point is ambiguous, which is what our fanout
   sweep could not do (more fanout = more leaf work everywhere).
   -> **Adopt as the baseline rule**; the *stochastic* variant (replicate where the assignment flips
   across shared-threshold sketches) is RIAYN's distinct alternative to test against it.
3. **Refinement.** The winner runs 1-2 passes of 2-hop expansion with a fixed "32 closest by Hamming"
   filter. RIAYN runs classic sampled NN-descent with a calibrated gate (z sigma). Theirs is simpler,
   has no reverse-sample bookkeeping and a predictable cost. It relies on a strong initial graph.
   -> Try it once the initial graph is better. Our calibrated gate is a difference worth keeping
   in the comparison (adaptive vs fixed-size filter).
4. **Exact int8 product.** `maddubs` with the abs/sign trick handles 32 bytes per instruction against
   our 16. -> **Adopt** (2x on the exact-product part of leaves and refinement).
5. **Per-vector vs global int8 scale.** The winner normalises each rotated vector to its own max.
   RIAYN keeps one global scale, so products stay exact integers and comparable without per-vector
   factors, at a clip rate of 5e-5. Recall of exact int8 kNN: 0.993 (global, 20k sample). Probably equal in practice.
6. **Fused partition + leaves** (no list of all leaves kept): less memory and better cache reuse.
   -> Adopt when memory gets tight.
7. **Portfolio of 14 settings on one index** (allowed by the rules: up to 15). The encode/load cost is
   paid once, and the cheapest setting that reaches 0.8 on the eval set wins.
   -> Do the same for the final submission.
8. **Stochastic quantization** (RIAYN's research question): absent from the winner and from the own
   submission. Results so far: independent noise hurts; shared thresholds are neutral (no better
   than free random-leader variety); stochastic multi-sketch ranking costs more than it saves.

## Own submission vs both
It optimised a different target: a *navigable* graph (HashPrune diversity, R = 64, RobustPrune option)
followed by a beam search for every point. Diversity pruning helps search, but every point pays a
search, and diverse edges are not the k closest ones. No quantization (float16, 2 KB per point).
Both the winner and RIAYN skip the search entirely and keep the k closest candidates directly. That is
the main reason for the gap. The paper's inverse-size merge targets the same depth problem the winner solves with a hard depth cap.

## Numbers we can compare
None yet against the winner on the same machine: the repo has no timings and the leaderboard could not be parsed.
Next: build and run the winner's engine on this laptop (same data, 8 and 20 threads) to have a
real reference instead of our PiPNN-style re-implementation.

## Update 2026-12-12 (after adopting tricks)
Adopted: `maddubs` int8 dot, Hamming shortlist + int8 rescore for leader assignment (all levels,
including depth 0, where the winner uses plain int8), margin rule as an option. Full set: 63.7 -> 51.3 s.
Still different from the winner: classic sampled NN-descent with a calibrated Hamming gate (vs 2-hop
expansion with a fixed top-32 filter), fixed fanout preferred over margin trimming at equal cost,
global int8 scale with 3-round Hadamard, stochastic options (shared-threshold sketches, Thompson
replication, random sub-sketch shortlists), and a stage-by-stage ablation framework.

## Second place: plain-local-search (henrixapp/sisap2026-plain-local-search), read 2026-12-12
Read: README, `src/main.c`, `src/knn.c`, `src/kernels.c`, `src/kernels.inc`. Not read: `src/matrix.c`, headers, the `knn-optimisation` branch.
- **Codes**: sign bits of the *raw* embedding (no rotation), per-vector int8 (max|x|/127), fp16 kept.
- **Initial graph**: Qn = 12 randomized vantage-point partitions in Hamming space (random pivot,
  median split by distance histogram, leaves < Qb = 256), all pairs by Hamming in each leaf,
  inserted into a **Hamming-only pool of k = 96**.
- **Plain local search**: Ln = 2 rounds; for every u, the first Du = 32 neighbours, then the first Dv = 40 of
  each of those (<= 1280 candidates), deduplicated with a 4096-slot hash, **Hamming only**; reverse inserts in round 0 only.
  It is a neighbour-of-neighbour join, not a beam search.
- **Rerank**: int8 dot for the 96 pool entries (inserted both ways), fp16 exact for the top R = 18, output top 15.
- AVX-512 VPOPCNTDQ or an AVX2 LUT popcount; OpenMP; a cache-friendly vertex order from one more VP split (leaves of 64).
- Contrast with the winner and RIAYN: no ball/leader partitions at all, and no exact products until the very end.

## Leaderboard (results/summary.parquet, Task 1, best recall >= 0.8 setting per team, total = build + query, 8 vCPU)
| team | wikipedia-eval (6.0M) total | wikipedia-dev (6.35M) total | recall |
|---|---|---|---|
| pipnn (winner, Rubel) | 187.6 s (10.9 + 176.7) | 172.9 s | 0.818 |
| plain-local-search (2nd) | 202.9 s (61.1 + 141.8) | 222.3 s | 0.800 |
| plain-local-search, optimised (post-challenge, marked *) | 146.4 s | — | 0.801 |
| deglib | 320.0 s | 331.4 s | 0.803 |
| crusty-coders (R-trunks) | 405.6 s | 458.8 s | 0.801 |
| wh-team (fwht-jl + pynndescent + rerank) | 945.2 s | 887.5 s | 0.855 |

RIAYN on wikipedia-dev with the honest Monte Carlo stop: **108.3 s** (89.2 s + 19.2 s load) on **8 threads**
of an i7-13700H, recall 0.808 (74.1 s on 20 threads). The leaderboard machine (8 vCPU EPYC 7F72, Zen 2) is
slower per core, so this is not like-for-like: run the winner's and 2nd's code on this laptop before claiming anything.
