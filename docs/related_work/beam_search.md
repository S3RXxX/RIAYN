# Part 1 — Beam search over proximity graphs: state of the art and benchmark

*Written 2026-12-13. Bib keys refer to `docs/report/part1.bib` (new entries for this part) or
`docs/report/references.bib` (existing entries). Every new entry was checked on 2026-12-13 against Crossref
(DOI records or bibliographic search), the arXiv API, or the publisher's own page (NeurIPS, PMLR). DBLP was not
usable: its API now answers automated clients with a bot check. Benchmark numbers come from
`results/beam/*.csv` (runner `scripts/beam/run_bench.py`, engine `scripts/beam/beam.cpp`).*

## 0. Beam search in general

**Origin and definition.** Beam search goes back to the Harpy speech recognizer [lowerre1990harpy]. At each step
it keeps only the hypotheses whose score lies within a "beam" of the best one. In its usual form it is a
breadth-limited best-first search: expand every hypothesis in the current set, score the successors, and keep the
best B. Memory and time are linear in B. The price is completeness: the optimum can fall out of the beam and
never come back. Everything below is a different answer to two questions: which hypotheses to *keep*, and when
to *stop*.

**In combinatorial search and scheduling.** *Filtered* beam search [ow1988filtered] scores successors in two
stages. A cheap local evaluation first filters them down to a short list, and the expensive global evaluation
runs only on the survivors. This is the same cheap-first idea as the 1-bit gate and the int8-then-exact
cascades of §4–§5.

**Beam search as best-first search.** Meister, Vieira and Cotterell [meister2020bestfirst] show that beam search
can be run as best-first search with a priority queue. When the score is monotonic in the sequence length,
hypotheses that cannot reach the final set are pruned early: the result is the same, and runs up to 10× faster. Graph ANN search (§1) is exactly this best-first form. Its "hypotheses" are graph nodes,
and the list capped at `L` is the bounded queue.

**In sequence decoding.**
- Neural machine translation made beam width a widely studied knob. Wider beams find sequences that score
  higher but are often *worse* translations (the "beam search curse" [koehn2017six]).
- Freitag and Al-Onaizan [freitag2017beam] prune a beam adaptively, with relative and absolute score thresholds,
  for fewer expansions at equal quality. These are the decoding counterparts of the adaptive termination rules
  of §3.
- Meister, Cotterell and Vieira [meister2020answer] argue that beam search works *because* it is inexact: it
  optimizes a regularized objective that favours uniform information density.
- For open-ended generation, deterministic beams produce repetitive text, and *sampling* works better
  [holtzman2019degeneration].
- Diverse beam search [vijayakumar2018diverse] splits the beam into groups and penalizes similarity between
  groups.

**Stochastic beam search.** Kool, van Hoof and Welling [kool2019stochastic] add independent Gumbel noise to the
log-probabilities and run beam search on the perturbed scores. With B kept, this returns an *exact sample without
replacement* of B sequences (the Gumbel-top-k trick). It extends the Gumbel-max trick, which A* sampling
[maddison2014astar] had already combined with search. Stochastic beam search therefore keeps the beam's shape
and makes its retention rule random, with a temperature that runs from greedy (no noise) to pure sampling.

**What carries over to graph search.** On a proximity graph the "score" is the similarity to the query, and the
beam holds candidate nodes. The stochastic counterparts we test (§8) are these:
- Gumbel-perturbed *retention*, as in Kool et al.;
- Gumbel-perturbed *selection* of the next node to expand, a softmax over the unexpanded candidates instead of
  the argmax;
- random subsampling of each node's out-edges, the analogue of NN-descent's sampling rate;
- random restarts (several random entries, §2).

The RIAYN question applies here as well. Does randomness help as variety, or does it only add variance to a
ranking?

## 1. The baseline algorithm and its cost model

Every graph index in this survey answers a query q by the same routine. HNSW calls it `ef`-search
[malkov2020hnsw], DiskANN/Vamana calls it `GreedySearch` with list size `L` [subramanya2019diskann], NSG calls it
search-on-graph [fu2019nsg]:

1. Seed a candidate list with one or more entry points.
2. Repeatedly take the best candidate not yet expanded, compute q's distance to each of its out-neighbours not
   yet visited, and insert those that beat the worst entry of the list. The list is capped at `L` (`ef`).
3. Stop when every entry in the list has been expanded. Return the best k.

A visited set (a per-thread epoch array in hnswlib, a hash set in DiskANN) stops a node from being scored twice.
With `L = 1` this is plain greedy routing, as in the original NSW [malkov2014nsw]. `L > k` adds backtracking:
the search can walk through worse nodes to escape local optima. The theory of greedy and beam search on such
graphs is reviewed by Prokhorenkova and Shekhovtsov [prokhorenkova2020theory]. In high dimension the number of
steps grows quickly, and backtracking (a beam) is what makes it work in practice.

**Cost model.** A query costs about `hops × degree` distance evaluations. Each one reads a vector at a random
address: 2 KB for our 1024-d float16 rows, 32 cache lines. On our data (§8) one query of the baseline at
recall@15 ≈ 0.97 makes 40–45 expansions and 700–1300 exact products. So there are two separate budgets:

- *arithmetic*: the number of distance evaluations × the dimension, cut by cheaper distances (quantized codes,
  partial dimensions, 1-bit estimates);
- *memory*: the number of random vector fetches, cut by smaller codes, prefetching, or a layout that puts graph
  neighbours near each other.

Wang et al. [wang2021graphsurvey] survey and benchmark 13 graph indexes on both axes. ANN-Benchmarks
[aumuller2020annbench] fixed the methodology we follow: recall against queries per second, one curve per index,
with the build kept apart from the search.

## 2. Entry-point selection

- **Hierarchy (HNSW).** Upper layers hold exponentially fewer nodes with long links. A greedy descent with
  `ef = 1` through them gives the layer-0 search its entry point [malkov2020hnsw].
- **Fixed medoid (Vamana, NSG).** One entry point, the point nearest the dataset centroid, for every query
  [subramanya2019diskann, fu2019nsg]. NSG adds a spanning-tree pass so every node can be reached from it.
- **Is the hierarchy needed?** Lin and Zhao [lin2019promises] found that in high dimension a flat graph searches
  as well as HNSW. Munyampirwa et al. [munyampirwa2024hubs] test this at scale. They report that a flat graph
  matches HNSW on high-dimensional data, and explain it with *hubs*: a few well-connected nodes that every
  search passes through anyway, so they act as a natural highway.
- **Random or multiple entries.** Several random seeds make the search more robust on poorly connected graphs,
  at the cost of more evaluations at the start. GPU searches such as CAGRA [ootomo2024cagra] seed every query
  with many random nodes, because a wide first step suits the hardware.
- **Entry from a cheap index.** The entry can also come from a small sample ranked by a cheap code. This is
  what our `pivot` strategy does: 1,024 random points ranked by Hamming distance on 1-bit sketches. The same
  idea underlies RIAYN's leader assignment.

## 3. Beam width and termination

- **Fixed `L` / `ef`.** This is the standard rule, and the knob every benchmark sweeps. Recall rises and speed
  falls with `L`, while the number of expansions grows about linearly with it.
- **Learned adaptive early termination.** Li et al. [li2020earlyterm] show that the work a query needs to reach
  a given recall varies widely. They train gradient-boosted trees on features of the search's intermediate
  state to predict when to stop, and report up to 7.1× lower latency than fixed settings at equal recall, for
  both graph (HNSW) and IVF indexes.
- **Declarative recall.** DARTH [chatzakis2025darth] trains a recall predictor and checks it periodically during
  search, so the user asks for a target recall rather than an `ef`.
- **Patience / no-improvement rules.** Stop when the top-k has not changed for P consecutive expansions. The rule
  is cheap and needs no training. It is our `term_patP` strategy.
- **Probabilistic routing.** Lu et al. [lu2024probrouting] skip neighbour evaluations that a cheap test says are
  unlikely to beat the current worst result, and give a probabilistic guarantee for the test. This sits between
  termination and pruning.

## 4. Pruning cheap-first

Most neighbours scored during a beam search do *not* enter the list. The idea is to reject them with a cheaper
estimate than the exact product.

- **ADSampling** [gao2023adsampling]: randomly rotate the data, then compute the distance dimension by dimension.
  After every block of dimensions, a hypothesis test decides whether the partial sum can still beat the
  threshold. Most rejected candidates need only a fraction of the dimensions. The same paper adds the test to
  HNSW and IVF.
- **FINGER** [chen2023finger]: estimate the distance to a neighbour from precomputed projections onto the edge
  (low-rank residual angles), and compute the exact distance only when the estimate passes. It reports 20–60%
  speed-ups on HNSW.
- **RaBitQ** [gao2024rabitq]: 1-bit codes after a random rotation, with an unbiased estimator and an error bound.
  It can serve as the cheap test or as the traversal distance.
- **RIAYN's Hamming gate.** Before every exact int8 product in NN-descent, RIAYN estimates similarity from the
  Hamming distance of two 1-bit sign sketches through a fitted linear model in cos(πh/D). It skips the product
  when the estimate plus z residual standard deviations cannot beat the current threshold. Our `gate_z*`
  strategies apply exactly this gate inside a beam search.

## 5. Two-stage and re-ranking searches

Traverse the graph with compressed vectors, then re-rank the final list with full precision.

- Product quantization [jegou2011pq] is the classic compressed distance. DiskANN keeps PQ codes in RAM for
  traversal and full vectors on SSD for re-ranking [subramanya2019diskann].
- LVQ [aguerrebere2023lvq] uses per-vector scalar quantization to 4–8 bits for graph traversal, plus a residual
  for re-ranking. It reports large gains because the search is memory-bound.
- Our `int8_rerank` traverses on rotated int8 codes (RIAYN's representation, half the bytes of float16) and
  re-ranks the final beam exactly. `bit_rerank` traverses on 1-bit estimates only. `gate8_*` combines the
  Hamming gate with int8 traversal, which is RIAYN's own cheap-to-exact cascade.

## 6. Memory layout, prefetching and parallelism

- **Software prefetch.** hnswlib prefetches the next neighbour's vector while it scores the current one
  [malkov2020hnsw]. Our `noprefetch` strategy switches this off.
- **Graph reordering.** Coleman et al. [coleman2022reorder] relabel the nodes (Gorder, RCM and others) so that
  graph neighbours lie close in memory. They report up to 40% lower query latency. Our `reorder_*` strategies use
  a BFS relabelling from the entry point. In Part 3, RIAYN's own relabelling made NN-descent only ~10% faster per
  iteration (writeup §5.3).
- **Batching and intra-query parallelism.** GPU searches process many queries together and expand many
  candidates per step [ootomo2024cagra]. iQAN [peng2023iqan] parallelises a single query's beam across threads
  on CPU. Task 1 queries are all n points, so inter-query parallelism (one query per thread) is already enough.
  We use only that.

## 7. Beam search inside construction vs search-free construction (the link to Task 1)

- **HNSW** inserts each point by running an `ef_construction`-search on the graph built so far, then selects
  neighbours with a heuristic [malkov2020hnsw].
- **Vamana** does the same with a greedy search from the medoid and α-robust pruning, in two passes
  [subramanya2019diskann]. ParlayANN [manohar2024parlayann] makes these builds deterministic and parallel with
  batched (prefix-doubling) insertion.
- **NSG** starts from an approximate kNN graph and runs a search per node to collect candidates [fu2019nsg].
- **Search-free builders.** These replace the per-point search with partitioning plus local all-pairs:
  PiPNN [rubel2026pipnn] (the basis of the Task 1 winner [rubel2026task1]) and Chávez's Dense
  [chavez2026dense]. Chávez [chavez2026wall] argues that the random memory accesses of per-point search are what
  limits search-based construction.
- **NN-descent** [dong2011nndescent] (RIAYN's refinement) is search-free too. It is a local join, not a
  query-driven search.

For Task 1 the question is whether "build an index, then search every point" can compete with these
search-free builders. §8 measures the search half on our own data.

## 8. Benchmark

The code is in `scripts/beam/` (see its README) and the numbers are in `results/beam/`. One C++ engine runs every
strategy on fixed graphs:

- HNSW (M=16, efc=200, hnswlib from source) at 200k and 2M;
- Vamana (R=32, L=64, α=1.2) at 200k and 2M (2M build: 579 s, added 2026-12-13; it reaches at most recall 0.969
  at L=128, so it is reported at 0.95).

The data are BGE-M3, 1024-d float16, dot product. The query sets are 10k base points searched for their own 15
neighbours ("self", which is what all-kNN does) and, at 200k, the held-out queries ("otest"). Every run uses 8
threads; each point is the median of 3 repetitions. The baseline runs first and last in every study and agrees
within 3%.

### 8.1 Search strategies

Speed-up over the baseline at equal recall@15 (`results/beam/summary_recall15.csv`):

| strategy | HNSW 200k self @.95 | self @.97 | otest @.90 | Vamana 200k self @.97 | otest @.90 | HNSW 2M self @.95 | Vamana 2M self @.95 |
|---|---|---|---|---|---|---|---|
| base QPS | 43.9k | 29.0k | 19.6k | 30.0k | 18.8k | 20.1k | 12.1k |
| medoid entry | 0.95 | 0.96 | 0.98 | 0.99 | 0.96 | 0.78 | 1.00 |
| 8 random entries | 0.85 | 0.90 | 0.94 | 0.64 | 0.82 | 0.78 | 0.89 |
| 1-bit pivot entry | 1.05 | 1.02 | 1.02 | **1.53** | 1.05 | 1.11 | **1.52** |
| patience | 0.90 | 0.94 | 0.97 | 1.29 | 0.89 | 1.03 | 1.31 |
| no prefetch | 0.98 | 0.99 | 1.01 | 1.00 | 1.00 | 0.96 | 0.94 |
| BFS reorder | 0.93 | 1.01 | 1.04 | 1.10 | 1.05 | 1.04 | 1.08 |
| 1-bit gate (z=1) | 1.52 | 1.66 | 1.70 | 1.58 | 1.50 | 1.52 | 1.42 |
| int8 + re-rank | 1.38 | 1.40 | 1.44 | 1.50 | 1.41 | 1.38 | 1.35 |
| 1-bit + re-rank | 0.88 | 0.90 | 1.81 | 0.81 | 1.47 | 0.83 | 1.10 |
| gate → int8 → exact (gate8) | 1.76 | 1.90 | 1.94 | 1.76 | 1.77 | 1.72 | 1.59 |
| gate8 + BFS reorder | **1.85** | **2.00** | **2.01** | **2.07** | **2.02** | **1.87** | **1.90** |

What the table shows:

- **Arithmetic is the lever.** The cascade cuts exact products from about 540 to 25 per query (at 200k,
  recall 0.95).
- **Entry points matter only on flat graphs.** The 1-bit pivot gives 1.5× on Vamana at both 200k and 2M.
- **Patience, prefetch and reorder are second order.** Reordering adds 4–19% once the cascade is in place.
- **Pure 1-bit traversal needs about 4× more hops.**

### 8.2 Stochastic beams

Files: `*_stoch.csv` and `fig_stoch_*.png`. Three variants were tested:

- Gumbel retention (Kool et al. on a graph, with the exact top-k kept aside);
- Gumbel-softmax expansion order;
- edge dropout.

Results:

- Retention costs 2–28% at τ ≤ 0.02.
- Dropout costs 6–50%.
- Expansion order is mostly within ±4% (one point at −15%). It raises the best recall at L=128 by up to 0.01.
- At 2M: gate8 gives 1.68×, gate8+sel 1.65×, gate8+keep 1.52×.

Noise in the search never pays. This is the same lesson as Part 3.

### 8.3 Beam search for building the kNN graph

Files: `*_construct.csv`, `construct_summary.csv` and `fig_construct_*.png`.

| | 200k | 2M |
|---|---|---|
| RIAYN alone, Monte Carlo stop | 0.81 @ 1.9 s | 0.81 @ 26.7 s |
| RIAYN continued 3 iterations past the stop (level-off) | 0.879 @ 2.4 s | 0.838 @ 28.3 s |
| RIAYN forest graph + 1 gated beam round, L=16 | 0.81 @ 2.5 s | — |
| RIAYN it1 graph + 1 round, L=16 | — | 0.79 @ 36 s |
| RIAYN stop graph + 1 round, L=16 | 0.884 @ 3.2 s | 0.862 @ 44 s |
| RIAYN stop graph + 2 rounds, L=24 | 0.927 @ 5.6 s | 0.898 @ 79 s |
| HNSW build + gated search of all points, L=16 | 0.91 @ 27.4 s | 0.88 @ 447 s |
| SISAP'26 prototype (author's), end to end | 0.92 @ 120 s | 0.89 @ 2223 s |

Beam search loses as a *replacement* for NN-descent's early iterations. It wins as a *polish* after the stop,
since it is the only way past NN-descent's level-off. Searching every point is cheap (2 s at 200k); building the
index the search needs is not (25 s).

### 8.4 Personal note: the SISAP'26 prototype

Files: `legacy_search.csv`, `prototype_summary.csv`, `fig_prototype_*.png`. The prototype's code is unchanged in
`scripts/beam/legacy/`.

On the same graphs and queries, at equal recall:

| | 200k | 2M |
|---|---|---|
| new exact baseline | 1.2–1.45× | 1.5–1.6× |
| gate8 cascade | 2.2–2.5× | 2.8–2.9× |
| gate8 + BFS reorder | 2.4–2.9× | 3.1× |

The prototype spends 93–95% of its end-to-end time building its graph. Its search was not the bottleneck.

## 9. What transfers to RIAYN and Task 1

1. **The cheap-first cascade** (1-bit gate → int8 → exact) is the best search strategy we tested, at about
   1.8–2×. It is what RIAYN already does inside NN-descent, so the design holds for search too.
2. **Add a beam-search polish phase after RIAYN's stop.**
   - It reuses RIAYN's codes and gate.
   - The stop rule can choose between more NN-descent (cheaper up to about 0.87 at 200k and 0.84 at 2M) and
     beam rounds (the only route to 0.9 and above).
   - This is the main new idea from Part 1 for Task 1.
3. **Use RIAYN's 1-bit pivots as entry points** on flat graphs (1.5× on Vamana, at no extra cost).
4. **Keep randomness out of the search.** It pays in candidate generation and in the stop rule, not in beam
   retention or expansion.
5. **Skip prefetch and patience; consider locality reordering** (4–18% on top of the cascade).

The full write-up is `docs/report/sections/part1_beam_search.tex`.
