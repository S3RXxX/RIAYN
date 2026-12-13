# Part 1 — beam-search strategies on fixed graphs

One C++ program (`beam.cpp`) builds graphs and runs search strategies on them. Small Python scripts prepare the
queries, drive the runs and summarize the results. Every strategy runs on the **same fixed graph**, so search is
measured apart from construction.

## Build

hnswlib is header-only and is compiled from source into `beam.exe`. Fetch it into its own directory outside the
repo (pinned commit used here: `ca426729609b3221563047ceb269cc1213e0d376`, 2026-09-14):

```
git clone https://github.com/nmslib/hnswlib.git ../ext_src/hnswlib     # from the RIAYN parent folder
cmake -S scripts/beam -B scripts/beam/build -G "Visual Studio 17 2022" -A x64 [-DHNSWLIB_DIR=<checkout>]
cmake --build scripts/beam/build --config Release                      # -> scripts/beam/build/bin/beam.exe
```

The flags are MSVC `/O2 /arch:AVX2` (AVX2, FMA, F16C), the same as `cpp/`.

## Data and graphs

```
python scripts/beam/prep_queries.py     # data/processed/beam/{dev200k_self,dev200k_otest,wiki2m_self}.q + datasets.json
```

| Query set | Queries | Gold |
|---|---|---|
| `dev200k_self` | 10,000 random base points of the 200k dev set (seed 2026); self excluded | `allknn/knns` |
| `dev200k_otest` | the 10,000 held-out `otest` queries of the dev set | `otest/knns[:, :15]` |
| `wiki2m_self` | the 10,000 points of `gold_sample10k.h5` (2M subset); self excluded | exact float top-15 |

Each gold set was spot-checked against brute force (`prep_queries.py` prints the check).
`self` queries are the Task 1 setting: every query is a base point and must not return itself.

Graphs (offsets from `datasets.json`; 8 threads):

```
beam build --h5 <h5> --offset <off> --n <n> --d 1024 --graph hnsw   --M 16 --efc 200 --threads 8 --out data/processed/beam/<ds>_hnsw.bgr
beam build --h5 <h5> --offset <off> --n <n> --d 1024 --graph vamana --R 32 --L 64 --alpha 1.2 --threads 8 --out data/processed/beam/<ds>_vamana.bgr
```

- `hnsw` is hnswlib with a float16 inner-product space (distance 1 − dot). It streams rows in chunks of 100k, so
  only hnswlib's own copy of the vectors is held.
- `vamana` is our implementation of DiskANN's Vamana: a random R-regular start, a greedy search from the medoid
  for each point, α-robust pruning on the squared L2 of unit vectors (2 − 2·dot), and two passes (α = 1, then
  α = 1.2). It runs in parallel with striped locks.

Build logs and times are in `results/beam/builds.csv`.

## Strategies (`run_bench.py`)

| Family | Strategy | What changes |
|---|---|---|
| baseline | `base` (first) / `base_end` (last) | Entry from the HNSW hierarchy (the medoid for Vamana); fixed beam L; exact float16 products |
| entry | `entry_medoid`, `entry_rand1`, `entry_rand8`, `entry_pivot1`, `entry_pivot8` | Fixed medoid; 1 or 8 random seeds; best 1 or 8 of 1,024 random pivots ranked by Hamming distance |
| termination | `term_patP` | L = 256 plus a patience rule: stop after P expansions with no change in the top-(k+1) |
| cheap-first | `gate_z{0,0.5,1,2}` | Once the beam is full, a 1-bit Hamming estimate a + b·cos(πh/D) + z·sd must beat the worst beam entry before the exact product (RIAYN's gate) |
| two-stage | `int8_rerank`, `gate8_z{1,0.5}`, `bit_rerank` | Traverse with rotated int8 codes, or gate + int8, or 1-bit estimates only; exact re-rank of the final beam |
| memory | `noprefetch`, `reorder_*` | Software prefetch off; BFS relabelling of vectors and graph (separate process) |

The int8 codes and sketches follow RIAYN's representation: one randomized Hadamard rotation, a global int8
scale clipped at ±4 sd, and a sign bit per rotated coordinate. They are built at load time and not timed.

## Output

`results/beam/<dataset>_<graph>_<qset>.csv` has one row per (strategy, L) with these columns:

- recall@10 and recall@15;
- QPS with 8 threads (median of 3 passes over the 10k queries);
- single-thread QPS and latency (best of 2 passes over 2,000 queries);
- exact, int8 and Hamming evaluations per query;
- skipped candidates and hops (expansions) per query;
- the process's peak working set.

`summarize.py` interpolates every strategy's Pareto frontier at fixed recall targets
(`summary_recall15.csv`) and draws `fig_frontier_*.png`.

```
python scripts/beam/run_bench.py --dataset dev200k --graph hnsw --qset self
python scripts/beam/summarize.py --targets 0.9,0.95,0.97,0.99
```

## Stochastic beams (`run_bench.py --set stoch`)

Three ways to add randomness to the same beam, alone or on top of `gate8_z1`:

| Strategy | What changes |
|---|---|
| `keep{τ}` | Gumbel retention: the beam keeps the top L by similarity plus Gumbel(τ) noise, as in Kool et al.'s stochastic beam search. The exact top-k is tracked separately. |
| `sel{τ}` | Gumbel-softmax choice of the next node to expand |
| `drop{p}` | Each out-edge is skipped with probability p |

Output: `<dataset>_<graph>_<qset>_stoch.csv`. Figures: `fig_stoch_*.png`.

## Beam search for kNN-graph construction

`beam construct` turns an initial graph into a kNN graph with R = 40: forward lists first, then reverse edges.
It then runs one beam search per point per round (Jacobi: lists are replaced at the end of each round) and
scores recall on the `self` gold set.

```
python scripts/beam/riayn_stages.py --dataset dev200k [--extra 3]    # RIAYN's pool at forest/it1/it2/stop (+ post1..3)
python scripts/beam/run_construct.py --dataset dev200k --exp refine --stage forest|it1|stop [--pool_tag riaynlong]
python scripts/beam/run_construct.py --dataset dev200k --exp allknn  # HNSW .bgr + search of every point
```

- `refine` seeds each point's beam with its own current neighbours.
- `allknn` enters through the HNSW hierarchy.

Output: `<dataset>_construct.csv` (an `init` row gives the starting recall) and `<dataset>_riayn_stages[_long].csv`.

## The author's SISAP'26 prototype (`legacy/`)

`legacy/pipnn_dot.hpp` is the prototype's beam search and graph builder from the submitted Task 1 commit,
unchanged. `legacy_compat.h` maps its GCC built-ins to MSVC.

- `legacy_bench search`: runs its `query` on our fixed graphs and query sets. Output: `legacy_search.csv`.
- `legacy_bench full`: runs its pipeline end to end with the submitted defaults. Output: `legacy_full.csv`.

This comparison is a personal-improvement view only, kept apart from the strategy figures.

## Figures and summaries

```
python scripts/beam/summarize.py --targets 0.9,0.95,0.97   # summary_recall15.csv, fig_frontier_*.png
python scripts/beam/plot_extra.py                          # fig_stoch_*, fig_construct_*, fig_prototype_*,
                                                           # construct_summary.csv, prototype_summary.csv
```
