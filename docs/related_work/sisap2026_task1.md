# SISAP 2026 Challenge — Task 1 (kNN graph construction)

Sources (read 2026-12-12): https://sisap-challenges.github.io/2026/ (rules),
https://huggingface.co/datasets/SISAP-Challenges/SISAP2026 (data), winner repo
https://github.com/TobiasRubel/sisap2026-task1-submit (branch `master`).
Final leaderboard (not read yet): https://sisap-challenges.github.io/sisap26-leaderboard/

## Rules
- All-kNN graph, k = 15, dot product (normalized vectors), all points as queries,
  **without self** (returning n x (k+1) with self first is accepted; self removed before recall).
  Our recall includes self (`sisap_bench.cpp` definition); the official one excludes it,
  so it is lower: compare with `recall_excl_self` (0.80 incl. self ~ 0.79 excl.). Use **excl. self >= 0.8**.
- Ranking: **fastest construction time with average recall >= 0.8**. Time includes data
  loading and preprocessing, build (one index) and graph generation (up to 15 parameter settings).
- Container: 8 vCPUs (AMD EPYC 7F72), **24 GB RAM**, no swap, dataset mounted read-only, 8 h wall clock.
- Any data transformation is allowed (quantization, fewer dims...). Public GitHub repo with working Actions.
- Output HDF5: `knns` (n x k, 1-based), `dists`, attributes algo, task, buildtime, querytime, params.

## Data
- Full: `wikipedia/benchmark-dev-wikipedia-bge-m3.h5`, 14.9 GB, `train` 6.35M x 1024 float16,
  gold `allknn/knns` / `allknn/dists` (32 columns, 1-based, 1-dot). Direct link:
  https://huggingface.co/datasets/SISAP-Challenges/SISAP2026/resolve/main/wikipedia/benchmark-dev-wikipedia-bge-m3.h5
- Small dev (we have it): `wikipedia-small/benchmark-dev-wikipedia-bge-m3-small.h5`, 200k.
- Held-out: `wikipedia-eval/benchmark-eval-wikipedia-bge-m3+goldstandard.h5` (released after the challenge).
- Check the real HDF5 key names/orientation with `scripts/inspect_h5.py` (the card is inconsistent).

## Winner (Tobias Rubel): PiPNN engine on ParlayANN
Full stage-by-stage comparison with RIAYN and the own submission, from the source code: `implementations_comparison.md`.
From the README, `portfolio.task1.txt`, Dockerfile, CMakeLists (the algorithm sources were not read yet).
- **One quantized index**: random-rotation scalar quantization to **int8 (RSQ8)**, streamed from
  HDF5 (`-stream_quantize`), plus a **1-bit sign panel of the rotated vectors (RSQ1)**.
  So the float16 data are never held in RAM.
- Partitioning with Hamming assignment and Hamming leaves (`-hamming_assign -hamming_leaf`):
  multi-level fanout schemes "5,3,1" ... "9,3,1" (fanout 15-27), cluster_size 512/1024,
  fraction_leaders 0.005, top_level_leaders 500, `assign_margin_tau 0.1` (margin-based
  replication), leaf_k 10-12, k_build 20.
- 0-2 rounds of NN-descent with a filter (`nnd_filter` 24/32, `nnd_expand_m 12`, `nnd_cell_order`).
- 14 settings submitted in one run (the rules allow 15): a portfolio around the 0.8 threshold.
- C++17, ParlayLib, Google Highway SIMD, Eigen, mimalloc; `-march=znver2` (AVX2, no AVX-512).
- => Very close to our RIAYN design (1-bit assignment + 1-bit leaves + short NN-descent);
  differences to study: rotation before quantizing, int8 exact products, margin-based
  replication, deeper fanout schemes, fewer NN-descent rounds.

## Own submission (PiPNN): TODO (what it did, score, why it underperformed)
