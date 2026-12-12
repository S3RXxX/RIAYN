# Data

Nothing in this folder is committed (see `.gitignore`).

| Folder       | Contents                                                       |
|--------------|----------------------------------------------------------------|
| `raw/`       | Challenge datasets exactly as downloaded (HDF5).               |
| `gold/`      | Gold-standard kNN graphs used to compute recall (when separate). |
| `processed/` | Derived, regenerable artifacts: subsamples, cached sketches.   |

## Inventory

| File | Source | Shape | Notes |
|------|--------|-------|-------|
| `raw/benchmark-dev-gooaq-small.h5` (16 MB) | TIRA bundle `sisap-2026/task-1-spot-check-20260602-training` | train 10000 x 384 float32 | gold in `allknn/knns` (1-based, self first, 32 stored), `allknn/dists` = inner-product similarities; k = 15 |
| `raw/benchmark-dev-gooaq-small.config.json` | same bundle | | original task config |
| `raw/benchmark-dev-wikipedia-bge-m3-small.h5` | Task 1 Wikipedia dev set | train 200000 x 1024 **float16** | gold `allknn/knns` (1-based, self first, 32 stored); `allknn/dists` are **1 - dot, ascending**; also `itest/` and `otest/` query sets (not used by Task 1); k = 15 |
| `raw/config-benchmark-dev-wikipedia-bge-m3-small.json` | same | | original task config |

Metric: dot product. Rows are unit-norm (up to float16 rounding for Wikipedia), so dot = cosine.
