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

Vectors are unit-norm, so cosine = inner product.
