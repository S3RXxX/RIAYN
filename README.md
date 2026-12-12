# RIAYN
Random Is All You Need

Approximate kNN-graph construction for the **SISAP 2026 Indexing Challenge, Task 1**,
built on repeated *stochastic* 1-bit quantizations: each coordinate becomes 1 with a
probability that grows with its value. Coordinates near 0 are noisy and coordinates far
from 0 are stable. Points that keep colliding across many random sketches are treated as
neighbour candidates, then refined into the final graph.

University research project with three goals:
1. State of the art and benchmarking of beam search strategies (`docs/related_work/beam_search.md`)
2. Study of Edgar Chávez's recent work (`docs/related_work/chavez_new_dogs.md`)
3. **A new kNN-graph construction method based on stochastic 1-bit quantization** (the code in this repo)

## Layout

```
RIAYN/
├── configs/
│   ├── datasets/          # one YAML per dataset: path, dims, metric, gold file
│   └── experiments/       # one YAML per experiment (start from _template.yaml)
├── data/                  # NOT committed
│   ├── raw/               # challenge HDF5 files as downloaded
│   ├── gold/              # gold-standard kNN graphs
│   └── processed/         # subsamples, cached sketches (regenerable)
├── cpp/                   # native core (C++17, AVX2/FMA, OpenMP), loaded via ctypes
│   └── src/               # gemm.hpp, forest.hpp, nndescent.hpp, pool.hpp, riayn_core.cpp
├── src/riayn/             # the Python package (native.py = bindings)
│   ├── data/              # dataset loading, subsampling, normalisation
│   ├── quantization/      # sign and stochastic 1-bit quantizers
│   ├── candidates/        # sketch collisions -> candidate neighbour lists
│   ├── graph/             # kNN-graph build and refinement (NN-descent, beam search)
│   ├── baselines/         # brute force, sign-only, PiPNN, other participants
│   ├── eval/              # recall@k, timing, memory
│   └── utils/             # config, seeding, logging, result I/O
├── scripts/               # command-line entry points (download, run, plot)
├── notebooks/             # exploration only; reusable code moves into src/
├── tests/                 # pytest
├── results/
│   ├── runs/<exp>/<time>/ # raw per-run outputs + copy of config (NOT committed)
│   ├── tables/            # aggregated CSVs (committed)
│   └── logs/              # NOT committed
├── figures/
│   ├── exploratory/       # quick plots (NOT committed)
│   └── paper/             # final figures for the report (committed)
└── docs/
    ├── notes/             # research_log.md, ideas.md
    ├── related_work/      # goals 1 and 2, challenge notes
    ├── report/            # final write-up (LaTeX)
    └── references.bib
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
cmake -S cpp -B cpp/build            # MSVC 2022 / GCC / Clang, needs OpenMP
cmake --build cpp/build --config Release
pytest
```

The native library ends up in `cpp/build/lib/` (override with the `RIAYN_CORE` env var).
Native tests are skipped if it is not built.

## Conventions

- Ids are **0-based** everywhere in the code. `riayn.data` converts from and to the challenge's 1-based files.
- Similarity is the inner product (vectors are unit-norm), higher is closer.
- Recall@k follows the challenge: `|pred[:k] ∩ gold[:k]| / k`, with the point itself counted (it sits at gold position 0).
  `exclude_self=True` gives the stricter recall over the k other neighbours.

## Experiments

| Script | What it measures |
|--------|------------------|
| `scripts/run_sanity_quantization.py` | Hamming kNN over sign / stochastic / SimHash sketches: raw recall, and recall after exact reranking of the top-C candidates (brute force, O(n²): small data only) |
| `scripts/run_collision_candidates.py` | Collision counting over T random key tables (sign / stochastic, coordinates / projections, fixed / random positions): candidate recall vs T, window and C |
| `scripts/run_knn_graph.py` | **Full pipeline**: stochastic partition forest → NN-descent with 1-bit Hamming prefilter → challenge-format graph; recall vs time per tree / iteration |
| `scripts/run_native_knn.py` | **Main experiments, native C++**: RIAYN (stochastic 1-bit sketches: Hamming-space partitions, Hamming-ranked leaves, Hamming-gated NN-descent) vs the PiPNN-style baseline, stage by stage. Configs `compare_riayn_pipnn_*.yaml`; method in `docs/notes/riayn_method.md`, plan in `docs/notes/roadmap.md` |
| `scripts/profile_pipeline.py` | cProfile of the Python pipeline stages |
| `scripts/inspect_h5.py` | Layout, norms and id convention of a new HDF5 file |

Datasets: `configs/datasets/gooaq-small-dev.yaml` (10k × 384 dev set) and
`configs/datasets/wikipedia.yaml` (Wikipedia dev set, 200k × 1024 float16, gold distances stored as 1 − dot).

## Workflow

1. Add a dataset config in `configs/datasets/` and place the files in `data/raw/` and `data/gold/`.
2. Copy `configs/experiments/_template.yaml` and edit it.
3. Run the experiment. Outputs go to `results/runs/<name>/<timestamp>/`.
4. Aggregate results into `results/tables/`, plot into `figures/`, and log in `docs/notes/research_log.md`.
