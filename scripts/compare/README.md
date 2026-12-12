# Same-machine comparison with the top-2 SISAP 2026 Task 1 entries

Run inside WSL Ubuntu (its own Docker daemon), from `~/sisap_compare`:
- `winner/`: https://github.com/TobiasRubel/sisap2026-task1-submit, image `pipnn:rebuilt` built from source with
  `winner.Dockerfile.unpinned` (the original `Dockerfile.build` pins binutils/clang package versions that are no
  longer in the Ubuntu and LLVM repositories; the pins are removed, nothing else changes).
- `pls/`: https://github.com/henrixapp/sisap2026-plain-local-search, image `pls:rebuilt` from its own Dockerfile.
- RIAYN: image `riayn:task1` from `docker/riayn.Dockerfile`, runner `scripts/riayn_task1.py`, portfolio
  `configs/task1_portfolio.yaml`.
- Data: `scripts/make_compare_subset.py` (2M uniform random rows of the full 6.35M set) copied to
  `~/sisap_compare/data/wiki2m`; gold for 10,000 random queries (exact float) in `gold_sample10k.h5`.

Protocol: one process per configuration; wall clock from `docker run` to exit (load, encode, build, write);
`--cpus=8 --memory=9g`, 8 threads (`PARLAY_NUM_THREADS`, `-t`, `OMP_NUM_THREADS`); page cache warmed before each run.
Scoring: `scripts/eval_compare.py gold_sample10k.h5 <outputs>` (recall@15 without self, se ~0.002).
Raw timings: `compare_runs.csv`, `repeats.csv`; scores: `results/compare/eval_10k.txt`.
