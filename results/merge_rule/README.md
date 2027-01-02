# Small buckets of the leader forest: nearest leader against inverse-size random merge

Rules (`merge_rule` in `NativeParams`; default `nearest`, output unchanged):

- `nearest`: the whole small bucket goes to the bucket of the most similar leader.
- `inverse`: every point of every small bucket goes, independently, to a random bucket with probability ~ 1 / size.
  Targets had at least `min_leaf` points before merging. Definition: Guimerà Roig & Sánchez Gala, SISAP 2026, Section 3.1.
  The paper does not say that sizes are updated between draws, so they are fixed before merging.
- `inverse_bucket`: whole buckets, 1 / current size, updated after each merge. Not the paper's rule; a control.

Files: `*_trace.csv` (merges per depth), `*_leaves.csv` (leaf sizes), `*_runs.csv` (timings and recall), `summary_*.csv`.
`ml32` is the report's setting; `ml64` and `ml128` are secondary checks with a larger `min_leaf`.
`newseeds` repeats the 200k timings with seeds 52-61. `nearest_again` is the baseline run twice (noise).
WSL Ubuntu, GCC, 8 threads. Do not compare these times with the older Windows ones.

    python scripts/merge_rule_study.py trace results/merge_rule/dev200k_ml32 --seeds 42-51
    python scripts/merge_rule_study.py run results/merge_rule/dev200k_ml32 --seeds 42-51
    python scripts/merge_rule_summary.py results/merge_rule
