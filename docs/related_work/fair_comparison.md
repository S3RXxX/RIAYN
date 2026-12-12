# Fair comparison: RIAYN vs winner (PiPNN) vs 2nd (plain-local-search), 2026-12-12

Same laptop (i7-13700H), WSL2 Docker, 8 CPUs, 9 GB, 8 threads, same input (2M uniform random rows of the
6.35M Task 1 set, float16 HDF5), external wall clock per configuration (load + encode + build + write),
recall@15 on 10,000 random queries with exact float gold. Details and scripts: `scripts/compare/README.md`.
The full 6.35M set does not fit: plain-local-search keeps fp16 + int8 copies (~20 GB) and WSL has 10 GB.

## Fastest configuration with recall >= 0.8 (leaderboard rule)
| method | configuration | wall time (s) | recall |
|---|---|---|---|
| Winner, variant tuned on this subset | `v_521_nf32` (fanout 5,2,1) | **23.5** (22.5 / 24.3 / 23.7 / 23.5) | 0.806 |
| RIAYN, fixed iterations, tuned on this subset | `f421_2p75` | 25.5 (1 run) | 0.808 |
| RIAYN, fixed iterations | `f421_3p0` | 26.2 (26.6 / 26.2 / 25.8 / 26.0) | 0.818 |
| Winner, as submitted (best of its 14) | `01_a_531_nf32` | 27.0 (28.1 / 26.3 / 26.8 / 27.0) | 0.839 |
| **RIAYN, self-stopping (no gold, Monte Carlo rule)** | `s321c8` | 27.3 (28.4 / 27.5 / 26.9 / 26.3) | 0.805-0.810 |
| plain-local-search | `qn8_ln2_k96` | 76.7 | 0.819 |

- With equal tuning effort the winner is ~7% faster than RIAYN (23.5 vs 25.5 s). Its graph stage is
  ~1 s faster and its encode ~0.5 s faster.
- RIAYN's self-stopping run needs no ground truth and no portfolio, and it matches the winner's submitted
  configuration (27.3 vs 27.0 s). That is the deployable result.
- plain-local-search is ~3x slower here: AVX2 only on this CPU (its VPOPCNTDQ path needs AVX-512), and the
  fp16 copy plus the 96-entry Hamming pool cost memory bandwidth.
- Steps that made RIAYN competitive in this session (index build 7.4 -> ~1-3 s): vectorized FWHT + int8 packing,
  1 rotation round (exact int8 kNN recall 0.9918 vs 0.9920 for 3), AVX2 movemask sign sketch (1.5 -> 0.1 s),
  Hamming-prefiltered sample (2.6 -> 1.3-1.8 s, agreement 0.9993), 8 chunks per iteration.
- Measurement note: the first 2,000-query gold set read about 0.011 low (2 se); a 12,000-point check showed it.
  All numbers above use the 10,000-query set.

## Update (later on 2026-12-12, Windows native, 8 threads, same 10k gold)
RIAYN self-stopping s321c8 25.3 s (0.803), s421c8 25.4 s (0.809). Correction: these are the build + query
times the program records, not a load-to-exit wall clock. Measured the same way in the container, s321c8 took
25.1-26.3 s (`results/compare/eval_10k.txt`), so the container adds nothing. The earlier remark that part of the
gap is the container was wrong. New stochastic mechanisms (Bernoulli gate, Thompson bandit, early abandon, Monte Carlo
scheduler): none beat the deterministic gate; see research_log section (d).
