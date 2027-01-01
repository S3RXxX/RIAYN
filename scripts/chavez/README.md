# Part III experiments (Chávez's indexes against RIAYN)

Needs `data/raw/benchmark-dev-wikipedia-bge-m3-small.h5` and the native core (`RIAYN_CORE` if it is not in `cpp/build`).

| Script | Question | Output in `results/chavez/` |
|---|---|---|
| `common.py` | shared code; run once to cache the exact int8 neighbours (about 3 min) | `data/processed/chavez/` |
| `e1_coverage.py` | where recall is won and lost | `e1_coverage.csv`, `e1_control.csv` |
| `e2_stall.py` | why NN-descent stalls, which points it misses | `e2_*.csv` |
| `e3_knowing_recall.py` | certificate, stopping rules, convergence, per-point confidence | `e3_*.csv` |
| `e3_knowing_recall.py --cost` | time to compute the sample; run it alone | `e3_sample_cost.csv` |
| `e4_partitions.py dev200k\|wiki2m` | forest against k-means cells at equal pairs | `e4_partitions_*.csv` |
| `e5_builders.py SET MODE [settings]` | Dense, RIAYN and the hybrid as Task 1 builders; run it alone | `e5_*.csv` |
| `e6_scale.py [seed]` (42, 43, 44) | accounting, stall and stopping rules at 2M | `e6_*.csv` |
| `plot.py` | report figures | `docs/report/figures/part3_*.png` |

E1 partitions with one thread: with more, the leaves differ between runs of the same seed.

2M set: `python scripts/make_compare_subset.py 2000000 wiki2m 10000`, then rename `gold_sample.h5` to
`gold_sample10k.h5` in `data/processed/compare/wiki2m/`.

Dense is Chávez's own code. It needs about 9 GB of memory at 2M and 9 GB of disk in `~/dense_work`:

```bash
git clone --branch fgraft https://github.com/zevahcle/graft-ann ~/third_party/graft-ann
cd ~/third_party/graft-ann && git checkout e9f27ef && git apply <repo>/scripts/chavez/dense_dump.patch
make -C src fg
```

E5 settings behind the report (`TAG` changes the output name `e5_<TAG>_<set>.csv`):

```bash
python scripts/chavez/e5_builders.py dev200k hybrid 0:0:0:4 0:0:0:16 0:0:0:24 571:2:3:8 571:2:3:16 571:2:3:24 571:2:1:24 571:2:0:24 571:3:3:16 286:2:3:24
TAG=hybrid2 python scripts/chavez/e5_builders.py dev200k hybrid 571:2:3:24 571:2:3:24:4 571:2:3:24:8 571:2:3:32:8
python scripts/chavez/e5_builders.py dev200k dense 571:2:10 400:2:3 286:2:3 286:2:1 143:2:1
python scripts/chavez/e5_builders.py dev200k ending 571:2:10
python scripts/chavez/e5_builders.py wiki2m hybrid 5714:2:3:24 2857:2:3:24 1428:2:3:24 5714:3:3:16
TAG=hybrid2 python scripts/chavez/e5_builders.py wiki2m hybrid 0:0:0:16 5714:2:3:24:8 5714:3:3:16:8 5714:3:3:24:8 2857:2:3:24:6
python scripts/chavez/e5_builders.py wiki2m dense 2857:2:3 1428:2:3
TAG=dense2 python scripts/chavez/e5_builders.py wiki2m dense 2857:3:3 1000:2:3 2857:3:3:53:8
# confirmation: settings fixed, new seeds, a new stopping sample per seed, alternating order
export FIRST_SEED=100
REPEATS=10 TAG=confirm python scripts/chavez/e5_builders.py dev200k hybrid 571:2:3:24:8
REPEATS=10 TAG=confirm python scripts/chavez/e5_builders.py wiki2m hybrid 5714:3:3:24:8
REPEATS=3 TAG=dense_confirm python scripts/chavez/e5_builders.py wiki2m dense 1000:2:3 2857:3:3:53:8
```
