"""Loading SISAP challenge HDF5 files and writing kNN graphs in the same format.

File conventions (checked on the Task 1 dev file ``benchmark-dev-gooaq-small.h5``):

- ``train``          (n, d) float32, unit-norm rows; the metric is the dot product
- ``allknn/knns``    (n, 32) int32, **1-based** ids, the point itself at column 0
- ``allknn/dists``   (n, 32) float32, similarities in descending order

In this package, ids are always **0-based**. Conversion happens only here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np

from riayn.utils.config import PROJECT_ROOT, load_yaml


@dataclass
class Dataset:
    name: str
    X: np.ndarray                       # (n, d) float32
    k: int
    gold: np.ndarray | None = None      # (n, k_store) int32, 0-based
    gold_sims: np.ndarray | None = None  # (n, k_store) float32
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.X.shape[0]

    @property
    def d(self) -> int:
        return self.X.shape[1]


def load_dataset(config: str | Path | dict, n: int | None = None, seed: int = 0,
                 representation: str = "float", rotation_seed: int = 0, gold_cols: int | None = None,
                 block_rows: int = 65536, gold_dists: bool = True) -> Dataset:
    """Load a dataset described by a ``configs/datasets/*.yaml`` file (or its dict).

    If ``n`` is given and smaller than the dataset, a random subsample of ``n``
    points is returned. The stored gold standard is not valid for a subsample
    (true neighbours may have been dropped), so it is recomputed exactly.

    representation="int8": the rows are streamed in blocks of ``block_rows`` through a
    randomized Hadamard rotation and quantized to int8 (``riayn.native.Rotation``), so the
    float16 matrix is never held in memory (6.35M x 1024: 13 GB float16 -> 6.5 GB int8).
    ``meta["qscale"]``: real dot product = int8 dot product * qscale**2.
    gold_cols: read only the first columns of the gold standard (memory at full scale).
    Timings of reading/quantizing are stored in ``meta`` (load time counts in Task 1).
    """
    if representation not in ("float", "int8"):
        raise ValueError(f"unknown representation {representation!r}")
    import time
    t0 = time.perf_counter()
    cfg = load_yaml(config) if not isinstance(config, dict) else config
    path = Path(cfg["path"])
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    metric = cfg.get("metric", "dot")
    if metric not in ("dot", "ip"):  # everything downstream ranks by dot product
        raise ValueError(f"metric {metric!r} not supported; only dot product")
    dtype = np.dtype(cfg.get("dtype", "float32"))  # float16 halves memory for large sets
    quantize_now = representation == "int8" and (n is None)
    rot = None
    with h5py.File(path, "r") as f:
        dset = f[cfg.get("data_key", "train")]
        if quantize_now:
            from riayn.native import Rotation
            rot = Rotation(dset.shape[1], seed=rotation_seed)
            X = np.empty((dset.shape[0], rot.L), np.int8)
            for a in range(0, dset.shape[0], block_rows):
                rot(dset[a:a + block_rows], out=X[a:a + block_rows])
        else:
            X = _read_chunked(dset, dtype)
        t_data = time.perf_counter() - t0
        gold = gold_sims = None
        cols = slice(None) if gold_cols is None else slice(0, gold_cols)
        if cfg.get("gold_key") and cfg["gold_key"] in f:
            g = f[cfg["gold_key"]]
            gold = np.empty((g.shape[0], len(range(*cols.indices(g.shape[1])))), np.int32)
            for a in range(0, g.shape[0], 1 << 20):   # blocks: no int64 / float temporaries at full size
                gold[a:a + (1 << 20)] = g[a:a + (1 << 20), cols]
            gold -= 1
        if gold_dists and cfg.get("gold_dists_key") and cfg["gold_dists_key"] in f:
            gold_sims = f[cfg["gold_dists_key"]][:, cols].astype(np.float32)
            kind = cfg.get("gold_dists_kind", "similarity")
            if kind == "one_minus_dot":       # e.g. Wikipedia: stored as 1 - dot, ascending
                gold_sims = 1.0 - gold_sims
            elif kind != "similarity":
                raise ValueError(f"unknown gold_dists_kind {kind!r}")
        attrs = {key: _py(v) for key, v in f.attrs.items()}

    ds = Dataset(name=cfg["name"], X=X, k=int(cfg["k"]), gold=gold, gold_sims=gold_sims,
                 meta={"path": str(path), "metric": "dot", "representation": representation,
                       "load_seconds": t_data, **attrs})

    if n is not None and n < ds.n:
        ds = subsample(ds, n, seed)
    if representation == "int8" and rot is None:  # subsample (or small set): quantize in memory
        from riayn.native import Rotation
        t1 = time.perf_counter()
        rot = Rotation(ds.d, seed=rotation_seed)
        ds.X = rot(np.ascontiguousarray(ds.X))
        ds.meta["load_seconds"] = ds.meta.get("load_seconds", 0.0) + time.perf_counter() - t1
    if rot is not None:
        ds.meta.update(qscale=rot.qscale, rotation_L=rot.L, rotation_rounds=rot.rounds,
                       clipped_fraction=rot.clipped / ds.X.size)
    return ds


def subsample(ds: Dataset, n: int, seed: int = 0, k_store: int = 32) -> Dataset:
    """Random subsample with an exactly recomputed gold standard."""
    from riayn.graph.bruteforce import knn_bruteforce

    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(ds.n, size=n, replace=False))
    X = np.ascontiguousarray(ds.X[idx], dtype=np.float32)
    k_store = min(k_store, n)
    gold, gold_sims = knn_bruteforce(X, k_store)
    meta = {**ds.meta, "subsample_of": ds.n, "subsample_seed": seed}
    return Dataset(name=f"{ds.name}-sub{n}", X=X, k=ds.k, gold=gold, gold_sims=gold_sims, meta=meta)


def save_knn_graph(path: str | Path, knns: np.ndarray, sims: np.ndarray, **attrs) -> None:
    """Write a kNN graph in the challenge format (1-based ids, ``knns``/``dists``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("knns", data=knns.astype(np.int32) + 1)
        f.create_dataset("dists", data=sims.astype(np.float32))
        for key, v in attrs.items():
            f.attrs[key] = v


def _read_chunked(dset: h5py.Dataset, dtype: np.dtype, rows: int = 100_000) -> np.ndarray:
    """Read an HDF5 matrix into a preallocated array of ``dtype`` in row chunks.
    This avoids a second full-size copy when converting, e.g. float32 -> float16."""
    out = np.empty(dset.shape, dtype=dtype)
    for a in range(0, dset.shape[0], rows):
        out[a:a + rows] = dset[a:a + rows]
    return out


def _py(v):
    return v.item() if isinstance(v, np.generic) else v
