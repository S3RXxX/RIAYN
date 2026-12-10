"""Loading SISAP challenge HDF5 files and writing kNN graphs in the same format.

File conventions (checked on the Task 1 dev file ``benchmark-dev-gooaq-small.h5``):

- ``train``          (n, d) float32, unit-norm rows, so the metric is inner product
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


def load_dataset(config: str | Path | dict, n: int | None = None, seed: int = 0) -> Dataset:
    """Load a dataset described by a ``configs/datasets/*.yaml`` file (or its dict).

    If ``n`` is given and smaller than the dataset, a random subsample of ``n``
    points is returned. The stored gold standard is not valid for a subsample
    (true neighbours may have been dropped), so it is recomputed exactly.
    """
    cfg = load_yaml(config) if not isinstance(config, dict) else config
    path = Path(cfg["path"])
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    dtype = np.dtype(cfg.get("dtype", "float32"))  # float16 halves memory for large sets
    with h5py.File(path, "r") as f:
        X = _read_chunked(f[cfg.get("data_key", "train")], dtype)
        gold = gold_sims = None
        if cfg.get("gold_key") and cfg["gold_key"] in f:
            gold = f[cfg["gold_key"]][:].astype(np.int32) - 1
        if cfg.get("gold_dists_key") and cfg["gold_dists_key"] in f:
            gold_sims = f[cfg["gold_dists_key"]][:].astype(np.float32)
        attrs = {key: _py(v) for key, v in f.attrs.items()}

    ds = Dataset(name=cfg["name"], X=X, k=int(cfg["k"]), gold=gold, gold_sims=gold_sims,
                 meta={"path": str(path), "metric": cfg.get("metric", "ip"), **attrs})

    if n is not None and n < ds.n:
        ds = subsample(ds, n, seed)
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
