"""Families of random bucket keys built from 1-bit quantizations.

A *table* t maps every point to a key of ``bits`` (m <= 64) bits, stored as a
uint64. Points with equal or lexicographically close keys are treated as
colliding in that table (see ``collision.py``). Over many tables, true
neighbours should collide far more often than unrelated points.

Two choices define a family:

``quantizer``
    - ``sign``:        bit = [v > 0]                       (deterministic)
    - ``stochastic``:  bit = 1 with probability p(v)       (see riayn.quantization)

``basis`` (what v is)
    - ``coords``:      m of the original coordinates
    - ``random_proj``: m random Gaussian projections <x, g>   (sign + random_proj = SimHash)

``positions`` (which coordinates/projections each table uses)
    - ``random``: new random choice for every table (classic bit-sampling LSH)
    - ``fixed``:  the *same* choice for every table. All table-to-table diversity
      then comes from the stochastic quantization alone, which tests the
      stochastic idea in its purest form. (``sign`` + ``fixed`` makes all tables
      identical and is useless except as a sanity check.)

Key generation reads X in row chunks and never stores full sketches, so memory
is O(n) per table whatever d is. Randomness is seeded per table, so a table can
be rebuilt on its own. The stochastic bits also depend on ``chunk`` (the noise
stream is drawn chunk by chunk), so keep it fixed when comparing runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from riayn.quantization.onebit import bit_probability

QUANTIZERS = ("sign", "stochastic")
BASES = ("coords", "random_proj")
POSITIONS = ("random", "fixed")


@dataclass
class KeyFamily:
    quantizer: str = "stochastic"
    basis: str = "coords"
    bits: int = 32
    positions: str = "random"
    scheme: str = "probit"
    temperature: float = 0.5
    scale: str = "global"        # global | per_dim  (std used to normalise v)
    seed: int = 0
    _sample: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self):
        if not 1 <= self.bits <= 64:
            raise ValueError("bits must be in [1, 64]")
        for name, allowed in (("quantizer", QUANTIZERS), ("basis", BASES), ("positions", POSITIONS)):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name}={getattr(self, name)!r}; choose from {allowed}")

    # -- setup -----------------------------------------------------------------
    def fit(self, X: np.ndarray, sample: int = 10_000) -> "KeyFamily":
        """Keep a row sample of X to estimate the scale of v in each table."""
        rng = np.random.default_rng([self.seed, 7])
        idx = rng.choice(X.shape[0], size=min(sample, X.shape[0]), replace=False)
        self._sample = np.asarray(X[np.sort(idx)], dtype=np.float32)
        if self.basis == "coords" and self.bits > X.shape[1]:
            raise ValueError(f"bits={self.bits} > d={X.shape[1]} with basis=coords")
        return self

    def _selection(self, t: int, d: int):
        """Coordinates (coords) or projection matrix (random_proj) for table t."""
        rng = np.random.default_rng([self.seed, 0 if self.positions == "fixed" else t + 1])
        if self.basis == "coords":
            return rng.choice(d, size=self.bits, replace=False)
        return rng.standard_normal((d, self.bits), dtype=np.float32)

    def _project(self, Xc: np.ndarray, sel) -> np.ndarray:
        Xc = Xc.astype(np.float32, copy=False)
        return Xc[:, sel] if self.basis == "coords" else Xc @ sel

    def _scale(self, sel) -> np.ndarray | float:
        if self._sample is None:
            raise RuntimeError("call fit(X) first")
        V = self._project(self._sample, sel)
        if self.scale == "per_dim":
            return V.std(axis=0) + np.float32(1e-12)
        if self.scale == "global":
            return float(V.std()) + 1e-12
        raise ValueError(f"unknown scale {self.scale!r}")

    # -- keys ------------------------------------------------------------------
    def keys(self, X: np.ndarray, t: int, chunk: int = 65_536) -> np.ndarray:
        """uint64 key of every row of X in table t (first selected bit = most significant)."""
        n, d = X.shape
        sel = self._selection(t, d)
        s = self._scale(sel) if self.quantizer == "stochastic" else 1.0
        noise = np.random.default_rng([self.seed, 1_000_003, t])
        weights = np.left_shift(np.uint64(1), np.arange(self.bits - 1, -1, -1, dtype=np.uint64))
        out = np.empty(n, dtype=np.uint64)
        for a in range(0, n, chunk):
            V = self._project(X[a:a + chunk], sel)
            if self.quantizer == "sign":
                B = V > 0
            else:
                p = bit_probability(V, self.temperature, self.scheme, s)
                B = noise.random(p.shape, dtype=np.float32) < p
            out[a:a + chunk] = (B.astype(np.uint64) * weights).sum(axis=1, dtype=np.uint64)
        return out

    def describe(self) -> str:
        q = "sign" if self.quantizer == "sign" else f"{self.scheme} τ={self.temperature:g}"
        return f"{q} | {self.basis} | {self.positions} | m={self.bits}"
