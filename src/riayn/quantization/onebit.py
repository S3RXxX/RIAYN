"""Deterministic and stochastic 1-bit quantization.

Every quantizer maps a float vector x in R^d to a bit vector b in {0,1}^d, stored
packed (8 bits per byte, ``np.packbits`` order).

Stochastic schemes
------------------
Each coordinate is quantized on its own and at random, with
``P(b_i = 1) = p(x_i)``, where ``p`` rises from 0 to 1 and ``p(0) = 1/2``. Let
``z = x / (tau * s)``, where ``s`` is a scale (the std of the data coordinates,
global or per dimension) and ``tau`` is the *temperature*:

- ``probit``:   p = Phi(z). This is the same as ``sign(x + N(0, (tau*s)^2))``,
  i.e. Gaussian-dithered sign quantization. Convenient for analysis.
- ``logistic``: p = sigmoid(z).
- ``inverse``:  the flip probability falls off inversely with distance from 0,
  ``P(flip) = 1/2 * min(1, 1/|z|)``. Coordinates inside ``|z| < 1`` are pure
  coin flips.

``tau -> 0`` recovers deterministic sign quantization for every scheme. Larger
``tau`` makes more bits random.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit, ndtr

SCHEMES = ("probit", "logistic", "inverse")


def sign_codes(X: np.ndarray) -> np.ndarray:
    """Deterministic sign quantization: bit = 1 iff x > 0. Returns (n, ceil(d/8)) uint8."""
    return np.packbits(X > 0, axis=1)


def coordinate_scale(X: np.ndarray, scale: str | float = "global") -> np.ndarray | float:
    """The ``s`` in ``z = x / (tau * s)``: ``"global"`` (std of all coords),
    ``"per_dim"`` (std of each dimension, shape (d,)), ``"none"`` (1.0), or a number."""
    if isinstance(scale, (int, float)):
        return float(scale)
    S = np.asarray(X[:: max(1, X.shape[0] // 20_000)], dtype=np.float32)  # row sample, float32
    if scale == "global":
        return float(S.std())
    if scale == "per_dim":
        return S.std(axis=0) + np.float32(1e-12)
    if scale == "none":
        return 1.0
    raise ValueError(f"unknown scale {scale!r}")


def bit_probability(X: np.ndarray, temperature: float, scheme: str = "probit",
                    scale: np.ndarray | float = 1.0) -> np.ndarray:
    """P(bit = 1) for every coordinate of X (same shape as X)."""
    if temperature <= 0:
        return (X > 0).astype(np.float32)
    z = X / (temperature * scale)
    if scheme == "probit":
        return ndtr(z).astype(np.float32)
    if scheme == "logistic":
        return expit(z).astype(np.float32)
    if scheme == "inverse":
        absz = np.abs(z)
        p_flip = 0.5 * np.minimum(1.0, 1.0 / np.maximum(absz, 1e-12))
        return np.where(z > 0, 1.0 - p_flip, p_flip).astype(np.float32)
    raise ValueError(f"unknown scheme {scheme!r}; choose from {SCHEMES}")


def stochastic_codes(X: np.ndarray, repetitions: int, temperature: float = 1.0,
                     scheme: str = "probit", scale: str | float = "global",
                     seed: int = 0, chunk: int = 65536) -> np.ndarray:
    """``repetitions`` independent stochastic sketches of every row of X.

    Returns packed codes of shape (R, n, ceil(d/8)) uint8. Rows are processed in
    chunks, so memory stays at O(chunk * d) floats however large n is. Sketch r
    uses its own random stream, so results do not depend on ``chunk``.
    """
    n, d = X.shape
    s = coordinate_scale(X, scale)
    out = np.empty((repetitions, n, (d + 7) // 8), dtype=np.uint8)
    children = np.random.SeedSequence(seed).spawn(repetitions)
    for r in range(repetitions):
        rng = np.random.default_rng(children[r])
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            p = bit_probability(X[a:b].astype(np.float32), temperature, scheme, s)
            out[r, a:b] = np.packbits(rng.random(p.shape, dtype=np.float32) < p, axis=1)
    return out


def simhash_codes(X: np.ndarray, repetitions: int, bits: int | None = None,
                  seed: int = 0) -> np.ndarray:
    """Baseline: random-hyperplane LSH (SimHash) with the same bit budget.
    Each sketch is ``sign(X @ G_r)`` with G_r a (d, bits) Gaussian matrix
    (default bits = d). Returns (R, n, ceil(bits/8)) uint8."""
    n, d = X.shape
    bits = d if bits is None else bits
    children = np.random.SeedSequence(seed).spawn(repetitions)
    out = np.empty((repetitions, n, (bits + 7) // 8), dtype=np.uint8)
    for r in range(repetitions):
        G = np.random.default_rng(children[r]).standard_normal((d, bits), dtype=np.float32)
        out[r] = np.packbits(X @ G > 0, axis=1)
    return out


def as_words(codes: np.ndarray) -> np.ndarray:
    """Packed codes (n, B) or R sketches (R, n, B) -> (n, W) uint64, with the R
    sketches joined end to end and zero-padded to whole 64-bit words. The total
    Hamming distance over all sketches is then
    ``np.bitwise_count(a ^ b).sum(-1)``. Padding bits are 0 in every code, so
    they never add to the distance."""
    if codes.ndim == 3:
        codes = np.concatenate(list(codes), axis=1)
    n, B = codes.shape
    pad = (-B) % 8
    if pad:
        codes = np.pad(codes, ((0, 0), (0, pad)))
    return np.ascontiguousarray(codes).view(np.uint64)


def unpack_pm1(codes: np.ndarray, d: int, dtype=np.float32) -> np.ndarray:
    """Packed bits -> {-1, +1} array of the last dimension ``d``."""
    bits = np.unpackbits(codes, axis=-1, count=d)
    return (bits.astype(dtype) * 2 - 1)
