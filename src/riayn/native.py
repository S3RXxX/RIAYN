"""Python bindings (ctypes) for the native C++ core in ``cpp/``.

Build it once:

    cmake -S cpp -B cpp/build
    cmake --build cpp/build --config Release

Two families of stages, freely combinable:

* PiPNN-style baseline: float GEMM everywhere (leader assignment, leaf Gram,
  NN-descent local joins), overlap from ``fanout``.
* RIAYN: stochastic 1-bit sketches (``Sketch``). Partitions are built in Hamming
  space, each replica with its own stochastic sketch, so overlap comes from the
  quantization noise. Leaves are ranked by Hamming distance and only the
  c_leaf closest pairs get an exact product. NN-descent joins are gated by a
  calibrated Hamming -> similarity prediction. Pools are numpy arrays owned by Python. After every
call they are sorted best first, without the point itself, exactly like the
pure-Python pipeline (``riayn.graph``), so the two can be mixed and compared.
"""

from __future__ import annotations

import ctypes as C
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from riayn.utils.config import PROJECT_ROOT

_LIB_NAMES = {"win32": "riayn_core.dll", "darwin": "libriayn_core.dylib"}


class _Params(C.Structure):
    _fields_ = [
        ("threads", C.c_int32), ("seed", C.c_uint64),
        ("leaf_size", C.c_int32), ("min_leaf", C.c_int32), ("leader_frac", C.c_float),
        ("max_leaders", C.c_int32), ("fanout", C.c_int32 * 8), ("n_fanout", C.c_int32),
        ("assign_temperature", C.c_float), ("k_leaf", C.c_int32), ("c_leaf", C.c_int32),
        ("sample", C.c_int32), ("reverse", C.c_int32), ("gate_z", C.c_float),
        ("asym_part", C.c_int32), ("asym_leaf", C.c_int32), ("asym_nnd", C.c_int32),
        ("shortlist", C.c_int32), ("sub_words", C.c_int32), ("rep_mode", C.c_int32), ("rep_tau", C.c_float),
        ("rep_draws", C.c_int32), ("vp_part", C.c_int32), ("vp_overlap", C.c_float),
        ("hardcore", C.c_float), ("chunk_weight", C.c_int32),
        ("leader_dist", C.c_int32), ("leader_alpha", C.c_float), ("route_top", C.c_int32), ("route_probe", C.c_int32),
        ("rev_beta", C.c_float), ("leaf_words", C.c_int32), ("leaf_rho", C.c_float),
        ("merge_rule", C.c_int32),
    ]


class _Stats(C.Structure):
    _fields_ = [
        ("seconds_partition", C.c_double), ("seconds_leaves", C.c_double), ("seconds_nnd", C.c_double),
        ("n_leaves", C.c_int64), ("leaf_points", C.c_int64), ("updates", C.c_int64), ("pairs", C.c_int64),
        ("exact", C.c_int64), ("hamming", C.c_int64),
        ("calib_a", C.c_double), ("calib_b", C.c_double), ("calib_sigma", C.c_double),
        ("partial", C.c_int64),
    ]


@dataclass
class NativeParams:
    """Parameters of the native pipeline (see cpp/src/forest.hpp and nndescent.hpp)."""
    threads: int = 0                 # 0 = all cores
    seed: int = 42
    leaf_size: int = 512
    min_leaf: int = 32
    leader_frac: float = 0.02
    max_leaders: int = 1000
    fanout: list = field(default_factory=lambda: [2, 1])  # per depth, last value repeats
    assign_temperature: float = 0.0
    k_leaf: int = 32
    c_leaf: int = 48                 # exact reranks per leaf row in the Hamming leaf mode
    sample: int = 12
    reverse: int = 12
    gate_z: float = 2.0              # Hamming gate margin (in residual std units)
    asym_part: bool = False          # fast-scan (exact point vs 1-bit leaders) instead of Hamming
    asym_leaf: bool = False          # fast-scan leaf ranking instead of the Hamming Gram
    asym_nnd: bool = False           # fast-scan gate in NN-descent instead of Hamming
    shortlist: int = 0               # > 0 (with a partition sketch): Hamming shortlist + exact rescore of leaders
    sub_words: int = 0               # > 0: shortlist on a random subset of 64-bit words, new per node
    rep_mode: str = "fixed"          # fixed | margin | thompson (replication among the top fanout leaders)
    rep_tau: float = 0.1
    rep_draws: int = 4
    vp_part: bool = False            # random vantage-point tree on the partition sketch (Hamming median splits)
    vp_overlap: float = 0.0          # ranks within +-vp_overlap of the median go to both children
    hardcore: float = 0.0            # > 0: repelling random leaders (reject candidates closer than that pair quantile)
    chunk_weight: int = 0            # chunked NN-descent order: 0 uniform random, 1 weighted by new candidates
    leader_dist: str = "uniform"     # uniform | density (inverse) | dpow (D^alpha seeding) | balanced (size^alpha)
    leader_alpha: float = 1.0
    route_top: int = 0               # > 0: two-stage random routing through that many super-leaders
    route_probe: int = 3             # super-leaders probed per point
    leaf_rho: float = 0.0            # > 0: circulant random tournament leaves (0.5 = every pair once)
    leaf_words: int = 0              # > 0: random-view leaves (each leaf ranks pairs on that many random sketch words)
    merge_rule: str = "nearest"      # buckets < min_leaf: nearest | inverse (per point, ~1/size) | inverse_bucket
    rev_beta: float = 0.0            # > 0: reverse edges kept by weighted reservoir, weight (1 + rank)^-rev_beta

    def _c(self) -> _Params:
        if not 1 <= len(self.fanout) <= 8:
            raise ValueError("fanout needs 1..8 values")
        if self.merge_rule != "nearest" and lib().riayn_version() < 16:
            raise RuntimeError("merge_rule needs a newer native library: rebuild cpp/")
        f = (C.c_int32 * 8)(*([int(x) for x in self.fanout] + [1] * (8 - len(self.fanout))))
        return _Params(self.threads, self.seed, self.leaf_size, self.min_leaf, self.leader_frac,
                       self.max_leaders, f, len(self.fanout), self.assign_temperature, self.k_leaf,
                       self.c_leaf, self.sample, self.reverse, self.gate_z,
                       int(self.asym_part), int(self.asym_leaf), int(self.asym_nnd),
                       self.shortlist, self.sub_words, {"fixed": 0, "margin": 1, "thompson": 2}[self.rep_mode],
                       self.rep_tau, self.rep_draws, int(self.vp_part), self.vp_overlap,
                       self.hardcore, self.chunk_weight,
                       {"uniform": 0, "density": 1, "dpow": 2, "balanced": 3}[self.leader_dist],
                       self.leader_alpha, self.route_top, self.route_probe, self.rev_beta,
                       self.leaf_words, self.leaf_rho,
                       {"nearest": 0, "inverse": 1, "inverse_bucket": 2}[self.merge_rule])


def _lib_path() -> Path:
    name = _LIB_NAMES.get(sys.platform, "libriayn_core.so")
    env = os.environ.get("RIAYN_CORE")
    return Path(env) if env else PROJECT_ROOT / "cpp" / "build" / "lib" / name


_lib = None


def lib():
    """Load the shared library (once)."""
    global _lib
    if _lib is None:
        path = _lib_path()
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: build it with\n"
                                    "  cmake -S cpp -B cpp/build && cmake --build cpp/build --config Release")
        L = C.CDLL(str(path))
        P = C.c_void_p
        L.riayn_version.restype = C.c_int
        L.riayn_sketch_create.argtypes = [P, C.c_int, C.c_int64, C.c_int, C.c_int, C.c_float, C.c_float,
                                          C.c_int, C.c_uint64, C.c_int, C.POINTER(C.c_double)]
        L.riayn_rotate_quantize.argtypes = [P, C.c_int, C.c_int64, C.c_int, C.c_int, P, C.c_int, C.c_float,
                                            C.c_int, P]
        L.riayn_rotate_quantize.restype = C.c_int64
        L.riayn_sketch_create.restype = C.c_void_p
        L.riayn_sketch_free.argtypes = [P]
        L.riayn_sketch_free.restype = None
        L.riayn_sketch_bits.argtypes = [P, P, C.c_int64]
        L.riayn_sketch_bits.restype = C.c_int64
        L.riayn_sketch_scale.argtypes = [P]
        L.riayn_sketch_scale.restype = C.c_float
        L.riayn_forest.argtypes = [P, C.c_int, C.c_int64, C.c_int, C.POINTER(_Params), C.c_int,
                                   P, C.c_int, P, P, P, P, C.c_int, C.POINTER(_Stats)]
        L.riayn_forest.restype = C.c_int
        if L.riayn_version() >= 15:
            L.riayn_leaves.argtypes = [P, C.c_int, C.c_int64, C.c_int, C.POINTER(_Params), P, C.c_int64, P, P,
                                       P, P, P, C.c_int, C.POINTER(_Stats)]
            L.riayn_leaves.restype = C.c_int
            L.riayn_assign.argtypes = [P, C.c_int64, C.c_int, P, P, C.c_int64, P, C.c_int, P, C.c_int, C.c_int,
                                       C.c_int, P, P, P, C.c_int]
            L.riayn_assign.restype = C.c_int
        L.riayn_nnd_iteration.argtypes = [P, C.c_int, C.c_int64, C.c_int, C.POINTER(_Params), C.c_uint64,
                                          P, P, P, P, C.c_int, C.POINTER(_Stats)]
        L.riayn_nnd_iteration.restype = C.c_int
        L.riayn_nnd_begin.argtypes = [C.POINTER(_Params), C.c_uint64, P, C.c_int64, P, P, P, C.c_int]
        L.riayn_nnd_begin.restype = C.c_void_p
        L.riayn_nnd_join.argtypes = [P, P, C.c_int, C.c_int64, C.c_int, C.POINTER(_Params), P, C.c_double,
                                     C.c_double, P, P, P, C.c_int, C.POINTER(_Stats), C.c_double, C.c_int,
                                     C.c_float, C.c_float, C.c_float]
        L.riayn_nnd_join.restype = C.c_int
        L.riayn_nnd_free.argtypes = [P]
        L.riayn_nnd_free.restype = None
        L.riayn_hamming_test.argtypes = [P, P, C.c_int, P, C.c_int, P]
        L.riayn_hamming_test.restype = C.c_int
        L.riayn_dot_test.argtypes = [P, C.c_int, C.c_int64, C.c_int, C.c_int64, C.c_int64]
        L.riayn_dot_test.restype = C.c_float
        L.riayn_exact_sample.argtypes = [P, C.c_int, C.c_int64, C.c_int, P, C.c_int, C.c_int, C.c_int, P, P]
        L.riayn_exact_sample.restype = C.c_int
        L.riayn_exact_sample_pf.argtypes = [P, C.c_int, C.c_int64, C.c_int, P, P, C.c_int, C.c_int, C.c_int, C.c_int,
                                            P, P]
        L.riayn_exact_sample_pf.restype = C.c_int
        L.riayn_fastscan_test.argtypes = [P, C.c_int, C.c_int64, C.c_int, P, C.c_int64, P, C.c_int, P, P, P]
        L.riayn_fastscan_test.restype = C.c_int
        L.riayn_gemm_test.argtypes = [P, C.c_int, P, C.c_int, C.c_int, P, P]
        L.riayn_gemm_test.restype = C.c_int
        L.riayn_partition_test.argtypes = [P, C.c_int, C.c_int64, C.c_int, C.POINTER(_Params), P, C.c_int,
                                           P, P, C.c_int64]
        L.riayn_partition_test.restype = C.c_int64
        if L.riayn_version() >= 16:
            L.riayn_partition_trace.argtypes = [P, C.c_int, C.c_int64, C.c_int, C.POINTER(_Params), P, P, P, C.c_int64]
            L.riayn_partition_trace.restype = C.c_int64
        _lib = L
    return _lib


def _data(X: np.ndarray):
    if X.dtype == np.float32:
        code = 0
    elif X.dtype == np.float16:
        code = 1
    elif X.dtype == np.int8:  # rotated int8 codes; similarities come out in integer units
        code = 2
    else:
        raise TypeError("X must be float32, float16 or int8")
    if not X.flags.c_contiguous:
        raise ValueError("X must be C-contiguous")
    return X.ctypes.data_as(C.c_void_p), code


def _check_pool(ids, sims, flags, n):
    for a, dt in ((ids, np.int32), (sims, np.float32), (flags, np.uint8)):
        if a.dtype != dt or not a.flags.c_contiguous or a.shape[0] != n or a.shape != ids.shape:
            raise ValueError("pool arrays must be C-contiguous (n, K) int32 / float32 / uint8")


def new_pool(n: int, K: int):
    """Empty pool: ids -1, sims -inf, flags 0."""
    return (np.full((n, K), -1, np.int32), np.full((n, K), -np.inf, np.float32), np.zeros((n, K), np.uint8))


def _stats(s: _Stats) -> dict:
    return {name: getattr(s, name) for name, _ in _Stats._fields_}


def forest(X: np.ndarray, pool, params: NativeParams, replicas: int = 1, part: "Sketch | None" = None,
           first_replica: int = 0, rank: "Sketch | None" = None) -> dict:
    """Add ``replicas`` partitions' leaf kNN to ``pool`` (in place). Returns stats.

    part:  None = partition with float GEMM (PiPNN-style); a Sketch = partition in
           Hamming space, replica t using sketch ``first_replica + t`` of it.
    rank:  None = exact leaf Gram (GEMM); a Sketch = Hamming leaf Gram on all its
           sketches + exact rerank of the ``c_leaf`` closest per row.
    """
    ids, sims, flags = pool
    _check_pool(ids, sims, flags, X.shape[0])
    ptr, code = _data(X)
    st = _Stats()
    rc = lib().riayn_forest(ptr, code, X.shape[0], X.shape[1], C.byref(params._c()), replicas,
                            _h(part), first_replica, _h(rank),
                            ids.ctypes.data, sims.ctypes.data, flags.ctypes.data, ids.shape[1], C.byref(st))
    if rc != 0:
        raise RuntimeError(f"riayn_forest failed ({rc})")
    return _stats(st)


def assign(X: np.ndarray, sketch: "Sketch", centres: np.ndarray, m: int, shortlist: int = 10, rows=None,
           threads: int = 0, groups=None) -> np.ndarray:
    """The m nearest int8 ``centres`` (dot product, best first) of the given rows of X (default: all): Hamming
    shortlist on sign sketches, then exact products. ``shortlist >= len(centres)`` makes it exact.
    ``groups = (tops, gptr, probe)`` searches in two levels: ``centres[gptr[g]:gptr[g + 1]]`` is the group of the int8
    centre ``tops[g]``, and only the ``probe`` closest groups are ranked."""
    if X.dtype != np.int8 or centres.dtype != np.int8 or not X.flags.c_contiguous:
        raise TypeError("X and centres must be C-contiguous int8")
    centres = np.ascontiguousarray(centres)
    sc = Sketch(centres, R=1, tau=0.0, threads=threads)
    if rows is not None:
        rows = np.ascontiguousarray(rows, np.int64)
        if len(rows) and (rows.min() < 0 or rows.max() >= len(X)):
            raise ValueError("rows out of range")
    st = gptr = None
    probe = 0
    if groups is not None:
        tops, gptr, probe = groups
        gptr = np.ascontiguousarray(gptr, np.int32)
        if len(gptr) != len(tops) + 1 or gptr[0] != 0 or gptr[-1] != len(centres) or (np.diff(gptr) < 0).any():
            raise ValueError("gptr does not partition the centres")
        st = Sketch(np.ascontiguousarray(tops), R=1, tau=0.0, threads=threads)
    nq = len(X) if rows is None else len(rows)
    out = np.empty((nq, m), np.int32)
    rc = lib().riayn_assign(X.ctypes.data, X.shape[0], X.shape[1], sketch.handle, None if rows is None else
                            rows.ctypes.data, nq, centres.ctypes.data, len(centres), sc.handle, m, shortlist, threads,
                            out.ctypes.data, _h(st), None if gptr is None else gptr.ctypes.data, probe)
    if rc != 0:
        raise RuntimeError(f"riayn_assign failed ({rc})")
    return out


def leaves(X: np.ndarray, pool, params: NativeParams, ptr: np.ndarray, points: np.ndarray, rank: "Sketch") -> dict:
    """Add the leaf kNN of caller-given cells (cell l = points[ptr[l]:ptr[l + 1]]) to ``pool`` (in place):
    Hamming ranking and exact rerank of the ``c_leaf`` closest per row, as ``forest`` does in its own leaves."""
    ids, sims, flags = pool
    _check_pool(ids, sims, flags, X.shape[0])
    ptr, points = np.ascontiguousarray(ptr, np.int64), np.ascontiguousarray(points, np.int32)
    if ptr[0] != 0 or ptr[-1] != len(points) or (np.diff(ptr) < 0).any() or points.min() < 0 \
            or points.max() >= X.shape[0]:
        raise ValueError("ptr/points do not describe cells of rows of X")
    data, code = _data(X)
    st = _Stats()
    rc = lib().riayn_leaves(data, code, X.shape[0], X.shape[1], C.byref(params._c()), ptr.ctypes.data, len(ptr) - 1,
                            points.ctypes.data, _h(rank), ids.ctypes.data, sims.ctypes.data, flags.ctypes.data,
                            ids.shape[1], C.byref(st))
    if rc != 0:
        raise RuntimeError(f"riayn_leaves failed ({rc})")
    return _stats(st)


def nnd_iteration(X: np.ndarray, pool, params: NativeParams, iteration: int,
                  rank: "Sketch | None" = None) -> dict:
    """One NN-descent iteration on ``pool`` (in place). Returns stats.
    rank: None = GEMM local joins; a Sketch = Hamming-gated local joins (``gate_z``)."""
    ids, sims, flags = pool
    _check_pool(ids, sims, flags, X.shape[0])
    ptr, code = _data(X)
    st = _Stats()
    rc = lib().riayn_nnd_iteration(ptr, code, X.shape[0], X.shape[1], C.byref(params._c()), iteration + 1,
                                   _h(rank), ids.ctypes.data, sims.ctypes.data, flags.ctypes.data, ids.shape[1],
                                   C.byref(st))
    if rc != 0:
        raise RuntimeError(f"riayn_nnd_iteration failed ({rc})")
    return _stats(st)


class NNDChunks:
    """One NN-descent iteration processed in random chunks of points (``NNDSession`` in C++).

    ``begin`` fixes the sampled neighbourhoods (and the Hamming gate calibration if ``rank`` is given);
    ``join(lo, hi)`` runs the local joins of the points whose random key lies in [lo, hi) and re-sorts
    the pool. Use as a context manager. Between chunks the pool is a valid graph, so a Monte Carlo
    recall estimate can stop the iteration early.
    """

    def __init__(self, X: np.ndarray, pool, params: NativeParams, iteration: int, rank: "Sketch | None" = None):
        self.X, self.pool, self.rank = X, pool, rank
        self.p = params._c()
        ids, sims, flags = pool
        _check_pool(ids, sims, flags, X.shape[0])
        self.h = lib().riayn_nnd_begin(C.byref(self.p), iteration + 1, _h(rank), X.shape[0], ids.ctypes.data,
                                       sims.ctypes.data, flags.ctypes.data, ids.shape[1])
        if not self.h:
            raise RuntimeError("riayn_nnd_begin failed")

    def join(self, lo: float, hi: float, gate_z: float | None = None, bernoulli: bool = False,
             kappa: float = 1.0, pmin: float = 0.0, ea_z: float = 0.0) -> dict:
        """Local joins of the points with key in [lo, hi).

        gate_z: margin for this call (default: params.gate_z). bernoulli: exact product with probability
        min(1, kappa * P(improve)) (floored at pmin) instead of the deterministic margin.
        """
        ids, sims, flags = self.pool
        ptr, code = _data(self.X)
        st = _Stats()
        rc = lib().riayn_nnd_join(self.h, ptr, code, self.X.shape[0], self.X.shape[1], C.byref(self.p),
                                  _h(self.rank), lo, hi, ids.ctypes.data, sims.ctypes.data, flags.ctypes.data,
                                  ids.shape[1], C.byref(st), float("nan") if gate_z is None else float(gate_z),
                                  int(bernoulli), kappa, pmin, ea_z)
        if rc != 0:
            raise RuntimeError(f"riayn_nnd_join failed ({rc})")
        return _stats(st)

    def close(self):
        if self.h:
            lib().riayn_nnd_free(self.h)
            self.h = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def gemm_test(A: np.ndarray, B: np.ndarray | None = None):
    """(A A^T, A B^T) computed by the native kernel (test hook)."""
    A = np.ascontiguousarray(A, np.float32)
    m, d = A.shape
    Cm = np.empty((m, m), np.float32)
    if B is None:
        rc = lib().riayn_gemm_test(A.ctypes.data, m, None, 0, d, Cm.ctypes.data, None)
        D = None
    else:
        B = np.ascontiguousarray(B, np.float32)
        D = np.empty((m, B.shape[0]), np.float32)
        rc = lib().riayn_gemm_test(A.ctypes.data, m, B.ctypes.data, B.shape[0], d, Cm.ctypes.data, D.ctypes.data)
    if rc != 0:
        raise RuntimeError("riayn_gemm_test failed")
    return Cm, D


def partition_test(X: np.ndarray, params: NativeParams, part: "Sketch | None" = None, replica: int = 0,
                   cap_factor: int = 64) -> list[np.ndarray]:
    """One native partition, as a list of leaves (arrays of point ids)."""
    ptr, code = _data(X)
    cap = X.shape[0] * cap_factor
    leaf = np.empty(cap, np.int32)
    point = np.empty(cap, np.int32)
    c = lib().riayn_partition_test(ptr, code, X.shape[0], X.shape[1], C.byref(params._c()), _h(part), replica,
                                   leaf.ctypes.data, point.ctypes.data, cap)
    if c < 0:
        raise RuntimeError(f"riayn_partition_test failed ({c})")
    leaf, point = leaf[:c], point[:c]
    order = np.argsort(leaf, kind="stable")
    leaf, point = leaf[order], point[order]
    cuts = np.flatnonzero(np.diff(leaf)) + 1
    return np.split(point, cuts)


TRACE_COLUMNS = ("nodes", "node_points", "buckets", "small_buckets", "small_points", "duplicates", "nodes_merging",
                 "no_target", "leaves", "leaf_points")


def partition_trace(X: np.ndarray, params: NativeParams, part: "Sketch | None" = None):
    """Counters of the partition ``forest`` builds (replica 0): (one dict per depth, leaf sizes).

    node_points = copies handed out by the splits of that depth; small_* = buckets below ``min_leaf`` that were
    merged and the copies in them; duplicates = copies dropped by merging; leaves = leaves found at that depth."""
    ptr, code = _data(X)
    trace = np.zeros((66, len(TRACE_COLUMNS)), np.int64)
    sizes = np.empty(max(1024, X.shape[0]), np.int32)
    c = lib().riayn_partition_trace(ptr, code, X.shape[0], X.shape[1], C.byref(params._c()), _h(part),
                                    trace.ctypes.data, sizes.ctypes.data, len(sizes))
    if c < 0:
        raise RuntimeError(f"riayn_partition_trace failed ({c})")
    used = np.flatnonzero(trace.any(axis=1))
    rows = [dict(depth=int(t), **dict(zip(TRACE_COLUMNS, trace[t].tolist()))) for t in used]
    return rows, sizes[:c].copy()


def _h(sk):
    return None if sk is None else sk.handle


class Sketch:
    """R stochastic 1-bit sketches of every row of X, held in native memory.

    Bit k of sketch r is 1 with probability Phi(x_k / (tau * scale)) (Gaussian
    dithering); tau = 0 gives the deterministic sign sketch (then R = 1 is enough).
    shared=False: independent noise per point (noise = per-point error).
    shared=True:  one random threshold per (sketch, coordinate) shared by all points:
                  a locality-sensitive hash, identical points always collide.
    scale <= 0 estimates the global coordinate std. Memory: n * R * ceil(d/64) * 8 bytes.
    """

    def __init__(self, X: np.ndarray, R: int = 1, tau: float = 0.0, scale: float = 0.0, seed: int = 0,
                 threads: int = 0, shared: bool = False):
        ptr, code = _data(X)
        sec = C.c_double()
        self.handle = lib().riayn_sketch_create(ptr, code, X.shape[0], X.shape[1], R, tau, scale, int(shared),
                                                seed, threads, C.byref(sec))
        if not self.handle:
            raise RuntimeError("riayn_sketch_create failed")
        self.n, self.d, self.R, self.tau, self.shared = X.shape[0], X.shape[1], R, tau, shared
        self.W = (X.shape[1] + 63) // 64
        self.seconds = sec.value
        self.scale = lib().riayn_sketch_scale(self.handle)

    def bits(self) -> np.ndarray:
        """Raw sketch words, shape (n, R, W) uint64."""
        out = np.empty(self.n * self.R * self.W, np.uint64)
        c = lib().riayn_sketch_bits(self.handle, out.ctypes.data, out.size)
        if c < 0:
            raise RuntimeError("riayn_sketch_bits failed")
        return out.reshape(self.n, self.R, self.W)

    def hamming(self, a, b) -> np.ndarray:
        """Hamming distance summed over all R sketches, points a x points b."""
        a = np.ascontiguousarray(a, np.int32)
        b = np.ascontiguousarray(b, np.int32)
        H = np.empty((len(a), len(b)), np.int32)
        lib().riayn_hamming_test(self.handle, a.ctypes.data, len(a), b.ctypes.data, len(b), H.ctypes.data)
        return H

    def close(self):
        if getattr(self, "handle", None):
            lib().riayn_sketch_free(self.handle)
            self.handle = None

    def __del__(self):
        self.close()


def exact_sample(X: np.ndarray, sample: np.ndarray, k: int, threads: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Exact top-k neighbours (dot product, self excluded) of the rows ``sample`` against all of X.

    Brute force over the stored representation (exact on int8 codes). Returns (ids, sims), (m, k).
    """
    ptr, code = _data(X)
    sample = np.ascontiguousarray(sample, dtype=np.int64)
    ids = np.empty((len(sample), k), np.int32)
    sims = np.empty((len(sample), k), np.float32)
    rc = lib().riayn_exact_sample(ptr, code, X.shape[0], X.shape[1], sample.ctypes.data, len(sample), k, threads,
                                  ids.ctypes.data, sims.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"riayn_exact_sample failed ({rc})")
    return ids, sims


def exact_sample_prefilter(X: np.ndarray, sketch: "Sketch", sample: np.ndarray, k: int, L: int = 1000,
                           threads: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Like ``exact_sample`` but exact products only within the Hamming radius holding the ~L closest
    points of each sample row (sign sketch). Misses can only lower recall estimates."""
    ptr, code = _data(X)
    sample = np.ascontiguousarray(sample, dtype=np.int64)
    ids = np.empty((len(sample), k), np.int32)
    sims = np.empty((len(sample), k), np.float32)
    rc = lib().riayn_exact_sample_pf(ptr, code, X.shape[0], X.shape[1], sketch.handle, sample.ctypes.data,
                                     len(sample), k, L, threads, ids.ctypes.data, sims.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"riayn_exact_sample_pf failed ({rc})")
    return ids, sims


class SampleStop:
    """Monte Carlo stopping rule: estimate the graph's recall on a random sample of points.

    The exact neighbours of ``m`` random points are computed once (brute force, O(m n d)).
    After each refinement step, ``estimate(pool)`` gives the sample recall and its standard error
    (per-point recalls are i.i.d. over the random sample); ``ok(pool, target)`` is true when the
    one-sided lower confidence bound ``est - z * se`` reaches the target (default z = 1.645,
    post-stratified when the pool similarities are passed). The randomness of the sample
    is what makes the rule valid without the gold standard.
    """

    def __init__(self, X: np.ndarray, k: int, m: int = 300, z: float = 1.645, seed: int = 0, threads: int = 0,
                 strata: int = 10, sketch: "Sketch | None" = None, prefilter: int = 0):
        import time
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        self.sample = np.sort(rng.choice(X.shape[0], size=min(m, X.shape[0]), replace=False))
        if sketch is not None and prefilter > 0:
            self.gold, _ = exact_sample_prefilter(X, sketch, self.sample, k, prefilter, threads)
        else:
            self.gold, _ = exact_sample(X, self.sample, k, threads)
        self.k, self.z, self.strata = k, z, strata
        self._edge_rows = rng.choice(X.shape[0], size=min(100_000, X.shape[0]), replace=False)
        self.seconds = time.perf_counter() - t0

    def per_point(self, pool_ids: np.ndarray) -> np.ndarray:
        P = pool_ids[self.sample, :self.k]
        return np.array([len(np.intersect1d(P[i], self.gold[i])) for i in range(len(self.gold))]) / self.k

    def estimate(self, pool_ids: np.ndarray, pool_sims: np.ndarray | None = None) -> tuple[float, float]:
        """Sample recall and its standard error.

        With ``pool_sims``: post-stratified on the pool's k-th similarity (known for every point at
        run time; strata = quantiles estimated on 100k random rows, equal weights). The Monte Carlo
        study (scripts/stop_rule_study.py) shows it lowers the premature-stop risk at equal cost.
        """
        per = self.per_point(pool_ids)
        m = len(per)
        if pool_sims is None or self.strata <= 1:
            return float(per.mean()), float(per.std(ddof=1) / np.sqrt(m))
        c = pool_sims[:, self.k - 1]
        edges = np.quantile(c[self._edge_rows], np.linspace(0, 1, self.strata + 1)[1:-1])
        h = np.searchsorted(edges, c[self.sample])
        est = var = 0.0
        w = 1.0 / self.strata
        for j in range(self.strata):
            y = per[h == j]
            if len(y) == 0:          # empty stratum: fall back to the plain estimate
                return float(per.mean()), float(per.std(ddof=1) / np.sqrt(m))
            est += w * y.mean()
            var += w * w * (y.var(ddof=1) if len(y) > 1 else per.var(ddof=1)) / len(y)
        return float(est), float(np.sqrt(var))

    def ok(self, pool_ids: np.ndarray, target: float, pool_sims: np.ndarray | None = None) -> tuple[bool, float, float]:
        est, se = self.estimate(pool_ids, pool_sims)
        return est - self.z * se >= target, est, se


def dot_test(X: np.ndarray, i: int, j: int) -> float:
    ptr, code = _data(X)
    return lib().riayn_dot_test(ptr, code, X.shape[0], X.shape[1], i, j)


class Rotation:
    """Randomized Hadamard rotation + int8 quantization (``cpp/src/rotate.hpp``).

    L = next power of two >= d. Rotated coordinates of a unit vector are ~ N(0, 1/L);
    qscale = clip / sqrt(L) / 127 maps +-clip standard deviations to +-127.
    Dot products of the int8 codes times qscale**2 approximate the original ones.
    """

    def __init__(self, d: int, rounds: int = 3, clip: float = 4.0, seed: int = 0):
        self.d, self.rounds, self.clip = d, rounds, clip
        self.L = 1 << (d - 1).bit_length()
        rng = np.random.default_rng(seed)
        self.signs = np.ascontiguousarray(rng.choice(np.array([-1, 1], np.int8), size=(rounds, self.L)))
        self.qscale = float(clip / np.sqrt(self.L) / 127.0)
        self.clipped = 0

    def __call__(self, X: np.ndarray, out: np.ndarray | None = None, threads: int = 0) -> np.ndarray:
        X = np.ascontiguousarray(X)
        if out is None:
            out = np.empty((X.shape[0], self.L), np.int8)
        assert out.shape == (X.shape[0], self.L) and out.dtype == np.int8 and out.flags.c_contiguous
        ptr, code = _data(X)
        c = lib().riayn_rotate_quantize(ptr, code, X.shape[0], X.shape[1], self.L, self.signs.ctypes.data,
                                        self.rounds, self.qscale, threads, out.ctypes.data)
        if c < 0:
            raise RuntimeError(f"riayn_rotate_quantize failed ({c})")
        self.clipped += c
        return out


def fastscan_test(X: np.ndarray, sketch: "Sketch", qi: int, ids) -> tuple[np.ndarray, float, np.ndarray]:
    """Fast-scan raw sums of row qi against the 1-bit codes of ``ids``: (raw, scale, fnorm).
    Estimated dot product = raw * scale * fnorm. Raises if SIMD and scalar paths disagree."""
    ptr, code = _data(X)
    ids = np.ascontiguousarray(ids, np.int32)
    raw = np.empty(len(ids), np.int32)
    fn = np.empty(len(ids), np.float32)
    sc = C.c_float()
    rc = lib().riayn_fastscan_test(ptr, code, X.shape[0], X.shape[1], sketch.handle, qi, ids.ctypes.data, len(ids),
                                   raw.ctypes.data, C.byref(sc), fn.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"riayn_fastscan_test failed ({rc})")
    return raw, sc.value, fn
