"""Tests of the native C++ core (skipped if the library is not built)."""

import numpy as np
import pytest

from riayn import native
from riayn.eval import recall_at_k
from riayn.graph.bruteforce import knn_bruteforce
from riayn.graph.pool import with_self

try:
    native.lib()
    HAVE_LIB = True
except FileNotFoundError:
    HAVE_LIB = False

pytestmark = pytest.mark.skipif(not HAVE_LIB, reason="native library not built (see README)")


@pytest.fixture
def clustered():
    rng = np.random.default_rng(5)
    centers = rng.standard_normal((30, 96)).astype(np.float32)
    X = centers[rng.integers(0, 30, 3000)] + 0.7 * rng.standard_normal((3000, 96)).astype(np.float32)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


@pytest.mark.parametrize("m,mb,d", [(1, 1, 1), (5, 7, 9), (37, 50, 300), (130, 129, 384), (300, 17, 1024)])
def test_gemm_matches_numpy(m, mb, d):
    rng = np.random.default_rng(m + d)
    A = rng.standard_normal((m, d)).astype(np.float32)
    B = rng.standard_normal((mb, d)).astype(np.float32)
    C, D = native.gemm_test(A, B)
    assert np.allclose(C, A @ A.T, rtol=1e-4, atol=1e-3)
    assert np.allclose(D, A @ B.T, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("fanout", [[1], [3, 1], [2, 2, 1]])
def test_partition_covers_with_replication(clustered, fanout):
    leaves = native.partition_test(clustered, native.NativeParams(leaf_size=150, fanout=fanout, leader_frac=0.02))
    allp = np.concatenate(leaves)
    assert np.array_equal(np.unique(allp), np.arange(len(clustered)))
    assert max(len(l) for l in leaves) <= 150
    for l in leaves:
        assert len(np.unique(l)) == len(l), "no duplicates inside a leaf"
    assert len(allp) >= len(clustered)


@pytest.mark.parametrize("rule", ["nearest", "inverse", "inverse_bucket"])
@pytest.mark.parametrize("fanout", [[1], [3, 2, 1]])
def test_merge_rules_keep_every_point(clustered, rule, fanout):
    kw = dict(leaf_size=150, min_leaf=32, fanout=fanout, leader_frac=0.02, merge_rule=rule)
    rows, sizes = native.partition_trace(clustered, native.NativeParams(**kw))
    assert sum(r["small_points"] for r in rows) > 0, "the case must exercise merging"
    assert sum(r["leaves"] for r in rows) == len(sizes) and sum(r["leaf_points"] for r in rows) == sizes.sum()
    leaves = native.partition_test(clustered, native.NativeParams(**kw))
    assert np.array_equal(np.unique(np.concatenate(leaves)), np.arange(len(clustered)))
    assert max(len(l) for l in leaves) <= 150
    for l in leaves:
        assert len(np.unique(l)) == len(l), "no duplicates inside a leaf"
    if fanout == [1]:
        assert sum(len(l) for l in leaves) == len(clustered)


def test_merge_rule_default_is_nearest(clustered):
    # one thread: with more, the order of the nodes of a level (and so their seeds) depends on the scheduler
    def part(**kw):
        return native.partition_test(clustered, native.NativeParams(threads=1, leaf_size=150, fanout=[3, 2, 1], **kw))

    def same(a, b):
        return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))

    assert same(part(), part(merge_rule="nearest"))
    assert same(part(merge_rule="inverse"), part(merge_rule="inverse"))
    assert not same(part(), part(merge_rule="inverse"))
    assert not same(part(), part(merge_rule="inverse_bucket"))
    # nothing to merge: the three rules are the same partition
    assert same(part(min_leaf=1), part(min_leaf=1, merge_rule="inverse"))


def test_forest_pool_is_exact_and_sorted(clustered):
    pool = native.new_pool(len(clustered), 16)
    native.forest(clustered, pool, native.NativeParams(leaf_size=200, fanout=[2, 1], leader_frac=0.02), replicas=1)
    ids, sims, flags = pool
    ok = ids >= 0
    assert ok[:, 0].all()
    exact = np.einsum("ij,ij->i", np.repeat(clustered, 16, axis=0)[ok.ravel()], clustered[ids[ok]])
    assert np.allclose(sims[ok], exact, atol=1e-4)
    assert np.all(np.diff(np.where(ok, sims, -np.inf), axis=1)[ok[:, 1:]] <= 1e-6)
    assert not np.any(ids == np.arange(len(ids))[:, None])
    for row in ids:
        v = row[row >= 0]
        assert len(np.unique(v)) == len(v)


def test_leaves_of_given_cells_match_bruteforce(clustered):
    """With c_leaf = cell size, the pool holds the exact neighbours among the points that share a cell."""
    n, K = len(clustered), 8
    rng = np.random.default_rng(1)
    cells = [np.sort(rng.choice(n, 400, replace=False)).astype(np.int32) for _ in range(6)]
    ptr = np.r_[0, np.cumsum([len(c) for c in cells])]
    pool = native.new_pool(n, K)
    rank = native.Sketch(clustered, R=1, tau=0.0)
    native.leaves(clustered, pool, native.NativeParams(c_leaf=400), ptr, np.concatenate(cells), rank)
    S = clustered @ clustered.T
    for i in range(0, n, 37):
        mates = np.unique(np.concatenate([c for c in cells if i in c] or [np.empty(0, int)])).astype(int)
        mates = mates[mates != i]
        best = np.sort(S[i, mates])[::-1][:K]
        got = pool[1][i][pool[0][i] >= 0]
        assert len(got) == len(best) and np.allclose(got, best, atol=1e-5)
    with pytest.raises(ValueError):
        native.leaves(clustered, pool, native.NativeParams(), [0, 1], np.array([n]), rank)


def test_assign_matches_bruteforce(clustered):
    X = np.clip(np.rint(clustered * 400), -127, 127).astype(np.int8)
    cen = X[::60].copy()
    S = X.astype(np.int32) @ cen.astype(np.int32).T
    best = -np.sort(-S, axis=1)[:, :3]
    sk = native.Sketch(X, R=1, tau=0.0)
    A = native.assign(X, sk, cen, 3, shortlist=len(cen))
    assert np.array_equal(np.take_along_axis(S, A, 1), best)
    rows = np.array([5, 2999, 0])
    assert np.array_equal(native.assign(X, sk, cen, 3, len(cen), rows), A[rows])
    gptr, tops = np.array([0, 10, 10, 25, len(cen)]), cen[[0, 1, 12, 30]]      # two levels, one empty group
    assert np.array_equal(native.assign(X, sk, cen, 3, len(cen), groups=(tops, gptr, 4)), A)
    assert native.assign(X, sk, cen, 3, 10, groups=(tops, gptr, 1)).max() < len(cen)
    near = native.assign(X, sk, cen, 1, shortlist=10)[:, 0]
    assert (S[np.arange(len(X)), near] == best[:, 0]).mean() > 0.9


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_pipeline_high_recall(clustered, dtype):
    X = clustered.astype(dtype)
    gold, _ = knn_bruteforce(X.astype(np.float32), 10)
    pool = native.new_pool(len(X), 24)
    p = native.NativeParams(leaf_size=200, fanout=[3, 1], leader_frac=0.02, sample=10, reverse=10)
    native.forest(X, pool, p, replicas=2)
    r0 = recall_at_k(with_self(pool[0], pool[1], 10)[0], gold, 10)
    for it in range(8):
        st = native.nnd_iteration(X, pool, p, it)
        if st["updates"] == 0:
            break
    r1 = recall_at_k(with_self(pool[0], pool[1], 10)[0], gold, 10)
    assert r1 >= r0 and r1 > 0.97


def test_stochastic_assignment_changes_partition(clustered):
    a = native.partition_test(clustered, native.NativeParams(leaf_size=150, fanout=[2, 1], seed=1))
    b = native.partition_test(clustered, native.NativeParams(leaf_size=150, fanout=[2, 1], seed=1,
                                                             assign_temperature=0.05))
    c = native.partition_test(clustered, native.NativeParams(leaf_size=150, fanout=[2, 1], seed=1))
    key = lambda P: sorted(tuple(sorted(l.tolist())) for l in P)
    assert key(a) == key(c), "deterministic for a fixed seed"
    assert key(a) != key(b)


# ----------------------------------------------------------------------------- RIAYN (sketch) side

def _bits(sk):
    """(n, R, d) 0/1 array from a Sketch."""
    w = sk.bits()
    b = np.unpackbits(w.view(np.uint8).reshape(sk.n, sk.R, -1), axis=2, bitorder="little")
    return b[:, :, : sk.d]


def test_sign_sketch_is_sign(clustered):
    sk = native.Sketch(clustered, R=2, tau=0.0)
    b = _bits(sk)
    assert np.array_equal(b[:, 0], (clustered > 0).astype(np.uint8))
    assert np.array_equal(b[:, 0], b[:, 1])


def test_stochastic_bit_frequency_matches_probit():
    from scipy.special import ndtr
    vals = np.array([-1.0, -0.3, 0.0, 0.2, 0.5, 1.5], np.float32)
    X = np.ascontiguousarray(np.tile(vals, (4000, 11))[:, :64])  # 64 dims, values repeat
    sk = native.Sketch(X, R=4, tau=1.0, scale=1.0, seed=3)
    freq = _bits(sk).reshape(-1, 64).mean(axis=0)
    expected = ndtr(X[0])
    assert np.allclose(freq, expected, atol=0.02)


def test_sketch_reproducible_and_independent(clustered):
    a = native.Sketch(clustered, R=3, tau=0.5, seed=9).bits()
    b = native.Sketch(clustered, R=3, tau=0.5, seed=9).bits()
    c = native.Sketch(clustered, R=3, tau=0.5, seed=10).bits()
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert not np.array_equal(a[:, 0], a[:, 1])


def test_hamming_matches_numpy(clustered):
    sk = native.Sketch(clustered, R=3, tau=0.5, seed=1)
    b = _bits(sk).reshape(len(clustered), -1)
    ia, ib = np.arange(0, 40), np.arange(100, 157)
    H = sk.hamming(ia, ib)
    ref = (b[ia][:, None, :] != b[ib][None, :, :]).sum(axis=2)
    assert np.array_equal(H, ref)


def test_dot_f16_f32(clustered):
    for X in (clustered, clustered.astype(np.float16)):
        Xf = X.astype(np.float32)
        for i, j in ((0, 1), (5, 2999), (77, 77)):
            assert abs(native.dot_test(X, i, j) - float(Xf[i] @ Xf[j])) < 1e-4


@pytest.mark.parametrize("fanout", [[1], [2, 1]])
def test_binary_partition_covers(clustered, fanout):
    sk = native.Sketch(clustered, R=2, tau=0.5, seed=2)
    p = native.NativeParams(leaf_size=150, fanout=fanout, leader_frac=0.02)
    l0 = native.partition_test(clustered, p, part=sk, replica=0)
    l1 = native.partition_test(clustered, p, part=sk, replica=1)
    for leaves in (l0, l1):
        allp = np.concatenate(leaves)
        assert np.array_equal(np.unique(allp), np.arange(len(clustered)))
        assert max(len(l) for l in leaves) <= 150
    key = lambda P: sorted(tuple(sorted(l.tolist())) for l in P)
    assert key(l0) != key(l1), "different stochastic sketches give different partitions"


def test_binary_partition_is_local(clustered):
    """Leaves built in Hamming space should group true neighbours far above chance."""
    gold, _ = knn_bruteforce(clustered, 11)
    sk = native.Sketch(clustered, R=1, tau=0.0)
    leaves = native.partition_test(clustered, native.NativeParams(leaf_size=150, fanout=[1]), part=sk)
    where = np.empty(len(clustered), int)
    for li, l in enumerate(leaves):
        where[l] = li
    together = (where[gold[:, 1:]] == where[:, None]).mean()
    assert together > 5 * 150 / len(clustered)


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_riayn_pipeline_high_recall(clustered, dtype):
    X = clustered.astype(dtype)
    gold, _ = knn_bruteforce(X.astype(np.float32), 10)
    part = native.Sketch(X, R=3, tau=0.5, seed=4)
    rank = native.Sketch(X, R=1, tau=0.0)
    pool = native.new_pool(len(X), 24)
    p = native.NativeParams(leaf_size=200, fanout=[1], leader_frac=0.02, c_leaf=32, sample=10, reverse=10,
                            gate_z=3.0)
    st = native.forest(X, pool, p, replicas=3, part=part, rank=rank)
    assert st["exact"] < st["hamming"]
    r0 = recall_at_k(with_self(pool[0], pool[1], 10)[0], gold, 10)
    for it in range(10):
        s = native.nnd_iteration(X, pool, p, it, rank=rank)
        assert s["exact"] <= s["pairs"]
        if s["updates"] == 0:
            break
    r1 = recall_at_k(with_self(pool[0], pool[1], 10)[0], gold, 10)
    assert r1 >= r0 and r1 > 0.95
    ids, sims, _ = pool
    ok = ids >= 0
    exact = np.einsum("ij,ij->i", np.repeat(X.astype(np.float32), 24, axis=0)[ok.ravel()],
                      X.astype(np.float32)[ids[ok]])
    assert np.allclose(sims[ok], exact, atol=1e-3)


# ----------------------------------------------------------------------------- shared thresholds, int8

def test_shared_sketch_is_lsh(clustered):
    X = clustered
    Xd = np.ascontiguousarray(np.vstack([X[:50], X[:50]]))     # rows 50..99 duplicate rows 0..49
    sk = native.Sketch(Xd, R=4, tau=0.5, seed=5, shared=True)
    b = sk.bits()
    assert np.array_equal(b[:50], b[50:]), "identical points must collide in every shared sketch"
    assert not np.array_equal(b[:, 0], b[:, 1]), "sketches differ from each other"
    ind = native.Sketch(Xd, R=4, tau=0.5, seed=5, shared=False).bits()
    assert not np.array_equal(ind[:50], ind[50:]), "independent noise separates duplicates"


def test_shared_sketch_disagreement_matches_theory():
    from scipy.special import ndtr
    rng = np.random.default_rng(0)
    x = rng.standard_normal(64).astype(np.float32)
    y = (x + 0.5 * rng.standard_normal(64)).astype(np.float32)
    X = np.ascontiguousarray(np.vstack([x, y]))
    R = 4000
    sk = native.Sketch(X, R=R, tau=1.0, scale=1.0, seed=1, shared=True)
    H = sk.hamming([0], [1])[0, 0] / R
    expected = np.abs(ndtr(x) - ndtr(y)).sum()
    assert abs(H - expected) < 0.03 * 64 ** 0.5


def test_rotation_preserves_dot(clustered):
    rot = native.Rotation(clustered.shape[1], seed=3)
    Q = rot(clustered)
    assert Q.dtype == np.int8 and Q.shape[1] == rot.L
    Xn = clustered / np.linalg.norm(clustered, axis=1, keepdims=True)
    Qn = rot(np.ascontiguousarray(Xn.astype(np.float32)))
    G = Xn[:200] @ Xn[:200].T
    Gq = Qn[:200].astype(np.float32) @ Qn[:200].astype(np.float32).T * rot.qscale ** 2
    assert np.abs(G - Gq).max() < 0.05          # d = 96 -> L = 128: coarse int8 grid
    assert np.abs(G - Gq).mean() < 0.01


def test_int8_dot_exact():
    Q = np.random.default_rng(0).integers(-127, 128, size=(50, 1027), dtype=np.int8)
    for i, j in ((0, 1), (7, 49), (3, 3)):
        assert native.dot_test(Q, i, j) == float(Q[i].astype(np.int32) @ Q[j].astype(np.int32))


def test_int8_pipeline_matches_float(clustered):
    """The int8 (rotated) pipeline must do as well against its own exact kNN as the float one."""
    def run(D):
        gold, _ = knn_bruteforce(D.astype(np.float32), 10)
        sign = native.Sketch(D, R=1, tau=0.0)
        pool = native.new_pool(len(D), 24)
        p = native.NativeParams(leaf_size=200, fanout=[3, 1], leader_frac=0.02, c_leaf=32, sample=10, reverse=10)
        native.forest(D, pool, p, replicas=1, part=sign, rank=sign)
        for it in range(15):
            if native.nnd_iteration(D, pool, p, it, rank=sign)["updates"] == 0:
                break
        return recall_at_k(pool[0][:, :10], gold, 10, exclude_self=True)
    rf = run(clustered)
    ri = run(native.Rotation(clustered.shape[1], seed=1)(clustered))
    assert rf > 0.85 and abs(ri - rf) < 0.02


# ----------------------------------------------------------------------------- asymmetric fast scan

def test_fastscan_matches_formula(clustered):
    """SIMD sums == sum_k qq_k sign_k (checked inside), and est tracks the dot product."""
    Q = native.Rotation(clustered.shape[1], seed=2)(clustered)
    sk = native.Sketch(Q, R=1, tau=0.0)
    ids = np.arange(0, 3000, 7)                      # 429 candidates: several blocks + tail
    raw, sc, fn = native.fastscan_test(Q, sk, 11, ids)
    q = Q[11].astype(np.float64)
    qq = (Q[11].astype(np.int32) * 7999 + 16384) >> 15      # int8 path: q * 31/127, rounded (mulhrs)
    s = np.where(Q[ids] > 0, 1, -1)
    assert np.array_equal(raw, (s * qq).sum(axis=1).astype(np.int32))
    est = raw * sc * fn
    true = Q[ids].astype(np.float64) @ q
    assert np.corrcoef(est, true)[0, 1] > 0.9


@pytest.mark.parametrize("asym", [dict(asym_part=True), dict(asym_leaf=True), dict(asym_nnd=True),
                                  dict(asym_part=True, asym_leaf=True, asym_nnd=True)])
def test_fastscan_pipeline(clustered, asym):
    Q = native.Rotation(clustered.shape[1], seed=1)(clustered)
    gold, _ = knn_bruteforce(Q.astype(np.float32), 10)
    sign = native.Sketch(Q, R=1, tau=0.0)
    pool = native.new_pool(len(Q), 24)
    p = native.NativeParams(leaf_size=200, fanout=[3, 1], leader_frac=0.02, c_leaf=32, sample=10, reverse=10, **asym)
    native.forest(Q, pool, p, replicas=1, part=sign, rank=sign)
    for it in range(15):
        st = native.nnd_iteration(Q, pool, p, it, rank=sign)
        assert st["exact"] <= st["pairs"]
        if st["updates"] == 0:
            break
    assert recall_at_k(pool[0][:, :10], gold, 10, exclude_self=True) > 0.85
    leaves = native.partition_test(Q, p, part=sign)
    assert np.array_equal(np.unique(np.concatenate(leaves)), np.arange(len(Q)))


# ----------------------------------------------------------------------------- shortlist rescore, replication rules

@pytest.mark.parametrize("kw", [dict(shortlist=8), dict(shortlist=8, sub_words=1),
                                dict(rep_mode="margin", rep_tau=0.1), dict(rep_mode="thompson", rep_tau=0.1),
                                dict(shortlist=8, rep_mode="thompson", rep_tau=0.05, rep_draws=3)])
def test_partition_variants_cover(clustered, kw):
    Q = native.Rotation(clustered.shape[1], seed=1)(clustered)          # 96 -> 128 dims: 2 words
    sign = native.Sketch(Q, R=1, tau=0.0)
    p = native.NativeParams(leaf_size=150, fanout=[3, 1], leader_frac=0.02, **kw)
    leaves = native.partition_test(Q, p, part=sign)
    allp = np.concatenate(leaves)
    assert np.array_equal(np.unique(allp), np.arange(len(Q)))
    assert max(len(l) for l in leaves) <= 150
    if kw.get("rep_mode") in ("margin", "thompson"):
        assert len(allp) < 3 * len(Q), "adaptive replication uses fewer copies than fixed fanout 3"


def test_shortlist_improves_partition_locality(clustered):
    Q = native.Rotation(clustered.shape[1], seed=1)(clustered)
    gold, _ = knn_bruteforce(Q.astype(np.float32), 11)
    sign = native.Sketch(Q, R=1, tau=0.0)
    def together(**kw):
        leaves = native.partition_test(Q, native.NativeParams(leaf_size=150, fanout=[1], leader_frac=0.02, **kw),
                                       part=sign)
        where = np.empty(len(Q), int)
        for li, l in enumerate(leaves):
            where[l] = li
        return (where[gold[:, 1:]] == where[:, None]).mean()
    assert together(shortlist=8) > together()


def test_thompson_replication_is_stochastic(clustered):
    Q = native.Rotation(clustered.shape[1], seed=1)(clustered)
    sign = native.Sketch(Q, R=1, tau=0.0)
    key = lambda P: sorted(tuple(sorted(l.tolist())) for l in P)
    mk = lambda seed: native.partition_test(Q, native.NativeParams(leaf_size=150, fanout=[3, 1], leader_frac=0.02,
                                            rep_mode="thompson", rep_tau=0.2, seed=seed), part=sign)
    assert key(mk(1)) == key(mk(1)) and key(mk(1)) != key(mk(2))


# ----------------------------------------------------------------------------- Monte Carlo stopping

def test_exact_sample_matches_bruteforce(clustered):
    X = clustered.astype(np.float32)
    gold, _ = knn_bruteforce(X, 11)
    s = np.array([0, 5, 77, 300, len(X) - 1])
    ids, sims = native.exact_sample(X, s, 10)
    assert (sims[:, :-1] >= sims[:, 1:]).all()
    assert all(i not in ids[r] for r, i in enumerate(s))
    for r, i in enumerate(s):
        assert len(set(ids[r]) & set(gold[i, 1:])) >= 9


def test_sample_stop_estimates_recall(clustered):
    X = clustered.astype(np.float32)
    gold, _ = knn_bruteforce(X, 11)
    rng = np.random.default_rng(0)
    pool = gold[:, 1:].copy()
    noisy = rng.random(pool.shape) < 0.3                 # replace 30% of the entries: true recall ~0.7
    pool[noisy] = rng.integers(0, len(X), noisy.sum())
    true = np.mean([len(set(pool[i]) & set(gold[i, 1:])) for i in range(len(X))]) / 10
    st = native.SampleStop(X, 10, m=400, z=1.0, seed=1)
    est, se = st.estimate(pool)
    assert abs(est - true) < 4 * se + 0.01
    assert st.ok(pool, true - 0.1)[0] and not st.ok(pool, true + 0.1)[0]


def test_chunked_iteration_equals_full_coverage(clustered):
    """All chunks of one session together give a graph as good as a normal gated iteration."""
    Q = native.Rotation(clustered.shape[1], seed=1)(clustered)
    gold, _ = knn_bruteforce(Q.astype(np.float32), 11)
    sign = native.Sketch(Q, R=1, tau=0.0)
    p = native.NativeParams(leaf_size=150, fanout=[1], leader_frac=0.02, sample=8, gate_z=2.0)
    def run(chunks):
        pool = native.new_pool(len(Q), 12)
        native.forest(Q, pool, p, replicas=1, part=sign, rank=sign)
        for it in range(3):
            if chunks == 1:
                native.nnd_iteration(Q, pool, p, it, rank=sign)
            else:
                with native.NNDChunks(Q, pool, p, it, rank=sign) as s:
                    for c in range(chunks):
                        s.join(c / chunks, (c + 1) / chunks)
        return np.mean([len(set(pool[0][i, :10]) & set(gold[i, 1:])) for i in range(len(Q))]) / 10
    full, chunked = run(1), run(4)
    assert chunked > full - 0.03
    with native.NNDChunks(Q, native.new_pool(len(Q), 12), p, 0, rank=sign) as s:
        assert s.join(0.0, 0.0)["pairs"] == 0


# ----------------------------------------------------------------------------- random vantage-point trees

@pytest.mark.parametrize("overlap", [0.0, 0.1])
def test_vp_partition_covers_and_respects_leaf_size(clustered, overlap):
    Q = native.Rotation(clustered.shape[1], seed=1)(clustered)
    sign = native.Sketch(Q, R=1, tau=0.0)
    leaves = native.partition_test(Q, native.NativeParams(leaf_size=100, vp_part=True, vp_overlap=overlap), part=sign)
    allp = np.concatenate(leaves)
    assert np.array_equal(np.unique(allp), np.arange(len(Q)))
    assert max(len(l) for l in leaves) <= 100
    if overlap == 0.0:
        assert len(allp) == len(Q)
    else:
        assert len(allp) > len(Q)


def test_vp_trees_are_local_and_random(clustered):
    Q = native.Rotation(clustered.shape[1], seed=1)(clustered)
    gold, _ = knn_bruteforce(Q.astype(np.float32), 11)
    sign = native.Sketch(Q, R=1, tau=0.0)
    def together(seed):
        leaves = native.partition_test(Q, native.NativeParams(leaf_size=100, vp_part=True, seed=seed), part=sign)
        where = np.empty(len(Q), int)
        for li, l in enumerate(leaves):
            where[l] = li
        return (where[gold[:, 1:]] == where[:, None]).mean(), where
    (a, wa), (b, wb) = together(1), together(2)
    n_leaves = len(np.unique(wa))
    assert a > 5.0 / n_leaves and b > 5.0 / n_leaves      # far better than random assignment
    assert not np.array_equal(wa, wb)


def test_sample_stop_stratified(clustered):
    X = clustered.astype(np.float32)
    gold, gs = knn_bruteforce(X, 11)
    rng = np.random.default_rng(0)
    pool = gold[:, 1:].copy()
    noisy = rng.random(pool.shape) < 0.3
    pool[noisy] = rng.integers(0, len(X), noisy.sum())
    sims = np.sort(rng.random((len(X), 12)).astype(np.float32), axis=1)[:, ::-1].copy()
    true = np.mean([len(set(pool[i]) & set(gold[i, 1:])) for i in range(len(X))]) / 10
    st = native.SampleStop(X, 10, m=500, seed=3)
    est, se = st.estimate(pool, sims)
    assert abs(est - true) < 4 * se + 0.01 and se > 0


@pytest.mark.parametrize("kw", [dict(hardcore=0.02), dict(chunk_weight=1)])
def test_hardcore_and_weighted_chunks(clustered, kw):
    Q = native.Rotation(clustered.shape[1], seed=1)(clustered)
    gold, _ = knn_bruteforce(Q.astype(np.float32), 11)
    sign = native.Sketch(Q, R=1, tau=0.0)
    p = native.NativeParams(leaf_size=150, fanout=[2, 1], leader_frac=0.02, sample=8, shortlist=6, **kw)
    leaves = native.partition_test(Q, p, part=sign)
    assert np.array_equal(np.unique(np.concatenate(leaves)), np.arange(len(Q)))
    pool = native.new_pool(len(Q), 12)
    native.forest(Q, pool, p, part=sign, rank=sign)
    for it in range(3):
        with native.NNDChunks(Q, pool, p, it, rank=sign) as s:
            pairs = sum(s.join(c / 4, (c + 1) / 4)["pairs"] for c in range(4))
    rec = np.mean([len(set(pool[0][i, :10]) & set(gold[i, 1:])) for i in range(len(Q))]) / 10
    assert rec > 0.8


def test_rotation_vectorized_matches_scalar_reference():
    rng = np.random.default_rng(5)
    X = rng.standard_normal((300, 1024)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    rot = native.Rotation(1024, seed=3)
    Q = rot(X).astype(np.int32)
    # numpy reference: signs + unnormalised FWHT per round, then scale and round
    def fwht(a):
        a = a.copy(); h = 1
        while h < a.shape[1]:
            a = a.reshape(a.shape[0], -1, 2 * h)
            x, y = a[:, :, :h].copy(), a[:, :, h:].copy()
            a[:, :, :h], a[:, :, h:] = x + y, x - y
            a = a.reshape(a.shape[0], -1); h *= 2
        return a
    Y = X.astype(np.float64)
    for t in range(rot.rounds):
        Y = fwht(Y * rot.signs[t])
    R = np.clip(np.rint(Y * 1024 ** (-0.5 * rot.rounds) / rot.qscale), -127, 127)
    assert np.abs(Q - R).max() <= 1 and (Q != R).mean() < 1e-3


def test_fast_sign_sketch_matches_definition():
    rng = np.random.default_rng(6)
    Q = rng.integers(-127, 128, size=(500, 256), dtype=np.int8)
    sk = native.Sketch(Q, R=1, tau=0.0)
    bits = sk.bits().reshape(500, -1).view(np.uint8)
    ref = np.packbits((Q > 0).astype(np.uint8), axis=1, bitorder="little")
    assert np.array_equal(bits, ref)


def test_prefilter_sample_close_to_exact(clustered):
    Q = native.Rotation(clustered.shape[1], seed=1)(clustered)
    sign = native.Sketch(Q, R=1, tau=0.0)
    s = np.arange(0, len(Q), 37)
    a, _ = native.exact_sample(Q, s, 10)
    b, _ = native.exact_sample_prefilter(Q, sign, s, 10, L=300)
    agree = np.mean([len(set(a[i]) & set(b[i])) for i in range(len(s))]) / 10
    assert agree > 0.97


def test_bernoulli_gate_and_margin_override(clustered):
    Q = native.Rotation(clustered.shape[1], seed=1)(clustered)
    gold, _ = knn_bruteforce(Q.astype(np.float32), 11)
    sign = native.Sketch(Q, R=1, tau=0.0)
    p = native.NativeParams(leaf_size=150, fanout=[2, 1], leader_frac=0.02, sample=8, shortlist=6)
    out = {}
    for name, kw in {"z3": dict(gate_z=3.0), "z0": dict(gate_z=0.0), "bern": dict(bernoulli=True, kappa=2.0)}.items():
        pool = native.new_pool(len(Q), 12)
        native.forest(Q, pool, p, part=sign, rank=sign)
        ex = 0
        for it in range(3):
            with native.NNDChunks(Q, pool, p, it, rank=sign) as s:
                ex += sum(s.join(c / 2, (c + 1) / 2, **kw)["exact"] for c in range(2))
        out[name] = (ex, np.mean([len(set(pool[0][i, :10]) & set(gold[i, 1:])) for i in range(len(Q))]) / 10)
    assert out["z3"][0] > out["z0"][0]                  # a wider margin evaluates more pairs
    assert out["bern"][1] > 0.8 and out["z3"][1] > 0.8


def test_thompson_bandit_prefers_better_arm():
    from riayn.bandit import ThompsonBandit
    rng = np.random.default_rng(0)
    b = ThompsonBandit([{"z": 1}, {"z": 2}], discount=0.9, seed=1)
    for _ in range(60):
        a = b.choose()
        b.update(a, rng.normal([1.0, 2.0][a], 0.3), 0.3)
    picks = [a for _, a, _ in b.history[-30:]]
    assert np.mean(picks) > 0.7


def test_early_abandon_on_random_coordinates(clustered):
    Q = native.Rotation(clustered.shape[1], seed=1)(clustered)   # 96 -> 128 rotated coordinates
    gold, _ = knn_bruteforce(Q.astype(np.float32), 11)
    sign = native.Sketch(Q, R=1, tau=0.0)
    p = native.NativeParams(leaf_size=150, fanout=[2, 1], leader_frac=0.02, sample=8, shortlist=6)
    res = {}
    for ea in (0.0, 2.0):
        pool = native.new_pool(len(Q), 12)
        native.forest(Q, pool, p, part=sign, rank=sign)
        part = 0
        for it in range(3):
            with native.NNDChunks(Q, pool, p, it, rank=sign) as s:
                part += sum(s.join(c / 2, (c + 1) / 2, ea_z=ea)["partial"] for c in range(2))
        res[ea] = (part, np.mean([len(set(pool[0][i, :10]) & set(gold[i, 1:])) for i in range(len(Q))]) / 10)
    assert res[0.0][0] == 0 and res[2.0][0] > 0
    assert res[2.0][1] > res[0.0][1] - 0.02


@pytest.mark.parametrize("kw", [dict(route_top=4, route_probe=2), dict(leader_dist="density", leader_alpha=1.0),
                                dict(leader_dist="dpow", leader_alpha=2.0), dict(leader_dist="balanced", leader_alpha=2.0),
                                dict(rev_beta=1.0), dict(leaf_words=1),
                                dict(leaf_rho=0.5), dict(leaf_rho=0.25)])
def test_leader_distributions_routing_and_reverse_bias(clustered, kw):
    Q = native.Rotation(clustered.shape[1], seed=1)(clustered)
    gold, _ = knn_bruteforce(Q.astype(np.float32), 11)
    sign = native.Sketch(Q, R=1, tau=0.0)
    p = native.NativeParams(leaf_size=150, fanout=[2, 1], leader_frac=0.05, sample=8, shortlist=6, **kw)
    pool = native.new_pool(len(Q), 12)
    native.forest(Q, pool, p, part=sign, rank=sign)
    for it in range(3):
        native.nnd_iteration(Q, pool, p, it, rank=sign)
    assert np.mean([len(set(pool[0][i, :10]) & set(gold[i, 1:])) for i in range(len(Q))]) / 10 > 0.8
