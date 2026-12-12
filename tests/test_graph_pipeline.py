import numpy as np
import pytest

from riayn.eval import recall_at_k
from riayn.graph.bruteforce import knn_bruteforce
from riayn.graph.forest import build_forest, leaf_knn, partition
from riayn.graph.nndescent import nn_descent
from riayn.graph.pool import empty_pool, merge_topk, reverse_sample, with_self
from riayn.quantization import as_words, sign_codes, stochastic_codes


@pytest.fixture
def clustered():
    """Unit vectors with cluster structure (closer to real embeddings than iid noise)."""
    rng = np.random.default_rng(5)
    centers = rng.standard_normal((20, 48)).astype(np.float32)
    X = centers[rng.integers(0, 20, 2000)] + 0.6 * rng.standard_normal((2000, 48)).astype(np.float32)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def test_merge_topk_dedup_self_and_new_count():
    ids = np.array([[1, 2, -1]], np.int32)
    sims = np.array([[0.9, 0.5, -np.inf]], np.float32)
    new_i = np.array([[2, 0, 3, 3]], np.int32)          # dup of old, self, new twice
    new_s = np.array([[0.5, 1.0, 0.7, 0.7]], np.float32)
    oi, os_, n_new = merge_topk(ids, sims, new_i, new_s)
    assert oi.tolist() == [[1, 3, 2]]
    assert np.allclose(os_, [[0.9, 0.7, 0.5]])
    assert n_new == 1


def test_reverse_sample():
    F = np.array([[1, 2], [2, -1], [1, 0]], np.int32)
    R = reverse_sample(F, 5, np.random.default_rng(0))
    assert sorted(R[2][R[2] >= 0].tolist()) == [0, 1]
    assert sorted(R[1][R[1] >= 0].tolist()) == [0, 2]
    assert R[0][R[0] >= 0].tolist() == [2]


@pytest.mark.parametrize("temperature", [0.0, 0.3])
def test_partition_covers_every_point_once(clustered, temperature):
    leaves = partition(clustered, 100, np.random.default_rng(1), temperature=temperature)
    allp = np.concatenate(leaves)
    assert np.array_equal(np.sort(allp), np.arange(len(clustered)))
    assert max(len(l) for l in leaves) <= 100


def test_leaf_knn_is_exact_within_leaf(clustered):
    leaf = np.arange(0, 300, 3)
    rest = np.setdiff1d(np.arange(len(clustered)), leaf)
    ids, sims = leaf_knn(clustered, [leaf, rest], 5)
    g, _ = knn_bruteforce(clustered[leaf], 6)
    assert np.array_equal(ids[leaf], leaf[g[:, 1:]])


def test_forest_then_nndescent_improves(clustered):
    gold, _ = knn_bruteforce(clustered, 10)
    ids, sims = build_forest(clustered, trees=2, leaf_size=64, k_leaf=16, pool=16, seed=0)
    r0 = recall_at_k(with_self(ids, sims, 10)[0], gold, 10)
    log = []
    ids, sims = nn_descent(clustered, ids, sims, iterations=4, sample=8, reverse=8,
                           callback=lambda it, i, s, info: log.append(info))
    r1 = recall_at_k(with_self(ids, sims, 10)[0], gold, 10)
    assert r1 > r0 and r1 > 0.9
    assert np.all(np.diff(sims, axis=1)[np.isfinite(sims[:, 1:])] <= 1e-6)  # pools sorted
    assert not np.any(ids == np.arange(len(ids))[:, None])               # no self in pool


@pytest.mark.parametrize("codes_fn", [lambda X: sign_codes(X), lambda X: stochastic_codes(X, 3, 0.5)])
def test_nndescent_with_prefilter(clustered, codes_fn):
    gold, _ = knn_bruteforce(clustered, 10)
    ids, sims = build_forest(clustered, trees=2, leaf_size=64, k_leaf=16, pool=16, seed=0)
    log = []
    ids, sims = nn_descent(clustered, ids, sims, iterations=4, sample=8, reverse=8,
                           codes=as_words(codes_fn(clustered)), keep=24,
                           callback=lambda it, i, s, info: log.append(info))
    assert recall_at_k(with_self(ids, sims, 10)[0], gold, 10) > 0.85
    assert all(info["exact"] <= 24 for info in log)


def test_as_words_hamming(clustered):
    c = sign_codes(clustered[:2])
    w = as_words(c)
    expected = (np.unpackbits(c[0]) != np.unpackbits(c[1])).sum()
    assert np.bitwise_count(w[0] ^ w[1]).sum() == expected
