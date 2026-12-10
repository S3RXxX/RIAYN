import numpy as np
import pytest

from riayn.candidates import KeyFamily, build_tables, collision_candidates
from riayn.eval import recall_at_k
from riayn.graph.bruteforce import knn_bruteforce
from riayn.graph.rerank import rerank


def test_sign_keys_match_bits(unit_vectors):
    fam = KeyFamily(quantizer="sign", basis="coords", bits=10, positions="random").fit(unit_vectors)
    keys = fam.keys(unit_vectors, t=3, chunk=77)
    sel = fam._selection(3, unit_vectors.shape[1])
    bits = (unit_vectors[:, sel] > 0).astype(np.uint64)
    expected = (bits * (1 << np.arange(9, -1, -1, dtype=np.uint64))).sum(axis=1)
    assert np.array_equal(keys, expected)


def test_sign_fixed_tables_identical_stochastic_fixed_differ(unit_vectors):
    sign = KeyFamily(quantizer="sign", positions="fixed", bits=16).fit(unit_vectors)
    assert np.array_equal(sign.keys(unit_vectors, 0), sign.keys(unit_vectors, 5))
    sto = KeyFamily(quantizer="stochastic", positions="fixed", bits=16, temperature=1.0).fit(unit_vectors)
    assert not np.array_equal(sto.keys(unit_vectors, 0), sto.keys(unit_vectors, 5))
    assert np.array_equal(sto.keys(unit_vectors, 2), sto.keys(unit_vectors, 2)), "reproducible"


def test_zero_temperature_equals_sign(unit_vectors):
    a = KeyFamily(quantizer="sign", basis="random_proj", bits=20).fit(unit_vectors)
    b = KeyFamily(quantizer="stochastic", basis="random_proj", bits=20, temperature=0.0).fit(unit_vectors)
    assert np.array_equal(a.keys(unit_vectors, 1), b.keys(unit_vectors, 1))


def test_tables_are_sorted_permutations(unit_vectors):
    fam = KeyFamily(quantizer="stochastic", bits=24).fit(unit_vectors)
    tab = build_tables(unit_vectors, fam, T=3, keep_keys=True)
    n = len(unit_vectors)
    for t in range(3):
        assert np.array_equal(np.sort(tab.order[t]), np.arange(n))
        assert np.array_equal(tab.rank[t, tab.order[t]], np.arange(n))
        assert np.all(np.diff(tab.keys[t].astype(np.float64)) >= 0)


def _bruteforce_counts(tab, window, same_bucket):
    """Reference: collision counts by direct loops."""
    n = tab.n
    M = np.zeros((n, n), dtype=np.int32)
    for t in range(tab.T):
        for p in range(n):
            for o in range(-window, window + 1):
                q = p + o
                if o == 0 or not 0 <= q < n:
                    continue
                if same_bucket and tab.keys[t, p] != tab.keys[t, q]:
                    continue
                M[tab.order[t, p], tab.order[t, q]] += 1
    return M


@pytest.mark.parametrize("same_bucket", [False, True])
def test_collision_counts_match_reference(same_bucket):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((120, 16)).astype(np.float32)
    fam = KeyFamily(quantizer="stochastic", bits=6 if same_bucket else 16, temperature=0.5).fit(X)
    tab = build_tables(X, fam, T=5, keep_keys=True)
    M = _bruteforce_counts(tab, 3, same_bucket)
    cand, counts, distinct = collision_candidates(tab, C=200, window=3, same_bucket=same_bucket,
                                                  max_pairs=500)  # small blocks on purpose
    assert np.array_equal(cand[:, 0], np.arange(120))
    assert np.array_equal(distinct, (M > 0).sum(axis=1))
    for i in range(120):
        valid = cand[i, 1:] >= 0
        assert np.array_equal(counts[i, 1:][valid], M[i, cand[i, 1:][valid]])
        assert np.all(np.diff(counts[i, 1:][valid]) <= 0), "most frequent first"
        assert valid.sum() == (M[i] > 0).sum()


def test_candidates_find_neighbours(unit_vectors):
    gold, _ = knn_bruteforce(unit_vectors, 10)
    fam = KeyFamily(quantizer="sign", basis="random_proj", bits=32).fit(unit_vectors)
    tab = build_tables(unit_vectors, fam, T=32)
    cand, _, _ = collision_candidates(tab, C=64, window=4)
    ids, _ = rerank(unit_vectors, cand, 10)
    rand_cand = np.random.default_rng(0).integers(0, 500, size=(500, 64))
    rand_ids, _ = rerank(unit_vectors, rand_cand, 10)
    assert recall_at_k(ids, gold, 10) > 2 * recall_at_k(rand_ids, gold, 10)
