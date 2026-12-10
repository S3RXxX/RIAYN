import numpy as np

from riayn.candidates.hamming import hamming_knn
from riayn.eval import recall_at_k, recall_per_point
from riayn.graph.bruteforce import knn_bruteforce
from riayn.graph.rerank import rerank
from riayn.quantization import stochastic_codes, unpack_pm1

from .conftest import DEV_CONFIG, needs_dev_data


def test_bruteforce_self_first(unit_vectors):
    ids, sims = knn_bruteforce(unit_vectors, 10, block=37)
    assert np.array_equal(ids[:, 0], np.arange(len(unit_vectors)))
    assert np.all(np.diff(sims, axis=1) <= 1e-6)
    exact = np.argsort(-(unit_vectors @ unit_vectors.T), axis=1)[:, :10]
    assert recall_at_k(ids, exact, 10) > 0.999


def test_hamming_distances_exact(unit_vectors):
    d = unit_vectors.shape[1]
    codes = stochastic_codes(unit_vectors, 4, 1.0, seed=0)
    ids, dist = hamming_knn(codes, d, 20, block=128)
    bits = np.stack([np.unpackbits(codes[r], axis=1, count=d) for r in range(4)])
    for i in (0, 123, 499):
        full = (bits[:, i:i + 1, :] != bits).sum(axis=(0, 2))
        assert np.array_equal(dist[i], full[ids[i]])
        assert dist[i, -1] <= np.sort(full)[19]
        assert ids[i, 0] == i and dist[i, 0] == 0


def test_rerank_recovers_gold_from_superset(unit_vectors):
    gold, _ = knn_bruteforce(unit_vectors, 10)
    rng = np.random.default_rng(0)
    noise = rng.integers(0, len(unit_vectors), size=(len(unit_vectors), 30))
    cands = np.concatenate([noise, gold, gold[:, :3], -np.ones((len(gold), 2), int)], axis=1)
    cands = rng.permuted(cands, axis=1)
    ids, sims = rerank(unit_vectors, cands, 10)
    assert recall_at_k(ids, gold, 10) == 1.0


def test_recall_rules():
    gold = np.array([[0, 1, 2, 3], [1, 0, 2, 3]])
    assert recall_at_k(gold, gold, 4) == 1.0
    pred = np.array([[0, 1, 1, -1], [1, 9, 8, 7]])  # duplicate and padding count once / never
    assert np.allclose(recall_per_point(pred, gold, 4), [0.5, 0.25])
    # excluding self: row 0 others = [1,2,3] vs pred others [1,1,-1] -> 1/3
    assert np.allclose(recall_per_point(pred, gold, 3, exclude_self=True), [1 / 3, 0.0])


@needs_dev_data
def test_dev_gold_matches_bruteforce():
    """Checks our reading of the file: 1-based ids, self first, inner-product metric."""
    from riayn.data import load_dataset
    ds = load_dataset(DEV_CONFIG)
    assert ds.gold.min() == 0 and ds.gold.max() == ds.n - 1
    ids, sims = knn_bruteforce(ds.X, ds.k)
    assert recall_at_k(ids, ds.gold, ds.k) > 0.999
    assert np.allclose(sims, ds.gold_sims[:, :ds.k], atol=1e-4)


@needs_dev_data
def test_subsample_gold_is_exact():
    from riayn.data import load_dataset
    ds = load_dataset(DEV_CONFIG, n=1000, seed=0)
    assert ds.n == 1000
    ids, _ = knn_bruteforce(ds.X, ds.k)
    assert recall_at_k(ids, ds.gold, ds.k) == 1.0
