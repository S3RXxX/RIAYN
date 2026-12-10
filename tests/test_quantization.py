import numpy as np
import pytest

from riayn.quantization import (SCHEMES, bit_probability, sign_codes, simhash_codes,
                                stochastic_codes, unpack_pm1)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_probability_shape(scheme):
    x = np.linspace(-3, 3, 601, dtype=np.float32)
    p = bit_probability(x, 1.0, scheme)
    assert np.all(np.diff(p) >= -1e-7), "P(bit=1) must not decrease with x"
    assert p[300] == pytest.approx(0.5)
    assert p[0] < 0.25 and p[-1] > 0.75
    assert np.allclose(p + p[::-1], 1.0, atol=1e-6), "symmetric: P(x) = 1 - P(-x)"


@pytest.mark.parametrize("scheme", SCHEMES)
def test_zero_temperature_is_sign(unit_vectors, scheme):
    codes = stochastic_codes(unit_vectors, 3, temperature=0.0, scheme=scheme)
    for r in range(3):
        assert np.array_equal(codes[r], sign_codes(unit_vectors))


def test_empirical_frequency_matches_probability():
    X = np.tile(np.array([[-1.0, -0.3, 0.0, 0.3, 1.0, 2.0, -2.0, 0.1]], np.float32), (20000, 1))
    codes = stochastic_codes(X, 1, temperature=1.0, scheme="probit", scale=1.0, seed=3)
    freq = np.unpackbits(codes[0], axis=1, count=8).mean(axis=0)
    assert np.allclose(freq, bit_probability(X[0], 1.0, "probit", 1.0), atol=0.015)


def test_reproducible_and_chunk_independent(unit_vectors):
    a = stochastic_codes(unit_vectors, 2, 1.0, seed=7, chunk=64)
    b = stochastic_codes(unit_vectors, 2, 1.0, seed=7, chunk=10_000)
    c = stochastic_codes(unit_vectors, 2, 1.0, seed=8)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert not np.array_equal(a[0], a[1]), "repetitions must be independent"


def test_unpack_roundtrip(unit_vectors):
    pm = unpack_pm1(sign_codes(unit_vectors), unit_vectors.shape[1])
    assert np.array_equal(pm, np.where(unit_vectors > 0, 1.0, -1.0))


def test_simhash_shape(unit_vectors):
    assert simhash_codes(unit_vectors, 3, bits=40).shape == (3, 500, 5)
