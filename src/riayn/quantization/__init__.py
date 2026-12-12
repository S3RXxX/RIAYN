"""1-bit quantizers.

- deterministic sign quantization (baseline, as seen at the conference);
- stochastic 1-bit quantization: each coordinate x_i is set to 1 with a
  probability that grows with x_i, so coordinates near 0 are nearly random and
  coordinates far from 0 are almost always their sign. Repeating this R times
  yields R independent binary sketches per vector.
"""

from riayn.quantization.onebit import (
    SCHEMES,
    as_words,
    bit_probability,
    coordinate_scale,
    sign_codes,
    simhash_codes,
    stochastic_codes,
    unpack_pm1,
)

__all__ = ["SCHEMES", "as_words", "bit_probability", "coordinate_scale", "sign_codes", "simhash_codes",
           "stochastic_codes", "unpack_pm1"]
