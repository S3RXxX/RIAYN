"""Candidate-pair generation from binary sketches.

Points that collide (share buckets / are close in key order) across many of the
random 1-bit quantizations are likely true neighbours. This module turns
co-occurrence into a candidate neighbour list per point.

- ``hamming``:   brute-force Hamming kNN (small-scale analysis only, O(n^2))
- ``keys``:      random bucket-key families (sign / stochastic, coords / projections)
- ``collision``: sorted tables + collision counting -> top-C candidates (scalable)
"""

from riayn.candidates.collision import SortedTables, build_tables, collision_candidates
from riayn.candidates.keys import KeyFamily

__all__ = ["KeyFamily", "SortedTables", "build_tables", "collision_candidates"]
