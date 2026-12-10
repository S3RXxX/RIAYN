"""Expanding experiment specs with list-valued fields into a grid of settings."""

import itertools


def expand(spec: dict, defaults: dict | None = None):
    """``{"a": [1, 2], "b": 3}`` -> ``{"a": 1, "b": 3}``, ``{"a": 2, "b": 3}``.
    Values from ``defaults`` are used unless the spec overrides them."""
    merged = {**(defaults or {}), **spec}
    keys = list(merged)
    values = [v if isinstance(v, list) else [v] for v in merged.values()]
    for combo in itertools.product(*values):
        yield dict(zip(keys, combo))
