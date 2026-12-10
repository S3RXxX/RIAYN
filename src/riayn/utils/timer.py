import time
from contextlib import contextmanager


@contextmanager
def timed(store: dict, key: str):
    """``with timed(times, "quantize"): ...`` stores elapsed seconds in ``times["quantize"]``."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        store[key] = store.get(key, 0.0) + time.perf_counter() - t0
