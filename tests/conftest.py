import numpy as np
import pytest

from riayn.utils.config import PROJECT_ROOT

DEV_CONFIG = PROJECT_ROOT / "configs" / "datasets" / "gooaq-small-dev.yaml"
DEV_FILE = PROJECT_ROOT / "data" / "raw" / "benchmark-dev-gooaq-small.h5"


@pytest.fixture
def unit_vectors():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((500, 64)).astype(np.float32)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


needs_dev_data = pytest.mark.skipif(not DEV_FILE.exists(), reason="dev dataset not in data/raw/")
