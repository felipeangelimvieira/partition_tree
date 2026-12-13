import numpy as np
import polars as pl
import pytest

from pyo3_partition_tree import PyPartitionTree


@pytest.mark.parametrize("columns, correlated, seed", [
    pytest.param(5, False, 42, id="independent"),
    pytest.param(50, False, 123, id="wide"),
    pytest.param(5, True, 42, id="correlated"),
])
def test_seeded_tree_predictions_repeat_across_worker_counts(columns, correlated, seed):
    rng = np.random.default_rng(42)
    signal = rng.normal(size=200)
    features = rng.normal(size=(len(signal), columns))
    if correlated:
        features = signal[:, None] + 0.01 * features
    x = pl.DataFrame(features, schema=[f"x{i}" for i in range(columns)])
    y = pl.DataFrame({"target": signal + rng.normal(scale=0.1, size=len(signal))})

    def predict(workers):
        model = PyPartitionTree(max_leaves=20, max_depth=6, seed=seed, n_jobs=workers)
        model.fit(x, y, None)
        return model.predict(x).to_arrow()["target"].to_numpy()

    expected = predict(1)
    for workers in (1, 4):
        np.testing.assert_array_equal(predict(workers), expected)
