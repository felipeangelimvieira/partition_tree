"""Histogram X splits on the skpro partition tree wrappers."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("skpro")
from partition_tree.skpro import PartitionForestRegressor, PartitionTreeRegressor

ESTIMATORS = [PartitionTreeRegressor, PartitionForestRegressor]


def _step_data(n=128):
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x0": rng.uniform(0.0, 1.0, size=n)})
    y = pd.Series(
        np.where(X["x0"].to_numpy() < 0.3, 2.0, 4.0) + rng.normal(0.0, 0.01, size=n)
    )
    return X, y


@pytest.mark.parametrize("estimator_cls", ESTIMATORS)
def test_x_split_backend_defaults_to_histogram(estimator_cls):
    estimator = estimator_cls()
    assert estimator.x_split_backend == "histogram"
    assert estimator.x_max_bins == 256


@pytest.mark.parametrize("estimator_cls", ESTIMATORS)
def test_histogram_backend_is_a_reported_hyperparameter(estimator_cls):
    params = estimator_cls(x_split_backend="histogram", x_max_bins=32).get_params()
    assert params["x_split_backend"] == "histogram"
    assert params["x_max_bins"] == 32


@pytest.mark.parametrize("estimator_cls", ESTIMATORS)
def test_histogram_backend_fits_and_predicts(estimator_cls):
    X, y = _step_data()
    estimator = estimator_cls(x_split_backend="histogram", x_max_bins=32)
    estimator.fit(X, y)

    predictions = estimator.predict(X)
    assert len(predictions) == len(y)
    assert np.isfinite(np.asarray(predictions, dtype=float)).all()
