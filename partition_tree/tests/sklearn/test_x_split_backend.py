"""Histogram X splits on the vanilla partition tree estimators."""

import numpy as np
import pytest

from partition_tree.sklearn.partition_tree import (
    PartitionForestClassifier,
    PartitionForestRegressor,
    PartitionTreeClassifier,
    PartitionTreeRegressor,
)

ESTIMATORS = [
    PartitionTreeRegressor,
    PartitionForestRegressor,
    PartitionTreeClassifier,
    PartitionForestClassifier,
]


def _step_data(task, n=128):
    rng = np.random.default_rng(0)
    X = rng.uniform(0.0, 1.0, size=(n, 2))
    step = X[:, 0] < 0.3
    if task == "classification":
        y = step.astype(int)
    else:
        y = np.where(step, 2.0, 4.0) + rng.normal(0.0, 0.01, size=n)
    return X, y


@pytest.mark.parametrize("estimator_cls", ESTIMATORS)
def test_x_split_backend_defaults_to_histogram(estimator_cls):
    estimator = estimator_cls()
    assert estimator.x_split_backend == "histogram"
    assert estimator.x_max_bins == 256


@pytest.mark.parametrize("estimator_cls", ESTIMATORS)
def test_histogram_backend_fits_and_predicts(estimator_cls):
    task = estimator_cls._task
    X, y = _step_data(task)
    estimator = estimator_cls(x_split_backend="histogram", x_max_bins=32)
    estimator.fit(X, y)

    predictions = estimator.predict(X)
    assert len(predictions) == len(y)
    assert np.isfinite(np.asarray(predictions, dtype=float)).all()


@pytest.mark.parametrize("estimator_cls", ESTIMATORS)
def test_x_split_backend_is_a_cloneable_hyperparameter(estimator_cls):
    from sklearn.base import clone

    estimator = estimator_cls(x_split_backend="histogram", x_max_bins=64)
    cloned = clone(estimator)
    assert cloned.x_split_backend == "histogram"
    assert cloned.x_max_bins == 64


def test_unknown_backend_is_rejected():
    X, y = _step_data("regression")
    with pytest.raises(ValueError, match="x_split_backend"):
        PartitionTreeRegressor(x_split_backend="invalid").fit(X, y)


def test_x_max_bins_below_two_is_rejected():
    X, y = _step_data("regression")
    with pytest.raises(ValueError, match="x_max_bins"):
        PartitionTreeRegressor(x_split_backend="histogram", x_max_bins=1).fit(X, y)
