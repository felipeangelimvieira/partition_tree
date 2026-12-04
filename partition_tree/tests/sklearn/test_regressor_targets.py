"""Regression outputs retain the target coordinates supplied to fit."""

from itertools import permutations

import numpy as np
import pandas as pd
import pytest

from partition_tree.sklearn import PartitionForestRegressor, PartitionTreeRegressor


@pytest.mark.parametrize("estimator", [PartitionTreeRegressor, PartitionForestRegressor])
@pytest.mark.parametrize("order", list(permutations(["duration", "cost", "risk"])))
def test_predictions_follow_named_target_order(estimator, order):
    X = pd.DataFrame({"x": np.zeros(8)})
    centers = pd.Series({"duration": 10.0, "cost": 100.0, "risk": 1.0})
    y = pd.DataFrame({name: centers[name] + np.tile([-1., 1.], 4) for name in order})
    params = {"max_leaves": 1, "dtype_overrides": None, "random_state": 7}
    if estimator is PartitionForestRegressor:
        params.update(n_estimators=2, row_subsampling_per_tree=1.,
                      row_subsampling_per_tree_with_replacement=False)

    prediction = estimator(**params).fit(X, y).predict(X.iloc[:3])

    np.testing.assert_allclose(prediction, np.tile(centers[list(order)], (3, 1)))


@pytest.mark.parametrize("estimator", [PartitionTreeRegressor, PartitionForestRegressor])
def test_predictions_follow_array_target_order(estimator):
    X = np.zeros((8, 1))
    centers = np.arange(12.) * 10
    y = centers + np.tile([-1., 1.], 4)[:, None]
    params = {"max_leaves": 1, "dtype_overrides": None, "random_state": 7}
    if estimator is PartitionForestRegressor:
        params.update(n_estimators=2, row_subsampling_per_tree=1.,
                      row_subsampling_per_tree_with_replacement=False)

    prediction = estimator(**params).fit(X, y).predict(X[:3])

    np.testing.assert_allclose(prediction, np.tile(centers, (3, 1)), atol=1e-12)


@pytest.mark.parametrize("estimator", [PartitionTreeRegressor, PartitionForestRegressor])
@pytest.mark.parametrize("labels", [[0], [2, 0], ["risk", 0, "cost"]])
def test_predictions_preserve_integer_and_mixed_target_labels(estimator, labels):
    X = np.zeros((8, 1))
    centers = np.arange(1., len(labels) + 1) * 10
    y = pd.DataFrame(centers + np.tile([-1., 1.], 4)[:, None], columns=labels)
    params = {"max_leaves": 1, "dtype_overrides": None, "random_state": 7}
    if estimator is PartitionForestRegressor:
        params.update(n_estimators=2, row_subsampling_per_tree=1.,
                      row_subsampling_per_tree_with_replacement=False)

    prediction = estimator(**params).fit(X, y).predict(X[:3])
    expected = np.tile(centers, (3, 1))
    if len(labels) == 1:
        expected = expected.ravel()
    np.testing.assert_allclose(prediction, expected)
