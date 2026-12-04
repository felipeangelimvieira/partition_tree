"""Batch/singleton invariance at the Python -> Polars -> Rust boundary."""

import numpy as np
import pandas as pd
import pytest

from partition_tree.sklearn import (
    FlowPartitionTreeRegressor,
    PartitionForestRegressor,
    PartitionTreeClassifier,
    PartitionTreeRegressor,
)


def _regression_data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, n)
    y = np.where(
        x < 0.5,
        rng.uniform(0.05, 0.25, size=n),
        rng.uniform(0.75, 0.95, size=n),
    )
    return pd.DataFrame({"x": x}), pd.Series(y, name="target")


def _classification_data(n=200):
    x = np.linspace(0.0, 1.0, n)
    y = np.where(x < 0.5, "low", "high")
    return pd.DataFrame({"x": x}), pd.Series(y, name="target")


def _regression_probe():
    return pd.DataFrame({"x": [0.1, 0.5, 0.9]}, index=["low", "mid", "high"])


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(
            lambda: PartitionTreeRegressor(
                max_leaves=8, max_depth=3, random_state=0
            ),
            id="tree",
        ),
        pytest.param(
            lambda: PartitionForestRegressor(
                n_estimators=3,
                max_leaves=8,
                max_depth=3,
                row_subsampling_per_tree=1.0,
                col_subsample_per_node=1.0,
                random_state=0,
            ),
            id="forest",
        ),
        pytest.param(
            lambda: FlowPartitionTreeRegressor(
                n_rounds=4, max_leaves=8, max_depth=3, random_state=0
            ),
            id="flow",
        ),
    ],
)
def test_regressor_predict_matches_batch_for_single_rows(factory):
    X, y = _regression_data()
    model = factory().fit(X, y)
    probe = _regression_probe()

    batch = np.asarray(model.predict(probe), dtype=float).reshape(-1)
    assert np.ptp(batch) > 0.05, f"fixture must be X-sensitive, got {batch!r}"

    for position in range(len(probe)):
        singleton = np.asarray(
            model.predict(probe.iloc[[position]]), dtype=float
        ).reshape(-1)
        np.testing.assert_allclose(
            singleton,
            batch[[position]],
            rtol=0.0,
            atol=1e-12,
        )


def test_tree_apply_x_matches_batch_for_single_rows():
    X, y = _classification_data()
    model = PartitionTreeClassifier(
        max_leaves=8, max_depth=3, random_state=0
    ).fit(X, y)
    probe = _regression_probe()

    # apply_x returns every leaf a row's features can reach, so each entry is a
    # list of leaf indices rather than a scalar.
    batch = model.apply_x(probe)
    assert len(batch) == len(probe)
    distinct = {tuple(sorted(row)) for row in batch}
    assert len(distinct) > 1, "fixture must route to more than one leaf set"

    for position in range(len(probe)):
        singleton = model.apply_x(probe.iloc[[position]])
        assert singleton == [batch[position]]
