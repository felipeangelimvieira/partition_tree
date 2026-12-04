from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from partition_tree import Domain, sklearn, skpro


@pytest.mark.parametrize(
    "estimator",
    [
        pytest.param(sklearn.PartitionTreeRegressor, id="sklearn-tree"),
        pytest.param(sklearn.PartitionForestRegressor, id="sklearn-forest"),
        pytest.param(sklearn.FlowPartitionTreeRegressor, id="sklearn-flow"),
        pytest.param(skpro.PartitionTreeRegressor, id="skpro-tree"),
        pytest.param(skpro.PartitionForestRegressor, id="skpro-forest"),
        pytest.param(skpro.FlowPartitionTreeRegressor, id="skpro-flow"),
    ],
)
@pytest.mark.parametrize(
    "dtype, dtype_overrides",
    [
        pytest.param(float, None, id="continuous"),
        pytest.param(int, "auto", id="automatic"),
        pytest.param(
            float, {"outcome": Domain.quantized_continuous(0.5)}, id="quantized"
        ),
    ],
)
def test_fit_rejects_constant_numeric_outcome(estimator, dtype, dtype_overrides):
    X = pd.DataFrame({"x": np.arange(16.0)})
    y = pd.DataFrame({"outcome": np.full(len(X), 2, dtype=dtype)})

    with pytest.raises(ValueError, match="outcome.*constant"):
        estimator(max_leaves=1, dtype_overrides=dtype_overrides).fit(X, y)


def test_fit_identifies_constant_multioutput_coordinate():
    X = pd.DataFrame({"x": np.arange(16.0)})
    y = pd.DataFrame({"duration": X["x"], "cost": 2})

    with pytest.raises(ValueError, match="cost.*constant"):
        sklearn.PartitionTreeRegressor(max_leaves=1).fit(X, y)


@pytest.mark.parametrize("value", [2.0, Decimal("0.25")])
def test_fit_rejects_constant_numeric_outcome_stored_as_object(value):
    X = pd.DataFrame({"x": np.arange(8.0)})
    y = pd.DataFrame({"amount": pd.Series([value] * len(X), dtype=object)})

    with pytest.raises(ValueError, match="amount.*constant"):
        sklearn.PartitionTreeRegressor(max_leaves=1).fit(X, y)
