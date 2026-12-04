import numpy as np
import pandas as pd
import pytest

from partition_tree.skcausal import (
    BalancingPartitionForestDensity,
    BalancingPartitionTreeDensity,
)


@pytest.fixture
def treatment_table():
    X = pd.DataFrame({"x": [0.0] * 5 + [1.0] * 5})
    t = pd.DataFrame({"t": pd.Categorical(["a"] * 4 + ["b"] + ["a"] * 2 + ["b"] * 3)})
    return X, t


@pytest.mark.parametrize("cls, kwargs", [
    (BalancingPartitionTreeDensity, {}),
    (BalancingPartitionForestDensity, {"n_estimators": 2}),
])
def test_balancing_returns_conditional_to_marginal_ratio(treatment_table, cls, kwargs):
    X, t = treatment_table
    model = cls(max_leaves=4, max_x_splits=None, max_y_splits=None, row_subsampling_per_tree_with_replacement=False, random_state=17, **kwargs).fit(X, t)
    query = [0, 4, 5, 7]
    ratios = model.predict_density(X.iloc[query], t.iloc[query])
    np.testing.assert_allclose(ratios.ravel(), [4 / 3, 1 / 2, 2 / 3, 3 / 2])
