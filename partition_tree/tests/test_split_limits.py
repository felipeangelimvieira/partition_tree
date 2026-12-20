import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from partitiontree import TARGET_PREFIX, sklearn, skpro


@pytest.mark.parametrize(
    ("estimator_cls", "is_forest", "is_classifier"),
    [
        (sklearn.PartitionTreeClassifier, False, True),
        (sklearn.PartitionForestClassifier, True, True),
        (sklearn.PartitionTreeRegressor, False, False),
        (sklearn.PartitionForestRegressor, True, False),
        (skpro.PartitionTreeRegressor, False, False),
        (skpro.PartitionForestRegressor, True, False),
    ],
)
def test_feature_growth_reaches_leaf_budget(
    estimator_cls, is_forest, is_classifier
):
    x = pd.DataFrame({"x": np.arange(128, dtype=float)})
    y = (
        pd.Series([f"class_{i // 4}" for i in range(len(x))])
        if is_classifier
        else pd.DataFrame({"y": x["x"] ** 3})
    )
    params = dict(
        max_leaves=24, max_y_splits=0, min_volume_fraction=0.0,
        row_subsampling_per_tree=1.0,
        row_subsampling_per_tree_with_replacement=False, random_state=17,
    )
    if is_forest:
        params["n_estimators"] = 3
    est = estimator_cls(**params).fit(x, y)
    history = est.core_._snapshot.backend.get_split_history()
    for splits in history if is_forest else [history]:
        assert len(splits) == 23
        assert all(not record["col_name"].startswith(TARGET_PREFIX) for record in splits)


@pytest.mark.parametrize(
    ("estimator_cls", "is_forest"),
    [
        (sklearn.PartitionTreeRegressor, False),
        (sklearn.PartitionForestRegressor, True),
        (skpro.PartitionTreeRegressor, False),
        (skpro.PartitionForestRegressor, True),
    ],
)
@pytest.mark.parametrize("max_y_splits", [0, 1, 2, pytest.param(None, id="leaf-budget")])
def test_target_split_limit_per_tree(estimator_cls, is_forest, max_y_splits):
    x = pd.DataFrame({"x": np.arange(96, dtype=float)})
    y = pd.DataFrame({"y": np.linspace(0.0, 1.0, len(x)) ** 3})
    params = dict(max_leaves=12, max_x_splits=0, min_volume_fraction=0.0)
    if max_y_splits is not None:
        params["max_y_splits"] = max_y_splits
    if is_forest:
        params.update(n_estimators=3, random_state=17)
    est = clone(estimator_cls(**params)).fit(x, y)
    history = est.core_._snapshot.backend.get_split_history()
    for splits in history if is_forest else [history]:
        assert len(splits) == (11 if max_y_splits is None else max_y_splits)
        assert all(record["col_name"].startswith(TARGET_PREFIX) for record in splits)
