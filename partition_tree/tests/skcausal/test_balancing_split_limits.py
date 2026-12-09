import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from partition_tree.skcausal import (
    BalancingPartitionForestDensity,
    BalancingPartitionTreeDensity,
)


@pytest.fixture(params=[None, 12], ids=["exact", "histogram"])
def bins(request):
    return request.param


@pytest.fixture(params=[
    BalancingPartitionTreeDensity(),
    BalancingPartitionForestDensity(n_estimators=2),
], ids=["tree", "forest"])
def estimator(request, bins):
    return clone(request.param).set_params(
        max_leaves=5, max_x_splits=None, max_y_splits=None, min_samples_x=0, row_subsampling_per_tree_with_replacement=False, random_state=17,
        x_max_bins=bins, y_max_bins=bins,
    )


def histories(model):
    splits = model.estimator_.get_split_history()
    return splits if isinstance(model, BalancingPartitionForestDensity) else [splits]


@pytest.mark.parametrize("side, target", [
    ("XSplit", [1, 0, 8, 2, 10, 9, 7, 6, 4, 3, 5, 11]),
    ("YSplit", [4, 6, 10, 0, 1, 3, 8, 7, 2, 5, 9, 11]),
])
def test_side_limit_keeps_the_other_gain_on_a_queued_leaf(estimator, side, target):
    x = pd.DataFrame({"x": np.arange(len(target), dtype=float)})
    y = pd.DataFrame({"t": np.array(target, dtype=float)})
    estimator.set_params(max_exploration_rounds=1)
    unrestricted = histories(clone(estimator).fit(x, y))
    limits = {"max_x_splits": 2} if side == "XSplit" else {"max_y_splits": 2}
    limited = histories(estimator.set_params(**limits).fit(x, y))
    for before, after in zip(unrestricted, limited, strict=True):
        assert before[:3] == after[:3]
        assert sum(record["split_kind"] == side for record in after[:3]) == 2
        assert before[3]["split_kind"] == side
        assert after[3]["split_kind"] != side
        assert after[3]["gain"] > 0
        assert after[3]["parent_index"] == before[3]["parent_index"]


@pytest.mark.parametrize("x_limit, y_limit", [(0, 2), (2, 0), (0, 0)])
def test_exploration_obeys_each_side_limit(estimator, x_limit, y_limit):
    x = pd.DataFrame({"x": np.arange(12, dtype=float)})
    y = pd.DataFrame({"t": np.arange(12, dtype=float)})
    estimator.set_params(max_exploration_rounds=4, max_x_splits=x_limit, max_y_splits=y_limit)
    for splits in histories(estimator.fit(x, y)):
        assert [s["split_kind"] for s in splits] == ["XSplit"] * x_limit + ["YSplit"] * y_limit
        assert all(s["gain"] == 0 for s in splits)
