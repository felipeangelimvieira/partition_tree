import pandas as pd
import pytest

from partition_tree import PTFrame
from partition_tree.skpro import PartitionForestRegressor, PartitionTreeRegressor, FlowPartitionTreeRegressor


@pytest.mark.parametrize("model", [
    PartitionTreeRegressor(max_leaves=2),
    PartitionForestRegressor(n_estimators=2, max_leaves=2),
    FlowPartitionTreeRegressor(n_rounds=2, random_state=5),
])
def test_native_regression_preserves_target_name_and_positional_index(model):
    X = PTFrame.from_data({"a": [1., 2., 3., 4., 5., 6.]})
    y = PTFrame.from_data({"price": [0., 1., 0., 1., 2., 2.]})
    if isinstance(model, FlowPartitionTreeRegressor):
        y = y.with_field("price", logical_dtype="quantized_continuous", resolution=1.0)
    model.fit(X, y)
    result = model.predict(X)
    assert list(result.columns) == ["price"]
    assert result.index.equals(pd.RangeIndex(6))
    assert model.predict_proba(X).shape == (6, 1)
    if isinstance(model, FlowPartitionTreeRegressor):
        assert model.partition_tree_.target_kind == "quantized_continuous"
