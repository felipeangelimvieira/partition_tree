import numpy as np
import pytest

from partition_tree.sklearn import PartitionForestRegressor, PartitionTreeRegressor


@pytest.mark.parametrize("estimator, params", [
    (PartitionTreeRegressor, {}),
    (PartitionForestRegressor, {"n_estimators": 3}),
])
def test_seeded_regression_predictions_repeat_across_fits(estimator, params):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(200, 10))
    y = rng.normal(size=len(X))

    def predict():
        model = estimator(max_leaves=20, max_depth=6, random_state=42, **params)
        return model.fit(X, y).predict(X)

    np.testing.assert_array_equal(predict(), predict())
