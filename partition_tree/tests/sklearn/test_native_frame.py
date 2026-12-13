import numpy as np
import pytest

from partition_tree import PTFrame, sklearn


@pytest.mark.parametrize("cls", [sklearn.PartitionTreeRegressor, sklearn.PartitionForestRegressor])
def test_native_fit_and_reference_rows(cls):
    x = PTFrame.from_data({"signal": [0.0, 1.0] * 16, "group": ["a", "b"] * 16})
    y = PTFrame.from_data({"outcome": [1.0, 3.0] * 16})
    options = {"n_estimators": 2} if cls is sklearn.PartitionForestRegressor else {}
    model = cls(max_leaves=3, random_state=17, **options).fit(x, y)
    expected = model.predict(x)
    query = x.take([1, 0, 1]).select(["group"])
    actual = model.predict_marginal(query, over=["signal"], reference=x)
    np.testing.assert_allclose(actual.mean(), expected[[1, 0, 1]])
    np.testing.assert_array_equal(model.predict(x.select(["group", "signal"])), expected)


def test_classifier_accepts_native_targets_and_automatic_feature_resolution():
    x = PTFrame.from_data({"dose": np.tile([0.0, 0.5, 1.0], 16)})
    y = PTFrame.from_data({"response": ["a", "b", "b"] * 16})
    model = sklearn.PartitionTreeClassifier(dtype_overrides={"dose": "auto"}).fit(x, y)
    np.testing.assert_allclose(model.predict_proba(x).sum(axis=1), 1.0)
    assert model.classes_.tolist() == ["a", "b"]


def test_integer_feature_domain_preserves_adjacent_large_labels():
    import pandas as pd
    from partition_tree import Domain

    values = [2**53, 2**53 + 1] * 16
    x = pd.DataFrame({"value": values})
    y = ["a", "b"] * 16
    classifier = sklearn.PartitionTreeClassifier(dtype_overrides={"value": Domain.integer()})
    classifier.fit(x, y)
    np.testing.assert_array_equal(classifier.predict(x), y)
