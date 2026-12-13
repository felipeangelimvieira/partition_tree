import numpy as np
import pandas as pd
import polars as pl
import pytest

from partition_tree import sklearn, skpro


@pytest.mark.parametrize(
    "estimator, options",
    [
        (sklearn.PartitionTreeRegressor, {}),
        (sklearn.PartitionForestRegressor, {"n_estimators": 2}),
        (sklearn.FlowPartitionTreeRegressor, {"n_rounds": 2, "n_members": 1}),
        (skpro.PartitionTreeRegressor, {}),
        (skpro.PartitionForestRegressor, {"n_estimators": 2}),
        (skpro.FlowPartitionTreeRegressor, {"n_rounds": 2, "n_members": 1}),
    ],
)
def test_target_named_features_preserve_regression_predictions(estimator, options):
    X = pd.DataFrame({"targeting_score": np.arange(32.0)})
    y = pd.DataFrame({"price": np.tile([1.0, 2.0, 4.0, 8.0], 8)})
    params = {"max_leaves": 4, "random_state": 7, "n_jobs": 1, **options}
    expected = estimator(**params).fit(X.rename(columns={"targeting_score": "score"}), y)
    actual = estimator(**params).fit(X, y)

    np.testing.assert_allclose(
        actual.predict(X.iloc[:4]),
        expected.predict(X.iloc[:4].rename(columns={"targeting_score": "score"})),
    )


@pytest.mark.parametrize("estimator", [
    sklearn.PartitionTreeClassifier, sklearn.PartitionForestClassifier,
])
def test_target_named_features_preserve_classification_predictions(estimator):
    X = pd.DataFrame({"targeting_score": np.arange(16.0)})
    y = np.tile(["accept", "reject"], 8)
    params = {"max_leaves": 4, "random_state": 7, "n_jobs": 1}
    if estimator is sklearn.PartitionForestClassifier:
        params["n_estimators"] = 2
    expected = estimator(**params).fit(X.rename(columns={"targeting_score": "score"}), y)
    actual = estimator(**params).fit(X, y)

    np.testing.assert_allclose(
        actual.predict_proba(X.iloc[:4]),
        expected.predict_proba(X.iloc[:4].rename(columns={"targeting_score": "score"})),
    )


@pytest.mark.parametrize("label", ["target", "target_price", "targeting_score", 2])
def test_regression_preserves_public_outcome_labels(label):
    X = pd.DataFrame({"x": np.arange(8.0)})
    y = pd.DataFrame({label: np.tile([1.0, 3.0], 4)})
    model = skpro.PartitionTreeRegressor(max_leaves=1, n_jobs=1).fit(X, y)

    prediction = model.predict(X.iloc[:2])

    assert prediction.columns.tolist() == [label]
    np.testing.assert_allclose(prediction, [[2.0], [2.0]])


def test_binding_and_adapter_use_the_same_target_namespace():
    import pyo3_partition_tree as native
    from partition_tree import TARGET_PREFIX

    X = pd.DataFrame({"x": np.arange(8.0)})
    y = pd.DataFrame({"decision": np.tile(["yes", "no"], 4)})
    model = sklearn.PartitionTreeClassifier(max_leaves=1, n_jobs=1).fit(X, y)
    law = model.partition_tree_.predict_proba(pl.from_pandas(X.iloc[:1]))[0]

    assert set(law.category_probabilities()) == {TARGET_PREFIX + "decision"}
    assert native.TARGET_PREFIX == TARGET_PREFIX
