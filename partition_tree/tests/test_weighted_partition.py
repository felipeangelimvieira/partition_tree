import numpy as np
import pandas as pd
import pytest

from partition_tree import Domain
from partition_tree.sklearn import (
    PartitionForestClassifier, PartitionTreeClassifier,
    PartitionForestRegressor, PartitionTreeRegressor,
)


@pytest.mark.parametrize("estimator", [PartitionTreeClassifier, PartitionForestClassifier])
def test_weighted_category_probability_matches_replicated_rows(estimator):
    x = pd.DataFrame({"x": [0.0, 0.0]})
    y = ["a", "b"]
    params = dict(max_leaves=2, min_gain=0.0, loss="conditional_log_loss")
    if estimator is PartitionForestClassifier:
        params.update(n_estimators=2, row_subsampling_per_tree=1., row_subsampling_per_tree_with_replacement=False, col_subsample_per_node=1.)
    model = estimator(**params).fit(x, y, sample_weights=[1., 3.])
    np.testing.assert_allclose(model.predict_proba(x), [[0.25, 0.75]] * 2)


def test_stump_class_frequencies_respect_sample_weights():
    x = pd.DataFrame({"x": [0., 0., 0.]})
    model = PartitionTreeClassifier(max_leaves=1).fit(
        x, ["a", "b", "c"], sample_weights=[0., 2., 6.]
    )
    np.testing.assert_allclose(model.predict_proba(x.iloc[:1]), [[0., .25, .75]])


@pytest.mark.parametrize("estimator", [
    PartitionTreeClassifier, PartitionForestClassifier,
    PartitionTreeRegressor, PartitionForestRegressor,
])
@pytest.mark.parametrize("keyword", ["sample_weight", "sample_weights"])
def test_weighted_predictions_match_empirical_response(estimator, keyword):
    X = pd.DataFrame({"x": [0., 0.]})
    params = {"max_leaves": 2, "random_state": 7}
    if "Regressor" in estimator.__name__:
        params["dtype_overrides"] = {"target": Domain.quantized_continuous(2.)}
    if "Forest" in estimator.__name__:
        params.update(n_estimators=2, row_subsampling_per_tree=1.,
                      row_subsampling_per_tree_with_replacement=False)
    model = estimator(**params).fit(X, [0., 2.], **{keyword: [1., 3.]})

    if "Classifier" in estimator.__name__:
        np.testing.assert_allclose(model.predict_proba(X), [[.25, .75]] * 2)
    else:
        np.testing.assert_allclose(model.predict(X), [1.5, 1.5])


@pytest.mark.parametrize("estimator", [
    PartitionTreeClassifier, PartitionForestClassifier,
    PartitionTreeRegressor, PartitionForestRegressor,
])
def test_weight_keywords_require_an_unambiguous_input(estimator):
    with pytest.raises(ValueError, match="sample_weight"):
        estimator().fit(np.zeros((2, 1)), [0., 1.],
                        sample_weight=[1., 2.], sample_weights=[2., 1.])


def test_classifier_supports_adaboost_weight_updates():
    from sklearn.ensemble import AdaBoostClassifier

    X = np.arange(8.).reshape(-1, 1)
    y = np.array([0, 0, 1, 0, 1, 1, 1, 1])
    model = AdaBoostClassifier(
        estimator=PartitionTreeClassifier(
            max_leaves=4, random_state=7, min_samples_xy=0.,
            min_samples_x=0., min_samples_y=0., min_samples_split=0.,
        ),
        n_estimators=3, random_state=7,
    ).fit(X, y)

    assert model.score(X, y) >= .875
    np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1.)


class ArrayLike:
    def __init__(self, values):
        self.values = values

    def __array__(self, dtype=None, copy=None):
        return np.array(self.values, dtype=dtype, copy=True if copy is None else copy)


@pytest.mark.parametrize("estimator", [
    PartitionTreeClassifier, PartitionForestClassifier,
    PartitionTreeRegressor, PartitionForestRegressor,
])
def test_weighted_fit_accepts_array_protocol_inputs(estimator):
    from sklearn.base import clone

    model = estimator(max_leaves=2, random_state=7)
    X, y, weights = [[0.], [0.]], [0., 2.], [1., 3.]
    expected = clone(model).fit(np.asarray(X), np.asarray(y), sample_weight=weights)
    fitted = model.fit(ArrayLike(X), ArrayLike(y), sample_weight=ArrayLike(weights))

    np.testing.assert_allclose(fitted.predict(ArrayLike(X)), expected.predict(np.asarray(X)))


@pytest.mark.parametrize("rule", ["sqrt2", "sqrt4"])
def test_named_split_budget_matches_integer_frequency_weights(rule):
    rng = np.random.RandomState(42)
    X = rng.rand(15, 30)
    y = rng.randint(0, 3, size=15)
    weights = rng.randint(0, 5, size=15)
    params = {"max_depth": 3, "min_samples_split": 10, "random_state": 0,
              "max_x_splits": "sqrt2", "max_y_splits": rule}
    order = np.random.RandomState(0).permutation(len(y))
    weighted = PartitionTreeClassifier(**params).fit(
        X[order], y[order], sample_weight=weights[order]
    )
    repeated = PartitionTreeClassifier(**params).fit(
        X.repeat(weights, axis=0), y.repeat(weights)
    )

    np.testing.assert_allclose(weighted.predict_proba(X), repeated.predict_proba(X))
