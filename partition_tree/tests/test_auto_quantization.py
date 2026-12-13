import numpy as np
import pandas as pd
import pytest

from partition_tree import Domain
from partition_tree import skcausal as pt_skcausal
from partition_tree import sklearn as pt_sklearn
from partition_tree import skpro as pt_skpro


def test_auto_resolution_keeps_at_least_95_percent_in_populated_bins():
    exactly_passing = [0.0] * 48 + [1.0] * 47 + list(range(2, 7))
    too_many_singletons = [0.0] * 47 + [1.0] * 47 + list(range(2, 8))

    assert Domain.infer_quantized_continuous(exactly_passing).resolution == 1.0
    assert Domain.infer_quantized_continuous(
        too_many_singletons, lattice_resolution=1.0
    ).resolution == 2.0
    assert Domain.infer_quantized_continuous([5.0, 5.0]).kind == "continuous"


@pytest.mark.parametrize(
    "regressor, kwargs",
    [
        (pt_sklearn.PartitionTreeRegressor, {}),
        (pt_sklearn.PartitionForestRegressor, {"n_estimators": 2}),
        (pt_sklearn.FlowPartitionTreeRegressor, {"n_rounds": 2, "n_members": 1}),
        (pt_skpro.FlowPartitionTreeRegressor, {"n_rounds": 2, "n_members": 1}),
    ],
)
def test_regressors_fit_auto_on_a_wide_lattice(regressor, kwargs):
    y = pd.DataFrame({"outcome": np.repeat([0.0, 1.0, 100_000.0], 24)})
    X = pd.DataFrame({"x": np.linspace(0.0, 1.0, len(y))})

    common = {"max_leaves": 4, "random_state": 7, **kwargs}
    auto = regressor(dtype_overrides="auto", **common).fit(X, y)
    explicit = regressor(
        dtype_overrides={"outcome": Domain.quantized_continuous(1.0)},
        **common,
    ).fit(X, y)

    actual = auto.predict(X.iloc[::17])
    assert np.all(np.isfinite(actual))
    np.testing.assert_allclose(actual, explicit.predict(X.iloc[::17]))


@pytest.mark.parametrize(
    "classifier, kwargs",
    [
        (pt_sklearn.PartitionTreeClassifier, {}),
        (pt_sklearn.PartitionForestClassifier, {"n_estimators": 2}),
    ],
)
@pytest.mark.parametrize("overrides", ["auto", {"label": "auto"}])
def test_auto_preserves_integer_class_labels(classifier, kwargs, overrides):
    X = pd.DataFrame({"x": np.linspace(0.0, 1.0, 60)})
    y = pd.DataFrame({"label": np.repeat([7, 12], 30)})
    common = {"max_leaves": 4, "random_state": 7, **kwargs}

    auto = classifier(dtype_overrides=overrides, **common).fit(X, y)
    baseline = classifier(**common).fit(X, y)

    assert auto.classes_.tolist() == [7, 12]
    np.testing.assert_allclose(auto.predict_proba(X), baseline.predict_proba(X))


def test_auto_infers_numeric_treatment_with_categorical_treatment():
    X = pd.DataFrame({"x": np.zeros(24)})
    treatments = pd.DataFrame({
        "dose": np.repeat([0.0, 1.0, 100_000.0], 8),
        "group": pd.Categorical(["low", "high"] * 12),
    })
    auto = pt_skcausal.PartitionTreeDensity(
        estimator=pt_skpro.PartitionTreeRegressor(dtype_overrides="auto", max_leaves=1)
    ).fit(X, treatments)
    explicit = pt_skcausal.PartitionTreeDensity(
        estimator=pt_skpro.PartitionTreeRegressor(
            dtype_overrides={"dose": Domain.quantized_continuous(1.0)}, max_leaves=1
        )
    ).fit(X, treatments)

    np.testing.assert_allclose(
        auto.predict_density(X.iloc[:3], treatments.iloc[:3]),
        explicit.predict_density(X.iloc[:3], treatments.iloc[:3]),
    )
