import numpy as np
import pandas as pd
import pytest

from partitiontree import Domain
from partitiontree import skcausal as pt_skcausal
from partitiontree import sklearn as pt_sklearn
from partitiontree import skpro as pt_skpro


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


def test_regression_grid_override_matches_frame():
    from partitiontree import PTFrame
    from partitiontree.utils import _prepare_regression_training_data

    X = PTFrame({"hour": [8., 9., 10., 11.] * 12})
    y = PTFrame({"target_temperature": [19.8, 20.3, 21.2, 22.1] * 12})
    _, targets, _, _ = _prepare_regression_training_data(
        X, y, {"target_temperature": Domain.quantized_continuous(1.)}
    )
    assert targets.schema["target_temperature"].observation == "interval"
    assert targets.schema["target_temperature"].resolution == 1.


@pytest.mark.parametrize("api", [pt_sklearn, pt_skpro])
@pytest.mark.parametrize("model, settings", [
    ("PartitionTreeRegressor", {}),
    ("PartitionForestRegressor", {"n_estimators": 2}),
    ("FlowPartitionTreeRegressor", {
        "n_members": 1, "n_rounds": 2, "validation_fraction": 0.,
        "early_stopping_rounds": None,
    }),
])
def test_frame_and_override_predictions_match(api, model, settings):
    from partitiontree import PTFrame

    X = PTFrame({"hour": [8., 9., 10., 11.] * 12})
    y = PTFrame({"target_temperature": [19.8, 20.3, 21.2, 22.1] * 12})
    query = X.take([0, 1])
    validation = {}
    if model == "FlowPartitionTreeRegressor":
        validation = {"X_val": query, "y_val": PTFrame({"target_temperature": [21., 22.]})}
    regressor = getattr(api, model)
    params = dict(random_state=7, boundaries_expansion_factor=0., **settings)
    declared = {"target_temperature": Domain.quantized_continuous(1.)}
    a = regressor(**params, dtype_overrides=declared).fit(X, y, **validation)
    b = regressor(**params).fit(X, y.quantize("target_temperature", resolution=1.), **validation)
    np.testing.assert_allclose(a.predict(query), b.predict(query))


def test_auto_preserves_declared_domains_and_infers_integer_readings():
    from partitiontree import PTFrame
    from partitiontree.utils import _prepare_regression_training_data

    X = PTFrame({"hour": [8., 9.] * 12})
    y = PTFrame({"dose": [1, 2] * 12, "count": [1, 2] * 12},
                schema={"count": Domain.integer()})
    _, targets, _, _ = _prepare_regression_training_data(X, y, "auto")
    assert targets.schema["dose"].resolution == 1.
    assert targets.schema["count"].domain.kind == "integer"


def test_joint_treatment_grid_matches_declared_frame():
    from partitiontree import PTFrame
    from partitiontree.utils import _prepare_density_training_data

    X = PTFrame({"hour": [8., 9., 10., 11.] * 12})
    t = PTFrame({"dose": [19.8, 20.3, 21.2, 22.1] * 12,
                 "group": ["a", "b"] * 24})
    domains = {"dose": Domain.quantized_continuous(1.)}
    _, treatments, _, _ = _prepare_density_training_data(X, t, domains)
    assert treatments.schema["dose"].resolution == 1.
    assert treatments.schema["group"].domain.kind == "categorical"

    model = pt_skcausal.PartitionTreeDensity(
        estimator=pt_skpro.PartitionTreeRegressor(dtype_overrides=domains, random_state=7)
    ).fit(X, t)
    declared = pt_skcausal.PartitionTreeDensity(
        estimator=pt_skpro.PartitionTreeRegressor(random_state=7)
    ).fit(X, t.quantize("dose", resolution=1.))
    np.testing.assert_allclose(model.predict_density(X, t), declared.predict_density(X, t))
