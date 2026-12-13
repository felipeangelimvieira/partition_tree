import pickle

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from sklearn.base import clone
from pyo3_partition_tree import (
    TARGET_PREFIX,
    Domain,
    PyBalancingPartitionForest,
    PyBalancingPartitionTree,
)
from sklearn.exceptions import NotFittedError

from partition_tree.skcausal import (
    BalancingPartitionForestDensity,
    BalancingPartitionTreeDensity,
)
from partition_tree.utils import (
    _prepare_density_feature_prediction_data,
    _prepare_density_prediction_data,
    _prepare_density_training_data,
)


def asymmetric_numeric_frames():
    return (
        pd.DataFrame({"x": np.arange(12, dtype=float)}),
        pd.DataFrame({"t": (np.arange(12) * 5 % 12).astype(float)}),
    )


def fitted_split_threshold_signature(model, *, forest):
    history = model.estimator_.get_split_history()
    nodes = model.estimator_.get_nodes_info()
    if forest:
        history = history[0]
        nodes = nodes[0]
    return [
        (
            record["split_kind"],
            record["col_name"],
            nodes[record["left_child_index"]]["partitions"][record["col_name"]][
                "high"
            ],
        )
        for record in history
    ]


@pytest.mark.parametrize(
    ("cls", "backend", "extra"),
    [
        (BalancingPartitionTreeDensity, PyBalancingPartitionTree, {}),
        (
            BalancingPartitionForestDensity,
            PyBalancingPartitionForest,
            {"n_estimators": 3},
        ),
    ],
)
@pytest.mark.parametrize(
    "params", [{}, {"min_samples_x": "sqrt"}, {"min_samples_x": 0.0}, {"min_samples_x": 2.5}]
)
def test_x_mass_floor_resolves_on_each_fit_before_subsampling(cls, backend, extra, params):
    model = cls(row_subsampling_per_tree=0.5, random_state=7, **extra, **params)
    requested = params.get("min_samples_x", 1.0)
    for n in (27, 81):
        X = pd.DataFrame({"x": np.arange(n, dtype=float)})
        t = pd.DataFrame({"t": (np.arange(n) * 5 % n).astype(float)})
        floor = np.sqrt(n) if requested == "sqrt" else requested
        model.fit(X, t)
        assert model.get_params()["min_samples_x"] == requested
        assert clone(model).get_params()["min_samples_x"] == requested
        assert model.min_samples_x_ == pytest.approx(floor)

        X_pol, t_pol, *_ = _prepare_density_training_data(X, t)
        reference = backend(
            min_samples_x=floor,
            max_x_splits=int(np.sqrt(n)),
            max_y_splits=int(np.sqrt(np.sqrt(n))),
            row_subsampling_per_tree=0.5,
            seed=7,
            **extra,
        )
        reference.fit(X_pol, t_pol, None)
        np.testing.assert_array_equal(
            model.predict_density(X, t).ravel(),
            reference.predict_density_ratio(X_pol, t_pol),
        )
        nodes = model.estimator_.get_nodes_info()
        trees = nodes if extra else [nodes]
        assert all(
            node["w_x"] >= floor
            for tree in trees for node in tree if node["is_leaf"]
        )


@pytest.mark.parametrize(
    "cls", [BalancingPartitionTreeDensity, BalancingPartitionForestDensity]
)
def test_x_mass_floor_rejects_unknown_string(cls):
    X, t = asymmetric_numeric_frames()
    with pytest.raises(ValueError, match="min_samples_x"):
        cls(min_samples_x="unknown").fit(X, t)


@pytest.mark.parametrize(
    ("cls", "extra"),
    [
        (BalancingPartitionTreeDensity, {}),
        (BalancingPartitionForestDensity, {"n_estimators": 2}),
    ],
)
@pytest.mark.parametrize("categorical", [False, True])
@pytest.mark.parametrize(("loss", "gain"), [("inverse_weight_mise", 1 / 6), ("density_ratio_mise", 1 / 8)])
def test_quadratic_loss_learns_partition_ratios(cls, extra, categorical, loss, gain):
    X = pd.DataFrame({"x": [0.0] * 4 + [1.0] * 4})
    values = [0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0]
    treatment = pd.Categorical([str(value) for value in values]) if categorical else values
    t = pd.DataFrame({"t": treatment})
    model = cls(
        loss=loss,
        max_leaves=4,
        max_x_splits=None,
        max_y_splits=None,
        row_subsampling_per_tree_with_replacement=False,
        random_state=0,
        **extra,
    ).fit(X, t)

    history = model.estimator_.get_split_history()
    histories = history if extra else [history]
    for records in histories:
        assert [record["gain"] for record in records] == pytest.approx(
            [0.0, gain, gain]
        )
    expected = [1.5, 1.5, 1.5, 0.5, 0.5, 1.5, 1.5, 1.5]
    np.testing.assert_allclose(model.predict_density(X, t).ravel(), expected)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(restored.predict_density(X, t).ravel(), expected)


def test_tree_declares_stabilized_multitype_density_contract():
    model = BalancingPartitionTreeDensity(max_leaves=4, random_state=0)
    assert model.get_tag("density_kind") == "stabilized"
    assert set(model.get_tag("capability:t_type")) == {"continuous", "categorical"}
    assert model.get_tag("capability:multidimensional_treatment") is True
    assert clone(model).get_params() == model.get_params()


def test_tree_fits_and_returns_paired_column_vector():
    X = pd.DataFrame({"x": [0, 0, 1, 1]})
    t = pd.DataFrame({"dose": [0.0, 1.0, 1.0, 0.0]})
    model = BalancingPartitionTreeDensity(max_leaves=4, random_state=0)
    result = model.fit(X, t).predict_density(X, t)
    assert result.shape == (4, 1)
    assert np.all(np.isfinite(result))
    assert np.all(result >= 0.0)


@pytest.mark.parametrize(
    ("cls", "extra"),
    [
        (BalancingPartitionTreeDensity, {}),
        (BalancingPartitionForestDensity, {"n_estimators": 3}),
    ],
)
def test_scalar_density_is_default_and_piecewise_prediction_is_explicit(cls, extra):
    X = pd.DataFrame({"x": pd.Categorical(["a", "a", "b", "b"])})
    t = pd.DataFrame({"t": [0.0, 1.0, 1.0, 0.0]})
    model = cls(max_leaves=4, random_state=0, **extra).fit(X, t)

    ratios = model.predict_density(X, t)
    distributions = model.predict_proba(X)

    assert ratios.shape == (len(X), 1)
    assert len(distributions) == len(X)
    assert all(
        set(distribution.mean()) == {"t"}
        for distribution in distributions
    )
    assert all(
        distribution.reference_integral() == pytest.approx(1.0)
        for distribution in distributions
    )


@pytest.mark.parametrize(
    "cls, options",
    [
        (BalancingPartitionTreeDensity, {}),
        (BalancingPartitionForestDensity, {"n_estimators": 2}),
    ],
)
@pytest.mark.parametrize("reference_format", [pd.DataFrame, pl.from_pandas])
def test_weighted_treatment_reference_preserves_category_probabilities(
    cls, options, reference_format
):
    X = pd.DataFrame({
        "site": ["a"] * 12,
        "group": pd.Categorical(["first"] * 6 + ["second"] * 6),
    })
    t = pd.DataFrame({"t": pd.Categorical(["u"] * 5 + ["v"] + ["u"] + ["v"] * 5)})
    model = cls(random_state=2, **options).fit(X, t)
    law = model.predict_marginal(
        pd.DataFrame({"site": ["a", "a"]}),
        over=["group"],
        reference=reference_format(X.iloc[[6, 0]]),
        reference_sample_weights=[1, 3],
    )
    treatments = pl.DataFrame({"t": ["u", "v"]}, schema={"t": pl.Categorical})

    np.testing.assert_allclose(law.probability_mass(treatments), [2 / 3, 1 / 3])


@pytest.mark.parametrize(
    "cls",
    [BalancingPartitionTreeDensity, BalancingPartitionForestDensity],
)
def test_piecewise_prediction_requires_fitted_estimator(cls):
    with pytest.raises(NotFittedError):
        cls().predict_proba(pd.DataFrame({"x": [0]}))


def test_feature_only_density_preparation_preserves_fit_categories_and_rows():
    X = pd.DataFrame({"x": pd.Categorical(["a", "b"], categories=["a", "b"])})
    _, _, X_categories, _, _ = _prepare_density_training_data(
        X, pd.DataFrame({"t": [0.0, 1.0]})
    )
    query = pd.DataFrame(
        {"x": pd.Categorical(["b", "a"], categories=["a", "b", "new"])}
    )
    prepared = _prepare_density_feature_prediction_data(query, X_categories)
    assert prepared.shape[0] == len(query)
    assert prepared.to_arrow()["x"].to_pylist() == ["b", "a"]
    assert pa.types.is_dictionary(prepared.to_arrow()["x"].type)


@pytest.mark.parametrize(
    "limits",
    [
        {"x_max_bins": None, "y_max_bins": None},
        {"x_max_bins": 3, "y_max_bins": None},
        {"x_max_bins": None, "y_max_bins": 3},
        {"x_max_bins": 3, "y_max_bins": 4},
    ],
)
@pytest.mark.parametrize(
    ("cls", "extra"),
    [
        (BalancingPartitionTreeDensity, {}),
        (BalancingPartitionForestDensity, {"n_estimators": 2}),
    ],
)
def test_numeric_density_estimators_support_independent_histogram_modes(cls, extra, limits):
    X = pd.DataFrame({"x": np.arange(12, dtype=float)})
    t = pd.DataFrame({"t": (np.arange(12) * 5 % 12).astype(float)})
    model = cls(
        max_leaves=5,
        max_exploration_rounds=4,
        random_state=7,
        **limits,
        **extra,
    ).fit(X, t)

    ratios = model.predict_density(X, t)
    assert ratios.shape == (12, 1)
    assert np.all(np.isfinite(ratios))
    assert np.all(ratios >= 0.0)


@pytest.mark.parametrize(
    ("cls", "extra", "forest"),
    [
        (BalancingPartitionTreeDensity, {}, False),
        (
            BalancingPartitionForestDensity,
            {"n_estimators": 1, "row_subsampling_per_tree": 1.0, "row_subsampling_per_tree_with_replacement": False},
            True,
        ),
    ],
)
def test_python_histogram_limits_control_x_y_thresholds_independently(
    cls, extra, forest
):
    X, t = asymmetric_numeric_frames()
    model = cls(
        max_leaves=3,
        max_exploration_rounds=2,
        random_state=7,
        x_max_bins=3,
        y_max_bins=5,
        **extra,
    ).fit(X, t)

    assert fitted_split_threshold_signature(model, forest=forest) == [
        ("XSplit", "x", 3.5),
        ("YSplit", TARGET_PREFIX + "t", 9.5),
    ]


@pytest.mark.parametrize(
    ("cls", "extra"),
    [
        (BalancingPartitionTreeDensity, {}),
        (BalancingPartitionForestDensity, {"n_estimators": 2}),
    ],
)
def test_default_histogram_matches_explicit_256_bins(cls, extra):
    X = pd.DataFrame({"x": np.arange(1024, dtype=float)})
    t = pd.DataFrame({"t": (X["x"] >= 501).astype(float)})
    common = dict(
        max_leaves=6,
        max_exploration_rounds=5,
        random_state=13,
        **extra,
    )
    default = cls(**common).fit(X, t)
    explicit_bins = cls(x_max_bins=256, y_max_bins=256, **common).fit(X, t)

    np.testing.assert_array_equal(
        explicit_bins.predict_density(X, t),
        default.predict_density(X, t)
    )


def test_forest_supports_mixed_multidimensional_treatments():
    X = pd.DataFrame({"x": [0, 0, 1, 1, 2, 2]})
    t = pd.DataFrame(
        {
            "dose": [0.0, 0.5, 0.5, 1.0, 1.0, 0.0],
            "regime": pd.Categorical(["a", "a", "b", "b", "a", "b"]),
        }
    )
    model = BalancingPartitionForestDensity(
        n_estimators=3, max_leaves=4, random_state=0
    )
    result = model.fit(X, t).predict_density(X, t)
    assert result.shape == (6, 1)


def test_density_preparation_keeps_overlapping_feature_and_treatment_categories():
    X = pd.DataFrame({"shared": pd.Categorical(["north", "south"])})
    t = pd.DataFrame({"shared": pd.Categorical(["dose_a", "dose_b"])})

    _, _, X_categories, t_categories, _ = _prepare_density_training_data(X, t)
    X_pol, t_pol = _prepare_density_prediction_data(
        X, t, X_categories, t_categories
    )

    assert X_pol.to_arrow()["shared"].to_pylist() == ["north", "south"]
    assert t_pol.to_arrow()["shared"].to_pylist() == ["dose_a", "dose_b"]


def test_density_prediction_preparation_preserves_unseen_treatment_labels():
    """An unseen treatment label must reach the backend for zero-ratio handling."""
    X = pd.DataFrame({"x": [0, 1]})
    t = pd.DataFrame({"t": pd.Categorical(["u", "v"])})
    _, _, X_categories, t_categories, _ = _prepare_density_training_data(X, t)
    unseen = pd.DataFrame(
        {"t": pd.Categorical(["new"], categories=["u", "v", "new"])}
    )

    _, unseen_pol = _prepare_density_prediction_data(
        pd.DataFrame({"x": [0]}), unseen, X_categories, t_categories
    )

    assert unseen_pol.to_arrow()["t"].to_pylist() == ["new"]


def test_tree_clones_dtype_override_domains_and_converts_them_during_fit():
    X = pd.DataFrame({"x": [0.0, 0.0, 1.0, 1.0]})
    t = pd.DataFrame({"dose": [0.0, 1.0, 1.0, 0.0]})
    model = BalancingPartitionTreeDensity(
        max_leaves=4,
        random_state=0,
        dtype_overrides={"dose": Domain.continuous()},
    )

    cloned = clone(model)
    result = cloned.fit(X, t).predict_density(X, t)

    assert result.shape == (4, 1)
    assert np.all(np.isfinite(result))


def test_tree_preserves_prefixed_treatment_override_names():
    X = pd.DataFrame({"x": [0.0, 0.0, 1.0, 1.0]})
    t = pd.DataFrame({"target_dose": [0.0, 0.5, 0.5, 0.0]})
    model = BalancingPartitionTreeDensity(
        max_leaves=4,
        random_state=0,
        dtype_overrides={"target_dose": Domain.quantized_continuous(0.5)},
    )

    result = clone(model).fit(X, t).predict_density(X, t)

    assert result.shape == (4, 1)
    assert np.all(np.isfinite(result))
