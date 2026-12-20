import pickle

import numpy as np
import polars as pl
import pytest

from pyo3_partition_tree import (
    TARGET_PREFIX,
    PyBalancingPartitionForest,
    PyBalancingPartitionTree,
    PyPiecewiseDensityRatioDistribution,
)


def xor_frames():
    return (
        pl.DataFrame({"x": [0, 0, 1, 1]}),
        pl.DataFrame({"t": [0, 1, 1, 0]}),
    )


def asymmetric_numeric_frames():
    return (
        pl.DataFrame({"x": [float(index) for index in range(12)]}),
        pl.DataFrame({"t": [float((index * 5) % 12) for index in range(12)]}),
    )


def split_threshold_signature(model, *, forest):
    history = model.get_split_history()
    nodes = model.get_nodes_info()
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


def test_tree_exposes_normalized_ratio_distributions_and_mi():
    X, t = xor_frames()
    model = PyBalancingPartitionTree(
        max_leaves=4, max_exploration_rounds=3, min_gain=0.1, seed=0
    )
    model.fit(X, t, None)
    ratios = model.predict_density_ratio(X, t)
    distributions = model.predict_proba(X)

    assert len(ratios) == X.height
    assert model.mutual_information() >= 0.0
    assert all(d.reference_integral() == pytest.approx(1.0) for d in distributions)
    assert all(d.n_cells() >= 1 for d in distributions)


def test_tree_pickle_round_trip_preserves_ratios_and_split_history():
    X, t = xor_frames()
    model = PyBalancingPartitionTree(
        max_leaves=4, seed=0, x_max_bins=3, y_max_bins=4
    )
    model.fit(X, t, None)
    restored = pickle.loads(pickle.dumps(model))
    assert restored.predict_density_ratio(X, t) == pytest.approx(
        model.predict_density_ratio(X, t)
    )
    assert restored.get_split_history() == model.get_split_history()


def test_tree_and_ratio_distribution_expose_inspection_endpoints():
    X, t = xor_frames()
    model = PyBalancingPartitionTree(max_leaves=4, seed=0)
    model.fit(X, t, None)

    distribution = model.predict_proba(X)[0]
    assert isinstance(distribution, PyPiecewiseDensityRatioDistribution)
    assert distribution.normalization_constant() > 0.0
    assert isinstance(distribution.mean(), dict)
    assert isinstance(distribution.category_probabilities(), dict)
    cells = distribution.cells()
    assert len(cells) == distribution.n_cells()
    assert {
        "conditional_mass",
        "reference_mass",
        "mixture_weight",
        "normalized_ratio",
        "partitions",
    } <= cells[0].keys()

    leaves = model.get_leaves_info()
    nodes = model.get_nodes_info()
    history = model.get_split_history()
    assert leaves
    assert nodes
    assert len(history) <= 3
    assert all(len(row_leaves) >= 1 for row_leaves in model.apply_x(X))
    assert all(value >= 0.0 for value in model.get_feature_importances().values())


def test_forest_exposes_member_predictions_diagnostics_and_pickle_state():
    X, t = xor_frames()
    weights = pl.DataFrame({"sample_weights": [1.0, 1.0, 1.0, 1.0]})
    model = PyBalancingPartitionForest(
        n_estimators=3, max_leaves=4, seed=0, x_max_bins=3, y_max_bins=4
    )
    model.fit(X, t, weights)

    member_ratios = model.predict_trees_density_ratio(X, t)
    member_distributions = model.predict_trees_proba(X)
    assert len(member_ratios) == 3
    assert len(member_distributions) == 3
    assert all(len(member) == X.height for member in member_ratios)
    assert all(len(member) == X.height for member in member_distributions)
    assert len(model.predict_density_ratio(X, t)) == X.height
    assert len(model.predict_proba(X)) == X.height
    assert model.predict(X).height == X.height
    assert model.mutual_information() >= 0.0
    assert len(model.apply_x(X)) == 3
    assert len(model.get_nodes_info()) == 3
    assert len(model.get_split_history()) == 3
    assert all(value >= 0.0 for value in model.get_feature_importances().values())

    restored = pickle.loads(pickle.dumps(model))
    assert restored.predict_density_ratio(X, t) == pytest.approx(
        model.predict_density_ratio(X, t)
    )
    assert restored.get_split_history() == model.get_split_history()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("x_max_bins", -1),
        ("x_max_bins", 0),
        ("x_max_bins", 1),
        ("x_max_bins", 65536),
        ("y_max_bins", -1),
        ("y_max_bins", 0),
        ("y_max_bins", 1),
        ("y_max_bins", 65536),
    ],
)
@pytest.mark.parametrize(
    "cls",
    [PyBalancingPartitionTree, PyBalancingPartitionForest],
)
def test_histogram_limits_validate_at_construction(cls, name, value):
    kwargs = {name: value}
    if cls is PyBalancingPartitionForest:
        kwargs["n_estimators"] = 1
    with pytest.raises(ValueError, match=rf"{name} must be in \[2, 65535\]"):
        cls(**kwargs)


@pytest.mark.parametrize(
    "limits",
    [
        {"x_max_bins": None, "y_max_bins": None},
        {"x_max_bins": 3, "y_max_bins": None},
        {"x_max_bins": None, "y_max_bins": 3},
        {"x_max_bins": 3, "y_max_bins": 4},
    ],
)
def test_tree_accepts_independent_x_y_histogram_limits(limits):
    X = pl.DataFrame({"x": [float(index) for index in range(12)]})
    t = pl.DataFrame({"t": [float((index * 5) % 12) for index in range(12)]})
    model = PyBalancingPartitionTree(
        max_leaves=5,
        max_exploration_rounds=4,
        seed=7,
        **limits,
    )
    model.fit(X, t, None)
    ratios = model.predict_density_ratio(X, t)
    assert all(value >= 0.0 and value < float("inf") for value in ratios)


@pytest.mark.parametrize(
    ("cls", "extra", "forest"),
    [
        (PyBalancingPartitionTree, {}, False),
        (
            PyBalancingPartitionForest,
            {"n_estimators": 1, "row_subsampling_per_tree": 1.0, "row_subsampling_per_tree_with_replacement": False},
            True,
        ),
    ],
)
def test_histogram_limits_control_x_y_thresholds_independently(
    cls, extra, forest
):
    X, t = asymmetric_numeric_frames()
    model = cls(
        max_leaves=3,
        max_exploration_rounds=2,
        seed=7,
        x_max_bins=3,
        y_max_bins=5,
        **extra,
    )
    model.fit(X, t, None)

    assert split_threshold_signature(model, forest=forest) == [
        ("XSplit", "x", 3.5),
        ("YSplit", TARGET_PREFIX + "t", 9.5),
    ]


@pytest.mark.parametrize(
    "kwargs",
    [{"max_leaves": 0}, {"min_gain": float("nan")}],
)
def test_invalid_constructor_parameters_raise_value_error(kwargs):
    with pytest.raises(ValueError):
        PyBalancingPartitionTree(**kwargs)


def test_zero_exploration_rounds_disable_the_zero_gain_root_fallback():
    X, t = xor_frames()
    model = PyBalancingPartitionTree(
        max_leaves=4, max_exploration_rounds=0, seed=0
    )
    model.fit(X, t, None)

    assert model.get_split_history() == []


def test_zero_member_forest_raises_value_error_at_construction():
    with pytest.raises(ValueError):
        PyBalancingPartitionForest(n_estimators=0)


def test_tree_accepts_full_parameter_set():
    PyBalancingPartitionTree(
        max_leaves=4,
        min_samples_xy=1.0,
        min_samples_x=1.0,
        min_samples_y=1.0,
        min_samples_split=2.0,
        loss="balanced_log_loss",
        seed=0,
    )


def test_tree_rejects_volume_based_loss():
    with pytest.raises(ValueError, match="empirical Y measure"):
        PyBalancingPartitionTree(
            max_leaves=4, loss="conditional_log_loss", seed=0
        )


def test_balancing_mass_floors_apply_to_weighted_data():
    X, t = xor_frames()
    weights = pl.DataFrame({"sample_weights": [0.1, 0.1, 0.1, 0.1]})

    for estimator, kwargs in [
        (PyBalancingPartitionTree, {}),
        (PyBalancingPartitionForest, {"n_estimators": 1}),
    ]:
        def history(model):
            model.fit(X, t, weights)
            records = model.get_split_history()
            return records[0] if kwargs else records

        assert history(estimator(max_leaves=2, seed=0, **kwargs)) == []
        assert history(
            estimator(max_leaves=2, min_samples_x=0.0, min_samples_y=0.0, seed=0, **kwargs)
        )


def test_forest_xy_ignores_zero_weight_training_pairs():
    X = pl.DataFrame({"x": [0., 1., 0., 1.]})
    t = pl.DataFrame({"t": [0., 1., 1., 0.]})
    model = PyBalancingPartitionForest(
        n_estimators=2, max_leaves=4, min_samples_x=0, seed=7, normalization="xy"
    )
    model.fit(X, t, pl.DataFrame({"sample_weights": [1., 1., 0., 0.]}))
    ratio = np.asarray(model.predict_density_ratio(X, t)).ravel()
    assert np.mean(1 / ratio[:2]) == pytest.approx(1.0)
    assert model.mutual_information() == pytest.approx(np.log(ratio[:2]).mean())
