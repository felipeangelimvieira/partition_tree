"""Smoke tests for the sklearn ``FlowPartitionTreeRegressor`` wrapper."""

import pickle

import numpy as np
import pandas as pd
import polars as pl
import pytest
from pyo3_partition_tree import PyFlowPartitionTree
from sklearn.base import clone

from partitiontree.sklearn import FlowPartitionTreeRegressor


def test_default_boundaries_expansion_factor():
    assert FlowPartitionTreeRegressor().boundaries_expansion_factor == 0.2


@pytest.fixture
def affine_flow():
    return FlowPartitionTreeRegressor(
        base_cdf="affine",
        boundaries_expansion_factor=0.2,
        n_members=1,
        n_exhaustive_members=1,
        random_state=42,
        n_jobs=1,
        validation_fraction=0.0,
        early_stopping_rounds=None,
        row_subsampling_per_tree=None,
        col_subsample_per_node=None,
    )


def test_flow_one_split_reference_mass(affine_flow):
    y = np.repeat([0.0, 0.25, 1.0], [60, 20, 20])
    x = np.zeros((len(y), 1))
    model = affine_flow.set_params(
        n_rounds=1, max_leaves=2, learning_rate=0.5, leaf_smoothing_lambda=0.0
    ).fit(x, y)
    expected = 0.5 * (0.125 + 0.2) / 1.4 + 0.5 * 0.6
    assert model.predict_cdf(x[:1], [0.125])[0] == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize("power", [1, 2])
def test_flow_recovers_bounded_law(affine_flow, power):
    y = np.linspace(0.0, 1.0, 1001) ** power
    x = np.zeros((len(y), 1))
    model = affine_flow.set_params(
        n_rounds=50,
        learning_rate=0.3,
        leaf_smoothing_lambda=1.0,
        max_leaves=32,
        min_samples_split=50,
        min_volume_fraction=0.01,
    ).fit(x, y)
    q = np.array([0.1, 0.5, 0.9])
    assert model.predict(x[:1])[0] == pytest.approx(1 / (power + 1), abs=0.01)
    np.testing.assert_allclose(
        model.predict_quantiles(x[:1], q)[0], q**power, atol=0.01, rtol=0
    )
    lo, hi = model.predict_cdf(x[:2], [0.0, 1.0])
    assert lo + (1.0 - hi) < 0.03


def test_existing_positional_arguments_remain_aligned_after_split_budgets():
    model = FlowPartitionTreeRegressor(
        3,
        0.2,
        0.1,
        "marginal",
        32,
        0.25,
        5,
        7,
        1.5,
        2.5,
        0.5,
    )

    assert model.max_leaves == 7
    assert model.min_samples_xy == 1.5
    assert model.min_samples_x == 2.5
    assert model.min_samples_y == 0.5
    assert model.max_x_splits is None
    assert model.max_y_splits is None


def _data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 10, size=(n, 1))
    y = 2 * x[:, 0] + rng.normal(0, 0.5 + 0.3 * x[:, 0])
    return x, y


def test_fit_predict_shapes():
    x, y = _data()
    m = FlowPartitionTreeRegressor(n_rounds=10, random_state=0).fit(x, y)
    pred = m.predict(x)
    assert pred.shape == (x.shape[0],)
    assert np.all(np.isfinite(pred))
    assert m.n_members_ == 9
    assert len(m.member_layer_counts_) == 9
    assert not hasattr(m, "n_layers_")


@pytest.mark.parametrize(
    "schedule",
    [
        {"kind": "cosine", "initial": 0.4, "final": 0.05},
        {"kind": "exponential", "initial": 0.4, "decay": 0.5},
    ],
    ids=["cosine", "exponential"],
)
def test_sklearn_clone_preserves_flow_learning_rate_schedule_unchanged(schedule):
    model = FlowPartitionTreeRegressor(learning_rate=schedule)

    cloned = clone(model)

    assert cloned.learning_rate == schedule


def test_sklearn_flow_objective_round_trips_through_params_and_clone():
    objective = {"kind": "skew-kl", "weight": 0.1}
    model = FlowPartitionTreeRegressor(objective=objective)

    assert model.get_params()["objective"] == objective
    assert clone(model).objective == objective


def test_sklearn_clone_preserves_member_configuration():
    model = FlowPartitionTreeRegressor(
        n_members=7,
        member_pair_budget=4,
    )

    cloned = clone(model)

    assert cloned.n_members == 7
    assert cloned.member_pair_budget == 4


def test_sklearn_flow_split_budgets_round_trip_and_cap_each_layer():
    x, y = _data(n=120, seed=19)
    model = FlowPartitionTreeRegressor(
        n_rounds=3,
        n_members=1,
        max_depth=6,
        max_leaves=16,
        max_x_splits=1,
        max_y_splits=1,
        random_state=23,
    )

    cloned = clone(model)
    assert cloned.max_x_splits == 1
    assert cloned.max_y_splits == 1

    model.fit(x, y)
    assert len(model.split_counts_) == 1
    assert len(model.split_counts_[0]) == 3
    assert all(
        x_splits <= 1 and y_splits <= 1
        for x_splits, y_splits in model.split_counts_[0]
    )


def test_sklearn_members_expose_aligned_diagnostics():
    x, y = _data(n=160, seed=251)
    model = FlowPartitionTreeRegressor(
        n_rounds=2,
        n_members=7,
        random_state=257,
    ).fit(x, y)

    assert model.n_members_ == 7
    assert len(model.member_layer_counts_) == 7


def test_sklearn_member_pickle_preserves_metadata_and_predictions():
    x, y = _data(n=160, seed=252)
    model = FlowPartitionTreeRegressor(
        n_rounds=2,
        n_members=5,
        member_pair_budget=4,
        max_leaves=4,
        leaf_smoothing_lambda=2.0,
        leaf_density_floor=0.25,
        split_gain_mode="smoothing_aware",
        random_state=258,
    ).fit(x, y)

    restored = pickle.loads(pickle.dumps(model))
    query = x[:8]
    levels = [0.1, 0.5, 0.9]

    assert restored.leaf_smoothing_lambda == 2.0
    assert restored.leaf_density_floor == 0.25
    assert restored.split_gain_mode == "smoothing_aware"
    np.testing.assert_allclose(restored.predict(query), model.predict(query))
    np.testing.assert_allclose(
        restored.predict_cdf(query, y[:8]), model.predict_cdf(query, y[:8])
    )
    np.testing.assert_allclose(
        restored.predict_quantiles(query, levels),
        model.predict_quantiles(query, levels),
    )


def test_sklearn_positive_density_floor_changes_fitted_predictions():
    x = np.zeros((15, 1))
    y = np.array([0.0] + [0.5] * 7 + [1.0] * 7)
    params = dict(
        n_rounds=1,
        n_members=1,
        base_cdf="affine",
        boundaries_expansion_factor=0.0,
        learning_rate=0.5,
        min_samples_xy=0.0,
        min_samples_split=2.0,
        max_depth=1,
        max_leaves=2,
        random_state=17,
    )

    unfloored = FlowPartitionTreeRegressor(
        leaf_density_floor=0.0,
        leaf_smoothing_lambda=0.1,
        **params,
    ).fit(x, y)
    floored = FlowPartitionTreeRegressor(
        leaf_density_floor=10.0,
        leaf_smoothing_lambda=0.1,
        **params,
    ).fit(x, y)

    assert floored.leaf_density_floor == 10.0
    assert np.isfinite(floored.predict(x)).all()
    assert not np.allclose(floored.predict(x), unfloored.predict(x))


def test_sklearn_flow_exponential_schedule_records_per_layer_rate():
    x, y = _data(n=120, seed=20)
    model = FlowPartitionTreeRegressor(
        n_rounds=4,
        learning_rate={"kind": "exponential", "initial": 0.4, "decay": 0.5},
        max_depth=1,
        max_leaves=2,
        n_members=1,
        random_state=7,
    ).fit(x, y)

    assert model.member_layer_counts_ == [4]
    assert model.learning_rates_[0] == pytest.approx([0.4, 0.2, 0.1, 0.05])


def test_sklearn_flow_forwards_malformed_learning_rate_schedule_to_pyo3():
    model = FlowPartitionTreeRegressor(
        learning_rate={"kind": "cosine", "final": 0.03}
    )

    with pytest.raises(ValueError, match=r"learning_rate.*initial"):
        model._build_backend()


def test_predict_quantiles_monotone():
    x, y = _data()
    m = FlowPartitionTreeRegressor(n_rounds=15, random_state=1).fit(x, y)
    q = m.predict_quantiles(x[:5], [0.1, 0.5, 0.9])
    assert q.shape == (5, 3)
    assert np.all(np.diff(q, axis=1) >= -1e-6)


def test_marginal_flow_predictions_are_not_constant_with_expansion():
    rng = np.random.default_rng(123)
    n = 180
    X = pd.DataFrame({"x0": np.linspace(0.0, 1.0, n)})
    y = pd.Series(
        np.minimum(1.0, 0.2 + 0.6 * X["x0"].to_numpy() + 0.03 * rng.normal(size=n)),
        name="target",
    )

    est = FlowPartitionTreeRegressor(
        n_rounds=8,
        max_depth=3,
        max_leaves=8,
        min_samples_xy=5.0,
        min_samples_x=5.0,
        boundaries_expansion_factor=0.10,
        random_state=0,
    ).fit(X, y)

    pred = np.asarray(est.predict(X)).reshape(-1)
    assert np.std(pred) > 1e-3
    assert np.mean(pred) < float(y.max()) + 1e-6


def test_marginal_expanded_base_cdf_is_supported():
    x, y = _data(n=100, seed=9)
    model = FlowPartitionTreeRegressor(
        n_rounds=2,
        base_cdf="marginal_expanded",
        base_cdf_knots=8,
        boundaries_expansion_factor=0.2,
        max_leaves=2,
        random_state=4,
    ).fit(x, y)

    prediction = model.predict(x[:5])
    assert prediction.shape == (5,)
    assert np.all(np.isfinite(prediction))


def test_invalid_base_cdf_lists_all_options():
    with pytest.raises(
        ValueError,
        match="base_cdf must be 'marginal', 'marginal_expanded', or 'affine'",
    ):
        PyFlowPartitionTree(base_cdf="invalid")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"validation_fraction": -0.1}, r"\[0\.0, 0\.5\)"),
        ({"validation_fraction": 0.5}, r"\[0\.0, 0\.5\)"),
        ({"validation_fraction": float("nan")}, r"\[0\.0, 0\.5\)"),
        (
            {"validation_fraction": 0.2, "early_stopping_rounds": 0},
            "early_stopping_rounds must be at least 1",
        ),
        (
            {"validation_fraction": 0.2, "early_stopping_rounds": -1},
            "early_stopping_rounds must be at least 1",
        ),
    ],
)
def test_pyo3_flow_rejects_invalid_validation_configuration(kwargs, message):
    with pytest.raises(ValueError, match=message):
        PyFlowPartitionTree(**kwargs)


def test_pyo3_flow_accepts_member_configuration_and_exposes_members():
    x, y = _data(n=120, seed=41)
    model = PyFlowPartitionTree(
        n_rounds=2,
        n_members=3,
        member_pair_budget=4,
        seed=17,
    )
    model.fit(
        pl.DataFrame({"x0": x[:, 0]}),
        pl.DataFrame({"target": y}),
    )

    assert model.n_members == 3
    assert model.member_layer_counts == [2, 2, 2]
    assert len(model.fitted_learning_rates()) == 3
    assert len(model.validation_losses) == 3
    assert not hasattr(model, "n_layers")


def test_sklearn_flow_accepts_small_validation_fold():
    x, y = _data(n=70, seed=4)
    model = FlowPartitionTreeRegressor(n_rounds=2, validation_fraction=0.1, random_state=2)
    assert any(model.fit(x, y).partition_tree_.validation_losses)


def test_sklearn_fits_fixed_width_member_ensemble():
    x, y = _data(n=180, seed=22)
    model = FlowPartitionTreeRegressor(
        n_rounds=3,
        n_members=5,
        max_leaves=4,
        random_state=29,
    ).fit(x, y)

    assert model.n_members_ == 5
    assert len(model.member_layer_counts_) == 5
    assert np.isfinite(model.predict(x[:12])).all()


def test_sklearn_member_ensemble_is_seeded_deterministic():
    x, y = _data(n=180, seed=23)
    params = dict(
        n_rounds=3,
        n_members=3,
        member_pair_budget=4,
        max_leaves=4,
        validation_fraction=0.2,
        random_state=31,
    )

    first = FlowPartitionTreeRegressor(**params).fit(x, y)
    second = FlowPartitionTreeRegressor(**params).fit(x, y)

    assert first.member_layer_counts_ == second.member_layer_counts_
    assert first.learning_rates_ == second.learning_rates_
    assert first.validation_losses_ == second.validation_losses_
    np.testing.assert_allclose(first.predict(x[:12]), second.predict(x[:12]))


def test_pyo3_multi_member_pickle_round_trip_preserves_diagnostics_and_predictions():
    x, y = _data(n=140, seed=26)
    features = pl.DataFrame({"x0": x[:, 0]})
    target = pl.DataFrame({"target": y})
    query = pl.DataFrame({"x0": x[:10, 0]})
    model = PyFlowPartitionTree(
        n_rounds=3,
        n_members=3,
        member_pair_budget=4,
        max_leaves=4,
        row_subsampling_per_tree=0.8,
        row_subsampling_per_tree_with_replacement=True,
        seed=47,
    )
    model.fit(features, target)

    restored = pickle.loads(pickle.dumps(model))

    assert restored.n_members == model.n_members == 3
    assert restored.member_layer_counts == model.member_layer_counts
    np.testing.assert_allclose(
        restored.fitted_learning_rates(),
        model.fitted_learning_rates(),
    )
    np.testing.assert_allclose(restored.validation_losses, model.validation_losses)
    np.testing.assert_allclose(
        restored.predict_cdf(query, list(y[:10])),
        model.predict_cdf(query, list(y[:10])),
    )
    np.testing.assert_allclose(
        restored.predict_quantiles(query, [0.1, 0.5, 0.9]),
        model.predict_quantiles(query, [0.1, 0.5, 0.9]),
    )


@pytest.mark.parametrize(
    "base_cdf",
    ["marginal", "marginal_expanded", "affine"],
)
def test_pyo3_flow_nonfinite_inputs_are_value_errors_for_every_base(base_cdf):
    x, y = _data(n=80, seed=27)
    features = pl.DataFrame({"x0": x[:, 0]})
    finite_target = pl.DataFrame({"target": y})
    nonfinite_y = y.copy()
    nonfinite_y[5] = np.nan
    model = PyFlowPartitionTree(
        n_rounds=1,
        max_depth=0,
        max_leaves=1,
        base_cdf=base_cdf,
    )

    with pytest.raises(ValueError, match="finite"):
        model.fit(features, pl.DataFrame({"target": nonfinite_y}))

    model.fit(features, finite_target)
    query = pl.DataFrame({"x0": [x[0, 0]]})
    with pytest.raises(ValueError, match="finite"):
        model.predict_cdf(query, [np.nan])
    with pytest.raises(ValueError, match="finite"):
        model.predict_quantiles(query, [np.nan])


def test_sklearn_member_ensemble_inverts_cdf_at_predicted_quantiles():
    x, y = _data(n=180, seed=24)
    model = FlowPartitionTreeRegressor(
        n_rounds=3,
        n_members=3,
        max_leaves=4,
        random_state=37,
    ).fit(x, y)
    levels = np.array([0.1, 0.5, 0.9])
    quantiles = model.predict_quantiles(x[:8], levels)
    cdf_at_quantiles = np.column_stack(
        [model.predict_cdf(x[:8], quantiles[:, i]) for i in range(len(levels))]
    )

    np.testing.assert_allclose(
        cdf_at_quantiles,
        np.broadcast_to(levels, cdf_at_quantiles.shape),
        atol=1e-6,
    )


def test_sklearn_validation_without_patience_retains_all_layers():
    x, y = _data(n=120, seed=7)
    model = FlowPartitionTreeRegressor(
        n_rounds=5,
        max_depth=0,
        max_leaves=1,
        n_members=1,
        learning_rate={"kind": "exponential", "initial": 0.4, "decay": 0.5},
        validation_fraction=0.2,
        early_stopping_rounds=None,
        random_state=11,
    ).fit(x, y)

    assert model.member_layer_counts_ == [5]
    assert model.learning_rates_[0] == pytest.approx([0.4, 0.2, 0.1, 0.05, 0.025])
    assert len(model.validation_losses_[0]) == model.member_layer_counts_[0]
    assert np.isfinite(model.validation_losses_[0]).all()


def test_sklearn_clone_preserves_flow_validation_parameters():
    x, y = _data(n=120, seed=13)
    model = FlowPartitionTreeRegressor(
        n_rounds=5,
        validation_fraction=0.2,
        validation_criterion="mae",
        early_stopping_rounds=3,
        random_state=13,
    )

    params = model.get_params()
    cloned = clone(model)
    model.fit(x, y)
    restored = pickle.loads(pickle.dumps(model))

    assert params["validation_criterion"] == "mae"
    assert cloned.validation_fraction == 0.2
    assert cloned.validation_criterion == "mae"
    assert cloned.early_stopping_rounds == 3
    assert cloned.random_state == 13
    assert (
        restored.partition_tree_.validation_criterion
        == model.partition_tree_.validation_criterion
        == "mae"
    )
    assert restored.validation_losses_ == model.validation_losses_


def test_flow_split_gain_parameters_are_cloneable():
    model = FlowPartitionTreeRegressor(
        leaf_smoothing_lambda=2.0,
        leaf_density_floor=0.05,
        split_gain_mode="smoothing_aware",
    )
    cloned = clone(model)
    assert cloned.leaf_smoothing_lambda == 2.0
    assert cloned.leaf_density_floor == 0.05
    assert cloned.split_gain_mode == "smoothing_aware"


def test_pyo3_flow_rejects_unknown_split_gain_mode():
    with pytest.raises(
        ValueError,
        match="unconstrained.*smoothing_aware.*learning_rate_aware.*realized",
    ):
        PyFlowPartitionTree(split_gain_mode="unknown")


def test_sklearn_flow_preserves_split_gain_mode_through_clone_and_pickle():
    model = FlowPartitionTreeRegressor(split_gain_mode="realized")
    assert model.get_params()["split_gain_mode"] == "realized"
    assert clone(model).split_gain_mode == "realized"
    assert pickle.loads(pickle.dumps(model)).split_gain_mode == "realized"


@pytest.mark.parametrize("leaf_density_floor", [-0.1, np.nan, np.inf, -np.inf])
def test_pyo3_flow_rejects_invalid_leaf_density_floor(leaf_density_floor):
    with pytest.raises(ValueError, match="leaf_density_floor.*finite.*non-negative"):
        PyFlowPartitionTree(leaf_density_floor=leaf_density_floor)


@pytest.mark.parametrize(
    "split_gain_mode",
    ["smoothing_aware", "learning_rate_aware", "realized"],
)
def test_flow_split_gain_mode_rejects_unsupported_objective(split_gain_mode):
    model = FlowPartitionTreeRegressor(
        leaf_smoothing_lambda=1.0,
        split_gain_mode=split_gain_mode,
        objective="hellinger",
    )

    with pytest.raises(ValueError, match=r"split_gain_mode.*nll.*mise"):
        model._build_backend()


def test_smoothing_aware_split_gain_changes_fitted_growth():
    X = np.zeros((15, 1))
    y = np.array([0.0] + [0.5] * 7 + [1.0] * 7)

    def fit(split_gain_mode):
        return FlowPartitionTreeRegressor(
            n_rounds=1,
            validation_fraction=0.0,
            early_stopping_rounds=None,
            n_members=1,
            base_cdf="affine",
            boundaries_expansion_factor=0.0,
            max_depth=1,
            max_leaves=2,
            leaf_smoothing_lambda=10.0,
            min_samples_split=2.0,
            row_subsampling_per_tree=None,
            split_gain_mode=split_gain_mode,
            random_state=0,
        ).fit(X, y)

    ordinary_predictions = fit("unconstrained").predict(X)
    smoothed_predictions = fit("smoothing_aware").predict(X)

    assert np.isfinite(ordinary_predictions).all()
    assert np.isfinite(smoothed_predictions).all()
    assert not np.allclose(ordinary_predictions, smoothed_predictions)


@pytest.mark.parametrize(
    "objective",
    ["hellinger", "jensen-shannon", {"kind": "skew-kl", "weight": 0.1}],
)
def test_flow_objective_smoke(objective):
    X, y = _data(n=48, seed=91)
    model = FlowPartitionTreeRegressor(
        objective=objective,
        n_rounds=1,
        n_members=1,
        max_depth=1,
        random_state=7,
    ).fit(X, y)
    assert np.isfinite(model.predict(X)).all()


def test_pyo3_flow_parses_and_exposes_validation_criterion():
    assert PyFlowPartitionTree().validation_criterion == "nll"
    for criterion in ("nll", "mae", "crps"):
        assert (
            PyFlowPartitionTree(validation_criterion=criterion).validation_criterion
            == criterion
        )
    with pytest.raises(
        ValueError,
        match=r"^validation_criterion must be 'nll', 'mae', or 'crps', got 'invalid'$",
    ):
        PyFlowPartitionTree(validation_criterion="invalid")


@pytest.mark.parametrize("criterion", ["mae", "crps"])
def test_sklearn_continuous_marginal_validation_is_finite(criterion):
    x, y = _data(n=120, seed=71)
    model = FlowPartitionTreeRegressor(
        n_rounds=5,
        n_members=1,
        base_cdf="marginal",
        validation_fraction=0.2,
        validation_criterion=criterion,
        random_state=73,
    ).fit(x, y)

    assert model.partition_tree_.validation_criterion == criterion
    assert len(model.validation_losses_) == len(model.member_layer_counts_) == 1
    assert len(model.validation_losses_[0]) > 0
    assert model.member_layer_counts_[0] > 0
    assert all(
        len(losses) == count
        and np.isfinite(losses).all()
        and np.all(np.asarray(losses) >= 0.0)
        for losses, count in zip(
            model.validation_losses_, model.member_layer_counts_
        )
    )


def test_flow_histogram_options_clone_and_validate():
    model = FlowPartitionTreeRegressor(
        x_split_backend="histogram",
        x_max_bins=31,
        random_state=7,
    )
    cloned = clone(model)

    assert cloned.x_split_backend == "histogram"
    assert cloned.x_max_bins == 31

    with pytest.raises(ValueError, match="x_split_backend"):
        PyFlowPartitionTree(x_split_backend="invalid")
    with pytest.raises(ValueError, match=r"x_max_bins.*\[2"):
        PyFlowPartitionTree(x_max_bins=1)
    with pytest.raises(ValueError, match=r"x_max_bins.*65535"):
        PyFlowPartitionTree(x_max_bins=65_536)


@pytest.mark.parametrize(
    "constructor",
    [PyFlowPartitionTree],
    ids=["flow"],
)
def test_pyo3_histogram_options_reject_negative_bins_as_value_error(constructor):
    with pytest.raises(ValueError, match=r"x_max_bins.*\[2"):
        constructor(x_max_bins=-1)


def test_sklearn_flow_fits_with_histogram_x_backend():
    x, y = _data(n=180, seed=42)
    model = FlowPartitionTreeRegressor(
        n_rounds=3,
        max_leaves=6,
        x_split_backend="histogram",
        x_max_bins=32,
        random_state=11,
    ).fit(x, y)

    assert np.isfinite(model.predict(x[:12])).all()


@pytest.mark.parametrize("target_name", ["response", 7])
@pytest.mark.parametrize("target_container", ["series", "dataframe"])
def test_predict_proba_mean_preserves_target_label(target_name, target_container):
    X = pd.DataFrame({"feature": np.linspace(0.0, 1.0, 12)})
    y = pd.Series(np.linspace(2.0, 5.0, 12), name=target_name)
    if target_container == "dataframe":
        y = y.to_frame()
    model = FlowPartitionTreeRegressor(n_rounds=1, n_members=1, random_state=3).fit(X, y)
    laws = model.predict_proba(X)
    expected = model.predict(X)
    assert len(laws) == len(X)
    for law, mean in zip(laws, expected, strict=True):
        assert set(law.mean()) == {target_name}
        np.testing.assert_allclose(law.mean()[target_name], [mean])
