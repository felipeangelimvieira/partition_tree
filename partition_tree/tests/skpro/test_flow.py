"""Smoke tests for the skpro ``FlowPartitionTreeRegressor`` wrapper."""

import pickle

import numpy as np
import pandas as pd
import pytest

skpro = pytest.importorskip("skpro")
from partition_tree.skpro import (
    FlowPartitionTreeRegressor,
    IntervalDistribution,
)


def test_default_boundaries_expansion_factor():
    assert FlowPartitionTreeRegressor().boundaries_expansion_factor == 0.2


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
    X = pd.DataFrame({"x0": rng.uniform(0, 10, size=n)})
    y = pd.Series(2 * X["x0"].to_numpy() + rng.normal(0, 0.5 + 0.3 * X["x0"].to_numpy()))
    return X, y


def test_predict_and_quantiles():
    X, y = _data()
    m = FlowPartitionTreeRegressor(n_rounds=12, random_state=0).fit(X, y)
    pred = m.predict(X)
    assert len(pred) == len(X)
    q = m.predict_quantiles(X.head(5), alpha=[0.1, 0.5, 0.9])
    # skpro returns a DataFrame with a column per quantile; medians between tails.
    arr = np.asarray(q)
    assert arr.shape[0] == 5


def test_skpro_positive_density_floor_changes_fitted_predictions():
    X = pd.DataFrame({"x0": np.zeros(15)})
    y = pd.Series([0.0] + [0.5] * 7 + [1.0] * 7)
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
    ).fit(X, y)
    floored = FlowPartitionTreeRegressor(
        leaf_density_floor=10.0,
        leaf_smoothing_lambda=0.1,
        **params,
    ).fit(X, y)

    assert floored.leaf_density_floor == 10.0
    assert np.isfinite(np.asarray(floored.predict(X), dtype=float)).all()
    assert not np.allclose(
        np.asarray(floored.predict(X), dtype=float),
        np.asarray(unfloored.predict(X), dtype=float),
    )


@pytest.mark.parametrize(
    "schedule",
    [
        {"kind": "cosine", "initial": 0.4, "final": 0.05},
        {"kind": "exponential", "initial": 0.4, "decay": 0.5},
    ],
    ids=["cosine", "exponential"],
)
def test_skpro_clone_preserves_flow_learning_rate_schedule_unchanged(schedule):
    model = FlowPartitionTreeRegressor(learning_rate=schedule)

    cloned = model.clone()

    assert cloned.learning_rate == schedule


def test_skpro_flow_objective_round_trips_through_params_and_clone():
    objective = {"kind": "skew-kl", "weight": 0.1}
    model = FlowPartitionTreeRegressor(objective=objective)

    assert model.get_params()["objective"] == objective
    assert model.clone().objective == objective


def test_skpro_flow_exponential_schedule_records_per_layer_rate():
    X, y = _data(n=120, seed=20)
    model = FlowPartitionTreeRegressor(
        n_rounds=4,
        learning_rate={"kind": "exponential", "initial": 0.4, "decay": 0.5},
        max_depth=1,
        max_leaves=2,
        n_members=1,
        random_state=7,
    ).fit(X, y)

    assert model.n_members_ == 1
    assert model.member_layer_counts_ == [4]
    assert model.learning_rates_[0] == pytest.approx([0.4, 0.2, 0.1, 0.05])


def test_skpro_flow_forwards_malformed_learning_rate_schedule_to_pyo3():
    model = FlowPartitionTreeRegressor(
        learning_rate={"kind": "cosine", "final": 0.03}
    )

    with pytest.raises(ValueError, match=r"learning_rate.*initial"):
        model._build_backend()


def test_predict_proba_returns_interval_distribution():
    X, y = _data()
    m = FlowPartitionTreeRegressor(n_rounds=8, random_state=0).fit(X, y)
    dist = m.predict_proba(X.head(6))
    assert isinstance(dist, IntervalDistribution)
    means = dist.mean()
    assert means.shape == (6, 1)


def test_marginal_flow_predictions_are_not_constant_with_expansion():
    rng = np.random.default_rng(123)
    n = 180
    X = pd.DataFrame({"x0": np.linspace(0.0, 1.0, n)})
    y = pd.DataFrame(
        {
            "target": np.minimum(
                1.0,
                0.2 + 0.6 * X["x0"].to_numpy() + 0.03 * rng.normal(size=n),
            )
        }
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
    assert np.mean(pred) < float(y["target"].max()) + 1e-6


def test_marginal_expanded_base_cdf_is_supported():
    X, y = _data(n=100, seed=9)
    model = FlowPartitionTreeRegressor(
        n_rounds=2,
        base_cdf="marginal_expanded",
        base_cdf_knots=8,
        boundaries_expansion_factor=0.2,
        max_leaves=2,
        random_state=4,
    ).fit(X, y)

    prediction = np.asarray(model.predict(X.head(5))).reshape(-1)
    assert prediction.shape == (5,)
    assert np.all(np.isfinite(prediction))


def test_skpro_validation_without_patience_retains_all_layers():
    X, y = _data(n=120, seed=8)
    model = FlowPartitionTreeRegressor(
        n_rounds=5,
        max_depth=0,
        max_leaves=1,
        n_members=1,
        learning_rate={"kind": "exponential", "initial": 0.4, "decay": 0.5},
        validation_fraction=0.2,
        early_stopping_rounds=None,
        random_state=12,
    ).fit(X, y)

    assert model.n_members_ == 1
    assert model.member_layer_counts_ == [5]
    assert model.learning_rates_[0] == pytest.approx([0.4, 0.2, 0.1, 0.05, 0.025])
    assert len(model.validation_losses_[0]) == model.member_layer_counts_[0]
    assert np.isfinite(model.validation_losses_[0]).all()
    assert not hasattr(model, "n_layers_")


def test_skpro_get_params_retains_member_ensemble_configuration():
    model = FlowPartitionTreeRegressor(
        n_members=7,
        member_pair_budget=4,
    )

    params = model.get_params()

    assert params["n_members"] == 7
    assert params["member_pair_budget"] == 4


def test_skpro_bounded_distribution_preserves_backend_mixture():
    X, y = _data(n=160, seed=270)
    model = FlowPartitionTreeRegressor(
        n_rounds=2,
        n_members=7,
        member_pair_budget=4,
        random_state=276,
    ).fit(X, y)
    dist = model.predict_proba(X.iloc[:4])
    levels = np.array([0.1, 0.5, 0.9])
    quantiles = np.asarray(model.predict_quantiles(X.iloc[:4], alpha=levels))
    cdf_at_quantiles = np.column_stack(
        [
            model.partition_tree_.predict_cdf(
                model._features(X.iloc[:4]), list(quantiles[:, column])
            )
            for column in range(len(levels))
        ]
    )

    assert isinstance(dist, IntervalDistribution)
    assert model.n_members_ == 7
    row_masses = [
        sum(
            density * (interval[1] - interval[0])
            for density, interval in zip(densities, intervals)
        )
        for densities, intervals in zip(dist.pdf_values, dist.intervals)
    ]
    np.testing.assert_allclose(row_masses, np.ones(len(dist)), atol=1e-10)
    assert np.all(np.diff(quantiles, axis=1) >= -1e-8)
    np.testing.assert_allclose(
        cdf_at_quantiles,
        np.broadcast_to(levels, cdf_at_quantiles.shape),
        atol=1e-6,
    )


def test_skpro_member_ensemble_returns_normalized_interval_distribution():
    X, y = _data(n=180, seed=24)
    model = FlowPartitionTreeRegressor(
        n_rounds=3,
        n_members=3,
        max_leaves=4,
        random_state=37,
    ).fit(X, y)

    dist = model.predict_proba(X.head(6))

    assert isinstance(dist, IntervalDistribution)
    assert model.n_members_ == 3
    assert len(model.member_layer_counts_) == model.n_members_
    assert all(count == 3 for count in model.member_layer_counts_)
    assert np.isfinite(dist.pdf(dist.mean()).to_numpy(dtype=float)).all()
    row_masses = [
        sum(
            density * (interval[1] - interval[0])
            for density, interval in zip(densities, intervals)
        )
        for densities, intervals in zip(dist.pdf_values, dist.intervals)
    ]
    np.testing.assert_allclose(row_masses, np.ones(len(dist)), atol=1e-10)


def test_skpro_marginal_member_ensemble_uses_averaged_cdf_and_quantiles():
    X, y = _data(n=180, seed=29)
    model = FlowPartitionTreeRegressor(
        n_rounds=3,
        base_cdf="marginal",
        n_members=3,
        member_pair_budget=4,
        max_leaves=4,
        random_state=41,
    ).fit(X, y)
    X_query = X.loc[y.between(y.min(), y.max(), inclusive="neither")].head(6)
    values = y.loc[X_query.index].to_numpy(dtype=float)

    dist = model.predict_proba(X_query)
    observations = pd.DataFrame(values, index=X_query.index, columns=dist.columns)
    direct_cdf = np.asarray(
        model.partition_tree_.predict_cdf(model._features(X_query), list(values)),
        dtype=float,
    )
    levels = np.array([0.1, 0.5, 0.9])
    quantiles = np.asarray(model.predict_quantiles(X_query, alpha=levels), dtype=float)
    cdf_at_quantiles = np.column_stack(
        [
            model.partition_tree_.predict_cdf(
                model._features(X_query), list(quantiles[:, column])
            )
            for column in range(len(levels))
        ]
    )

    assert isinstance(dist, IntervalDistribution)
    assert model.n_members_ == 3
    assert np.all(np.isfinite(dist.pdf(observations).to_numpy(dtype=float)))
    assert np.all(dist.pdf(observations).to_numpy(dtype=float) > 0.0)
    np.testing.assert_allclose(
        dist.cdf(observations).to_numpy(dtype=float).reshape(-1),
        direct_cdf,
        atol=1e-12,
    )
    assert np.all(np.diff(quantiles, axis=1) >= -1e-8)
    np.testing.assert_allclose(
        cdf_at_quantiles,
        np.broadcast_to(levels, cdf_at_quantiles.shape),
        atol=1e-6,
    )


def test_skpro_exposes_flow_validation_parameters():
    x, y = _data(n=120, seed=14)
    model = FlowPartitionTreeRegressor(
        n_rounds=5,
        validation_fraction=0.2,
        validation_criterion="mae",
        early_stopping_rounds=4,
        random_state=14,
    )

    params = model.get_params()
    cloned = model.clone()
    model.fit(x, y)
    restored = pickle.loads(pickle.dumps(model))

    assert params["validation_fraction"] == 0.2
    assert params["validation_criterion"] == "mae"
    assert params["early_stopping_rounds"] == 4
    assert params["random_state"] == 14
    assert cloned.validation_criterion == "mae"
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
    cloned = model.clone()
    assert cloned.leaf_smoothing_lambda == 2.0
    assert cloned.leaf_density_floor == 0.05
    assert cloned.split_gain_mode == "smoothing_aware"


def test_skpro_flow_preserves_split_gain_mode_through_clone_and_pickle():
    model = FlowPartitionTreeRegressor(split_gain_mode="learning_rate_aware")

    assert model.get_params()["split_gain_mode"] == "learning_rate_aware"
    assert model.clone().split_gain_mode == "learning_rate_aware"
    assert (
        pickle.loads(pickle.dumps(model)).split_gain_mode
        == "learning_rate_aware"
    )


@pytest.mark.parametrize("split_gain_mode", ["learning_rate_aware", "realized"])
def test_aware_split_gain_modes_fit_finite_normalized_predictions(
    split_gain_mode,
):
    X, y = _data(n=120, seed=281)
    model = FlowPartitionTreeRegressor(
        n_rounds=2,
        n_members=1,
        learning_rate=0.3,
        leaf_smoothing_lambda=2.0,
        split_gain_mode=split_gain_mode,
        max_leaves=4,
        random_state=283,
    ).fit(X, y)

    dist = model.predict_proba(X.head(5))
    densities = np.concatenate([np.asarray(row) for row in dist.pdf_values])
    row_masses = [
        sum(
            density * (interval[1] - interval[0])
            for density, interval in zip(row_densities, intervals)
        )
        for row_densities, intervals in zip(dist.pdf_values, dist.intervals)
    ]

    assert np.isfinite(densities).all()
    np.testing.assert_allclose(row_masses, np.ones(len(dist)), atol=1e-10)


def test_skpro_exposes_flow_tree_sampling_parameters():
    model = FlowPartitionTreeRegressor(
        row_subsampling_per_tree=0.7,
        row_subsampling_per_tree_with_replacement=False,
        col_subsample_per_node=0.5,
        max_candidate_split_points=13,
        min_samples_split=3.0,
    )

    params = model.get_params()
    cloned = model.clone()

    assert params["row_subsampling_per_tree"] == 0.7
    assert params["row_subsampling_per_tree_with_replacement"] is False
    assert params["col_subsample_per_node"] == 0.5
    assert params["max_candidate_split_points"] == 13
    assert params["min_samples_split"] == 3.0
    assert cloned.row_subsampling_per_tree == 0.7
    assert cloned.row_subsampling_per_tree_with_replacement is False
    assert cloned.col_subsample_per_node == 0.5
    assert cloned.max_candidate_split_points == 13
    assert cloned.min_samples_split == 3.0


def test_skpro_exposes_flow_histogram_options_and_fits():
    X, y = _data(n=180, seed=42)
    model = FlowPartitionTreeRegressor(
        n_rounds=3,
        max_leaves=6,
        x_split_backend="histogram",
        x_max_bins=32,
        random_state=11,
    )

    params = model.get_params()
    cloned = model.clone()
    fitted = model.fit(X, y)

    assert params["x_split_backend"] == "histogram"
    assert params["x_max_bins"] == 32
    assert cloned.x_split_backend == "histogram"
    assert cloned.x_max_bins == 32
    assert np.isfinite(np.asarray(fitted.predict(X.head(12)), dtype=float)).all()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("row_subsampling_per_tree", 0.0),
        ("row_subsampling_per_tree", np.nan),
        ("col_subsample_per_node", 1.1),
        ("col_subsample_per_node", np.inf),
    ],
)
def test_flow_rejects_invalid_sampling_fraction(name, value):
    kwargs = {name: value}
    with pytest.raises(ValueError, match=rf"{name}.*\(0, 1\]"):
        FlowPartitionTreeRegressor(**kwargs)._build_backend()


def test_skpro_flow_fits_and_predicts_with_tree_sampling():
    X, y = _data(n=160, seed=22)
    model = FlowPartitionTreeRegressor(
        n_rounds=3,
        max_depth=2,
        row_subsampling_per_tree=0.7,
        row_subsampling_per_tree_with_replacement=False,
        col_subsample_per_node=1.0,
        max_candidate_split_points=16,
        random_state=9,
    ).fit(X, y)

    predictions = model.predict(X.head(8))
    assert len(predictions) == 8
    assert np.isfinite(np.asarray(predictions, dtype=float)).all()
