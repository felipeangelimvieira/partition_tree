"""Quantized-output integration tests for the skpro Flow wrapper."""

import copy
import pickle

import numpy as np
import pandas as pd
import pytest
from pyo3_partition_tree import Domain

from partition_tree.skpro import (
    FlowPartitionTreeRegressor,
    IntervalDistribution,
    QuantizedDistribution,
)


def _data():
    x = pd.DataFrame({"x": np.arange(18, dtype=float)})
    y = pd.Series(np.resize([-0.5, 0.0, 0.5], 18), name="y")
    return x, y


def _collapsed_validation_tail_data():
    x = pd.DataFrame({"x": np.arange(20, dtype=float)})
    y = pd.Series(
        [
            0.0,
            -100.0,
            1.0,
            -100.0,
            0.0,
            1.0,
            -100.0,
            1.0,
            -100.0,
            1.0,
            0.0,
            -100.0,
            1.0,
            0.0,
            -100.0,
            0.0,
            1.0,
            -100.0,
            -100.0,
            0.0,
        ],
        name="y",
    )
    return x, y


def _member_local_validation_data():
    values = np.asarray([((row * 37) % 241) / 240.0 for row in range(240)])
    outcomes = np.asarray(
        [
            np.clip(
                (-1 if value < 1.0 / 3.0 else 0 if value < 2.0 / 3.0 else 1)
                + ((row * 13) % 3)
                - 1,
                -2,
                2,
            )
            * 0.5
            for row, value in enumerate(values)
        ]
    )
    return pd.DataFrame({"x": values}), pd.Series(outcomes, name="y")


def _quantized_model():
    return FlowPartitionTreeRegressor(
        n_rounds=2,
        n_members=1,
        random_state=23,
        dtype_overrides={"y": Domain.quantized_continuous(0.5)},
    )


def test_skpro_quantized_default_fits_nine_members_and_normalizes():
    x, y = _data()
    model = FlowPartitionTreeRegressor(
        n_rounds=2,
        max_leaves=4,
        random_state=37,
        dtype_overrides={"y": Domain.quantized_continuous(0.5)},
    ).fit(x, y)

    assert model.n_members == 9
    assert model.n_members_ == 9
    raw_rows = model.partition_tree_.predict_proba(model._features(x.iloc[:3]))
    for raw in raw_rows:
        total = sum(
            (high - low + 1) * atom_mass
            for low, high, atom_mass in raw.quantized_mass_segments()
        )
        assert total == pytest.approx(1.0, abs=1e-12)

    restored = pickle.loads(pickle.dumps(model))


@pytest.mark.parametrize("criterion", ["mae", "crps"])
def test_skpro_quantized_validation_histories_are_finite_and_member_major(criterion):
    x, y = _member_local_validation_data()
    model = FlowPartitionTreeRegressor(
        n_rounds=24,
        learning_rate=0.8,
        n_members=5,
        base_cdf="marginal",
        boundaries_expansion_factor=0.0,
        max_depth=2,
        max_leaves=4,
        validation_fraction=0.3,
        validation_criterion=criterion,
        early_stopping_rounds=2,
        min_samples_split=2.0,
        random_state=2026,
        dtype_overrides={"y": Domain.quantized_continuous(0.5)},
    ).fit(x, y)

    assert model.partition_tree_.validation_criterion == criterion
    assert len(model.validation_losses_) == len(model.member_layer_counts_) == 5
    assert len(set(model.member_layer_counts_)) > 1
    assert all(
        np.argmin(losses) + 1 == count
        and len(losses) == min(model.n_rounds, count + model.early_stopping_rounds)
        and np.isfinite(losses).all()
        and np.all(np.asarray(losses) >= 0.0)
        for losses, count in zip(
            model.validation_losses_, model.member_layer_counts_
        )
    )


def test_skpro_failed_refit_preserves_fitted_wrapper_state():
    x = pd.DataFrame(
        {"group": pd.Categorical(["left", "right"] * 9)},
        index=pd.Index([f"train-{i}" for i in range(18)]),
    )
    y = pd.DataFrame(
        {"outcome": np.resize([-0.5, 0.0, 0.5], 18)},
        index=x.index,
    )
    model = FlowPartitionTreeRegressor(
        n_rounds=2,
        n_members=1,
        random_state=23,
        dtype_overrides={"outcome": Domain.quantized_continuous(0.5)},
    ).fit(x, y)
    query = x.iloc[:3]
    outcomes = pd.DataFrame(
        {"outcome": y["outcome"].iloc[:3].to_numpy()}, index=query.index
    )
    backend = model.partition_tree_
    before_predictions = model.predict(query)
    before_distribution = model.predict_proba(query)
    before_pmf = before_distribution.pmf(outcomes)
    before_x_metadata = copy.deepcopy(model._X_metadata)
    before_y_metadata = copy.deepcopy(model._y_metadata)
    before_target_columns = list(model._y_columns)
    before_categories = copy.deepcopy(model._categorical_metadata)
    before_target_metadata = (
        model.target_kind_,
        model.quantized_resolution_,
        model.quantized_domain_indices_,
        model.domain_,
    )

    model.dtype_overrides = {
        "outcome": Domain.quantized_continuous(1.0)
    }
    refit_x = pd.DataFrame(
        {"group": pd.Categorical(["new", "other"])}
    )
    refit_y = pd.DataFrame({"outcome": [0.0, 1e30]})
    with pytest.raises(ValueError, match="outside the quantized i64 range"):
        model.fit(refit_x, refit_y)

    assert model.partition_tree_ is backend
    assert model._X_metadata == before_x_metadata
    assert model._y_metadata == before_y_metadata
    assert model._y_columns == before_target_columns
    assert model._categorical_metadata == before_categories
    assert (
        model.target_kind_,
        model.quantized_resolution_,
        model.quantized_domain_indices_,
        model.domain_,
    ) == before_target_metadata
    pd.testing.assert_frame_equal(model.predict(query), before_predictions)
    after_distribution = model.predict_proba(query)
    assert type(after_distribution) is QuantizedDistribution
    pd.testing.assert_frame_equal(after_distribution.pmf(outcomes), before_pmf)


def test_skpro_failed_first_fit_leaves_estimator_unfitted():
    model = FlowPartitionTreeRegressor(
        n_members=1,
        dtype_overrides={"outcome": Domain.quantized_continuous(1.0)},
    )
    x = pd.DataFrame({"feature": [0.0, 1.0]})
    y = pd.DataFrame({"outcome": [0.0, 1e30]})

    with pytest.raises(ValueError, match="outside the quantized i64 range"):
        model.fit(x, y)

    assert not model.is_fitted
    for attribute in (
        "partition_tree_",
        "target_kind_",
        "quantized_resolution_",
        "quantized_domain_indices_",
        "domain_",
        "_y_columns",
        "_categorical_metadata",
        "_X_metadata",
        "_y_metadata",
    ):
        assert not hasattr(model, attribute), attribute


def test_skpro_quantized_validation_extreme_is_inside_fitted_domain():
    model = FlowPartitionTreeRegressor(
        n_rounds=1,
        n_members=1,
        validation_fraction=0.4,
        boundaries_expansion_factor=0.0,
        random_state=31,
        dtype_overrides={"y": Domain.quantized_continuous(1.0)},
    )

    model.fit(*_collapsed_validation_tail_data())

    assert model.quantized_domain_indices_ == (-100, 1)
    assert len(model.validation_losses_) == 1
    assert np.isfinite(model.validation_losses_[0]).all()


def test_skpro_quantized_flow_returns_quantized_distribution():
    x, y = _data()
    distribution = _quantized_model().fit(x, y).predict_proba(x.iloc[:4])

    assert isinstance(distribution, QuantizedDistribution)
    np.testing.assert_allclose(
        distribution.pmf(y.iloc[:4]).to_numpy().reshape(-1),
        distribution.pdf(y.iloc[:4]).to_numpy().reshape(-1) * 0.5,
    )


def test_skpro_quantized_flow_uses_one_packed_batch():
    x, y = _data()
    query = x.iloc[:4]
    model = _quantized_model().fit(x, y)

    distribution = model.predict_proba(query)

    assert isinstance(distribution, QuantizedDistribution)
    assert distribution.rust_distributions.n_rows == len(query)
    assert distribution.rust_distributions.nbytes < 256 * 1024
    values = pd.DataFrame({"y": [-0.5, 0.0, 0.5, 0.0]}, index=query.index)
    np.testing.assert_allclose(
        distribution.pmf(values).to_numpy().reshape(-1),
        model.predict_pmf(query, values["y"]),
    )


def test_skpro_quantized_flow_mean_and_ppf_match_backend():
    x, _ = _data()
    model = _quantized_model().fit(*_data())
    query = x.iloc[:3]
    distribution = model.predict_proba(query)
    probabilities = pd.DataFrame({"y": [0.1, 0.5, 0.9]}, index=query.index)

    np.testing.assert_allclose(
        distribution.mean().to_numpy().reshape(-1),
        model.partition_tree_.predict(model._features(query)).to_arrow().column(0).to_numpy(),
    )
    np.testing.assert_allclose(
        distribution.ppf(probabilities).to_numpy().reshape(-1),
        np.asarray(
            model.partition_tree_.predict_quantile_pairs(
                model._features(query), probabilities["y"].tolist()
            )
        ),
    )


def test_skpro_quantized_flow_distribution_subset_preserves_query_index():
    x, _ = _data()
    query = x.iloc[:3].copy()
    query.index = pd.Index(["first", "second", "third"])
    distribution = _quantized_model().fit(*_data()).predict_proba(query)

    subset = distribution.iloc[[2, 0]]
    assert isinstance(subset, QuantizedDistribution)
    assert subset.index.tolist() == ["third", "first"]
    assert subset.columns.tolist() == ["y"]
    values = pd.DataFrame({"y": [0.5, -0.5]}, index=subset.index)
    np.testing.assert_allclose(
        subset.cdf(values).to_numpy().reshape(-1),
        distribution.cdf(pd.DataFrame({"y": [-0.5, 0.0, 0.5]}, index=query.index))
        .iloc[[2, 0], 0]
        .to_numpy(),
    )


def test_skpro_quantized_flow_estimator_pickle_preserves_domain_metadata():
    x, y = _data()
    restored = pickle.loads(
        pickle.dumps(_quantized_model().set_params(n_members=3).fit(x, y))
    )

    assert restored.n_members == 3
    assert restored.dtype_overrides["y"].kind == "quantized_continuous"
    assert restored.dtype_overrides["y"].resolution == pytest.approx(0.5)
    assert restored.target_kind_ == "quantized_continuous"
    assert isinstance(restored.predict_proba(x.iloc[:2]), QuantizedDistribution)


def test_skpro_quantized_flow_clone_copies_override_mapping():
    configured = _quantized_model()
    cloned = configured.clone()

    assert cloned.dtype_overrides is not configured.dtype_overrides
    assert cloned.dtype_overrides["y"].kind == "quantized_continuous"
    assert cloned.dtype_overrides["y"].resolution == pytest.approx(0.5)


def test_skpro_quantized_named_target_override_is_resolved_before_backend_fit():
    x, y = _data()
    model = FlowPartitionTreeRegressor(
        n_rounds=2,
        n_members=1,
        random_state=23,
        dtype_overrides={"outcome": Domain.quantized_continuous(0.5)},
    ).fit(x, pd.DataFrame({"outcome": y}))

    assert model.target_kind_ == "quantized_continuous"


def test_skpro_flow_valid_feature_only_override_remains_supported():
    x, y = _data()
    model = FlowPartitionTreeRegressor(
        n_rounds=2,
        n_members=1,
        dtype_overrides={"x": Domain.continuous()},
    ).fit(x, y)

    assert model.target_kind_ == "continuous"


def test_skpro_flow_rejects_ambiguous_feature_target_override_name():
    x = pd.DataFrame({"outcome": np.arange(18, dtype=float)})
    y = pd.DataFrame({"outcome": np.resize([-0.5, 0.0, 0.5], 18)})

    with pytest.raises(
        ValueError,
        match=(
            r"dtype_overrides\['outcome'\] refers to both a feature and target; "
            r"rename or disambiguate one column"
        ),
    ):
        FlowPartitionTreeRegressor(
            dtype_overrides={"outcome": Domain.quantized_continuous(0.5)}
        ).fit(x, y)


def test_skpro_flow_rejects_non_string_override_key_before_collision_guard():
    x = pd.DataFrame({1: np.arange(18, dtype=float)})
    y = pd.DataFrame({1: np.resize([-0.5, 0.0, 0.5], 18)})

    with pytest.raises(
        ValueError,
        match="explicit Domain dtype_overrides with string column names",
    ):
        FlowPartitionTreeRegressor(
            dtype_overrides={1: Domain.quantized_continuous(0.5)}
        ).fit(x, y)


def test_skpro_flow_canonical_target_alias_selects_unnamed_target_only():
    x = pd.DataFrame({"target": np.arange(18, dtype=float) + 0.1})
    y = pd.Series(np.resize([-0.5, 0.0, 0.5], 18), name=None)

    model = FlowPartitionTreeRegressor(
        n_rounds=2,
        n_members=1,
        dtype_overrides={"target": Domain.quantized_continuous(0.5)},
    ).fit(x, y)

    assert model.target_kind_ == "quantized_continuous"
    assert list(model.dtype_overrides) == ["target"]
    prediction = model.predict(x.iloc[:2])
    assert isinstance(prediction, pd.Series)
    assert prediction.name is None


def test_skpro_flow_canonical_target_alias_ignores_feature_named_zero():
    x = pd.DataFrame({"0": np.arange(18, dtype=float) + 0.1})
    y = pd.Series(np.resize([-0.5, 0.0, 0.5], 18), name=None)

    model = FlowPartitionTreeRegressor(
        n_rounds=2,
        n_members=1,
        dtype_overrides={"target": Domain.quantized_continuous(0.5)},
    ).fit(x, y)

    assert model.target_kind_ == "quantized_continuous"
    assert list(model.dtype_overrides) == ["target"]


def test_skpro_flow_feature_override_preserves_target_named_feature():
    x = pd.DataFrame({"target_outcome": np.arange(18, dtype=float)})
    y = pd.DataFrame({"outcome": np.resize([-0.5, 0.0, 0.5], 18)})

    model = FlowPartitionTreeRegressor(
        n_rounds=2,
        n_members=1,
        dtype_overrides={"target_outcome": Domain.quantized_continuous(0.5)},
    ).fit(x, y)

    assert model.target_kind_ == "continuous"
    assert np.all(np.isfinite(model.predict(x.iloc[:2])))


def test_skpro_flow_rejects_unknown_resolved_dtype_override_name():
    x, y = _data()

    with pytest.raises(
        ValueError,
        match=r"dtype_overrides\['typo'\] refers to an unknown prepared column",
    ):
        FlowPartitionTreeRegressor(
            dtype_overrides={"typo": Domain.quantized_continuous(0.5)}
        ).fit(x, y)


@pytest.mark.parametrize(
    "dtype_overrides",
    [
        {1: Domain.quantized_continuous(0.5)},
        {"y": "continuous"},
    ],
)
def test_skpro_flow_rejects_invalid_explicit_dtype_overrides(dtype_overrides):
    x, y = _data()
    with pytest.raises(ValueError, match="explicit Domain dtype_overrides"):
        FlowPartitionTreeRegressor(dtype_overrides=dtype_overrides).fit(x, y)


def test_skpro_flow_repeated_values_remain_continuous_without_override():
    x, y = _data()
    model = FlowPartitionTreeRegressor(
        n_rounds=2, n_members=1, random_state=23
    ).fit(x, y)

    assert model.target_kind_ == "continuous"
    assert isinstance(model.predict_proba(x.iloc[:2]), IntervalDistribution)


def test_skpro_flow_continuous_refit_clears_quantized_fitted_metadata():
    x, y = _data()
    model = _quantized_model().fit(x, y)

    model.set_params(dtype_overrides=None).fit(x, y)

    assert model.target_kind_ == "continuous"
    assert not hasattr(model, "quantized_resolution_")
    assert not hasattr(model, "quantized_domain_indices_")
    assert not hasattr(model, "domain_")
