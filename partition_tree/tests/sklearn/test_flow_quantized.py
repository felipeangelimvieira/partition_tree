import copy
import pickle

import numpy as np
import pandas as pd
import pytest
from pyo3_partition_tree import TARGET_PREFIX, Domain
from sklearn.base import clone

from partitiontree.sklearn import FlowPartitionTreeRegressor


def estimator():
    return FlowPartitionTreeRegressor(
        n_rounds=2,
        n_members=1,
        random_state=19,
        dtype_overrides={"target": Domain.quantized_continuous(0.5)},
    )


def _data():
    x = np.arange(18, dtype=float).reshape(-1, 1)
    y = np.resize([-0.5, 0.0, 0.5], 18)
    return x, y


def _collapsed_validation_tail_data():
    x = np.arange(20, dtype=float).reshape(-1, 1)
    y = np.asarray(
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
        ]
    )
    return x, y


def _member_local_validation_data():
    x = np.asarray([((row * 37) % 241) / 240.0 for row in range(240)])
    y = np.asarray(
        [
            np.clip(
                (-1 if value < 1.0 / 3.0 else 0 if value < 2.0 / 3.0 else 1)
                + ((row * 13) % 3)
                - 1,
                -2,
                2,
            )
            * 0.5
            for row, value in enumerate(x)
        ]
    )
    return x.reshape(-1, 1), y


def test_quantized_configuration_is_cloneable():
    cloned = clone(estimator())
    assert (
        cloned.dtype_overrides["target"].__repr__()
        == estimator().dtype_overrides["target"].__repr__()
    )


def test_quantized_clone_owns_its_dtype_override_mapping():
    original = estimator()
    cloned = clone(original)

    original.dtype_overrides["target"] = Domain.continuous()

    assert cloned.dtype_overrides["target"].__repr__() == (
        "Domain.quantized_continuous(0.5)"
    )


def test_quantized_fit_exposes_metadata_and_vector_methods():
    x, y = _data()
    model = estimator().fit(x, y)

    assert model.target_kind_ == "quantized_continuous"
    assert model.quantized_resolution_ == 0.5
    mass = model.predict_pmf(x[:3], y[:3])
    pdf = model.predict_pdf(x[:3], y[:3])
    np.testing.assert_allclose(pdf * 0.5, mass)


def test_quantized_default_fits_nine_members_and_exposes_diagnostics():
    x, y = _data()
    model = FlowPartitionTreeRegressor(
        n_rounds=2,
        max_leaves=4,
        random_state=31,
        dtype_overrides={"target": Domain.quantized_continuous(0.5)},
    ).fit(x, y)

    assert model.n_members == 9
    assert model.n_members_ == 9
    assert len(model.member_layer_counts_) == 9
    assert len(model.learning_rates_) == 9
    assert len(model.validation_losses_) == 9
    assert np.isfinite(model.predict_pmf(x[:3], y[:3])).all()
    assert np.isfinite(model.predict_cdf(x[:3], y[:3])).all()
    assert np.isfinite(model.predict(x[:3])).all()

    restored = pickle.loads(pickle.dumps(model))


@pytest.mark.parametrize("criterion", ["mae", "crps"])
def test_quantized_validation_histories_are_finite_and_member_major(criterion):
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
        dtype_overrides={"target": Domain.quantized_continuous(0.5)},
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


def test_quantized_cdf_follows_lattice_representative_order():
    x, _ = _data()
    model = estimator().fit(*_data())
    representatives = np.array([0.5, -0.5, 0.0])
    identical_query_rows = np.repeat(x[[0]], len(representatives), axis=0)
    cdf = model.predict_cdf(identical_query_rows, representatives)

    assert cdf[0] >= cdf[2] >= cdf[1]


@pytest.mark.parametrize("base_cdf", ["marginal", "marginal_expanded", "affine"])
def test_quantized_predict_proba_returns_sparse_piecewise_distributions(base_cdf):
    x, y = _data()
    model = estimator().set_params(base_cdf=base_cdf).fit(x, y)

    distribution = model.predict_proba(x[:1])[0]

    assert set(distribution.mean()) == {"target"}
    assert sum(
        (high_index - low_index + 1) * mass
        for low_index, high_index, mass in distribution.quantized_mass_segments()
    ) == pytest.approx(1.0)


def test_continuous_predict_proba_returns_piecewise_distributions():
    x, y = _data()
    model = FlowPartitionTreeRegressor(
        n_rounds=2,
        n_members=1,
        random_state=19,
        base_cdf="marginal",
    ).fit(x, y)

    distribution = model.predict_proba(x[:1])[0]

    assert set(distribution.mean()) == {"target"}
    assert distribution.pdf_segments()


def test_failed_refit_preserves_fitted_wrapper_state():
    x = pd.DataFrame(
        {"group": ["left", "right"] * 9},
        index=pd.Index([f"train-{i}" for i in range(18)]),
    )
    y = pd.DataFrame(
        {"outcome": np.resize([-0.5, 0.0, 0.5], 18)},
        index=x.index,
    )
    model = FlowPartitionTreeRegressor(
        n_rounds=2,
        n_members=1,
        random_state=19,
        dtype_overrides={"outcome": Domain.quantized_continuous(0.5)},
    ).fit(x, y)
    query = x.iloc[:3]
    paired = y["outcome"].iloc[:3].to_numpy()
    backend = model.partition_tree_
    before_predictions = model.predict(query)
    before_pmf = model.predict_pmf(query, paired)
    before_distributions = model.predict_proba(query)
    before_segments = [
        distribution.quantized_mass_segments()
        for distribution in before_distributions
    ]
    before_schema = (model.n_features_in_, model.feature_names_in_.copy())
    before_target_columns = list(model._y_columns)
    before_categories = copy.deepcopy(model._categorical_metadata)
    before_target_metadata = (
        model.target_kind_,
        model.quantized_resolution_,
        model.quantized_domain_indices_,
        model.domain_,
    )

    model.set_params(
        dtype_overrides={"replacement": Domain.quantized_continuous(1.0)},
    )
    refit_x = pd.DataFrame(
        {"new_group": ["new", "other"], "extra": [0.0, 1.0]}
    )
    refit_y = pd.DataFrame({"replacement": [0.0, 1e30]})
    with pytest.raises(ValueError, match="outside the quantized i64 range"):
        model.fit(refit_x, refit_y)

    assert model.partition_tree_ is backend
    assert (model.n_features_in_, model.feature_names_in_.tolist()) == (
        before_schema[0],
        before_schema[1].tolist(),
    )
    assert model._y_columns == before_target_columns
    assert model._categorical_metadata == before_categories
    assert (
        model.target_kind_,
        model.quantized_resolution_,
        model.quantized_domain_indices_,
        model.domain_,
    ) == before_target_metadata
    np.testing.assert_array_equal(model.predict(query), before_predictions)
    np.testing.assert_array_equal(model.predict_pmf(query, paired), before_pmf)
    after_distributions = model.predict_proba(query)
    assert all(set(value.mean()) == {"outcome"} for value in after_distributions)
    assert [value.quantized_mass_segments() for value in after_distributions] == (
        before_segments
    )


def test_failed_first_fit_leaves_no_sklearn_fitted_attributes():
    model = FlowPartitionTreeRegressor(
        n_members=1,
        dtype_overrides={"outcome": Domain.quantized_continuous(1.0)},
    )
    x = pd.DataFrame({"feature": [0.0, 1.0]})
    y = pd.DataFrame({"outcome": [0.0, 1e30]})

    with pytest.raises(ValueError, match="outside the quantized i64 range"):
        model.fit(x, y)

    for attribute in (
        "partition_tree_",
        "target_kind_",
        "quantized_resolution_",
        "quantized_domain_indices_",
        "domain_",
        "_y_columns",
        "_categorical_metadata",
        "n_features_in_",
        "feature_names_in_",
    ):
        assert not hasattr(model, attribute), attribute


def test_sklearn_quantized_validation_extreme_is_inside_fitted_domain():
    model = FlowPartitionTreeRegressor(
        n_rounds=1,
        n_members=1,
        validation_fraction=0.4,
        boundaries_expansion_factor=0.0,
        random_state=31,
        dtype_overrides={"target": Domain.quantized_continuous(1.0)},
    )

    model.fit(*_collapsed_validation_tail_data())

    assert model.quantized_domain_indices_ == (-100, 1)
    assert len(model.validation_losses_) == 1
    assert np.isfinite(model.validation_losses_[0]).all()


def test_quantized_quantiles_are_lattice_representatives():
    x, y = _data()
    model = estimator().fit(x, y)
    quantiles = model.predict_quantiles(x[:3], [0.0, 0.5, 1.0])

    np.testing.assert_allclose(
        quantiles / model.quantized_resolution_,
        np.round(quantiles / model.quantized_resolution_),
        atol=1e-12,
    )


def test_repeated_values_stay_continuous_without_explicit_override():
    x, y = _data()
    model = FlowPartitionTreeRegressor(
        n_rounds=2,
        n_members=1,
        random_state=19,
    ).fit(x, y)

    assert model.target_kind_ == "continuous"
    np.testing.assert_allclose(model.predict_pmf(x[:3], y[:3]), 0.0)
    assert len(model.predict_proba(x[:3])) == 3


def test_continuous_refit_clears_quantized_fitted_metadata():
    x, y = _data()
    model = estimator().fit(x, y)

    model.set_params(dtype_overrides=None).fit(x, y)

    assert model.target_kind_ == "continuous"
    assert not hasattr(model, "quantized_resolution_")
    assert not hasattr(model, "quantized_domain_indices_")
    assert not hasattr(model, "domain_")


def test_quantized_named_target_override_is_resolved_before_backend_fit():
    x, y = _data()
    model = FlowPartitionTreeRegressor(
        n_rounds=2,
        n_members=1,
        random_state=19,
        dtype_overrides={"outcome": Domain.quantized_continuous(0.5)},
    ).fit(
        pd.DataFrame(x, columns=["feature"]),
        pd.DataFrame({"outcome": y}),
    )

    assert model.target_kind_ == "quantized_continuous"


def test_flow_valid_feature_only_override_remains_supported():
    x, y = _data()
    model = FlowPartitionTreeRegressor(
        n_rounds=2,
        n_members=1,
        dtype_overrides={"feature": Domain.continuous()},
    ).fit(pd.DataFrame(x, columns=["feature"]), y)

    assert model.target_kind_ == "continuous"


def test_flow_rejects_ambiguous_feature_target_override_name():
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


def test_flow_rejects_non_string_override_key_before_collision_guard():
    x = pd.DataFrame({1: np.arange(18, dtype=float)})
    y = pd.DataFrame({1: np.resize([-0.5, 0.0, 0.5], 18)})

    with pytest.raises(
        ValueError,
        match="explicit Domain dtype_overrides with string column names",
    ):
        FlowPartitionTreeRegressor(
            dtype_overrides={1: Domain.quantized_continuous(0.5)}
        ).fit(x, y)


def test_flow_canonical_target_name_selects_unnamed_target():
    x = pd.DataFrame({"target": np.arange(18, dtype=float) + 0.1})
    y = pd.Series(np.resize([-0.5, 0.0, 0.5], 18), name=None)
    target_column = TARGET_PREFIX + "target"

    model = FlowPartitionTreeRegressor(
        n_rounds=2,
        n_members=1,
        dtype_overrides={target_column: Domain.quantized_continuous(0.5)},
    ).fit(x, y)

    assert model.target_kind_ == "quantized_continuous"
    assert list(model.dtype_overrides) == [target_column]
    assert np.all(np.isfinite(model.predict(x.iloc[:2])))


def test_flow_feature_override_preserves_target_named_feature():
    x = pd.DataFrame({"target_outcome": np.arange(18, dtype=float)})
    y = pd.DataFrame({"outcome": np.resize([-0.5, 0.0, 0.5], 18)})

    model = FlowPartitionTreeRegressor(
        n_rounds=2,
        n_members=1,
        dtype_overrides={"target_outcome": Domain.quantized_continuous(0.5)},
    ).fit(x, y)

    assert model.target_kind_ == "continuous"
    assert np.all(np.isfinite(model.predict(x.iloc[:2])))


def test_flow_rejects_unknown_resolved_dtype_override_name():
    x, y = _data()

    with pytest.raises(
        ValueError,
        match=r"dtype_overrides\['typo'\] refers to an unknown prepared column",
    ):
        FlowPartitionTreeRegressor(
            dtype_overrides={"typo": Domain.quantized_continuous(0.5)}
        ).fit(x, y)


@pytest.mark.parametrize(
    "method", ["predict_log_prob", "predict_pdf", "predict_pmf", "predict_cdf"]
)
def test_paired_prediction_methods_require_one_value_per_query_row(method):
    x, y = _data()
    model = estimator().fit(x, y)

    with pytest.raises(ValueError, match="one value per query row"):
        getattr(model, method)(x[:2], y[:1])


def test_quantized_estimator_pickle_preserves_metadata_and_predictions():
    x, y = _data()
    model = estimator().set_params(n_members=3).fit(x, y)
    restored = pickle.loads(pickle.dumps(model))

    assert restored.n_members == 3
    assert restored.target_kind_ == model.target_kind_
    assert restored.quantized_resolution_ == model.quantized_resolution_
    assert restored.quantized_domain_indices_ == model.quantized_domain_indices_
    assert restored.domain_ == model.domain_
    np.testing.assert_allclose(
        restored.predict_pmf(x[:3], y[:3]), model.predict_pmf(x[:3], y[:3])
    )


def test_quantized_bootstrap_mixed_features_preserve_mixture_mean_across_workers():
    rng = np.random.default_rng(17)
    x = pd.DataFrame(
        {
            "value": rng.normal(size=320),
            "group": pd.Categorical(rng.choice(["a", "b", "c"], 320)),
        }
    )
    x.loc[::11, "value"] = np.nan
    y = 0.5 * (np.sign(x.value.fillna(0)) + (x.group == "b").astype(float))
    query = x.iloc[:12]
    model = estimator().set_params(
        n_members=3,
        n_jobs=1,
        row_subsampling_per_tree_with_replacement=True,
        x_max_bins=16,
    )
    model.fit(x, y.to_numpy())
    expected = model.predict(query)
    assert np.ptp(expected) > 0
    parallel = clone(model).set_params(n_jobs=4).fit(x, y.to_numpy())
    np.testing.assert_array_equal(parallel.predict(query), expected)
    mean = sum(
        value * parallel.predict_pmf(query, np.full(len(query), value))
        for value in np.unique(y)
    )
    np.testing.assert_allclose(mean, expected, atol=1e-12)
