import numpy as np
import polars as pl
import pytest

import pyo3_partition_tree as pt


@pytest.mark.parametrize(
    "estimator, options",
    [
        (pt.PyPartitionTree, {}),
        (pt.PyPartitionForest, {"n_estimators": 2}),
        (pt.PyBalancingPartitionTree, {}),
        (pt.PyBalancingPartitionForest, {"n_estimators": 2}),
        (pt.PyFlowPartitionTree, {"n_rounds": 3, "n_members": 1, "base_cdf": "affine"}),
        (pt.PyFlowPartitionTree, {"n_rounds": 3, "n_members": 1, "base_cdf": "marginal"}),
        (
            pt.PyFlowPartitionTree,
            {"n_rounds": 3, "n_members": 1, "base_cdf": "marginal_expanded"},
        ),
    ],
)
def test_conditional_cdf_boundaries(estimator, options):
    x = pl.DataFrame({"x": [0.0, 1.0] * 16})
    y = pl.DataFrame({"y": [0.0, 1.0, 2.0, 3.0] * 8})
    model = estimator(max_depth=3, **options)
    model.fit(x, y, None)

    query = x.head(2)
    laws = model.predict_distribution(query)
    outside = [-1000.0, 1000.0]
    np.testing.assert_allclose(
        laws.cdf(pl.DataFrame({"y": outside})), [0.0, 1.0], atol=0.0
    )

    if isinstance(model, pt.PyFlowPartitionTree):
        np.testing.assert_array_equal(model.predict_cdf(query, outside), [0.0, 1.0])
        bounds = laws.quantile([0.0, 1.0])
        np.testing.assert_array_equal(laws.cdf(bounds), [0.0, 1.0])
        np.testing.assert_array_equal(
            model.predict_cdf(query, bounds.to_arrow()["y"].to_pylist()), [0.0, 1.0]
        )


@pytest.mark.parametrize(
    "bounds, padding, expected_mean",
    [
        ((8e307, 1.1e308), 0, 9.5e307),
        ((-1e308, 1e308), 0, 0.0),
        ((-1e308, 1e308), 0.1, 0.0),
    ],
)
def test_flow_mean_is_finite_for_large_uniform_bounds(bounds, padding, expected_mean):
    x = pl.DataFrame({"x": [0.0] * 16})
    y = pl.DataFrame({"y": list(bounds) * 8})
    model = pt.PyFlowPartitionTree(
        n_rounds=1,
        max_leaves=1,
        n_members=1,
        base_cdf="affine",
        boundaries_expansion_factor=padding,
    )
    model.fit(x, y, None)

    query = x.head(1)
    np.testing.assert_allclose(model.predict(query).to_arrow()["y"], [expected_mean])
    np.testing.assert_allclose(model.predict_distribution(query).mean(), [expected_mean])


def test_flow_marginal_queries_on_a_wide_negative_to_positive_interval():
    x = pl.DataFrame({"x": [0.0] * 18})
    y = pl.DataFrame({"y": [-1e308, 9e307, 1e308] * 6})
    model = pt.PyFlowPartitionTree(
        n_rounds=1, max_leaves=1, n_members=1, base_cdf="marginal"
    )
    model.fit(x, y, None)

    query = x.head(2)
    outcomes = [0.0, 8e307]
    laws = model.predict_distribution(query)
    np.testing.assert_allclose(laws.cdf(pl.DataFrame({"y": outcomes})), [5 / 19, 9 / 19])
    np.testing.assert_allclose(model.predict_cdf(query, outcomes), [5 / 19, 9 / 19])
    np.testing.assert_allclose(model.predict_pdf(query, outcomes), [0.25 / 9.5e307] * 2)
    np.testing.assert_allclose(model.predict(query).to_arrow()["y"], [4.5e307] * 2)
    np.testing.assert_allclose(laws.mean(), [4.5e307] * 2)

    segments = model.predict_proba(query)[0].pdf_segments()
    masses = [density * (high - low) for density, low, high in segments]
    assert all(mass > 0 for mass in masses)
    np.testing.assert_allclose(sum(masses), 1.0)


def test_flow_export_keeps_the_upper_endpoint_of_a_wide_marginal_support():
    x = pl.DataFrame({"x": [0.0] * 18})
    y = pl.DataFrame({"y": [-float(np.finfo(float).max), -1.7e308, 1e292] * 6})
    model = pt.PyFlowPartitionTree(
        n_rounds=1, max_leaves=1, n_members=1, base_cdf="marginal"
    )
    model.fit(x, y, None)

    segments = model.predict_proba(x.head(1))[0].pdf_segments()
    assert segments[-1][2] == 1e292


@pytest.mark.parametrize(
    "estimator, options",
    [
        (pt.PyPartitionTree, {}),
        (
            pt.PyPartitionForest,
            {
                "n_estimators": 2,
                "row_subsampling_per_tree": 1.0,
                "row_subsampling_per_tree_with_replacement": False,
            },
        ),
    ],
)
def test_integer_laws_accept_real_thresholds_with_integer_frame_metadata(estimator, options):
    x = pt.PTFrame.from_data({"x": [0.0] * 5})
    y = pt.PTFrame.from_data({"y": [-1, 0, 1, 2, 3]})
    model = estimator(max_leaves=1, boundaries_expansion_factor=0.0, **options)
    model.fit(x, y, None)
    queries = pt.PTFrame.from_data({"y": [-np.inf, -0.5, 0.0, 1.25, np.inf]}).with_field(
        "y", logical_dtype="integer", reference_measure="counting"
    )
    original = queries.to_arrow()
    laws = model.predict_distribution(x)
    np.testing.assert_allclose(laws.cdf(queries), [0.0, 0.2, 0.4, 0.6, 1.0])
    masses = [0.0, 0.0, 0.2, 0.0, 0.0]
    np.testing.assert_allclose(laws.probability_mass(queries), masses)
    np.testing.assert_allclose(model.predict_density(x, queries), masses)
    assert queries.to_arrow().equals(original, check_metadata=True)


@pytest.mark.parametrize("estimator, options", [
    (pt.PyPartitionTree, {}),
    (pt.PyPartitionForest, {
        "n_estimators": 2,
        "row_subsampling_per_tree": 1.0,
        "row_subsampling_per_tree_with_replacement": False,
    }),
])
def test_quantized_lattice_laws(estimator, options):
    x = pl.DataFrame({"x": [0.0] * 4})
    y = pl.DataFrame({"dose": [0.0, 0.5, 1.0, 1.5]})
    model = estimator(
        max_leaves=1,
        boundaries_expansion_factor=0.0,
        dtype_overrides={pt.TARGET_PREFIX + "dose": pt.Domain.quantized_continuous(0.5)},
        **options,
    )
    model.fit(x, y, None)
    law = model.predict_distribution(x)
    query = pt.PTFrame.from_data(y)
    np.testing.assert_allclose(law.probability_mass(query), [0.25] * 4)
    np.testing.assert_allclose(law.density(query), [0.5] * 4)
    np.testing.assert_allclose(law.cdf(query), [0.25, 0.5, 0.75, 1.0])
    np.testing.assert_allclose(law.take([3, 0, 3]).cdf(y[[3, 0, 3]]), [1.0, 0.25, 1.0])
