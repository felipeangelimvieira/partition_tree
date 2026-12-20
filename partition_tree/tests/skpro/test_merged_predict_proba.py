"""Correctness tests for the Rust-merged ``predict_proba`` path."""

import numpy as np
import pandas as pd
import pytest
from pyo3_partition_tree import Domain
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split

from partitiontree.skpro.distribution import IntervalDistribution
from partitiontree.skpro.partition_tree import PartitionForestRegressor


@pytest.fixture(scope="module")
def fitted_forest_and_data():
    X, y = make_regression(n_samples=300, n_features=5, noise=0.5, random_state=42)
    X_train, X_test, y_train, _ = train_test_split(X, y, test_size=0.4, random_state=0)
    model = PartitionForestRegressor(
        n_estimators=10,
        max_leaves=20,
        max_depth=4,
        random_state=7,
    )
    model.fit(
        pd.DataFrame(X_train, columns=[f"f{i}" for i in range(5)]),
        pd.DataFrame({"y": y_train}),
    )
    X_test_df = pd.DataFrame(X_test, columns=[f"f{i}" for i in range(5)])
    return model, X_test_df


def test_predict_proba_returns_interval_distribution(fitted_forest_and_data):
    model, X_test_df = fitted_forest_and_data
    dist = model.predict_proba(X_test_df)
    assert isinstance(dist, IntervalDistribution)


def test_predict_proba_has_correct_number_of_instances(fitted_forest_and_data):
    model, X_test_df = fitted_forest_and_data
    dist = model.predict_proba(X_test_df)
    assert len(dist.index) == len(X_test_df)


def test_intervals_are_sorted_and_non_overlapping(fitted_forest_and_data):
    model, X_test_df = fitted_forest_and_data
    dist = model.predict_proba(X_test_df)
    for i, intervals in enumerate(dist._intervals):
        for j in range(len(intervals) - 1):
            assert intervals[j].high <= intervals[j + 1].low, (
                f"Instance {i}: intervals not sorted/disjoint at j={j}: "
                f"{intervals[j]} vs {intervals[j+1]}"
            )


def test_pdf_integrates_to_one(fitted_forest_and_data):
    """Normalized densities × widths should sum to 1 for every instance."""
    model, X_test_df = fitted_forest_and_data
    dist = model.predict_proba(X_test_df)
    for i in range(len(dist.index)):
        intervals = dist._intervals[i]
        densities = dist.pdf_values[i]
        norm = dist._normalization_factor[i]
        if norm <= 0:
            continue
        total = sum(
            float(d) * (iv.high - iv.low) / norm for d, iv in zip(densities, intervals)
        )
        assert abs(total - 1.0) < 1e-8, f"Instance {i}: integral={total}"


def test_quantized_forest_predict_proba_is_nonempty_and_normalized():
    X = pd.DataFrame({"x": np.linspace(0.0, 1.0, 24)})
    y = pd.DataFrame({"y": np.resize([-0.5, 0.0, 0.5, 1.0], len(X))})
    model = PartitionForestRegressor(
        n_estimators=3,
        max_leaves=7,
        max_depth=4,
        boundaries_expansion_factor=0.0,
        random_state=7,
        dtype_overrides={"y": Domain.quantized_continuous(0.5)},
    ).fit(X, y)

    dist = model.predict_proba(X.head(4))

    assert all(dist._intervals)
    assert np.asarray(dist._normalization_factor) == pytest.approx(np.ones(4))
    assert np.all(dist.pdf(dist.mean()).to_numpy() > 0.0)


def test_quantized_forest_preserves_bins_smaller_than_legacy_merge_epsilon():
    resolution = 1e-13
    X = pd.DataFrame({"x": np.linspace(0.0, 1.0, 24)})
    y = pd.DataFrame(
        {"y": np.resize([-resolution, 0.0, resolution, 2.0 * resolution], len(X))}
    )
    model = PartitionForestRegressor(
        n_estimators=3,
        max_leaves=7,
        max_depth=4,
        boundaries_expansion_factor=0.0,
        random_state=7,
        dtype_overrides={"y": Domain.quantized_continuous(resolution)},
    ).fit(X, y)

    dist = model.predict_proba(X.head(4))

    assert all(dist._intervals)
    assert np.asarray(dist._normalization_factor) == pytest.approx(np.ones(4))
    assert np.all(dist.pdf(dist.mean()).to_numpy() > 0.0)


def test_quantized_forest_averages_tiny_finite_densities_without_overflow():
    resolution = 1e-308
    X = pd.DataFrame({"x": np.linspace(0.0, 1.0, 24)})
    y = pd.DataFrame({"y": np.resize([0.0, resolution / 8], len(X))})
    model = PartitionForestRegressor(
        n_estimators=3,
        max_leaves=1,
        max_depth=1,
        boundaries_expansion_factor=0.0,
        random_state=7,
        dtype_overrides={"y": Domain.quantized_continuous(resolution)},
    ).fit(X, y)

    dist = model.predict_proba(X.head(1))
    mean = dist.mean()

    assert dist._intervals[0]
    assert np.isfinite(dist.pdf_values[0]).all()
    assert np.asarray(dist._normalization_factor) == pytest.approx(np.ones(1))
    assert np.isfinite(mean.to_numpy()).all()
    assert np.all(dist.pdf(mean).to_numpy() > 0.0)


def test_quantized_forest_moments_are_stable_at_large_offsets():
    representative = 1_000_000_000_000_000.0
    X = pd.DataFrame({"x": np.linspace(0.0, 1.0, 24)})
    y = pd.DataFrame(
        {"y": np.resize([representative, np.nextafter(representative, np.inf)], len(X))}
    )
    model = PartitionForestRegressor(
        n_estimators=3,
        max_leaves=1,
        max_depth=1,
        boundaries_expansion_factor=0.0,
        random_state=7,
        dtype_overrides={"y": Domain.quantized_continuous(1.0)},
    ).fit(X, y)

    dist = model.predict_proba(X.head(1))
    interval = dist._intervals[0][0]
    mean = float(dist.mean().iloc[0, 0])
    variance = float(dist.var().iloc[0, 0])

    assert interval.low <= mean <= interval.high
    assert abs(mean - representative) <= 0.125
    assert variance == pytest.approx(1.0 / 12.0, abs=1e-12)
    assert float(dist.pdf(pd.DataFrame({"y": [mean]})).iloc[0, 0]) > 0.0


def test_interval_moments_anchor_multiple_large_offset_segments():
    base = 1_000_000_000_000_000.0
    width = 0.125
    dist = IntervalDistribution(
        [[(base, base + width), (base + width, base + 2.0 * width)]],
        [[3.0, 0.1]],
    )

    mean = float(dist.mean().iloc[0, 0])
    variance = float(dist.var().iloc[0, 0])

    masses = np.asarray([3.0 * width, 0.1 * width])
    weights = masses / masses.sum()
    represented_midpoints = np.asarray([base, base + 2.0 * width])
    anchor = represented_midpoints[1]
    expected_mean = anchor + np.sum(weights * (represented_midpoints - anchor))
    expected_variance = np.sum(
        weights * ((represented_midpoints - expected_mean) ** 2 + width**2 / 12.0)
    )

    assert base <= mean <= base + 2.0 * width
    assert mean == expected_mean
    assert variance == pytest.approx(expected_variance, abs=1e-15)


def test_interval_mean_falls_back_when_anchored_offsets_overflow():
    negative_0 = -1.7e308
    negative_1 = np.nextafter(negative_0, np.inf)
    negative_2 = np.nextafter(negative_1, np.inf)
    positive_0 = 1.7e308
    positive_1 = np.nextafter(positive_0, np.inf)
    intervals = [
        (negative_0, negative_1),
        (negative_1, negative_2),
        (positive_0, positive_1),
    ]
    desired_masses = np.asarray([0.33, 0.33, 0.34])
    widths = np.asarray([high - low for low, high in intervals])
    dist = IntervalDistribution(
        [intervals],
        [[mass / width for mass, width in zip(desired_masses, widths)]],
    )

    represented_midpoints = np.asarray(
        [low + 0.5 * (high - low) for low, high in intervals]
    )
    actual_masses = np.asarray(dist._mass[0])
    scale = np.max(np.abs(represented_midpoints))
    expected_mean = scale * np.sum(
        (actual_masses / actual_masses.sum()) * (represented_midpoints / scale)
    )

    mean = float(dist.mean().iloc[0, 0])
    variance = float(dist.var().iloc[0, 0])

    assert np.isfinite(mean)
    assert mean == pytest.approx(expected_mean, rel=1e-15)
    assert represented_midpoints.min() <= mean <= represented_midpoints.max()
    assert np.isinf(variance)


def test_quantized_forest_reports_unrepresentable_physical_segments():
    low_idx = 9_000_000_000_000_001
    high_idx = low_idx + 128
    resolution = 0.5
    X = pd.DataFrame({"x": np.linspace(0.0, 1.0, 24)})
    y = pd.DataFrame(
        {
            "y": np.resize(
                [low_idx * resolution, high_idx * resolution], len(X)
            )
        }
    )
    model = PartitionForestRegressor(
        n_estimators=3,
        max_leaves=3,
        max_depth=2,
        boundaries_expansion_factor=0.0,
        random_state=7,
        dtype_overrides={"y": Domain.quantized_continuous(resolution)},
    ).fit(X, y)

    with pytest.raises(ValueError, match="quantized_mass_segments"):
        model.predict_proba(X.head(1))


def test_merged_density_equals_average_of_covering_trees(fitted_forest_and_data):
    """Merged density at a point equals mean of per-tree densities covering it.

    Each sample maps to exactly one leaf per tree, so the merged piecewise
    density on a sub-interval must be ``(1/n_trees) * Σ_t density_t`` over the
    trees whose leaf covers that sub-interval.
    """
    model, X_test_df = fitted_forest_and_data
    dist = model.predict_proba(X_test_df)

    forest = model.core_._snapshot.backend
    import polars as pl

    X_pol = pl.DataFrame(X_test_df.astype(np.float64))
    per_tree = forest.predict_trees_proba(X_pol)
    n_trees = len(per_tree)

    rng = np.random.default_rng(0)
    n_check = min(15, len(X_test_df))
    for i in rng.choice(len(X_test_df), size=n_check, replace=False):
        intervals = dist._intervals[i]
        if not intervals:
            continue
        seg_idx = int(rng.integers(len(intervals)))
        iv = intervals[seg_idx]
        mid = 0.5 * (iv.low + iv.high)

        expected = 0.0
        for t in range(n_trees):
            for density, low, high in per_tree[t][i].pdf_segments():
                if low <= mid < high or (mid == high):
                    expected += float(density)
                    break
        expected /= n_trees

        merged_density = float(dist.pdf_values[i][seg_idx])
        assert abs(merged_density - expected) < 1e-6, (
            f"Instance {i}: merged density {merged_density} != "
            f"average-of-covering-trees {expected}"
        )
