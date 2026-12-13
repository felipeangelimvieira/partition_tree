import pickle

import numpy as np
import pandas as pd
import pytest

from partition_tree.skpro import (
    IntervalDistribution,
    PartitionForestRegressor,
    PartitionTreeRegressor,
)


class _LabeledIntervalDistribution(IntervalDistribution):
    __slots__ = ("label",)


def test_uniform_energy_is_expected_absolute_distance():
    observed = pd.DataFrame({"y": [-1., 0., 1., 2., 3.]})
    law = IntervalDistribution(
        [[(0., 2.)]] * len(observed),
        [[0.5]] * len(observed),
        index=observed.index,
        columns=observed.columns,
    )
    np.testing.assert_allclose(law.energy(observed)["y"], [2., 1., 0.5, 1., 2.])
    np.testing.assert_allclose(law.energy()["y"], 2 / 3)


@pytest.mark.parametrize(
    "estimator",
    [
        PartitionTreeRegressor(max_leaves=8, random_state=7),
        PartitionForestRegressor(n_estimators=3, max_leaves=8, random_state=7),
    ],
)
def test_labeled_interval_queries_scores_and_roundtrip(estimator):
    rng = np.random.default_rng(17)
    X = pd.DataFrame({"x": rng.normal(size=90)})
    y = pd.DataFrame({"response": X.x + rng.normal(size=90) * 0.2})
    estimator.fit(X, y)
    X = X.loc[[0, 8, 23]]
    observed = y.loc[X.index]
    forecast = estimator.predict_proba(X)
    rich = pickle.loads(pickle.dumps(estimator.predict_proba(X)))
    assert isinstance(forecast, IntervalDistribution)
    assert isinstance(rich, IntervalDistribution)
    for method, values in [("cdf", observed), ("pdf", observed), ("ppf", 0.65)]:
        actual = getattr(forecast, method)(values)
        pd.testing.assert_frame_equal(actual, getattr(rich, method)(values))
        assert actual.index.equals(X.index) and actual.columns.equals(y.columns)
    subset = forecast.iloc[[2, 0, 2]]
    np.testing.assert_allclose(subset.ppf(0.75), rich.ppf(0.75).iloc[[2, 0, 2]])
    pd.testing.assert_frame_equal(forecast.energy(observed), rich.energy(observed))
    pd.testing.assert_frame_equal(forecast.energy(), rich.energy())
    pd.testing.assert_frame_equal(forecast.var(), rich.var())


def test_quantile_crosses_a_gap_immediately_after_its_left_mass():
    law = IntervalDistribution([[(0.0, 1.0), (3.0, 4.0)]], [[0.5, 0.5]])
    assert law.ppf(0.5).iat[0, 0] == 1.0
    assert law.ppf(np.nextafter(0.5, 1.0)).iat[0, 0] == 3.0


def test_quantiles_follow_support_order_for_unsorted_intervals():
    law = IntervalDistribution(
        [[(3.0, 5.0, False, True), (0.0, 1.0, True, False)]], [[0.375, 0.25]]
    )
    probabilities = [0.0, 0.125, 0.25, np.nextafter(0.25, 1.0), 0.625, 1.0]

    quantiles = [law.ppf(p).iat[0, 0] for p in probabilities]

    np.testing.assert_array_equal(quantiles, [0.0, 0.5, 1.0, 3.0, 4.0, 5.0])


def test_permuting_intervals_preserves_the_quantile_at_a_gap():
    intervals = [(0.0, 1.0), (10.0, 11.0), (20.0, 21.0)]
    densities = [0.1, 0.2, 0.3]
    law = IntervalDistribution(
        [intervals, intervals[::-1]], [densities, densities[::-1]]
    )
    p = np.nextafter(1.0 / 6.0, 1.0)

    np.testing.assert_array_equal(law.ppf(p).to_numpy(), [[10.0], [10.0]])


def test_interval_quantile_inverts_the_cdf_at_a_gap():
    intervals = [(0.0, 1.0), (10.0, 11.0), (20.0, 21.0), (30.0, 31.0)]
    densities = [0.1, 0.2, 0.3, 0.2]
    law = IntervalDistribution(
        [intervals, intervals[::-1]], [densities, densities[::-1]]
    )

    gap_probability = law.cdf(21.0)
    np.testing.assert_array_equal(law.ppf(gap_probability).to_numpy(), [[21.0], [21.0]])
    assert gap_probability.iat[0, 0] == gap_probability.iat[1, 0]


@pytest.mark.parametrize(
    "distribution_type", [IntervalDistribution, _LabeledIntervalDistribution]
)
def test_restored_interval_distribution_derives_mass_in_support_order(distribution_type):
    law = distribution_type(
        [[(20.0, 21.0), (10.0, 11.0), (0.0, 1.0)]], [[0.3, 0.2, 0.1]]
    )
    law.label = "response"
    law._normalization_factor[0] = 0.6  # The total from summing in input order.

    restored = pickle.loads(pickle.dumps(law))

    assert restored.label == "response"
    assert restored.cdf(21.0).iat[0, 0] == 1.0
    assert restored.ppf(np.nextafter(1.0 / 6.0, 1.0)).iat[0, 0] == 10.0
