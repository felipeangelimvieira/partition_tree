"""Labeled forecast selection follows pandas row and column selection."""

import numpy as np
import pandas as pd
import pytest

from partition_tree import skpro
from partition_tree.skpro.distribution import IntervalDistribution
from partition_tree.skpro.quantized_distribution import QuantizedDistribution
from pyo3_partition_tree import PyQuantizedDistributionBatch


@pytest.fixture(params=["interval", "tree", "forest", "quantized"])
def law(request):
    index = pd.Index(["a", "b", "c"])
    columns = pd.Index(["outcome"])
    if request.param == "interval":
        return IntervalDistribution(
            [[(0., 2.)], [(10., 12.)], [(20., 22.)]], [[.5]] * 3,
            index=index, columns=columns,
        )
    if request.param == "quantized":
        batch = PyQuantizedDistributionBatch.from_arrays(
            1., (0, 2), np.arange(0, 10, 3, dtype=np.uintp),
            np.tile(np.arange(3, dtype=np.int64), 3),
            np.tile(np.arange(3, dtype=np.int64), 3),
            np.asarray([.8, .1, .1, .1, .8, .1, .1, .1, .8]),
        )
        return QuantizedDistribution(batch, 1., index=index, columns=columns)
    X = pd.DataFrame({"x": np.repeat([0., 1., 2.], 8)})
    y = pd.DataFrame({"outcome": np.repeat([1., 11., 21.], 8) + np.tile([-1., 1.], 12)})
    params = {"max_leaves": 12, "dtype_overrides": None, "random_state": 7}
    estimator = skpro.PartitionTreeRegressor
    if request.param == "forest":
        estimator = skpro.PartitionForestRegressor
        params.update(n_estimators=2)
    return estimator(**params).fit(X, y).predict_proba(
        pd.DataFrame({"x": [0., 1., 2.]}, index=index)
    )


@pytest.mark.parametrize("materialize", [False, True])
@pytest.mark.parametrize("selector", [
    [True, False, True], np.array([False, True, False]),
    pd.array([True, pd.NA, True], dtype="boolean"),
    [False, False, False], [True, True, True],
    [2, 0, 2], [-1, 0], slice(None, None, -1), slice(1, 3), [],
])
def test_distribution_rows_follow_pandas(law, materialize, selector):
    expected = law.cdf(1.)
    if materialize:
        law.var()

    actual = law.iloc[selector].cdf(1.)

    pd.testing.assert_frame_equal(actual, expected.iloc[selector])


@pytest.mark.parametrize("selector", [[True], np.array([True]), slice(None), [0]])
def test_distribution_columns_follow_pandas(law, selector):
    expected = law.cdf(1.)
    pd.testing.assert_frame_equal(law.iloc[:, selector].cdf(1.), expected.iloc[:, selector])


@pytest.mark.parametrize("lookup", ["at", "iat"])
def test_single_cell_selection_is_a_scalar_law(law, lookup):
    row, column = ("b", "outcome") if lookup == "at" else (np.int64(1), np.int64(0))
    expected_mean = law.mean().iloc[1, 0]
    expected_cdf = law.cdf(1.).iloc[1, 0]
    scalar = getattr(law, lookup)[row, column]

    assert scalar.shape == ()
    assert scalar.index is None
    assert scalar.columns is None
    assert scalar.mean() == pytest.approx(expected_mean)
    assert scalar.cdf(1.) == pytest.approx(expected_cdf)
    assert scalar.ppf(.5) == pytest.approx(law.ppf(.5).iloc[1, 0])
    assert scalar.pdf(1.) == pytest.approx(law.pdf(1.).iloc[1, 0])
    assert scalar.var() == pytest.approx(law.var().iloc[1, 0])
    assert scalar.energy(1.) == pytest.approx(law.energy(1.).iloc[1, 0])


def test_scalar_interval_plot_displays_its_density():
    plt = pytest.importorskip("matplotlib.pyplot")
    law = IntervalDistribution([[(0., 2.)]], [[.5]]).iat[0, 0]
    fig, ax = plt.subplots()
    try:
        assert law.plot(ax=ax) is ax
        assert len(ax.patches) == 1
        assert ax.patches[0].get_width() == 2.
        assert ax.patches[0].get_height() == .5
    finally:
        plt.close(fig)
