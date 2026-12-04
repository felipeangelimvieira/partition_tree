import pickle

import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.base import clone

from partition_tree.skcausal import BalancingPartitionForestDensity
from test_mutual_information_normalization import membership


@pytest.mark.parametrize("mean", ["arithmetic", "geometric", "harmonic"])
@pytest.mark.parametrize("categorical", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_forest_xy_normalizes_final_weights(mean, categorical, weighted):
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"x": rng.normal(size=80)})
    values = X.x + rng.normal(size=len(X))
    t = pd.DataFrame({"t": pd.Categorical(np.where(values > 0, "yes", "no"))
                      if categorical else values})
    raw = BalancingPartitionForestDensity(
        n_estimators=3, max_leaves=8, min_samples_xy=2, min_samples_x=2,
        row_subsampling_per_tree=1.0, random_state=7, mean=mean, normalization="none",
    ).fit(X, t)
    model = clone(raw).set_params(normalization="xy").fit(X, t)
    xp, tp = raw._prepare_prediction_frames(X, t)
    weights = np.arange(len(X), dtype=float) if weighted else np.ones(len(X))
    if weighted:
        for estimator in (raw, model):
            estimator.estimator_.fit(xp, tp, pl.DataFrame({"sample_weights": weights}))
    raw_ratio = raw.predict_density(X, t).ravel()
    ratio = model.predict_density(X, t).ravel()
    assert np.average(1 / ratio, weights=weights) == pytest.approx(1.0)
    np.testing.assert_allclose(ratio / raw_ratio, np.average(1 / raw_ratio, weights=weights))
    np.testing.assert_allclose(model.predict_density(X.iloc[:1], t.iloc[:1]).ravel(), ratio[:1])
    for i, distribution in enumerate(model.predict_proba(X)):
        cells = distribution.cells()
        matched = membership(cells, tp.slice(i, 1)).ravel()
        actual = sum(cell["normalized_ratio"] for cell, keep in zip(cells, matched) if keep)
        assert actual == pytest.approx(ratio[i])
    assert model.estimator_.mutual_information() == pytest.approx(
        np.average(np.log(ratio), weights=weights)
    )
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict_density(X, t), model.predict_density(X, t))


def test_forest_xy_ignores_zero_weight_training_pairs():
    X = pd.DataFrame({"x": [0., 1., 0., 1.]})
    t = pd.DataFrame({"t": [0., 1., 1., 0.]})
    model = BalancingPartitionForestDensity(
        n_estimators=2, max_leaves=4, min_samples_x=0, random_state=7,
        normalization="xy",
    ).fit(X, t)
    xp, tp = model._prepare_prediction_frames(X, t)
    model.estimator_.fit(xp, tp, pl.DataFrame({"sample_weights": [1., 1., 0., 0.]}))
    ratio = model.predict_density(X, t).ravel()
    assert np.mean(1 / ratio[:2]) == pytest.approx(1.0)
    assert model.estimator_.mutual_information() == pytest.approx(np.log(ratio[:2]).mean())
