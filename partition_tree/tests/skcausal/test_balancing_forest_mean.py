import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from test_balancing_normalization import fitted_reference, membership

from partitiontree.skcausal import BalancingPartitionForestDensity


@pytest.mark.parametrize("mean", ["arithmetic", "geometric", "harmonic"])
@pytest.mark.parametrize("normalization", ["conditional", "none"])
@pytest.mark.parametrize("categorical", [False, True])
def test_forest_mean_matches_members_and_piecewise_predictions(mean, normalization, categorical):
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"x": rng.normal(size=80)})
    values = X.x + rng.normal(size=len(X))
    t = pd.DataFrame({"t": pd.Categorical(np.where(values > 0, "yes", "no")) if categorical else values})
    model = clone(BalancingPartitionForestDensity(
        n_estimators=2, max_leaves=8, min_samples_x=2, row_subsampling_per_tree=1.0,
        random_state=7, mean=mean, normalization=normalization,
    )).fit(X, t)
    xp, tp = model._prepare_prediction_frames(X, t)
    reference = fitted_reference(model, xp, tp)
    a, b = np.asarray(reference.predict_trees_density_ratio(xp, tp))
    if mean == "arithmetic":
        expected = (a + b) / 2
    elif mean == "geometric":
        expected = np.sqrt(a * b)
    else:
        expected = np.divide(2 * a * b, a + b, out=np.zeros_like(a), where=a + b > 0)
    np.testing.assert_allclose(model.predict_density(X, t).ravel(), expected, atol=1e-12)
    for i, distribution in enumerate(model.predict_proba(X)):
        cells = distribution.cells()
        matched = membership(cells, t.iloc[[i]]).ravel()
        actual = sum(cell["normalized_ratio"] for cell, keep in zip(cells, matched) if keep)
        assert actual == pytest.approx(expected[i])
    with np.errstate(divide="ignore"):
        assert reference.mutual_information() == pytest.approx(np.log(expected).mean())
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict_density(X, t), model.predict_density(X, t))


def test_forest_rejects_unknown_mean():
    with pytest.raises(ValueError, match="mean"):
        BalancingPartitionForestDensity(mean="median").fit(
            pd.DataFrame({"x": [0., 1.]}), pd.DataFrame({"t": [1., 0.]})
        )


@pytest.mark.parametrize("corrupt", [lambda state: state[:-1], lambda state: state + b"extra"])
def test_forest_rejects_corrupt_pickle_state(corrupt):
    from pyo3_partition_tree import PyBalancingPartitionForest

    model = PyBalancingPartitionForest()
    with pytest.raises(ValueError, match="length|truncated|trailing"):
        model.__setstate__(corrupt(model.__getstate__()))
