import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from partition_tree import TARGET_PREFIX
from partition_tree.skcausal import (
    BalancingPartitionForestDensity,
    BalancingPartitionTreeDensity,
)


def membership(leaves, frame, target=False):
    masks = np.ones((len(leaves), len(frame)), dtype=bool)
    for i, leaf in enumerate(leaves):
        for column in frame.columns:
            name = TARGET_PREFIX + column if target else column
            rule = leaf["partitions"][name]
            values = frame[column].to_numpy()
            if rule["type"] == "categorical":
                masks[i] &= np.isin(values, rule["categories"])
            else:
                masks[i] &= (values >= rule["low"] if rule.get("lower_closed", True)
                             else values > rule["low"])
                masks[i] &= (values <= rule["high"] if rule.get("upper_closed", True)
                             else values < rule["high"])
    return masks


@pytest.mark.parametrize("forest", [False, True])
@pytest.mark.parametrize("categorical", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_raw_ratios_match_leaf_counts_and_piecewise_predictions(forest, categorical, weighted):
    rng = np.random.default_rng(123)
    X = pd.DataFrame({"x": rng.normal(size=150), "z": rng.normal(size=150)})
    values = X.x + 0.5 * rng.normal(size=len(X))
    t = pd.DataFrame({"t": pd.Categorical(np.where(values > 0, "yes", "no"))
                      if categorical else values})
    cls = BalancingPartitionForestDensity if forest else BalancingPartitionTreeDensity
    extra = {"n_estimators": 3} if forest else {}
    raw = clone(cls(normalization="none", min_samples_x=5, max_leaves=9,
                    row_subsampling_per_tree=1.0, random_state=2, **extra)).fit(X, t)
    conditional = cls(min_samples_x=5, max_leaves=9, row_subsampling_per_tree=1.0,
                      random_state=2, **extra).fit(X, t)
    explicit = clone(conditional).set_params(normalization="conditional").fit(X, t)
    xp, tp = raw._prepare_prediction_frames(X, t)
    weights = rng.uniform(0.2, 3.0, len(X)) if weighted else np.ones(len(X))
    if weighted:
        import polars as pl
        for model in (raw, conditional, explicit):
            model.estimator_.fit(xp, tp, pl.DataFrame({"sample_weights": weights}))
    np.testing.assert_array_equal(conditional.predict_density(X, t), explicit.predict_density(X, t))
    node_sets = [model.estimator_.get_nodes_info() for model in (raw, conditional)]
    for nodes in node_sets:
        for member in (nodes if forest else [nodes]):
            for node in member:
                for rule in node["partitions"].values():
                    if rule["type"] == "categorical":
                        rule["categories"].sort()
    assert node_sets[0] == node_sets[1]
    xp, tp = raw._prepare_prediction_frames(X, t)
    nodes = raw.estimator_.get_nodes_info()
    members = nodes if forest else [nodes]
    expected = []
    integrals = []
    for member in members:
        leaves = [node for node in member if node["is_leaf"]]
        mx, mt = membership(leaves, xp), membership(leaves, tp, target=True)
        reference = (mt @ weights) / weights.sum()
        ratios = np.array([
            1.0 if leaf["w_xy"] == 0 and (leaf["w_x"] == 0 or leaf["w_y"] == 0)
            else leaf["w_xy"] / leaf["w_x"] / mass if leaf["w_xy"] > 0 else 0.0
            for leaf, mass in zip(leaves, reference)
        ])
        assert np.all((mx & mt).sum(axis=0) == 1)
        expected.append(ratios @ (mx & mt))
        integrals.append((ratios * reference) @ mx)
    expected = np.asarray(expected)
    np.testing.assert_allclose(raw.predict_density(X, t).ravel(), expected.mean(axis=0), atol=1e-12)
    if forest:
        np.testing.assert_allclose(raw.estimator_.predict_trees_density_ratio(xp, tp), expected, atol=1e-12)
    distributions = raw.predict_proba(X)
    np.testing.assert_allclose([d.reference_integral() for d in distributions], np.mean(integrals, axis=0))
    assert any(abs(d.reference_integral() - 1) > 1e-3 for d in distributions)
    for i, distribution in enumerate(distributions):
        cells = distribution.cells()
        matched = membership(cells, tp.slice(i, 1)).ravel()
        assert sum(cell["normalized_ratio"] for cell, keep in zip(cells, matched) if keep) == pytest.approx(expected[:, i].mean())
    restored = pickle.loads(pickle.dumps(raw))
    np.testing.assert_array_equal(restored.predict_density(X, t), raw.predict_density(X, t))


@pytest.mark.parametrize("cls", [BalancingPartitionTreeDensity, BalancingPartitionForestDensity])
def test_normalization_rejects_unknown_modes(cls):
    with pytest.raises(ValueError, match="normalization"):
        cls(normalization="unknown").fit(pd.DataFrame({"x": [0., 1.]}), pd.DataFrame({"t": [1., 0.]}))


@pytest.mark.parametrize("cls", [BalancingPartitionTreeDensity, BalancingPartitionForestDensity])
def test_unfitted_pickle_defaults_an_omitted_optional_normalization(cls):
    model = cls(max_leaves=3, random_state=0)
    # Stored unfitted configurations can contain only the supplied parameters.
    model.__dict__.pop("normalization")
    restored = pickle.loads(pickle.dumps(model))
    assert clone(restored).get_params()["normalization"] == "conditional"
    X = pd.DataFrame({"x": [0., 0., 1., 1.]})
    t = pd.DataFrame({"t": [0., 0., 1., 1.]})
    expected = cls(max_leaves=3, random_state=0).fit(X, t).predict_density(X, t)
    np.testing.assert_array_equal(restored.fit(X, t).predict_density(X, t), expected)
