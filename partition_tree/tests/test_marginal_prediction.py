import pickle

import numpy as np
import pandas as pd
import polars as pl
import pytest
from pyo3_partition_tree import Domain, PyPartitionForest, PyPartitionTree

from partition_tree import sklearn, skpro


def model_parameters(cls):
    params = dict(
        max_leaves=8,
        x_split_backend="exact",
        min_samples_xy=0.0,
        min_samples_x=0.0,
        min_samples_y=0.0,
        min_volume_fraction=0.0,
        boundaries_expansion_factor=0.0,
        random_state=5,
    )
    if "Forest" in cls.__name__:
        params.update(
            n_estimators=2,
            row_subsampling_per_tree=1.0,
            row_subsampling_per_tree_with_replacement=False,
            col_subsample_per_node=1.0,
        )
    return params


@pytest.fixture
def routing_data():
    route = np.array([0.0] * 90 + [1.0] * 10)
    return pd.DataFrame({"route": route, "fixed": np.zeros(len(route))}), route


@pytest.mark.parametrize(
    "cls", [sklearn.PartitionTreeClassifier, sklearn.PartitionForestClassifier]
)
def test_classifier_follows_both_children_of_omitted_splits(cls, routing_data):
    X, route = routing_data
    y = np.where(route == 0, 20, 3)
    model = cls(**model_parameters(cls)).fit(X, y)
    full = model.predict_proba(X)
    np.testing.assert_allclose(full[[0, -1]], [[0.0, 1.0], [1.0, 0.0]], atol=1e-7)
    query = pd.DataFrame({"fixed": [-7.0, 42.0]}, index=[61, 17])
    for fitted in (model, pickle.loads(pickle.dumps(model))):
        partial = fitted.predict_marginal(query, over=["route"])
        assert partial.index.equals(query.index)
        np.testing.assert_array_equal(partial.columns, [3, 20])
        np.testing.assert_allclose(partial, [[0.5, 0.5]] * 2)
        np.testing.assert_allclose(fitted.predict_marginal(X, over=[]), full)
        empty = fitted.predict_marginal(query.head(0), over=["route"])
        assert empty.shape == (0, 2)
        all_features = fitted.predict_marginal(pd.DataFrame(index=[7, 6]), over=list(X))
        np.testing.assert_allclose(all_features, [[0.5, 0.5]] * 2)
    with pytest.raises(ValueError):
        model.predict_proba(query)


def test_classifier_refines_tied_probabilities_for_the_reached_partition():
    X = pd.DataFrame(
        {"cat": pd.Categorical([4, 4, 8, 8]), "other": ["x", "y", "x", "y"]}
    )
    model = sklearn.PartitionTreeClassifier(max_leaves=1).fit(X, [20, 20, 20, 3])
    query = pd.DataFrame({"cat": [8]})
    np.testing.assert_allclose(
        model.predict_marginal(query, over=["other"]), [[0.25, 0.75]]
    )
    assert model.apply_x(query) == model.apply_xy(query, [20])
    with pytest.raises(ValueError, match="otter"):
        model.predict_proba(X.rename(columns={"other": "otter"}))


@pytest.mark.parametrize(
    "cls", [sklearn.PartitionTreeRegressor, sklearn.PartitionForestRegressor]
)
def test_named_polars_regressor_returns_row_aligned_laws(cls, routing_data):
    X, y = routing_data
    X = pl.from_pandas(X)
    model = cls(
        **model_parameters(cls), dtype_overrides={"target": Domain.continuous()}
    ).fit(X, y)
    np.testing.assert_allclose(
        model.predict(X.select("fixed", "route")), model.predict(X)
    )
    full = model.predict_marginal(X, over=[])
    np.testing.assert_allclose(full.mean(), model.predict(X))
    partial = model.predict_marginal(
        pl.DataFrame({"fixed": [12.0, 15.0]}), over=["route"]
    )
    np.testing.assert_allclose(partial.mean(), [0.5, 0.5])
    with pytest.raises(ValueError):
        model.predict_marginal(X.select("fixed"), over=[])


@pytest.mark.parametrize(
    "cls", [skpro.PartitionTreeRegressor, skpro.PartitionForestRegressor]
)
@pytest.mark.parametrize(
    "domain,cut,median",
    [(Domain.continuous(), 0.25, 0.5), (Domain.quantized_continuous(1.0), 0.0, 0.5)],
)
def test_skpro_marginal_returns_physical_target_intervals(
    cls, domain, cut, median, routing_data
):
    X, route = routing_data
    y = pd.DataFrame({"response": route})
    model = cls(**model_parameters(cls), dtype_overrides={"response": domain}).fit(X, y)
    full = model.predict_proba(X)
    np.testing.assert_allclose(
        model.predict_proba(X[["fixed", "route"]]).mean(), full.mean()
    )
    query = pd.DataFrame({"fixed": [-1.0, 5.0]}, index=[27, 61])
    law = model.predict_marginal(query, over=["route"])
    assert law.index.equals(query.index)
    assert law.columns.equals(y.columns)
    np.testing.assert_allclose(law.cdf(cut), 0.25)
    np.testing.assert_allclose(law.ppf(0.5), median)
    np.testing.assert_allclose(law.mean(), 0.5)


@pytest.mark.parametrize(
    "cls,extra", [(PyPartitionTree, {}), (PyPartitionForest, {"n_estimators": 2})]
)
def test_native_zero_column_frames_preserve_requested_rows(cls, extra):
    X = pl.DataFrame({"x": [0.0, 1.0]})
    y = pl.DataFrame({"y": [0.0, 1.0]})
    model = cls(max_leaves=1, **extra)
    model.fit(X, y)
    observed = pl.DataFrame([{}, {}, {}])
    reachable, paired = model.apply_x(observed), model.apply_xy(observed, y[[0, 0, 1]])
    if cls is PyPartitionForest:
        reachable, paired = reachable[0], paired[0]
    assert (
        len(reachable)
        == len(paired)
        == len(model.predict_marginal(observed, over=["x"]))
        == 3
    )
