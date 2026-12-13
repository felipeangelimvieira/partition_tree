"""Boolean features obey the same prediction contract as binary numeric features."""

import numpy as np
import pandas as pd
import pytest

from partition_tree import skcausal, sklearn, skpro


ESTIMATORS = [
    sklearn.PartitionTreeClassifier(max_leaves=4, random_state=7),
    sklearn.PartitionForestClassifier(n_estimators=2, max_leaves=4, random_state=7),
    sklearn.PartitionTreeRegressor(max_leaves=4, random_state=7),
    sklearn.PartitionForestRegressor(n_estimators=2, max_leaves=4, random_state=7),
    sklearn.FlowPartitionTreeRegressor(n_rounds=2, n_members=1, random_state=7),
    skpro.PartitionTreeRegressor(max_leaves=4, random_state=7),
    skpro.PartitionForestRegressor(n_estimators=2, max_leaves=4, random_state=7),
    skpro.FlowPartitionTreeRegressor(n_rounds=2, n_members=1, random_state=7),
    skcausal.BalancingPartitionTreeDensity(max_leaves=4, random_state=7),
    skcausal.BalancingPartitionForestDensity(n_estimators=2, max_leaves=4, random_state=7),
]


@pytest.mark.parametrize("estimator", ESTIMATORS, ids=lambda m: type(m).__module__ + "." + type(m).__name__)
@pytest.mark.parametrize("nullable", [False, True])
@pytest.mark.parametrize("polars_train", [False, True])
@pytest.mark.parametrize("polars_predict", [False, True])
def test_boolean_features_match_binary_numeric_features(estimator, nullable, polars_train, polars_predict):
    from sklearn.base import clone
    import polars as pl

    values = [False, True, False, True] * 8
    X = pd.DataFrame({"flag": pd.Series(values, dtype="boolean" if nullable else bool)})
    query = X.iloc[[1, 0, 3]].copy()
    if nullable:
        X.loc[2, "flag"] = pd.NA
        query.iloc[2, 0] = pd.NA
    numeric_X = X.astype(float)
    numeric_query = query.astype(float)
    y = pd.DataFrame({"target": np.tile([0., 2., 0., 2.], 8)})
    if polars_train:
        X = pl.from_pandas(X)
    if polars_predict:
        query = pl.from_pandas(query)

    actual = clone(estimator).fit(X, y)
    expected = clone(estimator).fit(numeric_X, y)
    if isinstance(estimator, (sklearn.PartitionTreeClassifier, sklearn.PartitionForestClassifier)):
        observed = actual.predict_proba(query)
        reference = expected.predict_proba(numeric_query)
    elif isinstance(estimator, (skcausal.BalancingPartitionTreeDensity, skcausal.BalancingPartitionForestDensity)):
        observed = actual.predict_density(query, y.iloc[[1, 0, 3]])
        reference = expected.predict_density(numeric_query, y.iloc[[1, 0, 3]])
    else:
        observed = actual.predict(query)
        reference = expected.predict(numeric_query)

    np.testing.assert_allclose(observed, reference, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("estimator", ESTIMATORS, ids=lambda m: type(m).__module__ + "." + type(m).__name__)
def test_categorical_boolean_features_retain_fitted_labels(estimator):
    from sklearn.base import clone

    X = pd.DataFrame({"flag": pd.Categorical([False, True] * 16)})
    y = np.tile([0., 2.], 16)
    density = isinstance(estimator, (skcausal.BalancingPartitionTreeDensity,
                                     skcausal.BalancingPartitionForestDensity))
    if density:
        y = pd.DataFrame({"target": y})
    model = clone(estimator).fit(X, y)
    categorical_query = X.iloc[:2]
    boolean_query = categorical_query.astype(bool)

    if density:
        np.testing.assert_allclose(model.predict_density(boolean_query, y.iloc[:2]),
                                   model.predict_density(categorical_query, y.iloc[:2]))
    else:
        np.testing.assert_allclose(model.predict(boolean_query), model.predict(categorical_query))


@pytest.mark.parametrize("estimator", ESTIMATORS, ids=lambda m: type(m).__module__ + "." + type(m).__name__)
def test_nullable_boolean_reference_preserves_marginal_predictions(estimator):
    from sklearn.base import clone
    import polars as pl

    X = pd.DataFrame({"flag": pd.Series([False, True, None, True] * 8, dtype="boolean")})
    y = pd.DataFrame({"target": np.tile([0., 2., 0., 2.], 8)})
    model = clone(estimator).fit(X, y)
    query = pd.DataFrame(index=["population"])

    expected = model.predict_marginal(query, over=["flag"], reference=X)
    actual = model.predict_marginal(query, over=["flag"], reference=pl.from_pandas(X))

    if isinstance(expected, pd.DataFrame):
        pd.testing.assert_frame_equal(actual, expected)
    else:
        np.testing.assert_allclose(actual.mean(), expected.mean())
