import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

from partition_tree import PTFrame, sklearn


@pytest.fixture
def audience():
    reference = pd.DataFrame(
        {"region": [1.0, 1.0, 2.0, 2.0], "device": [0.0, 1.0, 0.0, 1.0]}
    )
    X = pd.concat([reference] * 12, ignore_index=True)
    query = pd.DataFrame({"region": [2.0, 1.0, 2.0]}, index=[30, 10, 30])
    return X, reference, query


@pytest.mark.parametrize(
    "estimator",
    [
        sklearn.PartitionTreeClassifier(max_leaves=8),
        sklearn.PartitionForestClassifier(n_estimators=2, max_leaves=8),
    ],
)
def test_classifier_reference_averages_full_probabilities(estimator, audience):
    X, reference, query = audience
    model = estimator.fit(X, np.where(X.device == 1, "slow", "fast"))
    full = model.predict_proba(reference)
    weights = pd.Series([9, 1, 1, 4], index=[7, 6, 5, 4])
    expected = [
        np.average(
            full[reference.region == r],
            axis=0,
            weights=weights.to_numpy()[reference.region == r],
        )
        for r in query.region
    ]
    result = model.predict_marginal(
        query,
        over=["device"],
        reference=reference[["device", "region"]],
        reference_sample_weights=weights,
    )
    assert result.index.equals(query.index)
    np.testing.assert_array_equal(result.columns, model.classes_)
    np.testing.assert_allclose(result, expected)
    repeated = reference.iloc[np.repeat(np.arange(4), weights)]
    np.testing.assert_allclose(
        model.predict_marginal(query, over=["device"], reference=repeated), result
    )


@pytest.mark.parametrize(
    "estimator",
    [
        sklearn.PartitionTreeRegressor(max_leaves=8),
        sklearn.PartitionForestRegressor(n_estimators=2, max_leaves=8),
        sklearn.FlowPartitionTreeRegressor(n_rounds=2, max_leaves=8),
    ],
)
def test_regressor_reference_returns_weighted_laws(estimator, audience):
    X, reference, query = audience
    y = pd.DataFrame({"outcome": X.device * 4 + np.linspace(0, 1, len(X))})
    model = estimator.fit(X, y)
    means = np.asarray(model.predict(reference)).reshape(-1)
    result = model.predict_marginal(
        query,
        over=["device"],
        reference=reference,
        reference_sample_weights=[3, 1, 0, 1],
    )
    np.testing.assert_allclose(
        result.mean(), [means[3], (3 * means[0] + means[1]) / 4, means[3]]
    )
    assert len(result.cdf(pl.DataFrame({"outcome": [1.0] * len(query)}))) == len(query)


def test_reference_changes_branch_frequencies_and_requires_supported_queries():
    X = pd.DataFrame({"device": ["tv"] * 90 + ["phone"] * 10})
    model = sklearn.PartitionTreeClassifier(max_leaves=4, min_samples_xy=0).fit(
        X, X.device
    )
    query = pd.DataFrame(index=["audience"])
    reference = X.drop_duplicates()
    counts = model.predict_marginal(
        query, over=["device"], reference=reference, reference_sample_weights=[90, 10]
    )
    assert counts.loc["audience", "tv"] == pytest.approx(0.9)
    equal = model.predict_marginal(query, over=["device"], reference=reference)
    assert equal.loc["audience", "tv"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="zero matching"):
        model.predict_marginal(
            pd.DataFrame({"device": ["tablet"]}), over=[], reference=reference
        )


def test_polars_reference_preserves_category_labels_for_scoring():
    estimator = sklearn.PartitionTreeClassifier(min_samples_xy=0)
    X = pd.DataFrame({"device": pd.Categorical(["tv", "phone"] * 30), "site": [1] * 60})
    estimator.fit(X, X.device)
    reference = X.iloc[:2]
    actual = estimator.predict_marginal(
        pl.DataFrame({"site": [1]}),
        over=["device"],
        reference=pl.from_pandas(reference),
        reference_sample_weights=[1, 3],
    )
    np.testing.assert_allclose(
        actual.iloc[0],
        np.average(estimator.predict_proba(reference), weights=[1, 3], axis=0),
    )


def test_classifier_reference_uses_fitted_array_feature_names():
    estimator = sklearn.PartitionTreeClassifier(random_state=2)
    first = np.tile([-1.0, 1.0], 100)
    X = np.column_stack((first, np.zeros_like(first)))
    y = first > 0
    y[::11] = ~y[::11]
    estimator.fit(X, y)
    expected = estimator.predict_proba(X[:2])
    reference = pd.DataFrame(X[:2], columns=["0", "1"])
    query = reference[["0"]]
    actual = estimator.predict_marginal(
        query, over=["1"], reference=reference[["1", "0"]]
    )
    np.testing.assert_allclose(actual, expected)
    with pytest.raises(ValueError, match="fitted features"):
        estimator.predict_marginal(
            query.iloc[:0],
            over=["other"],
            reference=reference.rename(columns={"1": "other"}),
        )


@pytest.mark.parametrize("dtype", ["category", "object"])
def test_reference_matches_heterogeneous_category_labels_in_their_original_type(dtype):
    rows = pd.DataFrame(
        {"group": pd.Series(["fast", 31] * 30, dtype=dtype), "site": [1] * 60}
    )
    model = sklearn.PartitionTreeRegressor().fit(rows, np.arange(len(rows)) % 7)
    ref = rows.iloc[:2]
    full = model.predict(ref)
    for query, over, expected in [
        (PTFrame.from_data({"group": [31]}), ["site"], full[[1]]),
        (pd.DataFrame({"group": [31, "fast"]}), ["site"], full[::-1]),
        (pd.DataFrame(index=[0]), ["site", "group"], [full.mean()]),
    ]:
        result = model.predict_marginal(query, over=over, reference=ref)
        np.testing.assert_allclose(result.mean(), expected)
    with pytest.raises(ValueError, match="zero matching"):
        model.predict_marginal(
            pd.DataFrame({"group": ["31"]}), over=["site"], reference=ref
        )


@pytest.mark.parametrize("pandas_query", [True, False])
def test_mixed_reference_preserves_integer_dictionary_labels(pandas_query):
    labels = [2**53, 2**53 + 1]
    codes = [0, 1, None] * 8
    groups = pa.DictionaryArray.from_arrays(codes, labels)
    reference = PTFrame.from_data({"group": groups, "dose": [0., 1., 2.] * 8})
    targets = np.tile([0., 10., 20.], 8)
    model = sklearn.PartitionTreeRegressor(random_state=7).fit(reference, targets)
    expected = model.predict(reference)[[1, 2, 0, 1]]
    assert expected[0] != expected[2]
    query = pd.DataFrame({
        "group": pd.array([labels[1], None, labels[0], labels[1]], dtype="Int64"),
    })
    if not pandas_query:
        query = PTFrame.from_data(query)
        reference = pd.DataFrame({
            "group": pd.Categorical.from_codes([0, 1, -1] * 8, categories=labels),
            "dose": [0., 1., 2.] * 8,
        })
    actual = model.predict_marginal(query, over=["dose"], reference=reference)
    np.testing.assert_allclose(actual.mean(), expected)
