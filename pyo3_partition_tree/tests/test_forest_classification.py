import polars as pl
import pytest

from pyo3_partition_tree import TARGET_PREFIX, PyPartitionForest


def test_forest_predicts_categorical_labels_and_their_probabilities():
    X = pl.DataFrame({"x": [0.0] * 4 + [1.0] * 4})
    colours = pl.Series(
        "colour", ["zinc"] * 3 + ["amber"] * 4 + ["zinc"], dtype=pl.Enum(["amber", "zinc"])
    )
    forest = PyPartitionForest(n_estimators=2, seed=4)
    forest.fit(X, colours.to_frame())

    query = pl.DataFrame({"x": [0.0, 1.0]})
    assert forest.predict(query).to_arrow().column(0).to_pylist() == ["zinc", "amber"]

    key = TARGET_PREFIX + "colour"
    expected = [{"zinc": 0.75, "amber": 0.25}, {"zinc": 0.25, "amber": 0.75}]
    for law, masses in zip(forest.predict_proba(query), expected, strict=True):
        names = law.categorical_domain_names(key)
        probabilities = law.category_probabilities()[key]
        assert dict(zip(names, probabilities, strict=True)) == pytest.approx(masses)
