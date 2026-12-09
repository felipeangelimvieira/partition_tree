import pickle

import numpy as np
import pandas as pd
import polars as pl
import pytest
from pyo3_partition_tree import PyBalancingPartitionForest, PyBalancingPartitionTree

from partition_tree.skpro import ConditionalDistribution


@pytest.mark.parametrize(
    "estimator, options",
    [(PyBalancingPartitionTree, {}), (PyBalancingPartitionForest, {"n_estimators": 3})],
)
def test_weighted_empirical_laws_preserve_labels_and_indexing(estimator, options):
    X = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    index = pd.Index([1, 3, 7, 8], name="id")
    y = pd.DataFrame({"response": [8, 2, 5, 2]}, index=index)
    weights = pl.DataFrame({"sample_weights": [2.0, 1.0, 3.0, 2.0]})
    model = estimator(max_leaves=1, seed=4, n_jobs=1, **options)
    model.fit(X, pl.from_pandas(y), weights)
    restored = pickle.loads(pickle.dumps(model))
    law = ConditionalDistribution(
        restored.predict_distribution(X), "response", "discrete", index=index
    )

    pd.testing.assert_index_equal(law.index, index)
    pd.testing.assert_index_equal(law.columns, y.columns)
    np.testing.assert_allclose(law.pmf(y).values.ravel(), [0.25, 0.375, 0.375, 0.375])
    np.testing.assert_allclose(law.cdf(y).values.ravel(), [1, 0.375, 0.75, 0.375])
    np.testing.assert_array_equal(law.ppf(0.5).values.ravel(), [5] * 4)
    np.testing.assert_allclose(law.mean().values.ravel(), [4.625] * 4)
    np.testing.assert_array_equal(law.iloc[[3, 0, 0]].ppf(0.75).values.ravel(), [5, 5, 5])
    assert law.iat[2, 0].pmf(5) == pytest.approx(0.375)
