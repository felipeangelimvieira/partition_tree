import numpy as np
import polars as pl
import pytest
from pyo3_partition_tree import PyPartitionForest, PyPartitionTree


@pytest.mark.parametrize(
    ("estimator", "params"),
    [
        (PyPartitionTree, {}),
        (PyPartitionForest, {"n_estimators": 3, "row_subsampling_per_tree_with_replacement": False}),
    ],
)
def test_conditional_laws_preserve_pairing_and_support(estimator, params):
    x = pl.DataFrame({"x": [0.0, 1.0, 2.0, 3.0, 4.0]})
    y = pl.DataFrame({"y": [0.0, 0.5, 1.0, 1.5, 2.0]})
    q = pl.DataFrame({"y": [-1.0, 0.5, 1.0, 1.5, 3.0]})
    model = estimator(max_leaves=1, boundaries_expansion_factor=0.0, n_jobs=2, **params)
    model.fit(x, y, None)
    law = model.predict_distribution(x)
    assert len(law) == x.height
    np.testing.assert_allclose(model.predict_density(x, q), [0.0, 0.5, 0.5, 0.5, 0.0])
    np.testing.assert_allclose(law.density(q), model.predict_density(x, q))
    np.testing.assert_allclose(law.cdf(q), [0.0, 0.25, 0.5, 0.75, 1.0])
    np.testing.assert_allclose(law.quantile([0, 0.25, 0.5, 0.75, 1]).to_arrow().column(0), y.to_series())
    np.testing.assert_allclose(law.take([4, 0, 4]).mean(), [1.0] * 3)
    with pytest.raises(ValueError, match="row"):
        law.density(q.head(1))
