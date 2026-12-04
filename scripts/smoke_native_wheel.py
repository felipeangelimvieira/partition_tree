"""Fit and predict with the native wheel installed by CI."""

import numpy as np
import polars as pl
from pyo3_partition_tree import PyPartitionTree

X = pl.DataFrame({"feature": [0.0, 1.0, 2.0, 3.0]})
y = pl.DataFrame({"target": [0.0, 1.0, 2.0, 3.0]})
model = PyPartitionTree(max_leaves=2)
model.fit(X, y)
predictions = model.predict(X).to_numpy()
assert predictions.shape == (4, 1)
assert np.isfinite(predictions).all()
