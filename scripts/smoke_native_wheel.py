"""Fit and predict with the native wheel installed by CI."""

import numpy as np
from pyo3_partition_tree import PTFrame, PyPartitionTree

X = PTFrame.from_data({"feature": [0.0, 1.0, 2.0, 3.0]})
y = PTFrame.from_data({"target": [0.0, 1.0, 2.0, 3.0]})
model = PyPartitionTree(max_leaves=2)
model.fit(X, y)
predictions = model.predict(X).to_arrow()
assert predictions.shape == (4, 1)
assert np.isfinite(predictions.column("target").to_numpy()).all()
