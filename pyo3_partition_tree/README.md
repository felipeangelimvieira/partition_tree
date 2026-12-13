# pyo3_partition_tree

Python bindings for the Rust Partition Tree estimators. Construct a reusable Rust-owned `PTFrame` from named columns, NumPy, pandas, Polars or Arrow. A numerical target gives one conditional mean per query row with `predict`.

```python
from pyo3_partition_tree import PTFrame, PyPartitionTree

X = PTFrame.from_data({"feature": [0.0, 1.0, 2.0, 3.0]})
y = PTFrame.from_data({"target": [0.0, 1.0, 2.0, 3.0]})
model = PyPartitionTree(max_leaves=2)
model.fit(X, y)
means = model.predict(X).to_arrow().column("target")
```

Use `predict_proba` for per-row distributions, or `predict_distribution` to query a batch of conditional laws. [Native conditional laws](https://partitiontree.com/api.html#native-conditional-laws)
