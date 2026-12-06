# pyo3_partition_tree

Python bindings for the Rust Partition Tree estimators. The native tree and forest accept Polars DataFrames for the features and targets. A numerical target gives one conditional mean per query row with `predict`.

```python
import polars as pl
from pyo3_partition_tree import PyPartitionTree

X = pl.DataFrame({"feature": [0.0, 1.0, 2.0, 3.0]})
y = pl.DataFrame({"target": [0.0, 1.0, 2.0, 3.0]})
model = PyPartitionTree(max_leaves=2)
model.fit(X, y)
predictions = model.predict(X)
```

Use `predict_proba` for per-row distributions, or `predict_distribution` to query a batch of conditional laws. [Native conditional laws](https://partitiontree.com/api.html#native-conditional-laws)
