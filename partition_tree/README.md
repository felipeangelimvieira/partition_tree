# Partition Tree

Partition Trees learn conditional outcome distributions from tabular data. Use them for classification, point regression, or probabilistic regression: estimate means, quantiles, and the chance of crossing a threshold. Python adapters integrate with scikit-learn, skpro, and skcausal.

Python 3.11–3.13 is supported. Install the probabilistic regression interface:

```sh
python -m pip install "partition-tree[skpro]"
```

This example fits delivery times and predicts the chance of missing a three-day deadline for two routes:

```python
import numpy as np
import pandas as pd
from partition_tree.skpro import PartitionTreeRegressor

rng = np.random.default_rng(42)
X = pd.DataFrame({"regional": rng.integers(0, 2, 1200)})
half_width = np.where(X["regional"] == 1, 1.2, 0.4)
y = pd.DataFrame({"days": 2.5 + rng.uniform(-1, 1, len(X)) * half_width})

tree = PartitionTreeRegressor(random_state=42)
tree.fit(X, y)
orders = pd.DataFrame({"regional": [0, 1]}, index=["Local", "Regional"])
print(tree.predict(orders))                         # Mean delivery time
print(1 - tree.predict_proba(orders).cdf(3)["days"])  # Probability of arriving late
```

[Get started](https://partitiontree.com/start.html) · [Choose an estimator](https://partitiontree.com/estimators.html) · [API reference](https://partitiontree.com/api.html) · [Source](https://github.com/felipeangelimvieira/partition_tree)
