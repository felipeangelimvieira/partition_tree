# Partition Tree

[Documentation](https://partitiontree.com/) · [Estimator guide](https://partitiontree.com/estimators.html) · [API reference](https://partitiontree.com/api.html) · [Papers and citations](#papers-and-citations)

Partition Tree learns conditional distributions from tabular data. A single fitted model can estimate the average delivery time for an order, the 90th percentile, and the probability of missing a deadline.

The estimators are implemented in Rust and available in Python through scikit-learn, skpro, and skcausal.

## Installation

For the quick start, install the skpro interface with Python 3.11–3.13.

```sh
python -m pip install "partition-tree[skpro]"
```

Choose the extra that matches your task, or install `partition-tree[all]` for all three interfaces.

| Task | Python interface | Install extra |
| --- | --- | --- |
| [Classification](https://partitiontree.com/tutorials/classification.html) and [point regression](https://partitiontree.com/tutorials/regression.html) | `partitiontree.sklearn` | `sklearn` |
| [Predictive distributions, quantiles, and intervals](https://partitiontree.com/tutorials/probabilistic_regression.html) | `partitiontree.skpro` | `skpro` |
| [Treatment densities and balancing weights](https://partitiontree.com/tutorials/treatment.html) | `partitiontree.skcausal` | `skcausal` |

## Quick start

Use a Partition Forest to compare two delivery routes. Both routes average 2.5 days per delivery, but regional delivery times vary more. How often will each route miss a three-day deadline?

```python
import numpy as np
import pandas as pd
from partitiontree.skpro import PartitionForestRegressor

rng = np.random.default_rng(42)
X = pd.DataFrame({"regional": rng.integers(0, 2, 1200)})
half_width = np.where(X["regional"] == 1, 1.2, 0.4)
y = pd.DataFrame({"days": 2.5 + rng.uniform(-1, 1, len(X)) * half_width})

forest = PartitionForestRegressor(random_state=42)
forest.fit(X, y)

orders = pd.DataFrame({"regional": [0, 1]}, index=["Local", "Regional"])
delivery = forest.predict_proba(orders)
print(pd.DataFrame({
    "mean_days": forest.predict(orders)["days"],
    "p_late": 1 - delivery.cdf(3)["days"],
}).round(2))
```

```text
          mean_days  p_late
Local          2.52    0.00
Regional       2.47    0.28
```

The regional route has a slightly shorter predicted mean, yet about **28%** of regional deliveries are expected to arrive late. The cumulative distribution function `cdf(3)` gives the probability of arriving within three days. Subtracting it from one gives the probability of missing the deadline.

[Fit a model to your own data](https://partitiontree.com/data.html) or [compare estimator families](https://partitiontree.com/estimators.html).

## Papers and citations

If you use Partition Tree in research, cite the software and the paper for each method you use. Report the package version or Git commit so readers can reproduce your results.

- **Partition Tree and Partition Forest** learn conditional distributions for categorical and numeric outcomes. Felipe Angelim and Alessandro Leite (2026). [Partition Tree: Conditional Density Estimation over General Outcome Spaces](https://arxiv.org/abs/2602.04042).
- **Flow Partition Trees** refine a distribution through successive transformations of its cumulative distribution function. Felipe Angelim (2026). [Flow Partition Trees: Boosting Conditional Densities with Joint-Space Partitions](https://arxiv.org/abs/2611.40079).
- **Balancing Partition Tree and Balancing Partition Forest** estimate treatment weights for causal inference. Felipe Angelim and Alessandro Leite (2026). [Balancing Partition Forest for Causal Weighting](https://arxiv.org/abs/2611.23524).

<details>
<summary>Copy BibTeX for the papers and software</summary>

```bibtex
@misc{angelim2026partitiontree,
  title         = {Partition Tree: Conditional Density Estimation over General Outcome Spaces},
  author        = {Angelim, Felipe and Leite, Alessandro},
  year          = {2026},
  eprint        = {2602.04042},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2602.04042},
  url           = {https://arxiv.org/abs/2602.04042}
}

@misc{angelim2026flowpartitiontrees,
  title         = {Flow Partition Trees: Boosting Conditional Densities with Joint-Space Partitions},
  author        = {Angelim, Felipe},
  year          = {2026},
  eprint        = {2611.40079},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2611.40079},
  url           = {https://arxiv.org/abs/2611.40079}
}

@misc{angelim2026balancingpartitionforest,
  title         = {Balancing Partition Forest for Causal Weighting},
  author        = {Angelim, Felipe and Leite, Alessandro},
  year          = {2026},
  eprint        = {2611.23524},
  archivePrefix = {arXiv},
  primaryClass  = {stat.ME},
  doi           = {10.48550/arXiv.2611.23524},
  url           = {https://arxiv.org/abs/2611.23524}
}

@misc{partition_tree,
  title        = {{Partition Tree}: Python package},
  author       = {Angelim, Felipe},
  howpublished = {Software},
  url          = {https://github.com/felipeangelimvieira/partition_tree}
}
```

</details>
