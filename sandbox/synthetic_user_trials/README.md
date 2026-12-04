# Three first-time users of Partition Tree

Three independent agents used the Python package to route support tickets, promise delivery windows, and adjust for biased campaign exposure. Each agent generated its own data and ran the public API. All three completed the main task. Two failures would be easy for a user to miss in practice. A renamed numeric input silently changed ticket routes, and a tutorial calculation reversed the apparent calibration of delivery windows.

## Reusable user prompt

> You are a first-time Python user of `partition_tree`. You know your domain and the decision you need to make. Your role is **[role]**, and your task is **[decision or deliverable]**. Start with the README, tutorials, or public API help. Generate seeded synthetic training and held-out data that capture the important feature of your use case. Pick a public estimator and run the task end to end. Compare the result with a simple baseline or a property you know from generating the data. Try one ordinary variation a colleague might introduce. Describe what worked, what surprised you, and what you would need before relying on the result. For a defect, provide the smallest reproduction, expected behavior, observed behavior, and user impact. For a feature request, identify the task it would make easier. Record the seed, versions, configuration, and measured results. Leave the package source untouched.

## The three assignments

| Role and decision | Held-out result | Integration check |
| --- | --- | --- |
| **Support operations.** Route tickets to accounts, billing, or technical support using the contact channel, refund amount, and failed logins. Seed 70221, 900 training and 300 held-out tickets. | `PartitionTreeClassifier` routed 259/300 correctly (86.3%). Always predicting the most common training team got 122/300 (40.7%). Log loss was 0.647 versus 1.106. | Probabilities matched the team names in `classes_`. A pickle round trip preserved all 300 rows exactly. A new channel produced a normalized prediction and left the other eight tickets in its batch unchanged. |
| **Delivery operations.** Give a median ETA and an 80% window for local and regional deliveries in dry and rainy weather. Seed 1607, 2,400 training and 1,200 held-out shipments. | `PartitionTreeRegressor` achieved 89.3% coverage with a mean window of 36.2 minutes. Historical quantiles for each route and weather combination achieved 79.9% with a 14.5-minute window. Median-forecast MAE was 5.09 versus 4.53 minutes. | Point forecasts, quantiles, and intervals preserved string shipment IDs. Reordering four outcomes by ID preserved their individual CDF and PDF scores. |
| **Campaign measurement.** Estimate lift when highly engaged customers are four times as likely to receive an ad (80% versus 20%). Seed 6429, 1,600 training and 4,000 held-out customers. | Inverse ratios from `BalancingPartitionTreeDensity` reduced the exposed-minus-unexposed engagement gap from +59.75 to +3.48 percentage points. Known assignment weights gave −0.38 points. The corresponding conversion differences were +30.03, +10.56, and +9.28 points for a simulated effect of +8 points. | Reordering named feature columns preserved all 4,000 ratios. Fitting and scoring Polars frames reproduced the pandas results. |

## Feedback

1. **A renamed numeric feature silently changes predictions.** Changing `refund_amount` to `refund_total` after fitting the sklearn classifier changed 101 of 300 routes. Accuracy fell from 86.3% to 60.0%. Dropping the feature yielded the same predictions as renaming it. Renaming the categorical channel raised an informative error. The analyst expected a scoring error identifying the missing numeric input as well. Four training rows suffice to see two distinct probability vectors collapse to identical ones.

   ```python
   import pandas as pd
   from partition_tree.sklearn import PartitionTreeClassifier

   X = pd.DataFrame({"refund_amount": [0, 1, 2, 3]})
   y = ["accounts", "accounts", "billing", "billing"]
   tree = PartitionTreeClassifier(max_leaves=8, random_state=70221).fit(X, y)
   batch = X.iloc[[0, 3]]
   print(tree.predict_proba(batch))  # [[.75, .25], [.25, .75]]
   print(tree.predict_proba(batch.rename(columns={"refund_amount": "refund_total"})))
   # [[.5, .5], [.5, .5]]
   ```

2. **The skpro tutorial computes coverage across different shipments.** The example compares a one-column target frame with one-dimensional interval bounds. On 1,200 shipments this creates 1,440,000 comparisons and reports 61.4% coverage. Checking each shipment against its own window gives 89.3%. Both the tree and forest examples use the same expression. Keeping all three inputs as same-index Series fixes the tutorial calculation with `y_test["MedHouseVal"].between(lower_80, upper_80).mean()`. [Tutorial](../../partition_tree/docs/tutorials/skpro.qmd)

3. **A headerless CSV target can break classifier fitting.** For a pandas frame with columns `0, 1, 2`, `tree.fit(data[[0, 1]], data[[2]])` raised `KeyError(0)` while reading the target dtype. The same labels worked as `data[2]` or as a one-column frame named `team`. The shared preprocessing indexes the dtype Series by the key `0`. A string-named target also triggered a pandas deprecation warning at that line. [Classifier preprocessing](../../partition_tree/src/partition_tree/sklearn/partition_tree.py)

4. **The campaign analyst needs a worked example of weighting.** The method help describes a density. The fitted model returns the forward ratio, and the balance calculation needs its reciprocal. On this workload using the return value directly as weights *increased* the engagement gap to +87.26 points. A worked example with `weights = 1 / model.predict_density(X, treatment).ravel()` and a before-and-after balance check would make the direction clear. All fitted ratios in this experiment were positive. A convenience request is to accept a pandas Series for a single treatment. The documented one-column DataFrame already works. [Balancing predictions](../../partition_tree/docs/api.qmd)

5. **Two classification examples misdirect a new user.** The API reference lists `apply(X)` and a single leaf per row. The classifier exposes `apply_x(X)`, which returns all reachable leaves for each row. The constructor block shows `max_leaves=101`, `max_depth=1000`, and `boundaries_expansion_factor=0.1`. The runtime defaults are `None`, `None`, and `0.0`. The classification tutorial also fetches the 26-class UCI letters dataset, then replaces it with sklearn digits before fitting. [Classifier API](../../partition_tree/docs/api.qmd) · [Classification tutorial](../../partition_tree/docs/tutorials/classification.qmd)

## Replay

With the checkout's Python adapters and matching native extension installed, run these from the repository root. All datasets are generated locally.

```sh
python sandbox/synthetic_user_trials/ticket_routing.py
python sandbox/synthetic_user_trials/delivery_windows.py
python sandbox/synthetic_user_trials/campaign_weighting.py
```

The trials ran against the November 22, 2026 working tree based on `ec0686c5`, including its uncommitted changes. Runtime versions were Python 3.12.11, both Partition Tree packages 0.1.0, scikit-learn 1.9.1, skpro 2.16.0, skcausal 0.1.1, pandas 2.3.3, NumPy 2.5.5, Polars 1.44.2, and PyArrow 26.0.1. Each agent used one seed and one configuration. The performance measurements describe those runs.
