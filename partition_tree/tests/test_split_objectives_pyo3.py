import math
import pickle

import numpy as np
import polars as pl
import pytest
from pyo3_partition_tree import PyFlowPartitionTree


@pytest.mark.parametrize("factory", [PyFlowPartitionTree, ])
@pytest.mark.parametrize(
    "objective",
    [
        "nll",
        "mise",
        "hellinger",
        "jensen-shannon",
        {"kind": "skew-kl", "weight": 0.1},
        {"kind": "skew-kl", "weight": 0.5},
    ],
)
def test_pyo3_split_objective_accepts_public_forms(factory, objective):
    restored = pickle.loads(pickle.dumps(factory(objective=objective)))
    assert type(restored) is factory


@pytest.mark.parametrize("factory", [PyFlowPartitionTree, ])
@pytest.mark.parametrize(
    "objective",
    [
        "balanced",
        "balanced_log_loss",
        "skew-kl",
        "unknown",
        {"kind": "skew-kl"},
        {"kind": "skew-kl", "weight": 0.1, "extra": 1},
        {"kind": "other", "weight": 0.1},
        {"kind": "skew-kl", "weight": True},
        {"kind": "skew-kl", "weight": -0.1},
        {"kind": "skew-kl", "weight": 1.0},
        {"kind": "skew-kl", "weight": math.nan},
        {"kind": "skew-kl", "weight": math.inf},
    ],
)
def test_pyo3_split_objective_rejects_invalid_forms(factory, objective):
    with pytest.raises((TypeError, ValueError), match="objective|skew-KL|Supported"):
        factory(objective=objective)


@pytest.mark.parametrize("factory", [PyFlowPartitionTree, ])
def test_pyo3_split_objective_fitted_pickle_round_trip(factory):
    x = pl.DataFrame({"x": [0.0, 0.1, 0.2, 0.3, 0.7, 0.8, 0.9, 1.0]})
    y = pl.DataFrame({"y": [0.0, 0.1, 0.2, 0.3, 0.7, 0.8, 0.9, 1.0]})
    model = factory(
        objective="jensen-shannon", n_rounds=1, max_depth=1, max_leaves=2
    )
    model.fit(x, y, None)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(
        restored.predict(x).to_arrow().column(0).to_numpy(),
        model.predict(x).to_arrow().column(0).to_numpy(),
        atol=0.0,
        rtol=0.0,
    )
