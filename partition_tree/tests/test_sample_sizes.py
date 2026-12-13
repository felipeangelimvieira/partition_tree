from importlib import import_module

import numpy as np
import pandas as pd
import pytest

from partition_tree._sample_sizes import resolve_sample_size, resolve_split_limit


@pytest.mark.parametrize(
    "value,kwargs,expected",
    [
        ("sqrt", {}, 10.0),
        ("log2", {}, 6.643856189774724),
        ("log10", {"fraction": True}, 0.02),
        ("log2", {"integer": True}, 7),
        (0.5, {"fraction": True}, 0.5),
        (None, {}, None),
    ],
)
def test_resolve_sample_size(value, kwargs, expected):
    actual = resolve_sample_size(value, 100, "sample_size", **kwargs)
    if expected is None:
        assert actual is None
    else:
        assert actual == pytest.approx(expected)


def test_named_sampling_fraction_preserves_whole_count():
    n_samples = 2401
    ratio = resolve_sample_size("sqrt", n_samples, "row_subsampling_per_tree", fraction=True)
    assert int(ratio * n_samples) == 49


def test_unknown_sample_size_expression_names_parameter():
    with pytest.raises(ValueError, match="min_samples_x"):
        resolve_sample_size("unknown", 100, "min_samples_x")


@pytest.mark.parametrize(
    "framework,name,options",
    [
        ("sklearn", "PartitionTreeRegressor", {"row_subsampling_per_tree": "sqrt"}),
        ("skpro", "PartitionTreeRegressor", {"row_subsampling_per_tree": "sqrt"}),
        ("skcausal", "BalancingPartitionTreeDensity", {"row_subsampling_per_tree": "sqrt"}),
        ("sklearn", "FlowPartitionTreeRegressor", {"n_rounds": 1, "row_subsampling_per_tree": "sqrt"}),
        ("skpro", "FlowPartitionTreeRegressor", {"n_rounds": 1, "row_subsampling_per_tree": "sqrt"}),
    ],
)
def test_sample_size_strings_reach_native_fit(framework, name, options):
    cls = getattr(import_module(f"partition_tree.{framework}"), name)
    X = pd.DataFrame({"x": np.linspace(0, 1, 100)})
    y = pd.DataFrame({"y": np.sin(X["x"])})
    model = cls(
        max_leaves=3, min_samples_x="log10", min_samples_split="sqrt", random_state=42, **options
    )
    model.fit(X, y)
    assert model.get_params()["min_samples_x"] == "log10"


@pytest.mark.parametrize("rule,expected", [("sqrt2", 16), ("sqrt4", 4), (None, None)])
def test_split_budget_rounds_down(rule, expected):
    assert resolve_split_limit(rule, 257, "max_x_splits") == expected
