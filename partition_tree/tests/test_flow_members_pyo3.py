"""Raw PyO3 coverage for the current fixed-width Flow member ensemble."""

import pickle

import polars as pl
import pytest

from pyo3_partition_tree import PyFlowPartitionTree


def _x_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "x0": [index / 95 for index in range(96)],
            "x1": [-1.0 if index < 48 else 1.0 for index in range(96)],
        }
    )


def _y_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "target": [
                0.4 * (index / 95)
                + (0.15 if index >= 48 else -0.15)
                + 0.03 * ((index % 7) - 3)
                for index in range(96)
            ]
        }
    )


def test_raw_pyo3_accepts_member_budget_and_exposes_aligned_diagnostics():
    model = PyFlowPartitionTree(
        n_rounds=2,
        n_members=7,
        member_pair_budget=4,
        seed=17,
    )
    model.fit(_x_frame(), _y_frame())

    assert model.n_members == 7
    assert model.member_layer_counts == [2] * 7
    assert len(model.fitted_learning_rates()) == 7
    assert len(model.validation_losses) == 7


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_members": 0}, "n_members must be at least 1"),
        ({"member_pair_budget": 0}, "member_pair_budget must be at least 1"),
        ({"member_pair_budget": -1}, "member_pair_budget must be at least 1"),
        (
            {"n_members": 2, "n_exhaustive_members": 3},
            "n_exhaustive_members must not exceed n_members",
        ),
    ],
)
def test_raw_pyo3_rejects_invalid_member_configuration(kwargs, message):
    with pytest.raises(ValueError, match=message):
        PyFlowPartitionTree(**kwargs)


def test_raw_pyo3_member_pickle_preserves_diagnostics_and_cdf():
    features = _x_frame()
    target = _y_frame()
    query = features.head(8)
    y_query = target["target"].head(8).to_list()
    model = PyFlowPartitionTree(
        n_rounds=2,
        n_members=5,
        member_pair_budget=4,
        max_leaves=4,
        seed=23,
    )
    model.fit(features, target)

    restored = pickle.loads(pickle.dumps(model))

    assert restored.n_members == model.n_members == 5
    assert restored.member_layer_counts == model.member_layer_counts
    assert restored.predict_cdf(query, y_query) == pytest.approx(
        model.predict_cdf(query, y_query)
    )


def test_random_pairs_are_reproducible_and_survive_pickle():
    features, target = _x_frame(), _y_frame()
    values = target["target"].to_list()
    options = dict(n_rounds=2, n_members=3, member_pair_budget=4,
                   seed=23)
    model = PyFlowPartitionTree(**options)
    model.fit(features, target)
    repeat = PyFlowPartitionTree(**options)
    repeat.fit(features, target)
    restored = pickle.loads(pickle.dumps(model))
    expected = model.predict_cdf(features, values)
    for candidate in (repeat, restored):
        assert candidate.predict_cdf(features, values) == expected
    # Refit also checks that serialization preserved the configuration.
    restored.fit(features, target)
    assert restored.predict_cdf(features, values) == expected
    different = PyFlowPartitionTree(**(options | {"seed": 24}))
    different.fit(features, target)
    assert different.predict_cdf(features, values) != expected


def test_random_pairs_run_on_quantized_targets():
    # The projected path pairs candidate BREAK POSITIONS rather than scalar y,
    # because a quantized row is a law over lattice cells. Seeds must still
    # separate the fits, or the policy is not reaching the split scan.
    from pyo3_partition_tree import Domain

    # Resolution 0.5 over this fixture's ~0.86-wide target spans barely two
    # lattice cells, leaving almost no break positions to pair -- every seed
    # then yields the same fit. That is the lattice being degenerate, not the
    # sampler being seed-blind, so the check needs a resolution the lattice can
    # actually express.
    options = dict(
        member_pair_budget=32,
        n_members=3,
        n_rounds=2,
        dtype_overrides={"target": Domain.quantized_continuous(0.05)},
    )
    features, target = _x_frame(), _y_frame()
    values = target["target"].to_list()

    model = PyFlowPartitionTree(**options, seed=23)
    model.fit(features, target)
    expected = model.predict_cdf(features, values)

    same = PyFlowPartitionTree(**options, seed=23)
    same.fit(features, target)
    assert same.predict_cdf(features, values) == expected

    different = PyFlowPartitionTree(**options, seed=24)
    different.fit(features, target)
    assert different.predict_cdf(features, values) != expected


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize(
    ("budget", "n_exhaustive_members"), [(32, 1), (None, 1), (32, 3)]
)
def test_default_pairs_and_exhaustive_fallback(quantized, budget, n_exhaustive_members):
    from pyo3_partition_tree import Domain

    features, target = _x_frame(), _y_frame()
    options = dict(n_rounds=2, n_members=3, seed=23)
    if quantized:
        options["dtype_overrides"] = {
            "target": Domain.quantized_continuous(0.05)
        }
    model = PyFlowPartitionTree(
        **options,
        member_pair_budget=budget,
        n_exhaustive_members=n_exhaustive_members,
    )
    model.fit(features, target)
    # The default matches explicit random pairs. An all-exhaustive ensemble --
    # by a null budget or by a full-width exhaustive block -- agrees with a
    # single exhaustive member when other randomness is off.
    if budget is None or n_exhaustive_members == options["n_members"]:
        options["n_members"] = 1
    reference = PyFlowPartitionTree(**options)
    reference.fit(features, target)
    values = target["target"].to_list()
    assert model.predict_cdf(features, values) == pytest.approx(
        reference.predict_cdf(features, values), abs=1e-14
    )


@pytest.mark.parametrize("wrapper", ["sklearn", "skpro"])
def test_random_pairs_wrapper_clone_fit_and_pickle(wrapper):
    from importlib import import_module

    import numpy as np
    from sklearn.base import clone

    estimator = import_module(f"partition_tree.{wrapper}").FlowPartitionTreeRegressor
    model = estimator(
        n_rounds=2,
        n_members=3,
        n_exhaustive_members=0,
        member_pair_budget=4,
        random_state=23,
    )
    copy = clone(model)
    assert copy.get_params()["member_pair_budget"] == 4
    assert copy.get_params()["n_exhaustive_members"] == 0
    features, target = _x_frame().to_pandas(), _y_frame().to_pandas()
    copy.fit(features, target)
    restored = pickle.loads(pickle.dumps(copy))
    assert restored.get_params()["member_pair_budget"] == 4
    assert restored.get_params()["n_exhaustive_members"] == 0
    np.testing.assert_array_equal(restored.predict(features), copy.predict(features))
