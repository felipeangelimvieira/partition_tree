"""Tests for the explicit leaf-assignment entrypoints ``apply_x`` / ``apply_xy``.

``apply_x(X)`` returns every leaf a row's features can reach, for any target
value. ``apply_xy(X, y)`` returns the single leaf the joint pair lands in.
The ambiguous ``apply`` has been removed.
"""

import numpy as np
import pandas as pd
import polars as pl
import pytest
from pyo3_partition_tree import (
    TARGET_PREFIX,
    PyBalancingPartitionForest,
    PyBalancingPartitionTree,
    PyPartitionForest,
    PyPartitionTree,
)

from partition_tree.sklearn import PartitionTreeClassifier
from partition_tree.skpro import PartitionTreeRegressor


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _regression_frames(n=300, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(size=n)
    x2 = rng.uniform(size=n)
    y = 2.0 * x1 + 0.5 * rng.uniform(size=n)
    return (
        pl.DataFrame({"x1": x1, "x2": x2}),
        pl.DataFrame({"y": y}),
    )


def _fitted_backend_tree():
    x, y = _regression_frames()
    model = PyPartitionTree(max_leaves=32, max_depth=8, boundaries_expansion_factor=0.1)
    model.fit(x, y, None)
    return model, x, y


def _classification_frames(n=240, seed=1):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "a": rng.uniform(size=n),
            "b": rng.uniform(size=n),
        }
    )
    y = pd.Series(np.where(X["a"] + 0.3 * rng.uniform(size=n) > 0.5, "hi", "lo"))
    return X, y


# ---------------------------------------------------------------------------
# Backend: shape and invariants
# ---------------------------------------------------------------------------


def test_backend_apply_x_returns_a_leaf_list_per_row():
    model, x, _ = _fitted_backend_tree()
    leaves = model.apply_x(x)

    assert len(leaves) == x.height
    assert all(isinstance(row, list) for row in leaves)
    assert all(len(row) >= 1 for row in leaves)
    # A tree that splits on the target reaches more than one leaf per row.
    assert any(len(row) > 1 for row in leaves)


def test_backend_apply_xy_returns_one_leaf_per_row_inside_the_apply_x_set():
    model, x, y = _fitted_backend_tree()
    reachable = model.apply_x(x)
    joint = model.apply_xy(x, y)

    assert len(joint) == x.height
    for row in range(x.height):
        assert len(joint[row]) == 1, f"row {row} got {joint[row]}"
        assert joint[row][0] in reachable[row]


def test_backend_apply_xy_with_null_targets_still_routes_to_one_leaf():
    model, x, _ = _fitted_backend_tree()
    null_y = pl.DataFrame({"y": [None] * x.height}, schema={"y": pl.Float64})

    joint = model.apply_xy(x, null_y)
    assert all(len(row) == 1 for row in joint)


def test_backend_apply_xy_rejects_a_missing_target_column():
    model, x, _ = _fitted_backend_tree()
    wrong = pl.DataFrame({"not_the_target": [0.0] * x.height})

    with pytest.raises(ValueError, match=TARGET_PREFIX + "y"):
        model.apply_xy(x, wrong)


@pytest.mark.parametrize(
    "cls",
    [
        PyPartitionTree,
        PyPartitionForest,
        PyBalancingPartitionTree,
        PyBalancingPartitionForest,
    ],
)
def test_ambiguous_apply_is_gone_and_both_entrypoints_exist(cls):
    assert not hasattr(cls, "apply"), f"{cls.__name__} still exposes `apply`"
    assert hasattr(cls, "apply_x")
    assert hasattr(cls, "apply_xy")


# ---------------------------------------------------------------------------
# The leaf set identifies the same x-partition the old single leaf did
# ---------------------------------------------------------------------------


def _partition_of(keys):
    """Group row positions by key, as a comparable set of frozensets."""
    groups = {}
    for position, key in enumerate(keys):
        groups.setdefault(key, []).append(position)
    return {frozenset(rows) for rows in groups.values()}


def test_leaf_set_key_strictly_refines_the_legacy_leaf_key():
    """The sklearn wrapper keys its leaf-frequency table on the whole leaf set.

    The old key was the single leaf reached by routing every target split on a
    null y — reproducible today as ``apply_xy`` with an all-null target. That
    path only meets the X-splits lying along it, never those below the other
    target branches, so it merges rows the tree actually separates in x.

    The leaf set is the true x-partition, so it must strictly *refine* the old
    key: it may split a legacy group, but it must never merge two of them. A
    merge would mean the new key conflates rows the tree distinguishes.
    """
    model, x, _ = _fitted_backend_tree()
    null_y = pl.DataFrame({"y": [None] * x.height}, schema={"y": pl.Float64})

    legacy_keys = [row[0] for row in model.apply_xy(x, null_y)]
    new_keys = [tuple(sorted(row)) for row in model.apply_x(x)]

    assert len(set(legacy_keys)) > 1, "fixture must produce more than one group"

    legacy_per_new = {}
    for legacy, new in zip(legacy_keys, new_keys):
        legacy_per_new.setdefault(new, set()).add(legacy)
    merged = {k: v for k, v in legacy_per_new.items() if len(v) > 1}
    assert not merged, f"leaf-set key merges distinct legacy groups: {merged}"

    # And it is genuinely finer on this fixture, which is why predictions move.
    assert len(set(new_keys)) > len(set(legacy_keys))


def test_rows_sharing_a_leaf_set_share_their_predicted_distribution():
    """Justifies the key: the leaf set is exactly what determines the density.

    ``predict_proba`` is built from the cells of the leaves a row reaches, so
    two rows with the same leaf set must get the same distribution. That is what
    makes the leaf set the right variable to condition leaf frequencies on.
    """
    model, x, _ = _fitted_backend_tree()
    keys = [tuple(sorted(row)) for row in model.apply_x(x)]
    dists = model.predict_proba(x)

    first_for_key = {}
    compared = 0
    for position, key in enumerate(keys):
        if key not in first_for_key:
            first_for_key[key] = position
            continue
        reference = dists[first_for_key[key]]
        assert reference.n_cells() == dists[position].n_cells(), (
            f"rows {first_for_key[key]} and {position} share leaf set {key} "
            "but have different cell counts"
        )
        compared += 1

    assert compared > 0, "fixture must contain repeated leaf sets"


# ---------------------------------------------------------------------------
# sklearn / skpro wrappers
# ---------------------------------------------------------------------------


def test_sklearn_classifier_exposes_both_entrypoints():
    X, y = _classification_frames()
    model = PartitionTreeClassifier(max_leaves=16, max_depth=5, random_state=0)
    model.fit(X, y)

    reachable = model.apply_x(X)
    joint = model.apply_xy(X, y)

    assert len(reachable) == len(X)
    assert len(joint) == len(X)
    for row in range(len(X)):
        assert len(joint[row]) == 1
        assert joint[row][0] in reachable[row]

    assert not hasattr(model, "apply")


def test_sklearn_classifier_probabilities_stay_well_formed():
    X, y = _classification_frames()
    model = PartitionTreeClassifier(max_leaves=16, max_depth=5, random_state=0)
    model.fit(X, y)

    probas = model.predict_proba(X)
    assert probas.shape == (len(X), len(model.classes_))
    np.testing.assert_allclose(probas.sum(axis=1), 1.0, atol=1e-9)
    assert (probas >= 0.0).all()


def test_skpro_regressor_exposes_both_entrypoints():
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"x1": rng.uniform(size=200), "x2": rng.uniform(size=200)})
    y = pd.DataFrame({"y": 2.0 * X["x1"] + 0.4 * rng.uniform(size=200)})

    model = PartitionTreeRegressor(max_leaves=24, max_depth=6)
    model.fit(X, y)

    reachable = model.apply_x(X)
    joint = model.apply_xy(X, y)

    assert len(reachable) == len(X)
    assert any(len(row) > 1 for row in reachable)
    for row in range(len(X)):
        assert len(joint[row]) == 1
        assert joint[row][0] in reachable[row]

    assert not hasattr(model, "apply")


@pytest.mark.parametrize("y_form", ["named_series", "unnamed_series", "ndarray", "dataframe"])
def test_skpro_apply_xy_accepts_every_y_form_fit_accepts(y_form):
    """skpro normalises y before ``_fit`` sees it, so ``apply_xy`` must not
    re-derive the target name from the raw y — a bare Series or ndarray coerces
    to the placeholder name ``target`` and would not match the fitted column.
    """
    rng = np.random.default_rng(11)
    n = 250
    X = pd.DataFrame({"x1": rng.uniform(size=n), "x2": rng.uniform(size=n)})
    values = 2.0 * X["x1"].to_numpy() + 0.4 * rng.uniform(size=n)
    y = {
        "named_series": pd.Series(values, name="price"),
        "unnamed_series": pd.Series(values),
        "ndarray": values,
        "dataframe": pd.DataFrame({"y": values}),
    }[y_form]

    model = PartitionTreeRegressor(max_leaves=16, max_depth=5)
    model.fit(X, y)

    reachable = model.apply_x(X)
    joint = model.apply_xy(X, y)

    assert any(len(row) > 1 for row in reachable)
    for row in range(n):
        assert len(joint[row]) == 1
        assert joint[row][0] in reachable[row]


def test_skpro_apply_xy_rejects_a_wrong_column_count():
    rng = np.random.default_rng(12)
    n = 120
    X = pd.DataFrame({"x1": rng.uniform(size=n), "x2": rng.uniform(size=n)})
    y = pd.DataFrame({"y": rng.uniform(size=n)})

    model = PartitionTreeRegressor(max_leaves=8, max_depth=4)
    model.fit(X, y)

    two_columns = pd.DataFrame({"a": rng.uniform(size=n), "b": rng.uniform(size=n)})
    with pytest.raises(ValueError, match="expected"):
        model.apply_xy(X, two_columns)
