import numpy as np
import polars as pl
import pytest

from pyo3_partition_tree import PyBalancingPartitionForest, PyBalancingPartitionTree


def test_leaf_budget_limits_accepted_splits():
    """The configured leaf budget limits the number of accepted splits."""
    n = 20
    X = pl.DataFrame({"x": np.arange(n, dtype=float)})
    t = pl.DataFrame({"t": np.arange(n, dtype=float)})

    unconstrained = PyBalancingPartitionTree(seed=0)
    unconstrained.fit(X, t, None)
    constrained = PyBalancingPartitionTree(
        max_leaves=3, seed=0
    )
    constrained.fit(X, t, None)

    unconstrained_splits = len(unconstrained.get_split_history())
    constrained_splits = len(constrained.get_split_history())

    # 3 leaves means exactly 2 splits; the unconstrained model keeps growing
    # well past that.
    assert constrained_splits == 2
    assert unconstrained_splits > constrained_splits


def test_repeated_fit_with_tied_candidates_has_identical_split_history():
    """Catch non-deterministic tie resolution in the PyO3-visible tree history."""
    X = pl.DataFrame({"x": [0, 0, 1, 1], "z": [0, 0, 1, 1]})
    t = pl.DataFrame({"t": [0, 1, 1, 0]})
    first = PyBalancingPartitionTree(
        max_leaves=4, max_exploration_rounds=3, seed=27
    )
    first.fit(X, t, None)
    second = PyBalancingPartitionTree(
        max_leaves=4, max_exploration_rounds=3, seed=27
    )
    second.fit(X, t, None)

    assert first.get_split_history() == second.get_split_history()


def test_fractional_bootstrap_does_not_bypass_zero_exploration_budget():
    X = pl.DataFrame(
        {
            "x": [
                1.612792915840461,
                -0.17284519331979434,
                1.4924378670664269,
                0.3735135425442827,
                0.05117773944904927,
                0.8790190468030291,
                0.56324027067699,
                1.6218530542990397,
                -0.8326445133792704,
                -0.4363891763524883,
                0.6793682156323941,
                -0.5289407404701882,
                1.5376228400449057,
                -0.23722479836506313,
                0.547562174247805,
                -0.2825237353005962,
                -0.6588237809669781,
            ]
        }
    )
    t = pl.DataFrame(
        {
            "t": [
                0.8643755862651811,
                -0.5924647310903881,
                -1.981128681850722,
                -0.5020691894060362,
                0.2901819328138586,
                -1.9451928741889237,
                -0.23825224591117802,
                0.1604947907190491,
                -1.805408535696254,
                -1.3811542470789946,
                -1.2314370459204216,
                -1.3689838447774518,
                -0.09682899408828419,
                -0.7661291146963541,
                0.024536657786968948,
                -0.14946900226060583,
                -1.956903674830876,
            ]
        }
    )
    common = {
        "max_leaves": 8,
        "max_exploration_rounds": 0,
        "row_subsampling_per_tree": 0.73,
        "seed": 0,
    }

    tree = PyBalancingPartitionTree(**common)
    tree.fit(X, t, None)
    forest = PyBalancingPartitionForest(
        n_estimators=1, **common
    )
    forest.fit(X, t, None)

    assert tree.get_split_history() == []
    assert forest.get_split_history() == [[]]


def test_categorical_relabeling_preserves_split_gains():
    def history(left, right, cold, warm):
        X = pl.DataFrame({"x": [left, left, right, right, right, right]}).cast(pl.Categorical)
        t = pl.DataFrame({"t": [cold, warm, cold, warm, warm, cold]}).cast(pl.Categorical)
        model = PyBalancingPartitionTree(max_leaves=4, seed=12)
        model.fit(X, t, None)
        return model.get_split_history()

    base = history("left", "right", "cold", "warm")
    renamed = history("zebra", "alpha", "zeta", "beta")
    assert [row["gain"] for row in base] == pytest.approx(
        [row["gain"] for row in renamed], abs=1e-10
    )
    assert [row["split_kind"] for row in base] == [row["split_kind"] for row in renamed]


@pytest.fixture(params=[None, 12], ids=["exact", "histogram"])
def bins(request):
    return request.param


@pytest.fixture(params=[PyBalancingPartitionTree, PyBalancingPartitionForest], ids=["tree", "forest"])
def fitted_histories(request, bins):
    cls = request.param
    forest = cls is PyBalancingPartitionForest

    def fit(x, y, **limits):
        model = cls(
            max_leaves=5, min_samples_x=0, row_subsampling_per_tree_with_replacement=False,
            seed=17, x_max_bins=bins, y_max_bins=bins, **limits,
            **({"n_estimators": 2} if forest else {}),
        )
        model.fit(x, y, None)
        history = model.get_split_history()
        return history if forest else [history]

    return fit


@pytest.mark.parametrize("side, target", [
    ("XSplit", [1, 0, 8, 2, 10, 9, 7, 6, 4, 3, 5, 11]),
    ("YSplit", [4, 6, 10, 0, 1, 3, 8, 7, 2, 5, 9, 11]),
])
def test_side_limit_keeps_the_other_gain_on_a_queued_leaf(fitted_histories, side, target):
    x = pl.DataFrame({"x": np.arange(len(target), dtype=float)})
    y = pl.DataFrame({"t": np.array(target, dtype=float)})
    unrestricted = fitted_histories(x, y, max_exploration_rounds=1)
    limits = {"max_x_splits": 2} if side == "XSplit" else {"max_y_splits": 2}
    limited = fitted_histories(x, y, max_exploration_rounds=1, **limits)
    for before, after in zip(unrestricted, limited, strict=True):
        assert before[:3] == after[:3]
        assert sum(record["split_kind"] == side for record in after[:3]) == 2
        assert before[3]["split_kind"] == side
        assert after[3]["split_kind"] != side
        assert after[3]["gain"] > 0
        assert after[3]["parent_index"] == before[3]["parent_index"]


@pytest.mark.parametrize("x_limit, y_limit", [(0, 2), (2, 0), (0, 0)])
def test_exploration_obeys_each_side_limit(fitted_histories, x_limit, y_limit):
    x = pl.DataFrame({"x": np.arange(12, dtype=float)})
    y = pl.DataFrame({"t": np.arange(12, dtype=float)})
    for splits in fitted_histories(
        x, y, max_exploration_rounds=4, max_x_splits=x_limit, max_y_splits=y_limit
    ):
        assert [s["split_kind"] for s in splits] == ["XSplit"] * x_limit + ["YSplit"] * y_limit
        assert all(s["gain"] == 0 for s in splits)


@pytest.mark.parametrize("backend,extra", [(PyBalancingPartitionTree, {}), (PyBalancingPartitionForest, {"n_estimators": 2})])
@pytest.mark.parametrize("categorical", [False, True])
@pytest.mark.parametrize("loss,gain", [("inverse_weight_mise", 1 / 6), ("density_ratio_mise", 1 / 8)])
def test_quadratic_split_gains(backend, extra, categorical, loss, gain):
    x = pl.DataFrame({"x": [0.0] * 4 + [1.0] * 4})
    values = [0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0]
    t = pl.DataFrame({"t": [str(value) for value in values] if categorical else values})
    if categorical:
        t = t.cast({"t": pl.Categorical})
    model = backend(loss=loss, max_leaves=4, max_x_splits=None, max_y_splits=None,
                    row_subsampling_per_tree_with_replacement=False, seed=0, **extra)
    model.fit(x, t, None)
    history = model.get_split_history()
    for records in history if extra else [history]:
        assert [record["gain"] for record in records] == pytest.approx([0.0, gain, gain])
