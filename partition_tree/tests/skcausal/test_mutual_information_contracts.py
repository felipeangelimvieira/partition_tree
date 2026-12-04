import numpy as np
import pandas as pd
import pytest

from partition_tree.skcausal import (
    BalancingPartitionForestDensity,
    BalancingPartitionTreeDensity,
)


def test_max_leaves_defaults_to_none():
    for cls in (
        BalancingPartitionTreeDensity,
        BalancingPartitionForestDensity,
    ):
        params = cls().get_params()
        assert params["max_leaves"] is None


def test_categorical_ratio_integrates_under_empirical_treatment_marginal():
    """Catch ratios normalized against anything other than fitted P_Y."""
    X = pd.DataFrame({"x": ["a", "a", "b", "b", "b", "b"]})
    t = pd.DataFrame({"t": pd.Categorical(["u", "u", "u", "v", "v", "v"])})
    model = BalancingPartitionTreeDensity(max_leaves=4, random_state=0)
    model.fit(X, t)

    levels = pd.DataFrame({"t": pd.Categorical(["u", "v"], categories=["u", "v"])})
    marginal = t["t"].value_counts(normalize=True).reindex(["u", "v"]).to_numpy()
    for x_value in ["a", "b"]:
        query_x = pd.DataFrame({"x": [x_value, x_value]})
        ratio = model.predict_density(query_x, levels).ravel()
        assert np.dot(ratio, marginal) == pytest.approx(1.0, abs=1e-10)


def test_strictly_monotone_transforms_preserve_training_ratios():
    """Catch numeric split/routing decisions that depend on value scale."""
    X = pd.DataFrame({"x": [0.0, 0.1, 0.2, 1.0, 1.1, 1.2]})
    t = pd.DataFrame({"t": [0.0, 0.5, 0.2, 1.0, 0.8, 1.2]})
    base = BalancingPartitionTreeDensity(max_leaves=6, random_state=4).fit(X, t)
    transformed = BalancingPartitionTreeDensity(max_leaves=6, random_state=4).fit(
        X.assign(x=np.exp(X["x"])),
        t.assign(t=np.sinh(t["t"])),
    )

    np.testing.assert_allclose(
        transformed.predict_density(
            X.assign(x=np.exp(X["x"])), t.assign(t=np.sinh(t["t"]))
        ),
        base.predict_density(X, t),
        rtol=1e-10,
        atol=1e-10,
    )


def test_unseen_categorical_treatment_has_unit_ratio():
    """Outside the support we assume independence, so the ratio is exactly 1."""
    # x=0 and x=1 must have genuinely different category rates, or a
    # misrouted unseen level would land on 1.0 by coincidence and the guard
    # below would silently pass even if routing were broken.
    X = pd.DataFrame({"x": [0] * 6 + [1] * 6})
    t = pd.DataFrame(
        {"t": pd.Categorical(["u"] * 5 + ["v"] * 1 + ["u"] * 1 + ["v"] * 5)}
    )
    model = BalancingPartitionTreeDensity(max_leaves=6, random_state=0).fit(X, t)
    unseen = pd.DataFrame(
        {"t": pd.Categorical(["new"], categories=["u", "v", "new"])}
    )
    seen = pd.DataFrame({"t": pd.Categorical(["u"], categories=["u", "v", "new"])})

    assert model.predict_density(pd.DataFrame({"x": [0]}), unseen)[0, 0] == 1.0
    # Catch unseen levels being routed into a fitted cell: an in-support level
    # must not produce the same value.
    assert model.predict_density(pd.DataFrame({"x": [0]}), seen)[0, 0] != 1.0


def test_density_estimators_accept_full_parameter_set():
    """Every PartitionTree knob must be settable on the MI density estimators."""
    params = dict(
        max_leaves=4,
        min_samples_xy=1.0,
        min_samples_x=1.0,
        min_samples_y=1.0,
        min_samples_split=2.0,
        loss="balanced_log_loss",
        random_state=0,
    )
    X = pd.DataFrame({"x": [0.0, 0.1, 1.0, 1.1]})
    t = pd.DataFrame({"t": [0.0, 0.5, 1.0, 1.5]})

    BalancingPartitionTreeDensity(**params).fit(X, t)
    BalancingPartitionForestDensity(n_estimators=2, **params).fit(X, t)


def test_max_leaves_parameter_reaches_the_rust_backend():
    """`max_leaves` must actually constrain growth through Python -> PyO3 -> Rust,
    not merely be accepted and silently dropped by `_make_backend`.
    """
    n = 20
    X = pd.DataFrame({"x": np.arange(n, dtype=float)})
    t = pd.DataFrame({"t": np.arange(n, dtype=float)})

    unconstrained = BalancingPartitionTreeDensity(random_state=0).fit(X, t)
    constrained = BalancingPartitionTreeDensity(
        max_leaves=3, random_state=0
    ).fit(X, t)

    unconstrained_splits = len(unconstrained.estimator_.get_split_history())
    constrained_splits = len(constrained.estimator_.get_split_history())

    # 3 leaves means exactly 2 splits; the unconstrained model keeps growing
    # well past that.
    assert constrained_splits == 2
    assert unconstrained_splits > constrained_splits


@pytest.mark.parametrize(
    ("cls", "extra"),
    [
        (BalancingPartitionTreeDensity, {}),
        (BalancingPartitionForestDensity, {"n_estimators": 2}),
    ],
)
def test_new_parameters_survive_get_params_round_trip(cls, extra):
    """sklearn clone() relies on __init__ params being readable and settable."""
    from sklearn.base import clone

    model = cls(
        min_samples_split=7.0,
        min_samples_y=0.25,
        max_leaves=9,
        x_max_bins=17,
        y_max_bins=19,
        **extra,
    )
    restored = clone(model)

    assert restored.get_params()["min_samples_split"] == 7.0
    assert restored.get_params()["min_samples_y"] == 0.25
    assert restored.get_params()["max_leaves"] == 9
    assert restored.get_params()["x_max_bins"] == 17
    assert restored.get_params()["y_max_bins"] == 19


def test_categorical_relabeling_preserves_ratios_and_split_gains():
    """Catch category-code-dependent growth when first-occurrence order is preserved."""
    X = pd.DataFrame(
        {"x": pd.Categorical(["left", "left", "right", "right", "right", "right"])}
    )
    t = pd.DataFrame(
        {"t": pd.Categorical(["cold", "warm", "cold", "warm", "warm", "cold"])}
    )
    renamed_X = X.assign(
        x=X["x"].cat.rename_categories({"left": "zebra", "right": "alpha"})
    )
    renamed_t = t.assign(
        t=t["t"].cat.rename_categories({"cold": "zeta", "warm": "beta"})
    )

    base = BalancingPartitionTreeDensity(max_leaves=4, random_state=12).fit(X, t)
    relabeled = BalancingPartitionTreeDensity(max_leaves=4, random_state=12).fit(
        renamed_X, renamed_t
    )

    np.testing.assert_allclose(
        base.predict_density(X, t), relabeled.predict_density(renamed_X, renamed_t),
        rtol=1e-10, atol=1e-10,
    )
    base_history = base.estimator_.get_split_history()
    relabeled_history = relabeled.estimator_.get_split_history()
    assert [record["gain"] for record in base_history] == pytest.approx(
        [record["gain"] for record in relabeled_history], abs=1e-10
    )
    assert [record["split_kind"] for record in base_history] == [
        record["split_kind"] for record in relabeled_history
    ]


def test_repeated_fit_with_tied_candidates_has_identical_split_history():
    """Catch non-deterministic tie resolution in the PyO3-visible tree history."""
    X = pd.DataFrame({"x": [0, 0, 1, 1], "z": [0, 0, 1, 1]})
    t = pd.DataFrame({"t": [0, 1, 1, 0]})
    first = BalancingPartitionTreeDensity(
        max_leaves=4, max_exploration_rounds=3, random_state=27
    ).fit(X, t)
    second = BalancingPartitionTreeDensity(
        max_leaves=4, max_exploration_rounds=3, random_state=27
    ).fit(X, t)

    assert first.estimator_.get_split_history() == second.estimator_.get_split_history()


def test_python_estimators_expose_the_global_exploration_round_cap():
    for cls in (
        BalancingPartitionTreeDensity,
        BalancingPartitionForestDensity,
    ):
        params = cls(max_exploration_rounds=0).get_params()
        assert params["max_exploration_rounds"] == 0


def test_forest_density_is_arithmetic_mean_of_member_ratios():
    """Catch forest ratios aggregated in log space instead of probability space."""
    X = pd.DataFrame({"x": [0, 0, 0, 1, 1, 1, 2, 2]})
    t = pd.DataFrame({"t": [0.0, 0.2, 0.8, 0.3, 0.7, 1.0, 0.4, 0.9]})
    model = BalancingPartitionForestDensity(
        n_estimators=5,
        max_leaves=4,
        row_subsampling_per_tree=0.75,
        random_state=9,
    ).fit(X, t)
    X_pol, t_pol = model._prepare_prediction_frames(X, t)
    per_tree = np.asarray(
        model.estimator_.predict_trees_density_ratio(X_pol, t_pol),
        dtype=float,
    )
    np.testing.assert_allclose(
        model.predict_density(X, t).ravel(), per_tree.mean(axis=0), rtol=1e-10, atol=1e-10
    )

    # Secondary Jensen-direction guard over positive support.
    positive = np.all(per_tree > 0.0, axis=0)
    log_mixture = np.log(per_tree[:, positive].mean(axis=0)).mean()
    mean_member_log = np.log(per_tree[:, positive]).mean(axis=1).mean()

    assert log_mixture >= mean_member_log - 1e-12


def test_fractional_bootstrap_does_not_bypass_zero_exploration_budget():
    X = pd.DataFrame(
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
    t = pd.DataFrame(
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
        "random_state": 0,
    }

    tree = BalancingPartitionTreeDensity(**common).fit(X, t)
    forest = BalancingPartitionForestDensity(
        n_estimators=1, **common
    ).fit(X, t)

    assert tree.estimator_.get_split_history() == []
    assert forest.estimator_.get_split_history() == [[]]
