import numpy as np
import pandas as pd
import pytest

from test_balancing_normalization import fitted_reference

from partitiontree.skcausal import (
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


def test_categorical_relabeling_preserves_ratios():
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
    reference = fitted_reference(model, X_pol, t_pol)
    per_tree = np.asarray(
        reference.predict_trees_density_ratio(X_pol, t_pol),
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
